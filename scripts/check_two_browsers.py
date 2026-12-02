"""Проверка работающего приложения через два независимых профиля Chrome.

Запуск с хоста: py -3.10 scripts/check_two_browsers.py
Требуются Playwright для Python, Chrome и доступная приложению модель.
Создаёт две новые сессии с синтетическими TXT в тестируемом приложении.
"""

import argparse
import asyncio
import json
import re
from pathlib import Path
from time import monotonic
from uuid import uuid4

from playwright.async_api import Page, async_playwright, expect


FILENAME = "Смена.txt"
QUESTION = "Какой код смены указан в документе? Скопируй код целиком."
LONG_TIMEOUT = 240_000


async def upload(page: Page, url: str, marker: str) -> str:
    await page.goto(url)
    await expect(page.get_by_role("button", name="Загрузить файл")).to_be_enabled()
    await expect(page.get_by_label("Загруженные документы")).to_have_count(0)
    payload = {
        "name": FILENAME, "mimeType": "text/plain",
        "buffer": (f"Код смены — {marker}. Диспетчер Анна передаёт журнал мастеру Ивану. "
                   "Мастер Иван дежурит на станции Кедр.").encode(),
    }
    async with page.expect_response("**/documents?background=true", timeout=LONG_TIMEOUT) as posted:
        await page.locator('input[type="file"]').set_input_files(payload)
    response = await posted.value
    assert response.ok, f"Ошибка загрузки, HTTP {response.status}"
    await expect(page.get_by_label("Загруженные документы").get_by_role("listitem")).to_have_count(
        1, timeout=LONG_TIMEOUT
    )
    await expect(page.get_by_label("Загруженные документы")).to_contain_text(FILENAME)
    jid = (await response.json())["job_id"]
    sid = await page.evaluate("sessionStorage.getItem('drop-rag-session')")
    own = await page.request.get(f"/api/sessions/{sid}/jobs/{jid}/result")
    assert own.ok
    return (await own.json())["id"]


async def ask(page: Page, own: str, other: str) -> str:
    await page.get_by_role("textbox", name="Вопрос").fill(QUESTION)
    await page.get_by_role("button", name="Спросить").click()
    live = page.get_by_role("region", name="Ход поиска")
    await expect(live.get_by_role("button", name="Вопрос", exact=True)).to_be_visible(timeout=30_000)
    sid = await page.evaluate("sessionStorage.getItem('drop-rag-session')")
    activity = await (await page.request.get(f"/api/sessions/{sid}/activity")).json()
    graph_stage = next(job["stage"] for job in activity["jobs"] if job["kind"] == "graph")
    answer = page.get_by_role("article", name="Ответ").last
    await expect(answer).to_contain_text(own, timeout=LONG_TIMEOUT)
    await expect(answer).not_to_contain_text(other)
    await answer.get_by_text("Фрагменты поиска").click()
    await expect(answer.locator("details.sources[open]")).to_contain_text(FILENAME)
    return graph_stage


async def after_reload(page: Page, doc_id: str, own: str, other: str) -> None:
    async with page.expect_response("**/api/sessions/*") as restored:
        await page.reload()
    response = await restored.value
    snapshot = await response.json()
    assert [doc["id"] for doc in snapshot["documents"]] == [doc_id], "В сессии другой набор документов"
    await expect(page.get_by_label("Загруженные документы").get_by_role("listitem")).to_have_count(1)
    answer = page.get_by_role("article", name="Ответ")
    await expect(answer).to_have_count(1)
    await expect(answer).to_contain_text(own)
    await expect(answer).not_to_contain_text(other)


async def check(url: str) -> None:
    markers = [uuid4().hex[:12].upper() for _ in range(2)]
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="chrome")
        try:
            users = [await browser.new_context(base_url=url) for _ in markers]
            a, b = [await user.new_page() for user in users]
            a_doc, b_doc = await asyncio.gather(upload(a, url, markers[0]), upload(b, url, markers[1]))
            assert a_doc != b_doc, "У разных тестовых файлов совпал идентификатор"
            print("Оба профиля загрузили одноимённые документы.", flush=True)

            start = monotonic()
            for page in (a, b):
                await page.get_by_role("button", name="Граф связей").click()
                await expect(page.get_by_role("dialog").get_by_role("status")).to_contain_text(
                    re.compile("Извлекаем|очереди|Собираем"), timeout=30_000
                )
                await page.get_by_role("button", name="Закрыть").click()

            sid = await b.evaluate("sessionStorage.getItem('drop-rag-session')")
            graph_path = f"/api/sessions/{sid}/activity"
            before_close = await (await users[1].request.get(graph_path)).json()
            started = next(j for j in before_close["jobs"] if j["kind"] == "graph")
            assert started["current"] and started["stage"] not in ("ready", "error")
            await b.close()
            b = await users[1].new_page()
            await b.goto(url)
            await expect(b.get_by_role("button", name=FILENAME, exact=True)).to_be_visible()
            assert await b.evaluate("sessionStorage.getItem('drop-rag-session')") == sid

            async def timed_answer(page, own, other):
                graph_at_question = await ask(page, own, other)
                sid = await page.evaluate("sessionStorage.getItem('drop-rag-session')")
                snapshot = await (await page.request.get(f"/api/sessions/{sid}/activity")).json()
                job = next(item for item in snapshot["jobs"] if item["kind"] == "graph")
                return {"seconds": round(monotonic() - start, 1), "graph_at_question": graph_at_question,
                        "graph_at_answer": job["stage"]}

            answered = await asyncio.gather(
                timed_answer(a, markers[0], markers[1]), timed_answer(b, markers[1], markers[0])
            )
            # Both answers and their sources must survive a page reload.
            await asyncio.gather(
                after_reload(a, a_doc, markers[0], markers[1]),
                after_reload(b, b_doc, markers[1], markers[0]),
            )

            async def graph_visible(page):
                await page.get_by_role("button", name="Граф связей").click()
                graph = page.get_by_role("dialog", name="Граф связей")
                await expect(graph.locator("canvas")).to_be_visible(timeout=LONG_TIMEOUT)
                await graph.get_by_role("button",name=re.compile("Список связей")).click()
                await graph.locator(".relation-list button").first.click()
                await expect(graph.locator(".relation-fact").first).to_be_visible()
                assert "<SEP>" not in await graph.inner_text()
                return round(monotonic() - start, 1)

            finished = await asyncio.gather(graph_visible(a), graph_visible(b))
            reopened = await (await users[1].request.get(graph_path)).json()
            assert [(j["id"],j["stage"]) for j in reopened["jobs"] if j["kind"]=="graph"] == [(started["id"],"ready")]
            await b.get_by_role("button", name="Закрыть").click()
            await expect(b.get_by_text("Готов к просмотру", exact=True)).to_be_visible()
            print(json.dumps({"answers": answered, "graph_visible_seconds": finished,
                              "own_documents_and_history_after_reload": True}, ensure_ascii=False, indent=2))
            assert any(item["graph_at_question"] not in ("ready", "error") for item in answered), (
                "Не удалось наблюдать одновременную обработку вопроса и графа."
            )
        finally:
            await browser.close()


async def check_pdf(url: str, path: Path, reload_during_ocr: bool) -> None:
    """Наблюдает за статусами в области документов во время настоящей загрузки."""
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(channel="chrome")
        try:
            page = await browser.new_page()
            await page.goto(url)
            await expect(page.get_by_role("button", name="Загрузить файл")).to_be_enabled()
            observe = """area => {
                window.uploadStates = [];
                new MutationObserver(() => {
                    const status = area.querySelector('[role=status]')?.textContent;
                    if (status && window.uploadStates.at(-1) !== status) window.uploadStates.push(status);
                }).observe(area, {subtree:true, childList:true, characterData:true, attributes:true});
            }"""
            library = page.get_by_role("complementary", name="Документы")
            await library.evaluate(observe)
            start = monotonic()
            await page.locator('input[type="file"]').set_input_files(str(path.resolve(strict=True)))
            before = []
            if reload_during_ocr:
                await expect(library.get_by_role("status")).to_contain_text(
                    re.compile(r"Прочитано страниц: [1-9]"), timeout=LONG_TIMEOUT)
                before = await page.evaluate("window.uploadStates")
                await page.reload()
                await library.evaluate(observe)
                await expect(library.get_by_role("status")).to_contain_text("из", timeout=30_000)
            item = page.get_by_label("Загруженные документы").get_by_role("listitem")
            await expect(item).to_contain_text(path.name, timeout=LONG_TIMEOUT)
            print(json.dumps({
                "seconds_to_ready": round(monotonic() - start, 1),
                "upload_statuses": before + await page.evaluate("window.uploadStates"),
                "reload_during_ocr": reload_during_ocr,
                "ready_document": await item.inner_text(),
            }, ensure_ascii=False, indent=2))
        finally:
            await browser.close()


async def check_visitors(url: str, count: int) -> None:
    """Одновременный вход и восстановление сессий без обращений к модели."""
    async with async_playwright() as playwright:
        async def visit():
            client = await playwright.request.new_context(base_url=url, timeout=15_000)
            try:
                start = monotonic()
                opened = await client.post("/api/workspace")
                assert opened.ok, opened.status
                sid = (await opened.json())["id"]
                own = await client.get(f"/api/sessions/{sid}")
                assert own.ok and (await own.json())["documents"] == []
                again = await client.post("/api/workspace")
                assert again.ok and (await again.json())["id"] == sid
                return sid, monotonic() - start
            finally:
                await client.dispose()

        visits = await asyncio.gather(*(visit() for _ in range(count)))
        assert len({sid for sid, _ in visits}) == count
        print(f"Свои рабочие области открыли и восстановили {count} клиентов. "
              f"Максимум {max(elapsed for _, elapsed in visits):.1f} с.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8504/")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pdf", type=Path, help="Проверить статусы загрузки отдельного PDF")
    mode.add_argument("--visitors", type=int, choices=range(1, 21), help="Проверить одновременный вход клиентов")
    parser.add_argument("--reload-during-ocr", action="store_true", help="Обновить страницу при обработке скана")
    args = parser.parse_args()
    if args.visitors:
        asyncio.run(check_visitors(args.url, args.visitors))
    elif args.pdf:
        asyncio.run(check_pdf(args.url, args.pdf, args.reload_during_ocr))
    else:
        asyncio.run(check(args.url))
