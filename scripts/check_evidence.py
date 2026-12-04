"""Chrome smoke test for image OCR, hybrid retrieval, citations and the persistent trace."""
import argparse
import asyncio
import re
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright, expect


def scan(name, text, fmt):
    frame = Image.new("RGB", (1500, 200), "white")
    font = ImageFont.truetype("arial.ttf", 44)
    ImageDraw.Draw(frame).text((50, 62), text, fill="black", font=font)
    stream = BytesIO()
    frame.save(stream, format=fmt)
    return {"name": name, "mimeType": "image/" + fmt.lower(), "buffer": stream.getvalue()}


async def check(url):
    pdf = next((Path(__file__).resolve().parents[1] / "Примеры" / "ГОСТы").glob("*2590*.pdf"))
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome")
        try:
            page = await browser.new_page(base_url=url)
            await page.goto(url)
            await expect(page.get_by_role("button", name="Загрузить файл")).to_be_enabled()
            files = page.locator('input[type="file"]')
            await files.set_input_files([scan("Смена.png", "Контрольная смена 8745", "PNG"),
                                         scan("Станция.jpg", "Измерительная станция 9654", "JPEG")])
            library = page.get_by_label("Загруженные документы").get_by_role("listitem")
            await expect(library).to_have_count(2, timeout=180_000)
            frames = [Image.open(BytesIO(scan("", text, "PNG")["buffer"])) for text in
                      ("Первая страница 7318", "Вторая страница 4207")]
            tiff = BytesIO()
            frames[0].save(tiff, format="TIFF", save_all=True, append_images=frames[1:])
            await files.set_input_files({"name": "Альбом.tiff", "mimeType": "image/tiff", "buffer": tiff.getvalue()})
            await expect(library).to_have_count(3, timeout=180_000)
            await files.set_input_files(str(pdf))
            await expect(library).to_have_count(4, timeout=180_000)
            sid = await page.evaluate("sessionStorage.getItem('drop-rag-session')")
            path = f"/api/sessions/{sid}"
            snapshot = await (await page.request.get(path)).json()
            docs = {doc["name"]: doc["id"] for doc in snapshot["documents"]}
            for name, marker in (("Смена.png", "8745"), ("Станция.jpg", "9654")):
                extracted = await (await page.request.get(f"{path}/documents/{docs[name]}/text")).json()
                assert marker in extracted["text"], f"OCR failed for {name}"
            album = await (await page.request.get(f"{path}/documents/{docs['Альбом.tiff']}/text")).json()
            assert [chunk["page"] for chunk in album["chunks"]] == [1, 2]
            assert all(value in album["text"] for value in ("7318", "4207"))

            await page.get_by_role("combobox", name="Где искать").select_option(docs[pdf.name])
            await page.get_by_role("textbox", name="Вопрос").fill(
                "Найди гибридным поиском, какой диапазон диаметров круглого проката указан в области применения ГОСТ 2590-2006. Приведи точную цитату.")
            await page.get_by_role("button", name="Спросить").click()
            await expect(page.get_by_role("region", name="Ход поиска")).to_be_visible(timeout=15_000)
            answer = page.get_by_role("article", name="Ответ").last
            await expect(answer).to_contain_text("270", timeout=180_000)
            await expect(answer).to_contain_text("5")
            await answer.get_by_text("Источники ответа").click()
            await answer.locator(".sources button").filter(has_text="стр. 3").first.click()
            reader = page.get_by_role("dialog", name="Текст источника")
            mark = reader.locator("mark.current").first
            await expect(mark).to_be_visible()
            assert (await mark.inner_text()).strip()
            await reader.get_by_role("button", name="Закрыть").click()
            await page.reload()
            saved = await (await page.request.get(path)).json()
            result = saved["messages"][-1]
            assert re.search(r"(?<!\d)5(?!\d)", result["content"]) and "270" in result["content"]
            trace = {step["id"]: step for step in result["trace"]}
            assert {"question", "tool-1", "queries", "vectors", "semantic", "lexical", "fusion",
                    "rerank", "context", "answer"} <= set(trace)
            assert all(step["status"] == "done" for step in trace.values())
            assert trace["lexical"]["groups"][0]["hits"] and trace["semantic"]["groups"][0]["hits"]
            assert all(group["terms"] for group in trace["lexical"]["groups"])
            assert trace["vectors"]["vector_count"] == len(trace["queries"]["queries"])
            assert trace["vectors"]["dimension"] > 0
            assert trace["context"]["hits"] == result["sources"]
            assert all(r["document_id"] == docs[pdf.name] for r in result["sources"])
            full = await (await page.request.get(f"{path}/documents/{docs[pdf.name]}/text")).json()
            by_seq = {c["seq"]: c for c in full["chunks"]}
            for r in result["sources"]:
                if r.get("kind") == "page":
                    continue
                c = by_seq[r["chunk_index"]]
                assert full["text"][c["start"]:c["stop"]] == r["text"]
            cited = {int(n) for n in re.findall(r"#source-(\d+)\)", result["content"])}
            assert cited and all(1 <= n <= len(result["sources"]) for n in cited)
            assert any(result["sources"][n - 1]["page"] == 3 for n in cited)
            await expect(answer.get_by_role("button", name="Ход поиска")).to_have_attribute("aria-expanded","true")
            rail = answer.get_by_role("navigation", name="Выполненные шаги")
            await rail.get_by_role("button", name="Поиск в документах").first.click()
            await answer.get_by_text("Инструмент поиска", exact=True).click()
            await answer.get_by_role("button", name="Поисковые формулировки").click()
            await expect(answer.locator(".search-queries li")).to_have_text(trace["queries"]["queries"])
            branches = answer.locator(".search-fork")
            for method in ("По словам", "По смыслу"):
                await branches.get_by_role("button", name=method).click()
                await expect(answer.locator(".flow-panel .hit-group").first).to_be_visible()
                if method == "По словам":
                    terms = trace["lexical"]["groups"][0]["terms"]
                    await expect(answer.locator(".hit-group summary").first).to_contain_text(" · ".join(terms))
                else:
                    await expect(answer.locator(".flow-panel")).to_contain_text(f'размерность: {trace["vectors"]["dimension"]}')
            await answer.get_by_role("button", name="Повторный отбор").click()
            await expect(answer.locator(".flow-panel")).to_contain_text(trace["rerank"]["detail"])
            n = next(n for n in cited if result["sources"][n-1]["page"] == 3)
            await page.get_by_role("button", name=f"[{n}]", exact=True).first.click()
            await expect(reader.locator("mark.current").first).to_be_visible()
            await reader.get_by_role("button", name="Закрыть").click()

            # Old responses saved only a file name and a page, even for a multi-page scan.
            old = {**saved, "messages": [{"role": "assistant", "content": "Ответ из прежней версии",
                                          "sources": [{"name": "Альбом.tiff", "page": 2}]}]}
            await page.route("**" + path, lambda route: route.fulfill(json=old))
            await page.reload()
            await page.get_by_text("Фрагменты поиска", exact=True).click()
            await page.locator(".sources button").click()
            await expect(reader.get_by_role("img", name=re.compile("стр. 2"))).to_be_visible()
            await expect(reader.get_by_text("Точную строку на этой странице сопоставить не удалось.", exact=False)).to_be_visible()
            print("OCR PNG + JPEG + multipage TIFF, live trace, selected PDF, answer 5–270 mm, source marks and reload OK")
            print("Queries:", trace["queries"]["queries"])
            print("Metric:", trace["semantic"]["metric"], "Fusion:", trace["fusion"]["detail"])
            print("Rerank:", trace["rerank"]["detail"])
        finally:
            await browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8504/")
    asyncio.run(check(parser.parse_args().url))
