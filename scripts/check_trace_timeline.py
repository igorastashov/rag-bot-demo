"""Replay a change of plan in Chrome to check the live tree and its geometry."""
import argparse

from playwright.sync_api import expect, sync_playwright


def check(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.add_init_script("""{
          const fetchOriginal = window.fetch.bind(window);
          window.fetch = (url, options) => {
            if (!String(url).endsWith('/messages?stream=true')) return fetchOriginal(url, options);
            const encoder = new TextEncoder();
            const body = new ReadableStream({start(controller) {
              window.emitEvent = event => {
                controller.enqueue(encoder.encode(JSON.stringify(event) + '\\n'));
                if (event.answer) controller.close();
              };
            }});
            return Promise.resolve(new Response(body));
          };
        }""")
        page.goto(url)
        page.get_by_role("textbox", name="Вопрос").fill("Найди подтверждение в документе")
        page.get_by_role("button", name="Спросить").click()
        page.wait_for_function("typeof window.emitEvent === 'function'")
        history = {}

        def step(key, title, status="done", **data):
            event = dict(id=key, title=title, status=status, detail="", **data)
            history[key] = event
            page.evaluate("s=>window.emitEvent({step:s})", event)

        search = dict(tool="search", task="Найти строку в документе")
        calc = dict(tool="calculate", task="Сложить значения")
        read = dict(tool="read_page", task="Сверить страницу")
        finish = dict(tool="finish", task="Проверить ответ")
        flow = page.get_by_role("region", name="Ход поиска")
        rail = flow.get_by_role("navigation")
        step("question","Вопрос получен")
        step("plan-1","Составление плана","active")
        expect(rail.get_by_role("button", name="Составление плана")).to_have_attribute("aria-current","step")
        expect(flow.locator(".flow-clock")).not_to_have_text("0 с", timeout=5000)
        step("plan-1","Составление плана",remaining=[search,calc,finish],goal="Найти подтверждение",change="initial")
        planned = rail.get_by_role("button",name="Поиск в документах")
        expect(planned).to_be_visible()
        planned.evaluate("e=>window.firstNode=e")
        step("tool-1","Поиск в документах","active",action="search",plan="plan-1")
        expect(planned).to_have_attribute("aria-current","step")
        assert planned.evaluate("e=>e===window.firstNode")
        step("tool-1","Поиск в документах",action="search",plan="plan-1",outcome="error")
        step("plan-2","Оценка результата и план",change="replace",reviews="tool-1",finding="Нет строки для расчёта.",
             remaining=[search,read,finish],goal="Найти подтверждение")
        step("tool-2","Поиск в документах","active",action="search",plan="plan-2")
        expect(rail.get_by_text("Прежний план",exact=True)).to_be_visible()
        retired = rail.locator('[data-state="superseded"] button').first
        retired.click()
        expect(flow.get_by_text("Пункт прежнего плана")).to_be_visible()
        expect(planned).to_have_count(2)
        expect(planned.nth(1)).to_have_attribute("aria-current","step")
        original = planned.first.bounding_box()
        rail.get_by_role("button",name="План изменён").click()
        page.get_by_text("Прежняя ветка",exact=True).click()
        assert abs(original["y"]-planned.first.bounding_box()["y"]) < 1
        expected = rail.get_by_role("button",name="Чтение оригинала")
        expected.click()
        expect(planned.nth(1)).to_have_attribute("aria-current","step")
        step("tool-2","Поиск в документах",action="search",plan="plan-2")
        step("tool-3","Чтение оригинала",action="read_page")
        step("tool-4","Проверка ответа",action="finish",verdict="ok")
        step("answer","Ответ",outcome="verified")
        page.evaluate("trace=>window.emitEvent({answer:{role:'assistant', content:'Ответ по источнику.',sources:[],trace}})",list(history.values()))
        expect(page.get_by_role("article",name="Ответ",exact=True)).to_be_visible()
        expect(expected).to_have_attribute("aria-pressed","true")
        expect(flow.locator(".working-ring")).to_have_count(0)
        assert planned.first.evaluate("e=>e===window.firstNode")
        page.set_viewport_size(dict(width=390,height=820))
        assert flow.evaluate("e=>e.scrollWidth <= e.clientWidth + 1")
        browser.close()
        print("Live planning, pending and active nodes, realignment, repeated search, stable selection and mobile layout OK")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--url", default="http://127.0.0.1:8504")
    check(args.parse_args().url)
