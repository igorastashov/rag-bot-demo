"""Replay a change of plan in Chrome to check the live tree and its geometry."""
import argparse

from playwright.sync_api import expect, sync_playwright


def check(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        sid = "00000000-0000-4000-8000-000000000001"
        snapshot = dict(id=sid, messages=[], documents=[], jobs=[])
        page.route("**/api/workspace", lambda route: route.fulfill(json={"id":sid}))
        page.route("**/api/sessions/" + sid, lambda route: route.fulfill(json=snapshot))
        page.route("**/api/sessions/" + sid + "/activity", lambda route: route.fulfill(json=snapshot))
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
        step("question","Вопрос получен",queries=["Найди подтверждение в документе"])
        # Old conversations persisted an identical question in a dialogue step.
        step("dialogue","Как понят вопрос",queries=["Найди подтверждение в документе"])
        history["dialogue"]["detail"] = "Найди подтверждение в документе"
        page.evaluate("s=>window.emitEvent({step:s})", history["dialogue"])
        rail.get_by_role("button", name="Вопрос", exact=True).click()
        details = flow.get_by_role("region",name="Подробности шага")
        expect(rail.get_by_role("button",name="Как понят вопрос")).to_have_count(0)
        expect(details.get_by_text("Найди подтверждение в документе",exact=True)).to_have_count(1)
        step("plan-1","Составление плана","active")
        expect(rail.get_by_role("button", name="Составление плана")).to_have_attribute("aria-current","step")
        expect(flow.locator(".flow-clock")).not_to_have_text("0 с", timeout=5000)
        step("plan-1","Составление плана",remaining=[search,read,calc,finish],goal="Найти подтверждение",change="initial",
             tool_catalog=["search","read_page","calculate","python_analysis","finish"],available=["search","read_page"],
             documents=[{"файл":"Маршрут.pdf","страниц":4}],dialogue_turns=1)
        planned = rail.get_by_role("button", name="Поиск в документах", exact=True).first
        panel = flow.get_by_role("region", name="Подробности шага")
        rail.get_by_role("button",name="Составление плана").click()
        panel.get_by_text("На входе",exact=True).click()
        expect(panel.get_by_text("Маршрут.pdf · 4 стр.")).to_be_visible()
        panel.get_by_text("Инструменты агента",exact=True).click()
        expect(panel.get_by_text("Python - выполнить код для анализа данных в песочнице")).to_be_visible()
        expect(panel.locator("ol li small")).to_have_text(["Поиск", "Оригинал", "Калькулятор", "Подготовка ответа"])
        expect(planned).to_be_visible()
        planned.evaluate("e=>window.firstNode=e")
        step("tool-1","Поиск в документах","active",action="search",plan="plan-1")
        expect(planned).to_have_attribute("aria-current","step")
        assert planned.evaluate("e=>e===window.firstNode")
        queries = ["Выручка группы в 2024", "Финансовые показатели"]
        groups = [dict(query=q, hits=[]) for q in queries]
        step("queries", "Поисковые формулировки", parent="tool-1", queries=queries)
        step("vectors", "Векторизация", parent="tool-1", ms=30)
        # Historical wording must also render via the combined semantic stage.
        history["vectors"]["detail"] = "BGE-M3 · векторов: 2 · размерность: 1024"
        page.evaluate("s=>window.emitEvent({step:s})", history["vectors"])
        step("lexical","По словам",parent="tool-1",metric="bm25",
             groups=[{**groups[0], "terms":["выручка","группы","2024"]}, groups[1]])
        step("semantic","По смыслу",parent="tool-1",metric="l2",groups=groups)
        step("fusion","Объединение результатов",parent="tool-1",metric="rrf")
        step("rerank","Повторный отбор",parent="tool-1")
        step("tool-1","Поиск в документах",action="search",plan="plan-1",queries=[queries[0]])
        planned.click()
        expect(panel.get_by_text("Инструменты агента",exact=True)).to_have_count(0)
        panel.get_by_text("Инструмент поиска",exact=True).click()
        button = lambda name: panel.get_by_role("button", name=name, exact=True)
        button("Поисковые формулировки").click()
        expect(panel.locator("ol.search-queries li")).to_have_text(queries)
        button("По словам").click()
        expect(panel.locator(".hit-group").first).to_contain_text("выручка · группы · 2024")
        button("По смыслу").click()
        expect(panel).to_contain_text("Векторов: 2 · размерность: 1024")
        expect(panel).not_to_contain_text("BGE-M3")
        boxes = [button(name).bounding_box() for name in
                 ("Поисковые формулировки","По словам","По смыслу","Объединение результатов","Повторный отбор")]
        assert boxes[0]["y"] < boxes[1]["y"] == boxes[2]["y"] < boxes[3]["y"] < boxes[4]["y"]
        assert boxes[1]["x"] < boxes[2]["x"]
        expect(panel.get_by_text("Результат поиска",exact=True)).to_be_visible()

        step("plan-2","Оценка результата и план",change="shorten",reviews="tool-1",
             finding="В поиске найдены оба значения.",remaining=[calc,search,finish],goal="Найти подтверждение")
        step("tool-2","Расчёт","active",action="calculate")
        expect(rail.get_by_role("button",name="План изменён")).to_have_count(0)
        expect(rail.locator('[data-state="superseded"] button')).to_have_text(["Чтение оригинала"])
        active_calc = rail.locator('[aria-current="step"]')
        expect(active_calc).to_have_text("Расчёт")
        main = active_calc.bounding_box()
        owner = planned.bounding_box()
        retired = rail.locator('[data-state="superseded"] button')
        side = retired.first.bounding_box()
        assert abs(main["x"]-owner["x"]) <= 1 and owner["y"] < main["y"]
        assert side["x"] > main["x"]+main["width"] and abs(side["y"]-main["y"]) <= 1
        retired.first.click()
        expect(panel).to_contain_text("Шаг не выполнялся")
        expect(panel).not_to_contain_text("В поиске найдены оба значения.")
        expect(panel.locator("details")).to_have_count(0)
        expect(active_calc).to_have_text("Расчёт")
        planned.click()
        expect(panel).to_contain_text("В поиске найдены оба значения.")

        divider = flow.get_by_role("separator",name="Ширина дерева")
        before = rail.bounding_box()["width"]
        handle = divider.bounding_box()
        x, y = handle["x"]+handle["width"]/2, handle["y"]+10
        page.mouse.move(x,y)
        page.mouse.down()
        page.mouse.move(x+48,y,steps=5)
        page.mouse.up()
        assert rail.bounding_box()["width"] > before+35
        divider.focus()
        divider.press("Home")
        expect(divider).to_have_attribute("aria-valuenow","29")
        divider.press("ArrowRight")
        expect(divider).to_have_attribute("aria-valuenow","31")
        divider.press("End")
        expect(divider).to_have_attribute("aria-valuenow","65")
        assert page.evaluate("localStorage.getItem('trace-tree-width')") == "65"

        # A second review changes the next action. Both former routes must remain
        # individually selectable, including a tool later used on the actual path.
        step("tool-2","Расчёт",action="calculate",calculation={"expression":"8 + 7 = 15 км","operands":[]},
             hits=[dict(name="Маршрут.pdf", page=3)])
        rail.get_by_role("button",name="Расчёт",exact=True).filter(has_text="8 + 7").click()
        expect(panel).to_contain_text("8 + 7 = 15 км")
        expect(panel.get_by_text("Данные шага",exact=True)).to_have_count(0)
        expect(panel.locator(".source-link")).to_have_count(0)
        step("plan-3","Оценка результата и план",change="extend",reviews="tool-2",
             finding="Нужна сверка исходной страницы.",remaining=[read,finish])
        step("tool-3","Чтение оригинала",action="read_page")
        finish_button = rail.get_by_role("button", name="Подготовка ответа", exact=True)
        finish_button.evaluate("e=>window.finishNode=e")
        step("plan-4","Оценка результата и план",change="replace",reviews="tool-3",
             remaining=[dict(tool="finish", task="Составить итог с подтверждёнными цитатами")])
        assert finish_button.evaluate("e=>e===window.finishNode")
        step("python","Анализ в Python",action="python_analysis",code="result = sum(values)",
             analysis=dict(unit="км",values=["15"],operands=[dict(ref="S1",value="8",label="Туда"),dict(ref="S2",value="7",label="Обратно")]))
        rail.get_by_role("button",name="Анализ в Python").click()
        panel.get_by_text("Исходные данные",exact=True).click()
        expect(panel).to_contain_text("Туда - 8")
        expect(panel).to_contain_text("Результат 15 км")
        step("tool-4","Проверка ответа",action="finish",verdict="ok")
        expect(rail.get_by_text("Отменённые шаги",exact=True)).to_have_count(2)
        expect(retired).to_have_text(["Чтение оригинала","Поиск в документах"])
        retired.first.click()
        step("answer","Ответ",outcome="verified")
        expect(rail.get_by_role("button",name="Ответ",exact=True)).to_have_count(0)
        page.evaluate("trace=>window.emitEvent({answer:{role:'assistant', content:'Ответ по источнику.',sources:[],trace}})",list(history.values()))
        expect(page.get_by_role("article",name="Ответ",exact=True)).to_be_visible()
        expect(retired.first).to_have_attribute("aria-pressed","true")
        expect(panel).to_contain_text("Шаг не выполнялся")
        expect(flow.locator(".working-ring")).to_have_count(0)
        final = rail.get_by_role("button",name="Ответ",exact=True)
        expect(final).to_have_count(1)
        answer_text = page.get_by_text("Ответ по источнику.", exact=True)
        expect(answer_text).to_have_count(0)
        finish_button.click()
        expect(panel).to_contain_text("Проверка ответа завершена.")
        expect(answer_text).to_have_count(0)
        expect(panel.get_by_text("Инструменты агента",exact=True)).to_have_count(0)
        final.click()
        expect(answer_text).to_be_visible()
        assert planned.evaluate("e=>e===window.firstNode")
        rail.get_by_role("button",name="Чтение оригинала",exact=True).last.click()
        expect(answer_text).to_have_count(0)
        flow.get_by_role("button",name="Ход поиска").click()
        expect(answer_text).to_be_visible()
        flow.get_by_role("button",name="Ход поиска").click()
        page.set_viewport_size(dict(width=390,height=820))
        expect(divider).to_be_hidden()
        assert flow.evaluate("e=>e.scrollWidth <= e.clientWidth + 1")
        browser.close()
        print("Live plan, two retired branches, split and merged search, resizable columns and mobile layout OK")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--url", default="http://127.0.0.1:8504")
    check(args.parse_args().url)
