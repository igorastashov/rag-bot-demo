"""Exercise the document library, live plan, offline chart and restored trace in Chrome."""
import argparse
import base64
from io import BytesIO
from pathlib import Path
import re

from PIL import Image
from playwright.sync_api import expect, sync_playwright


def check(url):
    pdf = next((Path(__file__).resolve().parents[1] / "Примеры" / "Отчёты").glob("*выбранные*.pdf"))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        ctx = browser.new_context(base_url=url)
        page = ctx.new_page()
        page.add_init_script("""{
            window.pythonPhases = [];
            new MutationObserver(() => {
                const label = document.querySelector('.python-run small')?.textContent;
                if (label && label !== window.pythonPhases.at(-1)) window.pythonPhases.push(label);
            }).observe(document, {subtree:true, childList:true, characterData:true});
        }""")
        page.goto("/")
        page.locator('input[type="file"]').set_input_files(str(pdf))
        opener = page.get_by_role("button", name=pdf.name, exact=True)
        expect(opener).to_be_visible(timeout=300_000)
        opener.click()
        dialog = page.get_by_role("dialog", name="Текст источника")
        expect(dialog.get_by_role("img", name=re.compile("стр. 1"))).to_be_visible()
        dialog.get_by_role("button", name="Следующая страница").click()
        expect(dialog.get_by_role("img", name=re.compile("стр. 2"))).to_be_visible()
        sheet = dialog.locator(".page-sheet")
        page.wait_for_function("document.querySelector('.page-sheet img')?.naturalWidth > 0")
        width = sheet.bounding_box()["width"]
        view = dialog.locator(".page-reader")
        rect = view.bounding_box()
        x, y = rect["x"] + rect["width"]*.45, rect["y"] + rect["height"]*.45
        point = lambda: sheet.evaluate("(s,[x,y])=>{const b=s.getBoundingClientRect();return [(x-b.left)/b.width,(y-b.top)/b.height]}", [x,y])
        before = point()
        page.mouse.move(x,y)
        page.keyboard.down("Control")
        page.mouse.wheel(0,-180)
        page.keyboard.up("Control")
        page.wait_for_function("document.querySelector('.page-sheet').getBoundingClientRect().width > 1.1 * " + str(width))
        assert max(abs(a-b) for a,b in zip(before,point())) < .009
        dialog.get_by_role("button", name="Уменьшить масштаб").click()
        dialog.get_by_role("button", name="Вернуть ширину страницы").click()
        assert abs(sheet.bounding_box()["width"]-width) < 2
        page.mouse.move(x,y)
        page.keyboard.down("Control")
        page.mouse.wheel(0,120)
        page.keyboard.up("Control")
        page.wait_for_function("document.querySelector('.page-sheet').getBoundingClientRect().width < .95 * " + str(width))
        smaller = sheet.bounding_box()["width"]
        dialog.get_by_role("button", name="Увеличить масштаб").click()
        assert sheet.bounding_box()["width"] > smaller
        dialog.get_by_role("button", name="Вернуть ширину страницы").click()
        view.evaluate("el => { el.scrollTop = 0 }")
        page.mouse.move(x,y)
        page.mouse.wheel(0,180)
        page.wait_for_function("document.querySelector('.page-reader').scrollTop > 0")
        assert abs(sheet.bounding_box()["width"]-width) < 2
        assert not dialog.locator("mark").count()
        dialog.get_by_role("button", name="Закрыть").click()
        page.get_by_role("textbox", name="Вопрос").fill(
            "По странице 2 PDF построй столбчатый график вклада Телекома и Финтеха в рост выручки МТС. "
            "Покажи оба значения в млрд руб. и источник.")
        page.get_by_role("button", name="Спросить").click()
        live = page.get_by_role("region", name="Ход поиска")
        expect(live).to_be_visible(timeout=30_000)
        expect(live.locator(".flow-goal")).to_be_visible(timeout=190_000)
        article = page.get_by_role("article", name="Ответ", exact=True).last
        expect(article).to_be_visible(timeout=500_000)
        sid = page.evaluate("sessionStorage.getItem('drop-rag-session')")
        path = "/api/sessions/" + sid
        saved = ctx.request.get(path).json()
        answer = saved["messages"][-1]
        steps = answer["trace"]
        print("Answer:", answer["content"], flush=True)
        print([(s["id"], s.get("action"), s.get("verdict"), s.get("change"), s["detail"][:140])
               for s in steps if s["id"].startswith(("tool-", "plan-"))], flush=True)
        plans = [s for s in steps if s.get("remaining")]
        assert plans[0]["goal"] and plans[0]["verdict"] == "initial"
        assert all(p["reviews"] and p["finding"] for p in plans[1:])
        assert steps[-1]["outcome"] == "verified"
        analysis = next(s["analysis"] for s in steps if s.get("analysis", {}).get("png"))
        image = Image.open(BytesIO(base64.b64decode(analysis["png"])))
        assert image.format == "PNG" and image.width > 400
        assert sorted(map(float,analysis["values"])) == [31.1,37.5] and all(p["ref"].startswith("S") for p in analysis["operands"])
        phases = page.evaluate("window.pythonPhases")
        assert "Код передан в песочницу" in phases, phases
        print("Python in browser:", phases, flush=True)
        page.reload()
        expect(article.locator("figure img")).to_be_visible()
        figure = article.locator("figure").first
        figure.get_by_text("Значения и источники", exact=True).click()
        figure.get_by_role("row").filter(has_text="Финтех").get_by_role("button").first.click()
        expect(dialog.get_by_role("img", name=re.compile("стр. 2"))).to_be_visible()
        dialog.get_by_role("button", name="Закрыть").click()
        expect(article.get_by_role("button", name="Ход поиска")).to_have_attribute("aria-expanded","true")
        rail = article.get_by_role("navigation", name="Выполненные шаги")
        rail.get_by_role("button", name="Анализ в Python").first.click()
        expect(article.locator(".flow-panel pre")).to_contain_text("values")
        article.get_by_text("Исходные данные", exact=True).click()
        expect(article.locator(".flow-panel")).to_contain_text("Выполнено в песочнице")
        rail.get_by_role("button", name="Составление плана").click()
        expect(article.locator(".flow-panel ol").first).to_be_visible()
        expect(article.get_by_text("История плана", exact=True)).to_have_count(0)
        print("Original, saved plan, verification, Python figure and input rows OK", flush=True)

        # Saved readings can predate table Markdown. Exercise the exact old layout.
        ref = dict(next(s for s in answer["sources"] if s.get("kind") == "page"), number=1,
                   visual="**Заголовок столбцов:** Номинальный диаметр $d$ | Шаг резьбы $P$ | Диаметр сверла\n"
                          "**Единицы измерения:** мм\n\n**Строка данных:**\n12 | 1,5 | 10,50")
        saved["messages"] = [dict(answer,content="[1](#source-1)",sources=[ref],trace=[])]
        page.route("**" + path, lambda route: route.fulfill(json=saved))
        page.reload()
        page.get_by_role("button", name="[1]", exact=True).first.click()
        dialog.get_by_text(re.compile("Что прочитала модель")).click()
        expect(dialog.get_by_role("cell",name="10,50")).to_be_visible()
        assert dialog.locator(".katex").count() == 2
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8504")
    check(parser.parse_args().url.rstrip("/"))
