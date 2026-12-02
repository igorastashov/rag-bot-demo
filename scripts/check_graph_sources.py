"""Exercise the full graph, then follow a relation quote into a generated two-page PDF."""
import argparse
import re

from playwright.sync_api import expect, sync_playwright


def check(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        context = browser.new_context(base_url=url)
        page = context.new_page()
        page.set_content('<meta charset="utf-8"><p style="break-after:page">Протокол заседания совета.</p>'
                         '<p>Инженер Анна Лебедева руководит проектом «Маяк».</p>'
                         '<p>Проект «Маяк» финансирует завод «Рассвет».</p>')
        pdf = page.pdf(format="A4")
        page.goto("/")
        page.locator('input[type="file"]').set_input_files(
            {"name":"Протокол.pdf","mimeType":"application/pdf","buffer":pdf})
        expect(page.get_by_role("button",name="Протокол.pdf")).to_be_visible(timeout=240_000)
        sid = page.evaluate("sessionStorage.getItem('drop-rag-session')")
        with page.expect_response("**/graph?background=true") as post:
            page.get_by_role("button",name="Граф связей").click()
        jid = post.value.json()["job_id"]
        graph = page.get_by_role("dialog",name="Граф связей")
        expect(graph.locator("canvas")).to_be_visible(timeout=480_000)
        data = context.request.get(f"/api/sessions/{sid}/jobs/{jid}/result").json()["graph"]
        assert len(data["nodes"]) >= 3 and len(data["edges"]) >= 2
        assert graph.bounding_box()["height"] > page.viewport_size["height"] * .92
        graph.get_by_role("button",name=re.compile("Список связей")).click()
        expect(graph.locator(".relation-list button")).to_have_count(len(data["edges"]))
        n, ref = next((n,s) for n,e in enumerate(data["edges"]) for f in e["facts"] for s in f["sources"]
                      if s["page"]==2 and "Маяк" in s["anchors"][0])
        graph.locator(".relation-list button").nth(n).click()
        graph.locator(".graph-citation").filter(has_text=ref["anchors"][0]).first.click()
        reader = page.get_by_role("dialog",name="Текст источника")
        expect(reader.get_by_role("img",name=re.compile("стр. 2"))).to_be_visible()
        expect(reader.locator("mark.current").first).to_be_visible()
        assert "Маяк" in reader.locator("mark.current").first.get_attribute("aria-label")
        reader.get_by_role("button",name="Закрыть").click()
        expect(graph.locator(".relation-facts h3")).to_be_visible()
        print(f'{len(data["nodes"])} nodes, {len(data["edges"])} relations, original PDF page 2 and quote verified', flush=True)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8504")
    check(parser.parse_args().url)
