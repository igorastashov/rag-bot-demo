"""Exercise saved citations and printed table cells in the built React reader."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def check():
    dist = Path(__file__).resolve().parents[1] / "ui/dist"
    assert (dist / "index.html").is_file(), "Build ui first."
    text = "Первый рейс принят. Второй рейс отложен."
    quote = "Первый рейс принят."
    other = "Второй рейс отложен."
    row = "Груз | 7 | 17"
    figure = {"text":"Груз", "boxes":[[.05,.1,.15,.13]]}
    doc = {"id":"ledger","name":"Аэродром.pdf","pages":1,"chunks":1}
    common = {"document_id":doc["id"], "name":doc["name"], "page":1}
    sources = [{**common,"number":1,"kind":"search","text":text,"chunk_index":0,"span":[0,len(text)],
                "anchors":[other]},
               {**common,"number":2,"kind":"page","region":"full","region_label":"сравнение столбцов",
                "table":row,"anchors":[row,other],"evidence_marks":[figure]}]
    citations = [{"source":1,"doc_id":"ledger","page":1,"field":"text","quote":quote,"start":0,"stop":len(quote)},
                 {"source":2,"doc_id":"ledger","page":1,"field":"table","quote":row,"start":0,"stop":len(row)},
                 {"source":2,"doc_id":"ledger","page":1,"field":"layout","quote":other,"start":0,"stop":len(other)}]
    state = {"id":"holdout","documents":[doc],"jobs":[],
             "messages":[{"role":"assistant","content":"Рейс [1](#source-1). Груз [2](#source-2).",
                          "sources":sources,"citations":citations,"trace":[]}]}
    requests = []

    def api(route):
        path = route.request.url
        if path.endswith("/workspace"):
            return route.fulfill(json={"id":state["id"]})
        if path.endswith("/image"):
            return route.fulfill(content_type="image/svg+xml", body='<svg xmlns="http://www.w3.org/2000/svg" width="500" height="500"/>')
        if path.endswith("/text"):
            return route.fulfill(json={"text":text,"chunks":[{"page":1,"seq":0,"start":0,"stop":len(text)}]})
        if path.endswith("/marks"):
            body = route.request.post_data_json
            requests.append(body)
            return route.fulfill(json={"mode":"quotes","marks":[{"text":q,"boxes":[[.1,.2,.3,.22]]} for q in body["anchors"]]})
        return route.fulfill(json=state)

    server = ThreadingHTTPServer(("127.0.0.1",0), partial(SimpleHTTPRequestHandler, directory=dist))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            with pw.chromium.launch(channel="chrome") as browser:
                page = browser.new_page()
                page.route("**/api/**", api)
                page.goto(f"http://127.0.0.1:{server.server_port}/")
                page.get_by_role("button", name="[1]", exact=True).click()
                reader = page.get_by_role("dialog")
                expect(reader.locator(".paper-mark")).to_have_count(1)
                assert requests[-1]["anchors"] == [quote] and requests[-1]["quote_spans"] == [[0,len(quote)]]
                expect(reader.locator(".paper-mark")).to_have_attribute("aria-label", quote)
                reader.get_by_role("button",name="Извлечённый текст").click()
                expect(reader.locator("mark.current")).to_have_text(quote)
                reader.get_by_role("button",name="Закрыть").click()
                page.get_by_role("button", name="[2]", exact=True).click()
                expect(reader.locator(".paper-mark")).to_have_count(2)
                assert requests[-1]["anchors"] == [other]
                expect(reader.locator(".paper-mark").first).to_have_attribute("aria-label",figure["text"])
                expect(reader.locator(".paper-mark").last).to_have_attribute("aria-label",other)
        print("Each inline reference opens only its cited passages and verified table cells, including on shared pages.")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    check()
