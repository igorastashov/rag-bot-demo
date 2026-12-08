"""Check graph geometry and source navigation in Chrome against the built UI."""
import itertools
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import expect, sync_playwright


DIST = Path(__file__).resolve().parents[1] / "ui" / "dist"
QUOTE = "Опись подтверждает передачу коллекции в архив."
DOC = {"id": "d" * 64, "name": "Учебная опись.txt", "pages": None}


def graph_fixture(adversarial):
    pairs = []
    if adversarial:
        # A nonplanar graph, parallel / reversed links, a loop and an isolated entity.
        n = 27
        pairs = [(i, j) for i in range(9) for j in range(9, 26)]
        pairs += [(0, 9), (9, 0), (12, 12)]
    else:
        n = 281
        start = 0
        for size in (137, 81, 35, 23, 2, 1, 1, 1):
            for i in range(1, size):
                parent = 0 if size == 137 else i - 1 if size == 35 else (i-1)//2
                pairs.append((start + parent, start + i))
            start += size
        assert len(pairs) == 273 and start == n
    names = [f"Отдел {i:03d} — межрегиональная служба учёта музейных коллекций" for i in range(n)]
    source = {"kind": "graph", "document_id": DOC["id"], "name": DOC["name"], "span": [0, len(QUOTE)],
              "chunk_index": 0, "anchors": [QUOTE]}
    return {"nodes": [{"id": str(i), "label": name} for i, name in enumerate(names)],
            "edges": [{"source": str(a), "target": str(b), "label": f"Передача {i}",
                       "facts": [{"text": QUOTE, "sources": [source]}]} for i, (a, b) in enumerate(pairs)]}


# Capture the text and circles actually drawn by the production network canvas.
CAPTURE = """
window.paint={labels:[],dots:[]};
for (const name of ['clearRect','fillText','beginPath','arc','fill']) {
  const proto=CanvasRenderingContext2D.prototype, original=proto[name];
  proto[name]=function(...args) {
    if (this.canvas.closest('.knowledge-canvas')) {
      const m=this.getTransform();
      if (name==='clearRect') window.paint={labels:[],dots:[]};
      if (name==='fillText' && this.font==='12px system-ui') {
        const [text,x,y]=args;
        window.paint.labels.push({text,x:x-4,y:y-9,w:this.measureText(text).width+8,h:18});
      }
      if (name==='beginPath') this.pendingDot=null;
      if (name==='arc') {
        const [x,y,r]=args;
        this.pendingDot={x:m.a*x+m.e,y:m.d*y+m.f,r:r*m.a};
      }
      if (name==='fill' && this.pendingDot) window.paint.dots.push(this.pendingDot);
    }
    return original.apply(this,args);
  };
}
"""


def verify_paint(page, count, expect_all):
    page.wait_for_function("window.paint.labels.length>0")
    frame = page.evaluate("window.paint")
    labels = frame["labels"]
    assert 0 < len(labels) <= count * 2
    dots = list({(p["x"], p["y"], p["r"]) for p in frame["dots"]})
    if expect_all:
        assert len(dots) == count, (len(dots), count)
    for (x,y,r),(xx,yy,rr) in itertools.combinations(dots, 2):
        assert (x-xx)**2 + (y-yy)**2 >= (r+rr)**2
    for a,b in itertools.combinations(labels, 2):
        assert a["x"]+a["w"]<=b["x"] or b["x"]+b["w"]<=a["x"] or a["y"]+a["h"]<=b["y"] or b["y"]+b["h"]<=a["y"]
    for a in labels:
        for x,y,r in dots:
            dx=max(a["x"]-x,0,x-a["x"]-a["w"])
            dy=max(a["y"]-y,0,y-a["y"]-a["h"])
            assert dx*dx+dy*dy>=r*r
    return labels


def run(browser, graph, viewport):
    page=browser.new_page(viewport=viewport,device_scale_factor=1)
    page.add_init_script(CAPTURE)
    errors=[]
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    state={"id":"test","messages":[],"documents":[DOC],"jobs":[{"id":"job","kind":"graph","current":True,"stage":"ready"}]}
    def serve(route):
        path=unquote(urlsplit(route.request.url).path)
        if not path.startswith("/api/"):
            file=DIST / (path.lstrip("/") or "index.html")
            return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)
        if path.endswith("/workspace"): value={"id":"test"}
        elif path.endswith("/graph"): value={"job_id":"job"}
        elif path.endswith("/result"): value={"graph":graph,"summary":"Граф готов"}
        elif path.endswith("/text"): value={"text":QUOTE,"chunks":[{"seq":0,"page":None,"start":0,"stop":len(QUOTE)}]}
        else: value=state
        return route.fulfill(json=value)
    page.route("http://graph.test/**",serve)
    page.goto("http://graph.test/")
    page.get_by_role("button",name="Граф связей").click()
    dialog=page.get_by_role("dialog",name="Граф связей")
    expect(dialog.locator("canvas")).to_be_visible()
    n=len(graph["nodes"])
    labels=verify_paint(page,n,True)
    original_dots=page.evaluate("window.paint.dots")
    original_radius=min(d["r"] for d in original_dots)
    # Picking a painted label must reveal the full entity name without moving the graph.
    entity=next(label for label in labels if label["text"].startswith("Отдел "))
    dialog.locator("canvas").click(position={"x":entity["x"]+entity["w"]/2,"y":entity["y"]+entity["h"]/2})
    expect(dialog.locator(".relation-facts h3")).to_have_text(re.compile("межрегиональная"))
    centres=lambda ds: sorted((d["x"],d["y"]) for d in ds)
    assert centres(page.evaluate("window.paint.dots"))==centres(original_dots), "node click moved the graph"
    dialog.get_by_role("button",name="Увеличить граф").click()
    page.wait_for_function("before=>window.paint.dots.length && Math.min(...window.paint.dots.map(d=>d.r))>before*1.1",arg=original_radius)
    verify_paint(page,n,False)
    dialog.get_by_role("button",name="Весь граф").click()
    page.wait_for_function("before=>Math.abs(Math.min(...window.paint.dots.map(d=>d.r))-before)<0.001",arg=original_radius)
    # The full set of relations, including parallel links, remains selectable.
    dialog.get_by_role("button",name=re.compile("Список связей")).click()
    items=dialog.locator(".relation-list").first.locator("button")
    expect(items).to_have_count(len(graph["edges"]))
    items.last.click()
    expect(dialog.locator(".relation-caption")).to_have_text(f"Передача {len(graph['edges'])-1}")
    dialog.get_by_role("button",name=re.compile("Учебная опись")).click()
    reader=page.get_by_role("dialog",name="Текст источника")
    expect(reader.locator("mark.current")).to_have_text(QUOTE)
    reader.get_by_role("button",name="Закрыть").click()
    expect(dialog.locator(".relation-facts h3")).to_be_visible()
    assert not errors,errors
    print(f"{viewport['width']} px: {n} nodes, {len(graph['edges'])} edges, {len(labels)} visible labels; original quote opened")
    page.close()


if __name__=="__main__":
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="chrome")
        for hostile,viewport in [(False,{"width":1280,"height":800}),(True,{"width":1280,"height":800}),
                                 (False,{"width":412,"height":800})]:
            run(browser,graph_fixture(hostile),viewport)
        browser.close()
