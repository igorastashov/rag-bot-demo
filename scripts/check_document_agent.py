"""End-to-end checks against public reference pages via the application's normal API."""
import argparse
import re
from pathlib import Path

import requests

EXAMPLES = Path(__file__).resolve().parents[1] / "Примеры"


def run(base, case):
    client = requests.Session()
    sid = client.post(base + "/api/workspace", timeout=30).json()["id"]
    path = base + "/api/sessions/" + sid
    pattern = {"thread": "*19257*.pdf", "groove": "*10549*.pdf", "finance": "*выбранные*.pdf"}[case]
    pdf = next(EXAMPLES.rglob(pattern))
    with pdf.open("rb") as f:
        upload = client.post(path + "/documents", files={"file": (pdf.name, f, "application/pdf")}, timeout=360)
    upload.raise_for_status()
    doc = upload.json()["id"]
    pages = path + "/documents/" + doc + "/pages/"

    def ask(question):
        r = client.post(path + "/messages", json={"question": question, "document_id": doc}, timeout=500)
        r.raise_for_status()
        answer = r.json()
        print(question, "\n", answer["content"], flush=True)
        cited = {int(n) for n in re.findall(r"#source-(\d+)", answer["content"])}
        return answer, [answer["sources"][n-1] for n in cited]

    def marked(refs, page, require_vision=True):
        assert any(r["page"] == page and (not require_vision or r.get("kind") == "page")
                   for r in refs), "Missing citation to the requested page"
        url = pages + str(page)
        anchors = [a for r in refs if r["page"] == page for a in r.get("anchors", [])]
        assert anchors
        boxes = client.post(url + "/marks", json={"anchors": anchors}, timeout=60).json()["marks"]
        assert boxes and all(0 <= v <= 1 for g in boxes for b in g["boxes"] for v in b)
        assert client.get(url + "/image", timeout=30).content[:2] == b"\xff\xd8"
        assert requests.get(url + "/image", timeout=10).status_code == 404
        print("PDF", page, "·", [g["text"] for g in boxes], flush=True)

    if case == "thread":
        a, refs = ask("Каким сверлом сверлить под М12×1,75 по рекомендуемому приложению ГОСТ? Покажи строку таблицы.")
        assert re.search(r"10[,.]2", a["content"])
        marked(refs, 9)
        a, refs = ask("А мелкий шаг 1,5?")
        assert re.search(r"10[,.]5", a["content"]) and re.search(r"[МM]12", a["content"], re.I)
        scope = next(s["detail"] for s in a["trace"] if s["id"] == "dialogue")
        assert re.search(r"[МM]\s*12", scope, re.I) and re.search(r"1[,.]5", scope)
        assert not re.search(r"(?:[МM]|\bd\s*=\s*)(?:10|14|16)\b", a["content"], re.I)
        marked(refs, 9, require_vision=False)
        assert len(client.get(path, timeout=30).json()["messages"]) == 4
        fresh = client.post(base + "/api/sessions", timeout=30).json()["id"]
        assert client.get(base + "/api/sessions/" + fresh, timeout=30).json()["messages"] == []
    elif case == "groove":
        a, refs = ask("Для внутренней резьбы М16×2 покажи чертёж и таблицу. Как обозначен диаметр проточки, чему он равен и какова ширина нормальной проточки типа 1?")
        assert re.search(r"(?<!\d)17(?!\d)", a["content"]) and re.search(r"(?<!\d)8[,.]0|8\s*мм", a["content"])
        assert {6, 8}.issubset({r["page"] for r in refs})
        marked(refs, 8)
    else:
        a, refs = ask("По диаграмме на странице 2 PDF каков суммарный вклад Телекома и Финтеха в рост выручки, в млрд руб.?")
        assert any(s.get("calculation", {}).get("value") == "68.6" for s in a["trace"])
        assert re.search(r"68[,.]6", a["content"])
        marked(refs, 2)
        a, _ = ask("Сколько дивидендов до налогов на 120 акций по решению 2024 года по итогам 2023 года? Посчитай.")
        assert any(s.get("calculation", {}).get("value") == "4200" for s in a["trace"])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("case", choices=["thread", "groove", "finance"])
    args.add_argument("--url", default="http://127.0.0.1:8504")
    opts = args.parse_args()
    run(opts.url.rstrip("/"), opts.case)
