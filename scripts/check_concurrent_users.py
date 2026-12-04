"""Exercise upload, streaming answers and background graphs with independent cookie jars."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import median
from threading import Barrier, BrokenBarrierError, Event
from time import monotonic, sleep
from uuid import uuid4

import requests


QUESTION = "Какой код регистрации указан в журнале? Приведи код целиком со ссылкой на документ."


def fixture(marker, kind):
    sections = [
        ["Регистрация", f"Код регистрации смены: {marker}.",
         "Диспетчер Анна передала журнал станции Кедр мастеру Ивану.",
         "Мастер Иван принял журнал регистрации."],
        ["Осмотр", "Инженер Елена осмотрела насос станции Кедр.",
         "Результаты осмотра Елена передала диспетчеру Анне."],
        ["Закрытие смены", "Архивариус Ольга приняла журнал от мастера Ивана.",
         "Журнал станции Кедр хранится в архиве Север."],
    ]
    if kind == "txt":
        return "\n\n".join("\n".join(s) for s in sections).encode()
    buf = BytesIO()
    if kind == "docx":
        from docx import Document
        doc = Document()
        for i, section in enumerate(sections):
            if i:
                doc.add_page_break()
            doc.add_heading(section[0], level=1)
            for line in section[1:]:
                doc.add_paragraph(line)
        doc.save(buf)
    else:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen.canvas import Canvas
        fonts = (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"/"arial.ttf",
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                 Path("/System/Library/Fonts/Supplemental/Arial.ttf"))
        font = next((p for p in fonts if p.is_file()), None)
        if not font:
            raise RuntimeError("Для тестового PDF нужен Arial или DejaVu Sans")
        if "LoadTest" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("LoadTest", str(font)))
        pdf = Canvas(buf)
        for section in sections:
            pdf.setFont("LoadTest", 12)
            for line_no, line in enumerate(section):
                pdf.drawString(40, 760-24*line_no, line)
            pdf.showPage()
        pdf.save()
    return buf.getvalue()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def response_json(response):
    response.raise_for_status()
    return response.json()


def client(cookies=None):
    s = requests.Session()
    s.trust_env = False
    if cookies is not None:
        s.cookies.update(cookies)
    return s


def check_scope(data, markers, own, document):
    content = json.dumps(data, ensure_ascii=False).casefold()
    require(not any(m.casefold() in content for m in markers if m != own), "foreign control value")
    pending = [data]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if item.get("document_id"):
                require(item["document_id"] == document, "foreign document reference")
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def poll(session, url, job, start, timeout, row, phase):
    while monotonic() - start < timeout:
        activity = response_json(session.get(url + "/activity", timeout=30))
        found = next(j for j in activity["jobs"] if j["id"] == job)
        if found["stage"] != "queued":
            row.setdefault(phase + "_first_active_s", round(monotonic() - start, 2))
        require(found["stage"] != "error", f'{phase}: {found["detail"]}')
        if found["stage"] == "ready":
            row[phase + "_ready_s"] = round(monotonic() - start, 2)
            return response_json(session.get(f"{url}/jobs/{job}/result", timeout=30))
        sleep(1)
    raise TimeoutError(phase + " deadline")


def graph(cookies, url, job, start, timeout, row, markers, own, doc):
    with client(cookies) as session:
        data = poll(session, url, job, start, timeout, row, "graph")
        check_scope(data, markers, own, doc)
        graph_data = data.get("graph") or {}
        edges = graph_data.get("edges") or []
        require(graph_data.get("nodes") and edges, "empty graph")
        sources = [s for e in edges for f in e.get("facts", []) for s in f.get("sources", [])]
        require(any(s.get("document_id") == doc for s in sources), "graph has no evidence in this document")
        row.update(graph_ok=True, graph_nodes=len(graph_data["nodes"]), graph_edges=len(edges))


def answer(session, url, timeout, row, markers, own, doc):
    start = monotonic()
    result = None
    with session.post(url + "/messages?stream=true", json={"question": QUESTION}, stream=True,
                      timeout=(15, timeout)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=256):
            if not line:
                continue
            event = json.loads(line)
            require("error" not in event, event.get("error"))
            if "step" in event:
                row.setdefault("answer_first_step_s", round(monotonic() - start, 2))
            if "answer" in event:
                result = event["answer"]
    row["answer_ready_s"] = round(monotonic() - start, 2)
    require(result, "no final stream event")
    check_scope(result, markers, own, doc)
    require(own.casefold() in result["content"].casefold(), "wrong or missing answer code")
    require(result["trace"][-1].get("outcome") == "verified", "unverified final answer")
    citations = result.get("citations", [])
    require(any(own.casefold() in c["quote"].casefold() for c in citations), "code has no quote")
    for citation in citations:
        src = result["sources"][citation["source"] - 1]
        require(citation["doc_id"] == doc and src["document_id"] == doc, "wrong citation document")
        require(src[citation["field"]][citation["start"]:citation["stop"]] == citation["quote"], "quote offset mismatch")
    snapshot = response_json(session.get(url, timeout=30))
    require([d["id"] for d in snapshot["documents"]] == [doc], "unexpected document list")
    require(len(snapshot["messages"]) == 2 and snapshot["messages"][-1] == result, "history mismatch")
    check_scope(snapshot, markers, own, doc)
    row["answer_ok"] = True


def user(base, index, markers, kind, body, upload_gate, action_gate, watch, timeout):
    row = {"user": index + 1, "format":kind, "errors": {}}
    marker = markers[index]
    name = "Журнал смены." + kind
    expected = sha256(name.encode() + b"\0" + body).hexdigest()
    phase = "session"
    future = None
    try:
        with client() as session:
            sid = response_json(session.post(base + "/api/workspace", timeout=30))["id"]
            url = base + "/api/sessions/" + sid
            require(not response_json(session.get(url, timeout=30))["documents"], "workspace not empty")
            phase = "upload"
            upload_gate.wait(timeout=60)
            start = monotonic()
            job = response_json(session.post(url + "/documents?background=true",
                files={"file": (name, body)}, timeout=60))["job_id"]
            row["upload_accepted_s"] = round(monotonic() - start, 2)
            doc = poll(session, url, job, start, timeout, row, "index")
            require(doc["id"] == expected, "wrong indexed document")
            extracted = response_json(session.get(url + "/documents/" + expected + "/text", timeout=30))
            require(marker in extracted["text"], "control value missing after indexing")
            check_scope(extracted, markers, marker, expected)
            row.update(upload_ok=True, bytes=len(body), pages=doc.get("pages"), chunks=doc["chunks"])
            phase = "actions"
            try:
                action_gate.wait(timeout=timeout)
            except BrokenBarrierError:
                # Another upload failed. Users with ready documents can still exercise both tools.
                pass
            started = monotonic()
            try:
                job = response_json(session.post(url + "/graph?background=true", timeout=60))["job_id"]
                row["graph_accepted_s"] = round(monotonic() - started, 2)
                future = watch.submit(graph, session.cookies.copy(), url, job, started, timeout,
                                      row, markers, marker, expected)
            except Exception as exc:
                row["errors"]["graph"] = str(exc)
            phase = "answer"
            answer(session, url, timeout, row, markers, marker, expected)
    except Exception as exc:
        row["errors"][phase] = str(exc) or type(exc).__name__
        if phase in ("session", "upload"):
            upload_gate.abort()
            action_gate.abort()
    if future is not None:
        try:
            future.result()
        except Exception as exc:
            row["errors"]["graph"] = str(exc) or type(exc).__name__
    return row


def monitor_health(base, stop):
    elapsed, failures = [], 0
    with client() as session:
        while not stop.is_set():
            start = monotonic()
            try:
                status = response_json(session.get(base + "/api/health", timeout=8))
                require(status.get("status") == "ok", "health unavailable")
                elapsed.append(round(1000 * (monotonic() - start), 1))
            except (ValueError, requests.RequestException):
                failures += 1
            stop.wait(3)
    return {"ok":len(elapsed), "failed":failures, "p95_ms":sorted(elapsed)[math.ceil(.95*len(elapsed))-1] if elapsed else None}


def run(base, users, timeout, formats):
    markers = ["REG-" + uuid4().hex[:12].upper() for _ in range(users)]
    inputs = [(formats[i % len(formats)], fixture(m, formats[i % len(formats)])) for i,m in enumerate(markers)]
    upload_gate, action_gate = Barrier(users), Barrier(users)
    started = monotonic()
    rows = []
    stop = Event()
    with ThreadPoolExecutor(users+1) as watch, ThreadPoolExecutor(users) as workers:
        health = watch.submit(monitor_health, base, stop)
        try:
            tasks = [workers.submit(user, base, i, markers, kind, body, upload_gate, action_gate, watch, timeout)
                     for i,(kind,body) in enumerate(inputs)]
            for done in as_completed(tasks):
                row = done.result()
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        finally:
            stop.set()
    phases = {name:sum(bool(row.get(name + "_ok")) for row in rows) for name in ("upload","answer","graph")}
    timings = {}
    for key in ("upload_accepted_s","index_ready_s","answer_first_step_s","answer_ready_s","graph_ready_s"):
        values = sorted(r[key] for r in rows if key in r)
        if values:
            timings[key] = {"n":len(values), "median":round(median(values), 2),
                            "p95":values[math.ceil(.95 * len(values)) - 1], "max":values[-1]}
    return {"target":base, "users":users, "elapsed_s":round(monotonic()-started, 2),
            "passed":phases, "timings":timings, "health":health.result(), "results":sorted(rows, key=lambda row:row["user"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--users", type=int, choices=range(1,21), default=20)
    parser.add_argument("--formats", nargs="+", choices=("pdf","docx","txt"), default=("pdf","docx","txt"))
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds allowed for each user's job")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run(args.url.rstrip("/"), args.users, args.timeout, args.formats)
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "results"}, ensure_ascii=False), flush=True)
    raise SystemExit(bool(report["health"]["failed"] or any(row["errors"] for row in report["results"])))
