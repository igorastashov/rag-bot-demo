"""Optional background PDF table enrichment. Original text offsets remain immutable."""
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
import json
import os
import re
import socket
from time import sleep

import pdfplumber
import pypdfium2 as pdfium

from . import passages
from .document_text import DocumentError, _pdfium_lock
from .table_cache import PageCache, document_hash, worker_identity
from .vector_store import add_documents


SOCKET = os.getenv("DOCLING_SOCKET")
page_cache = PageCache()
NUMBER = re.compile(r"^[+−–-]?\d[\d.,%]*$")


def candidate(words):
    """Look for repeated numeric column alignments on several distinct baselines."""
    numbers = [w for w in words if NUMBER.fullmatch(w["text"])]
    if len(numbers) < 6:
        return False
    for edge in ("x0", "x1"):
        columns = {}
        for w in numbers:
            x = round(w[edge]/6)
            columns.setdefault(x, set()).add(round(w["bottom"]/4))
        shared = Counter(y for ys in columns.values() if len(ys) >= 3 for y in ys)
        if sum(n >= 2 for n in shared.values()) >= 3:
            return True
    return False


def recognized_rows(pdf):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(180)
        for attempt in range(16):
            try:
                conn.connect(SOCKET)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if attempt == 15:
                    raise
                sleep(2)
        conn.sendall(str(len(pdf)).encode()+b"\n"+pdf)
        with conn.makefile("rb") as reader:
            response = json.loads(reader.readline(32*1024*1024))
    if "error" in response:
        raise DocumentError(response["error"])
    return response["rows"]


def enrich(sid, doc, progress):
    directory = passages.folder(sid) / doc
    manifest = json.loads((directory / "document.json").read_bytes())
    original = directory / "original"
    passages.ensure(sid, [doc])
    pending = directory / "docling-page.pending"
    count = 0
    digest = document_hash(original)
    with passages.index(sid) as db:
        finished = dict(db.execute("SELECT page,rows FROM docling_pages WHERE doc=?", (doc,)))
    with ExitStack() as resources, pdfplumber.open(original) as pdf:
        source = None
        def close_source():
            with _pdfium_lock:
                source.close()

        total = len(pdf.pages)
        progress("tables", 0, total)
        for n, page in enumerate(pdf.pages, 1):
            if n in finished:
                count += finished[n]
                progress("tables", n, total)
                continue
            staged = json.loads(pending.read_bytes()) if pending.exists() else None
            if staged and staged["page"] == n:
                rows = staged["rows"]
            else:
                generation = worker_identity(SOCKET)
                key = (generation, digest, n)
                rows = page_cache.get(key) if generation is not None else None
                try:
                    if rows is None:
                        rows = []
                        if candidate(page.extract_words()):
                            progress("tables", n-1, total, f"Распознавание таблиц · стр. {n} из {total}")
                            with _pdfium_lock, pdfium.PdfDocument.new() as single:
                                if source is None:
                                    source = pdfium.PdfDocument(original)
                                    resources.callback(close_source)
                                single.import_pages(source, [n-1])
                                output = BytesIO()
                                single.save(output)
                            rows = recognized_rows(output.getvalue())
                        if generation is not None and generation == worker_identity(SOCKET):
                            page_cache.put(key, rows)
                finally:
                    page.close()
                if rows:
                    temp = pending.with_suffix(".writing")
                    temp.write_text(json.dumps({"page":n,"rows":rows}, ensure_ascii=False), encoding="utf-8")
                    temp.replace(pending)
            first = manifest["chunks"] + count
            if rows:
                progress("tables", n-1, total, f"Индексация строк · стр. {n} из {total}")
            for offset in range(0, len(rows), 8):
                batch = rows[offset:offset+8]
                metas = [{"document_id":doc, "original_name":manifest["name"], "session_id":sid,
                          "chunk_index":first+i, "page":n, "table_row":True}
                         for i in range(offset, offset+len(batch))]
                add_documents([r["text"] for r in batch], metas, sid,
                              ids=[f'{sid}:{doc}:{m["chunk_index"]}' for m in metas])
            passages.publish_table_page(sid, doc, n, first, rows)
            pending.unlink(missing_ok=True)
            count += len(rows)
            progress("tables", n, total)
    return {"rows": count}


def row_marks(sid, doc, page, refs):
    marks, seen = [], set()
    with passages.index(sid) as db:
        for seq, anchors in refs:
            row = db.execute("SELECT p.body,t.lines FROM docling_rows t JOIN passages p "
                             "ON p.rowid=t.passage WHERE t.doc=? AND t.page=? AND t.seq=?",
                             (doc,page,seq)).fetchone()
            if row is None:
                continue
            spans = []
            from .citations import _literal
            for quote in anchors:
                try:
                    match = _literal(quote, row["body"])
                except ValueError:
                    continue
                if match:
                    spans.append(match.span())
            for line in json.loads(row["lines"]):
                if anchors and not any(a < line["stop"] and b > line["start"] for a,b in spans):
                    continue
                for cell in line["cells"]:
                    key = tuple(cell["box"])
                    if key not in seen:
                        marks.append({"text":cell["text"], "boxes":[cell["box"]]})
                        seen.add(key)
    return marks


def index_marks(sid, doc, page, seq, channels, matches, search):
    with passages.index(sid) as db:
        rows = db.execute("SELECT seq,lines FROM docling_rows WHERE doc=? AND page=?" +
                          (" AND seq=?" if search else ""),
                          (doc,page,seq) if search else (doc,page)).fetchall()
    groups = {}
    for row in rows:
        for line in json.loads(row["lines"]):
            pos = line["start"]
            for cell in line["cells"]:
                stop = pos + len(cell["text"])
                layer = "index" if not search else None
                if search and "bm25" in channels and any(a < stop and b > pos for a,b in matches):
                    layer = "bm25"
                elif search and "vector" in channels:
                    layer = "vector"
                if layer:
                    groups.setdefault((tuple(cell["box"]),layer), set()).add(row["seq"])
                pos = stop+3
    return {"chunks":[r["seq"] for r in rows], "unplaced":0, "total":len(groups), "mapped":len(groups),
            "marks":[{"boxes":[box], "chunks":sorted(seqs), "layer":layer} for (box,layer),seqs in groups.items()]}
