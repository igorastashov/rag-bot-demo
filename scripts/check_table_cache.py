"""Check cross-session table reuse and invalidation. Use --worker with a private Docling socket."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import pypdfium2 as pdfium

from app import passages, structured_tables as tables
from app.table_cache import PageCache


def sample_pdf():
    fixture = Path(__file__).parent / "fixtures" / "docling-lab-tables.pdf"
    with pdfium.PdfDocument(fixture) as source, pdfium.PdfDocument.new() as sample:
        # Two matrices with the same glyphs; a narrative page has no numeric grid.
        sample.import_pages(source, [0, 2, 0])
        stream = BytesIO()
        sample.save(stream)
    return stream.getvalue()


def fake_rows(page):
    return [{"text": "level 17.40", "lines": [{"start": 0, "stop": 11, "cells": [
        {"text": "17.40", "box": [0.1, 0.1, 0.2, 0.2]}]}]}]


def run(root, socket_path, real):
    original = sample_pdf()
    by_session = {}
    def capture(texts, metadata, sid, ids):
        assert all(m["session_id"] == sid and i.startswith(sid + ":") for m, i in zip(metadata, ids))
        by_session.setdefault(sid, []).extend(metadata)

    def check(sid, name, body):
        doc = sha256(name.encode() + b"\x00" + body).hexdigest()
        path = passages.folder(sid) / doc
        path.mkdir(parents=True, exist_ok=True)
        (path / "original").write_bytes(body)
        (path / "document.json").write_text(json.dumps({"name": name, "chunks": 1}))
        passages.publish(sid, doc, [])
        events = []
        started = perf_counter()
        result = tables.enrich(sid, doc, lambda *args: events.append(args))
        elapsed = perf_counter() - started
        assert result["rows"] > 0 and all(m["original_name"] == name for m in by_session[sid])
        with passages.index(sid) as db:
            assert {r[0] for r in db.execute("SELECT DISTINCT doc FROM docling_pages")} == {doc}
            assert [r[0] for r in db.execute("SELECT rows FROM docling_pages ORDER BY page")][1] == 0
            rows = [tuple(r) for r in db.execute(
                "SELECT t.page,t.seq,p.body,t.lines FROM docling_rows t JOIN passages p ON p.rowid=t.passage "
                "ORDER BY t.seq")]
        assert len(rows) == result["rows"]
        return rows, elapsed, events

    convert = tables.recognized_rows if real else fake_rows
    with (
        patch.object(tables, "SOCKET", str(socket_path)), patch.object(tables, "page_cache", PageCache()),
        patch.object(passages, "folder", lambda sid: root / sid), patch.object(tables, "add_documents", capture),
        patch.object(tables, "recognized_rows", wraps=convert) as parser,
    ):
        a, cold, _ = check("a", "first.pdf", original)
        assert parser.call_count == 2
        b, warm, events = check("b", "renamed.pdf", original)
        assert a == b and parser.call_count == 2
        assert not any(len(e) > 3 and "Распознавание" in e[3] for e in events)
        if real:
            assert any("CEDAR" in r[2] and "17.40" in r[2] for r in b)
        # Change only the uploaded bytes. Never reuse by name or visually similar text.
        altered = original + b"\n% independent export\n"
        parser.side_effect = RuntimeError("transient conversion failure")
        try:
            check("c", "first.pdf", altered)
        except RuntimeError as exc:
            assert str(exc) == "transient conversion failure"
        else:
            raise AssertionError("An unprocessed document was served from the cache")
        parser.side_effect = fake_rows
        check("c", "first.pdf", altered)
        assert parser.call_count == 5, "Failed conversions must be retried"
        # Simulate rebinding the worker socket. The old converter's rows become unreachable.
        with patch.object(tables, "worker_identity", return_value=(1000, 1001, 1002)):
            check("d", "first.pdf", original)
            assert parser.call_count == 7
    print(f"pages=3 grounded_rows={len(b)} cold_seconds={cold:.3f} warm_seconds={warm:.3f} "
          f"cold_conversions=2 warm_conversions=0 real_docling={real} embeddings=stub")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help="Unix socket of a disposable Docling worker")
    args = parser.parse_args()
    cache = PageCache(max_bytes=5, max_pages=2)
    for key in [1, 2, 3]:
        cache.put(key, [])
    assert cache.get(1) is None and cache.get(3) == [] and cache.size == 4
    cache.put(4, ["a large value"])
    assert cache.get(4) is None
    with TemporaryDirectory() as temp:
        root = Path(temp)
        marker = root / "worker"
        marker.touch()
        run(root, args.worker or marker, bool(args.worker))
