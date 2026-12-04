"""Check page-level context and mixed scan extraction independently of a model."""
from unittest.mock import patch

from app.document_text import _page_ocr, scan_with_caption
from app.search_context import expand_pages


def hit(doc, seq, span, channel, page=1):
    return ({"document_id": doc, "page": page, "chunk_index": seq, "span": span,
             "search": {"channels": [channel], "matches": [
                 {"start": span[0], "stop": span[0]+1, "term": "x"}
             ] if channel == "bm25" else []}}, "passage")


def run():
    docs = {"a": {"text": "A B C D E F Q",
                  "chunks": [{"seq": 0, "page": 1, "start": 0, "stop": 5},
                             {"seq": 1, "page": 1, "start": 4, "stop": 11},
                             {"seq": 2, "page": 2, "start": 12, "stop": 13}]},
            "b": {"text": "other page", "chunks": [{"seq": 0, "page": 1, "start": 0, "stop": 10}]},
            "long": {"text": "z"*8500, "chunks": [{"seq": 0, "page": 1, "start": 0, "stop": 8500}]}}
    long = hit("long", 0, [0, 1000], "vector")
    raw = hit("txt", 0, [0, 100], "vector", None)
    selected = [hit("a", 1, [4, 11], "bm25"), hit("b", 0, [0, 10], "vector"),
                hit("a", 0, [0, 5], "vector"), long, raw]
    with patch("app.passages.read_document", side_effect=lambda sid, doc: docs[doc]) as read:
        grouped = expand_pages("test", selected)
        assert read.call_count == 3
    assert [s[1] for s in grouped] == ["A B C D E F", "other page", "passage", "passage"]
    parent = grouped[0][0]
    assert parent["context_chunks"] == [1, 0] and parent["context_span"] == [0, 11]
    assert parent["search"]["spans"] == [{"start": 0, "stop": 5}]
    assert parent["search"]["matches"][0]["start"] == 4
    assert grouped[2:] == [long, raw]
    assert scan_with_caption("page 2", 100, 100, [(0, 0, 90, 90)])
    assert not scan_with_caption("text", 100, 100, [(0, 0, 10, 10)])
    with patch("app.document_text._ocr_image", return_value="PAGE 2\nTable: 123"):
        assert _page_ocr("Page 2", b"image") == "Page 2\nTable: 123"
    print("Page context, independent highlights, scan with native caption OK")


if __name__ == "__main__":
    run()
