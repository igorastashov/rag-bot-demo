"""Expand selected PDF passages to bounded, deduplicated page text after ranking."""
from . import passages


PAGE_CHARS = 8000


def _page_bounds(document):
    bounds = {}
    for row in document["chunks"]:
        bounds.setdefault(row["page"], []).append(row)
    pages = {}
    for page, rows in bounds.items():
        if page is None or any(not 0 <= r["start"] < r["stop"] <= len(document["text"]) for r in rows):
            continue
        start, stop = min(r["start"] for r in rows), max(r["stop"] for r in rows)
        if stop - start <= PAGE_CHARS:
            pages[page] = start, stop
    return pages


def _combine_search(target, ref):
    incoming = ref.get("search") or {}
    combined = target.setdefault("search", {"channels": [], "matches": [], "spans": []})
    for field in ("channels", "matches", "spans"):
        for item in incoming.get(field, []):
            if item not in combined[field]:
                combined[field].append(item)
    if incoming.get("origins"):
        combined.setdefault("origins", []).extend({**origin, "chunk_index": ref["chunk_index"]}
                                                 for origin in incoming["origins"])
    span = ref.get("span")
    if span and "vector" in incoming.get("channels", []):
        interval = {"start": span[0], "stop": span[1]}
        if interval not in combined["spans"]:
            combined["spans"].append(interval)


def expand_pages(sid, selected):
    documents, grouped, results = {}, {}, []
    for ref, body in selected:
        page, doc = ref.get("page"), ref["document_id"]
        if page is None or not ref.get("span"):
            results.append((ref, body))
            continue
        if doc not in documents:
            document = passages.read_document(sid, doc)
            documents[doc] = document["text"], _page_bounds(document)
        text, bounds = documents[doc]
        if page not in bounds:
            results.append((ref, body))
            continue
        if (doc, page) not in grouped:
            start, stop = bounds[page]
            parent = {**ref, "context_kind": "page_text", "context_span": [start, stop], "context_chunks": []}
            parent.pop("search", None)
            grouped[doc, page] = parent
            results.append((parent, text[start:stop]))
        parent = grouped[doc, page]
        parent["context_chunks"].append(ref["chunk_index"])
        _combine_search(parent, ref)
    return results
