"""Per-session lexical index and offsets into the exact stored extraction."""
from contextlib import closing, contextmanager
from pathlib import Path
import re
import sqlite3

from .config import get_settings


def folder(sid):
    return get_settings().pdf_storage_root.parent / "documents" / sid


@contextmanager
def index(sid):
    base = folder(sid)
    base.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(base / "passages.sqlite3", timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
            body, doc UNINDEXED, seq UNINDEXED, page UNINDEXED, start UNINDEXED, stop UNINDEXED)""")
        db.execute("CREATE TABLE IF NOT EXISTS indexed(doc TEXT PRIMARY KEY)")
        with db:
            yield db


def publish(sid, doc, rows):
    with index(sid) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM indexed WHERE doc=?", (doc,)).fetchone():
            return
        db.executemany("INSERT INTO passages(body,doc,seq,page,start,stop) VALUES(?,?,?,?,?,?)", rows)
        db.execute("INSERT INTO indexed VALUES(?)", (doc,))


def ensure(sid, documents):
    """Import older Chroma chunks once, preserving their exact text and numbering."""
    from .vector_store import get_collection

    with index(sid) as db:
        known = {r[0] for r in db.execute("SELECT doc FROM indexed")}
    for doc in documents:
        if doc in known:
            continue
        source = (folder(sid) / doc / "extracted.txt").read_text(encoding="utf-8")
        old = get_collection(sid).get(where={"document_id": doc}, include=["documents", "metadatas"])
        chunks = sorted(zip(old["metadatas"], old["documents"]), key=lambda pair: pair[0]["chunk_index"])
        rows = []
        prior_page, start, end, window = None, 0, 0, 0
        for meta, body in chunks:
            page = meta.get("page")
            if rows:
                window = end + 2 if prior_page != page else window + 1800
            start = source.find(body, window)
            end = start + len(body) if start >= 0 else -1
            rows.append((body, doc, meta["chunk_index"], page, start, end))
            prior_page = page
        if not rows:
            raise ValueError("У готового документа отсутствуют фрагменты в индексе")
        publish(sid, doc, rows)


_stop = set("и в во на по с со от к из как какой какая какие что это у ли для the of is a".split())


def fits_result_limit(sid, docs, limit):
    if not docs:
        return False
    slots = ",".join("?" for _ in docs)
    with index(sid) as db:
        known = db.execute(f"SELECT COUNT(*) FROM indexed WHERE doc IN ({slots})", tuple(docs)).fetchone()[0]
        if known != len(docs):
            return False
        rows = db.execute(f"SELECT seq FROM passages WHERE doc IN ({slots}) LIMIT ?", (*docs, limit + 1))
        return len(rows.fetchall()) <= limit


def bm25_terms(query):
    return [w for w in dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())) if w not in _stop][:40]


def bm25(sid, doc_ids, query, limit):
    words = bm25_terms(query)
    if not words or not doc_ids:
        return []
    expression = " OR ".join('"' + word + '"' for word in words)
    slots = ",".join("?" for _ in doc_ids)
    with index(sid) as db:
        return [dict(row) for row in db.execute(f"""
            SELECT doc, seq, page, body, bm25(passages) AS score FROM passages
            WHERE passages MATCH ? AND doc IN ({slots}) ORDER BY score, doc, seq LIMIT ?
        """, (expression, *doc_ids, limit))]


def complete_rows(sid, hits):
    """Recover cut row ends from overlapping indexed chunks on the same page."""
    needed = {}
    for hit in hits:
        seq = hit["seq"]
        needed.setdefault(hit["doc"], set()).update((seq - 1, seq, seq + 1))
    expanded = {}
    with index(sid) as db:
        for doc, seqs in needed.items():
            slots = ",".join("?" for _ in seqs)
            rows = {r["seq"]: r for r in db.execute(
                f"SELECT seq,page,start,stop,body FROM passages WHERE doc=? AND seq IN ({slots})", (doc, *seqs))}
            for hit in hits:
                if hit["doc"] != doc:
                    continue
                seq = hit["seq"]
                row = rows.get(seq)
                if not row or row["start"] < 0 or row["body"] != hit["body"]:
                    continue
                left = right = ""
                prev, following = rows.get(seq - 1), rows.get(seq + 1)
                if prev and prev["page"] == row["page"] and 0 <= prev["start"] < row["start"] <= prev["stop"]:
                    before = prev["body"][:row["start"] - prev["start"]]
                    left = before.rsplit("\n", 1)[-1]
                if following and following["page"] == row["page"] and 0 <= following["start"] <= row["stop"] < following["stop"]:
                    after = following["body"][row["stop"] - following["start"]:]
                    right = after.split("\n", 1)[0]
                # Free-form text can occupy one very long line. Keep the retrieval window bounded.
                left = left if len(left) <= 320 else ""
                right = right if len(right) <= 320 else ""
                if left or right:
                    expanded[doc, seq] = ([row["start"] - len(left), row["stop"] + len(right)], left + row["body"] + right)
    return expanded


def read_document(sid, doc):
    # API checks the content-hash format before calling this function.
    base = folder(sid) / doc
    if not (base / "document.json").is_file():
        raise FileNotFoundError(doc)
    ensure(sid, [doc])
    with index(sid) as db:
        chunks = [dict(row) for row in db.execute(
            "SELECT seq, page, start, stop FROM passages WHERE doc=? ORDER BY seq", (doc,))]
    return {"text": (base / "extracted.txt").read_text(encoding="utf-8"), "chunks": chunks}
