"""Per-session lexical index and offsets into the exact stored extraction."""
from contextlib import closing, contextmanager
from pathlib import Path
import re
import sqlite3
import json

from .config import get_settings
from . import lexical

TABLE_OFFSET = -2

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
        db.execute("""CREATE TABLE IF NOT EXISTS docling_pages(
            doc TEXT, page INTEGER, rows INTEGER, PRIMARY KEY(doc,page))""")
        db.execute("""CREATE TABLE IF NOT EXISTS docling_rows(
            doc TEXT, page INTEGER, seq INTEGER, passage INTEGER, lines TEXT, PRIMARY KEY(doc,seq))""")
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
    with index(sid) as db:
        known = {r[0] for r in db.execute("SELECT doc FROM indexed")}
    for doc in documents:
        if doc in known:
            continue
        from .vector_store import get_collection
        source = (folder(sid) / doc / "extracted.txt").read_text(encoding="utf-8")
        old = get_collection(sid).get(where={"document_id": doc}, include=["documents", "metadatas"])
        chunks = sorted(zip(old["metadatas"], old["documents"]), key=lambda pair: pair[0]["chunk_index"])
        rows = []
        prior_page, start, end, window = None, 0, 0, 0
        for meta, body in chunks:
            if meta.get("table_row"):
                continue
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
    # Old saved traces used unicode61 and exact words. Keep their UI faithful.
    stop = set("и в во на по с со от к из как какой какая какие что это у ли для the of is a".split())
    return [w for w in dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())) if w not in stop][:40]


def _lexical_index(db, doc_ids):
    # Raw passages and their rowids stay intact. The versioned side index can
    # be built from any previous SQLite corpus without recomputing embeddings.
    db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS lexical_v2 USING fts5(terms, surface, content='')""")
    db.execute("CREATE TABLE IF NOT EXISTS lexical_docs_v2(doc TEXT PRIMARY KEY)")
    for doc in doc_ids:
        if db.execute("SELECT 1 FROM lexical_docs_v2 WHERE doc=?", (doc,)).fetchone():
            continue
        after = 0
        while True:
            rows = db.execute("""SELECT p.rowid,p.body FROM passages p WHERE p.doc=? AND p.rowid>?
                AND NOT EXISTS(SELECT 1 FROM lexical_v2 v WHERE v.rowid=p.rowid)
                ORDER BY p.rowid LIMIT 96""", (doc, after)).fetchall()
            if not rows:
                break
            # Normalizing a large old report can be slow. Hold the writer lock
            # only to publish this batch and skip rows a concurrent search added.
            prepared = [(i, lexical.index_text(body), lexical.surface_text(body)) for i, body in rows]
            slots = ",".join("?" for _ in prepared)
            db.execute("BEGIN IMMEDIATE")
            existing = {r[0] for r in db.execute(f"SELECT rowid FROM lexical_v2 WHERE rowid IN ({slots})",
                                                 [r[0] for r in prepared])}
            db.executemany("INSERT INTO lexical_v2(rowid,terms,surface) VALUES(?,?,?)",
                           (row for row in prepared if row[0] not in existing))
            db.commit()
            after = rows[-1][0]
        db.execute("INSERT OR IGNORE INTO lexical_docs_v2 SELECT doc FROM indexed WHERE doc=?", (doc,))
        db.commit()


def index_words(sid, doc):
    with index(sid) as db:
        _lexical_index(db, [doc])


def publish_table_page(sid, doc, page, first, rows):
    prepared = [(r["text"], lexical.index_text(r["text"]), lexical.surface_text(r["text"]),
                 json.dumps(r["lines"], ensure_ascii=False)) for r in rows]
    with index(sid) as db:
        if rows:
            _lexical_index(db, [doc])
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM docling_pages WHERE doc=? AND page=?", (doc,page)).fetchone():
            return
        for i,(body,terms,surface,lines) in enumerate(prepared, first):
            rid = db.execute("INSERT INTO passages(body,doc,seq,page,start,stop) VALUES(?,?,?,?,?,?)",
                             (body,doc,i,page,TABLE_OFFSET,TABLE_OFFSET)).lastrowid
            db.execute("INSERT INTO docling_rows VALUES(?,?,?,?,?)", (doc,page,i,rid,lines))
            db.execute("INSERT INTO lexical_v2(rowid,terms,surface) VALUES(?,?,?)", (rid,terms,surface))
        db.execute("INSERT INTO docling_pages VALUES(?,?,?)", (doc,page,len(rows)))


def table_row_counts(sid, docs):
    """Revision of the append-only structured passages visible to this selection."""
    counts = dict.fromkeys(docs, 0)
    if not counts or not (folder(sid) / "passages.sqlite3").is_file():
        return counts
    slots = ",".join("?" for _ in counts)
    with index(sid) as db:
        counts.update(db.execute(f"SELECT doc,COUNT(*) FROM docling_rows WHERE doc IN ({slots}) GROUP BY doc",
                                 tuple(counts)))
    return counts


def bm25(sid, doc_ids, query, limit, phrases=None):
    terms = lexical.query_terms([query]) if isinstance(query, str) else query
    phrases = lexical.exact_phrases([query]) if isinstance(query, str) else phrases or {}
    if not (terms or phrases) or not doc_ids:
        return []
    keys = dict.fromkeys(term for forms in terms.values() for term in forms)
    features = ["terms:" + lexical.fts_token(term) for term in keys]
    features.extend('surface:"' + ' '.join(lexical.fts_token(term) for term in parts) + '"' for parts in phrases.values())
    expression = " OR ".join(features)
    slots = ",".join("?" for _ in doc_ids)
    with index(sid) as db:
        _lexical_index(db, doc_ids)
        hits = [dict(row) for row in db.execute(f"""
            SELECT p.doc,p.seq,p.page,p.body,p.start,p.stop,bm25(lexical_v2) AS score
            FROM lexical_v2 JOIN passages p ON p.rowid=lexical_v2.rowid
            WHERE lexical_v2 MATCH ? AND p.doc IN ({slots}) ORDER BY score,p.doc,p.seq LIMIT ?
        """, (expression, *doc_ids, limit))]
    for hit in hits:
        if hit["start"] == TABLE_OFFSET:
            hit["table_row"] = True
        found = lexical.term_matches(hit["body"], max(0, hit["start"]), terms, phrases)
        hit["matched_terms"] = list(dict.fromkeys(m["term"] for m in found))
        hit["matches"] = found if hit["start"] >= 0 or hit.get("table_row") else []
    return hits


def chunk_spans(sid, groups):
    """Look up coordinates for vector results. Never infer a location from a preview."""
    by_doc = {}
    for group in groups:
        for hit in group:
            by_doc.setdefault(hit["doc"], {})[hit["seq"]] = hit["body"]
    spans = {}
    with index(sid) as db:
        for doc, seqs in by_doc.items():
            slots = ",".join("?" for _ in seqs)
            for row in db.execute(f"SELECT seq,start,stop,body FROM passages WHERE doc=? AND seq IN ({slots})",
                                  (doc, *seqs)):
                if (row["start"] >= 0 and row["body"] == seqs[row["seq"]]
                        and row["stop"] - row["start"] == len(row["body"])):
                    spans[doc, row["seq"]] = [row["start"], row["stop"]]
    return spans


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
            "SELECT seq, page, start, stop, CASE WHEN start<0 OR stop<=start THEN body END AS unplaced "
            "FROM passages WHERE doc=? AND start!=? ORDER BY seq", (doc,TABLE_OFFSET))]
    for chunk in chunks:
        if chunk["unplaced"] is None:
            del chunk["unplaced"]
    return {"text": (base / "extracted.txt").read_text(encoding="utf-8"), "chunks": chunks}
