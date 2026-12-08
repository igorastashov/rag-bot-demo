"""Single-process workers. Inputs and progress survive a Docker restart."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from uuid import uuid4

from . import workspace, structured_tables
from .document_ingestion import MAX_UPLOAD_BYTES, graph_documents, ingest_document, list_documents
from .document_text import DocumentError


log = logging.getLogger(__name__)
folder = workspace.root / "jobs"
document_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="documents")
graph_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="graphs")
large_graph_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="document-graphs")
table_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tables")


def _dispatch(row):
    if row["kind"] == "graph":
        pool = graph_worker  # LightRAG requires exclusive access to its global event loop and stores.
        if os.getenv("GRAPH_BACKEND", "lightrag").lower() != "simple":
            from .document_graph import large_graph_on_disk
            try:
                payload = json.loads((folder / (row["id"] + ".input")).read_bytes())
                if large_graph_on_disk(row["session"], payload["ids"]):
                    pool = large_graph_workers
            except (OSError, ValueError, KeyError):
                # Let the normal worker record the failure against this job.
                pass
    else:
        pool = table_worker if row["kind"] == "tables" else document_workers
    pool.submit(_run, dict(row))


def restore():
    folder.mkdir(parents=True, exist_ok=True)
    with workspace.database(write=True) as db:
        db.execute("UPDATE jobs SET stage='queued', done=0, total=0 WHERE stage NOT IN ('ready','error')")
        pending = db.execute("SELECT * FROM jobs WHERE stage='queued' ORDER BY rowid").fetchall()
    for row in pending:
        _dispatch(row)


def activity(sid):
    with workspace.database() as db:
        # Source excerpts are fetched only by an open graph dialog when the block count changes.
        rows = [dict(row) for row in db.execute(
            "SELECT id,kind,name,stage,done,total,CASE WHEN stage='graph_blocks' THEN '' ELSE detail END AS detail,"
            " signature FROM jobs WHERE session=? ORDER BY rowid", (sid,))]
    # Read the manifest after the jobs so a ready upload is visible in this snapshot.
    documents = list_documents(sid)
    if structured_tables.SOCKET:
        seen = {row["signature"] for row in rows if row["kind"]=="tables"}
        for doc in documents:
            if doc.id not in seen and doc.name.lower().endswith(".pdf"):
                new = _schedule_tables(sid, doc.id, doc.name)
                if new:
                    rows.append(new)
    graph_key = None
    if any(row["kind"] == "graph" for row in rows):
        payload = _graph_payload(sid, [doc.id for doc in documents])
        if payload:
            graph_key = sha256(payload).hexdigest()
    for row in rows:
        signature = row.pop("signature")
        if row["kind"] == "tables":
            row["document_id"] = signature
        if row["kind"] == "graph":
            row["current"] = signature == graph_key
    return {"jobs": rows, "documents": [asdict(doc) for doc in documents]}


def graph_preview(sid, jid):
    with workspace.database() as db:
        row = db.execute("SELECT stage,detail FROM jobs WHERE id=? AND session=? AND kind='graph'",
                         (jid, sid)).fetchone()
    if row is None:
        raise KeyError(jid)
    if row["stage"] != "graph_blocks" or not row["detail"]:
        return []
    return json.loads(row["detail"]).get("facts", [])


def _schedule_tables(sid, doc, name):
    jid = str(uuid4())
    with workspace.database(write=True) as db:
        cur = db.execute("INSERT OR IGNORE INTO jobs(id,session,kind,signature,name,stage) VALUES(?,?,?,?,?,?)",
                         (jid,sid,"tables",doc,name,"queued"))
        if not cur.rowcount:
            return None
        queued = dict(db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())
    _dispatch(queued)
    return {k:v for k,v in queued.items() if k != "session"}


def _enqueue(sid, kind, signature, name, temp):
    with workspace.database(write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT * FROM jobs WHERE session=? AND kind=? AND signature=?",
                              (sid, kind, signature)).fetchone()
        if existing and existing["stage"] != "error":
            return existing["id"]
        jid = existing["id"] if existing else str(uuid4())
        temp.replace(folder / (jid + ".input"))
        if existing:
            db.execute("UPDATE jobs SET stage='queued', detail='', done=0, total=0 WHERE id=?", (jid,))
        else:
            db.execute("INSERT INTO jobs(id,session,kind,signature,name,stage) VALUES(?,?,?,?,?,'queued')",
                       (jid, sid, kind, signature, name))
        row = db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
    _dispatch(row)
    return jid


def upload(sid, name, stream):
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()[:255] or "Документ"
    digest = sha256(name.encode() + b"\0")
    with NamedTemporaryFile(dir=folder, delete=False) as out:
        path = Path(out.name)
        try:
            while block := stream.read(1024 * 1024):
                if out.tell() + len(block) > MAX_UPLOAD_BYTES:
                    raise DocumentError("Файл превышает 200 МБ.")
                digest.update(block)
                out.write(block)
            if out.tell() == 0:
                raise DocumentError("Добавьте файл или текст.")
            out.close()
            return _enqueue(sid, "document", digest.hexdigest(), name, path)
        finally:
            out.close()
            path.unlink(missing_ok=True)


def _graph_payload(sid, ids):
    history = "" if ids else "\n".join(f"{m['role']}: {m['content']}" for m in workspace.messages(sid))
    if not ids and not history:
        return None
    return json.dumps({"ids": ids, "history": history, "view_version": 3}, ensure_ascii=False).encode()


def graph(sid):
    ids = [doc.id for doc in list_documents(sid)]
    payload = _graph_payload(sid, ids)
    if not payload:
        raise DocumentError("Добавьте документ или сообщение, чтобы построить граф.")
    with NamedTemporaryFile(dir=folder, delete=False) as file:
        path = Path(file.name)
        file.write(payload)
    try:
        return _enqueue(sid, "graph", sha256(payload).hexdigest(), "Граф связей", path)
    finally:
        path.unlink(missing_ok=True)


def retry(sid, jid):
    with workspace.database(write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM jobs WHERE session=? AND id=?", (sid, jid)).fetchone()
        if row is None or row["stage"] != "error":
            return False
        db.execute("UPDATE jobs SET stage='queued', done=0, total=0, detail='' WHERE id=?", (jid,))
    _dispatch(row)
    return True


def _run(row):
    jid, sid = row["id"], row["session"]
    source = folder / (jid + ".input")

    def progress(stage, done=0, total=0, detail=""):
        with workspace.database(write=True) as db:
            db.execute("UPDATE jobs SET stage=?, done=?, total=?, detail=? WHERE id=?",
                       (stage, done, total, detail, jid))

    try:
        if row["kind"] == "document":
            progress("reading")
            result = asdict(ingest_document(sid, source.read_bytes(), row["name"], progress))
            if structured_tables.SOCKET and row["name"].lower().endswith(".pdf"):
                _schedule_tables(sid, result["id"], row["name"])
        elif row["kind"] == "tables":
            result = structured_tables.enrich(sid, row["signature"], progress)
        else:
            progress("entities")
            payload = json.loads(source.read_bytes())
            docs = graph_documents(sid, set(payload["ids"]))
            from .graph_evidence import graph_data
            def export(nodes, edges, chunks):
                return graph_data(sid, docs, nodes, edges, chunks, progress)
            from .document_graph import build_document_graph, large_graph
            if os.getenv("GRAPH_BACKEND", "lightrag").lower() == "simple":
                from .graph_store import build_graph_for_session
                summary, graph = build_graph_for_session(sid, [f"Document ID: {key}\n{text}" for key,_,text in docs],
                                                         history=payload["history"], export=export)
            elif large_graph(docs):
                summary, graph = build_document_graph(sid, docs, progress)
            else:
                from .lightrag_graph import build_lightrag_graph_for_session
                summary, graph = build_lightrag_graph_for_session(
                    sid, docs, history=payload["history"], progress=progress, export=export)
            if not graph and ("ошибк" in summary.lower() or "❌" in summary or "недоступен" in summary):
                raise RuntimeError(summary)
            result = {"graph": graph, "summary": summary}
        target = folder / (jid + ".result")
        pending = target.with_suffix(".pending")
        pending.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        pending.replace(target)
        if row["kind"] == "tables":
            progress("ready", done=result["rows"])
        else:
            progress("ready")
    except Exception as exc:
        log.exception("Failed %s job %s", row["kind"], jid)
        progress("error", detail=str(exc) if isinstance(exc, DocumentError) else "Не удалось завершить обработку.")
        return
    source.unlink(missing_ok=True)


def result(sid, jid, *, wait=False):
    while True:
        with workspace.database() as db:
            row = db.execute("SELECT stage, detail FROM jobs WHERE session=? AND id=?", (sid, jid)).fetchone()
        if row is None:
            raise KeyError(jid)
        if row["stage"] == "ready":
            return json.loads((folder / (jid + ".result")).read_bytes())
        if row["stage"] == "error":
            raise DocumentError(row["detail"])
        if not wait:
            return None
        sleep(0.4)
