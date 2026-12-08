"""Persistent browser ownership, conversations and background job metadata."""
from contextlib import contextmanager, closing, nullcontext
from hashlib import sha256
import json
from secrets import token_urlsafe
import sqlite3
from threading import Lock
from uuid import uuid4

from .config import get_settings
from .session_manager import get_session


root = get_settings().pdf_storage_root.parent / "workspaces"
_writer = Lock()


@contextmanager
def database(*, write=False):
    with _writer if write else nullcontext(), closing(sqlite3.connect(root / "state.sqlite3", timeout=20)) as conn:
        conn.row_factory = sqlite3.Row
        if write:
            conn.execute("PRAGMA synchronous=NORMAL")
        with conn:
            yield conn


def initialize():
    root.mkdir(parents=True, exist_ok=True)
    with database(write=True) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sessions_owner ON sessions(owner);
            CREATE TABLE IF NOT EXISTS turns (
                seq INTEGER PRIMARY KEY, session TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS turns_session ON turns(session, seq);
            CREATE TABLE IF NOT EXISTS answer_requests (
                session TEXT NOT NULL, id TEXT NOT NULL, turn INTEGER, error TEXT,
                PRIMARY KEY(session, id)
            );
            CREATE TABLE IF NOT EXISTS continuations (
                session TEXT PRIMARY KEY, token TEXT NOT NULL, turn INTEGER NOT NULL,
                original_turn INTEGER NOT NULL, document_ids TEXT NOT NULL, snapshot TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, session TEXT NOT NULL, kind TEXT NOT NULL,
                signature TEXT NOT NULL, name TEXT NOT NULL, stage TEXT NOT NULL,
                done INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
                detail TEXT NOT NULL DEFAULT '', UNIQUE(session, kind, signature)
            );
        """)
        db.execute("UPDATE answer_requests SET error=? WHERE turn IS NULL AND error IS NULL",
                   ("Сервис перезапустился во время ответа. Задайте вопрос ещё раз.",))
    # Keep the WAL open between requests and avoid a checkpoint on each last close.
    anchor = sqlite3.connect(root / "state.sqlite3")
    anchor.execute("SELECT id FROM sessions LIMIT 1").fetchone()
    return anchor


def fingerprint(token):
    return sha256(token.encode()).hexdigest()


def open_session(token, new=False):
    lookup = "SELECT id FROM sessions WHERE owner=? ORDER BY rowid DESC LIMIT 1"
    owner = fingerprint(token or "")
    if token and not new:
        with database() as db:
            existing = db.execute(lookup, (owner,)).fetchone()
            if existing:
                return existing["id"], None
    with database(write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(lookup, (owner,)).fetchone()
        if existing and not new:
            return existing["id"], None
        fresh_token = None if existing else token_urlsafe(32)
        sid = str(uuid4())
        db.execute("INSERT INTO sessions VALUES (?, ?)", (sid, fingerprint(fresh_token or token)))
        return sid, fresh_token


def owns(token, sid):
    if not token:
        return False
    with database() as db:
        return db.execute("SELECT 1 FROM sessions WHERE id=? AND owner=?",
                          (sid, fingerprint(token))).fetchone() is not None


def messages(sid, *, before=None):
    with database() as db:
        rows = db.execute("""
            SELECT t.question, t.answer, c.token FROM turns t
            LEFT JOIN continuations c ON t.session=c.session AND t.seq=c.turn
            WHERE t.session=? AND (? IS NULL OR t.seq<?) ORDER BY t.seq
        """, (sid, before, before))
        history = []
        for row in rows:
            answer = json.loads(row["answer"])
            if row["token"]:
                answer["continuation_id"] = row["token"]
            history.extend(({"role": "user", "content": row["question"], "sources": []}, answer))
        return history


class TurnConflict(Exception):
    pass


@contextmanager
def answer_guard(sid, *, wait):
    """A session-local SQLite lock releases on process exit, including an interrupted resume."""
    lock = get_session(sid).lock
    busy = "В этом чате уже выполняется запрос."
    if not lock.acquire(blocking=wait):
        raise TurnConflict(busy)
    try:
        with closing(sqlite3.connect(root / f"{sid}.lock", timeout=30 if wait else 0)) as gate:
            try:
                gate.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc):
                    raise
                raise TurnConflict(busy) from exc
            yield
    finally:
        lock.release()


def continuation_id(sid):
    with database() as db:
        row = db.execute("SELECT token FROM continuations WHERE session=?", (sid,)).fetchone()
        return row["token"] if row else None


def continuation(sid, token):
    with database() as db:
        row = db.execute("""
            SELECT c.original_turn, c.document_ids, c.snapshot, t.question FROM continuations c
            JOIN turns t ON t.session=c.session AND t.seq=c.original_turn
            WHERE c.session=? AND c.token=?
        """, (sid, token)).fetchone()
        if not row:
            raise TurnConflict("Это продолжение уже недоступно. Проверьте последнее сообщение.")
        return {"original_turn": row["original_turn"], "question": row["question"],
                "document_ids": json.loads(row["document_ids"]), "snapshot": json.loads(row["snapshot"])}


def answer_request(sid, request_id):
    with database() as db:
        row = db.execute("""
            SELECT r.error, t.answer, c.token FROM answer_requests r
            LEFT JOIN turns t ON t.seq=r.turn AND t.session=r.session
            LEFT JOIN continuations c ON c.turn=r.turn AND c.session=r.session
            WHERE r.session=? AND r.id=?
        """, (sid, request_id)).fetchone()
    if row is None:
        return None
    if row["error"]:
        return {"error": row["error"]}
    if row["answer"] is None:
        return {"pending": True}
    answer = json.loads(row["answer"])
    if row["token"]:
        answer["continuation_id"] = row["token"]
    return {"answer": answer}


def start_answer_request(sid, request_id):
    with database(write=True) as db:
        return bool(db.execute("INSERT OR IGNORE INTO answer_requests(session,id) VALUES (?,?)",
                               (sid, request_id)).rowcount)


def fail_answer_request(sid, request_id, error):
    with database(write=True) as db:
        db.execute("UPDATE answer_requests SET error=? WHERE session=? AND id=? AND turn IS NULL",
                   (error, sid, request_id))


def save_turn(sid, question, answer, *, snapshot=None, document_ids=(), resumed_from=None, request_id=None):
    public = dict(answer)
    public.pop("continuation_id", None)
    token = token_urlsafe(24) if snapshot is not None else None
    with database(write=True) as db:
        db.execute("BEGIN IMMEDIATE")
        original_turn = None
        if resumed_from:
            row = db.execute("SELECT original_turn FROM continuations WHERE session=? AND token=?",
                             (sid, resumed_from)).fetchone()
            if not row:
                raise TurnConflict("Это продолжение уже недоступно. Проверьте последнее сообщение.")
            original_turn = row["original_turn"]
        seq = db.execute("INSERT INTO turns(session,question,answer) VALUES (?,?,?)",
                         (sid, question, json.dumps(public, ensure_ascii=False))).lastrowid
        if request_id:
            db.execute("UPDATE answer_requests SET turn=? WHERE session=? AND id=?", (seq, sid, request_id))
        db.execute("DELETE FROM continuations WHERE session=?", (sid,))
        if token:
            db.execute("INSERT INTO continuations VALUES (?,?,?,?,?,?)",
                       (sid, token, seq, original_turn or seq, json.dumps(document_ids),
                        json.dumps(snapshot, ensure_ascii=False, allow_nan=False)))
            public["continuation_id"] = token
    return public
