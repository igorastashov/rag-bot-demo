"""Persistent browser ownership, conversations and background job metadata."""
from contextlib import contextmanager, closing, nullcontext
from hashlib import sha256
import json
from secrets import token_urlsafe
import sqlite3
from threading import Lock
from uuid import uuid4

from .config import get_settings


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
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, session TEXT NOT NULL, kind TEXT NOT NULL,
                signature TEXT NOT NULL, name TEXT NOT NULL, stage TEXT NOT NULL,
                done INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0,
                detail TEXT NOT NULL DEFAULT '', UNIQUE(session, kind, signature)
            );
        """)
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


def messages(sid):
    with database() as db:
        rows = db.execute("SELECT question, answer FROM turns WHERE session=? ORDER BY seq", (sid,))
        return [message for row in rows for message in (
            {"role": "user", "content": row["question"], "sources": []}, json.loads(row["answer"])
        )]


def save_turn(sid, question, answer):
    with database(write=True) as db:
        db.execute("INSERT INTO turns(session,question,answer) VALUES (?,?,?)",
                   (sid, question, json.dumps(answer, ensure_ascii=False)))
