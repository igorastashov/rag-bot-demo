"""Use the HTTP endpoints and a scripted agent to check durable, session-bound resumption."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import json

from fastapi.testclient import TestClient

from app import api, rag_pipeline, workspace


def check():
    a, b, c = ("a" * 64, "b" * 64, "c" * 64)
    docs = [SimpleNamespace(id=a), SimpleNamespace(id=b)]
    calls = []
    started, release = Event(), Event()
    private = "PRIVATE_CHECKPOINT_SENTINEL"

    def run(sid, question, documents, history, trace, k, resume=None):
        calls.append((question, [doc.id for doc in documents], [m.content for m in history], resume))
        if question == "исследование":
            attempt = resume["attempt"] if resume else 0
            if attempt == 1:
                started.set()
                assert release.wait(10)
            if attempt < 2:
                trace.checkpoint = {"attempt": attempt + 1, "state": private}
            return f"этап {attempt}", []
        return "готово", []

    def documents(sid):
        return docs.copy()

    with TemporaryDirectory() as tmp, patch.object(workspace, "root", Path(tmp)), \
            patch.object(api.jobs, "restore"), patch.object(api.jobs, "activity", return_value={}), \
            patch.object(api, "list_documents", documents), patch.object(rag_pipeline, "list_documents", documents), \
            patch.object(rag_pipeline, "run", run), TestClient(api.app) as client:
        sid = client.post("/api/workspace").json()["id"]
        path = "/api/sessions/" + sid
        url = path + "/messages"

        assert client.post(url, json={"question": "вводный вопрос"}).status_code == 201
        first = client.post(url, json={"question": "исследование"}).json()
        token = first["continuation_id"]
        assert private not in json.dumps(first)
        history = client.get(path).json()["messages"]
        assert history[-1]["continuation_id"] == token and private not in json.dumps(history)
        other = client.post("/api/sessions").json()["id"]
        assert client.post(f"/api/sessions/{other}/messages", json={
            "question": "Продолжить", "continuation_id": token}).status_code == 409
        with TestClient(api.app) as outsider:
            assert outsider.post(url, json={"question": "ок", "continuation_id": token}).status_code == 404

        docs[:] = [docs[0]]
        assert client.post(url, json={"question": "Продолжить", "continuation_id": token}).status_code == 409
        assert workspace.continuation_id(sid) == token
        docs.extend([SimpleNamespace(id=b), SimpleNamespace(id=c)])
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(client.post, url, json={"question": "ок", "document_id": c})
            assert started.wait(10)
            try:
                repeated = client.post(url, json={"question": "Продолжить", "continuation_id": token})
                assert repeated.status_code == 409
            finally:
                release.set()
            second = future.result(timeout=10).json()
        assert second["continuation_id"] != token
        assert calls[-1] == ("исследование", [a, b], ["вводный вопрос", "готово"],
                             {"attempt": 1, "state": private})
        assert client.post(url, json={"question": "Продолжить", "continuation_id": token}).status_code == 409
        expected = second["continuation_id"]
        try:
            workspace.save_turn(sid, "не сохранять", {}, snapshot={"invalid": object()}, resumed_from=expected)
        except TypeError:
            pass
        assert len(workspace.messages(sid)) == 6 and workspace.continuation_id(sid) == expected

        # A fresh app/client can resume using only the cookie and the persisted database.
        with TestClient(api.app) as fresh:
            fresh.cookies.update(client.cookies)
            latest = fresh.get(path).json()["messages"]
            assert sum(bool(m.get("continuation_id")) for m in latest) == 1
            streamed = fresh.post(url + "?stream=true", json={"question": "Продолжить",
                                  "document_id": c, "continuation_id": expected})
            assert private not in streamed.text
            events = [json.loads(line) for line in streamed.text.splitlines()]
            assert events[-1]["answer"]["content"] == "этап 2"
            assert not events[-1]["answer"].get("continuation_id")
        assert calls[-1] == ("исследование", [a, b], ["вводный вопрос", "готово"],
                             {"attempt": 2, "state": private})
        assert not workspace.continuation_id(sid)
        assert len(calls) == 4 and len(workspace.messages(sid)) == 8
        paused = client.post(url, json={"question": "исследование", "document_id": a}).json()
        assert client.post(url, json={"question": "ок, поясни подробнее", "document_id": b}).status_code == 201
        assert calls[-1][0:2] == ("ок, поясни подробнее", [b]) and calls[-1][-1] is None
        assert client.post(url, json={"question": "продолжай", "continuation_id":
                                     paused["continuation_id"]}).status_code == 409


if __name__ == "__main__":
    check()
    print("Continuations: ownership, frozen scope, original history, privacy, restart, concurrency and rollback OK")
