"""Check that an in-flight answer can be recovered by its original request ID."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app import api, workspace
from app.session_manager import ChatMessage


def check():
    started, release = Event(), Event()
    calls = []

    def respond(sid, question, history, **options):
        calls.append(question)
        started.set()
        assert release.wait(12)
        return ChatMessage("assistant", "Сохранённый ответ"), {"next": 1}

    with TemporaryDirectory() as tmp, patch.object(workspace, "root", Path(tmp)), \
            patch.object(api.jobs, "restore"), patch.object(api, "list_documents", return_value=[]), \
            patch.object(api, "prepare_answer", respond), TestClient(api.app) as client, \
            ThreadPoolExecutor(max_workers=1) as pool:
        sid = client.post("/api/workspace").json()["id"]
        path = f"/api/sessions/{sid}/messages"
        rid = uuid4().hex        # The browser sends the compact representation.
        status_path = f"{path}/{rid}"
        payload = {"question": "Долгий вопрос", "request_id": rid}
        assert client.get(status_path).status_code == 404
        task = pool.submit(client.post, path + "?stream=true", json=payload)
        try:
            assert started.wait(3)
            assert client.get(status_path).json() == {"pending": True}
            repeated = client.post(path + "?stream=true", json=payload)
            assert json.loads(repeated.text) == {"accepted": True, "pending": True}
            other = client.post("/api/sessions").json()["id"]
            assert client.get(f"/api/sessions/{other}/messages/{rid}").status_code == 404
        finally:
            release.set()
        final = json.loads(task.result(timeout=5).text.splitlines()[-1])["answer"]
        assert final["content"] == "Сохранённый ответ" and final["continuation_id"]
        assert client.get(status_path).json() == {"answer": final}
        assert json.loads(client.post(path + "?stream=true", json=payload).text)["answer"] == final
        outsider = TestClient(api.app)
        assert outsider.get(status_path).status_code == 404
        assert calls == ["Долгий вопрос"] and len(workspace.messages(sid)) == 2


if __name__ == "__main__":
    check()
    print("Pending and saved answers recover by request ID, without duplicate turns or cross-session access.")
