"""Exercise browser session creation through a TLS-terminating proxy."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

from app import api, jobs, workspace


PUBLIC = "https://documents.example.test"
LOCAL = "http://127.0.0.1:8504"


async def tls_proxy(scope, receive, send):
    if scope["type"] == "http":
        scope = {**scope, "scheme": "http"}
    await api.app(scope, receive, send)


def check():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        with patch.object(api, "public_origin", urlsplit(PUBLIC)), patch.object(workspace, "root", root), \
                patch.object(jobs, "folder", root / "jobs"), TestClient(tls_proxy, base_url=PUBLIC) as browser:
            new = browser.post("/api/workspace", headers={"Origin": PUBLIC})
            assert new.status_code == 200, new.text
            assert "Secure" in new.headers["set-cookie"] and "HttpOnly" in new.headers["set-cookie"]
            sid = new.json()["id"]
            assert browser.get(f"/api/sessions/{sid}").status_code == 200
            assert browser.post("/api/workspace", headers={"Origin": PUBLIC}).json()["id"] == sid
            for other in (PUBLIC.replace("https", "http"), "https://another.example.test", "null"):
                denied = browser.post("/api/sessions", headers={"Origin": other, "X-Forwarded-Proto": "https"})
                assert denied.status_code == 403 and denied.headers["cache-control"] == "private, no-store"

            with TestClient(api.app, base_url=LOCAL) as local:
                local_response = local.post("/api/workspace", headers={"Origin": LOCAL})
                assert local_response.status_code == 200
                assert "Secure" not in local_response.headers["set-cookie"]
                assert local.get(f"/api/sessions/{sid}").status_code == 404
                assert local.post("/api/sessions", headers={"Origin": PUBLIC}).status_code == 403


if __name__ == "__main__":
    check()
    print("TLS proxy, session cookie, origin checks and direct HTTP access passed")
