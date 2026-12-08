"""Bounded in-memory reuse of grounded rows for byte-identical uploaded PDFs."""
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock


def document_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.digest()


def worker_identity(socket_path):
    # The read-only converter image binds a fresh socket each time it starts.
    # Changing its weights, dependencies, device or configuration starts a new generation.
    if socket_path:
        try:
            info = Path(socket_path).stat()
            return info.st_dev, info.st_ino, info.st_ctime_ns
        except OSError:
            pass
    return None


class PageCache:
    def __init__(self, max_bytes=64 * 1024 * 1024, max_pages=8192):
        self.max_bytes = max_bytes
        self.max_pages = max_pages
        self.size = 0
        self.pages = OrderedDict()
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            payload = self.pages.get(key)
            if payload is None:
                return None
            self.pages.move_to_end(key)
        return json.loads(payload)

    def put(self, key, rows):
        payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        if len(payload) > self.max_bytes:
            return
        with self.lock:
            prior = self.pages.pop(key, b"")
            self.size += len(payload) - len(prior)
            self.pages[key] = payload
            while self.size > self.max_bytes or len(self.pages) > self.max_pages:
                _, removed = self.pages.popitem(last=False)
                self.size -= len(removed)
