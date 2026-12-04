from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
import json
import logging
from pathlib import Path

from .config import get_settings
from .document_text import DocumentError, extract_document
from .pdf_ingestion import chunk_spans, legacy_chunk_spans
from .office_preview import preview_pdf
from .vector_store import add_documents, get_collection
from . import passages


logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
PASTED_TEXT_NAME = "Вставленный текст"


@dataclass(frozen=True)
class Document:
    id: str
    name: str
    pages: int | None
    ocr_pages: int
    chunks: int
    chunking: str | None = None


def _session_folder(session_id: str) -> Path:
    return get_settings().pdf_storage_root.parent / "documents" / session_id


def list_documents(session_id: str) -> list[Document]:
    manifests = _session_folder(session_id).glob("*/document.json")
    return [
        Document(**json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(manifests, key=lambda item: item.stat().st_mtime_ns)
    ]


def graph_documents(session_id: str, document_ids=None) -> list[tuple[str, str, str]]:
    folder = _session_folder(session_id)
    return [
        (document.id, document.name, (folder / document.id / "extracted.txt").read_text(encoding="utf-8"))
        for document in list_documents(session_id)
        if document_ids is None or document.id in document_ids
    ]


def ingest_document(session_id: str, data: bytes, name: str = PASTED_TEXT_NAME, progress=None) -> Document:
    if not data:
        raise DocumentError("Добавьте файл или текст.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentError("Файл превышает 200 МБ.")
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()[:255] or PASTED_TEXT_NAME
    digest = sha256(name.encode("utf-8") + b"\0" + data).hexdigest()
    folder = _session_folder(session_id) / digest
    manifest = folder / "document.json"
    if manifest.is_file():
        return Document(**json.loads(manifest.read_text(encoding="utf-8")))
    pending_manifest = folder / "document.pending"
    interrupted = pending_manifest.is_file()
    chunking = "sentences-v1"
    if interrupted:
        try:
            chunking = json.loads(pending_manifest.read_text(encoding="utf-8")).get("chunking")
        except json.JSONDecodeError:
            # Older versions wrote the legacy pending manifest in place.
            chunking = None
    split = partial(chunk_spans, tabular=Path(name).suffix.lower() in {".csv",".tsv"}) if chunking == "sentences-v1" else legacy_chunk_spans

    try:
        preview = preview_pdf(data, name)
    except DocumentError:
        logger.warning("Office pagination unavailable, retaining text extraction")
        preview = None
    extracted = extract_document(preview or data, "preview.pdf" if preview else name, progress)
    chunks = []
    metadata = []
    rows = []
    base = 0
    for part in extracted.parts:
        for start, stop in split(part.text):
            text = part.text[start:stop]
            rows.append((text, digest, len(chunks), part.page, base + start, base + start + len(text)))
            item = {
                "original_name": name,
                "session_id": session_id,
                "document_id": digest,
                "chunk_index": len(chunks),
            }
            if part.page is not None:
                item["page"] = part.page
            metadata.append(item)
            chunks.append(text)
        base += len(part.text) + 2

    document = Document(digest, name, extracted.pages, extracted.ocr_pages, len(chunks), chunking)
    ids = [f"{session_id}:{digest}:{index}" for index in range(len(chunks))]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "original").write_bytes(data)
    if preview:
        (folder / "preview.pdf").write_bytes(preview)
    (folder / "extracted.txt").write_text("\n\n".join(part.text for part in extracted.parts), encoding="utf-8")
    staged = folder / "document.staging"
    staged.write_text(json.dumps(asdict(document), ensure_ascii=False), encoding="utf-8")
    staged.replace(pending_manifest)
    try:
        remaining = list(range(len(chunks)))
        if interrupted:
            # Upserts are durable before the progress notification. Match actual
            # stored text and metadata, including the original page, on restart.
            collection = get_collection(session_id)
            remaining = []
            for offset in range(0, len(ids), 256):
                window = ids[offset:offset + 256]
                saved = collection.get(ids=window, include=["documents", "metadatas"])
                indexed = dict(zip(saved["ids"], zip(saved["documents"], saved["metadatas"])))
                remaining.extend(i for i in range(offset, offset + len(window))
                                 if indexed.get(ids[i]) != (chunks[i], metadata[i]))
        done = len(chunks) - len(remaining)
        if progress:
            progress("index", done, len(chunks))
        start = 0
        while start < len(remaining):
            # Publish the first real fragment as soon as the model is ready.
            batch = remaining[start:start + (1 if done == 0 else 8)]
            add_documents([chunks[i] for i in batch], [metadata[i] for i in batch], session_id,
                          ids=[ids[i] for i in batch])
            done += len(batch)
            if progress:
                progress("index", done, len(chunks))
            start += len(batch)
        passages.publish(session_id, digest, rows)
        if progress:
            progress("words", 0, 0)
        passages.index_words(session_id, digest)
        pending_manifest.replace(manifest)
    except Exception:
        try:
            collection = get_collection(session_id)
            collection.delete(where={"$and": [{"session_id": session_id}, {"document_id": digest}]})
        except Exception:
            logger.exception("Failed to remove partial index for %s", digest)
        for path in (pending_manifest, folder / "original", folder / "extracted.txt", folder / "preview.pdf"):
            path.unlink(missing_ok=True)
        raise
    return document
