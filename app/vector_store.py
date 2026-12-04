from __future__ import annotations

import uuid
import logging
from threading import Lock
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from chromadb.api import ClientAPI

from .config import get_settings
from .embedder import encode_texts


logger = logging.getLogger(__name__)
_settings = get_settings()
_client: ClientAPI | None = None
_client_lock = Lock()


def _get_client() -> ClientAPI:
    global _client
    with _client_lock:
        if _client is None:
            import chromadb

            logger.info("Initialising Chroma PersistentClient at %s", _settings.chroma_db_path)
            _client = chromadb.PersistentClient(path=str(_settings.chroma_db_path))
    return _client


def _collection_name_for_session(session_id: Optional[str]) -> str:
    if _settings.is_global_scope:
        return "global_docs"
    # session scope by default
    if not session_id:
        return "session_default"
    return f"session_{session_id}"


def get_collection(session_id: Optional[str]) -> Any:
    """
    Get or create the Chroma collection for given session / scope.
    """
    client = _get_client()
    name = _collection_name_for_session(session_id)
    logger.info("Using Chroma collection '%s' for session_id=%s", name, session_id)
    return client.get_or_create_collection(name=name)


def add_documents(
    texts: List[str],
    metadatas: Optional[List[Dict[str, Any]]] = None,
    session_id: Optional[str] = None,
    *,
    ids: Optional[List[str]] = None,
) -> None:
    """
    Add documents to the appropriate Chroma collection with precomputed embeddings.
    """
    if not texts:
        logger.info("add_documents called with empty texts list; nothing to do.")
        return

    if metadatas is None:
        metadatas = [{} for _ in texts]
    elif len(metadatas) != len(texts):
        raise ValueError("Length of metadatas must match length of texts.")

    collection = get_collection(session_id)

    logger.info(
        "Encoding %d text(s) for collection '%s'",
        len(texts),
        collection.name,
    )
    embeddings = encode_texts(texts)
    logger.info(
        "Adding %d embedding(s) to collection '%s'",
        len(texts),
        collection.name,
    )
    write = collection.add if ids is None else collection.upsert
    write(
        ids=ids if ids is not None else [str(uuid.uuid4()) for _ in texts],
        documents=texts, metadatas=metadatas, embeddings=embeddings,
    )


def search(
    query_text: str,
    session_id: Optional[str],
    k: int = 5,
    document_ids: Optional[List[str]] = None,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Perform a similarity search in the appropriate Chroma collection.

    Returns a tuple (documents, metadatas).
    """
    if not query_text or document_ids == []:
        logger.info("Empty query text received; returning no results.")
        return [], []

    collection = get_collection(session_id)
    logger.info("Searching in collection '%s' (top_k=%d)", collection.name, k)
    query_embedding = encode_texts([query_text])[0]

    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        **({"where": {"document_id": {"$in": document_ids}}} if document_ids is not None else {}),
    )

    # Chroma returns lists per query; we only send one query
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    logger.info("Search returned %d document(s) in collection '%s'", len(docs), collection.name)
    return docs, metas


__all__ = ["get_collection", "add_documents", "search"]


