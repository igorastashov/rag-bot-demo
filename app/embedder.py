from __future__ import annotations

from typing import TYPE_CHECKING, List
from threading import Lock

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from .config import get_settings


_settings = get_settings()
_model: SentenceTransformer | None = None
_model_lock = Lock()
_encode_lock = Lock()


def _get_model() -> SentenceTransformer:
    global _model
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(
                str(_settings.embedder_model_path),
                device=_settings.embedder_device,
            )
    return _model


def encode_texts(texts: List[str]) -> List[List[float]]:
    """
    Encode a list of texts into embedding vectors using bge-m3.
    """
    if not texts:
        return []
    model = _get_model()
    # A timed-out graph or a second upload must not start another group of
    # inference threads on the same device. Release the device between batches.
    result = []
    batch_size = 8
    for start in range(0, len(texts), batch_size):
        with _encode_lock:
            batch = model.encode(texts[start:start + batch_size], convert_to_numpy=True, show_progress_bar=False)
        result.extend(batch.tolist())
    return result


__all__ = ["encode_texts"]


