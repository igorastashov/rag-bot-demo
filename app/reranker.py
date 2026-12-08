"""Score the actual search question and each shortlisted passage together."""
import math
import os
from pathlib import Path
from threading import Lock

from .config import get_settings


MODEL = "BAAI/bge-reranker-v2-m3"
_inference = Lock()
_loaded = None


def score_passages(question, texts):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    global _loaded
    settings = get_settings()
    path = Path(os.getenv("RERANKER_MODEL_PATH", settings.embedder_model_path.with_name("bge-reranker-v2-m3")))
    device = torch.device(os.getenv("RERANKER_DEVICE") or settings.embedder_device)
    with _inference, torch.inference_mode():
        if _loaded is None:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True, use_safetensors=True,
                dtype=torch.float16 if device.type == "cuda" else torch.float32)
            _loaded = tokenizer, model.to(device).eval()
        tokenizer, model = _loaded
        scores = []
        for i in range(0, len(texts), 2):
            batch = texts[i:i+2]
            inputs = tokenizer([question] * len(batch), batch, padding=True, truncation=True,
                               max_length=2048, return_tensors="pt").to(device)
            scores.extend(model(**inputs).logits.flatten().float().tolist())
    if len(scores) != len(texts) or not all(math.isfinite(value) for value in scores):
        raise ValueError("Invalid cross-encoder scores")
    return scores, str(device)
