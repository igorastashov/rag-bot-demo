"""Prefetch the standard layout model and accurate TableFormer for offline inference."""
from huggingface_hub import snapshot_download

for name, revision, files in (
    ("docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
     ["config.json", "preprocessor_config.json", "model.safetensors"]),
    ("docling-models", "fc0f2d45e2218ea24bce5045f58a389aed16dc23",
     ["model_artifacts/tableformer/accurate/*"]),
):
    snapshot_download("docling-project/" + name, revision=revision, allow_patterns=files,
                      local_dir="/opt/models/docling-project--" + name)
