"""Install the pinned multilingual cross-encoder for offline inference."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests


MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
FILES = {"config.json", "model.safetensors", "sentencepiece.bpe.model", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json"}


def install():
    folder = Path(__file__).resolve().parents[1] / "models" / MODEL.split("/")[1]
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as client:
        manifest = client.get(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}",
                              params={"blobs": "true"}, timeout=30)
        manifest.raise_for_status()
        entries = {item["rfilename"]: item for item in manifest.json()["siblings"]}
        for name in sorted(FILES):
            entry, target = entries[name], folder / name
            expected = (entry.get("lfs") or {}).get("sha256")
            def valid(path):
                if not path.is_file() or path.stat().st_size != entry["size"]:
                    return False
                if expected:
                    digest = sha256()
                    with path.open("rb") as source:
                        for block in iter(lambda: source.read(4 << 20), b""):
                            digest.update(block)
                    return digest.hexdigest() == expected
                return True
            if valid(target):
                continue
            with NamedTemporaryFile(dir=folder, delete=False) as out:
                temporary = Path(out.name)
            try:
                with client.get(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true",
                                stream=True, timeout=(30, 180)) as response, temporary.open("wb") as out:
                    response.raise_for_status()
                    for data in response.iter_content(4 << 20):
                        out.write(data)
                if not valid(temporary):
                    raise ValueError(f"Incomplete or invalid model file: {name}")
                temporary.replace(target)
                print(name, flush=True)
            finally:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    install()
