"""Download local SmolVLM and OWL-ViT model files."""
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
config = yaml.safe_load((root / "config.yaml").read_text())

for name in ("smolvlm", "owlvit"):
    spec = config[name]
    path = root / "models" / spec["path"]
    if not (path / "model.safetensors").is_file():
        snapshot_download(spec["repo"], local_dir=path, ignore_patterns=["*/*"],
                          allow_patterns=["*.json", "*.txt", "model.safetensors"])
    print(f"{name}: {path}")
