"""Download the native Transformers conversion of Florence-2-base-ft."""
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
spec = yaml.safe_load((root / "config.yaml").read_text())["florence"]
snapshot_download(spec["repo"], revision=spec["revision"], local_dir=root / "models" / spec["path"],
                  allow_patterns=["*.json", "*.txt", "model.safetensors"])
