"""Populate package-local model files before building the workspace."""
from hashlib import file_digest
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from torch.hub import download_url_to_file


def main():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'config.yaml').read_text())
    for name in ('smolvlm', 'owlvit', 'yolo-world', 'clip'):
        spec = config[name]
        path = root / 'models' / spec['path']
        if 'repo' in spec:
            required = {'model.safetensors', 'config.json', 'preprocessor_config.json',
                        'tokenizer_config.json', 'merges.txt', 'vocab.json', 'special_tokens_map.json'}
            if name == 'smolvlm':
                required.update(('chat_template.json', 'tokenizer.json', 'processor_config.json'))
            if any(not (path / f).is_file() for f in required):
                snapshot_download(spec['repo'], local_dir=path, ignore_patterns=['*/*'],
                                  allow_patterns=['*.json', '*.txt', 'model.safetensors'])
                for filename in required:
                    if not (path / filename).is_file():
                        raise FileNotFoundError(path / filename)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                download_url_to_file(spec['url'], str(path), hash_prefix=spec['sha256'])
            with path.open('rb') as stream:
                if file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
                    raise ValueError(f'Checksum mismatch: {path}')
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
