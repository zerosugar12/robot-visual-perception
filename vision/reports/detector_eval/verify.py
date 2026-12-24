"""Replay the RGB verifier without depth filtering or robot motion."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from vision.detector import CONFIG
from vision.vlm import SmolVLM
from vision.pipeline import is_flat, proposal_crop, verify_object

root = Path(__file__).resolve().parent
if '--holdout' in sys.argv:
    root = root / 'holdout'
rows = [json.loads(s) for s in (root/'predictions.jsonl').read_text().splitlines()]
assert len(rows) == 16 * len(json.loads((root/'truth.json').read_text()))
model = SmolVLM(image_size=CONFIG['search_image_size'])
cache = {}


def ask(crop, question):
    key = (crop.shape, crop.tobytes(), question)
    if key not in cache:
        cache[key] = model.ask_rgb(crop, question)
    answers.append([box, question, cache[key]])
    return cache[key]


tmp = root/'verified.tmp'
try:
    with tmp.open('w') as out:
        for row in rows:
            q = row['query'].split('+')[0]
            rgb = np.asarray(Image.open(root/'frames'/(row['frame']+'.png')).convert('RGB'))
            answers, keep = [], []
            for box, score, label in row['boxes']:
                x, y, right, bottom = box
                if label == q and verify_object(ask, proposal_crop(rgb, box, q), q,
                                                flat=is_flat(right-x, bottom-y)):
                    keep.append([box, score, label])
            print(json.dumps(dict(row, boxes=keep, answers=answers)), file=out, flush=True)
    tmp.replace(root/'verified.jsonl')
finally:
    tmp.unlink(missing_ok=True)
