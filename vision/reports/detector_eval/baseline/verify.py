"""Replay RGB crops only, without depth filtering or robot motion."""
import json
from pathlib import Path
from PIL import Image
from vision.detector import CONFIG
from vision.vlm import SmolVLM
from vision.pipeline import grounded

root = Path(__file__).resolve().parent
rows = [json.loads(s) for s in (root.parent/'predictions.jsonl').read_text().splitlines()]
assert len(rows) == 192
model = SmolVLM(image_size=CONFIG['search_image_size'])
cache = {}
with (root/'verified.jsonl').open('w') as out:
    for row in rows:
        q = row['query'].split('+')[0]
        article = 'an' if q[0] in 'aeiou' else 'a'
        question = f'Is this {article} {q}? Answer yes or no.'
        rgb = Image.open(root.parent/'frames'/(row['frame']+'.png')).convert('RGB')
        answers = []
        keep = []
        for box, score, label in row['boxes']:
            if label != q:
                continue
            x,y,r,b = box
            pad = max(r-x,b-y)//8
            crop = rgb.crop((max(0,x-pad), max(0,y-pad), min(rgb.width,r+pad), min(rgb.height,b+pad)))
            key = (row['frame'], tuple(box), question)
            if key not in cache:
                cache[key] = model.infer(crop, question)
            answer = cache[key]
            answers.append([box,answer])
            if grounded(answer):
                keep.append([box,score,label])
        print(json.dumps(dict(row,boxes=keep,answers=answers)),file=out,flush=True)
