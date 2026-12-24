"""Run from workspace root using .venv-vision/bin/python after sourcing ROS and install."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from vision.detector import Grounder, YoloWorldGrounder
from vision.pipeline import detection_terms

root = Path(__file__).resolve().parent
if '--holdout' in sys.argv:
    root = root / 'holdout'
frames = {p.stem: np.asarray(Image.open(p).convert('RGB'))
          for p in sorted((root / 'frames').glob('*.png'))}
queries = ['can', 'bottle', 'apple', 'mug', 'remote control', 'book', 'tissue box']
extra = '--soda' in sys.argv
filename = 'soda.jsonl' if extra else 'predictions.jsonl'
with (root / filename).open('w') as out:
    for model, factory in [('owlvit', Grounder), ('yolo-world', YoloWorldGrounder)]:
        detector = factory()
        for query in (['soda can'] if extra else queries + ['book+context']):
            terms = detection_terms('book', '') if query == 'book+context' else (query,)
            for i, (name, rgb) in enumerate(frames.items()):
                start = perf_counter()
                boxes = detector.detect(rgb, terms)
                ms = (perf_counter() - start) * 1000
                row = dict(model=model, frame=name, query=query, terms=terms,
                           first=i == 0, ms=ms, boxes=boxes)
                print(json.dumps(row), file=out, flush=True)
            print(model, query, flush=True)
        del detector
