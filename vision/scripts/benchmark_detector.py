#!/usr/bin/env python3
"""Benchmark OWL-ViT detection latency and results on one RGB image."""
import argparse
import json
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from vision.detector import CONFIG, Grounder

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", type=Path, required=True)
parser.add_argument("--query", required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--warmup", type=int, default=1)
parser.add_argument("--threshold", type=float, default=CONFIG["owlvit"]["threshold"])
args = parser.parse_args()
query = args.query.strip()
if not query or args.repeats < 1 or args.warmup < 0:
    parser.error("Provide a nonempty query, positive repeats, and nonnegative warmup.")

frame = Image.open(args.image).convert("RGB")
rgb = np.asarray(frame)
detector = Grounder(args.threshold)


def run():
    started = perf_counter()
    boxes = detector.detect(rgb, (query,))
    return boxes, (perf_counter() - started) * 1000


for _ in range(args.warmup):
    run()
times = []
for _ in range(args.repeats):
    detections, duration = run()
    times.append(duration)

stats = dict(mean_ms=mean(times), median_ms=median(times), min_ms=min(times),
             max_ms=max(times), p95_ms=quantiles(times, n=20, method="inclusive")[18]
             if len(times) > 1 else times[0], repeats=len(times))
benchmark = dict(model="OWL-ViT", query=query, image=str(args.image.resolve()),
                 threshold=args.threshold, detections=detections, stats=stats)
print(f"OWL-ViT | {len(detections)} detections | mean {stats['mean_ms']:.1f} ms | "
      f"median {stats['median_ms']:.1f} ms | p95 {stats['p95_ms']:.1f} ms")

annotated = frame.copy()
draw = ImageDraw.Draw(annotated)
for i, (box, score, label) in enumerate(detections, 1):
    draw.rectangle(box, outline="#ff8625", width=3)
    draw.text((box[0], max(0, box[1] - 15)), f"{i} {label} {score:.3f}",
              fill="white", stroke_width=2, stroke_fill="black")
buffer = BytesIO()
annotated.save(buffer, format="PNG")
image = b64encode(buffer.getvalue()).decode("ascii")

args.output.mkdir(parents=True, exist_ok=True)
(args.output / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
(args.output / "report.html").write_text(f"""<!doctype html>
<meta charset="utf-8"><title>OWL-ViT benchmark</title>
<h2>OWL-ViT benchmark · {escape(query)}</h2>
<table border="1" cellpadding="4">
<tr><th>Detections</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>P95</th></tr>
<tr><td>{len(detections)}</td><td>{stats['mean_ms']:.1f} ms</td>
<td>{stats['median_ms']:.1f} ms</td><td>{stats['min_ms']:.1f} ms</td>
<td>{stats['max_ms']:.1f} ms</td><td>{stats['p95_ms']:.1f} ms</td></tr>
</table>
<p>Threshold {args.threshold:.2f} · warmup {args.warmup} · {len(times)} runs</p>
<img src="data:image/png;base64,{image}" style="max-width:100%">
""")
print(args.output.resolve() / "report.html")
