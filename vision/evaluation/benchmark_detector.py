#!/usr/bin/env python3
"""Benchmark Florence-2 on one image."""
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

from vision.florence_inference import Florence

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", type=Path, required=True)
parser.add_argument("--query", required=True)
parser.add_argument("--output", type=Path,
                    default=Path(__file__).resolve().parent / "results" / "benchmark")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--warmup", type=int, default=1)
args = parser.parse_args()
query = args.query.strip()
if not query or args.repeats < 1 or args.warmup < 0:
    parser.error("Provide a nonempty query, positive repeats, and nonnegative warmup.")

frame = Image.open(args.image).convert("RGB")
rgb = np.asarray(frame)
detector = Florence()


def run():
    started = perf_counter()
    boxes = detector.boxes(rgb, query)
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
benchmark = dict(model="Florence-2", query=query, image=str(args.image.resolve()),
                 detections=detections, stats=stats)
print(f"Florence-2 | {len(detections)} detections | mean {stats['mean_ms']:.1f} ms | "
      f"median {stats['median_ms']:.1f} ms | p95 {stats['p95_ms']:.1f} ms")

annotated = frame.copy()
draw = ImageDraw.Draw(annotated)
for i, (label, box) in enumerate(detections, 1):
    draw.rectangle(box, outline="#ff8625", width=3)
    draw.text((box[0], max(0, box[1] - 15)), f"{i} {label}",
              fill="white", stroke_width=2, stroke_fill="black")
buffer = BytesIO()
annotated.save(buffer, format="PNG")
image = b64encode(buffer.getvalue()).decode("ascii")

args.output.mkdir(parents=True, exist_ok=True)
annotated.save(args.output / "detections.png")
(args.output / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
(args.output / "report.html").write_text(f"""<!doctype html>
<meta charset="utf-8"><title>Florence-2 benchmark</title>
<h2>Florence-2 benchmark · {escape(query)}</h2>
<table border="1" cellpadding="4">
<tr><th>Detections</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>P95</th></tr>
<tr><td>{len(detections)}</td><td>{stats['mean_ms']:.1f} ms</td>
<td>{stats['median_ms']:.1f} ms</td><td>{stats['min_ms']:.1f} ms</td>
<td>{stats['max_ms']:.1f} ms</td><td>{stats['p95_ms']:.1f} ms</td></tr>
</table>
<p>Grounding + crop caption · warmup {args.warmup} · {len(times)} runs</p>
<img src="data:image/png;base64,{image}" style="max-width:100%">
""")
print(args.output.resolve() / "report.html")
