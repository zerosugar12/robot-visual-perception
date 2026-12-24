#!/usr/bin/env python3
"""Compare CUDA detectors on the same saved RGB frame."""
import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from vision.detector import CONFIG, MODELS, Grounder, YoloWorldGrounder


def measure(detector, rgb, query):
    started = perf_counter()
    detections = detector.detect(rgb, (query,))
    return detections, (perf_counter() - started) * 1000


def render_panel(frame, result, color, scale):
    annotated = frame.copy()
    draw = ImageDraw.Draw(annotated)
    details = []
    for index, (box, score, label) in enumerate(result['detections'], 1):
        x, y, _, _ = box
        draw.rectangle(box, outline=color, width=3)
        draw.text((x, max(0, y - 15)), str(index), fill='white', stroke_width=2, stroke_fill='black')
        details.append(f'<li>{index}. {escape(label)} · skor {score:.3f} · {box}</li>')
    if not details:
        details.append('<li>Tidak ada kandidat di atas ambang.</li>')
    buffer = BytesIO()
    annotated.save(buffer, format='PNG')
    encoded = b64encode(buffer.getvalue()).decode('ascii')
    return (
        f"<section><h2>{result['model']}</h2>"
        f'<img src="data:image/png;base64,{encoded}" alt="Kotak usulan {result["model"]}">'
        f"<p>Ambang {result['threshold']:.2f} · {len(result['detections'])} kandidat</p>"
        f"<ul>{''.join(details)}</ul>"
        f"<p>Putaran pertama {result['first_ms']:.0f} ms<br>"
        f"Median kueri berulang <strong>{result['median_ms']:.0f} ms</strong></p>"
        f'<div class="chart"><span style="width:{100 * result["median_ms"] / scale:.1f}%;'
        f'background:{color}"></span></div></section>'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--query', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--owl-threshold', type=float, default=CONFIG['owlvit']['threshold'])
    parser.add_argument('--yolo-threshold', type=float, default=CONFIG['yolo-world']['threshold'])
    parser.add_argument('--yolo-weights', type=Path, default=MODELS['yolo-world'])
    args = parser.parse_args()
    query = args.query.strip()
    if args.repeats < 1 or not query:
        parser.error('Provide a nonempty query and at least one repeat.')

    frame = Image.open(args.image).convert('RGB')
    rgb = np.asarray(frame)
    results = []
    for name, threshold, factory in (
        ('OWL-ViT', args.owl_threshold, Grounder),
        ('YOLO-World-S', args.yolo_threshold,
         lambda threshold: YoloWorldGrounder(threshold, args.yolo_weights)),
    ):
        detector = factory(threshold)
        _, first_ms = measure(detector, rgb, query)
        durations = []
        for _ in range(args.repeats):
            detections, duration = measure(detector, rgb, query)
            durations.append(duration)
        del detector
        result = dict(model=name, threshold=threshold, detections=detections,
                      first_ms=first_ms, median_ms=median(durations), repeat_ms=durations)
        results.append(result)
        print(json.dumps(result), flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'results.json').write_text(json.dumps(
        dict(image=str(args.image.resolve()), query=query, results=results), indent=2) + '\n')
    scale = max(result['median_ms'] for result in results)
    panels = ''.join(render_panel(frame, result, color, scale) for result, color in
                     zip(results, ('#1976d2', '#c65c16')))
    (args.output / 'report.html').write_text(f'''<!doctype html>
<html lang="id"><meta charset="utf-8"><title>Perbandingan detektor</title>
<style>
body {{font: 15px/1.45 system-ui,sans-serif; margin: 0;}}
main {{display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}}
section {{min-width:0; padding:12px; border:1px solid var(--border,#888);border-radius:8px}}
h2 {{font-size:18px; margin:0 0 8px}}
img {{display:block;width:100%;height:auto;border-radius:4px}}
ul {{padding-left:18px;overflow-wrap:anywhere}}
.chart {{height:10px;background:var(--secondary,#bbb);border-radius:5px;overflow:hidden}}
.chart span {{display:block;height:100%}}
</style>
<p>Kueri <strong>{escape(query)}</strong> · satu frame RGB {frame.width} × {frame.height}
· CUDA FP16 · {args.repeats} pengulangan per model</p>
<main>{panels}</main>
<p>Waktu panggilan detektor mencakup persiapan kueri dan perpindahan model.
Skor proposal memakai skala per model. Kotak belum melalui verifikasi SmolVLM.</p>
</html>''')
    print(args.output.resolve() / 'report.html')


if __name__ == '__main__':
    main()
