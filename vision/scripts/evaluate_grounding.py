#!/usr/bin/env python3
"""Evaluate Florence-2 grounding ablations and RGB-D localization on dataset_v1.

The script is offline: it reads the captured RGB-D frames and annotations, runs
each grounding method with shared prompt/caption caches, and writes metrics,
per-query predictions, and a Markdown report.
"""
import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from vision import pipeline
from vision.florence import Florence, GROUND, PHRASE

METHOD_INFO = {
    "raw": ("Open-vocabulary raw", (GROUND,)),
    "strict": ("Open-vocabulary + strict caption", (GROUND,)),
    "verified": ("Open-vocabulary + normalized caption (production)", (GROUND,)),
    "phrase": ("Phrase grounding raw", (PHRASE,)),
    "phrase_verified": ("Phrase grounding + normalized caption", (PHRASE,)),
    "consensus": ("Two-prompt consensus (IoU>=0.4)", (GROUND, PHRASE)),
    "consensus_verified": ("Two-prompt consensus + normalized caption", (GROUND, PHRASE)),
}
METHODS = list(METHOD_INFO)
QUERY_TYPES = ("category", "attribute", "relation", "negative")


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area = lambda box: max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return inter / (area(a) + area(b) - inter)


def p95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))]


def safe_mean(values):
    return statistics.fmean(values) if values else None


def safe_median(values):
    return statistics.median(values) if values else None


class Evaluator:
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.annotations = json.loads((self.dataset_path / "annotations.json").read_text())
        self.frames = {f["id"]: f for f in self.annotations["frames"]}
        self.images = {}
        self.depths = {}
        self.intrinsics = {}
        self.camera_poses = {}
        for frame_id, frame in self.frames.items():
            self.images[frame_id] = np.asarray(
                Image.open(self.dataset_path / frame["rgb"]).convert("RGB")
            )
            self.depths[frame_id] = np.load(self.dataset_path / frame["depth"])
            self.intrinsics[frame_id] = list(frame["camera_info"]["k"])
            self.camera_poses[frame_id] = np.asarray(frame["camera_pose"], dtype=float)

        self.detector = None
        self.proposal_cache = {}
        self.caption_cache = defaultdict(dict)
        self.caption_costs = defaultdict(dict)
        self.od_time = None

    def load_detector(self):
        if self.detector is None:
            started = time.perf_counter()
            self.detector = Florence()
            self.load_seconds = time.perf_counter() - started
        return self.detector

    def bundle(self, frame_id, query, prompts):
        """Return cached raw proposals and measured prompt latencies."""
        key = (frame_id, query)
        entry = self.proposal_cache.setdefault(key, {})
        for prompt, kind in ((GROUND, "open"), (PHRASE, "phrase")):
            if prompt not in prompts or kind in entry:
                continue
            started = time.perf_counter()
            candidates = self.detector.candidates(self.images[frame_id], query, prompt)
            entry[kind] = (candidates, time.perf_counter() - started)
        return entry

    def method_boxes(self, frame_id, query, method):
        """Run one grounding method for a single text query.

        Returns (boxes, latency_seconds). Prompt/caption caches are per evaluation
        frame; latency uses measured original generation times so cached replay
        does not make the ablation latency artificially zero.
        """
        prompts = METHOD_INFO[method][1]
        entry = self.bundle(frame_id, query, prompts)
        rgb = self.images[frame_id]
        cap_cache = self.caption_cache[frame_id]
        cap_costs = self.caption_costs[frame_id]
        open_candidates, open_time = entry.get("open", ([], 0.0))
        phrase_candidates, phrase_time = entry.get("phrase", ([], 0.0))

        def verify(candidates, normalize=True):
            unique = list(dict.fromkeys(box for _, box in candidates))
            verified = self.detector.verify(
                rgb, candidates, query, normalize=normalize,
                caption_cache=cap_cache, caption_costs=cap_costs,
            )
            caption_time = sum(cap_costs.get(box, 0.0) for box in unique)
            return verified, caption_time

        if method == "raw":
            return open_candidates, open_time
        if method == "strict":
            boxes, caption_time = verify(open_candidates, normalize=False)
            return boxes, open_time + caption_time
        if method == "verified":
            boxes, caption_time = verify(open_candidates, normalize=True)
            return boxes, open_time + caption_time
        if method == "phrase":
            return phrase_candidates, phrase_time
        if method == "phrase_verified":
            boxes, caption_time = verify(phrase_candidates, normalize=True)
            return boxes, phrase_time + caption_time
        agreed = self.detector.consensus(open_candidates, phrase_candidates)
        if method == "consensus":
            return agreed, open_time + phrase_time
        boxes, caption_time = verify(agreed, normalize=True)
        return boxes, open_time + phrase_time + caption_time

    def project_boxes(self, frame_id, boxes):
        depth, k = self.depths[frame_id], self.intrinsics[frame_id]
        result = []
        for box in boxes:
            int_box = tuple(int(round(v)) for v in box)
            point = pipeline.project(depth, k, int_box)
            result.append((box, None if point is None else tuple(point)))
        return result

    def evaluate_query(self, query, method):
        frame_id = query["frame"]
        relation = query.get("relation", "")
        selector = query.get("selector", "")
        references = query.get("references", [])
        started = time.perf_counter()
        target_boxes_raw, latency = self.method_boxes(frame_id, query["target"], method)
        raw_boxes = [box for _, box in target_boxes_raw]

        reference_groups = []
        for reference in references:
            ref_boxes, ref_latency = self.method_boxes(frame_id, reference, method)
            latency += ref_latency
            reference_groups.append(self.project_boxes(frame_id, [b for _, b in ref_boxes]))

        projected = self.project_boxes(frame_id, raw_boxes)
        filtered = []
        for box, point in projected:
            if not relation:
                filtered.append((box, point))
                continue
            if point is None:
                continue
            if relation == "between":
                ok = len(reference_groups) == 2 and any(
                    pipeline.related(point, "between", [a[1], b[1]])
                    for a in reference_groups[0] if a[1] is not None
                    for b in reference_groups[1] if b[1] is not None
                )
            else:
                ok = any(
                    pipeline.related(point, relation, [ref[1]])
                    for group in reference_groups
                    for ref in group if ref[1] is not None
                )
            if ok:
                filtered.append((box, point))

        pred_boxes = [box for box, _ in filtered]
        valid = [(box, point) for box, point in filtered if point is not None]

        def rank(item):
            box, point = item
            if selector == "leftmost":
                return (box[0] + box[2]) / 2.0
            if selector == "rightmost":
                return -(box[0] + box[2]) / 2.0
            return math.sqrt(sum(v * v for v in point))

        selected = min(valid, key=rank) if valid else None
        selected_box = None if selected is None else [float(v) for v in selected[0]]
        selected_point = None if selected is None else selected[1]

        expected = bool(query["expected"])
        gt_bbox = query.get("gt_bbox")
        best_iou = None
        has_correct_box = False
        selected_iou = None
        selected_correct = False
        error_3d = None
        pred_world = None
        if expected and gt_bbox is not None:
            best_iou = max((box_iou(box, gt_bbox) for box in pred_boxes), default=0.0)
            has_correct_box = bool(pred_boxes) and best_iou >= 0.5
            if selected_box is not None:
                selected_iou = box_iou(selected_box, gt_bbox)
                selected_correct = selected_iou >= 0.5
        if selected_point is not None:
            homogeneous = np.array([selected_point[0], selected_point[1],
                                    selected_point[2], 1.0])
            world = (self.camera_poses[frame_id] @ homogeneous)[:3]
            pred_world = [float(v) for v in world]
            if expected and query.get("gt_point") is not None:
                error_3d = float(np.linalg.norm(world - np.asarray(query["gt_point"], dtype=float)))

        failure = None
        if not expected:
            if raw_boxes:
                failure = "false_positive"
        else:
            if not raw_boxes:
                failure = "no_detection"
            elif not pred_boxes:
                failure = "relation_mismatch" if relation else "no_consistent_box"
            elif not has_correct_box:
                failure = "wrong_box"
            elif selected_box is None:
                failure = "no_valid_depth"
            elif not selected_correct:
                failure = "selected_wrong_box"
            elif error_3d is None:
                failure = "no_3d_estimate"

        elapsed = time.perf_counter() - started
        # Prefer measured component sum for analysis; wall time is kept for diagnostics.
        latency_ms = latency * 1000.0
        return {
            **query,
            "method": method,
            "target_query": query["target"],
            "pred_boxes": [[float(v) for v in box] for box in pred_boxes],
            "raw_pred_boxes": [[float(v) for v in box] for box in raw_boxes],
            "pred_count": len(pred_boxes),
            "selected_box": selected_box,
            "pred_point_world": pred_world,
            "reference_counts": [len(group) for group in reference_groups],
            "best_iou": best_iou,
            "has_correct_box": has_correct_box,
            "selected_iou": selected_iou,
            "selected_correct": selected_correct,
            "error_3d": error_3d,
            "failure": failure,
            "latency_ms": latency_ms,
            "wall_seconds": elapsed,
        }

    def run(self, methods, limit=None):
        self.load_detector()
        queries = self.annotations["queries"]
        if limit:
            queries = queries[:limit]
        # Optional QC measurement of the scene inventory call used by production Locate.
        started = time.perf_counter()
        self.detector.boxes(self.images[queries[0]["frame"]])
        self.od_time = time.perf_counter() - started

        all_rows = {}
        for method in methods:
            rows = []
            method_started = time.perf_counter()
            for index, query in enumerate(queries, 1):
                row = self.evaluate_query(query, method)
                rows.append(row)
                print(
                    f"[{method}] {index:02d}/{len(queries)} {query['id']} "
                    f"{query['frame']} {query['query']!r} -> "
                    f"{row['pred_count']} box(es), failure={row['failure']} "
                    f"({row['latency_ms']:.0f} ms)",
                    flush=True,
                )
            print(f"[{method}] elapsed {time.perf_counter() - method_started:.1f}s", flush=True)
            all_rows[method] = rows
        return all_rows


def summarize(rows):
    positives = [r for r in rows if r["expected"]]
    negatives = [r for r in rows if not r["expected"]]
    predicted = [r for r in rows if r["pred_count"] > 0]
    tp = sum(1 for r in positives if r["has_correct_box"])
    precision = tp / len(predicted) if predicted else None
    recall = tp / len(positives) if positives else None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    elif positives:
        f1 = 0.0
    else:
        f1 = None
    neg_fp = sum(1 for r in negatives if r["pred_count"] > 0)
    neg_fpr = neg_fp / len(negatives) if negatives else None

    selected_rows = [r for r in rows if r["selected_box"] is not None]
    selected_tp = sum(1 for r in positives if r["selected_correct"])
    selected_precision = selected_tp / len(selected_rows) if selected_rows else None
    selected_recall = selected_tp / len(positives) if positives else None
    if (selected_precision is not None and selected_recall is not None
            and selected_precision + selected_recall > 0):
        selected_f1 = (2 * selected_precision * selected_recall
                       / (selected_precision + selected_recall))
    elif positives:
        selected_f1 = 0.0
    else:
        selected_f1 = None

    ious = [r["best_iou"] if r["best_iou"] is not None else 0.0 for r in positives]
    selected_ious = [r["selected_iou"] if r["selected_iou"] is not None else 0.0
                     for r in positives]
    errors = [r["error_3d"] for r in positives if r["error_3d"] is not None]
    success = {}
    for threshold in (0.05, 0.10, 0.15, 0.25, 0.50):
        key = f"{int(round(threshold * 100))}cm"
        success[key] = (sum(1 for e in errors if e <= threshold) / len(positives)
                        if positives else None)
    latencies = [r["latency_ms"] for r in rows]
    return {
        "queries": len(rows),
        "positives": len(positives),
        "negatives": len(negatives),
        "predicted_queries": len(predicted),
        "true_positive_queries": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negative_false_positives": neg_fp,
        "negative_false_positive_rate": neg_fpr,
        "mean_best_iou": safe_mean(ious),
        "selected_queries": len(selected_rows),
        "selected_true_positives": selected_tp,
        "selected_precision": selected_precision,
        "selected_recall": selected_recall,
        "selected_f1": selected_f1,
        "selected_mean_iou": safe_mean(selected_ious),
        "localization_with_3d": len(errors),
        "localization_coverage": len(errors) / len(positives) if positives else None,
        "mean_3d_error_m": safe_mean(errors),
        "median_3d_error_m": safe_median(errors),
        "localization_success": success,
        "latency_mean_ms": safe_mean(latencies),
        "latency_median_ms": safe_median(latencies),
        "latency_p95_ms": p95(latencies),
    }


def pct(value, digits=1):
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def ms(value):
    return "—" if value is None else f"{value:.0f}"


def build_metrics(evaluator, all_rows, methods):
    queries = evaluator.annotations["queries"]
    objects = evaluator.annotations.get("objects", {})
    method_metrics = {}
    for method in methods:
        rows = all_rows[method]
        by_type = {}
        for query_type in QUERY_TYPES:
            subset = [r for r in rows if r["query_type"] == query_type]
            if subset:
                by_type[query_type] = summarize(subset)
        by_object = {}
        for object_id in objects:
            subset = [r for r in rows if r["expected"] and r.get("expected_object") == object_id]
            if subset:
                by_object[object_id] = summarize(subset)
        failures = []
        for row in rows:
            if row["failure"] or (row["error_3d"] is not None and row["error_3d"] > 0.15):
                failures.append({
                    "id": row["id"],
                    "frame": row["frame"],
                    "query": row["query"],
                    "query_type": row["query_type"],
                    "failure": row["failure"],
                    "expected_object": row.get("expected_object"),
                    "pred_count": row["pred_count"],
                    "raw_pred_count": len(row["raw_pred_boxes"]),
                    "best_iou": row["best_iou"],
                    "selected_iou": row["selected_iou"],
                    "error_3d": row["error_3d"],
                })
        method_metrics[method] = {
            "description": METHOD_INFO[method][0],
            "overall": summarize(rows),
            "by_type": by_type,
            "by_object": by_object,
            "failures": failures,
        }
    positives = sum(1 for q in queries if q["expected"])
    return {
        "dataset": evaluator.annotations.get("dataset"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": evaluator.detector.device,
        "frames": len(evaluator.frames),
        "queries": len(queries),
        "positive_queries": positives,
        "negative_queries": len(queries) - positives,
        "query_types": {
            t: sum(1 for q in queries if q["query_type"] == t)
            for t in QUERY_TYPES
        },
        "objects": objects,
        "methods": method_metrics,
        "measurement_notes": {
            "latency": "Per-query grounding latency (mean/median/P95), including prompt "
                       "generation and crop captions needed by that method; excludes model "
                       "loading, scene inventory <OD>, and relation report overhead.",
            "inventory_od_ms": evaluator.od_time * 1000.0 if evaluator.od_time else None,
            "selection": "Selected box/point follows pipeline.locate: nearest projected "
                         "candidate by optical distance after optional relation filtering; "
                         "relation queries also ground reference phrases with the same method.",
            "metrics": "Precision/recall/F1 are query-level: a positive query is a TP when "
                       "any predicted box reaches IoU>=0.5; queries with any prediction form "
                       "the precision denominator; negative queries with any prediction are "
                       "false alarms. 3D success is Euclidean error of the selected surface "
                       "point to SDF object centre, with missing estimates counted as misses.",
        },
    }


def write_report(metrics, output_dir):
    methods = list(metrics["methods"])
    prod = "verified" if "verified" in methods else methods[0]
    lines = [
        "# Zero-Shot Visual Grounding Evaluation — Gazebo RGB-D v1",
        "",
        f"Generated: {metrics['generated_at']}  ",
        f"Device: `{metrics['device']}` · Frames: {metrics['frames']} · "
        f"Queries: {metrics['queries']} ({metrics['positive_queries']} positive, "
        f"{metrics['negative_queries']} negative)",
        "",
        "Dataset: 16 RGB-D frames captured in Gazebo with visible-2D bounding boxes "
        "from `boundingbox_camera` and object positions from SDF (`apartment.sdf`). "
        "Ground truth is used only for scoring; no GT labels or class lists are passed "
        "to Florence-2.",
        "",
        "Query mix: " + ", ".join(
            f"{name} {count}" for name, count in metrics["query_types"].items()
        ) + ".",
        "",
        "## Method comparison",
        "",
        "| Method | P | R | F1 | Neg FPR | Mean IoU | Selected acc. | 3D@10 cm | 3D@15 cm | 3D@25 cm | Median 3D error | Mean latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        m = metrics["methods"][method]
        o = m["overall"]
        lines.append(
            f"| `{method}` — {m['description']} | {pct(o['precision'])} | "
            f"{pct(o['recall'])} | {pct(o['f1'])} | "
            f"{pct(o['negative_false_positive_rate'])} | {num(o['mean_best_iou'])} | "
            f"{pct(o['selected_recall'])} | "
            f"{pct(o['localization_success']['10cm'])} | "
            f"{pct(o['localization_success']['15cm'])} | "
            f"{pct(o['localization_success']['25cm'])} | "
            f"{num(o['median_3d_error_m'])} m | {ms(o['latency_mean_ms'])} ms |"
        )

    lines += [
        "",
        "Notes: Precision/recall/F1 are query-level. A positive query is a true "
        "positive when any predicted box reaches IoU ≥ 0.5; any prediction on a "
        "negative query is a false alarm. `Selected acc.` is the 2D IoU ≥ 0.5 hit "
        "rate for the depth-ranked box chosen by the pipeline. 3D error compares "
        "the projected surface point (transformed with `camera_pose` from TF) with "
        "the SDF object centre; missing depth/candidates count as failures.",
        "",
        "Latency covers the model calls used by each method per query (prompt "
        "generation plus crop captions). It excludes model loading, `<OD>` scene "
        "inventory, and relation reporting overhead; the independently measured "
        f"`<OD>` call took {ms(metrics['measurement_notes']['inventory_od_ms'])} ms.",
        "",
        "### Ablation interpretation",
        "",
        "- `raw` → `strict` → `verified`: isolates crop-caption verification and "
        "plural/singular token normalization.",
        "- `phrase` vs `phrase_verified`: tests whether the same caption check works "
        "with the phrase-grounding prompt.",
        "- `consensus` / `consensus_verified`: requires both prompt families to agree "
        "(IoU ≥ 0.4) before optional caption verification.",
        "",
        f"## Breakdown by query type — production method (`{prod}`)",
        "",
        "| Query type | n | Pos | Neg | P | R | F1 | Neg FPR | Selected acc. | 3D@15 cm | Median 3D error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for query_type, m in metrics["methods"][prod]["by_type"].items():
        lines.append(
            f"| {query_type} | {m['queries']} | {m['positives']} | {m['negatives']} | "
            f"{pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | "
            f"{pct(m['negative_false_positive_rate'])} | "
            f"{pct(m['selected_recall'])} | {pct(m['localization_success']['15cm'])} | "
            f"{num(m['median_3d_error_m'])} m |"
        )

    lines += [
        "",
        f"## Per-object positives — production method (`{prod}`)",
        "",
        "| Object | Label | n | Recall@0.5 | Mean IoU | Selected acc. | 3D@15 cm | Median 3D error |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for object_id, m in metrics["methods"][prod]["by_object"].items():
        meta = metrics["objects"].get(object_id, {})
        query_object = None
        # Object metadata keyed by label id; use first matching object entry.
        for value in metrics["objects"].values():
            if value.get("object") == object_id:
                query_object = value
                break
        label = query_object.get("label", "") if query_object else ""
        lines.append(
            f"| `{object_id}` | {label} | {m['queries']} | {pct(m['recall'])} | "
            f"{num(m['mean_best_iou'])} | {pct(m['selected_recall'])} | "
            f"{pct(m['localization_success']['15cm'])} | "
            f"{num(m['median_3d_error_m'])} m |"
        )

    relation_rows = [r for r in metrics["methods"][prod]["failures"]
                     if r["query_type"] == "relation"]
    lines += [
        "",
        "## Spatial-relation queries",
        "",
        "The relation path filters target candidates by `pipeline.related` using "
        "RGB-D projected points for the target and reference phrases, then ranks "
        "consistent candidates by camera distance.",
        "",
        "| Method | Relation recall | Selected acc. | 3D@15 cm | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        rel = metrics["methods"][method]["by_type"].get("relation", {})
        lines.append(
            f"| `{method}` | {pct(rel.get('recall'))} | {pct(rel.get('selected_recall'))} | "
            f"{pct(rel.get('localization_success', {}).get('15cm'))} | {pct(rel.get('f1'))} |"
        )

    lines += [
        "",
        f"## Failure and high-error cases — production method (`{prod}`)",
        "",
    ]
    failures = metrics["methods"][prod]["failures"]
    if not failures:
        lines.append("No failures or 3D errors above 15 cm.")
    else:
        lines.append("| Query | Frame | Text | Type | Reason | Pred / raw | Best IoU | Selected IoU | 3D error |")
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
        for row in failures:
            reason = row["failure"] or "3D>15cm"
            lines.append(
                f"| {row['id']} | {row['frame']} | {row['query']} | {row['query_type']} | "
                f"{reason} | {row['pred_count']}/{row['raw_pred_count']} | "
                f"{num(row['best_iou'])} | {num(row['selected_iou'])} | "
                f"{num(row['error_3d'])} m |"
            )

    lines += [
        "",
        "## Notes and limitations",
        "",
        "- 16 frames and 48 queries are a compact, simulation-only evaluation set; "
        "each query is one deterministic Florence-2 decode. Results are indicative, "
        "not a statistical benchmark over many scenes.",
        "- Ground-truth boxes are rendered from Gazebo's visible-2D label sensor and "
        "are only used in this offline scorer. Production ROS nodes never subscribe "
        "to `/camera/gt_boxes` unless `evaluation_camera:=true` is explicitly set.",
        "- 3D error compares a visible surface depth point to the SDF object centre, "
        "so it includes object half-depth/surface offset and sensor noise.",
        "- The evaluator uses cached prompt/caption generations when the same "
        "frame/query pair appears for several methods or relation references; "
        "reported latency uses the original measured component times.",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path(__file__).resolve().parents[1] / "evaluation" / "dataset_v1")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "reports" / "evaluation_v1")
    parser.add_argument("--methods", default=",".join(METHODS),
                        help="Comma-separated method names (default: all)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N queries (smoke testing)")
    args = parser.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for method in methods:
        if method not in METHOD_INFO:
            parser.error(f"Unknown method {method!r}; choose from {METHODS}")
    args.output.mkdir(parents=True, exist_ok=True)

    evaluator = Evaluator(args.dataset)
    all_rows = evaluator.run(methods, limit=args.limit)
    metrics = build_metrics(evaluator, all_rows, methods)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (args.output / "predictions.json").write_text(json.dumps(all_rows, indent=2))
    write_report(metrics, args.output)

    print(f"\nWrote {args.output / 'metrics.json'}")
    print(f"Wrote {args.output / 'predictions.json'}")
    print(f"Wrote {args.output / 'report.md'}")
    print("\nOverall comparison:")
    for method in methods:
        o = metrics["methods"][method]["overall"]
        print(f"  {method:20s} P={pct(o['precision'])} R={pct(o['recall'])} "
              f"F1={pct(o['f1'])} negFPR={pct(o['negative_false_positive_rate'])} "
              f"IoU={num(o['mean_best_iou'])} selAcc={pct(o['selected_recall'])} "
              f"3D@15={pct(o['localization_success']['15cm'])} "
              f"mean={ms(o['latency_mean_ms'])}ms")


if __name__ == "__main__":
    main()
