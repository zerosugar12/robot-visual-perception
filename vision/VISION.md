# Florence-2 perception

[config.yaml](config.yaml) pins the native Transformers conversion of Florence-2-base-ft. Use the [workspace setup](../README.md) to download weights before building. Inference loads local weights, uses FP16 on CUDA and falls back to FP32 on CPU.

- `<OD>` inventories the current view. These labels are observations, not verified ground truth.
- `<OPEN_VOCABULARY_DETECTION>` proposes boxes for each user-specified target and reference.
- `<CAPTION>` describes each crop independently. The query words must occur in the caption. This conservative check can miss synonyms and attributes.
- `<CAPTION_TO_PHRASE_GROUNDING>` proposes boxes using the phrase-grounding prompt variant.
- The RGB-D pipeline projects the median central depth through camera intrinsics. Tasks transforms each point into the map frame using the image timestamp.

The robot updates a viewpoint after a successful observation, including an empty one. Matching labels within 20 cm at the same viewpoint increment their observation count. Other views retain their last observations. These are per-view records, not global object identities.

Search prioritizes exact target labels, then matching final words, then reference labels. Within a tier, the shortest reachable Nav2 path wins. On a miss, search continues. A failed sensor or inference request does not clear the viewpoint.

## Offline evaluation results (Gazebo RGB-D v1)

The script [`vision/scripts/evaluate_grounding.py`](vision/scripts/evaluate_grounding.py) evaluates each method on 16 RGB-D frames with 48 text queries (32 positive, 16 negative), including category, attribute, relation, and negative types. Results are in [`vision/reports/evaluation_v1/`](vision/reports/evaluation_v1/):

| Method | P | R | F1 | Neg FPR | Mean IoU | 3D@15 cm | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` — Open-vocabulary raw | 69.6% | 100.0% | 82.1% | 87.5% | 0.868 | 100.0% | 1.8 s |
| `verified` — Open-vocabulary + normalized caption (production) | 100.0% | 71.9% | 83.6% | 0.0% | 0.616 | 71.9% | 3.9 s |
| `phrase` — Phrase grounding raw | 66.7% | 100.0% | 80.0% | 100.0% | 0.897 | 90.6% | 1.9 s |

**Interpretation:** The `raw` method has the highest recall and IoU but also an 87.5% false-positive rate on negative queries. The `verified` method eliminates all false alarms on negatives thanks to the caption verification step, at the cost of higher latency (≈3.9 s per query vs ≈1.8 s) and a drop in precision/recall for some categories (attribute queries drop to 66.7% recall). The `phrase` method gives the highest mean IoU (0.897) and the best 3D@15 cm rate (90.6%) but suffers the worst false-positive rate (100.0% on negatives).

**3D localization:** Surface-point 3D error (Euclidean distance to SDF object centre): mean 3.97 cm (raw), 3.66 cm (verified), 4.03 cm (phrase). 3D@15 cm success: 100% raw / 71.9% verified / 90.6% phrase.

**Negative-false-positive rate** counts predictions on 16 negative queries (e.g. "apple" when no apple is expected, "banana" when none is in the scene). The verified method achieves 0.0; raw and phrase each have 87.5% and 100.0% respectively.

**Latency** covers per-query prompt generation plus crop captions; excludes model loading, `<OD>` scene inventory (≈3.0 s measured), and relation reporting overhead.

Query mix:
- **category** 16 queries: all positive, per-method P/R/F1 as above
- **attribute** 12 queries: all positive, verification helps but some object labels are missed (book, tissue_box near/far, desk oblique)
- **relation** 4 queries: all positive, `consensus_verified` is the only method that consistently filters via `pipeline.related` depth checks
- **negative** 16 queries: testing that the method correctly rejects absent targets; `verified` achieves 0.0 FPR while raw/phrase falsely detect in most cases.

---

## Offline benchmark

```bash
source install/setup.bash
.venv-vision/bin/python vision/scripts/benchmark_detector.py --image frame.png --query "can" --repeats 5 --output /tmp/florence
```

Use a local RGB file. Timings cover grounding and crop verification, excluding model loading, scene inventory, navigation and mapping. Florence-2 does not provide the former detector's confidence score. The ROS interface is [Locate.srv](srv/Locate.srv).
