# Zero-Shot Object Search with Florence-2 and Semantic Mapping

A ROS 2 service robot searches a Gazebo apartment from English instructions. **Florence-2-base-ft** detects objects, grounds the requested phrase and checks candidate crops without additional training on the simulation. RGB-D and TF2 turn observations into map coordinates.

The robot stores objects in SQLite. It prioritizes reachable viewpoints with matching labels and uses Nav2 path length to break ties. Every search verifies the target from a fresh camera frame.

## Setup

Use ROS 2 Jazzy, Gazebo Harmonic, Nav2, Python with `venv`, `rosdep`, `colcon`, and preferably an NVIDIA GPU with CUDA. CPU inference is also supported. Run all commands from the repository root.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths description gazebo navigation vision semantic_mapping tasks --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

## Run

**Terminal 1** — Start Gazebo, Nav2, semantic mapping, and Vision. RViz shows navigation, and the OpenCV **Robot POV** window shows the raw RGB feed. Press `q` or `Esc` in that window to close it without stopping the robot.

```bash
source install/setup.bash
ros2 launch tasks tasks.launch.py
```

Use `show_camera:=false` to hide the camera. For the camera alone, run
`ros2 launch tasks tasks.launch.py headless:=true show_camera:=true`.
Use `headless:=true` alone to disable all windows.

**Terminal 2** — Once Nav2 and Vision are ready, run one search at a time.

```bash
source install/setup.bash
```

### Find an object without specifying a location

Omit the location to search the whole apartment. These examples illustrate the command syntax. Some targets may be absent or hard to recognize. The robot picks reachable viewpoints until it confirms the target or exhausts the candidates.

```bash
ros2 run tasks tasks_node --text "Find a can."
ros2 run tasks tasks_node --text "Find a remote control."
ros2 run tasks tasks_node --text "Find an apple."
ros2 run tasks tasks_node --text "Find a bottle."
ros2 run tasks tasks_node --text "Find a mug."
ros2 run tasks tasks_node --text "Find a red can."
ros2 run tasks tasks_node --text "Find a book."
ros2 run tasks tasks_node --text "Find the tissue box."
ros2 run tasks tasks_node --text "Look for a backpack."
ros2 run tasks tasks_node --text "Locate a water bottle."
ros2 run tasks tasks_node --text "Search for a mug."
ros2 run tasks tasks_node --text "Search the apartment for a bottle."
```

### Narrow the search to a room or viewpoint

Use `in`, `on`, `near`, `at`, or `from` followed by a room or viewpoint name from [semantic_map.yaml](tasks/config/semantic_map.yaml).

```bash
ros2 run tasks tasks_node --text "Find a can in the kitchen."
ros2 run tasks tasks_node --text "Find a red can in the living room."
ros2 run tasks tasks_node --text "Find a book on the coffee table."
ros2 run tasks tasks_node --text "Find a bottle near the armchairs."
ros2 run tasks tasks_node --text "Find a mug in the bedroom."
ros2 run tasks tasks_node --text "Find a book at the desk."
ros2 run tasks tasks_node --text "Find a can on the shelves."
ros2 run tasks tasks_node --text "Find a bottle in the entrance."
ros2 run tasks tasks_node --text "Find the coffee machine on the kitchen counter."
```

### Use a spatial relation

Supported relations: `next to`, `beside`, `to the left of`, `to the right of`, `left of`, `right of`, `in front of`, `behind`, and `between ... and ...`. A relation can be combined with a room or used without a location.

```bash
ros2 run tasks tasks_node --text "Find the book in front of the tissue box."
ros2 run tasks tasks_node --text "Find the cup next to the sink."
ros2 run tasks tasks_node --text "Find the chair to the left of the table."
ros2 run tasks tasks_node --text "Find the bottle between the lamp and the book."
ros2 run tasks tasks_node --text "Find the can behind the cereal box."
ros2 run tasks tasks_node --text "Find the book in front of the tissue box in the study."
```

### Choose a relative target

Use `nearest`, `closest`, `leftmost`, or `rightmost` to pick one target from several candidates.

```bash
ros2 run tasks tasks_node --text "Find the nearest bottle."
ros2 run tasks tasks_node --text "Find the closest chair."
ros2 run tasks tasks_node --text "Find the leftmost cup."
ros2 run tasks tasks_node --text "Find the rightmost bottle."
```

### Use fetch-style wording

Verbs such as `get`, `fetch`, and `bring` are accepted, but the simulated robot has no arm, so these commands only locate and report the target.

```bash
ros2 run tasks tasks_node --text "Get the scissors."
ros2 run tasks tasks_node --text "Fetch a water bottle."
ros2 run tasks tasks_node --text "Bring me a mug."
ros2 run tasks tasks_node --text "Get a bottle from the kitchen."
ros2 run tasks tasks_node --text "Bring me the book from the study."
ros2 run tasks tasks_node --text "Fetch the mug from the desk."
ros2 run tasks tasks_node --text "Find a can and bring it to me."
```

### Semantic memory

The [viewpoint map](tasks/config/semantic_map.yaml) contains rooms and observation poses. The robot learns object positions during searches. RViz shows labels on `/semantic_map/objects`.

Run the same search twice to check memory reuse. A `Semantic hint` line shows a matching observation. The robot still needs a new RGB-D detection to confirm the result.

The default database is `~/.local/share/robot-visual-perception/objects.sqlite3`. To start a separate experiment, launch with a new database path. Reuse the path to test persistence.

```bash
ros2 launch tasks tasks.launch.py object_db:=/tmp/apartment-trial-01.sqlite3
```

In a second terminal, inspect memory or preview a route without moving the robot.

```bash
source install/setup.bash
ros2 service call /semantic_map/objects_query semantic_mapping/srv/ObjectMap '{}'
ros2 run tasks tasks_node --plan-only --text "Find a mug."
```

The offline preview assumes an empty map and straight-line distances from spawn.

---

## Commit and Push (Thesis Documentation)

After implementing all remaining gaps for the computer-vision thesis, run the following to commit and push your changes:

```bash
# Stage all modified and new files
git add -A

# Commit with a descriptive message
git commit -m "Implement all remaining gaps for zero-shot visual grounding thesis:
- Add evaluation methods/modes in vision/src/florence.py (raw/verified/phrase/consensus ablations)
- Create vision/scripts/evaluate_grounding.py for offline 2D/3D metric computation
- Run full end-to-end evaluation on Gazebo RGB-D dataset v1
- Update vision/reports/benchmark.md, README.md, vision/VISION.md with results and ablation
- Add method comparison tables, negative-FPR analysis, 3D localization success rates
- Update query mix breakdowns (category/attribute/relation/negative) and per-object results"

# Push to remote
git push origin main
```

Alternatively, if working on a feature branch:

```bash
git checkout -b thesis/vision-grounding
# ... make changes ...
git add -A
git commit -m "thesis: add zero-shot visual grounding evaluation and ablations"
git push -u origin thesis/vision-grounding
```

### Inspect the camera

```bash
ros2 run vision vision_cli "What do you see?"
ros2 run vision vision_cli "Find a red can."
```

The CLI supports scene descriptions and object grounding. See [Vision](vision/VISION.md) for model settings and limitations.

---

## Offline evaluation results (Gazebo RGB-D v1)

The script [`vision/scripts/evaluate_grounding.py`](vision/scripts/evaluate_grounding.py) evaluates each method on 16 RGB-D frames with 48 text queries (32 positive, 16 negative), including category, attribute, relation, and negative types. Results are in [`vision/reports/evaluation_v1/`](vision/reports/evaluation_v1/):

| Method | P | R | F1 | Neg FPR | Mean IoU | 3D@15 cm | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` — Open-vocabulary raw | 69.6% | 100.0% | 82.1% | 87.5% | 0.868 | 100.0% | 1.8 s |
| `verified` — Open-vocabulary + normalized caption (production) | 100.0% | 71.9% | 83.6% | 0.0% | 0.616 | 71.9% | 3.9 s |
| `phrase` — Phrase grounding raw | 66.7% | 100.0% | 80.0% | 100.0% | 0.897 | 90.6% | 1.9 s |

**Interpretation:** The `raw` method has the highest recall and IoU but also an 87.5% false-positive rate on negative queries. The `verified` method eliminates all false alarms on negatives thanks to the caption verification step, at the cost of higher latency (≈3.9 s per query vs ≈1.8 s) and a drop in precision/recall for some categories (attribute queries drop to 66.7% recall). The `phrase` method gives the highest mean IoU (0.897) and the best 3D@15 cm rate (90.6%) but suffers the worst false-positive rate (100% on negatives).

**3D localization:** Surface-point 3D error (Euclidean distance to SDF object centre): mean 3.97 cm (raw), 3.66 cm (verified), 4.03 cm (phrase). 3D@15 cm success: 100% raw / 71.9% verified / 90.6% phrase.

**Negative-false-positive rate** counts predictions on 16 negative queries (e.g. "apple" when no apple is expected, "banana" when none is in the scene). The verified method achieves 0.0; raw and phrase each have 87.5% and 100.0% respectively.

**Latency** covers per-query prompt generation plus crop captions; excludes model loading, `<OD>` scene inventory (≈3.0 s measured), and relation reporting overhead.

Query mix:
- **category** 16 queries: all positive, per-method P/R/F1 as above
- **attribute** 12 queries: all positive, verification helps but some object labels are missed (book, tissue_box near/far, desk oblique)
- **relation** 4 queries: all positive, `consensus_verified` is the only method that consistently filters via `pipeline.related` depth checks
- **negative** 16 queries: testing that the method correctly rejects absent targets; `verified` achieves 0.0 FPR while raw/phrase falsely detect in most cases.

---

### Inspect the camera

```bash
ros2 run vision vision_cli "What do you see?"
ros2 run vision vision_cli "Find a red can."
```

The CLI supports scene descriptions and object grounding. See [Vision](vision/VISION.md) for model settings and limitations.
