# Robot Visual Perception

Open-vocabulary object search in a simulated apartment using **OWL-ViT** for detection and **SmolVLM** for verification. The robot uses RGB-D data to locate objects on the map and Nav2 to move between viewpoints.

On [12 simulated images](vision/reports/benchmark.md), OWL-ViT found 18 of 21 targets after verification.

## Setup

Use ROS 2 Jazzy, Gazebo Harmonic, Nav2, Python with `venv`, `rosdep`, `colcon`, and an NVIDIA GPU with CUDA. Run all commands from the repository root.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths description gazebo navigation vision tasks --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

## Run

**Terminal 1** — Start Gazebo, Nav2, and Vision. Append `headless:=true` to run without a GUI.

```bash
source install/setup.bash
ros2 launch tasks tasks.launch.py
```

**Terminal 2** — Once Nav2 and Vision are ready, run one search at a time.

```bash
source install/setup.bash
```

### Find an object without specifying a location

Omit the location to search the whole apartment. The robot picks reachable viewpoints until it confirms the target or exhausts the candidates.

```bash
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

### Options

```bash
# Preview the plan without starting ROS or moving the robot.
ros2 run tasks tasks_node --plan-only --text "Find a mug."

# Override the default OWL-ViT proposal threshold in (0, 1].
ros2 run tasks tasks_node --threshold 0.08 --text "Find a can in the kitchen."

# Store RGB observations in a custom directory (default: ~/.cache/athomesim/viewpoints).
ros2 run tasks tasks_node --visual-memory /tmp/athomesim-viewpoints --text "Find a bottle."
```

### Ask about the current camera view

```bash
ros2 run vision vision_cli "What do you see?"
ros2 run vision vision_cli "Is there a mug on the table?"
ros2 run vision vision_cli
```

Without a question, `vision_cli` runs interactively.

Edit [vision settings](vision/config.yaml) or [search locations](tasks/config/semantic_map.yaml) to customize the experiment.
