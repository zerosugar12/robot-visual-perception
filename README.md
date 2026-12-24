# Robot Visual Perception

This project compares **OWL-ViT** and **YOLO-World** for open-vocabulary object search in a simulated apartment. **SmolVLM** verifies candidate objects. The robot uses RGB-D data to locate them on the map and Nav2 to move between viewpoints.

On [12 simulated images](vision/reports/detector_eval/metode.md), OWL-ViT found 18 of 21 targets after verification. YOLO-World found 14. These results measure image detection only.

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
ros2 run tasks tasks_node --text "Find a can in the kitchen."
ros2 run tasks tasks_node --text "Find a red can in the living room."
ros2 run tasks tasks_node --text "Find the book in front of the tissue box in the study."
ros2 run tasks tasks_node --text "Find the nearest bottle."
ros2 run tasks tasks_node --detector yolo-world --text "Find a can in the kitchen."
```

OWL-ViT is the default detector. Add `--plan-only` to preview a search without moving the robot.

To ask about the current camera view, run `ros2 run vision vision_cli "What do you see?"`.

Edit [vision settings](vision/config.yaml) or [search locations](tasks/config/semantic_map.yaml) to customize the experiment.
