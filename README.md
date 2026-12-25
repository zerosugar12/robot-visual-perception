# Finding Object — Florence-2 Zero-Shot Visual Grounding

## Setup

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths description gazebo navigation vision tasks --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

## Jalankan finding object (Gazebo + RViz)

**Terminal 1** — Gazebo, RViz, Nav2, dan Vision:

```bash
source install/setup.bash
ros2 launch tasks tasks.launch.py
```

Sembunyikan jendela kamera: `ros2 launch tasks tasks.launch.py show_camera:=false`.

**Terminal 2** — setelah Nav2 & Vision siap, jalankan pencarian objek:

```bash
source install/setup.bash
ros2 run tasks tasks_node --text "Find a red can."
ros2 run tasks tasks_node --text "Find a mug."
ros2 run tasks tasks_node --text "Find a bottle on the table."
```

Tanpa simulasi (topik RGB-D dari kamera/lain):

```bash
ros2 launch vision vision.launch.py
ros2 run vision vision_cli "Find a red can."
```
