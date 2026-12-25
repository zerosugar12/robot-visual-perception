# Finding Objects — Florence-2 Zero-Shot Visual Grounding

## Setup

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths description gazebo navigation vision --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

## Terminal 1

```bash
source install/setup.bash
ros2 launch gazebo gazebo.launch.py
```

## Terminal 2

Once Nav2 and Vision are ready, run one of the search commands.

```bash
source install/setup.bash
ros2 run vision find_object --text "Find a red can."
ros2 run vision find_object --text "Find a blue can."
ros2 run vision find_object --text "Find a mug."
ros2 run vision find_object --text "Find a water bottle."
ros2 run vision find_object --text "Find an apple."
ros2 run vision find_object --text "Find a remote control."
ros2 run vision find_object --text "Find a book."
ros2 run vision find_object --text "Find a tissue box."
```