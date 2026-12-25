# Finding Object — Florence-2 Zero-Shot Visual Grounding

## Setup

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths vision --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

## Jalankan finding object

**Terminal 1** — jalankan layanan persepsi (default topik RGB `/camera/image`):

```bash
source install/setup.bash
ros2 launch vision vision.launch.py
```

**Terminal 2** — cari objek dengan query teks:

```bash
source install/setup.bash
ros2 run vision vision_cli "Find a red can."
ros2 run vision vision_cli "Find a mug."
ros2 run vision vision_cli "Find a bottle on the table."
```

Topik kamera lain:

```bash
ros2 launch vision vision.launch.py image_topic:=/my_camera/image
```

Layanan langsung untuk RGB-D + intrinsics: `/vision/locate` ([Locate.srv](vision/srv/Locate.srv)), menghasilkan `box` (2D xyxy) dan `point` (3D).
