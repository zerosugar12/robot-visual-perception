# Robot Visual Perception

Riset ini membandingkan **OWL-ViT** dan **YOLO-World** untuk mencari objek berdasarkan perintah bahasa Inggris di apartemen simulasi Gazebo. Kedua detektor *open-vocabulary* mengusulkan kandidat objek. **SmolVLM** memverifikasi kandidat, lalu robot menggunakan kamera RGB-D untuk menentukan posisi objek di peta.

Pada [evaluasi 12 gambar simulasi](vision/reports/detector_eval/metode.md), OWL-ViT menemukan 18 dari 21 target setelah verifikasi SmolVLM. YOLO-World menemukan 14 dari 21 target. Evaluasi ini hanya mengukur deteksi pada gambar.

## Persiapan sekali

Gunakan ROS 2 Jazzy, Gazebo Harmonic, Nav2, `rosdep`, `colcon`, Python dengan `venv`, dan GPU NVIDIA dengan CUDA. Jalankan dari direktori utama repositori.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths description gazebo navigation vision tasks --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

Model tersimpan di `vision/models/`. Atur parameter deteksi di [vision/config.yaml](vision/config.yaml) dan lokasi pencarian di [tasks/config/semantic_map.yaml](tasks/config/semantic_map.yaml).

## Jalankan pencarian objek

**Terminal 1** — Mulai Gazebo, navigasi Nav2, dan Vision. Tambahkan `headless:=true` untuk berjalan tanpa antarmuka grafis.

```bash
source install/setup.bash
ros2 launch tasks tasks.launch.py
```

**Terminal 2** — Setelah navigasi dan Vision siap, kirim perintah pencarian.

```bash
source install/setup.bash
ros2 run tasks tasks_node --text "Find a can in the kitchen."
```

Detektor bawaan adalah OWL-ViT. Tambahkan `--detector yolo-world` untuk membandingkan hasil atau `--plan-only` untuk melihat rencana tanpa menggerakkan robot.

Untuk bertanya tentang gambar kamera saat ini, jalankan di terminal 2 setelah pencarian selesai.

```bash
ros2 run vision vision_cli "What do you see?"
```
