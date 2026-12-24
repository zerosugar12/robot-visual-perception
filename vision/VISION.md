# Riset VLM dan deteksi open-vocabulary

Jalankan perintah berikut dari root workspace. Eksperimen gambar tersimpan
bisa berjalan tanpa Task Manager, Gazebo, dan Nav2. Inferensi memerlukan CUDA.

## Persiapan

Node ROS 2 memakai C++17 dan menjalankan Python di proses yang sama lewat
pybind11. Build memerlukan `python3-dev` dan `pybind11-dev`. Buat virtualenv
dengan Python sistem yang sama dengan ROS 2 sebelum build.

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install --packages-select vision
source install/setup.bash
```

## Model dan konfigurasi

[config.yaml](config.yaml) mengatur lokasi dan sumber model, topik kamera,
ukuran gambar, batas token, ambang deteksi, NMS dan jumlah deteksi maksimum.
Parameter launch seperti `image_size:=512` berlaku untuk proses tersebut.
Task Manager dan evaluasi memakai `search_image_size` untuk verifikasi VLM.

Semua path model relatif terhadap `vision/models/`. Skrip unduhan
menyiapkan SmolVLM di `smolvlm/`, OWL-ViT di `owlvit/`, YOLO-World di
`yolo-world/` dan encoder teks CLIP di `clip/`. Bobot diabaikan Git.
Jalankan skrip setelah clone atau ketika ada model yang belum tersedia.

Dengan `--symlink-install`, mulai ulang proses setelah mengubah konfigurasi.
Untuk instalasi salinan, build ulang setelah mengubah konfigurasi atau model.

## Eksperimen satu gambar

```bash
.venv-vision/bin/python vision/scripts/compare_detectors.py \
  --image vision/reports/detector_eval/frames/a_counter.png \
  --query "can" --repeats 5 --output /tmp/vision-comparison
```

Buka `/tmp/vision-comparison/report.html` untuk melihat kotak dan waktu
inferensi. Perintah ini hanya membandingkan proposal detektor. Untuk
verifikasi SmolVLM, lihat [metode evaluasi](reports/detector_eval/metode.md).
Reproduksi penuh menulis ulang prediksi dan hasil di direktori evaluasi.

CMake memilih `.venv-vision/bin/python` di root workspace jika tersedia.
Untuk memakai virtualenv lain dengan versi Python yang sama, set
`ATHOMESIM_PYTHON` ke path absolut interpreter sebelum menjalankan node.
Secara default, node memuat model lokal secara offline.
Perubahan C++ memerlukan build ulang. Dengan `--symlink-install`, perubahan
Python cukup dengan memulai ulang proses.

## Pembagian C++ dan Python

- [src/main.cpp](src/main.cpp) menjalankan node ROS 2 dengan layanan `/vision/ask`,
  `/vision/ask_image`, dan `/vision/locate`. Jalankan dengan
  `ros2 launch vision vision.launch.py`. Detektor dimuat saat dibutuhkan.
  File yang sama berisi kelas `VisionPipeline` dan `VisionRuntime`, proyeksi
  RGB-D, pemrosesan prompt, relasi spasial, dan verifikasi kandidat.
  CMake mengompilasi file ini menjadi executable `vision_node` dan modul
  `vision.pipeline`. Jalankan build dan source workspace sebelum
  mengimpor modul tersebut, termasuk untuk evaluasi offline.
- `vlm.py` menyediakan `SmolVLM.infer(image, question)` untuk gambar PIL.
- `detector.py` menyediakan `Grounder` (OWL-ViT), `YoloWorldGrounder`, dan
  pengaturan akses GPU bersama.

Untuk eksperimen offline, gunakan API Python dari modul C++ yang sudah dibangun.

```python
from vision.detector import Grounder
from vision.pipeline import VisionPipeline
from vision.vlm import SmolVLM

vlm = SmolVLM(image_size=512)
pipeline = VisionPipeline(Grounder(), vlm.ask_rgb)
# rgb berupa array uint8, depth dalam meter, dan k berupa matriks intrinsik datar.
region, evidence = pipeline.locate(rgb, depth, k, "apple")
```

Koordinat `region.point` memakai frame kamera. Jika tidak ada objek yang lolos
verifikasi, hasil `region` adalah `None`. Task Manager menangani transformasi
ke peta dan navigasi. Perubahan metode di `main.cpp` memerlukan build ulang.

## Integrasi dengan task manager

`/vision/locate` menerima target, gambar, dan pilihan detektor (`owlvit` atau
`yolo-world`). Mode `score_only` memberi skor untuk gambar RGB tersimpan.
Untuk lokalisasi, sertakan depth 32FC1 terdaftar dan CameraInfo. Periksa
`success` untuk status pemrosesan dan `found` untuk hasil verifikasi.
`point` memakai meter dalam frame kamera dan `box` memakai piksel (x, y, w, h).
Lihat [Locate.srv](srv/Locate.srv) untuk daftar field.

## Pengujian tanpa model

```bash
colcon test --packages-select vision
colcon test-result --verbose
```
