# Zero-Shot Visual Grounding dengan Florence-2 (Fokus Computer Vision)

Implementasi_cv untuk topik tesis: **Zero-Shot Visual Grounding Berbasis Vision-Language Model dalam Sistem Persepsi Visual Robot Layanan**.

Fokus riset adalah **persepsi visual**, bukan navigasi atau pemetaan robot:

- **Input:** satu frame RGB + depth + intrinsics kamera + query teks bahasa alami.
- **Output:** bounding box 2D hasil grounding + titik 3D objek (proyeksi RGB-D di frame kamera; transformasi ke frame `map` bila TF tersedia).
- **Metode:** Florence-2-base-ft melakukan *zero-shot* open-vocabulary / phrase grounding tanpa training pada objek target; kandidat diverifikasi lewat caption crop; kedalaman median pada patch tengah diproyeksikan lewat intrinsics kamera.
- **Ground truth:** hanya dipakai untuk menilai akurasi pada dataset evaluasi, tidak pernah masuk ke prompt, filter, atau pelatihan.

Paket ROS 2 `vision/` menyediakan antarmuka layanan (`/vision/locate`, `/vision/ask`, `/vision/ask_image`) sebagai boundary persepsi; eksperimen kuantitatif dijalankan offline lewat [evaluate_grounding.py](vision/scripts/evaluate_grounding.py).

## Setup

Butuh ROS 2 Jazzy, `rosdep`, `colcon`, Python `venv`, dan sebaiknya GPU NVIDIA dengan CUDA (CPU juga didukung, lebih lambat). Jalankan perintah dari root repo.

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths vision --ignore-src -r -y
python3 -m venv --system-site-packages .venv-vision
touch .venv-vision/COLCON_IGNORE
.venv-vision/bin/python -m pip install -r vision/requirements.txt
.venv-vision/bin/python vision/scripts/download_models.py
colcon build --symlink-install
```

Bobot Florence-2 tersimpan di `vision/models/florence2/` (diabaikan git). Rincian konfigurasi model ada di [vision/config.yaml](vision/config.yaml) dan [vision/VISION.md](vision/VISION.md).

## Menjalankan layanan persepsi

**Terminal 1:**

```bash
source install/setup.bash
ros2 launch vision vision.launch.py
```

Secara default node berlangganan topik RGB `/camera/image` dan pasangannya `/camera/depth_image`, `/camera/camera_info` (lihat `image_topic` di config). Topik dapat diubah lewat argumen launch `image_topic:=...`.

**Terminal 2:**

```bash
source install/setup.bash
ros2 run vision vision_cli "Find a red can."
ros2 run vision vision_cli "What do you see?"
```

Untuk pemanggilan langsung dengan RGB-D + intrinsics, gunakan layanan `/vision/locate` ([Locate.srv](vision/srv/Locate.srv)); hasilnya berisi `box` (xyxy piksel), `point` (3D di frame kamera), `found`, dan daftar `labels`/`positions` dari semua proyeksi kandidat.

## Evaluasi offline (dataset RGB-D v1)

Dataset [vision/evaluation/dataset_v1](vision/evaluation/dataset_v1) berisi 16 frame RGB-D + `CameraInfo` + pose kamera + visible-2D GT box dan posisi objek SDF, dengan 48 query pada [annotations.json](vision/evaluation/dataset_v1/annotations.json): 32 positif (16 category, 12 attribute, 4 relation) dan 16 negatif. Frame direkam dari simulasi Gazebo; [capture_grounding_dataset.py](vision/scripts/capture_grounding_dataset.py) dan [build_grounding_annotations.py](vision/evaluation/build_grounding_annotations.py) menyimpan prosedur capture/annotasi (membutuhkan world SDF + topik RGB-D/GT simulasi bila ingin merekam ulang).

```bash
.venv-vision/bin/python vision/scripts/evaluate_grounding.py --methods raw,verified,phrase
# smoke test cepat:
.venv-vision/bin/python vision/scripts/evaluate_grounding.py --limit 2 --methods raw,verified
```

Hasil (JSON + Markdown) ditulis ke `vision/reports/evaluation_v1/` secara default; gunakan `--output` untuk lokasi lain. Mode ablasi yang tersedia: `raw`, `strict`, `verified`, `phrase`, `phrase_verified`, `consensus`, `consensus_verified` ([florence.py](vision/src/florence.py)).

### Hasil pada dataset v1 (16 frame, 48 query)

| Method | P | R | F1 | Neg FPR | Mean IoU | 3D@15 cm | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` — Open-vocabulary raw | 69.6% | 100.0% | 82.1% | 87.5% | 0.868 | 100.0% | 1.8 s |
| `verified` — Open-vocabulary + normalized caption (production) | 100.0% | 71.9% | 83.6% | 0.0% | 0.616 | 71.9% | 3.9 s |
| `phrase` — Phrase grounding raw | 66.7% | 100.0% | 80.0% | 100.0% | 0.897 | 90.6% | 1.9 s |

- **Interpretasi:** `raw` memiliki recall dan IoU tertinggi tetapi false-positive rate 87,5% pada query negatif. `verified` menghilangkan seluruh false alarm (FPR 0,0%) berkat verifikasi caption, dengan biaya latensi ≈3,9 s/query vs ≈1,8 s dan penurunan recall pada beberapa query atribut. `phrase` memberi IoU tertinggi (0,897) dan 3D@15 cm 90,6%, namun FPR negatif 100%.
- **Lokalisasi 3D:** error titik permukaan terhadap pusat objek SDF (Euclid) rata-rata 3,97 cm (`raw`), 3,66 cm (`verified`), 4,03 cm (`phrase`); ukuran ini termasuk offset permukaan/setting setengah kedalaman objek dan noise sensor.
- **Neg FPR:** proporsi prediksi pada 16 query negatif (objek yang tidak ada di frame, mis. "apple" atau "banana").
- **Latensi:** mencakup generasi prompt per query + caption crop; tidak termasuk pemuatan model, inventory `<OD>` (±3,0 s), dan overhead pelaporan relasi.

Laporan lengkap per tipe query, per objek, dan per relasi ada di [vision/reports/evaluation_v1/report.md](vision/reports/evaluation_v1/report.md).

### Benchmark latensi satu frame

```bash
source install/setup.bash
.venv-vision/bin/python vision/scripts/benchmark_detector.py \
  --image vision/evaluation/dataset_v1/frames/coffee_table_near/rgb.png \
  --query "can" --repeats 5 --output /tmp/florence
```

## Batasan

- Evaluasi dilakukan pada satu dataset simulasi (16 frame, satu apartment), satu kali pengujian per metode; hasil belum mencakup domain nyata/kamera webcam atau variasi pencahayaan yang luas.
- Verifikasi caption bersifat konservatif: kata pada query harus muncul pada caption crop, sehingga sinonim dan atribut tertentu bisa terlewat.
- Lokalisasi 3D memakai median depth pada patch tengah bbox dan membandingkannya ke pusat objek SDF, sehingga dipengaruhi noise depth, oklusi, dan bentuk objek.
- Relasi spasial (`left of`, `next to`, dll.) memakai filter kedalaman/posisi 2D dan belum dievaluasi secara terpisah pada jumlah query yang besar (4 query relasi).
