# AthomeSim At-Home Simulation Workspace

Build:
```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### Struktur workspace

| Package | Isi utama |
| --- | --- |
| `athomesim_description` | `urdf/athomesim_robot.urdf.xacro`, `worlds/apartment.sdf` (denah, furnitur, kaleng simulasi) |
| `athomesim_gazebo` | `launch/` (Gazebo, bridge, controller), `config/` (bridge & controller YAML), `rviz/odom.rviz` |
| `athomesim_navigation` | `launch/` (Nav2 & SLAM), `config/` (parameter Nav2 & SLAM), `map/`, `behavior_trees/`, `rviz/` |
| `athomesim_vision` | `srv/` (interface `Ask`, `AskImage`), `athomesim_vision/` (node & CLI Python), `launch/`, `scripts/` (wrapper tipis) |
| `task` | direktori pengelompokan package tugas (tanpa `package.xml`), mengikuti pola `src/task/` |
| `task/gpsr` | package ROS `gpsr` untuk GPSR: modul Python `athomesim_gpsr/` (`planner`, `search`, `task`, `cli`), `config/semantic_map.yaml`, `launch/`, `scripts/` (wrapper tipis), `test/` |

Furnitur di `apartment.sdf` didesain ulang secara visual dengan palet interior
(walnut, oak, krem, sage, biru debu, dan aksen logam). Geometri collision
aslinya dipertahankan agar peta navigasi `apartment.pgm` tetap valid; tinggi
permukaan meja kopi (`0,40 m`), countertop dapur (`0,85 m`), dan meja makan
(`0,75 m`) tidak berubah. Folder `build/`, `install/`, `log/`, `.venv-vqa/`,
serta cache Python diabaikan oleh `.gitignore`.

Gazebo:
```bash
ros2 launch athomesim_gazebo gazebo.launch.py
```

Buat Map:
```bash
ros2 launch athomesim_navigation slam.launch.py
```

Teleop (terminal baru):
```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Simpan Map:
```bash
ros2 run nav2_map_server map_saver_cli -f athomesim_navigation/map/apartment
```

Navigasi:
```bash
ros2 launch athomesim_navigation navigation.launch.py
```

### Kamera RGB-D

Jalankan Gazebo seperti di atas. RViz odometri menampilkan panel RGB dan Depth.
Kamera berada 0,92 m di atas base_link dan menghadap ke depan (+X)
dengan kemiringan 15° ke bawah. Kamera menggunakan resolusi
640 × 480, FOV horizontal 90°, rentang 0,1–5 m dan target 10 Hz waktu simulasi.

| Topik ROS 2 | Data | Frame |
| --- | --- | --- |
| /camera/image | RGB8 | camera_optical_frame |
| /camera/depth_image | 32FC1 (meter) | camera_optical_frame |
| /camera/camera_info | Intrinsik kamera | camera_optical_frame |
| /camera/points | PointCloud2 (XYZ berwarna) | camera_link |

Bridge meneruskan data kamera saat ada subscriber. Untuk melihat titik 3D,
tambahkan display PointCloud2 di RViz dengan topik /camera/points dan
Reliability Best Effort. Untuk memeriksa data dari terminal ROS 2 lain:

```bash
ros2 topic echo /camera/camera_info --once
ros2 topic echo /camera/depth_image --once --no-arr
```

### Visual Question Answering (athomesim_vision)

SmolVLM-256M-Instruct menjawab pertanyaan bahasa Inggris dari satu gambar RGB
terbaru. Inferensi berjalan lokal di CPU saat ada pertanyaan. Node tidak membaca
SDF, tidak menyimpan riwayat dialog, dan tidak menggerakkan robot.

Dari direktori workspace, jalankan di setiap terminal:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

1. Terminal 1 menjalankan `ros2 launch athomesim_gazebo gazebo.launch.py`.
2. Terminal 2 menjalankan `ros2 launch athomesim_vision vqa.launch.py`.
3. Setelah muncul `Ready: /vision/ask`, jalankan `ros2 run athomesim_vision vqa_cli`
   di terminal 3. Ketik `exit` untuk keluar.

Arahkan kamera ke objek terlebih dahulu, misalnya dengan teleop. Pertanyaan
sekali jalan dan pemanggilan service ROS 2 secara langsung juga didukung:

```bash
ros2 run athomesim_vision vqa_cli "What do you see?"
ros2 service call /vision/ask athomesim_vision/srv/Ask "{question: 'What color is the bottle?'}"
```

Parameter launch `image_topic` memakai `/camera/image` secara default.
Tambahkan `image_size:=512` untuk mode cepat, atau gunakan nilai bawaan
1024 untuk detail lebih tinggi. Nilai ini mengatur praproses model.
Frame yang diterima lebih dari 3 detik lalu ditolak. Respons `success: true`
berarti model menghasilkan jawaban, bukan jaminan ketepatan isinya.

#### Instalasi pertama di mesin baru

Gunakan Python sistem ROS 2 Jazzy. Perintah berikut menyiapkan virtual
environment dan mengunduh bobot model sekali saja:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv-vqa
touch .venv-vqa/COLCON_IGNORE
.venv-vqa/bin/python -m pip install -r athomesim_vision/requirements.txt
.venv-vqa/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolVLM-256M-Instruct', allow_patterns=['*.json','*.txt','model.safetensors'], ignore_patterns=['onnx/*'])"
colcon build --symlink-install --packages-select athomesim_vision
source install/setup.bash
```

Dengan symlink install, launch dan script mendeteksi `.venv-vqa` di root
workspace. Untuk instalasi biasa, aktifkan `source .venv-vqa/bin/activate`
sebelum menjalankan launch VQA.

### GPSR — mencari Coke di dapur

Demonstrasi parsial §5.3 RoboCup@Home 2026 (hlm. 46). Kedua contoh kalimat
di bawah menyatakan **satu tugas**. Robot berangkat dari posisi spawn di dalam
apartemen dan berhenti setelah melaporkan hasil. Belum ada tahap masuk arena,
pengambilan, pengantaran atau penyerahan minuman.

Pada mesin baru, selesaikan instalasi VQA di atas, lalu dari root workspace:

```bash
source /opt/ros/jazzy/setup.bash
.venv-vqa/bin/python -m pip install -r task/gpsr/requirements.txt
.venv-vqa/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json','*.txt','model.safetensors'])"
colcon build --symlink-install --packages-up-to gpsr
```

Di kedua terminal, jalankan `source /opt/ros/jazzy/setup.bash` lalu
`source install/setup.bash`. Hentikan simulasi lama agar tidak ada dua
publisher untuk robot yang sama.

**Terminal 1** menjalankan Gazebo, Nav2, RViz dan SmolVLM sekaligus.

```bash
ros2 launch gpsr gpsr.launch.py
```

Tambahkan `headless:=true` untuk menjalankan tanpa GUI. Tunggu sampai
`lifecycle_manager_navigation` menampilkan `Managed nodes are active` dan
VQA menampilkan `Ready`.

**Terminal 2** menjalankan satu perintah teks per percobaan. Pilih salah satu.

```bash
ros2 run gpsr gpsr --text "Get me a coke from the kitchen."
ros2 run gpsr gpsr --text "Go to the kitchen, find a coke, and bring it to me."
ros2 run gpsr gpsr --text "Find a coke in the apartment."
```

- Gunakan input teks bahasa Inggris lewat `--text`. Tambahkan `--plan-only`
  untuk mencetak rencana tanpa menggerakkan robot.
- CLI memuat Qwen2.5-0.5B-Instruct secara lokal di CPU. Model memilih
  intent (ambil, cari, atau tolak) serta titik observasi berikutnya
  dari peta semantik (`task/gpsr/config/semantic_map.yaml`) berdasarkan
  jarak rute Nav2, konteks lokasi, dan riwayat pengamatan VLM.
  Perintah harus menyebut Coke atau cola; jika nama ruangan (mis. `kitchen`)
  disebutkan, pencarian dibatasi pada ruangan tersebut, sedangkan jika tidak
  maka pencarian mencakup seluruh ruangan pada peta semantik. Pemeriksaan awal
  menolak negasi dan beberapa perintah di luar cakupan. Gunakan
  `--plan-only` untuk menguji pemahaman tanpa menggerakkan robot.
- Nav2 menghitung jarak rute dan menjalankan gerakan ke titik observasi yang
  dipilih oleh Qwen. Robot mengamati setelah berhenti. Setiap pengamatan
  menggunakan satu pasangan RGB-D yang sinkron. SmolVLM mendeskripsikan
  gambar penuh, termasuk ketika tidak ada kandidat dari OpenCV.
- OpenCV mengusulkan area objek berdasarkan saturasi, bentuk dan ukuran fisik.
  SmolVLM mendeskripsikan tiap potongan lewat `/vision/ask_image`. CLI mencetak
  deskripsi dan kotak piksel `(x, y, lebar, tinggi)` dari sudut kiri atas.
  Deskripsi bentuk dan tampilan harus cocok dengan kaleng simulasi. Warna
  piksel dan pola label diperiksa kembali karena model bisa keliru.
  Dua objek yang sama-sama cocok dianggap ambigu. Sistem tidak membaca merek.
- Jika target belum terkonfirmasi, Qwen menilai ringkasan pengamatan VLM
  sebelumnya beserta jarak dan konteks titik observasi yang belum dikunjungi
  untuk memilih tujuan pencarian selanjutnya secara dinamis. Lokasi yang tidak
  terjangkau atau gagal dijangkau dilewati. Setiap titik diamati paling banyak
  satu kali. Ctrl+C membatalkan navigasi aktif.
- Kedalaman median piksel badan kaleng, intrinsik kamera dan TF saat gambar diambil
  menghasilkan estimasi titik permukaan dalam frame `map` (meter). Koordinat
  ini bukan pose grasp. Pencarian tidak membaca posisi objek dari SDF.
- Untuk menguji kegagalan, pindahkan kaleng merah keluar dari jangkauan
  bidang pandang di Gazebo. Robot harus melaporkan target belum terkonfirmasi
  setelah memeriksa lokasi yang dapat dijangkau.
