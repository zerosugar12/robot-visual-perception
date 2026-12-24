# Evaluasi Detector dan Verifikasi VLM

Evaluasi dilakukan di luar simulasi penuh menggunakan 12 frame RGB Gazebo
(640 × 480) dengan 21 kemunculan objek target. Dataset mencakup objek seperti
kaleng, botol, apel, mug, remote control, buku, dan kotak tisu.

- **Detector:** OWL-ViT base patch32 dengan ambang 0,06, maksimal 4 kotak.
- **Verifier:** SmolVLM-256M-Instruct dengan resolusi 512.
- **Metrik:** kotak dianggap benar jika IoU ≥ 0,50 terhadap anotasi manual.
- **Verifikasi:** SmolVLM memeriksa setiap kandidat kotak sebelum dianggap valid.

## Hasil

| Tahap | Target lolos verifikasi |
|---|---:|
| Sebelum perbaikan verifikasi | 11/21 |
| Sesudah perbaikan verifikasi | **18/21** |

Setelah perbaikan, false alarm pada 63 pasangan tanpa target turun menjadi
**0**. Pada uji holdout 4 frame dari sudut berbeda, OWL-ViT menemukan **5/8**
target tanpa false alarm.

Selebihnya, rincian per kategori dan visualisasi prediksi tersedia di
[report.html](report.html) dan [metrics.json](metrics.json).
