# Evaluasi detektor Task Manager · 24 Desember 2026

Rekaman RGB Gazebo 640 × 480 dari satu apartemen dengan delapan objek simulasi. Empat frame seri a berasal dari pengambilan terkontrol setelah pembaruan aset. Seri b berisi tujuh frame dari memori pencarian buku serta satu frame meja makan dari memori lokal. Frame antarseri dapat sangat mirip. Dua kaleng berbagi kelas can. Semua target yang terlihat termasuk tiga kemunculan di latar belakang ditandai secara manual di truth.json dalam format piksel [kiri, atas, kanan, bawah]. Setiap kategori muncul maksimal sekali per frame. Tidak ada penggantian latar, pencahayaan atau aset fisik.

## Prosedur

- Jalankan dari root workspace dengan model lokal dan CUDA. Gunakan direktori salinan untuk menjaga hasil asli karena skrip menimpa keluaran.
- OWL-ViT base patch32 memakai ambang 0,06 dan YOLOv8s-Worldv2 memakai 0,10. Masing-masing mengembalikan maksimal empat kotak. Kueri utama memakai nama tunggal tanpa perluasan deskripsi adegan. Semua kombinasi tujuh kueri dan 12 frame dicoba dalam urutan yang sama.
- Satu kotak dihitung benar jika IoU terhadap anotasi kelas yang diminta minimal 0,50. Satu anotasi hanya dapat dipasangkan sekali. Kotak tambahan termasuk duplikat dihitung FP. False alarm menghitung pasangan tanpa target dengan minimal satu kotak. Presisi, recall dan F1 dihitung secara mikro. Kolom top1 menghitung pasangan positif dengan kotak pertama benar.
- Latensi detektor mencakup pemrosesan input dan pemindahan bobot sesuai implementasi Task Manager. Median dan persentil 95 memakai 77 panggilan per model setelah mengecualikan frame pertama tiap kueri. Setiap pasangan diuji sekali. Waktu verifikasi dan navigasi tidak termasuk. Kolom ms pada verified.jsonl disalin dari prediksi awal.
- SmolVLM-256M-Instruct memakai resolusi sisi terpanjang 512. Potongan gambar memakai padding 1/8 sisi terpanjang; buku datar memakai 1/4, dan kotak tisu memakai 0,4 agar bagian tisu yang menonjol ikut terlihat. Jawaban identik untuk kombinasi frame, kotak, dan pertanyaan yang sama digunakan ulang. Tidak ada penyaringan kedalaman, navigasi, deskripsi adegan atau lokalisasi 3D.

## Mekanisme verifikasi

Hasil `baseline/` memakai pertanyaan ya/tidak sederhana `Is this a <target>?` dan menjadi pembanding sebelum perbaikan. Pada verifikasi awal tersebut SmolVLM menolak banyak objek yang benar, termasuk kotak tisu dan buku, meskipun detektor menemukan kotaknya.

Mekanisme yang diuji ulang di `verified.jsonl` mengubah verifikasi untuk kelas yang mudah tertukar:

- **Buku, kaleng, dan kotak tisu** memakai pertanyaan pilihan di antara buku, kaleng soda, botol, kotak tisu, furnitur, atau tidak ada. Buku dengan kotak lebar (lebar ≥ 2 × tinggi) memakai pilihan yang menyebut `flat book`.
- **Kaleng** yang dijawab `soda` diperiksa ulang dengan deskripsi terbuka tentang objek utama, teks yang terlihat, dan bentuknya. Jawaban yang menyangkal atau menyebut botol ditolak.
- **Kotak tisu** dengan kotak lebar (lebar ≥ 2 × tinggi) harus lolos pertanyaan konfirmasi ya/tidak tambahan. Aturan ini menolak meja atau latar luas yang ikut terbaca sebagai kotak tisu.
- **Kategori lain** tetap memakai pertanyaan ya/tidak terhadap gambar yang lebih sempit.

Uji terpisah book+context memakai kelas pesaing can, soda can dan bottle. book_crosscheck menyaring kandidat buku YOLO dengan IoU minimal 0,50 terhadap kandidat buku OWL. book_pipeline_rgb menerapkan juga verifikasi SmolVLM. Uji soda can hanya mengubah kueri detektor. Waktu uji tambahan soda can tidak dibandingkan karena GPU dipakai bersama verifikator. Bagian thresholds menyaring ulang skor prediksi pada data yang sama; kesimpulan pengaturan ambang bersifat eksploratif dan memerlukan validasi pada data terpisah.

## Hasil setelah perbaikan

Pada 12 frame utama yang sama, target yang lolos verifikasi SmolVLM meningkat dari **11/21 menjadi 18/21** untuk OWL-ViT dan **10/21 menjadi 14/21** untuk YOLO-World-S. Kedua model menghasilkan **0 false alarm** pada 63 pasangan tanpa target setelah perbaikan, sama seperti baseline.

| Kategori | OWL sebelum | OWL sesudah | YOLO sebelum | YOLO sesudah |
|---|---:|---:|---:|---:|
| can | 0/6 | 4/6 | 0/6 | 0/6 |
| bottle | 5/5 | 5/5 | 4/5 | 4/5 |
| apple | 2/2 | 2/2 | 2/2 | 2/2 |
| mug | 2/2 | 2/2 | 2/2 | 2/2 |
| remote control | 2/2 | 2/2 | 2/2 | 2/2 |
| book | 0/2 | 2/2 | 0/2 | 2/2 |
| tissue box | 0/2 | 1/2 | 0/2 | 2/2 |
| **Total** | **11/21** | **18/21** | **10/21** | **14/21** |

Sisa target yang belum lolos pada OWL-ViT adalah dua kaleng (`b_coffee table` yang dianggap botol dan `b_dining table` yang tidak terdeteksi) serta satu kotak tisu (`b_desk`). YOLO-World-S tidak menghasilkan kotak untuk keenam kaleng dan melewatkan satu botol kecil di latar.

### Uji holdout

Empat frame baru dari sudut berbeda diambil setelah perbaikan disusun dan tidak dipakai untuk menyetel aturan verifikasi. Terdapat 8 kemunculan target, satu per kategori yang terlihat.

| Model | Detektor mentah | Lolos SmolVLM | False alarm mentah → akhir |
|---|---:|---:|---:|
| OWL-ViT | 8/8 · 17 FP | **5/8** | 6 → **0** |
| YOLO-World-S | 6/8 · 8 FP | **5/8** | 6 → **0** |

Verifikasi SmolVLM tetap menghilangkan seluruh false alarm pada frame baru, tetapi juga menolak sejumlah deteksi benar dari sudut yang belum pernah dilihat. Pada OWL-ViT yang ditolak adalah kaleng meja kopi, remote meja kopi, dan kotak tisu meja belajar. Pada YOLO-World-S yang ditolak adalah remote meja kopi, ditambah dua kaleng yang memang tidak terdeteksi sejak awal. Hasil holdout menunjukkan mekanisme belum stabil untuk generalisasi sudut pandang, sehingga angka 12 frame utama tidak boleh dianggap sebagai akurasi akhir.

## Reproduksi

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=187
D=vision/reports/detector_eval
.venv-vision/bin/python "$D/run.py"
.venv-vision/bin/python "$D/run.py" --holdout
.venv-vision/bin/python "$D/run.py" --soda
.venv-vision/bin/python "$D/verify.py"
.venv-vision/bin/python "$D/verify.py" --holdout
python3 "$D/score.py"
python3 "$D/score.py" --holdout
python3 "$D/report.py"
```

Buka `report.html` untuk memeriksa kotak dan memilih hasil sebelum atau sesudah verifikasi, `comparison.html` untuk perbandingan ringkas, dan `holdout/report.html` untuk ringkasan data holdout. Nilai skor mentah kedua model memiliki skala berbeda.
