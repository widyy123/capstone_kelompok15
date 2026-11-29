<<<<<<< Updated upstream
﻿# BurnScan — Deteksi Dini Tingkat Keparahan Luka Bakar & Edukasi Penanganan Awal
=======
﻿## Catatan Pengembangan dan Kontribusi Tim
>>>>>>> Stashed changes

Repositori proyek Capstone Project Kelompok 15 (**BurnScan**) berbasis Python, Flask, OpenCV, dan CNN (*MobileNetV2*).

<<<<<<< Updated upstream
## Catatan Pengembangan
- **Pengembang Utama Sistem & Kode:** Widya Rustri Pratiwi (@widyy123) — menyusun struktur aplikasi, skrip pelatihan & evaluasi model, pembersihan/pengecekan dataset, serta integrasi aplikasi web (pp.py).
- **Kontribusi Tim:** Penyesuaian UI/UX dan penambahan data dilakukan bersama anggota tim.
=======
**Widya Rustri Pratiwi (@widyy123)**

Kontribusi:
- Menyusun dan mengembangkan struktur utama aplikasi BurnScan.
- Mengembangkan kode utama aplikasi berbasis Python dan Flask.
- Menyusun skrip pelatihan dan evaluasi model CNN.
- Melakukan pembersihan dan pengecekan dataset.
- Mengintegrasikan model CNN dengan aplikasi web.
- Mengembangkan dan melakukan pemeliharaan sistem aplikasi.

### 2. Pengembangan Sistem, Struktur Aplikasi, dan CNN

**Alfi Wiradinata (@AlfiWiradinata1911)**

Kontribusi:
- Berkontribusi dalam penyusunan, pengembangan, dan penyempurnaan struktur utama aplikasi BurnScan.
- Mengembangkan serta menyesuaikan kode aplikasi berbasis Python dan Flask.
- Berkontribusi dalam pengembangan dan integrasi sistem klasifikasi gambar pada aplikasi web.
- Mengembangkan sistem klasifikasi Convolutional Neural Network (CNN) dari 4 kelas menjadi 5 kelas.
- Menambahkan kategori baru `objek_tidak_dikenali` untuk membantu model mengenali gambar di luar kategori kulit dan luka bakar.
- Memperbarui `train_model.py` agar mendukung pelatihan CNN lima kelas menggunakan arsitektur MobileNetV2.
- Menyesuaikan konfigurasi pelatihan model, termasuk proses fine-tuning dan pembobotan kelas.
- Memperbarui `app.py` agar dapat membaca label dan melakukan prediksi terhadap lima kategori.
- Memperbarui model CNN pada `model/burn_cnn.keras`.
- Menyesuaikan daftar label klasifikasi pada `model/labels.json`.
- Memperbarui riwayat pelatihan pada `model/training_history.json`.
- Menambahkan 460 gambar dataset kelas `objek_tidak_dikenali`, terdiri atas 320 gambar training, 80 gambar validation, dan 60 gambar testing.
- Melakukan pemeriksaan distribusi dataset untuk memastikan jumlah gambar pada setiap kategori dan pembagian data.
- Mengidentifikasi serta membersihkan 15 gambar duplikat pada dataset untuk mengurangi risiko kebocoran data antara training, validation, dan testing.
- Melakukan pemeriksaan kelengkapan dan kualitas dataset sebelum proses evaluasi model.
- Melakukan pengujian dan evaluasi model CNN menggunakan 297 gambar pada dataset testing.
- Memperoleh akurasi keseluruhan sebesar 87,21% pada dataset pengujian.
- Menganalisis hasil recall setiap kategori untuk mengevaluasi kemampuan klasifikasi model.
- Melakukan pengelolaan serta pembaruan kode, model CNN, dan dataset menggunakan Git dan GitHub.
- Membuat dan menggunakan branch `fitur-cnn-5-kelas` untuk pengembangan fitur.
- Melakukan Git Commit dan Git Push untuk mengunggah perubahan proyek ke repository GitHub.
- Membuat Pull Request untuk mengintegrasikan pembaruan CNN lima kelas ke branch utama `main`.
- Berkontribusi dalam penyusunan dokumentasi teknis dan pembaruan README proyek BurnScan.

### 3. Kontribusi Anggota Tim Lainnya

Pengembangan tampilan website, penyesuaian UI/UX, pengumpulan dataset, pengujian sistem, serta pengembangan fitur pendukung dilakukan secara kolaboratif oleh anggota Capstone Project Kelompok 15.
>>>>>>> Stashed changes
