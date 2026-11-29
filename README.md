# BurnScan — Deteksi Dini Tingkat Keparahan Luka Bakar & Edukasi Penanganan Awal

BurnScan merupakan aplikasi berbasis web yang dikembangkan sebagai bagian dari Capstone Project Kelompok 15. Aplikasi ini bertujuan memberikan indikasi awal tingkat keparahan luka bakar melalui klasifikasi gambar serta menyediakan informasi edukasi mengenai penanganan awal luka bakar.

Proyek ini dikembangkan menggunakan Python, Flask, OpenCV, dan algoritma **Convolutional Neural Network (CNN)** dengan arsitektur **MobileNetV2**.

## Teknologi yang Digunakan

- **Python** — Bahasa pemrograman utama.
- **Flask** — Framework pengembangan aplikasi web.
- **TensorFlow/Keras** — Pengembangan dan implementasi model CNN.
- **MobileNetV2** — Arsitektur CNN untuk klasifikasi gambar.
- **OpenCV** — Pengolahan gambar.
- **HTML, CSS, JavaScript** — Pengembangan antarmuka website.
- **Git & GitHub** — Pengelolaan versi dan kolaborasi tim.

## Kategori Klasifikasi

Sistem BurnScan menggunakan lima kategori klasifikasi:

1. `first_degree` — Luka bakar derajat 1.
2. `second_degree` — Luka bakar derajat 2.
3. `third_degree` — Luka bakar derajat 3.
4. `normal_skin` — Kulit normal atau tidak mengalami luka bakar.
5. `objek_tidak_dikenali` — Gambar yang tidak termasuk kategori kulit normal maupun luka bakar.

## Catatan Pengembangan dan Kontribusi Tim

Pengembangan aplikasi BurnScan dilakukan secara kolaboratif oleh anggota Capstone Project Kelompok 15.

### 1. Pengembang Utama Sistem dan Model CNN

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
- Mengembangkan sistem klasifikasi CNN dari empat kelas menjadi lima kelas.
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

### 3. Pengembangan Frontend dan UI/UX Website

**Algedian Syahtria Wangsa**

Kontribusi:
- Melakukan pengembangan dan pembaruan tampilan antarmuka website BurnScan.
- Memperbarui dan menyesuaikan kode CSS untuk meningkatkan tampilan visual aplikasi.
- Melakukan penyempurnaan desain dan tata letak elemen antarmuka website.
- Menyesuaikan tampilan halaman agar lebih konsisten dengan konsep desain aplikasi BurnScan.
- Melakukan pemeliharaan dan penyesuaian kode frontend sesuai kebutuhan pengembangan sistem.
- Mengelola perubahan kode menggunakan Git.
- Melakukan Git Commit dan Git Push untuk mengunggah hasil pembaruan frontend ke repository GitHub.
- Berkontribusi dalam pembaruan dokumentasi proyek melalui README.

### 4. Kolaborasi Anggota Tim Lainnya

Pengembangan tampilan website, penyesuaian UI/UX, pengumpulan dataset, pengujian sistem, serta pengembangan fitur pendukung lainnya dilakukan secara kolaboratif oleh anggota Capstone Project Kelompok 15.

## Hasil Evaluasi Model

Berdasarkan pengujian yang telah dilakukan pada pengembangan model CNN lima kelas:

- Arsitektur model: MobileNetV2.
- Jumlah kategori: 5 kelas.
- Jumlah data pengujian: 297 gambar.
- Akurasi pengujian: 87,21%.

Hasil evaluasi tersebut merupakan hasil pengujian pada dataset yang digunakan dalam pengembangan proyek dan bukan merupakan jaminan akurasi untuk seluruh kondisi penggunaan nyata.

## Catatan

BurnScan merupakan aplikasi untuk edukasi dan indikasi awal tingkat keparahan luka bakar. Hasil klasifikasi bukan merupakan diagnosis medis dan tidak menggantikan pemeriksaan oleh tenaga medis profesional.

## Capstone Project

**Kelompok 15 — A Capstone**

Program Studi Teknik Informatika  
Universitas Bengkulu

