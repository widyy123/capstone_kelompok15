
from pathlib import Path
from io import BytesIO
import base64
import json
import os

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps, UnidentifiedImageError

from flask import (
    Flask,
    render_template,
    request
)

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "burn_cnn.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

IMAGE_SIZE = (224, 224)

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "webp"
}

# ==========================================
# DAFTAR 5 KELAS CNN BURNSCAN
# ==========================================

# Harus sama persis dengan:
# 1. train_model.py
# 2. model/labels.json

EXPECTED_CLASSES = [
    "Level_1",
    "Level_2",
    "Level_3",
    "Normal",
    "objek_tidak_dikenali"
]

# Nama hasil yang tampil di website.
# Empat nama lama dipertahankan agar tetap
# kompatibel dengan template deteksi.html.

DISPLAY_NAMES = {
    "Level_1": "Level 1",
    "Level_2": "Level 2",
    "Level_3": "Level 3",
    "Normal": "Kulit Normal",
    "objek_tidak_dikenali": "Objek Tidak Dikenali"
}

# ==========================================
# AMBANG KEYAKINAN MODEL
# ==========================================

MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.15

# Ambang peringatan tambahan Level 3
LEVEL3_ALERT = 0.25

# ==========================================
# AMBANG KUALITAS FOTO
# ==========================================

MIN_SIDE = 150
MIN_BRIGHTNESS = 40
MAX_BRIGHTNESS = 235
MIN_SHARPNESS = 60.0


# ==========================================
# MEMUAT MODEL CNN
# ==========================================

model = None
class_names = []


def load_cnn_model():

    global model, class_names, IMAGE_SIZE

    model = None
    class_names = []

    print("\n" + "=" * 50)
    print("MEMUAT MODEL CNN BURNSCAN 5 KELAS")
    print("=" * 50)

    if not MODEL_PATH.is_file():
        print("ERROR: Model CNN tidak ditemukan.")
        print("Lokasi:", MODEL_PATH)
        return

    if not LABELS_PATH.is_file():
        print("ERROR: labels.json tidak ditemukan.")
        print("Lokasi:", LABELS_PATH)
        return

    try:

        with open(
            LABELS_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            labels = json.load(file)

        # Periksa nama dan urutan lima kelas
        if labels != EXPECTED_CLASSES:
            raise ValueError(
                "Daftar label tidak sesuai.\n"
                f"Label dari JSON: {labels}\n"
                f"Label aplikasi: {EXPECTED_CLASSES}"
            )

        # Muat model terbaru
        loaded_model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        # Periksa jumlah output CNN
        jumlah_output = loaded_model.output_shape[-1]

        if jumlah_output != len(labels):
            raise ValueError(
                f"Output CNN berjumlah {jumlah_output}, "
                f"sedangkan label berjumlah {len(labels)}."
            )

        # Ukuran input dari model
        input_shape = loaded_model.input_shape

        height = input_shape[1]
        width = input_shape[2]

        if height is not None and width is not None:
            IMAGE_SIZE = (
                int(height),
                int(width)
            )

        model = loaded_model
        class_names = labels

        print("\nMODEL CNN BERHASIL DIMUAT")
        print("Lokasi model :", MODEL_PATH)
        print("Ukuran input :", IMAGE_SIZE)
        print("Jumlah kelas :", len(class_names))

        print("\nDAFTAR KATEGORI:")

        for index, name in enumerate(class_names):
            print(f"  {index}. {name}")

        print("=" * 50 + "\n")

    except Exception as error:

        print("\nGAGAL MEMUAT MODEL CNN")
        print("Penyebab:", error)

        model = None
        class_names = []


# ==========================================
# VALIDASI FORMAT FILE
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# MEMBUAT PREVIEW GAMBAR
# ==========================================

def buat_preview(image):

    preview = image.copy()

    preview.thumbnail((600, 600))

    buffer = BytesIO()

    preview.save(
        buffer,
        format="JPEG",
        quality=85
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"


# ==========================================
# MEMERIKSA KUALITAS FOTO
# ==========================================

def cek_kualitas_foto(image):

    peringatan = []

    # 1. Resolusi
    if min(image.size) < MIN_SIDE:
        peringatan.append(
            "Resolusi foto terlalu kecil. "
            "Gunakan gambar yang lebih jelas."
        )

    # 2. Kecerahan
    gray = np.asarray(
        image.convert("L"),
        dtype=np.float32
    )

    kecerahan = float(gray.mean())

    if kecerahan < MIN_BRIGHTNESS:
        peringatan.append(
            "Foto terlalu gelap. "
            "Gunakan pencahayaan lebih terang."
        )

    elif kecerahan > MAX_BRIGHTNESS:
        peringatan.append(
            "Foto terlalu terang atau silau. "
            "Hindari cahaya langsung."
        )

    # 3. Ketajaman
    # Menggunakan variansi Laplacian tanpa OpenCV
    if gray.shape[0] > 2 and gray.shape[1] > 2:

        lap = (
            -4 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )

        ketajaman = float(lap.var())

        if ketajaman < MIN_SHARPNESS:
            peringatan.append(
                "Foto tampak buram. "
                "Pastikan kamera dalam keadaan fokus."
            )

    return peringatan


# ==========================================
# PREPROCESSING UNTUK CNN
# ==========================================

def preprocess_for_cnn(image):

    # Harus sama dengan preprocessing training:
    # RGB 0-255 menjadi RGB 0-1.
    #
    # Model MobileNetV2 memiliki layer internal
    # Rescaling untuk mengubah 0-1 ke -1..1.

    rgb = np.asarray(
        image.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    rgb_tensor = tf.convert_to_tensor(rgb)

    resized = tf.image.resize(
        rgb_tensor,
        IMAGE_SIZE,
        method="bilinear"
    )

    input_tensor = tf.expand_dims(
        resized,
        axis=0
    )

    return input_tensor


# ==========================================
# PREDIKSI CNN LIMA KELAS
# ==========================================

def prediksi_cnn(image):

    if model is None:
        return None

    # Persiapkan gambar
    input_tensor = preprocess_for_cnn(image)

    # Prediksi dengan model CNN
    probabilities = model.predict(
        input_tensor,
        verbose=0
    )[0]

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    # Validasi hasil model
    if len(probabilities) != len(class_names):
        raise ValueError(
            "Jumlah hasil prediksi tidak cocok "
            "dengan jumlah kelas."
        )

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "Model menghasilkan probabilitas tidak valid."
        )

    # ======================================
    # TAMPILKAN HASIL DI TERMINAL
    # ======================================

    print("\n" + "=" * 50)
    print("HASIL PREDIKSI CNN BURNSCAN")
    print("=" * 50)

    for nama, nilai in zip(
        class_names,
        probabilities
    ):

        print(
            f"{nama:24s}: "
            f"{float(nilai) * 100:.2f}%"
        )

    # ======================================
    # AMBIL KATEGORI PALING TINGGI
    # ======================================

    urutan = np.argsort(probabilities)[::-1]

    top1 = int(urutan[0])
    top2 = int(urutan[1])

    nilai1 = float(probabilities[top1])
    nilai2 = float(probabilities[top2])

    label = class_names[top1]

    confidence = nilai1 * 100

    margin = nilai1 - nilai2

    # Status keyakinan
    yakin = (
        nilai1 >= MIN_CONFIDENCE
        and margin >= MIN_MARGIN
    )

    peringatan = []

    # ======================================
    # PREDIKSI DENGAN KEYAKINAN RENDAH
    # ======================================

    # Jangan otomatis mengubah confidence rendah
    # menjadi objek_tidak_dikenali.
    #
    # Kelas objek hanya muncul jika CNN memang
    # memberikan probabilitas paling tinggi
    # pada kelas objek_tidak_dikenali.

    if not yakin:

        peringatan.append(
            "Tingkat keyakinan model belum cukup tinggi. "
            "Hasil prediksi perlu ditafsirkan dengan hati-hati. "
            "Coba gunakan foto yang lebih jelas."
        )

    # ======================================
    # PENANGANAN OBJEK TIDAK DIKENALI
    # ======================================

    is_objek = (
        label == "objek_tidak_dikenali"
    )

    if is_objek:

        peringatan.append(
            "Gambar diprediksi sebagai objek bukan kulit. "
            "Jika ingin melakukan deteksi luka bakar, "
            "unggah foto area kulit yang terlihat jelas."
        )

    # ======================================
    # PERINGATAN LEVEL 3
    # ======================================

    idx_level3 = class_names.index("Level_3")

    prob_level3 = float(
        probabilities[idx_level3]
    )

    if (
        not is_objek
        and label != "Level_3"
        and prob_level3 >= LEVEL3_ALERT
    ):

        peringatan.append(
            "Model juga memberikan kemungkinan Level 3. "
            "Jika terdapat tanda luka bakar serius, "
            "segera cari pertolongan medis."
        )

    if label == "Level_3":

        peringatan.append(
            "Jika diduga terdapat luka bakar berat, "
            "segera cari pertolongan medis. "
            "Prediksi gambar bukan diagnosis medis."
        )

    # ======================================
    # DAFTAR PROBABILITAS SEMUA KELAS
    # ======================================

    semua = []

    for nama, nilai in zip(
        class_names,
        probabilities
    ):

        semua.append({
            "label": nama,

            "display": DISPLAY_NAMES.get(
                nama,
                nama
            ),

            "persen": round(
                float(nilai) * 100,
                2
            )
        })

    display = DISPLAY_NAMES.get(
        label,
        label
    )

    print("\nPREDIKSI TERTINGGI :", display)
    print("CONFIDENCE         :", f"{confidence:.2f}%")
    print("MARGIN             :", f"{margin * 100:.2f}%")

    print(
        "STATUS KEYAKINAN   :",
        "Cukup yakin" if yakin else "Belum yakin"
    )

    print("=" * 50 + "\n")

    # Hasil untuk deteksi.html
    return {
        "label": label,
        "display": display,
        "confidence": round(confidence, 2),
        "yakin": yakin,
        "semua": semua,
        "peringatan": peringatan,
        "is_objek": is_objek,
        "margin": round(margin * 100, 2)
    }


# ==========================================
# ROUTING HALAMAN WEBSITE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


@app.route("/tentang")
def tentang():

    return render_template("tentang.html")


@app.route("/edukasi")
def edukasi():

    return render_template("edukasi.html")


# ==========================================
# HALAMAN DETEKSI
# ==========================================

@app.route("/deteksi", methods=["GET", "POST"])
def deteksi():

    preview = None
    error = None
    result = None
    kualitas = []

    if request.method == "POST":

        foto = request.files.get("foto")

        if foto is None or not foto.filename:

            error = "Silakan pilih foto terlebih dahulu."

        elif not allowed_file(foto.filename):

            error = (
                "Format gambar harus "
                "JPG, JPEG, PNG, atau WEBP."
            )

        elif model is None:

            error = (
                "Model CNN belum berhasil dimuat. "
                "Periksa folder model dan terminal."
            )

        else:

            try:

                # Validasi gambar
                image = Image.open(foto.stream)

                image.verify()

                # Baca ulang setelah verifikasi
                foto.stream.seek(0)

                image = Image.open(foto.stream)

                if (
                    image.width * image.height
                    > 20_000_000
                ):

                    raise ValueError(
                        "Resolusi gambar terlalu besar."
                    )

                image.load()

                # Perbaiki orientasi foto HP
                image = ImageOps.exif_transpose(image)

                # Konversi ke RGB
                image = image.convert("RGB")

                # Membuat preview
                preview = buat_preview(image)

                # Pemeriksaan kualitas
                kualitas = cek_kualitas_foto(image)

                # Prediksi CNN lima kelas
                result = prediksi_cnn(image)

            except (
                UnidentifiedImageError,
                OSError,
                ValueError,
                tf.errors.OpError
            ) as exc:

                print("Kesalahan deteksi:", exc)

                error = (
                    "Gambar tidak valid atau "
                    "gagal diproses. "
                    "Silakan coba gambar lain."
                )

    return render_template(
        "deteksi.html",
        preview=preview,
        error=error,
        result=result,
        kualitas=kualitas,
        model_ready=model is not None
    )


# ==========================================
# ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "deteksi.html",
        preview=None,
        error="Ukuran foto maksimal 5 MB.",
        result=None,
        kualitas=[],
        model_ready=model is not None
    ), 413


# ==========================================
# MENJALANKAN WEBSITE
# ==========================================

load_cnn_model()

if __name__ == "__main__":

    app.run(
        debug=os.environ.get("FLASK_DEBUG") == "1",
        use_reloader=False
    )
