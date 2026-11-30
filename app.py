
import json
import sqlite3
from io import BytesIO
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps, UnidentifiedImageError

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file
)
from werkzeug.exceptions import RequestEntityTooLarge


# ============================================
# 1. KONFIGURASI BURNSCAN
# ============================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "burn_cnn.keras"
LABEL_PATH = MODEL_DIR / "labels.json"
DATABASE_PATH = BASE_DIR / "burnscan.db"

IMAGE_SIZE = (224, 224)
MAX_FILE_SIZE = 5 * 1024 * 1024

EXPECTED_CLASSES = [
    "Level_1",
    "Level_2",
    "Level_3",
    "Normal",
    "objek_tidak_dikenali"
]

ALLOWED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP"
}

Image.MAX_IMAGE_PIXELS = 20_000_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

cnn_model = None
class_names = None


# ============================================
# 2. DATABASE RIWAYAT
# ============================================

def init_database():
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS riwayat (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nama_file TEXT NOT NULL,
                kelas TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                hue REAL NOT NULL,
                saturation REAL NOT NULL,
                value REAL NOT NULL,
                tanggal TEXT NOT NULL
            )
        """)


def save_history(filename, prediction, hsv):
    with sqlite3.connect(DATABASE_PATH) as conn:
        cursor = conn.execute("""
            INSERT INTO riwayat (
                nama_file, kelas, label, confidence,
                hue, saturation, value, tanggal
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            filename,
            prediction["kelas"],
            prediction["label"],
            prediction["confidence"],
            hsv["hue"],
            hsv["saturation"],
            hsv["value"],
            datetime.now().isoformat(
                timespec="seconds"
            )
        ))
        return cursor.lastrowid


init_database()


# ============================================
# 3. MEMUAT MODEL DAN LABEL ASLI
# ============================================

def load_burnscan_model():
    global cnn_model, class_names

    if cnn_model is not None:
        return cnn_model

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Model CNN tidak ditemukan: "
            f"{MODEL_PATH}. "
            "Pastikan model/burn_cnn.keras tersedia."
        )

    if not LABEL_PATH.is_file():
        raise FileNotFoundError(
            "File label tidak ditemukan: "
            f"{LABEL_PATH}. "
            "Gunakan labels.json dari training yang sama."
        )

    with open(
        LABEL_PATH, "r", encoding="utf-8"
    ) as file:
        labels = json.load(file)

    if not isinstance(labels, list):
        raise RuntimeError(
            "labels.json harus berupa list nama kelas."
        )

    if labels != EXPECTED_CLASSES:
        raise RuntimeError(
            "Urutan label tidak sesuai train_model.py. "
            f"Label ditemukan: {labels}. "
            f"Label yang diharapkan: {EXPECTED_CLASSES}"
        )

    loaded_model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    input_shape = loaded_model.input_shape
    output_shape = loaded_model.output_shape

    if isinstance(input_shape, list):
        raise RuntimeError(
            "Model multi-input tidak didukung."
        )

    if isinstance(output_shape, list):
        raise RuntimeError(
            "Model multi-output tidak didukung."
        )

    if (
        input_shape[1:] != (224, 224, 3)
    ):
        raise RuntimeError(
            "Ukuran input model tidak sesuai. "
            f"Ditemukan: {input_shape}, "
            "diharapkan: (None, 224, 224, 3)."
        )

    if output_shape[-1] != len(labels):
        raise RuntimeError(
            "Output model bukan lima kelas. "
            f"Output ditemukan: {output_shape}."
        )

    cnn_model = loaded_model
    class_names = labels

    print("\n" + "=" * 50)
    print("BURNSCAN MODEL BERHASIL DIMUAT")
    print("Model:", MODEL_PATH)
    print("Input:", input_shape)
    print("Output:", output_shape)
    print("Kelas:", class_names)
    print("=" * 50 + "\n")

    return cnn_model


# ============================================
# 4. VALIDASI GAMBAR
# ============================================

def read_uploaded_image(upload):
    if upload is None or not upload.filename:
        raise ValueError(
            "Pilih gambar terlebih dahulu."
        )

    content = upload.read()

    if not content:
        raise ValueError("File gambar kosong.")

    if len(content) > MAX_FILE_SIZE:
        raise ValueError(
            "Ukuran file melebihi 5 MB."
        )

    try:
        buffer = BytesIO(content)

        with Image.open(buffer) as image:
            image.verify()

        buffer.seek(0)

        with Image.open(buffer) as image:
            if image.format not in ALLOWED_FORMATS:
                raise ValueError(
                    "Format harus JPG, PNG, atau WEBP."
                )

            image.load()
            image = ImageOps.exif_transpose(image)
            return image.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise ValueError(
            "Gambar tidak valid atau tidak dapat dibaca."
        )


# ============================================
# 5. PREPROCESSING SESUAI TRAIN_MODEL.PY
# ============================================

def preprocess_image(image):
    """
    TRAINING ASLI:
    1. RGB
    2. Resize 224x224
    3. float32
    4. Dibagi 255

    Model sudah memiliki:
    Rescaling(scale=2.0, offset=-1.0)

    Jangan menambahkan preprocess_input()
    atau konversi HSV ke input CNN.
    """

    resized = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        resized,
        dtype=np.float32
    )

    # INI PENYESUAIAN TERPENTING
    image_array = image_array / 255.0

    image_batch = np.expand_dims(
        image_array,
        axis=0
    )

    return image_batch


# ============================================
# 6. ANALISIS HSV TERPISAH
# ============================================

def analyze_hsv(image):
    rgb_array = np.asarray(
        image,
        dtype=np.uint8
    )

    hsv_array = cv2.cvtColor(
        rgb_array,
        cv2.COLOR_RGB2HSV
    )

    hue, saturation, value = cv2.split(
        hsv_array
    )

    return {
        "hue": round(
            float(np.mean(hue)), 2
        ),
        "saturation": round(
            float(np.mean(saturation)), 2
        ),
        "value": round(
            float(np.mean(value)), 2
        )
    }


# ============================================
# 7. LABEL HASIL
# ============================================

LABELS = {
    "Level_1": "Luka Bakar Ringan",
    "Level_2": "Luka Bakar Sedang",
    "Level_3": "Luka Bakar Berat",
    "Normal": "Kulit Normal",
    "objek_tidak_dikenali": "Objek Tidak Dikenali"
}


# ============================================
# 8. EDUKASI
# ============================================

EDUKASI = {
    "Level_1": (
        "Jika luka baru terjadi akibat panas, "
        "dinginkan dengan air mengalir sejuk "
        "selama 20 menit. Jangan gunakan es, "
        "pasta gigi, atau minyak. Cari bantuan "
        "medis jika luka memburuk."
    ),

    "Level_2": (
        "Dinginkan luka akibat panas dengan "
        "air mengalir sejuk selama 20 menit. "
        "Jangan pecahkan lepuhan. Tutup dengan "
        "penutup bersih yang tidak melekat. "
        "Dapatkan penilaian tenaga medis."
    ),

    "Level_3": (
        "Segera cari pertolongan medis darurat. "
        "Jangan menarik pakaian yang menempel "
        "pada luka. Lindungi luka secara longgar "
        "dengan penutup bersih dan kering. "
        "Hindari pendinginan luas yang dapat "
        "menyebabkan hipotermia."
    ),

    "Normal": (
        "Model memprediksi Kulit Normal. "
        "Hasil ini bukan jaminan tidak adanya "
        "gangguan kulit. Periksakan diri jika "
        "terdapat keluhan atau luka."
    ),

    "objek_tidak_dikenali": (
        "Gambar diprediksi sebagai objek yang "
        "tidak dikenali. Gunakan gambar kulit "
        "yang jelas dan coba kembali."
    )
}


# ============================================
# 9. PREDIKSI CNN
# ============================================

def predict_image(image):
    model = load_burnscan_model()

    processed = preprocess_image(image)

    predictions = model.predict(
        processed,
        verbose=0
    )

    probabilities = np.asarray(
        predictions[0],
        dtype=np.float32
    )

    if len(probabilities) != 5:
        raise RuntimeError(
            "Model tidak menghasilkan lima probabilitas."
        )

    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError(
            "Output prediksi model tidak valid."
        )

    # Model asli menggunakan Dense softmax,
    # jadi hasilnya sudah berupa probabilitas.
    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = round(
        float(probabilities[predicted_index]) * 100,
        2
    )

    all_predictions = []

    for i, name in enumerate(class_names):
        all_predictions.append({
            "kelas": name,
            "label": LABELS[name],
            "confidence": round(
                float(probabilities[i]) * 100,
                2
            )
        })

    all_predictions.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return {
        "kelas": predicted_class,
        "label": LABELS[predicted_class],
        "confidence": confidence,
        "semua_prediksi": all_predictions
    }


# ============================================
# 10. ROUTE HALAMAN
# ============================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/tentang")
def tentang():
    return render_template("tentang.html")


@app.route("/edukasi")
def edukasi():
    return render_template("edukasi.html")


@app.route("/deteksi", methods=["GET"])
def deteksi():
    return render_template("deteksi.html")


# ============================================
# 11. API DETEKSI
# ============================================

@app.route("/api/deteksi", methods=["POST"])
def api_deteksi():
    try:
        upload = request.files.get("file")

        image = read_uploaded_image(upload)

        # CNN menerima RGB yang dinormalisasi.
        cnn_result = predict_image(image)

        # HSV hanya untuk informasi warna.
        hsv_result = analyze_hsv(image)

        record_id = save_history(
            upload.filename,
            cnn_result,
            hsv_result
        )

        return jsonify({
            "success": True,
            "record_id": record_id,
            "kelas": cnn_result["kelas"],
            "label": cnn_result["label"],
            "confidence": cnn_result["confidence"],
            "semua_prediksi": cnn_result["semua_prediksi"],
            "hsv": hsv_result,
            "edukasi": EDUKASI[
                cnn_result["kelas"]
            ]
        }), 200

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Terjadi kesalahan saat deteksi."
        )

        return jsonify({
            "success": False,
            "error": (
                "Gagal memproses deteksi. "
                "Periksa pesan error pada terminal Flask."
            )
        }), 500


# ============================================
# 12. API STATUS MODEL
# ============================================

@app.route("/api/status")
def api_status():
    try:
        model = load_burnscan_model()

        return jsonify({
            "success": True,
            "message": "Model BurnScan siap.",
            "model": MODEL_PATH.name,
            "kelas": class_names,
            "input_shape": list(model.input_shape)
        })

    except Exception as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# ============================================
# 13. RIWAYAT DETEKSI
# ============================================

@app.route("/api/riwayat")
def api_riwayat():
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM riwayat
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

    return jsonify({
        "success": True,
        "riwayat": [
            dict(row) for row in rows
        ]
    })


# ============================================
# 14. UNDUH HASIL DETEKSI
# ============================================

@app.route("/api/hasil/<int:record_id>/unduh")
def unduh_hasil(record_id):
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.row_factory = sqlite3.Row

        row = conn.execute(
            "SELECT * FROM riwayat WHERE id = ?",
            (record_id,)
        ).fetchone()

    if row is None:
        return jsonify({
            "success": False,
            "error": "Data hasil tidak ditemukan."
        }), 404

    data = dict(row)
    data["edukasi"] = EDUKASI.get(
        data["kelas"], ""
    )

    data["catatan"] = (
        "Hasil klasifikasi AI untuk penelitian, "
        "bukan diagnosis medis."
    )

    json_bytes = json.dumps(
        data,
        ensure_ascii=False,
        indent=2
    ).encode("utf-8")

    return send_file(
        BytesIO(json_bytes),
        mimetype="application/json",
        as_attachment=True,
        download_name=f"burnscan-hasil-{record_id}.json"
    )


# ============================================
# 15. ERROR FILE TERLALU BESAR
# ============================================

@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(error):
    return jsonify({
        "success": False,
        "error": "Ukuran file maksimal 5 MB."
    }), 413


# ============================================
# 16. JALANKAN SERVER
# ============================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
