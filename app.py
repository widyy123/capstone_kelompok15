import json
import os
import sqlite3
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, send_file
from fpdf import FPDF
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None

# ============================================
# 1. KONFIGURASI BURNSCAN (3 KELAS)
# ============================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "burn_cnn.keras"
LABEL_PATH = MODEL_DIR / "labels.json"
DATABASE_PATH = BASE_DIR / "burnscan.db"
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

IMAGE_SIZE = (224, 224)
MAX_FILE_SIZE = 5 * 1024 * 1024
LOW_CONF_THRESHOLD = 80.0
MIN_BRIGHTNESS = 75.0
MIN_SHARPNESS = 6.5
MIN_SKIN_RATIO = 0.15

EXPECTED_CLASSES = [
    "Level_1",
    "Level_2",
    "Level_3",
]

BURN_UI_CLASSES = ["Level_1", "Level_2", "Level_3"]

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

Image.MAX_IMAGE_PIXELS = 20_000_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

cnn_model = None
class_names = None


# ============================================
# 2. DATABASE RIWAYAT (NEON POSTGRESQL / SQLITE LOKAL)
# ============================================

def _use_postgres():
    return bool(DATABASE_URL)


def _get_pg_connection():
    if psycopg2 is None:
        raise RuntimeError(
            "Paket psycopg2-binary belum terpasang untuk koneksi DATABASE_URL."
        )
    db_url = DATABASE_URL
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)
    return psycopg2.connect(db_url)


def _table_has_column(conn, table_name, column_name):
    cursor = conn.execute(f"PRAGMA table_info({table_name})")
    return any(row[1] == column_name for row in cursor.fetchall())


def init_database():
    if _use_postgres():
        with _get_pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS riwayat (
                        id SERIAL PRIMARY KEY,
                        nama_file TEXT NOT NULL,
                        kelas TEXT NOT NULL,
                        label TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        tanggal TEXT NOT NULL
                    )
                """)
            conn.commit()
    else:
        with sqlite3.connect(DATABASE_PATH) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS riwayat (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    nama_file TEXT NOT NULL,
                    kelas TEXT NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    tanggal TEXT NOT NULL
                )
            """)


def save_history(filename, prediction):
    tanggal_now = datetime.now().isoformat(timespec="seconds")
    if _use_postgres():
        with _get_pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO riwayat (nama_file, kelas, label, confidence, tanggal)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        filename,
                        prediction["kelas"],
                        prediction["label"],
                        prediction["confidence"],
                        tanggal_now,
                    ),
                )
                row_id = cur.fetchone()[0]
            conn.commit()
            return row_id

    with sqlite3.connect(DATABASE_PATH) as conn:
        has_hue = _table_has_column(conn, "riwayat", "hue")
        has_sat = _table_has_column(conn, "riwayat", "saturation")
        has_val = _table_has_column(conn, "riwayat", "value")

        if has_hue and has_sat and has_val:
            cursor = conn.execute(
                """
                INSERT INTO riwayat (
                    nama_file, kelas, label, confidence, hue, saturation, value, tanggal
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    prediction["kelas"],
                    prediction["label"],
                    prediction["confidence"],
                    0.0,
                    0.0,
                    0.0,
                    tanggal_now,
                ),
            )
        elif has_hue:
            cursor = conn.execute(
                """
                INSERT INTO riwayat (
                    nama_file, kelas, label, confidence, hue, tanggal
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    prediction["kelas"],
                    prediction["label"],
                    prediction["confidence"],
                    0.0,
                    tanggal_now,
                ),
            )
        else:
            cursor = conn.execute(
                """
                INSERT INTO riwayat (
                    nama_file, kelas, label, confidence, tanggal
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    filename,
                    prediction["kelas"],
                    prediction["label"],
                    prediction["confidence"],
                    tanggal_now,
                ),
            )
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
            f"Model CNN tidak ditemukan: {MODEL_PATH}. "
            "Pastikan model/burn_cnn.keras tersedia."
        )

    if not LABEL_PATH.is_file():
        raise FileNotFoundError(
            f"File label tidak ditemukan: {LABEL_PATH}. "
            "Gunakan labels.json dari training yang sama."
        )

    with open(LABEL_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if not isinstance(labels, list):
        raise RuntimeError("labels.json harus berupa list nama kelas.")

    if labels != EXPECTED_CLASSES:
        raise RuntimeError(
            "Urutan label tidak sesuai train_model.py. "
            f"Label ditemukan: {labels}. "
            f"Label yang diharapkan: {EXPECTED_CLASSES}"
        )

    loaded_model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False,
    )

    input_shape = loaded_model.input_shape
    output_shape = loaded_model.output_shape

    if isinstance(input_shape, list):
        raise RuntimeError("Model multi-input tidak didukung.")

    if isinstance(output_shape, list):
        raise RuntimeError("Model multi-output tidak didukung.")

    if input_shape[1:] != (224, 224, 3):
        raise RuntimeError(
            "Ukuran input model tidak sesuai. "
            f"Ditemukan: {input_shape}, diharapkan: (None, 224, 224, 3)."
        )

    if output_shape[-1] != len(labels):
        raise RuntimeError(
            f"Jumlah output model ({output_shape[-1]}) tidak sesuai jumlah label ({len(labels)})."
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
        raise ValueError("Pilih gambar terlebih dahulu.")

    content = upload.read()

    if not content:
        raise ValueError("File gambar kosong.")

    if len(content) > MAX_FILE_SIZE:
        raise ValueError("Ukuran file melebihi 5 MB.")

    try:
        buffer = BytesIO(content)

        with Image.open(buffer) as image:
            image.verify()

        buffer.seek(0)

        with Image.open(buffer) as image:
            if image.format not in ALLOWED_FORMATS:
                raise ValueError("Format harus JPG, PNG, atau WEBP.")

            image.load()
            image = ImageOps.exif_transpose(image)
            return image.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ):
        raise ValueError("Gambar tidak valid atau tidak dapat dibaca.")


# ============================================
# 5. PREPROCESSING SESUAI TRAIN_MODEL.PY
# ============================================

def preprocess_image(image):
    resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


# ============================================
# 6. LABEL HASIL (3 TINGKAT LUKA BAKAR)
# ============================================

LABELS = {
    "Level_1": "Luka Bakar Ringan (Level 1)",
    "Level_2": "Luka Bakar Sedang (Level 2)",
    "Level_3": "Luka Bakar Berat (Level 3)",
}


# ============================================
# 7. EDUKASI (3 TINGKAT LUKA BAKAR)
# ============================================

EDUKASI = {
    "Level_1": (
        "Luka bakar ringan umumnya hanya mengenai lapisan kulit terluar dengan kemerahan dan perih ringan. "
        "Langkah Pertolongan Pertama (P3K): "
        "1. Jauhkan area dari sumber panas secara aman dan lepaskan perhiasan, jam tangan, atau pakaian ketat sebelum area membengkak. "
        "2. Alirkan air bersih bersuhu sejuk (bukan air es) pada luka selama sekitar 15-20 menit. "
        "3. Tutup secara longgar dengan kasa steril bersih dan tidak berbulu. "
        "4. Jangan gunakan es langsung, pasta gigi, mentega, minyak, atau bahan rumahan lain. "
        "5. Pantau kondisi kulit dan cari bantuan medis jika nyeri bertambah, kemerahan meluas, atau muncul tanda infeksi."
    ),
    "Level_2": (
        "Luka bakar sedang dapat mengenai lapisan kulit yang lebih dalam dan sering disertai lepuhan (blister), bengkak, serta nyeri yang lebih kuat. "
        "Langkah Pertolongan Pertama (P3K): "
        "1. Hentikan paparan panas dan lepaskan aksesori atau pakaian longgar yang tidak menempel pada kulit sebelum area membengkak. "
        "2. Dinginkan area luka dengan air mengalir sejuk selama sekitar 15-20 menit; hindari mengompres dengan es langsung. "
        "3. Jangan memecahkan lepuhan karena lapisan kulit di atasnya membantu melindungi jaringan di bawahnya dari infeksi. "
        "4. Tutup secara longgar dengan kasa steril atau penutup bersih yang tidak melekat. "
        "5. Dapatkan penilaian atau pemeriksaan tenaga medis, terutama jika luka cukup luas, sangat nyeri, atau berada di area sensitif."
    ),
    "Level_3": (
        "Luka bakar berat berisiko tinggi dan memerlukan penanganan medis darurat segera. "
        "Langkah Pertolongan Pertama (P3K): "
        "1. Segera hubungi layanan darurat atau bawa korban ke fasilitas kesehatan terdekat tanpa menunda. "
        "2. Jangan menarik, mengelupas, atau melepas paksa pakaian, kain, maupun benda yang menempel pada area luka. "
        "3. Hindari merendam atau mengompres area luas dengan air dingin atau es berlebihan karena dapat memicu hipotermia. "
        "4. Lindungi area luka secara longgar dengan kain atau kasa bersih dan kering. "
        "5. Jaga korban tetap tenang, pantau kesadaran dan pernapasannya, serta hindari memberi makan atau minum bila kondisi gawat atau berisiko tindakan medis."
    ),
}


# ============================================
# 8. PREDIKSI CNN & VALIDASI KUALITAS CITRA
# ============================================

def _image_quality_metrics(image):
    gray = np.asarray(
        image.convert("L").resize((128, 128), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    mean_brightness = float(np.mean(gray))
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness = float(np.sqrt(np.mean(gx ** 2) + np.mean(gy ** 2)))

    ycbcr = np.asarray(
        image.convert("YCbCr").resize((128, 128), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    cb = ycbcr[:, :, 1]
    cr = ycbcr[:, :, 2]
    skin_mask = (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)
    skin_ratio = float(np.mean(skin_mask))

    return {
        "brightness": mean_brightness,
        "sharpness": sharpness,
        "skin_ratio": skin_ratio,
    }


def predict_image(image):
    model = load_burnscan_model()
    processed = preprocess_image(image)
    predictions = model.predict(processed, verbose=0)

    probabilities = np.asarray(predictions[0], dtype=np.float32).copy()

    if len(probabilities) != len(class_names):
        raise RuntimeError("Jumlah probabilitas tidak sesuai jumlah kelas model.")

    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError("Output prediksi model tidak valid.")

    metrics = _image_quality_metrics(image)
    is_poor_image = (
        metrics["brightness"] < MIN_BRIGHTNESS
        or metrics["sharpness"] < MIN_SHARPNESS
    )
    is_not_skin = metrics["skin_ratio"] < MIN_SKIN_RATIO

    if is_not_skin:
        probabilities = probabilities * 0.25
    elif is_poor_image:
        probabilities = probabilities * 0.45

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = round(float(probabilities[predicted_index]) * 100, 2)

    probs_by_class = {
        name: round(float(probabilities[i]) * 100, 2)
        for i, name in enumerate(class_names)
    }

    burn_predictions = [
        {
            "kelas": name,
            "label": LABELS[name],
            "confidence": probs_by_class.get(name, 0.0),
        }
        for name in BURN_UI_CLASSES
    ]
    burn_predictions.sort(key=lambda item: item["confidence"], reverse=True)

    return {
        "kelas": predicted_class,
        "label": LABELS[predicted_class],
        "confidence": confidence,
        "semua_prediksi": burn_predictions,
        "is_poor_image": is_poor_image,
        "is_not_skin": is_not_skin,
    }


def evaluate_ui_status(cnn_result):
    kelas = cnn_result["kelas"]
    confidence = cnn_result["confidence"]
    is_poor_image = bool(cnn_result.get("is_poor_image", False))
    is_not_skin = bool(cnn_result.get("is_not_skin", False))

    is_low_conf = confidence < LOW_CONF_THRESHOLD
    needs_retake = is_low_conf or is_poor_image or is_not_skin

    warning_msg = None
    if is_poor_image:
        warning_msg = (
            "Pencahayaan terlalu redup atau gambar kurang tajam. "
            "Silakan ambil ulang foto area kulit di tempat terang."
        )
    elif is_not_skin:
        warning_msg = (
            "Area kulit tidak terdeteksi secara jelas pada gambar sehingga tingkat keyakinan diturunkan. "
            "Silakan ambil ulang foto yang fokus pada area kulit."
        )
    elif is_low_conf:
        warning_msg = (
            f"Keyakinan prediksi {confidence:.2f}% (< {LOW_CONF_THRESHOLD:.0f}%). "
            "Silakan ambil ulang foto area kulit dengan pencahayaan yang lebih jelas."
        )

    display_label = (
        "Silakan Ambil Ulang Foto Kulit" if needs_retake else cnn_result["label"]
    )
    edukasi_text = (
        "Silakan ambil ulang foto area kulit dengan pencahayaan jelas untuk mendapatkan panduan yang sesuai."
        if needs_retake
        else EDUKASI.get(kelas, "")
    )

    return {
        "needs_retake": needs_retake,
        "warning": warning_msg,
        "display_label": display_label,
        "edukasi": edukasi_text,
    }


# ============================================
# 9. ROUTE HALAMAN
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
# 10. API DETEKSI
# ============================================

@app.route("/api/deteksi", methods=["POST"])
def api_deteksi():
    try:
        upload = request.files.get("file")
        image = read_uploaded_image(upload)
        cnn_result = predict_image(image)
        ui_status = evaluate_ui_status(cnn_result)

        record_id = save_history(upload.filename, cnn_result)

        return jsonify({
            "success": True,
            "record_id": record_id,
            "kelas": cnn_result["kelas"],
            "label": ui_status["display_label"],
            "confidence": cnn_result["confidence"],
            "semua_prediksi": cnn_result["semua_prediksi"],
            "needs_retake": ui_status["needs_retake"],
            "warning": ui_status["warning"],
            "edukasi": ui_status["edukasi"],
        }), 200

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 400

    except Exception:
        app.logger.exception("Terjadi kesalahan saat deteksi.")
        return jsonify({
            "success": False,
            "error": "Gagal memproses deteksi. Periksa pesan error pada terminal Flask.",
        }), 500


# ============================================
# 11. UNDUH HASIL LANGSUNG KE PDF
# ============================================

def clean_pdf_text(text):
    return (
        str(text or "")
        .replace("—", "-")
        .replace("•", "-")
        .replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


@app.route("/api/unduh-pdf", methods=["POST"])
def api_unduh_pdf():
    try:
        upload = request.files.get("file")
        image = read_uploaded_image(upload)
        cnn_result = predict_image(image)
        ui_status = evaluate_ui_status(cnn_result)

        confidence = cnn_result["confidence"]
        semua_prediksi = cnn_result["semua_prediksi"]
        warning_msg = ui_status["warning"] or ""
        edukasi_text = ui_status["edukasi"]

        probs_map = {"Level_1": 0.0, "Level_2": 0.0, "Level_3": 0.0}
        for item in semua_prediksi:
            k = item.get("kelas")
            if k in probs_map:
                probs_map[k] = float(item.get("confidence", 0.0))

        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=12)
        pdf.add_page()

        pdf.set_fill_color(16, 40, 31)
        pdf.rect(0, 0, 210, 26, style="F")
        pdf.set_xy(12, 7)
        pdf.set_text_color(185, 242, 139)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 4, clean_pdf_text("BURNSCAN / LAPORAN HASIL ANALISIS CITRA"), ln=1)

        pdf.set_x(12)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 8, clean_pdf_text("Hasil Klasifikasi Citra Luka Bakar"), ln=1)

        pdf.set_y(31)
        pdf.set_text_color(62, 83, 69)
        pdf.set_font("Helvetica", "", 9)
        waktu_cetak = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        pdf.cell(
            0,
            5,
            clean_pdf_text(f"Tanggal: {waktu_cetak}   |   File: {upload.filename}"),
            ln=1,
        )

        if warning_msg:
            pdf.ln(2)
            pdf.set_fill_color(255, 243, 205)
            pdf.set_draw_color(217, 164, 65)
            pdf.set_text_color(102, 60, 0)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.multi_cell(
                0,
                6,
                clean_pdf_text(f"Peringatan: {warning_msg}"),
                border=1,
                fill=True,
            )

        pdf.ln(3)
        y_top = pdf.get_y()

        img_thumb = image.copy()
        img_thumb.thumbnail((420, 420))
        img_buf = BytesIO()
        img_thumb.save(img_buf, format="JPEG", quality=85)
        img_buf.seek(0)

        pdf.set_draw_color(216, 228, 211)
        pdf.rect(12, y_top, 78, 62)
        pdf.image(img_buf, x=15, y=y_top + 3, w=72, h=56)

        pdf.set_xy(95, y_top)
        pdf.set_text_color(16, 40, 31)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(0, 4, clean_pdf_text("PREDIKSI TINGKAT LUKA"), ln=1)

        pdf.set_x(95)
        pdf.set_text_color(24, 61, 46)
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(103, 6, clean_pdf_text(ui_status["display_label"]))

        pdf.set_x(95)
        pdf.set_text_color(62, 83, 69)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 6, clean_pdf_text(f"Keyakinan Utama: {confidence:.2f}%"), ln=1)

        pdf.ln(2)
        pdf.set_x(95)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(0, 5, clean_pdf_text("Distribusi Probabilitas (Level 1 - 3):"), ln=1)

        for nama_bar, nilai_bar in [
            ("Level 1 (Ringan)", probs_map["Level_1"]),
            ("Level 2 (Sedang)", probs_map["Level_2"]),
            ("Level 3 (Berat)", probs_map["Level_3"]),
        ]:
            pdf.set_x(95)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(16, 40, 31)
            pdf.cell(42, 5.5, clean_pdf_text(nama_bar), 0, 0)
            pdf.cell(16, 5.5, clean_pdf_text(f"{nilai_bar:.1f}%"), 0, 0, align="R")

            bar_x = pdf.get_x() + 3
            bar_y = pdf.get_y() + 1.5
            bar_w = 40
            pdf.set_fill_color(225, 234, 222)
            pdf.rect(bar_x, bar_y, bar_w, 2.5, style="F")
            fill_w = max(0.0, min(bar_w, (nilai_bar / 100.0) * bar_w))
            if fill_w > 0:
                pdf.set_fill_color(42, 138, 86)
                pdf.rect(bar_x, bar_y, fill_w, 2.5, style="F")
            pdf.ln(6)

        pdf.set_y(max(pdf.get_y(), y_top + 66))

        pdf.set_fill_color(230, 244, 220)
        pdf.set_draw_color(182, 205, 180)
        edu_y = pdf.get_y()
        pdf.set_xy(16, edu_y + 4)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(16, 40, 31)
        pdf.cell(0, 6, clean_pdf_text("Panduan Pertolongan Pertama (P3K) / Edukasi"), ln=1)

        pdf.set_x(16)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(178, 5.5, clean_pdf_text(edukasi_text))
        end_edu_y = pdf.get_y() + 3
        pdf.rect(12, edu_y, 186, end_edu_y - edu_y, style="D")

        pdf.set_y(end_edu_y + 4)
        pdf.set_text_color(95, 115, 102)
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.multi_cell(
            0,
            4.5,
            clean_pdf_text(
                "Catatan: Prediksi AI bersifat edukatif dan merupakan keluaran prototipe "
                "penelitian, bukan pengganti diagnosis tenaga kesehatan profesional."
            ),
        )

        pdf_bytes = bytes(pdf.output())
        return send_file(
            BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"hasil-burnscan-{int(datetime.now().timestamp())}.pdf",
        )

    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        app.logger.exception("Gagal membuat file PDF hasil BurnScan.")
        return jsonify({"success": False, "error": "Gagal membuat file PDF."}), 500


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
            "input_shape": list(model.input_shape),
        })
    except Exception as error:
        return jsonify({
            "success": False,
            "error": str(error),
        }), 500


# ============================================
# 13. RIWAYAT DETEKSI
# ============================================

@app.route("/api/riwayat")
def api_riwayat():
    if _use_postgres():
        with _get_pg_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT * FROM riwayat
                    ORDER BY id DESC
                    LIMIT 100
                """)
                rows = [dict(row) for row in cur.fetchall()]
        return jsonify({"success": True, "riwayat": rows})

    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT * FROM riwayat
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

    return jsonify({
        "success": True,
        "riwayat": [dict(row) for row in rows],
    })


# ============================================
# 14. UNDUH HASIL DETEKSI
# ============================================

@app.route("/api/hasil/<int:record_id>/unduh")
def unduh_hasil(record_id):
    if _use_postgres():
        with _get_pg_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT * FROM riwayat WHERE id = %s", (record_id,))
                row = cur.fetchone()
    else:
        with sqlite3.connect(DATABASE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM riwayat WHERE id = ?",
                (record_id,),
            ).fetchone()

    if row is None:
        return jsonify({
            "success": False,
            "error": "Data hasil tidak ditemukan.",
        }), 404

    data = dict(row)
    data["edukasi"] = EDUKASI.get(data["kelas"], "")
    data["catatan"] = (
        "Hasil klasifikasi AI untuk penelitian, bukan diagnosis medis."
    )

    json_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")

    return send_file(
        BytesIO(json_bytes),
        mimetype="application/json",
        as_attachment=True,
        download_name=f"burnscan-hasil-{record_id}.json",
    )


# ============================================
# 15. ERROR FILE TERLALU BESAR
# ============================================

@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(error):
    return jsonify({
        "success": False,
        "error": "Ukuran file maksimal 5 MB.",
    }), 413


# ============================================
# 16. JALANKAN SERVER
# ============================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(
        host="0.0.0.0",
        port=port,
        debug=debug_mode,
    )