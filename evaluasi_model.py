import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
)

# ===================================
# KONFIGURASI (harus sama dengan train_model.py dan app.py)
# ===================================

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DATASET_DIR = BASE_DIR / "dataset_bersih"
DATASET_DIR = CLEAN_DATASET_DIR if CLEAN_DATASET_DIR.is_dir() else (BASE_DIR / "dataset")
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "hasil_evaluasi"
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Pemakaian:
#   python evaluasi_model.py        -> evaluasi data test
#   python evaluasi_model.py val    -> evaluasi data val
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"

# ===================================
# MEMUAT MODEL DAN LABEL
# ===================================

print(f"Menggunakan folder dataset: {DATASET_DIR.name}")
print("Memuat model CNN BurnScan...")
model = tf.keras.models.load_model(MODEL_DIR / "burn_cnn.keras", compile=False)

with open(MODEL_DIR / "labels.json", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

print(f"Kategori ({len(CLASS_NAMES)} kelas):", CLASS_NAMES)

# ===================================
# MEMBACA DATASET
# ===================================

print(f"Membaca dataset {SPLIT}...")
raw_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / SPLIT,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,  # wajib False agar urutan label sejajar dengan prediksi
)
file_paths = list(raw_dataset.file_paths)


# Normalisasi sama persis dengan train_model.py: 0-255 -> 0-1
# (Rescaling ke -1..1 untuk MobileNetV2 sudah ada DI DALAM model)
def normalize_rgb(images, labels):
    return tf.cast(images, tf.float32) / 255.0, labels


dataset = raw_dataset.map(normalize_rgb).prefetch(tf.data.AUTOTUNE)

# ===================================
# PREDIKSI & CONFIDENCE
# ===================================

print(f"Melakukan prediksi data {SPLIT} BurnScan...")

y_true, y_pred, y_conf = [], [], []
for images, labels in dataset:
    probs = model.predict(images, verbose=0)
    y_true.extend(labels.numpy().tolist())
    y_pred.extend(np.argmax(probs, axis=1).tolist())
    y_conf.extend((np.max(probs, axis=1) * 100.0).tolist())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_conf = np.array(y_conf)

# ===================================
# HASIL
# ===================================

akurasi = (y_true == y_pred).mean() * 100
qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(CLASS_NAMES))),
    target_names=CLASS_NAMES,
    digits=2,
    zero_division=0,
)
matrix = confusion_matrix(
    y_true, y_pred, labels=list(range(len(CLASS_NAMES)))
)

print("\n" + "=" * 50)
print(f"HASIL EVALUASI MODEL CNN BURNSCAN ({SPLIT.upper()})")
print("=" * 50)
print(f"Accuracy : {akurasi:.2f}%")
print(f"QWK      : {qwk:.3f}  (kesesuaian berurutan, 1 = sempurna)")
print("\nClassification Report:")
print(report)

print("Confusion matrix (baris = label asli, kolom = prediksi)")
print("           " + "  ".join(f"{n:>10s}" for n in CLASS_NAMES))
for i, name in enumerate(CLASS_NAMES):
    print(f"{name:10s} " + "  ".join(f"{v:10d}" for v in matrix[i]))

print("\nAkurasi per kelas:")
for i, name in enumerate(CLASS_NAMES):
    total = matrix[i].sum()
    benar = matrix[i][i]
    persen = benar / total * 100 if total else 0
    print(f"  {name:10s}: {persen:5.1f}%  ({benar}/{total})")

print("\nRata-rata & rentang confidence per kelas asli:")
for i, name in enumerate(CLASS_NAMES):
    mask = y_true == i
    if np.any(mask):
        print(
            f"  {name:10s}: rata-rata {y_conf[mask].mean():5.2f}% "
            f"(min {y_conf[mask].min():5.2f}%, max {y_conf[mask].max():5.2f}%)"
        )

print("\nKesalahan terbesar per kelas:")
for i, name in enumerate(CLASS_NAMES):
    salah = matrix[i].copy()
    salah[i] = 0
    if salah.sum() > 0:
        j = int(np.argmax(salah))
        mask_pair = (y_true == i) & (y_pred == j)
        avg_err_conf = y_conf[mask_pair].mean() if np.any(mask_pair) else 0.0
        print(
            f"  {name} paling sering ditebak sebagai {CLASS_NAMES[j]} "
            f"({salah[j]} gambar, rata-rata confidence {avg_err_conf:.2f}%)"
        )

tertukar_l1_l2 = []
if "Level_1" in CLASS_NAMES and "Level_2" in CLASS_NAMES:
    idx_l1 = CLASS_NAMES.index("Level_1")
    idx_l2 = CLASS_NAMES.index("Level_2")
    for path, t, p, conf in zip(file_paths, y_true, y_pred, y_conf):
        if {int(t), int(p)} == {idx_l1, idx_l2} and int(t) != int(p):
            rel = Path(path).relative_to(BASE_DIR) if Path(path).is_relative_to(BASE_DIR) else Path(path)
            tertukar_l1_l2.append((CLASS_NAMES[int(t)], CLASS_NAMES[int(p)], float(conf), str(rel)))

print(f"\nGambar tertukar Level_1 <-> Level_2 ({len(tertukar_l1_l2)}):")
for asli, pred, conf, rel in tertukar_l1_l2:
    print(f"  Asli: {asli:7s} | Prediksi: {pred:7s} ({conf:5.1f}%) -> {rel}")

# ===================================
# MENYIMPAN HASIL
# ===================================

with open(OUTPUT_DIR / f"laporan_{SPLIT}.txt", "w", encoding="utf-8") as f:
    f.write(f"Dataset: {DATASET_DIR.name}\n")
    f.write(f"Accuracy: {akurasi:.2f}%\n")
    f.write(f"QWK: {qwk:.3f}\n\n")
    f.write(report)
    f.write("\nConfusion matrix:\n")
    f.write(np.array2string(matrix))
    f.write("\n\nRata-rata confidence per kelas asli:\n")
    for i, name in enumerate(CLASS_NAMES):
        mask = y_true == i
        if np.any(mask):
            f.write(
                f"  {name}: rata-rata {y_conf[mask].mean():.2f}% "
                f"(min {y_conf[mask].min():.2f}%, max {y_conf[mask].max():.2f}%)\n"
            )
    f.write(f"\nGambar tertukar Level_1 <-> Level_2 ({len(tertukar_l1_l2)}):\n")
    for asli, pred, conf, rel in tertukar_l1_l2:
        f.write(f"  Asli: {asli} | Prediksi: {pred} ({conf:.1f}%) -> {rel}\n")

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(matrix, cmap="Blues")
ax.set_xticks(range(len(CLASS_NAMES)))
ax.set_yticks(range(len(CLASS_NAMES)))
ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
ax.set_yticklabels(CLASS_NAMES)
ax.set_xlabel("Prediksi")
ax.set_ylabel("Label asli")
ax.set_title(f"Confusion Matrix ({SPLIT} - {DATASET_DIR.name})")
batas = matrix.max() / 2 if matrix.max() else 0
for i in range(len(CLASS_NAMES)):
    for j in range(len(CLASS_NAMES)):
        ax.text(
            j, i, matrix[i, j], ha="center", va="center",
            color="white" if matrix[i, j] > batas else "black",
        )
fig.colorbar(im)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"confusion_matrix_{SPLIT}.png", dpi=150)
plt.close(fig)

print(f"\nHasil disimpan di folder {OUTPUT_DIR.name}.")
print("Evaluasi model BurnScan selesai.")