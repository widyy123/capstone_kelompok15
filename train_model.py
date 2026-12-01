
from pathlib import Path
from datetime import datetime
import os
import json
import hashlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras import layers, models, regularizers

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    balanced_accuracy_score
)

# ==========================================
# BURNSCAN - EFFICIENTNETB0
# CAPSTONE KELOMPOK 15
# CNN 3 KELAS TANPA HSV
# TARGET AKURASI 85%
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = (
    BASE_DIR / "training_results" /
    f"efficientnet_{RUN_ID}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# KONFIGURASI TRAINING
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

EPOCHS_HEAD = 30
EPOCHS_FINE = 30

FINE_TUNE_LAYERS = 40

LR_HEAD = 3e-4
LR_FINE = 1e-5

TARGET_ACCURACY = 0.85
SEED = 42

CLASS_NAMES = [
    "Level_1",
    "Level_2",
    "Level_3"
]

NUM_CLASSES = len(CLASS_NAMES)

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif"
}

tf.keras.utils.set_random_seed(SEED)

print("\n" + "=" * 65)
print("BURNSCAN - EFFICIENTNETB0")
print("TARGET AKURASI: 85%")
print("=" * 65)

print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))
print("Arsitektur: EfficientNetB0")
print("Jumlah kelas:", NUM_CLASSES)
print("Kategori:", CLASS_NAMES)
print("HSV: Tidak digunakan")

# ==========================================
# FUNGSI SIMPAN JSON
# ==========================================

def save_json(filename, data):

    with open(
        OUTPUT_DIR / filename,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# PEMERIKSAAN DATASET
# ==========================================

dataset_counts = {}
hash_records = {}

invalid_images = []
duplicates = []
unsupported_images = []

print("\nMEMERIKSA DATASET...")

for split in ["train", "val", "test"]:

    split_dir = DATASET_DIR / split

    if not split_dir.is_dir():

        raise FileNotFoundError(
            f"Folder tidak ditemukan: {split_dir}"
        )

    actual_classes = sorted(
        folder.name
        for folder in split_dir.iterdir()
        if folder.is_dir()
    )

    if actual_classes != sorted(CLASS_NAMES):

        raise ValueError(
            f"Kelas pada folder {split} tidak sesuai.\n"
            f"Ditemukan: {actual_classes}"
        )

    dataset_counts[split] = {}

    print(f"\nDATASET {split.upper()}")

    for class_name in CLASS_NAMES:

        class_dir = split_dir / class_name

        count = 0

        for path in sorted(class_dir.rglob("*")):

            if not path.is_file():
                continue

            if path.suffix.lower() in {
                ".webp", ".tif", ".tiff", ".heic"
            }:

                unsupported_images.append(str(path))
                continue

            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            try:

                with Image.open(path) as img:
                    img.verify()

                with Image.open(path) as img:
                    img.load()

                file_hash = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                if file_hash in hash_records:

                    duplicates.append({
                        "file_1": hash_records[file_hash],
                        "file_2": str(path)
                    })

                else:

                    hash_records[file_hash] = str(path)

                count += 1

            except Exception as error:

                invalid_images.append({
                    "file": str(path),
                    "error": str(error)
                })

        if count == 0:

            raise ValueError(
                f"Tidak ada gambar valid: {class_dir}"
            )

        dataset_counts[split][class_name] = count

        print(f"{class_name}: {count} gambar")

save_json(
    "dataset_report.json",
    {
        "dataset_counts": dataset_counts,
        "invalid_images": invalid_images,
        "duplicates": duplicates,
        "unsupported_images": unsupported_images
    }
)

if invalid_images or duplicates or unsupported_images:

    raise ValueError(
        "Dataset perlu diperbaiki.\n"
        f"Lihat: {OUTPUT_DIR / 'dataset_report.json'}"
    )

print("\nPEMERIKSAAN DATASET BERHASIL")
print("Gambar rusak: 0")
print("Duplikat identik: 0")

# ==========================================
# MEMBACA DATASET
# ==========================================

def load_dataset(split, shuffle=False):

    return tf.keras.utils.image_dataset_from_directory(

        DATASET_DIR / split,

        labels="inferred",

        label_mode="categorical",

        class_names=CLASS_NAMES,

        color_mode="rgb",

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        shuffle=shuffle,

        seed=SEED

    )


def normalize(images, labels):

    images = tf.cast(
        images,
        tf.float32
    ) / 255.0

    return images, labels


def prepare(dataset):

    return dataset.map(

        normalize,

        num_parallel_calls=tf.data.AUTOTUNE

    ).prefetch(
        tf.data.AUTOTUNE
    )


train_raw = load_dataset("train", True)
val_raw = load_dataset("val", False)

train_data = prepare(train_raw)
val_data = prepare(val_raw)

# ==========================================
# CLASS WEIGHT
# ==========================================

# Bobot tambahan untuk kelas yang sebelumnya
# sering salah dikenali.
# Nilai ini merupakan konfigurasi eksperimen.

class_weight = {

    0: 1.00,

    1: 1.15,

    2: 1.20

}

print("\nCLASS WEIGHT")

for index, name in enumerate(CLASS_NAMES):

    print(
        f"{name}: {class_weight[index]:.2f}"
    )

# ==========================================
# DATA AUGMENTATION
# ==========================================

augmentation = models.Sequential([

    layers.RandomFlip(
        "horizontal"
    ),

    layers.RandomRotation(
        0.08
    ),

    layers.RandomZoom(
        0.10
    ),

    layers.RandomTranslation(
        0.05,
        0.05
    ),

    layers.RandomBrightness(
        0.03,
        value_range=(0.0, 1.0)
    ),

    layers.RandomContrast(
        0.03
    ),

    layers.ReLU(
        max_value=1.0
    )

], name="burnscan_augmentation")

# ==========================================
# ARSITEKTUR CNN EFFICIENTNETB0
# ==========================================

print("\nMEMBANGUN MODEL EFFICIENTNETB0...")

base = tf.keras.applications.EfficientNetB0(

    weights="imagenet",

    include_top=False,

    input_shape=(224, 224, 3)

)

base.trainable = False

inputs = layers.Input(

    shape=(224, 224, 3),

    name="input_image"

)

x = augmentation(inputs)

# Input model tetap RGB 0-1.
# EfficientNetB0 menggunakan input 0-255.

x = layers.Rescaling(
    255.0,
    name="efficientnet_preprocessing"
)(x)

x = base(
    x,
    training=False
)

# ==========================================
# CLASSIFICATION HEAD
# ==========================================

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(
    0.35
)(x)

x = layers.Dense(

    128,

    activation="swish",

    kernel_regularizer=regularizers.l2(
        2e-4
    )

)(x)

x = layers.Dropout(
    0.40
)(x)

outputs = layers.Dense(

    NUM_CLASSES,

    activation="softmax",

    name="classification_output"

)(x)

model = models.Model(

    inputs=inputs,

    outputs=outputs,

    name="BurnScan_EfficientNetB0"

)

model.summary()

# ==========================================
# KOMPILASI MODEL
# ==========================================

def compile_model(learning_rate):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(

            learning_rate=learning_rate,

            clipnorm=1.0

        ),

        loss=tf.keras.losses.CategoricalCrossentropy(

            label_smoothing=0.02

        ),

        metrics=[

            tf.keras.metrics.CategoricalAccuracy(
                name="accuracy"
            )

        ]

    )


# ==========================================
# CALLBACKS
# ==========================================

def make_callbacks(stage):

    return [

        tf.keras.callbacks.ModelCheckpoint(

            filepath=str(
                OUTPUT_DIR / f"best_{stage}.keras"
            ),

            monitor="val_accuracy",

            mode="max",

            save_best_only=True,

            verbose=1

        ),

        tf.keras.callbacks.EarlyStopping(

            monitor="val_accuracy",

            mode="max",

            patience=7,

            restore_best_weights=True,

            verbose=1

        ),

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_loss",

            mode="min",

            factor=0.5,

            patience=3,

            min_lr=1e-7,

            verbose=1

        ),

        tf.keras.callbacks.CSVLogger(

            str(
                OUTPUT_DIR / f"history_{stage}.csv"
            )

        ),

        tf.keras.callbacks.TerminateOnNaN()

    ]


# ==========================================
# TAHAP 1 - TRAINING CLASSIFICATION HEAD
# ==========================================

print("\n" + "=" * 65)
print("TAHAP 1 - TRAINING CLASSIFICATION HEAD")
print("=" * 65)

compile_model(
    LR_HEAD
)

history_head = model.fit(

    train_data,

    validation_data=val_data,

    epochs=EPOCHS_HEAD,

    class_weight=class_weight,

    callbacks=make_callbacks("head")

)

# ==========================================
# RESTORE CHECKPOINT TERBAIK
# ==========================================

best_head = tf.keras.models.load_model(

    OUTPUT_DIR / "best_head.keras",

    compile=False

)

model.set_weights(
    best_head.get_weights()
)

del best_head

# ==========================================
# TAHAP 2 - FINE-TUNING
# ==========================================

print("\n" + "=" * 65)
print("TAHAP 2 - FINE-TUNING EFFICIENTNETB0")
print("=" * 65)

base.trainable = True

for layer in base.layers:

    layer.trainable = False

for layer in base.layers[-FINE_TUNE_LAYERS:]:

    if not isinstance(

        layer,

        layers.BatchNormalization

    ):

        layer.trainable = True

compile_model(
    LR_FINE
)

history_fine = model.fit(

    train_data,

    validation_data=val_data,

    epochs=EPOCHS_FINE,

    class_weight=class_weight,

    callbacks=make_callbacks("fine")

)

# ==========================================
# PILIH MODEL TERBAIK
# ==========================================

print("\nMEMILIH MODEL TERBAIK...")

head_model = tf.keras.models.load_model(

    OUTPUT_DIR / "best_head.keras"

)

fine_model = tf.keras.models.load_model(

    OUTPUT_DIR / "best_fine.keras"

)

head_loss, head_acc = head_model.evaluate(

    val_data,

    verbose=0

)

fine_loss, fine_acc = fine_model.evaluate(

    val_data,

    verbose=0

)

print(
    f"Best Head Validation Accuracy: "
    f"{head_acc * 100:.2f}%"
)

print(
    f"Best Fine Validation Accuracy: "
    f"{fine_acc * 100:.2f}%"
)

if fine_acc > head_acc or (
    fine_acc == head_acc
    and fine_loss < head_loss
):

    best_model = fine_model
    selected_stage = "fine"

    val_accuracy = fine_acc
    val_loss = fine_loss

else:

    best_model = head_model
    selected_stage = "head"

    val_accuracy = head_acc
    val_loss = head_loss

print("Model terpilih:", selected_stage)

# ==========================================
# EVALUASI DATA TESTING
# ==========================================

print("\n" + "=" * 65)
print("EVALUASI MODEL CNN BURNSCAN")
print("=" * 65)

test_raw = load_dataset("test", False)
test_data = prepare(test_raw)

test_loss, test_accuracy = best_model.evaluate(

    test_data,

    verbose=1

)

y_true = []
y_pred = []
y_conf = []

for images, labels in test_data:

    probabilities = best_model(

        images,

        training=False

    ).numpy()

    y_true.extend(

        np.argmax(

            labels.numpy(),

            axis=1

        ).tolist()

    )

    y_pred.extend(

        np.argmax(

            probabilities,

            axis=1

        ).tolist()

    )

    y_conf.extend(

        np.max(

            probabilities,

            axis=1

        ).tolist()

    )

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_conf = np.array(y_conf)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report_text = classification_report(

    y_true,

    y_pred,

    labels=list(range(NUM_CLASSES)),

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0

)

report_dict = classification_report(

    y_true,

    y_pred,

    labels=list(range(NUM_CLASSES)),

    target_names=CLASS_NAMES,

    output_dict=True,

    zero_division=0

)

balanced_accuracy = balanced_accuracy_score(

    y_true,

    y_pred

)

print("\nCLASSIFICATION REPORT")
print(report_text)

# ==========================================
# CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(

    y_true,

    y_pred,

    labels=list(range(NUM_CLASSES))

)

print("\nCONFUSION MATRIX")

print("Urutan kelas:", CLASS_NAMES)
print(matrix)

print("\nRECALL PER KELAS")

for index, class_name in enumerate(CLASS_NAMES):

    correct = matrix[index, index]

    total_class = matrix[index].sum()

    recall = (

        correct / total_class

        if total_class

        else 0

    )

    print(

        f"{class_name}: "

        f"{recall * 100:.2f}% "

        f"({correct}/{total_class})"

    )

# ==========================================
# SIMPAN GRAFIK CONFUSION MATRIX
# ==========================================

fig, ax = plt.subplots(figsize=(8, 7))

ConfusionMatrixDisplay(

    confusion_matrix=matrix,

    display_labels=CLASS_NAMES

).plot(

    ax=ax,

    cmap="Greens",

    values_format="d"

)

ax.set_title("BurnScan - Confusion Matrix")

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "confusion_matrix.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close(fig)

# ==========================================
# RIWAYAT TRAINING
# ==========================================

history = {}

for key in [

    "accuracy",

    "val_accuracy",

    "loss",

    "val_loss"

]:

    history[key] = [

        float(value)

        for value in (

            history_head.history[key]

            + history_fine.history[key]

        )

    ]

save_json(
    "training_history.json",
    history
)

epochs = range(

    1,

    len(history["accuracy"]) + 1

)

head_count = len(

    history_head.history["accuracy"]

)

# ==========================================
# GRAFIK ACCURACY
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(

    epochs,

    history["accuracy"],

    label="Training Accuracy",

    color="#16856A"

)

plt.plot(

    epochs,

    history["val_accuracy"],

    label="Validation Accuracy",

    color="#E6A23C"

)

plt.axhline(

    TARGET_ACCURACY,

    linestyle="--",

    color="gray",

    label="Target 85%"

)

plt.axvline(

    head_count + 0.5,

    linestyle=":",

    color="gray",

    label="Mulai Fine-Tuning"

)

plt.title(

    "BurnScan - Training & Validation Accuracy"

)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.ylim(0, 1.05)

plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "accuracy_graph.png",

    dpi=300

)

plt.close()

# ==========================================
# GRAFIK LOSS
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(

    epochs,

    history["loss"],

    label="Training Loss",

    color="#16856A"

)

plt.plot(

    epochs,

    history["val_loss"],

    label="Validation Loss",

    color="#E76F51"

)

plt.axvline(

    head_count + 0.5,

    linestyle=":",

    color="gray",

    label="Mulai Fine-Tuning"

)

plt.title(

    "BurnScan - Training & Validation Loss"

)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "loss_graph.png",

    dpi=300

)

plt.close()

# ==========================================
# EVALUASI CONFIDENCE 85%
# ==========================================

confidence_threshold = 0.85

accepted = (

    y_conf >= confidence_threshold

)

accepted_count = int(

    accepted.sum()

)

coverage = float(

    accepted.mean()

)

accepted_accuracy = (

    float(

        np.mean(

            y_true[accepted]

            == y_pred[accepted]

        )

    )

    if accepted_count > 0

    else None

)

print("\nEVALUASI CONFIDENCE 85%")

print(

    f"Coverage: {coverage * 100:.2f}%"

)

if accepted_accuracy is not None:

    print(

        f"Akurasi prediksi yang diterima: "

        f"{accepted_accuracy * 100:.2f}%"

    )

else:

    print("Tidak ada prediksi yang diterima.")

# ==========================================
# SIMPAN DAFTAR SALAH PREDIKSI
# ==========================================

wrong_predictions = []

for index, path in enumerate(test_raw.file_paths):

    if y_true[index] != y_pred[index]:

        wrong_predictions.append({

            "image": path,

            "actual": CLASS_NAMES[
                int(y_true[index])
            ],

            "predicted": CLASS_NAMES[
                int(y_pred[index])
            ],

            "confidence": float(
                y_conf[index]
            )

        })

save_json(

    "wrong_predictions.json",

    wrong_predictions

)

# ==========================================
# SIMPAN MODEL
# ==========================================

best_model.save(

    OUTPUT_DIR / "burn_cnn.keras"

)

save_json(

    "labels.json",

    CLASS_NAMES

)

with open(

    OUTPUT_DIR / "classification_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(report_text)

# ==========================================
# SIMPAN HASIL EVALUASI
# ==========================================

evaluation_result = {

    "architecture": "EfficientNetB0",

    "selected_stage": selected_stage,

    "class_names": CLASS_NAMES,

    "image_size": list(IMAGE_SIZE),

    "input_color": "RGB",

    "input_range": "0-1",

    "hsv_used": False,

    "batch_size": BATCH_SIZE,

    "class_weight": class_weight,

    "fine_tune_layers": FINE_TUNE_LAYERS,

    "validation_accuracy": float(val_accuracy),

    "validation_loss": float(val_loss),

    "test_accuracy": float(test_accuracy),

    "test_loss": float(test_loss),

    "balanced_accuracy": float(
        balanced_accuracy
    ),

    "classification_report": report_dict,

    "confusion_matrix": matrix.tolist(),

    "confidence_threshold": confidence_threshold,

    "accepted_predictions": accepted_count,

    "coverage": coverage,

    "accepted_accuracy": accepted_accuracy,

    "target_accuracy": TARGET_ACCURACY

}

save_json(

    "evaluation_result.json",

    evaluation_result

)

# ==========================================
# RINGKASAN AKHIR
# ==========================================

print("\n" + "=" * 65)
print("TRAINING CNN BURNSCAN SELESAI")
print("=" * 65)

print("Arsitektur: EfficientNetB0")
print("HSV: Tidak digunakan")
print("Jumlah kelas:", NUM_CLASSES)
print("Kategori:", CLASS_NAMES)
print("Model terpilih:", selected_stage)

print(

    f"Validation Accuracy: "

    f"{val_accuracy * 100:.2f}%"

)

print(

    f"Test Accuracy: "

    f"{test_accuracy * 100:.2f}%"

)

print(

    f"Balanced Accuracy: "

    f"{balanced_accuracy * 100:.2f}%"

)

print(

    f"Test Loss: {test_loss:.4f}"

)

print(

    "Jumlah prediksi benar:",

    int(np.sum(y_true == y_pred))

)

print(

    "Jumlah prediksi salah:",

    int(np.sum(y_true != y_pred))

)

if test_accuracy >= TARGET_ACCURACY:

    print("TARGET AKURASI 85% TERCAPAI")

elif test_accuracy > 0.80:

    print("AKURASI DI ATAS 80% TERCAPAI")

else:

    print("TARGET AKURASI BELUM TERCAPAI")

print("\nModel baru tersimpan di:")

print(

    OUTPUT_DIR / "burn_cnn.keras"

)

print("\nModel lama website tidak ditimpa.")

print("\nSeluruh laporan tersimpan di:")

print(OUTPUT_DIR)

print("=" * 65)
