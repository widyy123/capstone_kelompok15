from pathlib import Path
import json
import shutil

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ===================================
# KONFIGURASI
# ===================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS_HEAD = 12
EPOCHS_FINE = 25
FINE_TUNE_LAYERS = 80

# Atur ke 1.0 agar Level_2 tidak terlalu ditarik saat Level_3 ambigu
LEVEL2_EXTRA_WEIGHT = 1.0

# DAFTAR 5 KELAS
# Harus sama persis dengan nama folder dataset
CLASS_NAMES = [
    "Level_1",
    "Level_2",
    "Level_3",
    "Normal",
    "objek_tidak_dikenali"
]

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"
}

tf.keras.utils.set_random_seed(42)


# ===================================
# MEMERIKSA STRUKTUR DATASET
# ===================================

print("\n" + "=" * 50)
print("PEMERIKSAAN DATASET BURNSCAN 5 KELAS")
print("=" * 50)

train_counts = []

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

    if sorted(CLASS_NAMES) != actual_classes:
        raise ValueError(
            f"\nNama folder kelas pada {split} tidak cocok.\n"
            f"Seharusnya: {sorted(CLASS_NAMES)}\n"
            f"Ditemukan: {actual_classes}"
        )

    print(f"\nDATASET {split.upper()}")

    for name in CLASS_NAMES:

        class_dir = split_dir / name

        images = [
            p for p in class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in ALLOWED_EXTENSIONS
        ]

        if not images:
            raise ValueError(
                f"Tidak ada gambar pada: {class_dir}"
            )

        print(f"  {name}: {len(images)} gambar")

        if split == "train":
            train_counts.append(len(images))


# ===================================
# CADANGKAN MODEL LAMA
# ===================================

MODEL_DIR.mkdir(exist_ok=True)

old_model = MODEL_DIR / "burn_cnn.keras"
old_labels = MODEL_DIR / "labels.json"

if old_model.exists():

    backup_dir = BASE_DIR / "model_lama"
    backup_dir.mkdir(exist_ok=True)

    backup_model = backup_dir / "burn_cnn.keras"
    backup_labels = backup_dir / "labels.json"

    if not backup_model.exists():
        shutil.copy2(old_model, backup_model)
        print("\nModel lama berhasil dicadangkan.")

    if old_labels.exists() and not backup_labels.exists():
        shutil.copy2(old_labels, backup_labels)


# ===================================
# MEMBACA DATASET
# ===================================

def load_dataset(folder, shuffle=False):

    return tf.keras.utils.image_dataset_from_directory(
        folder,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=42
    )


def normalize_rgb(images, labels):

    images = tf.cast(images, tf.float32) / 255.0

    return images, labels


def prepare_dataset(dataset):

    dataset = dataset.map(
        normalize_rgb,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


print("\nMembaca dataset training...")
train_raw = load_dataset(
    DATASET_DIR / "train",
    shuffle=True
)

print("\nMembaca dataset validasi...")
val_raw = load_dataset(
    DATASET_DIR / "val",
    shuffle=False
)

print("\nMembaca dataset pengujian...")
test_raw = load_dataset(
    DATASET_DIR / "test",
    shuffle=False
)

train_data = prepare_dataset(train_raw)
val_data = prepare_dataset(val_raw)
test_data = prepare_dataset(test_raw)


# ===================================
# BOBOT KELAS
# ===================================

counts = np.array(
    train_counts,
    dtype=np.float32
)

total = counts.sum()

class_weight = {
    i: float(
        total / (len(CLASS_NAMES) * counts[i])
    )
    for i in range(len(CLASS_NAMES))
}

level2_index = CLASS_NAMES.index("Level_2")
class_weight[level2_index] *= LEVEL2_EXTRA_WEIGHT

print("\nBobot kelas:")

for i, name in enumerate(CLASS_NAMES):
    print(f"  {name}: {class_weight[i]:.3f}")


# ===================================
# ARSITEKTUR CNN MOBILENETV2
# ===================================

print("\nMembangun arsitektur CNN BurnScan...")

base = tf.keras.applications.MobileNetV2(
    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    ),
    include_top=False,
    weights="imagenet"
)

base.trainable = False

augment = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.2),
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomBrightness(
        0.25,
        value_range=(0.0, 1.0)
    ),
    layers.RandomContrast(0.25),
], name="augmentasi")

inputs = layers.Input(
    shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )
)

x = augment(inputs)

x = layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(x)

x = base(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(CLASS_NAMES),
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)


# ===================================
# KOMPILASI MODEL
# ===================================

def compile_model(learning_rate):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )


def make_callbacks():

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]


# ===================================
# TAHAP 1: TRAINING HEAD
# ===================================

compile_model(1e-3)

model.summary()

print("\n" + "=" * 50)
print("TAHAP 1: TRAINING KLASIFIKASI")
print("=" * 50)

history_head = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_HEAD,
    class_weight=class_weight,
    callbacks=make_callbacks()
)


# ===================================
# TAHAP 2: FINE-TUNING
# ===================================

print("\n" + "=" * 50)
print("TAHAP 2: FINE-TUNING CNN")
print("=" * 50)

base.trainable = True

for layer in base.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False

for layer in base.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

compile_model(3e-5)

history_fine = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_FINE,
    class_weight=class_weight,
    callbacks=make_callbacks()
)


# ===================================
# EVALUASI MODEL
# ===================================

print("\n" + "=" * 50)
print("EVALUASI MODEL CNN 5 KELAS")
print("=" * 50)

test_loss, test_accuracy = model.evaluate(
    test_data,
    verbose=1
)

print("\nTest Loss:", round(test_loss, 4))
print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)

y_true = []
y_pred = []
y_conf = []

for images, labels in test_data:

    probabilities = model.predict(
        images,
        verbose=0
    )

    y_true.extend(
        labels.numpy().tolist()
    )

    y_pred.extend(
        np.argmax(
            probabilities,
            axis=1
        ).tolist()
    )

    y_conf.extend(
        (np.max(probabilities, axis=1) * 100.0).tolist()
    )

matrix = np.zeros(
    (
        len(CLASS_NAMES),
        len(CLASS_NAMES)
    ),
    dtype=int
)

for actual, predicted in zip(y_true, y_pred):
    matrix[actual][predicted] += 1

print("\nConfusion Matrix")
print("Urutan kelas:", CLASS_NAMES)
print(matrix)

print("\nAkurasi per kelas:")

for i, name in enumerate(CLASS_NAMES):

    total_kelas = matrix[i].sum()
    benar = matrix[i][i]

    persen = (
        benar / total_kelas * 100
        if total_kelas
        else 0
    )

    print(
        f"  {name}: "
        f"{persen:.1f}% "
        f"({benar}/{total_kelas})"
    )


# ===================================
# GAMBAR SALAH PREDIKSI (FOKUS LEVEL 3 & OBJEK TIDAK DIKENALI)
# ===================================

for target_label in ["Level_3", "objek_tidak_dikenali", "Level_2"]:
    target_idx = CLASS_NAMES.index(target_label)
    print(f"\nGambar {target_label} yang salah diprediksi:")

    ada_salah = False
    for path, actual, predicted, conf in zip(
        test_raw.file_paths,
        y_true,
        y_pred,
        y_conf
    ):
        if actual == target_idx and predicted != target_idx:
            ada_salah = True
            print(
                f"  {Path(path).name} "
                f"-> {CLASS_NAMES[predicted]} ({conf:.2f}%)"
            )

    if not ada_salah:
        print(f"  Tidak ada kesalahan {target_label}.")


# ===================================
# SIMPAN MODEL, LABEL, RIWAYAT
# ===================================

model.save(
    MODEL_DIR / "burn_cnn.keras"
)

with open(
    MODEL_DIR / "labels.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        CLASS_NAMES,
        file,
        ensure_ascii=False,
        indent=4
    )

history = {}

for key in history_head.history:

    history[key] = (
        history_head.history[key]
        + history_fine.history.get(key, [])
    )

with open(
    MODEL_DIR / "training_history.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            key: [float(value) for value in values]
            for key, values in history.items()
        },
        file,
        indent=4
    )

print("\n" + "=" * 50)
print("TRAINING CNN BURNSCAN SELESAI")
print("=" * 50)

print("Jumlah kelas:", len(CLASS_NAMES))
print("Kategori:", CLASS_NAMES)

print("\nModel tersimpan:")
print(MODEL_DIR / "burn_cnn.keras")

print("\nLabel tersimpan:")
print(MODEL_DIR / "labels.json")