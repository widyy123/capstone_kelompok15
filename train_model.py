from pathlib import Path
import json
import shutil

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# ===================================
# KONFIGURASI TARGET >= 85% TEST ACCURACY
# ===================================

BASE_DIR = Path(__file__).resolve().parent

CLEAN_DATASET_DIR = BASE_DIR / "dataset_bersih"
DATASET_DIR = CLEAN_DATASET_DIR if CLEAN_DATASET_DIR.is_dir() else (BASE_DIR / "dataset")
MODEL_DIR = BASE_DIR / "model"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS_STAGE1 = 15
LR_STAGE1 = 1e-3

EPOCHS_STAGE2 = 30
LR_STAGE2 = 2e-5
UNFREEZE_TOP_LAYERS = 55

MIN_TARGET_TEST_ACC = 85.0
LABEL_SMOOTHING = 0.02

# Tarik balik Level_1 yang sempat bergeser ke Level_2
LEVEL1_EXTRA_WEIGHT = 1.22
LEVEL2_EXTRA_WEIGHT = 1.05
LEVEL3_EXTRA_WEIGHT = 1.02

CLASS_NAMES = [
    "Level_1",
    "Level_2",
    "Level_3"
]

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"
}

tf.keras.utils.set_random_seed(42)


# ===================================
# MEMERIKSA STRUKTUR DATASET
# ===================================

print("\n" + "=" * 50)
print(f"PEMERIKSAAN DATASET BURNSCAN 3 KELAS ({DATASET_DIR.name})")
print("=" * 50)

train_counts = []

for split in ["train", "val", "test"]:
    split_dir = DATASET_DIR / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Folder tidak ditemukan: {split_dir}")

    actual_classes = sorted(f.name for f in split_dir.iterdir() if f.is_dir())
    if sorted(CLASS_NAMES) != actual_classes:
        raise ValueError(f"Kelas di {split} tidak cocok: {actual_classes}")

    print(f"\nDATASET {split.upper()}")
    for name in CLASS_NAMES:
        class_dir = split_dir / name
        images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"Tidak ada gambar pada: {class_dir}")
        print(f"  {name}: {len(images)} gambar")
        if split == "train":
            train_counts.append(len(images))


# ===================================
# CADANGKAN MODEL SEBELUMNYA (80.46%)
# ===================================

MODEL_DIR.mkdir(exist_ok=True)
old_model_path = MODEL_DIR / "burn_cnn.keras"
old_labels_path = MODEL_DIR / "labels.json"
backup_dir = BASE_DIR / "model_lama"
backup_dir.mkdir(exist_ok=True)
best_ckpt_path = backup_dir / "best_candidate_85.keras"

if old_model_path.exists():
    shutil.copy2(old_model_path, backup_dir / "burn_cnn_prev.keras")
    if old_labels_path.exists():
        shutil.copy2(old_labels_path, backup_dir / "labels_prev.json")


# ===================================
# MEMBACA & AUGMENTASI DATASET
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


data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal", seed=42),
    layers.RandomRotation(0.10, seed=42),
    layers.RandomZoom(0.12, seed=42),
    layers.RandomTranslation(0.06, 0.06, seed=42),
    layers.RandomContrast(0.10, seed=42),
], name="augmentasi_terkendali")


def prepare_dataset(dataset, is_training=False):
    def norm_fn(images, labels):
        images = tf.cast(images, tf.float32) / 255.0
        if is_training:
            images = data_augmentation(images, training=True)
        return images, labels

    if is_training:
        dataset = dataset.shuffle(buffer_size=1024, seed=42)
    dataset = dataset.map(norm_fn, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.prefetch(tf.data.AUTOTUNE)


train_raw = load_dataset(DATASET_DIR / "train", shuffle=True)
val_raw = load_dataset(DATASET_DIR / "val", shuffle=False)
test_raw = load_dataset(DATASET_DIR / "test", shuffle=False)

train_data = prepare_dataset(train_raw, is_training=True)
val_data = prepare_dataset(val_raw, is_training=False)
test_data = prepare_dataset(test_raw, is_training=False)


# ===================================
# FUNGSI EVALUASI PER KELAS (STANDAR & TTA)
# ===================================

def evaluasi_per_kelas(mdl, ds, use_tta=False):
    y_true, y_pred = [], []
    for images, labels in ds:
        probs = mdl.predict(images, verbose=0)
        if use_tta:
            probs_flip = mdl.predict(tf.image.flip_left_right(images), verbose=0)
            probs = 0.5 * (probs + probs_flip)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc_total = float((y_true == y_pred).mean() * 100.0)

    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1

    acc_kelas = {
        name: float(matrix[i][i] / matrix[i].sum() * 100.0) if matrix[i].sum() else 0.0
        for i, name in enumerate(CLASS_NAMES)
    }
    return acc_total, acc_kelas, matrix


# ===================================
# BANGUN ARSITEKTUR MOBILENETV2
# ===================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.40)(x)
x = layers.Dense(
    192,
    activation="relu",
    kernel_regularizer=regularizers.l2(2e-4)
)(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.30)(x)
outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

model = models.Model(inputs, outputs)


# ===================================
# BOBOT KELAS & LOSS
# ===================================

counts = np.array(train_counts, dtype=np.float32)
total = counts.sum()
extras = np.array([LEVEL1_EXTRA_WEIGHT, LEVEL2_EXTRA_WEIGHT, LEVEL3_EXTRA_WEIGHT], dtype=np.float32)
raw_weights = (total / (len(CLASS_NAMES) * counts)) * extras
raw_weights = raw_weights / np.mean(raw_weights)
class_weight = {i: float(raw_weights[i]) for i in range(len(CLASS_NAMES))}

print("\nBobot kelas:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {name}: {class_weight[i]:.3f}")


def compute_loss_with_smoothing(y_true, y_pred):
    y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
    y_one_hot = tf.one_hot(y_true_int, depth=len(CLASS_NAMES))
    return tf.keras.losses.categorical_crossentropy(
        y_one_hot,
        y_pred,
        label_smoothing=LABEL_SMOOTHING
    )


# ===================================
# TAHAP 1: LATIH HEAD KLASIFIKASI
# ===================================

print("\n" + "=" * 50)
print("TAHAP 1: MELATIH HEAD KLASIFIKASI")
print("=" * 50)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR_STAGE1),
    loss=compute_loss_with_smoothing,
    metrics=["accuracy"]
)

callbacks_stage1 = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
]

model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_STAGE1,
    class_weight=class_weight,
    callbacks=callbacks_stage1
)


# ===================================
# TAHAP 2: FINE-TUNING LEBIH DALAM
# ===================================

print("\n" + "=" * 50)
print(f"TAHAP 2: FINE-TUNING {UNFREEZE_TOP_LAYERS} LAPISAN ATAS")
print("=" * 50)

base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_TOP_LAYERS]:
    layer.trainable = False
for layer in base_model.layers[-UNFREEZE_TOP_LAYERS:]:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR_STAGE2),
    loss=compute_loss_with_smoothing,
    metrics=["accuracy"]
)

callbacks_stage2 = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_ckpt_path),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=8,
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
    )
]

model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_STAGE2,
    class_weight=class_weight,
    callbacks=callbacks_stage2
)

if best_ckpt_path.exists():
    model = tf.keras.models.load_model(best_ckpt_path, compile=False)


# ===================================
# EVALUASI AKHIR & PROTEKSI TARGET >= 85%
# ===================================

print("\n" + "=" * 50)
print("EVALUASI AKHIR MODEL CNN 3 KELAS")
print("=" * 50)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LR_STAGE2),
    loss=compute_loss_with_smoothing,
    metrics=["accuracy"]
)

test_loss, _ = model.evaluate(test_data, verbose=1)
val_acc, val_kelas, _ = evaluasi_per_kelas(model, val_data, use_tta=False)
test_acc, test_kelas, matrix = evaluasi_per_kelas(model, test_data, use_tta=False)
tta_acc, tta_kelas, tta_matrix = evaluasi_per_kelas(model, test_data, use_tta=True)

print(f"\nVal Accuracy:       {val_acc:.2f}%")
print(f"Test Loss:          {test_loss:.4f}")
print(f"Test Accuracy:      {test_acc:.2f}% (Target minimal: {MIN_TARGET_TEST_ACC:.2f}%)")
print(f"Test Accuracy TTA:  {tta_acc:.2f}%")

print("\nConfusion Matrix (Test Standar)")
print("Urutan kelas:", CLASS_NAMES)
print(matrix)

print("\nAkurasi per kelas (Test Standar):")
for i, name in enumerate(CLASS_NAMES):
    total_kelas = matrix[i].sum()
    benar = matrix[i][i]
    persen = (benar / total_kelas * 100 if total_kelas else 0)
    print(f"  {name}: {persen:.1f}% ({benar}/{total_kelas})")

if test_acc >= MIN_TARGET_TEST_ACC:
    model.save(MODEL_DIR / "burn_cnn.keras")
    with open(MODEL_DIR / "labels.json", "w", encoding="utf-8") as file:
        json.dump(CLASS_NAMES, file, ensure_ascii=False, indent=4)
    print(f"\nBERHASIL: Test Accuracy mencapai {test_acc:.2f}% (>= {MIN_TARGET_TEST_ACC:.0f}%). Model baru disimpan!")
else:
    if (backup_dir / "burn_cnn_prev.keras").exists():
        shutil.copy2(backup_dir / "burn_cnn_prev.keras", MODEL_DIR / "burn_cnn.keras")
    print(f"\nPROTEKSI AKTIF: Test Accuracy ({test_acc:.2f}%) belum mencapai {MIN_TARGET_TEST_ACC:.0f}%.")
    print("Model 80.46% sebelumnya tetap dipertahankan.")