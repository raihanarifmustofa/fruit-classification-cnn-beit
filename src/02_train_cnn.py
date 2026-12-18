import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 40

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow Version:", tf.__version__)

# ============================================================
# 2. LOAD PREPROCESSED DATASET
# ============================================================

DATA_DIR = Path("/content/fruit_processed")
MANIFEST_PATH = DATA_DIR / "manifest.csv"

# Jika folder hasil preprocessing belum tersedia,
# ekstrak file ZIP hasil preprocessing.

if not MANIFEST_PATH.exists():

    ZIP_PATH = Path("/content/fruit_processed.zip")

    if not ZIP_PATH.exists():
        from google.colab import files

        print("Upload fruit_processed.zip")
        uploaded = files.upload()

        ZIP_PATH = Path(next(iter(uploaded.keys())))

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)

# Read manifest
manifest = pd.read_csv(MANIFEST_PATH)

manifest["label_id"] = manifest["label_id"].astype(int)

# Check image availability
manifest = manifest[
    manifest["segmented_image_path"].apply(os.path.isfile)
].copy()

# Class names based on label IDs
class_names = (
    manifest[["label_id", "class_name"]]
    .drop_duplicates()
    .sort_values("label_id")["class_name"]
    .tolist()
)

NUM_CLASSES = len(class_names)

print("\nClass Names:", class_names)
print("Number of Classes:", NUM_CLASSES)

# Split dataset
train_df = manifest[manifest["split"] == "train"].copy()
valid_df = manifest[manifest["split"] == "valid"].copy()
test_df = manifest[manifest["split"] == "test"].copy()

print("\nDataset Distribution")
print("Training   :", len(train_df))
print("Validation :", len(valid_df))
print("Testing    :", len(test_df))

# ============================================================
# 3. IMAGE LOADING AND PREPROCESSING
# ============================================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.image.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(dataframe, training=False):

    image_paths = dataframe[
        "segmented_image_path"
    ].astype(str).values

    labels = dataframe[
        "label_id"
    ].astype("int32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


train_ds = create_dataset(train_df, training=True)
valid_ds = create_dataset(valid_df)
test_ds = create_dataset(test_df)

# ============================================================
# 4. CLASS WEIGHT
# ============================================================

# Handle class imbalance in the training dataset

classes = np.unique(train_df["label_id"])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label_id"]
)

class_weights = dict(
    zip(classes, weights)
)

print("\nClass Weights:")
print(class_weights)

# ============================================================
# 5. DATA AUGMENTATION
# ============================================================

data_augmentation = models.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.08),

    layers.RandomZoom(0.10),

    layers.RandomContrast(0.10)

], name="data_augmentation")


# ============================================================
# 6. BUILD CNN ARCHITECTURE
# ============================================================

inputs = layers.Input(
    shape=(224, 224, 3)
)

# Data augmentation
x = data_augmentation(inputs)

# Normalize pixel values
x = layers.Rescaling(1./255)(x)


# CNN Block 1
x = layers.Conv2D(
    32, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.Conv2D(
    32, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.15)(x)


# CNN Block 2
x = layers.Conv2D(
    64, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.Conv2D(
    64, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.15)(x)


# CNN Block 3
x = layers.Conv2D(
    128, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.Conv2D(
    128, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.20)(x)


# CNN Block 4
x = layers.Conv2D(
    256, (3, 3),
    padding="same",
    use_bias=False
)(x)

x = layers.BatchNormalization()(x)
x = layers.Activation("relu")(x)

x = layers.MaxPooling2D((2, 2))(x)
x = layers.Dropout(0.25)(x)


# Feature extraction
x = layers.GlobalAveragePooling2D()(x)

# Fully Connected Layer
x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.4)(x)

# Output Layer
outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)


# Create model
cnn_model = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="Fruit_CNN"
)

# ============================================================
# 7. COMPILE MODEL
# ============================================================

cnn_model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

cnn_model.summary()


# ============================================================
# 8. CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    ModelCheckpoint(
        "/content/best_cnn_fruit.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

]


# ============================================================
# 9. TRAINING CNN MODEL
# ============================================================

history = cnn_model.fit(

    train_ds,

    validation_data=valid_ds,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1

)


# ============================================================
# 10. TRAINING AND VALIDATION ACCURACY
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# 11. LOAD BEST MODEL
# ============================================================

cnn_model = tf.keras.models.load_model(
    "/content/best_cnn_fruit.keras"
)


# ============================================================
# 12. TESTING MODEL
# ============================================================

test_loss, test_accuracy = cnn_model.evaluate(
    test_ds,
    verbose=1
)

print("\n========== CNN TEST RESULTS ==========")

print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ============================================================
# 13. PREDICTION
# ============================================================

y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

y_probability = cnn_model.predict(test_ds)

y_pred = np.argmax(
    y_probability,
    axis=1
)


# ============================================================
# 14. CLASSIFICATION REPORT
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(10, 8))

plt.imshow(cm, interpolation="nearest")

plt.title("CNN Confusion Matrix")

plt.colorbar()

plt.xticks(
    np.arange(NUM_CLASSES),
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    np.arange(NUM_CLASSES),
    class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):

        plt.text(
            j, i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.show()


# ============================================================
# 16. SAVE FINAL MODEL
# ============================================================

cnn_model.save(
    "/content/cnn_fruit_classifier.keras"
)

print("\nCNN Model successfully saved!")


# ============================================================
# 17. DOWNLOAD MODEL
# ============================================================

from google.colab import files

files.download(
    "/content/cnn_fruit_classifier.keras"
)