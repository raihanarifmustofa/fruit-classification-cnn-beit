import os
import zipfile
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from transformers import BeitForImageClassification, BeitImageProcessor
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
MODEL_NAME = "microsoft/beit-base-patch16-224"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.05
PATIENCE = 4  # early stopping on validation loss

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ============================================================
# 2. LOAD PREPROCESSED DATASET (from the pre-processing step)
# ============================================================

DATA_DIR = Path("/content/fruit_processed")
MANIFEST_PATH = DATA_DIR / "manifest.csv"

# If the processed folder is not available (e.g. new session),
# extract the ZIP produced by the pre-processing step.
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

manifest = pd.read_csv(MANIFEST_PATH)
manifest["label_id"] = manifest["label_id"].astype(int)
manifest = manifest[manifest["segmented_image_path"].apply(os.path.isfile)].copy()

class_names = (
    manifest[["label_id", "class_name"]]
    .drop_duplicates()
    .sort_values("label_id")["class_name"]
    .tolist()
)
NUM_CLASSES = len(class_names)
id2label = {i: n for i, n in enumerate(class_names)}
label2id = {n: i for i, n in id2label.items()}

print("Class Names:", class_names)
print("Number of Classes:", NUM_CLASSES)

train_df = manifest[manifest["split"] == "train"].reset_index(drop=True)
valid_df = manifest[manifest["split"] == "valid"].reset_index(drop=True)
test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)

print("\nDataset Distribution")
print("Training   :", len(train_df))
print("Validation :", len(valid_df))
print("Testing    :", len(test_df))

# ============================================================
# 3. DATASET AND TRANSFORMS
# ============================================================

# Use the normalization statistics expected by the pretrained BEiT
processor = BeitImageProcessor.from_pretrained(MODEL_NAME)
mean, std = processor.image_mean, processor.image_std
print("BEiT mean/std:", mean, std)

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15, fill=255),  # white fill matches the white background
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ColorJitter(contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])


class FruitDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.paths = dataframe["segmented_image_path"].astype(str).tolist()
        self.labels = dataframe["label_id"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image), self.labels[idx]


train_loader = DataLoader(FruitDataset(train_df, train_tf), batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=2, pin_memory=True)
valid_loader = DataLoader(FruitDataset(valid_df, eval_tf), batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(FruitDataset(test_df, eval_tf), batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=2, pin_memory=True)

# ============================================================
# 4. CLASS WEIGHT (handle class imbalance)
# ============================================================

classes = np.unique(train_df["label_id"])
weights = compute_class_weight(class_weight="balanced", classes=classes,
                               y=train_df["label_id"])
class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
print("\nClass Weights:", dict(zip(classes, np.round(weights, 3))))

# ============================================================
# 5. BUILD BEiT MODEL
# ============================================================

model = BeitForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,  # replace the 1000-class ImageNet head
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")

# ============================================================
# 6. OPTIMIZER, LOSS, SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss(weight=class_weights)

no_decay = ["bias", "LayerNorm.weight", "layernorm", "lambda"]
param_groups = [
    {"params": [p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)],
     "weight_decay": WEIGHT_DECAY},
    {"params": [p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)],
     "weight_decay": 0.0},
]
optimizer = torch.optim.AdamW(param_groups, lr=LEARNING_RATE)

total_steps = EPOCHS * len(train_loader)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, total_steps=total_steps,
    pct_start=0.1, anneal_strategy="cos"
)

use_amp = device.type == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

# ============================================================
# 7. TRAIN / EVAL FUNCTIONS
# ============================================================

def run_epoch(loader, training):
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(pixel_values=images).logits
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += images.size(0)

    return total_loss / count, correct / count


# ============================================================
# 8. TRAINING BEiT MODEL
# ============================================================

BEST_PATH = "/content/best_beit_fruit.pt"
history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
best_val_loss, best_val_acc, wait = float("inf"), 0.0, 0

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = run_epoch(train_loader, training=True)
    va_loss, va_acc = run_epoch(valid_loader, training=False)

    history["loss"].append(tr_loss)
    history["accuracy"].append(tr_acc)
    history["val_loss"].append(va_loss)
    history["val_accuracy"].append(va_acc)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"loss {tr_loss:.4f} acc {tr_acc:.4f} | "
          f"val_loss {va_loss:.4f} val_acc {va_acc:.4f}")

    if va_loss < best_val_loss:
        best_val_loss, best_val_acc, wait = va_loss, va_acc, 0
        torch.save(model.state_dict(), BEST_PATH)
        print("  -> best model saved")
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

# ============================================================
# 9. TRAINING AND VALIDATION CURVES
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")
plt.title("BEiT Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")
plt.title("BEiT Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ============================================================
# 10. LOAD BEST MODEL AND TEST
# ============================================================

model.load_state_dict(torch.load(BEST_PATH, map_location=device))
model.eval()

y_true, y_pred = [], []
test_loss_sum = 0.0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(pixel_values=images).logits
            loss = criterion(logits, labels)
        test_loss_sum += loss.item() * images.size(0)
        y_pred.extend(logits.argmax(1).cpu().numpy())
        y_true.extend(labels.cpu().numpy())

y_true, y_pred = np.array(y_true), np.array(y_pred)
test_loss = test_loss_sum / len(y_true)
test_accuracy = (y_true == y_pred).mean()

print("\n========== BEiT TEST RESULTS ==========")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========\n")
print(classification_report(
    y_true, y_pred,
    labels=np.arange(NUM_CLASSES),
    target_names=class_names,
    zero_division=0
))

# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))

plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest")
plt.title("BEiT Confusion Matrix")
plt.colorbar()
plt.xticks(np.arange(NUM_CLASSES), class_names, rotation=45, ha="right")
plt.yticks(np.arange(NUM_CLASSES), class_names)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()
plt.show()

# ============================================================
# 13. SAVE FINAL MODEL
# ============================================================

SAVE_DIR = "/content/beit_fruit_classifier"
model.save_pretrained(SAVE_DIR)
processor.save_pretrained(SAVE_DIR)
print("\nBEiT Model successfully saved to", SAVE_DIR)

# ============================================================
# 14. DOWNLOAD MODEL
# ============================================================

import shutil
shutil.make_archive("/content/beit_fruit_classifier", "zip", SAVE_DIR)

from google.colab import files
files.download("/content/beit_fruit_classifier.zip")