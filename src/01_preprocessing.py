import os
import random
import shutil
import zipfile
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageFile
from sklearn.cluster import KMeans
from tqdm.auto import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

print("OpenCV:", cv2.__version__)

from google.colab import files
uploaded = files.upload()
zip_name = next(iter(uploaded))
extract_dir = Path('/content/fruit_dataset')
extract_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_name, 'r') as zf:
  zf.extractall(extract_dir)
DATASET_DIR = extract_dir

SPLIT_NAMES = ['train', 'valid', 'test']

def find_split_dirs(root: Path):
    root = Path(root)
    found = {}
    for split in SPLIT_NAMES:
        matches = [p for p in root.rglob(split) if p.is_dir()]
        if not matches:
            raise FileNotFoundError(f"Could not find '{split}' folder under {root}")
        # Prefer the shallowest matching path
        found[split] = sorted(matches, key=lambda p: len(p.parts))[0]
    return found

split_dirs = find_split_dirs(DATASET_DIR)
for split, path in split_dirs.items():
    print(f"{split:>5}: {path}")

from pathlib import Path
import pandas as pd

# Dataset root directory
DATASET_ROOT = Path(
    "/content/fruit_dataset/Fruits by YOLO/Fruits by YOLO"
)

# Define the three splits explicitly
split_dirs = {
    split: DATASET_ROOT / split
    for split in ["train", "valid", "test"]
}

# Check that the directories actually exist
for split, folder in split_dirs.items():
    print(f"{split}: {folder.exists()} | {folder}")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

records = []
missing_images = []

for split, folder in split_dirs.items():

    csv_path = folder / "_classes.csv"

    if not folder.exists():
        print(f"WARNING: {split} directory not found!")
        continue

    if not csv_path.exists():
        print(f"WARNING: _classes.csv not found in {split}!")
        continue

    # Read CSV and clean column names
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Identify class columns
    class_columns = [
        col for col in df.columns if col != "filename"
    ]

    for _, row in df.iterrows():

        filename = str(row["filename"]).strip()
        image_path = folder / filename

        # Skip missing files
        if not image_path.is_file():
            missing_images.append((split, filename))
            continue

        # Determine the class from one-hot labels
        labels = row[class_columns].astype(int)
        active_labels = labels[labels == 1].index.tolist()

        # Each image should have exactly one class
        if len(active_labels) != 1:
            print(
                f"WARNING: Invalid label for {filename}: "
                f"{active_labels}"
            )
            continue

        records.append({
            "split": split,
            "class_name": active_labels[0],
            "image_path": image_path
        })

# Display results
print("\n========== DATASET SUMMARY ==========")

print("Total valid images:", len(records))
print("Missing images:", len(missing_images))

class_names = sorted({
    record["class_name"] for record in records
})

print("\nClasses:", class_names)

summary = (
    pd.DataFrame(records)
    .groupby(["split", "class_name"])
    .size()
    .unstack(fill_value=0)
)

display(summary)

print("\nImages per split:")
print(pd.DataFrame(records)["split"].value_counts())

# Choose: 'kmeans', 'triangle', or 'combined'
SEGMENTATION_METHOD = 'kmeans'

# K-Means settings
KMEANS_K = 3
KMEANS_MAX_SAMPLES = 20000
KMEANS_N_INIT = 5

# Output/model settings
IMAGE_SIZE = (224, 224)  # width, height; common starting size for CNN and BEiT
OUTPUT_DIR = Path('/content/fruit_processed')
SAVE_MASKS = True

# Background colour for masked RGB images.
# White is often convenient for fruit classification; change to (0, 0, 0) for black.
BACKGROUND_RGB = (255, 255, 255)

print("Selected segmentation:", SEGMENTATION_METHOD)

def read_rgb(image_path):
    # Pillow handles common image formats; convert all images to RGB.
    with Image.open(image_path) as im:
        return np.array(im.convert('RGB'))

def border_pixels(arr):
    # arr is H x W x C
    h, w = arr.shape[:2]
    thickness = max(1, int(round(min(h, w) * 0.05)))
    top = arr[:thickness, :, :].reshape(-1, arr.shape[2])
    bottom = arr[-thickness:, :, :].reshape(-1, arr.shape[2])
    left = arr[:, :thickness, :].reshape(-1, arr.shape[2])
    right = arr[:, -thickness:, :].reshape(-1, arr.shape[2])
    return np.concatenate([top, bottom, left, right], axis=0)

def clean_mask(mask):
    mask = (mask > 0).astype(np.uint8) * 255
    h, w = mask.shape
    kernel_size = max(3, (min(h, w) // 100) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Keep the largest connected foreground component.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    return mask

def kmeans_foreground_mask(rgb, k=3, max_samples=20000):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3).astype(np.float32)

    rng = np.random.default_rng(SEED)
    n_samples = min(max_samples, len(pixels))
    sample_idx = rng.choice(len(pixels), size=n_samples, replace=False)
    sample = pixels[sample_idx]

    model = KMeans(
        n_clusters=k,
        random_state=SEED,
        n_init=KMEANS_N_INIT
    )
    model.fit(sample)

    labels = model.predict(pixels).reshape(h, w)

    # Determine which cluster is most represented along the image border.
    border_lab = border_pixels(lab).astype(np.float32)
    border_labels = model.predict(border_lab)
    background_cluster = Counter(border_labels).most_common(1)[0][0]

    mask = np.where(labels != background_cluster, 255, 0).astype(np.uint8)
    return clean_mask(mask)

def triangle_foreground_mask(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # Compare border intensity with inner-image intensity to infer polarity.
    border = border_pixels(gray[..., None]).ravel()
    inner = gray[h//4:3*h//4, w//4:3*w//4].ravel()

    # If the border/background is brighter, foreground is likely darker.
    invert = float(np.median(border)) > float(np.median(inner))
    threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    _, mask = cv2.threshold(
        gray, 0, 255,
        threshold_type + cv2.THRESH_TRIANGLE
    )
    return clean_mask(mask)

def make_segmentation_masks(rgb):
    kmeans_mask = kmeans_foreground_mask(rgb, k=KMEANS_K,
                                         max_samples=KMEANS_MAX_SAMPLES)
    triangle_mask = triangle_foreground_mask(rgb)

    if SEGMENTATION_METHOD == 'kmeans':
        selected = kmeans_mask
    elif SEGMENTATION_METHOD == 'triangle':
        selected = triangle_mask
    elif SEGMENTATION_METHOD == 'combined':
        selected = cv2.bitwise_and(kmeans_mask, triangle_mask)
        selected = clean_mask(selected)
    else:
        raise ValueError("SEGMENTATION_METHOD must be kmeans, triangle, or combined")

    return selected, kmeans_mask, triangle_mask

def apply_mask(rgb, mask, background_rgb=BACKGROUND_RGB):
    result = np.empty_like(rgb)
    result[:] = np.array(background_rgb, dtype=np.uint8)
    result[mask > 0] = rgb[mask > 0]
    return result

preview_records = records[:min(6, len(records))]
fig, axes = plt.subplots(len(preview_records), 4, figsize=(16, 4 * len(preview_records)))
if len(preview_records) == 1:
    axes = np.expand_dims(axes, axis=0)

for row, record in enumerate(preview_records):
    rgb = read_rgb(record['image_path'])
    selected, km_mask, tri_mask = make_segmentation_masks(rgb)
    segmented = apply_mask(rgb, selected)

    axes[row, 0].imshow(rgb)
    axes[row, 0].set_title(f"Original\n{record['class_name']}")
    axes[row, 1].imshow(km_mask, cmap='gray')
    axes[row, 1].set_title("K-Means mask")
    axes[row, 2].imshow(tri_mask, cmap='gray')
    axes[row, 2].set_title("Triangle mask")
    axes[row, 3].imshow(segmented)
    axes[row, 3].set_title(f"Selected: {SEGMENTATION_METHOD}")

    for ax in axes[row]:
        ax.axis('off')

plt.tight_layout()
plt.show()

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

segmented_root = OUTPUT_DIR / 'segmented'
mask_root = OUTPUT_DIR / 'masks'
segmented_root.mkdir(parents=True, exist_ok=True)
if SAVE_MASKS:
    mask_root.mkdir(parents=True, exist_ok=True)

manifest_rows = []
failed_rows = []

for record in tqdm(records, desc="Segmenting images"):
    source_path = record['image_path']
    split = record['split']
    class_name = record['class_name']

    try:
        rgb = read_rgb(source_path)
        selected_mask, km_mask, tri_mask = make_segmentation_masks(rgb)
        segmented_rgb = apply_mask(rgb, selected_mask)

        # Resize after segmentation. Use area interpolation for downscaling.
        resized = cv2.resize(segmented_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(selected_mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)

        output_class_dir = segmented_root / split / class_name
        output_class_dir.mkdir(parents=True, exist_ok=True)

        # Preserve a readable filename; add a stable index to avoid collisions.
        output_name = f"{len(manifest_rows):06d}_{source_path.stem}.jpg"
        output_image_path = output_class_dir / output_name
        Image.fromarray(resized).save(output_image_path, quality=95)

        output_mask_path = ''
        if SAVE_MASKS:
            output_mask_dir = mask_root / split / class_name
            output_mask_dir.mkdir(parents=True, exist_ok=True)
            output_mask = output_mask_dir / f"{Path(output_name).stem}_mask.png"
            Image.fromarray(resized_mask).save(output_mask)
            output_mask_path = str(output_mask)

        manifest_rows.append({
            'split': split,
            'class_name': class_name,
            'label_id': class_names.index(class_name),
            'source_path': str(source_path),
            'segmented_image_path': str(output_image_path),
            'mask_path': output_mask_path,
            'original_height': rgb.shape[0],
            'original_width': rgb.shape[1],
            'model_height': IMAGE_SIZE[1],
            'model_width': IMAGE_SIZE[0],
            'segmentation_method': SEGMENTATION_METHOD
        })

    except Exception as e:
        failed_rows.append({
            'source_path': str(source_path),
            'error': repr(e)
        })

manifest = pd.DataFrame(manifest_rows)
manifest.to_csv(OUTPUT_DIR / 'manifest.csv', index=False)

if failed_rows:
    pd.DataFrame(failed_rows).to_csv(OUTPUT_DIR / 'failed_images.csv', index=False)

print(f"Successfully processed: {len(manifest)}")
print(f"Failed: {len(failed_rows)}")
display(manifest.head())

if len(manifest):
    display(manifest.groupby(['split', 'class_name']).size().unstack(fill_value=0))

    sample_rows = manifest.sample(min(8, len(manifest)), random_state=SEED)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, (_, row) in zip(axes.ravel(), sample_rows.iterrows()):
        image = np.array(Image.open(row['segmented_image_path']).convert('RGB'))
        ax.imshow(image)
        ax.set_title(f"{row['split']} | {row['class_name']}")
        ax.axis('off')
    for ax in axes.ravel()[len(sample_rows):]:
        ax.axis('off')
    plt.tight_layout()
    plt.show()

zip_path = Path('/content/fruit_processed.zip')
if zip_path.exists():
    zip_path.unlink()

shutil.make_archive('/content/fruit_processed', 'zip', OUTPUT_DIR)
print("Created:", zip_path)
print(f"ZIP size: {zip_path.stat().st_size / (1024**2):.2f} MB")

from google.colab import files
files.download(str(zip_path))