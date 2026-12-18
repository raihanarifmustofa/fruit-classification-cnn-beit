# Fruit Classification: Custom CNN vs BEiT

Proyek UAS Computer Vision (Kelompok 7) untuk klasifikasi citra buah dengan membandingkan dua arsitektur Deep Learning: **Custom CNN (TensorFlow/Keras)** dan **BEiT (`microsoft/beit-base-patch16-224`, PyTorch/HuggingFace)**.

## Struktur Repositori
- `src/01_preprocessing.py` — Ekstraksi dataset, segmentasi K-Means & Triangle Thresholding, resize `224x224`, dan pembuatan `manifest.csv`.
- `src/02_train_cnn.py` — Pelatihan, evaluasi, dan Confusion Matrix untuk model Custom CNN (TensorFlow).
- `src/03_train_beit.py` — Fine-tuning, evaluasi, dan Confusion Matrix untuk model BEiT (PyTorch).

## Cara Menjalankan
Kode ini dirancang untuk dijalankan di **Google Colab** (disarankan menggunakan GPU saat menjalankan training CNN & BEiT):
1. Install dependensi:
   ```bash
   pip install -r requirements.txt