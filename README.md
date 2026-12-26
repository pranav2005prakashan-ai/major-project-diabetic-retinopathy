# Transfer Learning-Based CNN for Diabetic Retinopathy Detection

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)](https://tensorflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)](https://streamlit.io)

## 📌 Problem Statement
Design and implement a **Transfer Learning-based CNN model** to automatically detect and classify the severity of **Diabetic Retinopathy** from retinal fundus images into 5 clinically relevant grades (0–4).

---

## 🏗️ Project Structure
```
Major project/
├── data/
│   ├── raw/
│   │   ├── train.csv                 ← APTOS labels
│   │   └── train_images/             ← Retinal PNG images
│   └── processed/
├── models/
│   └── saved_models/
│       ├── efficientnet_phase1_best.h5
│       ├── efficientnet_phase2_best.h5
│       └── efficientnet_final.h5
├── src/
│   ├── preprocess.py     ← Image preprocessing pipeline
│   ├── model.py          ← Transfer learning model definitions
│   ├── train.py          ← Two-phase training script
│   ├── evaluate.py       ← Metrics, plots, model comparison
│   └── gradcam.py        ← Grad-CAM explainability
├── app/
│   └── app.py            ← Streamlit web application
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Download the **APTOS 2019 Blindness Detection** dataset from Kaggle:
```bash
kaggle competitions download -c aptos2019-blindness-detection
```
Place `train.csv` in `data/raw/` and all `.png` images in `data/raw/train_images/`.

### 3. Train the Model
```bash
# Recommended v2 pipeline (bug-fixed [0,255] EfficientNetB3 + cosine decay + TTA)
python src/train_v2.py

# Legacy/generic multi-backbone script
python src/train.py --model efficientnet --phase1_epochs 20 --phase2_epochs 15
```

### 4. Evaluate
```python
from src.evaluate import evaluate_model
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("models/saved_models/efficientnet_final.h5")
results = evaluate_model(model, X_test, y_test, save_dir="models")
```

### 5. Run Web App
```bash
streamlit run app/app.py
```
Open your browser at `http://localhost:8501`

---

## 🧠 Model Architecture

```
Input (224×224×3 RGB)
        ↓
EfficientNetB3 Backbone (ImageNet pretrained)
        ↓
GlobalAveragePooling2D
        ↓
BatchNormalization
        ↓
Dense(512, ReLU) + Dropout(0.4)
        ↓
Dense(256, ReLU) + Dropout(0.3)
        ↓
Dense(5, Softmax)  ← No DR / Mild / Moderate / Severe / Proliferative
```

### Two-Phase Training Strategy
| Phase | Description | Epochs |
|-------|-------------|--------|
| Phase 1 | Freeze base, train head only | 20 |
| Phase 2 | Unfreeze top 30 layers, fine-tune | 15 |

---

## 📊 Actual Results (Held-Out APTOS 2019 Test Split, `n = 586`)

After fixing two critical bugs in the v1 pipeline — (1) passing `[0, 255]` `float32` inputs to match EfficientNetB3's built-in `Rescaling(1./255)` layer instead of double-scaling to `[0, 1]`, and (2) unfreezing top backbone layers directly on flat models during Phase 2 fine-tuning — test metrics improved dramatically:

| Metric | v1 Baseline (Bugged `[0,1]`) | v2 (Fixed `[0,255]`, Standard) | v2 (+ 5-View TTA) |
|--------|:----------------------------:|:------------------------------:|:-----------------:|
| **Test Accuracy** | 52.64% | 81.06% | **81.74%** |
| **Quadratic Weighted Kappa (QWK)** | 0.1403 | 0.8883 | **0.8974** |
| **Macro AUC-ROC (OvR)** | 0.7506 | 0.9369 | **0.9453** |

### Per-Class Performance (EfficientNetB3 v2 + 5-View TTA)

| Class | Precision | Recall | F1-Score | Support |
|-------|:---------:|:------:|:--------:|:-------:|
| **No DR (0)** | 0.9618 | 0.9685 | 0.9652 | 286 |
| **Mild (1)** | 0.5769 | 0.5000 | 0.5357 | 60 |
| **Moderate (2)** | 0.7500 | 0.8519 | 0.7977 | 162 |
| **Severe (3)** | 0.4333 | 0.4194 | 0.4262 | 31 |
| **Proliferative (4)** | 0.6562 | 0.4468 | 0.5316 | 47 |

Evaluation artifacts are saved in `models/evaluation/` (`confusion_matrix.png`, `roc_curves.png`, `per_class_metrics.png`, `training_history.png`, `gradcam_sample.png`, `metrics_v2.json`).

---

## 🔬 Preprocessing
- **Active v2 pipeline (`cropped_rgb`):** Circle border crop (`tol=7`) → resize to `224×224` → `[0, 255]` `float32` (matches EfficientNetB3's built-in `Rescaling(1./255)` layer; outperformed Ben Graham on the frozen-backbone probe: `81.23%` / `0.8936` QWK vs `79.18%` / `0.8441` QWK).
- **Ben Graham contrast preview / legacy v1:** Gaussian blur subtraction (`4·I − 4·GaussianBlur + 128`) with circular edge mask, shown in the app's Contrast Preview panel and available via `apply_ben_graham=True`.

---

## 🔥 Explainability: Grad-CAM
Gradient-weighted Class Activation Maps highlight retinal regions
(microaneurysms, hemorrhages, exudates) that influenced the classification.

---

## 📖 References
- [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
- [EfficientNet: Rethinking Model Scaling for CNNs](https://arxiv.org/abs/1905.11946)
- [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- [Diabetic Retinopathy — WHO Fact Sheet](https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment)
