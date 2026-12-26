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
# Train with EfficientNetB3 (recommended)
python src/train.py --model efficientnet --phase1_epochs 20 --phase2_epochs 15

# Or use ResNet50
python src/train.py --model resnet

# Or use VGG16
python src/train.py --model vgg16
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

## 📊 Expected Results

| Metric | Target |
|--------|--------|
| Test Accuracy | > 85% |
| Quadratic Weighted Kappa | > 0.85 |
| Macro AUC-ROC | > 0.92 |

---

## 🔬 Preprocessing: Ben Graham Method
Retinal images undergo:
1. **Circle crop** — remove black borders
2. **Ben Graham enhancement** — Gaussian blur subtraction for local contrast
3. **Resize** — 224×224 pixels
4. **Normalization** — [0.0, 1.0]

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
