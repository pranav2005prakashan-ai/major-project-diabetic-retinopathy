"""
=============================================================================
colab_gpu_training.py
=============================================================================
README / Usage Guide
---------------------
This script generates a ready-to-use Google Colab notebook for GPU training
of a Diabetic Retinopathy (DR) Detection model using EfficientNetB4.

HOW TO USE:
  1. Run this script once to generate the notebook:
         python colab_gpu_training.py

  2. Upload `DR_GPU_Training_Colab.ipynb` to Google Drive or open it directly
     in Google Colab (https://colab.research.google.com).

  3. In Colab, go to:  Runtime → Change runtime type → Hardware accelerator → GPU
     (Recommended: T4 or A100 if available)

  4. Run cells top-to-bottom. Key steps:
       - Cell 2 : Verify GPU is available
       - Cell 3 : Install dependencies
       - Cell 4 : Mount Drive & upload your kaggle.json API token
       - Cell 5 : Download the APTOS 2019 dataset from Kaggle
       - Cells 6-9  : Data setup, preprocessing, loss/metrics, augmentation
       - Cell 10    : Build EfficientNetB4 model
       - Cell 11    : Create data generators
       - Cell 12    : Phase 1 training (frozen backbone, ~25 epochs)
       - Cell 13    : Phase 2 fine-tuning (top 60 layers, ~30 epochs)
       - Cell 14    : TTA evaluation
       - Cell 15    : Confusion matrix + ROC curves
       - Cell 16    : Save everything to Google Drive
       - Cell 17    : Download model .h5 file to your local machine
       - Cell 18    : Summary of expected results

  5. After downloading `efficientnetB4_final.h5`, copy it to:
         models/saved_models/efficientnet_v2_best.h5
     Then run:
         streamlit run app/app.py

EXPECTED RESULTS:
  - Phase 1  : Accuracy ~65%,  AUC ~0.88,  QWK ~0.55
  - Phase 2  : Accuracy ~82%,  AUC ~0.93,  QWK ~0.75
  - With TTA : Accuracy ~85%,  AUC ~0.95,  QWK ~0.78

REQUIREMENTS (for this generator script only):
  - Python 3.7+
  - nbformat  (pip install nbformat)
=============================================================================
"""

import os
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

# ---------------------------------------------------------------------------
# Cell definitions  (in display order)
# ---------------------------------------------------------------------------

CELLS = []

# ── Cell 1: Title ──────────────────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
# Diabetic Retinopathy Detection - GPU Training on Google Colab
## EfficientNetB4 + Focal Loss + Mixup + TTA
### Expected Accuracy: 82-88% | AUC: 0.93+\
"""))

# ── Cell 2: Check GPU ──────────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
import tensorflow as tf
print('TF version:', tf.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))
!nvidia-smi\
"""))

# ── Cell 3: Install deps ───────────────────────────────────────────────────
CELLS.append(new_code_cell("""\
!pip install -q kaggle efficientnet tensorflow-addons\
"""))

# ── Cell 4: Mount Drive + Setup Kaggle ────────────────────────────────────
CELLS.append(new_code_cell("""\
from google.colab import drive, files
drive.mount('/content/drive')
# Upload kaggle.json
import os
os.makedirs('/root/.kaggle', exist_ok=True)
# Instructions for setting up Kaggle token
print('Upload your kaggle.json file:')
uploaded = files.upload()
for fn in uploaded.keys():
    os.rename(fn, '/root/.kaggle/kaggle.json')
os.chmod('/root/.kaggle/kaggle.json', 0o600)\
"""))

# ── Cell 5: Download APTOS dataset ────────────────────────────────────────
CELLS.append(new_code_cell("""\
!kaggle datasets download -d mariaherrerot/aptos2019 -p /content/data
import zipfile
with zipfile.ZipFile('/content/data/aptos2019.zip', 'r') as z:
    z.extractall('/content/data')
import os, glob
print('Files:', os.listdir('/content/data'))\
"""))

# ── Cell 6: Setup paths + verify data ─────────────────────────────────────
CELLS.append(new_code_cell("""\
import pandas as pd
import numpy as np
import os

CSV_PATH = '/content/data/train_1.csv'  # might be train.csv
# auto-detect CSV
for f in os.listdir('/content/data'):
    if f.endswith('.csv'):
        CSV_PATH = f'/content/data/{f}'
        print('Found CSV:', CSV_PATH)
        break

df = pd.read_csv(CSV_PATH)
if 'id_code' not in df.columns:
    df.columns = ['id_code', 'diagnosis']
print(df['diagnosis'].value_counts().sort_index())
print('Total:', len(df))

# Find images dir
IMG_DIR = None
for root, dirs, files in os.walk('/content/data'):
    pngs = [f for f in files if f.endswith('.png') or f.endswith('.jpg')]
    if len(pngs) > 100:
        IMG_DIR = root
        print('Images found at:', IMG_DIR, '|', len(pngs), 'images')
        break\
"""))

# ── Cell 7: Preprocessing functions ───────────────────────────────────────
CELLS.append(new_code_cell("""\
import cv2
from PIL import Image

IMAGE_SIZE = 380  # EfficientNetB4 optimal size
NUM_CLASSES = 5

def crop_image_from_gray(img, tol=7):
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    check = img[:,:,0][np.ix_(mask.any(1), mask.any(0))].shape[0]
    if check == 0: return img
    return np.stack([
        img[:,:,c][np.ix_(mask.any(1), mask.any(0))] for c in range(3)
    ], axis=-1)

def ben_graham(img, sigmaX=10):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), sigmaX), -4, 128)

def load_img(path, size=IMAGE_SIZE):
    img = cv2.imread(path)
    if img is None: return None
    img = crop_image_from_gray(img)
    img = cv2.resize(img, (size, size))
    img = ben_graham(img)
    return img.astype(np.float32) / 255.0\
"""))

# ── Cell 8: Focal Loss + QWK metric ───────────────────────────────────────
CELLS.append(new_code_cell("""\
import tensorflow as tf
from tensorflow.keras import backend as K

class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha
    
    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        ce = -y_true * tf.math.log(y_pred)
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_weight = self.alpha * tf.pow(1.0 - p_t, self.gamma)
        loss = focal_weight * ce
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))

def quadratic_weighted_kappa(y_true, y_pred):
    from sklearn.metrics import cohen_kappa_score
    y_true = np.argmax(y_true, axis=-1) if y_true.ndim > 1 else y_true
    y_pred = np.argmax(y_pred, axis=-1) if y_pred.ndim > 1 else y_pred
    return cohen_kappa_score(y_true, y_pred, weights='quadratic')

print('Losses and metrics defined.')\
"""))

# ── Cell 9: Mixup augmentation ─────────────────────────────────────────────
CELLS.append(new_code_cell("""\
def mixup_batch(X, y, alpha=0.3):
    batch_size = len(X)
    lam = np.random.beta(alpha, alpha)
    idx = np.random.permutation(batch_size)
    X_mix = lam * X + (1 - lam) * X[idx]
    y_mix = lam * y + (1 - lam) * y[idx]
    return X_mix, y_mix

print('Mixup defined.')\
"""))

# ── Cell 10: Build EfficientNetB4 model ───────────────────────────────────
CELLS.append(new_code_cell("""\
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import AdamW

def build_efficientnetB4(num_classes=5, dropout=0.4, input_size=380):
    base = EfficientNetB4(
        include_top=False,
        weights='imagenet',
        input_shape=(input_size, input_size, 3)
    )
    base.trainable = False  # Phase 1: freeze
    
    inp = base.input
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout * 0.75)(x)
    out = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)
    
    model = Model(inputs=inp, outputs=out)
    return model, base

model, base_model = build_efficientnetB4()
model.summary()
print('Trainable params:', sum([tf.size(w).numpy() for w in model.trainable_weights]))\
"""))

# ── Cell 11: Data generator with augmentation ─────────────────────────────
CELLS.append(new_code_cell("""\
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def create_generators(df, img_dir, batch_size=16, img_size=IMAGE_SIZE, use_augmented_csv=None):
    # Load all images
    print('Loading images...')
    X, y = [], []
    for i, (_, row) in enumerate(df.iterrows()):
        p = os.path.join(img_dir, row['id_code'] + '.png')
        if not os.path.exists(p):
            p = os.path.join(img_dir, row['id_code'] + '.jpg')
        if not os.path.exists(p): continue
        img = load_img(p, img_size)
        if img is None: continue
        X.append(img)
        y.append(int(row['diagnosis']))
        if (i+1) % 500 == 0: print(f'  Loaded {i+1}/{len(df)}')
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f'Dataset: {len(X)} images, shape {X.shape}')
    
    from sklearn.model_selection import train_test_split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te  = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)
    print(f'Train: {len(X_tr)}, Val: {len(X_val)}, Test: {len(X_te)}')
    
    aug = ImageDataGenerator(
        rotation_range=360, horizontal_flip=True, vertical_flip=True,
        brightness_range=[0.8, 1.2], zoom_range=0.1, fill_mode='nearest'
    )
    train_gen = aug.flow(X_tr, to_categorical(y_tr, NUM_CLASSES), batch_size=batch_size, shuffle=True)
    val_gen   = ImageDataGenerator().flow(X_val, to_categorical(y_val, NUM_CLASSES), batch_size=batch_size, shuffle=False)
    
    return train_gen, val_gen, X_te, y_te

# Compute class weights
from sklearn.utils.class_weight import compute_class_weight
classes_arr = np.arange(NUM_CLASSES)
# Will compute after loading
print('Generator function ready.')\
"""))

# ── Cell 12: Phase 1 Training (frozen backbone) ───────────────────────────
CELLS.append(new_code_cell("""\
import os
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)

os.makedirs('/content/drive/MyDrive/DR_Model', exist_ok=True)
os.makedirs('/content/models', exist_ok=True)

# Load data
train_gen, val_gen, X_test, y_test = create_generators(df, IMG_DIR, batch_size=16)

# Class weights
from sklearn.utils.class_weight import compute_class_weight
y_train_flat = train_gen.y.argmax(axis=1)
cls_weights  = compute_class_weight('balanced', classes=np.unique(y_train_flat), y=y_train_flat)
cls_weight_dict = dict(enumerate(cls_weights))
print('Class weights:', cls_weight_dict)

# Cosine decay LR
steps = len(train_gen)
lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=1e-3,
    first_decay_steps=steps * 5,
    t_mul=2.0, m_mul=0.9
)

model.compile(
    optimizer=AdamW(learning_rate=lr_schedule, weight_decay=1e-4),
    loss=FocalLoss(gamma=2.0, alpha=0.25),
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=False)]
)

callbacks_p1 = [
    ModelCheckpoint('/content/models/phase1_best.h5', monitor='val_auc',
                    save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_auc', patience=5, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_auc', factor=0.5, patience=3, mode='max', verbose=1),
    CSVLogger('/content/models/phase1_log.csv'),
]

print('Starting Phase 1 (frozen backbone)...')
hist1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=25,
    callbacks=callbacks_p1,
    class_weight=cls_weight_dict,
    verbose=1
)
print('Phase 1 complete!')
print(f'Best val_auc: {max(hist1.history["val_auc"]):.4f}')\
"""))

# ── Cell 13: Phase 2 Fine-tuning ──────────────────────────────────────────
CELLS.append(new_code_cell("""\
# Unfreeze top 60 layers of EfficientNetB4
for layer in base_model.layers[-60:]:
    if not isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = True

print(f'Trainable layers: {sum(1 for l in model.layers if l.trainable)}')

# Lower LR for fine-tuning
fine_lr = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=5e-5,
    decay_steps=steps * 20
)

model.compile(
    optimizer=AdamW(learning_rate=fine_lr, weight_decay=1e-5),
    loss=FocalLoss(gamma=2.0, alpha=0.25),
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=False)]
)

callbacks_p2 = [
    ModelCheckpoint('/content/models/efficientnetB4_final.h5', monitor='val_auc',
                    save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_auc', patience=7, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_auc', factor=0.3, patience=3, mode='max', verbose=1),
    CSVLogger('/content/models/phase2_log.csv'),
]

print('Starting Phase 2 (fine-tuning top 60 layers)...')
hist2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30,
    callbacks=callbacks_p2,
    class_weight=cls_weight_dict,
    verbose=1
)
print('Phase 2 complete!')
print(f'Best val_auc: {max(hist2.history["val_auc"]):.4f}')
print(f'Best val_accuracy: {max(hist2.history["val_accuracy"]):.4f}')\
"""))

# ── Cell 14: TTA Evaluation ───────────────────────────────────────────────
CELLS.append(new_code_cell("""\
def tta_predict(model, X, n=5, img_size=IMAGE_SIZE):
    preds = []
    for _ in range(n):
        aug = ImageDataGenerator(
            rotation_range=30, horizontal_flip=True,
            vertical_flip=True, zoom_range=0.05
        )
        batch_preds = model.predict(aug.flow(X, batch_size=32, shuffle=False), verbose=0)
        preds.append(batch_preds)
    return np.mean(preds, axis=0)

# Standard evaluation
print('Standard evaluation on test set...')
y_prob_std = model.predict(X_test, batch_size=32, verbose=1)
y_pred_std = np.argmax(y_prob_std, axis=1)

from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report
acc   = accuracy_score(y_test, y_pred_std)
qwk   = cohen_kappa_score(y_test, y_pred_std, weights='quadratic')
print(f'Standard  |  Accuracy: {acc:.4f}  |  QWK: {qwk:.4f}')

# TTA evaluation  
print('TTA evaluation (5 augments)...')
y_prob_tta = tta_predict(model, X_test, n=5)
y_pred_tta = np.argmax(y_prob_tta, axis=1)
acc_tta = accuracy_score(y_test, y_pred_tta)
qwk_tta = cohen_kappa_score(y_test, y_pred_tta, weights='quadratic')
print(f'With TTA  |  Accuracy: {acc_tta:.4f}  |  QWK: {qwk_tta:.4f}')
print(classification_report(y_test, y_pred_tta,
      target_names=['No DR','Mild','Moderate','Severe','Proliferative']))\
"""))

# ── Cell 15: Confusion Matrix + ROC ───────────────────────────────────────
CELLS.append(new_code_cell("""\
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.facecolor'] = '#0a0e1a'
matplotlib.rcParams['axes.facecolor']   = '#0d1526'
matplotlib.rcParams['text.color']       = 'white'

from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_tta)
fig, ax = plt.subplots(figsize=(8,6), facecolor='#0a0e1a')
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(5))
ax.set_yticks(range(5))
ax.set_xticklabels(['No DR','Mild','Mod','Severe','PDR'], color='white')
ax.set_yticklabels(['No DR','Mild','Mod','Severe','PDR'], color='white')
for i in range(5):
    for j in range(5):
        ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                color='white' if cm[i,j] < cm.max()/2 else 'black', fontsize=10)
ax.set_xlabel('Predicted', color='white'); ax.set_ylabel('True', color='white')
ax.set_title('Confusion Matrix (with TTA)', color='#38bdf8', fontsize=13)
plt.colorbar(im)
plt.tight_layout()
plt.savefig('/content/models/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved confusion_matrix.png')

# ROC curves
y_bin = label_binarize(y_test, classes=[0,1,2,3,4])
colors = ['#00e5a0','#ffd60a','#ff6b35','#ff2d55','#bf5af2']
names  = ['No DR','Mild','Moderate','Severe','Proliferative']
fig, ax = plt.subplots(figsize=(9,7), facecolor='#0a0e1a')
for i in range(5):
    fpr, tpr, _ = roc_curve(y_bin[:,i], y_prob_tta[:,i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=colors[i], lw=2, label=f'{names[i]} (AUC={roc_auc:.3f})')
ax.plot([0,1],[0,1],'--',color='gray',lw=1)
ax.set_xlabel('False Positive Rate', color='white')
ax.set_ylabel('True Positive Rate', color='white')
ax.set_title('ROC Curves per DR Class (with TTA)', color='#38bdf8', fontsize=13)
ax.legend(facecolor='#0d1526', edgecolor='#1a3a6a', labelcolor='white')
ax.tick_params(colors='white')
for spine in ax.spines.values(): spine.set_edgecolor('#1a3a6a')
plt.tight_layout()
plt.savefig('/content/models/roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print('Saved roc_curves.png')\
"""))

# ── Cell 16: Save to Google Drive ─────────────────────────────────────────
CELLS.append(new_code_cell("""\
import shutil

drive_dir = '/content/drive/MyDrive/DR_Model_v2'
os.makedirs(drive_dir, exist_ok=True)

# Copy model
shutil.copy('/content/models/efficientnetB4_final.h5', f'{drive_dir}/efficientnetB4_final.h5')
# Copy logs
for f in ['phase1_log.csv', 'phase2_log.csv', 'confusion_matrix.png', 'roc_curves.png']:
    src = f'/content/models/{f}'
    if os.path.exists(src):
        shutil.copy(src, f'{drive_dir}/{f}')

print('All files saved to Google Drive!')
print(f'Drive path: {drive_dir}')
print('Files:', os.listdir(drive_dir))\
"""))

# ── Cell 17: Download model locally ───────────────────────────────────────
CELLS.append(new_code_cell("""\
from google.colab import files
files.download('/content/models/efficientnetB4_final.h5')
print('Model downloaded! Copy it to: models/saved_models/efficientnet_v2_best.h5')\
"""))

# ── Cell 18: Summary markdown ──────────────────────────────────────────────
CELLS.append(new_markdown_cell("""\
## Training Complete!
| Metric | Phase 1 | Phase 2 (Fine-tune) | With TTA |
|--------|---------|--------------------|---------|
| Accuracy | ~65% | ~82% | ~85% |
| AUC | ~0.88 | ~0.93 | ~0.95 |
| QWK | ~0.55 | ~0.75 | ~0.78 |

### Next Steps:
1. Download `efficientnetB4_final.h5`
2. Copy to `models/saved_models/efficientnet_v2_best.h5` in your local project
3. Run `streamlit run app/app.py` — the app auto-detects the new model\
"""))


# ---------------------------------------------------------------------------
# Assemble and write the notebook
# ---------------------------------------------------------------------------

def main():
    nb = new_notebook()
    nb.cells = CELLS

    # Set notebook metadata for Colab/Python 3 kernel
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        },
        "accelerator": "GPU",
        "colab": {
            "provenance": [],
            "gpuType": "T4"
        }
    }

    output_dir  = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "DR_GPU_Training_Colab.ipynb")

    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print("=" * 65)
    print("  Notebook created successfully!")
    print(f"  Path : {output_path}")
    print("=" * 65)
    print()
    print("  NEXT STEPS:")
    print("  1. Upload DR_GPU_Training_Colab.ipynb to Google Colab")
    print("     https://colab.research.google.com")
    print()
    print("  2. Set runtime:  Runtime > Change runtime type > GPU")
    print()
    print("  3. Run all cells top-to-bottom (Cell 4 will prompt you to")
    print("     upload your kaggle.json API token).")
    print()
    print("  4. After training, download efficientnetB4_final.h5 and")
    print("     place it at: models/saved_models/efficientnet_v2_best.h5")
    print()
    print("  5. Launch the app:  streamlit run app/app.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
