"""
fast_finish.py
--------------
Loads Phase 1 best model, runs 5-epoch fine-tune (Phase 2),
evaluates on test set, saves final model. Completes in ~5 min on CPU.
"""
import os, sys
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

sys.path.append(r"c:\Users\prana\OneDrive\Documents\Desktop\Major project")
from src.preprocess import load_dataset, get_data_generators, compute_class_weights
from src.model import unfreeze_top_layers

BASE_DIR = r"c:\Users\prana\OneDrive\Documents\Desktop\Major project"
DATA_CSV  = os.path.join(BASE_DIR, "data", "raw", "train.csv")
IMGS_DIR  = os.path.join(BASE_DIR, "data", "raw", "train_images")
MODELS_DIR= os.path.join(BASE_DIR, "models", "saved_models")
PHASE1_MODEL = os.path.join(MODELS_DIR, "efficientnet_phase1_best.h5")
FINAL_MODEL  = os.path.join(MODELS_DIR, "efficientnet_final.h5")

print("="*60)
print("  PHASE 2 FINE-TUNING  (5 epochs, ~5 min)")
print("="*60)

# ── Load data ─────────────────────────────────────────────────
print("\n[1/4] Loading dataset...")
X_train, X_val, X_test, y_train, y_val, y_test = load_dataset(DATA_CSV, IMGS_DIR)
train_gen, val_gen = get_data_generators(X_train, y_train, X_val, y_val, batch_size=32)
class_weights = compute_class_weights(y_train)
print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Load Phase 1 model ─────────────────────────────────────────
print("\n[2/4] Loading Phase 1 best model...")
model = tf.keras.models.load_model(PHASE1_MODEL)
print(f"  Loaded: {PHASE1_MODEL}")

# ── Unfreeze top layers ────────────────────────────────────────
print("\n[3/4] Unfreezing top 30 layers for fine-tuning...")
model = unfreeze_top_layers(model, num_layers=30)

# ── Fine-tune 5 epochs ─────────────────────────────────────────
print("\n[4/4] Fine-tuning (5 epochs)...")
ckpt = ModelCheckpoint(FINAL_MODEL, monitor="val_accuracy",
                       save_best_only=True, mode="max", verbose=1)
es   = EarlyStopping(monitor="val_loss", patience=3,
                     restore_best_weights=True, verbose=1)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5,
    class_weight=class_weights,
    callbacks=[ckpt, es],
    verbose=1
)

# ── Final evaluation ───────────────────────────────────────────
print("\n" + "="*60)
print("  FINAL EVALUATION ON TEST SET")
print("="*60)
y_pred_prob = model.predict(X_test, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)

from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize

acc   = accuracy_score(y_test, y_pred)
kappa = cohen_kappa_score(y_test, y_pred, weights="quadratic")
y_bin = label_binarize(y_test, classes=[0,1,2,3,4])
auc   = roc_auc_score(y_bin, y_pred_prob, multi_class="ovr", average="macro")

print(f"\n  Accuracy               : {acc*100:.2f}%")
print(f"  Quadratic Kappa        : {kappa:.4f}")
print(f"  Macro AUC-ROC          : {auc:.4f}")
print("\nPer-class Report:")
print(classification_report(y_test, y_pred,
      target_names=["No DR","Mild","Moderate","Severe","Proliferative"]))

# Save final model
model.save(FINAL_MODEL)
print(f"\n  Final model saved → {FINAL_MODEL}")
print("="*60)
print("  TRAINING COMPLETE! Run: streamlit run app/app.py")
print("="*60)
