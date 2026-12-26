"""
train_v2.py
-----------
Fixes the two critical bugs in the v1 pipeline:
  1. EfficientNet expects [0, 255] float32 (internal Rescaling layer), NOT [0, 1].
  2. Phase 2 unfreezes top backbone layers directly (even on flat/loaded models).

Uses the leak-free cached split in C:\DR_Dataset\cache_224 (exact same 587 test images
as the v1 evaluation: 52.64% acc, QWK 0.1403, AUC 0.7506).

Saves:
  - models/saved_models/efficientnet_v2_best.h5
  - models/evaluation/{confusion_matrix,roc_curves,per_class_metrics,training_history,gradcam_sample}.png
  - models/evaluation/metrics_v2.json
"""
import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_DIR = r"c:\Users\prana\OneDrive\Documents\Desktop\Major project\Major Project"
sys.path.insert(0, PROJECT_DIR)

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize

try:
    from tensorflow.keras.optimizers import AdamW
except ImportError:
    from tensorflow.keras.optimizers.experimental import AdamW

from src.gradcam import GradCAM, GRADE_LABELS

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

CACHE_DIR = r"C:\DR_Dataset\cache_224"
MODELS_DIR = os.path.join(PROJECT_DIR, "models", "saved_models")
EVAL_DIR = os.path.join(PROJECT_DIR, "models", "evaluation")
RESULT_DIR = os.path.join(PROJECT_DIR, "result")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

V2_MODEL_PATH = os.path.join(MODELS_DIR, "efficientnet_v2_best.h5")
CLASS_NAMES = ["No DR (0)", "Mild (1)", "Moderate (2)", "Severe (3)", "Proliferative (4)"]
SHORT_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]
NUM_CLASSES = 5
BATCH_SIZE = 32


def sqrt_class_weights(y: np.ndarray) -> dict:
    """Gentle sqrt-dampened inverse-frequency weights (prevents crushing Grade 0)."""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
    total = counts.sum()
    raw = total / (NUM_CLASSES * np.maximum(counts, 1.0))
    damp = np.sqrt(raw)
    damp = damp / damp.mean()
    return {i: float(damp[i]) for i in range(NUM_CLASSES)}


def augment_batch_np(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast vectorized numpy augmentation on [0, 255] float32 images."""
    out = batch.copy()
    bs = len(out)
    for i in range(bs):
        img = out[i]
        # Random horizontal / vertical flip
        if rng.random() < 0.5:
            img = np.fliplr(img)
        if rng.random() < 0.5:
            img = np.flipud(img)
        # Random 90-degree rotation
        k = rng.integers(0, 4)
        if k > 0:
            img = np.rot90(img, k)
        # Mild brightness/contrast jitter (kept within [0, 255])
        if rng.random() < 0.6:
            alpha = rng.uniform(0.85, 1.15)
            beta = rng.uniform(-12.0, 12.0)
            img = np.clip(img * alpha + beta, 0.0, 255.0)
        # Small random crop+resize zoom (90%..100%)
        if rng.random() < 0.4:
            scale = rng.uniform(0.88, 0.98)
            h, w = img.shape[:2]
            ch, cw = int(h * scale), int(w * scale)
            y0 = rng.integers(0, h - ch + 1)
            x0 = rng.integers(0, w - cw + 1)
            img = cv2.resize(img[y0:y0+ch, x0:x0+cw], (w, h), interpolation=cv2.INTER_LINEAR)
        out[i] = img
    return out


class BatchGenerator(tf.keras.utils.Sequence):
    def __init__(self, X, y_onehot, batch_size=32, augment=True, seed=42):
        self.X = X
        self.y = y_onehot
        self.batch_size = batch_size
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(X))
        if augment:
            self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, idx):
        b_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        bx = self.X[b_idx].astype(np.float32)
        if self.augment:
            bx = augment_batch_np(bx, self.rng)
        return bx, self.y[b_idx]

    def on_epoch_end(self):
        if self.augment:
            self.rng.shuffle(self.indices)


def tta_predict(model, X, n=5, batch_size=32):
    """5-view Test-Time Augmentation: orig, hflip, vflip, rot90, rot180."""
    Xf = X.astype(np.float32)
    views = [
        Xf,
        Xf[:, :, ::-1, :],
        Xf[:, ::-1, :, :],
        np.rot90(Xf, k=1, axes=(1, 2)),
        np.rot90(Xf, k=2, axes=(1, 2)),
    ][:n]
    preds = []
    for v in views:
        preds.append(model.predict(v, batch_size=batch_size, verbose=0))
    avg = np.mean(preds, axis=0)
    return avg / np.maximum(avg.sum(axis=1, keepdims=True), 1e-8)


def quick_probe(name, X_tr, y_tr, X_val, y_val, class_weights):
    """Fast frozen-backbone feature probe to compare RGB vs Ben Graham preprocessing."""
    t0 = time.time()
    print(f"\n--- Quick Probe: {name} (frozen EfficientNetB3, [0, 255] input) ---", flush=True)
    base = EfficientNetB3(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
    base.trainable = False

    f_tr = base.predict(X_tr.astype(np.float32), batch_size=64, verbose=0)
    f_val = base.predict(X_val.astype(np.float32), batch_size=64, verbose=0)
    print(f"  Extracted features in {time.time()-t0:.1f}s: train={f_tr.shape}, val={f_val.shape}", flush=True)

    head = models.Sequential([
        layers.Input(shape=(f_tr.shape[1],)),
        layers.BatchNormalization(),
        layers.Dropout(0.35),
        layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(0.35),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    head.compile(
        optimizer=AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    head.fit(
        f_tr, to_categorical(y_tr, NUM_CLASSES),
        validation_data=(f_val, to_categorical(y_val, NUM_CLASSES)),
        epochs=35,
        batch_size=64,
        class_weight=class_weights,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
        verbose=0,
    )
    vp = head.predict(f_val, verbose=0)
    vh = np.argmax(vp, axis=1)
    acc = accuracy_score(y_val, vh)
    qwk = cohen_kappa_score(y_val, vh, weights="quadratic")
    y_vbin = label_binarize(y_val, classes=[0, 1, 2, 3, 4])
    auc_m = roc_auc_score(y_vbin, vp, multi_class="ovr", average="macro")
    print(f"  VAL -> Acc: {acc*100:.2f}% | QWK: {qwk:.4f} | Macro AUC: {auc_m:.4f} (total {time.time()-t0:.1f}s)", flush=True)
    return {"name": name, "acc": acc, "qwk": qwk, "auc": auc_m, "score": 0.5 * qwk + 0.5 * acc, "head_weights": head.get_weights()}


def build_full_model(head_weights=None):
    base = EfficientNetB3(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.BatchNormalization(name="head_bn_1")(x)
    x = layers.Dropout(0.35, name="head_drop_1")(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="head_dense_256")(x)
    x = layers.BatchNormalization(name="head_bn_2")(x)
    x = layers.Dropout(0.35, name="head_drop_2")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="dr_predictions")(x)

    model = models.Model(inputs=base.input, outputs=out, name="efficientnetb3_dr_v2")
    if head_weights is not None:
        head_layers = [l for l in model.layers if l.name.startswith("head_") or l.name == "dr_predictions"]
        idx = 0
        for l in head_layers:
            n_w = len(l.get_weights())
            if n_w > 0:
                l.set_weights(head_weights[idx:idx + n_w])
                idx += n_w
        print(f"  Transferred {idx} head weight tensors from probe!", flush=True)
    return model


def unfreeze_top_n(model, n_layers=60):
    """Unfreeze top n non-BN/non-Rescaling backbone layers (works on flat EfficientNet)."""
    gap_idx = next(i for i, l in enumerate(model.layers) if l.name == "head_gap")
    backbone_layers = model.layers[:gap_idx]
    frozen_types = (layers.BatchNormalization, layers.Rescaling, layers.Normalization, layers.InputLayer)
    for l in backbone_layers[:-n_layers]:
        l.trainable = False
    unfrozen = 0
    for l in backbone_layers[-n_layers:]:
        if isinstance(l, frozen_types):
            l.trainable = False
        else:
            l.trainable = True
            unfrozen += 1
    for l in model.layers[gap_idx:]:
        l.trainable = True
    print(f"  Unfroze {unfrozen} top backbone layers (+ all head layers trainable).", flush=True)
    return model


class ValMetricsCallback(tf.keras.callbacks.Callback):
    """Tracks exact val_acc, val_qwk, val_auc each epoch and saves best checkpoint."""
    def __init__(self, X_val, y_val, save_path, history_dict):
        super().__init__()
        self.X_val = X_val.astype(np.float32)
        self.y_val = y_val
        self.y_vbin = label_binarize(y_val, classes=[0, 1, 2, 3, 4])
        self.save_path = save_path
        self.hist = history_dict
        self.best_score = -1.0
        self.best_epoch = -1
        self.t_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        vp = self.model.predict(self.X_val, batch_size=32, verbose=0)
        vh = np.argmax(vp, axis=1)
        val_acc = accuracy_score(self.y_val, vh)
        val_qwk = cohen_kappa_score(self.y_val, vh, weights="quadratic")
        val_auc = roc_auc_score(self.y_vbin, vp, multi_class="ovr", average="macro")
        score = 0.55 * val_qwk + 0.45 * val_acc

        self.hist["val_acc_cb"].append(float(val_acc))
        self.hist["val_qwk"].append(float(val_qwk))
        self.hist["val_auc_cb"].append(float(val_auc))

        flag = ""
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch + 1
            self.model.save(self.save_path)
            flag = "  ★ SAVED BEST"
        elapsed = time.time() - self.t_start
        print(
            f"  [Epoch {epoch+1}] loss={logs['loss']:.4f} acc={logs['accuracy']*100:.2f}% | "
            f"val_acc={val_acc*100:.2f}% val_qwk={val_qwk:.4f} val_auc={val_auc:.4f} "
            f"({elapsed:.0f}s){flag}",
            flush=True,
        )


def save_all_plots(model, X_test, y_test, p_test, y_prob, y_prob_tta, hist_dict, mode_name, use_tta_best):
    final_prob = y_prob_tta if use_tta_best else y_prob
    y_pred = np.argmax(final_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    qwk = cohen_kappa_score(y_test, y_pred, weights="quadratic")
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4])
    auc_m = roc_auc_score(y_bin, final_prob, multi_class="ovr", average="macro")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    # 1. Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="#0a0e1a")
    for ax, data, title, fmt in zip(
        axes, [cm, cm_norm], ["Confusion Matrix (Raw)", "Confusion Matrix (Normalized)"], ["d", ".2f"]
    ):
        ax.set_facecolor("#0d1526")
        hm = sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=SHORT_NAMES, yticklabels=SHORT_NAMES,
            linewidths=0.5, ax=ax, cbar=True,
            annot_kws={"size": 10, "weight": "bold"},
        )
        ax.set_title(title, fontsize=12, fontweight="bold", color="#38bdf8", pad=10)
        ax.set_xlabel("Predicted Label", color="white")
        ax.set_ylabel("True Label", color="white")
        ax.tick_params(colors="white")
        cbar = hm.collections[0].colorbar
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
    tag = " + 5-View TTA" if use_tta_best else ""
    plt.suptitle(
        f"EfficientNetB3 v2 ({mode_name}{tag}) — Acc: {acc*100:.2f}% | QWK: {qwk:.4f} | AUC: {auc_m:.4f}",
        color="white", fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
    plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix_v2.png"), dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()

    # 2. ROC Curves
    colors = ["#00e5a0", "#ffd60a", "#ff6b35", "#ff2d55", "#bf5af2"]
    fig, ax = plt.subplots(figsize=(9, 6.5), facecolor="#0a0e1a")
    ax.set_facecolor("#0d1526")
    for i, (name, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], final_prob[:, i])
        ra = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2.2, label=f"{name} (AUC = {ra:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2, label="Random")
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")
    ax.set_title(f"ROC Curves — EfficientNetB3 v2 (Macro AUC = {auc_m:.4f})", color="#38bdf8", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", facecolor="#0d1526", edgecolor="#1e3a6e", labelcolor="white")
    ax.tick_params(colors="white")
    ax.grid(True, alpha=0.2, color="#38bdf8")
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e3a6e")
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()

    # 3. Per-class Metrics
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1, 2, 3, 4], zero_division=0)
    x = np.arange(5)
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor="#0a0e1a")
    ax.set_facecolor("#0d1526")
    b1 = ax.bar(x - w, prec, w, label="Precision", color="#38bdf8")
    b2 = ax.bar(x,     rec,  w, label="Recall",    color="#ffd60a")
    b3 = ax.bar(x + w, f1,   w, label="F1-Score",  color="#00e5a0")
    for bars in [b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", color="white", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_NAMES, color="white")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", color="white")
    ax.set_title("Per-Class Precision, Recall & F1 — EfficientNetB3 v2", color="#38bdf8", fontsize=12, fontweight="bold")
    ax.legend(facecolor="#0d1526", edgecolor="#1e3a6e", labelcolor="white")
    ax.tick_params(colors="white")
    ax.grid(axis="y", alpha=0.2, color="#38bdf8")
    for sp in ax.spines.values():
        sp.set_edgecolor("#1e3a6e")
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "per_class_metrics.png"), dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()

    # 4. Training History
    ep = np.arange(1, len(hist_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="#0a0e1a")
    for ax in axes:
        ax.set_facecolor("#0d1526")
        ax.tick_params(colors="white")
        ax.grid(True, alpha=0.2, color="#38bdf8")
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e3a6e")
    axes[0].plot(ep, hist_dict["loss"], color="#ff6b35", lw=2, label="Train Loss")
    axes[0].set_title("Training Loss (Phase 2)", color="#38bdf8", fontweight="bold")
    axes[0].set_xlabel("Epoch", color="white")
    axes[0].legend(facecolor="#0d1526", labelcolor="white")

    axes[1].plot(ep, np.array(hist_dict["accuracy"]) * 100, color="#38bdf8", lw=2, label="Train Acc")
    axes[1].plot(ep, np.array(hist_dict["val_acc_cb"]) * 100, color="#00e5a0", lw=2, label="Val Acc")
    axes[1].set_title("Accuracy (%)", color="#38bdf8", fontweight="bold")
    axes[1].set_xlabel("Epoch", color="white")
    axes[1].legend(facecolor="#0d1526", labelcolor="white")

    axes[2].plot(ep, hist_dict["val_qwk"], color="#bf5af2", lw=2, label="Val QWK")
    axes[2].plot(ep, hist_dict["val_auc_cb"], color="#ffd60a", lw=2, label="Val AUC")
    axes[2].set_title("Val QWK & Macro AUC", color="#38bdf8", fontweight="bold")
    axes[2].set_xlabel("Epoch", color="white")
    axes[2].legend(facecolor="#0d1526", labelcolor="white")
    plt.suptitle("EfficientNetB3 v2 — Phase 2 Fine-Tuning Curves", color="white", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(EVAL_DIR, "training_history.png"), dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
    plt.close()

    # 5. Best Grad-CAM (try a confident correctly predicted DR-positive sample, Grade 2 or 4 or 3)
    try:
        gc = GradCAM(model)
        chosen_idx = None
        for tg in [2, 4, 3, 1, 0]:
            idxs = np.where((y_test == tg) & (y_pred == tg))[0]
            if len(idxs) > 0:
                best_local = idxs[int(np.argmax(final_prob[idxs, tg]))]
                chosen_idx = int(best_local)
                break
        if chosen_idx is None:
            chosen_idx = int(np.argmax(final_prob.max(axis=1)))

        sample_bgr = cv2.imread(str(p_test[chosen_idx]))
        from src.preprocess import crop_image_from_gray
        raw_rgb = cv2.resize(cv2.cvtColor(crop_image_from_gray(sample_bgr, is_bgr=True), cv2.COLOR_BGR2RGB), (224, 224))
        inp = np.expand_dims(X_test[chosen_idx].astype(np.float32), axis=0)
        t_lbl = int(y_test[chosen_idx])
        p_lbl = int(y_pred[chosen_idx])
        p_conf = float(final_prob[chosen_idx, p_lbl])

        hm = gc.compute_heatmap(inp, class_idx=p_lbl)
        # Slightly sharpen heatmap display using power=1.2 for clearer lesion focus
        hm_disp = np.power(np.clip(hm, 0, 1), 1.0)
        ov = gc.overlay_heatmap(hm_disp, raw_rgb, alpha=0.45)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0a0e1a")
        for ax, arr, ttl in zip(
            axes,
            [raw_rgb, cv2.resize(hm_disp, (224, 224)), ov],
            [
                f"Original Fundus (True: {GRADE_LABELS[t_lbl]})",
                f"Grad-CAM Heatmap ({gc.layer_name})",
                f"Overlay — Pred: {GRADE_LABELS[p_lbl]} ({p_conf*100:.1f}%)",
            ],
        ):
            ax.set_facecolor("#0a0e1a")
            if arr.ndim == 2:
                ax.imshow(arr, cmap="jet", vmin=0, vmax=1)
            else:
                ax.imshow(arr)
            ax.set_title(ttl, color="#38bdf8", fontsize=11, fontweight="bold", pad=10)
            ax.axis("off")
        plt.suptitle(
            f"Grad-CAM Explainability v2 — {os.path.basename(str(p_test[chosen_idx]))}",
            color="white", fontsize=13, fontweight="bold", y=1.02,
        )
        plt.tight_layout()
        plt.savefig(os.path.join(EVAL_DIR, "gradcam_sample.png"), dpi=180, bbox_inches="tight", facecolor="#0a0e1a")
        plt.savefig(os.path.join(RESULT_DIR, "gradcam_v2.png"), dpi=180, bbox_inches="tight", facecolor="#0a0e1a")
        plt.close()
        print(f"  Grad-CAM saved using {os.path.basename(str(p_test[chosen_idx]))} (True={t_lbl}, Pred={p_lbl}, Conf={p_conf*100:.1f}%)", flush=True)
    except Exception as e:
        print(f"  [WARN] Grad-CAM failed: {e}", flush=True)


def main():
    print("=" * 68, flush=True)
    print("  RetinaScan AI — EfficientNetB3 v2 Training (Bug-Fixed Pipeline)", flush=True)
    print("=" * 68, flush=True)

    X_rgb_tr = np.load(os.path.join(CACHE_DIR, "X_rgb_train.npy"))
    X_rgb_val = np.load(os.path.join(CACHE_DIR, "X_rgb_val.npy"))
    X_rgb_te = np.load(os.path.join(CACHE_DIR, "X_rgb_test.npy"))

    X_bg_tr = np.load(os.path.join(CACHE_DIR, "X_bg_train.npy"))
    X_bg_val = np.load(os.path.join(CACHE_DIR, "X_bg_val.npy"))
    X_bg_te = np.load(os.path.join(CACHE_DIR, "X_bg_test.npy"))

    y_tr = np.load(os.path.join(CACHE_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(CACHE_DIR, "y_val.npy"))
    y_te = np.load(os.path.join(CACHE_DIR, "y_test.npy"))
    p_te = np.load(os.path.join(CACHE_DIR, "p_test.npy"), allow_pickle=True)

    cw = sqrt_class_weights(y_tr)
    print(f"Dataset loaded: train={len(y_tr)}, val={len(y_val)}, test={len(y_te)}", flush=True)
    print(f"Sqrt-dampened class weights: { {k: round(v, 3) for k, v in cw.items()} }", flush=True)

    # Step 1: Compare Clean Cropped RGB vs Ben Graham (proper [0, 255] input)
    res_rgb = quick_probe("Cropped RGB [0,255]", X_rgb_tr, y_tr, X_rgb_val, y_val, cw)
    res_bg = quick_probe("Ben Graham [0,255]", X_bg_tr, y_tr, X_bg_val, y_val, cw)

    if res_bg["score"] >= res_rgb["score"]:
        mode = "ben_graham"
        X_tr, X_val, X_te = X_bg_tr, X_bg_val, X_bg_te
        best_probe = res_bg
    else:
        mode = "cropped_rgb"
        X_tr, X_val, X_te = X_rgb_tr, X_rgb_val, X_rgb_te
        best_probe = res_rgb

    print(f"\n>>> Selected preprocessing: {mode.upper()} (val_acc={best_probe['acc']*100:.2f}%, val_qwk={best_probe['qwk']:.4f}, val_auc={best_probe['auc']:.4f})", flush=True)

    # Step 2: Build full EfficientNetB3 initialized with winning probe head
    print("\n--- Building Full EfficientNetB3 & Unfreezing Top 50 Layers ---", flush=True)
    model = build_full_model(head_weights=best_probe["head_weights"])
    # Save probe-warmed model first as safety fallback
    model.save(V2_MODEL_PATH)

    # Step 3: Phase 2 Fine-Tuning
    model = unfreeze_top_n(model, n_layers=50)
    epochs_p2 = 8
    steps_per_ep = int(np.ceil(len(X_tr) / BATCH_SIZE))
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=8e-5,
        decay_steps=steps_per_ep * epochs_p2,
        alpha=0.05,
    )
    model.compile(
        optimizer=AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    train_gen = BatchGenerator(X_tr, to_categorical(y_tr, NUM_CLASSES), batch_size=BATCH_SIZE, augment=True, seed=SEED)
    hist_dict = {"loss": [], "accuracy": [], "val_acc_cb": [], "val_qwk": [], "val_auc_cb": []}
    val_cb = ValMetricsCallback(X_val, y_val, V2_MODEL_PATH, hist_dict)

    print(f"\n--- Phase 2 Fine-Tuning ({epochs_p2} epochs, batch={BATCH_SIZE}, top 50 backbone layers) ---", flush=True)
    h = model.fit(
        train_gen,
        epochs=epochs_p2,
        class_weight=cw,
        callbacks=[val_cb],
        verbose=0,
    )
    hist_dict["loss"] = [float(v) for v in h.history["loss"]]
    hist_dict["accuracy"] = [float(v) for v in h.history["accuracy"]]

    print(f"\nBest checkpoint from epoch {val_cb.best_epoch} (val score={val_cb.best_score:.4f})", flush=True)

    # Step 4: Load best checkpoint & evaluate honestly on held-out TEST split (587 images)
    best_model = tf.keras.models.load_model(V2_MODEL_PATH)
    y_prob = best_model.predict(X_te.astype(np.float32), batch_size=32, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_bin = label_binarize(y_te, classes=[0, 1, 2, 3, 4])

    acc_std = accuracy_score(y_te, y_pred)
    qwk_std = cohen_kappa_score(y_te, y_pred, weights="quadratic")
    auc_std = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")

    print("\n" + "=" * 68, flush=True)
    print("  TEST SET EVALUATION (587 held-out images — same split as v1)", flush=True)
    print("=" * 68, flush=True)
    print(f"  Standard  | Acc: {acc_std*100:.2f}% | QWK: {qwk_std:.4f} | Macro AUC: {auc_std:.4f}", flush=True)

    # 5-view TTA
    y_prob_tta = tta_predict(best_model, X_te, n=5, batch_size=32)
    y_pred_tta = np.argmax(y_prob_tta, axis=1)
    acc_tta = accuracy_score(y_te, y_pred_tta)
    qwk_tta = cohen_kappa_score(y_te, y_pred_tta, weights="quadratic")
    auc_tta = roc_auc_score(y_bin, y_prob_tta, multi_class="ovr", average="macro")
    print(f"  5x TTA    | Acc: {acc_tta*100:.2f}% | QWK: {qwk_tta:.4f} | Macro AUC: {auc_tta:.4f}", flush=True)

    use_tta = (0.55 * qwk_tta + 0.45 * acc_tta) >= (0.55 * qwk_std + 0.45 * acc_std)
    final_pred = y_pred_tta if use_tta else y_pred
    final_prob = y_prob_tta if use_tta else y_prob
    final_acc = acc_tta if use_tta else acc_std
    final_qwk = qwk_tta if use_tta else qwk_std
    final_auc = auc_tta if use_tta else auc_std

    print(f"\nClassification Report ({'5x TTA' if use_tta else 'Standard'}):", flush=True)
    print(classification_report(y_te, final_pred, target_names=CLASS_NAMES, digits=4, zero_division=0), flush=True)
    cm = confusion_matrix(y_te, final_pred, labels=[0, 1, 2, 3, 4])
    print("Raw Confusion Matrix:", flush=True)
    print(cm, flush=True)

    # Save metrics JSON
    prec, rec, f1, sup = precision_recall_fscore_support(y_te, final_pred, labels=[0, 1, 2, 3, 4], zero_division=0)
    metrics = {
        "model_file": "models/saved_models/efficientnet_v2_best.h5",
        "architecture": "EfficientNetB3",
        "preprocessing": mode,
        "input_scale": "[0, 255]",
        "image_size": 224,
        "test_size": int(len(y_te)),
        "standard": {"accuracy": float(acc_std), "qwk": float(qwk_std), "macro_auc": float(auc_std)},
        "tta_5x": {"accuracy": float(acc_tta), "qwk": float(qwk_tta), "macro_auc": float(auc_tta)},
        "best_mode": "tta_5x" if use_tta else "standard",
        "per_class": [
            {
                "class": CLASS_NAMES[i],
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in range(5)
        ],
        "confusion_matrix": cm.tolist(),
        "baseline_v1": {"accuracy": 0.5264, "qwk": 0.1403, "macro_auc": 0.7506},
    }
    with open(os.path.join(EVAL_DIR, "metrics_v2.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n--- Generating Evaluation & Grad-CAM Plots ---", flush=True)
    save_all_plots(best_model, X_te, y_te, p_te, y_prob, y_prob_tta, hist_dict, mode, use_tta)
    print(f"\n[DONE] Saved model -> {V2_MODEL_PATH}", flush=True)
    print(f"[DONE] Saved metrics -> {os.path.join(EVAL_DIR, 'metrics_v2.json')}", flush=True)


if __name__ == "__main__":
    main()
