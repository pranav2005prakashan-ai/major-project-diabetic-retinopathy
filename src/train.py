"""
train.py
--------
Training script for the Transfer Learning DR Detection model.

Usage:
    python src/train.py --model efficientnet --epochs 30 --batch_size 32

Two-phase training strategy:
  Phase 1: Train only the custom head (base frozen) for initial convergence
  Phase 2: Fine-tune the top layers of the base model
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard
)

# Local imports
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import (
    load_dataset,
    get_data_generators,
    compute_class_weights
)
from src.model import get_model, unfreeze_top_layers

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(BASE_DIR, "data", "raw", "train.csv")
IMAGES_DIR = os.path.join(BASE_DIR, "data", "raw", "train_images")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────
def get_callbacks(model_name: str, phase: int = 1):
    """Create training callbacks for checkpointing, early stopping, and LR scheduling."""
    checkpoint_path = os.path.join(MODELS_DIR, f"{model_name}_phase{phase}_best.h5")

    callbacks = [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=os.path.join(BASE_DIR, "logs", f"{model_name}_phase{phase}"),
            histogram_freq=1
        )
    ]
    return callbacks, checkpoint_path


# ─────────────────────────────────────────────
# Plot Training History
# ─────────────────────────────────────────────
def plot_history(history, phase: int, model_name: str):
    """Plot and save accuracy/loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", linewidth=2)
    axes[0].set_title(f"{model_name} — Accuracy (Phase {phase})", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title(f"{model_name} — Loss (Phase {phase})", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(BASE_DIR, "models", f"{model_name}_phase{phase}_history.png")
    plt.savefig(save_path, dpi=150)
    print(f"[PLOT] Training history saved to {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# Main Training Function
# ─────────────────────────────────────────────
def train(
    model_name: str = "efficientnet",
    phase1_epochs: int = 20,
    phase2_epochs: int = 15,
    batch_size: int = 32
):
    """
    Full two-phase training pipeline.

    Phase 1: Train classification head only (base frozen)
    Phase 2: Fine-tune top layers of base model

    Parameters
    ----------
    model_name    : "efficientnet" | "resnet" | "vgg16"
    phase1_epochs : Epochs for phase 1 (head-only training)
    phase2_epochs : Epochs for phase 2 (fine-tuning)
    batch_size    : Batch size
    """
    print("=" * 60)
    print(f"  DR Detection Training — Model: {model_name.upper()}")
    print("=" * 60)

    # ── 1. Load Data ──────────────────────────────────────────
    print("\n[STEP 1] Loading and preprocessing dataset...")
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(
            f"Dataset CSV not found at: {DATA_CSV}\n"
            "Please download the APTOS 2019 dataset from Kaggle and place it in data/raw/"
        )

    X_train, X_val, X_test, y_train, y_val, y_test = load_dataset(
        DATA_CSV, IMAGES_DIR
    )

    train_gen, val_gen = get_data_generators(X_train, y_train, X_val, y_val, batch_size)
    class_weights = compute_class_weights(y_train)
    print(f"[INFO] Class weights: {class_weights}")

    # ── 2. Build Model ────────────────────────────────────────
    print(f"\n[STEP 2] Building {model_name} model...")
    model = get_model(model_name, freeze_base=True)

    # ── 3. Phase 1: Train Head Only ───────────────────────────
    print(f"\n[STEP 3] Phase 1: Training classification head ({phase1_epochs} epochs)...")
    callbacks1, ckpt1 = get_callbacks(model_name, phase=1)

    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=phase1_epochs,
        class_weight=class_weights,
        callbacks=callbacks1,
        verbose=1
    )
    plot_history(history1, phase=1, model_name=model_name)

    # ── 4. Phase 2: Fine-tune Top Layers ─────────────────────
    print(f"\n[STEP 4] Phase 2: Fine-tuning top layers ({phase2_epochs} epochs)...")
    model = unfreeze_top_layers(model, num_layers=30)
    callbacks2, ckpt2 = get_callbacks(model_name, phase=2)

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=phase2_epochs,
        class_weight=class_weights,
        callbacks=callbacks2,
        verbose=1
    )
    plot_history(history2, phase=2, model_name=model_name)

    # ── 5. Save Final Model ───────────────────────────────────
    final_path = os.path.join(MODELS_DIR, f"{model_name}_final.h5")
    model.save(final_path)
    print(f"\n[DONE] Final model saved to: {final_path}")

    # ── 6. Quick Evaluation on Test Set ──────────────────────
    print("\n[STEP 5] Evaluating on test set...")
    from tensorflow.keras.utils import to_categorical
    X_test_norm = X_test  # already preprocessed
    y_test_cat = to_categorical(y_test, 5)
    results = model.evaluate(X_test_norm, y_test_cat, verbose=1)
    print(f"[TEST] Loss: {results[0]:.4f} | Accuracy: {results[1]:.4f} | AUC: {results[2]:.4f}")

    return model, history1, history2


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DR Detection Model")
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet",
        choices=["efficientnet", "resnet", "vgg16"],
        help="Transfer learning backbone (default: efficientnet)"
    )
    parser.add_argument("--phase1_epochs", type=int, default=20, help="Phase 1 epochs")
    parser.add_argument("--phase2_epochs", type=int, default=15, help="Phase 2 fine-tune epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")

    args = parser.parse_args()

    # Enable GPU memory growth
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[GPU] Using {len(gpus)} GPU(s)")
    else:
        print("[INFO] No GPU detected. Training on CPU (will be slow).")

    train(
        model_name=args.model,
        phase1_epochs=args.phase1_epochs,
        phase2_epochs=args.phase2_epochs,
        batch_size=args.batch_size
    )
