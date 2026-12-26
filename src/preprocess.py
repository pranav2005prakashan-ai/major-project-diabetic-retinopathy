"""
preprocess.py
-------------
Data preprocessing pipeline for Diabetic Retinopathy Detection.
Handles image loading, resizing, Ben Graham cropping, normalization,
and data augmentation for training/validation splits.
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
IMAGE_SIZE = 224          # Input size for EfficientNetB3 / ResNet50
NUM_CLASSES = 5           # DR grades: 0, 1, 2, 3, 4
RANDOM_SEED = 42


# ─────────────────────────────────────────────
# Ben Graham Preprocessing (circle crop + CLAHE)
# ─────────────────────────────────────────────
def ben_graham_preprocessing(image: np.ndarray, sigmaX: int = 10, is_bgr: bool = True) -> np.ndarray:
    """
    Apply Ben Graham's retinal image preprocessing:
    - Convert BGR to RGB (if is_bgr=True)
    - Gaussian blur subtraction to enhance local contrast
    - Apply circular mask to suppress grey background ring artifacts

    Parameters
    ----------
    image   : Input image array (H x W x 3, uint8)
    sigmaX  : Gaussian kernel sigma (default 10)
    is_bgr  : True when image comes from cv2.imread (default True)

    Returns
    -------
    Preprocessed image (RGB, uint8)
    """
    if is_bgr:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Gaussian blur and weighted subtraction to equalize uneven lighting
    enhanced = cv2.addWeighted(
        image, 4,
        cv2.GaussianBlur(image, (0, 0), sigmaX), -4,
        128
    )

    # Suppress outer background ring so border artifacts do not confuse the CNN
    h, w = enhanced.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    radius = int(min(h, w) * 0.48)
    cv2.circle(mask, (w // 2, h // 2), radius, 1, thickness=-1)
    # Keep pixels where either the original fundus was non-dark OR inside circle
    enhanced = enhanced * mask[..., np.newaxis]
    return enhanced


def crop_image_from_gray(img: np.ndarray, tol: int = 7, is_bgr: bool = True) -> np.ndarray:
    """
    Crop the black border from a retinal fundus image.

    Parameters
    ----------
    img    : numpy image array (H x W x C) or (H x W)
    tol    : pixel value tolerance threshold
    is_bgr : True when image is BGR (from cv2.imread), False when RGB

    Returns
    -------
    Cropped image
    """
    if img.ndim == 2:
        mask = img > tol
        if not mask.any():
            return img
        return img[np.ix_(mask.any(1), mask.any(0))]
    elif img.ndim == 3:
        code = cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
        gray_img = cv2.cvtColor(img, code)
        mask = gray_img > tol
        if not mask.any():
            return img
        row_mask = mask.any(1)
        col_mask = mask.any(0)
        if not row_mask.any() or not col_mask.any():
            return img
        img1 = img[:, :, 0][np.ix_(row_mask, col_mask)]
        img2 = img[:, :, 1][np.ix_(row_mask, col_mask)]
        img3 = img[:, :, 2][np.ix_(row_mask, col_mask)]
        img = np.stack([img1, img2, img3], axis=-1)
    return img


def load_and_preprocess_image(
    image_path: str,
    img_size: int = IMAGE_SIZE,
    apply_ben_graham: bool = True,
    normalize: bool = False
) -> np.ndarray:
    """
    Load a single retinal image, apply preprocessing, and resize.

    IMPORTANT: Keras EfficientNetB3/B4/B5 models include an internal
    Rescaling(1./255) layer and expect inputs in [0, 255] float32.
    Set normalize=False (default) for EfficientNet, or normalize=True
    for models without built-in rescaling / matplotlib display.

    Parameters
    ----------
    image_path       : Path to the .png / .jpg image
    img_size         : Target square size (default 224)
    apply_ben_graham : Apply Ben Graham preprocessing (default True)
    normalize        : If True, scale to [0, 1]. If False, keep [0, 255].

    Returns
    -------
    Preprocessed image as float32 array
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Invalid or corrupted image file: {image_path}")

    img = crop_image_from_gray(img, is_bgr=True)
    img = cv2.resize(img, (img_size, img_size))

    if apply_ben_graham:
        img = ben_graham_preprocessing(img, is_bgr=True)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = img.astype(np.float32)
    if normalize:
        img = img / 255.0
    return img


# ─────────────────────────────────────────────
# Dataset Loader
# ─────────────────────────────────────────────
def load_dataset(
    csv_path: str,
    images_dir: str,
    img_size: int = IMAGE_SIZE,
    test_size: float = 0.2,
    val_size: float = 0.1
):
    """
    Load the APTOS dataset from a CSV file and return train/val/test splits.

    Parameters
    ----------
    csv_path   : Path to train.csv (columns: id_code, diagnosis)
    images_dir : Directory containing .png images
    img_size   : Image resize target
    test_size  : Fraction for test set
    val_size   : Fraction for validation set (from remaining train data)

    Returns
    -------
    (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    df = pd.read_csv(csv_path)
    print(f"[INFO] Total samples: {len(df)}")
    print(df["diagnosis"].value_counts().sort_index())

    images, labels = [], []

    for _, row in df.iterrows():
        img_path = os.path.join(images_dir, row["id_code"] + ".png")
        if not os.path.exists(img_path):
            img_path = os.path.join(images_dir, row["id_code"] + ".jpg")
        if not os.path.exists(img_path):
            continue

        img = load_and_preprocess_image(img_path, img_size)
        images.append(img)
        labels.append(int(row["diagnosis"]))

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    # Train / temp split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size + val_size,
        random_state=RANDOM_SEED, stratify=y
    )

    # Val / test split
    rel_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - rel_val,
        random_state=RANDOM_SEED, stratify=y_temp
    )

    print(f"[INFO] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─────────────────────────────────────────────
# Data Augmentation Generators
# ─────────────────────────────────────────────
def get_data_generators(X_train, y_train, X_val, y_val, batch_size: int = 32):
    """
    Create Keras ImageDataGenerators with augmentation for training
    and a no-augmentation generator for validation.

    Returns
    -------
    (train_generator, val_generator)
    """
    train_datagen = ImageDataGenerator(
        rotation_range=360,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.1,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest"
    )

    val_datagen = ImageDataGenerator()  # No augmentation for validation

    train_gen = train_datagen.flow(
        X_train, to_categorical(y_train, NUM_CLASSES),
        batch_size=batch_size, shuffle=True, seed=RANDOM_SEED
    )

    val_gen = val_datagen.flow(
        X_val, to_categorical(y_val, NUM_CLASSES),
        batch_size=batch_size, shuffle=False
    )

    return train_gen, val_gen


# ─────────────────────────────────────────────
# Class Weight Computation (handle imbalance)
# ─────────────────────────────────────────────
def compute_class_weights(y_train: np.ndarray) -> dict:
    """
    Compute class weights inversely proportional to class frequency
    to handle severe class imbalance in DR datasets.
    """
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    return dict(zip(classes.tolist(), weights.tolist()))


# ─────────────────────────────────────────────
# Visualization Utility
# ─────────────────────────────────────────────
def visualize_samples(X: np.ndarray, y: np.ndarray, n: int = 10):
    """Plot n random samples from the dataset with their DR grade labels."""
    labels_map = {
        0: "No DR",
        1: "Mild",
        2: "Moderate",
        3: "Severe",
        4: "Proliferative DR"
    }
    indices = np.random.choice(len(X), n, replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    for ax, idx in zip(axes.flatten(), indices):
        ax.imshow(X[idx])
        ax.set_title(f"Grade {y[idx]}: {labels_map[y[idx]]}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Sample Retinal Images with DR Grade", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Quick test with dummy data
    print("[TEST] Preprocessing module loaded successfully.")
    dummy_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    processed = ben_graham_preprocessing(dummy_img)
    print(f"[TEST] Ben Graham output shape: {processed.shape}")
