"""
gradcam.py
----------
Gradient-weighted Class Activation Mapping (Grad-CAM) for model explainability.
Generates heatmaps showing which regions of the retinal image the model
focuses on when making DR severity predictions.
"""

import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ─────────────────────────────────────────────
# DR Grade Labels
# ─────────────────────────────────────────────
GRADE_LABELS = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}


# ─────────────────────────────────────────────
# Grad-CAM Core
# ─────────────────────────────────────────────
class GradCAM:
    """
    Implements Grad-CAM visualization for Keras CNN models.

    Usage:
        gradcam = GradCAM(model, layer_name="top_conv")
        heatmap = gradcam.compute_heatmap(img_array, class_idx)
        overlay = gradcam.overlay_heatmap(heatmap, original_img)
    """

    def __init__(self, model: tf.keras.Model, layer_name: str = None):
        """
        Initialize GradCAM.

        Parameters
        ----------
        model      : Trained Keras model
        layer_name : Name of the last convolutional layer.
                     If None, auto-detects the last Conv2D layer.
        """
        self.model = model

        if layer_name is None:
            layer_name = self._find_last_conv_layer()

        self.layer_name = layer_name
        print(f"[GradCAM] Using layer: {self.layer_name}")

        # Build gradient model
        self.grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[
                model.get_layer(layer_name).output,
                model.output
            ]
        )

    def _find_last_conv_layer(self) -> str:
        """Auto-detect the last Conv2D layer in the model or its sub-models."""
        for layer in reversed(self.model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer.name
            # Search inside nested models (base model)
            if isinstance(layer, tf.keras.Model):
                for sub_layer in reversed(layer.layers):
                    if isinstance(sub_layer, tf.keras.layers.Conv2D):
                        return sub_layer.name
        raise ValueError("No Conv2D layer found in the model.")

    def compute_heatmap(
        self,
        img_array: np.ndarray,
        class_idx: int = None,
        eps: float = 1e-8
    ) -> np.ndarray:
        """
        Compute the Grad-CAM heatmap for a given image.

        Parameters
        ----------
        img_array : Preprocessed image (1, H, W, 3), float32 in [0,1]
        class_idx : Class index to explain. If None, uses predicted class.
        eps       : Small value to prevent division by zero

        Returns
        -------
        heatmap : 2D numpy array, values in [0, 1]
        """
        with tf.GradientTape() as tape:
            inputs = tf.cast(img_array, tf.float32)
            conv_outputs, predictions = self.grad_model(inputs)

            if class_idx is None:
                class_idx = tf.argmax(predictions[0])

            loss = predictions[:, class_idx]

        # Gradients of the class score w.r.t. conv feature maps
        grads = tape.gradient(loss, conv_outputs)

        # Global average pooling of gradients (channel weights)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the feature maps by the gradient importance
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # ReLU and normalize
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + eps)
        return heatmap.numpy()

    def overlay_heatmap(
        self,
        heatmap: np.ndarray,
        original_image: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Overlay the Grad-CAM heatmap on the original image.

        Parameters
        ----------
        heatmap        : 2D array from compute_heatmap()
        original_image : Original RGB image (H x W x 3), uint8 or float32
        alpha          : Heatmap transparency (0=image only, 1=heatmap only)
        colormap       : OpenCV colormap

        Returns
        -------
        Overlay image as uint8 RGB (H x W x 3)
        """
        if original_image.dtype != np.uint8:
            original_image = (original_image * 255).astype(np.uint8)

        h, w = original_image.shape[:2]

        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        return overlay


# ─────────────────────────────────────────────
# Visualization Function
# ─────────────────────────────────────────────
def visualize_gradcam(
    model: tf.keras.Model,
    img_array: np.ndarray,
    original_image: np.ndarray,
    true_label: int = None,
    layer_name: str = None,
    save_path: str = None
):
    """
    Generate and display Grad-CAM visualization for a single image.

    Parameters
    ----------
    model          : Trained Keras model
    img_array      : Preprocessed image batch (1, H, W, 3)
    original_image : Original unprocessed image for display (H, W, 3)
    true_label     : Ground truth DR grade (optional)
    layer_name     : Target conv layer name (auto-detected if None)
    save_path      : If provided, saves the figure to this path
    """
    gradcam = GradCAM(model, layer_name)

    # Compute heatmap
    heatmap = gradcam.compute_heatmap(img_array)

    # Get prediction
    pred_probs = model.predict(img_array, verbose=0)[0]
    pred_class = np.argmax(pred_probs)
    confidence = pred_probs[pred_class]

    # Create overlay
    overlay = gradcam.overlay_heatmap(heatmap, original_image)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    if original_image.dtype != np.uint8:
        display_img = (original_image * 255).astype(np.uint8)
    else:
        display_img = original_image

    axes[0].imshow(display_img)
    axes[0].set_title("Original Retinal Image", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    # Heatmap only
    heatmap_resized = cv2.resize(heatmap, (display_img.shape[1], display_img.shape[0]))
    axes[1].imshow(heatmap_resized, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    # Overlay
    axes[2].imshow(overlay)
    title = f"Predicted: {GRADE_LABELS[pred_class]} ({confidence*100:.1f}%)"
    if true_label is not None:
        title += f"\nTrue: {GRADE_LABELS[true_label]}"
        color = "green" if pred_class == true_label else "red"
        axes[2].set_title(title, fontsize=12, fontweight="bold", color=color)
    else:
        axes[2].set_title(title, fontsize=12, fontweight="bold")
    axes[2].axis("off")

    # Probability bar chart
    fig2, ax = plt.subplots(figsize=(8, 4))
    colors = ["green" if i == pred_class else "steelblue" for i in range(5)]
    bars = ax.barh(list(GRADE_LABELS.values()), pred_probs * 100, color=colors, edgecolor="black")
    ax.set_xlabel("Probability (%)", fontsize=11)
    ax.set_title("Prediction Confidence", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 105)
    for bar, prob in zip(bars, pred_probs):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{prob*100:.1f}%", va="center", fontsize=9)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        fig2.savefig(save_path.replace(".png", "_probs.png"), dpi=150, bbox_inches="tight")
        print(f"[GradCAM] Saved to {save_path}")

    plt.show()
    return pred_class, confidence, heatmap


# ─────────────────────────────────────────────
# Batch Grad-CAM for Test Samples
# ─────────────────────────────────────────────
def visualize_batch_gradcam(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_samples: int = 5,
    save_dir: str = "models"
):
    """
    Visualize Grad-CAM for n random samples from the test set.
    Saves all images to save_dir.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    indices = np.random.choice(len(X_test), n_samples, replace=False)

    for i, idx in enumerate(indices):
        img = X_test[idx]
        true_label = int(y_test[idx])
        img_batch = np.expand_dims(img, axis=0)

        save_path = os.path.join(save_dir, f"gradcam_sample_{i+1}.png")
        visualize_gradcam(
            model, img_batch, img,
            true_label=true_label,
            save_path=save_path
        )
        print(f"[GradCAM] Sample {i+1}/{n_samples} done.")


if __name__ == "__main__":
    print("[TEST] GradCAM module loaded successfully.")
