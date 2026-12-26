"""
model.py
--------
Deep Learning Model Architectures for Diabetic Retinopathy (DR) Classification.

This module provides:
- Custom Loss: FocalLoss (gamma=2.0, alpha=0.25) to combat severe class imbalance
- Custom Metric: QuadraticWeightedKappa (QWK) for ordinal multi-class evaluation
- Backbone builders: EfficientNetB3, EfficientNetB4, EfficientNetB5, ResNet50, VGG16
- Custom Classification Head with batch normalization and regularized dropout
- Fine-tuning helper: unfreeze_top_layers
- Factory function: build_model / get_model supporting AdamW optimizer and label smoothing
"""

import os
from typing import Optional, Union, List, Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import (
    EfficientNetB3,
    EfficientNetB4,
    EfficientNetB5,
    ResNet50,
    VGG16,
)
try:
    from tensorflow.keras.optimizers import AdamW
except ImportError:
    from tensorflow.keras.optimizers.experimental import AdamW
from tensorflow.keras.losses import CategoricalCrossentropy

# ─────────────────────────────────────────────
# Global Constants
# ─────────────────────────────────────────────
IMAGE_SIZE: int = 224
NUM_CLASSES: int = 5
DEFAULT_LR: float = 1e-4
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_DROPOUT: float = 0.4
DEFAULT_LABEL_SMOOTHING: float = 0.1


# ─────────────────────────────────────────────
# Custom Loss: Focal Loss
# ─────────────────────────────────────────────
@tf.keras.utils.register_keras_serializable(package="DRDetection")
class FocalLoss(tf.keras.losses.Loss):
    """
    Multi-Class Focal Loss for handling severe class imbalance in DR grading.

    Focal Loss applies a modulating term (1 - p_t)^gamma to the cross entropy loss
    in order to focus training on hard negative examples rather than easy samples.

    Mathematical formulation:
        FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    Parameters
    ----------
    gamma : float, optional
        Focusing parameter that smooths easy examples (default: 2.0).
    alpha : float, optional
        Weighting factor to balance positive/negative classes (default: 0.25).
    label_smoothing : float, optional
        Smoothing parameter between 0.0 and 1.0 (default: 0.0).
    name : str, optional
        Name of the loss instance (default: 'focal_loss').
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        label_smoothing: float = 0.0,
        name: str = "focal_loss",
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.label_smoothing = float(label_smoothing)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Compute the focal loss between ground truth and predicted probabilities.

        Parameters
        ----------
        y_true : tf.Tensor
            Ground truth labels (either one-hot encoded or integer indices).
        y_pred : tf.Tensor
            Predicted probabilities from softmax layer, shape (batch_size, num_classes).

        Returns
        -------
        tf.Tensor
            Loss scalar or 1D batch loss tensor.
        """
        y_pred = tf.cast(y_pred, tf.float32)
        y_true = tf.cast(y_true, tf.float32)

        # Convert 1D integer targets to one-hot if needed
        if tf.rank(y_true) == 1 or (tf.rank(y_true) == 2 and tf.shape(y_true)[-1] == 1):
            y_true = tf.one_hot(tf.cast(tf.squeeze(y_true), tf.int32), depth=tf.shape(y_pred)[-1])

        # Apply label smoothing if configured
        if self.label_smoothing > 0.0:
            num_classes = tf.cast(tf.shape(y_pred)[-1], tf.float32)
            y_true = y_true * (1.0 - self.label_smoothing) + (self.label_smoothing / num_classes)

        # Numerical stability clip
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        # Cross entropy component
        cross_entropy = -y_true * tf.math.log(y_pred)

        # Focal modulating factor: (1 - p_t)^gamma
        focal_weight = tf.pow(1.0 - y_pred, self.gamma)

        # Total balanced focal loss
        loss = self.alpha * focal_weight * cross_entropy
        return tf.reduce_sum(loss, axis=-1)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "alpha": self.alpha,
            "label_smoothing": self.label_smoothing,
        })
        return config


# ─────────────────────────────────────────────
# Custom Metric: Quadratic Weighted Kappa
# ─────────────────────────────────────────────
@tf.keras.utils.register_keras_serializable(package="DRDetection")
class QuadraticWeightedKappa(tf.keras.metrics.Metric):
    """
    Quadratic Weighted Kappa (QWK) metric for ordinal multi-class classification.

    QWK measures inter-rater agreement for categorical items with ordinal ratings.
    A quadratic penalty is assigned to predictions based on the distance |i - j|^2
    from the true label grade.

    Parameters
    ----------
    num_classes : int, optional
        Number of ordinal grade classes (default: 5 for DR grades 0 to 4).
    name : str, optional
        Metric identifier (default: 'qwk').
    dtype : tf.DType, optional
        Data type for accumulation (default: tf.float32).
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        name: str = "qwk",
        dtype: tf.DType = tf.float32,
        **kwargs
    ):
        super().__init__(name=name, dtype=dtype, **kwargs)
        self.num_classes = int(num_classes)
        self.conf_mat = self.add_weight(
            name="confusion_matrix",
            shape=(self.num_classes, self.num_classes),
            initializer="zeros",
            dtype=tf.float32
        )

    def update_state(
        self,
        y_true: tf.Tensor,
        y_pred: tf.Tensor,
        sample_weight: Optional[tf.Tensor] = None
    ) -> tf.Tensor:
        """
        Accumulate confusion matrix from batch predictions.

        Parameters
        ----------
        y_true : tf.Tensor
            Target labels (one-hot or integer indices).
        y_pred : tf.Tensor
            Model predictions (probability distribution or integer indices).
        sample_weight : tf.Tensor, optional
            Optional weighting for samples.
        """
        # Resolve y_true to 1D integer indices
        if tf.rank(y_true) > 1 and tf.shape(y_true)[-1] > 1:
            y_true = tf.argmax(y_true, axis=-1)
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)

        # Resolve y_pred to predicted class index
        if tf.rank(y_pred) > 1 and tf.shape(y_pred)[-1] > 1:
            y_pred = tf.argmax(y_pred, axis=-1)
        y_pred = tf.cast(tf.reshape(y_pred, [-1]), tf.int32)

        batch_cm = tf.math.confusion_matrix(
            y_true,
            y_pred,
            num_classes=self.num_classes,
            dtype=tf.float32,
            weights=sample_weight
        )
        return self.conf_mat.assign_add(batch_cm)

    def result(self) -> tf.Tensor:
        """
        Calculate the current quadratic weighted kappa score.

        Returns
        -------
        tf.Tensor
            Scalar float32 QWK score in range [-1.0, 1.0].
        """
        O = self.conf_mat
        total = tf.reduce_sum(O)

        return tf.cond(
            tf.equal(total, 0.0),
            lambda: tf.constant(0.0, dtype=tf.float32),
            lambda: self._compute_qwk(O, total)
        )

    def _compute_qwk(self, O: tf.Tensor, total: tf.Tensor) -> tf.Tensor:
        # Expected distribution under independence
        r = tf.reduce_sum(O, axis=1, keepdims=True)
        c = tf.reduce_sum(O, axis=0, keepdims=True)
        E = tf.matmul(r, c) / total

        # Quadratic weight matrix W_ij = (i - j)^2 / (N - 1)^2
        idx = tf.cast(tf.range(self.num_classes), tf.float32)
        i = tf.reshape(idx, [-1, 1])
        j = tf.reshape(idx, [1, -1])
        denom_w = tf.square(tf.cast(self.num_classes - 1, tf.float32))
        W = tf.square(i - j) / denom_w

        num = tf.reduce_sum(W * O)
        den = tf.reduce_sum(W * E)

        eps = tf.keras.backend.epsilon()
        return tf.cond(
            tf.less_equal(den, eps),
            lambda: tf.constant(1.0, dtype=tf.float32),
            lambda: 1.0 - (num / (den + eps))
        )

    def reset_state(self):
        """Reset accumulated confusion matrix at the start of each epoch."""
        self.conf_mat.assign(tf.zeros((self.num_classes, self.num_classes), dtype=tf.float32))

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


# ─────────────────────────────────────────────
# Custom Classification Head
# ─────────────────────────────────────────────
def build_classification_head(
    base_model: tf.keras.Model,
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT
) -> tf.keras.Model:
    """
    Attach a robust custom classification head on top of any pre-trained base model.

    Head Architecture:
    base_model -> GlobalAveragePooling2D -> BatchNormalization ->
    Dense(512, relu, l2=1e-4) -> Dropout(dropout) ->
    Dense(256, relu, l2=1e-4) -> Dropout(dropout * 0.75) ->
    Dense(num_classes, softmax)

    Parameters
    ----------
    base_model : tf.keras.Model
        Pre-trained feature extractor without top classification layers.
    num_classes : int, optional
        Number of output classes (default: 5).
    dropout : float, optional
        Primary dropout rate for dense regularisation (default: 0.4).

    Returns
    -------
    tf.keras.Model
        Assembled Keras Model.
    """
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)

    x = layers.Dense(
        512,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="head_dense_512"
    )(x)
    x = layers.Dropout(dropout, name="head_dropout_1")(x)

    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="head_dense_256"
    )(x)
    x = layers.Dropout(max(0.1, dropout * 0.75), name="head_dropout_2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="dr_predictions")(x)
    model = models.Model(inputs=base_model.input, outputs=outputs, name=f"{base_model.name}_dr_classifier")
    return model


# ─────────────────────────────────────────────
# Model Compilation Helper
# ─────────────────────────────────────────────
def _compile_model(
    model: tf.keras.Model,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss_type: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    num_classes: int = NUM_CLASSES
) -> tf.keras.Model:
    """
    Helper to compile a model with AdamW optimizer, FocalLoss/CategoricalCrossentropy,
    and comprehensive evaluation metrics including QWK and AUC.
    """
    optimizer = AdamW(learning_rate=learning_rate, weight_decay=weight_decay)

    if str(loss_type).lower() in ("focal", "focalloss"):
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25, label_smoothing=label_smoothing)
    elif str(loss_type).lower() in ("cce", "categorical_crossentropy"):
        loss_fn = CategoricalCrossentropy(label_smoothing=label_smoothing)
    elif isinstance(loss_type, tf.keras.losses.Loss):
        loss_fn = loss_type
    else:
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25, label_smoothing=label_smoothing)

    metrics = [
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        QuadraticWeightedKappa(num_classes=num_classes, name="qwk")
    ]

    model.compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)
    return model


# ─────────────────────────────────────────────
# EfficientNetB3 Builder
# ─────────────────────────────────────────────
def build_efficientnet(
    img_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT,
    freeze_base: bool = True,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
) -> tf.keras.Model:
    """
    Build EfficientNetB3-based transfer learning model for DR classification.

    Parameters
    ----------
    img_size : int
        Input square image dimension (default: 224).
    num_classes : int
        Number of DR grades (default: 5).
    dropout : float
        Dropout probability in classification head (default: 0.4).
    freeze_base : bool
        If True, freezes backbone weights for initial warmup (default: True).
    learning_rate : float
        Initial AdamW learning rate (default: 1e-4).
    weight_decay : float
        Weight decay coefficient for AdamW (default: 1e-4).
    loss : str
        Loss function type: 'focal' or 'categorical_crossentropy' (default: 'focal').
    label_smoothing : float
        Label smoothing factor applied during compilation (default: 0.1).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    base = EfficientNetB3(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = not freeze_base

    model = build_classification_head(base, num_classes=num_classes, dropout=dropout)
    model = _compile_model(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss_type=loss,
        label_smoothing=label_smoothing,
        num_classes=num_classes
    )

    print(f"[MODEL] EfficientNetB3 loaded | Total params: {model.count_params():,} | Base frozen: {freeze_base}")
    return model


# Backwards compatibility alias
build_efficientnet_model = build_efficientnet
build_efficientnetB3 = build_efficientnet


# ─────────────────────────────────────────────
# EfficientNetB4 Builder
# ─────────────────────────────────────────────
def build_efficientnetB4(
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT,
    img_size: int = IMAGE_SIZE,
    freeze_base: bool = True,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
) -> tf.keras.Model:
    """
    Build EfficientNetB4-based transfer learning model for DR classification.

    EfficientNetB4 features larger capacity and higher resolution feature maps,
    well-suited for fine lesions such as microaneurysms and hemorrhages.

    Parameters
    ----------
    num_classes : int
        Number of target classes (default: 5).
    dropout : float
        Dropout rate for dense layers (default: 0.4).
    img_size : int
        Input square image dimension (default: 224).
    freeze_base : bool
        Freeze backbone weights for initial phase (default: True).
    learning_rate : float
        Initial AdamW learning rate (default: 1e-4).
    weight_decay : float
        AdamW weight decay (default: 1e-4).
    loss : str
        Loss name: 'focal' or 'categorical_crossentropy' (default: 'focal').
    label_smoothing : float
        Label smoothing regularizer (default: 0.1).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    base = EfficientNetB4(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = not freeze_base

    model = build_classification_head(base, num_classes=num_classes, dropout=dropout)
    model = _compile_model(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss_type=loss,
        label_smoothing=label_smoothing,
        num_classes=num_classes
    )

    print(f"[MODEL] EfficientNetB4 loaded | Total params: {model.count_params():,} | Base frozen: {freeze_base}")
    return model


# ─────────────────────────────────────────────
# EfficientNetB5 Builder
# ─────────────────────────────────────────────
def build_efficientnetB5(
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT,
    img_size: int = IMAGE_SIZE,
    freeze_base: bool = True,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
) -> tf.keras.Model:
    """
    Build EfficientNetB5-based transfer learning model for DR classification.

    EfficientNetB5 delivers high representational power for subtle retinal grading.

    Parameters
    ----------
    num_classes : int
        Number of target classes (default: 5).
    dropout : float
        Dropout rate for dense layers (default: 0.4).
    img_size : int
        Input square image dimension (default: 224).
    freeze_base : bool
        Freeze backbone weights for initial phase (default: True).
    learning_rate : float
        Initial AdamW learning rate (default: 1e-4).
    weight_decay : float
        AdamW weight decay (default: 1e-4).
    loss : str
        Loss name: 'focal' or 'categorical_crossentropy' (default: 'focal').
    label_smoothing : float
        Label smoothing regularizer (default: 0.1).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    base = EfficientNetB5(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = not freeze_base

    model = build_classification_head(base, num_classes=num_classes, dropout=dropout)
    model = _compile_model(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss_type=loss,
        label_smoothing=label_smoothing,
        num_classes=num_classes
    )

    print(f"[MODEL] EfficientNetB5 loaded | Total params: {model.count_params():,} | Base frozen: {freeze_base}")
    return model


# ─────────────────────────────────────────────
# ResNet50 Builder
# ─────────────────────────────────────────────
def build_resnet50(
    img_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT,
    freeze_base: bool = True,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
) -> tf.keras.Model:
    """
    Build ResNet50-based transfer learning model.

    Parameters
    ----------
    img_size : int
        Input square dimension (default: 224).
    num_classes : int
        Number of output classes (default: 5).
    dropout : float
        Dropout rate (default: 0.4).
    freeze_base : bool
        Freeze backbone weights initially (default: True).
    learning_rate : float
        AdamW learning rate (default: 1e-4).
    weight_decay : float
        AdamW weight decay (default: 1e-4).
    loss : str
        Loss type ('focal' or 'categorical_crossentropy').
    label_smoothing : float
        Label smoothing factor (default: 0.1).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    base = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = not freeze_base

    model = build_classification_head(base, num_classes=num_classes, dropout=dropout)
    model = _compile_model(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss_type=loss,
        label_smoothing=label_smoothing,
        num_classes=num_classes
    )

    print(f"[MODEL] ResNet50 loaded | Total params: {model.count_params():,} | Base frozen: {freeze_base}")
    return model


# Backwards compatibility alias
build_resnet_model = build_resnet50


# ─────────────────────────────────────────────
# VGG16 Builder
# ─────────────────────────────────────────────
def build_vgg16_model(
    img_size: int = IMAGE_SIZE,
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT,
    freeze_base: bool = True,
    learning_rate: float = 1e-5,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
) -> tf.keras.Model:
    """
    Build VGG16-based transfer learning model.

    Parameters
    ----------
    img_size : int
        Input square dimension (default: 224).
    num_classes : int
        Number of output classes (default: 5).
    dropout : float
        Dropout rate (default: 0.4).
    freeze_base : bool
        Freeze backbone weights initially (default: True).
    learning_rate : float
        AdamW learning rate (default: 1e-5 for VGG stability).
    weight_decay : float
        AdamW weight decay (default: 1e-4).
    loss : str
        Loss type ('focal' or 'categorical_crossentropy').
    label_smoothing : float
        Label smoothing factor (default: 0.1).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    base = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = not freeze_base

    model = build_classification_head(base, num_classes=num_classes, dropout=dropout)
    model = _compile_model(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss_type=loss,
        label_smoothing=label_smoothing,
        num_classes=num_classes
    )

    print(f"[MODEL] VGG16 loaded | Total params: {model.count_params():,} | Base frozen: {freeze_base}")
    return model


# ─────────────────────────────────────────────
# Fine-Tuning Helper
# ─────────────────────────────────────────────
def unfreeze_top_layers(
    model: tf.keras.Model,
    num_layers: int = 30,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-5,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING
) -> tf.keras.Model:
    """
    Unfreeze the top `num_layers` of the base model for Phase 2 fine-tuning.
    Recompiles model with AdamW at a reduced learning rate to preserve learned features.

    Parameters
    ----------
    model : tf.keras.Model
        The trained Keras Model from Phase 1.
    num_layers : int, optional
        Number of top layers from base backbone to make trainable (default: 30).
    learning_rate : float, optional
        Fine-tuning learning rate (default: 1e-5).
    weight_decay : float, optional
        Fine-tuning weight decay (default: 1e-5).
    loss : str, optional
        Loss identifier (default: 'focal').
    label_smoothing : float, optional
        Label smoothing value (default: 0.1).

    Returns
    -------
    tf.keras.Model
        Re-compiled model ready for fine-tuning.
    """
    # Find backbone layers: handle both nested sub-model AND flattened/loaded .h5 models
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is not None:
        base_model.trainable = True
        target_layers = base_model.layers
    else:
        # Flattened model (e.g., built via functional API or loaded from .h5):
        # exclude the custom classification head layers
        head_names = {
            "head_gap", "head_bn", "head_dense_512", "head_dropout_1",
            "head_dense_256", "head_dropout_2", "dr_predictions",
        }
        target_layers = [
            l for l in model.layers
            if l.name not in head_names
            and not isinstance(l, (layers.InputLayer, layers.GlobalAveragePooling2D))
        ]
        # Stop before the classification head if names were auto-generated
        gap_idx = next(
            (i for i, l in enumerate(model.layers) if isinstance(l, layers.GlobalAveragePooling2D)),
            len(model.layers)
        )
        if gap_idx < len(model.layers):
            target_layers = [
                l for l in model.layers[:gap_idx]
                if not isinstance(l, layers.InputLayer)
            ]

    # Freeze earlier layers, unfreeze the final num_layers (keep BN & preprocessing frozen)
    frozen_types = (layers.BatchNormalization, layers.Rescaling, layers.Normalization)
    if num_layers > 0 and len(target_layers) > num_layers:
        for layer in target_layers[:-num_layers]:
            layer.trainable = False
        for layer in target_layers[-num_layers:]:
            layer.trainable = not isinstance(layer, frozen_types)
    else:
        for layer in target_layers:
            layer.trainable = not isinstance(layer, frozen_types)

    # Re-compile model with fine-tuning hyperparameters
    model = _compile_model(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss_type=loss,
        label_smoothing=label_smoothing,
        num_classes=NUM_CLASSES
    )

    base_trainable = sum(1 for layer in target_layers if layer.trainable)
    print(
        f"[FINE-TUNE] Backbone unfrozen ({'nested' if base_model else 'flat'}): "
        f"{base_trainable} backbone layers trainable. "
        f"Fine-tuning LR set to {learning_rate:.1e}."
    )
    return model


# ─────────────────────────────────────────────
# Factory Function
# ─────────────────────────────────────────────
def build_model(
    architecture: str = "efficientnetB4",
    num_classes: int = NUM_CLASSES,
    dropout: float = DEFAULT_DROPOUT,
    freeze_base: bool = True,
    learning_rate: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    loss: str = "focal",
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    img_size: int = IMAGE_SIZE,
    **kwargs
) -> tf.keras.Model:
    """
    Factory function to instantiate and compile any supported DR architecture.

    Supported architectures:
    - 'efficientnetB3' / 'efficientnet'
    - 'efficientnetB4'
    - 'efficientnetB5'
    - 'resnet50' / 'resnet'
    - 'vgg16'

    Parameters
    ----------
    architecture : str
        Model architecture identifier (default: 'efficientnetB4').
    num_classes : int
        Number of output classes (default: 5).
    dropout : float
        Dropout rate (default: 0.4).
    freeze_base : bool
        Whether to freeze the backbone initially (default: True).
    learning_rate : float
        Initial learning rate (default: 1e-4).
    weight_decay : float
        Weight decay for AdamW (default: 1e-4).
    loss : str
        Loss function: 'focal' or 'categorical_crossentropy' (default: 'focal').
    label_smoothing : float
        Label smoothing factor (default: 0.1).
    img_size : int
        Input square resolution (default: 224).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model with AdamW optimizer and QWK/AUC metrics.
    """
    key = architecture.strip().lower().replace("_", "").replace("-", "")

    dispatch = {
        "efficientnetb3": build_efficientnet,
        "efficientnet": build_efficientnet,
        "b3": build_efficientnet,
        "efficientnetb4": build_efficientnetB4,
        "b4": build_efficientnetB4,
        "efficientnetb5": build_efficientnetB5,
        "b5": build_efficientnetB5,
        "resnet50": build_resnet50,
        "resnet": build_resnet50,
        "vgg16": build_vgg16_model,
        "vgg": build_vgg16_model,
    }

    if key not in dispatch:
        valid_keys = list(dispatch.keys())
        raise ValueError(f"Unknown architecture '{architecture}'. Supported choices: {valid_keys}")

    builder_fn = dispatch[key]
    return builder_fn(
        num_classes=num_classes,
        dropout=dropout,
        img_size=img_size,
        freeze_base=freeze_base,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        loss=loss,
        label_smoothing=label_smoothing,
        **kwargs
    )


# Backwards compatibility alias
get_model = build_model


# ─────────────────────────────────────────────
# Quick Module Test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("[TEST] Initializing FocalLoss & QuadraticWeightedKappa...")
    fl = FocalLoss()
    qwk = QuadraticWeightedKappa(num_classes=5)
    print(f"[TEST] FocalLoss config: {fl.get_config()}")
    print(f"[TEST] QWK config: {qwk.get_config()}")

    print("\n[TEST] Building EfficientNetB4 model...")
    model_b4 = build_model(architecture="efficientnetB4", num_classes=5, dropout=0.4)
    print(f"[TEST] Successfully built: {model_b4.name} (layers: {len(model_b4.layers)})")
