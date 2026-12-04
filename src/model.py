"""
Custom multi-task CNN architecture for simultaneous traffic-sign classification
and synthetic occlusion detection.
"""

from __future__ import annotations

from typing import Dict, Tuple

import tensorflow as tf
from tensorflow.keras import Input, Model, layers


def build_multitask_cnn(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    num_classes: int = 43,
    dropout_rate: float = 0.3,
    use_augmentation: bool = True,
) -> Model:
    """
    Build the custom dual-output CNN with a shared feature extractor.

    Output heads:
    - sign_class: 43-way softmax for traffic-sign classification
    - occlusion: 1-unit sigmoid for binary occlusion detection
    """
    inputs = Input(shape=input_shape, name="input_image")
    x = inputs

    if use_augmentation:
        aug = tf.keras.Sequential(
            [
                layers.RandomTranslation(0.06, 0.06),
                layers.RandomRotation(0.05),
                layers.RandomZoom(0.06),
            ],
            name="train_augmentation",
        )
        x = aug(x)

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool2")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool3")(x)

    # Shared feature representation
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    shared_features = layers.Dense(128, activation="relu", name="shared_dense")(x)
    shared_features = layers.Dropout(dropout_rate, name="shared_dropout")(shared_features)

    # Output Head 1: Traffic Sign Classification
    sign_class_output = layers.Dense(
        num_classes, activation="softmax", name="sign_class"
    )(shared_features)

    # Output Head 2: Occlusion Detection
    occlusion_output = layers.Dense(
        1, activation="sigmoid", name="occlusion"
    )(shared_features)

    model = Model(
        inputs=inputs,
        outputs={"sign_class": sign_class_output, "occlusion": occlusion_output},
        name="RoadSignOcclusionCNN",
    )
    return model


def compile_multitask_cnn(
    model: Model,
    learning_rate: float = 1e-3,
    loss_weights: Dict[str, float] | None = None,
) -> Model:
    """Compile the dual-output CNN with appropriate losses, weights, and metrics."""
    if loss_weights is None:
        loss_weights = {"sign_class": 1.0, "occlusion": 1.0}

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "sign_class": "sparse_categorical_crossentropy",
            "occlusion": "binary_crossentropy",
        },
        loss_weights=loss_weights,
        metrics={
            "sign_class": ["accuracy"],
            "occlusion": ["accuracy"],
        },
    )
    return model
