"""
Training utilities for the custom multi-task Road Sign Occlusion CNN.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks


def set_global_seeds(seed: int = 42) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_multitask_model(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train_class: np.ndarray,
    y_train_occ: np.ndarray,
    x_val: np.ndarray,
    y_val_class: np.ndarray,
    y_val_occ: np.ndarray,
    checkpoint_path: str | Path,
    epochs: int = 35,
    batch_size: int = 32,
    patience: int = 6,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """Train the multi-task CNN with EarlyStopping and ModelCheckpoint."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        x=x_train,
        y={"sign_class": y_train_class, "occlusion": y_train_occ},
        validation_data=(
            x_val,
            {"sign_class": y_val_class, "occlusion": y_val_occ},
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb_list,
        verbose=1,
    )

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    history_json = ckpt_path.parent / "training_history.json"
    with open(history_json, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    return model, history_dict
