"""
Reusable inference utilities for the multi-task Road Sign Occlusion CNN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import cv2
import numpy as np

from src.data_loader import DEFAULT_IMAGE_SIZE, GTSRB_CLASSES


def preprocess_single_image(
    image_or_path: Union[str, Path, np.ndarray],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """Load/validate a single image and return a normalized (64, 64, 3) float32 RGB array."""
    if isinstance(image_or_path, (str, Path)):
        img_path = Path(image_or_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")
        bgr = cv2.imread(str(img_path))
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Unable to decode image file: {img_path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_or_path, np.ndarray):
        img = image_or_path.copy()
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image, got shape {img.shape}")
    else:
        raise TypeError("image_or_path must be a file path or a NumPy ndarray.")

    if img.shape[:2] != (image_size[1], image_size[0]):
        img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)

    if img.dtype == np.uint8 or float(np.max(img)) > 1.0:
        img = img.astype(np.float32) / 255.0
    else:
        img = img.astype(np.float32)

    return np.clip(img, 0.0, 1.0)


def predict_road_sign(
    model: Any,
    image_or_path: Union[str, Path, np.ndarray],
    occlusion_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Predict traffic-sign class and synthetic occlusion status for a single image.

    Clearly separates:
    - sign_confidence: softmax probability of the predicted traffic-sign class
    - occlusion_probability: sigmoid probability from the occlusion head
      (a model score for synthetic occlusion, not a real-world safety guarantee)
    """
    img = preprocess_single_image(image_or_path)
    batch = np.expand_dims(img, axis=0)
    preds = model.predict(batch, verbose=0)

    if isinstance(preds, dict):
        class_probs = preds["sign_class"][0]
        occ_prob = float(preds["occlusion"][0][0])
    else:
        class_probs = preds[0][0]
        occ_prob = float(preds[1][0][0])

    pred_class_id = int(np.argmax(class_probs))
    sign_confidence = float(class_probs[pred_class_id])
    is_occluded = int(occ_prob >= occlusion_threshold)

    return {
        "predicted_class_id": pred_class_id,
        "predicted_class_name": GTSRB_CLASSES.get(pred_class_id, f"Class {pred_class_id}"),
        "sign_confidence": sign_confidence,
        "occlusion_label": is_occluded,
        "occlusion_status": "Occluded" if is_occluded == 1 else "Not Occluded",
        "occlusion_probability": occ_prob,
    }
