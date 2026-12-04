"""
Data loading and preprocessing utilities for the German Traffic Sign Recognition
Benchmark (GTSRB) dataset.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

NUM_CLASSES = 43
DEFAULT_IMAGE_SIZE = (64, 64)

GTSRB_URLS: Dict[str, str] = {
    "GTSRB_Final_Training_Images.zip": (
        "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
        "GTSRB_Final_Training_Images.zip"
    ),
    "GTSRB_Final_Test_Images.zip": (
        "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
        "GTSRB_Final_Test_Images.zip"
    ),
    "GTSRB_Final_Test_GT.zip": (
        "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
        "GTSRB_Final_Test_GT.zip"
    ),
}

GTSRB_CLASSES: Dict[int, str] = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5t",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5t prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5t",
}


def download_gtsrb(raw_dir: str | Path) -> Path:
    """Download and extract the official GTSRB training and test archives."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    train_marker = raw_path / "GTSRB" / "Final_Training" / "Images"
    test_marker = raw_path / "GTSRB" / "Final_Test" / "Images"
    gt_marker = raw_path / "GT-final_test.csv"

    if train_marker.exists() and test_marker.exists() and gt_marker.exists():
        return raw_path

    for filename, url in GTSRB_URLS.items():
        archive_path = raw_path / filename
        if not archive_path.exists():
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(archive_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(raw_path)

    return raw_path


def _read_and_preprocess_image(
    img_path: Path,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[np.ndarray | None, Tuple[int, int] | None]:
    """Read an image, convert BGR->RGB, resize, and normalize to [0, 1]."""
    if not img_path.exists():
        return None, None
    img = cv2.imread(str(img_path))
    if img is None or img.size == 0:
        return None, None

    orig_h, orig_w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, image_size, interpolation=cv2.INTER_AREA)
    img_norm = img_resized.astype(np.float32) / 255.0
    return img_norm, (orig_w, orig_h)


def load_gtsrb_training(
    raw_dir: str | Path,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load GTSRB Final_Training images and labels."""
    raw_path = Path(raw_dir)
    train_images_root = raw_path / "GTSRB" / "Final_Training" / "Images"
    if not train_images_root.exists():
        raise FileNotFoundError(
            f"GTSRB training directory not found at {train_images_root}. "
            "Run download_gtsrb() first."
        )

    images: List[np.ndarray] = []
    labels: List[int] = []
    records: List[Dict[str, object]] = []
    skipped = 0

    for class_id in range(NUM_CLASSES):
        class_dir = train_images_root / f"{class_id:05d}"
        csv_path = class_dir / f"GT-{class_id:05d}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path, sep=";")
        for _, row in df.iterrows():
            img_path = class_dir / str(row["Filename"])
            img_norm, dims = _read_and_preprocess_image(img_path, image_size=image_size)
            if img_norm is None or dims is None:
                skipped += 1
                continue
            images.append(img_norm)
            labels.append(int(row["ClassId"]))
            records.append(
                {
                    "filename": str(row["Filename"]),
                    "class_id": int(row["ClassId"]),
                    "class_name": GTSRB_CLASSES.get(int(row["ClassId"]), "Unknown"),
                    "orig_width": dims[0],
                    "orig_height": dims[1],
                }
            )

    if skipped > 0:
        print(f"Warning: skipped {skipped} missing or invalid training images.")

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        pd.DataFrame(records),
    )


def load_gtsrb_test(
    raw_dir: str | Path,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load GTSRB Final_Test images and ground-truth labels."""
    raw_path = Path(raw_dir)
    test_images_root = raw_path / "GTSRB" / "Final_Test" / "Images"
    gt_csv = raw_path / "GT-final_test.csv"
    if not gt_csv.exists():
        alt_csv = test_images_root / "GT-final_test.csv"
        if alt_csv.exists():
            gt_csv = alt_csv

    if not test_images_root.exists() or not gt_csv.exists():
        raise FileNotFoundError(
            f"GTSRB test files not found under {raw_path}. Run download_gtsrb() first."
        )

    df = pd.read_csv(gt_csv, sep=";")
    images: List[np.ndarray] = []
    labels: List[int] = []
    records: List[Dict[str, object]] = []
    skipped = 0

    for _, row in df.iterrows():
        img_path = test_images_root / str(row["Filename"])
        img_norm, dims = _read_and_preprocess_image(img_path, image_size=image_size)
        if img_norm is None or dims is None:
            skipped += 1
            continue
        images.append(img_norm)
        labels.append(int(row["ClassId"]))
        records.append(
            {
                "filename": str(row["Filename"]),
                "class_id": int(row["ClassId"]),
                "class_name": GTSRB_CLASSES.get(int(row["ClassId"]), "Unknown"),
                "orig_width": dims[0],
                "orig_height": dims[1],
            }
        )

    if skipped > 0:
        print(f"Warning: skipped {skipped} missing or invalid test images.")

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        pd.DataFrame(records),
    )


def create_train_val_split(
    images: np.ndarray,
    labels: np.ndarray,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a stratified train/validation split preserving class proportions."""
    return train_test_split(
        images,
        labels,
        test_size=val_size,
        stratify=labels,
        random_state=random_state,
    )


def load_or_cache_gtsrb(
    raw_dir: str | Path,
    processed_dir: str | Path,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load preprocessed GTSRB arrays from cache if available, else build and cache."""
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    cache_npz = proc_path / f"gtsrb_{image_size[0]}x{image_size[1]}.npz"
    train_meta_csv = proc_path / "train_metadata.csv"
    test_meta_csv = proc_path / "test_metadata.csv"

    if cache_npz.exists() and train_meta_csv.exists() and test_meta_csv.exists():
        data = np.load(cache_npz)
        return (
            data["X_train"],
            data["y_train"],
            pd.read_csv(train_meta_csv),
            data["X_test"],
            data["y_test"],
            pd.read_csv(test_meta_csv),
        )

    X_train, y_train, train_meta = load_gtsrb_training(raw_dir, image_size=image_size)
    X_test, y_test, test_meta = load_gtsrb_test(raw_dir, image_size=image_size)

    np.savez(
        cache_npz,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    train_meta.to_csv(train_meta_csv, index=False)
    test_meta.to_csv(test_meta_csv, index=False)
    return X_train, y_train, train_meta, X_test, y_test, test_meta
