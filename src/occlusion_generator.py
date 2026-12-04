"""
Programmatic synthetic occlusion generator for traffic-sign images.

Supports four realistic occluder types:
1. Leaf-like shapes (botanical foliage/branch occlusion)
2. Mud or dirt patches (textured organic splatters)
3. Irregular graffiti-like marks (spray/marker strokes)
4. Random opaque or semi-transparent shapes (stickers, poles, geometric patches)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

OCCLUDER_TYPES: Tuple[str, ...] = ("leaf", "mud", "graffiti", "shape")


def _alpha_blend(
    base_img: np.ndarray,
    overlay: np.ndarray,
    mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Alpha-blend an overlay onto base_img where mask > 0."""
    alpha_map = (mask.astype(np.float32) / 255.0) * float(alpha)
    alpha_map = np.expand_dims(alpha_map, axis=-1)
    blended = base_img * (1.0 - alpha_map) + overlay * alpha_map
    return np.clip(blended, 0.0, 1.0).astype(np.float32)


def _apply_leaf_occluder(
    img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Overlay 1-2 realistic leaf-like shapes with central stem/vein."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    overlay = img.copy()

    num_leaves = int(rng.integers(1, 3))
    for _ in range(num_leaves):
        cx = int(rng.integers(int(w * 0.15), int(w * 0.85)))
        cy = int(rng.integers(int(h * 0.15), int(h * 0.85)))
        length = int(rng.integers(int(w * 0.22), int(w * 0.42)))
        width = max(4, int(length * rng.uniform(0.35, 0.55)))
        angle = float(rng.uniform(0, 360))

        # Build pointed leaf polygon in local coords then rotate/translate
        t = np.linspace(0, np.pi, 16)
        x_local = (t / np.pi - 0.5) * length
        y_upper = np.sin(t) * (width / 2.0)
        y_lower = -np.sin(t) * (width / 2.0)
        pts_local = np.vstack(
            [
                np.column_stack([x_local, y_upper]),
                np.column_stack([x_local[::-1], y_lower[::-1]]),
            ]
        )

        rad = np.deg2rad(angle)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        pts = np.round(pts_local @ rot.T + np.array([cx, cy])).astype(np.int32)

        leaf_color = np.array(
            [
                rng.uniform(0.12, 0.35),  # R
                rng.uniform(0.35, 0.68),  # G
                rng.uniform(0.08, 0.25),  # B
            ],
            dtype=np.float32,
        )
        cv2.fillPoly(mask, [pts], 255)
        cv2.fillPoly(overlay, [pts], tuple(float(c) for c in leaf_color))

        # Draw subtle darker stem/midrib
        p1 = tuple(np.round(np.array([-length * 0.48, 0.0]) @ rot.T + [cx, cy]).astype(int))
        p2 = tuple(np.round(np.array([length * 0.48, 0.0]) @ rot.T + [cx, cy]).astype(int))
        stem_color = tuple(float(c) for c in (leaf_color * 0.6))
        cv2.line(overlay, p1, p2, stem_color, 1, lineType=cv2.LINE_AA)

    alpha = float(rng.uniform(0.75, 0.98))
    return _alpha_blend(img, overlay, mask, alpha)


def _apply_mud_occluder(
    img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Overlay organic mud/dirt patches with speckled texture."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    overlay = img.copy()

    cx = int(rng.integers(int(w * 0.15), int(w * 0.85)))
    cy = int(rng.integers(int(h * 0.15), int(h * 0.85)))
    num_blobs = int(rng.integers(6, 14))

    base_mud = np.array(
        [
            rng.uniform(0.28, 0.45),  # R
            rng.uniform(0.18, 0.32),  # G
            rng.uniform(0.08, 0.18),  # B
        ],
        dtype=np.float32,
    )

    for _ in range(num_blobs):
        ox = int(np.clip(cx + rng.integers(-w // 5, w // 5 + 1), 2, w - 3))
        oy = int(np.clip(cy + rng.integers(-h // 5, h // 5 + 1), 2, h - 3))
        rx = int(rng.integers(3, max(4, w // 6)))
        ry = int(rng.integers(3, max(4, h // 6)))
        angle = int(rng.integers(0, 180))
        blob_color = np.clip(
            base_mud + rng.uniform(-0.06, 0.06, size=3), 0.0, 1.0
        ).astype(np.float32)
        cv2.ellipse(mask, (ox, oy), (rx, ry), angle, 0, 360, 255, -1)
        cv2.ellipse(
            overlay,
            (ox, oy),
            (rx, ry),
            angle,
            0,
            360,
            tuple(float(c) for c in blob_color),
            -1,
        )

    # Add fine dirt speckle noise inside mask
    noise = rng.normal(0.0, 0.05, size=(h, w, 3)).astype(np.float32)
    overlay = np.clip(overlay + noise, 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    alpha = float(rng.uniform(0.70, 0.95))
    return _alpha_blend(img, overlay, mask, alpha)


def _apply_graffiti_occluder(
    img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Overlay irregular graffiti-like marker/spray strokes."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    overlay = img.copy()

    palette = [
        (0.08, 0.08, 0.08),  # Black marker
        (0.90, 0.12, 0.15),  # Red spray
        (0.10, 0.25, 0.85),  # Blue spray
        (0.92, 0.85, 0.15),  # Yellow spray
        (0.85, 0.20, 0.75),  # Magenta spray
    ]
    color = palette[int(rng.integers(0, len(palette)))]
    num_strokes = int(rng.integers(2, 5))

    for _ in range(num_strokes):
        num_pts = int(rng.integers(4, 8))
        start_x = int(rng.integers(int(w * 0.1), int(w * 0.9)))
        start_y = int(rng.integers(int(h * 0.1), int(h * 0.9)))
        pts = [(start_x, start_y)]
        for _ in range(num_pts - 1):
            nx = int(np.clip(pts[-1][0] + rng.integers(-w // 4, w // 4 + 1), 2, w - 3))
            ny = int(np.clip(pts[-1][1] + rng.integers(-h // 4, h // 4 + 1), 2, h - 3))
            pts.append((nx, ny))
        pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        thickness = int(rng.integers(2, 5))
        cv2.polylines(mask, [pts_arr], False, 255, thickness=thickness, lineType=cv2.LINE_AA)
        cv2.polylines(overlay, [pts_arr], False, color, thickness=thickness, lineType=cv2.LINE_AA)

    alpha = float(rng.uniform(0.70, 0.95))
    return _alpha_blend(img, overlay, mask, alpha)


def _apply_shape_occluder(
    img: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Overlay random opaque or semi-transparent geometric shapes."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    overlay = img.copy()

    shape_kind = rng.choice(["rectangle", "circle", "polygon"])
    color = tuple(float(c) for c in rng.uniform(0.05, 0.95, size=3))

    if shape_kind == "rectangle":
        rw = int(rng.integers(int(w * 0.20), int(w * 0.48)))
        rh = int(rng.integers(int(h * 0.20), int(h * 0.48)))
        x1 = int(rng.integers(0, max(1, w - rw)))
        y1 = int(rng.integers(0, max(1, h - rh)))
        cv2.rectangle(mask, (x1, y1), (x1 + rw, y1 + rh), 255, -1)
        cv2.rectangle(overlay, (x1, y1), (x1 + rw, y1 + rh), color, -1)
    elif shape_kind == "circle":
        radius = int(rng.integers(int(w * 0.14), int(w * 0.26)))
        cx = int(rng.integers(radius, max(radius + 1, w - radius)))
        cy = int(rng.integers(radius, max(radius + 1, h - radius)))
        cv2.circle(mask, (cx, cy), radius, 255, -1)
        cv2.circle(overlay, (cx, cy), radius, color, -1)
    else:
        cx = int(rng.integers(int(w * 0.25), int(w * 0.75)))
        cy = int(rng.integers(int(h * 0.25), int(h * 0.75)))
        n_verts = int(rng.integers(3, 6))
        angles = np.sort(rng.uniform(0, 2 * np.pi, size=n_verts))
        radii = rng.uniform(w * 0.15, w * 0.30, size=n_verts)
        pts = np.column_stack(
            [
                np.clip(cx + radii * np.cos(angles), 0, w - 1),
                np.clip(cy + radii * np.sin(angles), 0, h - 1),
            ]
        ).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        cv2.fillPoly(overlay, [pts], color)

    alpha = float(rng.uniform(0.45, 0.98))
    return _alpha_blend(img, overlay, mask, alpha)


def apply_synthetic_occlusion(
    image: np.ndarray,
    occluder_type: str | None = None,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, str]:
    """
    Apply a single synthetic occluder to a normalized [0, 1] RGB image.

    Returns (occluded_image, occluder_type_used).
    """
    if rng is None:
        rng = np.random.default_rng()

    chosen = occluder_type if occluder_type in OCCLUDER_TYPES else str(rng.choice(OCCLUDER_TYPES))

    if chosen == "leaf":
        occluded = _apply_leaf_occluder(image, rng)
    elif chosen == "mud":
        occluded = _apply_mud_occluder(image, rng)
    elif chosen == "graffiti":
        occluded = _apply_graffiti_occluder(image, rng)
    else:
        occluded = _apply_shape_occluder(image, rng)

    return occluded, chosen


def generate_occluded_dataset(
    images: np.ndarray,
    class_labels: np.ndarray,
    occlusion_fraction: float = 0.5,
    seed: int = 42,
    apply_random_augmentation: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Create a balanced dataset with both unoccluded (0) and occluded (1) images.

    Guarantees exact correspondence between applied occlusion and binary labels:
    label == 1 if and only if a synthetic occluder was applied.
    """
    rng = np.random.default_rng(seed)
    n_samples = len(images)
    n_occluded = int(round(n_samples * occlusion_fraction))

    occlusion_labels = np.zeros(n_samples, dtype=np.int32)
    occluded_indices = rng.choice(n_samples, size=n_occluded, replace=False)
    occlusion_labels[occluded_indices] = 1

    out_images = images.copy()
    occluder_names: List[str] = ["none"] * n_samples

    for idx in range(n_samples):
        img = out_images[idx]
        if apply_random_augmentation:
            # Mild photometric jitter (brightness/contrast) preserving sign readability
            alpha_c = float(rng.uniform(0.90, 1.10))
            beta_b = float(rng.uniform(-0.05, 0.05))
            img = np.clip(img * alpha_c + beta_b, 0.0, 1.0).astype(np.float32)

        if occlusion_labels[idx] == 1:
            occ_type = str(OCCLUDER_TYPES[idx % len(OCCLUDER_TYPES)])
            img, used = apply_synthetic_occlusion(img, occluder_type=occ_type, rng=rng)
            occluder_names[idx] = used

        out_images[idx] = img

    return out_images, class_labels.copy(), occlusion_labels, occluder_names
