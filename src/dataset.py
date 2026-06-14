"""
PyTorch Dataset for GCP (Ground Control Point) Pose Estimation.

Provides ``GCPDataset`` — a map-style dataset that loads drone images,
applies albumentations transforms (with keypoint support), generates
Gaussian heatmaps for keypoint localisation, and encodes the GCP shape
as a classification label.

Also provides ``prepare_datasets`` which reads the curated annotation
JSON, validates that images exist on disk, and produces stratified
train / val annotation dicts ready for ``GCPDataset``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

SHAPE_TO_INDEX: Dict[str, int] = {
    "Cross": 0,
    "Square": 1,
    "L-Shape": 2,
}

NUM_CLASSES: int = len(SHAPE_TO_INDEX)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _generate_gaussian_heatmap(
    heatmap_h: int,
    heatmap_w: int,
    center_x: float,
    center_y: float,
    sigma: float,
) -> np.ndarray:
    """Generate a 2-D Gaussian heatmap centred on (center_x, center_y).

    Args:
        heatmap_h: Height of the heatmap grid.
        heatmap_w: Width of the heatmap grid.
        center_x: X-coordinate of the Gaussian centre (in heatmap coords).
        center_y: Y-coordinate of the Gaussian centre (in heatmap coords).
        sigma: Standard deviation of the Gaussian.

    Returns:
        A ``(heatmap_h, heatmap_w)`` float32 ndarray with values in [0, 1].
    """
    x = np.arange(0, heatmap_w, dtype=np.float32)
    y = np.arange(0, heatmap_h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    heatmap = np.exp(
        -((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2.0 * sigma ** 2)
    )
    return heatmap.astype(np.float32)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class GCPDataset(Dataset):
    """Map-style dataset for GCP keypoint + shape estimation.

    Each sample yields an image tensor, a Gaussian heatmap for the GCP
    keypoint, a shape class index, and auxiliary metadata useful for
    evaluation and visualisation.

    Args:
        data_dir: Root directory that contains the image files.
        annotations_dict: Mapping from relative image paths to annotation
            dicts of the form ``{"mark": {"x": ..., "y": ...},
            "verified_shape": "Cross"|"Square"|"L-Shaped"}``.
        transform: An ``albumentations.Compose`` pipeline (with keypoint
            support).  If *None*, raw images are returned as-is.
        img_size: Target image size after transform (used for coordinate
            scaling when building the heatmap).
        heatmap_size: Spatial resolution of the output heatmap.
        sigma: Standard deviation of the Gaussian blob in heatmap coords.
    """

    def __init__(
        self,
        data_dir: str,
        annotations_dict: Dict[str, Dict[str, Any]],
        transform: Optional[Any] = None,
        img_size: int = 256,
        heatmap_size: int = 64,
        sigma: float = 2.0,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.img_size = img_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma

        # Build a flat list of (relative_path, annotation) tuples
        self.samples: List[Tuple[str, Dict[str, Any]]] = [
            (rel_path, ann) for rel_path, ann in annotations_dict.items()
        ]

        logger.info(
            "GCPDataset initialised with %d samples from %s",
            len(self.samples),
            self.data_dir,
        )

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rel_path, annotation = self.samples[idx]

        # ---- 1. Load image (BGR → RGB) ---------------------------------- #
        abs_path = str(self.data_dir / rel_path)
        image = cv2.imread(abs_path)
        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {abs_path}"
            )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # ---- 2. Original dimensions ------------------------------------- #
        orig_h, orig_w = image.shape[:2]

        # ---- 3. Keypoint & shape label ---------------------------------- #
        kp_x = float(annotation["mark"]["x"])
        kp_y = float(annotation["mark"]["y"])
        shape_str = annotation.get("verified_shape", "Cross")

        # ---- 4. Clip keypoint to image bounds ---------------------------- #
        kp_x = float(np.clip(kp_x, 0.0, orig_w - 1))
        kp_y = float(np.clip(kp_y, 0.0, orig_h - 1))

        original_kp = [kp_x, kp_y]

        # ---- 5. Apply augmentations (keypoints in original coords) ------- #
        if self.transform is not None:
            transformed = self.transform(
                image=image,
                keypoints=[(kp_x, kp_y)],
            )
            image = transformed["image"]
            keypoints_out = transformed["keypoints"]
        else:
            # No transform — manually resize for consistent output shape
            image = cv2.resize(image, (self.img_size, self.img_size))
            scale_x = self.img_size / orig_w
            scale_y = self.img_size / orig_h
            keypoints_out = [(kp_x * scale_x, kp_y * scale_y)]

        # ---- 6. Recover transformed keypoint ----------------------------- #
        if len(keypoints_out) > 0:
            kp_x_t, kp_y_t = keypoints_out[0]
        else:
            # Keypoint was removed by augmentation — fall back to centre
            logger.warning(
                "Keypoint removed by augmentation for %s; using image centre.",
                rel_path,
            )
            kp_x_t = self.img_size / 2.0
            kp_y_t = self.img_size / 2.0

        # Clamp to valid range after augmentation
        kp_x_t = float(np.clip(kp_x_t, 0.0, self.img_size - 1))
        kp_y_t = float(np.clip(kp_y_t, 0.0, self.img_size - 1))

        # ---- 7. Image HWC → CHW tensor ---------------------------------- #
        if image.ndim == 3:
            image_tensor = torch.from_numpy(
                image.transpose(2, 0, 1).astype(np.float32)
            )
        else:
            # Grayscale edge-case
            image_tensor = torch.from_numpy(
                image[np.newaxis, ...].astype(np.float32)
            )

        # ---- 8. Gaussian heatmap ---------------------------------------- #
        hm_x = kp_x_t * (self.heatmap_size / self.img_size)
        hm_y = kp_y_t * (self.heatmap_size / self.img_size)

        heatmap = _generate_gaussian_heatmap(
            self.heatmap_size,
            self.heatmap_size,
            hm_x,
            hm_y,
            self.sigma,
        )
        heatmap_tensor = torch.from_numpy(heatmap)

        # ---- 9. Shape → class index ------------------------------------- #
        class_label = SHAPE_TO_INDEX.get(shape_str, 0)
        if shape_str not in SHAPE_TO_INDEX:
            logger.warning(
                "Unknown shape '%s' for %s — defaulting to class 0 (Cross).",
                shape_str,
                rel_path,
            )

        # ---- 10. Assemble return dict ----------------------------------- #
        return {
            "image": image_tensor,                                # (C, H, W)
            "heatmap": heatmap_tensor,                            # (hm, hm)
            "class_label": class_label,                           # int
            "keypoint": torch.tensor(                             # (2,)
                [kp_x_t, kp_y_t], dtype=torch.float32
            ),
            "original_keypoint": torch.tensor(                    # (2,)
                original_kp, dtype=torch.float32
            ),
            "scale_x": float(self.img_size / orig_w),
            "scale_y": float(self.img_size / orig_h),
            "image_path": rel_path,
        }


# --------------------------------------------------------------------------- #
# Dataset preparation
# --------------------------------------------------------------------------- #


def prepare_datasets(
    train_dir: str,
    annotations_file: str,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load annotations, validate images, and produce stratified splits.

    Args:
        train_dir: Root directory containing training images.
        annotations_file: Path to the curated GCP marks JSON file
            (e.g. ``curated_gcp_marks.json``).
        val_split: Fraction of data to use for validation (default 0.2).
        seed: Random seed for reproducibility.

    Returns:
        A 2-tuple ``(train_annotations_dict, val_annotations_dict)`` where
        each dict maps relative image paths to their annotation dicts.

    Raises:
        FileNotFoundError: If *annotations_file* does not exist.
        ValueError: If no valid samples remain after filtering.
    """
    ann_path = Path(annotations_file)
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"Annotations file not found: {annotations_file}"
        )

    with open(ann_path, "r", encoding="utf-8") as f:
        all_annotations: Dict[str, Dict[str, Any]] = json.load(f)

    logger.info(
        "Loaded %d annotations from %s", len(all_annotations), ann_path.name
    )

    # ---- 1. Validate: keep only entries whose images exist on disk ------- #
    train_dir_path = Path(train_dir)
    valid_keys: List[str] = []
    missing_count = 0

    for rel_path in all_annotations:
        abs_path = train_dir_path / rel_path
        if abs_path.is_file():
            valid_keys.append(rel_path)
        else:
            missing_count += 1

    if missing_count > 0:
        logger.warning(
            "Skipped %d annotations whose images were not found in %s",
            missing_count,
            train_dir,
        )

    if len(valid_keys) == 0:
        raise ValueError(
            "No valid image–annotation pairs found. Check train_dir and "
            "annotations_file paths."
        )

    logger.info(
        "Validated %d / %d annotations (images found on disk).",
        len(valid_keys),
        len(all_annotations),
    )

    # ---- 2. Stratified split by shape class ------------------------------ #
    labels = [
        all_annotations[k].get("verified_shape", "Cross") for k in valid_keys
    ]

    train_keys, val_keys = train_test_split(
        valid_keys,
        test_size=val_split,
        random_state=seed,
        stratify=labels,
    )

    train_ann = {k: all_annotations[k] for k in train_keys}
    val_ann = {k: all_annotations[k] for k in val_keys}

    # Log class distributions
    for split_name, split_dict in [("train", train_ann), ("val", val_ann)]:
        shape_counts: Dict[str, int] = {}
        for ann in split_dict.values():
            s = ann.get("verified_shape", "Unknown")
            shape_counts[s] = shape_counts.get(s, 0) + 1
        logger.info(
            "%s split: %d samples — %s",
            split_name,
            len(split_dict),
            shape_counts,
        )

    return train_ann, val_ann
