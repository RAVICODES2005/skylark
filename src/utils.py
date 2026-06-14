"""
Utility functions for GCP Pose Estimation.

Provides helpers for reproducibility, heatmap generation/decoding,
evaluation metrics, visualization, and training bookkeeping.
"""

from __future__ import annotations

import os
import random
from typing import Any, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)


# ============================================================================
# Reproducibility
# ============================================================================

def set_seed(seed: int) -> None:
    """Set random seed across all libraries for reproducibility.

    Seeds Python's ``random``, NumPy, PyTorch CPU & CUDA generators, and
    configures cuDNN for deterministic behaviour.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ============================================================================
# Heatmap Generation & Decoding
# ============================================================================

def generate_gaussian_heatmap(
    center_x: float,
    center_y: float,
    heatmap_size: int,
    sigma: float,
) -> np.ndarray:
    """Generate a 2D Gaussian heatmap centred at ``(center_x, center_y)``.

    The heatmap is normalised so that the peak value is 1.0 when the centre
    lies within the spatial extent.  When the centre is near or beyond the
    border the Gaussian is still evaluated correctly (values simply taper
    towards zero at the edges).

    Args:
        center_x: Horizontal centre coordinate (in heatmap pixel space).
        center_y: Vertical centre coordinate (in heatmap pixel space).
        heatmap_size: Spatial dimension of the square output heatmap.
        sigma: Standard deviation of the Gaussian kernel.

    Returns:
        Numpy array of shape ``(heatmap_size, heatmap_size)`` with dtype
        ``float32``, values in ``[0, 1]``.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    x = np.arange(0, heatmap_size, dtype=np.float32)
    y = np.arange(0, heatmap_size, dtype=np.float32)
    # xs: (heatmap_size,) along columns, ys: (heatmap_size,) along rows
    xs, ys = np.meshgrid(x, y)

    heatmap = np.exp(
        -((xs - center_x) ** 2 + (ys - center_y) ** 2) / (2.0 * sigma ** 2)
    )

    # Clamp tiny values to exactly zero for cleanliness
    heatmap[heatmap < 1e-6] = 0.0

    return heatmap.astype(np.float32)


def decode_heatmap(heatmap: np.ndarray | torch.Tensor) -> tuple[float, float]:
    """Decode a single-channel heatmap to ``(x, y)`` coordinates.

    Finds the argmax location and then applies **sub-pixel refinement** via
    a second-order Taylor expansion on the immediate neighbours of the peak.

    Args:
        heatmap: 2-D array/tensor of shape ``(H, W)`` representing an
            activation map (e.g. predicted keypoint heatmap).

    Returns:
        Tuple ``(x, y)`` — the refined peak coordinates in heatmap pixel
        space.  ``x`` corresponds to the column (width) axis and ``y`` to
        the row (height) axis.
    """
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()

    heatmap = heatmap.astype(np.float64)
    H, W = heatmap.shape

    # --- argmax location ---
    flat_idx = int(np.argmax(heatmap))
    peak_y, peak_x = divmod(flat_idx, W)

    # --- sub-pixel refinement (Taylor expansion) ---
    # Only refine when the peak is not on the border (we need neighbours).
    refined_x = float(peak_x)
    refined_y = float(peak_y)

    if 1 <= peak_x <= W - 2:
        dx = 0.5 * (heatmap[peak_y, peak_x + 1] - heatmap[peak_y, peak_x - 1])
        dxx = (
            heatmap[peak_y, peak_x + 1]
            - 2.0 * heatmap[peak_y, peak_x]
            + heatmap[peak_y, peak_x - 1]
        )
        if abs(dxx) > 1e-6:
            refined_x -= dx / dxx

    if 1 <= peak_y <= H - 2:
        dy = 0.5 * (heatmap[peak_y + 1, peak_x] - heatmap[peak_y - 1, peak_x])
        dyy = (
            heatmap[peak_y + 1, peak_x]
            - 2.0 * heatmap[peak_y, peak_x]
            + heatmap[peak_y - 1, peak_x]
        )
        if abs(dyy) > 1e-6:
            refined_y -= dy / dyy

    # Clamp to valid range
    refined_x = float(np.clip(refined_x, 0, W - 1))
    refined_y = float(np.clip(refined_y, 0, H - 1))

    return refined_x, refined_y


# ============================================================================
# Evaluation Metrics
# ============================================================================

def compute_pck(
    pred_coords: np.ndarray,
    gt_coords: np.ndarray,
    thresholds: Sequence[float] = (10, 25, 50),
) -> dict[str, float]:
    """Compute Percentage of Correct Keypoints (PCK) at given thresholds.

    A predicted keypoint is considered *correct* if its Euclidean distance
    to the ground-truth keypoint is within the threshold (in pixels).

    Args:
        pred_coords: Predicted keypoint locations, shape ``(N, 2)``.
        gt_coords: Ground-truth keypoint locations, shape ``(N, 2)``.
        thresholds: Pixel-distance thresholds at which to evaluate.

    Returns:
        Dictionary mapping ``"PCK@{t}"`` to the percentage (0–100) of
        correct keypoints at each threshold *t*.
    """
    if pred_coords.shape != gt_coords.shape:
        raise ValueError(
            f"Shape mismatch: pred {pred_coords.shape} vs gt {gt_coords.shape}"
        )

    distances = np.linalg.norm(pred_coords - gt_coords, axis=1)  # (N,)
    n = len(distances)

    results: dict[str, float] = {}
    for t in thresholds:
        correct = float(np.sum(distances <= t))
        pck = (correct / n) * 100.0 if n > 0 else 0.0
        results[f"PCK@{t}"] = round(pck, 2)

    return results


def compute_metrics(
    pred_classes: np.ndarray | Sequence[int],
    gt_classes: np.ndarray | Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute classification metrics.

    Args:
        pred_classes: Predicted class indices, shape ``(N,)``.
        gt_classes: Ground-truth class indices, shape ``(N,)``.
        class_names: Human-readable names for each class index.

    Returns:
        Dictionary containing:
        - ``accuracy``: Overall accuracy (0–1).
        - ``macro_f1``: Macro-averaged F1 score.
        - ``per_class_f1``: Dict mapping class name → F1.
        - ``confusion_matrix``: ``(C, C)`` numpy confusion matrix.
    """
    pred_classes = np.asarray(pred_classes)
    gt_classes = np.asarray(gt_classes)

    acc = accuracy_score(gt_classes, pred_classes)
    macro_f1 = f1_score(gt_classes, pred_classes, average="macro", zero_division=0)
    per_class = f1_score(
        gt_classes,
        pred_classes,
        average=None,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    cm = confusion_matrix(
        gt_classes, pred_classes, labels=list(range(len(class_names)))
    )

    per_class_f1: dict[str, float] = {
        name: round(float(f), 4) for name, f in zip(class_names, per_class)
    }

    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }


# ============================================================================
# Visualisation
# ============================================================================

def visualize_predictions(
    image: np.ndarray,
    pred_coord: tuple[float, float],
    gt_coord: tuple[float, float],
    pred_class: str,
    gt_class: str,
    save_path: Optional[str] = None,
) -> None:
    """Overlay predicted and ground-truth markers on an image.

    Prediction is shown as a **red** circle; ground-truth as a **green**
    circle.  A legend and title summarise the classification result.

    Args:
        image: Input image as a numpy array (H, W, 3) in RGB order or
            (H, W) for greyscale.
        pred_coord: ``(x, y)`` predicted keypoint location in pixel space.
        gt_coord: ``(x, y)`` ground-truth keypoint location in pixel space.
        pred_class: Predicted class name string.
        gt_class: Ground-truth class name string.
        save_path: If provided, save the figure to this path instead of
            displaying it interactively.
    """
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))

    cmap = "gray" if image.ndim == 2 else None
    ax.imshow(image, cmap=cmap)

    # Ground-truth marker (green)
    ax.plot(
        gt_coord[0],
        gt_coord[1],
        "o",
        markersize=12,
        markeredgewidth=2,
        markeredgecolor="lime",
        markerfacecolor="none",
        label=f"GT: {gt_class}",
    )

    # Prediction marker (red)
    ax.plot(
        pred_coord[0],
        pred_coord[1],
        "o",
        markersize=12,
        markeredgewidth=2,
        markeredgecolor="red",
        markerfacecolor="none",
        label=f"Pred: {pred_class}",
    )

    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_title(f"GT: {gt_class}  |  Pred: {pred_class}", fontsize=11)
    ax.axis("off")

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ============================================================================
# Training Helpers
# ============================================================================

class AverageMeter:
    """Track a running average of a scalar quantity.

    Attributes:
        val: Most recent value.
        avg: Running mean.
        sum: Running sum.
        count: Number of values accumulated.

    Example::

        loss_meter = AverageMeter()
        for batch_loss in epoch_losses:
            loss_meter.update(batch_loss, n=batch_size)
        print(f"Epoch loss: {loss_meter.avg:.4f}")
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all statistics to zero."""
        self.val: float = 0.0
        self.avg: float = 0.0
        self.sum: float = 0.0
        self.count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        """Record a new value.

        Args:
            val: The value to record.
            n: The number of items this value represents (e.g. batch size).
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0

    def __repr__(self) -> str:
        return (
            f"AverageMeter(val={self.val:.4f}, avg={self.avg:.4f}, "
            f"sum={self.sum:.4f}, count={self.count})"
        )
