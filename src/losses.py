"""Loss functions for GCP keypoint localisation and shape classification.

Includes:
    - KeypointLoss: Focal-style heatmap loss (CenterNet / CornerNet formulation).
    - ClassificationLoss: Optionally weighted cross-entropy loss.
    - CombinedLoss: Weighted combination of both losses.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class KeypointLoss(nn.Module):
    """Focal-style heatmap loss inspired by CenterNet / CornerNet.

    For **positive** locations (``gt == 1``):
        ``-(1 - pred)^alpha * log(pred)``

    For **negative** locations (``gt < 1``):
        ``-(1 - gt)^beta * pred^alpha * log(1 - pred)``

    The total loss is normalised by the number of positive locations ``N``.

    Args:
        alpha: Focusing exponent for easy/hard example weighting (default 2).
        beta: Penalty-reduction exponent based on distance from peak (default 4).

    Reference:
        Law & Deng, *CornerNet: Detecting Objects as Paired Keypoints*, 2018.
    """

    def __init__(self, alpha: float = 2.0, beta: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Compute focal heatmap loss."""
        pred = pred.float()
        gt = gt.float()
        # Numerical stability: clamp predictions away from 0 and 1
        eps = 1e-4
        pred = pred.clamp(min=eps, max=1.0 - eps)

        # Masks
        pos_mask = gt.eq(1).float()          # exactly at peak
        neg_mask = gt.lt(1).float()          # everywhere else

        # Positive loss: -(1 - pred)^alpha * log(pred)
        pos_loss = -torch.pow(1.0 - pred, self.alpha) * torch.log(pred) * pos_mask

        # Negative loss: -(1 - gt)^beta * pred^alpha * log(1 - pred)
        neg_loss = (
            -torch.pow(1.0 - gt, self.beta)
            * torch.pow(pred, self.alpha)
            * torch.log(1.0 - pred)
            * neg_mask
        )

        # Normalise by number of positive locations (at least 1 to avoid div-by-zero)
        num_pos = pos_mask.sum().clamp(min=1.0)
        loss = (pos_loss.sum() + neg_loss.sum()) / num_pos

        return loss


class ClassificationLoss(nn.Module):
    """Weighted cross-entropy loss for shape classification.

    Args:
        class_weights: Optional 1-D tensor of per-class weights.  If ``None``,
            uniform weighting is used.
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        # Store weights as a buffer so they move with .to(device) automatically
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute weighted cross-entropy loss.

        Args:
            logits:  Raw class logits ``(B, C)``.
            targets: Ground-truth class indices ``(B,)`` (dtype long).

        Returns:
            Scalar loss value.
        """
        return F.cross_entropy(logits, targets, weight=self.class_weights)


class CombinedLoss(nn.Module):
    """Weighted combination of keypoint and classification losses.

    ``total = lambda_kp * keypoint_loss + lambda_cls * classification_loss``

    Args:
        lambda_kp:  Weight for the keypoint (heatmap) loss.
        lambda_cls: Weight for the classification loss.
        class_weights: Optional per-class weights forwarded to
            :class:`ClassificationLoss`.
    """

    def __init__(
        self,
        lambda_kp: float = 1.0,
        lambda_cls: float = 0.5,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.lambda_kp = lambda_kp
        self.lambda_cls = lambda_cls

        self.keypoint_loss = KeypointLoss()
        self.classification_loss = ClassificationLoss(class_weights=class_weights)

    def forward(
        self,
        pred_heatmap: torch.Tensor,
        pred_logits: torch.Tensor,
        gt_heatmap: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined loss.

        Args:
            pred_heatmap: ``(B, H, W)`` predicted heatmap.
            pred_logits:  ``(B, C)`` predicted class logits.
            gt_heatmap:   ``(B, H, W)`` ground-truth heatmap.
            gt_labels:    ``(B,)`` ground-truth class indices.

        Returns:
            Dictionary with keys ``'total'``, ``'keypoint'``, and
            ``'classification'``, each mapping to a scalar loss tensor.
        """
        kp_loss = self.keypoint_loss(pred_heatmap, gt_heatmap)
        cls_loss = self.classification_loss(pred_logits, gt_labels)

        total_loss = self.lambda_kp * kp_loss + self.lambda_cls * cls_loss

        return {
            "total": total_loss,
            "keypoint": kp_loss,
            "classification": cls_loss,
        }
