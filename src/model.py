"""Multi-task model for GCP keypoint localization and shape classification.

This module defines a dual-head architecture built on top of a pretrained
EfficientNet-B3 backbone. One head produces a 64x64 heatmap for keypoint
localization, and the other produces class logits for shape classification.
"""

import torch
import torch.nn as nn
import timm


class GCPModel(nn.Module):
    """Multi-task model for GCP keypoint localization and shape classification.

    Architecture:
        - Backbone: EfficientNet-B3 (pretrained on ImageNet), features_only mode
        - Keypoint Head: 3-stage ConvTranspose2d upsampling (8→16→32→64) + 1x1 conv
        - Classification Head: AdaptiveAvgPool2d → FC(256) → FC(num_classes)

    Args:
        backbone_name: Name of the timm backbone model.
        num_classes: Number of shape classes for classification head.
        heatmap_size: Spatial resolution of the output heatmap (default 64).
        pretrained: Whether to load ImageNet-pretrained backbone weights.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b3",
        num_classes: int = 3,
        heatmap_size: int = 64,
        pretrained: bool = True,
    ):
        super().__init__()
        self.heatmap_size = heatmap_size

        # ------------------------------------------------------------------
        # Backbone
        # ------------------------------------------------------------------
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
        )
        # Last feature-map channel count (384 for efficientnet_b3)
        backbone_channels = self.backbone.feature_info.channels()[-1]

        # ------------------------------------------------------------------
        # Keypoint head  (8×8 → 16×16 → 32×32 → 64×64)
        # ------------------------------------------------------------------
        # Three upsample stages, halving channels each time.
        up_channels = [backbone_channels, 256, 128, 64]
        keypoint_layers = []
        for i in range(3):
            keypoint_layers.extend([
                nn.ConvTranspose2d(
                    up_channels[i], up_channels[i + 1],
                    kernel_size=4, stride=2, padding=1, bias=False,
                ),
                nn.BatchNorm2d(up_channels[i + 1]),
                nn.ReLU(inplace=True),
            ])
        # Final 1×1 projection → single-channel heatmap + sigmoid
        keypoint_layers.append(nn.Conv2d(up_channels[-1], 1, kernel_size=1))
        keypoint_layers.append(nn.Sigmoid())
        self.keypoint_head = nn.Sequential(*keypoint_layers)

        # ------------------------------------------------------------------
        # Classification head
        # ------------------------------------------------------------------
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

        # ------------------------------------------------------------------
        # Weight initialisation (upsampling layers only; backbone is pretrained)
        # ------------------------------------------------------------------
        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Kaiming-normal for conv/deconv, ones/zeros for BN, xavier for FC."""
        for module in [self.keypoint_head, self.classification_head]:
            for m in module.modules():
                if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """Run a forward pass through backbone and both heads.

        Args:
            x: Input tensor of shape ``(B, 3, H, W)``.  Nominal size is
               ``256×256``, which produces an 8×8 deepest feature map.

        Returns:
            heatmap: ``(B, 64, 64)`` predicted keypoint heatmap (sigmoid-activated).
            class_logits: ``(B, num_classes)`` raw classification logits.
        """
        # Backbone produces a list of multi-scale feature maps
        features = self.backbone(x)
        feat = features[-1]  # deepest feature map, e.g. (B, 384, 8, 8)

        # Keypoint head → (B, 1, 64, 64) → squeeze to (B, 64, 64)
        heatmap = self.keypoint_head(feat)
        heatmap = heatmap.squeeze(1)

        # Classification head → (B, num_classes)
        class_logits = self.classification_head(feat)

        return heatmap, class_logits
