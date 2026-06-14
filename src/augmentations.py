"""
Data augmentation pipelines for GCP Pose Estimation.

Uses albumentations with keypoint-aware transforms so that spatial
augmentations (flip, rotate, shift-scale-rotate) correctly transform
the GCP keypoint coordinates along with the image.
"""

import albumentations as A


def get_train_transforms(img_size: int = 256) -> A.Compose:
    """Build the training augmentation pipeline.

    Includes spatial augmentations (flips, rotation, shift-scale-rotate)
    and photometric augmentations (brightness/contrast, HSV, noise, blur,
    CLAHE), followed by resize and ImageNet normalization.

    All spatial transforms automatically adjust keypoint coordinates
    thanks to ``KeypointParams(format='xy', remove_invisible=False)``.

    Args:
        img_size: Target square image size in pixels (default 256).

    Returns:
        An ``albumentations.Compose`` pipeline configured for keypoints.
    """
    return A.Compose(
        [
            # --- Spatial augmentations ---
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5,
            ),
            # --- Photometric augmentations ---
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=0.3,
            ),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.CLAHE(p=0.2),
            # --- Resize + Normalize ---
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ],
        keypoint_params=A.KeypointParams(
            format="xy",
            remove_invisible=False,
        ),
    )


def get_val_transforms(img_size: int = 256) -> A.Compose:
    """Build the validation / inference augmentation pipeline.

    Only resizes and normalizes — no stochastic augmentations — so that
    evaluation metrics are deterministic.

    Args:
        img_size: Target square image size in pixels (default 256).

    Returns:
        An ``albumentations.Compose`` pipeline configured for keypoints.
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ],
        keypoint_params=A.KeypointParams(
            format="xy",
            remove_invisible=False,
        ),
    )
