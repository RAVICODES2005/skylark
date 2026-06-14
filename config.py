"""
Centralized configuration for GCP Pose Estimation project.

All paths, hyperparameters, and training settings are defined here
to ensure consistency across the entire pipeline.
"""

import os
import torch

# =============================================================================
# Data Paths
# =============================================================================
DATA_DIR: str = "d:/skylark/data"
TRAIN_DIR: str = os.path.join(DATA_DIR, "train_dataset")
TEST_DIR: str = os.path.join(DATA_DIR, "test_dataset")
ANNOTATIONS_FILE: str = os.path.join(TRAIN_DIR, "gcp_marks.json")

# =============================================================================
# Output Paths
# =============================================================================
OUTPUT_DIR: str = "d:/skylark/outputs"
CHECKPOINT_DIR: str = os.path.join(OUTPUT_DIR, "checkpoints")
EDA_DIR: str = os.path.join(OUTPUT_DIR, "eda")
LOG_DIR: str = os.path.join(OUTPUT_DIR, "logs")

# =============================================================================
# Image & Heatmap Settings
# =============================================================================
IMG_SIZE: int = 256          # Input image spatial size (IMG_SIZE x IMG_SIZE)
HEATMAP_SIZE: int = 64       # Heatmap output spatial size (HEATMAP_SIZE x HEATMAP_SIZE)
SIGMA: float = 2.0           # Gaussian sigma for heatmap generation

# =============================================================================
# Classification Settings
# =============================================================================
NUM_CLASSES: int = 3
CLASS_NAMES: list[str] = ["Cross", "Square", "L-Shape"]

# =============================================================================
# DataLoader Settings
# =============================================================================
BATCH_SIZE: int = 16
NUM_WORKERS: int = 4

# =============================================================================
# Optimizer & Scheduler Settings
# =============================================================================
LR: float = 1e-3
WEIGHT_DECAY: float = 1e-4

# =============================================================================
# Training Settings
# =============================================================================
EPOCHS: int = 15
PATIENCE: int = 5            # Early stopping patience (epochs without improvement)

# =============================================================================
# Device & Reproducibility
# =============================================================================
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
SEED: int = 42

# =============================================================================
# Data Splitting
# =============================================================================
VAL_SPLIT: float = 0.2       # Fraction of training data used for validation

# =============================================================================
# Model Architecture
# =============================================================================
BACKBONE: str = "efficientnet_b3"

# =============================================================================
# Loss Weights
# =============================================================================
LAMBDA_KP: float = 1.0       # Keypoint / heatmap loss weight
LAMBDA_CLS: float = 0.5      # Classification loss weight

# =============================================================================
# Create output directories
# =============================================================================
for _dir in [OUTPUT_DIR, CHECKPOINT_DIR, EDA_DIR, LOG_DIR]:
    os.makedirs(_dir, exist_ok=True)
