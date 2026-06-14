# Decision Log: Aerial GCP Pose Estimation

This document outlines the key technical decisions, trade-offs, and architectural choices made during the development of the Ground Control Point (GCP) Pose Estimation pipeline.

## 1. Model Architecture
**Decision:** Multi-Task Dual-Head Architecture with an `EfficientNet-B3` Backbone.
* **Reasoning:** EfficientNet provides a state-of-the-art trade-off between computational efficiency and feature extraction capability. Given the hardware constraint (local training on an RTX 4050 with ~6GB VRAM) and the instruction to prioritize a "fast, solid solution", EfficientNet-B3 was chosen over heavier models like ResNet-50 or ViT. It fits comfortably in memory while processing `256x256` images at a batch size of 16.
* **Dual-Head Design:** A single shared backbone extracts rich spatial features. The network then bifurcates into:
  1. A **Keypoint Head** (using transposed convolutions to upsample features to a `64x64` spatial resolution).
  2. A **Classification Head** (using Global Average Pooling and a dense layer for shape classification).

## 2. Keypoint Localisation Strategy
**Decision:** Heatmap-based regression instead of direct coordinate regression.
* **Reasoning:** Directly predicting `(x, y)` coordinates using fully connected layers discards spatial relationships and is notoriously difficult to train. Instead, the model predicts a 2D spatial heatmap where the target is a 2D Gaussian blob centered exactly at the GCP. This preserves spatial topology and provides significantly higher accuracy for sub-pixel feature tracking.

## 3. Loss Functions
**Decision:** Focal-Style Heatmap Loss & Weighted Cross-Entropy Loss.
* **Keypoint Loss:** We utilized a penalty-reduced Focal Loss (inspired by CenterNet/CornerNet, with $\alpha=2$ and $\beta=4$). This forces the network to focus heavily on hard negative pixels without disproportionately penalizing predictions that are very close to the true center point.
* **Classification Loss:** During Exploratory Data Analysis (EDA), we identified a severe class imbalance (`L-Shape` was overwhelmingly common, while `Cross` was very rare). Standard Cross-Entropy would cause the model to collapse and over-predict `L-Shape`. We implemented Inverse Frequency Class Weighting to penalize misclassifications of rare classes more heavily.
* **Multi-Task Weighting:** We prioritized localization over classification by weighting the combined loss: $Loss_{total} = 1.0 \times Loss_{kp} + 0.5 \times Loss_{cls}$.

## 4. Data Processing & Augmentation
**Decision:** Extensive spatial and photometric augmentations using `Albumentations`.
* **Reasoning:** Aerial drone images suffer from extreme variations in lighting, sun glare, altitude, and rotation. We applied Random Rotations, Flips, Brightness/Contrast shifts, and CLAHE (Contrast Limited Adaptive Histogram Equalization). 
* **Keypoint Tracking:** The `albumentations` pipeline natively supported `KeypointParams`, ensuring that whenever an image was rotated or shifted, the `(x, y)` ground truth labels were perfectly transformed in tandem.

## 5. Sub-Pixel Refinement during Inference
**Decision:** Taylor expansion on the predicted heatmap peak.
* **Reasoning:** Since the network outputs a `64x64` heatmap for a `256x256` image, simply taking the `argmax` (the highest pixel value) would result in quantized, blocky coordinate predictions. To achieve exact, continuous coordinates required for GCP mapping, we implemented a sub-pixel refinement algorithm that looks at the gradients of the immediate neighboring pixels to calculate the exact fractional coordinate of the peak before scaling it back to the original image dimensions.

## 6. Training Optimizations
**Decision:** Mixed Precision Training (FP16) & Early Stopping.
* **Reasoning:** To meet the "fast solution" requirement, the model utilized `torch.amp.autocast` to perform forward passes in 16-bit precision. This drastically reduced GPU memory footprint and sped up training time.
* **Early Stopping:** The model was set to train for 15 epochs but utilized an early stopping patience of 5 epochs monitored against a combined metric (Validation F1 Score + PCK@25). It successfully converged and stopped early at epoch 10 with an outstanding validation accuracy of ~96.2%, preventing overfitting.
