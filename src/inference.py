"""
Inference script for GCP Pose Estimation model.

Generates predictions.json from the test dataset using a trained model.

Usage:
    python src/inference.py
    python src/inference.py --checkpoint outputs/checkpoints/best_model.pth
    python src/inference.py --test_dir data/test_dataset --output predictions.json
"""

import os
import sys
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.model import GCPModel
from src.utils import decode_heatmap
from src.augmentations import get_val_transforms


def parse_args():
    parser = argparse.ArgumentParser(description='GCP Pose Estimation Inference')
    parser.add_argument('--checkpoint', type=str, 
                        default=os.path.join(config.CHECKPOINT_DIR, 'best_model.pth'),
                        help='Path to model checkpoint')
    parser.add_argument('--test_dir', type=str, default=config.TEST_DIR,
                        help='Path to test dataset directory')
    parser.add_argument('--output', type=str, default='predictions.json',
                        help='Output predictions file path')
    parser.add_argument('--img_size', type=int, default=config.IMG_SIZE)
    parser.add_argument('--heatmap_size', type=int, default=config.HEATMAP_SIZE)
    parser.add_argument('--backbone', type=str, default=config.BACKBONE)
    parser.add_argument('--visualize', action='store_true',
                        help='Save visualization of predictions')
    parser.add_argument('--vis_count', type=int, default=20,
                        help='Number of visualizations to save')
    return parser.parse_args()


def collect_test_images(test_dir: str) -> list:
    """Collect all test image paths (relative to test_dir)."""
    images = []
    for root, dirs, files in os.walk(test_dir):
        for f in sorted(files):
            if f.upper().endswith(('.JPG', '.JPEG', '.PNG')):
                rel_path = os.path.relpath(os.path.join(root, f), test_dir)
                # Normalize path separators to forward slashes
                rel_path = rel_path.replace('\\', '/')
                images.append(rel_path)
    return images


def preprocess_image(image_path: str, transform, img_size: int):
    """Load and preprocess a single image for inference.
    
    Returns:
        image_tensor: (1, C, H, W) tensor
        orig_h, orig_w: original image dimensions
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    
    orig_h, orig_w = img.shape[:2]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply transforms (resize + normalize)
    # We need to pass a dummy keypoint to use the same transform pipeline
    transformed = transform(
        image=img,
        keypoints=[(orig_w / 2, orig_h / 2)],  # dummy center point
    )
    
    image_tensor = transformed['image']
    if not isinstance(image_tensor, torch.Tensor):
        image_tensor = torch.from_numpy(image_tensor.transpose(2, 0, 1)).float()
    
    return image_tensor.unsqueeze(0), orig_h, orig_w


@torch.no_grad()
def run_inference(model, image_tensor, device, img_size, heatmap_size, orig_w, orig_h):
    """Run inference on a single image.
    
    Returns:
        pred_x, pred_y: predicted keypoint in original image coordinates
        pred_class: predicted shape class name
        confidence: prediction confidence
    """
    image_tensor = image_tensor.to(device)
    
    with autocast(enabled=device.type == 'cuda'):
        pred_heatmap, pred_logits = model(image_tensor)
    
    # Decode heatmap
    hm = pred_heatmap[0].cpu().numpy()
    hm_x, hm_y = decode_heatmap(hm)
    
    # Scale from heatmap space to original image coordinates
    # heatmap_space -> img_size_space -> original_space
    scale_hm_to_img = img_size / heatmap_size
    pred_x_img = hm_x * scale_hm_to_img  # in img_size space
    pred_y_img = hm_y * scale_hm_to_img  # in img_size space
    
    # Scale to original image coordinates
    pred_x = pred_x_img * (orig_w / img_size)
    pred_y = pred_y_img * (orig_h / img_size)
    
    # Clip to image bounds
    pred_x = np.clip(pred_x, 0, orig_w - 1)
    pred_y = np.clip(pred_y, 0, orig_h - 1)
    
    # Classification
    probs = torch.softmax(pred_logits[0], dim=0).cpu().numpy()
    pred_class_idx = probs.argmax()
    pred_class = config.CLASS_NAMES[pred_class_idx]
    confidence = float(probs[pred_class_idx])
    
    return float(pred_x), float(pred_y), pred_class, confidence


def visualize_prediction(image_path, pred_x, pred_y, pred_class, confidence, save_path):
    """Save visualization of a single prediction."""
    img = cv2.imread(image_path)
    if img is None:
        return
    
    # Draw prediction marker
    px, py = int(pred_x), int(pred_y)
    marker_size = max(img.shape[0], img.shape[1]) // 30
    
    # Draw crosshair
    cv2.drawMarker(img, (px, py), (0, 0, 255),
                   cv2.MARKER_CROSS, marker_size, 3)
    cv2.circle(img, (px, py), marker_size // 2, (0, 0, 255), 3)
    
    # Add text
    text = f"{pred_class} ({confidence:.2f})"
    font_scale = max(img.shape[0], img.shape[1]) / 1500.0
    thickness = max(1, int(font_scale * 2))
    cv2.putText(img, text, (px + marker_size, py - marker_size),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
    cv2.putText(img, f"({pred_x:.1f}, {pred_y:.1f})", 
                (px + marker_size, py + marker_size),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (0, 0, 255), thickness)
    
    cv2.imwrite(save_path, img)


def main():
    args = parse_args()
    
    print("="*60)
    print("GCP POSE ESTIMATION - INFERENCE")
    print("="*60)
    print(f"\nCheckpoint:  {args.checkpoint}")
    print(f"Test dir:    {args.test_dir}")
    print(f"Output:      {args.output}")
    print(f"Device:      {config.DEVICE}")
    
    device = torch.device(config.DEVICE)
    
    # Check checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"\n❌ Checkpoint not found: {args.checkpoint}")
        print("Please train the model first: python src/train.py")
        return
    
    # Collect test images
    print("\n--- Collecting test images ---")
    test_images = collect_test_images(args.test_dir)
    print(f"Found {len(test_images)} test images")
    
    if not test_images:
        print("No test images found!")
        return
    
    # Load model
    print("\n--- Loading model ---")
    model = GCPModel(
        backbone_name=args.backbone,
        num_classes=config.NUM_CLASSES,
        heatmap_size=args.heatmap_size,
        pretrained=False,  # Don't need pretrained weights, loading from checkpoint
    ).to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    if 'val_metrics' in checkpoint:
        val = checkpoint['val_metrics']
        print(f"Loaded model from epoch {checkpoint.get('epoch', '?')}")
        if 'pck' in val:
            print(f"  Val PCK@25: {val['pck'].get('pck@25', 0):.1f}%")
        if 'f1' in val:
            print(f"  Val F1:     {val['f1']:.3f}")
    
    # Prepare transforms
    transform = get_val_transforms(args.img_size)
    
    # Visualization setup
    vis_dir = None
    if args.visualize:
        vis_dir = os.path.join(config.OUTPUT_DIR, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
    
    # Run inference
    print("\n--- Running inference ---")
    predictions = {}
    vis_count = 0
    
    for rel_path in tqdm(test_images, desc='Inference'):
        full_path = os.path.join(args.test_dir, rel_path)
        
        try:
            image_tensor, orig_h, orig_w = preprocess_image(
                full_path, transform, args.img_size
            )
            
            pred_x, pred_y, pred_class, confidence = run_inference(
                model, image_tensor, device,
                args.img_size, args.heatmap_size,
                orig_w, orig_h
            )
            
            predictions[rel_path] = {
                'mark': {
                    'x': round(pred_x, 1),
                    'y': round(pred_y, 1),
                },
                'verified_shape': pred_class,
            }
            
            # Visualize some predictions
            if vis_dir and vis_count < args.vis_count:
                vis_name = rel_path.replace('/', '_').replace('\\', '_')
                vis_path = os.path.join(vis_dir, vis_name)
                visualize_prediction(full_path, pred_x, pred_y, pred_class, 
                                   confidence, vis_path)
                vis_count += 1
            
        except Exception as e:
            print(f"\n⚠️  Error processing {rel_path}: {e}")
            # Add a default prediction for failed images
            predictions[rel_path] = {
                'mark': {
                    'x': 1024.0,
                    'y': 682.5,
                },
                'verified_shape': 'Cross',
            }
    
    # Save predictions
    output_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                               args.output) if not os.path.isabs(args.output) else args.output
    
    with open(output_path, 'w') as f:
        json.dump(predictions, f, indent=4)
    
    print(f"\n--- Results ---")
    print(f"Predictions saved to: {output_path}")
    print(f"Total predictions: {len(predictions)}")
    
    # Class distribution of predictions
    from collections import Counter
    pred_classes = [v['verified_shape'] for v in predictions.values()]
    class_dist = Counter(pred_classes)
    print(f"\nPredicted class distribution:")
    for cls, count in class_dist.most_common():
        print(f"  {cls}: {count} ({count/len(predictions)*100:.1f}%)")
    
    if vis_dir:
        print(f"\nVisualizations saved to: {vis_dir}")
    
    # Validate JSON format
    print("\n--- Validating output format ---")
    try:
        with open(output_path, 'r') as f:
            loaded = json.load(f)
        
        sample_key = list(loaded.keys())[0]
        sample = loaded[sample_key]
        assert 'mark' in sample, "Missing 'mark' key"
        assert 'x' in sample['mark'], "Missing 'x' in mark"
        assert 'y' in sample['mark'], "Missing 'y' in mark"
        assert 'verified_shape' in sample, "Missing 'verified_shape' key"
        assert sample['verified_shape'] in config.CLASS_NAMES, \
            f"Invalid shape: {sample['verified_shape']}"
        
        print(f"✅ JSON format validated successfully")
        print(f"   Sample entry: {sample_key}")
        print(f"   {json.dumps(sample, indent=2)}")
    except Exception as e:
        print(f"❌ JSON validation failed: {e}")


if __name__ == '__main__':
    main()
