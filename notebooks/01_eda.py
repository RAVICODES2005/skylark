"""
Exploratory Data Analysis for GCP Pose Estimation Dataset.

This script analyzes the training dataset to understand:
- Dataset size and structure
- Class distribution (Cross, Square, L-Shaped)
- Keypoint coordinate distributions
- Image properties (size, aspect ratio)
- Potential data quality issues

Usage:
    python notebooks/01_eda.py
"""

import os
import sys
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAIN_DIR, ANNOTATIONS_FILE, EDA_DIR

os.makedirs(EDA_DIR, exist_ok=True)


def load_annotations(annotations_file: str) -> dict:
    """Load and return annotations from JSON file."""
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    print(f"Loaded {len(annotations)} annotations from {annotations_file}")
    return annotations


def analyze_basic_stats(annotations: dict, train_dir: str):
    """Analyze basic dataset statistics."""
    print("\n" + "="*60)
    print("BASIC DATASET STATISTICS")
    print("="*60)
    
    total = len(annotations)
    print(f"Total annotated samples: {total}")
    
    # Check which images actually exist
    existing = 0
    missing = []
    for rel_path in annotations:
        full_path = os.path.join(train_dir, rel_path)
        if os.path.exists(full_path):
            existing += 1
        else:
            missing.append(rel_path)
    
    print(f"Images found on disk: {existing}/{total}")
    if missing:
        print(f"Missing images ({len(missing)}):")
        for m in missing[:10]:
            print(f"  - {m}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
    
    return missing


def analyze_class_distribution(annotations: dict):
    """Analyze shape class distribution."""
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION")
    print("="*60)
    
    shapes = [v['verified_shape'] for v in annotations.values()]
    shape_counts = Counter(shapes)
    
    print(f"\nShape classes found: {list(shape_counts.keys())}")
    for shape, count in shape_counts.most_common():
        pct = count / len(shapes) * 100
        print(f"  {shape:15s}: {count:5d} ({pct:.1f}%)")
    
    # Plot class distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    classes = list(shape_counts.keys())
    counts = [shape_counts[c] for c in classes]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax.bar(classes, counts, color=colors[:len(classes)], edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Shape Class', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('GCP Shape Class Distribution', fontsize=14, fontweight='bold')
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                str(count), ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'class_distribution.png'), dpi=150)
    plt.close()
    print(f"\nSaved class distribution plot to {EDA_DIR}/class_distribution.png")
    
    return shape_counts


def analyze_keypoint_distribution(annotations: dict):
    """Analyze keypoint coordinate distributions."""
    print("\n" + "="*60)
    print("KEYPOINT COORDINATE DISTRIBUTION")
    print("="*60)
    
    x_coords = []
    y_coords = []
    
    for v in annotations.values():
        x_coords.append(v['mark']['x'])
        y_coords.append(v['mark']['y'])
    
    x_coords = np.array(x_coords)
    y_coords = np.array(y_coords)
    
    print(f"\nX coordinates:")
    print(f"  Range: [{x_coords.min():.1f}, {x_coords.max():.1f}]")
    print(f"  Mean:  {x_coords.mean():.1f} ± {x_coords.std():.1f}")
    print(f"  Median: {np.median(x_coords):.1f}")
    
    print(f"\nY coordinates:")
    print(f"  Range: [{y_coords.min():.1f}, {y_coords.max():.1f}]")
    print(f"  Mean:  {y_coords.mean():.1f} ± {y_coords.std():.1f}")
    print(f"  Median: {np.median(y_coords):.1f}")
    
    # Check for outliers
    x_out = np.sum((x_coords < 0) | (x_coords > 2048))
    y_out = np.sum((y_coords < 0) | (y_coords > 1365))
    if x_out > 0 or y_out > 0:
        print(f"\n⚠️  Outlier coordinates: {x_out} x-coords, {y_out} y-coords outside [0,2048]x[0,1365]")
    
    # Plot coordinate distributions
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # X distribution
    axes[0].hist(x_coords, bins=50, color='#FF6B6B', edgecolor='black', linewidth=0.5, alpha=0.8)
    axes[0].set_xlabel('X Coordinate (pixels)', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('X Coordinate Distribution', fontsize=12, fontweight='bold')
    axes[0].axvline(x=1024, color='blue', linestyle='--', alpha=0.5, label='Image center')
    axes[0].legend()
    
    # Y distribution
    axes[1].hist(y_coords, bins=50, color='#4ECDC4', edgecolor='black', linewidth=0.5, alpha=0.8)
    axes[1].set_xlabel('Y Coordinate (pixels)', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_title('Y Coordinate Distribution', fontsize=12, fontweight='bold')
    axes[1].axvline(x=682.5, color='blue', linestyle='--', alpha=0.5, label='Image center')
    axes[1].legend()
    
    # 2D scatter
    shapes = [v['verified_shape'] for v in annotations.values()]
    shape_colors = {'Cross': '#FF6B6B', 'Square': '#4ECDC4', 'L-Shaped': '#45B7D1'}
    for shape in set(shapes):
        mask = [s == shape for s in shapes]
        axes[2].scatter(x_coords[mask], y_coords[mask], alpha=0.5, s=10, 
                       color=shape_colors.get(shape, 'gray'), label=shape)
    axes[2].set_xlabel('X Coordinate', fontsize=11)
    axes[2].set_ylabel('Y Coordinate', fontsize=11)
    axes[2].set_title('Keypoint Locations (by shape)', fontsize=12, fontweight='bold')
    axes[2].set_xlim(0, 2048)
    axes[2].set_ylim(1365, 0)  # Flip y-axis to match image coordinates
    axes[2].legend()
    axes[2].set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'keypoint_distribution.png'), dpi=150)
    plt.close()
    print(f"Saved keypoint distribution plot to {EDA_DIR}/keypoint_distribution.png")
    
    return x_coords, y_coords


def analyze_image_properties(annotations: dict, train_dir: str, sample_size: int = 50):
    """Analyze image properties (size, aspect ratio, brightness)."""
    print("\n" + "="*60)
    print("IMAGE PROPERTIES ANALYSIS")
    print("="*60)
    
    widths = []
    heights = []
    brightnesses = []
    
    paths = list(annotations.keys())
    sample_paths = paths[:sample_size] if len(paths) > sample_size else paths
    
    for rel_path in sample_paths:
        full_path = os.path.join(train_dir, rel_path)
        if not os.path.exists(full_path):
            continue
        img = cv2.imread(full_path)
        if img is None:
            print(f"  ⚠️  Cannot read: {rel_path}")
            continue
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightnesses.append(gray.mean())
    
    if widths:
        widths = np.array(widths)
        heights = np.array(heights)
        brightnesses = np.array(brightnesses)
        
        unique_sizes = set(zip(widths, heights))
        print(f"\nSampled {len(widths)} images:")
        print(f"  Unique image sizes: {len(unique_sizes)}")
        for w, h in sorted(unique_sizes):
            count = np.sum((widths == w) & (heights == h))
            print(f"    {w}x{h}: {count} images")
        
        print(f"\n  Brightness (0-255):")
        print(f"    Range: [{brightnesses.min():.1f}, {brightnesses.max():.1f}]")
        print(f"    Mean:  {brightnesses.mean():.1f} ± {brightnesses.std():.1f}")


def analyze_project_structure(annotations: dict):
    """Analyze the nested directory structure."""
    print("\n" + "="*60)
    print("PROJECT STRUCTURE ANALYSIS")
    print("="*60)
    
    projects = defaultdict(lambda: defaultdict(list))
    
    for rel_path in annotations:
        parts = rel_path.replace('\\', '/').split('/')
        if len(parts) >= 3:
            project = parts[0]
            survey = parts[1]
            gcp_id = parts[2]
            projects[project][survey].append(gcp_id)
    
    print(f"\nTotal projects: {len(projects)}")
    for project in sorted(projects):
        surveys = projects[project]
        total_images = sum(len(gcps) for gcps in surveys.values())
        print(f"  {project}: {len(surveys)} surveys, {total_images} images")
        for survey in sorted(surveys):
            gcps = set(surveys[survey])
            print(f"    {survey}: {len(gcps)} unique GCPs, {len(surveys[survey])} images")


def visualize_samples(annotations: dict, train_dir: str, num_samples: int = 12):
    """Visualize sample images with annotations."""
    print("\n" + "="*60)
    print("SAMPLE VISUALIZATION")
    print("="*60)
    
    # Get samples from each class
    by_class = defaultdict(list)
    for rel_path, ann in annotations.items():
        by_class[ann['verified_shape']].append((rel_path, ann))
    
    samples = []
    for shape in ['Cross', 'Square', 'L-Shaped']:
        if shape in by_class:
            items = by_class[shape][:num_samples // 3 + 1]
            samples.extend(items)
    samples = samples[:num_samples]
    
    if not samples:
        print("No samples to visualize!")
        return
    
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (rel_path, ann) in enumerate(samples):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]
        
        full_path = os.path.join(train_dir, rel_path)
        if not os.path.exists(full_path):
            ax.set_title(f"Missing: {rel_path}", fontsize=8)
            ax.axis('off')
            continue
        
        img = cv2.imread(full_path)
        if img is None:
            ax.set_title(f"Cannot read: {rel_path}", fontsize=8)
            ax.axis('off')
            continue
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Draw keypoint
        kp_x = int(ann['mark']['x'])
        kp_y = int(ann['mark']['y'])
        
        # Draw crosshair at keypoint
        marker_size = max(img.shape[0], img.shape[1]) // 30
        cv2.drawMarker(img, (kp_x, kp_y), (255, 0, 0), 
                      cv2.MARKER_CROSS, marker_size, 3)
        cv2.circle(img, (kp_x, kp_y), marker_size // 2, (255, 0, 0), 3)
        
        ax.imshow(img)
        ax.set_title(f"{ann['verified_shape']}\n({kp_x}, {kp_y})", fontsize=9, fontweight='bold')
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(len(samples), rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle('Sample Training Images with GCP Center Annotations', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_DIR, 'sample_images.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved sample images to {EDA_DIR}/sample_images.png")


def check_data_quality(annotations: dict, train_dir: str):
    """Check for data quality issues."""
    print("\n" + "="*60)
    print("DATA QUALITY CHECKS")
    print("="*60)
    
    issues = {
        'missing_images': [],
        'unreadable_images': [],
        'invalid_coords': [],
        'unknown_shapes': [],
        'duplicate_paths': [],
    }
    
    valid_shapes = {'Cross', 'Square', 'L-Shaped'}
    
    for rel_path, ann in annotations.items():
        full_path = os.path.join(train_dir, rel_path)
        
        # Check image exists
        if not os.path.exists(full_path):
            issues['missing_images'].append(rel_path)
            continue
        
        # Check shape is valid
        shape = ann.get('verified_shape', '')
        if shape not in valid_shapes:
            issues['unknown_shapes'].append((rel_path, shape))
        
        # Check coordinates are reasonable
        x = ann['mark']['x']
        y = ann['mark']['y']
        if x < 0 or y < 0 or x > 4096 or y > 4096:
            issues['invalid_coords'].append((rel_path, x, y))
    
    # Report issues
    for issue_type, items in issues.items():
        if items:
            print(f"\n⚠️  {issue_type}: {len(items)} issues")
            for item in items[:5]:
                print(f"    {item}")
            if len(items) > 5:
                print(f"    ... and {len(items) - 5} more")
        else:
            print(f"  ✅ {issue_type}: No issues")
    
    return issues


def main():
    """Run all EDA analyses."""
    print("="*60)
    print("GCP POSE ESTIMATION - EXPLORATORY DATA ANALYSIS")
    print("="*60)
    print(f"\nTrain directory: {TRAIN_DIR}")
    print(f"Annotations file: {ANNOTATIONS_FILE}")
    print(f"Output directory: {EDA_DIR}")
    
    # Load annotations
    if not os.path.exists(ANNOTATIONS_FILE):
        print(f"\n❌ Annotations file not found: {ANNOTATIONS_FILE}")
        print("Please ensure curated_gcp_marks.json is in the train_dataset directory.")
        
        # Count available images anyway
        train_images = []
        for root, dirs, files in os.walk(TRAIN_DIR):
            for f in files:
                if f.upper().endswith('.JPG'):
                    rel = os.path.relpath(os.path.join(root, f), TRAIN_DIR)
                    train_images.append(rel)
        print(f"\nFound {len(train_images)} images in train_dataset")
        
        # Show structure
        projects = defaultdict(int)
        for p in train_images:
            parts = p.replace('\\', '/').split('/')
            if parts:
                projects[parts[0]] += 1
        print(f"Projects: {len(projects)}")
        for proj, count in sorted(projects.items()):
            print(f"  {proj}: {count} images")
        return
    
    annotations = load_annotations(ANNOTATIONS_FILE)
    
    # Run analyses
    missing = analyze_basic_stats(annotations, TRAIN_DIR)
    shape_counts = analyze_class_distribution(annotations)
    x_coords, y_coords = analyze_keypoint_distribution(annotations)
    analyze_image_properties(annotations, TRAIN_DIR)
    analyze_project_structure(annotations)
    visualize_samples(annotations, TRAIN_DIR)
    issues = check_data_quality(annotations, TRAIN_DIR)
    
    # Summary
    print("\n" + "="*60)
    print("EDA SUMMARY")
    print("="*60)
    total = len(annotations)
    usable = total - len(issues['missing_images']) - len(issues['unreadable_images'])
    print(f"Total annotations: {total}")
    print(f"Usable samples: {usable}")
    print(f"Class distribution: {dict(shape_counts)}")
    print(f"Coordinate range: X=[{x_coords.min():.0f}, {x_coords.max():.0f}], Y=[{y_coords.min():.0f}, {y_coords.max():.0f}]")
    total_issues = sum(len(v) for v in issues.values())
    print(f"Total data issues: {total_issues}")
    print(f"\nEDA outputs saved to: {EDA_DIR}")


if __name__ == '__main__':
    main()
