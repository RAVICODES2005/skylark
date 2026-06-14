"""
Training script for GCP Pose Estimation model.

Trains a multi-task model for simultaneous keypoint localization
and shape classification of Ground Control Points.

Usage:
    python src/train.py
    python src/train.py --epochs 100 --batch_size 8 --lr 5e-4
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.utils import set_seed, decode_heatmap, compute_pck, compute_metrics, AverageMeter
from src.dataset import GCPDataset, prepare_datasets
from src.augmentations import get_train_transforms, get_val_transforms
from src.model import GCPModel
from src.losses import CombinedLoss


def parse_args():
    parser = argparse.ArgumentParser(description='Train GCP Pose Estimation Model')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS)
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=config.LR)
    parser.add_argument('--patience', type=int, default=config.PATIENCE)
    parser.add_argument('--backbone', type=str, default=config.BACKBONE)
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--img_size', type=int, default=config.IMG_SIZE)
    parser.add_argument('--heatmap_size', type=int, default=config.HEATMAP_SIZE)
    return parser.parse_args()


def get_class_weights(train_annotations: dict) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced classes."""
    class_map = {'Cross': 0, 'Square': 1, 'L-Shape': 2}
    counts = np.zeros(config.NUM_CLASSES)
    for ann in train_annotations.values():
        cls = class_map.get(ann.get('verified_shape', 'Cross'), -1)
        if cls >= 0:
            counts[cls] += 1
    
    # Inverse frequency weighting
    total = counts.sum()
    weights = total / (config.NUM_CLASSES * counts + 1e-6)
    weights = weights / weights.sum() * config.NUM_CLASSES  # Normalize
    
    print(f"Class counts: {dict(zip(config.CLASS_NAMES, counts.astype(int)))}")
    print(f"Class weights: {dict(zip(config.CLASS_NAMES, weights.round(3)))}")
    
    return torch.FloatTensor(weights)


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    """Train for one epoch."""
    model.train()
    
    loss_meter = AverageMeter()
    kp_loss_meter = AverageMeter()
    cls_loss_meter = AverageMeter()
    
    all_pred_coords = []
    all_gt_coords = []
    all_pred_classes = []
    all_gt_classes = []
    
    pbar = tqdm(dataloader, desc='Training', leave=False)
    for batch in pbar:
        images = batch['image'].to(device)
        heatmaps = batch['heatmap'].to(device)
        labels = batch['class_label'].to(device)
        keypoints = batch['keypoint'].numpy()  # In img_size space
        
        optimizer.zero_grad()
        
        with autocast(enabled=device.type == 'cuda'):
            pred_heatmaps, pred_logits = model(images)
            losses = criterion(pred_heatmaps, pred_logits, heatmaps, labels)
        
        loss = losses['total']
        
        if device.type == 'cuda':
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        bs = images.size(0)
        loss_meter.update(loss.item(), bs)
        kp_loss_meter.update(losses['keypoint'].item(), bs)
        cls_loss_meter.update(losses['classification'].item(), bs)
        
        # Decode predictions for metrics
        with torch.no_grad():
            for i in range(bs):
                hm = pred_heatmaps[i].cpu().numpy()
                pred_x, pred_y = decode_heatmap(hm)
                # Scale from heatmap space to img_size space
                scale = batch['image'].shape[-1] / hm.shape[-1]
                pred_x *= scale
                pred_y *= scale
                all_pred_coords.append([pred_x, pred_y])
                all_gt_coords.append(keypoints[i])
            
            pred_cls = pred_logits.argmax(dim=1).cpu().numpy()
            gt_cls = labels.cpu().numpy()
            all_pred_classes.extend(pred_cls)
            all_gt_classes.extend(gt_cls)
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'kp': f'{kp_loss_meter.avg:.4f}',
            'cls': f'{cls_loss_meter.avg:.4f}'
        })
    
    # Compute epoch metrics
    pred_coords = np.array(all_pred_coords)
    gt_coords = np.array(all_gt_coords)
    pck = compute_pck(pred_coords, gt_coords)
    cls_metrics = compute_metrics(
        np.array(all_pred_classes), np.array(all_gt_classes), config.CLASS_NAMES
    )
    
    return {
        'loss': loss_meter.avg,
        'kp_loss': kp_loss_meter.avg,
        'cls_loss': cls_loss_meter.avg,
        'pck': pck,
        'f1': cls_metrics['macro_f1'],
        'accuracy': cls_metrics['accuracy'],
    }


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    
    loss_meter = AverageMeter()
    kp_loss_meter = AverageMeter()
    cls_loss_meter = AverageMeter()
    
    all_pred_coords = []
    all_gt_coords = []
    all_pred_classes = []
    all_gt_classes = []
    
    pbar = tqdm(dataloader, desc='Validation', leave=False)
    for batch in pbar:
        images = batch['image'].to(device)
        heatmaps = batch['heatmap'].to(device)
        labels = batch['class_label'].to(device)
        keypoints = batch['keypoint'].numpy()
        
        with autocast(enabled=device.type == 'cuda'):
            pred_heatmaps, pred_logits = model(images)
            losses = criterion(pred_heatmaps, pred_logits, heatmaps, labels)
        
        bs = images.size(0)
        loss_meter.update(losses['total'].item(), bs)
        kp_loss_meter.update(losses['keypoint'].item(), bs)
        cls_loss_meter.update(losses['classification'].item(), bs)
        
        for i in range(bs):
            hm = pred_heatmaps[i].cpu().numpy()
            pred_x, pred_y = decode_heatmap(hm)
            scale = images.shape[-1] / hm.shape[-1]
            pred_x *= scale
            pred_y *= scale
            all_pred_coords.append([pred_x, pred_y])
            all_gt_coords.append(keypoints[i])
        
        pred_cls = pred_logits.argmax(dim=1).cpu().numpy()
        gt_cls = labels.cpu().numpy()
        all_pred_classes.extend(pred_cls)
        all_gt_classes.extend(gt_cls)
    
    pred_coords = np.array(all_pred_coords)
    gt_coords = np.array(all_gt_coords)
    pck = compute_pck(pred_coords, gt_coords)
    cls_metrics = compute_metrics(
        np.array(all_pred_classes), np.array(all_gt_classes), config.CLASS_NAMES
    )
    
    return {
        'loss': loss_meter.avg,
        'kp_loss': kp_loss_meter.avg,
        'cls_loss': cls_loss_meter.avg,
        'pck': pck,
        'f1': cls_metrics['macro_f1'],
        'accuracy': cls_metrics['accuracy'],
        'cls_metrics': cls_metrics,
    }


def save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, path):
    """Save model checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'val_metrics': val_metrics,
    }, path)


def plot_training_curves(history, save_dir):
    """Plot and save training curves."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=1.5)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val', linewidth=1.5)
    axes[0, 0].set_title('Total Loss', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Keypoint loss
    axes[0, 1].plot(epochs, history['train_kp_loss'], 'b-', label='Train', linewidth=1.5)
    axes[0, 1].plot(epochs, history['val_kp_loss'], 'r-', label='Val', linewidth=1.5)
    axes[0, 1].set_title('Keypoint Loss', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Classification loss
    axes[0, 2].plot(epochs, history['train_cls_loss'], 'b-', label='Train', linewidth=1.5)
    axes[0, 2].plot(epochs, history['val_cls_loss'], 'r-', label='Val', linewidth=1.5)
    axes[0, 2].set_title('Classification Loss', fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # PCK curves
    for thresh in [10, 25, 50]:
        key = f'pck@{thresh}'
        if key in history:
            axes[1, 0].plot(epochs, history[key], label=f'PCK@{thresh}px', linewidth=1.5)
    axes[1, 0].set_title('PCK (Validation)', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('PCK (%)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 100)
    
    # F1 Score
    axes[1, 1].plot(epochs, history['train_f1'], 'b-', label='Train', linewidth=1.5)
    axes[1, 1].plot(epochs, history['val_f1'], 'r-', label='Val', linewidth=1.5)
    axes[1, 1].set_title('Macro F1 Score', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1)
    
    # Accuracy
    axes[1, 2].plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=1.5)
    axes[1, 2].plot(epochs, history['val_acc'], 'r-', label='Val', linewidth=1.5)
    axes[1, 2].set_title('Classification Accuracy', fontweight='bold')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].set_ylim(0, 1)
    
    plt.suptitle('Training Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()


def main():
    args = parse_args()
    
    print("="*60)
    print("GCP POSE ESTIMATION - TRAINING")
    print("="*60)
    print(f"\nConfig:")
    print(f"  Backbone:     {args.backbone}")
    print(f"  Image size:   {args.img_size}")
    print(f"  Heatmap size: {args.heatmap_size}")
    print(f"  Batch size:   {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Patience:     {args.patience}")
    print(f"  Device:       {config.DEVICE}")
    
    # Set seed for reproducibility
    set_seed(config.SEED)
    
    device = torch.device(config.DEVICE)
    
    # Prepare datasets
    print("\n--- Preparing datasets ---")
    train_ann, val_ann = prepare_datasets(
        config.TRAIN_DIR, config.ANNOTATIONS_FILE, 
        val_split=config.VAL_SPLIT, seed=config.SEED
    )
    print(f"Train samples: {len(train_ann)}")
    print(f"Val samples:   {len(val_ann)}")
    
    # Create datasets
    train_transforms = get_train_transforms(args.img_size)
    val_transforms = get_val_transforms(args.img_size)
    
    train_dataset = GCPDataset(
        data_dir=config.TRAIN_DIR,
        annotations_dict=train_ann,
        transform=train_transforms,
        img_size=args.img_size,
        heatmap_size=args.heatmap_size,
        sigma=config.SIGMA,
    )
    
    val_dataset = GCPDataset(
        data_dir=config.TRAIN_DIR,
        annotations_dict=val_ann,
        transform=val_transforms,
        img_size=args.img_size,
        heatmap_size=args.heatmap_size,
        sigma=config.SIGMA,
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )
    
    # Create model
    print("\n--- Creating model ---")
    model = GCPModel(
        backbone_name=args.backbone,
        num_classes=config.NUM_CLASSES,
        heatmap_size=args.heatmap_size,
        pretrained=True,
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function with class weights
    class_weights = get_class_weights(train_ann).to(device)
    criterion = CombinedLoss(
        lambda_kp=config.LAMBDA_KP,
        lambda_cls=config.LAMBDA_CLS,
        class_weights=class_weights,
    )
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6
    )
    
    scaler = GradScaler(enabled=device.type == 'cuda')
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if ckpt.get('scheduler_state_dict'):
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")
    
    # Training loop
    print("\n--- Starting training ---\n")
    history = {
        'train_loss': [], 'val_loss': [],
        'train_kp_loss': [], 'val_kp_loss': [],
        'train_cls_loss': [], 'val_cls_loss': [],
        'train_f1': [], 'val_f1': [],
        'train_acc': [], 'val_acc': [],
        'pck@10': [], 'pck@25': [], 'pck@50': [],
        'lr': [],
    }
    
    best_score = 0
    patience_counter = 0
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{args.epochs} (lr={current_lr:.2e})")
        
        # Train
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        
        # Step scheduler
        scheduler.step()
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_kp_loss'].append(train_metrics['kp_loss'])
        history['val_kp_loss'].append(val_metrics['kp_loss'])
        history['train_cls_loss'].append(train_metrics['cls_loss'])
        history['val_cls_loss'].append(val_metrics['cls_loss'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['pck@10'].append(val_metrics['pck'].get('pck@10', 0))
        history['pck@25'].append(val_metrics['pck'].get('pck@25', 0))
        history['pck@50'].append(val_metrics['pck'].get('pck@50', 0))
        history['lr'].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        # Print epoch summary
        print(f"  Train - Loss: {train_metrics['loss']:.4f} | "
              f"KP: {train_metrics['kp_loss']:.4f} | "
              f"CLS: {train_metrics['cls_loss']:.4f} | "
              f"F1: {train_metrics['f1']:.3f} | "
              f"Acc: {train_metrics['accuracy']:.3f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f} | "
              f"KP: {val_metrics['kp_loss']:.4f} | "
              f"CLS: {val_metrics['cls_loss']:.4f} | "
              f"F1: {val_metrics['f1']:.3f} | "
              f"Acc: {val_metrics['accuracy']:.3f}")
        print(f"  PCK   - @10px: {val_metrics['pck'].get('pck@10', 0):.1f}% | "
              f"@25px: {val_metrics['pck'].get('pck@25', 0):.1f}% | "
              f"@50px: {val_metrics['pck'].get('pck@50', 0):.1f}%")
        print(f"  Time:  {epoch_time:.1f}s")
        
        # Combined score for early stopping (weight PCK@25 and F1)
        combined_score = val_metrics['pck'].get('pck@25', 0) / 100.0 * 0.6 + val_metrics['f1'] * 0.4
        
        if combined_score > best_score:
            best_score = combined_score
            patience_counter = 0
            save_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, save_path)
            print(f"  * New best model saved! Score: {combined_score:.4f}")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{args.patience}")
        
        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch{epoch+1}.pth')
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, save_path)
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch+1}!")
            break
        
        print()
    
    # Save final model
    save_path = os.path.join(config.CHECKPOINT_DIR, 'final_model.pth')
    save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, save_path)
    
    # Plot training curves
    plot_training_curves(history, config.LOG_DIR)
    print(f"\nTraining curves saved to {config.LOG_DIR}/training_curves.png")
    
    # Save training history
    history_path = os.path.join(config.LOG_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")
    
    # Final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Best combined score: {best_score:.4f}")
    print(f"Best model saved to: {config.CHECKPOINT_DIR}/best_model.pth")
    print(f"\nTo run inference:")
    print(f"  python src/inference.py")


if __name__ == '__main__':
    main()
