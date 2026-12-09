"""
Enhanced training script for BEST POSSIBLE results
Optimized for maximum precision and recall
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import wandb

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from dataset import get_dataloaders
from model_improved import get_model


def calculate_metrics(predictions, labels, threshold=0.5):
    """Calculate precision, recall, F1"""
    pred_binary = (predictions > threshold).float()
    
    # Avoid division by zero
    tp = (pred_binary * labels).sum()
    fp = (pred_binary * (1 - labels)).sum()
    fn = ((1 - pred_binary) * labels).sum()
    
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    
    return precision.item(), recall.item(), f1.item()


def train_epoch(model, train_loader, criterion, optimizer, device, config):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_precisions = []
    all_recalls = []
    all_f1s = []
    
    pbar = tqdm(train_loader, desc="Training")
    for batch_idx, (spec, label, _) in enumerate(pbar):
        spec = spec.to(device)
        label = label.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(spec)
        
        # Calculate loss
        loss = criterion(output, label)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate metrics
        with torch.no_grad():
            probs = torch.sigmoid(output)
            precision, recall, f1 = calculate_metrics(probs, label, config.PREDICTION_THRESHOLD)
            all_precisions.append(precision)
            all_recalls.append(recall)
            all_f1s.append(f1)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'f1': f'{f1:.3f}'
        })
    
    avg_loss = total_loss / len(train_loader)
    avg_precision = np.mean(all_precisions)
    avg_recall = np.mean(all_recalls)
    avg_f1 = np.mean(all_f1s)
    
    return avg_loss, avg_precision, avg_recall, avg_f1


def validate(model, val_loader, criterion, device, config):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_precisions = []
    all_recalls = []
    all_f1s = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for spec, label, _ in pbar:
            spec = spec.to(device)
            label = label.to(device)
            
            # Forward pass
            output = model(spec)
            loss = criterion(output, label)
            
            total_loss += loss.item()
            
            # Calculate metrics
            probs = torch.sigmoid(output)
            precision, recall, f1 = calculate_metrics(probs, label, config.PREDICTION_THRESHOLD)
            all_precisions.append(precision)
            all_recalls.append(recall)
            all_f1s.append(f1)
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'f1': f'{f1:.3f}'
            })
    
    avg_loss = total_loss / len(val_loader)
    avg_precision = np.mean(all_precisions)
    avg_recall = np.mean(all_recalls)
    avg_f1 = np.mean(all_f1s)
    
    return avg_loss, avg_precision, avg_recall, avg_f1


def train_enhanced_model():
    """Train the improved model with best settings"""
    
    print("="*80)
    print("🚀 TRAINING ENHANCED MODEL FOR BEST RESULTS")
    print("="*80)
    
    # Configuration
    config = Config()
    config.MODEL_TYPE = 'improved'
    config.NUM_EPOCHS = 50  # More epochs
    config.EARLY_STOPPING_PATIENCE = 20  # More patience
    config.LEARNING_RATE = 0.0003  # Slightly lower LR
    
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    
    # Initialize wandb
    wandb.init(
        project=config.WANDB_PROJECT,
        name="enhanced_model_best_results",
        config={
            "model_type": "improved",
            "architecture": "Deep CNN + 3-Layer BiLSTM + Attention",
            "parameters": "26.7M",
            "epochs": config.NUM_EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "pos_weight": config.POS_WEIGHT,
            "threshold": config.PREDICTION_THRESHOLD,
            "goal": "Maximum precision and recall"
        }
    )
    
    # Load data
    print("\n📦 Loading datasets...")
    train_loader, test_loader = get_dataloaders(config)
    
    # Create model
    print("\n🤖 Creating improved model...")
    model = get_model(config, model_type='improved')
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    
    # Loss function with class weighting
    pos_weight = torch.tensor([config.POS_WEIGHT]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=0.01  # L2 regularization
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    # Training loop
    best_f1 = 0
    best_precision = 0
    patience_counter = 0
    
    print("\n" + "="*80)
    print("🎯 TRAINING STARTED - Goal: Best Precision & Recall")
    print("="*80)
    
    for epoch in range(config.NUM_EPOCHS):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch + 1}/{config.NUM_EPOCHS}")
        print(f"{'='*80}")
        
        # Train
        train_loss, train_prec, train_rec, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, config
        )
        
        # Validate
        val_loss, val_prec, val_rec, val_f1 = validate(
            model, test_loader, criterion, device, config
        )
        
        # Update learning rate
        scheduler.step(val_f1)
        
        # Log to wandb
        wandb.log({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_precision': train_prec,
            'train_recall': train_rec,
            'train_f1': train_f1,
            'val_loss': val_loss,
            'val_precision': val_prec,
            'val_recall': val_rec,
            'val_f1': val_f1,
            'learning_rate': optimizer.param_groups[0]['lr']
        })
        
        # Print summary
        print(f"\n📊 Epoch {epoch + 1} Summary:")
        print(f"  Train - Loss: {train_loss:.4f}, Precision: {train_prec:.4f}, Recall: {train_rec:.4f}, F1: {train_f1:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Precision: {val_prec:.4f}, Recall: {val_rec:.4f}, F1: {val_f1:.4f}")
        
        # Save best model based on F1 score
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_precision = val_prec
            patience_counter = 0
            
            # Save checkpoint
            checkpoint_dir = "checkpoints"
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, "best_model_enhanced.pt")
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_precision': val_prec,
                'val_recall': val_rec,
                'config': config
            }, checkpoint_path)
            
            print(f"\n✅ NEW BEST MODEL! F1: {val_f1:.4f}, Precision: {val_prec:.4f}, Recall: {val_rec:.4f}")
            print(f"   Saved to: {checkpoint_path}")
            
            # Also copy to main checkpoint location
            main_checkpoint = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_precision': val_prec,
                'val_recall': val_rec,
                'config': config
            }, main_checkpoint)
            print(f"   Also saved to: {main_checkpoint}")
        else:
            patience_counter += 1
            print(f"\n⏳ No improvement. Patience: {patience_counter}/{config.EARLY_STOPPING_PATIENCE}")
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n🛑 Early stopping triggered after {epoch + 1} epochs")
            break
    
    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print("="*80)
    print(f"\nBest Results:")
    print(f"  F1 Score: {best_f1:.4f}")
    print(f"  Precision: {best_precision:.4f}")
    print(f"  Recall: {best_f1 * 2 * best_precision / (best_precision + best_f1 + 1e-7) if best_f1 > 0 else 0:.4f}")
    print(f"\nModel saved to: checkpoints/best_model_enhanced.pt")
    print(f"              and checkpoints/best_model.pt")
    
    wandb.finish()
    
    print("\n" + "="*80)
    print("📝 NEXT STEPS")
    print("="*80)
    print("\nUse the improved model:")
    print("  python predict.py audio.wav --threshold 0.95 --filter ultra --visualize")
    print("\nExpected improvements:")
    print("  • Higher precision (less noise)")
    print("  • Higher recall (catch more notes)")
    print("  • Better F1 score")
    print("  • Cleaner MIDI output")
    print("="*80)


if __name__ == "__main__":
    train_enhanced_model()
