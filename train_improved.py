"""
Training script for improved Audio-to-MIDI model
Run this to train with the new architecture
"""

import os
import sys
import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from scipy.special import expit

# Add to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from dataset import get_dataloaders
from model_improved import get_model
from utils import BCEWithLogitsLossWeighted, compute_metrics, save_checkpoint

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    for batch_idx, (spec, label, _) in enumerate(pbar):
        spec = spec.to(device)
        label = label.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(spec)
        
        # Compute loss
        loss = criterion(output, label)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def validate(model, val_loader, criterion, device, threshold=0.5):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for spec, label, _ in tqdm(val_loader, desc="Validation"):
            spec = spec.to(device)
            label = label.to(device)
            
            # Forward pass
            output = model(spec)
            
            # Compute loss
            loss = criterion(output, label)
            total_loss += loss.item()
            
            # Store predictions and targets
            all_predictions.append(output.cpu().numpy())
            all_targets.append(label.cpu().numpy())
    
    # Compute metrics
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Reshape
    all_predictions = all_predictions.reshape(-1, all_predictions.shape[-1])
    all_targets = all_targets.reshape(-1, all_targets.shape[-1])
    
    metrics = compute_metrics(all_predictions, all_targets, threshold=threshold)
    
    avg_loss = total_loss / len(val_loader)
    
    # Compute additional stats
    predictions_prob = expit(all_predictions)
    pred_binary = (predictions_prob > threshold).astype(int)
    n_predicted = pred_binary.sum()
    n_actual = all_targets.sum()
    
    return avg_loss, metrics, n_predicted, n_actual


def main():
    # Load config
    config = Config()
    
    # Create checkpoint directory
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    # Setup device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("\n📦 Loading data...")
    train_loader, test_loader = get_dataloaders(config)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print("\n🤖 Creating model...")
    model = get_model(config, model_type=config.MODEL_TYPE)
    
    # Loss and optimizer
    criterion = BCEWithLogitsLossWeighted(pos_weight=config.POS_WEIGHT)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=1e-5  # L2 regularization
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    print("\n🚀 Starting training...")
    print("="*70)
    
    best_f1 = 0
    best_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(config.NUM_EPOCHS):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # Validate
        val_loss, metrics, n_pred, n_actual = validate(
            model, test_loader, criterion, device, 
            threshold=config.PREDICTION_THRESHOLD
        )
        
        # Print results
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1 Score: {metrics['f1']:.4f}")
        print(f"  Frame Accuracy: {metrics['frame_accuracy']:.4f}")
        print(f"  Note Accuracy: {metrics['note_accuracy']:.4f}")
        print(f"  Predicted notes: {int(n_pred):,} / Actual: {int(n_actual):,}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model based on F1 score
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_epoch = epoch
            checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
            print(f"  ✅ New best F1! Saved checkpoint.")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n⚠️ Early stopping triggered after {epoch+1} epochs")
            print(f"   Best F1: {best_f1:.4f} at epoch {best_epoch+1}")
            break
        
        print("-"*70)
    
    print("\n✅ Training complete!")
    print(f"Best F1 Score: {best_f1:.4f}")
    print(f"Model saved to: {config.CHECKPOINT_DIR}/best_model.pt")


if __name__ == "__main__":
    main()
