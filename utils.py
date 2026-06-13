"""
Utility functions for training and evaluation
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score


class BCEWithLogitsLossWeighted(nn.Module):
    """BCE loss with positive class weighting for imbalanced data
    
    This properly uses BCEWithLogitsLoss which:
    1. Takes RAW LOGITS (not probabilities)
    2. Applies sigmoid internally for numerical stability
    3. Weights positive class to handle imbalance
    """
    
    def __init__(self, pos_weight=5.0):
        super().__init__()
        self.pos_weight = pos_weight
    
    def forward(self, pred, target):
        """
        Args:
            pred: (batch, time, 88) - RAW LOGITS
            target: (batch, time, 88) - binary labels
        """
        # Create pos_weight tensor
        pos_weight = torch.ones_like(target) * self.pos_weight
        
        # Use PyTorch's BCEWithLogitsLoss with pos_weight
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pos_weight, reduction='mean'
        )
        return loss


def compute_metrics(predictions, targets, threshold=0.5):
    """
    Compute frame-level metrics for multi-label classification
    
    Args:
        predictions: (N, 88) array of RAW LOGITS (will apply sigmoid)
        targets: (N, 88) array of binary labels
        threshold: Threshold for converting probabilities to binary
    
    Returns:
        dict of metrics
    """
    # Apply sigmoid to convert logits to probabilities
    from scipy.special import expit
    predictions_prob = expit(predictions)  # sigmoid
    
    # Convert to binary
    pred_binary = (predictions_prob > threshold).astype(int)
    target_binary = targets.astype(int)
    
    # Flatten for metrics
    pred_flat = pred_binary.flatten()
    target_flat = target_binary.flatten()
    
    # Compute metrics
    accuracy = accuracy_score(target_flat, pred_flat)
    precision, recall, f1, _ = precision_recall_fscore_support(
        target_flat, pred_flat, average='binary', zero_division=0
    )
    
    # Note-wise metrics (treat each note independently)
    note_accuracy = []
    for note_idx in range(predictions.shape[1]):
        note_acc = accuracy_score(target_binary[:, note_idx], pred_binary[:, note_idx])
        note_accuracy.append(note_acc)
    
    avg_note_accuracy = np.mean(note_accuracy)
    
    return {
        'frame_accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'note_accuracy': avg_note_accuracy
    }


def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(model, optimizer, path):
    """Load model checkpoint"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"Checkpoint loaded: {path} (epoch {epoch}, loss {loss:.4f})")
    return epoch, loss
