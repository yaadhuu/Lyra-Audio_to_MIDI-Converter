"""
Configuration file for Audio-to-MIDI model
"""

class Config:
    # Paths
    DATA_DIR = r'C:\VIT AP Classes\Deep Learning Project\processed_data'
    TRAIN_SPEC_DIR = f"{DATA_DIR}/train/spectrograms"
    TRAIN_LABEL_DIR = f"{DATA_DIR}/train/labels"
    TEST_SPEC_DIR = f"{DATA_DIR}/test/spectrograms"
    TEST_LABEL_DIR = f"{DATA_DIR}/test/labels"
    
    # Data parameters
    N_FREQ_BINS = 84  # CQT frequency bins
    N_MIDI_NOTES = 88  # Piano keys (MIDI 21-108)
    DATA_FRACTION = 1  # Fraction of dataset to use (0.0-1.0). Use 0.1 for 10%, 0.5 for 50%, etc.
    
    # Model parameters
    CNN_CHANNELS = [32, 64, 64]  # Simple 3-layer CNN (for backward compatibility)
    CNN_KERNEL_SIZE = 3
    LSTM_HIDDEN_SIZE = 128
    LSTM_LAYERS = 2
    DROPOUT = 0.2  # Reduced from 0.3 for better learning
    
    # Model type: 'simple', 'improved', or 'hybrid'
    MODEL_TYPE = 'improved'  # Use improved model by default
    
    # Training parameters
    BATCH_SIZE = 16  # Reduced for more stable gradients
    LEARNING_RATE = 0.0005  # Lower learning rate for better convergence
    NUM_EPOCHS = 30  # More epochs
    EARLY_STOPPING_PATIENCE = 15  # More patience
    
    # Sequence parameters
    SEQUENCE_LENGTH = 256  # Fixed length chunks for training
    OVERLAP = 128  # 50% overlap for augmentation
    
    # Loss weights (to handle class imbalance)
    # Based on data analysis: ~2% positive, 98% negative -> ratio 1:46
    # Using moderate weighting for better balance
    POS_WEIGHT = 15.0  # Reduced from 20.0 for less aggressive weighting
    
    # Prediction threshold
    PREDICTION_THRESHOLD = 0.96 # For EXACT predictions with ultra-precise filtering
    # Use 0.95 threshold + ultra-precise filtering for most accurate predictions (0.94x ratio)
    # Use 0.85-0.90 threshold + ultra-precise filtering for best F1 score (58%)
    # Use 0.7 threshold + aggressive filtering for high recall
    
    # WandB
    WANDB_PROJECT = "midii"
    WANDB_ENTITY = "boredxmc-school" # Set your entity/username
    
    # Device
    DEVICE = "cuda"  # Will auto-fallback to CPU if no GPU
    
    # Checkpointing
    CHECKPOINT_DIR = "dl_files/checkpoints"
    SAVE_BEST_ONLY = True
