"""
Dataset and DataLoader for Audio-to-MIDI
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class AudioMIDIDataset(Dataset):
    """Dataset for loading spectrogram-label pairs"""
    
    def __init__(self, spec_dir, label_dir, sequence_length=256, overlap=128, mode='train', data_fraction=1.0):
        """
        Args:
            spec_dir: Directory containing spectrogram .npy files
            label_dir: Directory containing label .npy files
            sequence_length: Length of sequence chunks
            overlap: Overlap between chunks (for augmentation)
            mode: 'train' or 'test'
            data_fraction: Fraction of dataset to use (0.0-1.0)
        """
        self.spec_dir = spec_dir
        self.label_dir = label_dir
        self.sequence_length = sequence_length
        self.overlap = overlap
        self.mode = mode
        
        # Get all file pairs
        spec_files = sorted([f for f in os.listdir(spec_dir) if f.endswith('_cqt.npy')])
        self.file_ids = [f.replace('_cqt.npy', '') for f in spec_files]
        
        # Limit dataset size based on data_fraction
        if data_fraction < 1.0:
            num_files = max(1, int(len(self.file_ids) * data_fraction))
            self.file_ids = self.file_ids[:num_files]
            print(f"Using {data_fraction*100:.0f}% of data: {num_files}/{len(spec_files)} files")
        
        # Create chunks index
        self.chunks = []
        for file_id in self.file_ids:
            spec_path = os.path.join(spec_dir, f"{file_id}_cqt.npy")
            label_path = os.path.join(label_dir, f"{file_id}_labels.npy")
            
            # Load to get length
            spec = np.load(spec_path)
            length = spec.shape[1]
            
            # Create chunks
            if mode == 'train':
                # Use overlapping chunks for training
                stride = sequence_length - overlap
                for start in range(0, length - sequence_length + 1, stride):
                    self.chunks.append({
                        'file_id': file_id,
                        'start': start,
                        'end': start + sequence_length
                    })
            else:
                # Use non-overlapping chunks for testing
                for start in range(0, length, sequence_length):
                    end = min(start + sequence_length, length)
                    self.chunks.append({
                        'file_id': file_id,
                        'start': start,
                        'end': end
                    })
        
        print(f"{mode.upper()} dataset: {len(self.file_ids)} files, {len(self.chunks)} chunks")
    
    def __len__(self):
        return len(self.chunks)
    
    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        file_id = chunk['file_id']
        start = chunk['start']
        end = chunk['end']
        
        # Load spectrogram and label
        spec_path = os.path.join(self.spec_dir, f"{file_id}_cqt.npy")
        label_path = os.path.join(self.label_dir, f"{file_id}_labels.npy")
        
        spec = np.load(spec_path)[:, start:end]  # (84, T)
        label = np.load(label_path)[start:end, :]  # (T, 88)
        
        # Pad if necessary (for last chunk)
        if spec.shape[1] < self.sequence_length:
            pad_width = self.sequence_length - spec.shape[1]
            spec = np.pad(spec, ((0, 0), (0, pad_width)), mode='constant')
            label = np.pad(label, ((0, pad_width), (0, 0)), mode='constant')
        
        # Convert to torch tensors
        spec = torch.from_numpy(spec).float()  # (84, T)
        label = torch.from_numpy(label).float()  # (T, 88)
        
        # Add channel dimension for CNN: (1, 84, T)
        spec = spec.unsqueeze(0)
        
        return spec, label, file_id


def get_dataloaders(config):
    """Create train and test dataloaders"""
    
    train_dataset = AudioMIDIDataset(
        spec_dir=config.TRAIN_SPEC_DIR,
        label_dir=config.TRAIN_LABEL_DIR,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap=config.OVERLAP,
        mode='train',
        data_fraction=config.DATA_FRACTION
    )
    
    test_dataset = AudioMIDIDataset(
        spec_dir=config.TEST_SPEC_DIR,
        label_dir=config.TEST_LABEL_DIR,
        sequence_length=config.SEQUENCE_LENGTH,
        overlap=0,  # No overlap for testing
        mode='test',
        data_fraction=config.DATA_FRACTION
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, test_loader
