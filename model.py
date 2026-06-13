"""
Simple CNN-BiLSTM model for Audio-to-MIDI transcription
"""

import torch
import torch.nn as nn


class AudioToMIDIModel(nn.Module):
    """
    Simple CNN-BiLSTM architecture:
    - CNN for local feature extraction
    - BiLSTM for temporal modeling
    - FC layer for note prediction
    """
    
    def __init__(self, config):
        super(AudioToMIDIModel, self).__init__()
        
        self.n_freq_bins = config.N_FREQ_BINS
        self.n_midi_notes = config.N_MIDI_NOTES
        
        # CNN layers for feature extraction
        cnn_layers = []
        in_channels = 1
        for out_channels in config.CNN_CHANNELS:
            cnn_layers.extend([
                nn.Conv2d(in_channels, out_channels, 
                         kernel_size=(config.CNN_KERNEL_SIZE, config.CNN_KERNEL_SIZE),
                         padding=(config.CNN_KERNEL_SIZE // 2, config.CNN_KERNEL_SIZE // 2)),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Dropout(config.DROPOUT)
            ])
            in_channels = out_channels
        
        self.cnn = nn.Sequential(*cnn_layers)
        
        # Calculate CNN output dimension
        # After CNN, freq dimension stays same due to padding
        self.cnn_out_dim = config.N_FREQ_BINS * config.CNN_CHANNELS[-1]
        
        # BiLSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=config.LSTM_HIDDEN_SIZE,
            num_layers=config.LSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=config.DROPOUT if config.LSTM_LAYERS > 1 else 0
        )
        
        # Fully connected layer for note prediction
        # NOTE: NO SIGMOID HERE - BCEWithLogitsLoss applies it internally
        self.fc = nn.Sequential(
            nn.Linear(config.LSTM_HIDDEN_SIZE * 2, config.LSTM_HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.LSTM_HIDDEN_SIZE, config.N_MIDI_NOTES)
            # Removed Sigmoid - will be applied in loss function
        )
    
    def forward(self, x):
        """
        Args:
            x: (batch, 1, freq, time)
        Returns:
            output: (batch, time, 88) - RAW LOGITS for each MIDI note
        """
        batch_size, _, freq, time = x.shape
        
        # CNN feature extraction
        x = self.cnn(x)  # (batch, channels, freq, time)
        
        # Reshape for LSTM: (batch, time, features)
        x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
        x = x.reshape(batch_size, time, -1)  # (batch, time, channels*freq)
        
        # LSTM temporal modeling
        x, _ = self.lstm(x)  # (batch, time, hidden*2)
        
        # Note prediction
        x = self.fc(x)  # (batch, time, 88)
        
        return x


def get_model(config):
    """Create and return model"""
    model = AudioToMIDIModel(config)
    
    # Move to device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Print model info
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created with {n_params:,} trainable parameters")
    print(f"Device: {device}")
    
    return model
