"""
Improved CNN-BiLSTM-Attention model for Audio-to-MIDI transcription
Based on best practices from music transcription research
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """Self-attention mechanism for temporal context"""
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_size, 1)
    
    def forward(self, lstm_output):
        # lstm_output: (batch, time, hidden)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        # Weighted sum
        context = torch.sum(attention_weights * lstm_output, dim=1, keepdim=True)
        # Broadcast to all timesteps
        context = context.expand_as(lstm_output)
        return context


class ImprovedAudioToMIDIModel(nn.Module):
    """
    Improved architecture with:
    - Deeper CNN with residual connections
    - BiLSTM with attention
    - Note-specific output heads
    - Better regularization
    """
    
    def __init__(self, config):
        super(ImprovedAudioToMIDIModel, self).__init__()
        
        self.n_freq_bins = config.N_FREQ_BINS
        self.n_midi_notes = config.N_MIDI_NOTES
        
        # Improved CNN with residual-like connections
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),  # Reduce time dimension
            nn.Dropout(config.DROPOUT)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),  # Reduce time dimension again
            nn.Dropout(config.DROPOUT)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )
        
        # Calculate CNN output dimension
        self.cnn_out_dim = config.N_FREQ_BINS * 128
        
        # BiLSTM for temporal modeling (larger hidden size)
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=256,  # Increased from 128
            num_layers=3,  # Increased from 2
            batch_first=True,
            bidirectional=True,
            dropout=config.DROPOUT
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(512)  # 256 * 2 (bidirectional)
        
        # Improved output head with residual connection
        self.fc1 = nn.Sequential(
            nn.Linear(512 * 2, 512),  # LSTM output + attention context
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )
        
        self.fc2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT)
        )
        
        # Final note prediction layer
        self.note_output = nn.Linear(256, config.N_MIDI_NOTES)
    
    def forward(self, x):
        """
        Args:
            x: (batch, 1, freq, time)
        Returns:
            output: (batch, time, 88) - RAW LOGITS for each MIDI note
        """
        batch_size, _, freq, original_time = x.shape
        
        # CNN feature extraction
        x = self.conv1(x)  # (batch, 32, freq, time/2)
        x = self.conv2(x)  # (batch, 64, freq, time/4)
        x = self.conv3(x)  # (batch, 128, freq, time/4)
        
        # Get current time dimension
        current_time = x.shape[3]
        
        # Reshape for LSTM: (batch, time, features)
        x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
        x = x.reshape(batch_size, current_time, -1)  # (batch, time, channels*freq)
        
        # BiLSTM temporal modeling
        lstm_out, _ = self.lstm(x)  # (batch, time, 512)
        
        # Apply attention
        context = self.attention(lstm_out)  # (batch, time, 512)
        
        # Concatenate LSTM output with attention context
        x = torch.cat([lstm_out, context], dim=-1)  # (batch, time, 1024)
        
        # Fully connected layers
        x = self.fc1(x)  # (batch, time, 512)
        x = self.fc2(x)  # (batch, time, 256)
        
        # Note prediction
        x = self.note_output(x)  # (batch, time, 88)
        
        # Upsample back to original time dimension if needed
        if current_time != original_time:
            x = x.permute(0, 2, 1)  # (batch, 88, time)
            x = F.interpolate(x, size=original_time, mode='linear', align_corners=False)
            x = x.permute(0, 2, 1)  # (batch, time, 88)
        
        return x


class HybridAudioToMIDIModel(nn.Module):
    """
    Hybrid model combining acoustic modeling with note-specific paths
    More suitable for polyphonic piano transcription
    """
    
    def __init__(self, config):
        super(HybridAudioToMIDIModel, self).__init__()
        
        self.n_freq_bins = config.N_FREQ_BINS
        self.n_midi_notes = config.N_MIDI_NOTES
        
        # Shared acoustic feature extractor
        self.acoustic_cnn = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 48, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            
            nn.Conv2d(48, 96, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),  # Reduce freq dimension
            nn.Dropout(config.DROPOUT),
        )
        
        # Calculate features after pooling
        self.acoustic_features = (config.N_FREQ_BINS // 2) * 96
        
        # Temporal modeling
        self.lstm = nn.LSTM(
            input_size=self.acoustic_features,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=config.DROPOUT
        )
        
        # Onset detection head
        self.onset_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, config.N_MIDI_NOTES)
        )
        
        # Frame (note active) detection head
        self.frame_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, config.N_MIDI_NOTES)
        )
        
    def forward(self, x):
        """
        Args:
            x: (batch, 1, freq, time)
        Returns:
            output: (batch, time, 88) - Combined onset and frame predictions
        """
        batch_size, _, freq, time = x.shape
        
        # Acoustic feature extraction
        x = self.acoustic_cnn(x)  # (batch, 96, freq/2, time)
        
        # Reshape for LSTM
        x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
        x = x.reshape(batch_size, time, -1)  # (batch, time, features)
        
        # Temporal modeling
        x, _ = self.lstm(x)  # (batch, time, 512)
        
        # Dual-head prediction
        onset_logits = self.onset_head(x)  # (batch, time, 88)
        frame_logits = self.frame_head(x)  # (batch, time, 88)
        
        # Combine: frame predictions weighted by onset confidence
        # During inference, we mainly use frame predictions
        output = frame_logits  # You can also do: (onset_logits + frame_logits) / 2
        
        return output


def get_model(config, model_type='improved'):
    """
    Create and return model
    
    Args:
        config: Configuration object
        model_type: 'simple', 'improved', or 'hybrid'
    """
    if model_type == 'improved':
        model = ImprovedAudioToMIDIModel(config)
    elif model_type == 'hybrid':
        model = HybridAudioToMIDIModel(config)
    else:
        # Fallback to simple model
        from model import AudioToMIDIModel
        model = AudioToMIDIModel(config)
    
    # Move to device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Print model info
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model type: {model_type}")
    print(f"Model created with {n_params:,} trainable parameters")
    print(f"Device: {device}")
    
    return model
