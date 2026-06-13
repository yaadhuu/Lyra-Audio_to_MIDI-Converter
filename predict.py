"""
Inference script for Audio-to-MIDI model
Use this to make predictions on new audio files
"""

import os
import sys
import torch
import numpy as np
import librosa
from scipy.special import expit
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from model_improved import get_model
from postprocessing import apply_all_filters, get_filter_config
from postprocessing_ultra import apply_ultra_precise_filters, ULTRA_PRECISE_CONFIG
from postprocessing_extreme import apply_extreme_precision_filters, EXTREME_PRECISION_CONFIG


def load_audio_and_create_spectrogram(audio_path, sr=22050, n_bins=84, hop_length=512):
    """Load audio and create CQT spectrogram"""
    # Load audio
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    
    # Create CQT spectrogram
    cqt = librosa.cqt(
        y, 
        sr=sr, 
        hop_length=hop_length,
        n_bins=n_bins,
        bins_per_octave=12
    )
    
    # Convert to dB scale
    cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
    
    return cqt_db, len(y) / sr  # Return spectrogram and duration


def predict_notes(model, spectrogram, device, threshold=0.5, batch_size=256):
    """
    Predict notes from spectrogram
    
    Args:
        model: Trained model
        spectrogram: (freq, time) numpy array
        device: torch device
        threshold: Prediction threshold
        batch_size: Sequence length for processing
        
    Returns:
        predictions: (time, 88) binary array of note predictions
        probabilities: (time, 88) probability array
    """
    model.eval()
    
    freq_bins, total_frames = spectrogram.shape
    
    # Process in chunks
    all_probs = []
    
    with torch.no_grad():
        for start_idx in range(0, total_frames, batch_size):
            end_idx = min(start_idx + batch_size, total_frames)
            
            # Extract chunk
            chunk = spectrogram[:, start_idx:end_idx]
            
            # Pad if necessary
            if chunk.shape[1] < batch_size:
                pad_width = batch_size - chunk.shape[1]
                chunk = np.pad(chunk, ((0, 0), (0, pad_width)), mode='constant')
            
            # Prepare input: (1, 1, freq, time)
            spec_tensor = torch.FloatTensor(chunk).unsqueeze(0).unsqueeze(0)
            spec_tensor = spec_tensor.to(device)
            
            # Get predictions
            output = model(spec_tensor)  # (1, time, 88)
            output = output[0].cpu().numpy()  # (time, 88)
            
            # Only keep the valid part (not padded)
            valid_length = end_idx - start_idx
            output = output[:valid_length, :]
            
            all_probs.append(output)
    
    # Concatenate all chunks
    logits = np.concatenate(all_probs, axis=0)  # (total_time, 88)
    
    # Apply sigmoid to get probabilities
    probabilities = expit(logits)
    
    # Apply threshold
    predictions = (probabilities > threshold).astype(int)
    
    return predictions, probabilities


def visualize_predictions(spectrogram, predictions, probabilities, 
                         duration, save_path=None, midi_offset=21):
    """Visualize spectrogram with predicted notes"""
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    # 1. Spectrogram
    ax = axes[0]
    img = ax.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
    ax.set_title('Input Spectrogram (CQT)')
    ax.set_ylabel('Frequency Bins')
    ax.set_xlabel('Time Frames')
    plt.colorbar(img, ax=ax)
    
    # 2. Prediction probabilities
    ax = axes[1]
    img = ax.imshow(probabilities.T, aspect='auto', origin='lower', 
                    cmap='hot', vmin=0, vmax=1)
    ax.set_title('Note Prediction Probabilities')
    ax.set_ylabel('MIDI Note')
    ax.set_xlabel('Time Frames')
    ax.set_yticks(np.arange(0, 88, 12))
    ax.set_yticklabels([f'{midi_offset + i}' for i in range(0, 88, 12)])
    plt.colorbar(img, ax=ax, label='Probability')
    
    # 3. Binary predictions (piano roll)
    ax = axes[2]
    img = ax.imshow(predictions.T, aspect='auto', origin='lower', 
                    cmap='binary', vmin=0, vmax=1)
    ax.set_title('Predicted Piano Roll (Binary)')
    ax.set_ylabel('MIDI Note')
    ax.set_xlabel('Time Frames')
    ax.set_yticks(np.arange(0, 88, 12))
    ax.set_yticklabels([f'{midi_offset + i}' for i in range(0, 88, 12)])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()


def midi_to_note_name(midi_note):
    """Convert MIDI number to note name"""
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_note // 12) - 1
    note = note_names[midi_note % 12]
    return f"{note}{octave}"


def extract_note_events(predictions, hop_length=512, sr=22050, midi_offset=21):
    """
    Extract note on/off events from predictions
    
    Returns:
        List of (note_number, onset_time, offset_time) tuples
    """
    frame_duration = hop_length / sr
    notes = []
    
    for note_idx in range(predictions.shape[1]):
        note_frames = predictions[:, note_idx]
        
        # Find note onsets and offsets
        is_note_on = False
        onset_frame = 0
        
        for frame_idx in range(len(note_frames)):
            if note_frames[frame_idx] == 1 and not is_note_on:
                # Note onset
                onset_frame = frame_idx
                is_note_on = True
            elif note_frames[frame_idx] == 0 and is_note_on:
                # Note offset
                offset_frame = frame_idx
                onset_time = onset_frame * frame_duration
                offset_time = offset_frame * frame_duration
                midi_note = note_idx + midi_offset
                notes.append((midi_note, onset_time, offset_time))
                is_note_on = False
        
        # Handle note that extends to end
        if is_note_on:
            offset_time = len(note_frames) * frame_duration
            onset_time = onset_frame * frame_duration
            midi_note = note_idx + midi_offset
            notes.append((midi_note, onset_time, offset_time))
    
    return sorted(notes, key=lambda x: x[1])  # Sort by onset time


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict notes from audio file')
    parser.add_argument('audio_file', type=str, help='Path to audio file')
    parser.add_argument('--threshold', type=float, default=None, 
                       help='Prediction threshold (default: from config)')
    parser.add_argument('--model-type', type=str, default='improved',
                       choices=['simple', 'improved', 'hybrid'],
                       help='Model architecture to use')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization')
    parser.add_argument('--save-viz', type=str, default=None,
                       help='Save visualization to file')
    parser.add_argument('--filter', type=str, default='ultra',
                       choices=['none', 'light', 'moderate', 'aggressive', 'ultra', 'extreme'],
                       help='Post-processing filter strength: ultra for balanced, extreme for maximum precision (default: ultra)')
    
    args = parser.parse_args()
    
    # Load config
    config = Config()
    threshold = args.threshold if args.threshold else config.PREDICTION_THRESHOLD
    
    # Setup device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"\n🤖 Loading {args.model_type} model...")
    model = get_model(config, model_type=args.model_type)
    
    # Load checkpoint
    checkpoint_path = args.checkpoint if args.checkpoint else "checkpoints/best_model.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint['epoch']}")
    else:
        print(f"⚠️ Checkpoint not found: {checkpoint_path}")
        print("Using untrained model!")
    
    # Load audio and create spectrogram
    print(f"\n🎵 Processing audio: {args.audio_file}")
    spectrogram, duration = load_audio_and_create_spectrogram(args.audio_file)
    print(f"Audio duration: {duration:.2f}s")
    print(f"Spectrogram shape: {spectrogram.shape}")
    
    # Make predictions
    print(f"\n🔮 Predicting notes (threshold={threshold})...")
    predictions, probabilities = predict_notes(
        model, spectrogram, device, threshold=threshold
    )
    
    # Apply post-processing filters to reduce noise
    if args.filter == 'ultra':
        print(f"\n🎯 Applying ULTRA-PRECISE noise reduction filters...")
        predictions, filter_stats = apply_ultra_precise_filters(
            predictions, probabilities, ULTRA_PRECISE_CONFIG
        )
    elif args.filter == 'extreme':
        print(f"\n🔥 Applying EXTREME PRECISION noise reduction filters...")
        print(f"   ⚠️  WARNING: Maximum noise removal - will miss many real notes!")
        predictions, filter_stats = apply_extreme_precision_filters(
            predictions, probabilities, EXTREME_PRECISION_CONFIG
        )
    elif args.filter != 'none':
        print(f"\n🧹 Applying '{args.filter}' noise reduction filters...")
        filter_config = get_filter_config(args.filter)
        predictions, filter_stats = apply_all_filters(
            predictions, probabilities, filter_config
        )
    
    # Extract note events
    note_events = extract_note_events(predictions)
    
    # Print results
    print(f"\n📊 Results:")
    print(f"  Total frames: {predictions.shape[0]}")
    print(f"  Total notes detected: {len(note_events)}")
    print(f"  Active frames: {(predictions.sum(axis=1) > 0).sum()}")
    print(f"  Average notes per active frame: {predictions.sum() / max((predictions.sum(axis=1) > 0).sum(), 1):.2f}")
    
    if len(note_events) > 0:
        print(f"\n🎹 Detected Notes:")
        for i, (midi_note, onset, offset) in enumerate(note_events[:20]):  # Show first 20
            note_name = midi_to_note_name(midi_note)
            duration = offset - onset
            print(f"  {i+1}. {note_name} (MIDI {midi_note}): {onset:.3f}s - {offset:.3f}s ({duration:.3f}s)")
        
        if len(note_events) > 20:
            print(f"  ... and {len(note_events) - 20} more notes")
    else:
        print("\n⚠️ No notes detected! Try lowering the threshold.")
    
    # Visualization
    if args.visualize or args.save_viz:
        print("\n📈 Creating visualization...")
        visualize_predictions(
            spectrogram, predictions, probabilities, 
            duration, save_path=args.save_viz
        )


if __name__ == "__main__":
    main()
