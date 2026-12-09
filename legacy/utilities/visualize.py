import numpy as np
import matplotlib.pyplot as plt
import json
import os
import librosa
import librosa.display

def visualize_single_sample(sample_name, data_split='train'):
    """
    Visualize a single training/test sample with its spectrogram, labels, and statistics
    
    Args:
        sample_name: Name without extension (e.g., '001', '002')
        data_split: 'train' or 'test'
    """
    # Get paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    spec_path = os.path.join(project_root, "processed_data", data_split, "spectrograms", f"{sample_name}_cqt.npy")
    label_path = os.path.join(project_root, "processed_data", data_split, "labels", f"{sample_name}_labels.npy")
    spec_metadata_path = os.path.join(project_root, "processed_data", data_split, "spectrograms", "metadata.json")
    label_metadata_path = os.path.join(project_root, "processed_data", data_split, "labels", "label_metadata.json")
    txt_path = os.path.join(project_root, data_split, f"{sample_name}.txt")
    
    # Check if files exist
    if not os.path.exists(spec_path):
        print(f"❌ Spectrogram not found: {spec_path}")
        return
    if not os.path.exists(label_path):
        print(f"❌ Labels not found: {label_path}")
        return
    
    # Load data
    spectrogram = np.load(spec_path)
    labels = np.load(label_path)
    
    # Load metadata
    with open(spec_metadata_path, 'r') as f:
        spec_metadata = json.load(f)
    with open(label_metadata_path, 'r') as f:
        label_metadata = json.load(f)
    
    # Find metadata for this sample
    spec_meta = next((m for m in spec_metadata if f"{sample_name}.wav" in m['filename']), None)
    label_meta = next((m for m in label_metadata if f"{sample_name}.txt" in m['txt_file']), None)
    
    # Parse original annotations
    notes = []
    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        onset = float(parts[0])
                        offset = float(parts[1])
                        pitch = int(parts[2])
                        notes.append((onset, offset, pitch))
                    except ValueError:
                        continue
    
    # Calculate statistics
    sr = spec_meta['sr'] if spec_meta else 22050
    hop_length = spec_meta['hop_length'] if spec_meta else 512
    duration = spec_meta['duration'] if spec_meta else 0
    num_frames = spectrogram.shape[1]
    
    active_frames = np.sum(labels.sum(axis=1) > 0)
    total_notes_in_labels = int(labels.sum())
    avg_polyphony = total_notes_in_labels / active_frames if active_frames > 0 else 0
    
    # Get pitch range
    active_pitches = np.where(labels.sum(axis=0) > 0)[0] + 21  # +21 for MIDI offset
    min_pitch = active_pitches.min() if len(active_pitches) > 0 else 0
    max_pitch = active_pitches.max() if len(active_pitches) > 0 else 0
    
    # Print statistics
    print("=" * 70)
    print(f"📊 SAMPLE: {sample_name} ({data_split.upper()} SET)")
    print("=" * 70)
    print(f"📁 Spectrogram shape: {spectrogram.shape} (frequency x time)")
    print(f"📁 Label shape:       {labels.shape} (time x 88 piano keys)")
    print(f"⏱️  Duration:          {duration:.2f} seconds")
    print(f"🎵 Total notes:       {len(notes)}")
    print(f"🎹 Pitch range:       MIDI {min_pitch} to {max_pitch}")
    print(f"📊 Active frames:     {active_frames}/{num_frames} ({100*active_frames/num_frames:.1f}%)")
    print(f"🎼 Avg polyphony:     {avg_polyphony:.2f} notes/frame")
    print(f"🔊 Sample rate:       {sr} Hz")
    print(f"📏 Hop length:        {hop_length} samples")
    print("=" * 70)
    
    # Create visualization
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Spectrogram
    ax1 = plt.subplot(3, 1, 1)
    times = librosa.frames_to_time(np.arange(num_frames), sr=sr, hop_length=hop_length)
    img1 = librosa.display.specshow(spectrogram, x_axis='time', y_axis='cqt_note', 
                            sr=sr, hop_length=hop_length, ax=ax1, cmap='magma')
    ax1.set_title(f'CQT Spectrogram - {sample_name}', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Frequency (Note)')
    plt.colorbar(img1, ax=ax1, format='%+2.0f dB')
    
    # 2. Piano Roll (Labels)
    ax2 = plt.subplot(3, 1, 2)
    piano_roll = labels.T  # Transpose to (88 x time)
    im = ax2.imshow(piano_roll, aspect='auto', origin='lower', cmap='Blues', 
                    extent=[0, duration, 21, 109], interpolation='nearest')
    ax2.set_title('Piano Roll (Ground Truth Labels)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('MIDI Pitch')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(im, ax=ax2)
    
    # Add note names on y-axis
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    yticks = [21 + i*12 for i in range(8)]  # C notes
    ytick_labels = [f'{note_names[0]}{i}' for i in range(8)]
    ax2.set_yticks(yticks)
    ax2.set_yticklabels(ytick_labels)
    
    # 3. Note Activity Over Time
    ax3 = plt.subplot(3, 1, 3)
    notes_per_frame = labels.sum(axis=1)
    ax3.fill_between(times, notes_per_frame, alpha=0.7, color='steelblue')
    ax3.plot(times, notes_per_frame, color='navy', linewidth=1.5)
    ax3.set_title('Polyphony Over Time', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Time (seconds)')
    ax3.set_ylabel('Number of Active Notes')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, duration)
    
    # Add average line
    ax3.axhline(y=avg_polyphony, color='red', linestyle='--', 
                label=f'Average: {avg_polyphony:.2f}', linewidth=2)
    ax3.legend()
    
    plt.tight_layout()
    
    # Save figure
    output_dir = os.path.join(project_root, "utilities", "visualizations")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{sample_name}_{data_split}_visualization.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n💾 Visualization saved to: {output_path}")
    
    plt.show()


def list_available_samples(data_split='train'):
    """List all available samples in the dataset"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    spec_folder = os.path.join(project_root, "processed_data", data_split, "spectrograms")
    
    if not os.path.exists(spec_folder):
        print(f"❌ Folder not found: {spec_folder}")
        return []
    
    files = [f.replace('_cqt.npy', '') for f in os.listdir(spec_folder) if f.endswith('_cqt.npy')]
    files.sort()
    
    print(f"\n📂 Available samples in {data_split.upper()} set:")
    for i, f in enumerate(files, 1):
        print(f"  {i}. {f}")
    
    return files


if __name__ == "__main__":
    import sys
    
    # Default behavior: show first sample from train set
    sample_name = '001'
    data_split = 'train'
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        sample_name = sys.argv[1]
    if len(sys.argv) > 2:
        data_split = sys.argv[2]
    
    # List available samples
    print("\n" + "=" * 70)
    print("🎹 OMAPS Data Visualizer")
    print("=" * 70)
    
    list_available_samples('train')
    list_available_samples('test')
    
    # Visualize the sample
    print(f"\n🔍 Visualizing: {sample_name} from {data_split} set...")
    visualize_single_sample(sample_name, data_split)
    
    print("\n" + "=" * 70)
    print("✅ Done!")
    print("=" * 70)
    print("\n💡 Usage:")
    print("  python utilities/4_visualize_data.py [sample_name] [train|test]")
    print("\nExamples:")
    print("  python utilities/4_visualize_data.py 001 train")
    print("  python utilities/4_visualize_data.py 005 test")
    print("=" * 70)