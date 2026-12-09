import numpy as np
import os
import json

def parse_txt_annotations(txt_path):
    """
    Parse TXT file with format: onset_time offset_time pitch
    
    Returns:
        List of notes: [(onset, offset, pitch), ...]
    """
    notes = []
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
                    continue  # Skip malformed lines
    return notes


def create_frame_labels(notes, num_frames, sr=22050, hop_length=512, 
                        min_midi=21, max_midi=108):
    """
    Create frame-level multi-hot labels from note annotations
    
    Returns:
        labels: Binary matrix [num_frames x 88] (88 piano keys)
    """
    num_pitches = max_midi - min_midi + 1  # 88 piano keys
    labels = np.zeros((num_frames, num_pitches), dtype=np.float32)
    
    # Convert time to frame indices
    for onset, offset, pitch in notes:
        if pitch < min_midi or pitch > max_midi:
            continue  # Skip notes outside piano range
        
        # Convert times to frame indices
        onset_frame = int(onset * sr / hop_length)
        offset_frame = int(offset * sr / hop_length)
        
        # Clip to valid range
        onset_frame = max(0, min(onset_frame, num_frames - 1))
        offset_frame = max(0, min(offset_frame, num_frames - 1))
        
        # Pitch index (0-87 for piano keys)
        pitch_idx = pitch - min_midi
        
        # Mark all frames where this note is active
        labels[onset_frame:offset_frame + 1, pitch_idx] = 1.0
    
    return labels


def batch_create_labels(txt_folder, spec_metadata_path, output_folder):
    """Create labels for all TXT files matching spectrograms"""
    os.makedirs(output_folder, exist_ok=True)
    
    # Load spectrogram metadata
    with open(spec_metadata_path, 'r') as f:
        spec_metadata = json.load(f)
    
    label_info = []
    
    for i, spec_meta in enumerate(spec_metadata, 1):
        # Get corresponding TXT file
        wav_filename = spec_meta['filename']
        txt_filename = wav_filename.replace('.wav', '.txt')
        txt_path = os.path.join(txt_folder, txt_filename)
        
        if not os.path.exists(txt_path):
            print(f"⚠ [{i}/{len(spec_metadata)}] Warning: TXT file not found: {txt_filename}")
            continue
        
        # Check if already processed
        label_filename = txt_filename.replace('.txt', '_labels.npy')
        label_path = os.path.join(output_folder, label_filename)
        
        if os.path.exists(label_path):
            labels = np.load(label_path)
            print(f"⊙ [{i}/{len(spec_metadata)}] Skipped (exists): {txt_filename}")
        else:
            # Parse annotations
            notes = parse_txt_annotations(txt_path)
            
            # Create labels
            num_frames = spec_meta['num_frames']
            sr = spec_meta['sr']
            hop_length = spec_meta['hop_length']
            
            labels = create_frame_labels(notes, num_frames, sr, hop_length)
            
            # Save labels
            np.save(label_path, labels)
        
        # Statistics
        active_frames = np.sum(labels.sum(axis=1) > 0)
        avg_polyphony = labels.sum() / active_frames if active_frames > 0 else 0
        num_notes = len(parse_txt_annotations(txt_path))
        
        label_info.append({
            'txt_file': txt_filename,
            'label_path': label_path,
            'num_notes': num_notes,
            'num_frames': spec_meta['num_frames'],
            'active_frames': int(active_frames),
            'avg_polyphony': float(avg_polyphony),
            'spectrogram_path': spec_meta['spectrogram_path']
        })
        
        if not os.path.exists(label_path) or i == 1:  # Print first or newly created
            print(f"✓ [{i}/{len(spec_metadata)}] {txt_filename}: {num_notes} notes, "
                  f"{active_frames}/{labels.shape[0]} active frames, avg polyphony: {avg_polyphony:.2f}")
    
    # Save label metadata
    metadata_path = os.path.join(output_folder, 'label_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(label_info, f, indent=2)
    
    print(f"\nCreated labels for {len(label_info)} files!")
    
    # Print summary
    total_notes = sum([info['num_notes'] for info in label_info])
    avg_polyphony = np.mean([info['avg_polyphony'] for info in label_info])
    print(f"Total notes: {total_notes}")
    print(f"Average polyphony: {avg_polyphony:.2f}")
    
    return label_info


if __name__ == "__main__":
    # Get the project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Process TRAIN set
    print("=" * 50)
    print("PROCESSING TRAIN SET")
    print("=" * 50)
    train_txt_folder = os.path.join(project_root, "train")
    train_spec_metadata = os.path.join(project_root, "processed_data", "train", "spectrograms", "metadata.json")
    train_label_folder = os.path.join(project_root, "processed_data", "train", "labels")
    batch_create_labels(train_txt_folder, train_spec_metadata, train_label_folder)
    
    # Process TEST set
    print("\n" + "=" * 50)
    print("PROCESSING TEST SET")
    print("=" * 50)
    test_txt_folder = os.path.join(project_root, "test")
    test_spec_metadata = os.path.join(project_root, "processed_data", "test", "spectrograms", "metadata.json")
    test_label_folder = os.path.join(project_root, "processed_data", "test", "labels")
    batch_create_labels(test_txt_folder, test_spec_metadata, test_label_folder)
    
    print("\n" + "=" * 50)
    print("ALL LABEL CREATION COMPLETE!")
    print("=" * 50)