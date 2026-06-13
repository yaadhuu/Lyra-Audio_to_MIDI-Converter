import librosa
import numpy as np
import os
import json

def generate_cqt_spectrogram(wav_path, sr=22050, hop_length=512, n_bins=84, bins_per_octave=12):
    """
    Generate CQT spectrogram from audio file
    
    Returns:
        cqt: CQT spectrogram (frequency x time)
        times: Time stamps for each frame
    """
    # Load audio
    y, sr = librosa.load(wav_path, sr=sr, mono=True)
    
    # Generate CQT
    cqt = librosa.cqt(y, sr=sr, hop_length=hop_length, 
                      n_bins=n_bins, bins_per_octave=bins_per_octave)
    
    # Convert to magnitude (dB scale)
    cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
    
    # Normalize to [0, 1]
    cqt_normalized = (cqt_db - cqt_db.min()) / (cqt_db.max() - cqt_db.min() + 1e-8)
    
    # Get time stamps for each frame
    times = librosa.frames_to_time(np.arange(cqt_normalized.shape[1]), 
                                     sr=sr, hop_length=hop_length)
    
    return cqt_normalized, times, sr, hop_length


def batch_generate_spectrograms(wav_folder, output_folder):
    """Generate spectrograms for all WAV files"""
    os.makedirs(output_folder, exist_ok=True)
    
    wav_files = sorted([f for f in os.listdir(wav_folder) if f.endswith('.wav')])
    print(f"\nProcessing {len(wav_files)} WAV files...")
    
    metadata = []
    
    for i, wav_file in enumerate(wav_files, 1):
        wav_path = os.path.join(wav_folder, wav_file)
        
        # Check if already processed
        npy_filename = wav_file.replace('.wav', '_cqt.npy')
        npy_path = os.path.join(output_folder, npy_filename)
        
        if os.path.exists(npy_path):
            # Load existing to get metadata
            cqt = np.load(npy_path)
            sr, hop_length = 22050, 512  # defaults
            times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop_length)
            print(f"⊙ [{i}/{len(wav_files)}] Skipped (exists): {wav_file}")
        else:
            # Generate spectrogram
            cqt, times, sr, hop_length = generate_cqt_spectrogram(wav_path)
            
            # Save
            np.save(npy_path, cqt)
            print(f"✓ [{i}/{len(wav_files)}] {wav_file}: shape={cqt.shape}, duration={times[-1]:.2f}s")
        
        # Store metadata
        metadata.append({
            'filename': wav_file,
            'spectrogram_path': npy_path,
            'duration': float(times[-1]),
            'num_frames': int(cqt.shape[1]),
            'sr': int(sr),
            'hop_length': int(hop_length)
        })
    
    # Save metadata
    metadata_path = os.path.join(output_folder, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nGenerated {len(metadata)} spectrograms!")
    
    # Print summary
    total_duration = sum([m['duration'] for m in metadata])
    print(f"Total duration: {total_duration/60:.2f} minutes")
    print(f"Average duration: {total_duration/len(metadata):.2f} seconds")
    
    return metadata


if __name__ == "__main__":
    # Get the project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Process TRAIN set
    print("=" * 50)
    print("PROCESSING TRAIN SET")
    print("=" * 50)
    train_wav_folder = os.path.join(project_root, "processed_data", "train", "wavs")
    train_spec_folder = os.path.join(project_root, "processed_data", "train", "spectrograms")
    batch_generate_spectrograms(train_wav_folder, train_spec_folder)
    
    # Process TEST set
    print("\n" + "=" * 50)
    print("PROCESSING TEST SET")
    print("=" * 50)
    test_wav_folder = os.path.join(project_root, "processed_data", "test", "wavs")
    test_spec_folder = os.path.join(project_root, "processed_data", "test", "spectrograms")
    batch_generate_spectrograms(test_wav_folder, test_spec_folder)
    
    print("\n" + "=" * 50)
    print("ALL SPECTROGRAM GENERATION COMPLETE!")
    print("=" * 50)