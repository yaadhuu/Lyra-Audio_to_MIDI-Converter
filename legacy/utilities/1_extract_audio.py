import os
import librosa
import soundfile as sf

def extract_audio_from_mp4(mp4_path, output_wav_path):
    """Extract audio from MP4 and save as WAV file using librosa."""
    try:
        # Load audio from video file (librosa uses ffmpeg backend)
        y, sr = librosa.load(mp4_path, sr=44100, mono=True)
        # Save as WAV
        sf.write(output_wav_path, y, sr, subtype='PCM_16')
        print(f"✓ Extracted: {os.path.basename(mp4_path)}")
        return True
    except Exception as e:
        print(f"✗ Error extracting {mp4_path}: {e}")
        return False


def batch_extract_audio(mp4_folder, wav_output_folder):
    """Extract audio from all MP4 files in a folder."""
    os.makedirs(wav_output_folder, exist_ok=True)
    
    mp4_files = sorted([f for f in os.listdir(mp4_folder) if f.endswith('.mp4')])
    print(f"\nFound {len(mp4_files)} MP4 files in {mp4_folder}")
    
    success_count = 0
    for mp4_file in mp4_files:
        mp4_path = os.path.join(mp4_folder, mp4_file)
        wav_filename = mp4_file.replace('.mp4', '.wav')
        wav_path = os.path.join(wav_output_folder, wav_filename)
        
        # Skip if already exists
        if os.path.exists(wav_path):
            print(f"⊙ Skipped (exists): {wav_filename}")
            success_count += 1
            continue
        
        if extract_audio_from_mp4(mp4_path, wav_path):
            success_count += 1
    
    print(f"\nExtraction complete! {success_count}/{len(mp4_files)} files processed.")
    return success_count


if __name__ == "__main__":
    # Get the project root (OMAPS-MAIN)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)  # Go up one level from utilities/
    
    # Process TRAIN set
    print("=" * 50)
    print("PROCESSING TRAIN SET")
    print("=" * 50)
    train_mp4_folder = os.path.join(project_root, "train")
    train_wav_folder = os.path.join(project_root, "processed_data", "train", "wavs")
    batch_extract_audio(train_mp4_folder, train_wav_folder)
    
    # Process TEST set
    print("\n" + "=" * 50)
    print("PROCESSING TEST SET")
    print("=" * 50)
    test_mp4_folder = os.path.join(project_root, "test")
    test_wav_folder = os.path.join(project_root, "processed_data", "test", "wavs")
    batch_extract_audio(test_mp4_folder, test_wav_folder)
    
    print("\n" + "=" * 50)
    print("ALL AUDIO EXTRACTION COMPLETE!")
    print("=" * 50)
