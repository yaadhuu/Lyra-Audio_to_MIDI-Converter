import os
import shutil
from moviepy.editor import VideoFileClip

# --- USER CONFIGURATION ---
SOURCE_FOLDER = r'D:\Downloads2\OMAPS-main\OMAPS-main\test'
DEST_FOLDER = r'D:\Downloads2\OMAPS-main\OMAPS-main\train_under_30'
MAX_DURATION = 120  # seconds (1 min 30 sec)

# Ensure destination folder exists
os.makedirs(DEST_FOLDER, exist_ok=True)

# Walk through source folder
for root, _, files in os.walk(SOURCE_FOLDER):
    for file in files:
        if file.lower().endswith(".mp4"):
            file_path = os.path.join(root, file)
            try:
                # Get video duration
                with VideoFileClip(file_path) as clip:
                    duration = clip.duration

                # Check if duration <= 1m30s
                if duration <= MAX_DURATION:
                    dest_path = os.path.join(DEST_FOLDER, file)
                    shutil.copy2(file_path, dest_path)
                    print(f"✅ Copied: {file} ({duration:.2f}s)")
                else:
                    print(f"⏩ Skipped: {file} ({duration:.2f}s > 90s)")
            except Exception as e:
                print(f"⚠️ Error processing {file}: {e}")

print("\n✅ Done! All videos ≤ 1min30s copied.")
