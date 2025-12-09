# Scripts/extract_keypoints_from_videos.py   ← REPLACE EVERYTHING WITH THIS
import cv2
import numpy as np
import os
from preprocessing import SignLanguageProcessor

# EXACT FOLDER NAMES (lowercase + underscore) — as you have
ACTIONS = [
    "hello",
    "no",
    "see_you_tommrow",
    "thank_you",
    "yes"
]

# CORRECT ABSOLUTE PATH — THIS IS THE FIX!
DATA_PATH = r"D:\College\sign_language_project\Data"   # ← FULL PATH, NO MISTAKES

processor = SignLanguageProcessor()

print("STARTING KEYPOINT EXTRACTION...")
print(f"Looking in: {DATA_PATH}\n")

total = 0

for action in ACTIONS:
    action_path = os.path.join(DATA_PATH, action)
    
    if not os.path.exists(action_path):
        print(f"MISSING FOLDER: {action_path}")
        continue
    
    print(f"FOUND & PROCESSING: {action}")
    videos = [f for f in os.listdir(action_path) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm'))]
    
    if not videos:
        print("  No video files found!")
        continue
    
    for i, video_file in enumerate(videos):
        video_path = os.path.join(action_path, video_file)
        cap = cv2.VideoCapture(video_path)
        sequence = []
        
        print(f"  → {video_file} ({i}) ... ", end="")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame, results = processor.process_frame(frame)
            kp = processor.normalize_keypoints(results, frame.shape[0], frame.shape[1])
            sequence.append(kp)
        
        cap.release()
        
        # Save inside the action folder as 0/, 1/, 2/...
        seq_folder = os.path.join(action_path, str(i))
        os.makedirs(seq_folder, exist_ok=True)
        np.save(os.path.join(seq_folder, "keypoints.npy"), np.array(sequence))
        
        print(f"SAVED ({len(sequence)} frames)")
        total += 1

print(f"\nEXTRACTION COMPLETE! Processed {total} videos.")
print("Now run:")
print("   python Scripts/train_lstm_fixed.py")