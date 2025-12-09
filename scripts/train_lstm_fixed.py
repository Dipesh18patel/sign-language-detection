# Scripts/train_lstm_fixed.py   ← REPLACE THE WHOLE FILE WITH THIS
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# YOUR EXACT FOLDER NAMES (lowercase + underscore)
ACTIONS = [
    "hello",
    "no",
    "see_you_tommrow",
    "thank_you",
    "yes"
]

# FULL CORRECT PATH — SAME AS WE USED FOR EXTRACTION
DATA_PATH = r"D:\College\sign_language_project\Data"

label_map = {label: i for i, label in enumerate(ACTIONS)}

print("Loading keypoints sequences...")
sequences, labels = [], []
total_loaded = 0

for action in ACTIONS:
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        print(f"Missing folder: {action}")
        continue

    count = 0
    for seq_folder in os.listdir(action_path):
        seq_path = os.path.join(action_path, seq_folder)
        npy_file = os.path.join(seq_path, "keypoints.npy")

        if os.path.isfile(npy_file):
            try:
                data = np.load(npy_file)
                # Pad or cut to fixed length of 30 frames
                if len(data) < 30:
                    pad = np.zeros((30 - len(data), 84))
                    data = np.vstack([data, pad])
                else:
                    data = data[:30]
                sequences.append(data)
                labels.append(label_map[action])
                count += 1
                total_loaded += 1
            except Exception as e:
                print(f"Error loading {npy_file}: {e}")

    print(f"{action}: {count} sequences loaded")

if total_loaded == 0:
    print("NO DATA FOUND! Run the extraction script first!")
    exit()

print(f"\nTotal sequences loaded: {total_loaded}")
X = np.array(sequences)
y = to_categorical(labels, num_classes=len(ACTIONS))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Simple but powerful LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 84)),
    Dropout(0.3),
    LSTM(128, return_sequences=False, activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(ACTIONS), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

print("\nTraining started...")
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# Save model
os.makedirs(r"D:\College\sign_language_project\models", exist_ok=True)
model.save(r"D:\College\sign_language_project\models\sign_language_model.h5")
print("\nMODEL SAVED SUCCESSFULLY!")
print("Now run live demo:")
print("python Scripts/live_demo.py")