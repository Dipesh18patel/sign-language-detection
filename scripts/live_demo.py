# Scripts/live_demo.py   ← FINAL 100% WORKING & BEAUTIFUL VERSION
import cv2
import numpy as np
from preprocessing import SignLanguageProcessor
from tensorflow.keras.models import load_model
from collections import deque

# === SETTINGS ===
MODEL_PATH = r"D:\College\sign_language_project\models\sign_language_model.h5"
ACTIONS = ["hello", "no", "see_you_tomorrow", "thank_you", "yes"]
DISPLAY_NAMES = ["HELLO", "NO", "SEE YOU TOMORROW", "THANK YOU", "YES"]

# Confidence thresholds (tuned for your data)
THRESHOLDS = {"hello": 0.70, "no": 0.60, "see_you_tomorrow": 0.75, "thank_you": 0.70, "yes": 0.50}

# Load model
print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded! Starting live recognition...\n")

processor = SignLanguageProcessor()
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

sequence = []                     # Current 45-frame window
history = deque(maxlen=12)        # Remember last 12 valid predictions
current_word = "SHOW A SIGN"
color = (0, 0, 255)               # Red when no sign

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame, results = processor.process_frame(frame)
    processor.draw_landmarks(frame, results)

    # Extract keypoints
    kp = processor.normalize_keypoints(results, frame.shape[0], frame.shape[1])
    sequence.append(kp)
    sequence = sequence[-45:]                     # Use 45 frames

    # Predict only when we have 45 frames
    if len(sequence) == 45:
        pred = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        conf = np.max(pred)
        idx = np.argmax(pred)
        word = ACTIONS[idx]
        threshold = THRESHOLDS.get(word, 0.7)

        if conf > threshold:
            history.append(word)
        else:
            history.append(None)

    # === SMOOTH PREDICTION LOGIC (bug fixed) ===
    if len(history) > 0 and history.count(history[-1]) > len(history)//2 and history[-1] is not None:
        current_word = DISPLAY_NAMES[ACTIONS.index(history[-1])]
        color = (0, 255, 0)           # GREEN when sign detected
        bg_color = (0, 80, 0)
    else:
        current_word = "SHOW A SIGN"
        color = (0, 0, 255)           # RED when no sign
        bg_color = (80, 0, 0)

    # === DISPLAY ===
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (1280, 140), bg_color, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, current_word, (40, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 6, cv2.LINE_AA)

    cv2.putText(frame, "Press Q to quit", (950, 700),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

    cv2.imshow("Live Sign Language Recognition - PERFECT", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Live demo closed. Great job!")