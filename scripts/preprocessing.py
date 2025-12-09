# Scripts/preprocessing.py
import cv2
import mediapipe as mp
import numpy as np

class SignLanguageProcessor:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb)
        return frame, results

    def draw_landmarks(self, frame, results):
        self.mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)
        self.mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)
        self.mp_drawing.draw_landmarks(frame, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS)

    def normalize_keypoints(self, results, h, w):
        pose = results.pose_landmarks
        lh = results.left_hand_landmarks
        rh = results.right_hand_landmarks

        def extract(part):
            if part is None: return np.zeros((21, 2))
            return np.array([[lm.x, lm.y] for lm in part.landmark])

        left = extract(lh)
        right = extract(rh)

        if pose:
            ls = np.array([pose.landmark[11].x, pose.landmark[11].y])
            rs = np.array([pose.landmark[12].x, pose.landmark[12].y])
            center = (ls + rs) / 2
            scale = np.linalg.norm(ls - rs) + 1e-6
            left = (left - center) / scale
            right = (right - center) / scale

        return np.concatenate([left.flatten(), right.flatten()]).astype(np.float32)