import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import sys

# ============================================================
# Locate model file
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "video_model.keras")

if not os.path.exists(MODEL_PATH):
    print("❌ Model not found at:")
    print(MODEL_PATH)
    print("\nTrain it first using:")
    print("python train_video_model.py")
    sys.exit(1)

print("✓ Loading model:", MODEL_PATH)
model = keras.models.load_model(MODEL_PATH)


# ============================================================
# Extract Frames
# ============================================================
def extract_16_frames(video_path, img_size=112):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video.")
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 16:
        print("❌ Not enough frames (<16)")
        return None

    indices = np.linspace(0, total - 1, 16, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None

        frame = cv2.resize(frame, (img_size, img_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return np.array(frames)


# ============================================================
# Predict
# ============================================================
def predict_video(video_path):
    print("\nProcessing:", video_path)
    frames = extract_16_frames(video_path)

    if frames is None:
        return

    inp = frames.astype("float32") / 255.0
    inp = np.expand_dims(inp, axis=0)

    pred = model.predict(inp, verbose=0)[0][0]

    if pred >= 0.5:
        label = "FAKE"
        confidence = pred * 100
    else:
        label = "REAL"
        confidence = (1 - pred) * 100

    print("\n===============================")
    print(f" RESULT: {label} ({confidence:.2f}%)")
    print("===============================")


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Usage:")
        print('python predict.py "path/to/video.mp4"')
    else:
        predict_video(sys.argv[1])
