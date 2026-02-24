import os
import glob
import numpy as np
import librosa
from pathlib import Path
from functools import lru_cache
from multiprocessing import Pool
import gc
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import logging

# ============================================================
# FIXED LOGGER
# ============================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# CONFIG
# ============================================================
class AudioConfig:
    SR = 16000
    DURATION = 3.0
    N_MELS = 128
    IMG_SIZE = (128, 128)
    BATCH_SIZE = 16
    EPOCHS = 20
    LEARNING_RATE = 1e-4

    BASE = Path(__file__).resolve().parent
    REAL_DIR = BASE.parent / "dataset" / "audio" / "real"
    FAKE_DIR = BASE.parent / "dataset" / "audio" / "fake"

    MODEL_DIR = BASE / "models"
    MODEL_PATH = MODEL_DIR / "audio_model.keras"

    WORKERS = max(1, os.cpu_count() // 2)

CONFIG = AudioConfig()

CONFIG.MODEL_DIR.mkdir(exist_ok=True)

# ============================================================
# AUDIO PROCESSING
# ============================================================
@lru_cache(maxsize=256)
def load_audio(path: str):
    try:
        y, _ = librosa.load(path, sr=CONFIG.SR, mono=True, duration=CONFIG.DURATION)
        target = int(CONFIG.SR * CONFIG.DURATION)
        if len(y) < target:
            y = np.pad(y, (0, target - len(y)))
        else:
            y = y[:target]
        return y
    except:
        return None


def audio_to_mel(y):
    mel = librosa.feature.melspectrogram(y=y, sr=CONFIG.SR, n_mels=CONFIG.N_MELS)
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - mel.min()) / (mel.max() - mel.min() + 1e-8)

    mel = mel[: CONFIG.IMG_SIZE[0], : CONFIG.IMG_SIZE[1]]

    mel = np.stack([mel] * 3, axis=-1)
    return mel.astype("float32")


def process_audio_job(job):
    path, label = job
    print("Processing:", path)

    y = load_audio(path)
    if y is None:
        return None

    mel = audio_to_mel(y)
    return mel, label

# ============================================================
# DATA LOADING
# ============================================================
def load_dataset():
    real_files = sorted(glob.glob(str(CONFIG.REAL_DIR / "*.wav")))
    fake_files = sorted(glob.glob(str(CONFIG.FAKE_DIR / "*.wav")))

    count = min(len(real_files), len(fake_files))
    real_files = real_files[:count]
    fake_files = fake_files[:count]

    jobs = [(p, 0) for p in real_files] + [(p, 1) for p in fake_files]

    X, y = [], []

    with Pool(CONFIG.WORKERS) as pool:
        for result in pool.imap_unordered(process_audio_job, jobs):
            if result:
                mel, label = result
                X.append(mel)
                y.append(label)

    return np.array(X), np.array(y)

# ============================================================
# MODEL
# ============================================================
def create_model(input_shape):
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG.LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ============================================================
# TRAINING
# ============================================================
def train_audio():
    logger.info("Loading dataset...")
    X, y = load_dataset()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y
    )

    model = create_model(X.shape[1:])

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG.EPOCHS,
        batch_size=CONFIG.BATCH_SIZE,
    )

    # Save using SAME folder style as video predict.py
    CONFIG.MODEL_DIR.mkdir(exist_ok=True)
    model.save(str(CONFIG.MODEL_PATH))

    logger.info(f"Model saved → {CONFIG.MODEL_PATH}")

    return model

# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    train_audio()
