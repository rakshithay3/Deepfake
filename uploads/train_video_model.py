import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from pathlib import Path
import logging
from typing import Optional, Tuple, List, Dict, Any
from functools import lru_cache
from multiprocessing import Pool, cpu_count
import json
from dataclasses import dataclass
import gc

# ============================================================
# CONFIG
# ============================================================
@dataclass
class DataConfig:
    num_frames: int = 16
    img_size: int = 112
    video_limit: int = 200
    test_size: float = 0.2
    validation_split: float = 0.15
    workers: int = max(1, cpu_count() // 2)  # SAFE multiprocessing


@dataclass
class TrainingConfig:
    batch_size: int = 8
    epochs: int = 10
    learning_rate: float = 0.0005
    dropout_rate: float = 0.3


@dataclass
class ModelConfig:
    conv_filters: List[int] = None
    dense_units: List[int] = None

    def __post_init__(self):
        if self.conv_filters is None:
            self.conv_filters = [32, 64, 128]
        if self.dense_units is None:
            self.dense_units = [256, 64]


CONFIG = {
    "data": DataConfig(),
    "training": TrainingConfig(),
    "model": ModelConfig()
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# FRAME EXTRACTION
# ============================================================
def extract_frames(video_path, num_frames, img_size):
    print(f"Processing: {video_path}")  # PATCH: show progress

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 4:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return None

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (img_size, img_size))
        frames.append(frame.astype("float32") / 255.0)

    cap.release()
    return np.array(frames)

# ============================================================
# MULTIPROCESSING WRAPPER
# ============================================================
def process_video_job(job):
    video_path, label, num_frames, img_size = job
    frames = extract_frames(video_path, num_frames, img_size)
    return (frames, label) if frames is not None else None

# ============================================================
# DATASET MANAGER — FAST MULTIPROCESS VERSION
# ============================================================
class SmartDatasetManager:
    def __init__(self, config: DataConfig):
        self.config = config

    def discover(self, base_path):
        base_path = Path(base_path)
        real = sorted((base_path / "real").glob("*.mp4"))
        fake = sorted((base_path / "fake").glob("*.mp4"))

        limit = self.config.video_limit
        return real[:limit], fake[:limit]

    def load_dataset(self, base_path):
        real, fake = self.discover(base_path)

        jobs = []
        for v in real:
            jobs.append((str(v), 0, self.config.num_frames, self.config.img_size))
        for v in fake:
            jobs.append((str(v), 1, self.config.num_frames, self.config.img_size))

        logger.info(f"Starting multiprocessing with {self.config.workers} workers...")

        X, y = [], []
        with Pool(self.config.workers) as pool:
            for result in pool.imap_unordered(process_video_job, jobs):
                if result:
                    frames, label = result
                    X.append(frames)
                    y.append(label)

        return np.array(X), np.array(y)

# ============================================================
# MODEL
# ============================================================
def create_model(cfg: ModelConfig):
    inputs = keras.Input(
        shape=(CONFIG["data"].num_frames,
               CONFIG["data"].img_size,
               CONFIG["data"].img_size, 3)
    )

    x = inputs
    for f in cfg.conv_filters:
        x = layers.Conv3D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling3D(2)(x)

    x = layers.GlobalAveragePooling3D()(x)

    for d in cfg.dense_units:
        x = layers.Dense(d, activation="relu")(x)
        x = layers.Dropout(CONFIG["training"].dropout_rate)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(CONFIG["training"].learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ============================================================
# TRAINING PIPELINE
# ============================================================
def train_professional():
    BASE = Path(__file__).parent
    DATA_DIR = BASE.parent / "dataset" / "video"

    ds = SmartDatasetManager(CONFIG["data"])
    X, Y = ds.load_dataset(DATA_DIR)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=CONFIG["data"].test_size, stratify=Y
    )

    model = create_model(CONFIG["model"])

    model.fit(
        X_train, Y_train,
        validation_split=CONFIG["data"].validation_split,
        epochs=CONFIG["training"].epochs,
        batch_size=CONFIG["training"].batch_size
    )

    # Create output folder
    model_dir = BASE / "models"
    model_dir.mkdir(exist_ok=True)

    # Save exactly where predict.py expects
    model_path = model_dir / "video_model.keras"
    model.save(str(model_path))

    logger.info(f"Model saved → {model_path}")
    return model

# ============================================================
# RUN TRAINING
# ============================================================
if __name__ == "__main__":
    train_professional()
