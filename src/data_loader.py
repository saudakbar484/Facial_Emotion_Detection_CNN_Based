from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

from config import EMOTION_CLASSES, IMAGE_CHANNELS, IMAGE_SIZE, NUM_EMOTIONS
from src.preprocessing import normalize_images


def load_images_from_directory(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load grayscale images from a dataset directory organized by emotion labels."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    images = []
    labels = []

    for emotion_dir in sorted(data_dir.iterdir()):
        if not emotion_dir.is_dir():
            continue

        emotion_label = emotion_dir.name
        if emotion_label not in EMOTION_CLASSES:
            continue

        for image_path in sorted(emotion_dir.iterdir()):
            if not image_path.is_file():
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            resized = cv2.resize(image, IMAGE_SIZE)
            images.append(resized)
            labels.append(emotion_label)

    if len(images) == 0:
        raise ValueError(f"No images were loaded from {data_dir}")

    return np.array(images), np.array(labels)


def build_label_encoder(labels: np.ndarray, encoder: LabelEncoder = None) -> LabelEncoder:
    """Fit a LabelEncoder on emotion labels or verify an existing encoder."""
    encoder = encoder or LabelEncoder()
    encoder.fit(labels)
    return encoder


def prepare_labels(labels: np.ndarray, encoder: LabelEncoder, num_classes: int = None) -> np.ndarray:
    """Encode categorical labels as a one-hot matrix."""
    encoded = encoder.transform(labels)
    classes = num_classes or len(encoder.classes_)
    return to_categorical(encoded, num_classes=classes)


def load_fer_dataset(train_dir: Path, test_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """Load train and test datasets and return normalized arrays and encoder."""
    X_train, y_train = load_images_from_directory(train_dir)
    X_test, y_test = load_images_from_directory(test_dir)

    X_train = normalize_images(X_train)
    X_test = normalize_images(X_test)

    encoder = build_label_encoder(y_train)
    y_train = prepare_labels(y_train, encoder)
    y_test = prepare_labels(y_test, encoder)

    return X_train, X_test, y_train, y_test, encoder
