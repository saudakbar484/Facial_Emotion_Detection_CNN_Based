from __future__ import annotations

import cv2
import numpy as np

from config import IMAGE_CHANNELS, IMAGE_SIZE


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Convert image pixel values to float32 normalized values in [0, 1]."""
    if images.ndim == 3:
        images = images.reshape(-1, IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS)

    return images.astype(np.float32) / 255.0


def preprocess_face_roi(face_roi: np.ndarray) -> np.ndarray:
    """Resize and normalize a cropped face ROI for model prediction."""
    if face_roi.ndim == 3:
        face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(face_roi, IMAGE_SIZE)
    normalized = resized.astype(np.float32) / 255.0
    return normalized.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS)
