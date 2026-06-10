import numpy as np
from pathlib import Path
import cv2

from src.data_loader import load_images_from_directory, prepare_labels, build_label_encoder


def test_load_images_from_directory(tmp_path):
    emotion_dir = tmp_path / "Happy"
    emotion_dir.mkdir(parents=True)
    image_path = emotion_dir / "sample.png"
    sample_image = np.zeros((48, 48), dtype=np.uint8)
    cv2.imwrite(str(image_path), sample_image)

    images, labels = load_images_from_directory(tmp_path)
    assert images.shape == (1, 48, 48)
    assert labels.tolist() == ["Happy"]


def test_build_label_encoder_and_prepare_labels():
    labels = np.array(["Happy", "Sad", "Neutral"])
    encoder = build_label_encoder(labels)
    one_hot = prepare_labels(labels, encoder, num_classes=len(encoder.classes_))
    assert one_hot.shape == (3, len(encoder.classes_))
    assert np.sum(one_hot[0]) == 1
