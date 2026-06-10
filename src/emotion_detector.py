from __future__ import annotations

import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model

from config import (
    CONFIDENCE_THRESHOLD,
    EMOTION_LABEL_FONT_SIZE,
    EMOTION_LABEL_FONT_THICKNESS,
    EMOTION_PHRASES,
    EMOTION_COLORS,
    ENCODER_PATH,
    FACE_CASCADE_PATH,
    FACE_MAX_SIZE,
    FACE_MIN_NEIGHBORS,
    FACE_MIN_SIZE,
    FACE_SCALE_FACTOR,
    LOGS_DIR,
    LOG_FILENAME_TEMPLATE,
    LOG_FORMAT,
    LOG_SEPARATOR,
    LOG_TIMESTAMP_FORMAT,
    MODEL_PATH,
    SPEAK_CONFIDENCE_MIN,
    SPEAK_INTERVAL,
    TTS_ENGINE,
    TTS_LANGUAGE,
    TTS_RATE,
    TTS_VOLUME,
)
from src.preprocessing import preprocess_face_roi


class EmotionDetector:
    def __init__(self, model_path: Optional[Path] = None, encoder_path: Optional[Path] = None):
        self.model_path = Path(model_path or MODEL_PATH)
        self.encoder_path = Path(encoder_path or ENCODER_PATH)
        self.model = load_model(str(self.model_path))
        self.encoder = self._load_label_encoder(self.encoder_path)
        self.face_cascade = self._load_face_cascade(FACE_CASCADE_PATH)
        self.tts_engine = self._initialize_tts_engine()
        self.last_spoken_time = 0

    @staticmethod
    def _load_label_encoder(encoder_path: Path):
        import pickle

        if not encoder_path.exists():
            raise FileNotFoundError(f"Emotion label encoder not found: {encoder_path}")

        with open(encoder_path, "rb") as handle:
            return pickle.load(handle)

    @staticmethod
    def _load_face_cascade(cascade_path: str):
        if os.path.isfile(cascade_path):
            return cv2.CascadeClassifier(cascade_path)

        fallback_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.isfile(fallback_path):
            return cv2.CascadeClassifier(fallback_path)

        raise FileNotFoundError("Haar cascade XML file for face detection was not found.")

    @staticmethod
    def _initialize_tts_engine():
        engine = pyttsx3.init()
        engine.setProperty("rate", TTS_RATE)
        engine.setProperty("volume", TTS_VOLUME)
        return engine

    def predict_emotion(self, face_roi: np.ndarray) -> Tuple[str, float]:
        if face_roi is None or face_roi.size == 0:
            raise ValueError("Face ROI is empty")

        input_data = preprocess_face_roi(face_roi)
        prediction = self.model.predict(input_data, verbose=0)
        confidence = float(np.max(prediction))
        label_index = int(np.argmax(prediction))
        emotion = self.encoder.classes_[label_index]
        return emotion, confidence

    def _speak_emotion(self, emotion: str, confidence: float):
        if TTS_ENGINE != "pyttsx3" or confidence < SPEAK_CONFIDENCE_MIN:
            return

        if time.time() - self.last_spoken_time < SPEAK_INTERVAL:
            return

        phrase = EMOTION_PHRASES.get(emotion, f"You look {emotion.lower()}")
        self.tts_engine.say(phrase)
        self.tts_engine.runAndWait()
        self.last_spoken_time = time.time()

    def _write_log(self, emotion: str, confidence: float):
        if LOG_FORMAT.lower() != "csv":
            return

        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime(LOG_TIMESTAMP_FORMAT)
        filename = LOG_FILENAME_TEMPLATE.format(timestamp=datetime.now().strftime("%Y%m%d_%H%M%S"))
        log_path = LOGS_DIR / filename

        write_header = not log_path.exists()
        with open(log_path, "a", newline="", encoding="utf-8") as file_handle:
            writer = csv.writer(file_handle, delimiter=LOG_SEPARATOR)
            if write_header:
                writer.writerow(["timestamp", "emotion", "confidence"])
            writer.writerow([timestamp, emotion, f"{confidence:.4f}"])

    def run_real_time(self, camera_index: int = 0, max_frames: Optional[int] = None):
        capture = cv2.VideoCapture(camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not capture.isOpened():
            raise RuntimeError("Webcam could not be opened. Verify camera permissions and try again.")

        frame_count = 0
        print("Starting real-time emotion detection. Press 'q' to quit.")

        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=FACE_SCALE_FACTOR,
                minNeighbors=FACE_MIN_NEIGHBORS,
                minSize=FACE_MIN_SIZE,
                maxSize=FACE_MAX_SIZE,
            )

            for (x, y, w, h) in faces:
                roi = gray_frame[y : y + h, x : x + w]
                emotion, confidence = self.predict_emotion(roi)
                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                self._speak_emotion(emotion, confidence)
                self._write_log(emotion, confidence)

                color = EMOTION_COLORS.get(emotion, (0, 255, 0))
                label = f"{emotion} ({confidence * 100:.1f}%)"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    EMOTION_LABEL_FONT_SIZE,
                    color,
                    EMOTION_LABEL_FONT_THICKNESS,
                )

            cv2.imshow("Facial Emotion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                break

        capture.release()
        cv2.destroyAllWindows()
