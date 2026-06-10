from __future__ import annotations

import argparse
from pathlib import Path

from config import BATCH_SIZE, ENCODER_PATH, MODEL_PATH, NUM_EPOCHS, TEST_DIR, TRAIN_DIR
from src import EmotionDetector, build_cnn_model, evaluate_model, load_fer_dataset, train_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Facial Emotion Detection project from the command line."
    )
    parser.add_argument(
        "command",
        choices=["train", "evaluate", "detect", "validate"],
        help="Action to perform.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index for real-time detection.")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum number of video frames to process.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.command == "train":
        X_train, X_test, y_train, y_test, encoder = load_fer_dataset(Path(TRAIN_DIR), Path(TEST_DIR))
        model = build_cnn_model()
        epochs = args.epochs if args.epochs is not None else NUM_EPOCHS
        batch_size = args.batch_size if args.batch_size is not None else BATCH_SIZE
        history = train_model(model, X_train, y_train, epochs=epochs, batch_size=batch_size)
        print("Training complete.")
        print(f"Best model saved to: {MODEL_PATH}")
        return

    if args.command == "evaluate":
        detector = EmotionDetector(model_path=Path(MODEL_PATH), encoder_path=Path(ENCODER_PATH))
        X_train, X_test, y_train, y_test, encoder = load_fer_dataset(Path(TRAIN_DIR), Path(TEST_DIR))
        loss, accuracy = evaluate_model(detector.model, X_test, y_test)
        print(f"Test Loss: {loss:.4f}")
        print(f"Test Accuracy: {accuracy:.4f}")
        return

    if args.command == "detect":
        detector = EmotionDetector(model_path=Path(MODEL_PATH), encoder_path=Path(ENCODER_PATH))
        detector.run_real_time(camera_index=args.camera, max_frames=args.max_frames)
        return

    if args.command == "validate":
        print(f"Model path: {Path(MODEL_PATH).absolute()}")
        print(f"Encoder path: {Path(ENCODER_PATH).absolute()}")
        print(f"Train data: {Path(TRAIN_DIR).absolute()}")
        print(f"Test data: {Path(TEST_DIR).absolute()}")
        print("Validation complete.")
        return


if __name__ == "__main__":
    main()
