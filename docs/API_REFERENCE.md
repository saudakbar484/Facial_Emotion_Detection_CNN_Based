# API Reference

This file documents the Python package API for the Facial Emotion Detection project.

## `src.data_loader`

- `load_images_from_directory(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]`
  - Load grayscale images from a directory structured by emotion labels.

- `build_label_encoder(labels: np.ndarray, encoder: LabelEncoder = None) -> LabelEncoder`
  - Fit or validate a `LabelEncoder` for emotion labels.

- `prepare_labels(labels: np.ndarray, encoder: LabelEncoder) -> np.ndarray`
  - Convert emotion labels into one-hot encoded vectors.

- `load_fer_dataset(train_dir: Path, test_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]`
  - Load and prepare the train/test dataset for model training and evaluation.

## `src.preprocessing`

- `normalize_images(images: np.ndarray) -> np.ndarray`
  - Normalize pixel values to the `[0, 1]` range and reshape images if needed.

- `preprocess_face_roi(face_roi: np.ndarray) -> np.ndarray`
  - Resize, normalize, and reshape a cropped face image for model prediction.

## `src.model_trainer`

- `build_cnn_model(input_shape: tuple = MODEL_INPUT_SHAPE, num_classes: int = NUM_EMOTIONS) -> Sequential`
  - Create the CNN architecture used for FER emotion classification.

- `train_model(model, X_train, y_train, epochs: int = NUM_EPOCHS, batch_size: int = BATCH_SIZE, validation_split: float = VALIDATION_SPLIT, model_path: Optional[Path] = None)`
  - Train the model with early stopping, learning rate reduction, and model checkpoint saving.

- `evaluate_model(model, X_test, y_test)`
  - Evaluate a trained model on the test dataset.

## `src.visualization`

- `plot_confusion_matrix(confusion_matrix: np.ndarray, class_names, save_path: Path = None)`
  - Plot or save a confusion matrix heatmap.

- `plot_training_history(history, save_dir: Path = None)`
  - Plot and optionally save training and validation loss/accuracy.

## `src.emotion_detector`

- `EmotionDetector(model_path: Optional[Path] = None, encoder_path: Optional[Path] = None)`
  - Load a trained emotion detection model and label encoder, plus initialize face detection and TTS.

- `predict_emotion(face_roi: np.ndarray) -> Tuple[str, float]`
  - Predict the emotion and confidence for a single face ROI.

- `run_real_time(camera_index: int = 0, max_frames: Optional[int] = None)`
  - Start webcam-based emotion detection with on-screen labels and optional audio.

## `run.py`

- `main()`
  - Entry point for CLI commands:
    - `train`
    - `evaluate`
    - `detect`
    - `validate`

Use `python run.py --help` to inspect available arguments.
