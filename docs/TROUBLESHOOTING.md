# Troubleshooting

This document lists common problems and solutions for the Facial Emotion Detection project.

## Installation Issues

### `ModuleNotFoundError`
- Ensure the virtual environment is activated.
- Install dependencies with:
  ```bash
  pip install -r requirements.txt
  ```
- If you use development tools, install:
  ```bash
  pip install -r requirements-dev.txt
  ```

### `tensorflow` or `keras` import errors
- Confirm that Python 3.8+ is active.
- Use `python -m pip install --upgrade pip setuptools wheel` before installing.
- If you have a GPU and want GPU support, install the GPU-enabled TensorFlow package.

## Running the Notebook

### Notebook cell fails during data loading
- Confirm `data/FER/train` and `data/FER/test` exist.
- Check that each emotion class folder contains image files.
- If the dataset path is different, update the notebook or `config.py` accordingly.

### Webcam not opening
- Verify the webcam index in `run.py` or notebook matches the camera device.
- Check OS permissions for camera access.
- Close other applications using the webcam.

### Text-to-speech does not play audio
- Confirm `pyttsx3` is installed and the selected engine is supported.
- On macOS, verify the system audio device is available.
- For offline speech, use `TTS_ENGINE = "pyttsx3"` in `config.py`.

## Training and Evaluation

### Low accuracy (below 50%)
- The FER dataset is challenging and the current CNN is intentionally lightweight.
- Improve accuracy by enabling augmentation in `config.py` or using transfer learning.
- Ensure the dataset is balanced and all labels load successfully.

### Training hangs or is slow
- Close unrelated applications.
- Reduce `BATCH_SIZE` or `NUM_EPOCHS` in `config.py`.
- Consider using GPU acceleration if available.

## CLI Usage

### `python run.py train`
- Trains the model using the `data/FER` dataset.
- Saves the best model to `models/emotion_model_best.h5`.

### `python run.py evaluate`
- Loads the saved model and evaluates on `data/FER/test`.

### `python run.py detect`
- Opens a webcam window and runs real-time emotion detection.
- Press `q` to quit.

## Common File/Path Issues

### `FileNotFoundError: emotion_label_encoder.pkl`
- Ensure `models/emotion_label_encoder.pkl` exists.
- If it does not, retrain the model or generate the encoder from the dataset.

### `Data directory not found`
- The default expected path is `data/FER/train` and `data/FER/test`.
- Update `config.py` if your dataset is located elsewhere.
