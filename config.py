"""
Configuration Settings for Facial Emotion Detection Project
Update these settings to match your environment
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.absolute()

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
FER_DATA_DIR = DATA_DIR / "FER"
TRAIN_DIR = FER_DATA_DIR / "train"
TEST_DIR = FER_DATA_DIR / "test"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "emotion_model_best.h5"
ENCODER_PATH = MODELS_DIR / "emotion_label_encoder.pkl"

# Output paths
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"

# Source code paths
SRC_DIR = PROJECT_ROOT / "src"

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Image preprocessing
IMAGE_SIZE = (48, 48)
IMAGE_CHANNELS = 1  # Grayscale
BATCH_SIZE = 128
VALIDATION_SPLIT = 0.2

# Emotion classes
EMOTION_CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
NUM_EMOTIONS = len(EMOTION_CLASSES)

# Data augmentation (optional)
USE_DATA_AUGMENTATION = False
AUGMENTATION_PARAMS = {
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'horizontal_flip': True,
    'zoom_range': 0.2,
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Model architecture
MODEL_INPUT_SHAPE = (IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS)
MODEL_TYPE = "CNN"  # CNN, ResNet, VGG, etc.

# Training parameters
LEARNING_RATE = 0.001
OPTIMIZER = "adam"
LOSS_FUNCTION = "categorical_crossentropy"
METRICS = ["accuracy"]

# Training hyperparameters
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MONITOR = "val_loss"
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_PATIENCE = 3

# ============================================================================
# REAL-TIME DETECTION CONFIGURATION
# ============================================================================

# Webcam settings
WEBCAM_INDEX = 0  # 0 for default camera
WEBCAM_FRAME_WIDTH = 640
WEBCAM_FRAME_HEIGHT = 480
FRAME_FPS = 30

# Face detection
FACE_CASCADE_PATH = "haarcascade_frontalface_default.xml"
FACE_SCALE_FACTOR = 1.3
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (30, 30)
FACE_MAX_SIZE = (200, 200)

# Emotion detection
CONFIDENCE_THRESHOLD = 0.5  # Only show predictions above this threshold
PREDICTION_SMOOTHING = True
PREDICTION_SMOOTHING_WINDOW = 5

# Display settings
DISPLAY_EMOTION_LABEL = True
DISPLAY_CONFIDENCE = True
DISPLAY_FPS = True
EMOTION_LABEL_FONT_SIZE = 0.9
EMOTION_LABEL_FONT_THICKNESS = 2

# Colors for different emotions (BGR format for OpenCV)
EMOTION_COLORS = {
    'Angry': (0, 0, 255),      # Red
    'Disgust': (0, 165, 255),  # Orange
    'Fear': (128, 0, 128),     # Purple
    'Happy': (0, 255, 0),      # Green
    'Neutral': (100, 100, 100),# Gray
    'Sad': (255, 0, 0),        # Blue
    'Surprise': (0, 255, 255), # Yellow
}

# ============================================================================
# TEXT-TO-SPEECH CONFIGURATION
# ============================================================================

# Text-to-speech engine
TTS_ENGINE = "pyttsx3"  # Options: "pyttsx3", "gTTS"
TTS_LANGUAGE = "en"     # Language code
TTS_RATE = 150          # Speech rate (words per minute)
TTS_VOLUME = 1.0        # Volume level (0.0 to 1.0)

# Speech phrases
EMOTION_PHRASES = {
    'Angry': "You look angry",
    'Disgust': "You look disgusted",
    'Fear': "You look fearful",
    'Happy': "You look happy",
    'Neutral': "You look neutral",
    'Sad': "You look sad",
    'Surprise': "You look surprised",
}

# TTS timing
SPEAK_INTERVAL = 5  # Seconds between speaking same emotion
SPEAK_CONFIDENCE_MIN = 0.6  # Minimum confidence to speak

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Emotion logging
LOG_EMOTIONS = True
LOG_FORMAT = "csv"  # Options: "csv", "json"
LOG_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_SEPARATOR = ","

# Log file naming
LOG_FILENAME_TEMPLATE = "emotion_log_{timestamp}.csv"
LOG_ROTATION = True
MAX_LOG_SIZE_MB = 10

# ============================================================================
# DEBUGGING & DEVELOPMENT
# ============================================================================

# Debug mode
DEBUG = False
VERBOSE = True

# Saving outputs
SAVE_PREDICTIONS = True
SAVE_VISUALIZATIONS = True
SAVE_MODELS = True

# Visualization settings
PLOT_CONFUSION_MATRIX = True
PLOT_TRAINING_HISTORY = True
PLOT_CLASS_DISTRIBUTION = True
DPI = 100  # Resolution for saved plots

# ============================================================================
# PATHS VALIDATION
# ============================================================================

def validate_paths():
    """Validate that all required directories exist."""
    required_dirs = [
        DATA_DIR,
        TRAIN_DIR,
        TEST_DIR,
        MODELS_DIR,
        OUTPUT_DIR,
        LOGS_DIR,
    ]
    
    for directory in required_dirs:
        if not directory.exists():
            print(f"Warning: Directory not found: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {directory}")
    
    required_files = [
        MODEL_PATH,
        ENCODER_PATH,
    ]
    
    for filepath in required_files:
        if not filepath.exists():
            print(f"Warning: File not found: {filepath}")

def validate_config():
    """Validate configuration settings."""
    assert NUM_EMOTIONS == len(EMOTION_CLASSES), "Mismatch between NUM_EMOTIONS and EMOTION_CLASSES"
    assert 0 < CONFIDENCE_THRESHOLD <= 1.0, "CONFIDENCE_THRESHOLD must be between 0 and 1"
    assert 0 <= TTS_VOLUME <= 1.0, "TTS_VOLUME must be between 0 and 1"
    assert WEBCAM_FRAME_WIDTH > 0 and WEBCAM_FRAME_HEIGHT > 0, "Camera dimensions must be positive"
    print("✅ Configuration validation passed!")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Facial Emotion Detection - Configuration")
    print("=" * 70)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Data Directory: {DATA_DIR}")
    print(f"Models Directory: {MODELS_DIR}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Number of Emotion Classes: {NUM_EMOTIONS}")
    print(f"Emotion Classes: {', '.join(EMOTION_CLASSES)}")
    print("=" * 70)
    
    # Validate paths and configuration
    validate_paths()
    validate_config()
