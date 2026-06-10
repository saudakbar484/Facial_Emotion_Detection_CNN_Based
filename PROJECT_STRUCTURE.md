# Project Structure Overview

This document explains the organization and purpose of each directory and file in the Facial Emotion Detection project.

## Directory Hierarchy

```
Facial_Emotion_Detection_Project/
│
├── 📁 notebooks/
│   ├── Facial_Emotion_Detection_CNN.ipynb          # Main Jupyter notebook with complete workflow
│   └── [Additional notebooks for specific tasks]
│
├── 📁 data/
│   └── FER/                                         # Facial Expression Recognition Dataset
│       ├── train/                                   # Training data (28,709 images)
│       │   ├── angry/                              # ~4,953 angry face images
│       │   ├── disgust/                             # ~4,967 disgust face images
│       │   ├── fear/                                # ~4,097 fear face images
│       │   ├── happy/                               # ~7,215 happy face images
│       │   ├── neutral/                             # ~6,198 neutral face images
│       │   ├── sad/                                 # ~6,077 sad face images
│       │   └── surprise/                            # ~4,830 surprise face images
│       └── test/                                    # Test data (~7,178 images)
│           ├── angry/
│           ├── disgust/
│           ├── fear/
│           ├── happy/
│           ├── neutral/
│           ├── sad/
│           └── surprise/
│
├── 📁 models/
│   ├── emotion_model_best.h5                       # Pre-trained CNN model (29.7 MB)
│   └── emotion_label_encoder.pkl                   # Scikit-learn LabelEncoder for emotions
│
├── 📁 logs/
│   ├── emotion_log_20250704_083011.csv            # Emotion detection logs with timestamps
│   ├── emotion_log_20250705_142217.csv
│   └── emotion_log_20250705_153704.csv
│
├── 📁 outputs/
│   ├── [Training plots and visualizations]
│   ├── [Confusion matrix images]
│   ├── [Detection results]
│   └── [Report files]
│
├── 📁 docs/
│   ├── SETUP_GUIDE.md                             # Installation and setup instructions
│   ├── API_REFERENCE.md                           # Function documentation (optional)
│   ├── TROUBLESHOOTING.md                         # Common issues and solutions
│   └── [Additional documentation]
│
├── 📁 src/
│   ├── emotion_detector.py                        # Core emotion detection class
│   ├── data_loader.py                             # Data loading utilities
│   ├── model_trainer.py                           # Model training functions
│   ├── preprocessing.py                           # Image preprocessing utilities
│   ├── visualization.py                           # Plotting and visualization
│   └── __init__.py                                # Package initialization
│
├── � tests/
│   ├── test_config.py                             # Configuration and path validation tests
│   ├── test_data_loader.py                         # Data loading unit tests
│   └── conftest.py                                # Test path configuration
│
├── 📄 run.py                                      # CLI entrypoint for train/evaluate/detect
├── 📄 README.md                                    # Main project documentation
├── 📄 PROJECT_STRUCTURE.md                         # This file
├── 📄 SETUP_GUIDE.md                               # Setup instructions
├── 📄 requirements.txt                             # Python dependencies
├── 📄 requirements-dev.txt                         # Development dependencies
├── 📄 pyproject.toml                               # Project packaging metadata
├── 📄 config.py                                    # Configuration settings
└── 📄 .gitignore                                   # Git ignore file (recommended)
```

## Directory Descriptions

### 1. **notebooks/** - Jupyter Notebooks
Contains all Jupyter notebooks for the project.

**Main Notebook: `Facial_Emotion_Detection_CNN.ipynb`**
- Complete workflow from data loading to real-time emotion detection
- Includes model training, evaluation, and testing
- Interactive cells for exploring data and results
- Ready-to-run with all necessary dependencies

### 2. **data/FER/** - Dataset
Contains the Facial Expression Recognition (FER) dataset.

**Structure:**
- `train/` - 28,709 training images organized by emotion
- `test/` - 7,178 test images organized by emotion

**Image Format:**
- Grayscale PNG/JPG images
- Size: 48×48 pixels
- 7 emotion categories: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise

**Note:** The dataset is provided separately. Ensure both `train/` and `test/` folders are present.

### 3. **models/** - Pre-trained Models
Contains trained model files and encoders.

**Files:**
- `emotion_model_best.h5` (29.7 MB)
  - Pre-trained CNN model
  - Trained on FER dataset
  - Achieves ~47% accuracy on test set
  - In Keras/TensorFlow format

- `emotion_label_encoder.pkl`
  - Scikit-learn LabelEncoder
  - Maps emotion class indices to class names
  - Required for emotion prediction

**Usage in Notebook:**
```python
from tensorflow.keras.models import load_model
import pickle

model = load_model("models/emotion_model_best.h5")
with open("models/emotion_label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)
```

### 4. **logs/** - Detection Logs
Contains emotion detection logs from real-time detection sessions.

**CSV Format:**
```
timestamp,emotion,confidence
2025-07-05 14:22:17,happy,0.85
2025-07-05 14:22:18,neutral,0.72
```

**Purpose:**
- Track emotion detection history
- Analyze user emotional patterns
- Audit real-time detection results

### 5. **outputs/** - Generated Files
Stores outputs from various operations.

**Types of Files:**
- Training/validation plots (loss, accuracy graphs)
- Confusion matrix visualizations
- Classification reports
- Real-time detection snapshots
- Analysis results

### 6. **docs/** - Documentation
Additional documentation and guides.

**Files:**
- `SETUP_GUIDE.md` - Installation and environment setup
- `API_REFERENCE.md` - Function and class documentation
- `TROUBLESHOOTING.md` - Common issues and solutions
- Additional technical documentation

### 7. **src/** - Source Code
Reusable Python modules and utilities.

**Files:**
- `emotion_detector.py` - Core emotion detection class
- `data_loader.py` - Data loading and preprocessing
- `model_trainer.py` - Training functions
- `preprocessing.py` - Image preprocessing utilities
- `visualization.py` - Plotting utilities
- `__init__.py` - Package initialization

**Usage:**
```python
from src.emotion_detector import EmotionDetector
detector = EmotionDetector()
```

## File Descriptions

### Root Level Files

#### `README.md`
- Main project documentation
- Quick start guide
- Feature overview
- Usage examples

#### `PROJECT_STRUCTURE.md`
- This file
- Explains directory organization
- File purposes and descriptions

#### `SETUP_GUIDE.md`
- Step-by-step installation instructions
- Environment setup
- Troubleshooting tips

#### `requirements.txt`
- Python package dependencies
- Version specifications
- Install with: `pip install -r requirements.txt`

**Current Dependencies:**
```
tensorflow>=2.10.0
keras>=2.10.0
opencv-python>=4.6.0
numpy>=1.23.0
pandas>=1.5.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
pyttsx3>=2.90
Pillow>=9.0.0
```

#### `config.py`
- Configuration settings for the project
- Paths to data, models, and outputs
- Training parameters
- Real-time detection settings

**Example:**
```python
# Paths
PROJECT_ROOT = "/Users/4star/Documents/Facial_Emotion_Detection_Project"
DATA_DIR = f"{PROJECT_ROOT}/data"
MODEL_PATH = f"{PROJECT_ROOT}/models/emotion_model_best.h5"
ENCODER_PATH = f"{PROJECT_ROOT}/models/emotion_label_encoder.pkl"

# Model Parameters
IMAGE_SIZE = (48, 48)
EMOTION_CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
NUM_EMOTIONS = 7
```

#### `.gitignore` (Recommended)
- Specifies which files Git should ignore
- Typically ignores: models, large datasets, logs, outputs

**Recommended Content:**
```
*.h5
*.pkl
data/FER/
logs/
outputs/
*.ipynb_checkpoints
__pycache__/
.DS_Store
```

## Data Flow

```
1. RAW DATA (data/FER/)
   ↓
2. PREPROCESSING (notebooks/Facial_Emotion_Detection_CNN.ipynb)
   ├─ Load images
   ├─ Resize to 48×48
   ├─ Normalize pixel values
   └─ Encode labels
   ↓
3. TRAINING (notebooks/)
   ├─ Train model
   ├─ Monitor validation
   └─ Save best model
   ↓
4. MODELS (models/)
   ├─ emotion_model_best.h5
   └─ emotion_label_encoder.pkl
   ↓
5. INFERENCE (Real-time Detection)
   ├─ Load model and encoder
   ├─ Process new images/video
   └─ Generate predictions
   ↓
6. OUTPUTS (outputs/ & logs/)
   ├─ Detection results
   ├─ Visualizations
   └─ Logs with timestamps
```

## File Sizes (Approximate)

| File | Size | Purpose |
|------|------|---------|
| emotion_model_best.h5 | 29.7 MB | Trained model |
| FER/train/ | ~4.5 GB | Training dataset |
| FER/test/ | ~1.2 GB | Test dataset |
| Facial_Emotion_Detection_CNN.ipynb | 275 KB | Main notebook |
| emotion_label_encoder.pkl | 45 B | Label encoder |
| emotion_log_*.csv | ~60 B each | Detection logs |

## Total Project Size

- **With Dataset**: ~6 GB (includes FER data)
- **Without Dataset**: ~30 MB (just models and code)

## Best Practices

1. **Keep Data Separate**
   - Store large datasets in `data/` directory
   - Never commit data to Git

2. **Organize Outputs**
   - Save all generated files to `outputs/`
   - Use meaningful filenames with timestamps

3. **Maintain Configuration**
   - Update `config.py` for environment changes
   - Keep paths relative for portability

4. **Document Changes**
   - Keep README.md updated with new features
   - Add comments to code in `src/`

5. **Version Control**
   - Use `.gitignore` to avoid committing large files
   - Track only source code and documentation

## Getting Started

1. Navigate to project directory:
   ```bash
   cd /Users/4star/Documents/Facial_Emotion_Detection_Project
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Open notebook:
   ```bash
   jupyter notebook notebooks/Facial_Emotion_Detection_CNN.ipynb
   ```

4. Run cells sequentially for complete workflow

---

For more information, see [README.md](README.md) and [SETUP_GUIDE.md](SETUP_GUIDE.md).
