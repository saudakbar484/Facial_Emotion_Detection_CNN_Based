# Setup Guide - Facial Emotion Detection Project

This guide provides step-by-step instructions to set up and run the Facial Emotion Detection project on your machine.

## 📋 Prerequisites

Before you begin, ensure you have:
- **Python 3.8 or higher** installed
- **pip** (Python package manager)
- **Git** (optional, for version control)
- **Jupyter Notebook** (will be installed via requirements.txt)
- **Webcam** (optional, for real-time detection)
- **macOS/Linux/Windows** operating system

## ✅ System Requirements

| Requirement | Minimum | Recommended |
|------------|---------|-------------|
| Python | 3.8 | 3.10+ |
| RAM | 4 GB | 8 GB+ |
| Disk Space | 7 GB (with data) | 10 GB+ |
| GPU | Not required | NVIDIA CUDA (optional) |

## 🚀 Installation Steps

### Step 1: Navigate to Project Directory

```bash
cd /Users/4star/Documents/Facial_Emotion_Detection_Project
```

### Step 2: Create Virtual Environment (Recommended)

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Upgrade pip, setuptools, and wheel

```bash
pip install --upgrade pip setuptools wheel
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

**Optional:** install developer tools for testing and formatting

```bash
pip install -r requirements-dev.txt
```

**Installation Time:** 5-15 minutes depending on your internet speed

**Expected Output:**
```
Successfully installed tensorflow-2.13.0 keras-2.13.0 opencv-python-4.8.0 ...
```

### Step 5: Verify Installation

```bash
python -c "import tensorflow; print(f'TensorFlow version: {tensorflow.__version__}')"
python -c "import cv2; print(f'OpenCV version: {cv2.__version__}')"
python -c "import numpy; print(f'NumPy version: {numpy.__version__}')"
```

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook notebooks/
```

This will open your browser to the Jupyter interface. Click on `Facial_Emotion_Detection_CNN.ipynb` to open the notebook.

## 📦 Dependencies Explained

### Core ML/DL Libraries
- **tensorflow** (2.10+) - Deep learning framework
- **keras** (2.10+) - Neural network API
- **scikit-learn** - ML utilities and preprocessing

### Data Processing
- **numpy** - Numerical computing
- **pandas** - Data manipulation and analysis
- **opencv-python** - Image processing and computer vision

### Visualization
- **matplotlib** - Plotting library
- **seaborn** - Statistical data visualization
- **Pillow** - Image manipulation

### Audio/Speech
- **pyttsx3** - Text-to-speech (offline)
- **gTTS** - Google Text-to-Speech (optional)
- **playsound** - Audio playback (optional)

## 🔍 Verify Project Structure

After setup, verify your project structure:

```bash
# List main directories
ls -la /Users/4star/Documents/Facial_Emotion_Detection_Project/

# Check models exist
ls -lh models/

# Check data structure
ls -la data/FER/
ls -la data/FER/train/ | head -10
ls -la data/FER/test/ | head -10

# Check notebooks
ls -la notebooks/
```

**Expected Output Structure:**
```
Facial_Emotion_Detection_Project/
├── notebooks/Facial_Emotion_Detection_CNN.ipynb (275 KB)
├── models/emotion_model_best.h5 (29.7 MB)
├── models/emotion_label_encoder.pkl (45 B)
├── data/FER/train/ (contains 7 emotion folders)
├── data/FER/test/ (contains 7 emotion folders)
├── logs/ (contains .csv files)
├── outputs/ (empty, for results)
├── docs/ (documentation)
├── src/ (source code modules)
└── requirements.txt
```

## 📓 First Run - Running the Notebook

### Opening the Notebook

1. **Start Jupyter:**
   ```bash
   cd /Users/4star/Documents/Facial_Emotion_Detection_Project
   jupyter notebook
   ```

2. **Open the notebook:**
   - Click on `notebooks/` folder
   - Click on `Facial_Emotion_Detection_CNN.ipynb`

## 🚀 Command-Line Interface

The project also supports a command-line interface for training, evaluation, and real-time detection.

```bash
python run.py train
python run.py evaluate
python run.py detect
```

### Notes
- The CLI uses the paths defined in `config.py`.
- Use `python run.py detect --camera 0` if you have multiple cameras.

### Cell Execution Order

Run cells in this order:

| Cell # | Purpose | Status |
|--------|---------|--------|
| 1 | Install dependencies | ✅ |
| 2-9 | Load and preprocess data | ✅ Run |
| 10-25 | Train and evaluate model | ✅ Run |
| 26-31 | Real-time detection setup | ⚠️ Interactive |
| 32 | (Empty) | - |

### What to Expect During Execution

**Cell 1-2 (Setup & Data Loading):**
- Installation completes (1-2 minutes)
- Data loads with progress messages
- Output shows "Classes: ['Angry', 'Disgust', ...]"

**Cell 3-8 (Training):**
- Model trains for several minutes
- Shows loss and accuracy metrics per epoch
- Saves best model to `models/emotion_model_best.h5`

**Cell 9-25 (Evaluation):**
- Generates confusion matrix
- Shows classification report with precision/recall
- Displays accuracy (expect ~47%)

**Cell 26+ (Real-Time Detection):**
- Requires webcam input
- Press 'q' to exit detection loop
- Logs emotions with timestamps

## 🎮 Using Real-Time Emotion Detection

### Prerequisites for Real-Time Detection
- ✅ Webcam connected to your computer
- ✅ Ensure camera permissions are granted
- ✅ All previous notebook cells executed successfully

### Running Real-Time Detection

1. **Navigate to cell with `run_realtime_emotion_detection()`**

2. **Execute the cell:**
   - Video window opens showing your face
   - Green box appears around detected faces
   - Emotion prediction displayed on screen
   - Audio feedback plays the detected emotion

3. **Exit the Program:**
   - Press 'q' key to stop
   - Close video window

### Troubleshooting Real-Time Detection

**Issue: "Webcam not available"**
- Solution: Check if another app is using the camera
- Try: Restart Jupyter kernel and try again
- Check: System preferences > Security & Privacy > Camera

**Issue: Slow performance**
- Solution: Close other applications
- Try: Reduce video resolution in code
- Check: CPU/GPU usage with Activity Monitor

**Issue: Poor emotion detection accuracy**
- Solution: Ensure good lighting on your face
- Try: Keep face centered in the frame
- Remember: Model accuracy is ~47% due to dataset limitations

## 🐛 Troubleshooting Common Issues

### Issue: ImportError for packages

```
ModuleNotFoundError: No module named 'tensorflow'
```

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate

# Reinstall requirements
pip install -r requirements.txt --force-reinstall
```

### Issue: CUDA/GPU errors

```
Could not load dynamic library 'cudart64_110.dll'
```

**Solution:**
- If you have NVIDIA GPU, install CUDA toolkit
- Or use CPU-only version (slower but works)
```bash
pip uninstall tensorflow
pip install tensorflow-cpu
```

### Issue: Low accuracy on test set

```
Test Accuracy: 47%
```

**Explanation:**
- This is expected! FER dataset is challenging
- Emotion recognition from images alone is difficult
- Consider: Image augmentation, more training, transfer learning

### Issue: Out of memory error

```
MemoryError: Unable to allocate ... GiB for an array
```

**Solution:**
- Reduce batch size in training code
- Close other applications
- Use a machine with more RAM

### Issue: Jupyter kernel crashes

```
The kernel appears to have crashed
```

**Solution:**
```bash
# Restart kernel from Jupyter UI
# Or restart Jupyter server
jupyter notebook --restart

# If problem persists, create new virtual environment
deactivate
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 📊 Checking Installation with Test Script

Create a test script to verify everything works:

```bash
cat > test_installation.py << 'EOF'
#!/usr/bin/env python3
"""Test script to verify Facial Emotion Detection project setup."""

import sys

def test_imports():
    """Test all required imports."""
    packages = {
        'tensorflow': 'Deep Learning Framework',
        'keras': 'Neural Network API',
        'cv2': 'Computer Vision',
        'numpy': 'Numerical Computing',
        'pandas': 'Data Analysis',
        'sklearn': 'Machine Learning',
        'matplotlib': 'Plotting',
        'seaborn': 'Statistical Visualization',
        'pyttsx3': 'Text-to-Speech'
    }
    
    print("🔍 Testing imports...")
    failed = []
    
    for package, description in packages.items():
        try:
            __import__(package)
            print(f"✅ {package:20s} - {description}")
        except ImportError as e:
            print(f"❌ {package:20s} - {description} (ERROR: {e})")
            failed.append(package)
    
    return len(failed) == 0

def test_files():
    """Test if required files exist."""
    import os
    
    print("\n📁 Checking project files...")
    files_to_check = {
        'models/emotion_model_best.h5': 'Pre-trained model',
        'models/emotion_label_encoder.pkl': 'Label encoder',
        'notebooks/Facial_Emotion_Detection_CNN.ipynb': 'Main notebook',
        'data/FER/train': 'Training dataset',
        'data/FER/test': 'Test dataset'
    }
    
    failed = []
    
    for filepath, description in files_to_check.items():
        full_path = f'/Users/4star/Documents/Facial_Emotion_Detection_Project/{filepath}'
        if os.path.exists(full_path):
            print(f"✅ {filepath:50s} - {description}")
        else:
            print(f"❌ {filepath:50s} - {description} (NOT FOUND)")
            failed.append(filepath)
    
    return len(failed) == 0

def main():
    """Run all tests."""
    print("=" * 70)
    print("Facial Emotion Detection - Installation Test")
    print("=" * 70)
    
    imports_ok = test_imports()
    files_ok = test_files()
    
    print("\n" + "=" * 70)
    if imports_ok and files_ok:
        print("✅ All tests passed! Your setup is ready.")
        print("=" * 70)
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("=" * 70)
        return 1

if __name__ == '__main__':
    sys.exit(main())
EOF

python test_installation.py
```

## 🚀 Next Steps

After successful setup:

1. **Run the main notebook:**
   ```bash
   jupyter notebook notebooks/Facial_Emotion_Detection_CNN.ipynb
   ```

2. **Follow the notebook cells:**
   - Start from top
   - Execute each cell
   - Read explanations and outputs

3. **Experiment:**
   - Try real-time detection
   - Modify parameters
   - Check generated outputs

4. **Customize:**
   - Update `config.py` for your setup
   - Add custom image preprocessing
   - Implement new features

## 📚 Additional Resources

- **TensorFlow Documentation**: https://www.tensorflow.org/
- **OpenCV Documentation**: https://docs.opencv.org/
- **Scikit-learn Documentation**: https://scikit-learn.org/
- **Jupyter Documentation**: https://jupyter.org/

## 🆘 Getting Help

If you encounter issues:

1. **Check troubleshooting section above**
2. **Review notebook cells** for error messages
3. **Check logs/** directory for detailed logs
4. **Verify requirements.txt** is properly installed

## ✨ Pro Tips

- **Use virtual environment:** Keeps project dependencies isolated
- **Save notebook frequently:** Jupyter sometimes loses work
- **Create checkpoints:** Save model states during training
- **Document changes:** Keep notes on modifications
- **Version your models:** Save models with timestamps

---

**Setup Complete!** 🎉 You're ready to start detecting emotions. Proceed to run the notebook.

For more information, see [README.md](README.md) and [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).
