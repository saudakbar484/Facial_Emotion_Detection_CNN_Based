# Facial Emotion Detection CNN

A deep learning project that detects and classifies human emotions from facial images using Convolutional Neural Networks (CNN). The model can recognize seven basic emotions: **Angry**, **Disgust**, **Fear**, **Happy**, **Neutral**, **Sad**, and **Surprise**.

## 📋 Project Overview

This project implements a CNN-based emotion detection system that:
- **Trains** a deep learning model on the FER (Facial Expression Recognition) dataset
- **Evaluates** the model performance with comprehensive metrics
- **Detects emotions** from static images
- **Performs real-time emotion detection** using a webcam feed
- **Provides text-to-speech feedback** for detected emotions

### Current Model Performance
- **Test Accuracy**: ~47%
- **Dataset**: FER dataset with ~28,000 images across 7 emotion classes
- **Model Architecture**: Deep CNN with multiple convolutional and pooling layers

## 🗂️ Project Structure

```
Facial_Emotion_Detection_Project/
├── notebooks/                          # Jupyter notebooks
│   └── Facial_Emotion_Detection_CNN.ipynb
├── data/                              # Dataset directory
│   └── FER/
│       ├── train/                     # Training images (7 emotion folders)
│       └── test/                      # Testing images (7 emotion folders)
├── models/                            # Pre-trained models and encoders
│   ├── emotion_model_best.h5         # Trained CNN model
│   └── emotion_label_encoder.pkl     # Label encoder for emotion classes
├── logs/                              # Emotion detection logs and outputs
│   └── emotion_log_*.csv             # CSV logs from previous runs
├── outputs/                           # Generated outputs (graphs, reports)
├── docs/                              # Documentation files
├── src/                               # Source code (Python scripts)
├── requirements.txt                   # Python dependencies
├── config.py                          # Configuration settings
├── PROJECT_STRUCTURE.md              # Detailed structure explanation
├── SETUP_GUIDE.md                    # Setup and installation guide
└── README.md                          # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- macOS/Linux/Windows
- (Optional) Webcam for real-time emotion detection

### Installation

1. **Clone or navigate to the project**:
   ```bash
   cd /Users/4star/Documents/Facial_Emotion_Detection_Project
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Jupyter**:
   ```bash
   jupyter notebook notebooks/
   ```

4. **Open and run the notebook**:
   - Open `Facial_Emotion_Detection_CNN.ipynb`
   - Run cells sequentially from top to bottom

5. **Run the command-line interface** (optional):
   - Train the model:
     ```bash
     python run.py train
     ```
   - Evaluate the saved model:
     ```bash
     python run.py evaluate
     ```
   - Start real-time webcam detection:
     ```bash
     python run.py detect
     ```

6. **Optional developer setup**:
   ```bash
   pip install -r requirements-dev.txt
   ```
   - Run tests:
     ```bash
     pytest
     ```

## 📊 Notebook Sections

The main notebook (`Facial_Emotion_Detection_CNN.ipynb`) is organized into the following sections:

### 1. **Environment Setup**
   - Install required packages
   - Import libraries

### 2. **Data Loading & Preprocessing**
   - Load images from FER dataset (train/test splits)
   - Normalize and reshape images to (48, 48, 1)
   - Encode emotion labels
   - One-hot encode labels for neural network

### 3. **Model Definition**
   - Define CNN architecture with:
     - Multiple convolutional layers with ReLU activation
     - Max pooling layers for feature extraction
     - Dropout for regularization
     - Dense layers for classification
   - Compile model with Adam optimizer

### 4. **Model Training**
   - Train model on training dataset
   - Monitor loss and accuracy
   - Implement early stopping
   - Save best model as `emotion_model_best.h5`

### 5. **Model Evaluation**
   - Test model accuracy on test dataset
   - Generate confusion matrix
   - Display classification report with precision, recall, F1-score
   - Plot confusion matrix heatmap

### 6. **Real-Time Emotion Detection**
   - Load trained model and face cascade classifier
   - Capture video from webcam
   - Detect faces using Haar cascade
   - Predict emotions for detected faces
   - Display predictions with confidence scores
   - Text-to-speech feedback for predictions

### 7. **Helper Functions**
   - `run_realtime_emotion_detection()` - Main real-time detection function
   - `speak_emotion()` - Text-to-speech helper using pyttsx3
   - Emotion logging functions

## 🎯 Usage Examples

### Training the Model
1. Open the notebook and run all cells in sequence
2. Model will automatically:
   - Load and preprocess data
   - Train on the FER dataset
   - Save the best model to `models/emotion_model_best.h5`

### Running Real-Time Emotion Detection
```python
# Ensure you've run all setup cells first, then:
run_realtime_emotion_detection()

# Press 'q' to quit the real-time detection loop
```

### Logging Emotions
```python
# Log the last detected emotion with timestamp
# (After running real-time detection)
# The emotion_log list will be populated with [timestamp, emotion, confidence]
```

## 📈 Model Details

### Architecture
- **Input Layer**: 48×48×1 (grayscale images)
- **Convolutional Blocks**: Multiple Conv2D layers with BatchNormalization
- **Pooling**: MaxPooling2D for dimensionality reduction
- **Regularization**: Dropout layers (30-50%) to prevent overfitting
- **Output Layer**: 7 units with softmax activation (one per emotion class)

### Hyperparameters
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Categorical Cross-Entropy
- **Batch Size**: 128
- **Epochs**: Variable (with early stopping)
- **Image Size**: 48×48 pixels

### Emotion Classes
1. **Angry** - Expression of anger
2. **Disgust** - Expression of disgust
3. **Fear** - Expression of fear
4. **Happy** - Expression of happiness
5. **Neutral** - Neutral expression
6. **Sad** - Expression of sadness
7. **Surprise** - Expression of surprise

## 🔧 Configuration

Edit `config.py` to customize:
- Model paths
- Dataset paths
- Training parameters
- Real-time detection settings
- Text-to-speech language and speed

## 📦 Dependencies

See `requirements.txt` for the complete list:
- **TensorFlow/Keras**: Deep learning framework
- **OpenCV**: Image processing and face detection
- **NumPy/Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Visualization
- **scikit-learn**: Machine learning utilities
- **pyttsx3**: Text-to-speech engine
- **gTTS**: Google Text-to-Speech (optional)
- **playsound**: Audio playback (optional)

## 🐛 Troubleshooting

### Common Issues

1. **"Dataset directories not found" error**
   - Ensure `data/FER/train` and `data/FER/test` folders exist
   - Check the path is correct in the notebook

2. **Webcam not available during real-time detection**
   - Check system permissions for camera access
   - Ensure no other application is using the camera
   - Try restarting Jupyter

3. **Low accuracy (47%)**
   - Increase training epochs
   - Augment training data
   - Adjust hyperparameters (learning rate, dropout)
   - Ensure data is properly normalized

4. **Import errors**
   - Run `pip install -r requirements.txt` again
   - Ensure Python 3.8+ is being used
   - Create a virtual environment if needed

## 📝 Project Status

✅ **Completed**
- Data loading and preprocessing
- Model training and evaluation
- Real-time emotion detection
- Text-to-speech integration
- Emotion logging system
- Clean folder structure
- Documentation

⚠️ **Known Limitations**
- Model accuracy is ~47% (dataset challenge)
- Real-time detection requires manual user interaction
- No GPU acceleration (uses CPU only)

## 🔮 Future Improvements

- [ ] Implement data augmentation to improve accuracy
- [ ] Add transfer learning with pre-trained models (VGG, ResNet)
- [ ] Implement emotion trend analysis
- [ ] Add GUI interface with tkinter/PyQt
- [ ] Deploy as web app (Flask/FastAPI)
- [ ] Support multiple face detection simultaneously
- [ ] Add emotion persistence and history tracking
- [ ] Implement confidence threshold filtering

## 📚 References

- **Dataset**: FER (Facial Expression Recognition) Dataset
- **Framework**: TensorFlow/Keras
- **Face Detection**: OpenCV Haar Cascade Classifiers
- **Architecture**: Custom CNN based on best practices for emotion detection

## 👨‍💻 Author

Facial Emotion Detection Project
Created: 2025

## 📄 License

This project is open-source. Feel free to use and modify as needed.

## 🤝 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the notebook cells for detailed implementation
3. Check logs in `logs/` folder for emotion detection records

---

**Happy Emotion Detecting! 😊😡😢😨😲🤢😐**
