# TRUE FACE: Deepfake Audio & Video Detection System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Framework-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TRUE FACE** is an AI-powered multimodal deepfake detection system engineered to detect synthetic and manipulated multimedia content (deepfake videos and synthetic audio) along with scam analysis in conversational audio.

---

## 📌 Project Overview

With the rapid advancement of generative AI tools, hyper-realistic synthetic video and voice manipulation (deepfakes) pose severe threats to identity security, privacy, and digital communication integrity. 

**TRUE FACE** addresses this challenge by combining:
1. **Visual Deepfake Detection**: Frame extraction, facial landmark cropping (dlib/OpenCV), and Deep Convolutional Neural Networks (DeepCNN) to classify authentic vs. manipulated facial expressions and artifacts.
2. **Acoustic & Semantic Voice Spoofing / Scam Detection**: Feature extraction across audio frequencies coupled with speech-to-text models (Whisper) and Natural Language Processing (BART / GPT-2) to identify AI-generated voices and fraudulent conversational patterns.
3. **Interactive Web Dashboard**: A user-friendly Flask interface for uploading media, inspecting real-time detection probabilities, and visualizing acoustic/frequency graphs.

---

## 📂 Repository Structure

```plaintext
TRUE-FACE/
├── project/
│   ├── 911_first6sec/                     # Sample audio dataset / benchmark samples
│   ├── Deepfake_Video_Detection-main/     # CNN model training, analysis, and .h5 model weights
│   │   ├── deepfake-detection-model.h5
│   │   ├── deepfake-detection-model1.h5
│   │   ├── deepfake_detection_train.ipynb
│   │   └── analysis.ipynb
│   ├── Web/                               # Web interface templates and assets
│   │   ├── index.html
│   │   ├── Video.html
│   │   ├── graph.html
│   │   ├── scam.html
│   │   └── noscam.html
│   ├── app.py                             # Main Flask application
│   ├── Audio.py                           # Audio feature processing & scam verification
│   ├── combined.py                        # Unified multimodal detection pipeline
│   ├── deep_fake.py                       # Video frame processing & model prediction
│   ├── wisper.py                          # Whisper-based audio transcription
│   └── ...
├── Review - 1/                            # Milestone 1: Problem statement & literature survey
│   └── Problem Statment.pdf
├── Review - 2/                            # Milestone 2: Methodology, architecture, & papers
│   ├── Review - 2.pdf
│   └── 2 - V SRAVAN SAI.pdf
├── Review - 3/                            # Milestone 3: Final implementation, results, & documentation
│   ├── Review - 3 ppt.pdf
│   └── true face documentation.docx
├── .gitignore
└── README.md
```

---

## 🚀 Key Features

- **Facial Landmark & Frame Analysis**: Crops face bounding boxes across frame sequences to isolate facial region anomalies.
- **DeepCNN Classification**: Detects subtle spatial blending boundaries and temporal inconsistencies in deepfake videos.
- **Speech-to-Text & Scam Intent Detection**: Transcribes incoming audio streams using Whisper and flags high-risk phishing/fraud intent.
- **Visual Analytics**: Interactive audio spectrum and confidence graph visualizations.

---

## 🛠️ Technology Stack

- **Languages**: Python, HTML5, CSS3, JavaScript
- **Deep Learning / ML**: TensorFlow / Keras, PyTorch, Scikit-learn
- **Computer Vision**: OpenCV (`cv2`), dlib, PIL
- **Audio & NLP**: Whisper, Transformers (BART, GPT-2), Librosa, SoundFile
- **Web Backend**: Flask

---

## 💻 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/ESWAR-CHAVALI/TRUE-FACE.git
cd TRUE-FACE
```

### 2. Set Up a Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
# Or install core packages:
pip install flask tensorflow opencv-python dlib librosa torch transformers
```

### 4. Run the Application
```bash
cd project
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

---

## 📑 Project Milestones & Reviews

- **Review 1**: [Problem Statement & Scope](Review%20-%201/Problem%20Statment.pdf)
- **Review 2**: [System Architecture & Literature Survey](Review%20-%202/Review%20-%202.pdf)
- **Review 3**: [Final PPT & Comprehensive Project Documentation](Review%20-%203/)

---

## 📄 License
This project is open source and available under the standard MIT License.
