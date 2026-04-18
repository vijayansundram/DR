# 👁️ Diabetic Retinopathy Detection using EfficientNet & Grad-CAM

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Flask](https://img.shields.io/badge/Flask-Web%20App-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

## 📌 Project Overview
This project is an end-to-end Deep Learning web application designed to classify the severity of Diabetic Retinopathy (DR) from retinal fundus images. By leveraging transfer learning with **EfficientNetB0** and image enhancement techniques like **CLAHE**, the model provides high-accuracy, multi-class predictions. 

Crucially, the system features **Explainable AI (XAI)** via **Grad-CAM**, which generates visual heatmaps to show clinicians exactly which areas of the retina influenced the AI's diagnostic decision, fostering trust and clinical interpretability.

---

## 🚀 Key Features
- **Multi-Class Classification:** Categorizes images into 5 stages: `Mild`, `Moderate`, `No_DR`, `Proliferative_DR`, and `Severe`.
- **Advanced Preprocessing:** Utilizes CLAHE (Contrast Limited Adaptive Histogram Equalization) in the LAB color space to dynamically enhance retinal vessel contrast and highlight lesions.
- **Explainable AI (Grad-CAM):** Automatically generates attention heatmaps overlayed on the original scans to visualize the model's focus.
- **Premium Web Interface:** A sleek, dark-mode, animated UI built with Flask and Bootstrap, featuring dynamic confidence bars and real-time inference loading states.
- **Robust Training Pipeline:** Implements a two-phase transfer learning strategy (frozen head training followed by deep fine-tuning) with aggressive data augmentation and class-weight balancing to handle medical dataset imbalances.

---

## 🛠️ Technology Stack
- **Deep Learning:** TensorFlow, Keras (EfficientNetB0)
- **Computer Vision:** OpenCV (CLAHE, Image processing)
- **Backend:** Python, Flask, Werkzeug
- **Frontend:** HTML5, CSS3, Bootstrap 5, Javascript
- **Data Handling:** NumPy, Scikit-Learn

---

## 📁 Project Structure

```text
├── dataset/                     # Directory containing training data (5 classes)
├── static/                      # Web app static assets
│   ├── gradcam/                 # Auto-generated Grad-CAM heatmaps
│   └── uploads/                 # User-uploaded retina scans
├── templates/                   # Frontend HTML files
│   ├── index.html               # Main upload interface
│   └── predict.html             # Diagnosis result and Grad-CAM view
├── app.py                       # Flask Web Application & Inference Engine
├── train_model.py               # Deep Learning training script (Two-Phase)
├── check_accuracy.py            # Evaluation script for the trained model
├── model.keras                  # Saved trained EfficientNet model
└── requirements.txt             # Python dependencies
```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/diabetic-retinopathy-detection.git
   cd diabetic-retinopathy-detection
   ```

2. **Install the required dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the Dataset (For Training):**
   Ensure your images are organized in the `dataset/train` directory, separated by class folders (`Mild`, `Moderate`, `No_DR`, `Proliferative_DR`, `Severe`).

---

## 💻 How to Run

### 1. Launch the Web Application (Inference)
To start the diagnostic UI and test images:
```bash
python app.py
```
*Then navigate to `http://127.0.0.1:5000` in your web browser.*

### 2. Train the Model
To re-train the model on your dataset. This script automatically handles class weights, CLAHE preprocessing, and two-phase fine-tuning.
```bash
python train_model.py
```

### 3. Evaluate Model Accuracy
To check the current accuracy of your saved `model.keras` against the dataset:
```bash
python check_accuracy.py
```

---

## ⚠️ Disclaimer
This system is developed as a final year academic project to demonstrate the application of Deep Learning in Medical Imaging. It is **not** a certified medical device and should not be used for clinical diagnosis without physician review.