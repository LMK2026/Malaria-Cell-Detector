# Malaria Cell Detector (AI in Medical Imaging)

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify red blood cell images as **Parasitized (infected)** or **Uninfected**, aiding in rapid malaria screening.

## Live Demo App
https://malaria-cell-detector-lmk.streamlit.app
<img width="696" height="880" alt="Screenshot 2026-12-03 141257" src="https://github.com/user-attachments/assets/d9b94811-bd7c-43b1-898d-1ad9e4a3a389" />

## The Problem
Malaria is a life-threatening disease. Manual microscopic diagnosis is time-consuming and requires highly trained experts. This project explores how a CNN can assist in automating this screening process.

## Results & Key Clinical Insight
- **Overall Accuracy:** ~95% on the validation set.
- **The False Negative Problem (Solved with Threshold Slider):** At a standard 0.50 cutoff, the model achieved a **Recall of 0.94** for infected cells, missing roughly 6% of actual infections. In clinical screening, a False Negative (sending a sick patient home) is far more dangerous than a False Positive (asking a healthy patient to retake the test). To address this, the live app includes an **Infection Sensitivity Threshold slider** (defaulting to **0.30**) to prioritize **Recall** over **Precision** and catch borderline infections.
- **Explainable AI (Grad-CAM Focus Map):** The app uses Gradient-weighted Class Activation Mapping (Grad-CAM) to highlight the exact pixels in the final convolutional layer that triggered a prediction, proving the CNN focuses on the stained malaria parasite inside the red blood cell rather than background noise.

## Tech Stack & Architecture
- **Language:** Python
- **Framework:** TensorFlow / Keras
- **Web App & Visualization:** Streamlit, Matplotlib, Pillow
- **Architecture:** A 3-layer CNN with Max Pooling, followed by Dense layers.
- **Dataset:** NIH Malaria Cell Images (via Kaggle) - 27,560 images.
<img width="522" height="470" alt="download" src="https://github.com/user-attachments/assets/59ccc4fa-6f8c-43ee-99b8-a12c6bf6ca19" />
<img width="844" height="374" alt="download" src="https://github.com/user-attachments/assets/973d95d8-0189-439d-8497-cfab66ca7e30" />

## How to Run
1. Open `MalariaClassifierFinal.ipynb` in Google Colab.
2. Run all cells. The dataset will download automatically via `kagglehub`.
3. To run the Streamlit web app locally:
   pip install -r requirements.txt
   streamlit run app.py
