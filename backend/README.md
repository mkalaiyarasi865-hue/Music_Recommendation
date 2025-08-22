# Emotion-Based Music Recommendation System

A web app that detects facial emotion from the webcam and recommends songs that match the mood. Built with **Flask**, **OpenCV**, and a **CNN** model; frontend is **HTML/CSS/JavaScript**.

## Features
- Real-time webcam emotion detection (happy, sad, angry, neutral, surprised, fear, disgust)
- CNN-based inference via Flask backend (OpenCV preprocessing)
- Music suggestions + in-browser audio player
- Clean, responsive UI 

## Tech Stack
- **Frontend:** HTML, CSS, JavaScript (Webcam access)
- **Backend:** Python, Flask, OpenCV
- **Model:** CNN (trained on FER2013 dataset)
- **Other:** NumPy, TensorFlow


## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Start the Flask server:
   python app.py

3. Open frontend/index.html in your browser

## Author
Kalaiyarasi Mahendhiran 
