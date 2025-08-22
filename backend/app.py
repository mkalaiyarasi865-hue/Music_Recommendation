from flask import Flask, request, jsonify, send_from_directory
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from flask_cors import CORS
import os

# Initialize Flask app with static folder configuration
app = Flask(__name__, static_folder='frontend', static_url_path='')
CORS(app)  # Enable CORS for frontend-backend communication

# Load pre-trained CNN model
model = load_model("emotion_model.h5")

# Emotion labels based on FER2013 dataset
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprised"]

# Music recommendations based on emotions (filenames only)
music_recommendations = {
    "Angry": ["Kaithi-Main-Theme-MassTamilan.mp3",
              "Kodu-Poatta-Masstamilan.mp3"],
    "Disgust": ["Kasethan-Kadavulada-MassTamilan.mp3",
                "Paruthiveeran.mp3"],
    "Fear": ["Indru-Netru-Naalai.mp3",
             "Polladhavan-Theme-Bgm.mp3"],
    "Happy": ["Jolly-O-Gymkhana-MassTamilan.mp3",
              "Sirikkalam-Parakkalam-MassTamilan.mp3"],
    "Neutral": ["Kutti-Story-Masstamilan.mp3",
                "The-Life-Of-Ram-MassTamilan.mp3"],
    "Sad": ["Kaarkuzhal-Kadavaiye-MassTamilan.mp3",
            "Poi-Vazhva.mp3",
            "Yedho-Ondru-Ennai.mp3"],
    "Surprised": ["Gangstaa-MassTamilan.mp3",
                  "Kantara-Movie-Bgm.mp3"]
}

# Route to serve frontend
@app.route('/')
def serve_frontend():
    return send_from_directory(app.static_folder, 'index.html')

# API endpoint for emotion prediction
@app.route("/predict", methods=["POST"])
def predict_emotion():
    try:
        # Receive image from frontend
        file = request.files["image"].read()
        npimg = np.frombuffer(file, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_GRAYSCALE)

        # Preprocess image
        img = cv2.resize(img, (48, 48))
        img = np.reshape(img, (1, 48, 48, 1)) / 255.0

        # Predict emotion
        prediction = model.predict(img)
        emotion_index = np.argmax(prediction)
        detected_emotion = emotion_labels[emotion_index]

        # Recommend songs
        recommended_songs = [f"/music/{detected_emotion}/{song}" 
                           for song in music_recommendations.get(detected_emotion, [])]

        return jsonify({
            "emotion": detected_emotion,
            "songs": recommended_songs,
            "confidence": float(prediction[0][emotion_index])
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# API Route to Serve Music Files
@app.route("/music/<emotion>/<filename>")
def serve_music(emotion, filename):
    try:
        return send_from_directory(os.path.join("static", "music", emotion), filename)
    except FileNotFoundError:
        return jsonify({"error": "Music file not found"}), 404

# API Route to Get Songs Based on Emotion
@app.route("/get_songs/<emotion>")
def get_songs(emotion):
    if emotion not in music_recommendations:
        return jsonify({"error": "Invalid emotion"}), 400
        
    songs = [f"/music/{emotion}/{song}" 
            for song in music_recommendations.get(emotion, [])]
    return jsonify(songs)

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5000))  # Changed port
    app.run(host='0.0.0.0', port=port, debug=True)