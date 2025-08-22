import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Load the FER2013 dataset
dataset_path = "fer2013.csv"  # Ensure this file is in the same directory

print("Loading dataset...")
df = pd.read_csv(dataset_path)

# Extract features and labels
X = []
y = []

for index, row in df.iterrows():
    emotion_label = row['emotion']
    pixels = np.array(row['pixels'].split(), dtype='float32')
    pixels = pixels.reshape(48, 48)  # Reshape to 48x48
    X.append(pixels)
    y.append(emotion_label)

X = np.array(X) / 255.0  # Normalize pixel values (0-1)
y = np.array(y)

# Reshape X to fit CNN input format (48x48x1)
X = X.reshape(-1, 48, 48, 1)

# Convert labels to categorical (one-hot encoding)
y = to_categorical(y, num_classes=7)

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Dataset loaded successfully!")

# Define CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')  # 7 output classes (Angry, Happy, etc.)
])

# Compile Model
model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

# Train Model
print("Training model...")
history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=25, batch_size=64)

# Save trained model
model.save("emotion_model.h5")
print("Model saved as 'emotion_model.h5'.")

# Plot Training History
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title("Model Training Performance")
plt.show()
