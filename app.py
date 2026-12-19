import os
import numpy as np
import cv2
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
import string
import tensorflow as tf

app = FastAPI()
model = tf.keras.models.load_model('sign_language_model.keras')

# Load the model
MODEL_PATH = "sign_language_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Label mapping
letters = list(string.ascii_uppercase)
def label_to_char(label):
    return letters[label]

@app.get("/")
def home():
    return {"message": "Sign Language Recognition API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read upload image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Preprocess image
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    normalized = resized / 255.0
    input_tensor = np.expand_dims(normalized, axis=(0, -1))
    
    # Run inference
    prediction = model.predict(input_tensor, verbose=0)
    predicted_class = np.argmax(prediction)
    predicted_letter = label_to_char(predicted_class)
    
    return {"predicted_letter": predicted_letter}
