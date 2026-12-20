import os
import string
import logging

import numpy as np
import cv2
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "sign_language_model.keras"
letters = list(string.ascii_uppercase)

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    try:
        logger.info("Loading SignSpeak AI model...")
        model = tf.keras.models.load_model(MODEL_PATH)
        logger.info("SignSpeak model loaded successfully!")

    except Exception as e:
        logger.exception("Model loading failed")
        raise RuntimeError(f"Model loading failed: {str(e)}")

    yield

    logger.info("SignSpeak application shutting down")


app = FastAPI(
    title="SignSpeak AI",
    description="AI-powered Sign Language Recognition API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "SignSpeak AI Sign Language Recognition API is running!",
        "status": "success"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="AI model is not loaded"
        )

    try:
        
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="Please upload a valid image file"
            )

       
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(
                status_code=400,
                detail="Unable to decode uploaded image"
            )

       
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        resized = cv2.resize(
            gray,
            (28, 28),
            interpolation=cv2.INTER_AREA
        )

        normalized = resized.astype("float32") / 255.0

        input_tensor = np.expand_dims(
            normalized,
            axis=(0, -1)
        )

       
        prediction = model.predict(input_tensor, verbose=0)

        predicted_class = int(np.argmax(prediction[0]))

        if predicted_class < 0 or predicted_class >= len(letters):
            raise HTTPException(
                status_code=500,
                detail="Model predicted an invalid class"
            )

        predicted_letter = letters[predicted_class]

        confidence = float(np.max(prediction[0]))

        return {
            "project": "SignSpeak AI",
            "predicted_letter": predicted_letter,
            "confidence": round(confidence * 100, 2),
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try another image."
        )
