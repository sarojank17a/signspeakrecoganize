import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import logging
import numpy as np
import cv2
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "sign_language_model.keras"

model = None

letters = [
    "A", "B", "C", "D", "E",
    "F", "G", "H", "I",
    "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z"
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    try:
        logger.info("Loading SignSpeak AI model...")

     
        tf.config.set_visible_devices([], "GPU")

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        logger.info("SignSpeak AI model loaded successfully!")

        logger.info("Model input shape: %s", model.input_shape)
        logger.info("Model output shape: %s", model.output_shape)

        if model.output_shape[-1] != len(letters):
            raise ValueError(
                "Model output classes do not match alphabet mapping"
            )

    except Exception:
        logger.exception("Model loading failed")
        raise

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
        "project": "SignSpeak AI",
        "message": "Sign Language Recognition API is running!",
        "status": "success"
    }



@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_loaded": model is not None,
        "device": "CPU"
    }



@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="AI model is not loaded"
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    try:
   
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )


        nparr = np.frombuffer(contents, np.uint8)

        img = cv2.imdecode(
            nparr,
            cv2.IMREAD_COLOR
        )

        if img is None:
            raise HTTPException(
                status_code=400,
                detail="Unable to read uploaded image"
            )

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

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

        prediction = model.predict(
            input_tensor,
            verbose=0
        )

        predicted_class = int(
            np.argmax(prediction[0])
        )

        if predicted_class >= len(letters):
            raise HTTPException(
                status_code=500,
                detail="Invalid predicted class"
            )

        predicted_letter = letters[predicted_class]

        confidence = float(
            np.max(prediction[0]) * 100
        )

        logger.info(
            "Predicted letter: %s, Confidence: %.2f%%",
            predicted_letter,
            confidence
        )

        return {
            "project": "SignSpeak AI",
            "predicted_letter": predicted_letter,
            "confidence": round(confidence, 2),
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Sign language prediction failed"
        )

    finally:
        await file.close()
