```python
import os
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

# IMPORTANT:
# Confirm this mapping against your Kaggle training labels.
letters = [
    'A', 'B', 'C', 'D', 'E',
    'F', 'G', 'H', 'I',
    'K', 'L', 'M', 'N', 'O',
    'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z'
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    try:
        logger.info("Loading SignSpeak AI model...")

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        logger.info("SignSpeak model loaded successfully!")

        if model.output_shape[-1] != len(letters):
            raise ValueError(
                "Model output classes do not match alphabet mapping"
            )

    except Exception:
        logger.exception("Model loading failed")
        raise

    yield

    logger.info("Application shutting down")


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
        "model_loaded": model is not None
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image"
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Empty image uploaded"
            )

        nparr = np.frombuffer(contents, np.uint8)

        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image file"
            )

        # Image preprocessing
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

        # Prediction
        prediction = model.predict(
            input_tensor,
            verbose=0
        )

        predicted_class = int(np.argmax(prediction[0]))

        predicted_letter = letters[predicted_class]

        confidence = float(np.max(prediction[0])) * 100

        return {
            "project": "SignSpeak AI",
            "predicted_letter": predicted_letter,
            "confidence": round(confidence, 2),
            "status": "success"
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Prediction error")

        raise HTTPException(
            status_code=500,
            detail="Sign prediction failed"
        )

    finally:
        await file.close()
```
