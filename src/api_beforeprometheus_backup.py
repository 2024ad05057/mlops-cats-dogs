import os
import io
import time
import logging

import numpy as np
import tensorflow as tf

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image


MODEL_PATH = "models/cats_dogs_cnn.h5"
IMAGE_SIZE = (224, 224)


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("cats-dogs-api")


# --------------------------------------------------
# Application
# --------------------------------------------------

app = FastAPI(
    title="Cats vs Dogs Classification API",
    version="1.0.0"
)


# --------------------------------------------------
# Basic application metrics
# --------------------------------------------------

request_count = 0
prediction_count = 0
total_latency = 0.0


def classify_probability(dog_probability):
    if dog_probability >= 0.5:
        return "dog"

    return "cat"


model = None


def get_model():
    global model

    if model is None:
        logger.info("Loading model from %s", MODEL_PATH)

        if not os.path.exists(MODEL_PATH):
            logger.error("Model not found: %s", MODEL_PATH)
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        model = tf.keras.models.load_model(
            MODEL_PATH
        )

        logger.info("Model loaded successfully")

    return model


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    logger.info("GET /health")

    return {
        "status": "healthy",
        "model": "cats_dogs_cnn.h5"
    }


# --------------------------------------------------
# Metrics endpoint
# --------------------------------------------------

@app.get("/metrics")
def metrics():

    average_latency = (
        total_latency / prediction_count
        if prediction_count > 0
        else 0.0
    )

    logger.info("GET /metrics")

    return {
        "request_count": request_count,
        "prediction_count": prediction_count,
        "average_latency_seconds": round(
            average_latency,
            4
        )
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    global request_count
    global prediction_count
    global total_latency

    request_count += 1

    start_time = time.time()

    logger.info(
        "POST /predict | filename=%s | content_type=%s",
        file.filename,
        file.content_type
    )

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        logger.warning(
            "Invalid file type | filename=%s | content_type=%s",
            file.filename,
            file.content_type
        )

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:

        contents = await file.read()

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        image = image.resize(
            IMAGE_SIZE
        )

        image_array = np.array(image)

        image_array = image_array.astype(
            np.float32
        ) / 255.0

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        prediction = get_model().predict(
            image_array,
            verbose=0
        )

        dog_probability = float(
            prediction[0][0]
        )

        cat_probability = 1.0 - dog_probability

        predicted_label = classify_probability(
            dog_probability
        )

        latency = time.time() - start_time

        prediction_count += 1
        total_latency += latency

        logger.info(
            "Prediction completed | label=%s | "
            "cat_probability=%.4f | "
            "dog_probability=%.4f | "
            "latency=%.4fs",
            predicted_label,
            cat_probability,
            dog_probability,
            latency
        )

        return {
            "predicted_label": predicted_label,
            "cat_probability": round(
                cat_probability,
                4
            ),
            "dog_probability": round(
                dog_probability,
                4
            ),
            "latency_seconds": round(
                latency,
                4
            )
        }

    except Exception as e:

        latency = time.time() - start_time

        logger.exception(
            "Prediction failed | filename=%s | latency=%.4fs",
            file.filename,
            latency
        )

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )