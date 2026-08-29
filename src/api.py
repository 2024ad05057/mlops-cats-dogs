import io
import logging
import os
import time

import numpy as np
import tensorflow as tf

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image
from prometheus_client import Counter, Histogram, generate_latest
from prometheus_client import CONTENT_TYPE_LATEST


MODEL_PATH = "models/cats_dogs_cnn.h5"
IMAGE_SIZE = (224, 224)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("cats-dogs-api")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Cats vs Dogs Classification API",
    version="1.0.0",
)


# --------------------------------------------------
# Simple in-app metrics
# --------------------------------------------------

request_count = 0
prediction_count = 0
total_latency = 0.0


# --------------------------------------------------
# Prometheus metrics
# --------------------------------------------------

PROM_REQUEST_COUNT = Counter(
    "cats_dogs_requests_total",
    "Total number of API prediction requests",
)

PROM_PREDICTION_COUNT = Counter(
    "cats_dogs_predictions_total",
    "Total number of successful predictions",
)

PROM_REQUEST_LATENCY = Histogram(
    "cats_dogs_request_latency_seconds",
    "Prediction request latency in seconds",
)

PROM_PREDICTION_LATENCY = Histogram(
    "cats_dogs_prediction_latency_seconds",
    "Successful prediction latency in seconds",
)


# --------------------------------------------------
# Model
# --------------------------------------------------

model = None


def classify_probability(dog_probability):
    if dog_probability >= 0.5:
        return "dog"

    return "cat"


def get_model():
    global model

    if model is None:

        logger.info(
            "Loading model from %s",
            MODEL_PATH,
        )

        if not os.path.exists(MODEL_PATH):

            logger.error(
                "Model not found: %s",
                MODEL_PATH,
            )

            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        model = tf.keras.models.load_model(
            MODEL_PATH
        )

        logger.info(
            "Model loaded successfully"
        )

    return model


# --------------------------------------------------
# Health
# --------------------------------------------------

@app.get("/health")
def health():

    logger.info(
        "GET /health"
    )

    return {
        "status": "healthy",
        "model": "cats_dogs_cnn.h5",
    }


# --------------------------------------------------
# Simple application metrics
# --------------------------------------------------

@app.get("/metrics")
def metrics():

    average_latency = (
        total_latency / prediction_count
        if prediction_count > 0
        else 0.0
    )

    logger.info(
        "GET /metrics"
    )

    return {
        "request_count": request_count,
        "prediction_count": prediction_count,
        "average_latency_seconds": round(
            average_latency,
            4,
        ),
    }


# --------------------------------------------------
# Prometheus metrics
# --------------------------------------------------

@app.get("/prometheus")
def prometheus_metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    global request_count
    global prediction_count
    global total_latency

    request_count += 1

    PROM_REQUEST_COUNT.inc()

    start_time = time.time()

    logger.info(
        "POST /predict | filename=%s | content_type=%s",
        file.filename,
        file.content_type,
    )

    # --------------------------------------------------
    # Validate file
    # --------------------------------------------------

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):

        logger.warning(
            "Invalid image upload | filename=%s | content_type=%s",
            file.filename,
            file.content_type,
        )

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    try:

        # --------------------------------------------------
        # Read image
        # --------------------------------------------------

        contents = await file.read()

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        image = image.resize(
            IMAGE_SIZE
        )

        # --------------------------------------------------
        # Preprocess
        # --------------------------------------------------

        image_array = np.array(
            image
        )

        image_array = image_array.astype(
            np.float32
        ) / 255.0

        image_array = np.expand_dims(
            image_array,
            axis=0,
        )

        # --------------------------------------------------
        # Prediction
        # --------------------------------------------------

        prediction = get_model().predict(
            image_array,
            verbose=0,
        )

        dog_probability = float(
            prediction[0][0]
        )

        cat_probability = (
            1.0 - dog_probability
        )

        predicted_label = (
            classify_probability(
                dog_probability
            )
        )

        # --------------------------------------------------
        # Metrics
        # --------------------------------------------------

        latency = (
            time.time() - start_time
        )

        prediction_count += 1
        total_latency += latency

        PROM_PREDICTION_COUNT.inc()

        PROM_REQUEST_LATENCY.observe(
            latency
        )

        PROM_PREDICTION_LATENCY.observe(
            latency
        )

        # --------------------------------------------------
        # Logging
        # --------------------------------------------------

        logger.info(
            "Prediction completed | "
            "label=%s | "
            "cat_probability=%.4f | "
            "dog_probability=%.4f | "
            "latency=%.4fs",
            predicted_label,
            cat_probability,
            dog_probability,
            latency,
        )

        # --------------------------------------------------
        # Response
        # --------------------------------------------------

        return {
            "predicted_label": predicted_label,
            "cat_probability": round(
                cat_probability,
                4,
            ),
            "dog_probability": round(
                dog_probability,
                4,
            ),
            "latency_seconds": round(
                latency,
                4,
            ),
        }

    except HTTPException:
        raise

    except Exception as e:

        latency = (
            time.time() - start_time
        )

        PROM_REQUEST_LATENCY.observe(
            latency
        )

        logger.exception(
            "Prediction failed | "
            "filename=%s | "
            "latency=%.4fs",
            file.filename,
            latency,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        )