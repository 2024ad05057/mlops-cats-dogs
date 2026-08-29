import os
import io
import time

import numpy as np
import tensorflow as tf

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image


MODEL_PATH = "models/cats_dogs_cnn.h5"
IMAGE_SIZE = (224, 224)

app = FastAPI(
    title="Cats vs Dogs Classification API",
    version="1.0.0"
)


def classify_probability(dog_probability):
    if dog_probability >= 0.5:
        return "dog"

    return "cat"


model = None


def get_model():
    global model

    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        model = tf.keras.models.load_model(
            MODEL_PATH
        )

    return model


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "cats_dogs_cnn.h5"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    start_time = time.time()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:
        contents = await file.read()

        image = Image.open(
            io.BytesIO(contents)
        ).convert("RGB")

        image = image.resize(IMAGE_SIZE)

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
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )