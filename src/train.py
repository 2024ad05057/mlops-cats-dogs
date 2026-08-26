import os
import mlflow
import mlflow.tensorflow

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

TRAIN_DIR = "data/processed/train"
VAL_DIR = "data/processed/validation"
TEST_DIR = "data/processed/test"

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------------
# Data Generators
# -------------------------------

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

validation_generator = validation_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)


# -------------------------------
# CNN Model
# -------------------------------

model = Sequential([
    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(224, 224, 3)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.5),

    Dense(
        1,
        activation="sigmoid"
    )
])


model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# -------------------------------
# MLflow Experiment Tracking
# -------------------------------

mlflow.set_experiment("cats_vs_dogs_baseline")


with mlflow.start_run():

    mlflow.log_param("image_size", "224x224")
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("optimizer", "adam")
    mlflow.log_param("model", "baseline_cnn")
    mlflow.log_param("augmentation", True)

    # ---------------------------
    # Training
    # ---------------------------

    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=EPOCHS
    )

    # ---------------------------
    # Save Model
    # ---------------------------

    model_path = os.path.join(
        MODEL_DIR,
        "cats_dogs_cnn.h5"
    )

    model.save(model_path)

    mlflow.log_artifact(model_path)

    # ---------------------------
    # Evaluation
    # ---------------------------

    test_loss, test_accuracy = model.evaluate(
        test_generator
    )

    mlflow.log_metric(
        "test_loss",
        test_loss
    )

    mlflow.log_metric(
        "test_accuracy",
        test_accuracy
    )

    # ---------------------------
    # Predictions
    # ---------------------------

    predictions = model.predict(test_generator)

    predicted_classes = (
        predictions > 0.5
    ).astype(int).flatten()

    true_classes = test_generator.classes

    accuracy = accuracy_score(
        true_classes,
        predicted_classes
    )

    mlflow.log_metric(
        "classification_accuracy",
        accuracy
    )

    # ---------------------------
    # Confusion Matrix
    # ---------------------------

    cm = confusion_matrix(
        true_classes,
        predicted_classes
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["Cat", "Dog"],
        yticklabels=["Cat", "Dog"]
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Cats vs Dogs Confusion Matrix")

    confusion_path = "confusion_matrix.png"

    plt.savefig(confusion_path)
    plt.close()

    mlflow.log_artifact(confusion_path)

    # ---------------------------
    # Loss Curve
    # ---------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()

    loss_path = "loss_curve.png"

    plt.savefig(loss_path)
    plt.close()

    mlflow.log_artifact(loss_path)

    # ---------------------------
    # Accuracy Curve
    # ---------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")

    plt.legend()

    accuracy_path = "accuracy_curve.png"

    plt.savefig(accuracy_path)
    plt.close()

    mlflow.log_artifact(accuracy_path)

    print("Test Accuracy:", test_accuracy)
    print("Classification Accuracy:", accuracy)