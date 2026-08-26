import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_images(data_dir):
    data_dir = Path(data_dir)

    images = []
    labels = []

    for label, class_name in enumerate(["cats", "dogs"]):
        class_dir = data_dir / class_name

        for image_path in class_dir.iterdir():
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(str(image_path))
                labels.append(label)

    return images, labels


def create_split(data_dir, output_dir, random_state=42):
    images, labels = collect_images(data_dir)

    train_images, temp_images, train_labels, temp_labels = train_test_split(
        images,
        labels,
        test_size=0.20,
        random_state=random_state,
        stratify=labels
    )

    val_images, test_images, val_labels, test_labels = train_test_split(
        temp_images,
        temp_labels,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_labels
    )

    splits = {
        "train": (train_images, train_labels),
        "validation": (val_images, val_labels),
        "test": (test_images, test_labels)
    }

    output_dir = Path(output_dir)

    for split_name, (split_images, split_labels) in splits.items():

        for class_name in ["cats", "dogs"]:
            (output_dir / split_name / class_name).mkdir(
                parents=True,
                exist_ok=True
            )

        for image_path, label in zip(split_images, split_labels):

            class_name = "cats" if label == 0 else "dogs"

            destination = (
                output_dir /
                split_name /
                class_name /
                Path(image_path).name
            )

            shutil.copy2(image_path, destination)

    print("Dataset split completed.")
    print(f"Training images: {len(train_images)}")
    print(f"Validation images: {len(val_images)}")
    print(f"Test images: {len(test_images)}")


if __name__ == "__main__":
    create_split(
        data_dir="data/raw",
        output_dir="data/processed"
    )