import os
import json
import random
import subprocess
import tempfile

import requests


API_URL = "http://127.0.0.1:8000/predict"

CAT_DIR = "data/raw/cats"
DOG_DIR = "data/raw/dogs"

SAMPLES_PER_CLASS = 5


def collect_samples(directory, label, count):
    files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.seed(42)
    selected = random.sample(files, count)

    return [
        {
            "path": path,
            "true_label": label,
        }
        for path in selected
    ]


def main():

    samples = []

    samples.extend(
        collect_samples(
            CAT_DIR,
            "cat",
            SAMPLES_PER_CLASS,
        )
    )

    samples.extend(
        collect_samples(
            DOG_DIR,
            "dog",
            SAMPLES_PER_CLASS,
        )
    )

    results = []

    for sample in samples:

        with open(sample["path"], "rb") as image:

            response = requests.post(
                API_URL,
                files={
                    "file": (
                        os.path.basename(sample["path"]),
                        image,
                        "image/jpeg",
                    )
                },
                timeout=120,
            )

        response.raise_for_status()

        prediction = response.json()

        predicted_label = prediction["predicted_label"]

        result = {
            "file": sample["path"],
            "true_label": sample["true_label"],
            "predicted_label": predicted_label,
            "correct": (
                predicted_label == sample["true_label"]
            ),
            "latency_seconds": prediction[
                "latency_seconds"
            ],
        }

        results.append(result)

        print(
            f"{sample['path']} | "
            f"true={sample['true_label']} | "
            f"predicted={predicted_label} | "
            f"correct={result['correct']} | "
            f"latency={result['latency_seconds']:.4f}s"
        )

    correct = sum(
        result["correct"]
        for result in results
    )

    total = len(results)

    accuracy = correct / total

    average_latency = sum(
        result["latency_seconds"]
        for result in results
    ) / total

    summary = {
        "total_requests": total,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 4),
        "average_latency_seconds": round(
            average_latency,
            4,
        ),
        "samples_per_class": SAMPLES_PER_CLASS,
    }

    print("\nPost-deployment evaluation")
    print(json.dumps(summary, indent=2))

    os.makedirs("reports", exist_ok=True)

    with open(
        "reports/post_deployment_metrics.json",
        "w",
    ) as f:
        json.dump(
            {
                "summary": summary,
                "results": results,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()