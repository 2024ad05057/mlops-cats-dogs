import csv
import json
import os
import time

import requests


API_URL = "http://127.0.0.1:8000/predict"
INPUT_CSV = "reports/post_deployment_predictions.csv"
OUTPUT_CSV = "reports/post_deployment_results.csv"
OUTPUT_JSON = "reports/post_deployment_metrics.json"


def main():

    results = []

    with open(INPUT_CSV, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:

            image_path = row["image"]
            true_label = row["true_label"]

            print(f"Testing: {image_path}")

            if not os.path.exists(image_path):
                print(f"ERROR: image not found: {image_path}")
                continue

            start = time.time()

            with open(image_path, "rb") as image_file:

                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            os.path.basename(image_path),
                            image_file,
                            "image/jpeg",
                        )
                    },
                    timeout=120,
                )

            elapsed = time.time() - start

            response.raise_for_status()

            prediction = response.json()

            predicted_label = prediction["predicted_label"]

            correct = (
                predicted_label == true_label
            )

            results.append(
                {
                    "image": image_path,
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "correct": correct,
                    "latency_seconds": prediction[
                        "latency_seconds"
                    ],
                }
            )

            print(
                f"  True: {true_label} | "
                f"Predicted: {predicted_label} | "
                f"Correct: {correct} | "
                f"Latency: {prediction['latency_seconds']}s"
            )

    if not results:
        raise RuntimeError(
            "No evaluation results were generated."
        )

    total = len(results)

    correct = sum(
        1 for r in results if r["correct"]
    )

    accuracy = correct / total

    average_latency = sum(
        r["latency_seconds"]
        for r in results
    ) / total

    # Save detailed results

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "true_label",
                "predicted_label",
                "correct",
                "latency_seconds",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    # Save summary metrics

    metrics = {
        "total_requests": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "accuracy": round(accuracy, 4),
        "accuracy_percent": round(
            accuracy * 100,
            2,
        ),
        "average_latency_seconds": round(
            average_latency,
            4,
        ),
    }

    with open(
        OUTPUT_JSON,
        "w",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
        )

    print("\nPost-deployment evaluation")
    print("--------------------------------")
    print(f"Total requests: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(
        f"Average latency: "
        f"{average_latency:.4f}s"
    )

    print("\nFiles generated:")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()