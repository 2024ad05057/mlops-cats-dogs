# MLOps Cats vs Dogs Classification

It is end-to-end MLOps project for training, versioning, testing, containerizing, deploying, monitoring, and evaluating a Cats vs Dogs image classification model

## Project Objective

In this project implements a complete MLOps workflow i.e.,

- Dataset management and versioning with DVC
- CNN model development using TensorFlow/Keras
- Versioned model artifact management
- Automated testing with Pytest
- CI/CD with GitHub Actions
- Docker containerization
- GitHub Container Registry (GHCR)
- Kubernetes deployment
- FastAPI model serving
- Application metrics and logging
- Prometheus monitoring
- Grafana visualization
- Post-deployment model evaluation

## Architecture

```text
Dataset
   ↓
DVC
   ↓
Model Training
   ↓
Model Artifact
   ↓
GitHub Release
   ↓
GitHub Actions
   ↓
Docker
   ↓
GHCR
   ↓
Kubernetes
   ↓
FastAPI
   ↓
Prometheus
   ↓
Grafana
   ↓
Post-Deployment Evaluation
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Deep Learning | TensorFlow / Keras |
| API | FastAPI + Uvicorn |
| Dataset Versioning | DVC |
| Testing | Pytest |
| Containerization | Docker |
| Container Registry | GitHub Container Registry |
| CI/CD | GitHub Actions |
| Orchestration | Kubernetes / kind |
| Local Runtime | Colima |
| Monitoring | Prometheus |
| Visualization | Grafana |

## Project Structure
![img.png](img.png)

```text
mlops-cats-dogs/
├── data/
├── evaluation/
├── models/
├── reports/
├── scripts/
├── src/
├── tests/
├── k8s/
├── .github/workflows/
├── Dockerfile
├── requirements.txt
└── README.md
```

## M1 – Dataset and Data Versioning

The Cats vs Dogs dataset is organized into separate cat and dog classes.

DVC is used to version and manage the dataset while maintaining large ML data artifacts outside normal Git source control.

## M2 – Model Development

A CNN-based binary image classification model was developed using TensorFlow/Keras.

Input processing:

- RGB images
- Image size: `224 × 224`
- Pixel normalization: `0–1`

The model produces a dog probability.

Classification:

```text
dog probability >= 0.5 → dog
dog probability < 0.5  → cat
```

Model artifact:

```text
models/cats_dogs_cnn.h5
```

## M3 – Model Artifact Management

The trained model is maintained as a versioned GitHub Release artifact.

Release:

```text
model-v1
```

Artifact:

```text
cats_dogs_cnn.h5
```

The CI/CD workflow downloads the model artifact before building the Docker image.

## M4 – CI/CD

GitHub Actions performs:

1. Checkout repository
2. Setup Python 3.11
3. Install dependencies
4. Run Pytest
5. Download model artifact
6. Setup Docker Buildx
7. Authenticate with GHCR
8. Build Docker image
9. Push Docker image

Docker image:

```text
ghcr.io/2024ad05057/mlops-cats-dogs
```

The image is built for:

```text
linux/amd64
linux/arm64
```

## Kubernetes Deployment

The FastAPI service is deployed to Kubernetes using a Deployment and Service.

The API listens on port `8000`.

The deployment includes:

- CPU and memory requests/limits
- Startup probe
- Readiness probe
- Liveness probe

All health probes use:

```text
/health
```

The startup probe allows TensorFlow/model initialization time before liveness checking begins.

## FastAPI API

### Health

```http
GET /health
```

Example:

```bash
curl http://localhost:8000/health
```

Example response:

```json
{
  "status": "healthy",
  "model": "cats_dogs_cnn.h5"
}
```

### Prediction

```http
POST /predict
```

Example:

```bash
curl -X POST   -F "file=@image.jpg"   http://localhost:8000/predict
```

Example response:

```json
{
  "predicted_label": "dog",
  "cat_probability": 0.012,
  "dog_probability": 0.988,
  "latency_seconds": 0.0706
}
```

### Application Metrics

```http
GET /metrics
```

The endpoint reports basic request count, successful prediction count, and average latency.

### Prometheus Metrics

```http
GET /prometheus
```

Prometheus-compatible metrics are exposed for scraping.

## M5 – Monitoring and Logging

The inference service provides operational logging without storing sensitive image contents.

Tracked application metrics include:

```text
cats_dogs_requests_total
cats_dogs_predictions_total
cats_dogs_request_latency_seconds
cats_dogs_prediction_latency_seconds
```

### Prometheus

Prometheus scrapes:

```text
cats-dogs-service:8000/prometheus
```

Scrape interval:

```text
15 seconds
```

The Kubernetes Prometheus target was verified as:

```text
cats-dogs-api → UP
```

### Grafana

Grafana is connected to Prometheus.

The monitoring dashboard contains five panels:

1. Total Prediction Requests
2. Successful Predictions
3. Request Rate
4. Average Latency
5. Prediction Latency

The dashboard was tested using actual prediction requests sent to the deployed Kubernetes API.

## Post-Deployment Evaluation

A labeled evaluation batch containing:

- 5 cat images
- 5 dog images

was sent to the deployed inference API.

Each true label was compared with the model prediction.

### Results

| Metric | Result |
|---|---:|
| Total samples | 10 |
| Correct predictions | 9 |
| Incorrect predictions | 1 |
| Accuracy | 90.00% |
| Average latency | 0.0703 seconds |
| Average latency | 70.3 ms |

One cat image (`evaluation/cats/5.jpg`) was incorrectly classified as a dog. The other nine samples were classified correctly.

### Evaluation Artifacts

```text
reports/
├── post_deployment_predictions.csv
├── post_deployment_results.csv
└── post_deployment_metrics.json
```

Evaluation script:

```text
scripts/post_deployment_eval.py
```

## Local Setup

Create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Test:

```bash
curl http://localhost:8000/health
```

Metrics:

```bash
curl http://localhost:8000/metrics
```

Prometheus metrics:

```bash
curl http://localhost:8000/prometheus
```

## Run Tests

```bash
pytest -v
```

## Kubernetes Commands

Check nodes:

```bash
kubectl get nodes
```

Check pods:

```bash
kubectl get pods
```

Check services:

```bash
kubectl get svc
```

Check deployment:

```bash
kubectl get deployment cats-dogs-api
```

## Access the Kubernetes API

```bash
kubectl port-forward service/cats-dogs-service 8000:8000
```

Then:

```bash
curl http://localhost:8000/health
```

## Access Prometheus

```bash
kubectl port-forward service/prometheus 9090:9090
```

Check readiness:

```bash
curl http://localhost:9090/-/ready
```

Check targets:

```bash
curl http://localhost:9090/api/v1/targets
```

The Cats vs Dogs API target should report `up`.

## Access Grafana

```bash
kubectl port-forward service/grafana 3000:3000
```

Open:

```text
http://localhost:3000
```

Grafana uses Prometheus as its data source.

## Run Post-Deployment Evaluation

Start the API port-forward:

```bash
kubectl port-forward service/cats-dogs-service 8000:8000
```

Run:

```bash
python scripts/post_deployment_eval.py
```

The script generates:

```text
reports/post_deployment_results.csv
reports/post_deployment_metrics.json
```

## Final MLOps Workflow

```text
Dataset
  ↓
DVC
  ↓
CNN Model
  ↓
Versioned Model Artifact
  ↓
GitHub Actions
  ↓
Pytest
  ↓
Docker Build
  ↓
GHCR
  ↓
Kubernetes
  ↓
FastAPI
  ↓
Prometheus
  ↓
Grafana
  ↓
Post-Deployment Evaluation
```

## Final Results

The deployed model was evaluated using 10 labeled images.

Final measured results:

- Correct predictions: **9/10**
- Accuracy: **90.00%**
- Incorrect predictions: **1**
- Average latency: **70.3 ms**

This project demonstrates an end-to-end MLOps lifecycle from dataset versioning and model development through automated delivery, Kubernetes deployment, monitoring, and post-deployment model evaluation.
