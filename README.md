# MLOps Cats vs Dogs Classification

It is end-to-end MLOps project for training, versioning, testing, containerizing, deploying, monitoring, and evaluating a Cats vs Dogs image classification model

## Assignment

**Course:** MLOps (S1-25_AIMLCZG523)  
**Assignment:** Assignment 2  

**Use Case:** Binary image classification (Cats vs Dogs) for a pet adoption platform.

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
![projectstructure](screenshots/projectstructure.png)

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

## M1 – Model Development & Experiment Tracking ##

## Dataset and Data Versioning

The Cats vs Dogs dataset is organized into separate cat and dog classes.

Git is used for source code and project file versioning.

DVC is used to version and manage the dataset while maintaining large ML data artifacts outside normal Git source control.
## Important Files
data/
.dvc/
*.dvc


![DVC and Data](screenshots/dvc.png)

## Data Preprocessing
The images are preprocessed before being passed to the CNN model.

## Preprocessing File
src/preprocess.py

Preprocessing Steps
Load the image 
Convert the image to RGB format
Resize the image to 224 × 224
Convert the image to a numerical array
Normalize pixel values to the range 0–1

The same preprocessing approach is used during inference so that the input format remains consistent between training and deployment.

![Preprocessing](screenshots/preprocess.png)

## CNN Model Development
A Convolutional Neural Network (CNN) is used for binary image classification. It was developed using TensorFlow/Keras.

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

## Experiment Tracking with MLflow
MLflow is used to track the model development experiments.
![Mlflow](screenshots/mlflow.png)

## Model Artifact Management and Versioning

The trained model is maintained as a versioned GitHub Release artifact.

Release:

```text
model-v1
```

Artifact:

```text
cats_dogs_cnn.h5
```
![Model details](screenshots/models.png)

The CI/CD workflow downloads the model artifact before building the Docker image.


## M2 – Model Packaging & Containerization ##

## FastAPI Inference Service

The trained model is exposed through a REST API using FastAPI.
## API File
src/api.py
## Endpoints
/health
/predict
/metrics
/prometheus

![API details](screenshots/api.png)
## Environment Specification
Python dependencies are defined in "requirements.txt"

## Docker Containerization
The inference service is containerized using Docker.

Dockerfile

Docker provides a reproducible environment containing the application, dependencies, and model.
![API details](screenshots/docker.png)


## M3 – CI Pipeline for Build, Test & Image Creation ##

## Automated Testing
Pytest is used for automated testing.

code files/directory:
tests/

pytest -v

![Automated testing details](screenshots/testing.png)

## GitHub Actions CI Pipeline
The CI workflow is defined in:
.github/workflows/ci.yml

The workflow is triggered by repository changes according to the configured GitHub Actions workflow.

![githubactions.png](screenshots/githubactions.png)
## Container Image Publishing
Docker image is published to GitHub Container Registry.

Registry
GitHub Container Registry (GHCR)


![ghcr.png](screenshots/ghcr.png)

Docker image:
```text
ghcr.io/2024ad05057/mlops-cats-dogs
```

The image is built for:

```text
linux/amd64
linux/arm64
```
The published image is used by the Kubernetes deployment.

## M4 – CD Pipeline & Deployment ##

## Kubernetes Deployment
The application is deployed to a local Kubernetes cluster using kind.

## Infrastructure Files
k8s/deployment.yaml
k8s/service.yaml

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


## CD / Deployment Flow
The container image produced by the CI pipeline is published to GHCR.

The Kubernetes Deployment references the published container image.

![smoketest.png](screenshots/smoketest.png)

### Post-Deployment Smoke Test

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
curl -X POST \
  -F "file=@/Users/mvanitha/Downloads/adorable-puppy-sitting-on-green-grass-photo.jpg" \
  http://127.0.0.1:8000/predict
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

## M5 – Monitoring, Logs & Final Submission ##

## Application Logging

The FastAPI service provides operational logging without storing sensitive image contents.

The service records information related to application requests and prediction processing.

The monitoring implementation is located in:

src/api.py

## Application Metrics

The API provides an application metrics endpoint:

GET /metrics

Test:

curl http://localhost:8000/metrics

The application tracks:

Request count
Successful prediction count
Request latency
Prediction latency

![metrics.png](screenshots/metrics.png)

The Prometheus-compatible metrics are exposed separately through:

/prometheus

## Prometheus Monitoring

Prometheus is used to collect metrics from the deployed FastAPI service.

Prometheus Configuration
k8s/prometheus-config.yaml

Prometheus scrapes:

cats-dogs-service:8000/prometheus

Scrape interval:

15 seconds
Main Metrics
cats_dogs_requests_total


cats_dogs_predictions_total


cats_dogs_request_latency_seconds


cats_dogs_prediction_latency_seconds
23.1 Access Prometheus
kubectl port-forward service/prometheus 9090:9090

Check Prometheus readiness:

curl http://127.0.0.1:9090/-/ready

Check targets:

curl http://127.0.0.1:9090/api/v1/targets

![prometheus.png](screenshots/prometheus.png)
## Grafana Dashboard

Grafana is connected to Prometheus as the monitoring data source.

Access Grafana
kubectl port-forward service/grafana 3000:3000

Open:

http://localhost:3000

The dashboard contains five panels:

Total Prediction Requests
Successful Predictions
Request Rate
Average Latency
Prediction Latency

Prediction requests were generated against the deployed API so that the monitoring dashboard could display actual application activity.

![grafana.png](screenshots/grafana.png)

## Post-Deployment Evaluation

A labeled evaluation batch containing:

- 5 cat images
- 5 dog images

was sent to the deployed inference API.

Each true label was compared with the model prediction.
![postdeployment.png](screenshots/postdeployment.png)
![img.png](screenshots/img.png)

### Results

| Metric | Result |
|---|---:|
| Total samples | 10 |
| Correct predictions | 9 |
| Incorrect predictions | 1 |
| Accuracy | 90.00% |
| Average latency | 0.0703 seconds |
| Average latency | 70.3 ms |

One cat image (`evaluation/cats/5.jpg`) was incorrectly classified as a dog. The other samples were classified correctly.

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
python scripts/post_deployment_eval.py

## Local Setup and Commands ##

Create a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```
```bash
python src/preprocess.py
Python src/train.py
```

## MLflow
```bash
mlflow ui
```
## Testing
pytest -v

## Run the API
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Test:

```bash
curl http://localhost:8000/health
```

Prediction
```bash
curl -X POST \
  -F "file=@/Users/mvanitha/Downloads/adorable-puppy-sitting-on-green-grass-photo.jpg" \
  http://127.0.0.1:8000/predict
```

Metrics:

```bash
curl http://localhost:8000/metrics
```

## Prometheus metrics:

```bash
curl http://localhost:8000/prometheus
```
## Docker
```bash
docker build -t mlops-cats-dogs:latest .
docker run --rm -p 8000:8000 mlops-cats-dogs:latest
```
## Kubernetes Commands
```bash
colima start
kind get clusters
kind create cluster --name cats-dogs-mlops
kubectl cluster-info --context kind-cats-dogs-mlops
kind load docker-image cats-dogs-mlops:1.0 --name cats-dogs-mlops
```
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
DVC + GIT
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
![img_22.png](img_22.png)

## Final Results

The deployed model was evaluated using 10 labeled images.

Final measured results:

- Correct predictions: **9/10**
- Accuracy: **90.00%**
- Incorrect predictions: **1**
- Average latency: **70.3 ms**

## Conclusion

This project demonstrates an end-to-end MLOps workflow for a Cats vs Dogs image classification model.

The workflow covers dataset versioning using DVC, image preprocessing, CNN model development, experiment tracking using MLflow, model artifact management, FastAPI model serving, Docker containerization, automated testing, GitHub Actions CI, GHCR image publishing, Kubernetes deployment, Prometheus monitoring, Grafana visualization, and post-deployment model evaluation.

The deployed model achieved 90% accuracy on a 10-image labeled evaluation batch with an average prediction latency of 70.3 ms.

The project demonstrates how a machine learning model can be developed, packaged, tested, deployed, monitored, and evaluated as part of a complete MLOps lifecycle