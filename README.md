# MLOps Project: Diabetic Hospital Readmission

Prediction of the 30-day hospital readmission of diabetic patients.

## The chain

```mermaid
flowchart LR
    A[Data] --> B[Training]
    B --> C[MLflow tracking and Registry]
    C --> D[FastAPI API]
    D --> E[Docker image]
    G[git push] --> H[GitHub Actions and Jenkins]
    H -->|train, test, build| E
    E -->|from develop only| F[GHCR]
    F --> K[Kubernetes: 3 pods]
```
Git and GitHub: every step is versioned, one branch per part, develop = latest version.

## What to install

### Tools (install once)

- Python 3.11 to 3.12 (check with `python --version`)
- Git (check with `git --version`)
- VS Code with the Python and Jupyter extensions
- A GitHub account
- Docker Desktop (needed from Part 5, Docker)
- ngrok account (only for the Jenkins webhook demo, Part 6)
- Minikube and kubectl (only for Kubernetes)

### Python libraries

Create and activate a virtual environment, then install the libraries:

```
python -m venv venv
./venv/Scripts/Activate.ps1
pip install pandas numpy scikit-learn jupyter matplotlib seaborn imbalanced-learn mlflow fastapi uvicorn requests
```

On Mac or Linux, activate with `source venv/bin/activate`.

To get the exact versions used by the API, run `pip install -r requirements.txt` first.

| Library | Used for |
|---|---|
| pandas, numpy | read and prepare the data |
| scikit-learn | train and evaluate the models |
| imbalanced-learn | SMOTE in the modeling notebook |
| matplotlib, seaborn | charts in the notebooks |
| jupyter | run the notebooks |
| mlflow | track the runs and register the model |
| fastapi, uvicorn | build and run the API |
| requests | test the API |

## Folders

- data/: dataset
- notebooks/: first model
- training/: training tracked by MLflow
- registry/: model registration
- api/: FastAPI API
- tests/: tests
- ci/: training in the CI
- docker/: Dockerfile and docker-compose.yml
- docs/: reflection on the runs
- jenkins/: Jenkins server in Docker
- k8s/: Kubernetes Deployment and Service


## How to start

Run these commands from the project root, in PowerShell.

### With Docker Compose (MLflow + API)

```
python ci/entrainer_ci.py
docker compose -f docker/docker-compose.yml up -d mlflow
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
python training/train_mlflow.py
python registry/register_model.py
docker compose -f docker/docker-compose.yml up -d --build
python tests/test_api.py
```

MLflow: http://localhost:5000, API: http://localhost:8000/docs

### With Kubernetes (Minikube)

```
minikube start
kubectl apply -f k8s/
kubectl get pods
kubectl port-forward service/readmission-api 8000:80
```

## CI/CD

Each push trains the model, tests the API and builds the image. The image is published on GHCR only from `develop`. GitHub Actions and Jenkins run the same steps.