# MLOps Project: Diabetic Hospital Readmission

Prediction of the 30-day hospital readmission of diabetic patients.

## The chain

Data -> MLflow tracking -> Registry + API -> Docker -> CI/CD

Git and GitHub: every step is versioned, one branch per part, develop = latest version.

## What to install

### Tools (install once)

- Python 3.10 to 3.12 (check with `python --version`)
- Git (check with `git --version`)
- VS Code with the Python and Jupyter extensions
- A GitHub account
- Docker Desktop (needed from Part 5, Docker)
- ngrok account (only for the Jenkins webhook demo, Part 6)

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
