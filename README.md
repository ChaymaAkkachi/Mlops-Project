# MLOps Project: Diabetic Hospital Readmission

Prediction of the 30-day hospital readmission of diabetic patients.

## The chain

Data -> MLflow tracking -> Registry + API -> Docker -> CI/CD

Git and GitHub: every step is versioned, one branch per part, develop = latest version.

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