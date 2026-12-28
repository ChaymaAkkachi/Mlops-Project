# Automatic tests of the API, without starting a server
# Run from the project root: python -m pytest tests/test_ci.py -v
import os

# Use the model folder, not the MLflow server (must be set before importing the API)
os.environ["MODEL_URI"] = "api/model"

from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

HIGH_RISK = {"age": "[70-80)", "gender": "Female", "time_in_hospital": 9,
             "num_lab_procedures": 60, "num_procedures": 2, "num_medications": 25,
             "number_outpatient": 1, "number_emergency": 2, "number_inpatient": 4,
             "number_diagnoses": 9, "insulin": "Up", "change": "Ch", "diabetesMed": "Yes"}

LOW_RISK = {"age": "[40-50)", "gender": "Male", "time_in_hospital": 2,
            "num_lab_procedures": 20, "num_procedures": 0, "num_medications": 5,
            "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
            "number_diagnoses": 3, "insulin": "No", "change": "No", "diabetesMed": "No"}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "good"}


def test_high_risk_patient():
    response = client.post("/predict", json=HIGH_RISK)
    assert response.status_code == 200
    assert response.json()["readmitted"] == 1


def test_low_risk_patient():
    response = client.post("/predict", json=LOW_RISK)
    assert response.status_code == 200
    assert response.json()["readmitted"] == 0


def test_invalid_data_rejected():
    response = client.post("/predict", json=dict(HIGH_RISK, time_in_hospital="abc"))
    assert response.status_code == 422