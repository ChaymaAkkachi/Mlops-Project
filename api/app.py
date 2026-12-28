# ===== 1. Import the libraries =====
import os
from typing import Literal
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ===== 2. Create the application =====
app = FastAPI(title="Diabetes Readmission API")

# ===== 3. Read the configuration from environment variables =====
# Same code on the laptop, in Docker and in the CI: only the variables change.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/diabetes-readmission-model@champion")

# ===== 4. Load the champion ONLY ONCE, at startup =====
# MODEL_URI can be a Registry address (models:/...) or a simple folder
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)
print(f"Model loaded from: {MODEL_URI}")

# ===== 5. Describe the expected data (validated automatically) =====
class Patient(BaseModel):
    age: Literal["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
                 "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
    gender: Literal["Male", "Female"]
    time_in_hospital: int = Field(ge=1, le=14)       # days in hospital
    num_lab_procedures: int = Field(ge=0, le=200)
    num_procedures: int = Field(ge=0, le=20)
    num_medications: int = Field(ge=0, le=100)
    number_outpatient: int = Field(ge=0, le=100)     # visits in the previous year
    number_emergency: int = Field(ge=0, le=100)
    number_inpatient: int = Field(ge=0, le=100)
    number_diagnoses: int = Field(ge=1, le=20)
    insulin: Literal["No", "Steady", "Up", "Down"]
    change: Literal["Ch", "No"]                      # Ch = medication changed
    diabetesMed: Literal["Yes", "No"]

# ===== 6. Route /health: check that the API is alive =====
@app.get("/health")
def health():
    return {"status": "ok"}

# ===== 7. Route /predict: receive a patient, return the prediction =====
@app.post("/predict")
def predict(patient: Patient):
    # a) the patient becomes a one-row table (the pipeline prepares it by itself)
    row = pd.DataFrame([patient.model_dump()])
    # b) probability of readmission, and the decision (1 = readmitted within 30 days)
    probability = float(model.predict_proba(row)[0, 1])
    result = int(model.predict(row)[0])
    return {"readmitted": result,
            "probability": round(probability, 3),
            "message": ("High risk: readmission within 30 days" if result == 1
                        else "Lower risk: no readmission expected within 30 days")}