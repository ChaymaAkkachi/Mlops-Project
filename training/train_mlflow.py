# ===== 1. Import the libraries =====
import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

# ===== 2. Load and clean the data =====
# Run this script from the project root: python training/train_mlflow.py
df = pd.read_csv("data/diabetic_data.csv", na_values="?", low_memory=False)

# remove patients who died or went to hospice (they cannot be readmitted)
df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
# remove the few rows with an unknown gender
df = df[df["gender"].isin(["Male", "Female"])]

# ===== 3. Choose the 13 inputs and the target =====
NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
AGE_ORDER = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
             "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
CATEGORY = ["gender", "insulin", "change", "diabetesMed"]

X = df[NUMERIC + ["age"] + CATEGORY]
y = (df["readmitted"] == "<30").astype(int)   # 1 = readmitted within 30 days

# 80% to learn, 20% to test (same split at every run)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ===== 4. Pipeline = preparation + model, in one object =====
def build_pipeline(classifier):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("age", Pipeline([("order", OrdinalEncoder(categories=[AGE_ORDER])),
                          ("scale", StandardScaler())]), ["age"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY),
    ])
    return Pipeline([("prep", prep), ("model", classifier)])

# ===== 5. Function: train ONE model and record it in MLflow =====
def run_trial(name, classifier):
    pipe = build_pipeline(classifier)
    with mlflow.start_run(run_name=name):
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        # --- Parameters: the settings of this trial ---
        mlflow.log_param("model_type", name)
        mlflow.log_params(classifier.get_params())   # all the settings of the model

        # --- Metrics: the results (readmitted patients = class 1) ---
        mlflow.log_metric("accuracy", accuracy_score(y_test, pred))
        mlflow.log_metric("precision", precision_score(y_test, pred, zero_division=0))
        mlflow.log_metric("recall", recall_score(y_test, pred))
        mlflow.log_metric("f1", f1_score(y_test, pred))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, proba))

        # --- Artifact: the whole pipeline (preparation + model) ---
        mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

        print(name, "-> auc:", round(roc_auc_score(y_test, proba), 3),
              "| recall:", round(recall_score(y_test, pred), 3),
              "| f1:", round(f1_score(y_test, pred), 3))

# ===== 6. Main program: 3 trials = 3 runs =====
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("diabetes-readmission")

run_trial("logistic-regression",
          LogisticRegression(max_iter=1000, class_weight="balanced"))
run_trial("random-forest",
          RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=30,
                                 class_weight="balanced", random_state=42, n_jobs=-1))
run_trial("gradient-boosting",
          HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.1,
                                         class_weight="balanced", random_state=42))