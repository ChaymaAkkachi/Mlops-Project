# Trains the champion model in the CI, without any MLflow server
# Run from the project root: python ci/entrainer_ci.py
import shutil
import pandas as pd
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ===== 1. Load and clean the data (same as training/train_mlflow.py) =====
df = pd.read_csv("data/diabetic_data.csv", na_values="?", low_memory=False)
df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
df = df[df["gender"].isin(["Male", "Female"])]

NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency",
           "number_inpatient", "number_diagnoses"]
AGE_ORDER = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
             "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
CATEGORY = ["gender", "insulin", "change", "diabetesMed"]

X = df[NUMERIC + ["age"] + CATEGORY]
y = (df["readmitted"] == "<30").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ===== 2. Train the random forest (the champion, same settings) =====
prep = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("age", Pipeline([("order", OrdinalEncoder(categories=[AGE_ORDER])),
                      ("scale", StandardScaler())]), ["age"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY),
])
model = Pipeline([
    ("prep", prep),
    ("model", RandomForestClassifier(n_estimators=100, max_depth=10,
                                     min_samples_leaf=30, class_weight="balanced",
                                     random_state=42, n_jobs=-1)),
])
model.fit(X_train, y_train)

# ===== 3. Stop the pipeline if the model is too weak =====
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
print("AUC:", round(auc, 3))
if auc < 0.60:
    raise SystemExit("Model too weak: AUC below 0.60")

# ===== 4. Write the model into api/model, for the tests and the Docker image =====
shutil.rmtree("api/model", ignore_errors=True)
mlflow.sklearn.save_model(model, "api/model", serialization_format="cloudpickle")
print("Model trained and written to api/model")