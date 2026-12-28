# ===== 1. Import the libraries =====
import os
import mlflow
from mlflow import MlflowClient

# ===== 2. Connect to the same database as training/train_mlflow.py =====
# Run this script from the project root: python registry/register_model.py
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

# ===== 3. Find the best run (same logic as lire_runs.py) =====
runs = mlflow.search_runs(
    experiment_names=["diabetes-readmission"],
    order_by=["metrics.roc_auc DESC"])      # best roc_auc first
best = runs.iloc[0]
run_id = best["run_id"]
print("Best run :", best["tags.mlflow.runName"], "| id :", run_id[:8], "...")

# ===== 4. Register the model of this run in the Registry =====
# The name is created if it does not exist. Each call creates a NEW version.
result = mlflow.register_model(f"runs:/{run_id}/model", "diabetes-readmission-model")
print("Model registered : diabetes-readmission-model | version", result.version)

# ===== 5. Put the alias "champion" on this version =====
client = MlflowClient()
client.set_registered_model_alias("diabetes-readmission-model", "champion", result.version)
print("Alias 'champion' -> version", result.version)