import shutil
import mlflow
import mlflow.sklearn

# Run from the project root: python registry/exporter_modele.py
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 1. Load the champion from the Registry
model = mlflow.sklearn.load_model("models:/diabetes-readmission-model@champion")

# 2. Delete the old export, if there is one
shutil.rmtree("api/model", ignore_errors=True)

# 3. Write the model into an ordinary folder, for the Docker image
mlflow.sklearn.save_model(model, "api/model", serialization_format="cloudpickle")
print("Champion exported to api/model")