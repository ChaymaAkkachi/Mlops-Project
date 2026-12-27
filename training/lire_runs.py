import mlflow

# Same database as train_mlflow.py (run from the project root)
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# search_runs returns all the runs as a table.
# order_by: roc_auc descending = the best run first
runs = mlflow.search_runs(
    experiment_names=["diabetes-readmission"],
    order_by=["metrics.roc_auc DESC"])

columns = ["tags.mlflow.runName", "metrics.roc_auc", "metrics.recall",
           "metrics.precision", "metrics.f1", "metrics.accuracy"]
print(runs[columns].round(3).to_string(index=False))

# The first row is the best run
best = runs.iloc[0]
print()
print("Best run :", best["tags.mlflow.runName"], "| id :", best["run_id"][:8], "...")