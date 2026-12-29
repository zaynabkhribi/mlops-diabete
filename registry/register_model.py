"""Enregistre le meilleur run (F2 le plus haut) dans le registry."""
import os

import mlflow

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
best = mlflow.search_runs(experiment_names=["diabetes"],
                          order_by=["metrics.cv_f2 DESC"], max_results=1).iloc[0]
version = mlflow.register_model(f"runs:/{best.run_id}/model", "diabetes-model")
mlflow.MlflowClient().set_registered_model_alias("diabetes-model", "champion", version.version)
print("Version", version.version, "enregistrée :", best["tags.mlflow.runName"])
