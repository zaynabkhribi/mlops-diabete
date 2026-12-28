"""Lit les runs et les classe par F2."""
import os

import mlflow

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
runs = mlflow.search_runs(experiment_names=["diabetes"],
                          order_by=["metrics.cv_f2 DESC"])
cols = ["tags.mlflow.runName", "metrics.cv_f2", "metrics.test_recall",
        "metrics.test_precision", "metrics.test_accuracy"]
print(runs[cols].to_string(index=False))
