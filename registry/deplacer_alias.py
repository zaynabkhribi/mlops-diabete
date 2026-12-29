"""Usage : python -m registry.deplacer_alias 2"""
import os
import sys

import mlflow

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.MlflowClient().set_registered_model_alias("diabetes-model", "champion", sys.argv[1])
print("Alias champion -> version", sys.argv[1])
