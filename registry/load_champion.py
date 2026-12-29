"""Charge le modèle qui porte l'alias champion."""
import os

import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


def load_champion():
    return mlflow.sklearn.load_model("models:/diabetes-model@champion")


if __name__ == "__main__":
    print(load_champion())
