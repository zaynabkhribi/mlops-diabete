"""Entraînement suivi par MLflow. Modèles comparés sur le F2 en validation croisée.

Le F2 donne plus de poids au rappel qu'à la précision (dépistage).
"""
import os

import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV

from training.pipeline import build_pipeline, evaluate, get_data

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("diabetes")

MODELS = {
    "logistic_regression": (
        LogisticRegression(class_weight="balanced", max_iter=1000),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
}


def main():
    X_train, X_test, y_train, y_test = get_data()
    f2 = make_scorer(fbeta_score, beta=2)
    for name, (model, grid) in MODELS.items():
        with mlflow.start_run(run_name=name):
            search = GridSearchCV(build_pipeline(model), grid, scoring=f2, cv=5)
            search.fit(X_train, y_train)
            metrics = evaluate(search.best_estimator_, X_test, y_test)
            metrics["cv_f2"] = search.best_score_
            mlflow.log_param("model_type", name)
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                search.best_estimator_, name="model",
                serialization_format="cloudpickle",
            )
            print(name, {k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
