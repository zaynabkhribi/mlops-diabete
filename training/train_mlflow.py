"""Versions v1 à v4 suivies par MLflow. Chaque version change une chose à la fois."""
import os

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, fbeta_score, make_scorer, recall_score
from sklearn.model_selection import (GridSearchCV, TunedThresholdClassifierCV,
                                     cross_validate)
from xgboost import XGBClassifier

from training.pipeline import build_pipeline, evaluate, get_data

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("diabetes")

# remet les zéros d'origine, comme dans le premier notebook
KEEP_ZEROS = {"imputer__strategy": "constant", "imputer__fill_value": 0}

RF = RandomForestClassifier(random_state=42)
XGB = XGBClassifier(random_state=42, eval_metric="logloss")

VERSIONS = {
    "v1": (
        "regression logistique, imputation par la mediane",
        build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000)),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "v2": (
        "foret aleatoire, zeros conserves",
        build_pipeline(RF).set_params(**KEEP_ZEROS),
        {"model__n_estimators": [100, 300], "model__max_depth": [6, 8, None],
         "model__min_samples_leaf": [1, 5, 10]},
    ),
    "v3": (
        "XGBoost, zeros conserves",
        build_pipeline(XGB).set_params(**KEEP_ZEROS),
        {"model__n_estimators": [50, 100, 200], "model__max_depth": [2, 3, 5],
         "model__learning_rate": [0.03, 0.1], "model__scale_pos_weight": [1, 1.5]},
    ),
    "v4": (
        "vote foret + XGBoost, seuil de decision optimise",
        TunedThresholdClassifierCV(
            build_pipeline(VotingClassifier([
                ("rf", RandomForestClassifier(n_estimators=300, max_depth=8,
                                              min_samples_leaf=5, random_state=42)),
                ("xgb", XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                                      random_state=42, eval_metric="logloss")),
            ], voting="soft")).set_params(**KEEP_ZEROS),
            scoring="f1", cv=5,
        ),
        None,
    ),
}


def main():
    X_train, X_test, y_train, y_test = get_data()
    scoring = {
        "accuracy": make_scorer(accuracy_score),
        "recall": make_scorer(recall_score),
        "f2": make_scorer(fbeta_score, beta=2),
    }
    for version, (description, model, grid) in VERSIONS.items():
        with mlflow.start_run(run_name=version):
            if grid:
                search = GridSearchCV(model, grid, scoring="f1", cv=5)
                search.fit(X_train, y_train)
                model = search.best_estimator_
                mlflow.log_params(search.best_params_)

            cv = cross_validate(model, X_train, y_train, cv=5, scoring=scoring)
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)
            for name in scoring:
                metrics[f"cv_{name}"] = cv[f"test_{name}"].mean()

            mlflow.set_tag("description", description)
            mlflow.log_param("version", version)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model",
                                     serialization_format="cloudpickle")
            print(f"{version} ({description})")
            print(f"   CV   : accuracy {metrics['cv_accuracy']:.3f}  recall {metrics['cv_recall']:.3f}")
            print(f"   test : accuracy {metrics['test_accuracy']:.3f}  recall {metrics['test_recall']:.3f}")


if __name__ == "__main__":
    main()