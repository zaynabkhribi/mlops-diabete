"""Le même suivi avec mlflow.autolog()."""
import os

import mlflow
from sklearn.ensemble import RandomForestClassifier

from training.pipeline import build_pipeline, evaluate, get_data

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("diabetes-autolog")
mlflow.sklearn.autolog(serialization_format="cloudpickle")

X_train, X_test, y_train, y_test = get_data()
with mlflow.start_run(run_name="random_forest_autolog"):
    pipe = build_pipeline(RandomForestClassifier(max_depth=6, random_state=42))
    pipe.fit(X_train, y_train)
    print(evaluate(pipe, X_test, y_test))
