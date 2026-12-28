"""Pipeline commun, découpage train/test et métriques."""
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.prepare_data import load_clean


def get_data():
    X, y = load_clean()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred, zero_division=0),
        "test_recall": recall_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
    }


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000))
    pipe.fit(X_train, y_train)
    print(classification_report(y_test, pipe.predict(X_test)))
