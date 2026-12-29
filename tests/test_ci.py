import joblib

from data.prepare_data import FEATURES, load_clean
from training.pipeline import evaluate, get_data


def test_donnees():
    X, y = load_clean()
    assert list(X.columns) == FEATURES
    assert set(y.unique()) == {0, 1}
    assert len(X) > 100


def test_rappel_minimum():
    _, X_test, _, y_test = get_data()
    model = joblib.load("api/model/model.joblib")
    assert evaluate(model, X_test, y_test)["test_recall"] >= 0.60
