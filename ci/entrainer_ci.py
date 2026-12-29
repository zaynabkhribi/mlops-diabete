"""Dans la CI : utilise le modèle exporté, ou en entraîne un s'il manque."""
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

from training.pipeline import build_pipeline, evaluate, get_data

path = Path("api/model/model.joblib")
X_train, X_test, y_train, y_test = get_data()
if path.exists():
    model = joblib.load(path)
    print("Modèle chargé")
else:
    model = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(X_train, y_train)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print("Modèle entraîné")
print(evaluate(model, X_test, y_test))
