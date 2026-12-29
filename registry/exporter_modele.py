"""Exporte le champion vers api/model/model.joblib."""
from pathlib import Path

import joblib

from registry.load_champion import load_champion

out = Path("api/model/model.joblib")
out.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(load_champion(), out)
print("Modèle exporté :", out)
