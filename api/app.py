"""API de prédiction."""
import os
from pathlib import Path

import joblib
from fastapi import FastAPI

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "model" / "model.joblib"))
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Dépistage du diabète")


@app.get("/health")
def health():
    return {"status": "ok"}
