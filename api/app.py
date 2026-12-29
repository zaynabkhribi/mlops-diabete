"""API de prédiction."""
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "model" / "model.joblib"))
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Dépistage du diabète")


@app.get("/health")
def health():
    return {"status": "ok"}


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Pregnancies: int = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=300)
    BloodPressure: float = Field(ge=0, le=200)
    SkinThickness: float = Field(ge=0, le=100)
    Insulin: float = Field(ge=0, le=900)
    BMI: float = Field(ge=0, le=80)
    DiabetesPedigreeFunction: float = Field(ge=0, le=3)
    Age: int = Field(ge=18, le=100)


ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@app.post("/predict")
def predict(patient: Patient):
    row = pd.DataFrame([patient.model_dump()]).astype(float)
    # même règle qu'à l'entraînement : 0 = valeur manquante
    row[ZERO_IS_MISSING] = row[ZERO_IS_MISSING].replace(0.0, float("nan"))
    proba = float(model.predict_proba(row)[0, 1])
    return {"diabetic": int(model.predict(row)[0]), "probability": round(proba, 4)}
