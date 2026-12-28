"""Chargement et nettoyage du jeu de données."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent / "diabetes.csv"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET = "Diabetic"
# un zéro est impossible dans ces colonnes : c'est une valeur manquante
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_clean(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    df = df[~(df["Age"] > 100)].copy()
    df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)
    return df[FEATURES].astype(float), df[TARGET].astype(int)


if __name__ == "__main__":
    X, y = load_clean()
    print("Lignes, colonnes :", X.shape)
    print("Valeurs manquantes :", X.isna().sum(), sep="\n")
    print("Classes :", y.value_counts(), sep="\n")
