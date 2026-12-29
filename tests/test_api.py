from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)
PATIENT = {
    "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70, "SkinThickness": 20,
    "Insulin": 80, "BMI": 28.5, "DiabetesPedigreeFunction": 0.4, "Age": 35,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict():
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    assert r.json()["diabetic"] in (0, 1)
    assert 0 <= r.json()["probability"] <= 1
