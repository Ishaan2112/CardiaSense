from fastapi.testclient import TestClient
from app.main import app
from cardiasense.data import load

LOW = dict(age=40, sex=0, cp=3, trestbps=120, chol=200, fbs=0, restecg=1, thalach=175,
           exang=0, oldpeak=0, slope=2, ca=0, thal=2)
HIGH = dict(age=64, sex=1, cp=0, trestbps=160, chol=300, fbs=0, restecg=0, thalach=110,
            exang=1, oldpeak=3.0, slope=1, ca=3, thal=3)

def test_labels_are_repaired():
    df = load()
    assert len(df) == 302
    assert df.target.sum() == 138                              # patients WITH disease
    assert df[df.exang == 1].target.mean() > df[df.exang == 0].target.mean()

def test_placeholders_are_missing_values():
    df = load()
    assert df.ca.max() == 3 and df.thal.min() == 1 and df.ca.isna().sum() == 4

def test_estimates_point_the_right_way():
    with TestClient(app) as client:
        low = client.post("/api/predict", json=LOW).json()
        high = client.post("/api/predict", json=HIGH).json()
    assert low["probability"] < 0.3 < 0.7 < high["probability"]
    assert len(high["reasons"]) == 5

def test_unknown_values_are_allowed_but_impossible_ones_are_not():
    with TestClient(app) as client:
        assert client.post("/api/predict", json={**LOW, "ca": None, "thal": None}).status_code == 200
        assert client.post("/api/predict", json={**LOW, "age": 5}).status_code == 422
        assert client.get("/").status_code == 200
