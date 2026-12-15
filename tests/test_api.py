import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app import create_app  # noqa: E402

SAMPLES = json.loads((ROOT / "models" / "sample_patients.json").read_text())
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


def patient(s):
    return {c: s[c] for c in COLS}


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json["status"] == "ok"


def test_single_prediction(client):
    r = client.post("/api/v1/predict", json=patient(SAMPLES[0]))
    assert r.status_code == 200
    assert 0 <= r.json["diabetes_probability"] <= 1
    assert r.json["prediction"] in (0, 1)


def test_high_vs_low_risk(client):
    high = {"Pregnancies": 8, "Glucose": 190, "BloodPressure": 80, "SkinThickness": 35, "Insulin": 300,
            "BMI": 42, "DiabetesPedigreeFunction": 1.2, "Age": 55}
    low = {"Pregnancies": 0, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 20, "Insulin": 60,
           "BMI": 22, "DiabetesPedigreeFunction": 0.2, "Age": 22}
    r = client.post("/api/v1/predict", json={"patients": [high, low]})
    hi, lo = r.json["results"]
    assert hi["prediction"] == 1 and lo["prediction"] == 0


def test_zero_means_missing_is_accepted(client):
    s = patient(SAMPLES[0]) | {"Insulin": 0, "SkinThickness": 0}
    assert client.post("/api/v1/predict", json=s).status_code == 200


def test_missing_field(client):
    s = patient(SAMPLES[0]); s.pop("Glucose")
    r = client.post("/api/v1/predict", json=s)
    assert r.status_code == 422 and "Glucose" in r.json["error"]


def test_out_of_range(client):
    r = client.post("/api/v1/predict", json=patient(SAMPLES[0]) | {"BMI": 300})
    assert r.status_code == 422 and "BMI" in r.json["error"]


def test_bad_type(client):
    r = client.post("/api/v1/predict", json=patient(SAMPLES[0]) | {"Age": "old"})
    assert r.status_code == 422


def test_csv_matches_notebook_test_metrics(client):
    data = (ROOT / "models" / "test_set.csv").read_bytes()
    r = client.post("/api/v1/predict_csv", data={"file": (io.BytesIO(data), "test.csv")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    meta = client.get("/api/v1/metadata").json
    (tn, fp), (fn, tp) = meta["confusion_matrix"]
    ev = r.json["evaluation"]
    assert ev["caught"] == tp and ev["false_alarms"] == fp


def test_monotone_in_glucose(client):
    base = patient(SAMPLES[0])
    rows = [base | {"Glucose": g} for g in range(60, 200, 10)]
    probs = [r["diabetes_probability"] for r in client.post("/api/v1/predict", json={"patients": rows}).json["results"]]
    assert all(b >= a for a, b in zip(probs, probs[1:]))
