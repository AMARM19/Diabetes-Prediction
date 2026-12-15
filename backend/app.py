"""Flask REST API for diabetes risk prediction with XGBoost.

Endpoints
  GET  /health                liveness + model info
  GET  /api/v1/metadata       metrics, threshold, tuned parameters, model comparison
  GET  /api/v1/samples        real test-set patients to try
  POST /api/v1/predict        JSON: one patient {Pregnancies, Glucose, ..., Age}
                              or {"patients": [ ... ]} (up to MAX_ROWS)
  POST /api/v1/predict_csv    multipart field "file": CSV with those columns (Outcome column optional)
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

from diabetes.features import RAW_COLUMNS, build_features, check_ranges  # noqa: E402

MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
MAX_ROWS = int(os.getenv("MAX_ROWS", "5000"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("diabetes-api")


class DiabetesModel:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.meta = json.loads((model_dir / "model_metadata.json").read_text())
        self.threshold = float(os.getenv("DIABETES_THRESHOLD", self.meta["threshold"]))
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / "diabetes_xgb.json")
        self.booster.set_param({"nthread": 1})
        samples = model_dir / "sample_patients.json"
        self.samples = json.loads(samples.read_text()) if samples.exists() else []

    def score(self, rows) -> list[float]:
        X = build_features(rows)[self.meta["features"]]  # the model uses a subset of the engineered features
        return self.booster.predict(xgb.DMatrix(X)).tolist()

    def result(self, p: float) -> dict:
        risk = "high" if p >= 0.6 else "moderate" if p >= self.threshold else "low"
        return {"diabetes_probability": round(float(p), 4), "prediction": int(p >= self.threshold),
                "label": "Diabetic" if p >= self.threshold else "Not diabetic",
                "risk_level": risk, "threshold": self.threshold}


def create_app(model: DiabetesModel | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "5")) * 1024 * 1024
    app.model = model or DiabetesModel()
    log.info("Loaded %s, threshold %.3f", app.model.meta["model_name"], app.model.threshold)

    def error(msg, code=400):
        return jsonify({"error": msg}), code

    def run(rows):
        """Validate and score; returns (probabilities, None) or (None, error response)."""
        problems = check_ranges(rows)
        if problems:
            return None, error("Out-of-range values: " + "; ".join(problems[:10]), 422)
        try:
            return app.model.score(rows), None
        except KeyError as e:
            return None, error(str(e.args[0]), 422)
        except (TypeError, ValueError) as e:
            return None, error(f"Invalid value: {e}. All fields must be numbers.", 422)

    @app.get("/")
    def index():
        return jsonify({"service": "Diabetes Prediction API (XGBoost)",
                        "endpoints": ["/health", "/api/v1/metadata", "/api/v1/samples",
                                      "POST /api/v1/predict", "POST /api/v1/predict_csv"],
                        "fields": RAW_COLUMNS})

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": app.model.meta["model_name"],
                        "threshold": app.model.threshold, "xgboost": xgb.__version__})

    @app.get("/api/v1/metadata")
    def metadata():
        return jsonify({**app.model.meta, "threshold": app.model.threshold})

    @app.get("/api/v1/samples")
    def samples():
        return jsonify(app.model.samples)

    @app.post("/api/v1/predict")
    def predict():
        body = request.get_json(silent=True)
        if body is None:
            return error('Send a JSON body: one patient, or {"patients": [...]}.')
        single = isinstance(body, dict) and "patients" not in body
        rows = [body] if single else body.get("patients") if isinstance(body, dict) else body
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            return error("'patients' must be a non-empty list of objects.")
        if len(rows) > MAX_ROWS:
            return error(f"At most {MAX_ROWS} patients per request.")
        t0 = time.perf_counter()
        probs, err = run(rows)
        if err:
            return err
        out = [app.model.result(p) for p in probs]
        ms = round((time.perf_counter() - t0) * 1000, 2)
        log.info("predict %d rows, %d positive, %.1f ms", len(out), sum(o["prediction"] for o in out), ms)
        if single:
            return jsonify({**out[0], "latency_ms": ms})
        return jsonify({"results": out, "n": len(out), "n_positive": sum(o["prediction"] for o in out),
                        "latency_ms": ms})

    @app.post("/api/v1/predict_csv")
    def predict_csv():
        f = request.files.get("file")
        if f is None:
            return error("Upload a CSV in multipart field 'file'.")
        try:
            df = pd.read_csv(io.BytesIO(f.read()))
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            return error(f"Could not read CSV: {e}", 422)
        if df.empty:
            return error("CSV has no data rows.", 422)
        missing = [c for c in RAW_COLUMNS if c not in df.columns]
        if missing:
            return error(f"CSV is missing columns: {missing}", 422)
        if len(df) > MAX_ROWS:
            return error(f"At most {MAX_ROWS} rows per file.", 413)
        rows = df[RAW_COLUMNS].to_dict(orient="records")
        probs, err = run(rows)
        if err:
            return err
        out = []
        for i, (r, p) in enumerate(zip(rows, probs)):
            item = {"row": i + 1, **r, **app.model.result(p)}
            if "Outcome" in df.columns and pd.notna(df["Outcome"].iloc[i]):
                item["actual"] = int(df["Outcome"].iloc[i])
            out.append(item)
        resp = {"results": out, "n": len(out), "n_positive": sum(o["prediction"] for o in out)}
        if all("actual" in o for o in out):
            tp = sum(o["prediction"] == 1 and o["actual"] == 1 for o in out)
            resp["evaluation"] = {
                "actual_diabetic": sum(o["actual"] for o in out), "caught": tp,
                "false_alarms": sum(o["prediction"] == 1 and o["actual"] == 0 for o in out),
                "accuracy": round(sum(o["prediction"] == o["actual"] for o in out) / len(out), 4)}
        return jsonify(resp)

    @app.errorhandler(413)
    def too_large(_):
        return error(f"Upload too large (limit {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB).", 413)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
