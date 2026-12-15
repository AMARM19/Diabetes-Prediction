# Diabetes Prediction with XGBoost

Predicts whether a patient has diabetes from 8 routine medical measurements, using a tuned **XGBoost** classifier.
Includes a full analysis notebook, a **Flask REST API**, a **Streamlit** web app, tests, and Docker / Render deployment.

**Live demo:** UI: https://diabetes-prediction-ui.onrender.com · API: https://diabetes-prediction-api-r9of.onrender.com (free tier: the first request can take about a minute while the service wakes up)

## Results (held-out test set, 154 patients)

| Metric | v1 | **v2 (current)** |
|---|---|---|
| ROC-AUC | 0.816 | **0.826** |
| Accuracy | 0.721 | **0.734** |
| Precision | 0.578 | **0.597** |
| F1 | 0.656 | **0.661** |
| Recall (diabetics caught) | 0.759 (41 of 54) | 0.741 (40 of 54) |
| False alarms (of 100 non-diabetic) | 30 | **27** |

v2 keeps the 5 strongest measurements, adds **monotone constraints** (predicted risk can only rise when glucose, BMI, age,
family history or pregnancies rise) and sets the threshold (0.34) to maximise F1 on out-of-fold training predictions.
Every choice was made by cross-validation on the training set; the test set was scored once, at the end.

**Stability check**, 10 × 5-fold cross-validation over all 768 patients (threshold re-chosen inside each fold):
ROC-AUC **0.84 ± 0.03**, accuracy 0.75 ± 0.03, precision 0.61 ± 0.04, recall 0.79 ± 0.07, F1 0.69 ± 0.04.
That is about the ceiling of this dataset with honest validation. Much higher scores seen online usually come from leakage,
such as filling missing values with per-class medians (which uses the answer) or oversampling before the train/test split.

Cross-validated ROC-AUC (5-fold × 3 repeats, training set):

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.841 |
| **XGBoost (tuned, 5 features, monotone)** | **0.840** |
| Random Forest | 0.829 |
| XGBoost (default) | 0.773 |

Tuning lifted XGBoost from 0.77 to 0.84, level with logistic regression (the gap is far within one standard deviation).
XGBoost is kept because it handles missing values natively and the monotone constraints keep it medically sensible.

## Approach

1. **Data:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), 768 women aged 21+, 35% diabetic.
2. **Missing values:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible values (not recorded).
   They are turned into NaN and XGBoost learns where missing values should go at each split, so nothing is imputed.
3. **Feature selection:** all 10 features (8 measurements + `Glucose_x_BMI`, `Insulin_per_Glucose`), the 8 raw ones and the
   5 strongest scored within noise of each other in CV (0.833 / 0.836 / 0.840), so the simplest set was kept.
4. **Validation:** stratified 80/20 split; all tuning and threshold choices use cross-validation on the training set only.
5. **Explainability:** glucose carries 40% of the model's gain, then BMI (21%), age (18%), family history (12%) and pregnancies (10%).

![Test results](reports/figures/test_results.png)
![Feature importance](reports/figures/feature_importance.png)

## Project structure

```
data/diabetes.csv               dataset
notebooks/Diabetes_Prediction.ipynb   EDA, model comparison, tuning, threshold, evaluation
notebooks/build_notebook.py     source of the notebook
src/diabetes/features.py        feature code shared by notebook and API
models/                         trained model (XGBoost JSON) + metadata + sample patients
backend/app.py                  Flask REST API
frontend/app.py                 Streamlit UI
tests/test_api.py               API tests (pytest)
render.yaml                     Render Blueprint (two free Docker services)
```

## Run locally

```bash
pip install -r backend/requirements.txt -r frontend/requirements.txt
python backend/app.py                          # API on http://localhost:5000
streamlit run frontend/app.py                  # UI on http://localhost:8501
python -m pytest tests                         # tests
```

Or with Docker: `docker compose up --build`.

Retrain: `python notebooks/build_notebook.py` then
`jupyter nbconvert --to notebook --execute --inplace notebooks/Diabetes_Prediction.ipynb`.

## API

```bash
curl -X POST https://diabetes-prediction-api-r9of.onrender.com/api/v1/predict -H "Content-Type: application/json" -d '{
  "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
  "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50}'
```

Returns `diabetes_probability`, `prediction` (0/1), `label`, `risk_level` and the `threshold`.
Other endpoints: `GET /health`, `GET /api/v1/metadata`, `GET /api/v1/samples`, `POST /api/v1/predict_csv` (CSV upload, field `file`).
Use 0 for a value that was not measured.

## Limits

768 patients from one population (Pima women, 21+), so results may not carry over to other groups.
This is a learning project and a screening aid, not a medical diagnosis.
