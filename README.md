# Diabetes Prediction with XGBoost

Predicts whether a patient has diabetes from 8 routine medical measurements, using a tuned **XGBoost** classifier.
Includes a full analysis notebook, a **Flask REST API**, a **Streamlit** web app, tests, and Docker / Render deployment.

**Live demo:** UI: https://diabetes-prediction-ui.onrender.com · API: https://diabetes-prediction-api-r9of.onrender.com (free tier: the first request can take about a minute while the service wakes up)

## Results (held-out test set, 154 patients)

| Metric | Value |
|---|---|
| ROC-AUC | **0.816** |
| Recall (diabetics caught) | **0.76** (41 of 54) |
| Precision | 0.58 |
| Accuracy | 0.72 |
| F1 | 0.66 |

The decision threshold (0.31) was chosen on out-of-fold training predictions to keep recall near 0.80. In screening, a missed
diabetic costs more than a false alarm, which only means one more blood test.

Cross-validated ROC-AUC (5-fold × 3 repeats, training set):

| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.841 |
| **XGBoost (tuned)** | **0.833** |
| Random Forest | 0.829 |
| XGBoost (default) | 0.773 |

Tuning (80-trial randomized search) lifted XGBoost from 0.77 to 0.83 by moving to shallow (depth 2), slow-learning, regularised trees.
On this small dataset it is level with logistic regression (the gap is within one standard deviation).
XGBoost is kept because it handles the missing values natively and captures interactions such as glucose × BMI.

## Approach

1. **Data:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), 768 women aged 21+, 35% diabetic.
2. **Missing values:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible values (not recorded).
   They are turned into NaN and XGBoost learns where missing values should go at each split, so nothing is imputed.
3. **Features:** the 8 measurements plus `Glucose_x_BMI` and `Insulin_per_Glucose`.
4. **Validation:** stratified 80/20 split; all tuning and threshold choices use cross-validation on the training set only.
5. **Explainability:** glucose (alone and as glucose × BMI) carries over 40% of the model's gain, then age and BMI.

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
