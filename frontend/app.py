"""Streamlit UI for the diabetes prediction API."""
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("BACKEND_URL", "http://localhost:5000").rstrip("/")

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="wide")


@st.cache_data(ttl=600, show_spinner="Waking up the API (free tier can take up to a minute)...")
def get(path):
    r = requests.get(f"{API}{path}", timeout=90)
    r.raise_for_status()
    return r.json()


try:
    meta = get("/api/v1/metadata")
    samples = get("/api/v1/samples")
except requests.RequestException as e:
    st.error(f"Cannot reach the API at {API}: {e}")
    st.stop()

st.title("🩺 Diabetes Prediction")
st.caption(f"Model: **{meta['model_name']}** · screening threshold {meta['threshold']:.2f} · "
           "trained on the Pima Indians Diabetes dataset (768 patients). "
           "A learning project and screening aid, **not a medical diagnosis**.")

tab_one, tab_csv, tab_model = st.tabs(["Check a patient", "Check a CSV file", "Model performance"])

FIELDS = [  # column, label, min, max, step, help
    ("Pregnancies", "Pregnancies", 0, 20, 1, "Number of times pregnant"),
    ("Glucose", "Glucose (mg/dL)", 0, 300, 1, "Plasma glucose 2 hours into an oral glucose tolerance test. 0 = not measured"),
    ("BloodPressure", "Blood pressure (mm Hg)", 0, 200, 1, "Diastolic blood pressure. 0 = not measured"),
    ("SkinThickness", "Skin thickness (mm)", 0, 110, 1, "Triceps skin-fold thickness. 0 = not measured"),
    ("Insulin", "Insulin (μU/mL)", 0, 900, 1, "2-hour serum insulin. 0 = not measured"),
    ("BMI", "BMI (kg/m²)", 0.0, 80.0, 0.1, "Body mass index. 0 = not measured"),
    ("DiabetesPedigreeFunction", "Diabetes pedigree function", 0.0, 3.0, 0.01, "Family-history score"),
    ("Age", "Age (years)", 18, 120, 1, "Age in years"),
]


def show_result(res):
    p = res["diabetes_probability"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Diabetes probability", f"{p:.1%}")
    c2.metric("Risk level", res["risk_level"].upper())
    c3.metric("Prediction", "⚠️ Likely diabetic" if res["prediction"] else "✅ Not diabetic")
    st.progress(min(p, 1.0))
    if res["prediction"]:
        st.warning("The model flags this profile for follow-up. Only a doctor and lab tests (HbA1c, fasting glucose) can confirm diabetes.")


with tab_one:
    st.write("Pick a real patient from the held-out test set, or type your own values. Enter 0 where a value was not measured.")
    choice = st.selectbox("Start from", ["Custom values"] + [s["label"] for s in samples])
    base = next((s for s in samples if s["label"] == choice), meta["healthy_medians"] | {"Pregnancies": 1, "Age": 30})
    if choice != "Custom values":
        st.caption(f"Actual outcome of this patient: **{'Diabetic' if base['actual'] else 'Not diabetic'}**")
    with st.form("patient"):
        cols = st.columns(4)
        values = {}
        for i, (col, label, lo, hi, step, hlp) in enumerate(FIELDS):
            v = base[col]
            values[col] = cols[i % 4].number_input(label, min_value=lo, max_value=hi, step=step, help=hlp,
                                                   value=type(lo)(v), key=f"{choice}-{col}")
        submitted = st.form_submit_button("Predict", type="primary")
    if submitted:
        r = requests.post(f"{API}/api/v1/predict", json=values, timeout=60)
        if r.ok:
            show_result(r.json())
        else:
            st.error(r.json().get("error", r.text))

with tab_csv:
    st.write("Upload a CSV with columns `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, "
             "DiabetesPedigreeFunction, Age` (the Kaggle format). If it has an `Outcome` column, the app also scores the model.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None and st.button("Predict file", type="primary"):
        r = requests.post(f"{API}/api/v1/predict_csv", files={"file": (up.name, up.getvalue(), "text/csv")}, timeout=120)
        if not r.ok:
            st.error(r.json().get("error", r.text))
        else:
            data = r.json()
            c1, c2 = st.columns(2)
            c1.metric("Patients", f"{data['n']:,}")
            c2.metric("Predicted diabetic", f"{data['n_positive']:,}")
            if "evaluation" in data:
                ev = data["evaluation"]
                st.info(f"Caught **{ev['caught']} of {ev['actual_diabetic']}** diabetic patients, "
                        f"**{ev['false_alarms']}** false alarms, accuracy **{ev['accuracy']:.1%}**.")
            df = pd.DataFrame(data["results"]).sort_values("diabetes_probability", ascending=False)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download results", df.to_csv(index=False), "diabetes_predictions.csv", "text/csv")

with tab_model:
    m = meta["test_metrics"]
    st.subheader(f"Held-out test set ({meta['n_test']} patients)")
    cols = st.columns(5)
    for col, (k, lab) in zip(cols, [("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy"), ("precision", "Precision"),
                                     ("recall", "Recall"), ("f1", "F1")]):
        col.metric(lab, f"{m[k]:.3f}")
    (tn, fp), (fn, tp) = meta["confusion_matrix"]
    st.write(f"Caught **{tp} of {tp + fn}** diabetic patients; **{fp}** false alarms among **{tn + fp}** non-diabetic patients. "
             f"The threshold ({meta['threshold']:.2f}) maximises F1 on out-of-fold training predictions.")
    if "cv_all_data" in meta:
        st.subheader("Stability check: 10 × 5-fold cross-validation on all 768 patients")
        cols = st.columns(5)
        for col, (k, lab) in zip(cols, [("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy"), ("precision", "Precision"),
                                         ("recall", "Recall"), ("f1", "F1")]):
            v = meta["cv_all_data"][k]
            col.metric(lab, f"{v['mean']:.2f} ± {v['std']:.2f}")
        st.caption("154 test patients is a small sample, so these averages over 50 different splits are the steadier estimate.")
    st.write(f"The model uses the 5 strongest measurements ({', '.join(meta['features'])}) with monotone constraints: "
             "predicted risk can only go up when any of them goes up. The other inputs are accepted but not used.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model comparison (5-fold CV × 3)")
        comp = pd.DataFrame(meta["comparison"])[["model", "roc_auc", "roc_auc_std", "accuracy", "recall", "f1"]]
        st.dataframe(comp, use_container_width=True, hide_index=True)
        st.caption("Accuracy, recall and F1 here use the default 0.5 threshold.")
    with c2:
        st.subheader("Feature importance (gain)")
        imp = pd.DataFrame({"feature": list(meta["feature_importance"]), "share": list(meta["feature_importance"].values())}
                           ).sort_values("share", ascending=False)
        st.dataframe(imp, use_container_width=True, hide_index=True, column_config={
            "share": st.column_config.ProgressColumn("share of gain", format="%.3f", min_value=0,
                                                     max_value=float(imp.share.max()))})
    st.subheader("Tuned XGBoost parameters")
    st.json(meta["best_params"])
