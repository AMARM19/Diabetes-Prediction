"""Builds notebooks/Diabetes_Prediction.ipynb from the cells below.

Run:  python notebooks/build_notebook.py
Then: jupyter nbconvert --to notebook --execute --inplace notebooks/Diabetes_Prediction.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Diabetes Prediction with XGBoost

**Dataset:** Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases, also on
[Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)). It has 768 women of Pima Indian heritage,
aged 21 or older. Each row holds 8 medical measurements and `Outcome` (1 = diabetes diagnosed within five years).

**Goal:** predict `Outcome` from the measurements, as a screening aid. In screening a missed diabetic costs more than a
false alarm (a false alarm only means one more blood test), so we choose the decision threshold to keep **recall ≥ 0.80**.
Models are ranked by **ROC-AUC**, which does not depend on the threshold.

**Plan:** 1. data check → 2. EDA → 3. missing values and features → 4. train/test split → 5. baseline models →
6. XGBoost tuning → 7. threshold choice → 8. test results → 9. feature importance → 10. export model
""")

code("""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     RandomizedSearchCV, cross_val_predict, cross_validate)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score, classification_report)
from scipy.stats import randint, uniform, loguniform
import xgboost as xgb

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from diabetes.features import build_features, FEATURES, RAW_COLUMNS, ZERO_MEANS_MISSING

FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")
print("xgboost", xgb.__version__)
""")

md("## 1. Data check")
code("""
df = pd.read_csv(ROOT / "data" / "diabetes.csv")
print(df.shape)
print("NaN values:", df.isna().sum().sum(), "| duplicate rows:", df.duplicated().sum())
print(f"diabetic: {df.Outcome.sum()} of {len(df)} ({df.Outcome.mean():.1%})")
df.describe().T.round(2)
""")
md("""
There are no NaN values, but the minimums show **0 for Glucose, BloodPressure, SkinThickness, Insulin and BMI**.
A living person cannot have glucose 0 or BMI 0, so these zeros are values that were never recorded.
""")
code("""
zeros = (df[ZERO_MEANS_MISSING] == 0).sum().sort_values(ascending=False)
pd.DataFrame({"zero_count": zeros, "zero_pct": (zeros / len(df) * 100).round(1)})
""")

md("## 2. Exploratory data analysis")
code("""
clean = df.copy(); clean[ZERO_MEANS_MISSING] = clean[ZERO_MEANS_MISSING].replace(0, np.nan)
fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
for ax, col in zip(axes.flat, RAW_COLUMNS):
    sns.histplot(data=clean, x=col, hue="Outcome", kde=True, ax=ax, palette={0: "#4C72B0", 1: "#C44E52"},
                 stat="density", common_norm=False, alpha=0.4)
    ax.set_title(col)
plt.suptitle("Feature distributions by outcome (0 = no diabetes, 1 = diabetes), zeros treated as missing", y=1.01)
plt.tight_layout(); plt.savefig(FIG / "distributions.png", dpi=110, bbox_inches="tight"); plt.show()
""")
code("""
clean.groupby("Outcome")[RAW_COLUMNS].median().T.rename(columns={0: "median_no_diabetes", 1: "median_diabetes"}).round(2)
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.3, 1]})
sns.heatmap(clean.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0], cbar=False)
axes[0].set_title("Correlation (zeros as missing)")
sns.scatterplot(data=clean, x="Glucose", y="BMI", hue="Outcome", palette={0: "#4C72B0", 1: "#C44E52"}, alpha=0.7, ax=axes[1])
axes[1].set_title("Glucose vs BMI")
plt.tight_layout(); plt.savefig(FIG / "correlation.png", dpi=110); plt.show()
""")
md("""
**What EDA shows**
- **Glucose** separates the classes best (correlation ≈ 0.49 with Outcome); diabetics have a median about 33 mg/dL higher.
- **BMI**, **Age** and **Pregnancies** come next. Age and Pregnancies are correlated with each other (≈ 0.54).
- **Insulin** is missing for almost half the patients (374 of 768), so its signal comes from fewer people.
- High glucose together with high BMI marks the highest-risk group, which is why we add a `Glucose × BMI` feature.
""")

md("## 3. Missing values and features")
md("""
`build_features` (in `src/diabetes/features.py`, shared with the API) turns the impossible zeros into NaN and adds two features:
`Glucose_x_BMI` and `Insulin_per_Glucose`. **XGBoost handles NaN natively**: at every split it learns which branch missing values
should take, so no imputed value is invented. The baseline models need numbers, so they use median imputation fitted inside
each CV fold.
""")
code("""
X = build_features(df); y = df.Outcome.values
print(X.shape); X.isna().sum()
""")

md("## 4. Train/test split")
code("""
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print("train", X_train.shape, f"diabetic {y_train.mean():.1%}")
print("test ", X_test.shape, f"diabetic {y_test.mean():.1%}")
""")
md("The test set (154 patients) is kept aside until the very end. All model choices use 5-fold stratified cross-validation on the 614 training patients, repeated 3 times because the data is small.")

md("## 5. Baseline models (cross-validated)")
code("""
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
spw = (y_train == 0).sum() / (y_train == 1).sum()
candidates = {
    "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": make_pipeline(SimpleImputer(strategy="median"),
                                   RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced",
                                                          random_state=SEED, n_jobs=-1)),
    "XGBoost (default)": xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
}
rows = []
for name, est in candidates.items():
    s = cross_validate(est, X_train, y_train, cv=cv, scoring=["roc_auc", "accuracy", "recall", "f1"])
    rows.append({"model": name, **{k: s[f"test_{k}"].mean() for k in ["roc_auc", "accuracy", "recall", "f1"]},
                 "roc_auc_std": s["test_roc_auc"].std()})
comparison = pd.DataFrame(rows).round(3)
comparison
""")
md("""
Default XGBoost overfits this small dataset (hundreds of deep trees on 614 rows) and scores below logistic regression.
The next step tunes it for **shallow trees, a low learning rate and strong regularisation**, the settings that suit small tabular data.
""")

md("## 6. XGBoost hyper-parameter tuning")
code("""
param_dist = {
    "n_estimators": randint(100, 600),
    "learning_rate": loguniform(0.01, 0.2),
    "max_depth": randint(2, 6),
    "min_child_weight": randint(1, 10),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.5, 0.5),
    "gamma": uniform(0, 3),
    "reg_lambda": loguniform(0.5, 20),
    "reg_alpha": loguniform(1e-3, 5),
    "scale_pos_weight": [1.0, spw],
}
search = RandomizedSearchCV(
    xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1),
    param_dist, n_iter=80, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=-1, refit=True)
search.fit(X_train, y_train)
best_params = {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else int(v)) for k, v in search.best_params_.items()}
print(f"best CV ROC-AUC: {search.best_score_:.4f}"); best_params
""")
code("""
tuned = xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1, **best_params)
s = cross_validate(tuned, X_train, y_train, cv=cv, scoring=["roc_auc", "accuracy", "recall", "f1"])
comparison = pd.concat([comparison, pd.DataFrame([{"model": "XGBoost (tuned)",
    **{k: s[f"test_{k}"].mean() for k in ["roc_auc", "accuracy", "recall", "f1"]},
    "roc_auc_std": s["test_roc_auc"].std()}]).round(3)], ignore_index=True)
comparison.sort_values("roc_auc", ascending=False)
""")
md("""
Tuning lifts XGBoost from 0.77 to about 0.83 ROC-AUC. Logistic regression is level with it: the gap is smaller than one standard
deviation across folds, so on 614 patients the two cannot be told apart. This is common on small, mostly linear tabular data.
We keep XGBoost because it handles the missing values natively (no imputation) and captures interactions such as glucose × BMI.
The accuracy, recall and F1 columns above use the default 0.5 threshold. The next section chooses a better one for screening.
""")

md("## 7. Decision threshold")
code("""
# Out-of-fold probabilities on the training set: every patient is scored by a model that never saw them.
oof = cross_val_predict(tuned, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
prec, rec, thr = precision_recall_curve(y_train, oof)
TARGET_RECALL = 0.80
ok = np.where(rec[:-1] >= TARGET_RECALL)[0]
threshold = float(thr[ok[-1]])  # highest threshold that still keeps recall >= 0.80
pred = oof >= threshold
print(f"threshold {threshold:.3f}: OOF recall {recall_score(y_train, pred):.3f}, precision {precision_score(y_train, pred):.3f}, "
      f"F1 {f1_score(y_train, pred):.3f}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(thr, prec[:-1], label="precision"); ax.plot(thr, rec[:-1], label="recall")
ax.axvline(threshold, color="k", ls="--", label=f"chosen threshold {threshold:.2f}")
ax.axhline(TARGET_RECALL, color="grey", ls=":", lw=1)
ax.set_xlabel("threshold"); ax.set_title("Precision and recall vs threshold (out-of-fold, training set)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "threshold.png", dpi=110); plt.show()
""")

md("## 8. Final model on the held-out test set")
code("""
model = xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1, **best_params).fit(X_train, y_train)
p_test = model.predict_proba(X_test)[:, 1]
y_hat = (p_test >= threshold).astype(int)
test_metrics = {
    "roc_auc": roc_auc_score(y_test, p_test), "accuracy": accuracy_score(y_test, y_hat),
    "precision": precision_score(y_test, y_hat), "recall": recall_score(y_test, y_hat), "f1": f1_score(y_test, y_hat),
    "accuracy_at_0.5": accuracy_score(y_test, p_test >= 0.5),
}
test_metrics = {k: round(float(v), 4) for k, v in test_metrics.items()}
cm = confusion_matrix(y_test, y_hat)
print(json.dumps(test_metrics, indent=1))
print(classification_report(y_test, y_hat, target_names=["No diabetes", "Diabetes"]))
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["No diabetes", "Diabetes"], yticklabels=["No diabetes", "Diabetes"])
axes[0].set_xlabel("predicted"); axes[0].set_ylabel("actual"); axes[0].set_title(f"Test confusion matrix (threshold {threshold:.2f})")
fpr, tpr, _ = roc_curve(y_test, p_test)
axes[1].plot(fpr, tpr, label=f"XGBoost tuned (AUC {test_metrics['roc_auc']:.3f})"); axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_xlabel("false positive rate"); axes[1].set_ylabel("true positive rate"); axes[1].set_title("ROC curve, test set"); axes[1].legend()
plt.tight_layout(); plt.savefig(FIG / "test_results.png", dpi=110); plt.show()
""")

md("## 9. Feature importance")
code("""
gain = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
gain = (gain / gain.sum()).sort_values()
ax = gain.plot.barh(figsize=(8, 5), color="#4C72B0"); ax.set_title("XGBoost feature importance (share of total gain)")
plt.tight_layout(); plt.savefig(FIG / "feature_importance.png", dpi=110); plt.show()
gain.sort_values(ascending=False).round(3)
""")

md("## 10. Export model for the API")
code("""
model.save_model(MODELS / "diabetes_xgb.json")
(tn, fp), (fn, tp) = cm.tolist()
meta = {
    "model_name": "XGBoost (tuned)", "xgboost_version": xgb.__version__, "features": FEATURES, "raw_columns": RAW_COLUMNS,
    "threshold": round(threshold, 4), "target_recall": TARGET_RECALL, "best_params": best_params,
    "cv_roc_auc": round(float(search.best_score_), 4), "test_metrics": test_metrics,
    "confusion_matrix": cm.tolist(), "n_train": int(len(y_train)), "n_test": int(len(y_test)),
    "comparison": comparison.sort_values("roc_auc", ascending=False).to_dict(orient="records"),
    "feature_importance": gain.sort_values(ascending=False).round(4).to_dict(),
    "healthy_medians": clean[clean.Outcome == 0][RAW_COLUMNS].median().round(2).to_dict(),
}
(MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2))

# Real test-set patients for the UI: 4 diabetic and 4 non-diabetic.
raw_test = df.loc[X_test.index]
picks = pd.concat([raw_test[raw_test.Outcome == 1].sample(4, random_state=SEED),
                   raw_test[raw_test.Outcome == 0].sample(4, random_state=SEED)])
samples = [{"label": f"Test patient #{i} ({'diabetic' if r.Outcome else 'not diabetic'})", "actual": int(r.Outcome),
            **{c: float(r[c]) for c in RAW_COLUMNS}} for i, r in picks.iterrows()]
(MODELS / "sample_patients.json").write_text(json.dumps(samples, indent=2))
raw_test.to_csv(MODELS / "test_set.csv", index=False)
print("saved:", sorted(p.name for p in MODELS.iterdir()))
""")
md("""
## Summary
- Zeros in five medical columns are missing values; XGBoost handles them natively instead of imputing.
- Tuning for shallow (depth 2), regularised trees lifts XGBoost from 0.77 to 0.83 cross-validated ROC-AUC, level with logistic regression (0.84) on this small dataset.
- On the held-out test set: ROC-AUC 0.816; at the screening threshold it catches 41 of 54 diabetics (recall 0.76, just under the 0.80 target set on training data) with 30 false alarms among 100 non-diabetics.
- The threshold is set from out-of-fold predictions to keep recall ≥ 0.80, because a missed diabetic costs more than an extra blood test.
- Glucose (alone and as glucose × BMI) carries over 40% of the model's gain, followed by Age and BMI, which matches medical knowledge.
- **Limits:** 768 patients from one population (Pima women, 21+), so results may not transfer to other groups. This is a screening aid, not a diagnosis.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("Diabetes_Prediction.ipynb")
nbf.write(nb, out)
print("wrote", out)
