"""Shared feature code for training (notebook) and serving (Flask API).

In the Pima data a 0 in Glucose, BloodPressure, SkinThickness, Insulin or BMI is not a real
measurement: it means the value was not recorded. We turn those zeros into NaN and let XGBoost
learn the best direction for missing values, instead of guessing an imputed number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLUMNS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
               "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURES = RAW_COLUMNS + ["Glucose_x_BMI", "Insulin_per_Glucose"]

# Plausible input ranges, used by the API to reject typos (e.g. BMI 300).
VALID_RANGES = {
    "Pregnancies": (0, 20), "Glucose": (0, 300), "BloodPressure": (0, 200),
    "SkinThickness": (0, 110), "Insulin": (0, 900), "BMI": (0, 80),
    "DiabetesPedigreeFunction": (0, 3), "Age": (18, 120),
}


def build_features(data) -> pd.DataFrame:
    """List of dicts or DataFrame with RAW_COLUMNS -> model matrix with FEATURES (NaN = missing)."""
    df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data.copy()
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing fields: {missing}")
    X = df[RAW_COLUMNS].apply(pd.to_numeric, errors="raise").astype(float)
    X[ZERO_MEANS_MISSING] = X[ZERO_MEANS_MISSING].replace(0, np.nan)
    X["Glucose_x_BMI"] = X["Glucose"] * X["BMI"]
    X["Insulin_per_Glucose"] = X["Insulin"] / X["Glucose"]
    return X[FEATURES]


def check_ranges(rows: list[dict]) -> list[str]:
    """Human-readable problems with out-of-range inputs (empty list = all fine)."""
    problems = []
    for i, r in enumerate(rows):
        for col, (lo, hi) in VALID_RANGES.items():
            try:
                v = float(r[col])
            except (KeyError, TypeError, ValueError):
                continue  # build_features reports these
            if not lo <= v <= hi:
                problems.append(f"row {i + 1}: {col}={v} outside {lo}-{hi}")
    return problems
