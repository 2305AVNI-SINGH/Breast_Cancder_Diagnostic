"""Data loading, cleaning and model-pipeline helpers for the Breast Cancer Diagnostic project.

Written for the Breast Cancer Wisconsin (Diagnostic) dataset: an ID column, a
diagnosis column (M = malignant, B = benign) and 30 measurements of cell nuclei
(10 features, each as a mean, a standard error "_se" and a worst value "_worst").
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "diagnosis"               # after clean(): "Malignant" or "Benign"
ID_CANDIDATES = ["id", "ID", "Id"]
GROUP_SUFFIXES = {"mean": "_mean", "se": "_se", "worst": "_worst"}


def load_data(path):
    """Read the Kaggle CSV file."""
    return pd.read_csv(path)


def clean(df):
    """Clean the raw data.

    - Strip spaces from column names.
    - Drop columns that are completely empty (the Kaggle file has a stray "Unnamed: 32").
    - Drop the ID column (it carries no information).
    - Turn the diagnosis (M / B) into "Malignant" / "Benign".
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.dropna(axis=1, how="all")
    df = df.drop(columns=[c for c in ID_CANDIDATES if c in df.columns])
    letter = df[TARGET].astype(str).str.strip().str.upper().str[0]
    df[TARGET] = np.where(letter == "M", "Malignant", "Benign")
    return df


def split_xy(df):
    """Return the features X and the target y (1 = malignant, 0 = benign)."""
    y = (df[TARGET] == "Malignant").astype(int)
    X = df.drop(columns=TARGET)
    return X, y


def group_columns(columns, group):
    """Columns of one measurement group: 'mean', 'se' or 'worst'."""
    suffix = GROUP_SUFFIXES[group]
    return [c for c in columns if c.endswith(suffix)]


def make_pipeline(classifier):
    """Scaling + classifier as one object.

    All features are numeric and have very different ranges (area is in the hundreds,
    smoothness is below 1), so they are standardised. The scaler is fitted on training
    data only, which prevents data leakage.
    """
    return Pipeline([("scale", StandardScaler()), ("model", classifier)])


def feature_importance(pipeline, X, y, seed=42):
    """Importance of each feature, scaled to add up to 1.

    Uses the model's own importance when it has one (tree models: feature_importances_,
    Logistic Regression: |coefficients|). Models without one (SVM, KNN) use permutation
    importance: how much the score drops when a feature is shuffled.
    """
    model = pipeline.steps[-1][1]
    columns = list(pipeline.feature_names_in_)
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    else:
        values = permutation_importance(pipeline, X, y, n_repeats=10, random_state=seed,
                                        scoring="roc_auc").importances_mean
        values = np.clip(values, 0, None)
    series = pd.Series(values, index=columns)
    return (series / series.sum()).sort_values(ascending=False)
