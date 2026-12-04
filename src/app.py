"""Streamlit dashboard for the Breast Cancer Diagnostic project.

Run `python src/train.py --data_path data/data.csv` first (creates outputs/model.pkl),
then start the dashboard with:
    streamlit run app.py
"""

import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from preprocess import TARGET, clean, group_columns, load_data, split_xy  # noqa: E402

DATA_PATH = "data/data.csv"
MODEL_PATH = "outputs/model.pkl"
RESULTS_PATH = "outputs/results.csv"
EXTRA_PATH = "outputs/results_extra.csv"
THRESHOLD_PATH = "outputs/threshold_analysis.csv"

st.set_page_config(page_title="Breast Cancer Diagnostic", layout="wide")
st.title("Breast Cancer Diagnostic Dashboard")
st.caption("Predict whether a breast tumour is benign or malignant from cell nucleus measurements.")
st.warning("Educational project only. This is not a medical device and must not be used for "
           "diagnosis. Only a doctor can diagnose cancer.")

try:
    raw = clean(load_data(DATA_PATH))
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error("Data or model not found. Run `python src/train.py --data_path data/data.csv` first.")
    st.stop()

X, y = split_xy(raw)
features = list(model.feature_names_in_)

tab_predict, tab_data, tab_results = st.tabs(["Predict", "Data insights", "Model results"])

# ---- Tab 1: prediction ----
with tab_predict:
    st.subheader("Enter the measurements")
    profile = st.radio("Start from the typical (median) values of:",
                       ["All tumours", "Benign tumours", "Malignant tumours"], horizontal=True)
    if profile == "Benign tumours":
        defaults = X[raw[TARGET] == "Benign"].median()
    elif profile == "Malignant tumours":
        defaults = X[raw[TARGET] == "Malignant"].median()
    else:
        defaults = X.median()

    chosen = {}
    for group, title in [("mean", "Mean values"), ("se", "Standard errors"), ("worst", "Worst (largest) values")]:
        with st.expander(title, expanded=(group == "mean")):
            cols = st.columns(3)
            for i, feature in enumerate(group_columns(features, group)):
                chosen[feature] = cols[i % 3].number_input(
                    feature, min_value=float(X[feature].min()), max_value=float(X[feature].max()),
                    value=float(defaults[feature]), format="%.4f", key=f"{profile}_{feature}")

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([chosen])[features]
        p_malignant = float(model.predict_proba(row)[0, 1])
        if p_malignant >= 0.5:
            st.error(f"Predicted: MALIGNANT (probability {p_malignant:.1%})")
        else:
            st.success(f"Predicted: benign (probability of malignant {p_malignant:.1%})")
        st.progress(p_malignant, text="Probability of malignant")

# ---- Tab 2: data insights ----
with tab_data:
    st.subheader("Class balance")
    st.bar_chart(raw[TARGET].value_counts())

    st.subheader("Feature distribution by diagnosis")
    feature = st.selectbox("Feature", features,
                           index=features.index("radius_mean") if "radius_mean" in features else 0,
                           key="insight_feature")
    bins = pd.cut(raw[feature], bins=20)
    table = pd.crosstab(bins, raw[TARGET])
    table.index = [f"{iv.mid:.3g}" for iv in table.index]
    st.bar_chart(table)
    st.caption("Number of tumours in each value range. Malignant and benign tumours overlap less "
               "for the more informative features.")

    st.subheader("Correlation of each feature with a malignant diagnosis")
    corr = X.corrwith(y).sort_values(ascending=False)
    st.bar_chart(corr)

# ---- Tab 3: model results ----
with tab_results:
    if os.path.exists(RESULTS_PATH):
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(RESULTS_PATH, index_col=0))
    if os.path.exists(EXTRA_PATH):
        st.subheader("Which group of measurements carries the signal?")
        st.dataframe(pd.read_csv(EXTRA_PATH, index_col=0))
    if os.path.exists(THRESHOLD_PATH):
        st.subheader("Decision threshold: missed cancers vs false alarms")
        st.dataframe(pd.read_csv(THRESHOLD_PATH, index_col=0))
    st.caption("Missed Cancers: malignant tumours predicted as benign (the dangerous mistake). "
               "False Alarms: benign tumours predicted as malignant.")
