"""Train and evaluate the breast cancer diagnosis models.

Usage:
    python src/train.py --data_path data/data.csv
"""

import argparse
import os
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import (clean, feature_importance, group_columns, load_data, make_pipeline,
                        split_xy)

warnings.filterwarnings("ignore", category=FutureWarning)  # newer scikit-learn versions warn about SVC(probability=True)

BASELINE = "Majority class (always benign)"
THRESHOLDS = [0.5, 0.4, 0.3, 0.2, 0.1]


def get_models(seed):
    """Models ordered from simplest to most complex (ties are won by the simpler one)."""
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "SVM (RBF)": SVC(probability=True, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                        max_depth=2, random_state=seed),
    }


def fit_and_score(name, clf, X_train, X_test, y_train, y_test, cv):
    """Cross-validate on the training set, then fit and score on the test set.

    'Malignant' is the positive class.
    - Missed Cancers (false negative): a malignant tumour predicted as benign. The dangerous mistake.
    - False Alarms (false positive): a benign tumour predicted as malignant. Leads to extra tests.
    """
    pipe = make_pipeline(clf)
    cv_scores = cross_validate(pipe, X_train, y_train, cv=cv,
                               scoring=["accuracy", "recall", "f1", "roc_auc"])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    row = {
        "Model": name,
        "CV Accuracy": round(cv_scores["test_accuracy"].mean(), 4),
        "CV Recall": round(cv_scores["test_recall"].mean(), 4),
        "CV F1": round(cv_scores["test_f1"].mean(), 4),
        "CV ROC AUC": round(cv_scores["test_roc_auc"].mean(), 4),
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "ROC AUC": round(roc_auc_score(y_test, proba), 4),
        "Missed Cancers": int(fn),
        "False Alarms": int(fp),
    }
    print(row)
    return row, pipe, pred


def threshold_analysis(clf, X_train, y_train, cv):
    """Trade-off between missed cancers and false alarms at different decision thresholds.

    Uses cross-validated predictions on the TRAINING set, so the test set stays untouched.
    A lower threshold flags more tumours as malignant: fewer misses, more false alarms.
    """
    proba = cross_val_predict(make_pipeline(clf), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    rows = []
    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, pred, labels=[0, 1]).ravel()
        rows.append({"Threshold": t,
                     "Recall": round(recall_score(y_train, pred), 4),
                     "Precision": round(precision_score(y_train, pred, zero_division=0), 4),
                     "Missed Cancers": int(fn), "False Alarms": int(fp)})
    return pd.DataFrame(rows).set_index("Threshold")


def to_markdown(df, index_name="Model"):
    """Format a table as Markdown so it can be pasted into the README."""
    cols = [index_name] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, row in df.astype(object).iterrows():  # astype(object) keeps integers as integers
        lines.append("| " + " | ".join([str(name)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def main(data_path, out_dir, test_size, seed):
    df = clean(load_data(data_path))
    X, y = split_xy(df)
    print("Rows:", len(df), "| Features:", X.shape[1], "| Malignant share:", round(y.mean(), 3))
    print("Missing values:", int(X.isna().sum().sum()))

    # Stratified split keeps the malignant/benign ratio the same in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    rows, fitted, predictions = [], {}, {}
    for name, clf in get_models(seed).items():
        row, pipe, pred = fit_and_score(name, clf, X_train, X_test, y_train, y_test, cv)
        rows.append(row)
        fitted[name], predictions[name] = pipe, pred
    results = pd.DataFrame(rows).set_index("Model")

    # Best model: fewest missed cancers (highest CV recall), then CV F1. The baseline is not eligible.
    candidates = results.drop(index=BASELINE)
    best = candidates.sort_values(["CV Recall", "CV F1"], ascending=False).index[0]
    print("\nBest model:", best)

    # Which group of measurements carries the signal? (Logistic Regression on each group)
    extra = []
    for group, label in [("mean", "mean values"), ("se", "standard errors"), ("worst", "worst values")]:
        cols = group_columns(X.columns, group)
        row, _, _ = fit_and_score(f"Logistic Regression ({label} only, {len(cols)} features)",
                                  LogisticRegression(max_iter=5000),
                                  X_train[cols], X_test[cols], y_train, y_test, cv)
        extra.append(row)
    extra_results = pd.DataFrame(extra).set_index("Model")

    thresholds = threshold_analysis(get_models(seed)[best], X_train, y_train, cv)

    # Save results, model and plots
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(os.path.join(out_dir, "results.csv"))
    extra_results.to_csv(os.path.join(out_dir, "results_extra.csv"))
    thresholds.to_csv(os.path.join(out_dir, "threshold_analysis.csv"))
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write(to_markdown(results) + "\n\nFeature-group experiments:\n\n" + to_markdown(extra_results)
                + f"\n\nThreshold analysis ({best}, cross-validated on the training set):\n\n"
                + to_markdown(thresholds, "Threshold") + "\n")
    joblib.dump(fitted[best], os.path.join(out_dir, "model.pkl"))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions[best], labels=[0, 1], display_labels=["Benign", "Malignant"], cmap="Blues")
    plt.title(f"Confusion matrix: {best}")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    importance = feature_importance(fitted[best], X_test, y_test, seed).head(10)[::-1]
    importance.plot(kind="barh", figsize=(7, 5), title=f"Top 10 features: {best}")
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print("\n", results.T)
    print("\n", extra_results.T)
    print("\n", thresholds)
    print(f"\nSaved results, model and plots to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/data.csv")
    parser.add_argument("--out_dir", default="outputs")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data_path, args.out_dir, args.test_size, args.seed)
