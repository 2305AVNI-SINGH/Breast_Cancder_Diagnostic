# Breast_Cancder_Diagnostic
Predicts whether a breast tumour is benign or malignant from 30 cell measurements, comparing six models and focusing on missed cancers, with a Streamlit dashboard.
# Breast Cancer Diagnostic

## Internship Details

- **Intern ID:** CIS69
- **Full Name:** Avni Singh
- **No. of Weeks:** 1 week
- **Project Name:** Breast Cancer Diagnostic
- **Project Scope:** Classify breast tumours as benign or malignant from 30 cell nucleus measurements, covering data cleaning, EDA and visualization, comparison of several models against a baseline, evaluation that focuses on missed cancers, a decision-threshold analysis, feature-group experiments, and an interactive prediction dashboard.

## Overview

A binary classification project on the Breast Cancer Wisconsin (Diagnostic) dataset. Each row describes a breast mass using measurements of its cell nuclei (radius, texture, area, concavity and more), taken from a digitized image of a fine needle aspirate. The model predicts whether the tumour is **benign** or **malignant**.

Six models are compared with cross-validation against an "always benign" baseline. The evaluation focuses on **recall for malignant tumours**, because a malignant tumour predicted as benign (a missed cancer) is the dangerous mistake. A threshold analysis shows how missed cancers can be traded against false alarms.

> **Disclaimer:** This is an educational project. It is not a medical device and must not be used for diagnosis. Only a doctor can diagnose cancer.

## Dataset

[Breast Cancer Wisconsin (Diagnostic) Data Set](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) (Kaggle, from the UCI Machine Learning Repository): 569 tumours, of which about 63% are benign (357) and 37% are malignant (212).

| Column | Description |
|---|---|
| `id` | Sample ID (dropped, no information) |
| `diagnosis` | Target: `M` = malignant, `B` = benign |
| 10 base measurements | radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension |
| `*_mean` | Mean of each measurement over the cells (10 features) |
| `*_se` | Standard error of each measurement (10 features) |
| `*_worst` | Worst (largest) value of each measurement (10 features) |

Download `data.csv` from the link above and put it in the `data/` folder. The file also contains an empty `Unnamed: 32` column, which is dropped during cleaning. There are no missing values in the real data.

## Approach

1. **Cleaning:** strip column names, drop the empty column and the ID, and convert the diagnosis to `Malignant` / `Benign`.
2. **Exploratory analysis:** class balance, measurements by diagnosis, correlation heatmap, correlation with the target, and a PCA plot to see how separable the classes are.
3. **Scaling:** the features have very different ranges (area is in the hundreds, smoothness is below 1), so they are standardised inside a scikit-learn pipeline, fitted on training data only.
4. **Split and validation:** stratified 80/20 train/test split, plus 5-fold cross-validation on the training set. The test set is small (114 tumours), so cross-validation scores are the steadier guide.
5. **Models:** a majority-class baseline, Logistic Regression, K-Nearest Neighbors, Decision Tree, SVM (RBF), Random Forest and Gradient Boosting.
6. **Model selection:** the best model finds the most malignant tumours in cross-validation (highest CV recall), then has the highest CV F1. Ties go to the simpler model.
7. **Threshold analysis:** how missed cancers and false alarms change when the probability threshold is lowered, measured with cross-validated predictions on the training set.
8. **Feature-group experiments:** Logistic Regression using only the mean values, only the standard errors, or only the worst values.

## Results

Test set: 20% of the data (114 tumours: 72 benign, 42 malignant). Positive class = malignant. The `CV` columns come from 5-fold cross-validation on the training set and are the steadier guide, because the test set is small. The best model (**Logistic Regression**) has the highest cross-validated recall for malignant tumours.

| Model | CV Accuracy | CV Recall | CV F1 | CV ROC AUC | Accuracy | Precision | Recall | F1 | ROC AUC | Missed Cancers | False Alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Majority class (always benign) | 0.6264 | 0.0000 | 0.0000 | 0.5000 | 0.6316 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 42 | 0 |
| **Logistic Regression** | 0.9736 | **0.9529** | 0.9640 | **0.9958** | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 | 3 | 1 |
| K-Nearest Neighbors | 0.9648 | 0.9176 | 0.9510 | 0.9871 | 0.9561 | 0.9744 | 0.9048 | 0.9383 | 0.9823 | 4 | 1 |
| Decision Tree | 0.9209 | 0.8647 | 0.8897 | 0.9023 | 0.9123 | 0.9444 | 0.8095 | 0.8718 | 0.8770 | 8 | 2 |
| SVM (RBF) | 0.9714 | 0.9471 | 0.9610 | 0.9949 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9947 | 3 | 0 |
| Random Forest | 0.9604 | 0.9353 | 0.9461 | 0.9880 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9944 | 3 | 0 |
| Gradient Boosting | 0.9670 | 0.9412 | 0.9551 | 0.9913 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9944 | 4 | 0 |

**Which group of measurements carries the signal?** (Logistic Regression, same split)

| Features used | CV Accuracy | CV Recall | CV ROC AUC | Test Accuracy | Missed Cancers | False Alarms |
|---|---|---|---|---|---|---|
| All 30 features | 0.9736 | 0.9529 | 0.9958 | 0.9649 | 3 | 1 |
| Mean values only (10) | 0.9407 | 0.8941 | 0.9852 | 0.9298 | 3 | 5 |
| Standard errors only (10) | 0.8637 | 0.7353 | 0.9356 | 0.8860 | 11 | 2 |
| Worst values only (10) | 0.9736 | 0.9588 | 0.9913 | 0.9912 | 1 | 0 |

**Decision threshold** (Logistic Regression, cross-validated on the 455 training tumours)

| Threshold | Recall | Precision | Missed Cancers | False Alarms |
|---|---|---|---|---|
| 0.5 | 0.9529 | 0.9759 | 8 | 4 |
| 0.4 | 0.9647 | 0.9647 | 6 | 6 |
| 0.3 | 0.9765 | 0.9540 | 4 | 8 |
| 0.2 | 0.9824 | 0.9227 | 3 | 14 |
| 0.1 | 0.9882 | 0.8615 | 2 | 27 |

## Key findings

- **Baseline:** always predicting "benign" gives 62.6% cross-validated accuracy (63.2% on the test set), so a model must beat this to be useful.
- **Best model:** Logistic Regression reached 97.4% cross-validated accuracy, 95.3% recall for malignant tumours and a ROC AUC of 0.996. On the test set it found 39 of the 42 malignant tumours (recall 92.9%) with 1 false alarm.
- **The top models are very close:** SVM, Random Forest, Gradient Boosting and K-Nearest Neighbors reached 96.0% to 97.1% CV accuracy. On the test set, SVM and Random Forest also missed 3 cancers but had no false alarms. These differences are 1 or 2 tumours, which is too small to name a clear winner. The Decision Tree was clearly the weakest (92.1% CV accuracy, 8 missed cancers on the test set).
- **A simple model is enough:** the best model is a linear one, so after scaling the two classes are close to linearly separable.
- **Threshold trade-off:** lowering the threshold from 0.5 to 0.3 halves the missed cancers on the training data (8 to 4) at the cost of 4 more false alarms (4 to 8). At 0.1 only 2 cancers are missed, but there are 27 false alarms. The right threshold depends on how costly an extra test is compared with a missed cancer.
- **Importance is spread across many features:** for Logistic Regression the largest shares are `texture_worst` (8.1%), `radius_se` (7.0%), `symmetry_worst` (6.0%), `concave points_mean` (5.4%) and `concavity_worst` (5.2%), so no single feature dominates. Radius, perimeter and area are strongly correlated, so a linear model shares their weight unevenly between them, and the ranking should not be read as exact.
- **The worst values carry almost all the information:** the 10 `_worst` features alone match the full 30-feature model, with the same 97.4% CV accuracy and slightly higher CV recall (95.9% vs 95.3%). On the test set they missed 1 cancer with no false alarms, against 3 missed and 1 false alarm for the full model. That difference is only 2 tumours, so the safe conclusion is that a simpler 10-feature model would work about as well. The mean values alone are weaker (94.1% CV accuracy, 89.4% recall), and the standard errors alone are the weakest (86.4% CV accuracy, 73.5% recall, 11 missed cancers on the test set).

## Limitations

- The dataset is small (569 tumours), so the test set has only 114 rows and its scores are noisy. A single missed tumour changes recall by about 2 percentage points.
- The measurements come from one clinical dataset. The model has not been tested on images, other hospitals or other populations, so the results may not carry over.
- The features are very strongly correlated, so feature importance values are shared between related features and should not be read as exact.
- Even a very small number of missed cancers would be unacceptable in real use. The model must never replace a doctor's diagnosis.

## How to run

```bash
pip install -r requirements.txt
python src/train.py --data_path data/data.csv
```

This trains the models, prints the results, and saves `outputs/results.csv`, `outputs/results_extra.csv`, `outputs/threshold_analysis.csv`, `outputs/results.md`, `outputs/model.pkl`, `outputs/confusion_matrix.png` and `outputs/feature_importance.png`.

## Dashboard

An interactive Streamlit app with three tabs: **Predict** (enter the 30 measurements, starting from typical benign or malignant values, and see the predicted class and probability), **Data insights** (class balance, feature distributions by diagnosis and correlations), and **Model results**.

```bash
streamlit run app.py
```

Run the training step first, because the dashboard loads the saved model from `outputs/`.

## Project structure

```
breast-cancer-diagnostic/
├── data/
│   └── data.csv
├── app.py                 (Streamlit dashboard)
├── notebooks/
│   └── breast_cancer_diagnostic.ipynb
├── src/
│   ├── preprocess.py      (cleaning, pipeline and importance helpers)
│   └── train.py           (training and evaluation)
├── requirements.txt
├── DOCUMENTATION.md
└── README.md
```

See [DOCUMENTATION.md](DOCUMENTATION.md) for the full documentation and source code.

## Tools

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Google Colab
