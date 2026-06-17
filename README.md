# Breast Cancer Classification — ML Project

A supervised learning project that classifies tumors as malignant or benign using the Wisconsin Diagnostic Breast Cancer dataset, comparing multiple algorithms and selecting a final model through hyperparameter tuning and an explicit, documented decision rule rather than just picking the highest accuracy.

## Dataset

The Wisconsin Diagnostic Breast Cancer dataset (built into scikit-learn). 569 samples, 30 numeric features derived from digitized images of fine needle aspirate biopsies (e.g. cell radius, texture, concavity). Target: malignant or benign.

## Approach

1. Exploratory data analysis — class balance, feature distributions, correlation between features.
2. Preprocessing — 80/20 stratified train/test split, StandardScaler fit on training data only (to avoid data leakage).
3. Trained four baseline models with default hyperparameters: Logistic Regression, Random Forest, SVM (RBF kernel), and K-Nearest Neighbors.
4. Tuned each model with `GridSearchCV` (5-fold cross-validation, optimizing for F1).
5. Selected a final model using a documented rule: prioritize recall on the malignant class (a missed cancer is far costlier than a false alarm), then break ties by F1 among recall-competitive candidates.
6. Evaluated the final model with a full classification report, confusion matrix, and ROC curve, and inspected feature importance for interpretability.

## Why recall over accuracy

In a screening context, a false negative (telling someone they're healthy when they have a malignant tumor) is a far more serious error than a false positive (flagging something benign for further review). Optimizing purely for accuracy can reward a model that quietly trades away recall, so this project explicitly optimizes for recall first, with F1 as a secondary check against overcorrecting.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (tuned) | 0.974 | 0.973 | 0.986 | 0.979 | 0.996 |
| Random Forest (tuned) | 0.956 | 0.959 | 0.972 | 0.966 | 0.993 |
| SVM, RBF kernel (tuned) | 0.982 | 0.986 | 0.986 | 0.986 | 0.998 |
| K-Nearest Neighbors (tuned) | 0.982 | 0.973 | **1.000** | **0.986** | 0.984 |

**Final model: K-Nearest Neighbors** (n_neighbors=3, weights=uniform), selected for achieving perfect recall on the test set while matching the best F1 score among recall-competitive candidates.

## Tech stack

Python, scikit-learn, pandas, matplotlib, seaborn, Jupyter/Google Colab

## How to run

Open `breast_cancer_classification.ipynb` in Google Colab or Jupyter and run all cells top to bottom. No external data download required — the dataset loads directly from scikit-learn.

## Next steps

- Feature selection using the top-ranked importance features
- PCA for 2D visualization of class separability
- Probability calibration check
- Wrap the final model in a small Streamlit app for interactive predictions

## Disclaimer

This is a learning/portfolio project using a public benchmark dataset, not a validated clinical tool.
