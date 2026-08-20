# Project Report — Credit Scoring Model

## 1. Project Title

**Credit Scoring Model — CodeAlpha Machine Learning Task 1**

## 2. Objective

The objective of this project is to build a binary classification system that estimates whether an applicant is more likely to represent a bad credit risk based on historical credit information.

## 3. Dataset

The project uses the **South German Credit** dataset from the UCI Machine Learning Repository. It contains 1,000 observations, 20 predictor variables, 700 good-credit cases and 300 bad-credit cases.

Dataset ID: `522`  
DOI: `10.24432/C5X89F`

The target is normalized as:

- `0` = good credit risk
- `1` = bad credit risk

## 4. Data Preparation

The workflow checks dataset shape, missing values, duplicates and class distribution. Numerical variables are median-imputed and standardized. Categorical/ordinal-coded variables are imputed with the most frequent value and one-hot encoded.

To reduce leakage risk, preprocessing and feature engineering are placed inside scikit-learn pipelines.

## 5. Feature Engineering

The project creates four additional features:

1. `amount_per_month` — credit amount divided by loan duration.
2. `duration_years` — loan duration converted from months to years.
3. `age_at_loan_end` — approximate age when the loan term ends.
4. `credit_load_proxy` — a simple interaction between number of credits and installment-rate category.

The default model excludes `personal_status_sex` and `foreign_worker` because they are demographic/sensitive features in a lending context.

## 6. Models Used

Three classification algorithms are compared:

- Logistic Regression
- Decision Tree
- Random Forest

Class weighting is used where supported because the target is imbalanced.

## 7. Model Selection

The training portion is evaluated using stratified 5-fold cross-validation. Mean ROC-AUC is the primary model-selection metric. The best cross-validated model is then fitted and evaluated on a separate held-out test set.

## 8. Evaluation Metrics

The project reports:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Classification report
- Confusion matrix
- ROC curve

Permutation feature importance is also used to inspect which input variables contribute most to predictive performance.

## 9. Deliverables

The repository provides:

- Complete Google Colab notebook
- Modular Python source code
- Saved-model workflow
- Evaluation plots and reports
- Streamlit prediction app
- Command-line prediction example
- Automated tests
- GitHub Actions test workflow
- Documentation for running and submitting the project

## 10. Conclusion

The project demonstrates a complete supervised machine-learning workflow for credit-risk classification: dataset loading, exploratory analysis, leakage-safe preprocessing, feature engineering, model comparison, cross-validation, test evaluation, interpretation and deployment-style prediction.

Actual metric values are generated when the notebook or training script is run; no fabricated metrics are stored in the repository.

## 11. Responsible Use

Credit decisions are high-impact. This project is only an educational demonstration. A real production model would require current and representative data, fairness analysis, applicable legal and regulatory compliance, governance, independent validation, monitoring, security and human oversight.
