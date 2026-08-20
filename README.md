# Credit Scoring Model — CodeAlpha Machine Learning Task 1

A complete end-to-end machine-learning project for predicting **bad credit risk** from historical credit information. This repository includes a **Google Colab notebook**, reusable Python training pipeline, model evaluation, feature engineering, Streamlit app, tests, and GitHub-ready documentation.

> **CodeAlpha Task:** Credit Scoring Model  
> **Recommended repository name:** `CodeAlpha_CreditScoringModel`

## Google Colab — Start Here

The easiest way to demonstrate the complete project is:

1. Open the root-level `CodeAlpha_Task1_Credit_Scoring_Model.ipynb` (a copy is also kept in `notebooks/`).
2. Click **Open in Colab** from GitHub, or upload the notebook directly to Google Colab.
3. Select **Runtime → Run all**.
4. The notebook downloads the official dataset automatically, trains all models, displays metrics/graphs, saves the best model, and creates result files.

After this repository is uploaded to GitHub, this Colab URL format can be used:

```text
https://colab.research.google.com/github/YOUR_GITHUB_USERNAME/CodeAlpha_CreditScoringModel/blob/main/notebooks/CodeAlpha_Task1_Credit_Scoring_Model.ipynb
```

## What the Project Covers

- Official **UCI South German Credit** dataset
- Data inspection and EDA
- Simple financial feature engineering
- Sensitive-feature exclusion from the default model
- Train/test split with stratification
- **Logistic Regression**
- **Decision Tree**
- **Random Forest**
- 5-fold stratified cross-validation
- Model selection using ROC-AUC
- **Accuracy, Precision, Recall, F1-Score, ROC-AUC**
- Classification report
- Confusion matrix
- ROC curve
- Permutation feature importance
- Saved best model and metadata
- Interactive Streamlit prediction app
- Command-line prediction example
- Automated tests
- GitHub Actions workflow

## Dataset

This project uses the **South German Credit** dataset from the UCI Machine Learning Repository.

- Instances: **1,000**
- Predictor variables: **20**
- Good-credit cases: **700**
- Bad-credit cases: **300**
- UCI Dataset ID: **522**
- DOI: **10.24432/C5X89F**
- License: **CC BY 4.0**

Dataset page:

```text
https://archive.ics.uci.edu/dataset/522/south+german+credit
```

The project converts the target to:

```text
0 = Good credit risk
1 = Bad credit risk
```

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── .github/
│   └── workflows/
│       └── python-tests.yml
├── CodeAlpha_Task1_Credit_Scoring_Model.ipynb      # Complete Colab notebook
├── notebooks/
│   ├── CodeAlpha_Task1_Credit_Scoring_Model.ipynb  # Notebook copy
│   └── credit_scoring_analysis.ipynb               # Same complete workflow
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   ├── evaluate.py
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_pipeline.py
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── app.py
├── sample_input.json
├── requirements.txt
├── HOW_TO_RUN.md
├── COLAB_SUBMISSION_GUIDE.md
├── GITHUB_UPLOAD.md
├── PROJECT_REPORT.md
├── LICENSE
└── README.md
```

## Methodology

### 1. Data preprocessing

Numerical features are median-imputed and standardized. Categorical/ordinal-coded variables are most-frequent-imputed and one-hot encoded. All preprocessing is included inside a scikit-learn `Pipeline`, preventing leakage between training and test data.

### 2. Feature engineering

Four explainable derived variables are added:

- `amount_per_month = amount / duration`
- `duration_years = duration / 12`
- `age_at_loan_end = age + duration_years`
- `credit_load_proxy = number_credits × installment_rate`

### 3. Sensitive fields

The original dataset is preserved, but `personal_status_sex` and `foreign_worker` are excluded from the default model because they are demographic/sensitive variables in a lending context.

### 4. Model comparison

The project compares:

| Model | Role |
|---|---|
| Logistic Regression | Interpretable linear baseline |
| Decision Tree | Explainable nonlinear baseline |
| Random Forest | Ensemble model for tabular data |

Models use class weighting where supported. The best model is selected using mean **5-fold cross-validated ROC-AUC** on the training portion.

### 5. Evaluation

The selected model is evaluated on a held-out test set using:

- Accuracy
- Precision for bad credit risk
- Recall for bad credit risk
- F1-Score for bad credit risk
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Permutation Feature Importance

No fake metric values are hard-coded. Running the notebook or training script produces the actual values.

## Run in Google Colab

Open:

```text
CodeAlpha_Task1_Credit_Scoring_Model.ipynb
```

Then use **Runtime → Run all**. No local setup is required.

## Run Locally

### 1. Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Train models

```bash
python -m src.train
```

Generated artifacts include:

```text
data/south_german_credit.csv
models/best_model.joblib
models/model_metadata.json
reports/model_comparison.csv
reports/metrics.json
reports/classification_report.txt
reports/confusion_matrix.png
reports/roc_curve.png
reports/permutation_importance.csv
reports/feature_importance.png
```

## Run the Streamlit App

Train the model first, then run:

```bash
streamlit run app.py
```

The app accepts applicant/credit information and shows the estimated probability of bad credit risk.

## Command-Line Prediction

After training:

```bash
python -m src.predict sample_input.json
```

## Run Tests

```bash
pytest -q
```

## GitHub Submission

Use the repository name:

```text
CodeAlpha_CreditScoringModel
```

Follow `GITHUB_UPLOAD.md` for exact commands and `COLAB_SUBMISSION_GUIDE.md` for the final submission workflow.

## Responsible Use

This is an **educational machine-learning project**, not a real lending system. Real credit decisions are high-impact and require representative current data, fairness and bias testing, applicable legal/regulatory compliance, validation, monitoring, governance, security and human oversight.

## Dataset Citation

South German Credit. UCI Machine Learning Repository. DOI: `10.24432/C5X89F`.

## Author

Replace this section before submission:

```text
Name:Vivek Kumar
GitHub: https://github.com/vivekkr-data
LinkedIn:https://www.linkedin.com/in/vivek-kumar-66041b410
