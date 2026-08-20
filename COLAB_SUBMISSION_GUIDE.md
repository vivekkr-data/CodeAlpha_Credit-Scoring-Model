# Google Colab + GitHub Submission Guide

Use this file when you are ready to submit **CodeAlpha Task 1 — Credit Scoring Model**.

## A. Run the complete project in Google Colab

1. Open Google Colab: `https://colab.research.google.com/`
2. Choose **File → Upload notebook**.
3. Upload:
   `CodeAlpha_Task1_Credit_Scoring_Model.ipynb`
4. Choose **Runtime → Run all**.
5. Wait until the final cells show:
   - model comparison table,
   - classification report,
   - confusion matrix,
   - ROC curve,
   - feature importance,
   - saved output files,
   - sample prediction.
6. Save the executed notebook using **File → Save a copy in Drive** if you want to retain cell outputs.
7. Optional: Download the executed notebook and replace the notebook in your GitHub repository so reviewers can see your actual outputs directly.

## B. What should be visible in the notebook

Your final executed notebook should clearly show:

- Dataset shape around 1000 rows
- Target distribution: 700 good / 300 bad
- Logistic Regression results
- Decision Tree results
- Random Forest results
- 5-fold CV ROC-AUC comparison
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion matrix
- ROC curve
- Feature importance
- Best selected model
- Sample prediction

## C. Upload the repository to GitHub

Create a new **public** repository named:

```text
CodeAlpha_CreditScoringModel
```

Do not initialize it with another README if you are uploading this existing project folder.

Open Terminal / Git Bash inside this project folder and run:

```bash
git init
git add .
git commit -m "Complete CodeAlpha Task 1 - Credit Scoring Model"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

## D. Open your notebook directly in Colab from GitHub

After push, the URL format is:

```text
https://colab.research.google.com/github/YOUR_USERNAME/CodeAlpha_CreditScoringModel/blob/main/notebooks/CodeAlpha_Task1_Credit_Scoring_Model.ipynb
```

## E. Final GitHub checklist

Before sending the repository link, verify:

- [ ] Repository is public
- [ ] README opens correctly
- [ ] Colab notebook is visible
- [ ] Notebook has all code cells
- [ ] Notebook runs without manual dataset upload
- [ ] `requirements.txt` exists
- [ ] `src/` folder exists
- [ ] `app.py` exists
- [ ] `PROJECT_REPORT.md` exists
- [ ] No `venv/` folder was uploaded
- [ ] No secret/API key/password was uploaded
- [ ] Author section in README was updated
- [ ] GitHub repository URL opens in an incognito/private browser window

## F. Suggested repository description

```text
CodeAlpha ML Task 1: End-to-end credit scoring model using UCI South German Credit data, model comparison, ROC-AUC evaluation, feature engineering and Streamlit.
```

## G. Suggested GitHub topics

```text
machine-learning
credit-scoring
credit-risk
classification
scikit-learn
random-forest
logistic-regression
decision-tree
streamlit
google-colab
codealpha
```
