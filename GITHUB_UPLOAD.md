# GitHub Upload — Exact Steps

## 1. Create the repository

GitHub → New repository → name it:

```text
CodeAlpha_CreditScoringModel
```

Choose **Public**.

## 2. Open terminal inside the extracted project folder

```bash
git init
git add .
git commit -m "Complete CodeAlpha Task 1 - Credit Scoring Model"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel.git
git push -u origin main
```

## 3. Verify these files on GitHub

```text
README.md
CodeAlpha_Task1_Credit_Scoring_Model.ipynb
notebooks/CodeAlpha_Task1_Credit_Scoring_Model.ipynb
app.py
requirements.txt
src/
tests/
PROJECT_REPORT.md
COLAB_SUBMISSION_GUIDE.md
```

## 4. Colab link after upload

```text
https://colab.research.google.com/github/YOUR_USERNAME/CodeAlpha_CreditScoringModel/blob/main/notebooks/CodeAlpha_Task1_Credit_Scoring_Model.ipynb
```

## 5. If Git says remote already exists

```bash
git remote set-url origin https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel.git
git push -u origin main
```

## 6. If you ran the notebook in Colab

For a stronger submission, download the executed `.ipynb` from Colab and replace the notebook in the repository, then:

```bash
git add notebooks/CodeAlpha_Task1_Credit_Scoring_Model.ipynb
git commit -m "Add executed Colab results"
git push
```
