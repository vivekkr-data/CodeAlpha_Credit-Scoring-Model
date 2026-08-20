from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.config import METADATA_PATH, MODEL_PATH, MODEL_FEATURES

st.set_page_config(
    page_title="Credit Scoring Model",
    page_icon="💳",
    layout="wide",
)

OPTIONS = {
    "status": {
        1: "No checking account",
        2: "Checking balance < 0 DM",
        3: "Checking balance 0 to < 200 DM",
        4: "Checking balance >= 200 DM / salary >= 1 year",
    },
    "credit_history": {
        0: "Delay in paying off in the past",
        1: "Critical account / other credits elsewhere",
        2: "No credits taken / all paid back duly",
        3: "Existing credits paid back duly till now",
        4: "All credits at this bank paid back duly",
    },
    "purpose": {
        0: "Others", 1: "Car (new)", 2: "Car (used)",
        3: "Furniture / equipment", 4: "Radio / television",
        5: "Domestic appliances", 6: "Repairs", 7: "Education",
        8: "Vacation", 9: "Retraining", 10: "Business",
    },
    "savings": {
        1: "Unknown / no savings account", 2: "< 100 DM",
        3: "100 to < 500 DM", 4: "500 to < 1000 DM", 5: ">= 1000 DM",
    },
    "employment_duration": {
        1: "Unemployed", 2: "< 1 year", 3: "1 to < 4 years",
        4: "4 to < 7 years", 5: ">= 7 years",
    },
    "installment_rate": {
        1: ">= 35%", 2: "25% to < 35%", 3: "20% to < 25%", 4: "< 20%",
    },
    "other_debtors": {1: "None", 2: "Co-applicant", 3: "Guarantor"},
    "present_residence": {
        1: "< 1 year", 2: "1 to < 4 years", 3: "4 to < 7 years", 4: ">= 7 years",
    },
    "property": {
        1: "Unknown / no property", 2: "Car or other",
        3: "Savings agreement / life insurance", 4: "Real estate",
    },
    "other_installment_plans": {1: "Bank", 2: "Stores", 3: "None"},
    "housing": {1: "For free", 2: "Rent", 3: "Own"},
    "number_credits": {1: "1", 2: "2-3", 3: "4-5", 4: ">= 6"},
    "job": {
        1: "Unemployed / unskilled - non-resident",
        2: "Unskilled - resident",
        3: "Skilled employee / official",
        4: "Manager / self-employed / highly qualified",
    },
    "people_liable": {1: "3 or more", 2: "0 to 2"},
    "telephone": {1: "No", 2: "Yes"},
}

LABELS = {
    "status": "Checking account status",
    "credit_history": "Credit history",
    "purpose": "Loan purpose",
    "savings": "Savings",
    "employment_duration": "Employment duration",
    "installment_rate": "Installment rate (% of disposable income)",
    "other_debtors": "Other debtor / guarantor",
    "present_residence": "Present residence duration",
    "property": "Most valuable property",
    "other_installment_plans": "Other installment plans",
    "housing": "Housing",
    "number_credits": "Number of credits at this bank",
    "job": "Job category",
    "people_liable": "Financial dependents",
    "telephone": "Telephone registered",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def select_input(feature, default=None):
    mapping = OPTIONS[feature]
    keys = list(mapping.keys())
    index = keys.index(default) if default in keys else 0
    return st.selectbox(
        LABELS[feature],
        options=keys,
        index=index,
        format_func=lambda value: f"{value} - {mapping[value]}",
    )


st.title("💳 Credit Scoring Model")
st.caption("Machine learning classification of higher vs. lower credit risk")

with st.sidebar:
    st.header("Project")
    st.write("Models compared: Logistic Regression, Decision Tree, Random Forest")
    st.write("Evaluation: Precision, Recall, F1-score, ROC-AUC")
    st.write("Sensitive demographic fields are excluded from the default model.")

if not MODEL_PATH.exists():
    st.error("Trained model not found.")
    st.code("pip install -r requirements.txt\npython -m src.train\nstreamlit run app.py")
    st.stop()

model = load_model()

metadata = {}
if METADATA_PATH.exists():
    import json
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

if metadata:
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected model", metadata.get("best_model", "-"))
    test_metrics = metadata.get("test_metrics", {})
    c2.metric("ROC-AUC", f"{test_metrics.get('roc_auc', 0):.3f}")
    c3.metric("F1 (bad risk)", f"{test_metrics.get('f1_bad_risk', 0):.3f}")

st.subheader("Applicant and Credit Information")

with st.form("credit_form"):
    col1, col2 = st.columns(2)

    with col1:
        status = select_input("status", 1)
        duration = st.number_input("Credit duration (months)", min_value=1, max_value=120, value=18)
        credit_history = select_input("credit_history", 3)
        purpose = select_input("purpose", 3)
        amount = st.number_input("Credit amount (DM)", min_value=100, max_value=100000, value=3000, step=100)
        savings = select_input("savings", 2)
        employment_duration = select_input("employment_duration", 3)
        installment_rate = select_input("installment_rate", 4)
        other_debtors = select_input("other_debtors", 1)

    with col2:
        present_residence = select_input("present_residence", 3)
        property_value = select_input("property", 2)
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=35)
        other_installment_plans = select_input("other_installment_plans", 3)
        housing = select_input("housing", 3)
        number_credits = select_input("number_credits", 1)
        job = select_input("job", 3)
        people_liable = select_input("people_liable", 2)
        telephone = select_input("telephone", 2)

    submitted = st.form_submit_button("Predict Credit Risk", use_container_width=True)

if submitted:
    values = {
        "status": status,
        "duration": duration,
        "credit_history": credit_history,
        "purpose": purpose,
        "amount": amount,
        "savings": savings,
        "employment_duration": employment_duration,
        "installment_rate": installment_rate,
        "other_debtors": other_debtors,
        "present_residence": present_residence,
        "property": property_value,
        "age": age,
        "other_installment_plans": other_installment_plans,
        "housing": housing,
        "number_credits": number_credits,
        "job": job,
        "people_liable": people_liable,
        "telephone": telephone,
    }

    row = pd.DataFrame([{column: values[column] for column in MODEL_FEATURES}])
    probability_bad = float(model.predict_proba(row)[0, 1])

    st.subheader("Prediction")
    if probability_bad >= 0.5:
        st.warning("Higher predicted credit risk")
    else:
        st.success("Lower predicted credit risk")

    st.metric("Estimated probability of bad credit risk", f"{probability_bad:.1%}")
    st.progress(min(max(probability_bad, 0.0), 1.0))
    st.caption(
        "Educational demonstration only. This model must not be used as an automated lending or approval decision system."
    )
