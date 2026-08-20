from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

DATA_PATH = DATA_DIR / "south_german_credit.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
METRICS_PATH = REPORT_DIR / "metrics.json"
COMPARISON_PATH = REPORT_DIR / "model_comparison.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "credit_risk_bad"

FEATURE_NAMES = [
    "status",
    "duration",
    "credit_history",
    "purpose",
    "amount",
    "savings",
    "employment_duration",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "present_residence",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "number_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
]

# These variables are kept in the downloaded dataset for transparency,
# but are not used by the default model because they can act as sensitive
# or demographic attributes in lending decisions.
SENSITIVE_FEATURES = ["personal_status_sex", "foreign_worker"]

NUMERIC_FEATURES = ["duration", "amount", "age"]
ENGINEERED_NUMERIC_FEATURES = ["amount_per_month", "duration_years", "age_at_loan_end", "credit_load_proxy"]

MODEL_FEATURES = [c for c in FEATURE_NAMES if c not in SENSITIVE_FEATURES]
CATEGORICAL_FEATURES = [c for c in MODEL_FEATURES if c not in NUMERIC_FEATURES]
