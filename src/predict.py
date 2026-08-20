from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODEL_FEATURES, MODEL_PATH


def predict_from_dict(values: dict, model_path: Path = MODEL_PATH) -> dict:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run: python -m src.train"
        )

    missing = [col for col in MODEL_FEATURES if col not in values]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")

    model = joblib.load(model_path)
    row = pd.DataFrame([{col: values[col] for col in MODEL_FEATURES}])
    probability_bad = float(model.predict_proba(row)[0, 1])
    prediction = int(probability_bad >= 0.5)
    return {
        "prediction": prediction,
        "label": "Bad credit risk" if prediction else "Good credit risk",
        "probability_bad_risk": probability_bad,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict credit risk from a JSON file.")
    parser.add_argument("json_file", help="Path to a JSON file containing applicant features")
    args = parser.parse_args()

    values = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    result = predict_from_dict(values)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
