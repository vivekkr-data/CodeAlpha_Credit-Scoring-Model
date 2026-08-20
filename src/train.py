from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.config import (
    COMPARISON_PATH,
    METADATA_PATH,
    MODEL_DIR,
    MODEL_FEATURES,
    MODEL_PATH,
    RANDOM_STATE,
    REPORT_DIR,
    SENSITIVE_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_dataset
from src.evaluate import save_evaluation_artifacts
from src.modeling import build_pipeline, candidate_models


def train_credit_models(force_download: bool = False):
    data = load_dataset(force_download=force_download)

    X = data[MODEL_FEATURES].copy()
    y = data[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    pipelines = {}

    print("Comparing models with 5-fold cross-validation (ROC-AUC)...")
    for name, estimator in candidate_models().items():
        pipeline = build_pipeline(estimator)
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": scores.mean(),
                "cv_roc_auc_std": scores.std(),
            }
        )
        pipelines[name] = pipeline
        print(f"{name:20s} ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    comparison = pd.DataFrame(rows).sort_values(
        "cv_roc_auc_mean", ascending=False
    ).reset_index(drop=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)

    best_name = comparison.loc[0, "model"]
    best_model = pipelines[best_name]
    best_model.fit(X_train, y_train)

    metrics = save_evaluation_artifacts(best_model, X_test, y_test, REPORT_DIR)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "best_model": best_name,
        "target_definition": "1 = bad credit risk, 0 = good credit risk",
        "model_features": MODEL_FEATURES,
        "excluded_sensitive_features": SENSITIVE_FEATURES,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "test_metrics": metrics,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nBest model:", best_name)
    print("Test metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved reports: {REPORT_DIR}")

    return best_model, comparison, metrics


if __name__ == "__main__":
    train_credit_models()
