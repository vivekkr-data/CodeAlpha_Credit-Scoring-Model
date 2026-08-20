from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def calculate_metrics(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_bad_risk": float(precision_score(y_test, pred, zero_division=0)),
        "recall_bad_risk": float(recall_score(y_test, pred, zero_division=0)),
        "f1_bad_risk": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
    }


def save_evaluation_artifacts(model, X_test, y_test, report_dir: Path) -> dict:
    report_dir.mkdir(parents=True, exist_ok=True)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(model, X_test, y_test)
    (report_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (report_dir / "classification_report.txt").write_text(
        classification_report(
            y_test,
            pred,
            target_names=["Good credit", "Bad credit"],
            digits=4,
            zero_division=0,
        ),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        pred,
        display_labels=["Good", "Bad"],
        values_format="d",
        ax=ax,
    )
    ax.set_title("Confusion Matrix - Best Model")
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve - Bad Credit Risk")
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "roc_curve.png", dpi=160)
    plt.close(fig)

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=12,
        random_state=42,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance": importance.importances_mean,
        }
    ).sort_values("importance", ascending=False)
    imp_df.to_csv(report_dir / "permutation_importance.csv", index=False)

    top = imp_df.head(12).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"])
    ax.set_xlabel("Decrease in ROC-AUC after permutation")
    ax.set_title("Top Input Features - Permutation Importance")
    fig.tight_layout()
    fig.savefig(report_dir / "feature_importance.png", dpi=160)
    plt.close(fig)

    return metrics
