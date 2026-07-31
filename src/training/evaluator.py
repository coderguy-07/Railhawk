"""
Model evaluation metrics.

Primary: AUC-PR (not AUC-ROC — misleading at <1% fraud rate).
Secondary: catch rate @ 2% FPR, KS statistic, dollar-weighted fraud catch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


@dataclass
class EvaluationResult:
    auc_pr: float
    auc_roc: float
    catch_rate_at_2pct_fpr: float
    false_positive_rate: float
    ks_statistic: float
    dollar_fraud_catch_rate: float
    brier_score: float
    operating_threshold: float
    passes_staging_gates: bool
    gate_failures: list[str]


# ── Staging gates ─────────────────────────────────────────────────────────────
GATES = {
    "auc_pr":                    ("gt", 0.80),
    "catch_rate_at_2pct_fpr":    ("gt", 0.70),
    "false_positive_rate":       ("lt", 0.025),
    "ks_statistic":              ("gt", 0.45),
    "dollar_fraud_catch_rate":   ("gt", 0.74),
}


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts: Optional[np.ndarray] = None,
) -> EvaluationResult:
    """
    Evaluate model predictions against ground truth.

    y_true: binary labels (0=legit, 1=fraud)
    y_score: predicted fraud probability [0,1]
    amounts: transaction amounts (for dollar-weighted metric)
    """
    auc_pr = float(average_precision_score(y_true, y_score))
    auc_roc = float(roc_auc_score(y_true, y_score))

    # Catch rate at 2% FPR
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_score)
    idx_2pct = np.searchsorted(fpr, 0.02, side="right") - 1
    idx_2pct = max(0, min(idx_2pct, len(tpr) - 1))
    catch_rate_at_2pct_fpr = float(tpr[idx_2pct])
    operating_threshold = float(roc_thresholds[idx_2pct])

    # FPR at operating threshold
    y_pred = (y_score >= operating_threshold).astype(int)
    legit_mask = y_true == 0
    fpr_at_op = float(y_pred[legit_mask].sum() / legit_mask.sum()) if legit_mask.sum() > 0 else 0.0

    # KS statistic
    ks = float(np.max(np.abs(tpr - fpr)))

    # Dollar-weighted fraud catch rate
    if amounts is not None and len(amounts) > 0:
        fraud_mask = y_true == 1
        total_fraud_amount = float(amounts[fraud_mask].sum())
        caught_fraud_amount = float(amounts[fraud_mask & (y_pred == 1)].sum())
        dollar_catch = caught_fraud_amount / total_fraud_amount if total_fraud_amount > 0 else 0.0
    else:
        dollar_catch = catch_rate_at_2pct_fpr  # fallback

    # Brier score (calibration quality)
    brier = float(np.mean((y_score - y_true) ** 2))

    # Gate check
    gate_failures = []
    metrics_dict = {
        "auc_pr": auc_pr,
        "catch_rate_at_2pct_fpr": catch_rate_at_2pct_fpr,
        "false_positive_rate": fpr_at_op,
        "ks_statistic": ks,
        "dollar_fraud_catch_rate": dollar_catch,
    }
    for metric, (op, threshold) in GATES.items():
        value = metrics_dict.get(metric, 0.0)
        if op == "gt" and value <= threshold:
            gate_failures.append(f"{metric}={value:.4f} must be >{threshold}")
        elif op == "lt" and value >= threshold:
            gate_failures.append(f"{metric}={value:.4f} must be <{threshold}")

    return EvaluationResult(
        auc_pr=auc_pr,
        auc_roc=auc_roc,
        catch_rate_at_2pct_fpr=catch_rate_at_2pct_fpr,
        false_positive_rate=fpr_at_op,
        ks_statistic=ks,
        dollar_fraud_catch_rate=dollar_catch,
        brier_score=brier,
        operating_threshold=operating_threshold,
        passes_staging_gates=len(gate_failures) == 0,
        gate_failures=gate_failures,
    )


def log_to_mlflow(result: EvaluationResult, prefix: str = "val") -> None:
    import mlflow
    mlflow.log_metrics({
        f"{prefix}_auc_pr": result.auc_pr,
        f"{prefix}_auc_roc": result.auc_roc,
        f"{prefix}_catch_rate_at_2pct_fpr": result.catch_rate_at_2pct_fpr,
        f"{prefix}_fpr": result.false_positive_rate,
        f"{prefix}_ks": result.ks_statistic,
        f"{prefix}_dollar_catch": result.dollar_fraud_catch_rate,
        f"{prefix}_brier": result.brier_score,
        f"{prefix}_threshold": result.operating_threshold,
    })
