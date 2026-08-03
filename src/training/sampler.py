"""
Class imbalance strategy.

Primary: scale_pos_weight tuned by Optuna (NOT fixed to imbalance ratio).
SMOTE: only for datasets < 100K training samples with continuous features.
Never random resampling — use class weights instead.
"""
from __future__ import annotations

import numpy as np
import structlog

log = structlog.get_logger(__name__)


def compute_scale_pos_weight(y: np.ndarray) -> float:
    """
    Baseline scale_pos_weight = negatives / positives.
    Optuna will search around this as a starting point.
    Do NOT use this value directly in production — let HPO tune it.
    """
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        raise ValueError("No positive (fraud) samples in training set")
    ratio = n_neg / n_pos
    log.info("class_imbalance", n_neg=n_neg, n_pos=n_pos, ratio=round(ratio, 2))
    return ratio


def get_sample_weights(y: np.ndarray, pos_weight: float) -> np.ndarray:
    """
    Per-sample weight array for sklearn estimators.
    Equivalent to scale_pos_weight for LightGBM/XGBoost sample_weight param.
    """
    weights = np.where(y == 1, pos_weight, 1.0).astype(np.float32)
    return weights


def should_apply_smote(n_train: int) -> bool:
    """
    SMOTE only for small datasets (< 100K) with continuous features.
    At 100K+, class weights are faster and equally effective.
    """
    return n_train < 100_000


def apply_smote_if_needed(
    X: np.ndarray,
    y: np.ndarray,
    sampling_strategy: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE only when dataset is small. Returns X, y unchanged otherwise.
    sampling_strategy: target minority/majority ratio after resampling.
    """
    if not should_apply_smote(len(y)):
        log.info("smote_skipped", n_train=len(y), reason="large_dataset_use_class_weights")
        return X, y

    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(sampling_strategy=sampling_strategy, random_state=42, n_jobs=-1)
        X_res, y_res = sm.fit_resample(X, y)
        log.info("smote_applied", before=len(y), after=len(y_res))
        return X_res, y_res
    except ImportError:
        log.warning("smote_skipped", reason="imbalanced-learn not installed")
        return X, y
