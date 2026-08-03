"""
Shared helpers for GBM predict_single() and SHAP formatting.
Used by LightGBMFraudModel, XGBoostFraudModel, CatBoostFraudModel to avoid triplication.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


def predict_from_features(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    feature_names: list[str],
    features: dict[str, float],
) -> float:
    """Build single-row array from feature dict and run predict_fn."""
    X = np.array([[features.get(f, 0.0) for f in feature_names]])
    return float(predict_fn(X)[0])


def format_top_shap(
    feature_names: list[str],
    shap_values: np.ndarray,
    top_n: int,
) -> list[dict[str, Any]]:
    """Sort SHAP values by absolute magnitude, return top_n as dicts."""
    pairs = sorted(
        zip(feature_names, shap_values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:top_n]
    return [
        {
            "feature": name,
            "shap_value": float(val),
            "direction": "increases_risk" if val > 0 else "decreases_risk",
        }
        for name, val in pairs
    ]
