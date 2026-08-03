"""
DMT mule account detector.

Two-stage detection:
  Stage 1: Rule heuristic (<1ms) — confirmed mule pattern from beneficiary.py
  Stage 2: LightGBM ML score — calibrated probability for meta-learner input

Feature names match the output dict from src/features/beneficiary.py exactly.
Trained on beneficiary-level aggregates, not per-transaction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from fraud_detection.src.models.lightgbm_model import LightGBMFraudModel

# Must match keys returned by features/beneficiary.py:extract_beneficiary_features()
MULE_FEATURES = [
    "beneficiary_account_age_days",
    "beneficiary_n_senders_24h",
    "beneficiary_n_senders_7d",
    "beneficiary_withdrawal_speed_mins",
    "beneficiary_total_inflow_24h_inr",
    "beneficiary_cascading_depth",
    "beneficiary_is_new_for_sender",
    "beneficiary_is_mule_pattern",
    "beneficiary_amount_is_round",
    "beneficiary_age_risk_tier",    # float ordinal: 0=new(<7d), 1=young(<30d), 2=mature(<90d), 3=established
]

# Hard thresholds that define the heuristic in beneficiary.py:is_mule_pattern
_MULE_N_SENDERS = 10
_MULE_WITHDRAWAL_SPEED_MINS = 20.0
_MULE_ACCOUNT_AGE_DAYS = 90.0


@dataclass
class MuleSignal:
    is_mule_rule: bool         # fast heuristic fired (many senders + quick withdrawal + new account)
    mule_probability: float    # ML calibrated score [0,1]
    cascading_depth: int       # layering depth: A→B→C = 3
    risk_tier: str             # "HIGH" | "MEDIUM" | "LOW"
    alert_reasons: list[str] = field(default_factory=list)


class MuleDetector:
    """
    Detects mule account patterns in DMT beneficiary features.
    Stage 1 provides an immediate signal; Stage 2 calibrated probability feeds
    the meta-learner ensemble.
    """

    def __init__(self, model: Optional[LightGBMFraudModel] = None) -> None:
        self._model = model or LightGBMFraudModel(rail="dmt_mule", params=_mule_params())
        self._model.feature_names = MULE_FEATURES

    def detect(self, beneficiary_features: dict[str, float]) -> MuleSignal:
        is_mule_rule = _heuristic(beneficiary_features)
        ml_prob = self._ml_score(beneficiary_features)
        depth = int(beneficiary_features.get("beneficiary_cascading_depth", 1))

        reasons = []
        if is_mule_rule:
            reasons.append("mule_composite_heuristic")
        if ml_prob >= 0.7:
            reasons.append("high_ml_mule_score")
        if depth >= 3:
            reasons.append("deep_layering")

        if ml_prob >= 0.7 or is_mule_rule:
            tier = "HIGH"
        elif ml_prob >= 0.4:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        return MuleSignal(
            is_mule_rule=is_mule_rule,
            mule_probability=ml_prob,
            cascading_depth=depth,
            risk_tier=tier,
            alert_reasons=reasons,
        )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        return self._model.train(X_train, y_train, X_val, y_val, MULE_FEATURES)

    def save(self, path: Path) -> None:
        self._model.save(path)

    @classmethod
    def load(cls, path: Path) -> "MuleDetector":
        model = LightGBMFraudModel.load(path, rail="dmt_mule")
        return cls(model=model)

    def _ml_score(self, features: dict[str, float]) -> float:
        if self._model.model is None:
            return 0.5
        try:
            return self._model.predict_single(features)
        except Exception:
            return 0.5


def _heuristic(features: dict[str, float]) -> bool:
    """
    Mirrors the is_mule_pattern logic in features/beneficiary.py.
    Many senders + fast withdrawal + new account = confirmed mule composite.
    """
    return (
        features.get("beneficiary_n_senders_24h", 0) > _MULE_N_SENDERS
        and features.get("beneficiary_withdrawal_speed_mins", 999) < _MULE_WITHDRAWAL_SPEED_MINS
        and features.get("beneficiary_account_age_days", 999) < _MULE_ACCOUNT_AGE_DAYS
    )


def _mule_params() -> dict:
    return {
        "objective": "binary",
        "metric": ["average_precision", "auc"],
        "verbosity": -1,
        "num_leaves": 31,           # low-dimensional feature set; small tree
        "learning_rate": 0.05,
        "min_child_samples": 10,
        "scale_pos_weight": 20,     # mule base rate ~5% of DMT beneficiaries
        "n_jobs": -1,
        "random_state": 42,
    }
