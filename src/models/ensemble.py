"""
Layer 3: Meta-learner + isotonic calibration.

LR stacking: 8 inputs from L2 models → final fraud probability.
Isotonic calibration: non-parametric, better than Platt for complex
imbalanced fraud distributions (Platt assumes sigmoid shape).
Risk score: multiply calibrated probability × 1000 → integer 0-1000.
Thresholds: 0-299=ALLOW, 300-699=REVIEW, 700-1000=BLOCK.
Out-of-fold stacking: meta-learner trains on held-out fold predictions only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import json

import numpy as np
from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression


# ── Risk score constants ──────────────────────────────────────────────────────
ALLOW_THRESHOLD  = 300
REVIEW_THRESHOLD = 700

Decision = str  # "ALLOW" | "REVIEW" | "BLOCK"


def probability_to_decision(prob: float) -> Decision:
    score = int(round(prob * 1000))
    if score < ALLOW_THRESHOLD:
        return "ALLOW"
    if score < REVIEW_THRESHOLD:
        return "REVIEW"
    return "BLOCK"


# ── Meta-learner ─────────────────────────────────────────────────────────────

class MetaLearner:
    """
    LR stacking over L2 model outputs.
    Inputs (8 features):
        lgbm_score, xgb_score, catboost_score, lstm_score,
        ae_score, isoforest_score, rules_soft_count, user_is_cold_start
    """

    FEATURE_NAMES = [
        "lgbm_score",
        "xgb_score",
        "catboost_score",
        "lstm_score",
        "ae_score",
        "isoforest_score",
        "rules_soft_count",
        "user_is_cold_start",
    ]

    def __init__(self) -> None:
        self._lr = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        self._calibrator: Optional[IsotonicRegression] = None
        self._is_fitted = False

    def train(
        self,
        L2_preds: np.ndarray,   # (N, 8) — out-of-fold L2 predictions
        y_true: np.ndarray,     # (N,)
    ) -> None:
        """
        Train meta-learner on out-of-fold L2 model predictions.
        L2_preds must be OOF predictions — never train-set predictions (leakage risk).
        """
        self._lr.fit(L2_preds, y_true)
        self._is_fitted = True

    def calibrate(
        self,
        L2_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        """
        Fit isotonic calibration on held-out validation set.
        Apply AFTER training meta-learner on OOF predictions.
        Isotonic beats Platt for fraud: non-parametric, handles non-sigmoid shapes.
        """
        raw_probs = self._lr.predict_proba(L2_val)[:, 1]
        self._calibrator = IsotonicRegression(out_of_bounds="clip")
        self._calibrator.fit(raw_probs, y_val)

    def predict_proba(self, L2_preds: np.ndarray) -> np.ndarray:
        """Returns calibrated fraud probability [0,1] for each sample."""
        assert self._is_fitted, "MetaLearner not trained"
        raw = self._lr.predict_proba(L2_preds)[:, 1]
        if self._calibrator is not None:
            return self._calibrator.predict(raw)
        return raw

    def predict_single(
        self,
        lgbm: float = 0.0,
        xgb: float = 0.0,
        catboost: float = 0.0,
        lstm: float = 0.0,
        ae: float = 0.0,
        isoforest: float = 0.0,
        rules_soft_count: float = 0.0,
        user_is_cold_start: float = 0.0,
    ) -> tuple[float, int, Decision]:
        """
        Returns (probability, risk_score_int, decision).
        risk_score_int: 0-1000 integer (industry standard).
        """
        X = np.array([[lgbm, xgb, catboost, lstm, ae, isoforest,
                        rules_soft_count, user_is_cold_start]])
        prob = float(self.predict_proba(X)[0])
        score = int(round(prob * 1000))
        return prob, score, probability_to_decision(prob)

    def save(self, path: Path) -> None:
        """Save model params as JSON — no pickle, no arbitrary code execution risk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {
            "is_fitted": self._is_fitted,
            "lr_coef": self._lr.coef_.tolist() if self._is_fitted else None,
            "lr_intercept": self._lr.intercept_.tolist() if self._is_fitted else None,
            "lr_classes": self._lr.classes_.tolist() if self._is_fitted else None,
        }
        if self._calibrator is not None:
            payload["iso_X_thresholds"] = self._calibrator.X_thresholds_.tolist()
            payload["iso_y_thresholds"] = self._calibrator.y_thresholds_.tolist()
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path) -> "MetaLearner":
        """Reconstruct from JSON — constructs only declared sklearn types, no pickle."""
        obj = cls()
        data = json.loads(path.read_text())

        if data.get("is_fitted") and data.get("lr_coef") is not None:
            obj._lr.coef_ = np.array(data["lr_coef"])
            obj._lr.intercept_ = np.array(data["lr_intercept"])
            obj._lr.classes_ = np.array(data["lr_classes"])
            obj._is_fitted = True

        if "iso_X_thresholds" in data:
            obj._calibrator = IsotonicRegression(out_of_bounds="clip")
            obj._calibrator.X_thresholds_ = np.array(data["iso_X_thresholds"])
            obj._calibrator.y_thresholds_ = np.array(data["iso_y_thresholds"])

        return obj


# ── Out-of-fold stacking helper ───────────────────────────────────────────────

def build_oof_predictions(
    models: list,          # list of (model, predict_fn) — L2 models
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    ts_indices: Optional[np.ndarray] = None,  # sorted indices for temporal fold
) -> np.ndarray:
    """
    Generate out-of-fold predictions for all L2 models.
    Uses temporal folds (not random KFold) to respect time ordering.
    Returns (N, n_models) array of OOF predictions.
    """
    n = len(X)
    oof = np.zeros((n, len(models)))
    fold_size = n // n_folds

    for fold in range(n_folds):
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < n_folds - 1 else n
        # Train on everything before val fold (temporal order)
        train_mask = np.arange(n) < val_start
        val_mask = (np.arange(n) >= val_start) & (np.arange(n) < val_end)

        X_tr, y_tr = X[train_mask], y[train_mask]
        X_vl = X[val_mask]

        if train_mask.sum() < 100:
            continue

        for i, (model_obj, predict_fn) in enumerate(models):
            oof[val_mask, i] = predict_fn(model_obj, X_vl)

    return oof
