"""
Isotonic calibration — extracted from MetaLearner for independent reuse.

Isotonic regression beats Platt scaling for fraud: non-parametric, handles
non-sigmoid score distributions common in heavily imbalanced datasets.
Serialised as JSON arrays (no pickle).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.calibration import IsotonicRegression


class IsotonicCalibrator:
    """
    Wraps sklearn IsotonicRegression with JSON serialization.
    Can calibrate any model's raw probability output independently.
    """

    def __init__(self) -> None:
        self._iso: Optional[IsotonicRegression] = None

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> None:
        """Fit on held-out validation predictions. Never on training data."""
        self._iso = IsotonicRegression(out_of_bounds="clip")
        self._iso.fit(scores, labels)

    def transform(self, scores: np.ndarray) -> np.ndarray:
        """Map raw model scores to calibrated probabilities [0,1]."""
        if self._iso is None:
            return scores
        return self._iso.predict(scores)

    @property
    def is_fitted(self) -> bool:
        return self._iso is not None

    def to_dict(self) -> dict:
        if self._iso is None:
            return {}
        return {
            "X_thresholds": self._iso.X_thresholds_.tolist(),
            "y_thresholds": self._iso.y_thresholds_.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IsotonicCalibrator":
        c = cls()
        if d.get("X_thresholds"):
            c._iso = IsotonicRegression(out_of_bounds="clip")
            c._iso.X_thresholds_ = np.array(d["X_thresholds"])
            c._iso.y_thresholds_ = np.array(d["y_thresholds"])
        return c
