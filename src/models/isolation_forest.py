"""
IsolationForest anomaly scorer — unsupervised behavioral outlier detection.

Complements the Autoencoder: AE learns per-session temporal patterns; IF catches
structural outliers in the aggregate feature space (unusual amount × time × channel
combinations that appear in no training cluster).

Trained on ALL transactions without labels (contamination ≈ observed fraud rate).
Serialised to ONNX via skl2onnx (training-time dep only) — no pickle.
Inference uses onnxruntime (already a runtime dep for LSTM).

NOTE: The meta-learner LR was trained with ae_score in the isoforest slot (proxy).
      Once a real IF artifact is fitted and serialised, retrain the meta-learner
      with real IF OOF predictions to eliminate the train/serve skew.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import structlog

log = structlog.get_logger(__name__)

# Features verified against build_features_online() — all are emitted for every rail.
# Missing keys in score_single() default to 0.0 via dict.get(f, 0.0).
ISOFOREST_FEATURES = [
    "amount_inr",
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_odd_hours",
    "is_month_end",
    "is_salary_day",
    "rail_encoded",
    "amount_round_1k",
    "amount_round_10k",
    "merchant_fraud_rate_30d",
    "merchant_is_new",
    "cross_rail_risk_level",
]


class IsolationForestScorer:
    """
    Wraps sklearn IsolationForest for online fraud anomaly scoring.
    Satisfies the AnomalyScorer Protocol: exposes score_single(features) -> float.
    Save via ONNX (skl2onnx, training-time only); load via onnxruntime.
    """

    def __init__(
        self,
        feature_names: Optional[list[str]] = None,
        contamination: float = 0.01,
        n_estimators: int = 100,
    ) -> None:
        self.feature_names: list[str] = feature_names or list(ISOFOREST_FEATURES)
        self.contamination = contamination
        self.n_estimators = n_estimators
        self._session = None           # onnxruntime.InferenceSession after load()
        self._score_min: float = -0.5  # calibrated from training data
        self._score_max: float = 0.0

    def fit(self, X: np.ndarray) -> "IsolationForestScorer":
        """Train on X (no labels). Calibrates normalisation bounds from score_samples range."""
        from sklearn.ensemble import IsolationForest

        self._clf = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        self._clf.fit(X)
        raw = self._clf.score_samples(X)
        self._score_min = float(raw.min())
        self._score_max = float(raw.max())
        return self

    def _normalize(self, raw: np.ndarray) -> np.ndarray:
        """Map score_samples output to [0,1] fraud probability. Lower score = more anomalous."""
        span = max(self._score_max - self._score_min, 1e-9)
        normalized = (raw - self._score_min) / span   # 0 = most anomalous, 1 = most normal
        return np.clip(1.0 - normalized, 0.0, 1.0)    # invert: high value = high fraud risk

    def score_single(self, features: dict[str, float]) -> float:
        """Return [0,1] anomaly probability for one transaction. Higher = more anomalous."""
        if self._session is None:
            return 0.5
        try:
            X = np.array(
                [[features.get(f, 0.0) for f in self.feature_names]],
                dtype=np.float32,
            )
            input_name = self._session.get_inputs()[0].name
            raw = self._session.run(None, {input_name: X})[0].flatten().astype(np.float64)
            return float(self._normalize(raw)[0])
        except Exception:
            return 0.5

    def save(self, path: Path) -> None:
        """
        Export to ONNX + calibration JSON. Requires skl2onnx (training-time dep only).
        Needs skl2onnx>=1.16 for IsolationForest score_samples ONNX export.
        """
        assert hasattr(self, "_clf"), "Call fit() before save()"
        from skl2onnx import to_onnx
        from skl2onnx.common.data_types import FloatTensorType
        from sklearn.ensemble import IsolationForest as IFClass

        n_features = len(self.feature_names)
        onnx_model = to_onnx(
            self._clf,
            initial_types=[("float_input", FloatTensorType([None, n_features]))],
            options={IFClass: {"score_samples": True}},
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(onnx_model.SerializeToString())

        meta_path = path.parent / f"{path.stem}_meta.json"
        meta_path.write_text(json.dumps({
            "feature_names": self.feature_names,
            "score_min": self._score_min,
            "score_max": self._score_max,
            "contamination": self.contamination,
            "n_estimators": self.n_estimators,
        }))
        log.info("isoforest_saved", path=str(path), n_features=n_features)

    @classmethod
    def load(cls, path: Path) -> "IsolationForestScorer":
        """Load ONNX inference session + calibration metadata."""
        import onnxruntime as ort

        meta_path = path.parent / f"{path.stem}_meta.json"
        meta: dict = json.loads(meta_path.read_text()) if meta_path.exists() else {}

        instance = cls(
            feature_names=meta.get("feature_names", list(ISOFOREST_FEATURES)),
            contamination=meta.get("contamination", 0.01),
            n_estimators=meta.get("n_estimators", 100),
        )
        instance._score_min = meta.get("score_min", -0.5)
        instance._score_max = meta.get("score_max", 0.0)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        instance._session = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        log.info("isoforest_loaded", path=str(path), n_features=len(instance.feature_names))
        return instance
