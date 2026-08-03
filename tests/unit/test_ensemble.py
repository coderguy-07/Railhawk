"""Unit tests for MetaLearner and decision thresholds."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from fraud_detection.src.inference.decision_engine import (
    _THRESHOLDS,
    probability_to_decision,
)
from fraud_detection.src.models.ensemble import MetaLearner


class TestProbabilityToDecision:
    def test_low_prob_allow(self):
        """prob → score < 300 → ALLOW."""
        assert probability_to_decision(0.0)[1] == "ALLOW"
        assert probability_to_decision(0.1)[1] == "ALLOW"
        assert probability_to_decision(0.299)[1] == "ALLOW"

    def test_boundary_299_allow(self):
        """score 299 → ALLOW."""
        # 0.2994 * 1000 = 299.4 → round → 299 → ALLOW
        assert probability_to_decision(0.2994)[1] == "ALLOW"

    def test_boundary_300_review(self):
        """score 300 → REVIEW."""
        # 0.300 * 1000 = 300 → REVIEW
        assert probability_to_decision(0.300)[1] == "REVIEW"

    def test_mid_range_review(self):
        """Probabilities in 0.30-0.699 → REVIEW."""
        for p in (0.30, 0.45, 0.65, 0.699):
            assert probability_to_decision(p)[1] == "REVIEW", f"Expected REVIEW for p={p}"

    def test_boundary_700_block(self):
        """score 700 → BLOCK."""
        assert probability_to_decision(0.700)[1] == "BLOCK"

    def test_high_prob_block(self):
        """High fraud probability → BLOCK."""
        assert probability_to_decision(0.9)[1] == "BLOCK"
        assert probability_to_decision(1.0)[1] == "BLOCK"

    def test_returns_score_and_decision(self):
        """probability_to_decision returns (int, str) tuple."""
        score, decision = probability_to_decision(0.5)
        assert score == 500
        assert decision == "REVIEW"

    def test_thresholds_default_rail(self):
        """Default rail thresholds: allow=300, block=700."""
        t = _THRESHOLDS["default"]
        assert t["allow"] == 300
        assert t["block"] == 700

    def test_aeps_tighter_than_default(self):
        """AEPS allow boundary tighter than default (cash-out irreversible)."""
        assert _THRESHOLDS["aeps"]["allow"] < _THRESHOLDS["default"]["allow"]

    def test_per_rail_decision_upi(self):
        """Rail parameter changes decision boundary."""
        # prob=0.26 → score=260 → ALLOW for UPI (allow=300) but REVIEW for loans (allow=200)
        _, upi_dec = probability_to_decision(0.26, "upi")
        _, loan_dec = probability_to_decision(0.26, "loans")
        assert upi_dec == "ALLOW"
        assert loan_dec == "REVIEW"


class TestMetaLearnerFeatureNames:
    def test_feature_names_count(self):
        """MetaLearner expects exactly 8 features from L2 models."""
        assert len(MetaLearner.FEATURE_NAMES) == 8

    def test_feature_names_content(self):
        """All 8 expected feature names present."""
        expected = {
            "lgbm_score", "xgb_score", "catboost_score", "lstm_score",
            "ae_score", "isoforest_score", "rules_soft_count", "user_is_cold_start",
        }
        assert set(MetaLearner.FEATURE_NAMES) == expected


class TestMetaLearnerTrainPredict:
    def _make_data(self, n: int = 200):
        """Synthetic 8-feature dataset."""
        rng = np.random.default_rng(42)
        X = rng.uniform(0, 1, (n, 8)).astype(np.float32)
        y = (rng.uniform(0, 1, n) > 0.97).astype(int)  # ~3% fraud
        return X, y

    def test_train_sets_fitted(self):
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        assert ml._is_fitted is True

    def test_predict_proba_shape(self):
        """predict_proba returns 1D array of length N."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        probs = ml.predict_proba(X)
        assert probs.shape == (len(X),)

    def test_predict_proba_range(self):
        """All probabilities in [0, 1]."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        probs = ml.predict_proba(X)
        assert np.all(probs >= 0) and np.all(probs <= 1)

    def test_predict_single_returns_tuple(self):
        """predict_single returns (prob, score_int) — decision is caller's responsibility."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        prob, score = ml.predict_single(lgbm=0.05, lstm=0.03, ae=0.02)
        assert isinstance(prob, float)
        assert isinstance(score, int)

    def test_predict_single_score_in_range(self):
        """risk_score_int always between 0 and 1000."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        for _ in range(10):
            _, score = ml.predict_single(lgbm=0.5, lstm=0.5, ae=0.5)
            assert 0 <= score <= 1000

    def test_predict_before_train_raises(self):
        """predict_proba before train raises AssertionError."""
        ml = MetaLearner()
        with pytest.raises(AssertionError):
            ml.predict_proba(np.zeros((1, 8)))

    def test_calibrate_applies_isotonic(self):
        """After calibrate(), _calibrator is not None."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        ml.calibrate(X, y)
        assert ml._calibrator is not None

    def test_high_scores_tend_toward_block(self):
        """All-high model scores → high probability → BLOCK decision."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        prob, _ = ml.predict_single(
            lgbm=0.99, xgb=0.99, catboost=0.99, lstm=0.99,
            ae=0.99, isoforest=0.99, rules_soft_count=5.0,
        )
        _, decision = probability_to_decision(prob)
        assert decision in ("REVIEW", "BLOCK")

    def test_low_scores_tend_toward_allow(self):
        """All-zero model scores → low probability → ALLOW decision."""
        ml = MetaLearner()
        X, y = self._make_data()
        ml.train(X, y)
        prob, _ = ml.predict_single(
            lgbm=0.0, xgb=0.0, catboost=0.0, lstm=0.0,
            ae=0.0, isoforest=0.0, rules_soft_count=0.0,
        )
        _, decision = probability_to_decision(prob)
        assert decision in ("ALLOW", "REVIEW")


class TestMetaLearnerJsonSerialization:
    def _make_fitted(self) -> MetaLearner:
        rng = np.random.default_rng(0)
        X = rng.uniform(0, 1, (100, 8))
        y = (rng.uniform(0, 1, 100) > 0.95).astype(int)
        ml = MetaLearner()
        ml.train(X, y)
        return ml

    def test_save_and_load_roundtrip(self):
        """save() and load() preserve model coefficients."""
        ml = self._make_fitted()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta.json"
            ml.save(path)
            loaded = MetaLearner.load(path)

        # Both should produce same predictions
        X_test = np.array([[0.5] * 8])
        np.testing.assert_allclose(
            ml.predict_proba(X_test),
            loaded.predict_proba(X_test),
            rtol=1e-5,
        )

    def test_saved_file_is_json(self):
        """save() writes valid JSON, not pickle."""
        ml = self._make_fitted()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta.json"
            ml.save(path)
            data = json.loads(path.read_text())  # must not raise
        assert "lr_coef" in data
        assert "is_fitted" in data

    def test_no_pickle_in_saved_file(self):
        """Saved file must not contain pickle magic bytes."""
        ml = self._make_fitted()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta.json"
            ml.save(path)
            raw = path.read_bytes()
        assert b"\x80\x04" not in raw  # pickle protocol 4 magic
        assert b"pickle" not in raw.lower()

    def test_unfitted_save_load(self):
        """Unfitted MetaLearner saves and loads without error."""
        ml = MetaLearner()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta_empty.json"
            ml.save(path)
            data = json.loads(path.read_text())
        assert data["is_fitted"] is False
        assert data["lr_coef"] is None

    def test_isotonic_calibrator_roundtrip(self):
        """Isotonic calibrator survives JSON roundtrip."""
        rng = np.random.default_rng(1)
        X = rng.uniform(0, 1, (200, 8))
        y = (rng.uniform(0, 1, 200) > 0.95).astype(int)
        ml = MetaLearner()
        ml.train(X, y)
        ml.calibrate(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "meta_cal.json"
            ml.save(path)
            loaded = MetaLearner.load(path)

        assert loaded._calibrator is not None
