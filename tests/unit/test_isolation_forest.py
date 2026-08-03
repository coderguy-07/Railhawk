"""Unit tests for IsolationForestScorer — fit, score, ONNX round-trip."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from fraud_detection.src.models.isolation_forest import (
    ISOFOREST_FEATURES,
    IsolationForestScorer,
)


def _make_X(n: int = 300) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.uniform(0, 1, (n, len(ISOFOREST_FEATURES))).astype(np.float32)


class TestIsolationForestFeatures:
    def test_feature_count(self):
        assert len(ISOFOREST_FEATURES) == 14

    def test_no_duplicates(self):
        assert len(ISOFOREST_FEATURES) == len(set(ISOFOREST_FEATURES))

    def test_required_features_present(self):
        required = {"amount_inr", "amount_log", "hour_of_day", "rail_encoded"}
        assert required.issubset(set(ISOFOREST_FEATURES))


class TestIsolationForestFit:
    def test_fit_returns_self(self):
        scorer = IsolationForestScorer()
        X = _make_X()
        assert scorer.fit(X) is scorer

    def test_fit_sets_model(self):
        scorer = IsolationForestScorer()
        scorer.fit(_make_X())
        assert scorer._model is not None

    def test_fit_stores_feature_col_indices(self):
        scorer = IsolationForestScorer()
        scorer.fit(_make_X())
        assert hasattr(scorer, "_feature_col_indices")
        assert len(scorer._feature_col_indices) == len(ISOFOREST_FEATURES)


class TestIsolationForestScore:
    def _fitted(self) -> IsolationForestScorer:
        s = IsolationForestScorer()
        s.fit(_make_X())
        return s

    def test_score_single_returns_float(self):
        s = self._fitted()
        features = {f: 0.5 for f in ISOFOREST_FEATURES}
        score = s.score_single(features)
        assert isinstance(score, float)

    def test_score_single_in_range(self):
        s = self._fitted()
        features = {f: 0.5 for f in ISOFOREST_FEATURES}
        score = s.score_single(features)
        assert 0.0 <= score <= 1.0

    def test_score_single_missing_features_fills_zero(self):
        """score_single with empty dict should not raise — missing keys default to 0."""
        s = self._fitted()
        score = s.score_single({})
        assert 0.0 <= score <= 1.0

    def test_score_returns_default_when_no_session(self):
        """Unfitted scorer returns 0.5 default."""
        s = IsolationForestScorer()
        score = s.score_single({"amount_inr": 500.0})
        assert score == 0.5

    def test_anomalous_input_scores_higher(self):
        """Extreme outlier should score higher than typical inlier on average."""
        rng = np.random.default_rng(0)
        X_normal = rng.normal(0.5, 0.1, (500, len(ISOFOREST_FEATURES))).clip(0, 1).astype(np.float32)
        s = IsolationForestScorer()
        s.fit(X_normal)

        normal_features = {f: 0.5 for f in ISOFOREST_FEATURES}
        outlier_features = {f: 10.0 for f in ISOFOREST_FEATURES}  # way outside training dist

        normal_score = s.score_single(normal_features)
        outlier_score = s.score_single(outlier_features)
        assert outlier_score >= normal_score


class TestIsolationForestOnnxRoundtrip:
    def test_save_creates_onnx_and_meta(self):
        s = IsolationForestScorer()
        s.fit(_make_X())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "isolation_forest.onnx"
            s.save(path)
            assert path.exists()
            assert (path.parent / "isolation_forest_meta.json").exists()

    def test_load_restores_scorer(self):
        s = IsolationForestScorer()
        s.fit(_make_X())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "isolation_forest.onnx"
            s.save(path)
            loaded = IsolationForestScorer.load(path)
        assert loaded is not None

    def test_load_predict_matches_original(self):
        """Loaded model produces same scores as original (within float tolerance)."""
        s = IsolationForestScorer()
        s.fit(_make_X())
        features = {f: 0.4 + i * 0.01 for i, f in enumerate(ISOFOREST_FEATURES)}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "isolation_forest.onnx"
            s.save(path)
            loaded = IsolationForestScorer.load(path)

        orig_score = s.score_single(features)
        loaded_score = loaded.score_single(features)
        assert abs(orig_score - loaded_score) < 1e-4

    def test_no_pickle_in_saved_file(self):
        """ONNX file must not contain pickle magic bytes."""
        s = IsolationForestScorer()
        s.fit(_make_X())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "isolation_forest.onnx"
            s.save(path)
            raw = path.read_bytes()
        assert b"\x80\x04" not in raw  # pickle protocol 4 magic
