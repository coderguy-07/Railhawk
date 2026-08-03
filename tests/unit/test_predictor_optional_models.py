"""Tests for optional model paths in score() — xgb, catboost, isoforest opt_idx logic."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from fraud_detection.src.inference.predictor import ModelRegistry, score
from fraud_detection.src.models.rules_engine import PASS


def _base_registry() -> ModelRegistry:
    r = ModelRegistry()
    r.model_version = "v0.5"
    r.lgbm = MagicMock()
    r.lgbm.feature_names = ["amount_inr", "hour_of_day"]
    r.lgbm.predict = MagicMock(return_value=np.array([0.20]))
    r.lgbm.explain = MagicMock(return_value=[])
    r.lstm = MagicMock()
    r.lstm.predict = MagicMock(return_value=0.18)
    r.autoencoder = MagicMock()
    r.autoencoder.score_single = MagicMock(return_value=0.10)
    r.meta = MagicMock()
    r.meta.predict_single = MagicMock(return_value=(0.15, 150))
    r.rules = MagicMock()
    r.rules.evaluate = MagicMock(return_value=(PASS, []))
    return r


@pytest.mark.asyncio
async def test_no_optional_models_uses_fallbacks():
    """xgb=None, catboost=None, isoforest=None → fallbacks to lgbm/ae scores, no crash."""
    r = _base_registry()
    result = await score(
        features={"amount_inr": 500.0, "hour_of_day": 10.0},
        sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=r,
    )
    assert result["model_scores"]["xgboost"] is None
    assert result["model_scores"]["catboost"] is None
    assert result["decision"] in ("ALLOW", "REVIEW", "BLOCK")


@pytest.mark.asyncio
async def test_xgb_only_uses_correct_opt_idx():
    """xgb loaded only → opt_idx=3 → xgb_score populated, catboost fallback to lgbm."""
    r = _base_registry()
    r.xgb = MagicMock()
    r.xgb.feature_names = ["amount_inr", "hour_of_day"]
    r.xgb.predict = MagicMock(return_value=np.array([0.25]))

    result = await score(
        features={"amount_inr": 500.0, "hour_of_day": 10.0},
        sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=r,
    )
    assert result["model_scores"]["xgboost"] == pytest.approx(0.25, abs=1e-3)
    assert result["model_scores"]["catboost"] is None


@pytest.mark.asyncio
async def test_catboost_only_uses_correct_opt_idx():
    """catboost loaded only → opt_idx=3 → catboost_score populated, xgb fallback."""
    r = _base_registry()
    r.catboost = MagicMock()
    r.catboost.feature_names = ["amount_inr", "hour_of_day"]
    r.catboost.predict = MagicMock(return_value=np.array([0.30]))

    result = await score(
        features={"amount_inr": 500.0, "hour_of_day": 10.0},
        sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=r,
    )
    assert result["model_scores"]["catboost"] == pytest.approx(0.30, abs=1e-3)
    assert result["model_scores"]["xgboost"] is None


@pytest.mark.asyncio
async def test_all_three_optional_loaded_no_opt_idx_collision():
    """xgb + catboost + isoforest all loaded → opt_idx increments correctly, no cross-wiring."""
    r = _base_registry()

    r.xgb = MagicMock()
    r.xgb.feature_names = ["amount_inr", "hour_of_day"]
    r.xgb.predict = MagicMock(return_value=np.array([0.22]))

    r.catboost = MagicMock()
    r.catboost.feature_names = ["amount_inr", "hour_of_day"]
    r.catboost.predict = MagicMock(return_value=np.array([0.28]))

    r.isoforest = MagicMock()
    r.isoforest.score_single = MagicMock(return_value=0.35)

    # Capture what meta-learner received
    meta_calls = {}

    def _capture_meta(**kwargs):
        meta_calls.update(kwargs)
        return (0.25, 250)

    r.meta.predict_single = MagicMock(side_effect=_capture_meta)

    await score(
        features={"amount_inr": 500.0, "hour_of_day": 10.0},
        sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=r,
    )

    # Verify each score wired to correct meta-learner kwarg
    assert meta_calls["xgb"] == pytest.approx(0.22, abs=1e-3)
    assert meta_calls["catboost"] == pytest.approx(0.28, abs=1e-3)
    assert meta_calls["isoforest"] == pytest.approx(0.35, abs=1e-3)


@pytest.mark.asyncio
async def test_isoforest_fallback_to_ae_when_absent():
    """isoforest=None → meta-learner receives ae_score as isoforest fallback."""
    r = _base_registry()
    r.autoencoder.score_single = MagicMock(return_value=0.12)

    meta_calls = {}

    def _capture_meta(**kwargs):
        meta_calls.update(kwargs)
        return (0.10, 100)

    r.meta.predict_single = MagicMock(side_effect=_capture_meta)

    await score(
        features={"amount_inr": 500.0}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=r,
    )

    assert meta_calls["isoforest"] == pytest.approx(0.12, abs=1e-3)
