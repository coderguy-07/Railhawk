"""Unit tests for ModelRegistry and async score() pipeline."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from fraud_detection.src.inference.predictor import ModelRegistry, score
from fraud_detection.src.models.rules_engine import HARD_BLOCK, PASS, SOFT_BLOCK


# ── ModelRegistry ─────────────────────────────────────────────────────────────

class TestModelRegistry:
    def test_not_ready_when_empty(self):
        """Fresh registry with no models is not ready."""
        assert ModelRegistry().is_ready() is False

    def test_not_ready_missing_lgbm(self):
        r = ModelRegistry()
        r.lstm = MagicMock()
        r.autoencoder = MagicMock()
        r.meta = MagicMock()
        r.rules = MagicMock()
        assert r.is_ready() is False

    def test_not_ready_missing_lstm(self):
        r = ModelRegistry()
        r.lgbm = MagicMock()
        r.autoencoder = MagicMock()
        r.meta = MagicMock()
        r.rules = MagicMock()
        assert r.is_ready() is False

    def test_not_ready_missing_autoencoder(self):
        r = ModelRegistry()
        r.lgbm = MagicMock()
        r.lstm = MagicMock()
        r.meta = MagicMock()
        r.rules = MagicMock()
        assert r.is_ready() is False

    def test_not_ready_missing_meta(self):
        r = ModelRegistry()
        r.lgbm = MagicMock()
        r.lstm = MagicMock()
        r.autoencoder = MagicMock()
        r.rules = MagicMock()
        assert r.is_ready() is False

    def test_not_ready_missing_rules(self):
        r = ModelRegistry()
        r.lgbm = MagicMock()
        r.lstm = MagicMock()
        r.autoencoder = MagicMock()
        r.meta = MagicMock()
        assert r.is_ready() is False

    def test_ready_all_loaded(self):
        """All 5 models non-None → is_ready() True."""
        r = ModelRegistry()
        r.lgbm = MagicMock()
        r.lstm = MagicMock()
        r.autoencoder = MagicMock()
        r.meta = MagicMock()
        r.rules = MagicMock()
        assert r.is_ready() is True

    def test_default_model_version(self):
        assert ModelRegistry().model_version == "unknown"


# ── score() async function ────────────────────────────────────────────────────

def _make_registry() -> ModelRegistry:
    r = ModelRegistry()
    r.model_version = "test-0.1"

    # GBMPredictor mock
    r.lgbm = MagicMock()
    r.lgbm.feature_names = ["amount_inr", "hour_of_day"]
    r.lgbm.predict = MagicMock(return_value=np.array([0.15]))
    r.lgbm.explain = MagicMock(return_value=[
        {"feature": "amount_inr", "shap_value": 0.1, "direction": "increases_risk"}
    ])

    # SequencePredictor mock
    r.lstm = MagicMock()
    r.lstm.predict = MagicMock(return_value=0.10)

    # AnomalyScorer mock
    r.autoencoder = MagicMock()
    r.autoencoder.score_single = MagicMock(return_value=0.05)

    # MetaLearner mock — returns low probability → ALLOW
    r.meta = MagicMock()
    r.meta.predict_single = MagicMock(return_value=(0.08, 80, "ALLOW"))

    # RulesEngine mock — PASS by default
    r.rules = MagicMock()
    r.rules.evaluate = MagicMock(return_value=(PASS, []))

    return r


@pytest.mark.asyncio
async def test_score_returns_required_fields():
    """score() returns dict with all expected keys."""
    registry = _make_registry()
    result = await score(
        features={"amount_inr": 500.0, "hour_of_day": 10.0},
        sequence=None,
        rail="upi",
        blocklist_hits={},
        rules_soft_count=0.0,
        registry=registry,
    )
    required = {"decision", "risk_score", "risk_score_int", "model_scores",
                "rules_triggered", "top_reasons", "latency_ms", "model_version", "confidence"}
    assert required.issubset(set(result.keys()))


@pytest.mark.asyncio
async def test_score_model_version_in_result():
    """model_version from registry appears in result."""
    registry = _make_registry()
    result = await score(
        features={}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=registry,
    )
    assert result["model_version"] == "test-0.1"


@pytest.mark.asyncio
async def test_hard_block_short_circuits_ml():
    """HARD_BLOCK from rules → ML models not called, decision = BLOCK."""
    registry = _make_registry()
    registry.rules.evaluate = MagicMock(return_value=(HARD_BLOCK, [{"rule_id": "vel_001", "reason_code": "VEL_001"}]))

    result = await score(
        features={}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=registry,
    )
    assert result["decision"] == "BLOCK"
    assert result["risk_score"] == 1.0
    assert result["risk_score_int"] == 1000
    # ML models should NOT have been called
    registry.lgbm.predict.assert_not_called()
    registry.lstm.predict.assert_not_called()
    registry.autoencoder.score_single.assert_not_called()


@pytest.mark.asyncio
async def test_hard_block_returns_triggered_rules():
    """HARD_BLOCK response contains the triggered rule in top_reasons."""
    registry = _make_registry()
    triggered = [{"rule_id": "BL_001", "reason_code": "BLOCKLIST"}]
    registry.rules.evaluate = MagicMock(return_value=(HARD_BLOCK, triggered))

    result = await score(
        features={}, sequence=None, rail="upi",
        blocklist_hits={"card_hash": True}, rules_soft_count=0.0, registry=registry,
    )
    assert result["rules_triggered"] == triggered
    assert any(r["feature"] == "BLOCKLIST" for r in result["top_reasons"])


@pytest.mark.asyncio
async def test_soft_block_upgrades_allow_to_review():
    """SOFT_BLOCK from rules + ALLOW from meta → final decision is REVIEW."""
    registry = _make_registry()
    registry.rules.evaluate = MagicMock(return_value=(SOFT_BLOCK, [{"rule_id": "amt_001", "reason_code": "AMT_001"}]))
    registry.meta.predict_single = MagicMock(return_value=(0.05, 50, "ALLOW"))

    result = await score(
        features={"amount_inr": 95000.0}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=1.0, registry=registry,
    )
    assert result["decision"] == "REVIEW"


@pytest.mark.asyncio
async def test_soft_block_does_not_downgrade_block():
    """SOFT_BLOCK from rules + BLOCK from meta → still BLOCK."""
    registry = _make_registry()
    registry.rules.evaluate = MagicMock(return_value=(SOFT_BLOCK, []))
    registry.meta.predict_single = MagicMock(return_value=(0.80, 800, "BLOCK"))

    result = await score(
        features={}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=1.0, registry=registry,
    )
    assert result["decision"] == "BLOCK"


@pytest.mark.asyncio
async def test_model_scores_in_result():
    """result contains model_scores dict with lightgbm, lstm, autoencoder keys."""
    registry = _make_registry()
    result = await score(
        features={"amount_inr": 500.0}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=registry,
    )
    assert "lightgbm" in result["model_scores"]
    assert "lstm" in result["model_scores"]
    assert "autoencoder" in result["model_scores"]


@pytest.mark.asyncio
async def test_latency_ms_is_positive():
    """latency_ms is a positive float."""
    registry = _make_registry()
    result = await score(
        features={}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=registry,
    )
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0


@pytest.mark.asyncio
async def test_shap_error_does_not_crash():
    """If explain() raises, score() catches it and returns empty top_reasons."""
    registry = _make_registry()
    registry.lgbm.explain = MagicMock(side_effect=RuntimeError("SHAP explainer not fitted"))

    result = await score(
        features={"amount_inr": 500.0}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=registry,
    )
    # Should not raise; top_reasons may be empty
    assert "top_reasons" in result
    assert isinstance(result["top_reasons"], list)


@pytest.mark.asyncio
async def test_lstm_none_sequence_returns_default():
    """None sequence → lstm wrapper returns 0.5 default without crashing."""
    registry = _make_registry()
    result = await score(
        features={}, sequence=None, rail="upi",
        blocklist_hits={}, rules_soft_count=0.0, registry=registry,
    )
    # lstm default 0.5 is set but meta still produces a decision
    assert result["decision"] in ("ALLOW", "REVIEW", "BLOCK")
