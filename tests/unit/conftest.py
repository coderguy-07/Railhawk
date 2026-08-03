"""Shared fixtures for unit tests — no real I/O, no Redis, no PostgreSQL."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

# ── Hash helpers ──────────────────────────────────────────────────────────────

def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


# ── Base request dicts ────────────────────────────────────────────────────────

TS_UTC = "2026-08-01T10:00:00Z"
CUSTOMER_HASH = sha256("customer_001")
DEVICE_HASH = sha256("device_001")
IP_HASH = sha256("ip_192.168.1.1")


@pytest.fixture
def valid_upi_request() -> dict:
    return {
        "transaction_id": "txn_upi_001",
        "timestamp_utc": TS_UTC,
        "rail": "upi",
        "channel": "upi_push",
        "amount_inr": "5000.00",
        "currency_code": "INR",
        "customer_id_hash": CUSTOMER_HASH,
        "merchant_id": "merch_001",
        "merchant_country": "IN",
        "vpa_sender_hash": sha256("sender@upi"),
        "vpa_receiver_hash": sha256("receiver@upi"),
        "upi_app": "gpay",
        "data_source": "synthetic",
    }


@pytest.fixture
def valid_aeps_request() -> dict:
    return {
        "transaction_id": "txn_aeps_001",
        "timestamp_utc": TS_UTC,
        "rail": "aeps",
        "channel": "aeps_withdrawal",
        "amount_inr": "2000.00",
        "currency_code": "INR",
        "customer_id_hash": CUSTOMER_HASH,
        "merchant_country": "IN",
        "agent_id": "agent_mh_001",
        "biometric_quality_score": 85.0,
        "biometric_attempt_count": 2,
        "session_duration_seconds": 45.0,
        "aadhaar_last4": "1234",
        "data_source": "synthetic",
    }


@pytest.fixture
def valid_dmt_request() -> dict:
    return {
        "transaction_id": "txn_dmt_001",
        "timestamp_utc": TS_UTC,
        "rail": "dmt",
        "channel": "dmt_transfer",
        "amount_inr": "15000.00",
        "currency_code": "INR",
        "customer_id_hash": CUSTOMER_HASH,
        "merchant_country": "IN",
        "beneficiary_account_hash": sha256("bene_account_001"),
        "beneficiary_bank_ifsc": "HDFC0001234",
        "beneficiary_is_new": False,
        "data_source": "synthetic",
    }


@pytest.fixture
def valid_cards_request() -> dict:
    return {
        "transaction_id": "txn_card_001",
        "timestamp_utc": TS_UTC,
        "rail": "cards",
        "channel": "ecommerce",
        "amount_inr": "3500.00",
        "currency_code": "INR",
        "customer_id_hash": CUSTOMER_HASH,
        "merchant_country": "IN",
        "card_token": "tok_abc123",
        "bin_8": "45678901",
        "pan_last4": "1234",
        "card_type": "credit",
        "cvv_result": "match",
        "three_ds_result": "authenticated",
        "data_source": "synthetic",
    }


# ── Mock infrastructure ───────────────────────────────────────────────────────

@pytest.fixture
def mock_redis():
    r = AsyncMock()
    r.ping = AsyncMock(return_value=True)
    r.zrangebyscore = AsyncMock(return_value=[])
    r.zadd = AsyncMock(return_value=1)
    r.zremrangebyscore = AsyncMock(return_value=0)
    r.hgetall = AsyncMock(return_value={})
    r.hset = AsyncMock(return_value=1)
    r.sismember = AsyncMock(return_value=0)
    r.pipeline = MagicMock(return_value=AsyncMock(__aenter__=AsyncMock(), __aexit__=AsyncMock()))
    return r


@pytest.fixture
def mock_gbm_predictor():
    """Object satisfying GBMPredictor Protocol."""
    m = MagicMock()
    m.feature_names = ["amount_inr", "amount_log", "hour_of_day"]
    m.predict = MagicMock(return_value=np.array([0.15]))
    m.explain = MagicMock(return_value=[
        {"feature": "amount_inr", "shap_value": 0.12, "direction": "increases_risk"},
    ])
    return m


@pytest.fixture
def mock_sequence_predictor():
    """Object satisfying SequencePredictor Protocol."""
    m = MagicMock()
    m.predict = MagicMock(return_value=0.10)
    return m


@pytest.fixture
def mock_anomaly_scorer():
    """Object satisfying AnomalyScorer Protocol."""
    m = MagicMock()
    m.score_single = MagicMock(return_value=0.05)
    return m


@pytest.fixture
def mock_rules_engine():
    """RulesEngine that returns PASS by default."""
    from fraud_detection.src.models.rules_engine import PASS
    engine = MagicMock()
    engine.evaluate = MagicMock(return_value=(PASS, []))
    engine.rule_count = 5
    return engine


@pytest.fixture
def mock_meta_learner():
    m = MagicMock()
    m.predict = MagicMock(return_value=0.12)
    return m


# ── FastAPI test client ───────────────────────────────────────────────────────

@pytest.fixture
def test_client(mock_redis, mock_gbm_predictor, mock_sequence_predictor,
                mock_anomaly_scorer, mock_rules_engine, mock_meta_learner):
    """TestClient with all external dependencies mocked."""
    from unittest.mock import patch, AsyncMock as AM
    from fraud_detection.api.main import app
    from fraud_detection.src.inference.predictor import ModelRegistry

    registry = ModelRegistry()
    registry.lgbm = mock_gbm_predictor
    registry.lstm = mock_sequence_predictor
    registry.autoencoder = mock_anomaly_scorer
    registry.rules = mock_rules_engine
    registry.meta = mock_meta_learner
    registry.model_version = "test-0.0.1"

    class FakeFeatureStore:
        _tier1 = MagicMock()

        async def fetch(self, **kwargs):
            return {}, "HIGH"

        _tier1.is_blocklisted = AM(return_value={
            "card_hash": False, "merchant_id": False,
            "ip_hash": False, "agent_id": False,
            "aadhaar_hash": False, "device_hash": False,
        })

    class FakeMaxMind:
        async def get_ip_risk(self, ip_hash):
            return {}

    class FakeAppState:
        redis = mock_redis
        feature_store = FakeFeatureStore()
        maxmind = FakeMaxMind()

    fake_state = FakeAppState()
    fake_state.registry = registry

    with TestClient(app, raise_server_exceptions=False) as client:
        # Inject app state without going through lifespan
        app.state.app_state = fake_state
        yield client
