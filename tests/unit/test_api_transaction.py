"""Unit tests for POST /v1/transaction/score endpoint."""
from __future__ import annotations

import hashlib
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.main import app
from fraud_detection.src.inference.predictor import ModelRegistry
from fraud_detection.src.models.rules_engine import HARD_BLOCK, PASS, SOFT_BLOCK


def sha256(v: str) -> str:
    return hashlib.sha256(v.encode()).hexdigest()


CUSTOMER_HASH = sha256("customer_001")
AUTH_HEADER = {"Authorization": "Bearer dev_key_1"}

_SAMPLE_RESULT = {
    "decision": "ALLOW",
    "risk_score": 0.08,
    "risk_score_int": 80,
    "model_scores": {"lightgbm": 0.15, "lstm": 0.10, "autoencoder": 0.05},
    "rules_triggered": [],
    "top_reasons": [{"feature": "amount_inr", "shap_value": 0.1, "direction": "increases_risk"}],
    "latency_ms": 25.0,
    "model_version": "test-0.1",
    "confidence": "HIGH",
    "rail": "upi",
    "transaction_id": "txn_upi_001",
}

_BLOCK_RESULT = {
    "decision": "BLOCK",
    "risk_score": 1.0,
    "risk_score_int": 1000,
    "model_scores": {"lightgbm": 0.95, "lstm": 0.98, "autoencoder": 0.90},
    "rules_triggered": [{"rule_id": "BL_001", "reason_code": "BLOCKLIST"}],
    "top_reasons": [{"feature": "BLOCKLIST", "shap_value": 1.0, "direction": "increases_risk"}],
    "latency_ms": 1.0,
    "model_version": "test-0.1",
    "confidence": "HIGH",
    "rail": "upi",
    "transaction_id": "txn_upi_001",
}


def _full_registry() -> ModelRegistry:
    r = ModelRegistry()
    r.lgbm = MagicMock()
    r.lgbm.feature_names = ["amount_inr", "hour_of_day"]
    r.lgbm.predict = MagicMock(return_value=np.array([0.15]))
    r.lgbm.explain = MagicMock(return_value=[
        {"feature": "amount_inr", "shap_value": 0.1, "direction": "increases_risk"}
    ])
    r.lstm = MagicMock()
    r.lstm.predict = MagicMock(return_value=0.10)
    r.autoencoder = MagicMock()
    r.autoencoder.score_single = MagicMock(return_value=0.05)
    r.meta = MagicMock()
    r.meta.predict_single = MagicMock(return_value=(0.08, 80))
    r.rules = MagicMock()
    r.rules.evaluate = MagicMock(return_value=(PASS, []))
    r.rules.rule_count = 5
    r.model_version = "test-0.1"
    return r


def _make_app_state(registry: ModelRegistry):
    class FakeRedis:
        ping = AsyncMock(return_value=True)
        zrangebyscore = AsyncMock(return_value=[])
        zadd = AsyncMock(return_value=1)
        zremrangebyscore = AsyncMock(return_value=0)
        hgetall = AsyncMock(return_value={})
        sismember = AsyncMock(return_value=0)

    class FakeTier1:
        is_blocklisted = AsyncMock(return_value={
            "card_hash": False, "merchant_id": False,
            "ip_hash": False, "agent_id": False,
            "aadhaar_hash": False, "device_hash": False,
        })

    class FakeFeatureStore:
        _tier1 = FakeTier1()

        async def fetch(self, **kwargs):
            return {}, "HIGH"

    class FakeMaxMind:
        async def get_ip_risk(self, ip_hash):
            return {}

    class State:
        pass

    state = State()
    state.registry = registry
    state.redis = FakeRedis()
    state.feature_store = FakeFeatureStore()
    state.maxmind = FakeMaxMind()
    return state


def _valid_upi_payload() -> dict:
    return {
        "transaction_id": "txn_upi_001",
        "timestamp_utc": "2026-08-01T10:00:00Z",
        "rail": "upi",
        "channel": "upi_push",
        "amount_inr": "5000.00",
        "currency_code": "INR",
        "customer_id_hash": CUSTOMER_HASH,
        "merchant_country": "IN",
        "vpa_sender_hash": sha256("sender@upi"),
        "data_source": "synthetic",
    }


PATCH_TARGETS = (
    "fraud_detection.api.routes.transaction.build_features_online",
    "fraud_detection.api.routes.transaction.query_card_velocity",
    "fraud_detection.api.routes.transaction.query_agent_velocity",
    "fraud_detection.api.routes.transaction.query_user_velocity",
    "fraud_detection.api.routes.transaction.score",
)


class TestTransactionScoreEndpoint:
    def setup_method(self):
        self.registry = _full_registry()
        self.app_state = _make_app_state(self.registry)

    def _client_with_patches(self, score_result=None):
        """Context manager: TestClient + all route-level patches."""
        if score_result is None:
            score_result = _SAMPLE_RESULT.copy()
        return _PatchedClient(self.app_state, score_result)

    def test_valid_upi_returns_200(self):
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert resp.status_code == 200

    def test_response_has_decision_field(self):
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert "decision" in resp.json()

    def test_response_decision_is_valid_value(self):
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert resp.json()["decision"] in ("ALLOW", "REVIEW", "BLOCK")

    def test_response_has_risk_score(self):
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        body = resp.json()
        assert "risk_score" in body
        assert 0 <= body["risk_score"] <= 1

    def test_response_has_model_scores(self):
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert "model_scores" in resp.json()

    def test_response_has_rail_and_transaction_id(self):
        """Route injects rail and transaction_id into result."""
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        body = resp.json()
        assert body["rail"] == "upi"
        assert body["transaction_id"] == "txn_upi_001"

    def test_models_not_loaded_returns_503(self):
        """Registry not ready → 503 with detail message."""
        empty_state = _make_app_state(ModelRegistry())  # empty registry
        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.app_state = empty_state
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert resp.status_code == 503
        assert "Models not yet loaded" in resp.json()["detail"]

    def test_no_auth_header_returns_401(self):
        """Missing Authorization header → 401."""
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                # No AUTH_HEADER
            )
        assert resp.status_code == 401

    def test_invalid_auth_token_returns_401(self):
        """Wrong token → 401."""
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers={"Authorization": "Bearer wrong_token_xyz"},
            )
        assert resp.status_code == 401

    def test_block_decision_in_response(self):
        """When score() returns BLOCK, response decision is BLOCK."""
        with self._client_with_patches(score_result=_BLOCK_RESULT.copy()) as client:
            resp = client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert resp.json()["decision"] == "BLOCK"

    def test_invalid_rail_returns_422(self):
        """Unknown rail value → Pydantic validation → 422."""
        payload = _valid_upi_payload()
        payload["rail"] = "bitcoin"
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=payload,
                headers=AUTH_HEADER,
            )
        assert resp.status_code == 422

    def test_missing_required_field_returns_422(self):
        """Missing transaction_id → 422."""
        payload = _valid_upi_payload()
        del payload["transaction_id"]
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=payload,
                headers=AUTH_HEADER,
            )
        assert resp.status_code == 422

    def test_upi_missing_vpa_sender_returns_422(self):
        """UPI without vpa_sender_hash → 422 (rail-specific validation)."""
        payload = _valid_upi_payload()
        del payload["vpa_sender_hash"]
        with self._client_with_patches() as client:
            resp = client.post(
                "/v1/transaction/score",
                json=payload,
                headers=AUTH_HEADER,
            )
        assert resp.status_code == 422


class _PatchedClient:
    """Context manager that starts a TestClient with all route patches applied."""

    def __init__(self, app_state, score_result: dict):
        self.app_state = app_state
        self.score_result = score_result
        self._patches = []
        self._client = None

    def __enter__(self):
        async def _fake_build_features(**kwargs):
            return {"amount_inr": 5000.0, "hour_of_day": 10.0}

        async def _fake_velocity(redis, key):
            return {}

        async def _fake_score(**kwargs):
            return self.score_result.copy()

        self._patches = [
            patch("fraud_detection.api.routes.transaction.build_features_online",
                  side_effect=_fake_build_features),
            patch("fraud_detection.api.routes.transaction.query_card_velocity",
                  side_effect=_fake_velocity),
            patch("fraud_detection.api.routes.transaction.query_agent_velocity",
                  side_effect=_fake_velocity),
            patch("fraud_detection.api.routes.transaction.query_user_velocity",
                  side_effect=_fake_velocity),
            patch("fraud_detection.api.routes.transaction.score",
                  side_effect=_fake_score),
        ]
        for p in self._patches:
            p.start()

        self._client = TestClient(app, raise_server_exceptions=False)
        self._client.__enter__()
        app.state.app_state = self.app_state
        return self._client

    def __exit__(self, *args):
        self._client.__exit__(*args)
        for p in reversed(self._patches):
            p.stop()
