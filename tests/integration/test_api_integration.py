"""
Integration tests for the scoring API.

Uses real FeatureStore (fakeredis) + mocked model registry + HTTPX async client.
Tests: auth, registry readiness, blocklist flow, confidence propagation.
build_features_online is patched to a minimal dict (see conftest.app_client).
"""
from __future__ import annotations

import hashlib
from unittest.mock import AsyncMock, patch

import pytest

from fraud_detection.api.main import app
from fraud_detection.src.inference.predictor import ModelRegistry

from .conftest import AUTH_HEADER, CUSTOMER_HASH, _valid_upi_payload


# ── Health endpoints ──────────────────────────────────────────────────────────

class TestHealthEndpoints:
    async def test_liveness_returns_200(self, app_client):
        resp = await app_client.get("/health/live")
        assert resp.status_code == 200

    async def test_liveness_body_is_ok(self, app_client):
        resp = await app_client.get("/health/live")
        assert resp.json() == {"status": "ok"}

    async def test_readiness_returns_200_all_green(self, app_client):
        resp = await app_client.get("/health/ready")
        assert resp.status_code == 200

    async def test_readiness_body_status_ready(self, app_client):
        resp = await app_client.get("/health/ready")
        assert resp.json()["status"] == "ready"


# ── Auth middleware ───────────────────────────────────────────────────────────

class TestAuthMiddleware:
    async def test_missing_auth_header_returns_401(self, app_client):
        """No Authorization header → 401."""
        resp = await app_client.post(
            "/v1/transaction/score",
            json=_valid_upi_payload(),
        )
        assert resp.status_code == 401

    async def test_wrong_token_returns_401(self, app_client):
        """Bad token → 401."""
        resp = await app_client.post(
            "/v1/transaction/score",
            json=_valid_upi_payload(),
            headers={"Authorization": "Bearer not_a_valid_key"},
        )
        assert resp.status_code == 401

    async def test_valid_token_returns_200(self, app_client):
        """Correct Bearer token → 200."""
        resp = await app_client.post(
            "/v1/transaction/score",
            json=_valid_upi_payload(),
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200


# ── Registry readiness gate ───────────────────────────────────────────────────

class TestRegistryReadinessGate:
    async def test_empty_registry_returns_503(self, fake_redis):
        """Empty ModelRegistry → 503 with 'Models not yet loaded'."""
        from fraud_detection.src.features.store import FeatureStore

        empty_registry = ModelRegistry()

        class FakeMaxMind:
            async def get_ip_risk(self, ip_hash: str) -> dict:
                return {}

        class AppState:
            pass

        state = AppState()
        state.registry = empty_registry
        state.redis = fake_redis
        state.feature_store = FeatureStore(redis=fake_redis)
        state.maxmind = FakeMaxMind()

        app.state.app_state = state

        from httpx import ASGITransport, AsyncClient
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )
        assert resp.status_code == 503
        assert "Models not yet loaded" in resp.json()["detail"]


# ── Score endpoint — normal flow ──────────────────────────────────────────────

class TestScoreEndpointNormalFlow:
    async def test_valid_upi_returns_200(self, app_client):
        resp = await app_client.post(
            "/v1/transaction/score",
            json=_valid_upi_payload(),
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200

    async def test_response_contains_decision(self, app_client):
        resp = await app_client.post(
            "/v1/transaction/score",
            json=_valid_upi_payload(),
            headers=AUTH_HEADER,
        )
        assert "decision" in resp.json()
        assert resp.json()["decision"] in ("ALLOW", "REVIEW", "BLOCK")

    async def test_response_contains_rail_and_txn_id(self, app_client):
        payload = _valid_upi_payload()
        resp = await app_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        body = resp.json()
        assert body["rail"] == "upi"
        assert body["transaction_id"] == payload["transaction_id"]

    async def test_invalid_rail_returns_422(self, app_client):
        payload = _valid_upi_payload()
        payload["rail"] = "crypto"
        resp = await app_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422

    async def test_missing_required_field_returns_422(self, app_client):
        payload = _valid_upi_payload()
        del payload["transaction_id"]
        resp = await app_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422


# ── Blocklist integration ─────────────────────────────────────────────────────

class TestBlocklistFlow:
    async def test_blocklisted_card_token_returns_block_decision(self, app_client, fake_redis):
        """
        SADD blocklist:card_hash <token> in fakeredis →
        route checks is_blocklisted() → rules engine HARD_BLOCK → decision BLOCK.
        """
        card_token = hashlib.sha256(b"blocked_card_integ").hexdigest()
        await fake_redis.sadd("blocklist:card_hash", card_token.encode())

        payload = _valid_upi_payload()
        payload["card_token"] = card_token
        payload["transaction_id"] = "txn_bl_integ_001"

        resp = await app_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        assert resp.json()["decision"] == "BLOCK"

    async def test_non_blocklisted_card_not_blocked(self, app_client, fake_redis):
        """Card not in blocklist → decision is not BLOCK due to blocklist."""
        payload = _valid_upi_payload()
        payload["card_token"] = hashlib.sha256(b"clean_card_integ").hexdigest()
        payload["transaction_id"] = "txn_clean_integ_001"

        resp = await app_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200
        # May be ALLOW or REVIEW from meta, but NOT from blocklist
        assert resp.json()["decision"] in ("ALLOW", "REVIEW")


# ── Redis fail-open ───────────────────────────────────────────────────────────

class TestRedisFailOpen:
    async def test_feature_store_timeout_returns_200_low_confidence(
        self, app_client, monkeypatch
    ):
        """
        Feature store fails internally (Redis slow/down) →
        FeatureStore catches error → returns LOW confidence →
        route returns 200 with confidence='LOW'.
        """
        # Simulate FeatureStore returning LOW confidence (internal Redis error caught)
        async def _failing_fetch(**kwargs):
            return {}, "LOW"

        monkeypatch.setattr(
            app.state.app_state.feature_store, "fetch", _failing_fetch
        )
        # Also patch velocity functions that use redis directly
        with patch(
            "fraud_detection.api.routes.transaction.query_card_velocity",
            new=AsyncMock(return_value={}),
        ), patch(
            "fraud_detection.api.routes.transaction.query_agent_velocity",
            new=AsyncMock(return_value={}),
        ):
            resp = await app_client.post(
                "/v1/transaction/score",
                json=_valid_upi_payload(),
                headers=AUTH_HEADER,
            )

        assert resp.status_code == 200
        assert resp.json()["confidence"] == "LOW"
