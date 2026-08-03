"""Unit tests for /health/live and /health/ready endpoints."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from fraud_detection.api.main import app
from fraud_detection.src.inference.predictor import ModelRegistry


def _make_state(registry: ModelRegistry, redis_ok: bool = True):
    class FakeRedis:
        ping = AsyncMock(return_value=True) if redis_ok else AsyncMock(side_effect=Exception("timeout"))

    class State:
        pass

    state = State()
    state.registry = registry
    state.redis = FakeRedis()
    return state


def _full_registry() -> ModelRegistry:
    r = ModelRegistry()
    r.lgbm = MagicMock()
    r.lstm = MagicMock()
    r.autoencoder = MagicMock()
    r.meta = MagicMock()
    r.rules = MagicMock()
    r.rules.rule_count = 5
    return r


class TestLivenessEndpoint:
    def test_live_returns_200(self):
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry())
            resp = client.get("/health/live")
        assert resp.status_code == 200

    def test_live_returns_status_ok(self):
        """Response body must be {"status": "ok"} — not "alive"."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry())
            resp = client.get("/health/live")
        assert resp.json() == {"status": "ok"}

    def test_live_no_auth_required(self):
        """Liveness endpoint is excluded from auth middleware."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry())
            resp = client.get("/health/live")  # no Authorization header
        assert resp.status_code == 200


class TestReadinessEndpoint:
    def test_ready_returns_200_all_ok(self):
        """All models + Redis ok → 200."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry(), redis_ok=True)
            resp = client.get("/health/ready")
        assert resp.status_code == 200

    def test_ready_returns_status_ready(self):
        """All checks pass → {"status": "ready"}."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry(), redis_ok=True)
            resp = client.get("/health/ready")
        assert resp.json()["status"] == "ready"

    def test_ready_checks_dict_present(self):
        """Response includes 'checks' dict with all three keys."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry(), redis_ok=True)
            resp = client.get("/health/ready")
        checks = resp.json()["checks"]
        assert "models_loaded" in checks
        assert "rules_loaded" in checks
        assert "redis" in checks

    def test_ready_503_models_not_loaded(self):
        """Empty registry → 503 not_ready."""
        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.app_state = _make_state(ModelRegistry(), redis_ok=True)
            resp = client.get("/health/ready")
        assert resp.status_code == 503
        assert resp.json()["status"] == "not_ready"

    def test_ready_503_redis_down(self):
        """Redis ping fails → 503."""
        registry = _full_registry()

        class FakeRedisDown:
            ping = AsyncMock(side_effect=Exception("Connection refused"))

        class State:
            pass

        state = State()
        state.registry = registry
        state.redis = FakeRedisDown()

        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.app_state = state
            resp = client.get("/health/ready")
        assert resp.status_code == 503
        assert resp.json()["checks"]["redis"] is False

    def test_ready_503_no_rules(self):
        """Registry loaded but rules=None → rules_loaded=False → 503."""
        registry = _full_registry()
        registry.rules = None

        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.app_state = _make_state(registry, redis_ok=True)
            resp = client.get("/health/ready")
        assert resp.status_code == 503
        assert resp.json()["checks"]["rules_loaded"] is False

    def test_ready_no_auth_required(self):
        """Readiness endpoint excluded from auth middleware."""
        with TestClient(app, raise_server_exceptions=False) as client:
            app.state.app_state = _make_state(_full_registry(), redis_ok=True)
            resp = client.get("/health/ready")
        # Must NOT be 401 or 403
        assert resp.status_code in (200, 503)

    def test_models_loaded_true_when_all_set(self):
        """checks.models_loaded=True when all 5 models non-None."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry(), redis_ok=True)
            resp = client.get("/health/ready")
        assert resp.json()["checks"]["models_loaded"] is True

    def test_rules_loaded_true_when_rule_count_positive(self):
        """checks.rules_loaded=True when rules non-None and rule_count > 0."""
        with TestClient(app, raise_server_exceptions=True) as client:
            app.state.app_state = _make_state(_full_registry(), redis_ok=True)
            resp = client.get("/health/ready")
        assert resp.json()["checks"]["rules_loaded"] is True
