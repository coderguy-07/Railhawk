"""
E2E tests for the fraud scoring API — require full docker-compose stack running.

Skipped automatically when API_BASE_URL is not set (see conftest.py).
Run with:
    docker-compose up -d
    API_BASE_URL=http://localhost:8000 pytest tests/e2e/ -v
"""
from __future__ import annotations

import hashlib
import time

import httpx
import pytest

from .conftest import AUTH_HEADER, BASE_URL

REQUIRED_RESPONSE_FIELDS = {
    "decision",
    "risk_score",
    "risk_score_int",
    "model_scores",
    "top_reasons",
    "latency_ms",
    "model_version",
    "confidence",
    "rail",
    "transaction_id",
}


def _sha256(v: str) -> str:
    return hashlib.sha256(v.encode()).hexdigest()


def _upi_payload(txn_id: str | None = None) -> dict:
    return {
        "transaction_id": txn_id or f"e2e_txn_{int(time.time() * 1000)}",
        "timestamp_utc": "2026-08-01T10:00:00Z",
        "rail": "upi",
        "channel": "upi_push",
        "amount_inr": "1500.00",
        "currency_code": "INR",
        "customer_id_hash": _sha256("e2e_customer_001"),
        "merchant_country": "IN",
        "vpa_sender_hash": _sha256("e2e_sender@upi"),
        "data_source": "synthetic",
    }


@pytest.fixture(scope="module")
def http_client() -> httpx.Client:
    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        yield client


# ── Health checks ─────────────────────────────────────────────────────────────

class TestE2EHealth:
    def test_liveness_returns_200(self, http_client: httpx.Client):
        resp = http_client.get("/health/live")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_readiness_returns_200(self, http_client: httpx.Client):
        resp = http_client.get("/health/ready")
        assert resp.status_code == 200, (
            f"Stack not fully ready: {resp.text} — "
            "ensure models are loaded before running E2E tests."
        )
        assert resp.json()["status"] == "ready"


# ── Score endpoint ────────────────────────────────────────────────────────────

class TestE2EScoreFlow:
    def test_valid_upi_returns_200(self, http_client: httpx.Client):
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 200, f"Unexpected status: {resp.text}"

    def test_response_has_all_required_fields(self, http_client: httpx.Client):
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
            headers=AUTH_HEADER,
        )
        body = resp.json()
        missing = REQUIRED_RESPONSE_FIELDS - set(body.keys())
        assert not missing, f"Missing response fields: {missing}"

    def test_decision_is_valid_value(self, http_client: httpx.Client):
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
            headers=AUTH_HEADER,
        )
        assert resp.json()["decision"] in ("ALLOW", "REVIEW", "BLOCK")

    def test_risk_score_in_0_to_1_range(self, http_client: httpx.Client):
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
            headers=AUTH_HEADER,
        )
        body = resp.json()
        assert 0.0 <= body["risk_score"] <= 1.0
        assert 0 <= body["risk_score_int"] <= 1000

    def test_latency_ms_field_present_and_numeric(self, http_client: httpx.Client):
        """Smoke check: latency_ms is present and a positive number (not SLA assertion)."""
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
            headers=AUTH_HEADER,
        )
        latency = resp.json().get("latency_ms")
        assert latency is not None
        assert isinstance(latency, (int, float))
        assert latency >= 0

    def test_rail_and_transaction_id_echoed(self, http_client: httpx.Client):
        payload = _upi_payload(txn_id="e2e_echo_test_001")
        resp = http_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        body = resp.json()
        assert body["rail"] == "upi"
        assert body["transaction_id"] == "e2e_echo_test_001"

    def test_model_scores_dict_present(self, http_client: httpx.Client):
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
            headers=AUTH_HEADER,
        )
        model_scores = resp.json().get("model_scores", {})
        assert isinstance(model_scores, dict)


# ── Validation errors ─────────────────────────────────────────────────────────

class TestE2EValidation:
    def test_invalid_rail_returns_422(self, http_client: httpx.Client):
        payload = _upi_payload()
        payload["rail"] = "ethereum"
        resp = http_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422

    def test_missing_auth_returns_401(self, http_client: httpx.Client):
        resp = http_client.post(
            "/v1/transaction/score",
            json=_upi_payload(),
        )
        assert resp.status_code == 401

    def test_missing_required_field_returns_422(self, http_client: httpx.Client):
        payload = _upi_payload()
        del payload["customer_id_hash"]
        resp = http_client.post(
            "/v1/transaction/score",
            json=payload,
            headers=AUTH_HEADER,
        )
        assert resp.status_code == 422
