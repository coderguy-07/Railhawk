"""Unit tests for SHAP write pipeline — _write_shap_record, audit_id linkage, dead-letter."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog.testing

from fraud_detection.api.routes.transaction import (
    _store_audit_and_shap,
    _write_shap_record,
)

_SAMPLE_RESULT = {
    "decision": "ALLOW",
    "risk_score": 0.08,
    "risk_score_int": 80,
    "model_scores": {"lightgbm": 0.15, "lstm": 0.10, "autoencoder": 0.05},
    "rules_triggered": [],
    "top_reasons": [{"feature": "amount_inr", "shap_value": 0.1, "direction": "increases_risk"}],
    "latency_ms": 25.0,
    "model_version": "v0.5",
    "confidence": "HIGH",
}


class TestWriteShapRecord:
    async def test_skips_when_pool_is_none(self):
        """No pg_pool → returns immediately, no error."""
        await _write_shap_record(
            pg_pool=None,
            txn_id="txn_001",
            audit_id="uuid-abc",
            result=_SAMPLE_RESULT.copy(),
            model_version="v0.5",
        )

    async def test_skips_when_audit_id_is_none(self):
        """No audit_id (audit write failed) → SHAP write skipped, no error."""
        mock_pool = MagicMock()
        await _write_shap_record(
            pg_pool=mock_pool,
            txn_id="txn_001",
            audit_id=None,
            result=_SAMPLE_RESULT.copy(),
            model_version="v0.5",
        )
        mock_pool.acquire.assert_not_called()

    async def test_inserts_shap_and_flips_flag(self):
        """Verify both INSERT + UPDATE executed with correct audit_id."""
        conn = AsyncMock()
        conn.execute = AsyncMock()

        pool = MagicMock()
        pool.acquire = MagicMock(return_value=AsyncMock(__aenter__=AsyncMock(return_value=conn),
                                                        __aexit__=AsyncMock(return_value=False)))

        audit_id = "test-uuid-1234"
        await _write_shap_record(
            pg_pool=pool,
            txn_id="txn_001",
            audit_id=audit_id,
            result=_SAMPLE_RESULT.copy(),
            model_version="v0.5",
        )

        assert conn.execute.call_count == 2
        # Second call should be the shap_stored flag flip
        flag_flip_call = conn.execute.call_args_list[1]
        assert "shap_stored" in flag_flip_call.args[0]
        assert flag_flip_call.args[1] == audit_id


class TestShapDeadLetter:
    async def test_shap_failure_logs_dead_letter_not_raises(self):
        """_write_shap_record failure after retries → shap_dead_letter log, no exception."""
        with structlog.testing.capture_logs() as cap_logs:
            with patch(
                "fraud_detection.api.routes.transaction._write_shap_record",
                side_effect=ConnectionError("Postgres down"),
            ):
                await _store_audit_and_shap(
                    txn_id="txn_shap_fail_001",
                    result=_SAMPLE_RESULT.copy(),
                    customer_id_hash="a" * 64,
                    model_version="v0.5",
                )

        shap_dead_letters = [e for e in cap_logs if e.get("event") == "shap_dead_letter"]
        assert len(shap_dead_letters) == 1
        assert shap_dead_letters[0]["txn_id"] == "txn_shap_fail_001"

    async def test_shap_failure_does_not_prevent_velocity_write(self):
        """SHAP failure must not block velocity counters from firing."""
        increment_card_calls = []
        increment_user_calls = []

        async def _fake_increment_card(redis, card_id, amount, merchant_id):
            increment_card_calls.append(card_id)

        async def _fake_increment_user(redis, customer_id, amount):
            increment_user_calls.append(customer_id)

        with patch("fraud_detection.api.routes.transaction._write_shap_record",
                   side_effect=ConnectionError("Postgres down")):
            with patch("fraud_detection.api.routes.transaction.increment_card",
                       side_effect=_fake_increment_card):
                with patch("fraud_detection.api.routes.transaction.increment_user",
                           side_effect=_fake_increment_user):
                    with patch("fraud_detection.api.routes.transaction.increment_agent",
                               new_callable=AsyncMock):
                        await _store_audit_and_shap(
                            txn_id="txn_vel_001",
                            result=_SAMPLE_RESULT.copy(),
                            customer_id_hash="b" * 64,
                            model_version="v0.5",
                            redis=MagicMock(),
                            card_id="card_001",
                            req_data={"amount_inr": 500.0, "merchant_id": "m_001"},
                        )

        assert len(increment_user_calls) == 1


class TestVelocityAllThreeWritten:
    async def test_increment_card_agent_user_all_called(self):
        """All three velocity counters called when card_id and agent_id present."""
        calls = {"card": [], "agent": [], "user": []}

        async def _fake_card(redis, card_id, amount, merchant_id):
            calls["card"].append(card_id)

        async def _fake_agent(redis, agent_id, customer_id):
            calls["agent"].append(agent_id)

        async def _fake_user(redis, customer_id, amount):
            calls["user"].append(customer_id)

        with patch("fraud_detection.api.routes.transaction._write_audit_record",
                   new_callable=AsyncMock, return_value="uuid-audit"):
            with patch("fraud_detection.api.routes.transaction._write_shap_record",
                       new_callable=AsyncMock):
                with patch("fraud_detection.api.routes.transaction.increment_card",
                           side_effect=_fake_card):
                    with patch("fraud_detection.api.routes.transaction.increment_agent",
                               side_effect=_fake_agent):
                        with patch("fraud_detection.api.routes.transaction.increment_user",
                                   side_effect=_fake_user):
                            await _store_audit_and_shap(
                                txn_id="txn_vel_all",
                                result=_SAMPLE_RESULT.copy(),
                                customer_id_hash="c" * 64,
                                model_version="v0.5",
                                redis=MagicMock(),
                                card_id="card_abc",
                                agent_id="agent_xyz",
                                req_data={"amount_inr": 1000.0, "merchant_id": "m_002"},
                            )

        assert len(calls["card"]) == 1
        assert len(calls["agent"]) == 1
        assert len(calls["user"]) == 1
