"""
Integration tests for Redis-backed sliding-window velocity counters.

Uses fakeredis[aioredis] — correct ZSET/PFADD/PFCOUNT semantics, no Docker needed.
Tests the actual query math: ZRANGEBYSCORE window slicing, HLL cardinality.
"""
from __future__ import annotations

import time

import pytest

from fraud_detection.src.features.velocity import (
    increment_agent,
    increment_card,
    increment_user,
    query_agent_velocity,
    query_card_velocity,
    query_user_velocity,
)


class TestCardVelocityIncrement:
    async def test_single_increment_registers_in_1h_window(self, fake_redis):
        """1 increment → card_txn_count_1h == 1.0."""
        await increment_card(fake_redis, "card_iv_001", amount_inr=1000.0)
        vel = await query_card_velocity(fake_redis, "card_iv_001")
        assert vel["card_txn_count_1h"] == 1.0

    async def test_five_increments_counted_correctly(self, fake_redis):
        """5 rapid increments on same card → card_txn_count_1h == 5.0."""
        for _ in range(5):
            await increment_card(fake_redis, "card_iv_rapid", amount_inr=200.0)
        vel = await query_card_velocity(fake_redis, "card_iv_rapid", windows=["1h"])
        assert vel["card_txn_count_1h"] == 5.0

    async def test_old_event_excluded_from_1h_window(self, fake_redis):
        """Event at now−7200s (2 hours ago) is outside 1h window → count 0."""
        old_epoch = time.time() - 7200.0
        await increment_card(fake_redis, "card_iv_old", amount_inr=500.0, now_epoch=old_epoch)
        vel = await query_card_velocity(fake_redis, "card_iv_old", windows=["1h"])
        assert vel["card_txn_count_1h"] == 0.0

    async def test_old_event_visible_in_4h_window(self, fake_redis):
        """Event at now−7200s (2h ago) is inside 4h window → count > 0."""
        old_epoch = time.time() - 7200.0
        await increment_card(fake_redis, "card_iv_4h", amount_inr=500.0, now_epoch=old_epoch)
        vel = await query_card_velocity(fake_redis, "card_iv_4h", windows=["1h", "4h"])
        assert vel["card_txn_count_1h"] == 0.0
        assert vel["card_txn_count_4h"] == 1.0

    async def test_hll_unique_merchants_increments(self, fake_redis):
        """PFADD merchant to HLL → card_unique_merchants_1h > 0."""
        await increment_card(
            fake_redis, "card_iv_hll", amount_inr=300.0, merchant_id="merch_alpha"
        )
        vel = await query_card_velocity(fake_redis, "card_iv_hll")
        assert vel.get("card_unique_merchants_1h", 0) > 0

    async def test_two_distinct_merchants_both_counted(self, fake_redis):
        """Two distinct merchants → HLL unique count ≥ 2."""
        await increment_card(fake_redis, "card_iv_2m", amount_inr=100.0, merchant_id="merch_A")
        await increment_card(fake_redis, "card_iv_2m", amount_inr=100.0, merchant_id="merch_B")
        vel = await query_card_velocity(fake_redis, "card_iv_2m")
        assert vel.get("card_unique_merchants_1h", 0) >= 2

    async def test_same_merchant_not_double_counted(self, fake_redis):
        """Same merchant twice → HLL unique count == 1 (within error margin)."""
        await increment_card(fake_redis, "card_iv_dup", amount_inr=100.0, merchant_id="merch_same")
        await increment_card(fake_redis, "card_iv_dup", amount_inr=100.0, merchant_id="merch_same")
        vel = await query_card_velocity(fake_redis, "card_iv_dup")
        assert vel.get("card_unique_merchants_1h", 0) == 1.0

    async def test_amount_sum_accumulated(self, fake_redis):
        """Two increments with known amounts → amount_sum_1h == their sum (within rounding)."""
        await increment_card(fake_redis, "card_iv_amt", amount_inr=1000.0)
        await increment_card(fake_redis, "card_iv_amt", amount_inr=2000.0)
        vel = await query_card_velocity(fake_redis, "card_iv_amt", windows=["1h"])
        assert vel.get("card_amount_sum_1h", 0) == pytest.approx(3000.0, rel=0.01)


class TestAgentVelocityIncrement:
    async def test_single_increment_registers(self, fake_redis):
        """1 agent increment → agent_txn_count_1h == 1.0."""
        await increment_agent(fake_redis, "agent_av_001", customer_id="cust_001")
        vel = await query_agent_velocity(fake_redis, "agent_av_001")
        assert vel.get("agent_txn_count_1h", 0) == 1.0

    async def test_multiple_customers_counted(self, fake_redis):
        """3 distinct customers → agent_unique_customers_1h ≥ 3."""
        for i in range(3):
            await increment_agent(fake_redis, "agent_av_multi", customer_id=f"cust_{i:03d}")
        vel = await query_agent_velocity(fake_redis, "agent_av_multi")
        assert vel.get("agent_unique_customers_1h", 0) >= 3

    async def test_agent_old_event_outside_1h(self, fake_redis):
        """Agent event 2 hours ago → agent_txn_count_1h == 0."""
        old_epoch = time.time() - 7200.0
        await increment_agent(
            fake_redis, "agent_av_old", customer_id="cust_x", now_epoch=old_epoch
        )
        vel = await query_agent_velocity(fake_redis, "agent_av_old")
        assert vel.get("agent_txn_count_1h", 0) == 0.0


class TestUserVelocityIncrement:
    async def test_user_increment_registers(self, fake_redis):
        """1 user increment → user_txn_count_1h == 1.0."""
        await increment_user(fake_redis, "user_uv_001", amount_inr=500.0)
        vel = await query_user_velocity(fake_redis, "user_uv_001")
        assert vel.get("user_txn_count_1h", 0) == 1.0

    async def test_different_cards_independent(self, fake_redis):
        """Two different cards don't share velocity state."""
        await increment_card(fake_redis, "card_iso_A", amount_inr=100.0)
        vel_b = await query_card_velocity(fake_redis, "card_iso_B", windows=["1h"])
        assert vel_b["card_txn_count_1h"] == 0.0
