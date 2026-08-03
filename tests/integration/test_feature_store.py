"""
Integration tests for the 3-tier FeatureStore.

Uses fakeredis[aioredis] — exercises real HGETALL, SISMEMBER, SADD, and
the fail-open timeout path. No trained models needed.
"""
from __future__ import annotations

import pytest

from fraud_detection.src.features.store import FeatureStore, Tier1Store


# ── FeatureStore.fetch ────────────────────────────────────────────────────────

class TestFeatureStoreFetch:
    async def test_fetch_returns_tuple_high_confidence(self, fake_redis):
        """fetch() on healthy Redis → (dict, 'HIGH')."""
        store = FeatureStore(redis=fake_redis)
        profiles, confidence = await store.fetch(customer_id="cust_fs_001")
        assert isinstance(profiles, dict)
        assert confidence == "HIGH"

    async def test_fetch_with_preloaded_tier2_profile(self, fake_redis):
        """Tier2 profile preloaded via HSET → fetch_profiles returns decoded values."""
        await fake_redis.hset(
            "user:cust_fs_002:profile",
            mapping={
                b"amount_avg_30d": b"5000.0",
                b"amount_std_30d": b"1200.0",
                b"txn_count_30d": b"42",
            },
        )
        store = FeatureStore(redis=fake_redis)
        profiles, confidence = await store.fetch(customer_id="cust_fs_002")
        assert confidence == "HIGH"
        # The profile dict should contain the customer data
        user_profile = profiles.get("user_profile", {})
        assert float(user_profile.get("amount_avg_30d", 0)) == pytest.approx(5000.0)

    async def test_fetch_empty_profile_returns_defaults(self, fake_redis):
        """No profile in Redis → returns default empty profile, still HIGH confidence."""
        store = FeatureStore(redis=fake_redis)
        profiles, confidence = await store.fetch(customer_id="cust_no_profile_999")
        assert confidence == "HIGH"
        assert isinstance(profiles, dict)

    async def test_fetch_timeout_returns_low_confidence(self, fake_redis, monkeypatch):
        """Feature store timeout → returns zero-velocity defaults + 'LOW' confidence."""
        import asyncio

        store = FeatureStore(redis=fake_redis, timeout_seconds=0.001)

        # Make the underlying Redis operations take longer than the timeout
        original_hgetall = fake_redis.hgetall

        async def slow_hgetall(*args, **kwargs):
            await asyncio.sleep(0.1)  # 100ms > 1ms timeout
            return await original_hgetall(*args, **kwargs)

        monkeypatch.setattr(fake_redis, "hgetall", slow_hgetall)

        profiles, confidence = await store.fetch(customer_id="cust_timeout_001")
        assert confidence == "LOW"


# ── Tier1Store.is_blocklisted ─────────────────────────────────────────────────

class TestBlocklistCheck:
    async def test_blocklisted_card_hash_returns_true(self, fake_redis):
        """SADD blocklist:card_hash <token> → is_blocklisted(card_hash=...) True."""
        card_token = "tok_blocked_card_abc123"
        await fake_redis.sadd("blocklist:card_hash", card_token.encode())

        tier1 = Tier1Store(redis=fake_redis)
        hits = await tier1.is_blocklisted(card_hash=card_token)
        assert hits["card"] is True

    async def test_non_blocklisted_entity_returns_false(self, fake_redis):
        """Entity not in blocklist → all False."""
        tier1 = Tier1Store(redis=fake_redis)
        hits = await tier1.is_blocklisted(card_hash="tok_clean_card_xyz")
        assert hits["card"] is False

    async def test_blocklisted_merchant_detected(self, fake_redis):
        """SADD blocklist:merchant_id <id> → is_blocklisted(merchant_id=...) True."""
        await fake_redis.sadd("blocklist:merchant_id", b"merchant_evil_001")

        tier1 = Tier1Store(redis=fake_redis)
        hits = await tier1.is_blocklisted(merchant_id="merchant_evil_001")
        assert hits["merchant"] is True

    async def test_multiple_entities_checked_independently(self, fake_redis):
        """Card blocked, merchant not blocked → card True, merchant False."""
        await fake_redis.sadd("blocklist:card_hash", b"tok_blocked_only")

        tier1 = Tier1Store(redis=fake_redis)
        hits = await tier1.is_blocklisted(
            card_hash="tok_blocked_only",
            merchant_id="merchant_clean",
        )
        assert hits["card"] is True
        assert hits["merchant"] is False

    async def test_no_entities_passed_all_false(self, fake_redis):
        """is_blocklisted() with no entities → all False."""
        tier1 = Tier1Store(redis=fake_redis)
        hits = await tier1.is_blocklisted()
        assert all(v is False for v in hits.values())
