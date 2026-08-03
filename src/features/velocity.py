"""
Velocity feature computation — 14-window sliding windows via Redis ZSET.

Windows: 30s, 1m, 5m, 15m, 30m, 1h, 2h, 4h, 8h, 12h, 24h, 48h, 7d, 30d

Design:
- Each event stored as ZADD key score=epoch_ms member="{epoch_ms}:{amount_cents}"
- Range query: ZRANGEBYSCORE key (now - window_ms) +inf
- HyperLogLog for unique counts (unique_merchants, unique_customers)
- TTL = max_window + 1h grace (30d + 1h)
- Single PIPELINE call per entity type for all windows (~8ms)
"""
from __future__ import annotations

import time
import uuid
from typing import Optional

import structlog
from redis.asyncio import Redis

log = structlog.get_logger(__name__)

# ── Window definitions ─────────────────────────────────────────────────────────
WINDOWS: dict[str, int] = {
    "30s":  30,
    "1m":   60,
    "5m":   300,
    "15m":  900,
    "30m":  1_800,
    "1h":   3_600,
    "2h":   7_200,
    "4h":   14_400,
    "8h":   28_800,
    "12h":  43_200,
    "24h":  86_400,
    "48h":  172_800,
    "7d":   604_800,
    "30d":  2_592_000,
}

MAX_TTL = WINDOWS["30d"] + 3_600  # 30d + 1h grace

# HLL windows (cardinality — fewer windows to save memory)
HLL_WINDOWS = ["1h", "4h", "24h", "48h", "7d", "30d"]


# ── Key builders ──────────────────────────────────────────────────────────────

def _card_txn_key(card_id: str) -> str:
    return f"card:{card_id}:txn_events"

def _card_amount_key(card_id: str) -> str:
    return f"card:{card_id}:amount_events"

def _card_hll_merchants_key(card_id: str, window: str) -> str:
    return f"card:{card_id}:merchants:{window}"

def _user_txn_key(user_id: str) -> str:
    return f"user:{user_id}:txn_events"

def _user_amount_key(user_id: str) -> str:
    return f"user:{user_id}:amount_events"

def _agent_txn_key(agent_id: str) -> str:
    return f"agent:{agent_id}:txn_events"

def _agent_customers_hll_key(agent_id: str, window: str) -> str:
    return f"agent:{agent_id}:customers:{window}"


# ── Increment (called post-decision, async fire-and-forget) ───────────────────

async def increment_card(
    redis: Redis,
    card_id: str,
    amount_inr: float,
    merchant_id: Optional[str],
    now_epoch: Optional[float] = None,
) -> None:
    """Record card transaction event in Redis ZSETs."""
    now = now_epoch or time.time()
    now_ms = int(now * 1000)
    amount_cents = int(amount_inr * 100)

    async with redis.pipeline(transaction=False) as pipe:
        txn_key = _card_txn_key(card_id)
        amt_key = _card_amount_key(card_id)

        # Store event: score=epoch_ms, member="{epoch_ms}:{uuid}" — uuid prevents same-ms collision
        pipe.zadd(txn_key, {f"{now_ms}:{uuid.uuid4().hex[:8]}": now_ms})
        pipe.expire(txn_key, MAX_TTL)
        pipe.zadd(amt_key, {f"{now_ms}:{amount_cents}": now_ms})
        pipe.expire(amt_key, MAX_TTL)

        # HLL for unique merchants
        if merchant_id:
            for window in HLL_WINDOWS:
                hll_key = _card_hll_merchants_key(card_id, window)
                pipe.pfadd(hll_key, merchant_id)
                pipe.expire(hll_key, WINDOWS[window] + 3_600)

        await pipe.execute()


async def increment_user(
    redis: Redis,
    user_id: str,
    amount_inr: float,
    now_epoch: Optional[float] = None,
) -> None:
    now = now_epoch or time.time()
    now_ms = int(now * 1000)
    amount_cents = int(amount_inr * 100)

    async with redis.pipeline(transaction=False) as pipe:
        txn_key = _user_txn_key(user_id)
        amt_key = _user_amount_key(user_id)
        pipe.zadd(txn_key, {f"{now_ms}:{uuid.uuid4().hex[:8]}": now_ms})
        pipe.expire(txn_key, MAX_TTL)
        pipe.zadd(amt_key, {f"{now_ms}:{amount_cents}": now_ms})
        pipe.expire(amt_key, MAX_TTL)
        await pipe.execute()


async def increment_agent(
    redis: Redis,
    agent_id: str,
    customer_id: str,
    now_epoch: Optional[float] = None,
) -> None:
    now = now_epoch or time.time()
    now_ms = int(now * 1000)

    async with redis.pipeline(transaction=False) as pipe:
        txn_key = _agent_txn_key(agent_id)
        pipe.zadd(txn_key, {f"{now_ms}:{uuid.uuid4().hex[:8]}": now_ms})
        pipe.expire(txn_key, MAX_TTL)
        for window in ["1h", "4h", "24h"]:
            hll_key = _agent_customers_hll_key(agent_id, window)
            pipe.pfadd(hll_key, customer_id)
            pipe.expire(hll_key, WINDOWS[window] + 3_600)
        await pipe.execute()


# ── Query (called in hot path — one PIPELINE call) ────────────────────────────

async def query_card_velocity(
    redis: Redis,
    card_id: str,
    now_epoch: Optional[float] = None,
    windows: Optional[list[str]] = None,
) -> dict[str, float]:
    """
    Fetch card velocity features for specified windows.
    Returns dict of feature_name → value.
    Single PIPELINE call for all windows.
    """
    now = now_epoch or time.time()
    now_ms = int(now * 1000)
    target_windows = windows or list(WINDOWS.keys())

    txn_key = _card_txn_key(card_id)
    amt_key = _card_amount_key(card_id)

    # Collect all commands in one PIPELINE
    async with redis.pipeline(transaction=False) as pipe:
        for w in target_windows:
            cutoff_ms = now_ms - WINDOWS[w] * 1000
            pipe.zcount(txn_key, cutoff_ms, "+inf")  # txn count

        for w in ["1h", "24h"]:
            if w in target_windows:
                cutoff_ms = now_ms - WINDOWS[w] * 1000
                # Fetch raw members for sum/max computation
                pipe.zrangebyscore(amt_key, cutoff_ms, "+inf")

        for w in HLL_WINDOWS:
            if w in target_windows:
                pipe.pfcount(_card_hll_merchants_key(card_id, w))

        results = await pipe.execute()

    features: dict[str, float] = {}
    idx = 0

    # txn counts
    for w in target_windows:
        features[f"card_txn_count_{w}"] = float(results[idx] or 0)
        idx += 1

    # amount sum/max for 1h + 24h
    for w in ["1h", "24h"]:
        if w in target_windows:
            amounts = _parse_amount_members(results[idx] or [])
            idx += 1
            features[f"card_amount_sum_{w}"] = sum(amounts) if amounts else 0.0
            features[f"card_amount_max_{w}"] = max(amounts) if amounts else 0.0
            features[f"card_amount_std_{w}"] = float(_std(amounts)) if len(amounts) > 1 else 0.0

    # unique merchant HLL counts
    for w in HLL_WINDOWS:
        if w in target_windows:
            features[f"card_unique_merchants_{w}"] = float(results[idx] or 0)
            idx += 1

    return features


async def query_user_velocity(
    redis: Redis,
    user_id: str,
    now_epoch: Optional[float] = None,
    windows: Optional[list[str]] = None,
) -> dict[str, float]:
    now = now_epoch or time.time()
    now_ms = int(now * 1000)
    target_windows = windows or ["1h", "4h", "24h", "48h", "7d"]

    txn_key = _user_txn_key(user_id)
    amt_key = _user_amount_key(user_id)

    async with redis.pipeline(transaction=False) as pipe:
        for w in target_windows:
            cutoff_ms = now_ms - WINDOWS[w] * 1000
            pipe.zcount(txn_key, cutoff_ms, "+inf")
        for w in ["1h", "24h"]:
            if w in target_windows:
                cutoff_ms = now_ms - WINDOWS[w] * 1000
                pipe.zrangebyscore(amt_key, cutoff_ms, "+inf")
        results = await pipe.execute()

    features: dict[str, float] = {}
    idx = 0
    for w in target_windows:
        features[f"user_txn_count_{w}"] = float(results[idx] or 0)
        idx += 1

    for w in ["1h", "24h"]:
        if w in target_windows:
            amounts = _parse_amount_members(results[idx] or [])
            idx += 1
            features[f"user_amount_sum_{w}"] = sum(amounts) if amounts else 0.0
            features[f"user_amount_max_{w}"] = max(amounts) if amounts else 0.0

    return features


async def query_agent_velocity(
    redis: Redis,
    agent_id: str,
    now_epoch: Optional[float] = None,
) -> dict[str, float]:
    now = now_epoch or time.time()
    now_ms = int(now * 1000)
    target_windows = ["30m", "1h", "4h", "24h"]

    txn_key = _agent_txn_key(agent_id)

    async with redis.pipeline(transaction=False) as pipe:
        for w in target_windows:
            cutoff_ms = now_ms - WINDOWS[w] * 1000
            pipe.zcount(txn_key, cutoff_ms, "+inf")
        for w in ["1h", "4h", "24h"]:
            pipe.pfcount(_agent_customers_hll_key(agent_id, w))
        results = await pipe.execute()

    features: dict[str, float] = {}
    idx = 0
    for w in target_windows:
        features[f"agent_txn_count_{w}"] = float(results[idx] or 0)
        idx += 1
    for w in ["1h", "4h", "24h"]:
        features[f"agent_unique_customers_{w}"] = float(results[idx] or 0)
        idx += 1

    return features


# ── Utility ───────────────────────────────────────────────────────────────────

def _parse_amount_members(raw_members: list) -> list[float]:
    """Decode ZADD member bytes → amount_inr float list. Member format: '{epoch_ms}:{amount_cents}'."""
    amounts = []
    for m in raw_members:
        m_str = m.decode() if isinstance(m, bytes) else m
        parts = m_str.split(":")
        if len(parts) >= 2:
            try:
                amounts.append(int(parts[1]) / 100.0)
            except (ValueError, IndexError):
                pass
    return amounts


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    n = len(values)
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    return variance ** 0.5
