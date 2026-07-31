"""
Cross-entity pair features.

Pairs catch collusion patterns invisible to single-entity models:
- card + agent: same card at multiple agents → agent network fraud
- device + aadhaar: one device used for many Aadhaar → fingerprint farm
- agent + beneficiary: agent funnelling DMT to same beneficiary network

Key schema (Tier 2, batch-computed nightly):
  card:{card_id}:agent:{agent_id}:pair_risk     HASH  TTL=25h
  device:{device_id}:aadhaar:{aadhaar}:pair_risk HASH  TTL=25h
  agent:{agent_id}:bene:{bene_id}:pair_risk     HASH  TTL=25h

Fields per key: txn_count, fraud_count, last_seen_ts, risk_score (0-1)
"""
from __future__ import annotations

from typing import Optional

import structlog
from redis.asyncio import Redis

log = structlog.get_logger(__name__)

PAIR_TTL = 25 * 3_600  # 25h — refreshed by nightly batch


# ── Key builders ──────────────────────────────────────────────────────────────

def _card_agent_key(card_id: str, agent_id: str) -> str:
    return f"card:{card_id}:agent:{agent_id}:pair_risk"

def _device_aadhaar_key(device_id: str, aadhaar_last4: str) -> str:
    return f"device:{device_id}:aadhaar:{aadhaar_last4}:pair_risk"

def _agent_bene_key(agent_id: str, bene_id: str) -> str:
    return f"agent:{agent_id}:bene:{bene_id}:pair_risk"


# ── Read (hot path) ───────────────────────────────────────────────────────────

async def fetch_pair_features(
    redis: Redis,
    card_id: Optional[str] = None,
    agent_id: Optional[str] = None,
    device_id: Optional[str] = None,
    aadhaar_last4: Optional[str] = None,
    bene_id: Optional[str] = None,
) -> dict[str, float]:
    """
    Fetch all relevant pair features in one PIPELINE call.
    Returns flat dict of feature_name → float value.
    """
    key_map: dict[str, str] = {}

    if card_id and agent_id:
        key_map["card_agent"] = _card_agent_key(card_id, agent_id)
    if device_id and aadhaar_last4:
        key_map["device_aadhaar"] = _device_aadhaar_key(device_id, aadhaar_last4)
    if agent_id and bene_id:
        key_map["agent_bene"] = _agent_bene_key(agent_id, bene_id)

    if not key_map:
        return {}

    async with redis.pipeline(transaction=False) as pipe:
        for key in key_map.values():
            pipe.hgetall(key)
        raw_results = await pipe.execute()

    features: dict[str, float] = {}
    for (pair_name, _), raw in zip(key_map.items(), raw_results):
        if raw:
            decoded = {
                (k.decode() if isinstance(k, bytes) else k):
                (v.decode() if isinstance(v, bytes) else v)
                for k, v in raw.items()
            }
            features[f"pair_{pair_name}_txn_count"] = float(decoded.get("txn_count", 0))
            features[f"pair_{pair_name}_fraud_count"] = float(decoded.get("fraud_count", 0))
            features[f"pair_{pair_name}_risk_score"] = float(decoded.get("risk_score", 0.0))
        else:
            # Unseen pair → cold start (not suspicious on its own)
            features[f"pair_{pair_name}_txn_count"] = 0.0
            features[f"pair_{pair_name}_fraud_count"] = 0.0
            features[f"pair_{pair_name}_risk_score"] = 0.0

    return features


# ── Write (batch job — runs nightly, NOT in hot path) ────────────────────────

async def update_pair(
    redis: Redis,
    pair_type: str,  # "card_agent" | "device_aadhaar" | "agent_bene"
    key: str,
    is_fraud: bool,
    risk_score: float,
) -> None:
    """Upsert pair stats. Called from nightly batch job, not inference."""
    async with redis.pipeline(transaction=False) as pipe:
        pipe.hincrby(key, "txn_count", 1)
        if is_fraud:
            pipe.hincrby(key, "fraud_count", 1)
        pipe.hset(key, "risk_score", str(round(risk_score, 4)))
        pipe.expire(key, PAIR_TTL)
        await pipe.execute()
