"""
Cross-rail unified risk store.

Redis key: user:{aadhaar_hash}:unified_risk
BLOCK anywhere → elevate risk on ALL rails for same user.

TTLs:
  HIGH (BLOCK on any rail): 24h
  WATCH (REVIEW on any rail): 1h
  NORMAL: 15min (decay to neutral if no new signals)
"""
from __future__ import annotations

from typing import Optional

import structlog
from redis.asyncio import Redis

log = structlog.get_logger(__name__)

RISK_LEVEL_TTL = {
    "HIGH":   86_400,   # 24h
    "WATCH":  3_600,    # 1h
    "NORMAL": 900,      # 15min
}

KEY_PATTERN = "user:{aadhaar_hash}:unified_risk"


def _key(aadhaar_hash: str) -> str:
    return KEY_PATTERN.format(aadhaar_hash=aadhaar_hash)


async def get_risk(redis: Redis, aadhaar_hash: str) -> dict:
    """Read unified cross-rail risk for a user. Returns neutral if absent."""
    raw = await redis.hgetall(_key(aadhaar_hash))
    if not raw:
        return {"risk_level": "NORMAL", "triggered_rail": None, "reason_code": None}
    return {
        k.decode() if isinstance(k, bytes) else k:
        v.decode() if isinstance(v, bytes) else v
        for k, v in raw.items()
    }


async def set_risk(
    redis: Redis,
    aadhaar_hash: str,
    risk_level: str,           # "HIGH" | "WATCH" | "NORMAL"
    triggered_rail: str,
    reason_code: str,
    txn_id: Optional[str] = None,
) -> None:
    """Update unified risk. Called after every BLOCK or REVIEW decision."""
    key = _key(aadhaar_hash)
    ttl = RISK_LEVEL_TTL.get(risk_level, 900)

    async with redis.pipeline(transaction=True) as pipe:
        pipe.hset(key, mapping={
            "risk_level": risk_level,
            "triggered_rail": triggered_rail,
            "reason_code": reason_code,
            "txn_id": txn_id or "",
        })
        pipe.expire(key, ttl)
        await pipe.execute()

    log.info("cross_rail_risk_updated",
             aadhaar_hash=aadhaar_hash[:8] + "...",
             risk_level=risk_level,
             rail=triggered_rail,
             ttl=ttl)
