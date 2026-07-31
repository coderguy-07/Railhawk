"""
Cross-rail risk propagator.

On BLOCK decision → elevate risk on ALL rails for same user (aadhaar_hash).
On REVIEW decision → set WATCH level.
Called post-response (BackgroundTask) — does not block scoring.
"""
from __future__ import annotations

from typing import Optional

import structlog
from redis.asyncio import Redis

from fraud_detection.src.cross_rail.risk_store import set_risk

log = structlog.get_logger(__name__)


async def propagate_decision(
    redis: Redis,
    decision: str,           # "BLOCK" | "REVIEW" | "ALLOW"
    aadhaar_hash: Optional[str],
    triggered_rail: str,
    reason_code: str,
    txn_id: Optional[str] = None,
) -> None:
    """
    Propagate fraud decision to unified risk store.

    BLOCK → HIGH (blocks on all other rails for 24h)
    REVIEW → WATCH (elevates to REVIEW on other rails for 1h)
    ALLOW → no update (don't reset an existing HIGH/WATCH)
    """
    if not aadhaar_hash:
        return

    if decision == "BLOCK":
        await set_risk(
            redis, aadhaar_hash,
            risk_level="HIGH",
            triggered_rail=triggered_rail,
            reason_code=reason_code,
            txn_id=txn_id,
        )
        log.warning(
            "cross_rail_block_propagated",
            rail=triggered_rail,
            aadhaar_prefix=aadhaar_hash[:4] + "...",
        )

    elif decision == "REVIEW":
        # Only elevate to WATCH if not already at HIGH
        await set_risk(
            redis, aadhaar_hash,
            risk_level="WATCH",
            triggered_rail=triggered_rail,
            reason_code=reason_code,
            txn_id=txn_id,
        )
