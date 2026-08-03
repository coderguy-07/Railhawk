"""
DMT beneficiary risk features — mule account detection.

Key signals:
- beneficiary_account_age_days: new accounts are higher risk
- beneficiary_n_senders_24h: mule receives from many distinct senders
- beneficiary_withdrawal_speed_mins: mule withdraws < 20min after receipt
- is_new_beneficiary_for_sender: first-time pairing elevates risk
- cascading_depth: layering depth A→B→C

Redis key: beneficiary:{bene_id}:profile (HASH, TTL 24h, batch-updated daily)
"""
from __future__ import annotations

from typing import Any

import structlog

from fraud_detection.src.models.dmt_mule_detector import (
    _MULE_ACCOUNT_AGE_DAYS,
    _MULE_N_SENDERS,
    _MULE_WITHDRAWAL_SPEED_MINS,
)

log = structlog.get_logger(__name__)


def extract_beneficiary_features(
    bene_profile: dict[str, Any],
    sender_id: str | None = None,
    transfer_amount_inr: float = 0.0,
) -> dict[str, float]:
    """
    Extract DMT beneficiary risk features from Tier-2 Redis profile.

    Args:
        bene_profile: HGETALL result from beneficiary:{bene_id}:profile
        sender_id: hashed sender account ID (for new-beneficiary flag)
        transfer_amount_inr: transaction amount for mule velocity checks
    """
    def _f(key: str, default: float = 0.0) -> float:
        raw = bene_profile.get(key)
        if raw is None:
            return default
        try:
            return float(raw)
        except (ValueError, TypeError):
            return default

    account_age_days = _f("account_age_days")
    n_senders_24h = _f("n_senders_24h")
    n_senders_7d = _f("n_senders_7d")
    withdrawal_speed_mins = _f("withdrawal_speed_mins", default=999.0)
    total_inflow_24h = _f("total_inflow_24h")
    cascading_depth = _f("cascading_depth", default=1.0)
    known_senders = bene_profile.get("known_sender_ids", "")

    # New beneficiary for this sender (first-time pairing)
    is_new_for_sender = 1.0
    if sender_id and known_senders:
        sender_set = set(known_senders.split(","))
        is_new_for_sender = 0.0 if sender_id in sender_set else 1.0

    # Mule account composite signal — thresholds from dmt_mule_detector (single source of truth)
    is_mule_pattern = float(
        n_senders_24h > _MULE_N_SENDERS
        and withdrawal_speed_mins < _MULE_WITHDRAWAL_SPEED_MINS
        and account_age_days < _MULE_ACCOUNT_AGE_DAYS
    )

    # Round-amount flag (structuring pattern: ₹98K-99K)
    is_round_amount = float(
        transfer_amount_inr > 0
        and (transfer_amount_inr % 1000 == 0 or 97000 <= transfer_amount_inr <= 99000)
    )

    return {
        "beneficiary_account_age_days": account_age_days,
        "beneficiary_n_senders_24h": n_senders_24h,
        "beneficiary_n_senders_7d": n_senders_7d,
        "beneficiary_withdrawal_speed_mins": withdrawal_speed_mins,
        "beneficiary_total_inflow_24h_inr": total_inflow_24h,
        "beneficiary_cascading_depth": cascading_depth,
        "beneficiary_is_new_for_sender": is_new_for_sender,
        "beneficiary_is_mule_pattern": is_mule_pattern,
        "beneficiary_amount_is_round": is_round_amount,
        "beneficiary_age_risk_tier": _age_risk_tier(account_age_days),
    }


def _age_risk_tier(age_days: float) -> float:
    """Ordinal risk tier by account age: 0=new(<7d), 1=young(<30d), 2=mature(<90d), 3=established."""
    if age_days < 7:
        return 0.0
    if age_days < 30:
        return 1.0
    if age_days < 90:
        return 2.0
    return 3.0
