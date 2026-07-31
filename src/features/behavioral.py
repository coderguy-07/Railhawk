"""
Behavioral features — batch-computed user baselines from Tier 2 Redis profiles.

All features derived from precomputed HASH fields; no live computation in hot path.
Batch job updates these daily via nightly Spark/Polars job → Redis HSET.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Optional


def compute_behavioral_features(
    profile: dict[str, Any],
    current_amount: float,
    txn_ts: Optional[datetime] = None,
) -> dict[str, float]:
    """
    Derive behavioral features from Tier 2 user profile.
    profile: dict from Redis HGETALL user:{id}:profile
    """
    features: dict[str, float] = {}

    # Amount z-score (how unusual is this amount for this user?)
    amt_avg = float(profile.get("amount_avg_30d") or 0.0)
    amt_std = float(profile.get("amount_std_30d") or 1.0)
    amt_std = max(amt_std, 0.01)  # avoid division by zero
    features["user_amount_z_score"] = (current_amount - amt_avg) / amt_std
    features["user_amount_avg_30d"] = amt_avg
    features["user_amount_std_30d"] = amt_std

    # Account age
    account_age = int(profile.get("account_age_days") or 0)
    features["user_account_age_days"] = float(account_age)
    features["user_is_cold_start"] = 1.0 if account_age < 30 else 0.0
    features["user_txn_count_30d"] = float(profile.get("txn_count_30d") or 0)

    # Days since last transaction
    last_txn_ts = profile.get("last_txn_ts")
    if last_txn_ts and txn_ts:
        try:
            last_dt = datetime.fromisoformat(str(last_txn_ts))
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=timezone.utc)
            delta_days = (txn_ts - last_dt).total_seconds() / 86400.0
            features["days_since_last_txn"] = max(0.0, delta_days)
        except (ValueError, TypeError):
            features["days_since_last_txn"] = 0.0
    else:
        features["days_since_last_txn"] = 0.0

    # Amount ratio vs personal average
    features["amount_to_user_avg_ratio"] = (
        current_amount / amt_avg if amt_avg > 0 else 1.0
    )

    # Log-transform of account age (compress long tail)
    features["user_account_age_log"] = math.log1p(account_age)

    return features


def compute_agent_behavioral_features(
    agent_profile: dict[str, Any],
) -> dict[str, float]:
    """Derive behavioral features from Tier 2 agent risk profile."""
    features: dict[str, float] = {}

    features["agent_chargeback_rate_30d"] = float(agent_profile.get("chargeback_rate_30d") or 0.0)
    features["agent_biometric_success_rate"] = float(agent_profile.get("biometric_success_rate") or 1.0)
    features["agent_days_since_onboarding"] = float(agent_profile.get("days_since_onboarding") or 0.0)
    features["agent_district_mismatch_rate"] = float(agent_profile.get("district_mismatch_rate") or 0.0)
    features["agent_risk_score_t2"] = float(agent_profile.get("risk_score") or 0.0)

    return features


def compute_device_behavioral_features(
    device_profile: dict[str, Any],
) -> dict[str, float]:
    """Derive features from Tier 2 device signals."""
    features: dict[str, float] = {}

    features["device_unique_agents_7d"] = float(device_profile.get("unique_agents_7d") or 0.0)
    features["device_unique_locations_24h"] = float(device_profile.get("unique_locations_24h") or 0.0)
    features["device_days_since_registration"] = float(device_profile.get("days_since_registration") or 0.0)
    features["device_risk_score_t2"] = float(device_profile.get("risk_score") or 0.0)

    return features


def compute_beneficiary_behavioral_features(
    bene_profile: dict[str, Any],
) -> dict[str, float]:
    """Derive DMT mule features from Tier 2 beneficiary profile."""
    features: dict[str, float] = {}

    features["bene_n_senders_24h"] = float(bene_profile.get("n_senders_24h") or 0.0)
    features["bene_n_senders_7d"] = float(bene_profile.get("n_senders_7d") or 0.0)
    features["bene_total_inflow_24h"] = float(bene_profile.get("total_inflow_24h") or 0.0)
    features["bene_withdrawal_speed_mins"] = float(bene_profile.get("withdrawal_speed_mins") or 9999.0)
    features["bene_account_age_days"] = float(bene_profile.get("account_age_days") or 0.0)
    features["bene_is_mule_suspect"] = float(bene_profile.get("is_mule_suspect") or 0.0)

    # Derived: fast cashout signal (mule withdraws < 20min)
    features["bene_fast_cashout_flag"] = 1.0 if features["bene_withdrawal_speed_mins"] < 20.0 else 0.0

    return features
