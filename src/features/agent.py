"""
BC Agent / retailer risk features.

Agent IS the threat in BC network — ghost transactions, fingerprint cloning,
commission fraud, coordinated fraud rings.

All entity features from Tier 2 Redis (batch-precomputed daily) +
velocity features from Tier 1 (live sliding window).
"""
from __future__ import annotations

from typing import Any, Optional


def compute_agent_risk_features(
    agent_id: Optional[str],
    agent_district: Optional[str],
    customer_district: Optional[str],
    agent_profile: Optional[dict[str, Any]] = None,
    agent_velocity: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """
    Derive BC agent risk features.

    High-risk signals:
    - High throughput (> 30 txns/hour) at single terminal
    - Serving customers from distant districts
    - Biometric success rate = 100% (no real failures)
    - Amount variance = 0 (all same amount = automated)
    - New agent (days_since_onboarding < 30)
    """
    features: dict[str, float] = {}

    # District mismatch (agent should serve local village customers)
    features["agent_district_mismatch"] = 0.0
    if agent_district and customer_district:
        features["agent_district_mismatch"] = (
            0.0 if agent_district == customer_district else 1.0
        )

    # Tier 2 profile features
    if agent_profile:
        features["agent_chargeback_rate_30d"] = float(
            agent_profile.get("chargeback_rate_30d") or 0.0
        )
        features["agent_biometric_success_rate"] = float(
            agent_profile.get("biometric_success_rate") or 1.0
        )
        features["agent_days_since_onboarding"] = float(
            agent_profile.get("days_since_onboarding") or 0.0
        )
        features["agent_amount_variance"] = float(
            agent_profile.get("amount_variance_30d") or 0.0
        )
        features["agent_geographic_spread_km"] = float(
            agent_profile.get("geographic_spread_km") or 0.0
        )
        features["agent_risk_score_t2"] = float(
            agent_profile.get("risk_score") or 0.0
        )
        # Perfect success rate flag
        features["agent_perfect_success_rate"] = 1.0 if features["agent_biometric_success_rate"] >= 0.99 else 0.0
        # New agent flag (< 30 days onboarded)
        features["agent_is_new"] = 1.0 if features["agent_days_since_onboarding"] < 30 else 0.0
        # Uniform amount = automation signal
        features["agent_uniform_amount_flag"] = 1.0 if features["agent_amount_variance"] < 0.1 else 0.0
    else:
        features.update({
            "agent_chargeback_rate_30d": 0.0,
            "agent_biometric_success_rate": 1.0,
            "agent_days_since_onboarding": 0.0,
            "agent_amount_variance": 0.0,
            "agent_geographic_spread_km": 0.0,
            "agent_risk_score_t2": 0.0,
            "agent_perfect_success_rate": 0.0,
            "agent_is_new": 0.0,
            "agent_uniform_amount_flag": 0.0,
        })

    # Tier 1 velocity features
    if agent_velocity:
        features["agent_txn_count_30m"] = float(agent_velocity.get("agent_txn_count_30m") or 0.0)
        features["agent_txn_count_1h"] = float(agent_velocity.get("agent_txn_count_1h") or 0.0)
        features["agent_txn_count_4h"] = float(agent_velocity.get("agent_txn_count_4h") or 0.0)
        features["agent_txn_count_24h"] = float(agent_velocity.get("agent_txn_count_24h") or 0.0)
        features["agent_unique_customers_1h"] = float(
            agent_velocity.get("agent_unique_customers_1h") or 0.0
        )
        features["agent_unique_customers_4h"] = float(
            agent_velocity.get("agent_unique_customers_4h") or 0.0
        )
        features["agent_unique_customers_24h"] = float(
            agent_velocity.get("agent_unique_customers_24h") or 0.0
        )
        # High throughput: > 30 txns/hour single agent
        features["agent_high_throughput_1h"] = (
            1.0 if features["agent_txn_count_1h"] > 30 else 0.0
        )
        # Customer/txn ratio: healthy agent sees 1 customer per txn (not 20 txns per customer)
        cust_1h = features["agent_unique_customers_1h"]
        txn_1h = features["agent_txn_count_1h"]
        features["agent_customer_to_txn_ratio_1h"] = (
            cust_1h / txn_1h if txn_1h > 0 else 1.0
        )
    else:
        features.update({
            "agent_txn_count_30m": 0.0,
            "agent_txn_count_1h": 0.0,
            "agent_txn_count_4h": 0.0,
            "agent_txn_count_24h": 0.0,
            "agent_unique_customers_1h": 0.0,
            "agent_unique_customers_4h": 0.0,
            "agent_unique_customers_24h": 0.0,
            "agent_high_throughput_1h": 0.0,
            "agent_customer_to_txn_ratio_1h": 1.0,
        })

    return features
