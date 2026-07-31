"""
AEPS-specific fraud features.

CRITICAL: NEVER store or process raw biometric data. Aadhaar Act §29.
Input = UIDAI-returned quality METADATA only.

Key fraud patterns:
- Ghost transactions: session < 10s, quality=100%, attempt=1
- Fingerprint cloning: perfect quality first attempt at scale
- Rogue agent: high throughput, uniform quality scores
- Probing: many fail attempts then sudden success
"""
from __future__ import annotations

from typing import Any, Optional


def compute_aeps_features(
    biometric_quality_score: Optional[float],
    biometric_attempt_count: Optional[int],
    session_duration_seconds: Optional[float],
    uidai_response_code: Optional[str],
    agent_profile: Optional[dict[str, Any]] = None,
    agent_velocity_features: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """
    Derive AEPS fraud risk features from biometric quality metadata.

    Real AEPS session characteristics:
    - Duration: 30-90 seconds (ID verify + fingerprint capture)
    - Quality: 60-95% (fingers dirty/dry in rural India)
    - Attempts: 1-3 (first attempt ~55% success)

    Ghost transaction pattern:
    - Duration: < 10 seconds
    - Quality: 100% (canned template)
    - Attempts: always 1
    """
    features: dict[str, float] = {}

    quality = float(biometric_quality_score or 0.0)
    attempts = int(biometric_attempt_count or 1)
    duration = float(session_duration_seconds or 0.0)

    features["biometric_quality_score"] = quality
    features["biometric_attempt_count"] = float(attempts)
    features["session_duration_seconds"] = duration

    # Ghost transaction: very short + perfect quality + single attempt
    features["aeps_ghost_txn_flag"] = 1.0 if (
        duration < 10.0
        and quality == 100.0
        and attempts == 1
    ) else 0.0

    # Fingerprint clone: quality consistently perfect (cloned template)
    features["biometric_quality_is_perfect"] = 1.0 if quality == 100.0 else 0.0

    # Session too short
    features["session_too_short"] = 1.0 if duration < 10.0 else 0.0

    # Single attempt always succeeds (suspicious — real customers fail sometimes)
    features["biometric_single_attempt_success"] = 1.0 if attempts == 1 else 0.0

    # UIDAI error code indicates issues (Y = success, N = failure)
    features["uidai_auth_failed"] = 0.0 if (uidai_response_code or "").upper() == "Y" else 1.0

    # Agent-level signals
    if agent_profile:
        features["agent_biometric_success_rate"] = float(
            agent_profile.get("biometric_success_rate") or 1.0
        )
        # Agent with 100% success rate is suspicious (real agents see fails)
        features["agent_perfect_success_rate"] = 1.0 if features["agent_biometric_success_rate"] >= 0.99 else 0.0
    else:
        features["agent_biometric_success_rate"] = 1.0
        features["agent_perfect_success_rate"] = 0.0

    # Agent velocity (from velocity.py results)
    if agent_velocity_features:
        features["agent_txn_count_1h"] = float(agent_velocity_features.get("agent_txn_count_1h") or 0.0)
        features["agent_txn_count_24h"] = float(agent_velocity_features.get("agent_txn_count_24h") or 0.0)
        features["agent_unique_customers_1h"] = float(
            agent_velocity_features.get("agent_unique_customers_1h") or 0.0
        )
        # High throughput signal: > 30 txns/hour at single agent = suspicious
        features["agent_high_throughput_flag"] = 1.0 if features["agent_txn_count_1h"] > 30 else 0.0
    else:
        features.update({
            "agent_txn_count_1h": 0.0, "agent_txn_count_24h": 0.0,
            "agent_unique_customers_1h": 0.0, "agent_high_throughput_flag": 0.0,
        })

    return features
