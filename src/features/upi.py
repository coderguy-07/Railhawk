"""
UPI-specific fraud features.

Key patterns: SIM swap, phishing collect requests, fake QR codes, screen share.
VPA age + consent velocity + UPI app fingerprint + collect-vs-push ratio.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional


def compute_upi_features(
    channel: str,
    upi_app: Optional[str],
    vpa_receiver_hash: Optional[str],
    consent_timestamp_utc: Optional[datetime],
    txn_timestamp_utc: Optional[datetime],
    vpa_receiver_profile: Optional[dict[str, Any]] = None,
    sender_profile: Optional[dict[str, Any]] = None,
) -> dict[str, float]:
    """
    Derive UPI-specific risk features.
    vpa_receiver_profile: Tier 2 Redis hash for receiver VPA age/stats.
    sender_profile: user behavioral profile.
    """
    features: dict[str, float] = {}

    # Is this a collect (pull) request? Higher risk than push
    features["upi_is_collect"] = 1.0 if channel == "upi_collect" else 0.0

    # Time between consent and transaction (should be >0; too fast = bot)
    features["upi_consent_to_txn_secs"] = 0.0
    if consent_timestamp_utc and txn_timestamp_utc:
        delta = (txn_timestamp_utc - consent_timestamp_utc).total_seconds()
        features["upi_consent_to_txn_secs"] = max(0.0, delta)
        # < 2 seconds = automated / scripted
        features["upi_consent_too_fast"] = 1.0 if 0.0 < delta < 2.0 else 0.0
    else:
        features["upi_consent_too_fast"] = 0.0

    # UPI app encoding (risk differs by app ecosystem)
    app_risk = {
        "gpay": 0.1, "phonepe": 0.1, "paytm": 0.2,
        "bhim": 0.1, "amazonpay": 0.15,
    }
    features["upi_app_risk_score"] = app_risk.get(upi_app or "", 0.3)

    # Receiver VPA age (new VPAs = higher risk)
    if vpa_receiver_profile:
        vpa_age_days = float(vpa_receiver_profile.get("vpa_age_days") or 0.0)
        features["vpa_receiver_age_days"] = vpa_age_days
        features["vpa_receiver_is_new"] = 1.0 if vpa_age_days < 7.0 else 0.0
        features["vpa_receiver_txn_volume_7d"] = float(
            vpa_receiver_profile.get("incoming_txn_count_7d") or 0.0
        )
        features["vpa_receiver_n_senders_24h"] = float(
            vpa_receiver_profile.get("n_unique_senders_24h") or 0.0
        )
    else:
        features["vpa_receiver_age_days"] = 0.0
        features["vpa_receiver_is_new"] = 1.0  # unknown VPA = treat as new
        features["vpa_receiver_txn_volume_7d"] = 0.0
        features["vpa_receiver_n_senders_24h"] = 0.0

    return features
