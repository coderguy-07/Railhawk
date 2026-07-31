"""
DMT-specific fraud features.

Key patterns: mule accounts, layering, structuring (sub-₹1L),
cascading transfers (A→B→C), beneficiary fast cashout.
"""
from __future__ import annotations

from typing import Any, Optional


def compute_dmt_features(
    amount_inr: float,
    beneficiary_is_new: Optional[bool],
    beneficiary_bank_ifsc: Optional[str],
    beneficiary_state: Optional[str],
    sender_state: Optional[str],
    bene_profile: Optional[dict[str, Any]] = None,
    transfer_purpose: Optional[str] = None,
) -> dict[str, float]:
    features: dict[str, float] = {}

    # Structuring: sub-threshold (just below ₹1L PMLA reporting threshold)
    features["dmt_structuring_flag"] = 1.0 if 97_000 <= amount_inr <= 99_999 else 0.0

    # Round amount (exact thousands = automated/scripted)
    features["amount_round_flag"] = 1.0 if amount_inr % 1000 == 0 else 0.0
    features["amount_ends_in_00"] = 1.0 if amount_inr % 100 == 0 else 0.0

    # New beneficiary
    features["beneficiary_is_new"] = 1.0 if beneficiary_is_new else 0.0

    # Cross-state transfer (migrant remittance is normal; but sudden cross-state = flag)
    features["is_cross_state_transfer"] = 0.0
    if sender_state and beneficiary_state:
        features["is_cross_state_transfer"] = 0.0 if sender_state == beneficiary_state else 1.0

    # Bank IFSC prefix — certain banks higher mule prevalence (encoded as risk tier)
    # This should be a lookup table from historical fraud data; stub here
    HIGH_RISK_IFSC_PREFIXES = {"PAYTM", "AIRPB", "FDRLA"}  # placeholder
    ifsc_prefix = (beneficiary_bank_ifsc or "")[:5].upper()
    features["bene_bank_high_risk"] = 1.0 if ifsc_prefix in HIGH_RISK_IFSC_PREFIXES else 0.0

    # Beneficiary profile-derived mule signals
    if bene_profile:
        n_senders = float(bene_profile.get("n_senders_24h") or 0.0)
        withdrawal_speed = float(bene_profile.get("withdrawal_speed_mins") or 9999.0)
        bene_age = float(bene_profile.get("account_age_days") or 0.0)
        cascade_depth = float(bene_profile.get("cascading_depth") or 1.0)

        features["bene_n_senders_24h"] = n_senders
        features["bene_withdrawal_speed_mins"] = withdrawal_speed
        features["bene_account_age_days"] = bene_age
        features["bene_cascading_depth"] = cascade_depth

        # Mule composite flag: many senders + fast cashout
        features["mule_suspect_flag"] = 1.0 if (
            n_senders > 10 and withdrawal_speed < 20.0
        ) else 0.0

        # New account receiving large transfer
        features["new_bene_large_txn"] = 1.0 if (
            bene_age < 30 and amount_inr > 25_000
        ) else 0.0

        # Deep layering (A→B→C cascading)
        features["cascading_depth_flag"] = 1.0 if cascade_depth >= 3 else 0.0
    else:
        features.update({
            "bene_n_senders_24h": 0.0,
            "bene_withdrawal_speed_mins": 9999.0,
            "bene_account_age_days": 0.0,
            "bene_cascading_depth": 1.0,
            "mule_suspect_flag": 0.0,
            "new_bene_large_txn": 0.0,
            "cascading_depth_flag": 0.0,
        })

    return features
