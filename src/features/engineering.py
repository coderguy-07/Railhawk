"""
Master feature engineering pipeline.

Entry point for BOTH online inference and offline training.
Dispatches to per-rail and per-entity feature modules.
Returns flat dict[str, float] — all 466 features (minus pruned after Step 0).

Online path (async): feature store → sub-modules → flat dict
Offline path (batch): polars DataFrame row → sub-modules → flat dict
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

from fraud_detection.src.data.schema import TransactionScoreRequest
from fraud_detection.src.features.aeps import compute_aeps_features
from fraud_detection.src.features.agent import compute_agent_risk_features
from fraud_detection.src.features.behavioral import (
    compute_agent_behavioral_features,
    compute_behavioral_features,
    compute_beneficiary_behavioral_features,
    compute_device_behavioral_features,
)
from fraud_detection.src.features.beneficiary import extract_beneficiary_features
from fraud_detection.src.features.cross_entity import fetch_pair_features
from fraud_detection.src.features.device import compute_device_features
from fraud_detection.src.features.dmt import compute_dmt_features
from fraud_detection.src.features.geolocation import compute_geo_features
from fraud_detection.src.features.upi import compute_upi_features


# ── Shared feature helpers (used by both online and offline paths) ────────────

def _compute_amount_patterns(amount: float) -> dict[str, float]:
    return {
        "amount_round_1k": 1.0 if amount % 1000 == 0 else 0.0,
        "amount_round_10k": 1.0 if amount % 10000 == 0 else 0.0,
        "amount_cents_pattern": 1.0 if amount % 1 == 0 else 0.0,
    }


def _compute_time_features(ts: datetime) -> dict[str, float]:
    ist = ts.astimezone(ZoneInfo("Asia/Kolkata"))
    hour_ist = ist.hour
    day_of_week = ist.weekday()
    return {
        "hour_of_day": float(hour_ist),
        "day_of_week": float(day_of_week),
        "is_weekend": 1.0 if day_of_week >= 5 else 0.0,
        "is_odd_hours": 1.0 if hour_ist < 6 or hour_ist >= 23 else 0.0,
        "is_month_end": 1.0 if ts.day >= 28 else 0.0,
        "is_salary_day": 1.0 if ts.day in (1, 2, 3, 28, 29, 30, 31) else 0.0,
    }


# ── Base transaction features (Layer 1 — no Redis needed) ─────────────────────

def compute_base_features(req: TransactionScoreRequest) -> dict[str, float]:
    ts = req.timestamp_utc
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    features: dict[str, float] = {
        "amount_inr": float(req.amount_inr),
        "amount_log": math.log1p(float(req.amount_inr)),
    }
    features.update(_compute_time_features(ts))

    # Rail encoding (categorical → int for tree models)
    rail_map = {"upi": 0, "aeps": 1, "dmt": 2, "cards": 3, "loans": 4, "utility": 5}
    channel_map = {
        "upi_collect": 0, "upi_push": 1, "aeps_withdrawal": 2, "aeps_balance": 3,
        "dmt_transfer": 4, "card_present": 5, "card_not_present": 6, "ecommerce": 7,
        "atm": 8, "recurring": 9, "loan_disbursement": 10, "loan_repayment": 11,
        "utility_payment": 12,
    }
    features["rail_encoded"] = float(rail_map.get(req.rail, -1))
    features["channel_encoded"] = float(channel_map.get(req.channel, -1))
    features["is_cross_border"] = 0.0 if req.merchant_country == "IN" else 1.0

    # MCC risk tier (static lookup; 5411=grocery low-risk, 6011=ATM medium)
    HIGH_RISK_MCC = {"6011", "7011", "9399", "5933", "7273"}
    MED_RISK_MCC = {"5541", "5999", "4814", "7996"}
    mcc = req.mcc_code or ""
    if mcc in HIGH_RISK_MCC:
        features["mcc_risk_tier"] = 2.0
    elif mcc in MED_RISK_MCC:
        features["mcc_risk_tier"] = 1.0
    else:
        features["mcc_risk_tier"] = 0.0

    # Auth signals
    cvv_map = {"match": 0, "no_match": 2, "not_provided": 1}
    features["cvv_result_encoded"] = float(cvv_map.get(req.cvv_result or "", 1))
    features["cvv_mismatch_flag"] = 1.0 if req.cvv_result == "no_match" else 0.0
    tds_map = {"authenticated": 0, "not_authenticated": 2, "not_attempted": 1}
    features["three_ds_encoded"] = float(tds_map.get(req.three_ds_result or "", 1))
    features["three_ds_absent"] = 1.0 if req.three_ds_result in ("not_attempted", None) else 0.0

    # Card type
    card_type_map = {"debit": 0, "credit": 1, "prepaid": 2, "corporate": 3, "rupay": 4}
    features["card_type_encoded"] = float(card_type_map.get(req.card_type or "", -1))
    features["is_prepaid"] = 1.0 if req.is_prepaid else 0.0

    features.update(_compute_amount_patterns(float(req.amount_inr)))

    return features


# ── Network / graph features (Tier 2 batch-computed) ─────────────────────────

def compute_network_features(
    merchant_profile: Optional[dict[str, Any]],
    bin_profile: Optional[dict[str, Any]],
) -> dict[str, float]:
    features: dict[str, float] = {}

    if merchant_profile:
        features["merchant_fraud_rate_30d"] = float(merchant_profile.get("fraud_rate_30d") or 0.0)
        features["merchant_txn_count_30d"] = float(merchant_profile.get("txn_count_30d") or 0.0)
        features["merchant_is_new"] = float(merchant_profile.get("is_new") or 0.0)
        features["merchant_chargeback_count_30d"] = float(
            merchant_profile.get("chargeback_count_30d") or 0.0
        )
    else:
        features.update({
            "merchant_fraud_rate_30d": 0.0,
            "merchant_txn_count_30d": 0.0,
            "merchant_is_new": 1.0,
            "merchant_chargeback_count_30d": 0.0,
        })

    if bin_profile:
        features["bin_fraud_rate_30d"] = float(bin_profile.get("fraud_rate_30d") or 0.0)
        features["bin_is_under_attack"] = float(bin_profile.get("is_under_attack") or 0.0)
    else:
        features.update({
            "bin_fraud_rate_30d": 0.0,
            "bin_is_under_attack": 0.0,
        })

    return features


# ── Online inference entry point ──────────────────────────────────────────────

async def build_features_online(
    req: TransactionScoreRequest,
    tier2_profiles: dict[str, dict],
    velocity_features: dict[str, float],
    cross_rail_risk: Optional[dict] = None,
    ip_risk_features: Optional[dict[str, Any]] = None,
    now_epoch: Optional[float] = None,
    taps_patterns: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """
    Assemble all 466 features for online inference.

    tier2_profiles: output of FeatureStore.fetch() — keyed by entity type
    velocity_features: output of velocity.query_* functions
    """
    now = now_epoch or time.time()
    ts = req.timestamp_utc
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    all_features: dict[str, float] = {}

    # Layer 1: base
    all_features.update(compute_base_features(req))

    # Layer 2: velocity (already fetched from Tier 1)
    all_features.update(velocity_features)

    # Layer 3: behavioral (from Tier 2 profiles)
    user_profile = tier2_profiles.get("user", {})
    all_features.update(
        compute_behavioral_features(user_profile, float(req.amount_inr), ts)
    )

    # Layer 4: geolocation
    user_last_lat = _parse_float(user_profile.get("last_cp_lat"))
    user_last_lon = _parse_float(user_profile.get("last_cp_lon"))
    home_lat = _parse_float(user_profile.get("home_lat"))
    home_lon = _parse_float(user_profile.get("home_lon"))
    last_txn_ts_str = user_profile.get("last_txn_ts")
    last_txn_epoch: Optional[float] = None
    if last_txn_ts_str:
        try:
            last_txn_epoch = datetime.fromisoformat(str(last_txn_ts_str)).timestamp()
        except (ValueError, TypeError):
            pass

    all_features.update(compute_geo_features(
        txn_lat=req.txn_lat,
        txn_lon=req.txn_lon,
        home_lat=home_lat,
        home_lon=home_lon,
        last_txn_lat=user_last_lat,
        last_txn_lon=user_last_lon,
        last_txn_ts_epoch=last_txn_epoch,
        current_ts_epoch=now,
        merchant_country=req.merchant_country,
        agent_district=req.agent_id,       # district encoded in profile
        customer_district=user_profile.get("district"),
    ))

    # Layer 5: network/graph
    all_features.update(compute_network_features(
        merchant_profile=tier2_profiles.get("merchant"),
        bin_profile=tier2_profiles.get("bin"),
    ))

    # Layer 6: rail-specific
    if req.rail == "upi":
        all_features.update(compute_upi_features(
            channel=req.channel,
            upi_app=req.upi_app,
            vpa_receiver_hash=req.vpa_receiver_hash,
            consent_timestamp_utc=req.consent_timestamp_utc,
            txn_timestamp_utc=ts,
            vpa_receiver_profile=tier2_profiles.get("vpa_receiver"),
        ))
    elif req.rail == "aeps":
        agent_vel = {k: v for k, v in all_features.items() if k.startswith("agent_txn")}
        all_features.update(compute_aeps_features(
            biometric_quality_score=req.biometric_quality_score,
            biometric_attempt_count=req.biometric_attempt_count,
            session_duration_seconds=req.session_duration_seconds,
            uidai_response_code=None,
            agent_profile=tier2_profiles.get("agent"),
            agent_velocity_features=agent_vel,
        ))
    elif req.rail == "dmt":
        all_features.update(compute_dmt_features(
            amount_inr=float(req.amount_inr),
            beneficiary_is_new=req.beneficiary_is_new,
            beneficiary_bank_ifsc=req.beneficiary_bank_ifsc,
            beneficiary_state=req.beneficiary_state if hasattr(req, "beneficiary_state") else None,
            sender_state=user_profile.get("state"),
            bene_profile=tier2_profiles.get("beneficiary"),
        ))

    # Layer 7: entity (agent + device + beneficiary)
    all_features.update(compute_agent_risk_features(
        agent_id=req.agent_id,
        agent_district=None,
        customer_district=user_profile.get("district"),
        agent_profile=tier2_profiles.get("agent"),
        agent_velocity={k: v for k, v in all_features.items() if "agent_" in k},
    ))
    all_features.update(compute_device_features(
        device_firmware_version=req.device_firmware_version if hasattr(req, "device_firmware_version") else None,
        device_profile=tier2_profiles.get("device"),
    ))
    all_features.update(compute_beneficiary_behavioral_features(
        tier2_profiles.get("beneficiary", {})
    ))
    all_features.update(extract_beneficiary_features(
        bene_profile=tier2_profiles.get("beneficiary", {}),
        sender_id=req.customer_id_hash,
        transfer_amount_inr=float(req.amount_inr),
    ))

    # Layer 8: cross-entity pairs (from cross_entity.py — already fetched)
    # (pair features fetched separately via fetch_pair_features and merged here)

    # Layer 9: external enrichment
    if ip_risk_features:
        all_features.update({
            f"ip_{k}": float(v) if isinstance(v, (int, float)) else 0.0
            for k, v in ip_risk_features.items()
            if isinstance(v, (bool, int, float))
        })

    # Cross-rail risk score
    if cross_rail_risk:
        risk_level_map = {"NORMAL": 0.0, "WATCH": 0.5, "HIGH": 1.0}
        all_features["cross_rail_risk_level"] = risk_level_map.get(
            str(cross_rail_risk.get("risk_level", "NORMAL")), 0.0
        )

    # TAPS pattern signals
    taps = taps_patterns or {}
    all_features["taps_velocity_spike"]   = taps.get("taps_velocity_spike", 0.0)
    all_features["taps_concentration"]    = taps.get("taps_concentration", 0.0)
    all_features["taps_rapid_succession"] = taps.get("taps_rapid_succession", 0.0)
    all_features["taps_high_error_rate"]  = taps.get("taps_high_error_rate", 0.0)
    all_features["taps_cross_merchant"]   = taps.get("taps_cross_merchant_chaining", 0.0)

    return all_features


# ── Velocity zero-fill keys (mirrors query_card/user/agent_velocity output) ────

_VELOCITY_ZERO: dict[str, float] = {
    **{f"card_txn_count_{w}": 0.0 for w in (
        "30s", "1m", "5m", "15m", "30m", "1h", "2h", "4h", "8h", "12h", "24h", "48h", "7d", "30d"
    )},
    **{f"card_amount_sum_{w}": 0.0 for w in ("1h", "24h")},
    **{f"card_amount_max_{w}": 0.0 for w in ("1h", "24h")},
    **{f"card_amount_std_{w}": 0.0 for w in ("1h", "24h")},
    **{f"card_unique_merchants_{w}": 0.0 for w in ("1h", "4h", "24h", "48h", "7d", "30d")},
    **{f"user_txn_count_{w}": 0.0 for w in ("1h", "4h", "24h", "48h", "7d")},
    **{f"user_amount_sum_{w}": 0.0 for w in ("1h", "24h")},
    **{f"user_amount_max_{w}": 0.0 for w in ("1h", "24h")},
    **{f"agent_txn_count_{w}": 0.0 for w in ("30m", "1h", "4h", "24h")},
    **{f"agent_unique_customers_{w}": 0.0 for w in ("1h", "4h", "24h")},
    # Cross-entity pair features (Layer 8) — zero offline (no Redis)
    "pair_card_agent_txn_count": 0.0,
    "pair_card_agent_fraud_count": 0.0,
    "pair_card_agent_risk_score": 0.0,
    "pair_device_aadhaar_txn_count": 0.0,
    "pair_device_aadhaar_fraud_count": 0.0,
    "pair_device_aadhaar_risk_score": 0.0,
    "pair_agent_bene_txn_count": 0.0,
    "pair_agent_bene_fraud_count": 0.0,
    "pair_agent_bene_risk_score": 0.0,
}


# ── Offline batch feature extraction (for training) ───────────────────────────

def build_features_offline(row: dict[str, Any]) -> dict[str, float]:
    """
    Extract features from a Polars row dict for training.

    Calls the same compute_* sub-modules as build_features_online() so that
    feature names and computation logic are identical.  Tier-2 profile features
    (behavioral, geo home/history, network, agent) default to 0.0 because Redis
    is unavailable at training time — same as inference fail-open behaviour.
    """
    all_features: dict[str, float] = {}

    # Parse timestamp once; reused across layers
    ts_val = row.get("timestamp_utc")
    try:
        ts = datetime.fromisoformat(str(ts_val)) if ts_val else datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        ts = datetime.now(timezone.utc)
    now_epoch = ts.timestamp()

    # ── Layer 1: base — identical code path as online ─────────────────────────
    try:
        req = TransactionScoreRequest.model_validate({
            "transaction_id": row.get("transaction_id", "offline"),
            "timestamp_utc": ts,
            "rail": row.get("rail", "upi"),
            "channel": row.get("channel", "upi_push"),
            "amount_inr": row.get("amount_inr", "0.01"),
            "customer_id_hash": row.get("customer_id_hash") or ("0" * 64),
            "merchant_country": row.get("merchant_country", "IN"),
            "mcc_code": row.get("mcc_code"),
            "cvv_result": row.get("cvv_result"),
            "three_ds_result": row.get("three_ds_result"),
            "card_type": row.get("card_type"),
            "is_prepaid": row.get("is_prepaid"),
            "card_token": row.get("card_token"),
            "vpa_sender_hash": row.get("vpa_sender_hash"),
            "vpa_receiver_hash": row.get("vpa_receiver_hash"),
            "upi_app": row.get("upi_app"),
            "consent_timestamp_utc": row.get("consent_timestamp_utc"),
            "biometric_quality_score": row.get("biometric_quality_score"),
            "biometric_attempt_count": row.get("biometric_attempt_count"),
            "session_duration_seconds": row.get("session_duration_seconds"),
            "beneficiary_account_hash": row.get("beneficiary_account_hash"),
            "beneficiary_bank_ifsc": row.get("beneficiary_bank_ifsc"),
            "beneficiary_is_new": row.get("beneficiary_is_new"),
            "merchant_id": row.get("merchant_id"),
            "agent_id": row.get("agent_id"),
            "device_id_hash": row.get("device_id_hash"),
            "txn_lat": row.get("txn_lat"),
            "txn_lon": row.get("txn_lon"),
            "aadhaar_last4": row.get("aadhaar_last4"),
            "bin_8": row.get("bin_8"),
        })
        all_features.update(compute_base_features(req))
    except Exception:
        # Minimal fallback so a single bad row doesn't abort the training batch
        amount = float(row.get("amount_inr") or 0.0)
        all_features["amount_inr"] = amount
        all_features["amount_log"] = math.log1p(amount)
        try:
            all_features.update(_compute_time_features(ts))
        except Exception:
            all_features.update({
                "hour_of_day": 12.0, "day_of_week": 0.0, "is_weekend": 0.0,
                "is_odd_hours": 0.0, "is_month_end": 0.0, "is_salary_day": 0.0,
            })
        all_features.update(_compute_amount_patterns(amount))
        all_features.update({
            "rail_encoded": -1.0, "channel_encoded": -1.0,
            "is_cross_border": 0.0, "mcc_risk_tier": 0.0,
            "cvv_result_encoded": 1.0, "cvv_mismatch_flag": 0.0,
            "three_ds_encoded": 1.0, "three_ds_absent": 1.0,
            "card_type_encoded": -1.0, "is_prepaid": 0.0,
        })

    # ── Layer 2: velocity — zero-fill (no Redis at training time) ────────────
    all_features.update(_VELOCITY_ZERO)

    # ── Layer 3: behavioral — no Tier-2 profiles offline ─────────────────────
    all_features.update(
        compute_behavioral_features({}, float(row.get("amount_inr") or 0.0), ts)
    )

    # ── Layer 4: geolocation ──────────────────────────────────────────────────
    all_features.update(compute_geo_features(
        txn_lat=row.get("txn_lat"),
        txn_lon=row.get("txn_lon"),
        home_lat=None,
        home_lon=None,
        last_txn_lat=None,
        last_txn_lon=None,
        last_txn_ts_epoch=None,
        current_ts_epoch=now_epoch,
        merchant_country=row.get("merchant_country", "IN"),
        agent_district=row.get("agent_district"),
        customer_district=None,
    ))

    # ── Layer 5: network — no Tier-2 profiles offline ─────────────────────────
    all_features.update(compute_network_features(None, None))

    # ── Layer 6: rail-specific ────────────────────────────────────────────────
    rail = str(row.get("rail") or "")
    if rail == "upi":
        consent_ts: Optional[datetime] = None
        raw_consent = row.get("consent_timestamp_utc")
        if raw_consent:
            try:
                consent_ts = datetime.fromisoformat(str(raw_consent))
            except (ValueError, TypeError):
                pass
        all_features.update(compute_upi_features(
            channel=row.get("channel", "upi_push"),
            upi_app=row.get("upi_app"),
            vpa_receiver_hash=row.get("vpa_receiver_hash"),
            consent_timestamp_utc=consent_ts,
            txn_timestamp_utc=ts,
            vpa_receiver_profile=None,
        ))
    elif rail == "aeps":
        agent_vel = {k: v for k, v in all_features.items() if k.startswith("agent_txn")}
        all_features.update(compute_aeps_features(
            biometric_quality_score=row.get("biometric_quality_score"),
            biometric_attempt_count=row.get("biometric_attempt_count"),
            session_duration_seconds=row.get("session_duration_seconds"),
            uidai_response_code=None,
            agent_profile=None,
            agent_velocity_features=agent_vel,
        ))
    elif rail == "dmt":
        all_features.update(compute_dmt_features(
            amount_inr=float(row.get("amount_inr") or 0.0),
            beneficiary_is_new=row.get("beneficiary_is_new"),
            beneficiary_bank_ifsc=row.get("beneficiary_bank_ifsc"),
            beneficiary_state=row.get("beneficiary_state"),
            sender_state=None,
            bene_profile=None,
        ))

    # ── Layer 7: entity features — no Tier-2 profiles offline ────────────────
    all_features.update(compute_agent_risk_features(
        agent_id=row.get("agent_id"),
        agent_district=row.get("agent_district"),
        customer_district=None,
        agent_profile=None,
        agent_velocity={k: v for k, v in all_features.items() if "agent_" in k},
    ))
    all_features.update(compute_device_features(
        device_firmware_version=row.get("device_firmware_version"),
        device_profile=None,
    ))
    all_features.update(compute_beneficiary_behavioral_features({}))
    all_features.update(extract_beneficiary_features(
        bene_profile={},
        sender_id=row.get("customer_id_hash"),
        transfer_amount_inr=float(row.get("amount_inr") or 0.0),
    ))

    # ── Layer 9: cross-rail + TAPS (pre-joined in training data if available) ─
    all_features["cross_rail_risk_level"] = float(row.get("cross_rail_risk_level") or 0.0)
    all_features["taps_velocity_spike"]   = float(row.get("taps_velocity_spike") or 0.0)
    all_features["taps_concentration"]    = float(row.get("taps_concentration") or 0.0)
    all_features["taps_rapid_succession"] = float(row.get("taps_rapid_succession") or 0.0)
    all_features["taps_high_error_rate"]  = float(row.get("taps_high_error_rate") or 0.0)
    all_features["taps_cross_merchant"]   = float(row.get("taps_cross_merchant") or 0.0)

    return all_features


# ── Utility ───────────────────────────────────────────────────────────────────

def _parse_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (ValueError, TypeError):
        return None
