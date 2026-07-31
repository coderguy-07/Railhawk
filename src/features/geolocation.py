"""
Geolocation features.

Key features:
- distance_from_home_km: Haversine(current, user home coords from Tier 2)
- impossible_travel_flag: speed > 900 km/h since last transaction
- is_cross_border: merchant country != "IN"
- district_mismatch: for AEPS, agent district vs customer district
"""
from __future__ import annotations

import math
from typing import Optional


# ── Haversine ─────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    R = 6_371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ── Feature computation ───────────────────────────────────────────────────────

def compute_geo_features(
    txn_lat: Optional[float],
    txn_lon: Optional[float],
    home_lat: Optional[float],
    home_lon: Optional[float],
    last_txn_lat: Optional[float],
    last_txn_lon: Optional[float],
    last_txn_ts_epoch: Optional[float],
    current_ts_epoch: Optional[float],
    merchant_country: str = "IN",
    agent_district: Optional[str] = None,
    customer_district: Optional[str] = None,
) -> dict[str, float]:
    features: dict[str, float] = {}

    # Distance from registered home location
    if txn_lat and txn_lon and home_lat and home_lon:
        features["distance_from_home_km"] = haversine_km(txn_lat, txn_lon, home_lat, home_lon)
    else:
        features["distance_from_home_km"] = 0.0

    # Impossible travel: speed since last known location
    features["impossible_travel_flag"] = 0.0
    features["txn_implied_speed_kmh"] = 0.0
    if (txn_lat and txn_lon and last_txn_lat and last_txn_lon
            and last_txn_ts_epoch and current_ts_epoch):
        dist_km = haversine_km(txn_lat, txn_lon, last_txn_lat, last_txn_lon)
        time_hours = (current_ts_epoch - last_txn_ts_epoch) / 3_600.0
        if time_hours > 0.001:  # > 3.6 seconds gap
            speed = dist_km / time_hours
            features["txn_implied_speed_kmh"] = speed
            features["impossible_travel_flag"] = 1.0 if speed > 900.0 else 0.0

    # Cross-border
    features["is_cross_border"] = 0.0 if merchant_country == "IN" else 1.0

    # AEPS: agent district mismatch (customer travelling far to agent = suspicious)
    features["agent_customer_district_mismatch"] = 0.0
    if agent_district and customer_district:
        features["agent_customer_district_mismatch"] = (
            0.0 if agent_district == customer_district else 1.0
        )

    return features
