"""
Micro-ATM device risk features.

Key signals: device shared across multiple agents (cloned/stolen),
device appearing in multiple locations within 24h, old firmware.
"""
from __future__ import annotations

from typing import Any, Optional


def compute_device_features(
    device_firmware_version: Optional[str],
    device_profile: Optional[dict[str, Any]] = None,
) -> dict[str, float]:
    features: dict[str, float] = {}

    if device_profile:
        features["device_unique_agents_7d"] = float(device_profile.get("unique_agents_7d") or 0.0)
        features["device_unique_locations_24h"] = float(device_profile.get("unique_locations_24h") or 0.0)
        features["device_session_count_1h"] = float(device_profile.get("session_count_1h") or 0.0)
        features["device_days_since_registration"] = float(device_profile.get("days_since_registration") or 0.0)
        features["device_risk_score"] = float(device_profile.get("risk_score") or 0.0)
        registered_agent = device_profile.get("registered_agent_id", "")
        current_agent = device_profile.get("current_agent_id", "")
        features["device_agent_mismatch"] = (
            0.0 if not registered_agent or registered_agent == current_agent else 1.0
        )
        # Device used by > 1 agent = cloned/shared = suspicious
        features["device_multi_agent_flag"] = 1.0 if features["device_unique_agents_7d"] > 1 else 0.0
        # Device in > 2 locations in 24h = impossible travel
        features["device_multi_location_flag"] = 1.0 if features["device_unique_locations_24h"] > 2 else 0.0
    else:
        features.update({
            "device_unique_agents_7d": 0.0,
            "device_unique_locations_24h": 0.0,
            "device_session_count_1h": 0.0,
            "device_days_since_registration": 0.0,
            "device_risk_score": 0.0,
            "device_agent_mismatch": 0.0,
            "device_multi_agent_flag": 0.0,
            "device_multi_location_flag": 0.0,
        })

    # Firmware version risk (older firmware = known exploits)
    features["device_firmware_old"] = 0.0
    if device_firmware_version:
        try:
            major = int(device_firmware_version.split(".")[0])
            features["device_firmware_old"] = 1.0 if major < 2 else 0.0
        except (ValueError, IndexError):
            features["device_firmware_old"] = 0.0

    return features
