"""
Per-rail fraud decision thresholds.

Different products carry different risk profiles:
- AEPS/DMT: cash-out irreversible → tighter ALLOW boundary
- Loans: high-value, hard to recover → tightest thresholds
- UPI/Cards: standard

Thresholds are config-driven and hotpatchable via reload_thresholds() on SIGHUP
(same pattern as RulesEngine.reload()).  No restart required to tune thresholds
after a model redeployment or in response to a fraud wave.
"""
from __future__ import annotations

_THRESHOLDS: dict[str, dict[str, int]] = {
    "upi":     {"allow": 300, "block": 700},
    "aeps":    {"allow": 250, "block": 650},   # BC agent cash-out irreversible
    "dmt":     {"allow": 300, "block": 650},   # mule cashout risk
    "cards":   {"allow": 300, "block": 700},
    "loans":   {"allow": 200, "block": 600},   # highest value, tightest
    "default": {"allow": 300, "block": 700},
}


def probability_to_decision(prob: float, rail: str = "default") -> tuple[int, str]:
    """
    Map calibrated fraud probability → (risk_score_int, decision).

    risk_score_int: prob × 1000, range 0–1000 (industry-standard integer score).
    decision: "ALLOW" | "REVIEW" | "BLOCK" — boundary varies per rail.
    """
    score = int(round(prob * 1000))
    t = _THRESHOLDS.get(rail, _THRESHOLDS["default"])
    if score < t["allow"]:
        return score, "ALLOW"
    if score < t["block"]:
        return score, "REVIEW"
    return score, "BLOCK"


def reload_thresholds(config: dict) -> None:
    """
    Hotpatch per-rail thresholds from config dict without restart.
    Called by the SIGHUP handler in api/main.py alongside RulesEngine.reload().

    config must contain a 'decision_thresholds' key with the same structure
    as _THRESHOLDS (dict of rail → {allow: int, block: int}).
    """
    updates = config.get("decision_thresholds", {})
    _THRESHOLDS.update(updates)
