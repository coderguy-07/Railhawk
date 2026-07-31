"""
YAML-driven rules engine — Layer 1 of the 3-layer decision stack.

Hotpatch: rules reloaded on SIGHUP (no redeploy).
Returns: (action, [triggered_rules]) where action = HARD_BLOCK | SOFT_BLOCK | PASS
HARD_BLOCK skips ML entirely.
"""
from __future__ import annotations

import signal
from pathlib import Path
from typing import Any

import structlog
import yaml

log = structlog.get_logger(__name__)

Action = str  # "HARD_BLOCK" | "SOFT_BLOCK" | "PASS"

HARD_BLOCK = "HARD_BLOCK"
SOFT_BLOCK = "SOFT_BLOCK"
PASS = "PASS"


# ── Rule evaluation ───────────────────────────────────────────────────────────

def _evaluate_condition(condition: dict, features: dict[str, float]) -> bool:
    ctype = condition.get("type", "single")

    if ctype == "single":
        return _eval_single(condition, features)

    if ctype == "composite":
        logic = condition.get("logic", "AND")
        sub = condition.get("sub_conditions", [])
        results = [_eval_single(c, features) for c in sub]
        if logic == "AND":
            return all(results)
        if logic == "OR":
            return any(results)
        return False

    return False


def _eval_single(cond: dict, features: dict[str, float]) -> bool:
    field = cond.get("field", "")
    operator = cond.get("operator", "gt")
    threshold = float(cond.get("threshold", 0))

    value = features.get(field)
    if value is None:
        return False

    value = float(value)
    if operator == "gt":
        return value > threshold
    if operator == "gte":
        return value >= threshold
    if operator == "lt":
        return value < threshold
    if operator == "lte":
        return value <= threshold
    if operator == "eq":
        return value == threshold
    if operator == "neq":
        return value != threshold
    return False


# ── Rules Engine ─────────────────────────────────────────────────────────────

class RulesEngine:
    """
    Loads fraud rules from YAML. Reloads on SIGHUP (hotpatch).
    Thread-safe: rules dict replaced atomically on reload.
    """

    def __init__(self, config_path: Path) -> None:
        self._config_path = config_path
        self._rules: list[dict] = []
        self.reload()
        signal.signal(signal.SIGHUP, lambda sig, frame: self.reload())

    def reload(self) -> None:
        try:
            with open(self._config_path) as f:
                config = yaml.safe_load(f)
            self._rules = [r for r in config.get("rules", []) if r.get("enabled", True)]
            log.info("rules_loaded", count=len(self._rules), path=str(self._config_path))
        except Exception as e:
            log.error("rules_reload_failed", error=str(e))

    def evaluate(
        self,
        features: dict[str, float],
        rail: str,
        blocklist_hits: dict[str, bool],
    ) -> tuple[Action, list[dict[str, Any]]]:
        """
        Evaluate all rules against features.

        Returns:
            (action, triggered_rules_list)
            action = HARD_BLOCK (skip ML) | SOFT_BLOCK (route to REVIEW) | PASS
        """
        triggered: list[dict[str, Any]] = []

        # Blocklist check first (O(1))
        for entity, is_blocked in blocklist_hits.items():
            if is_blocked:
                rule = {
                    "rule_id": f"BL_{entity.upper()}",
                    "reason_code": f"BL_{entity.upper()}_001",
                    "action": HARD_BLOCK,
                    "description": f"{entity} is on blocklist",
                }
                triggered.append(rule)
                return HARD_BLOCK, triggered

        # YAML rules
        hard_block_rules: list[dict] = []
        soft_block_rules: list[dict] = []

        for rule in self._rules:
            # Rail filter: skip rule if it targets a different rail
            rule_rail = rule.get("rail")
            if rule_rail and rule_rail != rail:
                continue

            if _evaluate_condition(rule.get("condition", {}), features):
                entry = {
                    "rule_id": rule["id"],
                    "reason_code": rule.get("reason_code", rule["id"]),
                    "action": rule["action"],
                    "description": rule.get("description", ""),
                }
                if rule["action"] == HARD_BLOCK:
                    hard_block_rules.append(entry)
                else:
                    soft_block_rules.append(entry)

        if hard_block_rules:
            triggered.extend(hard_block_rules)
            return HARD_BLOCK, triggered

        if soft_block_rules:
            triggered.extend(soft_block_rules)
            return SOFT_BLOCK, triggered

        return PASS, []

    @property
    def rule_count(self) -> int:
        return len(self._rules)
