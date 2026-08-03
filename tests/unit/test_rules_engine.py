"""Unit tests for YAML-driven RulesEngine."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from fraud_detection.src.models.rules_engine import (
    HARD_BLOCK,
    PASS,
    SOFT_BLOCK,
    RulesEngine,
    _eval_single,
    _evaluate_condition,
)


# ── YAML fixtures ─────────────────────────────────────────────────────────────

MINIMAL_RULES = {
    "rules": [
        {
            "id": "vel_test",
            "enabled": True,
            "condition": {"type": "single", "field": "card_txn_count_1m", "operator": "gt", "threshold": 5},
            "action": "HARD_BLOCK",
            "reason_code": "VEL_001",
            "description": "Card velocity",
        },
        {
            "id": "soft_test",
            "enabled": True,
            "condition": {"type": "single", "field": "amount_inr", "operator": "gt", "threshold": 90000},
            "action": "SOFT_BLOCK",
            "reason_code": "AMT_001",
            "description": "High amount review",
        },
        {
            "id": "disabled_rule",
            "enabled": False,
            "condition": {"type": "single", "field": "always_one", "operator": "eq", "threshold": 1},
            "action": "HARD_BLOCK",
            "reason_code": "DIS_001",
            "description": "Never fires — disabled",
        },
    ]
}

COMPOSITE_AND_RULES = {
    "rules": [
        {
            "id": "composite_and",
            "enabled": True,
            "condition": {
                "type": "composite",
                "logic": "AND",
                "sub_conditions": [
                    {"field": "session_duration_seconds", "operator": "lt", "threshold": 10},
                    {"field": "biometric_quality_score", "operator": "gte", "threshold": 99.5},
                    {"field": "biometric_attempt_count", "operator": "eq", "threshold": 1},
                ],
            },
            "action": "HARD_BLOCK",
            "reason_code": "AEPS_001",
            "description": "Ghost transaction",
        }
    ]
}

COMPOSITE_OR_RULES = {
    "rules": [
        {
            "id": "composite_or",
            "enabled": True,
            "condition": {
                "type": "composite",
                "logic": "OR",
                "sub_conditions": [
                    {"field": "flag_a", "operator": "eq", "threshold": 1},
                    {"field": "flag_b", "operator": "eq", "threshold": 1},
                ],
            },
            "action": "SOFT_BLOCK",
            "reason_code": "OR_001",
        }
    ]
}

RAIL_SPECIFIC_RULES = {
    "rules": [
        {
            "id": "aeps_only",
            "enabled": True,
            "rail": "aeps",
            "condition": {"type": "single", "field": "agent_txn_count_1h", "operator": "gt", "threshold": 30},
            "action": "SOFT_BLOCK",
            "reason_code": "AGT_001",
        }
    ]
}


def write_rules(rules_dict: dict) -> Path:
    """Write a rules dict to a temp YAML file, return its path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(rules_dict, f)
    f.close()
    return Path(f.name)


@pytest.fixture
def engine():
    path = write_rules(MINIMAL_RULES)
    return RulesEngine(path)


@pytest.fixture
def engine_composite_and():
    path = write_rules(COMPOSITE_AND_RULES)
    return RulesEngine(path)


@pytest.fixture
def engine_composite_or():
    path = write_rules(COMPOSITE_OR_RULES)
    return RulesEngine(path)


@pytest.fixture
def engine_rail():
    path = write_rules(RAIL_SPECIFIC_RULES)
    return RulesEngine(path)


# ── Unit tests for eval helpers ───────────────────────────────────────────────

class TestEvalSingle:
    def test_gt_true(self):
        """field > threshold returns True."""
        assert _eval_single({"field": "x", "operator": "gt", "threshold": 5}, {"x": 6.0}) is True

    def test_gt_false(self):
        assert _eval_single({"field": "x", "operator": "gt", "threshold": 5}, {"x": 5.0}) is False

    def test_gte_equal(self):
        assert _eval_single({"field": "x", "operator": "gte", "threshold": 5}, {"x": 5.0}) is True

    def test_lt_true(self):
        assert _eval_single({"field": "x", "operator": "lt", "threshold": 10}, {"x": 5.0}) is True

    def test_eq_true(self):
        assert _eval_single({"field": "x", "operator": "eq", "threshold": 1}, {"x": 1.0}) is True

    def test_neq_true(self):
        assert _eval_single({"field": "x", "operator": "neq", "threshold": 1}, {"x": 2.0}) is True

    def test_missing_field_returns_false(self):
        """Missing feature key → False (not an exception)."""
        assert _eval_single({"field": "missing", "operator": "gt", "threshold": 0}, {}) is False


class TestEvaluateCondition:
    def test_single_condition(self):
        """Single condition delegates to _eval_single."""
        cond = {"type": "single", "field": "x", "operator": "gt", "threshold": 0}
        assert _evaluate_condition(cond, {"x": 1.0}) is True

    def test_composite_and_both_true(self):
        cond = {
            "type": "composite", "logic": "AND",
            "sub_conditions": [
                {"field": "a", "operator": "gt", "threshold": 0},
                {"field": "b", "operator": "gt", "threshold": 0},
            ],
        }
        assert _evaluate_condition(cond, {"a": 1.0, "b": 1.0}) is True

    def test_composite_and_one_false(self):
        """AND with one false sub-condition → False."""
        cond = {
            "type": "composite", "logic": "AND",
            "sub_conditions": [
                {"field": "a", "operator": "gt", "threshold": 0},
                {"field": "b", "operator": "gt", "threshold": 0},
            ],
        }
        assert _evaluate_condition(cond, {"a": 1.0, "b": 0.0}) is False

    def test_composite_or_one_true(self):
        """OR with one true sub-condition → True."""
        cond = {
            "type": "composite", "logic": "OR",
            "sub_conditions": [
                {"field": "a", "operator": "eq", "threshold": 1},
                {"field": "b", "operator": "eq", "threshold": 1},
            ],
        }
        assert _evaluate_condition(cond, {"a": 0.0, "b": 1.0}) is True

    def test_composite_or_all_false(self):
        cond = {
            "type": "composite", "logic": "OR",
            "sub_conditions": [
                {"field": "a", "operator": "eq", "threshold": 1},
                {"field": "b", "operator": "eq", "threshold": 1},
            ],
        }
        assert _evaluate_condition(cond, {"a": 0.0, "b": 0.0}) is False


# ── RulesEngine integration ───────────────────────────────────────────────────

class TestRulesEngine:
    def test_loads_rules_from_yaml(self, engine):
        """RulesEngine loads enabled rules from YAML (disabled excluded)."""
        assert engine.rule_count == 2  # disabled_rule excluded

    def test_hard_block_fires(self, engine):
        """HARD_BLOCK rule fires when condition met."""
        action, triggered = engine.evaluate(
            features={"card_txn_count_1m": 6.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == HARD_BLOCK
        assert any(r["rule_id"] == "vel_test" for r in triggered)

    def test_hard_block_not_fire_below_threshold(self, engine):
        """HARD_BLOCK rule does not fire when value is at threshold (not strictly greater)."""
        action, _ = engine.evaluate(
            features={"card_txn_count_1m": 5.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == PASS

    def test_soft_block_fires(self, engine):
        """SOFT_BLOCK rule fires for high amount."""
        action, triggered = engine.evaluate(
            features={"amount_inr": 95000.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == SOFT_BLOCK
        assert any(r["rule_id"] == "soft_test" for r in triggered)

    def test_disabled_rule_never_fires(self, engine):
        """Disabled rule does not fire even when condition is met."""
        action, triggered = engine.evaluate(
            features={"always_one": 1.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == PASS
        assert not any(r["rule_id"] == "disabled_rule" for r in triggered)

    def test_no_rules_fire_on_clean_transaction(self, engine):
        """Clean features → PASS, empty triggered list."""
        action, triggered = engine.evaluate(
            features={"card_txn_count_1m": 1.0, "amount_inr": 500.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == PASS
        assert triggered == []

    def test_hard_block_wins_over_soft_block(self, engine):
        """When both HARD_BLOCK and SOFT_BLOCK conditions met, HARD_BLOCK wins."""
        action, _ = engine.evaluate(
            features={"card_txn_count_1m": 6.0, "amount_inr": 95000.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == HARD_BLOCK

    def test_blocklist_hit_hard_blocks_immediately(self, engine):
        """Blocklisted entity returns HARD_BLOCK before YAML rules evaluated."""
        action, triggered = engine.evaluate(
            features={},
            rail="upi",
            blocklist_hits={"card_hash": True},
        )
        assert action == HARD_BLOCK
        assert triggered[0]["rule_id"].startswith("BL_")

    def test_rail_filter_skips_wrong_rail(self, engine_rail):
        """Rail-specific rule does not fire for a different rail."""
        action, _ = engine_rail.evaluate(
            features={"agent_txn_count_1h": 50.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == PASS

    def test_rail_filter_fires_correct_rail(self, engine_rail):
        """Rail-specific rule fires for its target rail."""
        action, triggered = engine_rail.evaluate(
            features={"agent_txn_count_1h": 50.0},
            rail="aeps",
            blocklist_hits={},
        )
        assert action == SOFT_BLOCK

    def test_composite_and_ghost_txn(self, engine_composite_and):
        """AEPS ghost transaction composite AND rule fires."""
        action, triggered = engine_composite_and.evaluate(
            features={
                "session_duration_seconds": 5.0,
                "biometric_quality_score": 100.0,
                "biometric_attempt_count": 1.0,
            },
            rail="aeps",
            blocklist_hits={},
        )
        assert action == HARD_BLOCK
        assert triggered[0]["reason_code"] == "AEPS_001"

    def test_composite_and_partial_match_passes(self, engine_composite_and):
        """All sub-conditions must be true for AND rule to fire."""
        action, _ = engine_composite_and.evaluate(
            features={
                "session_duration_seconds": 45.0,  # not < 10
                "biometric_quality_score": 100.0,
                "biometric_attempt_count": 1.0,
            },
            rail="aeps",
            blocklist_hits={},
        )
        assert action == PASS

    def test_composite_or_one_true(self, engine_composite_or):
        """OR rule fires when at least one sub-condition is true."""
        action, _ = engine_composite_or.evaluate(
            features={"flag_a": 0.0, "flag_b": 1.0},
            rail="upi",
            blocklist_hits={},
        )
        assert action == SOFT_BLOCK

    def test_reload_uses_new_rules(self):
        """After reload, engine uses updated rules."""
        path = write_rules(MINIMAL_RULES)
        eng = RulesEngine(path)
        assert eng.rule_count == 2

        # Write new rules with higher threshold
        new_rules = {
            "rules": [
                {
                    "id": "vel_test",
                    "enabled": True,
                    "condition": {"type": "single", "field": "card_txn_count_1m",
                                  "operator": "gt", "threshold": 100},
                    "action": "HARD_BLOCK",
                    "reason_code": "VEL_001",
                }
            ]
        }
        path.write_text(yaml.safe_dump(new_rules))
        eng.reload()

        # Old threshold was 5; new is 100 — value 6 should now PASS
        action, _ = eng.evaluate({"card_txn_count_1m": 6.0}, rail="upi", blocklist_hits={})
        assert action == PASS

    def test_load_production_rules_yaml(self):
        """Production configs/fraud_rules.yaml loads without parse errors."""
        rules_path = Path("fraud_detection/configs/fraud_rules.yaml")
        if not rules_path.exists():
            pytest.skip("fraud_rules.yaml not found at expected path")
        eng = RulesEngine(rules_path)
        assert eng.rule_count > 0
