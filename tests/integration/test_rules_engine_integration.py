"""
Integration tests for RulesEngine loading from the production fraud_rules.yaml.

Tests the real YAML loading, rule evaluation math, and hotpatch reload.
Skipped on Windows (no SIGHUP signal support in RulesEngine.__init__).
"""
from __future__ import annotations

import platform
import signal
import tempfile
from pathlib import Path

import pytest
import yaml

from fraud_detection.src.models.rules_engine import HARD_BLOCK, PASS, SOFT_BLOCK, RulesEngine

if platform.system() == "Windows":
    pytest.skip(
        "RulesEngine registers SIGHUP which is not available on Windows — "
        "run integration tests on Linux/macOS or in the CI Docker runner.",
        allow_module_level=True,
    )

RULES_YAML = Path(__file__).parents[2] / "configs" / "fraud_rules.yaml"


@pytest.fixture(scope="module")
def engine() -> RulesEngine:
    """Real RulesEngine loaded from production fraud_rules.yaml."""
    return RulesEngine(RULES_YAML)


# ── Load / rule_count ─────────────────────────────────────────────────────────

class TestRulesEngineLoad:
    def test_rule_count_positive(self, engine: RulesEngine):
        """Production YAML has at least one enabled rule."""
        assert engine.rule_count > 0

    def test_rule_count_matches_enabled_entries(self):
        """rule_count equals the number of enabled: true rules in the YAML."""
        with open(RULES_YAML) as f:
            config = yaml.safe_load(f)
        enabled_count = sum(1 for r in config.get("rules", []) if r.get("enabled", True))
        engine = RulesEngine(RULES_YAML)
        assert engine.rule_count == enabled_count


# ── AEPS ghost transaction ────────────────────────────────────────────────────

class TestAEPSGhostTxnRule:
    def test_ghost_txn_all_conditions_met_hard_block(self, engine: RulesEngine):
        """All 3 ghost conditions true (duration<10, quality≥99.5, attempts==1) → HARD_BLOCK."""
        features = {
            "session_duration_seconds": 5.0,
            "biometric_quality_score": 100.0,
            "biometric_attempt_count": 1.0,
        }
        action, triggered = engine.evaluate(features, rail="aeps", blocklist_hits={})
        assert action == HARD_BLOCK
        assert any(r["rule_id"] == "aeps_ghost_txn" for r in triggered)

    def test_ghost_txn_long_duration_passes(self, engine: RulesEngine):
        """Duration ≥ 10s → ghost rule does NOT fire (legitimate session)."""
        features = {
            "session_duration_seconds": 45.0,
            "biometric_quality_score": 100.0,
            "biometric_attempt_count": 1.0,
        }
        action, _ = engine.evaluate(features, rail="aeps", blocklist_hits={})
        # The aeps_ghost_txn rule should not fire; other rules may or may not
        triggered_ids = []
        _, triggered = engine.evaluate(features, rail="aeps", blocklist_hits={})
        assert not any(r["rule_id"] == "aeps_ghost_txn" for r in triggered)


# ── Velocity rules ────────────────────────────────────────────────────────────

class TestVelocityRules:
    def test_card_velocity_6_per_minute_hard_block(self, engine: RulesEngine):
        """card_txn_count_1m = 6 (> threshold 5) → HARD_BLOCK on velocity_card_per_minute."""
        features = {"card_txn_count_1m": 6.0}
        action, triggered = engine.evaluate(features, rail="upi", blocklist_hits={})
        assert action == HARD_BLOCK
        assert any(r["rule_id"] == "velocity_card_per_minute" for r in triggered)

    def test_card_velocity_5_passes(self, engine: RulesEngine):
        """card_txn_count_1m == 5 (at threshold, NOT above) → rule does not fire."""
        features = {"card_txn_count_1m": 5.0}
        _, triggered = engine.evaluate(features, rail="upi", blocklist_hits={})
        assert not any(r["rule_id"] == "velocity_card_per_minute" for r in triggered)

    def test_bin_attack_30s_threshold(self, engine: RulesEngine):
        """card_txn_count_30s > 3 → HARD_BLOCK on velocity_card_per_30s."""
        features = {"card_txn_count_30s": 4.0}
        action, triggered = engine.evaluate(features, rail="cards", blocklist_hits={})
        assert action == HARD_BLOCK
        assert any(r["rule_id"] == "velocity_card_per_30s" for r in triggered)


# ── Blocklist shortcut ────────────────────────────────────────────────────────

class TestBlocklistEvaluation:
    def test_blocklist_hit_hard_blocks_before_yaml_rules(self, engine: RulesEngine):
        """blocklist_hits with any True → HARD_BLOCK immediately (before YAML rules run)."""
        features = {}  # No rule conditions met, but blocklist takes precedence
        action, triggered = engine.evaluate(
            features, rail="upi", blocklist_hits={"card": True}
        )
        assert action == HARD_BLOCK
        assert triggered[0]["rule_id"].startswith("BL_")

    def test_no_blocklist_no_rule_match_passes(self, engine: RulesEngine):
        """No blocklist hits, no rule conditions met → PASS."""
        features = {}
        action, triggered = engine.evaluate(features, rail="upi", blocklist_hits={})
        assert action == PASS
        assert triggered == []


# ── Rail filtering ────────────────────────────────────────────────────────────

class TestRailFiltering:
    def test_aeps_rule_not_triggered_on_upi_rail(self, engine: RulesEngine):
        """Ghost txn features on rail='upi' → aeps_ghost_txn rule is skipped."""
        features = {
            "session_duration_seconds": 5.0,
            "biometric_quality_score": 100.0,
            "biometric_attempt_count": 1.0,
        }
        _, triggered = engine.evaluate(features, rail="upi", blocklist_hits={})
        assert not any(r["rule_id"] == "aeps_ghost_txn" for r in triggered)

    def test_upi_rule_not_triggered_on_dmt_rail(self, engine: RulesEngine):
        """UPI-specific rule features on rail='dmt' → upi_new_vpa_high_amount skipped."""
        features = {
            "vpa_receiver_is_new": 1.0,
            "amount_inr": 75000.0,
        }
        _, triggered = engine.evaluate(features, rail="dmt", blocklist_hits={})
        assert not any(r["rule_id"] == "upi_new_vpa_high_amount" for r in triggered)


# ── Hotpatch reload ───────────────────────────────────────────────────────────

class TestRulesEngineReload:
    def test_reload_with_modified_yaml_changes_rule_count(self):
        """reload() picks up a new YAML file written to disk."""
        minimal_yaml = {
            "rules": [
                {
                    "id": "test_only_rule",
                    "enabled": True,
                    "condition": {"type": "single", "field": "x", "operator": "gt", "threshold": 0},
                    "action": "HARD_BLOCK",
                    "reason_code": "TEST_001",
                }
            ]
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as tmp:
            yaml.dump(minimal_yaml, tmp)
            tmp_path = Path(tmp.name)

        try:
            tmp_engine = RulesEngine(tmp_path)
            assert tmp_engine.rule_count == 1

            # Write a second rule and reload
            minimal_yaml["rules"].append({
                "id": "test_rule_2",
                "enabled": True,
                "condition": {"type": "single", "field": "y", "operator": "gt", "threshold": 0},
                "action": "SOFT_BLOCK",
                "reason_code": "TEST_002",
            })
            with open(tmp_path, "w") as f:
                yaml.dump(minimal_yaml, f)

            tmp_engine.reload()
            assert tmp_engine.rule_count == 2
        finally:
            tmp_path.unlink(missing_ok=True)
