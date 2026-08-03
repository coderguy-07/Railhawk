"""Unit tests for AEPS biometric feature extraction — no biometric data stored."""
from __future__ import annotations

import pytest

from fraud_detection.src.features.aeps import compute_aeps_features


class TestGhostTransactionFlag:
    def test_ghost_txn_all_conditions_met(self):
        """duration<10s + quality=100% + attempt=1 → ghost flag = 1."""
        feats = compute_aeps_features(
            biometric_quality_score=100.0,
            biometric_attempt_count=1,
            session_duration_seconds=5.0,
            uidai_response_code="Y",
        )
        assert feats["aeps_ghost_txn_flag"] == 1.0

    def test_ghost_txn_duration_too_long(self):
        """Duration >= 10s — not a ghost txn."""
        feats = compute_aeps_features(
            biometric_quality_score=100.0,
            biometric_attempt_count=1,
            session_duration_seconds=10.0,
            uidai_response_code="Y",
        )
        assert feats["aeps_ghost_txn_flag"] == 0.0

    def test_ghost_txn_quality_not_perfect(self):
        """Quality < 100% — not a ghost txn even if short duration."""
        feats = compute_aeps_features(
            biometric_quality_score=99.9,
            biometric_attempt_count=1,
            session_duration_seconds=5.0,
            uidai_response_code="Y",
        )
        assert feats["aeps_ghost_txn_flag"] == 0.0

    def test_ghost_txn_multiple_attempts(self):
        """Multiple biometric attempts — not a ghost txn."""
        feats = compute_aeps_features(
            biometric_quality_score=100.0,
            biometric_attempt_count=2,
            session_duration_seconds=5.0,
            uidai_response_code="Y",
        )
        assert feats["aeps_ghost_txn_flag"] == 0.0

    def test_real_rural_customer_session(self):
        """Typical rural customer: 45s, quality=82%, 2 attempts → no ghost flag."""
        feats = compute_aeps_features(
            biometric_quality_score=82.0,
            biometric_attempt_count=2,
            session_duration_seconds=45.0,
            uidai_response_code="Y",
        )
        assert feats["aeps_ghost_txn_flag"] == 0.0


class TestBiometricQualityFlags:
    def test_perfect_quality_flag_set(self):
        """Quality = 100.0 → biometric_quality_is_perfect = 1."""
        feats = compute_aeps_features(100.0, 1, 30.0, "Y")
        assert feats["biometric_quality_is_perfect"] == 1.0

    def test_imperfect_quality_flag_clear(self):
        """Quality < 100.0 → biometric_quality_is_perfect = 0."""
        feats = compute_aeps_features(99.5, 1, 30.0, "Y")
        assert feats["biometric_quality_is_perfect"] == 0.0

    def test_session_too_short_flag(self):
        """Duration < 10s → session_too_short = 1."""
        feats = compute_aeps_features(85.0, 2, 8.0, "Y")
        assert feats["session_too_short"] == 1.0

    def test_session_not_too_short(self):
        """Duration >= 10s → session_too_short = 0."""
        feats = compute_aeps_features(85.0, 2, 10.0, "Y")
        assert feats["session_too_short"] == 0.0

    def test_single_attempt_success_flag(self):
        """1 attempt → biometric_single_attempt_success = 1."""
        feats = compute_aeps_features(85.0, 1, 30.0, "Y")
        assert feats["biometric_single_attempt_success"] == 1.0

    def test_multiple_attempts_flag_clear(self):
        """2+ attempts → biometric_single_attempt_success = 0."""
        feats = compute_aeps_features(85.0, 2, 30.0, "Y")
        assert feats["biometric_single_attempt_success"] == 0.0


class TestUidaiResponseCode:
    def test_y_response_auth_not_failed(self):
        """UIDAI response 'Y' = success → uidai_auth_failed = 0."""
        feats = compute_aeps_features(85.0, 1, 30.0, "Y")
        assert feats["uidai_auth_failed"] == 0.0

    def test_n_response_auth_failed(self):
        """UIDAI response 'N' = failure → uidai_auth_failed = 1."""
        feats = compute_aeps_features(85.0, 1, 30.0, "N")
        assert feats["uidai_auth_failed"] == 1.0

    def test_none_response_auth_failed(self):
        """None response → uidai_auth_failed = 1."""
        feats = compute_aeps_features(85.0, 1, 30.0, None)
        assert feats["uidai_auth_failed"] == 1.0

    def test_lowercase_y_case_insensitive(self):
        """Lowercase 'y' also treated as success."""
        feats = compute_aeps_features(85.0, 1, 30.0, "y")
        assert feats["uidai_auth_failed"] == 0.0


class TestNoneInputsGraceful:
    def test_none_quality_defaults_to_zero(self):
        """None biometric_quality_score uses 0.0 default."""
        feats = compute_aeps_features(None, None, None, "Y")
        assert feats["biometric_quality_score"] == 0.0
        assert feats["biometric_attempt_count"] == 1.0
        assert feats["session_duration_seconds"] == 0.0

    def test_none_inputs_no_ghost_flag(self):
        """None inputs: quality=0, attempt=1, duration=0 → duration<10 but quality≠100 → no ghost."""
        feats = compute_aeps_features(None, None, None, "Y")
        # quality = 0.0 (not 100.0) → no ghost
        assert feats["aeps_ghost_txn_flag"] == 0.0


class TestAgentProfileSignals:
    def test_agent_perfect_success_rate_flag(self):
        """Agent with 99%+ success rate → agent_perfect_success_rate = 1."""
        feats = compute_aeps_features(
            85.0, 2, 30.0, "Y",
            agent_profile={"biometric_success_rate": 0.99},
        )
        assert feats["agent_perfect_success_rate"] == 1.0

    def test_agent_normal_success_rate(self):
        """Agent with 85% success rate → agent_perfect_success_rate = 0."""
        feats = compute_aeps_features(
            85.0, 2, 30.0, "Y",
            agent_profile={"biometric_success_rate": 0.85},
        )
        assert feats["agent_perfect_success_rate"] == 0.0

    def test_no_agent_profile_defaults(self):
        """No agent profile → defaults set, no exception."""
        feats = compute_aeps_features(85.0, 2, 30.0, "Y")
        assert "agent_biometric_success_rate" in feats
        assert feats["agent_perfect_success_rate"] == 0.0


class TestAgentVelocitySignals:
    def test_high_throughput_flag(self):
        """agent_txn_count_1h > 30 → agent_high_throughput_flag = 1."""
        feats = compute_aeps_features(
            85.0, 2, 30.0, "Y",
            agent_velocity_features={"agent_txn_count_1h": 31.0, "agent_txn_count_24h": 150.0,
                                      "agent_unique_customers_1h": 25.0},
        )
        assert feats["agent_high_throughput_flag"] == 1.0

    def test_normal_throughput_no_flag(self):
        """agent_txn_count_1h <= 30 → agent_high_throughput_flag = 0."""
        feats = compute_aeps_features(
            85.0, 2, 30.0, "Y",
            agent_velocity_features={"agent_txn_count_1h": 10.0},
        )
        assert feats["agent_high_throughput_flag"] == 0.0

    def test_no_velocity_defaults_zero(self):
        """No velocity features → agent counters all 0.0."""
        feats = compute_aeps_features(85.0, 2, 30.0, "Y")
        assert feats["agent_txn_count_1h"] == 0.0
        assert feats["agent_txn_count_24h"] == 0.0
        assert feats["agent_high_throughput_flag"] == 0.0


class TestReturnedKeys:
    def test_all_core_keys_present_no_optionals(self):
        """Minimal call returns all required keys."""
        feats = compute_aeps_features(85.0, 2, 30.0, "Y")
        required = {
            "biometric_quality_score", "biometric_attempt_count", "session_duration_seconds",
            "aeps_ghost_txn_flag", "biometric_quality_is_perfect", "session_too_short",
            "biometric_single_attempt_success", "uidai_auth_failed",
            "agent_biometric_success_rate", "agent_perfect_success_rate",
            "agent_txn_count_1h", "agent_txn_count_24h",
            "agent_unique_customers_1h", "agent_high_throughput_flag",
        }
        assert required.issubset(set(feats.keys()))
