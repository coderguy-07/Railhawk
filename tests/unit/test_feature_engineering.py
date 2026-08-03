"""Unit tests for feature engineering helpers — pure functions, no I/O."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from fraud_detection.src.features.engineering import (
    _compute_amount_patterns,
    _compute_time_features,
)


class TestComputeTimeFeatures:
    def test_midnight_utc_is_ist_0530(self):
        """UTC 00:00 → IST hour = 5 (approximate, no minutes)."""
        ts = datetime(2026, 8, 1, 0, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["hour_of_day"] == 5.0

    def test_utc_19_is_ist_0_next_day(self):
        """UTC 19:00 → IST hour = (19+5)%24 = 0."""
        ts = datetime(2026, 8, 1, 19, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["hour_of_day"] == 0.0

    def test_odd_hours_before_6am_ist(self):
        """IST hour < 6 → is_odd_hours = 1."""
        ts = datetime(2026, 8, 1, 0, 0, 0, tzinfo=timezone.utc)  # IST 5
        feats = _compute_time_features(ts)
        assert feats["is_odd_hours"] == 1.0

    def test_odd_hours_at_23_ist(self):
        """IST hour >= 23 → is_odd_hours = 1."""
        ts = datetime(2026, 8, 1, 18, 0, 0, tzinfo=timezone.utc)  # IST 23
        feats = _compute_time_features(ts)
        assert feats["is_odd_hours"] == 1.0

    def test_normal_hours_not_odd(self):
        """IST 10am is not odd hours."""
        ts = datetime(2026, 8, 1, 4, 30, 0, tzinfo=timezone.utc)  # IST ~9:30
        feats = _compute_time_features(ts)
        # IST = (4+5)%24 = 9
        assert feats["hour_of_day"] == 9.0
        assert feats["is_odd_hours"] == 0.0

    def test_saturday_is_weekend(self):
        """Saturday (weekday=5) → is_weekend = 1."""
        # 2026-08-01 is a Saturday
        ts = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_weekend"] == 1.0

    def test_monday_not_weekend(self):
        """Monday (weekday=0) → is_weekend = 0."""
        # 2026-07-27 is a Monday
        ts = datetime(2026, 7, 27, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_weekend"] == 0.0

    def test_month_end_day_28(self):
        """Day 28 → is_month_end = 1."""
        ts = datetime(2026, 8, 28, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_month_end"] == 1.0

    def test_not_month_end_day_15(self):
        """Day 15 → is_month_end = 0."""
        ts = datetime(2026, 8, 15, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_month_end"] == 0.0

    def test_salary_day_1st(self):
        """1st of month → is_salary_day = 1."""
        ts = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_salary_day"] == 1.0

    def test_salary_day_31st(self):
        """31st of month → is_salary_day = 1 and is_month_end = 1."""
        ts = datetime(2026, 3, 31, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_salary_day"] == 1.0
        assert feats["is_month_end"] == 1.0

    def test_non_salary_day(self):
        """Day 10 → is_salary_day = 0."""
        ts = datetime(2026, 8, 10, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        assert feats["is_salary_day"] == 0.0

    def test_returns_all_expected_keys(self):
        """All 6 time feature keys present in output."""
        ts = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
        feats = _compute_time_features(ts)
        expected = {"hour_of_day", "day_of_week", "is_weekend", "is_odd_hours", "is_month_end", "is_salary_day"}
        assert expected == set(feats.keys())


class TestComputeAmountPatterns:
    def test_round_10k(self):
        """10000 → amount_round_10k=1 and amount_round_1k=1."""
        feats = _compute_amount_patterns(10000.0)
        assert feats["amount_round_10k"] == 1.0
        assert feats["amount_round_1k"] == 1.0

    def test_round_1k_only(self):
        """1000 → amount_round_1k=1 but amount_round_10k=0."""
        feats = _compute_amount_patterns(1000.0)
        assert feats["amount_round_1k"] == 1.0
        assert feats["amount_round_10k"] == 0.0

    def test_not_round(self):
        """9999.99 → both round flags 0."""
        feats = _compute_amount_patterns(9999.99)
        assert feats["amount_round_1k"] == 0.0
        assert feats["amount_round_10k"] == 0.0

    def test_whole_number_cents_pattern(self):
        """Whole number → amount_cents_pattern = 1."""
        feats = _compute_amount_patterns(500.0)
        assert feats["amount_cents_pattern"] == 1.0

    def test_decimal_cents_pattern(self):
        """500.50 → amount_cents_pattern = 0 (has fractional part)."""
        feats = _compute_amount_patterns(500.50)
        assert feats["amount_cents_pattern"] == 0.0

    def test_returns_all_expected_keys(self):
        """All 3 amount pattern keys present."""
        feats = _compute_amount_patterns(1000.0)
        assert set(feats.keys()) == {"amount_round_1k", "amount_round_10k", "amount_cents_pattern"}

    def test_zero_amount(self):
        """0.0 → all round flags are 1 (0 % anything == 0)."""
        feats = _compute_amount_patterns(0.0)
        assert feats["amount_round_1k"] == 1.0
        assert feats["amount_round_10k"] == 1.0

    def test_typical_aeps_amount(self):
        """₹2000 → round_1k=1, round_10k=0."""
        feats = _compute_amount_patterns(2000.0)
        assert feats["amount_round_1k"] == 1.0
        assert feats["amount_round_10k"] == 0.0

    def test_dmt_structuring_amount(self):
        """₹98000 → round_1k=1, round_10k=0."""
        feats = _compute_amount_patterns(98000.0)
        assert feats["amount_round_1k"] == 1.0
        assert feats["amount_round_10k"] == 0.0

    def test_30k_round_10k(self):
        """₹30000 → both round flags 1."""
        feats = _compute_amount_patterns(30000.0)
        assert feats["amount_round_10k"] == 1.0
        assert feats["amount_round_1k"] == 1.0
