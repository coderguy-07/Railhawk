"""Unit tests for data cleaning pipeline — Polars DataFrames, no I/O."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from fraud_detection.src.data.cleaner import (
    clean,
    coerce_schema,
    dedup,
    filter_amount_outliers,
    filter_label_maturity,
    filter_test_transactions,
    normalise_timestamps,
)


def _make_df(**cols) -> pl.DataFrame:
    return pl.DataFrame(cols)


class TestDedup:
    def test_removes_duplicate_ids(self):
        df = _make_df(transaction_id=["txn_1", "txn_1", "txn_2"])
        result = dedup(df)
        assert len(result) == 2
        assert result["transaction_id"].to_list() == ["txn_1", "txn_2"]

    def test_keeps_first_occurrence(self):
        df = _make_df(transaction_id=["dup", "dup"], value=[10, 20])
        result = dedup(df)
        assert result["value"][0] == 10

    def test_no_duplicates_unchanged(self):
        df = _make_df(transaction_id=["a", "b", "c"])
        result = dedup(df)
        assert len(result) == 3

    def test_missing_key_column_returns_unchanged(self):
        """If the key column is absent, return df unchanged."""
        df = _make_df(amount=[100, 200])
        result = dedup(df, key="transaction_id")
        assert len(result) == 2

    def test_custom_key(self):
        df = _make_df(session_id=["s1", "s1", "s2"], amount=[1, 2, 3])
        result = dedup(df, key="session_id")
        assert len(result) == 2


class TestNormaliseTimestamps:
    def test_parses_iso_timestamps(self):
        df = _make_df(timestamp_utc=["2026-08-01T10:00:00", "2026-08-02T12:00:00"])
        result = normalise_timestamps(df)
        assert result["timestamp_utc"].dtype == pl.Datetime

    def test_drops_null_timestamps(self):
        df = pl.DataFrame({
            "timestamp_utc": ["2026-08-01T10:00:00", None, "invalid"],
        })
        result = normalise_timestamps(df)
        # "invalid" parses to null with strict=False
        assert len(result) <= 1  # only the valid row

    def test_missing_ts_column_returns_unchanged(self):
        df = _make_df(amount=[100, 200])
        result = normalise_timestamps(df, ts_col="timestamp_utc")
        assert len(result) == 2


class TestFilterTestTransactions:
    def test_removes_amount_1(self):
        df = _make_df(amount_inr=[1.0, 500.0, 1000.0])
        result = filter_test_transactions(df)
        assert 1.0 not in result["amount_inr"].to_list()

    def test_removes_amount_001(self):
        df = _make_df(amount_inr=[0.01, 500.0])
        result = filter_test_transactions(df)
        assert len(result) == 1

    def test_removes_test_prefix_ids(self):
        df = _make_df(transaction_id=["test_001", "txn_real_001", "test_002"])
        result = filter_test_transactions(df)
        assert len(result) == 1
        assert result["transaction_id"][0] == "txn_real_001"

    def test_combined_filter(self):
        """Both filters applied: test_ prefix AND ₹1.00 amount removed."""
        df = _make_df(
            transaction_id=["test_001", "txn_002", "txn_003"],
            amount_inr=[500.0, 1.0, 2000.0],
        )
        result = filter_test_transactions(df)
        assert len(result) == 1
        assert result["transaction_id"][0] == "txn_003"

    def test_no_test_transactions_unchanged(self):
        df = _make_df(transaction_id=["txn_a", "txn_b"], amount_inr=[500.0, 1000.0])
        result = filter_test_transactions(df)
        assert len(result) == 2

    def test_missing_columns_no_error(self):
        """Columns absent → no filter applied, no exception."""
        df = _make_df(other_col=[1, 2, 3])
        result = filter_test_transactions(df)
        assert len(result) == 3


class TestFilterAmountOutliers:
    def test_removes_below_min(self):
        df = _make_df(amount_inr=[0.001, 100.0, 500.0])
        result = filter_amount_outliers(df, min_amount=0.01)
        assert 0.001 not in result["amount_inr"].to_list()

    def test_removes_above_max(self):
        df = _make_df(amount_inr=[100.0, 500.0, 20_000_000.0])
        result = filter_amount_outliers(df, max_amount=10_000_000.0)
        assert 20_000_000.0 not in result["amount_inr"].to_list()

    def test_boundary_values_kept(self):
        """Min and max values are inclusive."""
        df = _make_df(amount_inr=[0.01, 500.0, 10_000_000.0])
        result = filter_amount_outliers(df, min_amount=0.01, max_amount=10_000_000.0)
        assert len(result) == 3

    def test_missing_column_returns_unchanged(self):
        df = _make_df(other=[1, 2, 3])
        result = filter_amount_outliers(df, col="amount_inr")
        assert len(result) == 3


class TestFilterLabelMaturity:
    def _ts_df(self, dates: list[str]) -> pl.DataFrame:
        return pl.DataFrame({
            "timestamp_utc": pl.Series(dates).str.to_datetime(),
            "is_fraud": [0] * len(dates),
        })

    def test_removes_recent_rows(self):
        """Rows within last 14 days of max timestamp excluded."""
        # max date is Aug 15. cutoff = Aug 1. Aug 10 and Aug 15 should be removed.
        df = self._ts_df(["2026-07-01T00:00:00", "2026-07-30T00:00:00", "2026-08-10T00:00:00", "2026-08-15T00:00:00"])
        result = filter_label_maturity(df, cutoff_days=14)
        # cutoff = Aug 15 - 14d = Aug 1. Rows < Aug 1 kept → only Jul 1 and Jul 30
        assert len(result) == 2

    def test_no_is_fraud_col_returns_unchanged(self):
        """Without is_fraud column, skip filter (inference mode)."""
        df = pl.DataFrame({
            "timestamp_utc": pl.Series(["2026-08-01T00:00:00"]).str.to_datetime(),
        })
        result = filter_label_maturity(df, cutoff_days=14)
        assert len(result) == 1

    def test_no_ts_col_returns_unchanged(self):
        """Without timestamp column, skip filter."""
        df = _make_df(is_fraud=[0, 1])
        result = filter_label_maturity(df, ts_col="timestamp_utc", cutoff_days=14)
        assert len(result) == 2


class TestCoerceSchema:
    def test_casts_float_columns(self):
        df = _make_df(amount_inr=["100", "200", None])
        result = coerce_schema(df)
        assert result["amount_inr"].dtype == pl.Float64
        assert result["amount_inr"][2] == 0.0

    def test_casts_int_columns(self):
        df = _make_df(is_fraud=["0", "1", None])
        result = coerce_schema(df)
        assert result["is_fraud"].dtype == pl.Int8
        assert result["is_fraud"][2] == 0

    def test_missing_columns_no_error(self):
        """Coerce gracefully ignores absent columns."""
        df = _make_df(other=[1, 2, 3])
        result = coerce_schema(df)
        assert len(result) == 3


class TestCleanPipeline:
    def test_full_pipeline_removes_duplicates_and_test(self):
        df = pl.DataFrame({
            "transaction_id": ["txn_1", "txn_1", "test_001", "txn_2"],
            "timestamp_utc": ["2026-01-01T10:00:00"] * 4,
            "amount_inr": [500.0, 500.0, 1.0, 2000.0],
            "is_fraud": [0, 0, 0, 1],
        })
        result = clean(df, cutoff_days=0, is_training=False)
        # dedup: txn_1 kept once; test_001 removed
        assert "test_001" not in result["transaction_id"].to_list()
        ids = result["transaction_id"].to_list()
        assert ids.count("txn_1") == 1

    def test_inference_mode_skips_label_maturity(self):
        """is_training=False skips label maturity filter."""
        df = pl.DataFrame({
            "transaction_id": ["txn_recent"],
            "timestamp_utc": ["2026-08-14T10:00:00"],
            "amount_inr": [500.0],
            "is_fraud": [0],
        })
        result = clean(df, cutoff_days=14, is_training=False)
        assert len(result) == 1
