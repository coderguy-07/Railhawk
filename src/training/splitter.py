"""
Temporal train/val/test splitter with purge + embargo gaps.

NEVER use random splits for fraud — velocity features leak across splits.
Schema:
  [Train 70%] [purge 14d] [Val 15%] [embargo 14d] [Test 15%]

Purge gap: removes transactions where velocity features (1h/24h windows)
           computed at val time overlap with train transactions.
Embargo gap: same logic for val→test boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import polars as pl


@dataclass
class TemporalSplit:
    train: pl.DataFrame
    val: pl.DataFrame
    test: pl.DataFrame
    purge_gap_days: int
    embargo_gap_days: int
    train_end: str
    val_start: str
    val_end: str
    test_start: str


def temporal_split(
    df: pl.DataFrame,
    ts_col: str = "timestamp_utc",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_days: int = 14,
    embargo_days: int = 14,
) -> TemporalSplit:
    """
    Split DataFrame by time into train/val/test with purge+embargo gaps.
    test_frac = 1 - train_frac - val_frac (= 0.15 with defaults).
    """
    if ts_col not in df.columns:
        raise ValueError(f"Timestamp column '{ts_col}' not found")

    df = df.sort(ts_col)
    n = len(df)

    # Compute split indices
    train_end_idx = int(n * train_frac)
    val_end_idx = train_end_idx + int(n * val_frac)

    # Get timestamp boundaries
    timestamps = df[ts_col]
    train_end_ts = timestamps[train_end_idx - 1]
    val_end_ts = timestamps[min(val_end_idx - 1, n - 1)]

    # Apply purge gap (train → val boundary)
    val_start_ts = train_end_ts + timedelta(days=purge_days)

    # Apply embargo gap (val → test boundary)
    test_start_ts = val_end_ts + timedelta(days=embargo_days)

    train = df.filter(pl.col(ts_col) <= train_end_ts)
    val = df.filter(
        (pl.col(ts_col) >= val_start_ts) & (pl.col(ts_col) <= val_end_ts)
    )
    test = df.filter(pl.col(ts_col) >= test_start_ts)

    return TemporalSplit(
        train=train,
        val=val,
        test=test,
        purge_gap_days=purge_days,
        embargo_gap_days=embargo_days,
        train_end=str(train_end_ts),
        val_start=str(val_start_ts),
        val_end=str(val_end_ts),
        test_start=str(test_start_ts),
    )


def per_rail_split(
    df: pl.DataFrame,
    rail: str,
    ts_col: str = "timestamp_utc",
    **kwargs,
) -> TemporalSplit:
    """Split data for a single rail."""
    rail_df = df.filter(pl.col("rail") == rail)
    if len(rail_df) < 1000:
        raise ValueError(f"Insufficient data for rail '{rail}': {len(rail_df)} rows")
    return temporal_split(rail_df, ts_col=ts_col, **kwargs)
