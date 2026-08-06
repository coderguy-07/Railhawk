"""
Redis Tier-2 profile backfill from historical Parquet data.

Aggregates per-entity stats from transaction history and writes HSET
profiles to Redis so the inference API has non-zero tier-2 features from
day one instead of cold-starting with all-zero profiles.

Writes (with TTL = 30 days):
  user:{customer_id_hash}:profile     → behavioral stats
  agent:{agent_id}:risk               → agent risk signals
  beneficiary:{bene_id}:profile       → mule detection signals
  merchant:{merchant_id}:signals      → merchant fraud rate
  bin:{bin_code}:signals              → BIN fraud rate

Usage:
    python fraud_detection/scripts/backfill_redis_profiles.py \\
        --data data/processed

Environment variables:
    REDIS_URL       (default: redis://localhost:6379/0)
    BACKFILL_TTL    Profile TTL in seconds (default: 2592000 = 30 days)
    BATCH_SIZE      Pipeline batch size per flush (default: 500)
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import click
import numpy as np
import polars as pl
import structlog
from redis.asyncio import ConnectionPool, Redis

log = structlog.get_logger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
TTL = int(os.getenv("BACKFILL_TTL", str(30 * 24 * 3600)))
BATCH = int(os.getenv("BATCH_SIZE", "500"))

DEFAULT_DATA = Path(__file__).parents[2] / "data" / "processed"


# ── Aggregation helpers ───────────────────────────────────────────────────────

def _agg_user_profiles(df: pl.DataFrame) -> dict[str, dict]:
    """Per-customer aggregates → user:{hash}:profile fields."""
    if "customer_id_hash" not in df.columns:
        return {}

    cols = {"customer_id_hash"}
    optionals = {
        "amount_inr": ["mean", "max"],
        "txn_count": None,          # computed from count
        "timestamp_utc": ["max"],   # last_txn_ts
        "txn_lat": ["last"],
        "txn_lon": ["last"],
        "is_fraud": ["mean"],       # fraud_rate proxy
    }
    present = [c for c in ["amount_inr", "timestamp_utc", "txn_lat", "txn_lon", "is_fraud"]
               if c in df.columns]

    agg_exprs = [pl.count("customer_id_hash").alias("txn_count_30d")]
    if "amount_inr" in df.columns:
        agg_exprs += [
            pl.col("amount_inr").mean().alias("avg_amount_30d"),
            pl.col("amount_inr").max().alias("max_amount_30d"),
            pl.col("amount_inr").std().alias("std_amount_30d"),
        ]
    if "timestamp_utc" in df.columns:
        agg_exprs.append(pl.col("timestamp_utc").max().alias("last_txn_ts"))
    if "txn_lat" in df.columns:
        agg_exprs.append(pl.col("txn_lat").last().alias("last_cp_lat"))
    if "txn_lon" in df.columns:
        agg_exprs.append(pl.col("txn_lon").last().alias("last_cp_lon"))
    if "is_fraud" in df.columns:
        agg_exprs.append(pl.col("is_fraud").mean().alias("fraud_rate_30d"))

    grouped = df.group_by("customer_id_hash").agg(agg_exprs)

    profiles: dict[str, dict] = {}
    for row in grouped.to_dicts():
        cid = row.pop("customer_id_hash")
        if not cid:
            continue
        profiles[f"user:{cid}:profile"] = {k: str(v) for k, v in row.items() if v is not None}
    return profiles


def _agg_agent_profiles(df: pl.DataFrame) -> dict[str, dict]:
    """Per-agent aggregates → agent:{id}:risk fields."""
    if "agent_id" not in df.columns:
        return {}

    agg_exprs = [pl.count("agent_id").alias("txn_count_30d")]
    if "amount_inr" in df.columns:
        agg_exprs += [
            pl.col("amount_inr").std().alias("amount_variance"),
            pl.col("amount_inr").mean().alias("avg_amount"),
        ]
    if "is_fraud" in df.columns:
        agg_exprs.append(pl.col("is_fraud").mean().alias("chargeback_rate_30d"))
    if "biometric_quality_score" in df.columns:
        # success = quality_score > 0.5 → proxy for biometric_success_rate
        agg_exprs.append(
            (pl.col("biometric_quality_score") > 0.5).mean().alias("biometric_success_rate")
        )
    if "customer_id_hash" in df.columns:
        agg_exprs.append(pl.col("customer_id_hash").n_unique().alias("unique_customers_30d"))

    grouped = df.filter(pl.col("agent_id").is_not_null()).group_by("agent_id").agg(agg_exprs)

    profiles: dict[str, dict] = {}
    for row in grouped.to_dicts():
        aid = row.pop("agent_id")
        if not aid:
            continue
        # Compute risk_score heuristic: chargeback_rate weighted proxy
        cr = float(row.get("chargeback_rate_30d") or 0.0)
        bsr = float(row.get("biometric_success_rate") or 0.85)
        risk_score = min(1.0, cr * 10 + (0.05 if bsr > 0.99 else 0.0))
        row["risk_score"] = str(round(risk_score, 4))
        row["days_since_onboarding"] = "365"  # unknown from txn data; conservative default
        profiles[f"agent:{aid}:risk"] = {k: str(v) for k, v in row.items() if v is not None}
    return profiles


def _agg_beneficiary_profiles(df: pl.DataFrame) -> dict[str, dict]:
    """Per-beneficiary aggregates → beneficiary:{hash}:profile fields."""
    if "beneficiary_account_hash" not in df.columns:
        return {}

    dmt = df.filter(pl.col("rail") == "dmt") if "rail" in df.columns else df

    agg_exprs = [pl.col("customer_id_hash").n_unique().alias("n_senders_24h")]
    if "amount_inr" in df.columns:
        agg_exprs.append(pl.col("amount_inr").sum().alias("total_inflow_24h"))
    if "is_fraud" in df.columns:
        agg_exprs.append(pl.col("is_fraud").mean().alias("fraud_rate"))

    grouped = dmt.filter(
        pl.col("beneficiary_account_hash").is_not_null()
    ).group_by("beneficiary_account_hash").agg(agg_exprs)

    profiles: dict[str, dict] = {}
    for row in grouped.to_dicts():
        bid = row.pop("beneficiary_account_hash")
        if not bid:
            continue
        profiles[f"beneficiary:{bid}:profile"] = {
            k: str(v) for k, v in row.items() if v is not None
        }
    return profiles


def _agg_merchant_profiles(df: pl.DataFrame) -> dict[str, dict]:
    """Per-merchant aggregates → merchant:{id}:signals fields."""
    if "merchant_id" not in df.columns:
        return {}

    agg_exprs = [pl.count("merchant_id").alias("txn_count_30d")]
    if "is_fraud" in df.columns:
        agg_exprs.append(pl.col("is_fraud").mean().alias("fraud_rate_30d"))

    grouped = df.filter(pl.col("merchant_id").is_not_null()).group_by("merchant_id").agg(agg_exprs)

    profiles: dict[str, dict] = {}
    for row in grouped.to_dicts():
        mid = row.pop("merchant_id")
        if not mid:
            continue
        profiles[f"merchant:{mid}:signals"] = {k: str(v) for k, v in row.items() if v is not None}
    return profiles


def _agg_bin_profiles(df: pl.DataFrame) -> dict[str, dict]:
    """Per-BIN aggregates → bin:{code}:signals fields."""
    if "bin_8" not in df.columns:
        return {}

    agg_exprs = [pl.count("bin_8").alias("txn_count_30d")]
    if "is_fraud" in df.columns:
        agg_exprs.append(pl.col("is_fraud").mean().alias("fraud_rate_30d"))

    grouped = df.filter(pl.col("bin_8").is_not_null()).group_by("bin_8").agg(agg_exprs)

    profiles: dict[str, dict] = {}
    for row in grouped.to_dicts():
        bin_code = row.pop("bin_8")
        if not bin_code:
            continue
        profiles[f"bin:{bin_code}:signals"] = {k: str(v) for k, v in row.items() if v is not None}
    return profiles


# ── Redis write ───────────────────────────────────────────────────────────────

async def _flush_profiles(redis: Redis, profiles: dict[str, dict], ttl: int) -> int:
    """Write all profiles in pipeline batches. Returns count written."""
    written = 0
    keys = list(profiles.keys())
    for i in range(0, len(keys), BATCH):
        chunk = keys[i: i + BATCH]
        async with redis.pipeline(transaction=False) as pipe:
            for key in chunk:
                pipe.hset(key, mapping=profiles[key])
                pipe.expire(key, ttl)
            await pipe.execute()
        written += len(chunk)
        log.info("backfill_batch_written", offset=i, written=written)
    return written


async def run_backfill(data_path: Path) -> None:
    log.info("backfill_start", data_path=str(data_path))

    parquet_files = list(data_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {data_path}")

    df = pl.concat([pl.read_parquet(f) for f in parquet_files])
    log.info("backfill_data_loaded", rows=len(df), cols=df.columns)

    pool = ConnectionPool.from_url(REDIS_URL, max_connections=10, decode_responses=False)
    redis = Redis(connection_pool=pool)

    try:
        all_profiles: dict[str, dict] = {}
        all_profiles.update(_agg_user_profiles(df))
        all_profiles.update(_agg_agent_profiles(df))
        all_profiles.update(_agg_beneficiary_profiles(df))
        all_profiles.update(_agg_merchant_profiles(df))
        all_profiles.update(_agg_bin_profiles(df))

        log.info("backfill_profiles_computed", total_keys=len(all_profiles))
        written = await _flush_profiles(redis, all_profiles, TTL)
        log.info("backfill_complete", written=written, ttl_secs=TTL)
    finally:
        await redis.aclose()


@click.command()
@click.option("--data", type=click.Path(exists=True), default=str(DEFAULT_DATA))
def main(data: str) -> None:
    asyncio.run(run_backfill(Path(data)))


if __name__ == "__main__":
    main()
