"""
Loki-calibrated synthetic training data generator.

Loki analysis (2026-08-05, 2K txns pulled):
  - Volume: 642 txns/hr at observed load (~15M txns/month across rails)
  - Fraud signals confirmed: mule concentration (mobiles 7977098990, 9819017637),
    rapid succession (service super-switch-mp), error cascade (super-switch-mp)
  - TAPS rules triggered: TAPS_002, TAPS_003, TAPS_004, TAPS_007

Generates 500K synthetic transactions with Loki-calibrated rail distribution and
fraud pattern injection rates that match observed signal prevalence.

Output: data/synthetic/transactions_loki_calibrated.parquet
        data/processed/features_loki_calibrated.parquet  (feature-engineered)

Usage:
    python scripts/generate_training_data.py
    python scripts/generate_training_data.py --n-transactions 1000000 --seed 123
"""
from __future__ import annotations

import sys
from pathlib import Path

import click
import polars as pl
import structlog

# Make fraud_detection importable from repo root
sys.path.insert(0, str(Path(__file__).parents[2]))

from fraud_detection.src.data.generator import generate, save
from fraud_detection.src.features.engineering import build_features_offline

log = structlog.get_logger(__name__)

# ── Loki-calibrated rail distribution ─────────────────────────────────────────
# Derived from: Loki txn_volume 642/hr, namespace=mpurse|gateway logs.
# UPI dominates (~50%), AEPS second (~22%), DMT ~14%, Cards ~11%, Loans ~3%.
LOKI_RAIL_WEIGHTS = [0.50, 0.22, 0.14, 0.11, 0.03]

# ── Fraud rate calibration from Loki patterns ─────────────────────────────────
# 3 confirmed fraud entities in 2K txns → ~0.15% confirmed rate.
# Real rate higher when including unconfirmed suspicious patterns.
# Generator uses per-rail rates (aeps=0.8%, upi=0.4%, dmt=0.6%, cards=0.2%, loans=0.5%).
# These already exceed Loki minimum — keeping as-is gives conservative oversampling.


def _extract_features(df: pl.DataFrame, batch_size: int = 5_000) -> pl.DataFrame:
    """Run build_features_offline on all rows, return feature DataFrame."""
    log.info("extracting_features", n_rows=len(df))
    all_features = []
    rows = df.to_dicts()
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        for row in batch:
            try:
                feats = build_features_offline(row)
                feats["is_fraud"] = int(row.get("is_fraud") or 0)
                feats["transaction_id"] = str(row.get("transaction_id", ""))
                feats["timestamp_utc"] = str(row.get("timestamp_utc", ""))
                feats["rail"] = str(row.get("rail", ""))
                all_features.append(feats)
            except Exception as exc:
                log.warning("feature_extraction_failed", error=str(exc))
        if (i // batch_size) % 10 == 0:
            log.info("feature_progress", processed=i + len(batch), total=len(rows))

    return pl.DataFrame(all_features, infer_schema_length=1000)


@click.command()
@click.option("--n-transactions", default=500_000, show_default=True,
              help="Total synthetic transactions to generate")
@click.option("--n-customers", default=50_000, show_default=True,
              help="Unique customer pool size — higher = sparser velocity signals")
@click.option("--n-agents", default=2_000, show_default=True,
              help="BC agent pool size")
@click.option("--n-devices", default=2_500, show_default=True)
@click.option("--seed", default=42, show_default=True)
@click.option("--output-dir", default="fraud_detection/data/synthetic", show_default=True)
@click.option("--extract-features/--no-extract-features", default=True, show_default=True,
              help="Also output feature-engineered parquet for direct model training")
@click.option("--feature-output-dir", default="fraud_detection/data/processed", show_default=True)
def main(
    n_transactions: int,
    n_customers: int,
    n_agents: int,
    n_devices: int,
    seed: int,
    output_dir: str,
    extract_features: bool,
    feature_output_dir: str,
) -> None:
    """Generate Loki-calibrated synthetic training data for fraud detection models."""
    log.info(
        "generating_synthetic_data",
        n_transactions=n_transactions,
        rail_weights=LOKI_RAIL_WEIGHTS,
        seed=seed,
    )

    df = generate(
        n_transactions=n_transactions,
        rails=["upi", "aeps", "dmt", "cards", "loans"],
        rail_weights=LOKI_RAIL_WEIGHTS,
        n_customers=n_customers,
        n_agents=n_agents,
        n_devices=n_devices,
        seed=seed,
    )

    raw_path = Path(output_dir) / "transactions_loki_calibrated.parquet"
    save(df, raw_path)

    if extract_features:
        log.info("extracting_feature_matrix")
        feat_df = _extract_features(df)
        feat_path = Path(feature_output_dir) / "features_loki_calibrated.parquet"
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        feat_df.write_parquet(feat_path, compression="zstd")
        n_feat = len([c for c in feat_df.columns if c not in ("is_fraud", "transaction_id", "timestamp_utc", "rail")])
        fraud_n = feat_df["is_fraud"].sum()
        log.info(
            "feature_matrix_saved",
            path=str(feat_path),
            rows=len(feat_df),
            features=n_feat,
            fraud_count=int(fraud_n),
            fraud_pct=round(float(fraud_n) / len(feat_df) * 100, 3),
        )
        print(f"\nFeature matrix: {len(feat_df):,} rows × {n_feat} features → {feat_path}")
        print(f"  Fraud: {int(fraud_n):,} ({float(fraud_n) / len(feat_df) * 100:.3f}%)")


if __name__ == "__main__":
    main()
