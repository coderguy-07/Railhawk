"""
MuleDetector training script.

Filters to DMT-rail transactions, materializes features if needed, then
trains MuleDetector on MULE_FEATURES. Label = is_fraud (proxy: fraudulent
DMT transactions are routed through mule beneficiary accounts).

Saves: dmt_mule_detector.txt in ARTIFACT_DIR.
Logs: MLflow metrics under fraud_detection experiment.

Usage:
    python fraud_detection/scripts/train_mule_detector.py \\
        --data data/processed \\
        --artifacts fraud_detection/mlruns/artifacts

Environment variables:
    MLFLOW_TRACKING_URI   (default: http://localhost:5000)
    ARTIFACT_DIR          overrides --artifacts flag
"""
from __future__ import annotations

import os
from pathlib import Path

import click
import mlflow
import numpy as np
import polars as pl
import structlog

from fraud_detection.src.features.engineering import build_features_offline
from fraud_detection.src.models.dmt_mule_detector import MULE_FEATURES, MuleDetector
from fraud_detection.src.training.splitter import temporal_split

log = structlog.get_logger(__name__)

_META_COLS = frozenset({"is_fraud", "transaction_id", "timestamp_utc", "label_source", "customer_id_hash"})

DEFAULT_DATA = Path(__file__).parents[2] / "data" / "processed"
DEFAULT_ARTIFACTS = Path(os.getenv("ARTIFACT_DIR", str(
    Path(__file__).parents[2] / "mlruns" / "artifacts"
)))


def _materialize(df: pl.DataFrame) -> pl.DataFrame:
    if "amount_log" in df.columns:
        return df
    log.info("mule_model_materializing_features", rows=len(df))
    rows = df.to_dicts()
    feats = [build_features_offline(r) for r in rows]
    feat_df = pl.DataFrame(feats)
    for col in _META_COLS:
        if col in df.columns:
            feat_df = feat_df.with_columns(pl.Series(col, df[col].to_list()))
    return feat_df


def train_mule_detector(
    data_path: Path,
    artifact_dir: Path,
    mlflow_tracking_uri: str,
) -> dict:
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("fraud_detection")

    parquet_files = list(data_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {data_path}")

    df = pl.concat([pl.read_parquet(f) for f in parquet_files])
    log.info("mule_model_data_loaded", rows=len(df))

    # Filter to DMT rail — mule patterns are DMT-specific
    if "rail" in df.columns:
        df = df.filter(pl.col("rail") == "dmt")
        log.info("mule_model_dmt_filtered", rows=len(df))

    if len(df) < 100:
        raise ValueError(f"Insufficient DMT rows: {len(df)} (need ≥100)")

    df = _materialize(df)

    train_df, val_df, _ = temporal_split(df, timestamp_col="timestamp_utc")

    def _to_xy(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = np.array([
            [row.get(f, 0.0) or 0.0 for f in MULE_FEATURES]
            for row in frame.to_dicts()
        ], dtype=np.float64)
        y = frame["is_fraud"].to_numpy().astype(np.float64)
        return X, y

    X_train, y_train = _to_xy(train_df)
    X_val, y_val = _to_xy(val_df)
    log.info("mule_model_split", train=len(y_train), val=len(y_val),
             fraud_rate=round(float(y_train.mean()), 5))

    with mlflow.start_run(run_name="dmt_mule_detector") as run:
        mlflow.log_params({"n_train": len(y_train), "n_val": len(y_val),
                           "n_features": len(MULE_FEATURES), "rail": "dmt"})
        detector = MuleDetector()
        metrics = detector.train(X_train, y_train, X_val, y_val)
        log.info("mule_model_trained", **metrics)

        artifact_dir.mkdir(parents=True, exist_ok=True)
        save_path = artifact_dir / "dmt_mule_detector.txt"
        detector.save(save_path)
        mlflow.log_artifact(str(save_path))
        mlflow.set_tag("model_type", "dmt_mule_detector")
        log.info("mule_model_saved", path=str(save_path))

        return {"run_id": run.info.run_id, **metrics}


@click.command()
@click.option("--data", type=click.Path(exists=True), default=str(DEFAULT_DATA))
@click.option("--artifacts", type=click.Path(), default=str(DEFAULT_ARTIFACTS))
@click.option("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
def main(data: str, artifacts: str, mlflow_uri: str) -> None:
    result = train_mule_detector(
        data_path=Path(data),
        artifact_dir=Path(artifacts),
        mlflow_tracking_uri=mlflow_uri,
    )
    log.info("mule_model_training_complete", **result)


if __name__ == "__main__":
    main()
