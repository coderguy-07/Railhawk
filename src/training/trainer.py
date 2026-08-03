"""
Training orchestrator — coordinates all model training phases.

Order:
  1. Temporal split (purged + embargoed)
  2. Per-rail LightGBM training via Optuna HPO
  3. LSTM training → ONNX export
  4. Autoencoder on legit-only
  5. Out-of-fold meta-learner stacking
  6. Isotonic calibration
  7. MLflow logging + staging gate check

Run: python -m fraud_detection.src.training.trainer --config configs/model_config.yaml
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import click
import mlflow
import numpy as np
import polars as pl
import structlog
import yaml

from fraud_detection.src.training.evaluator import evaluate_model, check_promotion_gates
from fraud_detection.src.training.optimizer import run_lightgbm_hpo
from fraud_detection.src.training.sampler import compute_scale_pos_weight
from fraud_detection.src.training.splitter import temporal_split

log = structlog.get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).parents[3] / "configs" / "model_config.yaml"
DEFAULT_DATA = Path(__file__).parents[3] / "data" / "processed"
DEFAULT_ARTIFACTS = Path(__file__).parents[3] / "mlruns" / "artifacts"


def _load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text())


def train(
    data_path: Path,
    config_path: Path,
    artifact_dir: Path,
    mlflow_tracking_uri: str,
    dry_run: bool = False,
) -> dict:
    cfg = _load_config(config_path)
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("fraud_detection")

    log.info("training_start", data_path=str(data_path), dry_run=dry_run)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    parquet_files = list(data_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {data_path}")

    df = pl.concat([pl.read_parquet(f) for f in parquet_files])
    log.info("data_loaded", rows=len(df), fraud_rate=round(df["is_fraud"].mean(), 5))

    # ── 2. Temporal split (never random) ─────────────────────────────────────
    train_df, val_df, test_df = temporal_split(df, timestamp_col="timestamp_utc")
    log.info(
        "split_complete",
        train=len(train_df), val=len(val_df), test=len(test_df),
    )

    feature_cols = [c for c in train_df.columns if c not in ("is_fraud", "transaction_id",
                                                               "timestamp_utc", "label_source")]
    X_train = train_df[feature_cols].to_numpy(allow_copy=True)
    y_train = train_df["is_fraud"].to_numpy()
    X_val = val_df[feature_cols].to_numpy(allow_copy=True)
    y_val = val_df["is_fraud"].to_numpy()
    X_test = test_df[feature_cols].to_numpy(allow_copy=True)
    y_test = test_df["is_fraud"].to_numpy()

    baseline_spw = compute_scale_pos_weight(y_train)

    # ── 3. HPO + LightGBM training ────────────────────────────────────────────
    with mlflow.start_run(run_name="lightgbm_hpo") as run:
        mlflow.log_params({
            "model_type": "lightgbm",
            "training_window_days": cfg.get("training_window_days", 90),
            "n_train": len(y_train),
            "n_val": len(y_val),
            "imbalance_ratio": round(baseline_spw, 2),
            "feature_count": len(feature_cols),
        })

        if dry_run:
            log.info("dry_run_skip_training")
            return {"run_id": run.info.run_id, "dry_run": True}

        lgbm_model, lgbm_metrics = run_lightgbm_hpo(
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            feature_names=feature_cols,
            config=cfg["lightgbm"],
            baseline_spw=baseline_spw,
        )

        mlflow.log_metrics(lgbm_metrics)

        # ── 4. Evaluate against gates ─────────────────────────────────────────
        eval_result = evaluate_model(lgbm_model, X_test, y_test, model_name="lightgbm")
        mlflow.log_metrics({f"test_{k}": v for k, v in eval_result.items()})

        gates_pass = check_promotion_gates(eval_result, cfg["promotion_gates"])
        mlflow.set_tag("gates_pass", str(gates_pass))

        if gates_pass:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            model_path = artifact_dir / "lightgbm_unified.txt"
            lgbm_model.save(model_path)
            mlflow.log_artifact(str(model_path))
            mlflow.set_tag("staging_ready", "true")
            log.info("model_saved", path=str(model_path), gates=gates_pass)
        else:
            log.warning("gates_failed", metrics=eval_result)

        return {
            "run_id": run.info.run_id,
            "gates_pass": gates_pass,
            "metrics": lgbm_metrics,
        }


@click.command()
@click.option("--data", type=click.Path(exists=True), default=str(DEFAULT_DATA))
@click.option("--config", type=click.Path(exists=True), default=str(DEFAULT_CONFIG))
@click.option("--artifacts", type=click.Path(), default=str(DEFAULT_ARTIFACTS))
@click.option("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
@click.option("--dry-run", is_flag=True, default=False)
def main(data: str, config: str, artifacts: str, mlflow_uri: str, dry_run: bool) -> None:
    result = train(
        data_path=Path(data),
        config_path=Path(config),
        artifact_dir=Path(artifacts),
        mlflow_tracking_uri=mlflow_uri,
        dry_run=dry_run,
    )
    log.info("training_complete", **result)


if __name__ == "__main__":
    main()
