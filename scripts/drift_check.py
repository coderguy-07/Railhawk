"""
Drift check — query recent risk scores from Postgres, compare against training
reference scores from the last MLflow artifact, call full_drift_report(), and
trigger retrain if PSI threshold exceeded.

Usage (run as cron, e.g. every 6 hours):
    python fraud_detection/scripts/drift_check.py

Environment variables:
    DATABASE_URL              asyncpg-compatible Postgres URL
    MLFLOW_TRACKING_URI       MLflow tracking server URI
    MLFLOW_EXPERIMENT         Experiment name (default: fraud_detection)
    DRIFT_LOOKBACK_HOURS      Hours of recent scores to sample (default: 24)
    DRIFT_SAMPLE_SIZE         Max recent scores to pull (default: 50000)
    ARTIFACT_DIR              Path to artifact dir for reference score cache
                              (default: fraud_detection/mlruns/artifacts)
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import asyncpg
import numpy as np
import structlog

from fraud_detection.src.monitoring.drift_detector import (
    DriftReport,
    full_drift_report,
    trigger_retrain,
    RETRAIN_PSI_THRESHOLD,
)

log = structlog.get_logger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://fraud:local_dev_only@localhost/fraud_detection"
)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "fraud_detection")
LOOKBACK_HOURS = int(os.getenv("DRIFT_LOOKBACK_HOURS", "24"))
SAMPLE_SIZE = int(os.getenv("DRIFT_SAMPLE_SIZE", "50000"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "fraud_detection/mlruns/artifacts"))

_REFERENCE_SCORES_CACHE = ARTIFACT_DIR / "reference_scores.npy"


def _load_reference_scores() -> np.ndarray | None:
    """Load reference score array from cached artifact. Returns None if unavailable."""
    if _REFERENCE_SCORES_CACHE.exists():
        try:
            return np.load(str(_REFERENCE_SCORES_CACHE))
        except Exception as exc:
            log.warning("reference_scores_load_failed", error=str(exc))

    # Try loading from MLflow last run
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
        if experiment is None:
            return None
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1,
        )
        if not runs:
            return None
        run = runs[0]
        artifact_uri = run.info.artifact_uri
        scores_path = f"{artifact_uri}/reference_scores.npy"
        local_path = mlflow.artifacts.download_artifacts(scores_path)
        scores = np.load(local_path)
        # Cache locally for next run
        _REFERENCE_SCORES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(_REFERENCE_SCORES_CACHE), scores)
        return scores
    except Exception as exc:
        log.warning("mlflow_reference_scores_unavailable", error=str(exc))
        return None


async def _fetch_recent_scores(pg_pool: asyncpg.Pool) -> np.ndarray:
    """Fetch risk_score column from model_decisions for the lookback window."""
    rows = await pg_pool.fetch(
        """
        SELECT risk_score
        FROM model_decisions
        WHERE scored_at >= NOW() - ($1 || ' hours')::interval
          AND risk_score IS NOT NULL
        ORDER BY scored_at DESC
        LIMIT $2
        """,
        str(LOOKBACK_HOURS),
        SAMPLE_SIZE,
    )
    return np.array([float(r["risk_score"]) for r in rows], dtype=np.float64)


async def _fetch_recent_feature_scores(pg_pool: asyncpg.Pool) -> dict[str, list[float]]:
    """
    Fetch feature-level data for TIER1/2/3 drift checks.
    Returns dict of feature_name → list of recent values.
    Columns must exist in model_decisions or a joined features table.
    Falls back to empty dict if columns absent (score-only drift still runs).
    """
    try:
        rows = await pg_pool.fetch(
            """
            SELECT lgbm_score, lstm_score, ae_score, risk_score
            FROM model_decisions
            WHERE scored_at >= NOW() - ($1 || ' hours')::interval
              AND risk_score IS NOT NULL
            LIMIT $2
            """,
            str(LOOKBACK_HOURS),
            SAMPLE_SIZE,
        )
        result: dict[str, list[float]] = {
            "lgbm_score": [],
            "lstm_score": [],
            "ae_score": [],
            "risk_score": [],
        }
        for r in rows:
            for col in result:
                if r[col] is not None:
                    result[col].append(float(r[col]))
        return result
    except Exception as exc:
        log.warning("feature_score_fetch_failed", error=str(exc))
        return {}


async def run_drift_check() -> None:
    log.info("drift_check_start", lookback_hours=LOOKBACK_HOURS, sample_size=SAMPLE_SIZE)

    pg_pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=3, command_timeout=30.0)
    try:
        current_scores = await _fetch_recent_scores(pg_pool)
        if len(current_scores) < 100:
            log.warning("drift_check_skip_insufficient_data", n=len(current_scores))
            return

        reference_scores = _load_reference_scores()
        if reference_scores is None or len(reference_scores) < 100:
            log.warning("drift_check_skip_no_reference")
            return

        # Build minimal DataFrames with score column for full_drift_report()
        import polars as pl
        ref_df = pl.DataFrame({"risk_score": reference_scores})
        cur_df = pl.DataFrame({"risk_score": current_scores})

        reports: list[DriftReport] = full_drift_report(
            reference_df=ref_df,
            current_df=cur_df,
            reference_scores=reference_scores,
            current_scores=current_scores,
        )

        high_psi_features = [r for r in reports if r.psi >= RETRAIN_PSI_THRESHOLD]
        log.info(
            "drift_check_complete",
            n_features_checked=len(reports),
            n_high_psi=len(high_psi_features),
            high_psi_features=[r.feature_name for r in high_psi_features],
        )

        if high_psi_features:
            worst = max(high_psi_features, key=lambda r: r.psi)
            reason = f"PSI={worst.psi:.4f} on {worst.feature_name} (threshold={RETRAIN_PSI_THRESHOLD})"
            log.warning("drift_retrain_triggered", reason=reason)
            trigger_retrain(reason)
        else:
            log.info("drift_check_ok", max_psi=max((r.psi for r in reports), default=0.0))

    finally:
        await pg_pool.close()


def main() -> None:
    asyncio.run(run_drift_check())


if __name__ == "__main__":
    main()
