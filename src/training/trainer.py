"""
Training orchestrator — all 7 phases in dependency order.

  1. Load data + temporal split (purged gap prevents leakage)
  2. LightGBM — Optuna HPO, 100 trials
  3. XGBoost — default params (diversity source, not primary)
  4. CatBoost — default params (high-cardinality categoricals)
  5. LSTM — sequence model → ONNX export
  6. Autoencoder — legit-only reconstruction; threshold at P95
  7. IsolationForest — unsupervised anomaly; ONNX export
  8. Meta-learner stacking — L2 val-set predictions → LR → isotonic calibration
  9. Promote gate check → save all artifacts if pass

Val-set stacking (step 8): L2 models trained on training set, predicted on val set.
Meta-learner trains on val predictions — no leakage since val wasn't used for L2 training
(early-stopping uses val for monitoring only, not fitting parameters).

NOTE: retrain meta-learner whenever IsolationForest is retrained — its OOF slot
must match the distribution the LR weights were calibrated against.

Run: fraud-train --data data/processed --config configs/model_config.yaml
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import click
import mlflow
import numpy as np
import polars as pl
import structlog
import yaml

from fraud_detection.src.models.autoencoder import AutoencoderScorer, FraudAutoencoder, train_autoencoder
from fraud_detection.src.models.catboost_model import CatBoostFraudModel
from fraud_detection.src.models.ensemble import MetaLearner
from fraud_detection.src.models.isolation_forest import ISOFOREST_FEATURES, IsolationForestScorer
from fraud_detection.src.models.lightgbm_model import LightGBMFraudModel
from fraud_detection.src.models.lstm_model import (
    SEQUENCE_FEATURES, SEQ_LEN, FraudLSTM, export_onnx, train_lstm,
)
from fraud_detection.src.models.xgboost_model import XGBoostFraudModel
from fraud_detection.src.features.engineering import build_features_offline
from fraud_detection.src.training.evaluator import evaluate, log_to_mlflow
from fraud_detection.src.training.optimizer import run_hpo
from fraud_detection.src.training.splitter import temporal_split

log = structlog.get_logger(__name__)

# Columns excluded from feature matrix — kept for meta/sequencing use only
_META_COLS = frozenset({"is_fraud", "transaction_id", "timestamp_utc",
                        "label_source", "customer_id_hash"})

DEFAULT_CONFIG = Path(__file__).parents[3] / "configs" / "model_config.yaml"
DEFAULT_DATA = Path(__file__).parents[3] / "data" / "processed"
DEFAULT_ARTIFACTS = Path(__file__).parents[3] / "mlruns" / "artifacts"


# ── Sequence builder ──────────────────────────────────────────────────────────

def _build_lstm_sequences(
    df: pl.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """
    Build (N, SEQ_LEN, N_FEATURES) LSTM input arrays from a flat feature DataFrame.

    Per-customer sliding window when customer_id_hash is present; global sliding
    window otherwise. Missing SEQUENCE_FEATURES are zero-padded.
    """
    # Map each SEQUENCE_FEATURE to its column index (or -1 if missing)
    col_index = {f: feature_cols.index(f) for f in feature_cols}
    seq_indices = []
    for sf in SEQUENCE_FEATURES:
        seq_indices.append(col_index[sf] if sf in col_index else -1)

    n = len(df)
    X_flat = df[feature_cols].to_numpy(allow_copy=True).astype(np.float32)
    sequences = np.zeros((n, SEQ_LEN, len(SEQUENCE_FEATURES)), dtype=np.float32)

    def _fill_seq(row_positions: list[int]) -> None:
        for j, row_idx in enumerate(row_positions):
            start = max(0, j - SEQ_LEN + 1)
            chunk_indices = row_positions[start: j + 1]
            chunk = np.zeros((len(chunk_indices), len(SEQUENCE_FEATURES)), dtype=np.float32)
            for k, rci in enumerate(chunk_indices):
                for si, fi in enumerate(seq_indices):
                    if fi >= 0:
                        chunk[k, si] = X_flat[rci, fi]
            pad_len = SEQ_LEN - len(chunk_indices)
            sequences[row_idx] = np.pad(chunk, ((pad_len, 0), (0, 0)))

    if "customer_id_hash" in df.columns:
        df_idx = df.with_row_index("_row_idx")
        for _, group in df_idx.group_by("customer_id_hash"):
            group_sorted = group.sort("timestamp_utc")
            _fill_seq(group_sorted["_row_idx"].to_list())
    else:
        _fill_seq(list(range(n)))

    return sequences


# ── Training helpers ──────────────────────────────────────────────────────────

def _l2_val_preds(
    lgbm: LightGBMFraudModel,
    xgb: XGBoostFraudModel,
    cb: CatBoostFraudModel,
    lstm: FraudLSTM,
    ae: AutoencoderScorer,
    iso: IsolationForestScorer,
    X_val: np.ndarray,
    X_val_seq: np.ndarray,
    y_val: np.ndarray,
    rules_soft_count: float = 0.0,
) -> np.ndarray:
    """
    Build (N_val, 8) L2 prediction matrix for meta-learner training.
    Column order must match MetaLearner.FEATURE_NAMES exactly.
    """
    lgbm_preds = lgbm.predict(X_val)
    xgb_preds = xgb.predict(X_val)
    cb_preds = cb.predict(X_val) if cb.model is not None else lgbm_preds

    # LSTM — run through PyTorch directly (ONNX not needed for training-time OOF)
    import torch
    lstm.eval()
    with torch.no_grad():
        lstm_preds = lstm(torch.FloatTensor(X_val_seq)).numpy().astype(np.float64)

    ae_preds = ae.score(X_val)

    # IsolationForest — use sklearn model directly (ONNX not needed yet)
    assert hasattr(iso, "_clf"), "IsolationForest must be fit before OOF scoring"
    raw = iso._clf.score_samples(X_val[:, _iso_indices_from_scorer(iso, X_val.shape[1])])
    iso_preds = iso._normalize(raw)

    n = len(y_val)
    rules_col = np.full(n, rules_soft_count, dtype=np.float64)
    cold_col = np.zeros(n, dtype=np.float64)   # cold-start unknown at training time

    return np.column_stack([
        lgbm_preds, xgb_preds, cb_preds, lstm_preds,
        ae_preds, iso_preds, rules_col, cold_col,
    ])


def _iso_indices_from_scorer(iso: IsolationForestScorer, n_total_features: int) -> list[int]:
    """Return feature column indices used by IsolationForest (from feature_cols)."""
    return getattr(iso, "_feature_col_indices", list(range(n_total_features)))


# ── Main training function ────────────────────────────────────────────────────

def train(
    data_path: Path,
    config_path: Path,
    artifact_dir: Path,
    mlflow_tracking_uri: str,
    dry_run: bool = False,
    n_hpo_trials: int = 100,
) -> dict:
    cfg = yaml.safe_load(config_path.read_text())
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("fraud_detection")

    log.info("training_start", data_path=str(data_path), dry_run=dry_run)

    # ── 1. Load + split ───────────────────────────────────────────────────────
    parquet_files = list(data_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files in {data_path}")

    df = pl.concat([pl.read_parquet(f) for f in parquet_files])
    log.info("data_loaded", rows=len(df), fraud_rate=round(float(df["is_fraud"].mean()), 5))

    # Inline feature materialization: detect raw Parquet (no engineered features)
    # by checking for `amount_log` — present in every materialized row.
    if "amount_log" not in df.columns:
        log.info("materializing_features", rows=len(df))
        rows = df.to_dicts()
        materialized = [build_features_offline(r) for r in rows]
        meta_cols_present = {c: df[c].to_list() for c in _META_COLS if c in df.columns}
        feat_df = pl.DataFrame(materialized)
        for col, vals in meta_cols_present.items():
            feat_df = feat_df.with_columns(pl.Series(col, vals))
        df = feat_df
        log.info("features_materialized", n_features=len(materialized[0]) if materialized else 0)

    train_df, val_df, test_df = temporal_split(df, timestamp_col="timestamp_utc")
    log.info("split_done", train=len(train_df), val=len(val_df), test=len(test_df))

    feature_cols = [c for c in train_df.columns if c not in _META_COLS]

    def _to_xy(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return (
            frame[feature_cols].to_numpy(allow_copy=True).astype(np.float64),
            frame["is_fraud"].to_numpy(),
        )

    X_train, y_train = _to_xy(train_df)
    X_val, y_val = _to_xy(val_df)
    X_test, y_test = _to_xy(test_df)

    # Amount column for dollar-weighted metric
    amounts_test = (
        test_df["amount_inr"].to_numpy().astype(np.float64)
        if "amount_inr" in test_df.columns else None
    )

    # IsolationForest feature column indices (subset of feature_cols)
    iso_col_indices = [i for i, f in enumerate(feature_cols) if f in ISOFOREST_FEATURES]
    X_train_iso = X_train[:, iso_col_indices]
    X_val_iso = X_val[:, iso_col_indices]

    # LSTM sequence arrays
    log.info("building_lstm_sequences")
    X_train_seq = _build_lstm_sequences(train_df, feature_cols)
    X_val_seq = _build_lstm_sequences(val_df, feature_cols)

    if dry_run:
        log.info("dry_run_skip")
        return {"dry_run": True}

    with mlflow.start_run(run_name="full_pipeline") as run:
        mlflow.log_params({
            "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
            "fraud_rate": round(float(y_train.mean()), 5),
            "n_features": len(feature_cols),
            "n_iso_features": len(iso_col_indices),
        })

        # ── 2. LightGBM HPO ──────────────────────────────────────────────────
        log.info("training_lightgbm_hpo", n_trials=n_hpo_trials)
        best_lgbm_params = run_hpo(
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            feature_names=feature_cols,
            study_name="fraud_lgbm",
            n_trials=n_hpo_trials,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )
        lgbm_model = LightGBMFraudModel(params={
            k: v for k, v in best_lgbm_params.items() if k != "val_auc_pr"
        })
        lgbm_model.train(X_train, y_train, X_val, y_val, feature_names=feature_cols)
        log.info("lgbm_trained", val_auc_pr=best_lgbm_params.get("val_auc_pr"))

        # ── 3. XGBoost ───────────────────────────────────────────────────────
        log.info("training_xgboost")
        xgb_model = XGBoostFraudModel()
        xgb_metrics = xgb_model.train(X_train, y_train, X_val, y_val, feature_names=feature_cols)
        log.info("xgb_trained", **xgb_metrics)

        # ── 4. CatBoost ──────────────────────────────────────────────────────
        log.info("training_catboost")
        cb_model = CatBoostFraudModel()
        cb_metrics = cb_model.train(X_train, y_train, X_val, y_val, feature_names=feature_cols)
        log.info("catboost_trained", **cb_metrics)

        # ── 5. LSTM ──────────────────────────────────────────────────────────
        log.info("training_lstm")
        n_seq_features = X_train_seq.shape[2]
        pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        lstm_model, lstm_metrics = train_lstm(
            X_train_seq.astype(np.float32), y_train,
            X_val_seq.astype(np.float32), y_val,
            epochs=cfg.get("lstm", {}).get("epochs", 30),
            batch_size=cfg.get("lstm", {}).get("batch_size", 512),
            pos_weight=pos_weight,
        )
        mlflow.log_metrics({f"lstm_{k}": v for k, v in lstm_metrics.items()})
        log.info("lstm_trained", **lstm_metrics)

        # ── 6. Autoencoder (legit-only) ───────────────────────────────────────
        log.info("training_autoencoder")
        legit_mask = y_train == 0
        ae_epochs = cfg.get("autoencoder", {}).get("epochs", 50)
        ae_raw = train_autoencoder(
            X_train[legit_mask].astype(np.float32),
            input_dim=len(feature_cols),
            epochs=ae_epochs,
        )
        ae_scorer = AutoencoderScorer(ae_raw, feature_names=feature_cols)
        ae_scorer.calibrate(X_val[y_val == 0].astype(np.float32))
        log.info("autoencoder_trained", threshold=round(ae_scorer._threshold, 6))

        # ── 7. IsolationForest ────────────────────────────────────────────────
        log.info("training_isolation_forest")
        iso_feature_names = [feature_cols[i] for i in iso_col_indices]
        iso_scorer = IsolationForestScorer(
            feature_names=iso_feature_names,
            contamination=max(0.001, min(0.5, float(y_train.mean()))),
        )
        iso_scorer.fit(X_train_iso.astype(np.float32))
        # Store indices for OOF scoring helper
        iso_scorer._feature_col_indices = iso_col_indices
        log.info("isoforest_trained", n_features=len(iso_feature_names))

        # ── 8. Meta-learner (val-set stacking) ───────────────────────────────
        log.info("training_meta_learner")
        L2_val = _l2_val_preds(
            lgbm=lgbm_model,
            xgb=xgb_model,
            cb=cb_model,
            lstm=lstm_model,
            ae=ae_scorer,
            iso=iso_scorer,
            X_val=X_val.astype(np.float32),
            X_val_seq=X_val_seq,
            y_val=y_val,
        )
        # Split val into meta-train / meta-cal to avoid fitting + calibrating on same data
        split = len(y_val) // 2
        meta = MetaLearner()
        meta.train(L2_val[:split], y_val[:split])
        meta.calibrate(L2_val[split:], y_val[split:])
        log.info("meta_learner_trained")

        # ── 9. Evaluate ensemble on test set ──────────────────────────────────
        log.info("evaluating_on_test")
        X_test_seq = _build_lstm_sequences(test_df, feature_cols)
        L2_test = _l2_val_preds(
            lgbm=lgbm_model, xgb=xgb_model, cb=cb_model,
            lstm=lstm_model, ae=ae_scorer, iso=iso_scorer,
            X_val=X_test.astype(np.float32),
            X_val_seq=X_test_seq,
            y_val=y_test,
        )
        test_preds = meta.predict_proba(L2_test)
        eval_result = evaluate(y_test, test_preds, amounts=amounts_test)
        log_to_mlflow(eval_result, prefix="test")
        mlflow.set_tag("gates_pass", str(eval_result.passes_staging_gates))

        log.info(
            "evaluation_complete",
            auc_pr=round(eval_result.auc_pr, 4),
            auc_roc=round(eval_result.auc_roc, 4),
            catch_at_2pct=round(eval_result.catch_rate_at_2pct_fpr, 4),
            gates_pass=eval_result.passes_staging_gates,
            gate_failures=eval_result.gate_failures,
        )

        # ── 10. Save artifacts if gates pass ──────────────────────────────────
        if eval_result.passes_staging_gates:
            artifact_dir.mkdir(parents=True, exist_ok=True)

            lgbm_path = artifact_dir / "lightgbm_unified.txt"
            lgbm_model.save(lgbm_path)
            mlflow.log_artifact(str(lgbm_path))

            xgb_path = artifact_dir / "xgboost_unified.json"
            xgb_model.save(xgb_path)
            mlflow.log_artifact(str(xgb_path))

            cb_path = artifact_dir / "catboost_unified.cbm"
            cb_model.save(cb_path)
            mlflow.log_artifact(str(cb_path))

            lstm_path = artifact_dir / "lstm.onnx"
            export_onnx(lstm_model, lstm_path)
            mlflow.log_artifact(str(lstm_path))

            ae_path = artifact_dir / "autoencoder.pt"
            ae_scorer.save(ae_path)
            mlflow.log_artifact(str(ae_path))

            iso_path = artifact_dir / "isolation_forest.onnx"
            iso_scorer.save(iso_path)
            mlflow.log_artifact(str(iso_path))

            meta_path = artifact_dir / "meta_learner.json"
            meta.save(meta_path)
            mlflow.log_artifact(str(meta_path))

            # Save test-set calibrated scores as drift reference baseline
            ref_scores_path = artifact_dir / "reference_scores.npy"
            np.save(str(ref_scores_path), test_preds)
            mlflow.log_artifact(str(ref_scores_path))
            log.info("reference_scores_saved", n=len(test_preds))

            mlflow.set_tag("staging_ready", "true")
            log.info("artifacts_saved", artifact_dir=str(artifact_dir))
        else:
            log.warning("gates_failed_no_save", failures=eval_result.gate_failures)

        return {
            "run_id": run.info.run_id,
            "gates_pass": eval_result.passes_staging_gates,
            "gate_failures": eval_result.gate_failures,
            "test_auc_pr": eval_result.auc_pr,
            "test_auc_roc": eval_result.auc_roc,
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--data", type=click.Path(exists=True), default=str(DEFAULT_DATA))
@click.option("--config", type=click.Path(exists=True), default=str(DEFAULT_CONFIG))
@click.option("--artifacts", type=click.Path(), default=str(DEFAULT_ARTIFACTS))
@click.option("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
@click.option("--hpo-trials", default=100, show_default=True)
@click.option("--dry-run", is_flag=True, default=False)
def main(data: str, config: str, artifacts: str, mlflow_uri: str, hpo_trials: int, dry_run: bool) -> None:
    result = train(
        data_path=Path(data),
        config_path=Path(config),
        artifact_dir=Path(artifacts),
        mlflow_tracking_uri=mlflow_uri,
        dry_run=dry_run,
        n_hpo_trials=hpo_trials,
    )
    log.info("training_complete", **result)


if __name__ == "__main__":
    main()
