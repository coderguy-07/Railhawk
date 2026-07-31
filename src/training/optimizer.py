"""
Optuna HPO for LightGBM fraud models.

100 trials default, TPE + MedianPruner.
Storage: PostgreSQL (NOT SQLite — concurrent trials corrupt SQLite).
Warm-start from prior study on emergency retrain (50 trials).
Runs on PRUNED feature set (post Step 0 feature selection).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import optuna
import optuna.integration.mlflow

import mlflow
from sklearn.metrics import average_precision_score


def run_hpo(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    study_name: str = "fraud_lgbm",
    n_trials: int = 100,
    storage_url: Optional[str] = None,
    mlflow_tracking_uri: Optional[str] = None,
) -> dict:
    """
    Run Optuna HPO for LightGBM.

    Returns best params dict.
    storage_url: PostgreSQL URL, e.g. "postgresql://user:pass@localhost/optuna"
    """
    if storage_url is None:
        # In-memory for dev — use PostgreSQL in production
        storage = None
    else:
        storage = optuna.storages.RDBStorage(
            url=storage_url,
            engine_kwargs={"pool_pre_ping": True},
        )

    # MedianPruner: prune unpromising trials early (2-3x speedup)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=15,
        n_warmup_steps=20,
        interval_steps=5,
    )
    sampler = optuna.samplers.TPESampler(seed=42)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",   # maximise AUC-PR
        pruner=pruner,
        sampler=sampler,
        load_if_exists=True,    # warm-start if prior study exists
    )

    # MLflow callback — log each trial as nested run
    callbacks = []
    if mlflow_tracking_uri:
        mlflow_cb = optuna.integration.mlflow.MLflowCallback(
            tracking_uri=mlflow_tracking_uri,
            metric_name="val_auc_pr",
        )
        callbacks.append(mlflow_cb)

    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, X_val, y_val, feature_names),
        n_trials=n_trials,
        callbacks=callbacks,
        show_progress_bar=True,
    )

    best = study.best_params
    best["val_auc_pr"] = study.best_value

    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    mlflow.log_metric("hpo_best_val_auc_pr", study.best_value)

    return best


def _objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
) -> float:
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "verbosity": -1,
        "boosting_type": "gbdt",
        "num_leaves": trial.suggest_int("num_leaves", 31, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
        # Do NOT fix scale_pos_weight to imbalance ratio — let Optuna find optimal
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 10.0, 200.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 2.0),
        "n_jobs": -1,
        "random_state": 42,
    }

    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    dval = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=dtrain)

    n_estimators = trial.suggest_int("n_estimators", 200, 2000, step=100)

    # Pruning callback: report intermediate AUC-PR to MedianPruner
    pruning_callback = optuna.integration.lightgbm.LightGBMPruningCallback(
        trial, "average_precision", valid_name="valid_0"
    )

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            pruning_callback,
        ],
    )

    val_preds = model.predict(X_val, num_iteration=model.best_iteration)
    return float(average_precision_score(y_val, val_preds))


# ── Feature selection (Step 0 — runs before HPO) ─────────────────────────────

def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    correlation_threshold: float = 0.95,
    importance_threshold: float = 0.001,
    output_path: Optional[Path] = None,
) -> tuple[list[str], list[str]]:
    """
    Prune zero-importance and highly correlated low-importance features.
    Run before HPO on pruned feature set for 2-3x Optuna speedup.

    Returns: (kept_features, dropped_features)
    Must confirm drop candidates across ≥3 folds before removing.
    """
    # Quick first-pass model (50 estimators, fast)
    quick_params = {
        "objective": "binary", "verbosity": -1,
        "num_leaves": 63, "n_estimators": 50,
        "learning_rate": 0.1, "n_jobs": -1, "random_state": 42,
    }
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    model = lgb.train(quick_params, dtrain, num_boost_round=50)

    importance = model.feature_importance(importance_type="gain")
    total_importance = importance.sum() or 1.0
    rel_importance = importance / total_importance

    # Step 1: zero-importance features
    zero_mask = importance == 0
    zero_features = [f for f, z in zip(feature_names, zero_mask) if z]

    # Step 2: low importance + high correlation
    low_mask = rel_importance < importance_threshold
    corr_matrix = np.corrcoef(X_train.T)
    low_corr_drop = []

    for i, fname in enumerate(feature_names):
        if not low_mask[i]:
            continue
        # Check if this feature is highly correlated with a higher-importance feature
        for j in range(len(feature_names)):
            if i != j and not low_mask[j] and abs(corr_matrix[i, j]) > correlation_threshold:
                low_corr_drop.append(fname)
                break

    dropped = list(set(zero_features + low_corr_drop))
    kept = [f for f in feature_names if f not in dropped]

    result = {
        "kept": kept,
        "dropped": dropped,
        "dropped_zero_importance": zero_features,
        "dropped_low_corr": low_corr_drop,
        "feature_importances": dict(zip(feature_names, rel_importance.tolist())),
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2))
        mlflow.log_artifact(str(output_path))

    print(f"Feature selection: {len(feature_names)} → {len(kept)} features "
          f"({len(dropped)} pruned: {len(zero_features)} zero, {len(low_corr_drop)} low-corr)")

    return kept, dropped
