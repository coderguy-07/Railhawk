"""
CatBoost fraud model — specialist for high-cardinality categoricals.

CatBoost applies ordered target encoding internally, preventing target leakage on
high-cardinality IDs (merchant_id, mcc_code, agent_id, bin_8). No preprocessing
needed for categorical columns.
Serialised via CatBoost native .cbm format — no pickle.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import mlflow
import numpy as np


class CatBoostFraudModel:
    """
    CatBoost binary classifier for fraud detection.
    Protocol-compatible with GBMPredictor: exposes feature_names, predict(), explain().
    """

    def __init__(
        self,
        rail: str = "unified",
        params: Optional[dict] = None,
        cat_features: Optional[list[int]] = None,
    ) -> None:
        self.rail = rail
        self.params = params or _default_params()
        self.cat_features: list[int] = cat_features or []
        self.model = None
        self.feature_names: list[str] = []

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: list[str],
    ) -> dict[str, float]:
        from catboost import CatBoostClassifier, Pool

        self.feature_names = feature_names
        train_pool = Pool(X_train, label=y_train, cat_features=self.cat_features, feature_names=feature_names)
        val_pool = Pool(X_val, label=y_val, cat_features=self.cat_features, feature_names=feature_names)

        self.model = CatBoostClassifier(**self.params)
        self.model.fit(train_pool, eval_set=val_pool, verbose=100)

        val_preds = self.model.predict_proba(val_pool)[:, 1]
        from sklearn.metrics import average_precision_score, roc_auc_score
        metrics = {
            "val_auc_pr": float(average_precision_score(y_val, val_preds)),
            "val_auc_roc": float(roc_auc_score(y_val, val_preds)),
            "best_iteration": int(self.model.get_best_iteration() or 0),
        }
        mlflow.log_metrics(metrics)
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "Model not trained or loaded"
        from catboost import Pool
        pool = Pool(X, cat_features=self.cat_features, feature_names=self.feature_names)
        return self.model.predict_proba(pool)[:, 1]

    def predict_single(self, features: dict[str, float]) -> float:
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        return float(self.predict(X)[0])

    def explain(self, features: dict[str, float], top_n: int = 5) -> list[dict[str, Any]]:
        """Top-N SHAP feature contributions for one transaction."""
        assert self.model is not None
        from catboost import Pool
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        pool = Pool(X, cat_features=self.cat_features, feature_names=self.feature_names)
        # ShapValues: (N, n_features + 1) — last col is bias term
        shap_matrix = self.model.get_feature_importance(pool, type="ShapValues")
        sv = shap_matrix[0, :-1]
        pairs = sorted(zip(self.feature_names, sv), key=lambda x: abs(x[1]), reverse=True)[:top_n]
        return [
            {
                "feature": name,
                "shap_value": float(val),
                "direction": "increases_risk" if val > 0 else "decreases_risk",
            }
            for name, val in pairs
        ]

    def save(self, path: Path) -> None:
        assert self.model is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path), format="cbm")
        meta = {
            "feature_names": self.feature_names,
            "cat_features": self.cat_features,
            "rail": self.rail,
        }
        (path.parent / f"{path.stem}_meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: Path) -> "CatBoostFraudModel":
        from catboost import CatBoostClassifier
        meta_path = path.parent / f"{path.stem}_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        instance = cls(
            rail=meta.get("rail", "unified"),
            cat_features=meta.get("cat_features", []),
        )
        instance.feature_names = meta.get("feature_names", [])
        instance.model = CatBoostClassifier()
        instance.model.load_model(str(path), format="cbm")
        return instance


def _default_params() -> dict:
    return {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "use_best_model": True,
        "early_stopping_rounds": 50,
        "class_weights": {0: 1.0, 1: 50.0},   # overridden by Optuna per rail
        "verbose": 0,
        "random_seed": 42,
        "thread_count": -1,
    }


# ── Per-rail factories ────────────────────────────────────────────────────────

def build_upi_model(params: Optional[dict] = None) -> CatBoostFraudModel:
    return CatBoostFraudModel(rail="upi", params=params)


def build_aeps_model(params: Optional[dict] = None) -> CatBoostFraudModel:
    p = _default_params()
    p["class_weights"] = {0: 1.0, 1: 100.0}  # AEPS fraud rate ~1%
    if params:
        p.update(params)
    return CatBoostFraudModel(rail="aeps", params=p)


def build_dmt_model(params: Optional[dict] = None) -> CatBoostFraudModel:
    return CatBoostFraudModel(rail="dmt", params=params)


def build_cards_model(params: Optional[dict] = None) -> CatBoostFraudModel:
    return CatBoostFraudModel(rail="cards", params=params)
