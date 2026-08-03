"""
XGBoost fraud model — secondary GBM for ensemble diversity.

max_delta_step=1 stabilises gradient updates under class imbalance.
TreeSHAP via pred_contribs gives exact Shapley values.
Serialised via XGBoost native JSON format — no pickle, safe deserialization.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import mlflow
import numpy as np
import xgboost as xgb


class XGBoostFraudModel:
    """
    XGBoost binary classifier for fraud detection.
    Protocol-compatible with GBMPredictor: exposes feature_names, predict(), explain().
    """

    def __init__(self, rail: str = "unified", params: Optional[dict] = None) -> None:
        self.rail = rail
        self.params = params or _default_params()
        self.model: Optional[xgb.Booster] = None
        self.feature_names: list[str] = []

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: list[str],
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
    ) -> dict[str, float]:
        self.feature_names = feature_names
        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
        dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)

        evals_result: dict = {}
        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=num_boost_round,
            evals=[(dval, "val")],
            early_stopping_rounds=early_stopping_rounds,
            evals_result=evals_result,
            verbose_eval=100,
        )

        val_preds = self.model.predict(dval)
        from sklearn.metrics import average_precision_score, roc_auc_score
        metrics = {
            "val_auc_pr": float(average_precision_score(y_val, val_preds)),
            "val_auc_roc": float(roc_auc_score(y_val, val_preds)),
            "best_iteration": int(self.model.best_iteration),
        }
        mlflow.log_metrics(metrics)
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "Model not trained or loaded"
        dmatrix = xgb.DMatrix(X, feature_names=self.feature_names)
        return self.model.predict(dmatrix)

    def predict_single(self, features: dict[str, float]) -> float:
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        return float(self.predict(X)[0])

    def explain(self, features: dict[str, float], top_n: int = 5) -> list[dict[str, Any]]:
        """Top-N TreeSHAP contributions for one transaction."""
        assert self.model is not None
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        dmatrix = xgb.DMatrix(X, feature_names=self.feature_names)
        # pred_contribs: (N, n_features + 1) — last col is bias term
        shap_values = self.model.predict(dmatrix, pred_contribs=True)
        sv = shap_values[0, :-1]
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
        self.model.save_model(str(path))  # XGBoost JSON — no pickle
        (path.parent / f"{path.stem}_meta.json").write_text(
            json.dumps({"feature_names": self.feature_names, "rail": self.rail})
        )

    @classmethod
    def load(cls, path: Path) -> "XGBoostFraudModel":
        meta_path = path.parent / f"{path.stem}_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        instance = cls(rail=meta.get("rail", "unified"))
        instance.feature_names = meta.get("feature_names", [])
        instance.model = xgb.Booster()
        instance.model.load_model(str(path))
        return instance


def _default_params() -> dict:
    return {
        "objective": "binary:logistic",
        "eval_metric": ["aucpr", "auc"],
        "verbosity": 0,
        "tree_method": "hist",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "max_delta_step": 1,        # stabilises imbalanced binary classification
        "scale_pos_weight": 50,     # overridden by Optuna per rail
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "seed": 42,
        "nthread": -1,
    }


# ── Per-rail factories ────────────────────────────────────────────────────────

def build_upi_model(params: Optional[dict] = None) -> XGBoostFraudModel:
    return XGBoostFraudModel(rail="upi", params=params)


def build_aeps_model(params: Optional[dict] = None) -> XGBoostFraudModel:
    p = _default_params()
    p["scale_pos_weight"] = 100   # AEPS fraud rate ~1%
    if params:
        p.update(params)
    return XGBoostFraudModel(rail="aeps", params=p)


def build_dmt_model(params: Optional[dict] = None) -> XGBoostFraudModel:
    return XGBoostFraudModel(rail="dmt", params=params)


def build_cards_model(params: Optional[dict] = None) -> XGBoostFraudModel:
    return XGBoostFraudModel(rail="cards", params=params)
