"""
LightGBM fraud model — per-rail or unified.

Primary GBM: fastest on large datasets, native categoricals, TreeSHAP built-in.
scale_pos_weight tuned by Optuna (NOT fixed to imbalance ratio).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import lightgbm as lgb
import numpy as np
import shap

import mlflow


class LightGBMFraudModel:
    """
    LightGBM binary classifier for fraud detection.
    Supports: train, predict, explain (TreeSHAP), save/load.
    """

    def __init__(self, rail: str = "unified", params: Optional[dict] = None) -> None:
        self.rail = rail
        self.params = params or _default_params()
        self.model: Optional[lgb.Booster] = None
        self.feature_names: list[str] = []
        self._explainer: Optional[shap.TreeExplainer] = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: list[str],
        num_boost_round: int = 1000,
    ) -> dict[str, float]:
        self.feature_names = feature_names

        dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
        dval = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=dtrain)

        callbacks = [
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100),
        ]

        self.model = lgb.train(
            self.params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=[dval],
            callbacks=callbacks,
        )
        self._explainer = shap.TreeExplainer(self.model)

        # Validation metrics
        val_preds = self.model.predict(X_val)
        from sklearn.metrics import average_precision_score, roc_auc_score
        auc_pr = float(average_precision_score(y_val, val_preds))
        auc_roc = float(roc_auc_score(y_val, val_preds))

        metrics = {
            "val_auc_pr": auc_pr,
            "val_auc_roc": auc_roc,
            "best_iteration": int(self.model.best_iteration),
        }

        mlflow.log_metrics(metrics)
        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns fraud probability for each sample."""
        assert self.model is not None, "Model not trained or loaded"
        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def predict_single(self, features: dict[str, float]) -> float:
        """Predict fraud probability for a single transaction feature dict."""
        assert self.model is not None
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        return float(self.model.predict(X)[0])

    def explain(
        self,
        features: dict[str, float],
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Return top-N SHAP feature contributions for one transaction.
        TreeSHAP exact values, ~2ms for LightGBM.
        """
        assert self._explainer is not None
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        shap_values = self._explainer.shap_values(X)
        # For binary classification, shap_values is [neg_class, pos_class]
        # We want positive class (fraud)
        sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]

        pairs = sorted(
            zip(self.feature_names, sv),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:top_n]

        return [
            {
                "feature": name,
                "shap_value": float(val),
                "direction": "increases_risk" if val > 0 else "decreases_risk",
            }
            for name, val in pairs
        ]

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importance dict (gain-based)."""
        assert self.model is not None
        importance = self.model.feature_importance(importance_type="gain")
        return dict(zip(self.feature_names, importance.tolist()))

    def save(self, path: Path) -> None:
        assert self.model is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        import json
        (path.parent / f"{path.stem}_features.json").write_text(
            json.dumps(self.feature_names)
        )

    @classmethod
    def load(cls, path: Path, rail: str = "unified") -> "LightGBMFraudModel":
        import json
        model = cls(rail=rail)
        model.model = lgb.Booster(model_file=str(path))
        features_path = path.parent / f"{path.stem}_features.json"
        if features_path.exists():
            model.feature_names = json.loads(features_path.read_text())
        model._explainer = shap.TreeExplainer(model.model)
        return model


def _default_params() -> dict:
    return {
        "objective": "binary",
        "metric": ["average_precision", "auc"],
        "verbosity": -1,
        "boosting_type": "gbdt",
        "num_leaves": 63,
        "max_depth": -1,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "scale_pos_weight": 50,   # overridden by Optuna
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_jobs": -1,
        "random_state": 42,
    }


# ── Per-rail factory ──────────────────────────────────────────────────────────

def build_upi_model(params: Optional[dict] = None) -> LightGBMFraudModel:
    return LightGBMFraudModel(rail="upi", params=params)

def build_aeps_model(params: Optional[dict] = None) -> LightGBMFraudModel:
    # AEPS has lower fraud rate but higher severity — higher scale_pos_weight
    p = _default_params()
    p["scale_pos_weight"] = 100
    if params:
        p.update(params)
    return LightGBMFraudModel(rail="aeps", params=p)

def build_dmt_model(params: Optional[dict] = None) -> LightGBMFraudModel:
    return LightGBMFraudModel(rail="dmt", params=params)

def build_cards_model(params: Optional[dict] = None) -> LightGBMFraudModel:
    return LightGBMFraudModel(rail="cards", params=params)
