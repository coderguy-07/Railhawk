"""
BC Agent risk model — daily retrain.

Agent fraud patterns shift faster than customer patterns (agents adapt once flagged).
Separate LightGBM on agent-level features only.
Retrain daily (not weekly). Trigger: any agent BLOCK → GNN traversal → flag network.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np

import mlflow

AGENT_FEATURES = [
    "agent_chargeback_rate_30d",
    "agent_biometric_success_rate",
    "agent_days_since_onboarding",
    "agent_amount_variance",
    "agent_geographic_spread_km",
    "agent_txn_count_30m",
    "agent_txn_count_1h",
    "agent_txn_count_4h",
    "agent_txn_count_24h",
    "agent_unique_customers_1h",
    "agent_unique_customers_4h",
    "agent_unique_customers_24h",
    "agent_high_throughput_1h",
    "agent_customer_to_txn_ratio_1h",
    "agent_perfect_success_rate",
    "agent_is_new",
    "agent_uniform_amount_flag",
    "agent_district_mismatch",
    "pair_card_agent_txn_count",
    "pair_card_agent_fraud_count",
    "pair_card_agent_risk_score",
]


class AgentRiskModel:
    """
    LightGBM for BC agent risk scoring.
    Trained daily on last 30 days of agent-level aggregated features.
    """

    def __init__(self, params: Optional[dict] = None) -> None:
        self.params = params or _agent_params()
        self.model: Optional[lgb.Booster] = None
        self.feature_names: list[str] = AGENT_FEATURES

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        dtrain = lgb.Dataset(X_train, label=y_train, feature_name=self.feature_names)
        dval = lgb.Dataset(X_val, label=y_val, feature_name=self.feature_names, reference=dtrain)

        self.model = lgb.train(
            self.params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=30, verbose=False),
                lgb.log_evaluation(period=50),
            ],
        )

        val_preds = self.model.predict(X_val)
        from sklearn.metrics import average_precision_score
        auc_pr = float(average_precision_score(y_val, val_preds))
        mlflow.log_metrics({"agent_model_val_auc_pr": auc_pr})
        return {"val_auc_pr": auc_pr}

    def predict(self, features: dict[str, float]) -> float:
        """Return agent risk score [0,1]."""
        assert self.model is not None
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        return float(self.model.predict(X)[0])

    def save(self, path: Path) -> None:
        assert self.model is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "AgentRiskModel":
        m = cls()
        m.model = lgb.Booster(model_file=str(path))
        return m


def _agent_params() -> dict:
    from fraud_detection.src.models.lightgbm_model import _default_params
    p = _default_params()
    # Agent model is smaller — less data, daily retrain, simpler patterns
    p.update({
        "num_leaves": 31,
        "min_child_samples": 10,
        "scale_pos_weight": 20,
        "metric": "average_precision",
    })
    return p
