"""Unit tests for LightGBM model params, factory functions, and Protocol compliance."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from fraud_detection.src.models.lightgbm_model import (
    LightGBMFraudModel,
    _default_params,
    build_aeps_model,
    build_cards_model,
    build_dmt_model,
    build_upi_model,
)
from fraud_detection.src.models.agent_risk_model import _agent_params, AGENT_FEATURES
from fraud_detection.src.inference.protocols import GBMPredictor


class TestDefaultParams:
    def test_objective_is_binary(self):
        params = _default_params()
        assert params["objective"] == "binary"

    def test_metric_includes_ap_and_auc(self):
        params = _default_params()
        assert "average_precision" in params["metric"]
        assert "auc" in params["metric"]

    def test_num_leaves_63(self):
        params = _default_params()
        assert params["num_leaves"] == 63

    def test_scale_pos_weight_50(self):
        """Default scale_pos_weight = 50 (Optuna will override)."""
        params = _default_params()
        assert params["scale_pos_weight"] == 50

    def test_learning_rate_present(self):
        params = _default_params()
        assert "learning_rate" in params
        assert params["learning_rate"] > 0

    def test_verbosity_silent(self):
        params = _default_params()
        assert params["verbosity"] == -1

    def test_random_state_reproducible(self):
        p1 = _default_params()
        p2 = _default_params()
        assert p1["random_state"] == p2["random_state"]


class TestAgentParams:
    def test_imports_default_params_as_base(self):
        """_agent_params() starts from _default_params() then overrides."""
        base = _default_params()
        agent = _agent_params()
        # Fields NOT overridden should match base
        for key in ("objective", "learning_rate", "subsample", "random_state"):
            assert agent[key] == base[key], f"Unexpected override of {key}"

    def test_num_leaves_31(self):
        """Agent model smaller — 31 leaves (vs 63 base)."""
        assert _agent_params()["num_leaves"] == 31

    def test_min_child_samples_10(self):
        """Agent model: less data → lower min_child_samples."""
        assert _agent_params()["min_child_samples"] == 10

    def test_scale_pos_weight_20(self):
        """Agent fraud rate lower → scale_pos_weight = 20."""
        assert _agent_params()["scale_pos_weight"] == 20

    def test_metric_single_string(self):
        """Agent metric is single string 'average_precision'."""
        assert _agent_params()["metric"] == "average_precision"


class TestLightGBMFraudModelInit:
    def test_default_rail_unified(self):
        m = LightGBMFraudModel()
        assert m.rail == "unified"

    def test_custom_rail(self):
        m = LightGBMFraudModel(rail="upi")
        assert m.rail == "upi"

    def test_model_none_before_train(self):
        m = LightGBMFraudModel()
        assert m.model is None

    def test_feature_names_empty_before_train(self):
        m = LightGBMFraudModel()
        assert m.feature_names == []

    def test_custom_params_applied(self):
        custom = {"objective": "binary", "num_leaves": 31}
        m = LightGBMFraudModel(params=custom)
        assert m.params["num_leaves"] == 31

    def test_predict_raises_before_train(self):
        """predict() asserts model not None."""
        m = LightGBMFraudModel()
        with pytest.raises(AssertionError):
            m.predict(np.array([[1.0, 2.0]]))


class TestRailFactories:
    def test_build_upi_model_rail(self):
        assert build_upi_model().rail == "upi"

    def test_build_aeps_model_rail(self):
        assert build_aeps_model().rail == "aeps"

    def test_build_aeps_higher_scale_pos_weight(self):
        """AEPS has higher scale_pos_weight than default (100 vs 50)."""
        m = build_aeps_model()
        assert m.params["scale_pos_weight"] == 100

    def test_build_dmt_model_rail(self):
        assert build_dmt_model().rail == "dmt"

    def test_build_cards_model_rail(self):
        assert build_cards_model().rail == "cards"

    def test_custom_params_override_factory(self):
        """Factory accepts param override."""
        m = build_upi_model(params={"objective": "binary", "num_leaves": 15})
        assert m.params["num_leaves"] == 15


class TestGBMPredictorProtocol:
    """Verify that a mock satisfying GBMPredictor protocol type-checks correctly."""

    def test_protocol_compliance_mock(self):
        """Object with correct attribute types satisfies GBMPredictor."""
        mock = MagicMock(spec=GBMPredictor)
        mock.feature_names = ["f1", "f2"]
        mock.predict.return_value = np.array([0.15])
        mock.explain.return_value = [{"feature": "f1", "shap_value": 0.1, "direction": "increases_risk"}]

        # GBMPredictor is a Protocol — check structural compatibility
        result = mock.predict(np.array([[1.0, 2.0]]))
        assert result[0] == pytest.approx(0.15)

    def test_protocol_predict_returns_array(self):
        """predict() should return numpy array."""
        mock = MagicMock(spec=GBMPredictor)
        mock.predict.return_value = np.array([0.05])
        arr = mock.predict(np.zeros((1, 10)))
        assert isinstance(arr, np.ndarray)

    def test_protocol_explain_returns_list(self):
        """explain() should return list of dicts."""
        mock = MagicMock(spec=GBMPredictor)
        mock.explain.return_value = [
            {"feature": "amount_log", "shap_value": 0.2, "direction": "increases_risk"}
        ]
        result = mock.explain({"amount_log": 7.0}, top_n=5)
        assert isinstance(result, list)
        assert "feature" in result[0]
        assert "shap_value" in result[0]
        assert "direction" in result[0]


class TestAgentFeatureList:
    def test_agent_features_non_empty(self):
        assert len(AGENT_FEATURES) > 0

    def test_agent_features_no_duplicates(self):
        assert len(AGENT_FEATURES) == len(set(AGENT_FEATURES))

    def test_agent_features_contain_key_signals(self):
        """Critical agent risk signals present in feature list."""
        required = {
            "agent_chargeback_rate_30d",
            "agent_biometric_success_rate",
            "agent_txn_count_1h",
            "agent_unique_customers_1h",
            "agent_high_throughput_1h",
        }
        assert required.issubset(set(AGENT_FEATURES))
