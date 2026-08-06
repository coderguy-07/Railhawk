"""
Parallel inference orchestrator — Layer 2 models via asyncio.gather.

Wall clock = LSTM dominates (~6ms ONNX), NOT additive 30+60+30ms.
ThreadPoolExecutor for CPU-bound model calls (GIL released by NumPy/ONNX).
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import structlog

from fraud_detection.src.inference.decision_engine import probability_to_decision
from fraud_detection.src.inference.protocols import AnomalyScorer, GBMPredictor, SequencePredictor
from fraud_detection.src.models.agent_risk_model import AgentRiskModel
from fraud_detection.src.models.dmt_mule_detector import MuleDetector
from fraud_detection.src.models.ensemble import MetaLearner
from fraud_detection.src.models.fraud_ring_gnn import FraudRingDetector
from fraud_detection.src.models.isolation_forest import IsolationForestScorer
from fraud_detection.src.models.rules_engine import HARD_BLOCK, SOFT_BLOCK, RulesEngine

log = structlog.get_logger(__name__)

_CPU_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="fraud_model")
_CHALLENGER_TRAFFIC_PCT = int(os.getenv("CHALLENGER_TRAFFIC_PCT", "10"))


class ModelRegistry:
    """Holds all loaded models. Populated at FastAPI lifespan startup."""

    def __init__(self) -> None:
        self.lgbm: Optional[GBMPredictor] = None
        self.xgb: Optional[GBMPredictor] = None         # optional; falls back to lgbm score
        self.catboost: Optional[GBMPredictor] = None    # optional; falls back to lgbm score
        self.lstm: Optional[SequencePredictor] = None
        self.autoencoder: Optional[AnomalyScorer] = None
        self.isoforest: Optional[IsolationForestScorer] = None  # optional; falls back to ae_score
        self.meta: Optional[MetaLearner] = None
        self.rules: Optional[RulesEngine] = None
        self.gnn: Optional[FraudRingDetector] = None  # post-decision ring detector; None = disabled
        self.agent_risk: Optional[AgentRiskModel] = None   # BC agent risk; None = disabled
        self.mule_detector: Optional[MuleDetector] = None  # DMT mule detector; None = disabled
        self.model_version: str = "unknown"
        self.challenger: Optional[ModelRegistry] = None  # shadow challenger; None = champion-only

    def is_ready(self) -> bool:
        return all([
            self.lgbm is not None,
            self.lstm is not None,
            self.autoencoder is not None,
            self.meta is not None,
            self.rules is not None,
        ])


async def score(
    features: dict[str, float],
    sequence: Optional[np.ndarray],
    rail: str,
    blocklist_hits: dict[str, bool],
    rules_soft_count: float,
    registry: ModelRegistry,
    loop: Optional[asyncio.AbstractEventLoop] = None,
    txn_id: str = "",
) -> dict[str, Any]:
    """
    Full 3-layer scoring pipeline.

    Returns dict with decision, risk_score, model_scores, top_reasons.
    """
    t0 = time.perf_counter()

    if loop is None:
        loop = asyncio.get_event_loop()

    # ── Layer 1: Rules Engine ────────────────────────────────────────────────
    rule_action, triggered_rules = registry.rules.evaluate(
        features, rail, blocklist_hits
    )

    if rule_action == HARD_BLOCK:
        latency_ms = (time.perf_counter() - t0) * 1000
        log.info("hard_block", rail=rail, latency_ms=round(latency_ms, 2))
        return {
            "decision": "BLOCK",
            "risk_score": 1.0,
            "risk_score_int": 1000,
            "model_scores": {},
            "rules_triggered": triggered_rules,
            "top_reasons": [{"feature": r["reason_code"], "shap_value": 1.0, "direction": "increases_risk"}
                            for r in triggered_rules],
            "latency_ms": latency_ms,
            "model_version": registry.model_version,
            "confidence": "HIGH",
        }

    # ── Layer 2: Parallel ML models ──────────────────────────────────────────
    feat_array = np.array([[features.get(f, 0.0) for f in registry.lgbm.feature_names]])

    lgbm_task = loop.run_in_executor(_CPU_POOL, _predict_lgbm, registry.lgbm, feat_array)
    lstm_task = loop.run_in_executor(_CPU_POOL, _predict_lstm, registry.lstm, sequence)
    ae_task = loop.run_in_executor(_CPU_POOL, _predict_ae, registry.autoencoder, features)

    # XGBoost, CatBoost, IsolationForest are optional — started in the same gather batch when present
    optional_tasks: list = []
    if registry.xgb is not None:
        xgb_arr = np.array([[features.get(f, 0.0) for f in registry.xgb.feature_names]])
        optional_tasks.append(loop.run_in_executor(_CPU_POOL, _predict_lgbm, registry.xgb, xgb_arr))
    if registry.catboost is not None:
        cb_arr = np.array([[features.get(f, 0.0) for f in registry.catboost.feature_names]])
        optional_tasks.append(loop.run_in_executor(_CPU_POOL, _predict_lgbm, registry.catboost, cb_arr))
    if registry.isoforest is not None:
        optional_tasks.append(loop.run_in_executor(_CPU_POOL, _predict_ae, registry.isoforest, features))

    gathered = await asyncio.gather(lgbm_task, lstm_task, ae_task, *optional_tasks)
    lgbm_score, lstm_score, ae_score = gathered[0], gathered[1], gathered[2]

    xgb_score = lgbm_score      # fallback when xgb not loaded
    catboost_score = lgbm_score
    isoforest_score = ae_score  # fallback when isoforest not loaded
    _opt_idx = 3
    if registry.xgb is not None:
        xgb_score = gathered[_opt_idx]; _opt_idx += 1
    if registry.catboost is not None:
        catboost_score = gathered[_opt_idx]; _opt_idx += 1
    if registry.isoforest is not None:
        isoforest_score = gathered[_opt_idx]; _opt_idx += 1

    # ── Layer 3: Meta-learner + calibration ──────────────────────────────────
    user_cold_start = float(features.get("user_is_cold_start", 0.0))
    prob, _score = registry.meta.predict_single(
        lgbm=lgbm_score,
        xgb=xgb_score,
        catboost=catboost_score,
        lstm=lstm_score,
        ae=ae_score,
        isoforest=isoforest_score,
        rules_soft_count=rules_soft_count,
        user_is_cold_start=user_cold_start,
    )
    risk_int, decision = probability_to_decision(prob, rail)

    # Override ALLOW → REVIEW if rules returned SOFT_BLOCK
    if rule_action == SOFT_BLOCK and decision == "ALLOW":
        decision = "REVIEW"

    # ── Specialist models (observational — do not affect ensemble weights) ──────
    agent_risk_score: Optional[float] = None
    if registry.agent_risk is not None:
        try:
            agent_risk_score = round(registry.agent_risk.predict(features), 4)
        except Exception:
            pass

    mule_probability: Optional[float] = None
    if registry.mule_detector is not None and rail == "dmt":
        try:
            signal = registry.mule_detector.detect(features)
            mule_probability = round(signal.mule_probability, 4)
            if signal.risk_tier == "HIGH":
                log.warning(
                    "mule_signal_high",
                    mule_probability=mule_probability,
                    cascading_depth=signal.cascading_depth,
                    alert_reasons=signal.alert_reasons,
                    txn_id=txn_id,
                )
        except Exception:
            pass

    # ── SHAP explanations (TreeSHAP, ~2ms) ───────────────────────────────────
    top_reasons = []
    try:
        top_reasons = registry.lgbm.explain(features, top_n=5)
    except Exception as e:
        log.warning("shap_failed", error=str(e))

    latency_ms = (time.perf_counter() - t0) * 1000
    log.info(
        "scored",
        rail=rail,
        decision=decision,
        risk_score=round(prob, 4),
        latency_ms=round(latency_ms, 2),
        agent_risk_score=agent_risk_score,
        mule_probability=mule_probability,
    )

    result = {
        "decision": decision,
        "risk_score": round(prob, 6),
        "risk_score_int": risk_int,
        "model_scores": {
            "lightgbm": round(lgbm_score, 4),
            "xgboost": round(xgb_score, 4) if registry.xgb is not None else None,
            "catboost": round(catboost_score, 4) if registry.catboost is not None else None,
            "lstm": round(lstm_score, 4),
            "autoencoder": round(ae_score, 4),
            "agent_risk": agent_risk_score,
            "mule_probability": mule_probability,
        },
        "rules_triggered": triggered_rules,
        "top_reasons": top_reasons,
        "latency_ms": round(latency_ms, 2),
        "model_version": registry.model_version,
        "confidence": "HIGH",
    }

    # Champion/challenger shadow routing — deterministic hash split, log-only (no effect on response)
    if registry.challenger is not None and registry.challenger.is_ready():
        bucket = int(hashlib.md5(txn_id.encode() or b"x").hexdigest(), 16) % 100
        if bucket < _CHALLENGER_TRAFFIC_PCT:
            asyncio.ensure_future(
                _score_challenger(features, sequence, rail, blocklist_hits,
                                  rules_soft_count, registry.challenger, loop, txn_id)
            )

    return result


# ── Challenger shadow scoring (fire-and-forget, log only) ────────────────────

async def _score_challenger(
    features: dict[str, float],
    sequence: Optional[np.ndarray],
    rail: str,
    blocklist_hits: dict[str, bool],
    rules_soft_count: float,
    challenger: ModelRegistry,
    loop: Optional[asyncio.AbstractEventLoop],
    txn_id: str,
) -> None:
    try:
        result = await score(
            features=features,
            sequence=sequence,
            rail=rail,
            blocklist_hits=blocklist_hits,
            rules_soft_count=rules_soft_count,
            registry=challenger,
            loop=loop,
            txn_id="",  # no recursive challenger dispatch
        )
        log.info(
            "challenger_scored",
            txn_id=txn_id,
            challenger_decision=result["decision"],
            challenger_risk_score=result["risk_score"],
            challenger_version=challenger.model_version,
        )
    except Exception as exc:
        log.warning("challenger_score_failed", txn_id=txn_id, error=str(exc))


# ── CPU-bound model wrappers (run in ThreadPoolExecutor) ─────────────────────

def _predict_lgbm(model: GBMPredictor, X: np.ndarray) -> float:
    try:
        return float(model.predict(X)[0])
    except Exception:
        return 0.5


def _predict_lstm(predictor: Optional[SequencePredictor], sequence: Optional[np.ndarray]) -> float:
    if predictor is None or sequence is None:
        return 0.5
    try:
        return predictor.predict(sequence)
    except Exception:
        return 0.5


def _predict_ae(scorer: Optional[AnomalyScorer], features: dict[str, float]) -> float:
    if scorer is None:
        return 0.5
    try:
        return scorer.score_single(features)
    except Exception:
        return 0.5
