"""
Retraining trigger logic — evaluates drift + KPI thresholds and emits retrain signals.

Does NOT retrain directly. Emits structured log events consumed by:
  - Prometheus AlertManager (alert_rules.yml)
  - External scheduler / GitLab pipeline trigger
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml
import structlog

log = structlog.get_logger(__name__)

_CONFIG_PATH = Path(__file__).parents[3] / "configs" / "monitoring_config.yaml"


class RetrainPriority(str, Enum):
    P0 = "P0"   # emergency — within 4 hours
    P1 = "P1"   # within 24 hours
    P2 = "P2"   # next scheduled window
    P3 = "P3"   # weekly


@dataclass
class RetrainSignal:
    priority: RetrainPriority
    reason: str
    metric_value: float
    threshold: float
    model_version: str


def _load_config() -> dict:
    return yaml.safe_load(_CONFIG_PATH.read_text())


def evaluate_retraining_triggers(
    *,
    catch_rate_now: float,
    catch_rate_24h_ago: float,
    catch_rate_7d_ago: float,
    score_psi: float,
    tier1_psi_alerts: int,
    days_since_last_retrain: int,
    model_version: str,
) -> list[RetrainSignal]:
    cfg = _load_config()["retraining_triggers"]
    signals: list[RetrainSignal] = []

    # P0: catch rate drop > 10pp in 24h
    drop_24h = (catch_rate_24h_ago - catch_rate_now) * 100
    if drop_24h >= cfg["p0"]["catch_rate_drop_24h_pp"]:
        signals.append(RetrainSignal(
            priority=RetrainPriority.P0,
            reason="catch_rate_24h_drop",
            metric_value=drop_24h,
            threshold=cfg["p0"]["catch_rate_drop_24h_pp"],
            model_version=model_version,
        ))

    # P1: score PSI > 0.25 OR catch rate drop > 5pp weekly
    if score_psi >= cfg["p1"]["score_psi_threshold"]:
        signals.append(RetrainSignal(
            priority=RetrainPriority.P1,
            reason="score_psi_high",
            metric_value=score_psi,
            threshold=cfg["p1"]["score_psi_threshold"],
            model_version=model_version,
        ))

    drop_7d = (catch_rate_7d_ago - catch_rate_now) * 100
    if drop_7d >= cfg["p1"]["catch_rate_drop_weekly_pp"]:
        signals.append(RetrainSignal(
            priority=RetrainPriority.P1,
            reason="catch_rate_7d_drop",
            metric_value=drop_7d,
            threshold=cfg["p1"]["catch_rate_drop_weekly_pp"],
            model_version=model_version,
        ))

    # P2: ≥2 Tier-1 features PSI > threshold
    if tier1_psi_alerts >= cfg["p2"]["tier1_features_psi_above_threshold_count"]:
        signals.append(RetrainSignal(
            priority=RetrainPriority.P2,
            reason="tier1_feature_drift",
            metric_value=float(tier1_psi_alerts),
            threshold=float(cfg["p2"]["tier1_features_psi_above_threshold_count"]),
            model_version=model_version,
        ))

    # P3: weekly scheduled
    if days_since_last_retrain >= cfg["p3"]["days_since_last_retrain"]:
        signals.append(RetrainSignal(
            priority=RetrainPriority.P3,
            reason="weekly_scheduled",
            metric_value=float(days_since_last_retrain),
            threshold=float(cfg["p3"]["days_since_last_retrain"]),
            model_version=model_version,
        ))

    for s in signals:
        log.warning(
            "retrain_signal",
            priority=s.priority,
            reason=s.reason,
            metric_value=round(s.metric_value, 4),
            threshold=s.threshold,
            model_version=s.model_version,
        )

    return signals


def check_rollback_needed(
    *,
    catch_rate_drop_post_deploy_pp: float,
    latency_p95_ms: float,
    error_rate: float,
    model_version: str,
) -> bool:
    cfg = _load_config()["rollback"]["auto_rollback_triggers"]

    if catch_rate_drop_post_deploy_pp >= cfg["catch_rate_drop_post_deploy_pp"]:
        log.critical(
            "rollback_triggered",
            reason="catch_rate_drop",
            value=catch_rate_drop_post_deploy_pp,
            model_version=model_version,
        )
        return True

    if latency_p95_ms >= cfg["latency_p95_ms_threshold"]:
        log.critical(
            "rollback_triggered",
            reason="latency_p95_breach",
            value=latency_p95_ms,
            model_version=model_version,
        )
        return True

    if error_rate >= cfg["error_rate_threshold"]:
        log.critical(
            "rollback_triggered",
            reason="error_rate_high",
            value=error_rate,
            model_version=model_version,
        )
        return True

    return False
