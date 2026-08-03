"""
BC agent risk monitoring.

Reads agent Tier-2 profiles from Redis (key: agent:{agent_id}:risk),
evaluates alert conditions, and publishes Prometheus metrics.
Single Responsibility: agent-level risk signals only — not transaction scoring.

Call run_agent_monitor_cycle() on a background schedule (every 15 minutes).
The caller supplies which agent_ids to check (e.g. from a daily scheduled list
or a sorted set maintained by the velocity pipeline).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import structlog
from prometheus_client import Counter, Gauge

log = structlog.get_logger(__name__)

# Redis key pattern for agent Tier-2 profile — must match store.py:T2_KEY_AGENT
_AGENT_KEY = "agent:{agent_id}:risk"

# ── Prometheus metrics ────────────────────────────────────────────────────────

AGENT_HIGH_RISK_COUNT = Gauge(
    "fraud_agent_high_risk_total",
    "Number of BC agents currently flagged as high risk",
)
AGENT_TXNS_BLOCKED = Counter(
    "fraud_agent_txns_blocked_total",
    "Transactions blocked due to agent-level risk",
    ["agent_id"],
)
AGENT_BIOMETRIC_SUCCESS_RATE = Gauge(
    "fraud_agent_biometric_success_rate",
    "Biometric success rate for BC agent (batch-updated daily)",
    ["agent_id"],
)
AGENT_UNIQUE_CUSTOMERS = Gauge(
    "fraud_agent_unique_customers_24h",
    "Unique customers served by agent in last 24h (batch-updated daily)",
    ["agent_id"],
)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class AgentRiskSummary:
    agent_id: str
    biometric_success_rate: float   # 0.0–1.0; too-perfect = suspicious
    chargeback_rate_30d: float      # >5% in 30 days = high risk
    days_since_onboarding: int      # new agents + alerts = escalated risk
    geographic_spread_km: float     # serving far-district customers
    amount_variance_30d: float      # near-zero = automated fraud
    risk_score_t2: float            # precomputed composite from daily batch
    is_high_risk: bool = False
    alert_reasons: list[str] = field(default_factory=list)


# ── Alert thresholds ──────────────────────────────────────────────────────────
# Two or more signals required to flag high risk (reduces false positives).

_ALERT_RULES: list[tuple[str, str, float, bool]] = [
    # (field_name, alert_reason, threshold, trigger_when_above)
    ("biometric_success_rate", "perfect_biometric_rate",  0.99,  True),
    ("chargeback_rate_30d",    "high_chargeback_rate",    0.05,  True),
    ("geographic_spread_km",   "wide_geographic_spread",  200.0, True),
    ("amount_variance_30d",    "uniform_amounts",         0.1,   False),  # trigger when BELOW threshold
    ("risk_score_t2",          "elevated_precomputed_risk", 0.6, True),
]


def evaluate_agent_risk(summary: AgentRiskSummary) -> AgentRiskSummary:
    """
    Apply alert rules to agent summary.
    Sets is_high_risk=True when ≥2 signals fire.
    Mutates and returns summary (for chaining).
    """
    alerts: list[str] = []

    for field_name, reason, threshold, trigger_above in _ALERT_RULES:
        value = getattr(summary, field_name, None)
        if value is None:
            continue
        fired = (value >= threshold) if trigger_above else (value < threshold)
        if fired:
            alerts.append(reason)

    # New agents (<30 days) with any alert signal = escalate
    if summary.days_since_onboarding < 30 and alerts:
        alerts.append("new_agent_with_alert")

    summary.alert_reasons = alerts
    summary.is_high_risk = len(alerts) >= 2

    if summary.is_high_risk:
        log.warning(
            "agent_high_risk",
            agent_id=summary.agent_id,
            alerts=alerts,
            biometric_success_rate=summary.biometric_success_rate,
            chargeback_rate_30d=summary.chargeback_rate_30d,
        )

    return summary


async def fetch_agent_summaries(
    redis,
    agent_ids: list[str],
) -> list[AgentRiskSummary]:
    """
    Fetch agent Tier-2 profiles from Redis in a single pipeline.
    O(1) round-trips regardless of agent count.
    """
    if not agent_ids:
        return []

    async with redis.pipeline(transaction=False) as pipe:
        for agent_id in agent_ids:
            pipe.hgetall(_AGENT_KEY.format(agent_id=agent_id))
        results = await pipe.execute()

    summaries = []
    for agent_id, raw in zip(agent_ids, results):
        if not raw:
            continue
        summaries.append(_parse_profile(agent_id, raw))

    return summaries


def _parse_profile(agent_id: str, raw: dict) -> AgentRiskSummary:
    def _float(key: str, default: float = 0.0) -> float:
        try:
            return float(raw.get(key, default))
        except (ValueError, TypeError):
            return default

    def _int(key: str, default: int = 365) -> int:
        try:
            return int(float(raw.get(key, default)))
        except (ValueError, TypeError):
            return default

    return AgentRiskSummary(
        agent_id=agent_id,
        biometric_success_rate=_float("biometric_success_rate", 0.85),
        chargeback_rate_30d=_float("chargeback_rate_30d"),
        days_since_onboarding=_int("days_since_onboarding", 365),
        geographic_spread_km=_float("geographic_spread_km"),
        amount_variance_30d=_float("amount_variance_30d", 1.0),
        risk_score_t2=_float("risk_score"),
    )


async def run_agent_monitor_cycle(
    redis,
    agent_ids: list[str],
) -> list[AgentRiskSummary]:
    """
    Full monitoring cycle for the given agent list:
      1. Fetch Tier-2 profiles from Redis
      2. Evaluate alert conditions
      3. Publish Prometheus metrics
      4. Return high-risk agents for downstream action

    Caller is responsible for supplying agent_ids (e.g. from a daily scheduled
    list, an admin-managed set, or a Redis ZSET maintained by the velocity pipeline).
    """
    summaries = await fetch_agent_summaries(redis, agent_ids)
    evaluated = [evaluate_agent_risk(s) for s in summaries]

    _publish_metrics(evaluated)

    high_risk = [s for s in evaluated if s.is_high_risk]
    if high_risk:
        log.warning(
            "agent_monitor_cycle",
            total_checked=len(evaluated),
            high_risk_count=len(high_risk),
        )

    return high_risk


def _publish_metrics(summaries: list[AgentRiskSummary]) -> None:
    AGENT_HIGH_RISK_COUNT.set(sum(1 for s in summaries if s.is_high_risk))
    for s in summaries:
        AGENT_BIOMETRIC_SUCCESS_RATE.labels(agent_id=s.agent_id).set(s.biometric_success_rate)
