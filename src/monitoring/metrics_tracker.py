"""
Business KPI tracking — catch rate, FPR, dollar-weighted fraud caught.

Prometheus counters updated per scoring decision.
Batch-mode evaluation reads from Postgres model_decisions table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import structlog
from prometheus_client import Counter, Gauge, Histogram

log = structlog.get_logger(__name__)

# ── Per-decision counters ─────────────────────────────────────────────────────

DECISIONS_TOTAL = Counter(
    "fraud_decisions_total",
    "Total scoring decisions",
    ["decision", "rail", "confidence"],
)
AMOUNT_SCORED = Counter(
    "fraud_amount_scored_inr_total",
    "Total INR amount scored",
    ["decision", "rail"],
)
AUDIT_WRITE_FAILURES = Counter(
    "fraud_audit_write_failures_total",
    "Audit trail write failures (dead-letter events)",
)
REDIS_MISS = Counter(
    "fraud_redis_miss_total",
    "Feature store Redis timeouts/errors (fail-open activations)",
)

# ── Model quality gauges (updated by batch evaluator) ────────────────────────

CATCH_RATE = Gauge(
    "fraud_catch_rate",
    "Fraud transaction catch rate (confirmed fraud caught / total confirmed fraud)",
    ["model_version", "rail"],
)
FALSE_POSITIVE_RATE = Gauge(
    "fraud_false_positive_rate",
    "False positive rate (BLOCK on legit / total legit)",
    ["model_version", "rail"],
)
DOLLAR_CATCH_RATE = Gauge(
    "fraud_dollar_catch_rate",
    "Dollar-weighted fraud caught (INR value caught / total fraud INR)",
    ["model_version"],
)
PRECISION_AT_THRESHOLD = Gauge(
    "fraud_precision_at_threshold",
    "Precision at operating threshold",
    ["model_version"],
)

# ── Latency ───────────────────────────────────────────────────────────────────

SCORING_LATENCY = Histogram(
    "fraud_scoring_latency_ms",
    "End-to-end scoring latency in milliseconds",
    ["rail"],
    buckets=[10, 20, 30, 50, 70, 100, 150, 200, 500],
)


# ── Per-decision recording ────────────────────────────────────────────────────

def record_decision(
    decision: str,
    rail: str,
    confidence: str,
    amount_inr: float,
    latency_ms: float,
) -> None:
    DECISIONS_TOTAL.labels(decision=decision, rail=rail, confidence=confidence).inc()
    AMOUNT_SCORED.labels(decision=decision, rail=rail).inc(amount_inr)
    SCORING_LATENCY.labels(rail=rail).observe(latency_ms)


# ── Batch evaluation dataclass ────────────────────────────────────────────────

@dataclass
class EvaluationResult:
    model_version: str
    rail: str
    catch_rate: float
    false_positive_rate: float
    dollar_catch_rate: float
    precision: float
    total_confirmed_fraud: int
    total_confirmed_legit: int
    eval_window_days: int = 30
    notes: list[str] = field(default_factory=list)

    def publish_to_prometheus(self) -> None:
        CATCH_RATE.labels(model_version=self.model_version, rail=self.rail).set(self.catch_rate)
        FALSE_POSITIVE_RATE.labels(
            model_version=self.model_version, rail=self.rail
        ).set(self.false_positive_rate)
        DOLLAR_CATCH_RATE.labels(model_version=self.model_version).set(self.dollar_catch_rate)
        PRECISION_AT_THRESHOLD.labels(model_version=self.model_version).set(self.precision)

        log.info(
            "kpi_published",
            model_version=self.model_version,
            rail=self.rail,
            catch_rate=round(self.catch_rate, 4),
            fpr=round(self.false_positive_rate, 4),
            dollar_catch_rate=round(self.dollar_catch_rate, 4),
        )

        # Warn if below SLA
        if self.catch_rate < 0.75:
            log.warning("kpi_catch_rate_below_sla", value=self.catch_rate, sla=0.75)
        if self.false_positive_rate > 0.02:
            log.warning("kpi_fpr_above_sla", value=self.false_positive_rate, sla=0.02)
        if self.dollar_catch_rate < 0.80:
            log.warning("kpi_dollar_catch_below_sla", value=self.dollar_catch_rate, sla=0.80)
