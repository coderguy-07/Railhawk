"""
/v1/admin/* — operational endpoints for fraud detection management.

All endpoints require the same Bearer token auth as /v1/transaction/score.
REVIEW queue: transactions flagged for manual review pulled from Postgres.
SHAP lookup: top_reasons for a given txn_id pulled from shap_explanations.
Score distribution: aggregated risk score histogram from model_decisions.
"""
from __future__ import annotations

import json
from typing import Any, Literal, Optional

import structlog
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/v1/admin", tags=["admin"])


# ── Response models ───────────────────────────────────────────────────────────

class ShapExplanation(BaseModel):
    transaction_id: str
    audit_id: Optional[str]
    top_reasons: list[dict[str, Any]]
    base_fraud_prob: Optional[float]
    model_version: Optional[str]


class ReviewQueueItem(BaseModel):
    transaction_id: str
    decision: str
    risk_score: float
    rail: str
    amount_inr: Optional[float]
    customer_id_hash: str
    model_version: str
    latency_ms: Optional[float]
    rules_triggered: list[dict]
    timestamp_utc: Optional[str]


class ReviewQueueResponse(BaseModel):
    items: list[ReviewQueueItem]
    total: int
    page: int
    page_size: int


class ScoreBucket(BaseModel):
    bucket_label: str       # e.g. "0.0-0.1"
    bucket_min: float
    bucket_max: float
    count: int
    pct: float


class ScoreDistributionResponse(BaseModel):
    rail: Optional[str]
    decision: Optional[str]
    total_scored: int
    buckets: list[ScoreBucket]


# ── SHAP lookup ───────────────────────────────────────────────────────────────

@router.get("/shap/{transaction_id}", response_model=ShapExplanation)
async def get_shap(transaction_id: str, request: Request) -> ShapExplanation:
    """Return SHAP top_reasons for a previously scored transaction."""
    pg_pool = getattr(request.app.state.app_state, "pg_pool", None)
    if pg_pool is None:
        raise HTTPException(status_code=503, detail="Postgres unavailable")

    async with pg_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT se.transaction_id, se.audit_id::text, se.top_reasons,
                   se.base_fraud_prob, se.model_version
            FROM shap_explanations se
            WHERE se.transaction_id = $1
            ORDER BY se.stored_at DESC
            LIMIT 1
            """,
            transaction_id,
        )

    if row is None:
        raise HTTPException(status_code=404, detail="Transaction not found or SHAP not stored")

    top_reasons = row["top_reasons"]
    if isinstance(top_reasons, str):
        top_reasons = json.loads(top_reasons)

    return ShapExplanation(
        transaction_id=row["transaction_id"],
        audit_id=row["audit_id"],
        top_reasons=top_reasons or [],
        base_fraud_prob=row["base_fraud_prob"],
        model_version=row["model_version"],
    )


# ── REVIEW queue ──────────────────────────────────────────────────────────────

@router.get("/review-queue", response_model=ReviewQueueResponse)
async def get_review_queue(
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    rail: Optional[str] = Query(default=None),
    min_risk_score: float = Query(default=0.0, ge=0.0, le=1.0),
) -> ReviewQueueResponse:
    """Return paginated REVIEW-decision transactions, newest first."""
    pg_pool = getattr(request.app.state.app_state, "pg_pool", None)
    if pg_pool is None:
        raise HTTPException(status_code=503, detail="Postgres unavailable")

    offset = (page - 1) * page_size

    async with pg_pool.acquire() as conn:
        rail_filter = "AND t.rail = $4" if rail else ""
        count_row = await conn.fetchrow(
            f"""
            SELECT COUNT(*) as total
            FROM model_decisions md
            JOIN transactions t ON t.transaction_id = md.transaction_id
            WHERE md.decision = 'REVIEW'
              AND md.risk_score >= $1
              {rail_filter}
            """,
            min_risk_score,
            *([rail] if rail else []),
        )
        total = count_row["total"] if count_row else 0

        rows = await conn.fetch(
            f"""
            SELECT md.transaction_id, md.decision, md.risk_score, t.rail,
                   t.amount_inr, md.customer_id_hash, md.model_version,
                   md.latency_ms, md.rules_triggered,
                   t.timestamp_utc::text as timestamp_utc
            FROM model_decisions md
            JOIN transactions t ON t.transaction_id = md.transaction_id
            WHERE md.decision = 'REVIEW'
              AND md.risk_score >= $1
              {rail_filter}
            ORDER BY md.scored_at DESC
            LIMIT $2 OFFSET $3
            """,
            min_risk_score,
            page_size,
            offset,
            *([rail] if rail else []),
        )

    items = []
    for r in rows:
        rules = r["rules_triggered"]
        if isinstance(rules, str):
            rules = json.loads(rules)
        items.append(ReviewQueueItem(
            transaction_id=r["transaction_id"],
            decision=r["decision"],
            risk_score=float(r["risk_score"]),
            rail=r["rail"],
            amount_inr=float(r["amount_inr"]) if r["amount_inr"] is not None else None,
            customer_id_hash=r["customer_id_hash"],
            model_version=r["model_version"],
            latency_ms=float(r["latency_ms"]) if r["latency_ms"] is not None else None,
            rules_triggered=rules or [],
            timestamp_utc=r["timestamp_utc"],
        ))

    return ReviewQueueResponse(items=items, total=total, page=page, page_size=page_size)


# ── Score distributions ───────────────────────────────────────────────────────

@router.get("/score-distribution", response_model=ScoreDistributionResponse)
async def get_score_distribution(
    request: Request,
    rail: Optional[str] = Query(default=None),
    decision: Optional[Literal["ALLOW", "REVIEW", "BLOCK"]] = Query(default=None),
    lookback_hours: int = Query(default=24, ge=1, le=720),
    n_buckets: int = Query(default=10, ge=2, le=50),
) -> ScoreDistributionResponse:
    """Return risk score histogram for recent decisions."""
    pg_pool = getattr(request.app.state.app_state, "pg_pool", None)
    if pg_pool is None:
        raise HTTPException(status_code=503, detail="Postgres unavailable")

    async with pg_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT md.risk_score
            FROM model_decisions md
            JOIN transactions t ON t.transaction_id = md.transaction_id
            WHERE md.scored_at >= NOW() - ($1 || ' hours')::interval
              AND ($2::text IS NULL OR t.rail = $2)
              AND ($3::text IS NULL OR md.decision = $3)
            """,
            str(lookback_hours),
            rail,
            decision,
        )

    scores = [float(r["risk_score"]) for r in rows if r["risk_score"] is not None]
    total = len(scores)

    bucket_width = 1.0 / n_buckets
    buckets: list[ScoreBucket] = []
    for i in range(n_buckets):
        lo = round(i * bucket_width, 4)
        hi = round((i + 1) * bucket_width, 4)
        count = sum(1 for s in scores if lo <= s < hi)
        # last bucket inclusive of 1.0
        if i == n_buckets - 1:
            count = sum(1 for s in scores if lo <= s <= hi)
        buckets.append(ScoreBucket(
            bucket_label=f"{lo:.2f}-{hi:.2f}",
            bucket_min=lo,
            bucket_max=hi,
            count=count,
            pct=round(count / total * 100, 2) if total else 0.0,
        ))

    return ScoreDistributionResponse(
        rail=rail,
        decision=decision,
        total_scored=total,
        buckets=buckets,
    )
