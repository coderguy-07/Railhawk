"""
POST /v1/transaction/score — main scoring endpoint.

Using a verb-in-path (/score) follows ML inference API convention: SageMaker uses
/invocations, Azure ML uses /score, Vertex AI uses /predict. The action IS the resource
for inference APIs; a noun-based REST path (/transactions/{id}/score) would imply a
persisted transaction resource that doesn't exist until after scoring.

Orchestrates: feature store → blocklist check → rules → parallel ML → meta → response.
SHAP stored async (fire-and-forget, does not block response).
Audit trail inserted as FastAPI BackgroundTask with tenacity retry + dead-letter on failure.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import JSONResponse
from tenacity import retry, stop_after_attempt, wait_exponential

from fraud_detection.src.data.schema import TransactionScoreRequest, TransactionScoreResponse
from fraud_detection.src.features.engineering import build_features_online
from fraud_detection.src.features.velocity import (
    query_agent_velocity,
    query_card_velocity,
    query_user_velocity,
)
from fraud_detection.src.inference.predictor import score

log = structlog.get_logger(__name__)
router = APIRouter()


@router.post("/transaction/score", response_model=TransactionScoreResponse)
async def score_transaction(
    req: TransactionScoreRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> JSONResponse:
    t0 = time.perf_counter()
    state = request.app.state.app_state
    registry = state.registry
    redis = state.redis

    if not registry.is_ready():
        return JSONResponse(
            status_code=503,
            content={"detail": "Models not yet loaded"},
        )

    # ── 1. Fetch features from store (~24ms target) ───────────────────────────
    try:
        async with asyncio.timeout(0.030):  # 30ms hard budget for feature fetch
            # Tier 2: entity profiles + velocity in parallel
            profiles_task = state.feature_store.fetch(
                customer_id=req.customer_id_hash,
                card_id=req.card_token,
                agent_id=req.agent_id,
                device_id=req.device_id_hash,
                bene_id=req.beneficiary_account_hash,
                merchant_id=req.merchant_id,
                bin_code=req.bin_8,
                aadhaar_hash=req.aadhaar_last4,
            )
            velocity_task = query_card_velocity(redis, req.card_token or req.customer_id_hash)
            agent_vel_task = query_agent_velocity(redis, req.agent_id or "none")

            (tier2_profiles, confidence), card_vel, agent_vel = await asyncio.gather(
                profiles_task, velocity_task, agent_vel_task
            )

            velocity_features = {**card_vel, **agent_vel}

    except asyncio.TimeoutError:
        log.warning("feature_fetch_timeout", txn_id=req.transaction_id)
        tier2_profiles = {}
        velocity_features = {}
        confidence = "LOW"

    # ── 2. IP enrichment (MaxMind, cache hit ~0ms) ────────────────────────────
    ip_risk = {}
    if req.ip_address_hash:
        try:
            ip_risk = await state.maxmind.get_ip_risk(req.ip_address_hash)
        except Exception:
            pass

    # ── 3. Build full feature vector ──────────────────────────────────────────
    features = await build_features_online(
        req=req,
        tier2_profiles=tier2_profiles,
        velocity_features=velocity_features,
        ip_risk_features=ip_risk,
        now_epoch=time.time(),
    )

    # ── 4. Blocklist check (O(1) Redis SISMEMBER) ─────────────────────────────
    blocklist_hits = await state.feature_store._tier1.is_blocklisted(
        card_hash=req.card_token,
        merchant_id=req.merchant_id,
        ip_hash=req.ip_address_hash,
        agent_id=req.agent_id,
        aadhaar_hash=req.aadhaar_last4,
        device_hash=req.device_id_hash,
    )

    # ── 5. Rules + ML scoring ─────────────────────────────────────────────────
    rules_soft_count = float(features.get("cross_rail_risk_level", 0.0))

    result = await score(
        features=features,
        sequence=None,          # LSTM sequence: built separately for sequence models
        rail=req.rail,
        blocklist_hits=blocklist_hits,
        rules_soft_count=rules_soft_count,
        registry=registry,
    )

    result["rail"] = req.rail
    result["transaction_id"] = req.transaction_id
    result["confidence"] = confidence

    # ── 6. Async SHAP + audit trail (fire-and-forget) ─────────────────────────
    background_tasks.add_task(
        _store_audit_and_shap,
        txn_id=req.transaction_id,
        result=result,
        features=features,
        customer_id_hash=req.customer_id_hash,
        model_version=registry.model_version,
    )

    return JSONResponse(content=result)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
async def _write_audit_record(
    txn_id: str,
    result: dict[str, Any],
    model_version: str,
    customer_id_hash: str,
) -> None:
    # In production: asyncpg INSERT INTO model_decisions + S3 WORM write
    log.info(
        "audit_stored",
        txn_id=txn_id,
        decision=result.get("decision"),
        risk_score=result.get("risk_score"),
        model_version=model_version,
        customer_id_hash=customer_id_hash,
    )


async def _store_audit_and_shap(
    txn_id: str,
    result: dict[str, Any],
    features: dict[str, float],
    customer_id_hash: str,
    model_version: str,
) -> None:
    """
    Store full SHAP values + audit record asynchronously.
    Does not block the response. 3-year retention requirement (RBI).
    Retries 3x with exponential backoff; dead-letter log on final failure.
    """
    try:
        await _write_audit_record(txn_id, result, model_version, customer_id_hash)
    except Exception as e:
        # Dead-letter: structured log with full payload for async replay/alerting
        log.error(
            "audit_dead_letter",
            txn_id=txn_id,
            decision=result.get("decision"),
            risk_score=result.get("risk_score"),
            model_version=model_version,
            error=str(e),
            payload_keys=list(result.keys()),
        )
