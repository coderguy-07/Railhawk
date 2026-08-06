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
import hashlib
import json
import os
import threading
import time
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import JSONResponse
from tenacity import retry, stop_after_attempt, wait_exponential

from fraud_detection.src.cross_rail.propagator import propagate_decision
from fraud_detection.src.data.schema import TransactionScoreRequest, TransactionScoreResponse
from fraud_detection.src.features.cross_entity import fetch_pair_features
from fraud_detection.src.features.engineering import build_features_online
from fraud_detection.src.models.fraud_ring_gnn import FraudRingDetector
from fraud_detection.src.features.velocity import (
    increment_agent,
    increment_card,
    increment_user,
    query_agent_velocity,
    query_card_velocity,
    query_user_velocity,
)
from fraud_detection.src.inference.predictor import score
from fraud_detection.src.monitoring.metrics_tracker import AMOUNT_SCORED, DECISIONS_TOTAL

log = structlog.get_logger(__name__)
router = APIRouter()

_score_file_lock = threading.Lock()


def _write_merchant_score_to_file(vpa_hash: str, score: float) -> None:
    """Write/update merchant fraud score in shared JSON file (staging file mode)."""
    path = os.path.expanduser(
        os.getenv("FRAUD_SCORE_FILE", "~/kg-data/scores/merchant_scores.json")
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _score_file_lock:
        try:
            with open(path) as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            data = {}
        data[vpa_hash] = score
        with open(path, "w") as f:
            json.dump(data, f)


@router.post("/transaction/score", response_model=TransactionScoreResponse, response_model_exclude_none=True)
async def score_transaction(
    req: TransactionScoreRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> TransactionScoreResponse:
    t0 = time.perf_counter()
    state = request.app.state.app_state
    registry = state.registry
    redis = state.redis

    if not registry.is_ready():
        raise HTTPException(status_code=503, detail="Models not yet loaded")

    # ── 1. Fetch features from store (~24ms target) ───────────────────────────
    taps_patterns: dict[str, float] = {}
    try:
        async with asyncio.timeout(0.030):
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
            user_vel_task = query_user_velocity(redis, req.customer_id_hash)
            taps_task = state.feature_store.fetch_taps_patterns(
                vpa_hash=req.vpa_sender_hash,
                mobile_hash=req.customer_id_hash,
            )
            pair_task = fetch_pair_features(
                redis,
                card_id=req.card_token,
                agent_id=req.agent_id,
                device_id=req.device_id_hash,
                aadhaar_last4=req.aadhaar_last4,
                bene_id=req.beneficiary_account_hash,
            )

            (tier2_profiles, confidence), card_vel, agent_vel, user_vel, taps_patterns, pair_features = (
                await asyncio.gather(
                    profiles_task, velocity_task, agent_vel_task, user_vel_task, taps_task, pair_task
                )
            )
            velocity_features = {**card_vel, **agent_vel, **user_vel, **pair_features}

    except asyncio.TimeoutError:
        log.warning("feature_fetch_timeout", txn_id=req.transaction_id)
        tier2_profiles = {}
        velocity_features = {}
        taps_patterns = {}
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
        cross_rail_risk=tier2_profiles.get("cross_rail", {}),
        ip_risk_features=ip_risk,
        now_epoch=time.time(),
        taps_patterns=taps_patterns,
    )

    # ── 4. Blocklist check (O(1) Redis SISMEMBER) ─────────────────────────────
    blocklist_hits = await state.feature_store.is_blocklisted(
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
        sequence=None,
        rail=req.rail,
        blocklist_hits=blocklist_hits,
        rules_soft_count=rules_soft_count,
        registry=registry,
        txn_id=req.transaction_id,
    )

    result["rail"] = req.rail
    result["transaction_id"] = req.transaction_id
    result["confidence"] = confidence

    # ── 5b. Prometheus counters ───────────────────────────────────────────────
    decision = result["decision"]
    DECISIONS_TOTAL.labels(
        decision=decision, rail=req.rail, confidence=result["confidence"]
    ).inc()
    AMOUNT_SCORED.labels(decision=decision, rail=req.rail).inc(float(req.amount_inr))

    # ── 5c. Cross-rail risk propagation (fire-and-forget) ─────────────────────
    if decision in ("BLOCK", "REVIEW"):
        triggered = result.get("rules_triggered") or []
        reason_code = triggered[0]["reason_code"] if triggered else decision
        asyncio.ensure_future(propagate_decision(
            redis=redis,
            decision=decision,
            aadhaar_hash=req.aadhaar_last4 or req.customer_id_hash,
            triggered_rail=req.rail,
            reason_code=reason_code,
            txn_id=req.transaction_id,
        ))

    # ── 5d. GNN fraud-ring detection — async post-decision, BLOCK only ────────
    if result.get("decision") == "BLOCK" and registry.gnn is not None:
        asyncio.ensure_future(_run_gnn_post_decision(
            gnn=registry.gnn,
            customer_id_hash=req.customer_id_hash,
            agent_id=req.agent_id,
            device_id_hash=req.device_id_hash,
            card_token=req.card_token,
            txn_id=req.transaction_id,
        ))

    # ── 6. Audit trail — bounded await then background fallback ──────────────
    req_data = {
        "rail": req.rail,
        "amount_inr": float(req.amount_inr),
        "channel": req.channel,
        "data_source": req.data_source,
        "timestamp_utc": req.timestamp_utc.isoformat() if req.timestamp_utc else None,
        "merchant_id": req.merchant_id,
    }
    audit_kwargs = dict(
        txn_id=req.transaction_id,
        result=result,
        customer_id_hash=req.customer_id_hash,
        model_version=registry.model_version,
        req_data=req_data,
        pg_pool=getattr(state, "pg_pool", None),
        redis=redis,
        card_id=req.card_token,
        agent_id=req.agent_id,
        client_id=req.client_id,
        trace_id=getattr(request.state, "trace_id", None),
        vpa_receiver_hash=req.vpa_receiver_hash,
    )
    try:
        async with asyncio.timeout(0.050):
            await _store_audit_and_shap(**audit_kwargs)
    except asyncio.TimeoutError:
        background_tasks.add_task(_store_audit_and_shap, **audit_kwargs)

    return TransactionScoreResponse(**result)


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
    pg_pool: Any | None = None,
    *,
    rail: str = "unknown",
    amount_inr: float = 0.0,
    channel: str = "unknown",
    data_source: str = "synthetic",
    timestamp_utc: str | None = None,
    client_id: str | None = None,
    trace_id: str | None = None,
) -> Any | None:
    model_scores = result.get("model_scores") or {}
    record_hash = hashlib.sha256(
        json.dumps({
            "txn_id": txn_id,
            "customer_id_hash": customer_id_hash,
            "client_id": client_id,
            "rail": rail,
            "amount_inr": amount_inr,
            "decision": result.get("decision"),
            "risk_score": result.get("risk_score"),
            "risk_score_int": result.get("risk_score_int", 0),
            "lgbm_score": model_scores.get("lightgbm"),
            "lstm_score": model_scores.get("lstm"),
            "ae_score": model_scores.get("autoencoder"),
            "xgb_score": model_scores.get("xgboost"),
            "catboost_score": model_scores.get("catboost"),
            "model_version": model_version,
            "rules_triggered": result.get("rules_triggered", []),
        }, sort_keys=True).encode()
    ).hexdigest()

    if pg_pool is None:
        # No pool: log only (test env or Postgres unavailable at startup)
        log.info(
            "audit_stored",
            txn_id=txn_id,
            decision=result.get("decision"),
            risk_score=result.get("risk_score"),
            model_version=model_version,
            customer_id_hash=customer_id_hash,
            record_hash=record_hash,
            trace_id=trace_id,
        )
        return None

    async with pg_pool.acquire() as conn:
        async with conn.transaction():
            # Upsert parent transaction row (FK target)
            await conn.execute(
                """
                INSERT INTO transactions
                    (transaction_id, timestamp_utc, rail, channel,
                     amount_inr, customer_id_hash, data_source, client_id)
                VALUES ($1, COALESCE($2::timestamptz, NOW()), $3, $4, $5, $6, $7, $8)
                ON CONFLICT (transaction_id) DO NOTHING
                """,
                txn_id, timestamp_utc, rail, channel,
                amount_inr, customer_id_hash, data_source, client_id,
            )
            # Insert model decision; RETURNING audit_id links to shap_explanations
            row = await conn.fetchrow(
                """
                INSERT INTO model_decisions
                    (transaction_id, decision, risk_score, risk_score_int,
                     lgbm_score, lstm_score, ae_score, xgb_score, catboost_score,
                     rules_triggered, top_reasons,
                     model_version, latency_ms, confidence,
                     customer_id_hash, rail, client_id, record_hash, trace_id)
                VALUES
                    ($1, $2, $3, $4, $5, $6, $7, $8, $9,
                     $10::jsonb, $11::jsonb,
                     $12, $13, $14, $15, $16, $17, $18, $19)
                RETURNING audit_id
                """,
                txn_id,
                result.get("decision"),
                result.get("risk_score"),
                result.get("risk_score_int", 0),
                model_scores.get("lightgbm"),
                model_scores.get("lstm"),
                model_scores.get("autoencoder"),
                model_scores.get("xgboost"),
                model_scores.get("catboost"),
                json.dumps(result.get("rules_triggered", [])),
                json.dumps(result.get("top_reasons", [])),
                model_version,
                result.get("latency_ms"),
                result.get("confidence"),
                customer_id_hash,
                rail,
                client_id,
                record_hash,
                trace_id,
            )

    audit_id = row["audit_id"] if row else None
    log.info(
        "audit_stored",
        txn_id=txn_id,
        audit_id=str(audit_id) if audit_id else None,
        decision=result.get("decision"),
        model_version=model_version,
        record_hash=record_hash,
        trace_id=trace_id,
    )
    return audit_id


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
async def _write_shap_record(
    pg_pool: Any,
    txn_id: str,
    audit_id: Any,
    result: dict[str, Any],
    model_version: str,
) -> None:
    """Write SHAP explanations + flip shap_stored flag. Retried 3x; caller swallows final failure."""
    if pg_pool is None or audit_id is None:
        return
    async with pg_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO shap_explanations
                (transaction_id, audit_id, top_reasons, base_fraud_prob, model_version)
            VALUES ($1, $2, $3::jsonb, $4, $5)
            """,
            txn_id,
            audit_id,
            json.dumps(result.get("top_reasons", [])),
            result.get("risk_score"),
            model_version,
        )
        await conn.execute(
            "UPDATE model_decisions SET shap_stored = TRUE WHERE audit_id = $1",
            audit_id,
        )


async def _store_audit_and_shap(
    txn_id: str,
    result: dict[str, Any],
    customer_id_hash: str,
    model_version: str,
    req_data: dict[str, Any] | None = None,
    pg_pool: Any | None = None,
    redis: Any | None = None,
    card_id: str | None = None,
    agent_id: str | None = None,
    client_id: str | None = None,
    trace_id: str | None = None,
    vpa_receiver_hash: str | None = None,
) -> None:
    """
    Store audit record + SHAP explanations + wire velocity counters.
    Bounded-await (50ms) in caller; falls back to BackgroundTask on timeout.
    Retries 3x with exponential backoff; dead-letter log on final failure.
    """
    rd = req_data or {}
    audit_id = None
    try:
        audit_id = await _write_audit_record(
            txn_id, result, model_version, customer_id_hash, pg_pool,
            rail=rd.get("rail", "unknown"),
            amount_inr=float(rd.get("amount_inr", 0.0)),
            channel=rd.get("channel", "unknown"),
            data_source=rd.get("data_source", "synthetic"),
            timestamp_utc=rd.get("timestamp_utc"),
            client_id=client_id,
            trace_id=trace_id,
        )
    except Exception as e:
        log.error(
            "audit_dead_letter",
            txn_id=txn_id,
            decision=result.get("decision"),
            risk_score=result.get("risk_score"),
            model_version=model_version,
            error=str(e),
            payload_keys=list(result.keys()),
        )

    # SHAP write — 3x retry; final failure is logged and swallowed (non-critical path)
    try:
        await _write_shap_record(pg_pool, txn_id, audit_id, result, model_version)
    except Exception as exc:
        log.warning("shap_dead_letter", txn_id=txn_id, error=str(exc))

    # Velocity counters — fire-and-forget; dropped on Redis failure (acceptable)
    if redis is not None:
        amount_inr = float(rd.get("amount_inr", 0.0))
        merchant_id = rd.get("merchant_id")
        try:
            if card_id:
                await increment_card(redis, card_id, amount_inr, merchant_id)
            if agent_id:
                await increment_agent(redis, agent_id, customer_id_hash)
            await increment_user(redis, customer_id_hash, amount_inr)
        except Exception:
            pass  # velocity loss is non-critical; audit record already written above

        # Direction 2 (prod): write merchant fraud score to Redis for TAPS
        if vpa_receiver_hash:
            try:
                await redis.set(
                    f"fraud:merchant:{vpa_receiver_hash}:latest_score",
                    str(result.get("risk_score", 0.0)),
                    ex=86400,  # 24h TTL
                )
            except Exception:
                pass

    # Direction 2 (staging): write score to file when TAPS_SOURCE=file and Redis absent
    elif vpa_receiver_hash and os.getenv("TAPS_SOURCE") == "file":
        try:
            await asyncio.to_thread(
                _write_merchant_score_to_file,
                vpa_receiver_hash,
                float(result.get("risk_score", 0.0)),
            )
        except Exception:
            pass


async def _run_gnn_post_decision(
    gnn: FraudRingDetector,
    customer_id_hash: str,
    agent_id: str | None,
    device_id_hash: str | None,
    card_token: str | None,
    txn_id: str,
) -> None:
    """Fire-and-forget GNN fraud-ring check. BLOCK decisions only. Never blocks response."""
    try:
        result = await gnn.detect_ring(
            customer_id_hash=customer_id_hash,
            agent_id=agent_id,
            device_id_hash=device_id_hash,
            card_token=card_token,
            txn_id=txn_id,
        )
        if result.is_fraud_ring:
            log.warning(
                "fraud_ring_confirmed",
                txn_id=txn_id,
                ring_score=round(result.ring_score, 3),
                ring_size=result.ring_size,
                linked_count=len(result.linked_entity_ids),
            )
    except Exception as exc:
        log.warning("gnn_post_decision_failed", txn_id=txn_id, error=str(exc))
