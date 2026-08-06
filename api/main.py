"""
FastAPI inference server — iServeU Fraud Detection.

Middleware stack (order matters):
  TrustedHost → RequestID → LatencyLog → Auth → RateLimit → Timeout

Model loading: ThreadPoolExecutor at lifespan startup (non-blocking).
Redis: ConnectionPool with 10ms socket timeout + fail-open pattern.
Postgres: asyncpg pool for audit trail writes (passed via app.state.app_state.pg_pool).
"""
from __future__ import annotations

import asyncio
import os
import signal
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app
from redis.asyncio import ConnectionPool, Redis

import yaml

from fraud_detection.api.routes import admin, health, transaction
from fraud_detection.src.features.enrichment import MaxMindClient
from fraud_detection.src.models.agent_risk_model import AgentRiskModel
from fraud_detection.src.models.dmt_mule_detector import MuleDetector
from fraud_detection.src.monitoring.agent_monitor import run_agent_monitor_cycle
from fraud_detection.src.inference.decision_engine import reload_thresholds
from fraud_detection.src.features.store import FeatureStore
from fraud_detection.src.inference.predictor import ModelRegistry
from fraud_detection.src.models.autoencoder import AutoencoderScorer
from fraud_detection.src.models.catboost_model import CatBoostFraudModel
from fraud_detection.src.models.ensemble import MetaLearner
from fraud_detection.src.models.fraud_ring_gnn import FraudRingDetector
from fraud_detection.src.models.isolation_forest import IsolationForestScorer
from fraud_detection.src.models.lightgbm_model import LightGBMFraudModel
from fraud_detection.src.models.lstm_model import LSTMONNXPredictor
from fraud_detection.src.models.rules_engine import RulesEngine
from fraud_detection.src.models.xgboost_model import XGBoostFraudModel

log = structlog.get_logger(__name__)

ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "fraud_detection/mlruns/artifacts"))
CHALLENGER_ARTIFACT_DIR: Path | None = (
    Path(os.getenv("CHALLENGER_ARTIFACT_DIR")) if os.getenv("CHALLENGER_ARTIFACT_DIR") else None
)
RULES_PATH = Path(os.getenv("RULES_PATH", "fraud_detection/configs/fraud_rules.yaml"))
MONITORING_CONFIG_PATH = Path(os.getenv(
    "MONITORING_CONFIG_PATH", "fraud_detection/configs/monitoring_config.yaml"
))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://fraud:local_dev_only@localhost/fraud_detection")
API_KEYS = set(os.getenv("API_KEYS", "dev_key_1").split(","))
MODEL_VERSION = os.getenv("MODEL_VERSION", "0.0.0-dev")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "1000"))

# Lua script: fixed-window counter rate limiter (atomic INCR + EXPIRE)
_RATE_LIMIT_LUA = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local current = redis.call('INCR', key)
if current == 1 then
    redis.call('EXPIRE', key, window)
end
if current > limit then
    return 0
end
return 1
"""


# ── Application state ─────────────────────────────────────────────────────────

class AppState:
    registry: ModelRegistry
    feature_store: FeatureStore
    maxmind: MaxMindClient
    redis: Redis
    pg_pool: asyncpg.Pool


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("API_KEYS") is None and os.getenv("ENVIRONMENT", "dev") == "prod":
        raise RuntimeError("API_KEYS env var must be set in production")

    state = AppState()
    registry = ModelRegistry()
    registry.model_version = MODEL_VERSION

    # Redis pool
    pool = ConnectionPool.from_url(
        REDIS_URL,
        max_connections=50,
        socket_timeout=0.010,
        socket_connect_timeout=0.500,
        decode_responses=False,
    )
    redis = Redis(connection_pool=pool)
    state.redis = redis

    # Postgres pool for audit trail
    try:
        pg_pool = await asyncpg.create_pool(
            DATABASE_URL,
            min_size=2,
            max_size=10,
            command_timeout=5.0,
        )
        state.pg_pool = pg_pool
        log.info("postgres_pool_created")
    except Exception as exc:
        log.warning("postgres_pool_failed", error=str(exc))
        state.pg_pool = None

    # Feature store + MaxMind
    state.feature_store = FeatureStore(redis, timeout_seconds=0.018)
    state.maxmind = MaxMindClient(
        redis=redis,
        account_id=os.getenv("MAXMIND_ACCOUNT_ID"),
        license_key=os.getenv("MAXMIND_LICENSE_KEY"),
    )

    # Rules engine
    registry.rules = RulesEngine(RULES_PATH)

    # Load ML models in thread pool (non-blocking event loop)
    loop = asyncio.get_running_loop()

    def _populate_registry(reg: ModelRegistry, artifact_dir: Path) -> None:
        import numpy as np

        lgbm_path = artifact_dir / "lightgbm_unified.txt"
        xgb_path = artifact_dir / "xgboost_unified.json"
        cb_path = artifact_dir / "catboost_unified.cbm"
        lstm_path = artifact_dir / "lstm.onnx"
        ae_path = artifact_dir / "autoencoder.pt"
        iso_path = artifact_dir / "isolation_forest.onnx"
        meta_path = artifact_dir / "meta_learner.json"

        if lgbm_path.exists():
            reg.lgbm = LightGBMFraudModel.load(lgbm_path)
            try:
                reg.lgbm.predict_single({f: 0.0 for f in reg.lgbm.feature_names})
            except Exception:
                pass
            log.info("lgbm_loaded", artifact_dir=str(artifact_dir))
        if xgb_path.exists():
            reg.xgb = XGBoostFraudModel.load(xgb_path)
            try:
                reg.xgb.predict_single({f: 0.0 for f in reg.xgb.feature_names})
            except Exception:
                pass
            log.info("xgb_loaded", artifact_dir=str(artifact_dir))
        if cb_path.exists():
            reg.catboost = CatBoostFraudModel.load(cb_path)
            try:
                reg.catboost.predict_single({f: 0.0 for f in reg.catboost.feature_names})
            except Exception:
                pass
            log.info("catboost_loaded", artifact_dir=str(artifact_dir))
        if lstm_path.exists():
            reg.lstm = LSTMONNXPredictor.load(lstm_path)
            try:
                from fraud_detection.src.models.lstm_model import SEQ_LEN, N_FEATURES
                reg.lstm.predict(np.zeros((SEQ_LEN, N_FEATURES), dtype=np.float32))
            except Exception:
                pass
            log.info("lstm_loaded", artifact_dir=str(artifact_dir))
        if ae_path.exists():
            reg.autoencoder = AutoencoderScorer.load(ae_path)
            try:
                reg.autoencoder.predict({f: 0.0 for f in reg.autoencoder.feature_names})
            except Exception:
                pass
            log.info("autoencoder_loaded", artifact_dir=str(artifact_dir))
        if iso_path.exists():
            reg.isoforest = IsolationForestScorer.load(iso_path)
            try:
                reg.isoforest.predict({f: 0.0 for f in reg.isoforest.feature_names})
            except Exception:
                pass
            log.info("isoforest_loaded", artifact_dir=str(artifact_dir))
        if meta_path.exists():
            reg.meta = MetaLearner.load(meta_path)
            log.info("meta_learner_loaded", artifact_dir=str(artifact_dir))

        gnn_path = artifact_dir / "fraud_ring_gnn.pt"
        gnn = FraudRingDetector(model_path=str(gnn_path) if gnn_path.exists() else None)
        gnn.load()
        reg.gnn = gnn
        log.info("gnn_wired", model_path=str(gnn_path), loaded=gnn._loaded)

        agent_risk_path = artifact_dir / "agent_risk_model.txt"
        if agent_risk_path.exists():
            try:
                reg.agent_risk = AgentRiskModel.load(agent_risk_path)
                log.info("agent_risk_model_loaded", path=str(agent_risk_path))
            except Exception as exc:
                log.warning("agent_risk_model_load_failed", path=str(agent_risk_path), error=str(exc))

        mule_path = artifact_dir / "dmt_mule_detector.txt"
        if mule_path.exists():
            try:
                reg.mule_detector = MuleDetector.load(mule_path)
                log.info("mule_detector_loaded", path=str(mule_path))
            except Exception as exc:
                log.warning("mule_detector_load_failed", path=str(mule_path), error=str(exc))

    def _load_models() -> None:
        _populate_registry(registry, ARTIFACT_DIR)
        if CHALLENGER_ARTIFACT_DIR is not None:
            challenger = ModelRegistry()
            challenger.model_version = os.getenv("CHALLENGER_MODEL_VERSION", "challenger")
            challenger.rules = registry.rules  # share same rules engine
            _populate_registry(challenger, CHALLENGER_ARTIFACT_DIR)
            if challenger.is_ready():
                registry.challenger = challenger
                log.info("challenger_registry_loaded", artifact_dir=str(CHALLENGER_ARTIFACT_DIR))
            else:
                log.warning("challenger_registry_not_ready", artifact_dir=str(CHALLENGER_ARTIFACT_DIR))

    await loop.run_in_executor(None, _load_models)
    state.registry = registry

    app.state.app_state = state

    # SIGHUP hotpatch: reload rules + decision thresholds without restart
    def _on_sighup() -> None:
        try:
            registry.rules.reload()
            if MONITORING_CONFIG_PATH.exists():
                with MONITORING_CONFIG_PATH.open() as f:
                    cfg = yaml.safe_load(f)
                reload_thresholds(cfg)
            log.info("sighup_reloaded")
        except Exception as exc:
            log.error("sighup_reload_failed", error=str(exc))

    try:
        loop.add_signal_handler(signal.SIGHUP, _on_sighup)
    except (NotImplementedError, AttributeError):
        pass  # Windows — SIGHUP not supported

    log.info("startup_complete", models_ready=registry.is_ready())

    # Agent monitor background loop — every 15 min, non-blocking, fail-open
    _AGENT_MONITOR_INTERVAL = int(os.getenv("AGENT_MONITOR_INTERVAL_SECS", "900"))
    _AGENT_MONITOR_LOOKBACK = int(os.getenv("AGENT_MONITOR_LOOKBACK_HOURS", "24"))
    _AGENT_MONITOR_LIMIT = int(os.getenv("AGENT_MONITOR_MAX_AGENTS", "500"))

    async def _agent_monitor_loop() -> None:
        await asyncio.sleep(30)  # brief startup delay
        while True:
            try:
                agent_ids: list[str] = []
                if state.pg_pool:
                    async with state.pg_pool.acquire() as conn:
                        rows = await conn.fetch(
                            """
                            SELECT DISTINCT agent_id
                            FROM transactions
                            WHERE timestamp_utc >= NOW() - ($1 || ' hours')::interval
                              AND agent_id IS NOT NULL
                            LIMIT $2
                            """,
                            str(_AGENT_MONITOR_LOOKBACK),
                            _AGENT_MONITOR_LIMIT,
                        )
                        agent_ids = [r["agent_id"] for r in rows]

                if agent_ids:
                    high_risk = await run_agent_monitor_cycle(redis, agent_ids)
                    log.info(
                        "agent_monitor_cycle_done",
                        checked=len(agent_ids),
                        high_risk=len(high_risk),
                    )
                else:
                    log.debug("agent_monitor_no_agents_found")
            except Exception as exc:
                log.warning("agent_monitor_loop_error", error=str(exc))

            await asyncio.sleep(_AGENT_MONITOR_INTERVAL)

    monitor_task = asyncio.create_task(_agent_monitor_loop())

    yield

    monitor_task.cancel()
    try:
        await monitor_task
    except asyncio.CancelledError:
        pass
    await redis.aclose()
    if state.pg_pool:
        await state.pg_pool.close()
    log.info("shutdown_complete")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="iServeU Fraud Detection API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan,
)

_ALLOWED_HOSTS = [h.strip() for h in os.getenv("ALLOWED_HOSTS", "*").split(",")]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=_ALLOWED_HOSTS)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next) -> Response:
    # Accept TPS correlation ID (X-Trace-ID preferred; X-Request-ID fallback; generate if absent)
    trace_id = (
        request.headers.get("X-Trace-ID")
        or request.headers.get("X-Request-ID")
        or str(uuid.uuid4())
    )
    request.state.trace_id = trace_id
    structlog.contextvars.bind_contextvars(trace_id=trace_id)
    response = await call_next(request)
    structlog.contextvars.unbind_contextvars("trace_id")
    response.headers["X-Trace-ID"] = trace_id
    response.headers["X-Request-ID"] = trace_id  # backwards compat
    return response


@app.middleware("http")
async def latency_logging_middleware(request: Request, call_next) -> Response:
    import time
    t0 = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - t0) * 1000
    log.info("http_request", path=request.url.path, latency_ms=round(latency_ms, 2),
             status=response.status_code)
    return response


@app.middleware("http")
async def auth_middleware(request: Request, call_next) -> Response:
    if request.url.path in ("/health/live", "/health/ready", "/metrics"):
        return await call_next(request)

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return JSONResponse(status_code=401, content={"detail": "Missing Bearer token"})

    token = auth[7:]
    if token not in API_KEYS:
        return JSONResponse(status_code=401, content={"detail": "Invalid API key"})

    return await call_next(request)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next) -> Response:
    if request.url.path in ("/health/live", "/health/ready", "/metrics"):
        return await call_next(request)

    try:
        state = request.app.state.app_state
        auth = request.headers.get("Authorization", "")
        key_suffix = auth[7:] if auth.startswith("Bearer ") else request.client.host
        redis_key = f"rate_limit:{key_suffix}"

        allowed = await state.redis.eval(
            _RATE_LIMIT_LUA, 1, redis_key,
            str(RATE_LIMIT_PER_MINUTE), "60",
        )
        if allowed == 0:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": "60"},
            )
    except Exception:
        # Fail-open: Redis unavailable → allow request
        pass

    return await call_next(request)


@app.middleware("http")
async def timeout_middleware(request: Request, call_next) -> Response:
    try:
        async with asyncio.timeout(0.200):
            return await call_next(request)
    except asyncio.TimeoutError:
        return JSONResponse(status_code=504, content={"detail": "Scoring timeout"})


# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(transaction.router, prefix="/v1")
app.include_router(health.router)
app.include_router(admin.router)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)
