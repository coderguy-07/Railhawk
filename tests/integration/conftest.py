"""
Integration test fixtures.

Infrastructure strategy:
- Redis:    fakeredis[aioredis] in-process — correct ZSET/HLL/SISMEMBER, no Docker needed.
- Postgres: testcontainers[postgresql] — real FK constraints, DDL, asyncpg.
- Models:   mocked (same pattern as unit tests — not trained yet).
- Rules:    mock with smart blocklist handling (cross-platform, no SIGHUP dependency).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from fraud_detection.api.main import app
from fraud_detection.src.features.store import FeatureStore
from fraud_detection.src.inference.predictor import ModelRegistry
from fraud_detection.src.models.rules_engine import HARD_BLOCK, PASS

RULES_YAML = Path(__file__).parents[2] / "configs" / "fraud_rules.yaml"
SCHEMA_PATH = Path(__file__).parents[2] / "infra" / "postgres" / "schema.sql"

AUTH_HEADER = {"Authorization": "Bearer dev_key_1"}
CUSTOMER_HASH = hashlib.sha256(b"customer_001").hexdigest()


# ── Shared helpers ────────────────────────────────────────────────────────────

def _make_registry() -> ModelRegistry:
    """
    Mocked ModelRegistry with all 5 models non-None.
    Rules mock handles blocklist_hits correctly (no SIGHUP signal dependency).
    """
    r = ModelRegistry()

    r.lgbm = MagicMock()
    r.lgbm.feature_names = ["amount_inr", "hour_of_day"]
    r.lgbm.predict = MagicMock(return_value=np.array([0.15]))
    r.lgbm.explain = MagicMock(return_value=[
        {"feature": "amount_inr", "shap_value": 0.1, "direction": "increases_risk"}
    ])

    r.lstm = MagicMock()
    r.lstm.predict = MagicMock(return_value=0.10)

    r.autoencoder = MagicMock()
    r.autoencoder.score_single = MagicMock(return_value=0.05)

    r.meta = MagicMock()
    r.meta.predict_single = MagicMock(return_value=(0.08, 80, "ALLOW"))

    def _smart_evaluate(features: dict, rail: str, blocklist_hits: dict) -> tuple:
        for entity, blocked in blocklist_hits.items():
            if blocked:
                return HARD_BLOCK, [{
                    "rule_id": f"BL_{entity.upper()}",
                    "reason_code": f"BL_{entity.upper()}_001",
                    "action": HARD_BLOCK,
                    "description": f"{entity} is on blocklist",
                }]
        return PASS, []

    r.rules = MagicMock()
    r.rules.evaluate = MagicMock(side_effect=_smart_evaluate)
    r.rules.rule_count = 5
    r.model_version = "test-integration-0.1"
    return r


async def _fake_build_features(**kwargs: Any) -> dict[str, float]:
    return {
        "amount_inr": 5000.0,
        "hour_of_day": 10.0,
        "is_odd_hours": 0.0,
        "card_txn_count_1m": 0.0,
        "card_txn_count_1h": 1.0,
        "cross_rail_risk_level": 0.0,
    }


def _valid_upi_payload() -> dict:
    return {
        "transaction_id": "txn_integ_001",
        "timestamp_utc": "2026-08-01T10:00:00Z",
        "rail": "upi",
        "channel": "upi_push",
        "amount_inr": "5000.00",
        "currency_code": "INR",
        "customer_id_hash": CUSTOMER_HASH,
        "merchant_country": "IN",
        "vpa_sender_hash": hashlib.sha256(b"sender@upi").hexdigest(),
        "data_source": "synthetic",
    }


# ── Redis fixtures ────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def fake_redis():
    """
    Isolated in-process FakeRedis per test.
    Correct ZSET/ZADD/ZRANGEBYSCORE/PFADD/PFCOUNT/SISMEMBER/SADD semantics.
    No network, no Docker required.
    """
    try:
        import fakeredis.aioredis
    except ImportError:
        pytest.skip("fakeredis[aioredis] not installed — skip Redis integration tests")

    redis = fakeredis.aioredis.FakeRedis(decode_responses=False)
    yield redis
    await redis.aclose()


# ── Postgres fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def postgres_dsn():
    """
    Session-scoped Postgres container.
    Container starts once per test session; all postgres tests share it.
    """
    try:
        from testcontainers.postgres import PostgresContainer
    except ImportError:
        pytest.skip("testcontainers not installed — skip Postgres integration tests")

    with PostgresContainer("postgres:16-alpine") as pg:
        raw_url = pg.get_connection_url()
        asyncpg_dsn = raw_url.replace("postgresql+psycopg2://", "postgresql://")
        yield asyncpg_dsn


@pytest_asyncio.fixture
async def pg_pool(postgres_dsn: str):
    """
    Function-scoped asyncpg pool with schema applied.
    Uses CREATE TABLE IF NOT EXISTS via string replacement to be idempotent.
    """
    import asyncpg

    pool = await asyncpg.create_pool(postgres_dsn, min_size=1, max_size=2)

    schema_sql = SCHEMA_PATH.read_text()
    idempotent_sql = schema_sql.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS")
    idempotent_sql = idempotent_sql.replace("CREATE INDEX", "CREATE INDEX IF NOT EXISTS")
    async with pool.acquire() as conn:
        await conn.execute(idempotent_sql)

    yield pool
    await pool.close()


# ── API client fixture ────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def app_client(fake_redis):
    """
    Function-scoped HTTPX async client wired to FastAPI app with:
    - Real FeatureStore backed by fakeredis (exercises real ZSET/HLL/SISMEMBER logic)
    - Mocked ModelRegistry (all 5 models, smart rules mock)
    - build_features_online patched → minimal feature dict (avoids feature dep complexity)
    """
    registry = _make_registry()
    feature_store = FeatureStore(redis=fake_redis)

    class FakeMaxMind:
        async def get_ip_risk(self, ip_hash: str) -> dict:
            return {}

    class AppState:
        pass

    state = AppState()
    state.registry = registry
    state.redis = fake_redis
    state.feature_store = feature_store
    state.maxmind = FakeMaxMind()

    app.state.app_state = state

    build_mock = AsyncMock(side_effect=_fake_build_features)
    with patch("fraud_detection.api.routes.transaction.build_features_online", build_mock):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client
