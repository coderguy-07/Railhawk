"""
Agent monitor runner — one-shot cycle for cron / systemd-timer use.

Reads active BC agent IDs from Postgres (distinct agent_ids from recent transactions),
evaluates Tier-2 risk profiles in Redis, publishes Prometheus metrics, and logs
high-risk agents.

Usage:
    python fraud_detection/scripts/agent_monitor_runner.py

Environment variables:
    DATABASE_URL                asyncpg-compatible Postgres URL
    REDIS_URL                   Redis URL (default: redis://localhost:6379/0)
    AGENT_MONITOR_LOOKBACK_HOURS  Hours of history to scan for active agents (default: 24)
    AGENT_MONITOR_MAX_AGENTS    Max agents to check per cycle (default: 500)
    AGENT_MONITOR_IDS           Optional comma-separated static list of agent IDs
                                (bypasses Postgres query when set)
"""
from __future__ import annotations

import asyncio
import os

import asyncpg
import structlog
from redis.asyncio import ConnectionPool, Redis

from fraud_detection.src.monitoring.agent_monitor import run_agent_monitor_cycle

log = structlog.get_logger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://fraud:local_dev_only@localhost/fraud_detection"
)
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
LOOKBACK_HOURS = int(os.getenv("AGENT_MONITOR_LOOKBACK_HOURS", "24"))
MAX_AGENTS = int(os.getenv("AGENT_MONITOR_MAX_AGENTS", "500"))
STATIC_IDS = os.getenv("AGENT_MONITOR_IDS", "")


async def _get_agent_ids(pg_pool: asyncpg.Pool | None) -> list[str]:
    if STATIC_IDS:
        return [a.strip() for a in STATIC_IDS.split(",") if a.strip()]

    if pg_pool is None:
        log.warning("agent_monitor_no_postgres_no_static_ids")
        return []

    rows = await pg_pool.fetch(
        """
        SELECT DISTINCT agent_id
        FROM transactions
        WHERE timestamp_utc >= NOW() - ($1 || ' hours')::interval
          AND agent_id IS NOT NULL
        LIMIT $2
        """,
        str(LOOKBACK_HOURS),
        MAX_AGENTS,
    )
    return [r["agent_id"] for r in rows]


async def run() -> None:
    log.info("agent_monitor_runner_start", lookback_hours=LOOKBACK_HOURS)

    pool = ConnectionPool.from_url(REDIS_URL, max_connections=5, decode_responses=False)
    redis = Redis(connection_pool=pool)

    pg_pool = None
    try:
        pg_pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=3, command_timeout=15.0)
    except Exception as exc:
        log.warning("agent_monitor_postgres_unavailable", error=str(exc))

    try:
        agent_ids = await _get_agent_ids(pg_pool)

        if not agent_ids:
            log.warning("agent_monitor_no_agents_found")
            return

        log.info("agent_monitor_checking", n_agents=len(agent_ids))
        high_risk = await run_agent_monitor_cycle(redis, agent_ids)
        log.info(
            "agent_monitor_complete",
            checked=len(agent_ids),
            high_risk=len(high_risk),
            high_risk_ids=[s.agent_id for s in high_risk],
        )
    finally:
        await redis.aclose()
        if pg_pool:
            await pg_pool.close()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
