"""
Kafka consumer for chargeback and dispute label feedback.

Subscribes to the `fraud.chargebacks` topic and writes confirmed fraud labels
back into the audit trail, enabling the trainer to learn from real outcomes.

Message format (JSON):
    {
        "transaction_id": "txn_...",
        "label_source": "confirmed_chargeback" | "uidai_dispute" | "bank_dispute" | "manual_review",
        "label_confirmed_at_utc": "2026-08-04T10:00:00Z",
        "is_fraud": 1
    }

DB writes:
    - transactions.is_fraud, label_source, label_confirmed_at_utc
    - model_decisions.confirmed_fraud
    Both use the fraud_labeler role (UPDATE privilege on mutable columns only).

Usage:
    fraud_labeler_dsn = "postgresql://fraud_labeler:secret@localhost/frauddb"
    asyncio.run(run(kafka_brokers="localhost:9092", pg_dsn=fraud_labeler_dsn))
"""
from __future__ import annotations

import asyncio
import json
import signal
from datetime import datetime, timezone
from typing import Any

import asyncpg
import structlog
from aiokafka import AIOKafkaConsumer

log = structlog.get_logger(__name__)

TOPIC = "fraud.chargebacks"
GROUP_ID = "fraud-labeler"
_VALID_LABEL_SOURCES = frozenset({
    "confirmed_chargeback",
    "uidai_dispute",
    "bank_dispute",
    "manual_review",
})


async def _apply_label(conn: asyncpg.Connection, msg: dict[str, Any]) -> None:
    txn_id = msg.get("transaction_id")
    label_source = msg.get("label_source")
    is_fraud = msg.get("is_fraud", 1)
    raw_ts = msg.get("label_confirmed_at_utc")

    if not txn_id:
        log.warning("chargeback_missing_txn_id", msg=msg)
        return
    if label_source not in _VALID_LABEL_SOURCES:
        log.warning("chargeback_invalid_label_source", txn_id=txn_id, label_source=label_source)
        return

    label_ts = datetime.fromisoformat(raw_ts) if raw_ts else datetime.now(timezone.utc)

    async with conn.transaction():
        updated_txn = await conn.execute(
            """
            UPDATE transactions
               SET is_fraud               = $1,
                   label_source           = $2,
                   label_confirmed_at_utc = $3
             WHERE transaction_id = $4
            """,
            is_fraud, label_source, label_ts, txn_id,
        )
        updated_md = await conn.execute(
            """
            UPDATE model_decisions
               SET confirmed_fraud = $1
             WHERE transaction_id  = $2
            """,
            bool(is_fraud), txn_id,
        )

    log.info(
        "chargeback_label_applied",
        txn_id=txn_id,
        label_source=label_source,
        is_fraud=is_fraud,
        txn_rows=updated_txn,
        md_rows=updated_md,
    )


async def run(
    kafka_brokers: str,
    pg_dsn: str,
    *,
    auto_offset_reset: str = "earliest",
) -> None:
    pool = await asyncpg.create_pool(pg_dsn, min_size=2, max_size=5)
    consumer = AIOKafkaConsumer(
        TOPIC,
        bootstrap_servers=kafka_brokers,
        group_id=GROUP_ID,
        auto_offset_reset=auto_offset_reset,
        value_deserializer=lambda b: json.loads(b.decode()),
        enable_auto_commit=False,
    )

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    loop.add_signal_handler(signal.SIGINT, stop.set)

    await consumer.start()
    log.info("chargeback_consumer_started", topic=TOPIC, brokers=kafka_brokers)
    try:
        async for msg in consumer:
            if stop.is_set():
                break
            try:
                async with pool.acquire() as conn:
                    await _apply_label(conn, msg.value)
                await consumer.commit()
            except Exception as exc:
                log.error(
                    "chargeback_label_failed",
                    topic=msg.topic,
                    partition=msg.partition,
                    offset=msg.offset,
                    error=str(exc),
                )
    finally:
        await consumer.stop()
        await pool.close()
        log.info("chargeback_consumer_stopped")


if __name__ == "__main__":
    import os
    asyncio.run(run(
        kafka_brokers=os.environ["KAFKA_BROKERS"],
        pg_dsn=os.environ["FRAUD_LABELER_PG_DSN"],
    ))
