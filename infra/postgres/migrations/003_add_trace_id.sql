-- Migration 003: Add trace_id column for TPS correlation ID passthrough
-- Safe to re-run (IF NOT EXISTS guard).
-- trace_id stores the X-Trace-ID header sent by the Transaction Processing System
-- so fraud decisions can be correlated with TPS logs for dispute resolution.

ALTER TABLE model_decisions
    ADD COLUMN IF NOT EXISTS trace_id VARCHAR(128);

CREATE INDEX IF NOT EXISTS idx_md_trace_id
    ON model_decisions (trace_id)
    WHERE trace_id IS NOT NULL;
