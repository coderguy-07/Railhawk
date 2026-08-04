-- Migration 002: Add xgb_score, catboost_score, client_id to audit tables.
--
-- Context:
--   v0.3.0 added XGBoost and CatBoost optional models. Their scores were
--   returned in the API response but not persisted to model_decisions — audit
--   trail was incomplete. BLOCK decisions driven by XGB/CB disagreement could
--   not be reconstructed from the DB.
--
--   client_id enables BaaS tenant isolation: iServeU's downstream fintech
--   clients are identified per transaction in the audit trail. Required for
--   per-client SLA reporting and RBI liability attribution.
--
-- Run as: fraud_admin (or superuser)
-- Safe to re-run: IF NOT EXISTS guards prevent duplicate column errors.
-- Backwards compatible: all new columns are nullable with no NOT NULL constraint.

-- ── model_decisions: add optional model scores ────────────────────────────────
ALTER TABLE model_decisions
    ADD COLUMN IF NOT EXISTS xgb_score      REAL,
    ADD COLUMN IF NOT EXISTS catboost_score REAL,
    ADD COLUMN IF NOT EXISTS client_id      VARCHAR(64);

COMMENT ON COLUMN model_decisions.xgb_score      IS 'XGBoost P(fraud); NULL when model not loaded';
COMMENT ON COLUMN model_decisions.catboost_score  IS 'CatBoost P(fraud); NULL when model not loaded';
COMMENT ON COLUMN model_decisions.client_id       IS 'BaaS downstream tenant identifier';

-- ── transactions: add client_id for tenant attribution ────────────────────────
ALTER TABLE transactions
    ADD COLUMN IF NOT EXISTS client_id VARCHAR(64);

COMMENT ON COLUMN transactions.client_id IS 'BaaS downstream tenant identifier';

-- ── Index: per-tenant audit queries ──────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_md_client_id
    ON model_decisions (client_id, scored_at DESC)
    WHERE client_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_txn_client_id
    ON transactions (client_id, timestamp_utc DESC)
    WHERE client_id IS NOT NULL;

-- ── Grant INSERT/SELECT on new columns (fraud_app inherits table-level grant) ─
-- Column-level GRANTs for xgb_score, catboost_score are not needed separately;
-- table-level INSERT granted in migration 001 covers all columns including new ones.
-- No REVOKE needed — app cannot UPDATE model_decisions (enforced by migration 001).
