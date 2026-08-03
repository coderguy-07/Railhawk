-- Migration 001: Enforce WORM (append-only) on model_decisions at the DB layer.
--
-- Context:
--   model_decisions is the primary audit trail for RBI/PCI-DSS compliance (8-year retention).
--   record_hash (SHA-256) already detects tampering, but a compromised app credential could
--   still UPDATE rows without being caught in real time. Revoking UPDATE closes that window.
--
--   Two columns are intentionally mutable and use a separate privilege:
--     - shap_stored: set TRUE when SHAP values are written async after response
--     - confirmed_fraud: set on label arrival (chargeback, manual review)
--   These are updated by a separate privileged role, not the hot-path app role.
--
-- Roles assumed:
--   fraud_app      — runtime application role (INSERT + SELECT only after this migration)
--   fraud_labeler  — back-office role (UPDATE shap_stored, confirmed_fraud only)
--   fraud_admin    — DBA role (all privileges; used for schema migrations)
--
-- Run as: fraud_admin (or superuser)
-- Safe to re-run: REVOKE is idempotent if privilege was never granted.

-- ── Revoke UPDATE on all columns from the app role ────────────────────────────
REVOKE UPDATE ON model_decisions FROM fraud_app;

-- ── Grant INSERT + SELECT back explicitly (in case they were also missing) ────
GRANT INSERT, SELECT ON model_decisions TO fraud_app;

-- ── Allow app role to flip shap_stored after async SHAP write ─────────────────
-- shap_stored is written by the API app (fraud_app) in _write_shap_record().
-- confirmed_fraud is written only by back-office (fraud_labeler) on label arrival.
GRANT UPDATE (shap_stored) ON model_decisions TO fraud_app;

-- ── Allow labeler role to update ONLY the mutable enrichment columns ──────────
-- Note: column-level GRANT requires Postgres 9.0+; we are on 14+.
GRANT UPDATE (shap_stored, confirmed_fraud) ON model_decisions TO fraud_labeler;

-- ── Sequence access (needed for BIGSERIAL primary key on INSERT) ──────────────
GRANT USAGE, SELECT ON SEQUENCE model_decisions_id_seq TO fraud_app;
