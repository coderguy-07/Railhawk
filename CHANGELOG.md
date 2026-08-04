# Changelog

All notable changes to fraud-detection follow [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

---

## [0.6.0] - 2026-08-04

### Added
- `client_id` BaaS tenant identifier in `TransactionScoreRequest`, `transactions`, and `model_decisions` tables; enables per-downstream-client audit attribution and SLA reporting
- `kafka/chargeback_consumer.py` — async Kafka consumer on `fraud.chargebacks` topic; writes confirmed fraud labels (`confirmed_fraud`, `is_fraud`, `label_source`, `label_confirmed_at_utc`) back to audit tables using the `fraud_labeler` role; completes the training feedback loop
- `infra/postgres/migrations/002_add_xgb_catboost_client_id.sql` — safe `ALTER TABLE IF NOT EXISTS` migration adding `xgb_score`, `catboost_score`, `client_id` columns + partial indexes; idempotent / safe to re-run

### Fixed
- `xgb_score` and `catboost_score` not persisted to `model_decisions` — audit trail was incomplete; BLOCK decisions driven by XGB/CB disagreement could not be reconstructed from DB
- `record_hash` tamper digest now includes `client_id`, `xgb_score`, `catboost_score`

---

## [0.5.0] - 2026-08-04

### Added
- `IsolationForestScorer` — unsupervised anomaly model (`src/models/isolation_forest.py`); 14 universal features; ONNX export via `skl2onnx` at training time, inference via `onnxruntime`; scores inverted so high = more anomalous
- XGBoost and CatBoost loaded at API startup alongside LightGBM; all three feed meta-learner (`api/main.py`)
- `skl2onnx>=1.16.0` dependency for IsolationForest ONNX export
- SHAP explanations written asynchronously to `shap_explanations` table with `audit_id` FK linkage; `shap_stored` flag flipped on `model_decisions` after write; 3× tenacity retry with dead-letter log on final failure
- User velocity counters (`increment_user`) wired in hot path alongside card and agent counters
- Complete training pipeline (`src/training/trainer.py`): all 7 phases — LGB HPO (Optuna), XGB, CatBoost, LSTM+ONNX export, AE legit-only, IsolationForest, meta-stacking on val-set split with isotonic calibration; CLI `--hpo-trials` flag

### Fixed
- `_opt_idx` off-by-one in `predictor.py` when all three optional models (xgb, catboost, isoforest) loaded simultaneously
- Dead `PASS` import removed from `predictor.py`
- `_write_audit_record` now returns `audit_id` via `RETURNING audit_id` clause, enabling SHAP linkage

### Security
- `fraud_app` DB role granted `UPDATE (shap_stored)` on `model_decisions`; all other decision fields remain WORM; `confirmed_fraud` labeler-only

---

## [0.4.0] - 2026-08-04

### Added
- Cross-rail risk propagation wired end-to-end: BLOCK/REVIEW decision → `unified_risk` Redis key → `cross_rail_risk_level` feature in next request
- `pg_pool` dependency-injected via `app.state.app_state.pg_pool`; no global state

### Fixed
- User velocity write (`increment_user`) was read-only — now written post-decision
- `GRANT UPDATE (shap_stored) ON model_decisions TO fraud_app` added to WORM migration (`infra/postgres/migrations/001_worm_model_decisions.sql`)
- Dead `isoforest` TODO comment replaced with wired `IsolationForestScorer` placeholder

### Security
- WORM enforcement: `model_decisions` update rights scoped per column in migration

---

## [0.3.0] - 2026-08-03

### Added
- `src/inference/calibrator.py` — `IsotonicCalibrator` extracted from `MetaLearner`; enables per-model calibration in future
- `src/inference/decision_engine.py` — `probability_to_decision(prob, rail)` with per-rail thresholds; `reload_thresholds()` hotpatchable via SIGHUP without restart
- `src/models/aeps_biometric_ae.py` — `AepsAutoencoderScorer` with `_assert_aadhaar_compliance()` guard on all entry points (Aadhaar Act §29)

### Changed
- `ensemble.py` — `MetaLearner.predict_single()` returns `(prob, raw_score)` only; decision delegated to caller
- `predictor.py` — calls `decision_engine.probability_to_decision(prob, rail)` after meta-predict
- `autoencoder.py` — `build_aeps_scorer()` moved to `aeps_biometric_ae.py`

### Fixed
- DRY/SOLID/ACID audit findings applied: dedup model scores, fix IST timezone + amount NameError in `engineering.py`, import mule thresholds in `beneficiary.py`

---

## [0.2.0] - 2026-08-03

### Added
- XGBoost fraud model (`src/models/xgboost_model.py`) with JSON serialization
- CatBoost fraud model (`src/models/catboost_model.py`) with `.cbm` native format
- DMT mule account detector (`src/models/dmt_mule_detector.py`)
- BC agent monitor model (`src/models/agent_monitor.py`)
- `_gbm_utils.py` — shared GBM feature-name extraction and predict interface (DRY refactor)
- Full audit trail with asyncpg: `transactions` upsert + `model_decisions` insert with `record_hash` SHA-256 tamper seal
- Per-API-key rate limiting via Redis Lua atomic fixed-window counter
- 200ms hard asyncio timeout middleware with 504 response
- Prometheus metrics endpoint (`/metrics`) with ASGI mount
- Structlog structured logging on all request paths
- 13 unit tests, 5 integration test suites (fakeredis + testcontainers), E2E smoke test, k6 load test
- 5-stage GitLab CI: lint → security (pip-audit + PAN grep) → test → build → Trivy container scan
- `configs/monitoring_config.yaml` with PSI drift thresholds and retraining trigger levels

---

## [0.1.0] - 2026-07-31

### Added
- Initial fraud detection system for iServeU multi-rail platform (UPI / AEPS / DMT / Cards / Loans)
- 3-layer ensemble: Rules Engine (<1ms) → parallel Layer 2 (LightGBM + LSTM + Autoencoder, ~6ms via `asyncio.gather`) → Meta-learner LR + Isotonic calibration (<2ms)
- LightGBM fraud model with Optuna HPO (`src/models/lightgbm_model.py`); per-rail factory functions
- LSTM sequence model, PyTorch → ONNX export, `onnxruntime` serving (`src/models/lstm_model.py`)
- Autoencoder anomaly scorer trained on legit-only data (`src/models/autoencoder.py`)
- Meta-learner with 8 inputs: lgbm, xgb, catboost, lstm, ae, isoforest, rules_soft_count, user_is_cold_start (`src/models/ensemble.py`)
- YAML rules engine with `HARD_BLOCK` / `SOFT_BLOCK` / `PASS`; `SIGHUP` hot-reload (`src/models/rules_engine.py`)
- Redis feature store: Tier 1 (live velocity ZSETs + HLL), Tier 2 (batch entity profiles), fail-open on timeout (`src/features/store.py`)
- 14-window velocity counters (30s → 30d) for card, user, agent (`src/features/velocity.py`)
- Cross-rail risk propagation via `user:{hash}:unified_risk` Redis key (`src/cross_rail/`)
- GNN fraud ring detection (GraphSAGE, post-decision async) (`src/models/fraud_ring_gnn.py`)
- AEPS ghost transaction detection (biometric quality metadata; Aadhaar Act §29 compliance)
- MaxMind IP risk enrichment with 6h Redis cache (`src/features/enrichment.py`)
- Temporal train/val/test split with 14-day purge and embargo gaps (`src/training/splitter.py`)
- Feature selection (zero-importance prune + Pearson |>0.95| dedup) + Optuna HPO (`src/training/optimizer.py`)
- `fraud-generate` CLI entry point for synthetic data generation
- `fraud-train` CLI entry point for model training
- PostgreSQL schema: `transactions`, `model_decisions`, `shap_explanations` with WORM convention
- FastAPI inference server with middleware stack: TrustedHost → RequestID → LatencyLog → Auth → RateLimit → Timeout
- Pydantic v2 request/response schemas (`src/data/schema.py`)
- `docs/`: architecture, models, training, features, api-reference, operations, compliance, data

### Security
- No raw PAN/CVV anywhere in features, logs, Redis, MLflow artifacts (PCI-DSS)
- Non-root container user (UID 1001)
- `torch.load` enforces `weights_only=True`
- No pickle for model serialization (meta-learner uses JSON)
- `record_hash` SHA-256 tamper detection on every audit record

---

[Unreleased]: https://gitlab.com/iserveU/fraud-detection/-/compare/v0.6.0...HEAD
[0.6.0]: https://gitlab.com/iserveU/fraud-detection/-/compare/v0.5.0...v0.6.0
[0.5.0]: https://gitlab.com/iserveU/fraud-detection/-/compare/v0.4.0...v0.5.0
[0.4.0]: https://gitlab.com/iserveU/fraud-detection/-/compare/v0.3.0...v0.4.0
[0.3.0]: https://gitlab.com/iserveU/fraud-detection/-/compare/v0.2.0...v0.3.0
[0.2.0]: https://gitlab.com/iserveU/fraud-detection/-/compare/v0.1.0...v0.2.0
[0.1.0]: https://gitlab.com/iserveU/fraud-detection/-/tags/v0.1.0
