# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Install (dev):**
```bash
pip install -e "fraud_detection[dev]"
```

**Lint / format / type-check:**
```bash
ruff check fraud_detection/src fraud_detection/api --no-fix
ruff format fraud_detection/src fraud_detection/api --check
mypy fraud_detection/src fraud_detection/api --config-file fraud_detection/pyproject.toml
```

**Tests:**
```bash
# Unit (single test: append ::test_name)
pytest fraud_detection/tests/unit/ -x --tb=short --cov=fraud_detection/src --cov-fail-under=70

# Integration (requires Redis + Postgres via docker-compose)
pytest fraud_detection/tests/integration/ -v --tb=short

# E2E (manual, needs full running stack)
pytest fraud_detection/tests/e2e/ -v --tb=short

# Load (requires k6 + running API)
k6 run fraud_detection/tests/load/fraud_scoring.js -e BASE_URL=http://localhost:8000 -e API_KEY=dev_key_1
```

**Run local stack:**
```bash
docker compose -f fraud_detection/infra/docker/docker-compose.yml up -d
uvicorn fraud_detection.api.main:app --host 0.0.0.0 --port 8000 --workers 1 --loop uvloop --http httptools
```

**Run with challenger model (shadow mode — logs only, no response effect):**
```bash
CHALLENGER_ARTIFACT_DIR=fraud_detection/mlruns/artifacts/challenger \
CHALLENGER_MODEL_VERSION=v0.7.0 \
CHALLENGER_TRAFFIC_PCT=10 \
uvicorn fraud_detection.api.main:app --host 0.0.0.0 --port 8000 --workers 1 --loop uvloop --http httptools
```

**Data & training:**
```bash
# Generate synthetic data
python fraud_detection/scripts/generate_training_data.py

# Train all models (7-phase)
python -m fraud_detection.src.training.trainer --config fraud_detection/configs/model_config.yaml

# Specialist models (run after main trainer)
python fraud_detection/scripts/train_agent_risk_model.py --data data/processed --artifacts fraud_detection/mlruns/artifacts
python fraud_detection/scripts/train_mule_detector.py   --data data/processed --artifacts fraud_detection/mlruns/artifacts

# Backfill Tier-2 Redis profiles (daily batch)
python fraud_detection/scripts/backfill_redis_profiles.py --data data/processed
```

**Operational scripts:**
```bash
python fraud_detection/scripts/drift_check.py          # PSI drift check (cron)
python fraud_detection/scripts/agent_monitor_runner.py  # Agent risk scan (cron)
python fraud_detection/scripts/retrain_watcher.py       # Polls RETRAIN_FLAG_PATH
```

**Security gates (CI enforced):**
```bash
pip-audit -r fraud_detection/requirements.txt
bandit -r fraud_detection/src fraud_detection/api -ll
# PCI-DSS hard gate — must return no matches:
grep -rnwE '\bpan\b|\bcard_number\b|\bcvv\b|\braw_pan\b' fraud_detection/src/ fraud_detection/api/
```

---

## Architecture

### 3-Layer Decision Stack (hot path, P95 < 100ms)

**Layer 1 — Rules Engine** (`src/models/rules_engine.py`, `configs/fraud_rules.yaml`)
- Evaluated first; HARD_BLOCK skips ML entirely; SOFT_BLOCK forces REVIEW regardless of ML score.
- 25+ rules covering velocity, geolocation, structuring, AEPS ghost transactions, BIN attacks.
- Hotpatch: reload on SIGHUP, no restart. Blocklists live in Redis (O(1) SISMEMBER).

**Layer 2 — Parallel ML Models** (`src/inference/predictor.py`)
- 6 models run concurrently via `asyncio.gather()` + `ThreadPoolExecutor`:
  - LightGBM (primary, per-rail, TreeSHAP) — ~3ms
  - LSTM-ONNX (20-txn sequence, 15 features/step) — ~6ms (wall-clock bottleneck)
  - Autoencoder (legit-only reconstruction, MSE anomaly score) — ~4ms
  - XGBoost, CatBoost, IsolationForest-ONNX (all optional; graceful fallback if not loaded)
- Wall-clock ≈ 6ms (parallel, not additive).

**Layer 3 — Meta-Learner** (`src/models/ensemble.py`)
- LR stacking over 8 inputs: `[lgbm, xgb, catboost, lstm, ae, isoforest scores, rules_soft_count, user_is_cold_start]`.
- Isotonic calibration (not Platt — better for skewed fraud distributions).
- Trained out-of-fold to prevent leakage from L2 validation sets.
- Output: calibrated probability → ×1000 → `risk_score_int` → per-rail ALLOW/REVIEW/BLOCK thresholds.

### Feature Pipeline (`src/features/`)

**3-tier store** (`store.py`):
- **Tier 1 (velocity, ~8ms)**: Redis ZSET + HyperLogLog — 14 time windows (30s–30d). Single PIPELINE call per entity type. Fail-open: timeout → zero-velocity defaults + LOW confidence.
- **Tier 2 (profiles, ~5ms)**: Redis HGETALL for pre-aggregated daily profiles (`user:{id}:profile`, `agent:{id}:risk`, `device:{id}:signals`, `beneficiary:{id}:profile`, `bin:{code}:signals`).
- **Tier 3 (offline)**: Parquet snapshots used during training only.

**9 feature layers** dispatched by `engineering.py`:
base → UPI/AEPS/DMT rail-specific → velocity → device behavioral → beneficiary → agent → cross-entity pair → geolocation enrichment (MaxMind, cached).

### Specialist Models

- **Agent Risk Model** (`src/models/agent_risk_model.py`): LightGBM retrained daily on BC agent features (chargeback rate, biometric success rate, geographic spread). Used in the AEPS scoring path.
- **DMT Mule Detector** (`src/models/dmt_mule_detector.py`): two-stage — heuristic rule (<1ms) then LightGBM calibrated score fed to meta-learner.
- **GNN Ring Detector** (`src/models/fraud_ring_gnn.py`): GraphSAGE (PyTorch Geometric), async post-decision (200–500ms, fire-and-forget). Triggers on any BLOCK. Flagged entities written to Redis blocklists.

### Configuration & Hotpatch

- `configs/fraud_rules.yaml` — rule definitions (reload on SIGHUP)
- `configs/model_config.yaml` — Optuna HPO search spaces + promotion gates
- `configs/monitoring_config.yaml` — per-rail decision thresholds (reload on SIGHUP)
- `.env` — secrets, infra URLs, feature flags (see `.env.example` for all vars)

Decision thresholds are integers on a 0–1000 scale. AEPS/Loans thresholds are tighter than UPI/DMT (cash-out irreversible; AEPS allow=250/block=650 vs UPI allow=300/block=700).

### Background Tasks (fire-and-forget, don't block response)

After returning `TransactionScoreResponse`, the API fires:
1. Postgres audit trail insert (`model_decisions` table, tenacity retry + dead-letter on failure)
2. Redis velocity increment (ZADD + HLL PFADD)
3. Cross-rail risk propagation (`src/cross_rail/propagator.py`) — BLOCK → HIGH risk on all rails for 24h; REVIEW → WATCH for 1h
4. GNN ring detection
5. SHAP explanation storage (3× retry)

**Agent monitor background loop** (auto-runs inside the API process, not a separate service):
```bash
AGENT_MONITOR_INTERVAL_SECS=900   # default: 15 min between cycles
AGENT_MONITOR_LOOKBACK_HOURS=24   # default: agents active in last 24h
AGENT_MONITOR_MAX_AGENTS=500      # default: max agents scanned per cycle
```

### Training Pipeline (`src/training/trainer.py`)

7 phases in order: LightGBM (Optuna HPO, 100 trials) → XGBoost → CatBoost → LSTM+ONNX export → Autoencoder (legit-only) → IsolationForest+ONNX → Meta-learner stacking.

Temporal split (`src/training/splitter.py`): purged gap between train/val/test prevents leakage; full customer IDs are held out in the test set (no customer data leakage).

Promotion gates (all must pass to deploy): `val_auc_pr ≥ 0.80`, `catch_rate ≥ 0.72`, `fpr ≤ 0.025`, `overfit_gap ≤ 0.10`.

MLflow tracks all runs; artifacts land in `mlruns/artifacts/` (`lightgbm_unified.txt`, `lstm.onnx`, `autoencoder.pt`, `isolation_forest.onnx`, `meta_learner.json`, `fraud_ring_gnn.pt`).

### Infrastructure

| Service | Port | Purpose |
|---------|------|---------|
| FastAPI (uvicorn+uvloop) | 8000 | Inference API |
| Redis 7.2 | 6379 | Velocity store, Tier-2 profiles, blocklists, rate-limit counters |
| PostgreSQL 16 | 5432 | Audit trail (`transactions`, `model_decisions`), `user_profiles` |
| MLflow | 5000 | Experiment tracking & artifact store |
| Prometheus | 9090 | Metrics scraping (`/metrics` endpoint) |
| Grafana | 3000 | Dashboards |
| Kafka (optional) | — | Chargeback feedback (`fraud.chargebacks` topic → confirmed fraud labels) |

### Known Gaps (as of v0.6.0)

- **P1**: ONNX models not warmed up at startup — first real request pays ~200ms JIT compile cost. Fix: run dummy inference on each ONNX model inside `lifespan()` after load.
- **P1**: Drift detector (`src/monitoring/drift_detector.py`) detects PSI > threshold but does not auto-trigger retraining. Needs a cron job or Celery task wired to `fraud-train`.
- **P1**: No training data generated yet. Run `fraud-generate` then `fraud-train` before any real inference.
- **Kafka**: `fraud.chargebacks` topic not deployed — `kafka/chargeback_consumer.py` inactive; no confirmed fraud labels flowing back.
- **Champion/Challenger**: Registry loads and shadow-scores correctly but the hash-split routing in `api/routes/transaction.py` is not yet wired.

### Compliance Constraints (never violate)

- **PCI-DSS**: No raw PAN, CVV, or full card number anywhere in code, logs, or DB. Use `card_token`, `bin_8`, `pan_last4` only. The CI `grep` gate above enforces this.
- **Aadhaar Act §29**: No raw biometric template stored or processed. AEPS features use only UIDAI-returned quality metadata (match score, attempt count, session duration).
- **PMLA / RBI**: `model_decisions` fields are WORM at the DB layer — only `shap_stored` and `confirmed_fraud` are mutable. 8-year audit retention, 3-year SHAP retention.
- **Data localisation**: All compute and storage must remain in `ap-south-1` (India).
