# TODO — fraud-detection v0.6.0

Tracked gaps as of 2026-08-04. Update when resolved.

---

## Code Gaps (build required)

### P1 — Blocks production quality

- [ ] **Champion/Challenger routing** — documented in `docs/architecture.md` (hash-based traffic split) but not implemented. Add to `api/routes/transaction.py` and `src/inference/predictor.py`. Route `Hash(txn_id) % 100 < 10` to challenger registry; log challenger score to MLflow; decision from champion only.

- [ ] **Model warmup at startup** — first real request pays ONNX JIT compile cost (~200ms latency spike). Fix: run dummy inference on all ONNX models during `lifespan()` in `api/main.py` after model load.

- [ ] **Automated retraining trigger** — `src/monitoring/drift_detector.py` detects PSI > threshold but does not fire `fraud-train`. Add a cron job or Celery task that invokes the trainer when PSI exceeds `monitoring_config.yaml` thresholds.

### P2 — Ops visibility

- [ ] **Ops / admin API** — no endpoint for ops team to:
  - Query `model_decisions` REVIEW queue
  - Approve / reject manual review decisions
  - View model score distributions by rail and time window
  - Retrieve SHAP explanations for a given `transaction_id`
  Consider: separate FastAPI router at `/v1/admin/*` gated behind `fraud_admin` bearer token.

---

## Infra / Operational Gaps (blocks first deployment)

### Must-do before any traffic

- [ ] **Generate training data** — run `fraud-generate --n_transactions 1_000_000 --output data/synthetic/txns.parquet`
- [ ] **Train all models** — run `fraud-train` (7 phases: LGB HPO → XGB → CatBoost → LSTM+ONNX → AE → IsoForest → meta-stacking). Verify evaluation gates pass before promoting to STAGING.
- [ ] **Deploy PostgreSQL** — run `infra/postgres/schema.sql` then migrations `001_worm_model_decisions.sql` + `002_add_xgb_catboost_client_id.sql` in order.
- [ ] **Deploy Redis** — velocity, blocklist, feature store Tier 1/2 all depend on it.
- [ ] **Git remote** — push repo to GitLab/GitHub; CI pipeline (`gitlab-ci.yml`) can then run lint → security → test → build → scan.
- [ ] **MLflow server** — trainer logs to localhost by default; wire `MLFLOW_TRACKING_URI` env var to real server before training run.

### Must-do for feedback loop

- [ ] **Deploy Kafka broker** — topic `fraud.chargebacks` needed for `kafka/chargeback_consumer.py`.
- [ ] **Run chargeback consumer** — `python kafka/chargeback_consumer.py` (or as a systemd / k8s deployment) with `KAFKA_BROKERS` and `FRAUD_LABELER_PG_DSN` env vars set.

---

## Nice-to-have (future iterations)

- [ ] **Behavioural biometrics** — keystroke timing, swipe patterns via mobile SDK. Adds signal beyond transaction metadata.
- [ ] **API abuse detection layer** — rate-limit + credential-stuffing detection at gateway level (separate from per-transaction velocity counters).
- [ ] **Per-client SLA dashboard** — Grafana panels broken down by `client_id`; needed as BaaS to show downstream tenants their fraud metrics.
- [ ] **Online drift adaptation** — partial-fit models for real-time distribution shift (LightGBM dart mode or river/online-learning layer).
