# Changelog

All notable changes to fraud-detection follow [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- 3-layer fraud detection engine: Rules (<1ms) → parallel GBM/LSTM/Autoencoder → Meta-learner
- Multi-rail support: UPI, AEPS, DMT, Cards, Loans
- FastAPI inference server with TrustedHost/RequestID/Auth/RateLimit/Timeout middleware stack
- Redis 3-tier feature store with fail-open pattern (`confidence=LOW` on timeout)
- Tenacity retry + dead-letter logging on audit trail writes
- Real asyncpg audit trail writes to `model_decisions` + `transactions` tables
- Token-bucket rate limiting via Redis Lua (1000 req/min per API key, configurable)
- PSI drift detection per feature tier with Prometheus gauge export
- Retraining trigger evaluation (P0–P3 priority levels)
- 13 unit tests, 5 integration test suites (fakeredis + testcontainers), E2E, k6 load test
- 5-stage GitLab CI: lint → security → test → build → Trivy scan
- PCI-DSS PAN guard in CI (word-boundary grep on source)
- Prometheus alert rules + Grafana datasource provisioning
- `.env.example` template
- `configs/model_config.yaml`, `feature_config.yaml`, `monitoring_config.yaml`
- BC agent, device, beneficiary (DMT mule) feature layers
- Cross-rail risk propagation via Redis unified risk key
- GNN fraud ring detection (async post-decision, GraphSAGE)
- AEPS biometric quality anomaly detection (quality metadata only — Aadhaar Act §29)

### Security
- No raw PAN/CVV anywhere in features, logs, Redis, MLflow artifacts (PCI-DSS)
- Non-root container user (uid 1001)
- `torch.load` enforces `weights_only=True`
- No pickle for model serialization (meta-learner uses JSON)
- `record_hash` SHA-256 tamper detection on every audit record

[Unreleased]: https://gitlab.com/iserveU/fraud-detection/-/compare/HEAD
