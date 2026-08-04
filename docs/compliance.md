# Compliance — PCI-DSS · RBI · Aadhaar Act · Data Localisation

> Back to [README](../README.md) · See also: [API Reference](api-reference.md) · [Operations](operations.md)

---

## Summary Table

| Standard | Scope | Key Constraints | Owner |
|----------|-------|-----------------|-------|
| PCI-DSS v4 | Card payments | No raw PAN, no CVV2 post-auth, audit logs WORM | Platform team |
| RBI Master Directions | All payment rails | 8-year retention, FRMC quarterly review, incident reporting | Risk team |
| Aadhaar Act §29 | AEPS biometric | Raw biometric NEVER stored or processed | Engineering + Legal |
| DPDP Act 2023 | All customer data | Consent management, data minimisation, purpose limitation | Legal + Engineering |
| Data Localisation | All rails | Compute + storage in India (ap-south-1) | Infrastructure |

---

## PCI-DSS v4

### Hard Rules (Non-Negotiable)

**1. No raw PAN anywhere.**

The full Primary Account Number must never appear in:
- Feature vectors
- Log lines (structured or unstructured)
- MLflow params, metrics, or artifacts
- Redis keys or values
- PostgreSQL columns
- API request/response bodies

Permitted: `card_token` (format-preserving tokenization by payment gateway), `bin_8` (first 8 digits), `pan_last4` (last 4).

```python
# CORRECT — schema.py enforces this
card_token: str       # tokenized; never raw PAN
bin_8: str            # first 8 digits (modern BIN)
pan_last4: str        # last 4 (safe, not CHD by definition)

# WRONG — never do this
pan: str              # raw PAN — PCI DSS violation
```

**2. No CVV2/CVC2 after authorization.**

CVV result (`match` / `no_match` / `not_provided`) stored, never the CVV value itself. Result cleared from memory immediately after the auth response.

**3. Audit logs: WORM storage.**

`model_decisions` table is append-only by convention for all fraud decision fields. Two columns (`shap_stored`,
`confirmed_fraud`) are intentionally mutable for post-decision enrichment. WORM is enforced at the S3
Object Lock layer (Compliance mode, `ap-south-1`) for long-term archive — not via a DB constraint.

`record_hash` (SHA-256) covers all immutable decision fields: `txn_id`, `customer_id_hash`, `client_id`, `rail`,
`amount_inr`, `decision`, `risk_score`, `risk_score_int`, `lgbm_score`, `lstm_score`, `ae_score`,
`xgb_score`, `catboost_score`, `model_version`, `rules_triggered`. Computed in `api/routes/transaction.py:_write_audit_record()`.

**4. No root processes in production containers.**

Dockerfile uses `appuser` (UID 1001, no shell) for the production stage. Verified via `whoami` in HEALTHCHECK.

**5. TLS 1.2+ in transit.**

All API traffic encrypted. Redis and PostgreSQL connections require TLS in production. Certificate rotation automated via cert-manager.

**6. Model artifacts in S3: SSE-KMS.**

Customer-managed KMS key (CMK). Key rotation every 365 days. Artifact access logged to CloudTrail.

### PCI-DSS Compliance Checklist (Pre-Production)

- [ ] Static analysis: `grep -r "pan\|card_number\|cvv\|cvc" src/` returns no raw PAN storage
- [ ] Dynamic scan: No raw PAN in Redis at any TTL
- [ ] Penetration test: Annual external pen test
- [ ] Log review: `grep "pan\|cvv" logs/` returns nothing
- [ ] Access control: Minimum necessary access per role (RBAC)
- [ ] Network segmentation: ML inference isolated from cardholder data environment

---

## RBI Regulations

### Master Direction on Digital Payment Security Controls

**Fraud monitoring:** Real-time transaction monitoring required. This system fulfils the requirement. Decision latency < 100ms P95.

**Audit trail retention:** 8 years minimum (Prevention of Money Laundering Act). All scoring decisions stored in `model_decisions` table with WORM archive.

**Velocity counters:** Written post-decision in `api/routes/transaction.py:_store_audit_and_shap()` via
`velocity.increment_card()` / `increment_agent()` / `increment_user()`. Audit record is written first
with a 50ms bounded timeout; velocity counters run after. On Redis failure the counter is silently
dropped — velocity loss is non-critical (counters self-heal on the next successful request).

**Customer dispute resolution:** Customer has right to explanation. SHAP explanations stored for 3 years (sufficient for dispute window). Retrievable by support teams within 1 business day.

**Incident reporting:** Fraud exceeding ₹1 lakh must be reported to RBI per defined timelines. Automated SAR (Suspicious Activity Report) flag in `model_decisions.rules_triggered` JSONB column.

**Chargeback / dispute feedback loop:** Confirmed fraud labels flow back via `kafka/chargeback_consumer.py` on the `fraud.chargebacks` Kafka topic. Labels written by the `fraud_labeler` DB role (column-level UPDATE only — WORM policy for other fields preserved). Writes `model_decisions.confirmed_fraud` + `transactions.is_fraud / label_source / label_confirmed_at_utc`. Enables trainer to learn from real outcomes at next weekly retraining cycle.

### FRMC Quarterly Review

Model Risk Management Committee review every quarter:
- Model performance report (AUC-PR, catch rate, FPR by rail)
- Geographic fairness report (FPR by state)
- Feature drift report (PSI by tier)
- Significant model changes since last review
- Operational incidents and resolutions

Output: signed model risk acceptance document.

### Data Retention Schedule

| Data Type | Retention | Storage | Authority |
|-----------|-----------|---------|-----------|
| Transaction records | 8 years | PostgreSQL + S3 archive | PMLA |
| Model decisions (audit) | 8 years | PostgreSQL + S3 WORM | PMLA |
| SHAP explanations | 3 years | PostgreSQL + S3 | RBI dispute window |
| Model artifacts | 3 years + 2 archived versions | S3 SSE-KMS | Internal policy |
| Raw feature vectors | 90 days | S3 (training only) | Internal policy |
| Redis velocity data | Window TTL + 1h | Redis (evicts automatically) | N/A |

---

## Aadhaar Act §29 — Biometric Compliance

**Section 29(1):** No Aadhaar-authenticating entity shall use, hold, or transmit the biometric information of an individual for any purpose other than generation of Aadhaar numbers or authentication.

### Hard Constraints

**Raw biometric data (fingerprint template, iris scan, face image) is NEVER:**
- Received by this system
- Stored in any database, Redis, or log
- Passed as a feature to any model
- Present in MLflow artifacts

UIDAI performs biometric matching. This system only receives the **authentication result** and **quality metadata** from UIDAI's response.

### What IS Permitted (Quality Metadata)

| Field | Source | What it is |
|-------|--------|-----------|
| `biometric_quality_score` | UIDAI response | Match quality 0–100 (NOT raw biometric) |
| `biometric_attempt_count` | UIDAI response | Auth attempt count this session |
| `session_duration_seconds` | Application layer | Wall-clock time of auth session |
| `uidai_response_code` | UIDAI response | Auth result code |

These describe the **authentication process**, not the biometric. They are used to detect ghost transactions and rogue agent behaviour.

### Ghost Transaction Detection Logic

Real AEPS sessions in rural India:
- Duration: 30–90 seconds (customer walks up, ID check, consent, capture)
- Attempts: ~2 (dirty/dry fingers in field conditions)
- Quality: ~85% success rate (not 100%)

Fraud pattern (canned template replay):
```
session_duration_seconds < 10   AND
biometric_quality_score == 100  AND  # suspiciously perfect
biometric_attempt_count == 1         # always first-try
→ aeps_ghost_txn_flag = 1
→ HARD_BLOCK in rules engine
```

Code: [`src/features/aeps.py`](../src/features/aeps.py)

### Aadhaar Number Handling

Only `aadhaar_last4` (last 4 digits) is accepted by the API. Full Aadhaar number never enters the system. Cross-rail risk key uses `aadhaar_hash` (SHA-256 with salt).

---

## DPDP Act 2023 (Digital Personal Data Protection)

### Data Minimisation

Only collect fields necessary for fraud scoring. No demographic data beyond what is strictly required. API schema enforced via Pydantic v2 validators.

### Purpose Limitation

Data collected for fraud scoring. Not used for marketing, profiling, or any other purpose without separate consent.

### Consent

Consent obtained by the acquiring institution before transaction submission. This system does not collect separate consent — it is a downstream processor.

### Breach Notification

Data breach → notify Data Protection Board within 72 hours (once board operational under Act rules). Incident runbook in [Operations](operations.md).

---

## Data Localisation

All compute and storage must be in India. Required by RBI and NPCI for payment data.

| Component | Region | Service |
|-----------|--------|---------|
| API serving | `ap-south-1` (Mumbai) | AWS ECS / EKS |
| Redis | `ap-south-1` | AWS ElastiCache |
| PostgreSQL | `ap-south-1` | AWS RDS |
| MLflow artifacts | `ap-south-1` | AWS S3 |
| Audit WORM archive | `ap-south-1` | AWS S3 Object Lock |
| Monitoring | `ap-south-1` | AWS CloudWatch / Managed Grafana |

No data leaves India. Cross-region replication to `ap-south-2` (Hyderabad) for DR only — same legal jurisdiction.

---

## Security Controls

### API Authentication

Bearer tokens managed via `API_KEYS` environment variable. Tokens rotated quarterly. Compromised token → remove from env var + rolling restart (< 5 min).

### Secrets Management

No secrets in source code or Docker images. Runtime injection via:
- AWS Secrets Manager (production)
- `.env` file (local dev only, in `.gitignore`)

### Dependency Scanning

CVE scan on every CI build:
```bash
pip-audit --requirement requirements.txt
```

Critical CVE → block merge. High CVE → fix within 7 days.

### Model Artifact Security

- `torch.load(..., weights_only=True)` — blocks arbitrary pickle deserialization
- Meta-learner saved as JSON (no pickle at all)
- Artifacts signed with SHA-256 on export, verified on load

---

*Next: [Operations](operations.md) · [API Reference](api-reference.md)*
