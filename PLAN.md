# Fraud Detection ML Pipeline — Comprehensive Plan
> Synthesized from 5 specialist agents: Data, Features, Models, Infrastructure, MLOps/Compliance

---

## Context

Build enterprise fraud detection system matching Visa/Mastercard/Stripe architecture. Greenfield workspace (`D:\__SELF\iSU-Infra\workspace\ML_models`). Data: hybrid (synthetic + real org + Kaggle IEEE-CIS + UCI). Ingestion: REST API Phase 1, Kafka Phase 2. Scope: full pipeline — data → features → 3-layer model → FastAPI → MLflow → drift monitoring → RBI/PCI-DSS compliance.

iServeU operates BC agent network across tier-2/3/4 India. Covers UPI + AEPS + DMT + Cards + Loans (~600K txns/day total). System must detect fraud from customers AND from rogue BC agents.

---

## System Architecture: 3-Layer Decision Engine

```
Transaction (POST /v1/transaction/score)
        │
        ▼
┌─────────────────────────────────────────────┐
│  LAYER 1: RULES ENGINE  (<1ms)              │
│  Blocklists · Velocity rules · Impossible   │
│  travel · Amount anomaly · CVV/AVS checks   │
│  Agent velocity · Device mismatch           │
│  Config: YAML hotpatch, no redeploy needed  │
│                                             │
│  HARD_BLOCK → return immediately (skip ML)  │
└──────────────────┬──────────────────────────┘
                   │ (pass)
     ┌─────────────┼─────────────┐
     ▼             ▼             ▼          [PARALLEL — asyncio.gather]
┌──────────┐ ┌──────────┐ ┌──────────────┐
│ 2a: GBM  │ │ 2b: LSTM │ │ 2c: Anomaly  │
│ <30ms    │ │ <60ms    │ │ <30ms        │
│          │ │          │ │              │
│ LightGBM │ │ 20-txn   │ │ Autoencoder  │
│ XGBoost  │ │ sequence │ │ (trained on  │
│ CatBoost │ │ ONNX RT  │ │ legit only)  │
│ +TreeSHAP│ │          │ │ +IsoForest   │
└────┬─────┘ └────┬─────┘ └─────┬────────┘
     └────────────┼─────────────┘
                  ▼
┌─────────────────────────────────────────────┐
│  LAYER 3: META-LEARNER + CALIBRATION (<10ms)│
│  LR stacking → Isotonic calibration         │
│  → risk_score 0-1000                        │
│  → ALLOW (<300) / REVIEW (300-700) / BLOCK  │
└─────────────────────────────────────────────┘
        │
        ▼ (async, post-response)
┌─────────────────────────────────────────────┐
│  GNN FRAUD RING DETECTION (async, ~300ms)   │
│  GraphSAGE on 2-hop neighborhood            │
│  Trigger: any BLOCK decision                │
│  Output: linked accounts → expand blocklist │
└─────────────────────────────────────────────┘
```

**Wall-clock budget:** P50 ~70ms, P99 ~95ms (Redis hit). Parallel L2 = LSTM dominates at ~20ms ONNX, not additive 30+60+30ms.

---

## Project Structure

```
ML_models/
├── PLAN.md                     ← this file
├── .gitignore
├── fraud_detection/
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── data/
│   │   ├── raw/                    # Real org transactions (anonymised)
│   │   ├── processed/              # Cleaned, point-in-time features
│   │   ├── synthetic/              # Generated (log-normal amounts, Poisson timestamps)
│   │   └── external/               # Kaggle: IEEE-CIS + UCI Credit Card Fraud
│   ├── src/
│   │   ├── data/
│   │   │   ├── schema.py           # Pydantic v2 TransactionRecord (multi-rail)
│   │   │   ├── generator.py        # Synthetic gen per rail, fraud rate tunable
│   │   │   ├── loader.py           # Multi-source loader (per-dataset adapters)
│   │   │   └── cleaner.py          # Dedup, timezone normalisation, test-txn filter
│   │   ├── features/
│   │   │   ├── store.py            # 3-tier store: Tier1 Redis live, Tier2 Redis batch, Tier3 Parquet
│   │   │   ├── engineering.py      # Master pipeline — dispatches to per-rail modules
│   │   │   ├── velocity.py         # Redis ZSET sliding windows (1m/5m/1h/4h/24h/7d)
│   │   │   ├── behavioral.py       # Batch-computed user baselines (avg, std, z-score)
│   │   │   ├── geolocation.py      # Haversine distance, impossible travel (>900km/h)
│   │   │   ├── network.py          # Merchant/BIN/device fraud rates (batch→Redis)
│   │   │   ├── upi.py              # VPA risk score, consent velocity, UPI app fingerprint
│   │   │   ├── aeps.py             # Biometric quality anomaly, BC agent risk, district anomaly
│   │   │   ├── dmt.py              # Beneficiary age, round-amount flag, transfer depth, mule signals
│   │   │   ├── agent.py            # BC agent velocity + geo + biometric quality features
│   │   │   ├── device.py           # Micro-ATM device risk features
│   │   │   └── beneficiary.py      # DMT beneficiary mule risk features
│   │   ├── models/
│   │   │   ├── rules_engine.py     # YAML-driven rules loader + evaluator
│   │   │   ├── lightgbm_model.py   # Generic LightGBM base
│   │   │   ├── lightgbm_upi.py     # UPI-specific LightGBM
│   │   │   ├── lightgbm_aeps.py    # AEPS-specific LightGBM
│   │   │   ├── lightgbm_dmt.py     # DMT-specific LightGBM
│   │   │   ├── lightgbm_cards.py   # Cards-specific LightGBM
│   │   │   ├── xgboost_model.py    # XGBoost (TreeSHAP anchor)
│   │   │   ├── catboost_model.py   # CatBoost for high-cardinality categoricals
│   │   │   ├── lstm_model.py       # PyTorch LSTM → ONNX RT (3-5x speedup)
│   │   │   ├── autoencoder.py      # Reconstruction error (trained on legit only)
│   │   │   ├── aeps_biometric_ae.py # Autoencoder on biometric quality metadata
│   │   │   ├── dmt_mule_detector.py # Graph-based beneficiary network analysis
│   │   │   ├── agent_risk_model.py  # LightGBM for BC agent risk (daily retrain)
│   │   │   ├── fraud_ring_gnn.py   # PyTorch Geometric GraphSAGE (async post-decision)
│   │   │   └── ensemble.py         # LR stacking meta-learner + isotonic calibration
│   │   ├── training/
│   │   │   ├── trainer.py          # Orchestrator (per-rail + per-model training)
│   │   │   ├── splitter.py         # Purged + embargoed temporal split (NEVER random)
│   │   │   ├── sampler.py          # Class-weight strategy (scale_pos_weight via Optuna)
│   │   │   ├── optimizer.py        # Optuna HPO: 100 trials, TPE+MedianPruner
│   │   │   └── evaluator.py        # AUC-PR (primary), KS-stat, dollar-weighted metrics
│   │   ├── inference/
│   │   │   ├── predictor.py        # asyncio.gather parallel L2 + ThreadPoolExecutor
│   │   │   ├── decision_engine.py  # Threshold → ALLOW/REVIEW/BLOCK + reason codes
│   │   │   └── calibrator.py       # Isotonic regression calibration
│   │   ├── cross_rail/
│   │   │   ├── risk_store.py       # Redis: user:{aadhaar_hash}:unified_risk
│   │   │   └── propagator.py       # BLOCK anywhere → elevate risk on all rails
│   │   └── monitoring/
│   │       ├── drift_detector.py   # Evidently PSI/KS/JS per feature tier schedule
│   │       ├── metrics_tracker.py  # Catch rate, FPR, dollar-weighted KPIs
│   │       ├── alerting.py         # Prometheus alert rules + retraining trigger logic
│   │       └── agent_monitor.py    # BC agent risk dashboard + GNN ring alerts
│   ├── api/
│   │   ├── main.py                 # FastAPI lifespan: load all models + Redis pool
│   │   ├── routes/
│   │   │   ├── transaction.py      # POST /v1/transaction/score
│   │   │   ├── health.py           # GET /health/live + /health/ready
│   │   │   └── metrics.py          # GET /metrics (Prometheus format)
│   │   └── schemas.py              # TransactionScoreRequest + TransactionScoreResponse
│   ├── kafka/
│   │   ├── consumer.py             # aiokafka, partition key=user_id, at-least-once
│   │   └── producer.py             # Test transaction producer
│   ├── configs/
│   │   ├── fraud_rules.yaml        # Hotpatch rules (YAML, reloaded on SIGHUP)
│   │   ├── model_config.yaml       # HP search spaces per model
│   │   ├── feature_config.yaml     # Feature tier assignments + TTLs
│   │   └── monitoring_config.yaml  # Drift thresholds per feature tier
│   ├── notebooks/
│   │   ├── 01_eda.ipynb
│   │   ├── 02_features.ipynb
│   │   ├── 03_training.ipynb
│   │   ├── 04_evaluation.ipynb
│   │   └── 05_drift.ipynb
│   ├── tests/
│   │   ├── unit/
│   │   ├── integration/
│   │   └── load/
│   ├── infra/
│   │   ├── docker/
│   │   │   ├── Dockerfile
│   │   │   ├── docker-compose.yml
│   │   │   └── docker-compose.kafka.yml
│   │   ├── postgres/
│   │   │   ├── schema.sql
│   │   │   └── postgres.conf
│   │   ├── prometheus/
│   │   │   └── prometheus.yml
│   │   └── grafana/
│   │       ├── dashboards/
│   │       └── datasources/
│   └── mlruns/
```

---

## Data Strategy

### Transaction Schema (key fields)
```python
class TransactionRecord(BaseModel):
    # Identity
    transaction_id: str            # UUIDv4
    timestamp_utc: datetime        # Always UTC
    rail: Literal["upi","aeps","dmt","cards","loans"]
    data_source: Literal["ieee_cis","uc_san_diego","synthetic","real_org"]

    # Amount
    amount_inr: Decimal            # INR (primary currency)
    amount_usd: Optional[Decimal]  # FX-converted for cross-border

    # Card (PCI-DSS — no raw PAN)
    card_token: Optional[str]      # Tokenized; never raw PAN
    bin_8: Optional[str]
    pan_last4: Optional[str]
    card_type: Optional[Literal["credit","debit","prepaid","corporate"]]

    # UPI-specific
    vpa_sender: Optional[str]      # Hashed
    vpa_receiver: Optional[str]    # Hashed
    upi_app: Optional[str]         # GPay, PhonePe, BHIM, etc.

    # AEPS-specific
    aadhaar_last4: Optional[str]
    biometric_quality_score: Optional[float]  # UIDAI response 0-100 (NOT raw biometric)
    biometric_attempt_count: Optional[int]
    session_duration_seconds: Optional[float]
    agent_id: Optional[str]
    device_id_hash: Optional[str]  # SHA-256

    # DMT-specific
    beneficiary_account_hash: Optional[str]  # SHA-256
    beneficiary_bank_ifsc: Optional[str]
    beneficiary_state: Optional[str]

    # Merchant / Channel
    merchant_id: Optional[str]
    mcc_code: Optional[str]        # ISO 18245
    merchant_country: str          # ISO 3166-1 alpha-2 (default "IN")
    channel: Literal["upi","aeps","dmt","card_present","card_not_present","atm","ecommerce","recurring"]

    # Auth signals
    cvv_result: Optional[str]
    three_ds_result: Optional[str]

    # Label
    is_fraud: int                  # 0 or 1
    label_source: Optional[str]    # confirmed_chargeback | uidai_dispute | manual_review
```

### Hybrid Data Sources
| Source | Volume | Fraud Rate | Notes |
|--------|--------|------------|-------|
| UCI San Diego | 284K | 0.172% | V1-V28 PCA, no geo/device |
| IEEE-CIS | 590K | 3.5% | All columns opaque — NEVER map to canonical |
| Synthetic | 1M+ | 0.3% (tunable per rail) | Full schema, log-normal amounts |
| Real org | Live | 0.05-0.5% | Anonymise before ingestion |

**Temporal Split (NEVER random):**
- Train: 70% by time + **2-week purge gap** + Val 15% + **2-week embargo gap** + Test 15%

**Class Imbalance:** `scale_pos_weight` via Optuna (not fixed ratio). SMOTE only for <100K + continuous features.

---

## Feature Engineering (466 Features, Multi-Rail, v2)

### Feature Count by Layer

| Layer | v1 | v2 | Build Order |
|-------|----|----|-------------|
| Base transaction | 31 | 31 | Step 1 (schema) |
| Velocity (multi-window) | 26 | 140 | Step 2 — highest ROI, 1 day |
| Behavioral | 18 | 30 | Step 3 |
| Geolocation | 7 | 15 | Step 3 |
| Network/Graph | 17 | 40 | Step 4 |
| Rail-specific (UPI+AEPS+DMT) | 37 | 60 | Step 5 |
| Entity (agent+device+beneficiary) | 24 | 40 | Step 5 |
| Cross-entity pairs | 0 | 80 | Step 6 — 3 days |
| External enrichment | 0 | 30 | Step 7 — integration cost |
| **TOTAL** | **160** | **466** | |

### 3-Tier Feature Store
| Tier | Path | Latency (hit) | Examples |
|------|------|--------------|---------|
| Tier 1 | Redis live PIPELINE | ~8ms | Velocity counters (14-window), novelty flags |
| Tier 2 | Redis lookup (batch daily) | ~5ms | `merchant_fraud_rate_30d`, user baselines, entity scores |
| Tier 3 | Parquet (offline training) | N/A | Point-in-time snapshots |

**Feature store latency budget (cache hit / cold miss):**
- Tier 1 Redis PIPELINE — velocity 14 windows, all keys in one call: **~8ms**
- Tier 2 Redis PIPELINE — entity lookups (user + agent + device + beneficiary): **~5ms**
- Transaction-level extraction + rail dispatch: **~1ms**
- Geo distance (from cached Redis coords): **~1ms**
- MaxMind IP enrichment (Redis cache hit): **~0ms** → cold REST miss: 15-20ms
- Derived ratios + cross-entity pairs: **~1ms**
- **Total: ~24ms cache hit / ~36ms cold miss** (leaves ~46ms / ~34ms for model layers)

**MaxMind caching pattern — CRITICAL: cold REST call is 15-20ms and blows budget.**
```python
async def get_ip_risk(ip_hash: str) -> dict:
    cached = await redis.get(f"maxmind:{ip_hash}")
    if cached:
        return json.loads(cached)               # ~0ms — warm path
    risk = await maxmind_client.fetch(ip_hash)  # 15-20ms — cold miss
    await redis.setex(f"maxmind:{ip_hash}", 21600, json.dumps(risk))  # TTL=6h
    return risk
```
Pre-warm cache at startup for top-1000 IPs from yesterday's traffic.

### Layer 1: Base Transaction (31 features — raw record, no Redis)

```
amount_inr, amount_log, amount_usd
hour_of_day, day_of_week, is_weekend, is_odd_hours, is_month_end, is_salary_day
rail, channel, mcc_code, mcc_risk_tier
merchant_country, is_cross_border, currency_code, is_foreign_currency
cvv_result, cvv_mismatch_flag, avs_result, three_ds_result, three_ds_absent
bin_8, card_type, is_prepaid, pan_last4
is_new_card_for_merchant
amount_cents_pattern         # ends in .00 = suspicious
amount_round_flag            # exact round number
time_since_last_txn_secs
txn_implied_speed_kmh        # Haversine(current, last_txn) / time_delta
```

### Layer 2: Velocity (140 features — Redis ZSET sliding windows)

**v1 windows:** `1m, 5m, 1h, 4h, 24h`
**v2 windows:** `30s, 1m, 5m, 15m, 30m, 1h, 2h, 4h, 8h, 12h, 24h, 48h, 7d, 30d`

```
# Card velocity (14 windows × 4 metrics = 56)
card_txn_count_{30s,1m,5m,15m,30m,1h,2h,4h,8h,12h,24h,48h,7d,30d}
card_amount_sum_{...14 windows...}
card_amount_max_{...14 windows...}
card_amount_std_{...14 windows...}

# Card cardinality (HLL — 8 windows)
card_unique_merchants_{1h,4h,24h,48h,7d,14d,30d,90d}

# Card decline + international (6 + 6 windows)
card_decline_count_{30s,1m,5m,15m,1h,24h}
card_international_txn_count_{1h,24h,7d,30d,90d,180d}

# User velocity (shorter set — 7+4+3 = 14)
user_txn_count_{1m,5m,1h,4h,24h,7d,30d}
user_amount_sum_{1h,24h,7d,30d}
user_unique_merchants_{24h,7d,30d}            # HLL

# Agent velocity — AEPS/DMT only (5+3+2+2 = 12)
agent_txn_count_{5m,15m,1h,4h,24h}
agent_unique_customers_{1h,4h,24h}            # HLL
agent_unique_aadhaar_{1h,24h}                 # HLL
agent_amount_sum_{1h,24h}
```

### Layer 3: Behavioral (30 features — Redis HASH, batch daily)

```
# Spending baseline
user_amount_avg_{7d,30d,90d}           # short + long baselines
user_amount_std_30d
user_amount_max_30d, user_amount_min_30d
user_amount_z_score                    # (current - avg_30d) / std_30d
user_amount_trend_7d_vs_30d            # (avg_7d - avg_30d) / avg_30d

# Activity patterns
account_age_days
days_since_last_txn
user_avg_txn_per_day_30d
user_txn_count_90d
user_is_cold_start                     # <10 txns total
user_avg_session_gap_hours             # typical inter-transaction gap

# Preference patterns
user_preferred_channel
user_preferred_mcc_tier
merchant_affinity_score
user_mcc_diversity_score               # HLL of unique MCCs
user_channel_switch_flag               # sudden CP → CNP switch

# Risk history
user_fraud_flag_30d
user_dispute_count_180d
user_night_txn_ratio
user_night_ratio_trend                 # night ratio increasing?
user_international_txn_ratio
user_weekend_txn_ratio
user_round_amount_ratio                # % txns with round amounts
user_high_value_txn_ratio              # % txns > ₹10,000
user_avg_merchants_per_day
user_home_lat, user_home_lon
user_primary_state
```

### Layer 4: Geolocation (15 features)

```
distance_from_home_km                  # Haversine(current, home_coords)
impossible_travel_flag                 # speed >900km/h vs last txn
distance_from_last_txn_km
txn_implied_speed_kmh                  # (already in base, also used here)
txn_country_risk_score                 # country-level fraud risk tier
txn_district_risk_score                # district-level fraud rate (India)
is_new_country                         # first time card used in this country
is_new_city
customer_home_state_match              # txn in home state?
customer_agent_district_match          # AEPS: customer district = agent district?
agent_geographic_spread_km             # max distance of agent's customers (24h)
txn_state
ip_country_mismatch                    # IP geo ≠ txn country
ip_city_mismatch                       # IP geo city ≠ merchant city
ip_is_vpn_or_proxy                     # MaxMind
```

### Layer 5: Network/Graph (40 features — Redis HASH, batch daily)

```
# Merchant signals
merchant_fraud_rate_{30d,90d}
merchant_txn_count_30d
merchant_is_new, merchant_age_days
merchant_avg_amount_30d
merchant_high_amount_ratio             # % txns > ₹10K
merchant_dispute_rate_30d
merchant_unique_cards_{24h,7d}         # HLL

# BIN signals
bin_fraud_rate_{7d,30d}                # 7d catches attacks fast
bin_is_under_attack
bin_card_type, bin_country

# Device signals
device_unique_cards_{24h,7d}           # HLL
device_fraud_rate_30d

# MCC signals
mcc_fraud_rate_{30d,90d}

# VPA / UPI receiver signals
vpa_receiver_age_days
vpa_receiver_fraud_rate_30d
vpa_receiver_unique_senders_24h        # HLL
vpa_receiver_complaint_count_30d

# IP signals
ip_fraud_rate_30d
ip_unique_cards_24h                    # HLL

# State / district signals
merchant_state_fraud_rate_30d
merchant_district_fraud_rate_30d

# BIN attack composite
bin_attack_velocity_ratio              # current_1h_rate / avg_rate_30d
```

### Layer 6: Rail-Specific (60 features)

**UPI (18):**
```
vpa_sender_age_days, vpa_receiver_age_days
upi_app_name, upi_app_version_age_days
is_collect_request                     # collect = pull payment = higher risk
consent_type_risk                      # DEBIT vs CREDIT consent
amount_vs_upi_daily_limit_ratio
user_upi_txn_count_{1h,24h}
user_unique_vpa_receivers_{24h,7d}    # HLL
vpa_receiver_unique_senders_24h       # HLL (already in network)
upi_qr_scan_flag
merchant_vpa_age_days
time_since_vpa_registration
user_upi_dispute_count_30d
upi_txn_purpose_code_risk
```

**AEPS (22):**
```
session_duration_seconds               # <10s = ghost txn
biometric_attempt_count                # =1 always = suspicious
biometric_quality_score                # UIDAI response 0-100
biometric_quality_percentile           # vs agent's historical distribution
inter_session_gap_seconds              # <120s = machine-paced
uidai_response_code                    # non-standard = suspicious
agent_biometric_success_rate_1h        # too high = suspicious
agent_fail_then_success_flag           # probing pattern
customer_agent_distance_km
is_first_aeps_txn_for_customer
customer_aeps_txn_count_30d
customer_aeps_amount_sum_30d
agent_customer_first_txn_flag
micro_atm_device_type
aeps_session_time_of_day
aeps_amount_vs_customer_avg_ratio
customer_aeps_frequency_rank           # how often customer uses AEPS
aadhaar_linked_accounts_count
is_repeat_withdrawal_same_day
aeps_withdrawal_limit_ratio
```

**DMT (20):**
```
beneficiary_account_age_days
is_new_beneficiary                     # first time sender → this beneficiary
beneficiary_n_senders_{24h,7d}         # HLL — mule signal
beneficiary_total_inflow_24h
beneficiary_withdrawal_speed_mins      # <20min = mule
beneficiary_withdrawal_speed_percentile
beneficiary_bank_risk_tier             # some banks higher mule prevalence
is_cross_state_transfer
is_structured_amount                   # ₹98-99K repeated = structuring
transfer_chain_depth                   # A→B→C = depth 3
sender_beneficiary_txn_count_30d
sender_dmt_txn_count_{1h,24h}
sender_dmt_amount_sum_{1h,24h}
sender_unique_beneficiaries_{24h,7d}   # HLL
dmt_amount_vs_sender_avg_ratio
is_round_trip_flag                     # send then receive from same account
```

### Layer 7: Entity Features (40 features)

**BC Agent (16):**
```
agent_txn_count_{1h,4h,24h}
agent_unique_customers_{1h,24h}        # HLL
agent_unique_aadhaar_{1h,24h}          # HLL
agent_amount_variance_1h
agent_biometric_success_rate
agent_fail_to_success_ratio
agent_geographic_spread_km
agent_new_customer_ratio_1h
agent_same_amount_repeat_count_1h
agent_district_mismatch_count_24h
days_since_agent_onboarding
agent_chargeback_rate_30d
agent_risk_score                       # pre-computed daily model score
agent_is_high_risk
agent_commission_velocity_flag         # approaching commission threshold
```

**Device / Micro-ATM (12):**
```
device_unique_agents_7d
device_unique_locations_24h
device_session_count_1h
device_firmware_risk_score             # old firmware = known exploits
device_registered_agent_mismatch       # device used by non-registered agent
days_since_device_registration
device_unique_cards_24h                # HLL
device_fraud_rate_30d
device_location_spread_24h            # max distance in 24h (cloned device)
device_session_anomaly_score          # autoencoder on session patterns
device_os_version_risk
device_root_or_jailbreak_flag
```

**Beneficiary (12):**
```
beneficiary_account_age_days
beneficiary_n_senders_{24h,7d,30d}    # HLL
beneficiary_total_inflow_24h
beneficiary_withdrawal_speed_mins
beneficiary_withdrawal_speed_percentile
beneficiary_bank_risk_tier
beneficiary_state
beneficiary_network_risk_score         # GNN-derived (batch)
beneficiary_churn_rate                 # account closure frequency
beneficiary_avg_withdrawal_speed_7d
beneficiary_is_new
```

### Layer 8: Cross-Entity Pairs (80 features — v2 only)

```
# user × merchant (15)
user_merchant_txn_count_{7d,30d,90d}
user_merchant_amount_sum_{7d,30d}
user_merchant_amount_ratio_vs_avg
user_merchant_first_txn_flag
user_merchant_txn_gap_days
user_merchant_fraud_history
user_merchant_dispute_count_30d
user_merchant_mcc_match_flag           # user's usual MCC vs this merchant

# user × MCC (10)
user_mcc_txn_count_{30d,90d}
user_mcc_amount_avg
user_mcc_first_txn_flag
user_mcc_frequency_rank                # rank of MCC in user's spending
user_mcc_amount_ratio_vs_typical
user_mcc_fraud_rate_30d

# user × device (8)
user_device_first_seen_flag
user_device_count_7d                   # devices used by this user
device_user_count_7d                   # users on this device
device_user_fraud_ratio_30d
user_device_session_count_24h
user_new_device_flag

# card × country (6)
card_country_first_seen_flag
card_international_ratio_30d
card_country_count_30d
card_country_fraud_rate_30d
card_new_country_this_week

# agent × customer (8)
agent_customer_first_txn_flag
agent_customer_txn_count_30d
agent_customer_amount_sum_30d
agent_customer_district_match
agent_customer_repeat_flag
agent_customer_unusual_amount_flag

# card × merchant (8)
card_merchant_txn_count_30d
card_merchant_first_txn_flag
card_merchant_amount_avg_30d
card_merchant_fraud_history
card_merchant_txn_gap_days

# beneficiary × sender pairs (10)
bene_sender_txn_count_30d
bene_sender_first_txn_flag
bene_sender_amount_avg_30d
bene_sender_speed_pattern              # withdrawal always <15min for this pair?
bene_sender_district_match

# BIN × merchant (5)
bin_merchant_txn_count_7d
bin_merchant_fraud_rate_30d
bin_merchant_attack_flag
```

### Layer 9: External Enrichment (30 features — requires integration)

```
# MaxMind GeoIP2 (free tier — REST API)
ip_risk_score
ip_is_vpn, ip_is_tor, ip_is_hosting
ip_isp, ip_organization
ip_country, ip_city
ip_accuracy_radius_km

# Device / User-Agent parsing (local lib)
device_os                              # Android/iOS/Windows
device_browser
device_mobile_flag
device_screen_resolution_risk          # unusual resolution = emulator

# UPI app metadata (in-app)
upi_app_version_age_days
upi_app_name
upi_background_txn_flag               # txn submitted when app in background?

# GST / Merchant enrichment (GST portal API)
merchant_gstin_valid
merchant_gstin_age_months
merchant_gstin_state_match             # GST state = txn state?

# Internal enrichment
customer_kyc_tier                      # full/partial/minimal KYC
aadhaar_linked_accounts_count
customer_cibil_band                    # A/B/C/D (optional, CIBIL API)
phone_is_voip                          # telco enrichment (optional)
phone_carrier_type                     # prepaid vs postpaid
```

### Redis Key Schema (Full)
```
# Customer velocity (Tier 1 — ZSET sliding windows)
card:{card_id}:txn_events:{window}       ZSET  TTL=window+10s
card:{card_id}:amount_events:{window}    ZSET  TTL=window+10s
card:{card_id}:merchants:{window}        HLL   TTL=window
card:{card_id}:countries:{window}        HLL   TTL=window
user:{user_id}:txn_events:{window}       ZSET  TTL=window
user:{user_id}:merchants:{window}        HLL   TTL=window

# Agent velocity (Tier 1)
agent:{agent_id}:txn_events:{window}     ZSET  TTL=window
agent:{agent_id}:customers:{window}      HLL   TTL=window
agent:{agent_id}:aadhaar:{window}        HLL   TTL=window

# Precomputed batch (Tier 2 — HASH, updated daily)
user:{user_id}:profile                   HASH  TTL=24h
merchant:{merchant_id}:signals           HASH  TTL=24h
bin:{bin_code}:signals                   HASH  TTL=24h
mcc:{mcc_code}:signals                   HASH  TTL=24h
vpa:{vpa_hash}:signals                   HASH  TTL=24h
ip:{ip_hash}:signals                     HASH  TTL=6h

# iServeU entity batch (Tier 2)
agent:{agent_id}:risk_score              HASH  TTL=24h
device:{device_id}:signals               HASH  TTL=24h
beneficiary:{account_hash}:profile       HASH  TTL=24h

# Cross-entity pairs (Tier 2 — updated daily)
user:{uid}:merchant:{mid}:signals        HASH  TTL=7d
user:{uid}:mcc:{mcc}:signals             HASH  TTL=7d
card:{cid}:merchant:{mid}:signals        HASH  TTL=7d
agent:{aid}:customer:{uid}:signals       HASH  TTL=7d

# Cross-rail unified risk (Tier 1)
user:{aadhaar_hash}:unified_risk         HASH  TTL=24h (fraud) / 1h (watch) / 15min (normal)

# Blocklists O(1) SISMEMBER
blocklist:card_hash                      SET   no TTL
blocklist:merchant_id                    SET
blocklist:agent_id                       SET
blocklist:device_id                      SET
blocklist:vpa_hash                       SET
blocklist:ip_hash                        SET   TTL=24h
```

### Training-Serving Skew Prevention (4 Sources)
1. **Label maturity:** Exclude last 14 days from training. 45-day offset for fraud-rate features.
2. **Feature lag:** Point-in-time joins only — feature value as-of `timestamp_utc`, never current.
3. **Velocity boundary:** Pre-materialise ZSET windows into Parquet for training (1h/24h exact; 7d/30d tumbling approximation).
4. **Cold-start defaults:** Shared `constants.py` module — same fallback values in training pipeline and online scorer.

### Build Order for Feature Expansion

1. **Velocity multi-window** (1 day, +114 features, highest ROI — window multiplication is cheap)
2. **Behavioral + geo extensions** (1 day, +13 features)
3. **Network/graph extensions** (1 day, +23 features)
4. **Rail-specific expansions** (2 days, +23 features)
5. **Entity feature expansions** (1 day, +16 features)
6. **Cross-entity pairs** (3 days, +80 features — new Redis key patterns)
7. **External enrichment** (3+ days, +30 features — MaxMind, GST API, CIBIL integration)

---

## Model Architecture

### Layer 1: Rules Engine (<1ms, YAML hotpatch)
```yaml
rules:
  - id: velocity_card_per_minute
    condition: {field: card_txn_count_1m, operator: gt, threshold: 5}
    action: HARD_BLOCK
    reason_code: VEL_001

  - id: agent_velocity_1h
    condition: {field: agent_txn_count_1h, operator: gt, threshold: 50}
    action: HARD_BLOCK
    reason_code: AGT_001

  - id: ghost_aeps_session
    condition:
      type: composite
      logic: AND
      sub_conditions:
        - {field: session_duration_seconds, operator: lt, threshold: 10}
        - {field: biometric_attempt_count, operator: eq, value: 1}
        - {field: biometric_quality_score, operator: gt, threshold: 98}
    action: HARD_BLOCK
    reason_code: AEPS_001

  - id: impossible_travel
    condition:
      type: composite
      logic: AND
      sub_conditions:
        - {field: txn_implied_speed_kmh, operator: gt, threshold: 900}
        - {field: time_since_last_txn_mins, operator: gt, threshold: 5}
    action: SOFT_BLOCK
    reason_code: GEO_001
```

### Layer 2a: GBM Models (<30ms)
- **LightGBM per rail** (primary): fastest, native categoricals, `scale_pos_weight` via Optuna
- **XGBoost** (secondary): `max_delta_step=1` for imbalance, TreeSHAP 2ms exact
- **CatBoost**: high-cardinality agent/merchant IDs
- Per-rail models trained separately; generic fallback if rail volume insufficient

### Layer 2b: LSTM (<60ms → ~6ms ONNX)
```python
class FraudLSTM(nn.Module):
    # Input: last 20 transactions (UPI/Cards/DMT), 15 features each
    # MCC embedding: 300 MCCs → 32-dim
    # Country embedding: 260 → 16-dim
    # LSTM: 2 layers, hidden=128, dropout=0.3
    # Output: sigmoid
    # AEPS: no LSTM (single-step auth, no sequence)
```
Export to ONNX → 3-5x CPU speedup.

### Layer 2c: Anomaly (<30ms)
- **Autoencoder** (40→128→64→32→64→128→40): trained on legit only. Reconstruction error → Beta-CDF → 0-1.
- **AEPS Biometric AE**: trained on legit session quality metadata. Catches fingerprint clone attacks.
- **IsoForest**: fallback. `n_estimators=200`, `contamination=0.01`.
- **Never standalone block** — feeds meta-learner only.

### Layer 3: Meta-Learner + Calibration (<10ms)
- **LR stacking**: 12 inputs (4 GBM scores + LSTM + AE + IsoForest + agent_risk + device_risk + beneficiary_risk + rules_soft_count + unified_cross_rail_risk)
- **Isotonic calibration** (not Platt — non-parametric, better for fraud distribution)
- **Risk score 0-1000**: `round(P_final × 1000)`. ALLOW <300, REVIEW 300-699, BLOCK ≥700

### Layer 4: GNN Fraud Ring Detection (async, ~300ms post-decision)
```python
# PyTorch Geometric — GraphSAGE (inductive)
# Nodes: users, agents, devices, phone numbers, bank accounts
# Edges: "shared device", "same BC agent", "transacted together"
# Trigger: any BLOCK → traverse 2-hop neighborhood
# Output: ring fraud score + linked entity list → expand blocklist
```

---

## iServeU-Specific Fraud Patterns

| Pattern | Rail | Detection | Action |
|---------|------|-----------|--------|
| Ghost AEPS (no customer) | AEPS | session <10s + quality=100% + attempt=1 | BLOCK + flag agent |
| Fingerprint clone at scale | AEPS | same template hash → multiple Aadhaar | BLOCK + emergency flag |
| Biometric probing | AEPS | many fails → sudden success, same session | BLOCK + flag device |
| Rogue agent parallel tap | AEPS | agent_unique_customers_1h spike | REVIEW agent |
| DMT structuring | DMT | amount ₹98-99K, same sender, same day | REVIEW + SAR |
| DMT-to-AEPS same-day cashout | DMT+AEPS | receive → AEPS withdrawal <30min | BLOCK both |
| Mule account network | DMT | n_senders_24h >10, withdrawal <20min | BLOCK beneficiary |
| Agent commission fraud | AEPS+DMT | txn count hits commission threshold, reversals | REVIEW + audit |
| BC agent fraud ring | AEPS | GNN: 5+ agents, shared device cluster | Block all |

---

## Training Pipeline

### Step 0: Feature Selection (run before HPO)

Train a quick LightGBM (50 estimators, default params) on the full 466-feature set. Extract feature importance. Prune:
- Remove features with `importance == 0` across all folds (pure noise, safe to drop)
- Remove features with `importance < 0.001` AND high cross-correlation (>0.95) with a higher-importance feature

```python
# After first-pass train:
importances = lgbm_model.feature_importances_   # shape (466,)
zero_mask   = importances == 0
low_corr_mask = (importances < 0.001) & corr_above_threshold_mask
drop_features = feature_names[zero_mask | low_corr_mask]
# Typically prunes 30-60 features → ~400-430 remain

# Log pruned feature list as MLflow artifact for reproducibility
mlflow.log_artifact("pruned_features.json")
```

Run Optuna HPO **only on the pruned set**. Benefit: 2-3x Optuna speedup (less tree splitting). Do NOT prune based on a single run — confirm drop candidate across ≥3 temporal folds before removing.

### Optuna HPO
```python
params = {
    "n_estimators":      suggest_int(300, 2000, step=100),
    "max_depth":         suggest_int(3, 9),
    "learning_rate":     suggest_float(0.005, 0.3, log=True),
    "subsample":         suggest_float(0.5, 1.0),
    "scale_pos_weight":  suggest_float(10, 200),   # NOT fixed to imbalance ratio
    "gamma":             suggest_float(0.0, 2.0),
    "min_child_weight":  suggest_int(1, 20),
}
# Pruner: MedianPruner(n_startup_trials=15, n_warmup_steps=20)
# Storage: PostgreSQL (SQLite corrupts under parallel trials)
```

### Evaluation Gates (all must pass for Staging)
| Metric | Minimum | Target |
|--------|---------|--------|
| AUC-PR | > 0.80 | > 0.85 |
| Catch rate @ 2% FPR | > 70% | > 75% |
| False Positive Rate | < 2.5% | < 2% |
| KS statistic | > 0.45 | > 0.55 |
| Dollar fraud catch rate | > 74% | > 80% |
| Overfit gap | < 0.10 | < 0.05 |

**Primary metric: AUC-PR** (not AUC-ROC — misleading at <1% fraud rate).

---

## Inference API

### FastAPI Middleware Stack
```
TrustedHostMiddleware
→ RequestIDMiddleware      # X-Request-ID injection
→ LatencyLoggingMiddleware
→ AuthenticationMiddleware # Bearer token; 401 fast-fail
→ RateLimitMiddleware      # token-bucket via Redis Lua
→ TimeoutMiddleware        # hard 200ms cutoff
```

### Parallel Inference
```python
scores = await asyncio.gather(
    loop.run_in_executor(cpu_pool, predict_lgbm_rail, model, features),
    loop.run_in_executor(cpu_pool, predict_xgb, model, features),
    loop.run_in_executor(cpu_pool, predict_lstm_onnx, session, sequence),
    loop.run_in_executor(cpu_pool, predict_ae, ae_model, features),
)
# Wall time = LSTM ~6ms (ONNX), not sum of all
```

### Redis Failure: Fail-Open
```python
try:
    async with asyncio.timeout(0.010):
        features = await redis_store.fetch(...)
        return features, "HIGH"
except (RedisError, TimeoutError):
    return FeatureDefaults.zero_velocity(), "LOW"   # confidence=LOW in response
```

### Response Schema
```json
{
  "transaction_id": "...",
  "decision": "BLOCK",
  "risk_score": 0.847,
  "risk_score_int": 847,
  "model_scores": {"lightgbm": 0.82, "xgboost": 0.79, "lstm": 0.91, "autoencoder": 0.65},
  "rules_triggered": [{"rule_id": "AGT_001", "severity": "HARD_BLOCK"}],
  "top_reasons": [
    {"feature": "agent_txn_count_1h", "shap_value": 0.31, "direction": "increases_risk"},
    {"feature": "session_duration_seconds", "shap_value": 0.28, "direction": "increases_risk"}
  ],
  "agent_risk_score": 0.73,
  "confidence": "HIGH",
  "latency_ms": 42.3,
  "model_version": "2.1.0"
}
```

---

## PostgreSQL Schema (5 Tables)

```sql
transactions           -- raw records + decision + confirmed fraud outcome
user_profiles          -- daily behavioral baselines
merchant_profiles      -- daily fraud rates + risk tier
blocklists             -- card/merchant/agent/device/IP deny-lists + revocation
model_decisions        -- audit log: ALL scoring with model scores, SHAP, latency

-- Critical indexes
idx_txn_user_id_ts     ON transactions (user_id, transaction_timestamp DESC)
idx_txn_card_hash_ts   ON transactions (card_number_hash, transaction_timestamp DESC)
idx_bl_entity          ON blocklists (entity_value) WHERE entity_type IN (...)
idx_md_txn_id          ON model_decisions (transaction_id)

-- model_decisions INSERT via FastAPI BackgroundTask (fire-and-forget)
```

---

## MLOps

### MLflow Per-Run Logging
```python
mlflow.log_params({
    "model_type", "rail", "training_window_days",
    "feature_set_version", "label_definition",
    "n_estimators", "learning_rate", "scale_pos_weight",
    "train_positive_count", "imbalance_ratio"
})
mlflow.log_metrics({
    "val_auc_pr",                  # PRIMARY
    "val_fraud_catch_rate",
    "val_false_positive_rate",
    "val_fraud_amount_caught_pct", # dollar-weighted
    "val_ks_statistic",
    "operating_threshold",
    "val_brier_score",
    "val_ece",
    "overfit_gap",
})
```

### Model Registry Workflow
```
None → Staging (auto gates) → Shadow 7d → Production (dual approval: ML Lead + Risk Officer)
                                                    ↓ superseded
                                               Archived (keep 3 minimum)
```

### Drift Monitoring
| Tier | Features | Frequency | Alert PSI |
|------|---------|-----------|-----------|
| 1 | amount, velocity_1h, MCC | Every 6h | > 0.15 |
| 2 | merchant_age, ip_risk | Daily | > 0.20 |
| 3 | account_tenure | Weekly | > 0.25 |
| Score | fraud_score output | Every 1h | > 0.10 |

### Retraining Triggers
| Priority | Trigger | Timeline |
|----------|---------|----------|
| P0 | Catch rate drops >10pp in 24h | Retrain within 4h |
| P1 | Score PSI > 0.25 OR catch rate drops >5pp WoW | Within 24h |
| P2 | ≥2 Tier-1 features PSI > 0.20 | Next scheduled window |
| P3 | Weekly (7 days since last) | Weekly rolling |

**Agent-level model retrains: daily** (agent patterns shift fast).

---

## Compliance

### PCI-DSS Hard Rules
- No raw PAN anywhere (features, logs, Redis, MLflow artifacts)
- No CVV/CVV2 stored after authorization
- Audit logs: WORM storage, India region
- AES-256 at rest, TLS 1.2+ in transit

### RBI Compliance
- Model risk policy + FRMC quarterly review
- 8-year retention: transactions + audit decisions (PMLA)
- 3-year SHAP retention (customer dispute window)
- Data localisation: compute + storage in India
- Fraud >₹1 lakh → report per RBI timeline
- Customer right to explanation within 1 business day

### AEPS / Aadhaar Compliance
- **NEVER store raw biometric data** — Aadhaar Act prohibition
- Biometric features = quality metadata only (match score, attempt count, session duration)
- No Aadhaar number storage — use `sha256(aadhaar + org_salt)` as key

### SHAP Per-Prediction Audit (Async)
```python
# In-path: TreeSHAP on GBM <2ms
top_reasons = sorted(zip(feature_names, shap_values), key=lambda x: abs(x[1]))[:5]

# Post-response: store asynchronously (does not block)
asyncio.ensure_future(explanation_store.write(txn_id, {
    "top_risk_factors": top_reasons,
    "all_shap_values": shap_values.tolist(),
    "base_fraud_probability": explainer.expected_value,
    "model_version": MODEL_VERSION,
    "feature_set_version": FEATURE_SET_VERSION,
}))
```

---

## Docker Services

```yaml
api:        FastAPI (uvloop+httptools, scale via replicas)
redis:      Redis 7.2 alpine (maxmemory=2GB, allkeys-lru, no persistence)
postgres:   PostgreSQL 16 (shared_buffers=1GB)
mlflow:     v2.15 (PostgreSQL backend, S3 artifacts)
prometheus: v2.53 (15-day retention)
grafana:    v11 (3 dashboards: Executive, Model Health, Operational+Agent)
```

**Phase 2 (kafka profile):** Kafka 7.7 KRaft, 24 partitions, `user_id` partition key.

---

## Tech Stack

| Layer | Library |
|-------|---------|
| Data | polars, pandas |
| GBM | lightgbm, xgboost, catboost |
| Sequence | PyTorch → onnxruntime |
| Graph | torch-geometric (GraphSAGE) |
| HPO | optuna (TPE + MedianPruner) |
| Explainability | shap (TreeSHAP) |
| Serving | fastapi, uvicorn[uvloop,httptools] |
| Feature store | redis[asyncio] 4.x |
| DB | asyncpg |
| Tracking | mlflow 2.15 |
| Drift | evidently |
| Containers | docker, docker-compose |

---

## Implementation Order (20 Steps)

**Phase A: Foundation**
1. `pyproject.toml` + `requirements.txt` — all deps incl. torch-geometric
2. `src/data/schema.py` — Pydantic v2 TransactionRecord (multi-rail)
3. `src/data/generator.py` — synthetic data per rail
4. `src/data/loader.py` + `cleaner.py` — multi-source ingestion

**Phase B: Feature Store**
5a. `src/features/store.py` + `velocity.py` — Redis 3-tier store + 14-window velocity sliding windows (customer + agent + device + beneficiary keys; one PIPELINE call per entity type)
5b. `src/features/cross_entity.py` — cross-entity pair features in Redis batch: `card:{id}:agent:{id}:pair_risk`, `device:{id}:aadhaar:{id}:pair_risk`; nightly batch compute + daily TTL refresh
5c. `src/features/enrichment.py` — external enrichment: MaxMind IP risk (Redis cache TTL=6h, pre-warm top-1000 IPs on startup), GST API merchant lookup (TTL=24h), optional CIBIL bureau ping (TTL=12h)
6. `src/features/engineering.py` — master feature pipeline
7. `src/features/upi.py` + `aeps.py` + `dmt.py` — rail features
8. `src/features/agent.py` + `device.py` + `beneficiary.py` — iServeU entity features

**Phase C: Models**
9. `configs/fraud_rules.yaml` + `src/models/rules_engine.py`
10. Per-rail LightGBM: `lightgbm_upi.py`, `lightgbm_aeps.py`, `lightgbm_dmt.py`, `lightgbm_cards.py`
11. `src/models/lstm_model.py` → ONNX export
12. `src/models/aeps_biometric_ae.py` + `autoencoder.py` + `dmt_mule_detector.py`
13. `src/models/agent_risk_model.py`

**Phase D: Training**
14. `src/training/splitter.py` + `trainer.py` + MLflow
15. `src/training/optimizer.py` — Optuna HPO
16. `src/models/ensemble.py` + `src/inference/calibrator.py`

**Phase E: Serving**
17. `api/` — FastAPI multi-rail, 7-layer middleware, SHAP async
18. `src/cross_rail/risk_store.py` + `propagator.py`

**Phase F: Intelligence + Ops**
19. `src/models/fraud_ring_gnn.py` — GraphSAGE async
20. `src/monitoring/` + `infra/docker/` + agent monitoring + Kafka Phase 2

---

## Monitoring SLAs

| KPI | Target | Alert |
|-----|--------|-------|
| Fraud Catch Rate | ≥ 75% | < 70% → P1 |
| False Positive Rate | ≤ 2% | > 2.5% → P2 |
| Fraud Amount Caught | ≥ 80% ₹ value | < 74% → P1 |
| P95 Latency | < 100ms | > 100ms → P1 |
| Model Availability | ≥ 99.9% | < 99.9% → P2 |
| Score PSI | < 0.10 | > 0.20 → retrain |
| Agent BLOCK Rate | baseline ± 20% | spike → P1 alert |

---

## Verification Checklist

```bash
# Generate synthetic data
python -m fraud_detection.src.data.generator --n_transactions 1000000 --fraud_rate 0.003

# Validate feature pipeline (training-serving skew check)
python -m fraud_detection.src.features.engineering --validate_skew

# Train all models
python -m fraud_detection.src.training.trainer --config configs/model_config.yaml

# Check metrics gates
python -m fraud_detection.src.training.evaluator --check_gates

# Start full stack
docker-compose up -d

# Score a transaction
curl -X POST http://localhost:8000/v1/transaction/score \
  -H "Authorization: Bearer dev_key_1" \
  -H "Content-Type: application/json" \
  -d '{"transaction_id":"test_001","rail":"upi","amount_inr":"500.00",...}'

# Load test (P95 < 100ms at 100 req/s)
k6 run tests/load/fraud_scoring.js
```
