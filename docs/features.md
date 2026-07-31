# Feature Catalog — 466 Features, 9 Layers

> Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Training Guide](training.md)

---

## Layer Summary

| Layer | Count | Source | Latency | Description |
|-------|-------|--------|---------|-------------|
| 1 — Transaction-level | ~20 | Request payload | 0ms | Amount, time, MCC, auth signals |
| 2 — Velocity (14 windows) | ~140 | Tier 1 Redis ZSET | ~8ms | Count, sum, HLL uniques per window |
| 3 — Behavioral | ~30 | Tier 2 Redis profile | ~5ms | Z-score, account age, days-since-last |
| 4 — Geolocation | ~15 | Tier 2 Redis + compute | ~1ms | Haversine distance, speed, border |
| 5 — Network / graph | ~40 | Tier 2 Redis | ~5ms | Merchant/BIN/device fraud rates |
| 6 — Rail-specific | ~60 | Request + Tier 2 | 0ms | UPI · AEPS · DMT · Cards patterns |
| 7 — Entity | ~40 | Tier 2 Redis | ~5ms | BC agent + device + beneficiary |
| 8 — Cross-entity pairs | ~80 | Tier 2 Redis pair keys | ~3ms | Card×Agent, Device×Aadhaar, Agent×Bene |
| 9 — External enrichment | ~30 | MaxMind + GST API cache | ~0ms* | IP risk, VPN flag, GST status |
| **Total** | **~466** | | **~24ms** | |

\* Cache hit. Cold miss: 15–20ms (MaxMind REST). Pre-warm top-1000 IPs at startup.

---

## Layer 1 — Transaction-Level Features

Computed directly from the request payload. Zero Redis calls.

| Feature | Type | Description |
|---------|------|-------------|
| `amount_inr` | float | Raw amount in INR |
| `amount_log` | float | `log1p(amount_inr)` — normalises skew |
| `hour_of_day` | float | IST hour (UTC+5 approximate) |
| `day_of_week` | float | 0=Mon, 6=Sun |
| `is_weekend` | 0/1 | day_of_week ≥ 5 |
| `is_odd_hours` | 0/1 | IST hour < 6 OR ≥ 23 |
| `is_month_end` | 0/1 | Day ≥ 28 (salary/settlement pressure) |
| `is_salary_day` | 0/1 | Day in {1,2,3,28,29,30,31} |
| `rail_encoded` | int | UPI=0, AEPS=1, DMT=2, Cards=3 |
| `channel_encoded` | int | Categorical encoding of channel |
| `is_cross_border` | 0/1 | merchant_country ≠ "IN" |
| `mcc_risk_tier` | 0/1/2 | 0=low, 1=med, 2=high (static lookup) |
| `cvv_result_encoded` | int | match=0, not_provided=1, no_match=2 |
| `cvv_mismatch_flag` | 0/1 | cvv_result = "no_match" |
| `three_ds_encoded` | int | authenticated=0, not_attempted=1, not_auth=2 |
| `three_ds_absent` | 0/1 | No 3DS on ecommerce transaction |
| `card_type_encoded` | int | debit/credit/prepaid/corporate/rupay |
| `is_prepaid` | 0/1 | Prepaid card (higher CNP risk) |
| `amount_round_1k` | 0/1 | amount % 1000 == 0 |
| `amount_round_10k` | 0/1 | amount % 10000 == 0 |
| `amount_cents_pattern` | 0/1 | Whole number amount (no paise) |

Code: [`src/features/engineering.py:compute_base_features`](../src/features/engineering.py)

---

## Layer 2 — Velocity (14 Windows × 3 Entities × ~3 metrics)

**Windows:** `30s · 1m · 5m · 15m · 30m · 1h · 2h · 4h · 8h · 12h · 24h · 48h · 7d · 30d`

**Entities:** card · user · agent

**Metrics per window per entity:**
- `{entity}_txn_count_{window}` — transaction count from ZSET ZRANGEBYSCORE
- `{entity}_amount_sum_{window}` — sum of amounts from ZSET members (encoded as `{epoch_ms}:{amount_cents}`)
- `{entity}_unique_{others}_{window}` — HyperLogLog unique count (6 windows only: 1h, 4h, 24h, 48h, 7d, 30d)

**Example features:**
```
card_txn_count_1m          user_txn_count_1h         agent_txn_count_30m
card_txn_count_30s         user_amount_sum_24h        agent_unique_customers_1h
card_amount_sum_1h         user_unique_merchants_24h  agent_txn_count_24h
```

**HyperLogLog design:** ~1.5% error, 12KB fixed memory vs. MB for exact sets. Acceptable for velocity features; errors don't materially affect model decisions.

Code: [`src/features/velocity.py`](../src/features/velocity.py) · [`src/features/store.py`](../src/features/store.py)

---

## Layer 3 — Behavioral Features

User behavioral baselines computed daily (batch) → stored in Tier 2 Redis profile.

| Feature | Description |
|---------|-------------|
| `user_amount_avg_30d` | Rolling 30-day average transaction amount |
| `user_amount_std_30d` | Rolling 30-day standard deviation |
| `user_amount_z_score` | `(current_amount - avg_30d) / std_30d` — anomaly in amount magnitude |
| `user_account_age_days` | Days since account creation |
| `user_is_cold_start` | < 10 lifetime transactions |
| `user_days_since_last_txn` | Time gap since previous transaction |
| `user_amount_ratio` | `current_amount / avg_30d` — relative size |
| `user_txn_count_30d` | Total transactions in 30 days |
| `agent_biometric_success_rate` | Successful auth / total auth attempts (lifetime) |
| `agent_chargeback_rate_30d` | Chargeback count / txn count — 30 days |
| `device_unique_cards_24h` | Cards seen on this device in 24h |
| `beneficiary_n_senders_24h` | Distinct senders to this beneficiary — mule signal |
| `beneficiary_withdrawal_speed_mins` | Time from receive to withdrawal (mule pattern) |

Code: [`src/features/behavioral.py`](../src/features/behavioral.py)

---

## Layer 4 — Geolocation Features

| Feature | Description |
|---------|-------------|
| `distance_from_home_km` | Haversine distance from registered home location |
| `distance_from_last_txn_km` | Distance from previous transaction point |
| `txn_implied_speed_kmh` | `distance_from_last_txn / time_since_last_txn` |
| `impossible_travel_flag` | Speed > 900 km/h AND time gap > 5min |
| `cross_border_flag` | merchant_country ≠ "IN" |
| `district_mismatch` | Transaction district ≠ customer home district |
| `agent_customer_district_mismatch` | BC agent district ≠ customer district |

**Impossible travel threshold: 900 km/h.** Commercial flight ~850 km/h. Anything above indicates card cloning / stolen credentials, not a person who actually travelled.

Code: [`src/features/geolocation.py`](../src/features/geolocation.py)

---

## Layer 5 — Network / Graph Features (Batch-Precomputed)

> **Critical:** These are NEVER computed live. Batch job runs daily with 45-day label maturity offset to prevent label leakage.

| Feature | Description |
|---------|-------------|
| `merchant_fraud_rate_30d` | Chargeback rate on this merchant — 30 days |
| `merchant_txn_count_30d` | Transaction volume on merchant |
| `merchant_is_new` | Merchant onboarded < 30 days |
| `merchant_chargeback_count_30d` | Raw chargeback count |
| `bin_fraud_rate_30d` | BIN-level fraud rate — industry-wide |
| `bin_is_under_attack` | BIN attack flag (spike detection) |
| `device_unique_agents_7d` | Agents using this micro-ATM device — cloning signal |
| `device_unique_locations_24h` | Geographic spread of device — theft/clone signal |

Code: [`src/features/engineering.py:compute_network_features`](../src/features/engineering.py)

---

## Layer 6 — Rail-Specific Features

### UPI

| Feature | Description |
|---------|-------------|
| `upi_is_collect` | Push=0, Collect=1 (collect = payee initiates, higher-risk) |
| `consent_to_txn_secs` | Seconds from consent timestamp to transaction — < 2s = suspicious |
| `vpa_receiver_age_days` | Days since VPA registered |
| `vpa_receiver_is_new` | VPA < 7 days old |
| `upi_app_risk_score` | App risk tier (screen-share-prone apps higher) |
| `vpa_receiver_txn_count_7d` | Incoming transaction velocity on receiver VPA |

Code: [`src/features/upi.py`](../src/features/upi.py)

### AEPS

> **Security constraint:** Raw biometric data NEVER stored or processed. Aadhaar Act §29. Features use UIDAI-returned quality metadata only.

| Feature | Description |
|---------|-------------|
| `biometric_quality_score` | UIDAI match score 0–100 (quality, not raw biometric) |
| `biometric_attempt_count` | Auth attempts this session |
| `session_duration_seconds` | Wall-clock session length |
| `aeps_ghost_txn_flag` | `session < 10s AND quality == 100 AND attempts == 1` |
| `biometric_quality_variance` | Unusual quality = canned template replay |
| `agent_biometric_success_rate` | Agent-level success rate (too high = suspicious) |

Ghost transaction detection: `aeps_ghost_txn_flag=1` → `HARD_BLOCK` in rules engine. Real humans: 30–90s session, ~2 attempts, ~85% success rate.

Code: [`src/features/aeps.py`](../src/features/aeps.py)

### DMT

| Feature | Description |
|---------|-------------|
| `dmt_structuring_flag` | Amount ₹97,000–₹99,500 — just under ₹1L reporting threshold |
| `amount_round_flag` | Whole-rupee amounts (machine-generated pattern) |
| `beneficiary_is_new` | First transfer to this beneficiary |
| `cascading_depth` | Layers A→B→C in same session (money layering) |
| `dmt_mule_score` | Composite score: n_senders + withdrawal_speed + round_amounts |

Code: [`src/features/dmt.py`](../src/features/dmt.py)

### Cards

From Layers 1 and 5: `cvv_mismatch_flag`, `three_ds_absent`, `bin_fraud_rate_30d`, `bin_is_under_attack`, `card_txn_count_*`, `amount_z_score`.

---

## Layer 7 — Entity Features (iServeU BC Agent Layer)

### BC Agent Risk

| Feature | Description |
|---------|-------------|
| `agent_txn_count_1h` | Throughput — >30/h triggers SOFT_BLOCK rule |
| `agent_unique_customers_1h` | Distinct customers in 1h — probing signal |
| `agent_uniform_amount_flag` | All transactions same amount — automation |
| `agent_geographic_spread_km` | Distance range of served customers — should be small village |
| `agent_district_mismatch` | Agent district ≠ customer district |
| `agent_perfect_success_rate` | Biometric success = 100% always — suspicious |
| `agent_days_since_onboarding` | New agents are higher risk |
| `agent_high_throughput_1h` | Binary flag: count > 30 |

Code: [`src/features/agent.py`](../src/features/agent.py)

### Device Risk (Micro-ATM)

| Feature | Description |
|---------|-------------|
| `device_multi_agent_flag` | >1 agent using this device in 7d — cloning/shared device |
| `device_multi_location_flag` | >2 locations in 24h — physical cloning |
| `device_firmware_old` | Known-vulnerable firmware version |
| `device_registered_agent_match` | Device registered to this specific agent |

Code: [`src/features/device.py`](../src/features/device.py)

---

## Layer 8 — Cross-Entity Pair Features

Pair features capture relationship risk between two entities. Computed nightly (NOT in hot path).

**Key pairs:**

| Key Pattern | Description |
|-------------|-------------|
| `card:{id}:agent:{id}:pair_risk` | Card×Agent combination risk |
| `device:{id}:aadhaar:{id}:pair_risk` | Device×Customer combination |
| `agent:{id}:bene:{id}:pair_risk` | Agent×Beneficiary combination (DMT mule) |

**Features per pair:** `pair_txn_count`, `pair_fraud_count`, `pair_risk_score`

TTL: 25h (refreshed nightly). If pair not seen in Redis, assume zero risk.

Code: [`src/features/cross_entity.py`](../src/features/cross_entity.py)

---

## Layer 9 — External Enrichment

| Feature | Source | TTL | Description |
|---------|--------|-----|-------------|
| `ip_is_vpn` | MaxMind GeoIP2 | 6h Redis | VPN/proxy flag |
| `ip_risk_score` | MaxMind | 6h Redis | IP reputation score 0–1 |
| `ip_country` | MaxMind | 6h Redis | Detected country |
| `ip_is_tor` | MaxMind | 6h Redis | Tor exit node |
| `ip_hosting` | MaxMind | 6h Redis | Datacenter/hosting IP |
| `gst_is_valid` | GST API | 24h Redis | Merchant GST status |

**MaxMind caching strategy:** Cold REST call = 15–20ms → must cache. Pre-warm top-1000 IPs at startup. TTL=6h balances freshness vs. cold-miss latency.

Code: [`src/features/enrichment.py`](../src/features/enrichment.py)

---

## Feature Selection — Step 0

Before Optuna HPO, run quick feature selection to prune:

1. Train 50-estimator LightGBM on full 466-feature set
2. Drop features with zero importance
3. Drop features with pairwise Pearson correlation > 0.95 (keep one)
4. Log pruned set as MLflow artifact
5. Run Optuna HPO on pruned set (typically ~300–350 features)

**Result:** 2–3× faster HPO with equal or better AUC-PR (removes noise). Code: [`src/training/optimizer.py:select_features`](../src/training/optimizer.py)

---

## Training-Serving Parity (4 Invariants)

| Risk | Prevention |
|------|-----------|
| Label leakage via velocity | Point-in-time joins only; Tier 1 features pre-materialised as-of txn timestamp |
| Label maturity | Exclude last 14 days from training; 45-day offset for fraud-rate batch features |
| Cold-start divergence | Shared `FeatureDefaults.zero_velocity()` constants used in both train and online paths |
| Amount/time duplication | `_compute_amount_patterns()` and `_compute_time_features()` shared helpers in `engineering.py` — single source of truth for both `build_features_online` and `build_features_offline` |

---

*Next: [Model Reference](models.md) · [Training Guide](training.md)*
