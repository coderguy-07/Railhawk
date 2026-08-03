# Model Reference

> Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Training Guide](training.md) · [Feature Catalog](features.md)

---

## Overview

The system uses a 3-layer ensemble. Each layer has a defined role and failure mode.

| Layer | Models | Mandatory | Latency | Role |
|-------|--------|-----------|---------|------|
| L1 — Rules | YAML rules engine | ✓ | < 1ms | Hard-coded domain rules; HARD_BLOCK exits early |
| L2 — Feature models | LightGBM · XGBoost · CatBoost · LSTM · Autoencoder · IsolationForest | LGB + LSTM + AE | ~6ms (wall-clock = slowest branch) | Per-rail fraud patterns; diverse signal types |
| L3 — Meta-learner | LR stacking + Isotonic calibration | ✓ | < 2ms | Combine L2 signals; calibrate probability |

**Mandatory vs Optional L2 models**

`is_ready()` requires LGB + LSTM + AE + MetaLearner + Rules. XGBoost, CatBoost, IsolationForest are optional — absent models fall back to the nearest mandatory score (xgb/catboost → lgbm_score; isoforest → ae_score). These fallbacks are distribution mismatches vs the meta-learner's training distribution. Run all 7 training phases (`fraud-train`) for full accuracy.

---

## Ensemble Diversity — Why 6 Models

Six models exist because no single model fails the same way.

| Model | Failure mode it covers |
|-------|----------------------|
| LightGBM | Baseline tabular fraud; leaf-wise splits capture asymmetric distributions |
| XGBoost | Cases where LGB under-regularises; level-wise growth finds different splits |
| CatBoost | Categorical-heavy patterns (rail/channel/MCC) that GBMs encode crudely |
| LSTM | Sequential patterns across transactions; GBMs see each in isolation |
| Autoencoder | Zero-day fraud with no training labels — high reconstruction error = novel behaviour |
| IsolationForest | Outlier detection via partition depth; complementary to AE's distance-based approach |

**Why diversity matters at the meta-learner level.** When XGB + CB + IsoForest all score high while LGB is borderline, the LR meta-learner learns to treat inter-model disagreement itself as a fraud signal. With only 3 mandatory models, that disagreement signal disappears — the models are too similar in failure mode.

**Fallback behaviour when optionals absent.** Missing optional models are replaced with the nearest mandatory model's score:
- `xgb_score` absent → `lgbm_score` echoed in the meta-learner input
- `catboost_score` absent → `lgbm_score` echoed
- `isoforest_score` absent → `ae_score` echoed

These echoed values are **distribution mismatches vs the meta-learner's training distribution** — the LR was trained on genuine XGB/CB/IF predictions, not duplicated LGB/AE values. Result: slightly less calibrated output (lower precision at high-threshold operation). For best accuracy, run all 7 training phases (`fraud-train`).

---

## Layer 1 — Rules Engine

YAML-driven. Reloaded on `SIGHUP` (zero-downtime hotpatch). No redeploy required.

### Rule Structure

```yaml
rules:
  - id: aeps_ghost_txn
    enabled: true
    condition:
      type: composite
      logic: AND
      sub_conditions:
        - {field: session_duration_seconds, operator: lt, threshold: 10}
        - {field: biometric_quality_score, operator: eq, threshold: 100.0}
        - {field: biometric_attempt_count, operator: eq, threshold: 1}
    action: HARD_BLOCK
    reason_code: AEPS_001
```

### Action Types

| Action | Behaviour |
|--------|-----------|
| `HARD_BLOCK` | Return immediately with `risk_score=1000`. Skip all ML. |
| `SOFT_BLOCK` | Continue to ML; floor result to REVIEW even if ML says ALLOW. |

### Active Rules

| Rule ID | Rail | Action | Signal |
|---------|------|--------|--------|
| `aeps_ghost_txn` | AEPS | HARD_BLOCK | session < 10s + quality=100 + attempt=1 |
| `aeps_agent_high_throughput` | AEPS | SOFT_BLOCK | agent_txn_count_1h > 30 |
| `velocity_card_per_minute` | Cards | HARD_BLOCK | card_txn_count_1m > 5 |
| `velocity_card_per_30s` | Cards | HARD_BLOCK | card_txn_count_30s > 2 |
| `impossible_travel` | All | SOFT_BLOCK | implied_speed > 900 km/h AND gap > 5min |
| `cross_rail_blocked_user` | All | HARD_BLOCK | cross_rail_risk = HIGH |
| `dmt_structuring` | DMT | SOFT_BLOCK | amount ₹97K–₹99.5K |
| `device_multi_agent` | AEPS | SOFT_BLOCK | device used by >1 agent in 7d |
| `upi_new_vpa_high_amount` | UPI | SOFT_BLOCK | vpa_age < 7d AND amount > ₹10K |
| `card_cvv_mismatch_high_amount` | Cards | HARD_BLOCK | cvv=no_match AND amount > ₹5K |
| `card_no_3ds_ecommerce` | Cards | SOFT_BLOCK | 3DS absent on ecommerce channel |

Config: [`configs/fraud_rules.yaml`](../configs/fraud_rules.yaml) · Code: [`src/models/rules_engine.py`](../src/models/rules_engine.py)

---

## Layer 2a — LightGBM (Per-Rail)

Primary tabular model. One instance per rail — fraud patterns differ significantly.

### Architecture

```
Input: feature vector (300–466 floats, post-selection)
Model: LightGBM GBDT binary classifier
Output: P(fraud) ∈ [0, 1]
Explainability: TreeSHAP, top-5 features, ~2ms
```

### Default Hyperparameters (overridden by Optuna)

```python
{
    "objective": "binary",
    "metric": ["average_precision", "auc"],
    "boosting_type": "gbdt",
    "num_leaves": 63,           # Optuna: 31–255
    "learning_rate": 0.05,      # Optuna: 0.005–0.3 log
    "subsample": 0.8,           # Optuna: 0.5–1.0
    "colsample_bytree": 0.8,
    "min_child_samples": 20,
    "scale_pos_weight": 50,     # Optuna: 10–200 (DO NOT fix to imbalance ratio)
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
}
```

**Why `scale_pos_weight` via Optuna, not fixed to imbalance ratio:**
At 0.3% fraud rate, imbalance ratio = 333. But optimal `scale_pos_weight` depends on cost asymmetry (blocking a legit txn ≠ 333× missing a fraud). Optuna finds it via AUC-PR maximisation on hold-out.

### Per-Rail Factories

| Factory | Rail | Overrides |
|---------|------|-----------|
| `build_aeps_model()` | AEPS | `scale_pos_weight=100` (lower fraud rate, higher severity) |
| `build_upi_model()` | UPI | defaults |
| `build_dmt_model()` | DMT | defaults |
| `build_cards_model()` | Cards | defaults |

Code: [`src/models/lightgbm_model.py`](../src/models/lightgbm_model.py)

---

## Layer 2b — XGBoost (Per-Rail, Optional)

Same full feature vector as LightGBM. Complements LGB because **level-wise tree growth** finds different splits than LGB's leaf-wise strategy — especially on transactions near the decision boundary.

### Architecture

```
Input: same feature vector as LGB (300–466 floats)
Model: XGBoost binary:logistic classifier
Output: P(fraud) ∈ [0, 1]
Growth: level-wise (depth-first, unlike LGB's best-leaf-first)
```

### Default Hyperparameters

```python
{
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 50,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
}
```

### Serialisation

JSON via `model.save_model("xgboost_unified.json")`. No pickle. Immune to arbitrary code execution on load.

### Startup Behaviour

Optional. If `xgboost_unified.json` absent at startup, `registry.xgb = None` and `xgb_score` is set to `None` in `model_scores`. Meta-learner receives `lgbm_score` as fallback for the `xgb` input.

Code: [`src/models/xgboost_model.py`](../src/models/xgboost_model.py)

---

## Layer 2c — CatBoost (Per-Rail, Optional)

Complements LGB/XGB for **categorical-heavy fraud patterns**. Features like `rail`, `channel`, `mcc_code`, and `merchant_category` are treated as native categoricals — no integer encoding needed, so CatBoost avoids the label-ordering artefact that LGB/XGB introduce on these columns.

### Architecture

```
Input: same feature vector as LGB; categorical columns declared explicitly
Model: CatBoost binary classifier (symmetric trees, oblivious splits)
Output: P(fraud) ∈ [0, 1]
```

### Categorical Columns

`rail`, `channel`, `mcc_code`, `merchant_category`, `device_type`

### Default Hyperparameters

```python
{
    "iterations": 500,
    "learning_rate": 0.05,
    "depth": 6,
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "scale_pos_weight": 50,
    "l2_leaf_reg": 3.0,
}
```

### Serialisation

Native `.cbm` format (`catboost_unified.cbm`) via `model.save_model()`. No pickle.

### Startup Behaviour

Optional. If `catboost_unified.cbm` absent, `registry.catboost = None` and meta-learner receives `lgbm_score` as the `catboost` fallback input.

Code: [`src/models/catboost_model.py`](../src/models/catboost_model.py)

---

## Layer 2d — LSTM (Sequence Model)

Catches what GBM misses: **sequential fraud patterns**. Account takeover pattern: legit card suddenly does wire transfer + crypto + international in sequence. GBM sees each transaction in isolation; LSTM sees the sequence.

### Architecture

```
Input: last 20 transactions × 15 features each  →  shape (batch, 20, 15)
Layers:
  LSTM(hidden=128, num_layers=2, dropout=0.3, batch_first=True)
  Linear(128 → 1)
  Sigmoid()
Output: P(fraud) ∈ [0, 1]
```

### 15 Sequence Features

```python
SEQUENCE_FEATURES = [
    "amount_log", "hour_of_day", "day_of_week",
    "rail_encoded", "channel_encoded", "mcc_risk_tier",
    "is_cross_border", "cvv_mismatch_flag", "three_ds_absent",
    "is_odd_hours", "is_weekend", "amount_round_1k",
    "user_amount_z_score", "card_txn_count_1h", "is_prepaid",
]
```

### ONNX Export

Training in PyTorch → export to ONNX (opset 17, dynamic batch axis) → serve via ONNX Runtime.

**Speedup: 3–5× vs. raw PyTorch on CPU.** Inference: ~6ms at `inter_op_threads=1, intra_op_threads=2`.

```python
# Export
torch.onnx.export(model, dummy_input, path,
    opset_version=17,
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})

# Serve
opts = ort.SessionOptions()
opts.inter_op_num_threads = 1
opts.intra_op_num_threads = 2
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(path, sess_options=opts)
```

Code: [`src/models/lstm_model.py`](../src/models/lstm_model.py)

---

## Layer 2e — Autoencoder (Anomaly Detection)

Trained **on legitimate transactions only**. High reconstruction error = anomaly = potential fraud.

Catches **zero-day fraud patterns** not present in training labels. Score always feeds meta-learner — never used as standalone block (FPR too high as sole signal).

### Architecture

```
Encoder: 40 → 128 → 64 → 32   (BatchNorm + ReLU)
Decoder: 32 → 64 → 128 → 40   (reverse)
Loss: MSE (reconstruction)
Training: legit transactions only
```

### Anomaly Score

```
reconstruction_error = MSE(input, reconstructed_input)
threshold = 95th percentile of legit errors on calibration set
score = sigmoid((error - threshold) / threshold)   →  [0, 1]
```

### AEPS Autoencoder

Separate autoencoder trained on AEPS biometric quality metadata (9 features: quality score, attempt count, session duration, etc.). Does not touch raw biometric data.

### Security

Model loading uses `torch.load(..., weights_only=True)`. Prevents arbitrary code execution from malicious pickle payloads.

Code: [`src/models/autoencoder.py`](../src/models/autoencoder.py)

---

## Layer 2f — IsolationForest (Anomaly Detection, Optional)

Detects outliers via **random partition trees**: points isolated in fewer cuts are more anomalous. Unsupervised — no fraud labels needed. Covers outlier patterns that neither the AE (reconstruction-distance-based) nor the GBMs (boundary-based) capture well.

### Algorithm

```
1. Build n_estimators isolation trees from random feature subsets
2. For each sample: measure average path length across trees
3. Points with shorter path length = isolated faster = anomaly
4. Score normalised to [0, 1] (sklearn raw score is negative; inverted so high = fraud risk)
```

### 14 Input Features (`ISOFOREST_FEATURES`)

```python
ISOFOREST_FEATURES = [
    "amount_inr",           # raw amount
    "amount_log",           # log-scaled amount
    "hour_of_day",          # 0–23
    "day_of_week",          # 0–6
    "is_weekend",           # binary
    "is_odd_hours",         # binary (22:00–06:00)
    "is_month_end",         # binary
    "is_salary_day",        # binary (1st/7th of month)
    "rail_encoded",         # int-encoded rail type
    "amount_round_1k",      # binary: amount divisible by 1000
    "amount_round_10k",     # binary: amount divisible by 10000
    "merchant_fraud_rate_30d",  # 30-day fraud rate for merchant
    "merchant_is_new",      # binary: merchant < 30 days old
    "cross_rail_risk_level",    # 0=none, 1=elevated, 2=high
]
```

Intentionally excludes sequence data (LSTM's domain) and biometric features (AE's AEPS domain) — keeps the model focused on transaction-level outlier detection.

### ONNX Export and Serving

Trained with scikit-learn `IsolationForest`, exported via `skl2onnx` at training time, served via `onnxruntime` at inference. Avoids pickle entirely.

```
Artifacts:
  isolation_forest.onnx          — ONNX model
  isolation_forest_meta.json     — feature indices + normalization params
```

### score_single() Behaviour

```python
score = scorer.score_single(features)   # → float [0.0, 1.0]
```

Missing feature keys default to `0.0` (safe, not a hard error). If the model is not loaded (unfitted scorer), returns **`0.5`** — a conservative fail-open that lets the meta-learner apply its learned weights without a spurious outlier signal.

### Startup Behaviour

Optional. If `isolation_forest.onnx` absent at startup, `registry.isoforest = None` and the meta-learner receives `ae_score` as the `isoforest` fallback input.

Code: [`src/models/isolation_forest.py`](../src/models/isolation_forest.py)

---

## Layer 3 — Meta-Learner + Calibration

### Input Features (8)

| Feature | Source |
|---------|--------|
| `lgbm_score` | LightGBM P(fraud) |
| `xgb_score` | XGBoost P(fraud) (falls back to lgbm if absent) |
| `catboost_score` | CatBoost P(fraud) |
| `lstm_score` | LSTM-ONNX P(fraud) |
| `ae_score` | Autoencoder anomaly score |
| `isoforest_score` | IsolationForest anomaly score |
| `rules_soft_count` | Number of SOFT_BLOCK rules triggered |
| `user_is_cold_start` | 0/1 — cold-start flag (< 10 transactions) |

### Logistic Regression Stacking

```python
LR(C=1.0, penalty="l2", class_weight="balanced", solver="lbfgs")
```

**Val-set stacking:** All 6 L2 models trained on the train set. Meta-learner trained on L2 predictions over the validation set (first 50%), then calibrated on the remaining 50% of the validation set. Prevents L2→L3 leakage without requiring full K-fold re-training of all L2 models.

### Isotonic Calibration

```python
IsotonicRegression(out_of_bounds="clip")
# Fit on: held-out calibration set (separate from meta-learner training set)
```

**Why Isotonic, not Platt scaling:** Platt assumes sigmoid-shaped calibration curve (rare in practice). Isotonic is non-parametric — better for complex imbalanced distributions.

### Decision Thresholds

| Score range | Decision | Action |
|-------------|----------|--------|
| 0 – 299 | ALLOW | Transaction proceeds |
| 300 – 699 | REVIEW | Queued for manual review |
| 700 – 1000 | BLOCK | Transaction declined |

Thresholds tuned to hit FPR < 2% and catch rate > 75%. Can be adjusted per-rail without retraining.

### Serialisation

LR coefficients and isotonic thresholds saved as JSON (no pickle). Immune to arbitrary deserialization attacks.

```python
# Save
payload = {
    "lr_coef": self._lr.coef_.tolist(),
    "lr_intercept": self._lr.intercept_.tolist(),
    "iso_X_thresholds": self._calibrator.X_thresholds_.tolist(),
    "iso_y_thresholds": self._calibrator.y_thresholds_.tolist(),
}
path.write_text(json.dumps(payload))
```

Code: [`src/models/ensemble.py`](../src/models/ensemble.py)

---

## BC Agent Risk Model

Separate LightGBM trained on agent-level features only. Retrained **daily** (not weekly) because agent fraud patterns shift faster — agents adapt within hours of being flagged.

**Trigger:** Any agent BLOCK → GNN traversal → flag connected agents.

**Features:** 21 agent-specific features including throughput, geographic spread, biometric success rate, customer-to-transaction ratio. See [`src/models/agent_risk_model.py`](../src/models/agent_risk_model.py).

**Params:** Start from `_default_params()` and override for smaller dataset: `num_leaves=31`, `min_child_samples=10`, `scale_pos_weight=20`.

---

## GNN Fraud Ring Detector

Post-decision async. Not in hot path. Latency 200–500ms acceptable.

### Algorithm

GraphSAGE (inductive — handles new graph nodes without full retrain).

```
Graph nodes:  users · devices · phone numbers · BC agents · bank accounts
Graph edges:  "used same device" · "transacted with same agent" · "shared IP"
Layers:       SAGEConv × 2  (hidden=64, inductive)
Output:       ring_score ∈ [0, 1] per subgraph
Threshold:    ring_score > 0.7 → flag fraud ring
Action:       add all linked entities to blocklist
```

### Trigger & Scope

Trigger: any BLOCK decision → traverse 2-hop neighbourhood.
Weekly retrain on confirmed fraud ring labels.

Code: [`src/models/fraud_ring_gnn.py`](../src/models/fraud_ring_gnn.py)

---

## Model Registry Workflow

```
Training complete
      │
      ▼
  MLflow run logged
      │
      ▼  (all staging gates pass — see Training Guide)
  Model Registry: STAGING
      │
      ▼  (7-day shadow period, Champion/Challenger)
  Manual approval: ML Lead + Risk Officer
      │
      ▼
  Model Registry: PRODUCTION
      │
      ▼  (on supersession)
  Model Registry: ARCHIVED  (keep 3 versions minimum for rollback)
```

See [Training Guide](training.md) for staging gates and rollback procedures.

---

*Next: [Training Guide](training.md) · [Architecture](architecture.md)*
