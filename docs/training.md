# Training Guide

> Back to [README](../README.md) · See also: [Feature Catalog](features.md) · [Model Reference](models.md) · [Data Sources](data.md)

---

## Pipeline Overview

```
Raw data (4 sources)
      │
      ▼
  Cleaner          dedup · timezone norm · label maturity filter
      │
      ▼
  Temporal split   purge 14d + embargo 14d (NEVER random)
      │
      ├── Train set ──────────────────────────────────────────────┐
      │                                                           │
      │   Step 0: Feature selection (50-estimator quick LGB)      │
      │      └─→ prune zero-importance + high-correlation          │
      │                                                           │
      │   Step 1: LightGBM — Optuna HPO (n_trials, TPE+Pruner)   │
      │   Step 2: XGBoost — default params, JSON save             │
      │   Step 3: CatBoost — default params, .cbm save            │
      │   Step 4: LSTM — PyTorch train → ONNX export              │
      │   Step 5: Autoencoder — legit-only train + calibrate       │
      │   Step 6: IsolationForest — fit on 14-feature subset      │
      │                                                           │
      │   Step 7: Val-set meta-stacking                           │
      │      └─→ L2 preds on val set → meta-learner train (50%)   │
      │      └─→ Isotonic calibration on remaining 50% of val     │
      │                                                           │
      └── Val set → evaluation gates ────────────────────────────┘
                         │
                         ▼  (all gates pass)
                  MLflow Model Registry: STAGING
                         │
                         ▼  (7d shadow)
                  MLflow Model Registry: PRODUCTION
```

---

## Temporal Split — NEVER Random

Random splits for fraud data leak velocity features. Velocity window of 24h means a training-set transaction can leak into a test-set transaction that happened 12h later.

```
Timeline: ──────────────────────────────────────────────────────────────────▶
           │       Train (70%)       │  14d  │  Val (15%)  │  14d  │ Test(15%) │
           └─────────────────────────┘ Purge └─────────────┘ Embargo└──────────┘
```

**Purge gap (14 days):** Removed between train and validation. Prevents velocity features computed in training window from leaking into validation labels.

**Embargo gap (14 days):** Removed between validation and test. Same protection for final evaluation.

**Label maturity filter:** Exclude last 14 days of training data — chargebacks arrive late (banks take up to 45 days to confirm). Labels not yet mature have high mislabelling risk.

Code: [`src/training/splitter.py`](../src/training/splitter.py)

---

## Feature Selection — Step 0

Runs before Optuna HPO. Reduces search space 2–3× with no AUC-PR degradation.

```python
# 1. Train fast 50-estimator LGB on full feature set
quick_lgb = LGBMClassifier(n_estimators=50, n_jobs=-1).fit(X_train, y_train)

# 2. Drop zero-importance features
non_zero = [f for f, imp in zip(feature_names, quick_lgb.feature_importances_) if imp > 0]

# 3. Drop high-correlation features (|Pearson| > 0.95, keep one per cluster)
corr_matrix = pd.DataFrame(X_train[:, non_zero_idx]).corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr = [col for col in upper.columns if any(upper[col] > 0.95)]
selected = [f for f in non_zero if f not in high_corr]

# 4. Log to MLflow
mlflow.log_artifact("selected_features.json")
```

Code: [`src/training/optimizer.py:select_features`](../src/training/optimizer.py)

---

## Optuna HPO

100 trials per model. TPE sampler + MedianPruner for early stopping of bad trials.

### Search Space (LightGBM)

```python
{
    "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
    "max_depth": trial.suggest_int("max_depth", 3, 9),
    "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
    "num_leaves": trial.suggest_int("num_leaves", 31, 255),
    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
    "scale_pos_weight": trial.suggest_float("scale_pos_weight", 10.0, 200.0),
    "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
    "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
}
```

**`scale_pos_weight` is NOT fixed to the imbalance ratio.** Optimal value depends on cost asymmetry: blocking a legitimate transaction costs differently than missing a fraud. Optuna finds the optimal value empirically via AUC-PR on the validation set.

### Pruner Configuration

```python
MedianPruner(n_startup_trials=15, n_warmup_steps=20)
```

Trials below median at warmup step get pruned early. Saves ~40% compute on bad trials.

### Storage

PostgreSQL backend (not SQLite — concurrent Optuna trials corrupt SQLite's WAL).

```
postgresql://fraud:${POSTGRES_PASSWORD}@postgres/fraud_detection
```

### Emergency Retrain

Set `n_trials=50` and `warm_start=True` from prior study. TPE uses prior study results to focus on promising regions. Cuts HPO time ~60%.

Code: [`src/training/optimizer.py`](../src/training/optimizer.py)

---

## Evaluation Metrics

**Primary metric: AUC-PR (not AUC-ROC)**

At 0.3% fraud rate, a model predicting all-legitimate achieves AUC-ROC ≈ 0.97. AUC-PR exposes this — random classifier AUC-PR = base rate (0.003). PR curve directly answers the business question: for every N transactions we flag, how many are real fraud?

### Staging Gates (all must pass)

| Metric | Gate | Target |
|--------|------|--------|
| `val_auc_pr` | > 0.80 | > 0.85 |
| `val_fraud_catch_rate` @ 2% FPR | > 70% | > 75% |
| `val_false_positive_rate` | < 2.5% | < 2% |
| `overfit_gap` (train − val AUC-PR) | < 0.10 | < 0.05 |
| `val_ks_statistic` | > 0.45 | > 0.55 |
| `val_dollar_fraud_catch_pct` | > 74% | > 80% |

### What Gets Logged to MLflow

```python
# Parameters
mlflow.log_params({
    "model_type", "rail", "training_window_days",
    "training_start_date", "feature_set_version",    # critical for reproducibility
    "label_definition", "n_estimators", "learning_rate",
    "scale_pos_weight", "train_positive_count", "imbalance_ratio",
})

# Metrics
mlflow.log_metrics({
    "val_auc_pr",              # primary
    "val_fraud_catch_rate",
    "val_false_positive_rate",
    "val_fraud_amount_caught_pct",
    "val_ks_statistic",
    "val_brier_score",         # calibration quality
    "operating_threshold",     # tuned post-training
    "overfit_gap",
})

# Artifacts
mlflow.log_artifact("selected_features.json")
mlflow.log_artifact("geographic_fairness.csv")  # required pre-production
```

Code: [`src/training/evaluator.py`](../src/training/evaluator.py)

---

## Class Imbalance Strategy

Fraud rate varies by rail (0.3% synthetic → 3.5% IEEE-CIS). Strategy by priority:

1. **`scale_pos_weight` via Optuna** — primary, free, no data manipulation
2. **Threshold tuning** — move decision threshold off 0.5 post-training
3. **SMOTE** — only if training set < 100K samples AND features are continuous only

Never use random oversampling / undersampling as primary strategy — destroys temporal patterns.

---

## Geographic Fairness Analysis

Required before every Production promotion and monthly in production.

```bash
python -m fraud_detection.src.training.evaluator --fairness-report \
  --by-state IN-MH,IN-DL,IN-KA,IN-TN,IN-WB,IN-GJ,IN-UP,IN-RJ
```

Flag: any state FPR > 2× national average. Output logged to MLflow artifact `geographic_fairness.csv`.

**Why:** Skewed agent/customer density across states can create disparate false positive rates. RBI expects evidence of geographic non-discrimination.

---

## Retraining Triggers

| Priority | Trigger | Action | Timeline |
|----------|---------|--------|----------|
| P0 | Catch rate drops > 10pp in 24h | Emergency retrain + deploy | 4 hours |
| P1 | Score PSI > 0.25 OR catch rate drops > 5pp WoW | Retrain | 24 hours |
| P2 | ≥ 2 Tier-1 features PSI > 0.20 | Schedule retrain | Next window |
| P3 | Weekly scheduled | Rolling window retrain | 7 days |

**Training window:** 90-day rolling. Exclude last 14 days (label lag). Exclude first 14 days after each model promotion (transition artefact).

---

## Rollback Procedure

Automated rollback triggers: catch rate drop > 10pp post-deploy, P95 latency > 150ms, error rate > 0.1%.

Manual rollback (< 5 minutes):
```bash
# 1. Switch Model Registry alias to previous version
mlflow models set-alias --model-name fraud_lgbm_upi --alias production --version <prev>

# 2. Reload models via API without restart
curl -X POST http://localhost:8000/admin/reload-models \
  -H "Authorization: Bearer ${ADMIN_KEY}"

# 3. Verify
curl http://localhost:8000/health/ready
```

Keep minimum 3 archived versions at all times.

---

*Next: [API Reference](api-reference.md) · [Model Reference](models.md)*
