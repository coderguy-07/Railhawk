# System Architecture

> Back to [README](../README.md) · See also: [Feature Catalog](features.md) · [Model Reference](models.md) · [Operations](operations.md)

---

## Decision Pipeline

Every transaction passes through three layers in strict order. Each layer can terminate early.

```
Transaction arrives at POST /v1/transaction/score
                │
                ▼ (feature fetch: ~24ms)
        ┌───────────────┐
        │  Feature Store │  ← Redis Tier 1 + Tier 2 in parallel PIPELINE
        │  3 tiers       │
        └───────┬───────┘
                │
                ▼ (< 1ms)
┌───────────────────────────────────────────────────────┐
│                    LAYER 1: RULES ENGINE               │
│                                                       │
│  ┌────────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │  Blocklists    │  │  Velocity    │  │  Composite│ │
│  │  O(1) SISMEMBER│  │  rules       │  │  rules    │ │
│  └────────────────┘  └──────────────┘  └───────────┘ │
│                                                       │
│  HARD_BLOCK → return 1000 (skip all ML)               │
│  SOFT_BLOCK → continue, elevate floor to REVIEW       │
│  PASS       → continue to Layer 2                     │
└───────────────────────────────────────────────────────┘
                │ PASS / SOFT_BLOCK
                │
                ▼ (asyncio.gather, wall-clock = slowest branch ~6ms ONNX)
        ┌───────┬───────┬───────┬────────────┬────────────┐
        │       │       │       │            │            │
        ▼       ▼       ▼       ▼            ▼            ▼
   ┌────────┐┌──────┐┌───────┐┌──────────┐┌──────────┐┌──────────────┐
   │LightGBM││XGBst ││CatBst ││   LSTM   ││Autoencdr ││IsolationFrst │
   │per-rail││optnal││optnal ││ ONNX RT  ││legit-only││ ONNX (optnal)│
   │  ~5ms  ││ ~5ms ││ ~5ms  ││  ~6ms    ││  ~4ms    ││    ~3ms      │
   └───┬────┘└──┬───┘└───┬───┘└────┬─────┘└────┬─────┘└──────┬───────┘
       └────────┴─────────┴─────────┴───────────┴─────────────┘
                    │ (6 float scores; optional models fall back to lgbm/ae)
                    ▼ (< 2ms)
┌───────────────────────────────────────────────────────┐
│               LAYER 3: META-LEARNER                   │
│                                                       │
│  8 inputs → LR stacking → Isotonic calibration        │
│  → risk_score 0–1000                                  │
│  → ALLOW (0–299) / REVIEW (300–699) / BLOCK (700+)    │
└───────────────────────────────────────────────────────┘
                    │
                    ▼ (response returned here, < 100ms total)
        ┌───────────┴───────────────┐
        │  BackgroundTask (async)   │
        ├───────────────────────────┤
        │  • SHAP → PostgreSQL      │
        │  • Audit record (retry 3×)│
        │  • GNN ring detection     │
        │  • Cross-rail propagation │
        └───────────────────────────┘

     Kafka (separate process, not hot path)
        ┌───────────────────────────┐
        │  fraud.chargebacks topic  │
        │  → confirmed_fraud labels │
        │  → transactions updated   │
        │  → trainer picks up next  │
        │    weekly retraining run  │
        └───────────────────────────┘
```

---

## Feature Store — 3-Tier Architecture

| Tier | Path | Latency | Content | TTL |
|------|------|---------|---------|-----|
| **Tier 1** | Redis live, incremented per transaction | ~8ms (PIPELINE) | Velocity ZSETs, HLL unique counts, blocklist SETs | Window duration + 1h grace |
| **Tier 2** | Redis lookup, batch-precomputed daily | ~5ms (PIPELINE) | Entity profiles, merchant/BIN fraud rates | 24h |
| **Tier 3** | Parquet (offline only) | N/A | Point-in-time training snapshots | — |

### Latency Budget Breakdown

```
Tier 1 Redis PIPELINE (velocity, 14 windows, all keys in 1 call): ~8ms
Tier 2 Redis PIPELINE (user/agent/device/merchant/BIN profiles):   ~5ms
Transaction extraction + rail dispatch:                              ~1ms
Geo distance (from Tier 2 cached coordinates):                      ~1ms
MaxMind IP risk (cache hit ~0ms; cold miss 15–20ms REST):           ~0ms*
Derived ratios:                                                     <1ms
─────────────────────────────────────────────────────────────────────────
Total feature store:                              ~24ms (cache hit)
                                                  ~36ms (MaxMind cold miss)

Layer 1 rules:                                    <1ms
Layer 2 ML (parallel, LSTM dominates):            ~6ms
Layer 3 meta-learner:                             <2ms
SHAP top-5 (TreeSHAP in-path):                   ~2ms
─────────────────────────────────────────────────────────────────────────
Total P50:                                        ~35ms
Total P95 budget:                                 <100ms
```

\* MaxMind cold miss budget: cache TTL = 6h. Top-1000 IPs pre-warmed at startup.

---

## Velocity Windows — 14-Window Sliding

All velocity computed over 14 time windows via Redis sorted sets (ZSET):

```
30s · 1m · 5m · 15m · 30m · 1h · 2h · 4h · 8h · 12h · 24h · 48h · 7d · 30d
```

**Key schema:**
```
card:{card_token}:txn:{window}     ZSET   score=epoch_ms, member="{epoch_ms}:{amount_cents}"
user:{id_hash}:txn:{window}        ZSET   same encoding
agent:{agent_id}:txn:{window}      ZSET
```

**HLL for unique counts** (6 windows: 1h, 4h, 24h, 48h, 7d, 30d):
```
card:{card_token}:merchants:{window}   HLL   ~1.5% error, 12KB fixed
user:{id_hash}:countries:{window}      HLL
```

**Fail-open**: Redis timeout 18ms → zero-velocity fallback with `confidence=LOW` flag on response.

---

## Cross-Rail Risk Propagation

Single user maps to multiple rails (UPI + AEPS + Cards). Fraud on one rail elevates all.

```
BLOCK on any rail  →  user:{aadhaar_hash}:unified_risk = "HIGH"  TTL=86400s
REVIEW on any rail →  user:{aadhaar_hash}:unified_risk = "WATCH" TTL=3600s
ALLOW              →  no update
```

Cross-rail risk is read at start of every scoring request. `HARD_BLOCK` in rules engine if `unified_risk=HIGH` and pattern matches.

Code: [`src/cross_rail/risk_store.py`](../src/cross_rail/risk_store.py) · [`src/cross_rail/propagator.py`](../src/cross_rail/propagator.py)

---

## GNN Fraud Ring Detection

Runs **async post-decision** — not in the hot path (200–500ms graph traversal).

```
Trigger: any BLOCK decision
Algorithm: GraphSAGE (inductive — handles new nodes without full retrain)
Graph nodes: users · devices · phone numbers · BC agents · bank accounts
Graph edges: "used same device" · "transacted with same agent" · "shared IP"
Output: ring_score (0–1) + linked_entity_ids
Action: ring_score > 0.7 → block all linked entities
```

Retrained weekly on confirmed fraud ring labels. Code: [`src/models/fraud_ring_gnn.py`](../src/models/fraud_ring_gnn.py)

---

## Middleware Stack

Order matters — evaluated top-to-bottom on request, bottom-to-top on response:

```
TrustedHostMiddleware          block unknown Host headers
  └─ RequestIDMiddleware       inject X-Request-ID (UUID4)
       └─ LatencyLoggingMiddleware  structured log on response
            └─ AuthMiddleware   Bearer token validation, 401 fast-fail
                 └─ RateLimitMiddleware  1000 req/min per key via Redis Lua (fail-open)
                      └─ TimeoutMiddleware  hard 200ms asyncio cutoff
                           └─ Route handlers
```

---

## Async Patterns

| Pattern | Where | Why |
|---------|-------|-----|
| `asyncio.gather` | Layer 2 parallel models | Wall-clock = max(branches), not sum |
| `asyncio.timeout` | Feature store fetch | Hard 30ms budget; fail-open on miss |
| `ThreadPoolExecutor` | CPU-bound model inference | GIL released by NumPy/ONNX/LightGBM |
| `BackgroundTasks` | SHAP + audit | Don't block response; at-least-once with retry |
| `Redis PIPELINE` | Tier 1 + Tier 2 fetches | Batch all keys → single round-trip |
| `pipeline(transaction=True)` | Cross-rail risk SET+EXPIRE | Atomic; prevents TTL race condition |

---

## Dependency Injection — Model Protocols

Layer 2 models are wired through `typing.Protocol` interfaces in [`src/inference/protocols.py`](../src/inference/protocols.py):

```python
class GBMPredictor(Protocol):
    feature_names: list[str]
    def predict(self, X: np.ndarray) -> np.ndarray: ...
    def explain(self, features: dict, top_n: int) -> list[dict]: ...

class SequencePredictor(Protocol): ...
class AnomalyScorer(Protocol): ...
```

`ModelRegistry` in [`src/inference/predictor.py`](../src/inference/predictor.py) holds Protocol-typed fields. Concrete classes (`LightGBMFraudModel`, `LSTMONNXPredictor`, `AutoencoderScorer`) injected at startup in `api/main.py`. Swappable without modifying the scoring pipeline.

---

## Champion / Challenger Routing

```
Hash(txn_id) % 100:
  0–89  → Champion model (current production)
 90–99  → Challenger model (candidate)

Both scores computed; only Champion score drives the decision.
Challenger score logged to MLflow for offline comparison.
```

Promotes to production after 7-day shadow with dual approval: ML Lead + Risk Officer.

---

*Next: [Feature Catalog](features.md) · [Model Reference](models.md)*
