# Contributing to RailHawk

Thanks for taking the time to contribute. This document covers everything you need to get started.

---

## Table of Contents

- [Getting Started](#getting-started)
- [Branch Naming](#branch-naming)
- [Commit Style](#commit-style)
- [Running Tests](#running-tests)
- [Pull Request Requirements](#pull-request-requirements)
- [Compliance Constraints](#compliance-constraints)

---

## Getting Started

```bash
# 1. Fork and clone
git clone https://github.com/<your-username>/Railhawk.git
cd Railhawk

# 2. Install with dev dependencies
pip install -e ".[dev]"

# 3. Start infrastructure (Redis + PostgreSQL + MLflow)
docker compose -f infra/docker/docker-compose.yml up -d

# 4. Verify the API starts
uvicorn api.main:app --reload
```

Python 3.10+ required. Docker + Compose required for integration tests.

---

## Branch Naming

| Prefix | When to use |
|--------|-------------|
| `feat/` | New feature or rail support |
| `fix/` | Bug fix |
| `docs/` | Documentation only |
| `chore/` | Tooling, deps, CI, refactor with no behaviour change |
| `perf/` | Performance improvement |
| `ci/` | CI/CD pipeline changes |

Example: `feat/upi-velocity-feature`, `fix/aeps-geofence-edge-case`

---

## Commit Style

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <short description>

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `chore`, `ci`, `perf`, `test`, `refactor`

Scope examples: `upi`, `aeps`, `dmt`, `cards`, `loans`, `api`, `rules`, `training`

Examples:
```
feat(upi): add P2M merchant velocity feature
fix(aeps): cap biometric quality score at 100.0
perf(api): switch JSON serialiser to orjson
```

---

## Running Tests

```bash
# Unit tests (no external deps)
pytest tests/unit/ -x --tb=short --cov=src --cov-fail-under=70

# Integration tests (requires Redis + Postgres running)
REDIS_URL=redis://localhost:6379/0 \
DATABASE_URL=postgresql://fraud:local_dev_only@localhost/fraud_detection \
pytest tests/integration/ -v --tb=short

# Full suite
pytest tests/ -x -v
```

---

## Pull Request Requirements

- CI must pass (lint, security, tests)
- Unit tests required for any new feature or bug fix
- Coverage must not drop below 70%
- CHANGELOG.md updated under `[Unreleased]`
- No raw PAN, CVV, full Aadhaar in code, logs, or test fixtures (see below)

---

## Compliance Constraints

All PRs must respect these hard rules — the CI pipeline enforces them, but a brief note on why:

**PCI-DSS**: Never store or log raw card numbers (PAN), CVV/CVV2, or full magnetic stripe data. Use `card_token`, `bin_8`, `pan_last4` only.

**Aadhaar Act §29**: No raw biometric template processing or storage. AEPS features may use UIDAI-returned quality metadata only (`biometric_quality_score`, `uidai_response_code`).

**PMLA / RBI**: `model_decisions` table is WORM at DB layer. Do not add UPDATE or DELETE paths to audit records.

**Data localisation**: All compute and storage must remain in `ap-south-1` (India). Do not add external data sinks outside India in any PR.

If you're unsure whether a change is compliant, open a draft PR and ask in the PR description.
