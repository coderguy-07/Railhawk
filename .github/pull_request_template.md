## What and Why

<!-- Describe the change and the motivation behind it. Link the related issue if any. -->

Closes #

## Rail(s) Affected

<!-- Check all that apply -->
- [ ] UPI
- [ ] AEPS
- [ ] DMT
- [ ] Cards
- [ ] Loans
- [ ] Utility
- [ ] Not rail-specific

## Type of Change

- [ ] `feat` — new feature
- [ ] `fix` — bug fix
- [ ] `perf` — performance improvement
- [ ] `refactor` — no behaviour change
- [ ] `docs` — documentation only
- [ ] `chore` / `ci` — tooling / pipeline

---

## Checklist

### Code
- [ ] Unit tests added or updated for every new/changed behaviour
- [ ] Coverage does not drop below 70%
- [ ] CI passes locally (`pytest tests/unit/ -x`)
- [ ] No raw PAN, CVV, full Aadhaar, or biometric template in code, logs, or test fixtures

### Compliance Self-Check
- [ ] No new fields that store raw card numbers — only `card_token`, `bin_8`, `pan_last4`
- [ ] No raw biometric data — only UIDAI-returned quality metadata
- [ ] Audit trail records not modified (no UPDATE/DELETE on `model_decisions`)
- [ ] All new data sinks remain in `ap-south-1` (India)

### Documentation
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] Public API changes reflected in `docs/api-reference.md`
- [ ] New feature flags or config keys documented in `docs/features.md`

---

## Testing Evidence

<!-- Paste relevant test output or describe manual verification steps. -->
