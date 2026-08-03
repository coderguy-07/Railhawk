"""
E2E test configuration.

All E2E tests require a running full stack (docker-compose up).
Set API_BASE_URL to the service root (e.g. http://localhost:8000).
If unset, the entire module is skipped — safe to run in CI without the stack.
"""
from __future__ import annotations

import os

import pytest

BASE_URL: str = os.getenv("API_BASE_URL", "")
API_KEY: str = os.getenv("API_KEY", "dev_key_1")

if not BASE_URL:
    pytest.skip(
        "API_BASE_URL not set — full stack not running. "
        "Start with `docker-compose up -d` then re-run with "
        "API_BASE_URL=http://localhost:8000 pytest tests/e2e/",
        allow_module_level=True,
    )

AUTH_HEADER = {"Authorization": f"Bearer {API_KEY}"}
