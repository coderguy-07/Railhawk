"""
Health check endpoints.

/health/live  — liveness (is process alive?)
/health/ready — readiness (are models + Redis loaded?)
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/health/live")
async def liveness() -> JSONResponse:
    return JSONResponse({"status": "ok"})


@router.get("/health/ready")
async def readiness(request: Request) -> JSONResponse:
    state = request.app.state.app_state
    registry = state.registry

    checks = {
        "models_loaded": registry.is_ready(),
        "rules_loaded": registry.rules is not None and registry.rules.rule_count > 0,
    }

    # Redis ping
    try:
        await state.redis.ping()
        checks["redis"] = True
    except Exception:
        checks["redis"] = False

    all_ok = all(checks.values())
    status_code = 200 if all_ok else 503
    return JSONResponse(
        {
            "status": "ready" if all_ok else "not_ready",
            "checks": checks,
            # TPS integration contract: caller must fail-open (pass ALLOW) when this endpoint
            # returns 503 or times out — prevents fraud service outage from blocking payments.
            "tps_integration": {
                "fail_open_on_timeout": True,
                "fail_open_decision": "ALLOW",
                "hard_timeout_ms": 200,
                "recommended_caller_timeout_ms": 180,
            },
        },
        status_code=status_code,
    )
