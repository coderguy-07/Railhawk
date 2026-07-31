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
    return JSONResponse({"status": "ready" if all_ok else "not_ready", "checks": checks},
                        status_code=status_code)
