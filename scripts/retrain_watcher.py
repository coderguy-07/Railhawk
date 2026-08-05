"""
Retrain watcher — polls RETRAIN_FLAG_PATH and triggers fraud-train when set.

Usage:
    python fraud_detection/scripts/retrain_watcher.py

Environment variables:
    RETRAIN_FLAG_PATH     Path to flag file written by drift_detector.py
                          Default: ~/kg-data/retrain_requested.flag
    RETRAIN_POLL_SECS     Polling interval in seconds (default: 60)
    RETRAIN_COOLDOWN_SECS Minimum seconds between retrains (default: 3600)
    FRAUD_TRAIN_CMD       Shell command to run for retraining
                          Default: python -m fraud_detection.src.training.trainer

The flag file format (written by drift_detector.trigger_retrain):
    {unix_timestamp}\t{reason}\n
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import structlog

log = structlog.get_logger(__name__)

FLAG_PATH = os.path.expanduser(
    os.getenv("RETRAIN_FLAG_PATH", "~/kg-data/retrain_requested.flag")
)
POLL_SECS = int(os.getenv("RETRAIN_POLL_SECS", "60"))
COOLDOWN_SECS = int(os.getenv("RETRAIN_COOLDOWN_SECS", "3600"))
TRAIN_CMD = os.getenv(
    "FRAUD_TRAIN_CMD",
    f"{sys.executable} -m fraud_detection.src.training.trainer",
)

_last_retrain_at: float = 0.0


def _read_flag() -> tuple[float, str] | None:
    """Return (flag_timestamp, reason) if flag exists, else None."""
    try:
        with open(FLAG_PATH) as f:
            line = f.readline().strip()
        parts = line.split("\t", 1)
        flag_ts = float(parts[0])
        reason = parts[1] if len(parts) > 1 else "unknown"
        return flag_ts, reason
    except (FileNotFoundError, ValueError, IndexError):
        return None


def _consume_flag() -> None:
    try:
        os.remove(FLAG_PATH)
    except FileNotFoundError:
        pass


def _run_retrain(reason: str) -> None:
    global _last_retrain_at
    log.info("retrain_starting", reason=reason, command=TRAIN_CMD)
    try:
        result = subprocess.run(
            TRAIN_CMD,
            shell=True,
            capture_output=True,
            text=True,
            timeout=7200,  # 2h hard limit
        )
        if result.returncode == 0:
            log.info("retrain_complete", reason=reason, returncode=result.returncode)
        else:
            log.error(
                "retrain_failed",
                reason=reason,
                returncode=result.returncode,
                stderr=result.stderr[-500:] if result.stderr else "",
            )
    except subprocess.TimeoutExpired:
        log.error("retrain_timeout", reason=reason, timeout_secs=7200)
    except Exception as exc:
        log.error("retrain_error", reason=reason, error=str(exc))
    finally:
        _last_retrain_at = time.time()


def main() -> None:
    log.info(
        "retrain_watcher_started",
        flag_path=FLAG_PATH,
        poll_secs=POLL_SECS,
        cooldown_secs=COOLDOWN_SECS,
    )

    while True:
        flag = _read_flag()
        if flag is not None:
            flag_ts, reason = flag
            now = time.time()
            since_last = now - _last_retrain_at

            if since_last < COOLDOWN_SECS:
                log.info(
                    "retrain_skipped_cooldown",
                    reason=reason,
                    cooldown_remaining_secs=int(COOLDOWN_SECS - since_last),
                )
                _consume_flag()
            else:
                _consume_flag()
                _run_retrain(reason)

        time.sleep(POLL_SECS)


if __name__ == "__main__":
    main()
