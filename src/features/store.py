"""
3-Tier Feature Store.

Tier 1 — Redis live PIPELINE: velocity counters, novelty flags. ~8ms.
Tier 2 — Redis lookup (batch-precomputed daily): entity profiles. ~5ms.
Tier 3 — Parquet offline: training point-in-time snapshots. N/A online.

Fail-open: Redis timeout/error → return zero-velocity defaults + LOW confidence.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import structlog
from redis.asyncio import Redis, RedisError

from fraud_detection.src.features.velocity import HLL_WINDOWS, WINDOWS

log = structlog.get_logger(__name__)

# ── Tier 2 key patterns ───────────────────────────────────────────────────────

T2_KEY_USER          = "user:{customer_id}:profile"
T2_KEY_AGENT         = "agent:{agent_id}:risk"
T2_KEY_DEVICE        = "device:{device_id}:signals"
T2_KEY_BENEFICIARY   = "beneficiary:{bene_id}:profile"
T2_KEY_MERCHANT      = "merchant:{merchant_id}:signals"
T2_KEY_BIN           = "bin:{bin_code}:signals"

# Blocklist keys (O(1) SISMEMBER)
BL_CARD_HASH         = "blocklist:card_hash"
BL_MERCHANT_ID       = "blocklist:merchant_id"
BL_IP_HASH           = "blocklist:ip"
BL_AGENT_ID          = "blocklist:agent_id"
BL_AADHAAR_HASH      = "blocklist:aadhaar"
BL_DEVICE_HASH       = "blocklist:device"

# Cross-rail unified risk
CROSS_RAIL_KEY       = "user:{aadhaar_hash}:unified_risk"


# ── Default feature values (fail-open path) ───────────────────────────────────

@dataclass
class FeatureDefaults:
    @staticmethod
    def zero_velocity() -> dict[str, float]:
        """Safe defaults when Redis unavailable — derived from WINDOWS/HLL_WINDOWS so it can't drift."""
        d: dict[str, float] = {}
        for w in WINDOWS:
            d[f"card_txn_count_{w}"] = 0.0
        for w in ["1h", "24h"]:
            d[f"card_amount_sum_{w}"] = d[f"card_amount_max_{w}"] = d[f"card_amount_std_{w}"] = 0.0
        for w in HLL_WINDOWS:
            d[f"card_unique_merchants_{w}"] = 0.0
        for w in ["1h", "4h", "24h", "48h", "7d"]:
            d[f"user_txn_count_{w}"] = 0.0
        for w in ["1h", "24h"]:
            d[f"user_amount_sum_{w}"] = d[f"user_amount_max_{w}"] = 0.0
        for w in ["30m", "1h", "4h", "24h"]:
            d[f"agent_txn_count_{w}"] = 0.0
        for w in ["1h", "4h", "24h"]:
            d[f"agent_unique_customers_{w}"] = 0.0
        return d

    @staticmethod
    def empty_profile() -> dict[str, Any]:
        return {
            "amount_avg_30d": 0.0, "amount_std_30d": 0.0,
            "last_txn_ts": None, "last_cp_lat": None, "last_cp_lon": None,
            "account_age_days": 0, "txn_count_30d": 0,
        }


def _decode_hash(raw: dict) -> dict:
    """Decode bytes keys/values from Redis HGETALL response."""
    return {
        (k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
        for k, v in raw.items()
    }


# ── Tier 1: live pipeline (velocity read — see velocity.py for increment) ─────

class Tier1Store:
    def __init__(self, redis: Redis) -> None:
        self._r = redis

    async def fetch_velocity_pipeline(
        self,
        keys: list[str],
    ) -> list[Optional[bytes]]:
        """Single PIPELINE call for all Tier 1 keys. ~8ms for 50+ keys."""
        async with self._r.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.get(key)
            results = await pipe.execute()
        return results

    async def is_blocklisted(
        self,
        card_hash: Optional[str] = None,
        merchant_id: Optional[str] = None,
        ip_hash: Optional[str] = None,
        agent_id: Optional[str] = None,
        aadhaar_hash: Optional[str] = None,
        device_hash: Optional[str] = None,
    ) -> dict[str, bool]:
        async with self._r.pipeline(transaction=False) as pipe:
            if card_hash:
                pipe.sismember(BL_CARD_HASH, card_hash)
            if merchant_id:
                pipe.sismember(BL_MERCHANT_ID, merchant_id)
            if ip_hash:
                pipe.sismember(BL_IP_HASH, ip_hash)
            if agent_id:
                pipe.sismember(BL_AGENT_ID, agent_id)
            if aadhaar_hash:
                pipe.sismember(BL_AADHAAR_HASH, aadhaar_hash)
            if device_hash:
                pipe.sismember(BL_DEVICE_HASH, device_hash)
            results = await pipe.execute()

        keys_checked = []
        if card_hash:
            keys_checked.append("card")
        if merchant_id:
            keys_checked.append("merchant")
        if ip_hash:
            keys_checked.append("ip")
        if agent_id:
            keys_checked.append("agent")
        if aadhaar_hash:
            keys_checked.append("aadhaar")
        if device_hash:
            keys_checked.append("device")

        return dict(zip(keys_checked, [bool(r) for r in results]))


# ── Tier 2: batch-precomputed profiles ────────────────────────────────────────

class Tier2Store:
    def __init__(self, redis: Redis) -> None:
        self._r = redis

    async def fetch_profiles(
        self,
        customer_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        device_id: Optional[str] = None,
        bene_id: Optional[str] = None,
        merchant_id: Optional[str] = None,
        bin_code: Optional[str] = None,
    ) -> dict[str, dict]:
        """Single PIPELINE call for all entity profiles. ~5ms."""
        key_map: dict[str, str] = {}
        if customer_id:
            key_map["user"] = T2_KEY_USER.format(customer_id=customer_id)
        if agent_id:
            key_map["agent"] = T2_KEY_AGENT.format(agent_id=agent_id)
        if device_id:
            key_map["device"] = T2_KEY_DEVICE.format(device_id=device_id)
        if bene_id:
            key_map["beneficiary"] = T2_KEY_BENEFICIARY.format(bene_id=bene_id)
        if merchant_id:
            key_map["merchant"] = T2_KEY_MERCHANT.format(merchant_id=merchant_id)
        if bin_code:
            key_map["bin"] = T2_KEY_BIN.format(bin_code=bin_code)

        if not key_map:
            return {}

        async with self._r.pipeline(transaction=False) as pipe:
            for key in key_map.values():
                pipe.hgetall(key)
            raw_results = await pipe.execute()

        profiles: dict[str, dict] = {}
        for entity, raw in zip(key_map.keys(), raw_results):
            profiles[entity] = _decode_hash(raw) if raw else FeatureDefaults.empty_profile()

        return profiles

    async def get_cross_rail_risk(self, aadhaar_hash: str) -> dict:
        raw = await self._r.hgetall(CROSS_RAIL_KEY.format(aadhaar_hash=aadhaar_hash))
        return _decode_hash(raw) if raw else {"risk_level": "NORMAL", "triggered_rail": None}


# ── TAPS file-mode cache (staging: reads pattern_results.json) ───────────────

class _TapsFileCache:
    """
    Inverted index: sha256(entity) → set(pattern_ids).
    Built from pattern_results.json; reloaded every reload_secs.
    Hashing entities matches the sha256 keys used in Redis mode.
    """

    def __init__(self, path: str, reload_secs: int) -> None:
        self._path = path
        self._reload_secs = reload_secs
        self._index: dict[str, set[str]] = {}
        self._loaded_at: float = 0.0
        self._lock = asyncio.Lock()

    async def get_patterns(self, entity_hash: str) -> set[str]:
        async with self._lock:
            if time.time() - self._loaded_at > self._reload_secs:
                await asyncio.to_thread(self._reload)
        return self._index.get(entity_hash, set())

    def _reload(self) -> None:
        try:
            with open(self._path) as f:
                data = json.load(f)
            index: dict[str, set[str]] = {}
            for pid, result in data.items():
                if pid == "_summary" or not isinstance(result, dict):
                    continue
                for match in result.get("matches", []):
                    for entity in match.get("entities", []):
                        if not isinstance(entity, str) or not entity:
                            continue
                        h = hashlib.sha256(entity.encode()).hexdigest()
                        index.setdefault(h, set()).add(pid)
            self._index = index
            self._loaded_at = time.time()
        except Exception:
            pass  # keep stale index on error; fail-open


# ── Combined feature store (used by inference predictor) ─────────────────────

class FeatureStore:
    """
    Orchestrates Tier 1 + Tier 2 fetches.
    Returns (features_dict, confidence) where confidence = HIGH | LOW.
    LOW means Redis was unavailable — zero-velocity defaults used.
    """

    def __init__(self, redis: Redis, timeout_seconds: float = 0.018) -> None:
        self._redis = redis
        self._tier1 = Tier1Store(redis)
        self._tier2 = Tier2Store(redis)
        self._timeout = timeout_seconds

        self._taps_source = os.getenv("TAPS_SOURCE", "redis")
        if self._taps_source == "file":
            _path = os.path.expanduser(
                os.getenv("TAPS_PATTERN_FILE", "~/kg-data/patterns/pattern_results.json")
            )
            _reload_secs = int(os.getenv("TAPS_FILE_RELOAD_SECS", "300"))
            self._taps_file_cache: Optional[_TapsFileCache] = _TapsFileCache(_path, _reload_secs)
        else:
            self._taps_file_cache = None

    async def fetch_taps_patterns(
        self,
        vpa_hash: Optional[str] = None,
        mobile_hash: Optional[str] = None,
    ) -> dict[str, float]:
        """
        Fetch TAPS pattern signals for an entity.

        Both modes use sha256 keys:
          redis mode — keys written by redis_pattern_writer.py (sha256 of raw entity)
          file mode  — _TapsFileCache builds index with sha256 of raw entity
        vpa_hash and mobile_hash from TransactionScoreRequest are already sha256.
        """
        if self._taps_source == "file":
            if self._taps_file_cache is None:
                return {}
            patterns: set[str] = set()
            for h in filter(None, [vpa_hash, mobile_hash]):
                patterns |= await self._taps_file_cache.get_patterns(h)
            return {f"taps_{p}": 1.0 for p in patterns}

        # Redis mode
        keys = []
        if vpa_hash:
            keys.append(f"taps:merchant:{vpa_hash}:patterns")
        if mobile_hash:
            keys.append(f"taps:account:{mobile_hash}:patterns")
        if not keys:
            return {}
        try:
            async with asyncio.timeout(0.005):
                raw_results = await asyncio.gather(*[self._redis.hgetall(k) for k in keys])
            merged: dict[str, float] = {}
            for raw in raw_results:
                for k, v in raw.items():
                    key_str = k.decode() if isinstance(k, bytes) else k
                    merged[f"taps_{key_str}"] = float(v.decode() if isinstance(v, bytes) else v)
            return merged
        except Exception:
            return {}

    async def fetch(
        self,
        customer_id: str,
        card_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        device_id: Optional[str] = None,
        bene_id: Optional[str] = None,
        merchant_id: Optional[str] = None,
        bin_code: Optional[str] = None,
        aadhaar_hash: Optional[str] = None,
        txn_ts_epoch: Optional[float] = None,
    ) -> tuple[dict[str, Any], str]:
        try:
            async with asyncio.timeout(self._timeout):
                # Tier 2: entity profiles
                profiles = await self._tier2.fetch_profiles(
                    customer_id=customer_id,
                    agent_id=agent_id,
                    device_id=device_id,
                    bene_id=bene_id,
                    merchant_id=merchant_id,
                    bin_code=bin_code,
                )

                # Cross-rail unified risk
                cross_rail = {}
                if aadhaar_hash:
                    cross_rail = await self._tier2.get_cross_rail_risk(aadhaar_hash)

                return {**profiles, "cross_rail": cross_rail}, "HIGH"

        except (RedisError, TimeoutError, asyncio.TimeoutError) as e:
            log.warning("feature_store_miss", error=str(e))
            return {"cross_rail": {}}, "LOW"

    async def is_blocklisted(
        self,
        card_hash: Optional[str] = None,
        merchant_id: Optional[str] = None,
        ip_hash: Optional[str] = None,
        agent_id: Optional[str] = None,
        aadhaar_hash: Optional[str] = None,
        device_hash: Optional[str] = None,
    ) -> dict[str, bool]:
        return await self._tier1.is_blocklisted(
            card_hash=card_hash,
            merchant_id=merchant_id,
            ip_hash=ip_hash,
            agent_id=agent_id,
            aadhaar_hash=aadhaar_hash,
            device_hash=device_hash,
        )
