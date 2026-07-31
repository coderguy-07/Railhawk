"""
External enrichment features.

Sources:
  MaxMind GeoIP2 — IP risk score, ASN, ISP type.
  GST API       — Merchant GST status + registration age.
  CIBIL         — Bureau score (optional, high latency, used offline).

All results cached in Redis with TTL. Cold miss → REST call → cache → return.
MaxMind budget: cache hit ~0ms, cold miss 15-20ms (blows budget — MUST cache).
"""
from __future__ import annotations

import json
from typing import Any, Optional

import aiohttp
import structlog
from redis.asyncio import Redis

log = structlog.get_logger(__name__)

MAXMIND_TTL  = 6 * 3_600    # 6h
GST_TTL      = 24 * 3_600   # 24h
CIBIL_TTL    = 12 * 3_600   # 12h


# ── MaxMind IP enrichment ─────────────────────────────────────────────────────

class MaxMindClient:
    """
    Async MaxMind GeoIP2 Precision Web Service client.
    Caches results in Redis (TTL=6h) to avoid REST call in hot path.
    """

    def __init__(
        self,
        redis: Redis,
        account_id: Optional[str] = None,
        license_key: Optional[str] = None,
        base_url: str = "https://geolite.info/geoip/v2.1/insights",
    ) -> None:
        self._redis = redis
        self._account_id = account_id
        self._license_key = license_key
        self._base_url = base_url
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=2.0)
            )
        return self._session

    def _cache_key(self, ip_hash: str) -> str:
        return f"maxmind:{ip_hash}"

    async def get_ip_risk(self, ip_hash: str) -> dict[str, Any]:
        """
        Returns IP risk features. Cache hit = ~0ms. Cold miss = 15-20ms.
        ip_hash: SHA-256 of original IP (we send the hash as lookup key for privacy).
        Falls back to neutral values on API error.
        """
        # Cache hit
        cached = await self._redis.get(self._cache_key(ip_hash))
        if cached:
            return json.loads(cached)

        # Cold miss — REST call
        result = await self._fetch_from_api(ip_hash)

        # Cache result
        await self._redis.setex(
            self._cache_key(ip_hash),
            MAXMIND_TTL,
            json.dumps(result),
        )
        return result

    async def _fetch_from_api(self, ip_hash: str) -> dict[str, Any]:
        try:
            if not self._account_id or not self._license_key:
                # No credentials configured — return neutral
                return _neutral_ip_features()

            session = await self._get_session()
            url = f"{self._base_url}/{ip_hash}"
            auth = aiohttp.BasicAuth(self._account_id, self._license_key)
            async with session.get(url, auth=auth) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return _parse_maxmind_response(data)
                log.warning("maxmind_api_error", status=resp.status)
                return _neutral_ip_features()
        except Exception as e:
            log.error("maxmind_fetch_failed", error=str(e))
            return _neutral_ip_features()

    async def prewarm_top_ips(self, ip_hashes: list[str]) -> None:
        """Pre-warm cache for top-N IPs at startup. Avoids cold misses during peak."""
        for ip_hash in ip_hashes:
            try:
                cached = await self._redis.get(self._cache_key(ip_hash))
                if not cached:
                    await self.get_ip_risk(ip_hash)
            except Exception:
                pass

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()


def _parse_maxmind_response(data: dict) -> dict[str, Any]:
    return {
        "ip_is_proxy": data.get("traits", {}).get("is_anonymous_proxy", False),
        "ip_is_vpn": data.get("traits", {}).get("is_anonymous_vpn", False),
        "ip_is_tor": data.get("traits", {}).get("is_tor_exit_node", False),
        "ip_is_hosting": data.get("traits", {}).get("is_hosting_provider", False),
        "ip_country": data.get("country", {}).get("iso_code", ""),
        "ip_is_india": data.get("country", {}).get("iso_code", "") == "IN",
        "ip_risk_score": float(data.get("risk_score", 0.0)),
        "ip_isp": data.get("traits", {}).get("isp", ""),
    }


def _neutral_ip_features() -> dict[str, Any]:
    """Safe defaults when MaxMind unavailable."""
    return {
        "ip_is_proxy": False,
        "ip_is_vpn": False,
        "ip_is_tor": False,
        "ip_is_hosting": False,
        "ip_country": "IN",
        "ip_is_india": True,
        "ip_risk_score": 0.0,
        "ip_isp": "",
    }


# ── GST API merchant enrichment ───────────────────────────────────────────────

class GSTClient:
    """
    GST registration lookup for merchant verification.
    Valid GST → merchant is legitimate business (reduces DMT mule risk).
    Cached TTL=24h (GST status rarely changes intraday).
    """

    def __init__(self, redis: Redis, api_key: Optional[str] = None) -> None:
        self._redis = redis
        self._api_key = api_key

    def _cache_key(self, gstin: str) -> str:
        return f"gst:{gstin}"

    async def get_merchant_gst_features(self, gstin: Optional[str]) -> dict[str, Any]:
        if not gstin:
            return _neutral_gst_features()

        cached = await self._redis.get(self._cache_key(gstin))
        if cached:
            return json.loads(cached)

        result = await self._fetch_gst(gstin)
        await self._redis.setex(self._cache_key(gstin), GST_TTL, json.dumps(result))
        return result

    async def _fetch_gst(self, gstin: str) -> dict[str, Any]:
        # Stub — integrate with GST portal API when API key available
        return _neutral_gst_features()


def _neutral_gst_features() -> dict[str, Any]:
    return {
        "merchant_gst_valid": False,
        "merchant_gst_registration_months": 0,
        "merchant_gst_taxpayer_type": "unknown",
    }
