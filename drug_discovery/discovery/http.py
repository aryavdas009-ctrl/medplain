"""Resilient HTTP client: retries with back-off, on-disk JSON cache, provenance log.

Every request is recorded in ``HttpClient.provenance`` with how the data was
obtained (``live``, ``cache`` or ``stale-cache``) so the UI and reports can say
exactly where each number came from and how fresh it is.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import CACHE_DIR, Settings, load_settings

log = logging.getLogger("discovery.http")


class SourceUnavailable(RuntimeError):
    """Raised when a source cannot be reached and no cached copy exists."""


@dataclass
class ProvenanceEvent:
    source: str
    url: str
    mode: str  # live | cache | stale-cache | failed
    retrieved_at: str
    detail: str = ""


@dataclass
class HttpClient:
    settings: Settings = field(default_factory=load_settings)
    cache_dir: Path = CACHE_DIR
    provenance: list[ProvenanceEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.session = requests.Session()
        self.session.headers["User-Agent"] = self.settings.user_agent
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ cache
    def _key(self, method: str, url: str, params: Any, body: Any) -> Path:
        blob = json.dumps([method, url, params, body], sort_keys=True, default=str)
        return self.cache_dir / f"{hashlib.sha256(blob.encode()).hexdigest()[:32]}.json"

    def _read_cache(self, path: Path, allow_stale: bool) -> tuple[Any, str] | None:
        if not path.exists():
            return None
        try:
            wrapped = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        age_h = (time.time() - wrapped.get("ts", 0)) / 3600
        if age_h <= self.settings.cache_ttl_hours or allow_stale:
            return wrapped["data"], wrapped.get("retrieved_at", "")
        return None

    def _write_cache(self, path: Path, data: Any) -> None:
        try:
            path.write_text(json.dumps({"ts": time.time(), "retrieved_at": _now(), "data": data}))
        except OSError as exc:  # cache is best-effort
            log.warning("Could not write cache %s: %s", path, exc)

    # ---------------------------------------------------------------- request
    def request_json(
        self,
        source: str,
        url: str,
        *,
        method: str = "GET",
        params: dict | None = None,
        json_body: Any = None,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> Any:
        key = self._key(method, url, params, json_body)
        cached = self._read_cache(key, allow_stale=False)
        if cached is not None:
            self.provenance.append(ProvenanceEvent(source, url, "cache", cached[1]))
            return cached[0]

        last_exc: Exception | None = None
        if not self.settings.offline:
            attempts = (self.settings.retries if retries is None else retries) + 1
            for attempt in range(attempts):
                try:
                    resp = self.session.request(
                        method, url, params=params, json=json_body,
                        timeout=timeout or self.settings.timeout_s,
                    )
                    if resp.status_code == 404:
                        # A definitive "not found" is a valid (empty) answer, not an outage.
                        self.provenance.append(ProvenanceEvent(source, url, "live", _now(), "404"))
                        return None
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                    resp.raise_for_status()
                    data = resp.json()
                    self._write_cache(key, data)
                    self.provenance.append(ProvenanceEvent(source, url, "live", _now()))
                    return data
                except (requests.RequestException, ValueError) as exc:
                    last_exc = exc
                    wait = self.settings.backoff_s * (2**attempt)
                    log.warning("%s request failed (attempt %d/%d): %s", source, attempt + 1, attempts, exc)
                    if attempt < attempts - 1:
                        time.sleep(wait)

        stale = self._read_cache(key, allow_stale=True)
        if stale is not None:
            log.warning("%s unavailable; serving stale cache from %s", source, stale[1])
            self.provenance.append(ProvenanceEvent(source, url, "stale-cache", stale[1], str(last_exc or "offline")))
            return stale[0]
        self.provenance.append(ProvenanceEvent(source, url, "failed", _now(), str(last_exc or "offline mode")))
        raise SourceUnavailable(f"{source} unavailable and no cached response: {last_exc or 'offline mode'}")

    def provenance_summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for ev in self.provenance:
            out.setdefault(ev.source, {}).setdefault(ev.mode, 0)
            out[ev.source][ev.mode] += 1
        return out


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
