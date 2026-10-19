"""Configuration loading: config/default.toml overridden by environment variables."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load a local .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = Path(os.environ.get("DD_CACHE_DIR", DATA_DIR / "cache"))
SNAPSHOT_DIR = DATA_DIR / "snapshots"
RUNS_DIR = DATA_DIR / "runs"
LOG_DIR = PROJECT_ROOT / "logs"
CONFIG_FILE = Path(os.environ.get("DD_CONFIG", PROJECT_ROOT / "config" / "default.toml"))


@dataclass
class Settings:
    max_targets: int = 12
    min_association_score: float = 0.05
    max_activities_per_target: int = 1500
    min_pchembl: float = 5.0
    top_candidates_for_literature: int = 25
    timeout_s: float = 45
    retries: int = 3
    backoff_s: float = 1.5
    cache_ttl_hours: float = 168
    weights: dict[str, float] = field(default_factory=dict)
    conditions: list[dict] = field(default_factory=list)
    offline: bool = False
    contact_email: str = ""
    llm_provider: str = ""
    llm_model: str = ""

    @property
    def user_agent(self) -> str:
        contact = f" (mailto:{self.contact_email})" if self.contact_email else ""
        return f"fibrosis-discovery/0.1 research prototype{contact}"


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def load_settings(path: Path | None = None) -> Settings:
    path = path or CONFIG_FILE
    raw: dict = {}
    if path.exists():
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    pipe = raw.get("pipeline", {})
    http = raw.get("http", {})
    s = Settings(
        max_targets=int(pipe.get("max_targets", 12)),
        min_association_score=float(pipe.get("min_association_score", 0.05)),
        max_activities_per_target=int(pipe.get("max_activities_per_target", 1500)),
        min_pchembl=float(pipe.get("min_pchembl", 5.0)),
        top_candidates_for_literature=int(pipe.get("top_candidates_for_literature", 25)),
        timeout_s=float(http.get("timeout_s", 45)),
        retries=int(http.get("retries", 3)),
        backoff_s=float(http.get("backoff_s", 1.5)),
        cache_ttl_hours=float(http.get("cache_ttl_hours", 168)),
        weights=dict(raw.get("ranking", {}).get("weights", {})),
        conditions=list(raw.get("conditions", [])),
    )
    s.offline = _env_bool("DD_OFFLINE")
    s.contact_email = os.environ.get("DD_CONTACT_EMAIL", "")
    if os.environ.get("DD_LLM_PROVIDER"):
        s.llm_provider = os.environ["DD_LLM_PROVIDER"].lower()
    elif os.environ.get("ANTHROPIC_API_KEY"):
        s.llm_provider = "anthropic"
    elif os.environ.get("OPENROUTER_API_KEY"):
        s.llm_provider = "openrouter"
    default_model = {"anthropic": "claude-sonnet-5-5", "openrouter": "anthropic/claude-sonnet-5-5"}
    s.llm_model = os.environ.get("DD_LLM_MODEL", default_model.get(s.llm_provider, ""))
    if os.environ.get("DD_MAX_TARGETS"):
        s.max_targets = int(os.environ["DD_MAX_TARGETS"])
    return s
