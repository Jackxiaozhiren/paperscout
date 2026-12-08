"""Runtime configuration from the environment, with safe defaults.

Nothing here performs I/O. The ``Settings`` object is the only place that knows about
environment variables, which keeps clients/caches testable with an explicit settings
instance instead of monkeypatching ``os.environ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from paperscout.errors import ConfigurationError
from paperscout.version import __version__

__all__ = ["ARXIV_MIN_INTERVAL_SECONDS", "Settings", "find_repo_root"]

ARXIV_MIN_INTERVAL_SECONDS = 3.0
"""arXiv's API terms require >= 3s between requests from one client. Not overridable."""

_TRUTHY = {"1", "true", "yes", "on"}


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ConfigurationError(f"{name} must be a number, got {raw!r}") from exc


def find_repo_root(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` looking for a PaperScout source checkout.

    The markers are ``pyproject.toml`` plus ``src/paperscout/``, which is what a checkout
    of this repository looks like. A pip-installed copy has neither, so the lookup returns
    ``None`` and callers fall back to package data.
    """
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src" / "paperscout"
        ).is_dir():
            return candidate
    return None


@dataclass(frozen=True)
class Settings:
    """Resolved configuration. Build with :meth:`from_env`, not directly."""

    offline: bool = False
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "paperscout")
    openalex_mailto: str | None = None
    openalex_api_key: str | None = None
    s2_api_key: str | None = None
    user_agent: str = f"PaperScout/{__version__}"
    http_timeout: float = 30.0
    arxiv_min_interval: float = ARXIV_MIN_INTERVAL_SECONDS
    openalex_min_interval: float = 0.12
    s2_min_interval: float = 1.1
    local_data_dir: Path | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        offline: bool | None = None,
        cache_dir: Path | None = None,
        local_data_dir: Path | None = None,
        llm: bool = True,
    ) -> Settings:
        resolved_offline = (
            (os.environ.get("PAPERSCOUT_OFFLINE") or "").lower() in _TRUTHY if offline is None else offline
        )
        root = find_repo_root()
        data_default = root / "data" if root and (root / "data").is_dir() else None
        env_cache = _env("PAPERSCOUT_CACHE_DIR")
        resolved_cache = cache_dir or (Path(env_cache) if env_cache else Path.home() / ".cache" / "paperscout")
        mailto = _env("OPENALEX_EMAIL") or _env("PAPERSCOUT_CONTACT_EMAIL")
        api_key = _env("OPENALEX_API_KEY")
        agent = _env("PAPERSCOUT_USER_AGENT") or f"PaperScout/{__version__}"
        if mailto and "mailto" not in agent:
            agent = f"{agent} (mailto:{mailto})"
        arxiv_interval = max(
            ARXIV_MIN_INTERVAL_SECONDS, _env_float("PAPERSCOUT_ARXIV_MIN_INTERVAL", ARXIV_MIN_INTERVAL_SECONDS)
        )
        return cls(
            offline=resolved_offline,
            cache_dir=resolved_cache.expanduser(),
            openalex_mailto=mailto,
            openalex_api_key=api_key,
            s2_api_key=_env("S2_API_KEY") or _env("SEMANTIC_SCHOLAR_API_KEY"),
            user_agent=agent,
            http_timeout=_env_float("PAPERSCOUT_HTTP_TIMEOUT", 30.0),
            arxiv_min_interval=arxiv_interval,
            openalex_min_interval=_env_float("PAPERSCOUT_OPENALEX_MIN_INTERVAL", 0.12),
            s2_min_interval=_env_float("PAPERSCOUT_S2_MIN_INTERVAL", 1.1),
            local_data_dir=(local_data_dir or data_default),
            llm_base_url=_env("PAPERSCOUT_LLM_BASE_URL") if llm else None,
            llm_api_key=_env("PAPERSCOUT_LLM_API_KEY") or _env("OPENAI_API_KEY") if llm else None,
            llm_model=_env("PAPERSCOUT_LLM_MODEL") if llm else None,
        )

    @property
    def polite_pool(self) -> bool:
        """OpenAlex polite pool: any contactable identity (mailto or API key)."""
        return bool(self.openalex_mailto or self.openalex_api_key)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)

    def ensure_cache_dir(self) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir

    def with_overrides(self, **changes: object) -> Settings:
        from dataclasses import replace

        return replace(self, **changes)  # type: ignore[arg-type]
