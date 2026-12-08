"""Shared fixtures and the hard offline guarantee.

Every PaperScout test runs with sockets poisoned. Any accidental call to a real API fails
loudly with an assertion instead of silently depending on the network, which is what makes
``pytest`` safe in CI with no egress.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from paperscout.config import Settings  # noqa: E402
from paperscout.models import PaperRecord, Source, VenueTier  # noqa: E402
from paperscout.ratelimit import FakeClock  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any socket use. MockTransport-based tests never touch this."""

    def guard(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket, "socket", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        offline=False, cache_dir=tmp_path / "cache", local_data_dir=tmp_path / "no-data", llm=False
    )


@pytest.fixture
def offline_settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        offline=True, cache_dir=tmp_path / "cache", local_data_dir=tmp_path / "no-data", llm=False
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def fixture_text() -> Any:
    def load(name: str) -> str:
        return (FIXTURES / name).read_text(encoding="utf-8")

    return load


def make_record(**overrides: Any) -> PaperRecord:
    """Small factory so tests state only the fields they care about."""
    payload: dict[str, Any] = {
        "title": "A Retrieval-Augmented Generation Baseline for Faithfulness",
        "authors": ["Ada Lovelace", "Alan Turing"],
        "year": 2023,
        "venue": "NeurIPS",
        "venue_tier": VenueTier.TOP,
        "abstract": (
            "Retrieval-augmented generation improves factuality, but existing systems still "
            "struggle with grounding. We leave the long-context setting to future work."
        ),
        "citation_count": 25,
        "doi": "10.1000/example.1",
        "source": Source.OPENALEX,
    }
    payload.update(overrides)
    return PaperRecord(**payload)
