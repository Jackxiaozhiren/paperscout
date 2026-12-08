"""Ingest pipeline: PRISMA accounting, cache short-circuit, per-source failures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from paperscout.config import Settings
from paperscout.errors import OfflineError
from paperscout.ingest.pipeline import ScoutEngine
from paperscout.models import PaperRecord, SearchQuery
from paperscout.ratelimit import FakeClock
from paperscout.sources.base import SourceFetch
from paperscout.storage.library import Library


class FakeSource:
    name = "fake"

    def __init__(self, records: list[PaperRecord], *, error: Exception | None = None) -> None:
        self.records = records
        self.error = error
        self.calls = 0

    def search(self, query: SearchQuery) -> SourceFetch:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return SourceFetch(source=self.name, query_hash=query.query_hash, records=list(self.records), fetched=len(self.records))


@pytest.fixture
def library(tmp_path: Path) -> Library:
    lib = Library(path=tmp_path / "lib.duckdb", engine="duckdb")
    yield lib
    lib.close()


def _engine(library: Library, settings: Settings, sources: dict[str, Any]) -> ScoutEngine:
    return ScoutEngine(library, settings, sources=sources, clock=FakeClock())


def test_run_dedupes_and_counts_prisma(library: Library, settings: Settings) -> None:
    shared = PaperRecord(title="Shared", doi="10.1000/shared")
    a = FakeSource([shared, PaperRecord(title="Only A", doi="10.1000/a")])
    b = FakeSource([shared, PaperRecord(title="Only B", arxiv_id="2101.00001")])
    result = _engine(library, settings, {"a": a, "b": b}).run(
        SearchQuery(text="topic", sources=("a", "b"), limit=10)
    )
    assert result.prisma.identified == 4
    assert result.prisma.duplicates_removed == 1
    assert result.prisma.screened == 3
    assert result.prisma.included == 3
    assert result.prisma.identified - result.prisma.duplicates_removed == result.prisma.screened
    assert len(result.records) == 3
    assert library.count() == 3


def test_non_verifiable_records_are_withheld(library: Library, settings: Settings) -> None:
    source = FakeSource([PaperRecord(title="No Id"), PaperRecord(title="Has Id", doi="10.1000/x")])
    result = _engine(library, settings, {"a": source}).run(SearchQuery(text="topic", sources=("a",), limit=5))
    assert result.prisma.excluded_no_identifier == 1
    assert result.prisma.included == 1
    assert len(result.citable) == 1
    assert library.count() == 2  # still stored for de-duplication


def test_second_run_hits_cache_without_calling_sources(library: Library, settings: Settings) -> None:
    source = FakeSource([PaperRecord(title="Cached", doi="10.1000/c")])
    engine = _engine(library, settings, {"a": source})
    query = SearchQuery(text="topic", sources=("a",), limit=5)
    first = engine.run(query)
    second = engine.run(query)
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert source.calls == 1
    assert [record.canonical_id for record in second.records] == [record.canonical_id for record in first.records]


def test_refresh_bypasses_cache(library: Library, settings: Settings) -> None:
    source = FakeSource([PaperRecord(title="Cached", doi="10.1000/c")])
    engine = _engine(library, settings, {"a": source})
    query = SearchQuery(text="topic", sources=("a",), limit=5)
    engine.run(query)
    engine.run(query, refresh=True)
    assert source.calls == 2


def test_offline_source_is_skipped_with_warning(library: Library, settings: Settings) -> None:
    source = FakeSource([], error=OfflineError("no network"))
    result = _engine(library, settings, {"a": source}).run(SearchQuery(text="topic", sources=("a",), limit=5))
    assert result.records == []
    assert any("offline" in warning for warning in result.warnings)
    assert result.sources[0].skipped


def test_unconfigured_source_warns(library: Library, settings: Settings) -> None:
    result = _engine(library, settings, {}).run(SearchQuery(text="topic", sources=("ghost",), limit=5))
    assert any("not configured" in warning for warning in result.warnings)


def test_empty_result_is_not_cached(library: Library, settings: Settings) -> None:
    source = FakeSource([])
    engine = _engine(library, settings, {"a": source})
    query = SearchQuery(text="topic", sources=("a",), limit=5)
    engine.run(query)
    engine.run(query)
    assert source.calls == 2


def test_run_is_recorded_for_audit(library: Library, settings: Settings) -> None:
    source = FakeSource([PaperRecord(title="T", doi="10.1000/t")])
    _engine(library, settings, {"a": source}).run(SearchQuery(text="topic", sources=("a",), limit=5))
    runs = library.list_runs()
    assert runs[0]["kind"] == "scout"
    assert runs[0]["payload"]["prisma"]["included"] == 1


def test_default_sources_offline_uses_no_network_clients(offline_settings: Settings) -> None:
    from paperscout.ingest.pipeline import default_sources

    sources = default_sources(offline_settings)
    assert "openalex" not in sources
    assert "arxiv" not in sources


def test_explicit_semantic_scholar_request_is_configured(library: Library, offline_settings: Settings) -> None:
    result = _engine(library, offline_settings, {}).run(
        SearchQuery(text="topic", sources=("semantic_scholar",), limit=5)
    )
    assert not any("not configured" in warning for warning in result.warnings)
    assert any("offline" in warning for warning in result.warnings)
