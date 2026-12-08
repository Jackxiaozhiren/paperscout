"""arXiv client: Atom parsing and the hard 3-second throttle."""

from __future__ import annotations

import httpx
import pytest

from paperscout.config import ARXIV_MIN_INTERVAL_SECONDS, Settings
from paperscout.errors import OfflineError, SourceError
from paperscout.models import SearchQuery
from paperscout.ratelimit import FakeClock
from paperscout.sources.arxiv import ArxivClient, build_search_expression


def _client(settings: Settings, handler, clock: FakeClock | None = None) -> ArxivClient:
    return ArxivClient(settings, clock=clock or FakeClock(), transport=httpx.MockTransport(handler))


def test_parse_fixture(fixture_text, settings: Settings) -> None:
    client = _client(settings, lambda request: httpx.Response(200, text=fixture_text("arxiv_feed.xml")))
    records = client.parse_feed(fixture_text("arxiv_feed.xml"))
    assert len(records) >= 2
    first = records[0]
    assert first.arxiv_id and "." in first.arxiv_id
    assert first.verifiable
    assert first.title
    assert first.abstract
    assert first.year and 2000 < first.year < 2100
    assert first.source.value == "arxiv"


def test_throttle_between_requests(fixture_text, settings: Settings) -> None:
    clock = FakeClock()
    xml = fixture_text("arxiv_feed.xml")
    client = _client(settings, lambda request: httpx.Response(200, text=xml), clock)
    client.search(SearchQuery(text="retrieval augmented generation", limit=2))
    client.search(SearchQuery(text="retrieval augmented generation", limit=2))
    assert clock.sleeps, "second request must wait"
    assert clock.sleeps[0] >= ARXIV_MIN_INTERVAL_SECONDS


def test_search_expression_includes_categories_and_dates() -> None:
    query = SearchQuery(text="graph retrieval", since=2022, until=2024, categories=("cs.LG", "cs.CL"))
    expression = build_search_expression(query)
    assert 'all:"graph retrieval"' in expression
    assert "cat:cs.LG" in expression
    assert "submittedDate:[202201010000 TO 202412312359]" in expression
    assert " AND " in expression


def test_retries_on_server_error(fixture_text, settings: Settings) -> None:
    xml = fixture_text("arxiv_feed.xml")
    calls = {"n": 0}
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, text=xml)

    client = _client(settings, handler, clock)
    result = client.search(SearchQuery(text="retrieval augmented generation", limit=2))
    assert result.records
    assert calls["n"] == 2
    assert 1.0 in clock.sleeps


def test_malformed_feed_raises(settings: Settings) -> None:
    client = _client(settings, lambda request: httpx.Response(200, text="<not-xml"))
    with pytest.raises(SourceError):
        client.parse_feed("<not-xml")


def test_offline(offline_settings: Settings) -> None:
    client = _client(offline_settings, lambda request: httpx.Response(200, text=""))
    with pytest.raises(OfflineError):
        client.search(SearchQuery(text="xy", limit=1))


def test_year_filter_rejects_out_of_window(fixture_text, settings: Settings) -> None:
    xml = fixture_text("arxiv_feed.xml")
    client = _client(settings, lambda request: httpx.Response(200, text=xml))
    result = client.search(SearchQuery(text="retrieval augmented generation", since=2099, limit=5))
    assert result.records == []
    assert result.notes


def test_fetch_by_id(settings: Settings, fixture_text) -> None:
    xml = fixture_text("arxiv_feed.xml")
    client = _client(settings, lambda request: httpx.Response(200, text=xml))
    record = client.fetch_by_id("2101.00001v3")
    assert record is not None
    assert record.arxiv_id
