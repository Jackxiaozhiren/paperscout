"""OpenAlex client against recorded fixtures (no sockets)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from paperscout.config import Settings
from paperscout.errors import OfflineError, SourceError
from paperscout.models import SearchQuery
from paperscout.ratelimit import FakeClock
from paperscout.sources.openalex import OpenAlexClient, reconstruct_abstract


def _client(settings: Settings, handler: Any, clock: FakeClock | None = None) -> OpenAlexClient:
    return OpenAlexClient(
        settings,
        clock=clock or FakeClock(),
        transport=httpx.MockTransport(handler),
    )


def test_reconstruct_abstract_orders_words() -> None:
    inverted = {"world": [1], "hello": [0], "again": [2]}
    assert reconstruct_abstract(inverted) == "hello world again"
    assert reconstruct_abstract(None) == ""


def test_search_parses_fixture(settings: Settings, fixture_text: Any) -> None:
    payload = fixture_text("openalex_search.json")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=payload)

    client = _client(settings, handler)
    result = client.search(SearchQuery(text="retrieval augmented generation", limit=3))
    assert len(result.records) == 3
    assert result.fetched >= 3
    first = result.records[0]
    assert first.verifiable
    assert first.title
    assert first.abstract
    assert first.source.value == "openalex"
    assert any("matching works" in note for note in result.notes)


def test_filters_are_serialised(settings: Settings, fixture_text: Any) -> None:
    payload = fixture_text("openalex_search.json")
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(200, text=payload)

    client = _client(settings, handler)
    client.search(SearchQuery(text="rag", since=2021, until=2024, min_citations=5, limit=2))
    params = dict(seen[0].params)
    assert "from_publication_date:2021-01-01" in params["filter"]
    assert "to_publication_date:2024-12-31" in params["filter"]
    assert "cited_by_count:>5" in params["filter"]
    assert params["page"] == "1"


def test_retry_after_is_honoured(settings: Settings, fixture_text: Any) -> None:
    payload = fixture_text("openalex_search.json")
    calls = {"n": 0}
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, text=payload)

    client = _client(settings, handler, clock)
    result = client.search(SearchQuery(text="rag", limit=2))
    assert result.records
    assert clock.sleeps[0] == pytest.approx(7.0)
    assert calls["n"] == 2


def test_401_mentions_api_key(settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    client = _client(settings, handler)
    with pytest.raises(SourceError) as excinfo:
        client.search(SearchQuery(text="rag", limit=2))
    assert "OPENALEX_API_KEY" in str(excinfo.value)
    assert excinfo.value.status == 401


def test_server_error_exhausts_retries(settings: Settings) -> None:
    clock = FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    client = _client(settings, handler, clock)
    with pytest.raises(SourceError):
        client.search(SearchQuery(text="rag", limit=2))
    assert len(clock.sleeps) == client.http.retry.attempts - 1


def test_offline_raises_before_network(offline_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("must not be called")

    client = _client(offline_settings, handler)
    with pytest.raises(OfflineError):
        client.search(SearchQuery(text="rag", limit=1))


def test_parse_work_handles_missing_fields() -> None:
    client = OpenAlexClient.__new__(OpenAlexClient)
    assert client.parse_work({"display_name": ""}) is None
    record = client.parse_work(
        {
            "display_name": "  A   Title  ",
            "id": "https://openalex.org/W1234567",
            "doi": "https://doi.org/10.1000/XYZ",
            "ids": {"arxiv": "https://arxiv.org/abs/2101.00001"},
            "publication_year": 2023,
            "cited_by_count": 4,
            "authorships": [{"author": {"display_name": "Ada"}}, {"raw_author_name": "Alan"}],
            "primary_location": {"source": {"display_name": "ICML"}, "landing_page_url": "https://x"},
            "referenced_works": ["https://openalex.org/W7654321"],
            "abstract_inverted_index": {"hi": [0]},
        }
    )
    assert record is not None
    assert record.title == "A Title"
    assert record.doi == "10.1000/xyz"
    assert record.arxiv_id == "2101.00001"
    assert record.authors == ["Ada", "Alan"]
    assert record.references == ["openalex:W7654321"]
    assert record.abstract == "hi"


def test_venue_filter_is_applied_client_side(settings: Settings) -> None:
    body = {
        "meta": {"count": 2},
        "results": [
            {
                "display_name": "In Scope",
                "id": "https://openalex.org/W1111111",
                "primary_location": {"source": {"display_name": "NeurIPS"}},
            },
            {
                "display_name": "Out of Scope",
                "id": "https://openalex.org/W2222222",
                "primary_location": {"source": {"display_name": "Journal of Widgets"}},
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps(body))

    client = _client(settings, handler)
    result = client.search(SearchQuery(text="xy", venues=("NeurIPS",), limit=5))
    assert [record.title for record in result.records] == ["In Scope"]
