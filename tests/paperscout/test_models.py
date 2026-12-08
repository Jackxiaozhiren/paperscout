"""Model invariants: canonical id derivation, verifiability, query hashing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from paperscout.enums import Source, VenueTier
from paperscout.models import PaperRecord, SearchQuery


def test_canonical_id_is_derived_from_strongest_identifier() -> None:
    record = PaperRecord(
        doi="https://doi.org/10.1000/ABC",
        arxiv_id="2101.00001v2",
        openalex_id="https://openalex.org/W1234567",
        title="  Retrieval   Augmented   Generation  ",
        year=2021,
        venue="NeurIPS",
    )
    assert record.canonical_id == "doi:10.1000/abc"
    assert record.title == "Retrieval Augmented Generation"
    assert record.verifiable


def test_supplied_canonical_id_is_corrected_to_priority_order() -> None:
    record = PaperRecord(
        canonical_id="openalex:W1234567",
        doi="10.1000/abc",
        title="T",
    )
    assert record.canonical_id == "doi:10.1000/abc"


def test_title_only_record_is_not_citable() -> None:
    record = PaperRecord(title="An Unidentifiable Draft")
    assert record.canonical_id.startswith("title:")
    assert not record.verifiable


def test_venue_tier_inferred_and_overridable() -> None:
    inferred = PaperRecord(title="T", venue="International Conference on Learning Representations")
    assert inferred.venue_tier is VenueTier.TOP
    explicit = PaperRecord(title="T", venue="Some Venue", venue_tier=VenueTier.STRONG)
    assert explicit.venue_tier is VenueTier.STRONG


@pytest.mark.parametrize("year", [1899, 2101])
def test_implausible_year_rejected(year: int) -> None:
    with pytest.raises(ValidationError):
        PaperRecord(title="T", year=year, doi="10.1000/abc")


def test_year_zero_becomes_none() -> None:
    assert PaperRecord(title="T", year=0, doi="10.1000/abc").year is None


def test_authors_deduplicated_preserving_order() -> None:
    record = PaperRecord(title="T", doi="10.1000/abc", authors=["Ada Lovelace", " ada lovelace ", "Alan Turing"])
    assert record.authors == ["Ada Lovelace", "Alan Turing"]


def test_dedupe_keys_cover_all_identifiers_and_fingerprint() -> None:
    record = PaperRecord(
        title="T",
        year=2024,
        doi="10.1000/abc",
        arxiv_id="2101.00001",
        openalex_id="W1234567",
        openreview_forum="abcDEF1234",
    )
    keys = record.dedupe_keys()
    assert {"doi:10.1000/abc", "arxiv:2101.00001", "openalex:W1234567", "openreview:abcDEF1234"} <= keys
    assert any(key.startswith("title:") for key in keys)


def test_primary_url_prefers_doi_then_arxiv() -> None:
    assert PaperRecord(title="T", doi="10.1000/abc").primary_url == "https://doi.org/10.1000/abc"
    assert PaperRecord(title="T", arxiv_id="2101.00001").primary_url == "https://arxiv.org/abs/2101.00001"
    assert PaperRecord(title="T", openreview_forum="abcDEF1234").primary_url.endswith("abcDEF1234")


def test_query_hash_is_order_insensitive_and_meaning_sensitive() -> None:
    one = SearchQuery(text="RAG evaluation", sources=("arxiv", "openalex"))
    two = SearchQuery(text="rag  evaluation", sources=("openalex", "arxiv"))
    assert one.query_hash == two.query_hash
    three = SearchQuery(text="RAG evaluation", sources=("openalex",), limit=10)
    assert one.query_hash != three.query_hash


def test_query_window_validated() -> None:
    with pytest.raises(ValidationError):
        SearchQuery(text="x", since=2024, until=2020)
    with pytest.raises(ValidationError):
        SearchQuery(text=" ")
    with pytest.raises(ValidationError):
        SearchQuery(text="valid", limit=0)


def test_short_citation_handles_missing_fields() -> None:
    record = PaperRecord(title="T", authors=["Ada Lovelace"], year=2024)
    assert "Lovelace" in record.short_citation()
    assert "n.d." in PaperRecord(title="T").short_citation()


def test_source_enum_serialises_to_plain_string() -> None:
    record = PaperRecord(title="T", doi="10.1000/abc", source=Source.ARXIV)
    assert record.to_dict()["source"] == "arxiv"
