"""Cross-source de-duplication and merge determinism."""

from __future__ import annotations

from paperscout.enums import Source, VenueTier
from paperscout.models import PaperRecord
from paperscout.storage.dedupe import deduplicate, merge_records


def test_merges_arxiv_and_openalex_views_of_same_paper() -> None:
    arxiv = PaperRecord(
        arxiv_id="2101.00001",
        title="Retrieval Augmented Generation",
        abstract="short",
        authors=["A"],
        year=2021,
        venue="arXiv preprint",
        source=Source.ARXIV,
    )
    openalex = PaperRecord(
        arxiv_id="2101.00001",
        openalex_id="W1234567",
        doi="10.1000/abc",
        title="Retrieval Augmented Generation",
        abstract="a much longer abstract that carries the real content",
        authors=["A", "B"],
        year=2021,
        venue="NeurIPS",
        citation_count=120,
        references=["openalex:W1", "openalex:W2"],
        source=Source.OPENALEX,
    )
    merged, removed = deduplicate([arxiv, openalex])
    assert removed == 1
    only = merged[0]
    assert only.canonical_id == "doi:10.1000/abc"
    assert only.citation_count == 120
    assert only.venue_tier is VenueTier.TOP
    assert len(only.authors) == 2
    assert only.abstract.startswith("a much longer")


def test_dedupes_by_title_when_no_identifier_matches() -> None:
    first = PaperRecord(title="The Same Paper", year=2024, abstract="one", doi="10.1000/a")
    second = PaperRecord(title="the same  paper.", year=2024, abstract="two", arxiv_id="2401.00001")
    merged, removed = deduplicate([first, second])
    assert removed == 1
    # DOI wins, and the arXiv id is preserved as an alias-visible field.
    assert merged[0].canonical_id == "doi:10.1000/a"
    assert merged[0].arxiv_id == "2401.00001"


def test_bridge_record_unions_two_clusters() -> None:
    a = PaperRecord(title="Alpha", doi="10.1000/a", arxiv_id="2101.00001")
    bridge = PaperRecord(title="Alpha", arxiv_id="2101.00001", openalex_id="W1234567")
    b = PaperRecord(title="Alpha", openalex_id="W1234567", openreview_forum="abcDEF1234")
    merged, removed = deduplicate([a, bridge, b])
    assert removed == 2
    assert merged[0].doi == "10.1000/a"
    assert merged[0].openreview_forum == "abcDEF1234"


def test_no_duplicates_returns_input_size() -> None:
    records = [
        PaperRecord(title="One", doi="10.1000/a"),
        PaperRecord(title="Two", doi="10.1000/b"),
    ]
    merged, removed = deduplicate(records)
    assert removed == 0
    assert len(merged) == 2


def test_merge_is_pure_and_symmetric_on_key_fields() -> None:
    left = PaperRecord(title="T", doi="10.1000/a", citation_count=5, abstract="abc")
    right = PaperRecord(title="T", doi="10.1000/a", citation_count=9, abstract="abcdef")
    forward = merge_records(left, right)
    backward = merge_records(right, left)
    assert forward.canonical_id == backward.canonical_id
    assert forward.citation_count == backward.citation_count == 9
    assert forward.abstract == backward.abstract == "abcdef"
    assert left.citation_count == 5  # inputs untouched


def test_preprint_year_does_not_override_published_year() -> None:
    preprint = PaperRecord(title="T", arxiv_id="2101.00001", year=2021, venue="arXiv preprint")
    published = PaperRecord(title="T", arxiv_id="2101.00001", year=2022, venue="ICML")
    merged, _ = deduplicate([preprint, published])
    assert merged[0].year == 2022
    assert merged[0].venue_tier is VenueTier.TOP


def test_merge_caps_concepts_but_keeps_all_references() -> None:
    left = PaperRecord(title="T", doi="10.1000/a", references=["r1"], concepts=[f"c{i}" for i in range(10)])
    right = PaperRecord(title="T", doi="10.1000/a", references=["r2"], concepts=[f"d{i}" for i in range(10)])
    merged = merge_records(left, right)
    assert set(merged.references) == {"r1", "r2"}
    assert len(merged.concepts) <= 12


def test_dedupe_output_sorted_by_citations() -> None:
    low = PaperRecord(title="Low", doi="10.1000/low", citation_count=1)
    high = PaperRecord(title="High", doi="10.1000/high", citation_count=100)
    merged, _ = deduplicate([low, high])
    assert merged[0].citation_count == 100
