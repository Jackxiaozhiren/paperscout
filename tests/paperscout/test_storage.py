"""Library behaviour on both engines (DuckDB default, SQLite fallback)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from paperscout.models import PaperRecord, utcnow
from paperscout.storage.library import Library

ENGINES = ["duckdb", "sqlite"]


@pytest.fixture(params=ENGINES)
def library(request: pytest.FixtureRequest, tmp_path: Path) -> Library:
    db = tmp_path / f"lib-{request.param}.{'duckdb' if request.param == 'duckdb' else 'sqlite'}"
    lib = Library(path=db, engine=request.param)
    assert lib.engine_name == request.param
    yield lib
    lib.close()


def test_insert_and_fetch(library: Library) -> None:
    record = PaperRecord(title="T", doi="10.1000/a", year=2023, citation_count=7)
    stats = library.upsert([record])
    assert stats.inserted == 1
    fetched = library.get(record.canonical_id)
    assert fetched is not None
    assert fetched.title == "T"
    assert library.count() == 1


def test_upsert_is_idempotent_and_merges_new_fields(library: Library) -> None:
    first = PaperRecord(title="T", openalex_id="W1234567", citation_count=3)
    library.upsert([first])
    second = PaperRecord(title="T", openalex_id="W1234567", doi="10.1000/a", citation_count=40, abstract="full")
    stats = library.upsert([second])
    assert library.count() == 1
    assert stats.inserted == 0
    stored = library.get("doi:10.1000/a")
    assert stored is not None
    assert stored.citation_count == 40
    assert stored.abstract == "full"


def test_alias_lookup_by_arxiv_and_doi(library: Library) -> None:
    record = PaperRecord(title="T", doi="10.1000/a", arxiv_id="2101.00001")
    library.upsert([record])
    assert library.find_by_alias("arxiv:2101.00001") is not None
    assert library.find_by_alias("doi:10.1000/a") is not None
    assert library.find_by_alias("doi:10.1000/missing") is None


def test_canonical_upgrade_repoints_aliases(library: Library) -> None:
    oa = PaperRecord(title="T", openalex_id="W1234567", arxiv_id="2101.00001")
    library.upsert([oa])
    upgraded = PaperRecord(title="T", arxiv_id="2101.00001", doi="10.1000/a")
    library.upsert([upgraded])
    assert library.count() == 1
    assert library.get("doi:10.1000/a") is not None
    assert library.get("openalex:W1234567") is None
    assert library.find_by_alias("openalex:W1234567") is not None


def test_query_cache_roundtrip_and_ttl(library: Library) -> None:
    library.cache_put("hash1", {"ids": ["doi:10.1000/a"]})
    assert library.cache_get("hash1") == {"ids": ["doi:10.1000/a"]}
    assert library.cache_get("hash1", ttl_hours=-1) is None
    assert library.cache_clear() == 1
    assert library.cache_get("hash1") is None


def test_bm25_search_ranks_relevant_paper_first(library: Library) -> None:
    library.upsert(
        [
            PaperRecord(title="Retrieval Augmented Generation for Faithfulness", doi="10.1000/rag", abstract="retrieval grounding citations"),
            PaperRecord(title="Diffusion Models for Image Synthesis", doi="10.1000/diff", abstract="denoising diffusion images"),
            PaperRecord(title="Graph Neural Networks", doi="10.1000/gnn", abstract="message passing graphs"),
        ]
    )
    hits = library.search("retrieval augmented faithfulness", limit=2)
    assert hits
    assert hits[0].record.doi == "10.1000/rag"
    assert hits[0].score > 0


def test_similar_returns_neighbours_not_self(library: Library) -> None:
    library.upsert(
        [
            PaperRecord(title="RAG evaluation", doi="10.1000/a", abstract="retrieval augmented generation evaluation"),
            PaperRecord(title="RAG benchmarking", doi="10.1000/b", abstract="retrieval augmented generation benchmark"),
            PaperRecord(title="Protein folding", doi="10.1000/c", abstract="protein structure prediction"),
        ]
    )
    similar = library.similar("doi:10.1000/a", limit=2)
    assert similar
    assert all(hit.record.canonical_id != "doi:10.1000/a" for hit in similar)
    assert similar[0].record.canonical_id == "doi:10.1000/b"


def test_flaws_replaced_per_origin(library: Library) -> None:
    record = PaperRecord(title="T", doi="10.1000/a")
    library.upsert([record])
    library.add_flaws(record.canonical_id, [("baseline_missing", 1.0, "ev1")], origin="abstract_cue_strong")
    library.add_flaws(record.canonical_id, [("baseline_missing", 1.0, "ev2")], origin="abstract_cue_strong")
    flaws = library.flaws_for(record.canonical_id)
    assert len(flaws) == 1
    assert flaws[0]["evidence"] == "ev2"
    library.add_flaws(record.canonical_id, [("overclaim", 0.5, "ev3")], origin="reviewer_weakness")
    assert len(library.all_flaws()) == 2


def test_runs_recorded(library: Library) -> None:
    run_id = library.record_run("scout", {"records": 3})
    runs = library.list_runs()
    assert runs[0]["run_id"] == run_id
    assert runs[0]["payload"]["records"] == 3


def test_stats(library: Library) -> None:
    library.upsert(
        [
            PaperRecord(title="Top", doi="10.1000/a", venue="NeurIPS", year=2020, citation_count=10),
            PaperRecord(title="Pre", arxiv_id="2101.00001", venue="arXiv preprint", year=2023, citation_count=0),
        ]
    )
    stats = library.stats()
    assert stats["papers"] == 2
    assert stats["year_min"] == 2020
    assert stats["by_tier"]["top"] == 1
    assert stats["engine"] == library.engine_name


def test_all_records_limit(library: Library) -> None:
    library.upsert([PaperRecord(title=f"T{i}", doi=f"10.1000/{i}", citation_count=i) for i in range(5)])
    assert len(library.all_records(limit=2)) == 2
    assert library.all_records(limit=2)[0].citation_count == 4


def test_upsert_empty_is_noop(library: Library) -> None:
    stats = library.upsert([])
    assert stats.total == 0
    assert library.count() == 0


def test_unknown_engine_rejected(tmp_path: Path) -> None:
    from paperscout.errors import ConfigurationError

    with pytest.raises(ConfigurationError):
        Library(path=tmp_path / "x.db", engine="postgres")


def test_cache_payload_is_json_serialisable(library: Library) -> None:
    payload = {"ids": ["doi:10.1000/a"], "nested": {"x": [1, 2]}, "when": utcnow().isoformat()}
    library.cache_put("h", payload)
    assert library.cache_get("h") == payload
    assert library.cache_get("h") is not None
    assert (utcnow() - timedelta(hours=1)) < utcnow()
