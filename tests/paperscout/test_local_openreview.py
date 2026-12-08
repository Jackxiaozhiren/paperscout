"""Local OpenReview adapter: graceful degradation and real review evidence."""

from __future__ import annotations

import json
from pathlib import Path

from paperscout.config import Settings
from paperscout.models import SearchQuery
from paperscout.sources.local_openreview import LocalOpenReviewAdapter


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _papers(path: Path) -> None:
    _write_jsonl(
        path,
        [
            {
                "id": "abcDEF1234",
                "title": "Faithful Retrieval Augmented Generation",
                "authors": "Ada Lovelace, Alan Turing",
                "abstract": "We study faithfulness in retrieval-augmented generation under distribution shift.",
                "year": "2026",
                "decision": "Accept (Poster)",
                "conference": "ICLR",
            },
            {
                "id": "zzzYYY9999",
                "title": "Protein Folding with Equivariant Networks",
                "authors": "Rosalind Franklin",
                "abstract": "We predict protein structures with equivariant graph networks.",
                "year": "2026",
                "decision": "Reject",
                "conference": "ICLR",
            },
        ],
    )


def _units(path: Path) -> None:
    _write_jsonl(
        path,
        [
            {
                "paper_id": "abcDEF1234",
                "note_id": "n1",
                "year": "2026",
                "region_kind": "weakness",
                "text": "The evaluation omits an ablation of the retrieval component, so attribution is unclear.",
                "classes": ["ablation_missing"],
                "top1": "ablation_missing",
            },
            {
                "paper_id": "abcDEF1234",
                "note_id": "n1",
                "year": "2026",
                "region_kind": "weakness",
                "text": "Results are reported from a single seed without error bars.",
                "classes": ["statistical_fragility"],
                "top1": "statistical_fragility",
            },
            {
                "paper_id": "abcDEF1234",
                "note_id": "n2",
                "year": "2026",
                "region_kind": "weakness",
                "text": "The paper should discuss the cost of retrieval latency more carefully.",
                "classes": [],
                "top1": "unassigned",
            },
            {
                "paper_id": "abcDEF1234",
                "note_id": "n3",
                "year": "2026",
                "region_kind": "strength",
                "text": "The problem is important and the writing is clear.",
                "classes": ["praise_or_nonflaw"],
                "top1": "praise_or_nonflaw",
            },
        ],
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(offline=True, cache_dir=tmp_path / "cache", local_data_dir=tmp_path / "data", llm=False)


def test_missing_files_are_a_graceful_skip(tmp_path: Path) -> None:
    adapter = LocalOpenReviewAdapter(_settings(tmp_path))
    assert not adapter.available
    result = adapter.search(SearchQuery(text="anything", limit=5))
    assert result.skipped
    assert "not found" in (result.skip_reason or "")
    assert adapter.flaw_profiles() == {}


def test_search_reads_papers_and_filters_by_tokens(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _papers(data / "ICLR_2026.jsonl")
    adapter = LocalOpenReviewAdapter(_settings(tmp_path))
    assert adapter.available
    result = adapter.search(SearchQuery(text="retrieval faithfulness", limit=5))
    assert len(result.records) == 1
    record = result.records[0]
    assert record.canonical_id == "openreview:abcDEF1234"
    assert record.venue_tier.value == "top"
    assert record.authors == ["Ada Lovelace", "Alan Turing"]
    miss = adapter.search(SearchQuery(text="quantum chromodynamics", limit=5))
    assert miss.records == []


def test_flaw_profiles_aggregate_labelled_weaknesses(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _units(data / "review_weaknesses_classified.jsonl")
    adapter = LocalOpenReviewAdapter(_settings(tmp_path))
    profiles = adapter.flaw_profiles()
    assert set(profiles) == {"abcDEF1234"}
    profile = profiles["abcDEF1234"]
    assert profile.counts["ablation_missing"] == 1
    assert profile.counts["statistical_fragility"] == 1
    assert profile.counts["praise_or_nonflaw"] == 0  # strengths are not weaknesses
    assert profile.units_seen == 2


def test_samples_are_verbatim_and_capped(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _units(data / "review_weaknesses_classified.jsonl")
    profile = LocalOpenReviewAdapter(_settings(tmp_path)).flaw_profiles()["abcDEF1234"]
    sample = profile.samples["ablation_missing"][0]
    assert "omits an ablation" in sample.text
    assert sample.note_id == "n1"
    assert sample.year == 2026


def test_malformed_lines_are_skipped(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "ICLR_2026.jsonl").write_text('{"garbage": \nnot json\n{"id":"x","title":"T"}', encoding="utf-8")
    adapter = LocalOpenReviewAdapter(_settings(tmp_path))
    result = adapter.search(SearchQuery(text="anything", limit=5))
    assert isinstance(result.records, list)


def test_max_lines_is_respected(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    rows = [
        {
            "paper_id": "p1",
            "region_kind": "weakness",
            "text": f"Sentence number {i} is long enough to be a weakness unit.",
            "classes": ["clarity_writing"],
        }
        for i in range(50)
    ]
    _write_jsonl(data / "review_weaknesses_classified.jsonl", rows)
    adapter = LocalOpenReviewAdapter(_settings(tmp_path), max_lines=10)
    profile = adapter.flaw_profiles()["p1"]
    assert profile.units_seen == 10
