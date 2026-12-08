"""End-to-end falsification against a local OpenReview fixture (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from paperscout.config import Settings
from paperscout.service.api import falsify, scout


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    _write(
        data / "ICLR_2026.jsonl",
        [
            {
                "id": "aaaAAA1111",
                "title": "Self-Reflective Retrieval Augmented Generation with Reflection Tokens",
                "authors": "Ada Lovelace, Alan Turing",
                "abstract": (
                    "We train a retrieval-augmented language model to critique its own generations with "
                    "reflection tokens and decide when to retrieve, evaluated on open-domain QA benchmarks."
                ),
                "year": "2026",
                "decision": "Accept (Poster)",
                "conference": "ICLR",
            },
            {
                "id": "bbbBBB2222",
                "title": "A Benchmark for Retrieval Grounding",
                "authors": "Grace Hopper",
                "abstract": "We benchmark retrieval grounding with human evaluation on BEIR and Natural Questions.",
                "year": "2026",
                "decision": "Reject",
                "conference": "ICLR",
            },
        ],
    )
    _write(
        data / "review_weaknesses_classified.jsonl",
        [
            {
                "paper_id": "aaaAAA1111",
                "note_id": "n1",
                "year": "2026",
                "region_kind": "weakness",
                "text": "The ablation does not isolate the reflection tokens from the retrieval step.",
                "classes": ["ablation_missing"],
                "top1": "ablation_missing",
            },
            {
                "paper_id": "aaaAAA1111",
                "note_id": "n1",
                "year": "2026",
                "region_kind": "weakness",
                "text": "Only a single seed is reported and there are no confidence intervals.",
                "classes": ["statistical_fragility"],
                "top1": "statistical_fragility",
            },
            {
                "paper_id": "bbbBBB2222",
                "note_id": "n2",
                "year": "2026",
                "region_kind": "weakness",
                "text": "The evaluation lacks a standard benchmark for the proposed metric.",
                "classes": ["metric_invalid"],
                "top1": "metric_invalid",
            },
        ],
    )
    return data


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        offline=True,
        cache_dir=tmp_path / "cache",
        local_data_dir=_data_dir(tmp_path),
        llm=False,
    )


IDEA = (
    "Self-reflective retrieval augmented generation that learns to critique its own generations "
    "with reflection tokens and decides when to retrieve"
)


def test_falsify_end_to_end(tmp_path: Path) -> None:
    dossier = falsify(IDEA, out_dir=tmp_path / "audit", settings=_settings(tmp_path), since=2024)
    assert dossier.mode == "falsify"
    assert dossier.records
    assert all(record.verifiable for record in dossier.records)
    assert dossier.ledger is not None
    assert dossier.ledger.verdict in {"pivot_required", "differentiate_required", "novel_signal"}
    assert dossier.report_path.is_file()
    assert dossier.bib_path.read_text().count("@") >= 1
    payload = json.loads(dossier.json_path.read_text())
    assert payload["ledger"]["queries"]
    assert payload["sources"][0]["source"] == "openreview_local"


def test_falsify_uses_local_review_evidence(tmp_path: Path) -> None:
    dossier = falsify(IDEA, out_dir=tmp_path / "audit", settings=_settings(tmp_path), since=2024)
    assert dossier.mine is not None
    assert dossier.mine.review_evidence_papers >= 1
    classes = set(dossier.mine.class_counts)
    assert {"ablation_missing", "statistical_fragility"} & classes
    assert "no local OpenReview weakness corpus" not in " ".join(dossier.mine.notes)


def test_falsify_marks_direct_collision(tmp_path: Path) -> None:
    dossier = falsify(IDEA, out_dir=tmp_path / "audit", settings=_settings(tmp_path), since=2024)
    assert dossier.ledger is not None
    levels = {assessment.level for assessment in dossier.assessments}
    assert "DIRECT_COLLISION" in levels
    row = dossier.ledger.rows[0]
    assert row.verdict in {"saturated", "contested"}
    assert row.direct >= 1 or row.partial >= 1


def test_scout_end_to_end_on_local_corpus(tmp_path: Path) -> None:
    dossier = scout(
        "retrieval augmented generation",
        out_dir=tmp_path / "scout",
        settings=_settings(tmp_path),
        since=2024,
        limit=10,
    )
    assert dossier.records
    assert dossier.matrix is not None
    assert dossier.matrix.methods
    assert dossier.report_path.is_file()
