"""Gap matrix and research-path planning."""

from __future__ import annotations

import pytest

from paperscout.gaps.flawminer import FlawMiner
from paperscout.gaps.matrix import CELL_RED_MIN_PAPERS, build_gap_matrix
from paperscout.gaps.paths import plan_paths
from paperscout.gaps.taxonomy import load_taxonomy
from paperscout.lexicon import BENCHMARKS
from paperscout.models import PaperRecord


def _rag(title: str, abstract: str, doi: str, citations: int = 10, year: int = 2023) -> PaperRecord:
    return PaperRecord(
        title=title,
        abstract=abstract,
        doi=doi,
        year=year,
        venue="NeurIPS",
        citation_count=citations,
    )


def _corpus() -> list[PaperRecord]:
    records = [
        _rag(
            "Retrieval Augmented Generation with Single-Seed Evidence",
            "Retrieval augmented generation improves grounding. Results come from a single seed without error bars.",
            "10.1000/rag1",
            citations=90,
        ),
        _rag(
            "Retrieval Augmented Generation under a Single Run",
            "Retrieval augmented generation is evaluated on one split, a single run without confidence intervals.",
            "10.1000/rag2",
            citations=70,
        ),
        _rag(
            "Retrieval Augmented Generation with One Seed",
            "Retrieval augmented generation results use a single trial and no error bars.",
            "10.1000/rag3",
            citations=60,
        ),
        _rag(
            "Retrieval Augmented Generation without Variance",
            "Retrieval augmented generation is measured without confidence intervals or error bars.",
            "10.1000/rag4",
            citations=50,
        ),
        _rag(
            "Retrieval Augmented Generation Theory Gap",
            "Retrieval augmented generation is popular but there is no theoretical guarantee for the estimator.",
            "10.1000/rag5",
            citations=40,
        ),
        _rag(
            "Retrieval Augmented Generation Baseline",
            "Retrieval augmented generation improves factuality on open-domain question answering.",
            "10.1000/rag6",
            citations=30,
        ),
        _rag(
            "Benchmarking Retrieval Grounding",
            "We benchmark retrieval grounding systems on BEIR with a human evaluation protocol.",
            "10.1000/eval1",
            citations=80,
        ),
        _rag(
            "An Evaluation Suite for Grounding",
            "We build an evaluation suite for grounding and compare six systems on Natural Questions.",
            "10.1000/eval2",
            citations=60,
        ),
        _rag(
            "Measuring Grounding Quality",
            "We measure grounding quality with a new metric and report human evaluation results.",
            "10.1000/eval3",
            citations=45,
        ),
        _rag(
            "Evaluating Grounding at Scale",
            "We evaluate grounding at scale using a benchmark of 10k examples.",
            "10.1000/eval4",
            citations=35,
        ),
        _rag(
            "Evaluating Retrieval Systems",
            "We evaluate retrieval systems on MS MARCO and report latency.",
            "10.1000/eval5",
            citations=25,
        ),
        _rag(
            "A Survey of Retrieval Augmented Generation",
            "A survey of retrieval augmented generation, covering systems and evaluation.",
            "10.1000/survey",
            citations=500,
        ),
    ]
    return records


@pytest.fixture
def matrix_data():
    records = _corpus()
    taxonomy = load_taxonomy(use_cache=False)
    report = FlawMiner(taxonomy).mine(records)
    matrix = build_gap_matrix(records, report.profiles)
    return records, report, matrix, taxonomy


def test_methods_exclude_surveys(matrix_data) -> None:
    _records, _report, matrix, _taxonomy = matrix_data
    assert "survey" not in matrix.methods
    assert matrix.unmapped_papers >= 1
    assert matrix.methods["retrieval_augmentation"] >= 6


def test_red_ocean_cell_detected(matrix_data) -> None:
    _records, _report, matrix, _taxonomy = matrix_data
    reds = {(cell.method, cell.column) for cell in matrix.red_ocean}
    assert ("retrieval_augmentation", "statistical_fragility") in reds
    cell = next(cell for cell in matrix.red_ocean if cell.column == "statistical_fragility")
    assert cell.papers >= CELL_RED_MIN_PAPERS
    assert cell.prevalence >= 0.25


def test_candidate_gap_detected_in_family_without_the_flaw(matrix_data) -> None:
    _records, _report, matrix, _taxonomy = matrix_data
    gaps = {(cell.method, cell.column) for cell in matrix.candidate_gaps}
    assert ("evaluation", "statistical_fragility") in gaps
    cell = next(cell for cell in matrix.candidate_gaps if cell.method == "evaluation")
    assert cell.papers == 0
    assert cell.gap_score >= 0.30
    assert cell.evidence_ids == ()


def test_settings_columns_present(matrix_data) -> None:
    _records, _report, matrix, _taxonomy = matrix_data
    settings = [cell for cell in matrix.cells if cell.column_kind == "setting"]
    assert settings
    assert any(cell.column in {"BEIR", "Natural Questions", "MS MARCO", "human_evaluation", "standard_benchmark"} for cell in settings)


def test_matrix_serialisable(matrix_data) -> None:
    import json

    _records, _report, matrix, _taxonomy = matrix_data
    payload = matrix.as_dict()
    json.dumps(payload)
    assert payload["papers"] == 12
    assert payload["cells"]


def test_thresholds_are_documented(matrix_data) -> None:
    _records, _report, matrix, _taxonomy = matrix_data
    assert any("red_ocean needs" in note for note in matrix.notes)


def test_paths_have_verifiable_baselines_and_kill_criteria(matrix_data) -> None:
    records, _report, matrix, taxonomy = matrix_data
    paths = plan_paths(matrix, records, taxonomy)
    assert 1 <= len(paths) <= 3
    for path in paths:
        assert path.baselines
        for baseline in path.baselines:
            assert baseline.canonical_id.split(":")[0] in {"doi", "arxiv", "openalex", "openreview"}
            assert baseline.url
        assert len(path.kill_criteria) == 4
        assert "stop_if" not in path.hypothesis
        assert path.datasets == [] or all(name in BENCHMARKS for name in path.datasets)
        assert path.experiments


def test_baselines_never_are_surveys(matrix_data) -> None:
    records, _report, matrix, taxonomy = matrix_data
    for path in plan_paths(matrix, records, taxonomy):
        for baseline in path.baselines:
            assert "survey" not in baseline.title.lower()


def test_path_hypothesis_names_a_real_baseline(matrix_data) -> None:
    records, _report, matrix, taxonomy = matrix_data
    paths = plan_paths(matrix, records, taxonomy)
    first = paths[0]
    assert any(baseline.title in first.hypothesis for baseline in first.baselines)


def test_paths_are_deterministic(matrix_data) -> None:
    records, _report, matrix, taxonomy = matrix_data
    one = [path.as_dict() for path in plan_paths(matrix, records, taxonomy)]
    two = [path.as_dict() for path in plan_paths(matrix, records, taxonomy)]
    assert one == two


def test_no_paths_without_verifiable_baselines() -> None:
    record = PaperRecord(title="Retrieval Augmented Generation Study", abstract="retrieval augmented generation")
    taxonomy = load_taxonomy(use_cache=False)
    report = FlawMiner(taxonomy).mine([record])
    matrix = build_gap_matrix([record], report.profiles)
    paths = plan_paths(matrix, [record], taxonomy)
    assert paths == []
