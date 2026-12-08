"""Flaw mining: verbatim evidence, precision tiers, reviewer path, persistence."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from paperscout.gaps.flawminer import FlawMiner
from paperscout.gaps.taxonomy import load_taxonomy
from paperscout.models import PaperRecord
from paperscout.sources.local_openreview import FlawProfile, FlawSample
from paperscout.storage.library import Library


def _record(abstract: str, **overrides) -> PaperRecord:
    payload = {
        "title": "A Study of Retrieval Grounding",
        "abstract": abstract,
        "doi": "10.1000/mine",
        "year": 2024,
    }
    payload.update(overrides)
    return PaperRecord(**payload)


def _miner(review_profiles: dict[str, FlawProfile] | None = None) -> FlawMiner:
    return FlawMiner(load_taxonomy(use_cache=False), review_profiles=review_profiles)


def test_strong_cue_fires_with_verbatim_evidence() -> None:
    abstract = (
        "We improve retrieval grounding substantially. However, we leave the multilingual setting "
        "to future work and report results from a single seed."
    )
    signals = _miner().mine_record(_record(abstract))
    weights = {}
    for signal in signals:
        weights[signal.class_id] = max(weights.get(signal.class_id, 0.0), signal.weight)
    assert "limitation_unacknowledged" in weights
    assert weights["statistical_fragility"] == 1.0
    strong = [s for s in signals if s.class_id == "statistical_fragility" and s.origin == "abstract_cue_strong"]
    assert strong and "single seed" in strong[0].evidence


def test_no_theoretical_guarantee_maps_to_theory_absent() -> None:
    signals = _miner().mine_record(_record("Our estimator performs well but comes with no theoretical guarantee."))
    assert any(signal.class_id == "theory_absent" for signal in signals)


def test_field_gap_cue_detects_literature_level_gap() -> None:
    abstract = (
        "Existing research lacks rigorous evaluation of retrieval grounding, and no standard benchmark "
        "has been agreed on. We propose a new dataset."
    )
    signals = _miner().mine_record(_record(abstract))
    classes = {signal.class_id for signal in signals}
    assert {"empirical_scope_insufficient", "metric_invalid"} <= classes
    assert all(signal.origin == "field_gap_cue" for signal in signals if signal.class_id in classes)


def test_weak_cue_requires_limitation_context() -> None:
    positive = _record("The model is a black box that achieves strong accuracy on three benchmarks.")
    limitation = _record("The approach remains a black box, and we cannot explain why it works.")
    assert not any(s.class_id == "mechanism_unexplained" for s in _miner().mine_record(positive))
    assert any(s.class_id == "mechanism_unexplained" for s in _miner().mine_record(limitation))


def test_presentation_complaints_are_filtered_from_abstract_matches() -> None:
    signals = _miner().mine_record(
        _record("The paper is hard to follow in places; however, the results are clear.")
    )
    assert not any(signal.class_id == "clarity_writing" for signal in signals)


def test_reviewer_weaknesses_become_signals_with_quotes() -> None:
    profile = FlawProfile(paper_key="abcDEF1234")
    profile.add(
        FlawSample(
            paper_key="abcDEF1234",
            class_id="ablation_missing",
            text="No ablation isolates the retriever from the generator.",
            year=2026,
            note_id="n1",
        )
    )
    record = _record("A perfectly positive abstract with no hedging whatsoever.", openreview_forum="abcDEF1234")
    signals = _miner({"abcDEF1234": profile}).mine_record(record)
    reviewer = [signal for signal in signals if signal.origin == "reviewer_weakness"]
    assert len(reviewer) == 1
    assert "No ablation isolates" in reviewer[0].evidence
    assert reviewer[0].weight == 0.35


def test_reviewer_signal_requires_matching_forum() -> None:
    profile = FlawProfile(paper_key="other")
    profile.add(FlawSample(paper_key="other", class_id="ablation_missing", text="x" * 40))
    record = _record("Positive abstract.", openreview_forum="abcDEF1234")
    assert not _miner({"other": profile}).mine_record(record)


def test_mine_aggregates_counts_and_coverage() -> None:
    records = [
        _record("We leave robustness to future work.", doi="10.1000/a"),
        _record("Nothing to report here.", doi="10.1000/b"),
        _record("Results come from a single run on one dataset.", doi="10.1000/c"),
    ]
    report = _miner().mine(records)
    assert report.papers_seen == 3
    assert report.papers_with_signal == 2
    assert report.coverage == 2 / 3
    assert report.class_counts["limitation_unacknowledged"] == 1
    assert report.taxonomy_provenance.startswith("snapshot:")


def test_mine_persists_signals_per_origin(tmp_path: Path) -> None:
    library = Library(path=tmp_path / "lib.duckdb")
    try:
        record = _record("We leave robustness to future work and report a single seed.", doi="10.1000/p")
        library.upsert([record])
        _miner().mine([record], library=library)
        flaws = library.flaws_for(record.canonical_id)
        assert flaws
        assert all(flaw["origin"] in {"abstract_cue_strong", "abstract_cue_weak", "field_gap_cue", "taxonomy_match"} for flaw in flaws)
        # Re-mining replaces rather than duplicates.
        _miner().mine([record], library=library)
        assert len(library.flaws_for(record.canonical_id)) == len(flaws)
    finally:
        library.close()


def test_empty_abstract_is_safe() -> None:
    signals = _miner().mine_record(_record(""))
    assert signals == []


def test_unknown_review_class_is_ignored() -> None:
    profile = FlawProfile(paper_key="abcDEF1234")
    profile.add(FlawSample(paper_key="abcDEF1234", class_id="not_in_taxonomy", text="x" * 40))
    record = _record("Positive abstract.", openreview_forum="abcDEF1234")
    assert not any(signal.origin == "reviewer_weakness" for signal in _miner({"abcDEF1234": profile}).mine_record(record))


def test_report_as_dict_serialisable() -> None:
    import json

    report = _miner().mine([_record("We leave this to future work.")])
    json.dumps(report.as_dict())
    assert isinstance(report.class_counts, Counter)
