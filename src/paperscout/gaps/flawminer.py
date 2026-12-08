"""Flaw mining over abstracts and real reviewer weaknesses.

The miner produces *signals*, not verdicts: each signal names the taxonomy class, a
weight, the verbatim sentence (or reviewer note) that triggered it, and which instrument
fired. Downstream code aggregates weights; nothing here invents a limitation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from paperscout.gaps.flaw_signals import (
    ABSTRACT_CUES,
    FIELD_GAP_CUES,
    limitation_sentences,
    split_sentences,
)
from paperscout.gaps.taxonomy import Taxonomy
from paperscout.models import PaperRecord
from paperscout.sources.local_openreview import FlawProfile
from paperscout.storage.library import Library

__all__ = ["FlawMiner", "FlawSignal", "MineReport", "MinedProfile"]

_WEIGHTS = {"strong": 1.0, "weak": 0.55, "field_gap": 0.85, "taxonomy": 0.45}

# Presentation complaints are real reviewer output but they are not research gaps.
# Applying them to abstracts produces noise ("clarity" fires on "hard to follow"),
# so the frozen-matcher path is restricted to content flaws.
_PRESENTATION_ONLY = frozenset(
    {
        "clarity_writing",
        "figure_table_quality",
        "reference_list_text",
        "praise_or_nonflaw",
        "reviewer_verifiability_limit",
        "clarification_request",
        "redundancy_or_length",
        "novelty_limited",
    }
)


@dataclass(frozen=True)
class FlawSignal:
    """One auditable piece of evidence that a flaw class applies to a paper."""

    class_id: str
    weight: float
    evidence: str
    origin: str


@dataclass
class MinedProfile:
    """All flaw signals for one paper."""

    canonical_id: str
    title: str
    signals: list[FlawSignal] = field(default_factory=list)

    @property
    def class_ids(self) -> list[str]:
        return list(dict.fromkeys(signal.class_id for signal in self.signals))

    @property
    def weights(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for signal in self.signals:
            out[signal.class_id] = max(out.get(signal.class_id, 0.0), signal.weight)
        return out


@dataclass
class MineReport:
    """Corpus-level mining outcome."""

    profiles: dict[str, MinedProfile]
    class_counts: Counter[str]
    class_weights: dict[str, float]
    papers_seen: int
    papers_with_signal: int
    taxonomy_provenance: str
    review_evidence_papers: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.papers_with_signal / self.papers_seen if self.papers_seen else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "papers_seen": self.papers_seen,
            "papers_with_signal": self.papers_with_signal,
            "coverage": round(self.coverage, 4),
            "taxonomy_provenance": self.taxonomy_provenance,
            "review_evidence_papers": self.review_evidence_papers,
            "class_counts": dict(self.class_counts.most_common()),
            "class_weights": {key: round(value, 4) for key, value in sorted(self.class_weights.items())},
            "notes": self.notes,
        }


class FlawMiner:
    """Mine abstract cues, taxonomy matches and reviewer weaknesses."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        *,
        review_profiles: dict[str, FlawProfile] | None = None,
        min_sentence_length: int = 20,
    ) -> None:
        self.taxonomy = taxonomy
        self.review_profiles = review_profiles or {}
        self.min_sentence_length = min_sentence_length

    # -- per paper ---------------------------------------------------------
    def mine_record(self, record: PaperRecord) -> list[FlawSignal]:
        signals: dict[tuple[str, str], FlawSignal] = {}
        sentences = split_sentences(record.abstract)
        limitation = set(limitation_sentences(sentences))
        abstract_text = " ".join(sentences)

        def add(cue: Any, evidence: str, weight: float, origin: str) -> None:
            key = (cue.class_id, origin)
            existing = signals.get(key)
            if existing is None or weight > existing.weight:
                signals[key] = FlawSignal(
                    class_id=cue.class_id,
                    weight=weight,
                    evidence=f"{evidence[:280]} [{cue.rationale}]",
                    origin=origin,
                )

        for cue in ABSTRACT_CUES:
            if cue.class_id not in self.taxonomy.classes or cue.class_id in _PRESENTATION_ONLY:
                continue
            pattern = cue.compiled
            for sentence in sentences:
                if cue.tier == "weak" and sentence not in limitation:
                    continue
                if pattern.search(sentence):
                    add(cue, sentence, _WEIGHTS[cue.tier], f"abstract_cue_{cue.tier}")
                    break
        for cue in FIELD_GAP_CUES:
            if cue.class_id not in self.taxonomy.classes or cue.class_id in _PRESENTATION_ONLY:
                continue
            match = cue.compiled.search(abstract_text)
            if match:
                start = max(0, match.start() - 120)
                quote = abstract_text[start : match.end() + 160]
                add(cue, quote, _WEIGHTS["field_gap"], "field_gap_cue")
        # The frozen complaint-shape matcher, applied only to hedged sentences and only
        # to content flaws (see _PRESENTATION_ONLY).
        for sentence in limitation:
            for class_id in self.taxonomy.assign(sentence):
                if class_id in _PRESENTATION_ONLY:
                    continue
                key = (class_id, "taxonomy_match")
                if key not in signals:
                    signals[key] = FlawSignal(
                        class_id=class_id,
                        weight=_WEIGHTS["taxonomy"],
                        evidence=f"{sentence[:280]} [frozen 35-class matcher]",
                        origin="taxonomy_match",
                    )
        review = self._review_signals(record)
        for signal in review:
            signals[(signal.class_id, signal.origin)] = signal
        ordered = sorted(signals.values(), key=lambda signal: (-signal.weight, signal.class_id, signal.origin))
        return ordered

    def _review_signals(self, record: PaperRecord) -> list[FlawSignal]:
        forum = record.openreview_forum
        if not forum:
            return []
        profile = self.review_profiles.get(forum)
        if profile is None:
            return []
        out: list[FlawSignal] = []
        for class_id, count in profile.counts.items():
            if class_id not in self.taxonomy.classes:
                continue
            samples = profile.samples.get(class_id) or []
            evidence = (
                f"reviewer: {samples[0].text[:240]}"
                if samples
                else f"{count} labelled reviewer weakness(es)"
            )
            out.append(
                FlawSignal(
                    class_id=class_id,
                    weight=min(1.5, 0.35 * count),
                    evidence=evidence,
                    origin="reviewer_weakness",
                )
            )
        return out

    # -- corpus ------------------------------------------------------------
    def mine(
        self,
        records: Iterable[PaperRecord],
        *,
        library: Library | None = None,
        persist: bool = True,
    ) -> MineReport:
        profiles: dict[str, MinedProfile] = {}
        counts: Counter[str] = Counter()
        weights: dict[str, float] = {}
        papers_seen = 0
        with_signal = 0
        review_papers = 0
        for record in records:
            papers_seen += 1
            signals = self.mine_record(record)
            profiles[record.canonical_id] = MinedProfile(
                canonical_id=record.canonical_id, title=record.title, signals=signals
            )
            if signals:
                with_signal += 1
            if any(signal.origin == "reviewer_weakness" for signal in signals):
                review_papers += 1
            by_class: dict[str, float] = {}
            for signal in signals:
                by_class[signal.class_id] = max(by_class.get(signal.class_id, 0.0), signal.weight)
            for class_id, weight in by_class.items():
                counts[class_id] += 1
                weights[class_id] = weights.get(class_id, 0.0) + weight
            if persist and library is not None and signals:
                by_origin: dict[str, list[tuple[str, float, str]]] = {}
                for signal in signals:
                    by_origin.setdefault(signal.origin, []).append(
                        (signal.class_id, signal.weight, signal.evidence)
                    )
                for origin, observations in by_origin.items():
                    library.add_flaws(record.canonical_id, observations, origin=origin)
        notes: list[str] = []
        if not self.review_profiles:
            notes.append("no local OpenReview weakness corpus: signals come from abstracts only")
        return MineReport(
            profiles=profiles,
            class_counts=counts,
            class_weights=weights,
            papers_seen=papers_seen,
            papers_with_signal=with_signal,
            taxonomy_provenance=self.taxonomy.provenance,
            review_evidence_papers=review_papers,
            notes=notes,
        )
