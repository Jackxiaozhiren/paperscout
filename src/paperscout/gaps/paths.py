"""Executable research-path blueprints.

A path is only emitted for a *candidate gap* cell whose evidence lives in the local
library, and every baseline it names is a real record with a DOI/arXiv/OpenAlex id. The
generator is template-based on purpose: templates can be audited, and they cannot
hallucinate a paper the way a language model can.

Each path carries a one-week falsification test with explicit stop rules, because the
point of a kill-first system is to spend a week disproving the idea, not a quarter
discovering it was already dead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from paperscout.gaps.matrix import GAP_MIN_SCORE, GapMatrix, MatrixCell
from paperscout.gaps.taxonomy import Taxonomy
from paperscout.lexicon import (
    BENCHMARKS,
    detect_families,
    detect_settings,
    family_label,
    is_survey,
    primary_family,
)
from paperscout.models import PaperRecord

__all__ = ["BaselineRef", "KillCriterion", "ResearchPathSpec", "plan_paths"]

_STOPWORD_BENCH = set(BENCHMARKS)


@dataclass(frozen=True)
class BaselineRef:
    """A real paper a new project must beat, with its deterministic identifier."""

    canonical_id: str
    title: str
    year: int | None
    venue: str | None
    citation_count: int
    doi: str | None = None
    arxiv_id: str | None = None
    url: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "canonical_id": self.canonical_id,
            "title": self.title,
            "year": self.year,
            "venue": self.venue,
            "citation_count": self.citation_count,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "url": self.url,
        }


@dataclass(frozen=True)
class KillCriterion:
    """A falsification test with an explicit stop rule."""

    name: str
    test: str
    stop_if: str

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "test": self.test, "stop_if": self.stop_if}


@dataclass
class ResearchPathSpec:
    """One ranked, executable project proposal."""

    rank: int
    method: str
    flaw: str
    flaw_label: str
    title: str
    hypothesis: str
    rationale: str
    gap_score: float
    prevalence: float
    baselines: list[BaselineRef] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    experiments: list[str] = field(default_factory=list)
    kill_criteria: list[KillCriterion] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "method": self.method,
            "method_label": family_label(self.method),
            "flaw": self.flaw,
            "flaw_label": self.flaw_label,
            "title": self.title,
            "hypothesis": self.hypothesis,
            "rationale": self.rationale,
            "gap_score": round(self.gap_score, 4),
            "prevalence": round(self.prevalence, 4),
            "baselines": [baseline.as_dict() for baseline in self.baselines],
            "datasets": self.datasets,
            "experiments": self.experiments,
            "kill_criteria": [criterion.as_dict() for criterion in self.kill_criteria],
            "risks": self.risks,
            "evidence_ids": self.evidence_ids,
        }


def _baseline_ref(record: PaperRecord) -> BaselineRef:
    return BaselineRef(
        canonical_id=record.canonical_id,
        title=record.title,
        year=record.year,
        venue=record.venue,
        citation_count=record.citation_count,
        doi=record.doi,
        arxiv_id=record.arxiv_id,
        url=record.primary_url,
    )


def _is_survey(record: PaperRecord) -> bool:
    return is_survey(record.title) or primary_family(f"{record.title}. {record.abstract}") == "survey"


def _pick_baselines(
    cell: MatrixCell,
    by_id: dict[str, PaperRecord],
    family_records: list[PaperRecord],
    k: int = 3,
) -> list[BaselineRef]:
    """Prefer papers that *exhibit* the flaw, then the family's most cited work.

    Surveys are excluded: "beat this survey" is not an experiment, and a survey's citation
    count would otherwise dominate every baseline list.
    """
    chosen: list[PaperRecord] = []
    seen: set[str] = set()
    for canonical_id in cell.evidence_ids:
        record = by_id.get(canonical_id)
        if record is not None and record.verifiable and not _is_survey(record) and record.canonical_id not in seen:
            chosen.append(record)
            seen.add(record.canonical_id)
    for record in sorted(family_records, key=lambda item: (-item.citation_count, item.canonical_id)):
        if len(chosen) >= k:
            break
        if record.verifiable and not _is_survey(record) and record.canonical_id not in seen:
            chosen.append(record)
            seen.add(record.canonical_id)
    return [_baseline_ref(record) for record in chosen[:k]]


def _datasets(records: Iterable[PaperRecord], fallback_records: list[PaperRecord]) -> list[str]:
    counts: dict[str, int] = {}
    for record in records:
        for detection in detect_settings(f"{record.title} {record.abstract}", include_benchmarks=True):
            if detection.label in _STOPWORD_BENCH:
                counts[detection.label] = counts.get(detection.label, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    names = [name for name, _count in ranked[:3]]
    if names:
        return names
    return list(_fallback_dataset_hint(fallback_records))


def _fallback_dataset_hint(records: list[PaperRecord]) -> list[str]:
    """Last resort: name a benchmark only if the baselines themselves name it."""
    for record in sorted(records, key=lambda item: -item.citation_count):
        for detection in detect_settings(f"{record.title} {record.abstract}", include_benchmarks=True):
            if detection.label in _STOPWORD_BENCH:
                return [detection.label]
    return []


def _kill_criteria(baseline: BaselineRef | None, dataset: str | None, flaw_label: str) -> list[KillCriterion]:
    baseline_title = baseline.title if baseline else "the strongest reported baseline"
    primary = dataset or "the benchmark named by the baseline"
    return [
        KillCriterion(
            name="Week-1 reproduction",
            test=(
                f"Re-run '{baseline_title}' on {primary} with 2 seeds and 1 documented config; "
                "keep the gap-to-paper within +/-1.0 point."
            ),
            stop_if="You cannot reproduce the baseline within +/-1.0 point after one week.",
        ),
        KillCriterion(
            name="Effect floor",
            test=(
                f"Measure the primary metric on {primary} before/after your intervention "
                "(same seeds, same decoding, same data)."
            ),
            stop_if="Absolute improvement is below 2.0 points on both seeds.",
        ),
        KillCriterion(
            name="Cost ceiling",
            test="Log wall-clock latency, peak memory and token count for baseline and intervention.",
            stop_if="Intervention costs more than 1.5x the baseline at equal effect size.",
        ),
        KillCriterion(
            name="Confound ablation",
            test=f"Ablate the mechanism and re-measure the {flaw_label.lower()} signal.",
            stop_if="The effect survives the ablation (i.e. the mechanism is not the cause).",
        ),
    ]


def plan_paths(
    matrix: GapMatrix,
    records: list[PaperRecord],
    taxonomy: Taxonomy,
    *,
    limit: int = 3,
) -> list[ResearchPathSpec]:
    """Turn the top candidate gaps into concrete, falsifiable project plans."""
    by_id = {record.canonical_id: record for record in records}
    families: dict[str, list[PaperRecord]] = {}
    for record in records:
        for detection in detect_families(f"{record.title}. {record.abstract}"):
            families.setdefault(detection.label, []).append(record)
    candidates = [*matrix.candidate_gaps, *matrix.blind_spots]
    paths: list[ResearchPathSpec] = []
    seen_pairs: set[tuple[str, str]] = set()
    for cell in candidates:
        if (cell.method, cell.column) in seen_pairs:
            continue
        seen_pairs.add((cell.method, cell.column))
        family_records = families.get(cell.method, [])
        baselines = _pick_baselines(cell, by_id, family_records)
        verified_baselines = [baseline for baseline in baselines if baseline.canonical_id.split(":")[0] in {"doi", "arxiv", "openalex", "openreview"}]
        if not verified_baselines:
            continue
        evidence_records = [by_id[cid] for cid in cell.evidence_ids if cid in by_id]
        datasets = _datasets(evidence_records, family_records)
        flaw_label = taxonomy.name(cell.column)
        method_label = family_label(cell.method)
        dataset_phrase = datasets[0] if datasets else "a public benchmark used by the baseline"
        strongest = verified_baselines[0]
        hypothesis = (
            f"On {dataset_phrase}, a {method_label.lower()} system that explicitly targets "
            f"{flaw_label.lower()} will beat {strongest.title!r} "
            f"({strongest.year or 'n.d.'}) by at least 2.0 absolute points on the primary metric, "
            f"with no more than 1.5x its inference cost."
        )
        rationale = (
            f"{cell.family_papers} papers in the {method_label} family were retrieved; only "
            f"{cell.papers} of them ({cell.prevalence:.0%}) show a {flaw_label.lower()} signal, while corpus-wide "
            f"pressure on this flaw is {cell.pressure:.0%} of the maximum. "
            f"Gap score {cell.gap_score:.2f} (threshold {GAP_MIN_SCORE:.2f})."
        )
        paths.append(
            ResearchPathSpec(
                rank=len(paths) + 1,
                method=cell.method,
                flaw=cell.column,
                flaw_label=flaw_label,
                title=f"{method_label}: {flaw_label}",
                hypothesis=hypothesis,
                rationale=rationale,
                gap_score=cell.gap_score,
                prevalence=cell.prevalence,
                baselines=verified_baselines,
                datasets=datasets,
                experiments=[
                    f"Ablation: remove the mechanism that targets {flaw_label.lower()} and re-run.",
                    f"Transfer: repeat on a second benchmark from {', '.join(datasets[1:]) or 'the same family'}.",
                    "Scale: two model sizes (or two retrieval budgets) with identical data.",
                    "Robustness: re-run under the perturbation the flaw describes.",
                    f"Human check: annotate 100 sampled outputs for {flaw_label.lower()}.",
                ],
                kill_criteria=_kill_criteria(verified_baselines[0], dataset_phrase, flaw_label),
                risks=[
                    "Flaw signal may be an artefact of vocabulary rather than a real gap: read the 5 evidence abstracts before committing.",
                    "The strongest baseline may already contain an unreported version of the intervention.",
                    "Benchmark contamination: verify the test split post-dates the baseline's training data.",
                ],
                evidence_ids=list(cell.evidence_ids),
            )
        )
        if len(paths) >= limit:
            break
    return paths
