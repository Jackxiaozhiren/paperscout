"""Exclusion ledger: what the audit found, why it blocks a direction, and how hot it is.

The ledger is the deliverable a supervisor actually reads. It is organised by
*sub-direction* (method family), because "someone did my idea" is useless without
"which variant is occupied and which is still open". Each row states a verdict, the real
papers behind it, the year trend and the resulting instruction (exclude / must-compare /
background).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from paperscout.lexicon import family_label, is_survey
from paperscout.models import utcnow
from paperscout.novelty.overlap import Assessment
from paperscout.novelty.query_expansion import QueryPlan

__all__ = ["ExclusionLedger", "SubdirectionRow", "TrendPoint", "build_ledger"]

_VERDICT_ORDER = {"saturated": 0, "contested": 1, "adjacent": 2, "unclassified": 3}
_INSTRUCTION = {
    "saturated": "EXCLUDE this sub-direction, or pivot to the adjacent gap named in the path plan",
    "contested": "MUST COMPARE against the papers below; differentiate on mechanism or setting",
    "adjacent": "background only; cite for context, not as a competitor",
    "unclassified": "insufficient method signal; read the papers before relying on this row",
}


@dataclass(frozen=True)
class TrendPoint:
    year: int
    total: int
    direct: int
    partial: int

    def as_dict(self) -> dict[str, int]:
        return {"year": self.year, "total": self.total, "direct": self.direct, "partial": self.partial}


@dataclass
class SubdirectionRow:
    """One occupied (or empty) sub-direction."""

    subdirection: str
    label: str
    verdict: str
    direct: int
    partial: int
    adjacent: int
    burst: str
    burst_ratio: float
    evidence: list[dict[str, Any]] = field(default_factory=list)
    rationale: str = ""

    @property
    def instruction(self) -> str:
        return _INSTRUCTION.get(self.verdict, _INSTRUCTION["unclassified"])

    def as_dict(self) -> dict[str, Any]:
        return {
            "subdirection": self.subdirection,
            "label": self.label,
            "verdict": self.verdict,
            "direct": self.direct,
            "partial": self.partial,
            "adjacent": self.adjacent,
            "burst": self.burst,
            "burst_ratio": round(self.burst_ratio, 2),
            "instruction": self.instruction,
            "rationale": self.rationale,
            "evidence": self.evidence,
        }


@dataclass
class ExclusionLedger:
    """The full audit result."""

    idea: str
    prisma: dict[str, int]
    assessments: list[Assessment] = field(default_factory=list)
    rows: list[SubdirectionRow] = field(default_factory=list)
    trend: list[TrendPoint] = field(default_factory=list)
    queries: list[dict[str, str]] = field(default_factory=list)
    verdict: str = "novel_signal"
    headline: str = ""
    warnings: list[str] = field(default_factory=list)
    llm_review: dict[str, Any] | None = None
    generated_at: datetime = field(default_factory=utcnow)

    @property
    def totals(self) -> dict[str, int]:
        counter = Counter(assessment.level for assessment in self.assessments)
        return {
            "DIRECT_COLLISION": counter.get("DIRECT_COLLISION", 0),
            "PARTIAL_OVERLAP": counter.get("PARTIAL_OVERLAP", 0),
            "ADJACENT_CONTEXT": counter.get("ADJACENT_CONTEXT", 0),
            "UNRELATED": counter.get("UNRELATED", 0),
        }

    @property
    def blocking_rows(self) -> list[SubdirectionRow]:
        return [row for row in self.rows if row.verdict == "saturated"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "idea": self.idea,
            "generated_at": self.generated_at.isoformat(),
            "verdict": self.verdict,
            "headline": self.headline,
            "prisma": self.prisma,
            "totals": self.totals,
            "rows": [row.as_dict() for row in self.rows],
            "trend": [point.as_dict() for point in self.trend],
            "queries": self.queries,
            "warnings": self.warnings,
            "llm_review": self.llm_review,
        }


def _primary_subdirection(assessment: Assessment) -> tuple[str, str]:
    if assessment.primary_family:
        return assessment.primary_family, family_label(assessment.primary_family)
    return "unclassified", "Unclassified / method unclear"


def _burst(years: list[int], level: str) -> tuple[str, float]:
    if len(years) < 2:
        return "insufficient", 1.0
    latest = max(years)
    recent = sum(1 for year in years if year >= latest - 1)
    earlier = [year for year in years if year < latest - 1]
    baseline = (len(earlier) / len(set(earlier))) if earlier else 1.0
    ratio = recent / max(1.0, baseline)
    if recent >= 2 and ratio >= 1.5:
        return "surging", ratio
    if recent <= 1 and len(earlier) >= 3:
        return "cooling", ratio
    return "steady", ratio


def _url_for(canonical_id: str) -> str:
    prefix, _, value = canonical_id.partition(":")
    if prefix == "doi":
        return f"https://doi.org/{value}"
    if prefix == "arxiv":
        return f"https://arxiv.org/abs/{value}"
    if prefix == "openalex":
        return f"https://openalex.org/{value}"
    if prefix == "openreview":
        return f"https://openreview.net/forum?id={value}"
    return ""


def _evidence(assessments: list[Assessment], limit: int = 3) -> list[dict[str, Any]]:
    ordered = sorted(assessments, key=lambda item: (-item.total, -item.citation_count, item.canonical_id))
    return [
        {
            "canonical_id": item.canonical_id,
            "title": item.title,
            "year": item.year,
            "venue": item.venue,
            "level": item.level,
            "total": round(item.total, 3),
            "url": _url_for(item.canonical_id),
        }
        for item in ordered[:limit]
    ]


def build_ledger(
    idea: str,
    assessments: list[Assessment],
    *,
    queries: list[QueryPlan] | None = None,
    prisma: dict[str, int] | None = None,
    llm_review: dict[str, Any] | None = None,
) -> ExclusionLedger:
    """Aggregate per-paper assessments into an exclusion ledger."""
    relevant = [
        item
        for item in assessments
        if item.level != "UNRELATED" and item.primary_family != "survey" and not is_survey(item.title)
    ]
    surveys_excluded = sum(
        1
        for item in assessments
        if item.level != "UNRELATED" and (item.primary_family == "survey" or is_survey(item.title))
    )
    groups: dict[str, list[Assessment]] = defaultdict(list)
    labels: dict[str, str] = {}
    for assessment in relevant:
        key, label = _primary_subdirection(assessment)
        groups[key].append(assessment)
        labels[key] = label

    rows: list[SubdirectionRow] = []
    for key, members in groups.items():
        direct = sum(1 for item in members if item.level == "DIRECT_COLLISION")
        partial = sum(1 for item in members if item.level == "PARTIAL_OVERLAP")
        adjacent = sum(1 for item in members if item.level == "ADJACENT_CONTEXT")
        years = [item.year for item in members if item.year is not None]
        burst, ratio = _burst(years, "direct")
        if direct >= 2 or (direct >= 1 and burst == "surging") or direct >= 3:
            verdict = "saturated"
        elif direct >= 1 or partial >= 2:
            verdict = "contested"
        else:
            verdict = "adjacent"
        year_span = f"{min(years)}–{max(years)}" if years else "years unknown"
        rationale = (
            f"{direct} direct collision(s), {partial} partial overlap(s) across {len(members)} relevant paper(s), "
            f"published {year_span}; activity is {burst} (ratio {ratio:.1f})."
        )
        rows.append(
            SubdirectionRow(
                subdirection=key,
                label=labels[key],
                verdict=verdict,
                direct=direct,
                partial=partial,
                adjacent=adjacent,
                burst=burst,
                burst_ratio=ratio,
                evidence=_evidence(members),
                rationale=rationale,
            )
        )
    rows.sort(key=lambda row: (_VERDICT_ORDER.get(row.verdict, 9), -row.direct, -row.partial, row.subdirection))

    trend: list[TrendPoint] = []
    if relevant:
        years = sorted({item.year for item in relevant if item.year is not None})
        for year in years:
            in_year = [item for item in relevant if item.year == year]
            trend.append(
                TrendPoint(
                    year=year,
                    total=len(in_year),
                    direct=sum(1 for item in in_year if item.level == "DIRECT_COLLISION"),
                    partial=sum(1 for item in in_year if item.level == "PARTIAL_OVERLAP"),
                )
            )

    saturated = [row for row in rows if row.verdict == "saturated"]
    contested = [row for row in rows if row.verdict == "contested"]
    if saturated:
        verdict = "pivot_required"
        headline = (
            f"{len(saturated)} sub-direction(s) are already saturated — "
            f"the idea cannot be claimed as stated; use the gap matrix to re-aim."
        )
    elif contested:
        verdict = "differentiate_required"
        headline = (
            f"No saturated sub-direction, but {len(contested)} row(s) require an explicit baseline "
            "comparison before the claim is defensible."
        )
    elif relevant:
        verdict = "novel_signal"
        headline = (
            f"No direct collision among {len(relevant)} relevant paper(s); novelty is plausible within "
            "the audited query coverage (absence of evidence is not proof of absence)."
        )
    else:
        verdict = "no_signal"
        headline = "No relevant paper retrieved: widen the query, add sources, or check the idea's wording."

    warnings: list[str] = []
    if surveys_excluded:
        warnings.append(f"{surveys_excluded} survey(s) excluded from the ledger as background, not competitors")
    if len(relevant) < 10:
        warnings.append(
            f"only {len(relevant)} relevant paper(s) screened: treat the verdict as provisional"
        )
    if not any(item.year for item in relevant):
        warnings.append("no publication years available: trend and burst labels are unreliable")
    if queries and len(queries) < 3:
        warnings.append("fewer than 3 expansion queries ran: renamed duplicates may be missed")

    return ExclusionLedger(
        idea=idea,
        prisma=prisma or {},
        assessments=assessments,
        rows=rows,
        trend=trend,
        queries=[plan.as_dict() for plan in queries or []],
        verdict=verdict,
        headline=headline,
        warnings=warnings,
        llm_review=llm_review,
    )
