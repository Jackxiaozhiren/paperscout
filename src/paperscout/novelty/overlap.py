"""Three-axis overlap scoring: problem x method x data/setting.

The classification is rule-based and explainable. A candidate is only a
``DIRECT_COLLISION`` when all three axes agree; one strong axis alone produces
``PARTIAL_OVERLAP`` at best. That asymmetry is deliberate: false "already done" verdicts
kill good projects, while a partial overlap only costs a baseline comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

from paperscout.gaps.flawminer import MinedProfile
from paperscout.lexicon import detect_families, detect_settings, primary_family
from paperscout.models import PaperRecord
from paperscout.storage.textindex import build_idf, cosine, tfidf_vector, tokenize

__all__ = [
    "ADJACENT_MIN",
    "DIRECT_MIN",
    "PARTIAL_MIN",
    "Assessment",
    "OverlapScorer",
]

DIRECT_MIN = 0.58
PARTIAL_MIN = 0.40
ADJACENT_MIN = 0.18

_PROBLEM_WEIGHT = 0.5
_METHOD_WEIGHT = 0.3
_SETTING_WEIGHT = 0.2


@dataclass(frozen=True)
class Assessment:
    """Per-paper collision assessment with the evidence behind it."""

    canonical_id: str
    title: str
    year: int | None
    venue: str | None
    problem_score: float
    method_score: float
    setting_score: float
    total: float
    level: str  # DIRECT_COLLISION | PARTIAL_OVERLAP | ADJACENT_CONTEXT | UNRELATED
    reasons: tuple[str, ...]
    shared_families: tuple[str, ...] = ()
    shared_settings: tuple[str, ...] = ()
    matched_terms: tuple[str, ...] = ()
    weak_axes: tuple[str, ...] = ()
    citation_count: int = 0
    primary_family: str = ""
    term_coverage: float = 0.0

    @property
    def is_collision(self) -> bool:
        return self.level == "DIRECT_COLLISION"

    def as_dict(self) -> dict[str, object]:
        return {
            "canonical_id": self.canonical_id,
            "title": self.title,
            "year": self.year,
            "venue": self.venue,
            "citation_count": self.citation_count,
            "problem_score": round(self.problem_score, 4),
            "method_score": round(self.method_score, 4),
            "setting_score": round(self.setting_score, 4),
            "total": round(self.total, 4),
            "level": self.level,
            "reasons": list(self.reasons),
            "shared_families": list(self.shared_families),
            "shared_settings": list(self.shared_settings),
            "matched_terms": list(self.matched_terms),
            "term_coverage": round(self.term_coverage, 4),
            "weak_axes": list(self.weak_axes),
        }


def _coverage(idea_terms: set[str], text_terms: set[str]) -> float:
    if not idea_terms:
        return 0.0
    return len(idea_terms & text_terms) / len(idea_terms)


class OverlapScorer:
    """Score every candidate against one idea."""

    def __init__(self, idea: str, profiles: dict[str, MinedProfile] | None = None) -> None:
        self.idea = idea
        self.idea_terms = set(tokenize(idea))
        self.idea_families = {detection.label for detection in detect_families(idea)}
        self.idea_settings = {detection.label for detection in detect_settings(idea)}
        self.profiles = profiles or {}

    def _idf_for(self, records: list[PaperRecord]) -> dict[str, float]:
        documents = {record.canonical_id: f"{record.title}. {record.abstract}" for record in records}
        documents["__idea__"] = self.idea
        return build_idf(documents)

    def score(self, record: PaperRecord, idf: dict[str, float]) -> Assessment:
        title_text = record.title
        full_text = f"{record.title}. {record.abstract}"
        idea_vector = tfidf_vector(self.idea, idf)
        full_cosine = cosine(idea_vector, tfidf_vector(full_text, idf))
        title_cosine = cosine(idea_vector, tfidf_vector(title_text, idf))
        coverage = _coverage(self.idea_terms, set(tokenize(full_text)))
        problem = min(1.0, 0.55 * max(full_cosine, title_cosine * 1.25) + 0.45 * coverage)

        paper_families = {detection.label for detection in detect_families(full_text)}
        paper_settings = {detection.label for detection in detect_settings(full_text)}
        shared_families = tuple(sorted(self.idea_families & paper_families))
        shared_settings = tuple(sorted(self.idea_settings & paper_settings))
        method = len(shared_families) / len(self.idea_families) if self.idea_families else 0.0
        setting = len(shared_settings) / len(self.idea_settings) if self.idea_settings else 0.0

        # When an axis is unstated in the idea, redistribute its weight instead of
        # charging the paper for a dimension the user never specified.
        weights = {
            "problem": _PROBLEM_WEIGHT,
            "method": _METHOD_WEIGHT if self.idea_families else 0.0,
            "setting": _SETTING_WEIGHT if self.idea_settings else 0.0,
        }
        total_weight = sum(weights.values())
        total = (
            weights["problem"] * problem + weights["method"] * method + weights["setting"] * setting
        ) / total_weight

        reasons: list[str] = [
            f"problem overlap {problem:.2f} (cosine+term coverage)",
            f"term coverage {coverage:.0%} of the idea's content words",
        ]
        if shared_families:
            reasons.append("shares method family: " + ", ".join(shared_families))
        elif self.idea_families:
            reasons.append("different method family")
        if shared_settings:
            reasons.append("shares setting/benchmark: " + ", ".join(shared_settings))
        elif self.idea_settings:
            reasons.append("different evaluation setting")
        if record.year is not None:
            reasons.append(f"published {record.year}")
        profile = self.profiles.get(record.canonical_id)
        if profile and profile.class_ids:
            reasons.append("flaw signals: " + ", ".join(profile.class_ids[:3]))

        weak: list[str] = []
        if problem < DIRECT_MIN:
            weak.append("problem")
        if self.idea_families and method < 0.5:
            weak.append("method")
        if self.idea_settings and setting < 0.3:
            weak.append("setting")

        level = self._level(
            problem, method, setting, total, coverage, require_setting=bool(self.idea_settings)
        )
        return Assessment(
            canonical_id=record.canonical_id,
            title=record.title,
            year=record.year,
            venue=record.venue,
            problem_score=problem,
            method_score=method,
            setting_score=setting,
            total=total,
            level=level,
            reasons=tuple(reasons),
            shared_families=shared_families,
            shared_settings=shared_settings,
            matched_terms=tuple(sorted(self.idea_terms & set(tokenize(full_text)))[:12]),
            weak_axes=tuple(weak),
            citation_count=record.citation_count,
            primary_family=primary_family(full_text) or "",
            term_coverage=coverage,
        )

    @staticmethod
    def _level(
        problem: float,
        method: float,
        setting: float,
        total: float,
        coverage: float,
        *,
        require_setting: bool,
    ) -> str:
        """Classify on the three axes.

        Two independent routes to ``DIRECT_COLLISION``:

        * high problem similarity with the method axis agreeing (classic near-duplicate);
        * full method-family agreement plus majority term coverage (same approach, same
          vocabulary, slightly different framing) -- this is what catches a paper that
          *is* the idea under a different title.

        ``require_setting`` is False when the user's idea never names a setting: charging a
        paper for failing to match an unstated setting would produce false negatives.
        """
        setting_gate = setting >= 0.3 if require_setting else True
        if problem >= DIRECT_MIN and method >= 0.5 and setting_gate:
            return "DIRECT_COLLISION"
        if method >= 0.8 and coverage >= 0.55 and problem >= 0.35:
            return "DIRECT_COLLISION"
        if total >= DIRECT_MIN and problem >= DIRECT_MIN and (method >= 0.5 or setting >= 0.5):
            return "DIRECT_COLLISION"
        if (problem >= PARTIAL_MIN and (method >= 0.3 or setting >= 0.3)) or total >= PARTIAL_MIN:
            return "PARTIAL_OVERLAP"
        if total >= ADJACENT_MIN:
            return "ADJACENT_CONTEXT"
        return "UNRELATED"

    def score_all(self, records: list[PaperRecord]) -> list[Assessment]:
        idf = self._idf_for(records)
        assessments = [self.score(record, idf) for record in records]
        order = {"DIRECT_COLLISION": 0, "PARTIAL_OVERLAP": 1, "ADJACENT_CONTEXT": 2, "UNRELATED": 3}
        assessments.sort(key=lambda item: (order[item.level], -item.total, -item.citation_count, item.canonical_id))
        return assessments
