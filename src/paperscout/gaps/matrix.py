"""Method x (setting, unresolved flaw) landscape matrix.

Design decisions that matter for interpretation:

* **Primary method family per paper.** Papers often touch several families; the matrix
  assigns the family whose trigger phrase appears *first* in the title+abstract. This keeps
  rows comparable (counts sum to the corpus) while overlap scoring elsewhere still uses all
  detected families.
* **Pressure vs prevalence.** A flaw's *pressure* is its corpus-wide weight (how loudly the
  field talks about it). Its *prevalence* in a family is the share of that family's papers
  that exhibit it. A candidate gap is high pressure with low prevalence: the field cares,
  this family has not engaged.
* **Red ocean.** Dense cells (many papers already in that method x flaw space) are marked
  for exclusion, not because the science is bad but because a new entrant has no room.

All thresholds are named constants so a reader can re-derive every label.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from paperscout.gaps.flawminer import FlawSignal, MinedProfile
from paperscout.lexicon import (
    METHOD_FAMILIES,
    detect_settings,
    family_label,
    is_survey,
    primary_family,
)
from paperscout.models import PaperRecord

__all__ = ["CELL_RED_MIN_PAPERS", "GAP_MIN_SCORE", "GapMatrix", "MatrixCell", "build_gap_matrix"]

CELL_RED_MIN_PAPERS = 3
GAP_MIN_SCORE = 0.30
RED_SHARE = 0.25
GAP_MAX_SHARE = 0.15


@dataclass(frozen=True)
class MatrixCell:
    """One method x column intersection."""

    method: str
    column: str
    column_kind: str  # "flaw" | "setting"
    papers: int
    family_papers: int
    prevalence: float
    pressure: float
    gap_score: float
    state: str  # red_ocean | candidate_gap | blind_spot | watch | populated
    evidence_ids: tuple[str, ...] = ()
    label: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "method_label": family_label(self.method),
            "column": self.column,
            "column_kind": self.column_kind,
            "label": self.label,
            "papers": self.papers,
            "family_papers": self.family_papers,
            "prevalence": round(self.prevalence, 4),
            "pressure": round(self.pressure, 4),
            "gap_score": round(self.gap_score, 4),
            "state": self.state,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass
class GapMatrix:
    """Sparse landscape plus the rankings derived from it."""

    cells: list[MatrixCell] = field(default_factory=list)
    methods: dict[str, int] = field(default_factory=dict)
    flaws: dict[str, float] = field(default_factory=dict)
    settings: dict[str, int] = field(default_factory=dict)
    unmapped_papers: int = 0
    papers: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def candidate_gaps(self) -> list[MatrixCell]:
        ranked = [cell for cell in self.cells if cell.state == "candidate_gap"]
        return sorted(ranked, key=lambda cell: (-cell.gap_score, cell.method, cell.column))

    @property
    def red_ocean(self) -> list[MatrixCell]:
        ranked = [cell for cell in self.cells if cell.state == "red_ocean"]
        return sorted(ranked, key=lambda cell: (-cell.papers, cell.method, cell.column))

    @property
    def blind_spots(self) -> list[MatrixCell]:
        ranked = [cell for cell in self.cells if cell.state == "blind_spot"]
        return sorted(ranked, key=lambda cell: (-cell.pressure, cell.method, cell.column))

    def as_dict(self) -> dict[str, object]:
        return {
            "papers": self.papers,
            "unmapped_papers": self.unmapped_papers,
            "methods": self.methods,
            "flaws": {key: round(value, 4) for key, value in self.flaws.items()},
            "settings": self.settings,
            "cells": [cell.as_dict() for cell in self.cells],
            "candidate_gaps": [cell.as_dict() for cell in self.candidate_gaps],
            "red_ocean": [cell.as_dict() for cell in self.red_ocean],
            "notes": self.notes,
        }


def _paper_settings(text: str) -> list[str]:
    return [detection.label for detection in detect_settings(text)]


def build_gap_matrix(
    records: Iterable[PaperRecord],
    profiles: dict[str, MinedProfile],
    *,
    top_flaws: int = 10,
    top_settings: int = 8,
    min_family_papers: int = 1,
) -> GapMatrix:
    """Aggregate flaw signals and settings into the two landscapes."""
    records = list(records)
    matrix = GapMatrix(papers=len(records))
    family_of: dict[str, str] = {}
    family_members: dict[str, list[PaperRecord]] = {}
    family_flaws: dict[str, dict[str, list[str]]] = {}
    family_settings: dict[str, dict[str, list[str]]] = {}
    flaw_weights: dict[str, float] = {}
    setting_counts: dict[str, int] = {}
    unmapped = 0

    for record in records:
        text = f"{record.title}. {record.abstract}"
        family = primary_family(text)
        settings = _paper_settings(text)
        for setting in settings:
            setting_counts[setting] = setting_counts.get(setting, 0) + 1
        if family is None or family == "survey" or is_survey(record.title):
            unmapped += 1
            continue
        family_of[record.canonical_id] = family
        family_members.setdefault(family, []).append(record)
        profile = profiles.get(record.canonical_id)
        weights = profile.weights if profile else {}
        for class_id, weight in weights.items():
            flaw_weights[class_id] = flaw_weights.get(class_id, 0.0) + weight
            family_flaws.setdefault(family, {}).setdefault(class_id, []).append(record.canonical_id)
        for setting in settings:
            family_settings.setdefault(family, {}).setdefault(setting, []).append(record.canonical_id)

    matrix.unmapped_papers = unmapped
    matrix.methods = {family: len(members) for family, members in family_members.items()}
    matrix.flaws = dict(sorted(flaw_weights.items(), key=lambda item: (-item[1], item[0])))
    matrix.settings = dict(sorted(setting_counts.items(), key=lambda item: (-item[1], item[0])))
    if not any(len(members) >= min_family_papers for members in family_members.values()):
        matrix.notes.append("no method family reached the minimum size; matrix is empty")

    active_families = [family for family, members in family_members.items() if len(members) >= min_family_papers]
    flaw_columns = list(matrix.flaws)[:top_flaws]
    setting_columns = list(matrix.settings)[:top_settings]
    max_weight = max(flaw_weights.values()) if flaw_weights else 1.0
    from paperscout.gaps.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    for family in sorted(active_families):
        members = family_members[family]
        family_size = len(members)
        activity = min(1.0, family_size / 8.0)
        for class_id in flaw_columns:
            hits = family_flaws.get(family, {}).get(class_id, [])
            count = len(hits)
            prevalence = count / family_size if family_size else 0.0
            pressure = flaw_weights.get(class_id, 0.0) / max_weight if max_weight else 0.0
            gap_score = pressure * (1.0 - prevalence) * activity
            if count >= CELL_RED_MIN_PAPERS and prevalence >= RED_SHARE and family_size >= 4:
                state = "red_ocean"
            elif gap_score >= GAP_MIN_SCORE and prevalence <= GAP_MAX_SHARE:
                state = "candidate_gap"
            elif count == 0 and family_size >= 2 and pressure >= 0.5:
                state = "blind_spot"
            elif count > 0:
                state = "populated"
            else:
                state = "watch"
            if state == "watch":
                continue
            matrix.cells.append(
                MatrixCell(
                    method=family,
                    column=class_id,
                    column_kind="flaw",
                    papers=count,
                    family_papers=family_size,
                    prevalence=prevalence,
                    pressure=pressure,
                    gap_score=gap_score,
                    state=state,
                    evidence_ids=tuple(sorted(hits)[:6]),
                    label=taxonomy.name(class_id),
                )
            )
        for setting in setting_columns:
            hits = family_settings.get(family, {}).get(setting, [])
            count = len(hits)
            if count == 0:
                continue
            prevalence = count / family_size if family_size else 0.0
            state = "red_ocean" if count >= CELL_RED_MIN_PAPERS and family_size >= 4 else "populated"
            matrix.cells.append(
                MatrixCell(
                    method=family,
                    column=setting,
                    column_kind="setting",
                    papers=count,
                    family_papers=family_size,
                    prevalence=prevalence,
                    pressure=0.0,
                    gap_score=0.0,
                    state=state,
                    evidence_ids=tuple(sorted(hits)[:6]),
                    label=setting.replace("_", " ").title(),
                )
            )
    matrix.cells.sort(key=lambda cell: (cell.column_kind, cell.method, cell.column))
    if len(family_members) > 0 and len(family_members) < 2:
        matrix.notes.append("only one method family detected: consider widening the query")
    matrix.notes.append(
        f"thresholds: red_ocean needs >= {CELL_RED_MIN_PAPERS} papers and >= {RED_SHARE:.0%} family share; "
        f"candidate_gap needs gap_score >= {GAP_MIN_SCORE} and <= {GAP_MAX_SHARE:.0%} prevalence"
    )
    matrix.notes.append(f"method families available: {len(METHOD_FAMILIES)}; unmapped/survey papers: {unmapped}")
    return matrix


def flaw_evidence(
    profiles: dict[str, MinedProfile], canonical_ids: Iterable[str]
) -> list[FlawSignal]:
    """Collect the signals behind a cell, for the report's drill-down."""
    out: list[FlawSignal] = []
    for canonical_id in canonical_ids:
        profile = profiles.get(canonical_id)
        if profile is not None:
            out.extend(profile.signals)
    return out
