"""High-level service API shared by the CLI and the MCP server.

Three entry points, each producing a :class:`Dossier` on disk:

* :func:`scout` -- topic -> corpus -> gap matrix -> paths -> brief;
* :func:`falsify` -- idea -> expanded queries -> PRISMA -> exclusion ledger;
* :func:`demo` -- bundled real snapshot -> the whole pipeline, offline.

The service layer owns file layout and manifest writing so the CLI stays thin and the MCP
tools return the same JSON that the CLI prints.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from paperscout.config import Settings
from paperscout.demo import load_topic
from paperscout.errors import ConfigurationError
from paperscout.export.bibtex import ExportBundle, export_bundle
from paperscout.gaps.flawminer import FlawMiner, MineReport
from paperscout.gaps.matrix import GapMatrix, build_gap_matrix
from paperscout.gaps.paths import ResearchPathSpec, plan_paths
from paperscout.gaps.taxonomy import Taxonomy, load_taxonomy
from paperscout.ingest.pipeline import (
    PrismaCounts,
    ScoutEngine,
    ScoutResult,
    SourceStat,
)
from paperscout.models import PaperRecord, SearchQuery, utcnow
from paperscout.novelty.ledger import ExclusionLedger, build_ledger
from paperscout.novelty.llm import LLMResult, LLMSynthesizer
from paperscout.novelty.overlap import Assessment, OverlapScorer
from paperscout.novelty.query_expansion import QueryExpander, QueryPlan
from paperscout.report.html import ReportData, render_report
from paperscout.sources.local_openreview import FlawProfile, LocalOpenReviewAdapter
from paperscout.storage.dedupe import deduplicate
from paperscout.storage.library import Library
from paperscout.version import __version__

__all__ = ["Dossier", "demo", "falsify", "mine_gaps", "scout"]


@dataclass
class Dossier:
    """A completed run plus the paths of every artefact it wrote."""

    mode: str
    title: str
    out_dir: Path
    report_path: Path
    bib_path: Path
    ris_path: Path
    json_path: Path
    records: list[PaperRecord] = field(default_factory=list)
    prisma: PrismaCounts = field(default_factory=PrismaCounts)
    sources: list[SourceStat] = field(default_factory=list)
    matrix: GapMatrix | None = None
    mine: MineReport | None = None
    paths: list[ResearchPathSpec] = field(default_factory=list)
    ledger: ExclusionLedger | None = None
    exports: ExportBundle | None = None
    assessments: list[Assessment] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    query: str | None = None
    idea: str | None = None
    generated_at: datetime = field(default_factory=utcnow)
    offline: bool = False

    @property
    def citable(self) -> list[PaperRecord]:
        return [record for record in self.records if record.verifiable]

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "title": self.title,
            "out_dir": str(self.out_dir),
            "report": str(self.report_path),
            "bibtex": str(self.bib_path),
            "ris": str(self.ris_path),
            "json": str(self.json_path),
            "records": len(self.records),
            "citable": len(self.citable),
            "prisma": self.prisma.as_dict(),
            "verdict": self.ledger.verdict if self.ledger else None,
            "headline": self.ledger.headline if self.ledger else None,
            "candidate_gaps": len(self.matrix.candidate_gaps) if self.matrix else 0,
            "paths": len(self.paths),
            "warnings": self.warnings,
            "stats": self.stats,
        }


# --------------------------------------------------------------------------- helpers
def _library(settings: Settings, db_path: Path | None = None) -> Library:
    return Library(path=db_path or (settings.cache_dir / "library.duckdb"))


def _taxonomy() -> Taxonomy:
    return load_taxonomy()


def _review_profiles(settings: Settings, enabled: bool) -> dict[str, FlawProfile]:
    if not enabled:
        return {}
    adapter = LocalOpenReviewAdapter(settings)
    if not adapter.available:
        return {}
    return adapter.flaw_profiles()


def _mine(
    records: Iterable[PaperRecord],
    *,
    library: Library | None,
    settings: Settings,
    use_reviews: bool,
) -> MineReport:
    miner = FlawMiner(_taxonomy(), review_profiles=_review_profiles(settings, use_reviews))
    return miner.mine(records, library=library, persist=library is not None)


def _default_sources(settings: Settings) -> tuple[str, ...]:
    if settings.offline:
        adapter = LocalOpenReviewAdapter(settings)
        return ("openreview_local",) if adapter.available else ()
    names = ["openalex", "arxiv"]
    adapter = LocalOpenReviewAdapter(settings)
    if adapter.available:
        names.append("openreview_local")
    return tuple(names)


def _write_artifacts(
    dossier: Dossier,
    *,
    taxonomy: Taxonomy,
    manifest_extra: dict[str, Any] | None = None,
) -> Dossier:
    out = dossier.out_dir
    out.mkdir(parents=True, exist_ok=True)
    exports = dossier.exports or export_bundle(dossier.records)
    dossier.exports = exports
    dossier.bib_path.write_text(exports.bibtex, encoding="utf-8")
    dossier.ris_path.write_text(exports.ris, encoding="utf-8")
    report = render_report(
        ReportData(
            title=dossier.title,
            subtitle=(
                "Kill-first novelty audit: what is already dead, what must be beaten, and where the "
                "remaining gap is."
                if dossier.mode == "falsify"
                else "Topic scouting: corpus, unresolved flaws, red ocean cells and executable paths."
            ),
            mode=dossier.mode,
            prisma=dossier.prisma.as_dict(),
            trend=(
                [point.as_dict() for point in dossier.ledger.trend]
                if dossier.ledger
                else _trend_from_records(dossier.records)
            ),
            matrix=dossier.matrix,
            ledger=dossier.ledger,
            paths=dossier.paths,
            records=dossier.records,
            exports=exports,
            taxonomy_provenance=f"{taxonomy.provenance} ({taxonomy.size} classes)",
            library_stats=dossier.stats,
            warnings=dossier.warnings,
            notes=dossier.notes,
            generated_at=dossier.generated_at,
            idea=dossier.idea,
            offline=dossier.offline,
        )
    )
    dossier.report_path.write_text(report, encoding="utf-8")
    payload = {
        "schema": 1,
        "paperscout_version": __version__,
        "generated_at": dossier.generated_at.isoformat(),
        "mode": dossier.mode,
        "title": dossier.title,
        "query": dossier.query,
        "idea": dossier.idea,
        "summary": dossier.summary(),
        "prisma": dossier.prisma.as_dict(),
        "sources": [stat.__dict__ for stat in dossier.sources],
        "records": [record.to_dict() for record in dossier.records],
        "matrix": dossier.matrix.as_dict() if dossier.matrix else None,
        "mine": dossier.mine.as_dict() if dossier.mine else None,
        "paths": [path.as_dict() for path in dossier.paths],
        "ledger": dossier.ledger.as_dict() if dossier.ledger else None,
        "assessments": [item.as_dict() for item in dossier.assessments],
        "taxonomy": taxonomy.as_dict(),
        "manifest": manifest_extra or {},
    }
    dossier.json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return dossier


def _trend_from_records(records: Iterable[PaperRecord]) -> list[dict[str, Any]]:
    counts: dict[int, int] = {}
    for record in records:
        if record.year:
            counts[record.year] = counts.get(record.year, 0) + 1
    return [{"year": year, "total": counts[year], "direct": 0, "partial": 0} for year in sorted(counts)]


def _paths(out_dir: Path, name: str) -> tuple[Path, Path, Path, Path]:
    return (
        out_dir / f"{name}.html",
        out_dir / "references.bib",
        out_dir / "references.ris",
        out_dir / f"{name}.json",
    )


# --------------------------------------------------------------------------- scout
def scout(
    topic: str,
    *,
    out_dir: Path | str,
    settings: Settings,
    since: int | None = 2020,
    until: int | None = None,
    limit: int = 60,
    sources: tuple[str, ...] | None = None,
    refresh: bool = False,
    use_reviews: bool = True,
    db_path: Path | None = None,
    topic_id: str = "scout",
) -> Dossier:
    """Retrieve a topic, mine its flaws, map the landscape and plan paths."""
    out = Path(out_dir).expanduser()
    query = SearchQuery(
        text=topic,
        since=since,
        until=until,
        limit=limit,
        sources=sources if sources is not None else _default_sources(settings),
    )
    library = _library(settings, db_path)
    try:
        engine = ScoutEngine(library, settings)
        result = engine.run(query, refresh=refresh)
        records = result.records
        mine = _mine(records, library=library, settings=settings, use_reviews=use_reviews)
        matrix = build_gap_matrix(records, mine.profiles)
        paths = plan_paths(matrix, records, _taxonomy())
        exports = export_bundle(records)
        report_path, bib_path, ris_path, json_path = _paths(out, topic_id)
        dossier = Dossier(
            mode="scout",
            title=f"Scouting brief: {topic}",
            out_dir=out,
            report_path=report_path,
            bib_path=bib_path,
            ris_path=ris_path,
            json_path=json_path,
            records=records,
            prisma=result.prisma,
            sources=result.sources,
            matrix=matrix,
            mine=mine,
            paths=paths,
            exports=exports,
            stats=library.stats(),
            warnings=result.warnings,
            notes=mine.notes,
            query=topic,
            generated_at=utcnow(),
            offline=settings.offline,
        )
        taxonomy = _taxonomy()
        _write_artifacts(
            dossier,
            taxonomy=taxonomy,
            manifest_extra={
                "query_hash": result.query_hash,
                "cache_hit": result.cache_hit,
                "since": since,
                "until": until,
                "limit": limit,
            },
        )
        library.record_run(
            "dossier_scout",
            {
                "topic": topic,
                "query_hash": result.query_hash,
                "records": len(records),
                "paths": len(paths),
                "report": str(report_path),
            },
        )
        return dossier
    finally:
        library.close()


# --------------------------------------------------------------------------- falsify
def falsify(
    idea: str,
    *,
    out_dir: Path | str,
    settings: Settings,
    since: int | None = 2019,
    per_query: int = 20,
    max_queries: int = 8,
    sources: tuple[str, ...] | None = None,
    refresh: bool = False,
    use_llm: bool = False,
    use_reviews: bool = True,
    db_path: Path | None = None,
) -> Dossier:
    """Run the kill-first novelty audit for one research idea."""
    if not idea.strip():
        raise ConfigurationError("idea must not be empty")
    out = Path(out_dir).expanduser()
    expander = QueryExpander(max_plans=max_queries)
    plans: list[QueryPlan] = expander.expand(idea)
    chosen_sources = sources if sources is not None else _default_sources(settings)
    library = _library(settings, db_path)
    try:
        engine = ScoutEngine(library, settings)
        collected: list[PaperRecord] = []
        source_stats: list[SourceStat] = []
        warnings: list[str] = []
        for plan in plans:
            query = SearchQuery(text=plan.text, since=since, limit=per_query, sources=chosen_sources)
            result: ScoutResult = engine.run(query, refresh=refresh)
            collected.extend(result.records)
            source_stats.extend(result.sources)
            warnings.extend(result.warnings)
        unique, removed = deduplicate(collected)
        citable = [record for record in unique if record.verifiable]
        prisma = PrismaCounts(
            identified=len(collected),
            duplicates_removed=removed,
            screened=len(unique),
            excluded_no_identifier=len(unique) - len(citable),
            included=len(citable),
        )
        mine = _mine(unique, library=library, settings=settings, use_reviews=use_reviews)
        scorer = OverlapScorer(idea, mine.profiles)
        assessments = scorer.score_all(citable)
        llm_review: LLMResult | None = None
        if use_llm:
            llm_review = LLMSynthesizer(settings).synthesize(idea, assessments)
            if llm_review is None:
                warnings.append("LLM synthesis requested but no endpoint/key configured; deterministic ledger used")
        ledger = build_ledger(
            idea,
            assessments,
            queries=plans,
            prisma=prisma.as_dict(),
            llm_review=llm_review.as_dict() if llm_review else None,
        )
        relevant_ids = {item.canonical_id for item in assessments if item.level != "UNRELATED"}
        relevant_records = [record for record in citable if record.canonical_id in relevant_ids]
        exports = export_bundle(relevant_records or citable)
        report_path, bib_path, ris_path, json_path = _paths(out, "audit")
        dossier = Dossier(
            mode="falsify",
            title=f"Novelty audit: {idea[:90]}{'…' if len(idea) > 90 else ''}",
            out_dir=out,
            report_path=report_path,
            bib_path=bib_path,
            ris_path=ris_path,
            json_path=json_path,
            records=unique,
            prisma=prisma,
            sources=source_stats,
            matrix=None,
            mine=mine,
            paths=[],
            ledger=ledger,
            exports=exports,
            assessments=assessments,
            stats=library.stats(),
            warnings=warnings,
            notes=[*mine.notes, *ledger.warnings],
            query="; ".join(plan.text for plan in plans),
            idea=idea,
            generated_at=utcnow(),
            offline=settings.offline,
        )
        _write_artifacts(
            dossier,
            taxonomy=_taxonomy(),
            manifest_extra={"queries": [plan.as_dict() for plan in plans], "since": since},
        )
        library.record_run(
            "dossier_falsify",
            {
                "idea": idea,
                "queries": len(plans),
                "records": len(unique),
                "verdict": ledger.verdict,
                "report": str(report_path),
            },
        )
        return dossier
    finally:
        library.close()


# --------------------------------------------------------------------------- demo
def demo(
    *,
    out_dir: Path | str,
    settings: Settings | None = None,
    topic_id: str | None = None,
    db_path: Path | None = None,
) -> Dossier:
    """Run the complete pipeline on bundled real metadata, no network."""
    settings = (settings or Settings.from_env(offline=True)).with_overrides(offline=True)
    topic = load_topic(topic_id)
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    db = db_path or (out / "demo.duckdb")
    library = Library(path=db)
    try:
        bookkeeping = library.upsert(topic.records)
        unique, removed = deduplicate(topic.records)
        citable = [record for record in unique if record.verifiable]
        prisma = PrismaCounts(
            identified=len(topic.records),
            duplicates_removed=removed,
            screened=len(unique),
            excluded_no_identifier=len(unique) - len(citable),
            included=len(citable),
        )
        mine = _mine(unique, library=library, settings=settings, use_reviews=False)
        matrix = build_gap_matrix(unique, mine.profiles)
        paths = plan_paths(matrix, unique, _taxonomy())
        scorer = OverlapScorer(topic.idea, mine.profiles)
        assessments = scorer.score_all(citable)
        ledger = build_ledger(topic.idea, assessments, prisma=prisma.as_dict())
        exports = export_bundle(citable)
        report_path, bib_path, ris_path, json_path = _paths(out, "brief")
        dossier = Dossier(
            mode="demo",
            title=f"Offline demo brief: {topic.title}",
            out_dir=out,
            report_path=report_path,
            bib_path=bib_path,
            ris_path=ris_path,
            json_path=json_path,
            records=unique,
            prisma=prisma,
            sources=[SourceStat(source="snapshot", fetched=len(topic.records), kept=len(unique))],
            matrix=matrix,
            mine=mine,
            paths=paths,
            ledger=ledger,
            exports=exports,
            assessments=assessments,
            stats=library.stats(),
            warnings=[],
            notes=[
                "Offline demo: records are a bundled snapshot of real OpenAlex/arXiv metadata.",
                *mine.notes,
            ],
            query=topic.query,
            idea=topic.idea,
            generated_at=utcnow(),
            offline=True,
        )
        _write_artifacts(
            dossier,
            taxonomy=_taxonomy(),
            manifest_extra={
                "demo_topic": topic.id,
                "snapshot_provenance": topic.provenance,
                "upsert": {"inserted": bookkeeping.inserted, "updated": bookkeeping.updated},
            },
        )
        library.record_run(
            "demo",
            {"topic": topic.id, "records": len(unique), "report": str(report_path)},
        )
        return dossier
    finally:
        library.close()


# --------------------------------------------------------------------------- gaps only
def mine_gaps(
    topic: str,
    *,
    settings: Settings,
    since: int | None = 2020,
    limit: int = 60,
    out_dir: Path | str | None = None,
) -> GapMatrix:
    """Retrieve and return the gap matrix without writing a full dossier."""
    query = SearchQuery(
        text=topic, since=since, limit=limit, sources=_default_sources(settings)
    )
    library = _library(settings)
    try:
        result = ScoutEngine(library, settings).run(query)
        report = _mine(result.records, library=library, settings=settings, use_reviews=False)
        if out_dir is not None:
            Path(out_dir).expanduser().mkdir(parents=True, exist_ok=True)
        return build_gap_matrix(result.records, report.profiles)
    finally:
        library.close()
