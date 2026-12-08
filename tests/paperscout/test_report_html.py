"""HTML briefing: zero external resources, inline SVG, escaped content."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from paperscout.export.bibtex import export_bundle
from paperscout.gaps.flawminer import FlawMiner
from paperscout.gaps.matrix import build_gap_matrix
from paperscout.gaps.taxonomy import load_taxonomy
from paperscout.models import PaperRecord
from paperscout.novelty.ledger import build_ledger
from paperscout.novelty.overlap import OverlapScorer
from paperscout.report.html import ReportData, render_report


def _corpus() -> list[PaperRecord]:
    return [
        PaperRecord(
            title="Retrieval Augmented Generation with Single-Seed Evidence",
            abstract="Retrieval augmented generation is measured with a single seed and no error bars.",
            doi="10.1000/a",
            authors=["Ada Lovelace"],
            year=2023,
            venue="NeurIPS",
            citation_count=50,
        ),
        PaperRecord(
            title="Retrieval Augmented Generation Benchmark",
            abstract="We benchmark retrieval augmented generation on BEIR.",
            doi="10.1000/b",
            authors=["Alan Turing"],
            year=2024,
            venue="ICML",
            citation_count=30,
        ),
        PaperRecord(
            title="Evaluation Suite for Grounding",
            abstract="An evaluation suite with human evaluation for grounding systems.",
            doi="10.1000/c",
            authors=["Grace Hopper"],
            year=2024,
            venue="ACL",
            citation_count=20,
        ),
    ]


def _report() -> tuple[str, list[PaperRecord]]:
    records = _corpus()
    taxonomy = load_taxonomy(use_cache=False)
    report = FlawMiner(taxonomy).mine(records)
    matrix = build_gap_matrix(records, report.profiles)
    assessments = OverlapScorer("retrieval augmented generation faithfulness", report.profiles).score_all(records)
    ledger = build_ledger("retrieval augmented generation faithfulness", assessments)
    exports = export_bundle(records)
    html = render_report(
        ReportData(
            title='Audit <script>alert("x")</script>',
            subtitle="A subtitle with & ampersand",
            mode="falsify",
            prisma={"identified": 5, "duplicates_removed": 1, "screened": 4, "excluded_no_identifier": 0, "included": 3},
            trend=[{"year": 2023, "total": 1, "direct": 1, "partial": 0}, {"year": 2024, "total": 2, "direct": 0, "partial": 1}],
            matrix=matrix,
            ledger=ledger,
            paths=[],
            records=records,
            exports=exports,
            taxonomy_provenance="snapshot:taxonomy_snapshot.json (35 classes)",
            library_stats={"engine": "duckdb", "papers": 3},
            warnings=["only 3 relevant paper(s) screened"],
            generated_at=datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc),
        )
    )
    return html, records


def test_no_external_resources() -> None:
    html, _records = _report()
    assert "<script src" not in html
    assert "<link " not in html
    assert "cdn." not in html.lower()
    assert "@import" not in html
    assert "url(http" not in html
    # The only https URLs are citation links, never resource loads.
    resources = re.findall(r'(?:src|href)="https?://[^"]+"', html)
    assert all("doi.org" in item or "arxiv.org" in item or "openreview.net" in item or "openalex.org" in item for item in resources)


def test_title_is_escaped() -> None:
    html, _records = _report()
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html
    assert "&amp; ampersand" in html


def test_inline_svg_sections_present() -> None:
    html, _records = _report()
    assert html.count("<svg") >= 3
    assert "PRISMA flow" in html
    assert "Publication trend" in html
    assert "Method × unresolved flaw" in html or "Method &#215; unresolved flaw" in html


def test_ledger_table_and_filter_present() -> None:
    html, _records = _report()
    assert 'id="ledger-body"' in html
    assert 'id="ledger-q"' in html
    assert 'data-verdict="' in html
    assert "candidate gap" in html


def test_theme_variables_and_dark_mode() -> None:
    html, _records = _report()
    assert "--ps-bg" in html
    assert "prefers-color-scheme: dark" in html
    assert "var(--ps-text)" in html


def test_bibtex_preview_embedded_and_escaped() -> None:
    html, _records = _report()
    assert "BibTeX preview" in html
    assert "@inproceedings{" in html
    assert "Canonical id: doi:10.1000/a" in html


def test_references_are_links_to_identifiers() -> None:
    html, _records = _report()
    assert "https://doi.org/10.1000/a" in html
    assert "doi:10.1000/a" in html


def test_no_ledger_section_when_absent() -> None:
    html = render_report(
        ReportData(title="Scouting brief", subtitle="s", mode="scout", records=[])
    )
    assert "Exclusion ledger" not in html
    assert "PRISMA flow" not in html


def test_report_is_self_contained_size_sane() -> None:
    html, _records = _report()
    assert len(html) > 10_000
    assert html.startswith("<!DOCTYPE html>")
    assert html.rstrip().endswith("</html>")
