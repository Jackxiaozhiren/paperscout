"""Self-contained single-page HTML briefing (zero CDN, inline SVG, inline JS).

The report is the artefact most users actually read, so it is built to be *auditable*:
every count is traceable to a PRISMA stage, every paper is a link to its DOI/arXiv/
OpenReview page, and the footer states how many records were withheld for lacking an
identifier. Nothing is loaded from the network -- the file opens from a USB stick.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from typing import Any

from paperscout.export.bibtex import ExportBundle
from paperscout.gaps.matrix import GapMatrix
from paperscout.gaps.paths import ResearchPathSpec
from paperscout.models import PaperRecord, utcnow
from paperscout.novelty.ledger import ExclusionLedger
from paperscout.report.svg import heatmap_svg, prisma_svg, trend_svg

__all__ = ["ReportData", "render_report"]

_CSS = """
:root{
  --ps-bg:#f6f7f9; --ps-surface:#ffffff; --ps-surface-2:#eef1f5;
  --ps-text:#161a20; --ps-muted:#5b6675; --ps-grid:#d7dde6;
  --ps-accent:#1a5fb4; --ps-accent-soft:#e6f0fb;
  --ps-bar:#7fa8d9; --ps-direct:#c0392b; --ps-partial:#e08e0b;
  --ps-red:#f3c7c2; --ps-gap:#bfe3d0; --ps-blind:#f7e2b8; --ps-pop:#dfe5ee;
  --ps-cell-text:#25303d; --ps-code:#f0f3f7;
}
@media (prefers-color-scheme: dark){
  :root{
    --ps-bg:#0f1419; --ps-surface:#182028; --ps-surface-2:#1f2a34;
    --ps-text:#e8edf3; --ps-muted:#9aa8b6; --ps-grid:#2c3a47;
    --ps-accent:#7cb3f0; --ps-accent-soft:#1b2f45;
    --ps-bar:#3d6a9c; --ps-direct:#e26d5c; --ps-partial:#d9a441;
    --ps-red:#6b3a35; --ps-gap:#2f5c48; --ps-blind:#5c4a2c; --ps-pop:#2a3742;
    --ps-cell-text:#e8edf3; --ps-code:#131b23;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--ps-bg);color:var(--ps-text);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1060px;margin:0 auto;padding:32px 24px 64px}
.hero{background:var(--ps-surface);border:1px solid var(--ps-grid);border-radius:14px;padding:28px 30px;margin-bottom:22px}
.eyebrow{font-size:11.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--ps-accent);font-weight:700}
h1{font-size:27px;line-height:1.25;margin:10px 0 8px;letter-spacing:-.01em}
.sub{color:var(--ps-muted);margin:0 0 14px;font-size:14.5px}
.meta{display:flex;flex-wrap:wrap;gap:8px 16px;font-size:12px;color:var(--ps-muted)}
.verdict{margin-top:16px;padding:12px 14px;border-left:4px solid var(--ps-accent);background:var(--ps-accent-soft);
  border-radius:0 8px 8px 0;font-size:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:22px}
.tile{background:var(--ps-surface);border:1px solid var(--ps-grid);border-radius:12px;padding:14px 16px}
.tile .k{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--ps-muted)}
.tile .v{font-size:24px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
.tile .n{font-size:11.5px;color:var(--ps-muted);margin-top:2px}
section{background:var(--ps-surface);border:1px solid var(--ps-grid);border-radius:14px;padding:22px 24px;margin-bottom:22px}
section>h2{font-size:17px;margin:0 0 4px}
section>p.lead{color:var(--ps-muted);font-size:13px;margin:0 0 16px}
svg{width:100%;height:auto;display:block;overflow:visible}
.hm.red_ocean{fill:var(--ps-red)} .hm.candidate_gap{fill:var(--ps-gap)}
.hm.blind_spot{fill:var(--ps-blind)} .hm.populated{fill:var(--ps-pop)}
.hm.empty{fill:var(--ps-surface-2);stroke:var(--ps-grid);stroke-dasharray:3 3}
.hm{stroke:var(--ps-grid);stroke-width:1}
table{width:100%;border-collapse:collapse;font-size:12.8px;table-layout:fixed}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--ps-grid);vertical-align:top;word-wrap:break-word}
th{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--ps-muted);font-weight:600}
tr:last-child td{border-bottom:none}
.badge{display:inline-block;padding:1px 8px;border-radius:999px;font-size:10.5px;font-weight:700;letter-spacing:.03em}
.b-saturated{background:var(--ps-red);color:var(--ps-cell-text)}
.b-contested{background:var(--ps-blind);color:var(--ps-cell-text)}
.b-adjacent{background:var(--ps-pop);color:var(--ps-cell-text)}
.b-direct{background:var(--ps-direct);color:#fff}
.b-partial{background:var(--ps-partial);color:#fff}
.b-gap{background:var(--ps-gap);color:var(--ps-cell-text)}
.b-red{background:var(--ps-red);color:var(--ps-cell-text)}
.evidence{color:var(--ps-muted);font-size:11.6px}
a{color:var(--ps-accent);text-decoration:none} a:hover{text-decoration:underline}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.card{border:1px solid var(--ps-grid);border-radius:12px;padding:16px 18px;background:var(--ps-surface-2)}
.card h3{margin:0 0 8px;font-size:14.5px}
.card .hyp{font-size:13px;margin:0 0 12px}
.kv{font-size:12px;color:var(--ps-muted);margin:10px 0 4px;text-transform:uppercase;letter-spacing:.06em}
ul.tight{margin:0;padding-left:18px;font-size:12.5px}
ul.tight li{margin-bottom:4px}
.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
input[type=search],select{background:var(--ps-bg);border:1px solid var(--ps-grid);color:var(--ps-text);
  padding:6px 10px;border-radius:8px;font-size:12.5px}
.notice{border-left:3px solid var(--ps-partial);background:var(--ps-surface-2);padding:8px 12px;border-radius:0 6px 6px 0;
  font-size:12.5px;margin:10px 0}
pre{background:var(--ps-code);border:1px solid var(--ps-grid);border-radius:10px;padding:14px;overflow:auto;
  font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:420px}
details summary{cursor:pointer;font-weight:600;font-size:13.5px}
footer{color:var(--ps-muted);font-size:12px;line-height:1.7;padding:6px 2px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:760px){.grid2{grid-template-columns:1fr}}
"""

_JS = """
(function(){
  var q=document.getElementById('ledger-q');
  var f=document.getElementById('ledger-v');
  var rows=Array.prototype.slice.call(document.querySelectorAll('tbody#ledger-body tr'));
  function apply(){
    var text=(q&&q.value||'').toLowerCase();
    var verdict=f&&f.value||'all';
    rows.forEach(function(r){
      var hay=r.textContent.toLowerCase();
      var okText=!text||hay.indexOf(text)>=0;
      var okV=verdict==='all'||r.getAttribute('data-verdict')===verdict;
      r.style.display=(okText&&okV)?'':'none';
    });
  }
  if(q)q.addEventListener('input',apply);
  if(f)f.addEventListener('change',apply);
})();
"""


@dataclass
class ReportData:
    """Everything the template needs; assembled by the service layer."""

    title: str
    subtitle: str
    mode: str
    prisma: dict[str, int] = field(default_factory=dict)
    trend: list[dict[str, Any]] = field(default_factory=list)
    matrix: GapMatrix | None = None
    ledger: ExclusionLedger | None = None
    paths: list[ResearchPathSpec] = field(default_factory=list)
    records: list[PaperRecord] = field(default_factory=list)
    exports: ExportBundle | None = None
    taxonomy_provenance: str = ""
    library_stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    generated_at: datetime = field(default_factory=utcnow)
    idea: str | None = None
    offline: bool = False


def _tile(label: str, value: object, note: str = "") -> str:
    return (
        f'<div class="tile"><div class="k">{escape(label)}</div>'
        f'<div class="v">{escape(str(value))}</div>'
        f'<div class="n">{escape(note)}</div></div>'
    )


def _badge(text: str, cls: str) -> str:
    return f'<span class="badge {cls}">{escape(text)}</span>'


def _ledger_section(ledger: ExclusionLedger) -> str:
    rows: list[str] = []
    for row in ledger.rows:
        verdict_class = {"saturated": "b-saturated", "contested": "b-contested"}.get(row.verdict, "b-adjacent")
        evidence = "<br>".join(
            f'<a href="{escape(item["url"])}" target="_blank" rel="noopener">{escape(item["title"])}</a> '
            f'<span class="evidence">({escape(str(item["year"] or "n.d."))} · {escape(item["level"].replace("_", " ").lower())})</span>'
            for item in row.evidence
        )
        rows.append(
            f'<tr data-verdict="{escape(row.verdict)}">'
            f"<td><strong>{escape(row.label)}</strong><br><span class=\"evidence\">{escape(row.instruction)}</span></td>"
            f"<td>{_badge(row.verdict.upper(), verdict_class)}</td>"
            f"<td>{row.direct} / {row.partial} / {row.adjacent}</td>"
            f"<td>{escape(row.burst)} <span class=\"evidence\">×{row.burst_ratio:.1f}</span></td>"
            f"<td>{evidence}</td></tr>"
        )
    table = (
        '<div class="toolbar">'
        '<input id="ledger-q" type="search" placeholder="Filter rows by sub-direction or paper…" aria-label="filter ledger">'
        '<select id="ledger-v" aria-label="filter verdict"><option value="all">All verdicts</option>'
        '<option value="saturated">Saturated</option><option value="contested">Contested</option>'
        '<option value="adjacent">Adjacent</option></select></div>'
        '<table><colgroup><col style="width:36%"><col style="width:13%"><col style="width:14%">'
        '<col style="width:11%"><col style="width:26%"></colgroup>'
        '<thead><tr><th>Sub-direction</th><th>Verdict</th><th>Direct / partial / adjacent</th>'
        "<th>Activity</th><th>Evidence</th></tr></thead><tbody id=\"ledger-body\">"
        + "".join(rows)
        + "</tbody></table>"
    )
    return (
        '<section id="ledger"><h2>Exclusion ledger</h2>'
        f'<p class="lead">{escape(ledger.headline)}</p>'
        + table
        + "</section>"
    )


def _matrix_section(matrix: GapMatrix) -> str:
    cells = [cell.as_dict() for cell in matrix.cells]
    svg = heatmap_svg(cells, methods=matrix.methods, flaws=matrix.flaws)
    gaps = matrix.candidate_gaps[:4]
    gap_items = "".join(
        f"<li><strong>{escape(cell.label)}</strong> in {escape(cell.method.replace('_', ' '))} "
        f"<span class=\"evidence\">— gap {cell.gap_score:.2f}, {cell.papers}/{cell.family_papers} papers show the flaw</span></li>"
        for cell in gaps
    ) or "<li>No cell cleared the gap threshold; the matrix is dominated by populated or red-ocean cells.</li>"
    reds = matrix.red_ocean[:3]
    red_items = "".join(
        f"<li><strong>{escape(cell.label)}</strong> in {escape(cell.method.replace('_', ' '))} "
        f"<span class=\"evidence\">— {cell.papers} papers ({cell.prevalence:.0%} of family)</span></li>"
        for cell in reds
    ) or "<li>No red-ocean cell at the current thresholds.</li>"
    return (
        '<section id="matrix"><h2>Method × unresolved flaw</h2>'
        '<p class="lead">Sparse landscape: fill = state, number = papers in that cell. '
        "Hover any cell for counts and gap score.</p>"
        + svg
        + '<div class="grid2" style="margin-top:16px">'
        f'<div><div class="kv">Candidate gaps</div><ul class="tight">{gap_items}</ul></div>'
        f'<div><div class="kv">Red ocean — exclude</div><ul class="tight">{red_items}</ul></div>'
        "</div></section>"
    )


def _paths_section(paths: list[ResearchPathSpec]) -> str:
    if not paths:
        return (
            '<section id="paths"><h2>Research paths</h2><p class="lead">'
            "No path survived the verifiable-baseline requirement. Widen the query or add a source "
            "(a path is never emitted with an unverifiable baseline).</p></section>"
        )
    cards: list[str] = []
    for path in paths:
        baselines = "".join(
            f'<li><a href="{escape(baseline.url)}" target="_blank" rel="noopener">{escape(baseline.title)}</a> '
            f'<span class="evidence">({escape(str(baseline.year or "n.d."))}, '
            f"{baseline.citation_count} citations, {escape(baseline.canonical_id)})</span></li>"
            for baseline in path.baselines
        )
        kills = "".join(
            f"<li><strong>{escape(criterion.name)}</strong> — stop if: {escape(criterion.stop_if)}</li>"
            for criterion in path.kill_criteria
        )
        experiments = "".join(f"<li>{escape(item)}</li>" for item in path.experiments)
        datasets = ", ".join(path.datasets) if path.datasets else "benchmark used by the strongest baseline"
        cards.append(
            '<div class="card">'
            f'<div class="kv">Path {path.rank} · gap score {path.gap_score:.2f}</div>'
            f"<h3>{escape(path.title)}</h3>"
            f'<p class="hyp">{escape(path.hypothesis)}</p>'
            f'<div class="kv">Falsifiable hypothesis</div><p class="hyp">{escape(path.rationale)}</p>'
            f'<div class="kv">Must-beat baselines</div><ul class="tight">{baselines}</ul>'
            f'<div class="kv">Public datasets</div><p class="hyp">{escape(datasets)}</p>'
            f'<div class="kv">Experiments</div><ul class="tight">{experiments}</ul>'
            f'<div class="kv">Kill criteria (run in week 1)</div><ul class="tight">{kills}</ul>'
            "</div>"
        )
    return (
        '<section id="paths"><h2>Executable research paths</h2>'
        '<p class="lead">Each path names real baselines with deterministic identifiers and a one-week '
        "falsification protocol.</p>"
        f'<div class="cards">{"".join(cards)}</div></section>'
    )


def _references_section(records: list[PaperRecord], exports: ExportBundle | None) -> str:
    citable = sorted(
        [record for record in records if record.verifiable],
        key=lambda record: (-record.citation_count, record.year or 0, record.canonical_id),
    )
    rows = "".join(
        f'<tr><td><a href="{escape(record.primary_url)}" target="_blank" rel="noopener">{escape(record.title)}</a>'
        f'<br><span class="evidence">{escape(", ".join(record.authors[:3]))}'
        f'{" et al." if len(record.authors) > 3 else ""} · {escape(record.venue or "unpublished")} · '
        f"{record.year or 'n.d.'} · {record.citation_count} citations</span></td>"
        f"<td><code>{escape(record.canonical_id)}</code></td></tr>"
        for record in citable[:80]
    )
    bib = escape(exports.bibtex[:12000]) if exports else ""
    return (
        '<section id="references"><h2>Verified references</h2>'
        f'<p class="lead">{len(citable)} citable records; every row carries a DOI/arXiv/OpenAlex/OpenReview id. '
        "Full bibliography is written next to this file as <code>references.bib</code> and "
        "<code>references.ris</code>.</p>"
        f"<table><thead><tr><th>Paper</th><th>Canonical id</th></tr></thead><tbody>{rows}</tbody></table>"
        f'<details style="margin-top:16px"><summary>BibTeX preview</summary><pre>{bib}</pre></details>'
        "</section>"
    )


def render_report(data: ReportData) -> str:
    """Render the full single-page briefing."""
    prisma_svg_text = prisma_svg(data.prisma) if data.prisma else ""
    trend_text = trend_svg(data.trend) if data.trend else ""
    citable = sum(1 for record in data.records if record.verifiable)
    withheld = len(data.records) - citable
    stats = data.library_stats or {}
    tiles = "".join(
        [
            _tile("Papers screened", data.prisma.get("screened", len(data.records)), "after de-duplication"),
            _tile("Citable records", citable, "deterministic identifier present"),
            _tile("Withheld", withheld + (data.exports.skipped if data.exports else 0), "no id → never cited"),
            _tile("Method families", len(data.matrix.methods) if data.matrix else 0, "detected in corpus"),
            _tile("Candidate gaps", len(data.matrix.candidate_gaps) if data.matrix else 0, "above gap threshold"),
            _tile("Library size", stats.get("papers", len(data.records)), stats.get("engine", "")),
        ]
    )
    warnings = "".join(f'<div class="notice">{escape(item)}</div>' for item in [*data.warnings, *data.notes])
    ledger_html = _ledger_section(data.ledger) if data.ledger else ""
    matrix_html = _matrix_section(data.matrix) if data.matrix else ""
    paths_html = _paths_section(data.paths) if data.mode != "falsify" else ""
    idea_block = (
        f'<div class="verdict"><strong>Audited idea:</strong> {escape(data.idea)}</div>' if data.idea else ""
    )
    footer = (
        "PaperScout never invents a reference: every cited record comes from a live API response or the "
        "bundled real-metadata snapshot, and each row shows the identifier a reader can check. "
        f"Records without a DOI/arXiv/OpenAlex/OpenReview id are counted ({withheld}) and excluded from "
        "the ledger, matrix and BibTeX. Flaw taxonomy: "
        f"{escape(data.taxonomy_provenance or 'unknown')}. "
        "Absence of evidence in this dossier is not evidence that a direction is open."
    )
    generated = data.generated_at.strftime("%Y-%m-%d %H:%M UTC")
    offline_note = " · offline snapshot run" if data.offline else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(data.title)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
<header class="hero">
  <div class="eyebrow">PaperScout · kill-first literature audit</div>
  <h1>{escape(data.title)}</h1>
  <p class="sub">{escape(data.subtitle)}</p>
  <div class="meta">
    <span>Generated {escape(generated)}</span>
    <span>Mode: {escape(data.mode)}</span>
    <span>Records: {len(data.records)}{escape(offline_note)}</span>
    <span>Engine: {escape(str(stats.get('engine', 'n/a')))}</span>
  </div>
  {idea_block}
  {f'<div class="verdict">{escape(data.ledger.headline)}</div>' if data.ledger else ''}
</header>
<div class="tiles">{tiles}</div>
{warnings}
{'<section id="flow"><h2>PRISMA flow</h2><p class="lead">Identification → screening → citation eligibility. The last box is what this report may cite.</p>' + prisma_svg_text + '</section>' if prisma_svg_text else ''}
{'<section id="trend"><h2>Publication trend</h2><p class="lead">Relevant papers per year; the dark segment is direct collisions against the audited idea.</p>' + trend_text + '</section>' if trend_text else ''}
{matrix_html}
{ledger_html}
{paths_html}
{_references_section(data.records, data.exports) if data.records else ''}
<footer>{escape(footer)}</footer>
</div>
<script>{_JS}</script>
</body>
</html>
"""
