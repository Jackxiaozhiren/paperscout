"""Inline SVG visualisations (no external libraries, no CDN).

Every function returns a self-contained ``<svg>`` string with a viewBox, using CSS custom
properties for colour so the same markup works in light and dark mode. Text is escaped;
labels are truncated with a full value in ``<title>`` for hover.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from html import escape
from typing import Any

__all__ = ["heatmap_svg", "prisma_svg", "trend_svg"]

_PALETTE = {
    "total": "var(--ps-bar)",
    "direct": "var(--ps-direct)",
    "partial": "var(--ps-partial)",
    "grid": "var(--ps-grid)",
    "text": "var(--ps-text)",
    "muted": "var(--ps-muted)",
}


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def trend_svg(points: Sequence[dict[str, Any]], *, width: int = 720, height: int = 240) -> str:
    """Publication-per-year bars with direct collisions highlighted."""
    if not points:
        return '<svg viewBox="0 0 720 120" role="img" aria-label="no year data"><text x="20" y="60" fill="var(--ps-muted)">No year data available</text></svg>'
    margin_left, margin_bottom, margin_top = 44, 34, 22
    plot_width = width - margin_left - 16
    plot_height = height - margin_bottom - margin_top
    max_total = max(point["total"] for point in points) or 1
    years = [int(point["year"]) for point in points]
    first_year, last_year = min(years), max(years)
    span = max(1, last_year - first_year)
    # Position by calendar year, not by list index: a 2020 -> 2023 gap must look three
    # years wide, otherwise the trend chart silently misleads.
    slot_width = plot_width / (span + 1)
    bar_width = min(34.0, slot_width * 0.62)
    bars: list[str] = []
    labels: list[str] = []
    for point in points:
        year = int(point["year"])
        total = int(point["total"])
        direct = int(point.get("direct", 0))
        bar_height = plot_height * total / max_total
        x = margin_left + slot_width * (year - first_year) + (slot_width - bar_width) / 2
        y = margin_top + plot_height - bar_height
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" '
            f'rx="3" fill="{_PALETTE["total"]}" opacity="0.45">'
            f"<title>{year}: {total} papers ({direct} direct)</title></rect>"
        )
        if direct:
            direct_height = bar_height * direct / total
            bars.append(
                f'<rect x="{x:.1f}" y="{margin_top + plot_height - direct_height:.1f}" '
                f'width="{bar_width:.1f}" height="{direct_height:.1f}" rx="2" fill="{_PALETTE["direct"]}">'
                f"<title>{year}: {direct} direct collision(s)</title></rect>"
            )
        labels.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{height - 12}" text-anchor="middle" '
            f'font-size="10" fill="{_PALETTE["muted"]}">{year}</text>'
        )
        bars.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" '
            f'font-size="10" fill="{_PALETTE["text"]}">{total}</text>'
        )
    axis = (
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{width - 12}" '
        f'y2="{margin_top + plot_height}" stroke="{_PALETTE["grid"]}" />'
    )
    legend = (
        f'<g font-size="11" fill="{_PALETTE["muted"]}">'
        f'<rect x="{width - 190}" y="8" width="10" height="10" rx="2" fill="{_PALETTE["total"]}" opacity="0.45" />'
        f'<text x="{width - 175}" y="17">papers</text>'
        f'<rect x="{width - 112}" y="8" width="10" height="10" rx="2" fill="{_PALETTE["direct"]}" />'
        f'<text x="{width - 97}" y="17">direct collisions</text></g>'
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="papers per year" '
        f'preserveAspectRatio="xMidYMid meet">'
        + axis
        + "".join(bars)
        + "".join(labels)
        + legend
        + "</svg>"
    )


def heatmap_svg(
    cells: Iterable[dict[str, Any]],
    *,
    methods: dict[str, int] | None = None,
    flaws: dict[str, float] | None = None,
    width: int = 780,
    max_rows: int = 8,
    max_cols: int = 8,
) -> str:
    """Method x flaw heat grid with red-ocean / gap / blind-spot states."""
    cell_list = [cell for cell in cells if cell.get("column_kind") == "flaw"]
    if not cell_list:
        return '<svg viewBox="0 0 720 140" role="img" aria-label="no matrix"><text x="20" y="60" fill="var(--ps-muted)">No method x flaw cells: widen the query or add sources.</text></svg>'
    method_counts = methods or {}
    flaw_pressure = flaws or {}
    row_keys = sorted(
        {cell["method"] for cell in cell_list},
        key=lambda key: (-method_counts.get(key, 0), key),
    )[:max_rows]
    col_keys = sorted(
        {cell["column"] for cell in cell_list},
        key=lambda key: (-flaw_pressure.get(key, 0.0), key),
    )[:max_cols]
    lookup = {(cell["method"], cell["column"]): cell for cell in cell_list}
    label_width = 156
    cell_w = 64
    cell_h = 40
    top = 46
    grid_width = cell_w * len(col_keys)
    height = top + cell_h * len(row_keys) + 140
    total_width = max(width, label_width + grid_width + 24)
    rows: list[str] = []
    for row_index, method in enumerate(row_keys):
        y = top + row_index * cell_h
        label = _truncate(method.replace("_", " ").title(), 24)
        rows.append(
            f'<text x="{label_width - 10}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="{_PALETTE["text"]}">{escape(label)}</text>'
        )
        rows.append(
            f'<text x="{label_width - 10}" y="{y + cell_h / 2 + 17:.1f}" text-anchor="end" font-size="9" '
            f'fill="{_PALETTE["muted"]}">n={method_counts.get(method, 0)}</text>'
        )
        for col_index, flaw in enumerate(col_keys):
            x = label_width + col_index * cell_w
            cell = lookup.get((method, flaw))
            if cell is None:
                state, count, preview = "empty", 0, f"{method} x {flaw}: no signal"
            else:
                state = str(cell.get("state", "populated"))
                count = int(cell.get("papers", 0))
                preview = (
                    f"{method.replace('_', ' ')} x {cell.get('label', flaw)}: "
                    f"{count}/{cell.get('family_papers', 0)} papers, gap {float(cell.get('gap_score', 0)):.2f}"
                )
            rows.append(
                f'<rect class="hm {escape(state)}" x="{x + 2}" y="{y + 2}" width="{cell_w - 4}" '
                f'height="{cell_h - 4}" rx="4"><title>{escape(preview)}</title></rect>'
            )
            text = "·" if cell is None else str(count)
            tone = "var(--ps-muted)" if cell is None else "var(--ps-cell-text)"
            rows.append(
                f'<text x="{x + cell_w / 2}" y="{y + cell_h / 2 + 4}" text-anchor="middle" '
                f'font-size="11" fill="{tone}">{text}</text>'
            )
    for col_index, flaw in enumerate(col_keys):
        x_label = float(label_width + col_index * cell_w) + cell_w / 2
        y = top + cell_h * len(row_keys) + 14
        # Vertical labels: with 6-8 columns, rotated labels collide horizontally, and a
        # truncated label is worse than no label. Reading bottom-up keeps every column
        # distinguishable and the full name stays in the tooltip.
        label = _truncate(str(flaw).replace("_", " "), 24)
        rows.append(
            f'<text transform="translate({x_label:.1f},{y:.1f}) rotate(-90)" text-anchor="end" font-size="9.5" '
            f'fill="{_PALETTE["muted"]}"><title>{escape(str(flaw))}</title>{escape(label)}</text>'
        )
    legend_y = 16
    legend = (
        f'<g font-size="10" fill="{_PALETTE["muted"]}">'
        f'<rect class="hm red_ocean" x="{label_width}" y="{legend_y - 9}" width="12" height="12" rx="3" />'
        f'<text x="{label_width + 18}" y="{legend_y + 1}">red ocean (exclude)</text>'
        f'<rect class="hm candidate_gap" x="{label_width + 150}" y="{legend_y - 9}" width="12" height="12" rx="3" />'
        f'<text x="{label_width + 168}" y="{legend_y + 1}">candidate gap</text>'
        f'<rect class="hm blind_spot" x="{label_width + 284}" y="{legend_y - 9}" width="12" height="12" rx="3" />'
        f'<text x="{label_width + 302}" y="{legend_y + 1}">blind spot</text>'
        f'<rect class="hm populated" x="{label_width + 402}" y="{legend_y - 9}" width="12" height="12" rx="3" />'
        f'<text x="{label_width + 420}" y="{legend_y + 1}">populated</text></g>'
    )
    return (
        f'<svg viewBox="0 0 {total_width} {height}" role="img" aria-label="method versus flaw gap matrix" '
        f'preserveAspectRatio="xMidYMid meet">{axis_grid(label_width, top, row_keys, col_keys, cell_w, cell_h)}'
        + "".join(rows)
        + legend
        + "</svg>"
    )


def axis_grid(
    label_width: int, top: int, row_keys: Sequence[str], col_keys: Sequence[str], cell_w: int, cell_h: int
) -> str:
    width = cell_w * len(col_keys)
    height = cell_h * len(row_keys)
    return (
        f'<rect x="{label_width}" y="{top}" width="{width}" height="{height}" fill="none" '
        f'stroke="{_PALETTE["grid"]}" rx="6" />'
    )


def prisma_svg(counts: dict[str, int], *, width: int = 720, height: int = 120) -> str:
    """Five-stage PRISMA strip."""
    stages = [
        ("identified", "Identified"),
        ("duplicates_removed", "Duplicates removed"),
        ("screened", "Screened"),
        ("excluded_no_identifier", "No identifier"),
        ("included", "Included"),
    ]
    box_w = min(122.0, (width - 24) / len(stages) - 10)
    gap = (width - 24 - box_w * len(stages)) / max(1, len(stages) - 1)
    parts: list[str] = []
    for index, (key, label) in enumerate(stages):
        x = 12 + index * (box_w + gap)
        value = counts.get(key, 0)
        tone = "var(--ps-accent-soft)" if key == "included" else "var(--ps-surface)"
        parts.append(
            f'<rect x="{x:.1f}" y="34" width="{box_w:.1f}" height="56" rx="8" fill="{tone}" '
            f'stroke="{_PALETTE["grid"]}" />'
            f'<text x="{x + box_w / 2:.1f}" y="58" text-anchor="middle" font-size="16" '
            f'font-weight="600" fill="{_PALETTE["text"]}">{value}</text>'
            f'<text x="{x + box_w / 2:.1f}" y="76" text-anchor="middle" font-size="9.5" '
            f'fill="{_PALETTE["muted"]}">{escape(label)}</text>'
        )
        if index < len(stages) - 1:
            arrow_x = x + box_w + gap / 2
            parts.append(
                f'<line x1="{arrow_x - 3:.1f}" y1="62" x2="{arrow_x + 3:.1f}" y2="62" '
                f'stroke="{_PALETTE["muted"]}" stroke-width="1.4" />'
            )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="PRISMA flow" '
        f'preserveAspectRatio="xMidYMid meet">' + "".join(parts) + "</svg>"
    )
