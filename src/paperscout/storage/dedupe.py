"""Deterministic cross-source de-duplication.

Two records are the *same paper* when they share any strong identifier (DOI, arXiv id,
OpenAlex id, OpenReview forum) or the same title fingerprint. The merge is a pure
function of the two inputs and always keeps the strongest citation key, so running the
pipeline twice cannot change a report's citations.
"""

from __future__ import annotations

from paperscout.models import PaperRecord

__all__ = ["deduplicate", "merge_records"]


def _preferred_year(left: PaperRecord, right: PaperRecord) -> int | None:
    """Year of the more formal version; earliest when tiers tie."""
    if left.venue_tier is not right.venue_tier:
        chosen = left if left.tier_weight >= right.tier_weight else right
        return chosen.year if chosen.year is not None else (right.year or left.year)
    years = [year for year in (left.year, right.year) if year is not None]
    return min(years) if years else None


def merge_records(left: PaperRecord, right: PaperRecord) -> PaperRecord:
    """Merge two views of one paper into a single, citation-safe record."""
    winner_venue = left if left.tier_weight >= right.tier_weight else right
    reference_union: list[str] = []
    for ref in [*left.references, *right.references]:
        if ref not in reference_union:
            reference_union.append(ref)
    concept_union: list[str] = []
    for concept in [*left.concepts, *right.concepts]:
        if concept and concept not in concept_union:
            concept_union.append(concept)
    authors = left.authors if len(left.authors) >= len(right.authors) else right.authors
    abstract = left.abstract if len(left.abstract) >= len(right.abstract) else right.abstract
    title = left.title if len(left.title) >= len(right.title) else right.title
    if title.endswith(".") and not left.title.endswith("."):
        title = title.rstrip(".")
    fetched = [stamp for stamp in (left.fetched_at, right.fetched_at) if stamp is not None]
    from paperscout.enums import Source

    source = Source.OPENALEX if Source.OPENALEX in {left.source, right.source} else left.source
    return PaperRecord(
        doi=left.doi or right.doi,
        arxiv_id=left.arxiv_id or right.arxiv_id,
        openalex_id=left.openalex_id or right.openalex_id,
        openreview_forum=left.openreview_forum or right.openreview_forum,
        title=title,
        authors=authors,
        year=_preferred_year(left, right),
        venue=winner_venue.venue or left.venue or right.venue,
        venue_tier=winner_venue.venue_tier,
        abstract=abstract,
        citation_count=max(left.citation_count, right.citation_count),
        references=reference_union,
        url=left.url or right.url,
        source=source,
        concepts=concept_union[:12],
        fetched_at=max(fetched) if fetched else None,
    )


def _sort_key(record: PaperRecord) -> tuple[int, int, int, str]:
    """Prefer verifiable, then well-cited, then detailed records as the merge seed."""
    return (int(record.verifiable), record.citation_count, len(record.abstract), record.canonical_id)


def deduplicate(records: list[PaperRecord]) -> tuple[list[PaperRecord], int]:
    """Collapse duplicates; return ``(unique_records, removed_count)``.

    Union-find over every alias means a paper reachable as OpenAlex W-id in one result and
    as DOI in another still lands in a single group, even when a third record bridges them.
    """
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    owner: dict[str, int] = {}
    for index, record in enumerate(records):
        for key in record.dedupe_keys():
            if key in owner:
                union(index, owner[key])
            else:
                owner[key] = index

    groups: dict[int, list[PaperRecord]] = {}
    for index, record in enumerate(records):
        groups.setdefault(find(index), []).append(record)

    merged: list[PaperRecord] = []
    for group in groups.values():
        ordered = sorted(group, key=_sort_key, reverse=True)
        current = ordered[0]
        for other in ordered[1:]:
            current = merge_records(current, other)
        merged.append(current)
    merged.sort(key=lambda record: (-record.citation_count, record.canonical_id))
    return merged, len(records) - len(merged)
