"""Bibliographic source adapters.

Each adapter normalises to :class:`paperscout.models.PaperRecord` and returns a
``SourceFetch`` so the pipeline can report per-source yield, skips and cache notes.
"""

from __future__ import annotations

from paperscout.sources.arxiv import ArxivClient
from paperscout.sources.base import SourceFetch, SourceProtocol
from paperscout.sources.local_openreview import LocalOpenReviewAdapter
from paperscout.sources.openalex import OpenAlexClient
from paperscout.sources.semanticscholar import SemanticScholarClient

__all__ = [
    "ArxivClient",
    "LocalOpenReviewAdapter",
    "OpenAlexClient",
    "SemanticScholarClient",
    "SourceFetch",
    "SourceProtocol",
]
