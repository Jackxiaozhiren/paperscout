"""Leaf-level enums, kept dependency-free so models/venues can both import them."""

from __future__ import annotations

from enum import Enum

__all__ = ["Source", "VenueTier"]


class Source(str, Enum):
    """Where a record came from. ``SNAPSHOT`` marks bundled, hand-checked real data."""

    OPENALEX = "openalex"
    ARXIV = "arxiv"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    OPENREVIEW = "openreview"
    SNAPSHOT = "snapshot"
    MANUAL = "manual"


class VenueTier(str, Enum):
    """Coarse venue stratum used for red-ocean weighting."""

    TOP = "top"
    STRONG = "strong"
    WORKSHOP = "workshop"
    PREPRINT = "preprint"
    UNKNOWN = "unknown"
