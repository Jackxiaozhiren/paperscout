"""PaperScout -- kill-first literature scouting for research planning.

PaperScout searches real literature, scores collision risk on three axes (problem, method,
data/setting), mines unresolved flaws from reviewer language, and proposes research paths
with mandatory baselines, public datasets and one-week falsification experiments.

Public surface::

    from paperscout import PaperRecord, SearchQuery, Source, VenueTier
"""

from __future__ import annotations

from paperscout.models import PaperRecord, SearchQuery, Source, VenueTier
from paperscout.version import __version__

__all__ = ["PaperRecord", "SearchQuery", "Source", "VenueTier", "__version__"]
