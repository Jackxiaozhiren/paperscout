"""The frozen 35-class flaw taxonomy shipped with PaperScout.

The vocabulary is vendored as ``paperscout/data/taxonomy_snapshot.json`` and read through
``importlib.resources``, so the package is self-contained: no particular checkout layout,
sibling project or external file is required at runtime or in CI.

An explicit ``vocabulary_path`` may still be supplied to score text against a candidate
table before it is vendored (for example when extending the vocabulary). That file is read
by path under a private module name, so nothing on ``sys.path`` is touched, no module name
is shadowed, and nothing is written back.
"""

from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path
from types import ModuleType
from typing import Any

__all__ = ["FlawClass", "Taxonomy", "load_taxonomy"]

_SNAPSHOT_NAME = "taxonomy_snapshot.json"


@dataclass(frozen=True)
class FlawClass:
    """One flaw class from the frozen taxonomy."""

    id: str
    name: str
    origin: str
    plantable: str
    patterns: tuple[str, ...] = ()


@dataclass
class Taxonomy:
    """The loaded taxonomy plus provenance for audit."""

    classes: dict[str, FlawClass]
    order: tuple[str, ...]
    provenance: str
    source_sha256: str | None = None
    drift: list[str] = field(default_factory=list)
    _compiled: dict[str, tuple[re.Pattern[str], ...]] = field(default_factory=dict, repr=False)
    _external: ModuleType | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._compiled = {
            cid: tuple(re.compile(pattern, re.I) for pattern in self.classes[cid].patterns)
            for cid in self.order
        }

    @property
    def size(self) -> int:
        return len(self.classes)

    def name(self, class_id: str) -> str:
        return self.classes[class_id].name if class_id in self.classes else class_id

    def assign(self, text: str) -> list[str]:
        """Multi-label class assignment: taxonomy order, first matching pattern per class."""
        if self._external is not None and hasattr(self._external, "assign"):
            return list(self._external.assign(text))
        hits: list[str] = []
        for class_id in self.order:
            for pattern in self._compiled[class_id]:
                if pattern.search(text):
                    hits.append(class_id)
                    break
        return hits

    def top1(self, hits: list[str]) -> str:
        if self._external is not None and hasattr(self._external, "top1"):
            return str(self._external.top1(hits))
        return hits[0] if hits else "unassigned"

    def as_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance,
            "size": self.size,
            "source_sha256": self.source_sha256,
            "drift": self.drift,
            "classes": [
                {
                    "id": cid,
                    "name": self.classes[cid].name,
                    "origin": self.classes[cid].origin,
                    "plantable": self.classes[cid].plantable,
                }
                for cid in self.order
            ],
        }


def _load_external(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("paperscout_taxonomy_external", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _from_external(module: ModuleType) -> tuple[dict[str, FlawClass], tuple[str, ...]]:
    classes: dict[str, FlawClass] = {}
    for class_id in module.ORDER:
        name, origin, plantable, patterns = module.CLASSES[class_id]
        classes[class_id] = FlawClass(
            id=class_id,
            name=name,
            origin=origin,
            plantable=plantable,
            patterns=tuple(patterns),
        )
    return classes, tuple(module.ORDER)


def _from_snapshot(payload: dict[str, Any]) -> tuple[dict[str, FlawClass], tuple[str, ...]]:
    classes: dict[str, FlawClass] = {}
    order: list[str] = []
    for row in payload.get("classes", []):
        class_id = str(row["id"])
        classes[class_id] = FlawClass(
            id=class_id,
            name=str(row.get("name", class_id)),
            origin=str(row.get("origin", "")),
            plantable=str(row.get("plantable", "")),
            patterns=tuple(row.get("patterns", [])),
        )
        order.append(class_id)
    return classes, tuple(order)


def _snapshot_payload() -> dict[str, Any] | None:
    try:
        target = resources.files("paperscout.data").joinpath(_SNAPSHOT_NAME)
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


@lru_cache(maxsize=4)
def _load(vocabulary_path: str | None) -> Taxonomy:
    path = Path(vocabulary_path) if vocabulary_path else None
    snapshot = _snapshot_payload()
    snapshot_classes, snapshot_order = _from_snapshot(snapshot) if snapshot else ({}, ())
    if path is not None and path.is_file():
        module = _load_external(path)
        classes, order = _from_external(module)
        drift = sorted(set(order) ^ set(snapshot_order)) if snapshot_order else []
        return Taxonomy(
            classes=classes,
            order=order,
            provenance=f"external:{path}",
            source_sha256=None,
            drift=drift,
            _external=module,
        )
    if not snapshot_classes:
        raise FileNotFoundError(
            "no flaw taxonomy available: the bundled taxonomy_snapshot.json is missing or unreadable"
        )
    return Taxonomy(
        classes=snapshot_classes,
        order=snapshot_order,
        provenance=f"snapshot:{_SNAPSHOT_NAME}",
        source_sha256=str(snapshot.get("taxonomy_sha256")) if snapshot else None,
    )


def load_taxonomy(vocabulary_path: Path | None = None, *, use_cache: bool = True) -> Taxonomy:
    """Load the bundled taxonomy, or an explicit vocabulary file when one is given."""
    key = str(vocabulary_path) if vocabulary_path else None
    if use_cache:
        return _load(key)
    _load.cache_clear()
    return _load(key)
