"""The bundled 35-class taxonomy: self-contained, deterministic, read-only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from paperscout.config import find_repo_root
from paperscout.gaps.taxonomy import load_taxonomy

SAMPLE_SENTENCES = [
    "The paper omits an ablation of the retrieval component.",
    "Results are reported from a single seed without error bars.",
    "This is an incremental extension of an existing method.",
    "The writing is clear and the problem is important.",
    "There is no theoretical guarantee for the proposed estimator.",
]


def _snapshot_path(repo_root: Path) -> Path:
    return repo_root / "src" / "paperscout" / "data" / "taxonomy_snapshot.json"


def test_bundled_taxonomy_has_35_classes() -> None:
    taxonomy = load_taxonomy(use_cache=False)
    assert taxonomy.size == 35
    assert taxonomy.provenance.startswith("snapshot:")
    assert taxonomy.drift == []


def test_assign_is_deterministic_and_ordered() -> None:
    taxonomy = load_taxonomy(use_cache=False)
    for sentence in SAMPLE_SENTENCES:
        hits = taxonomy.assign(sentence)
        assert hits == taxonomy.assign(sentence)
        assert hits == [class_id for class_id in taxonomy.order if class_id in hits]


def test_top1_prefers_first_hit_and_defaults_to_unassigned() -> None:
    taxonomy = load_taxonomy(use_cache=False)
    hits = taxonomy.assign("There is no theoretical guarantee for the proposed estimator.")
    assert hits == ["theory_absent"]
    assert taxonomy.top1(hits) == "theory_absent"
    assert taxonomy.top1(["statistical_fragility", "data_leakage"]) == "statistical_fragility"
    assert taxonomy.top1([]) == "unassigned"


def test_missing_explicit_vocabulary_falls_back_to_snapshot(tmp_path: Path) -> None:
    taxonomy = load_taxonomy(tmp_path / "no-such-vocabulary.py", use_cache=False)
    assert taxonomy.size == 35
    assert taxonomy.provenance.startswith("snapshot:")
    assert taxonomy.assign("no theoretical guarantee") == ["theory_absent"]


def test_snapshot_metadata_is_complete(repo_root: Path) -> None:
    payload = json.loads(_snapshot_path(repo_root).read_text())
    assert payload["schema"] == 1
    assert payload["class_count"] == 35
    assert payload["source"].startswith("PaperScout")
    assert len(payload["taxonomy_sha256"]) == 64
    int(payload["taxonomy_sha256"], 16)


def test_snapshot_digest_matches_its_classes(repo_root: Path) -> None:
    payload = json.loads(_snapshot_path(repo_root).read_text())
    recomputed = hashlib.sha256(
        json.dumps(payload["classes"], sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert payload["taxonomy_sha256"] == recomputed
    assert payload["taxonomy_sha256"] == load_taxonomy(use_cache=False).source_sha256


def test_snapshot_class_ids_are_unique_and_ordered(repo_root: Path) -> None:
    payload = json.loads(_snapshot_path(repo_root).read_text())
    snapshot_ids = [row["id"] for row in payload["classes"]]
    assert len(snapshot_ids) == len(set(snapshot_ids)) == 35
    assert snapshot_ids == list(load_taxonomy(use_cache=False).order)


def test_repo_root_discovery(repo_root: Path) -> None:
    assert find_repo_root(repo_root / "src" / "paperscout") == repo_root


def test_names_and_plantability_exposed() -> None:
    taxonomy = load_taxonomy(use_cache=False)
    assert taxonomy.name("statistical_fragility") == "Statistical fragility of reported gains"
    assert taxonomy.classes["data_leakage"].plantable in {"M", "A", "N"}
    assert taxonomy.name("not_a_class") == "not_a_class"


def test_as_dict_is_serialisable() -> None:
    payload = load_taxonomy(use_cache=False).as_dict()
    assert payload["size"] == 35
    assert len(payload["classes"]) == 35
    json.dumps(payload)


def test_taxonomy_load_does_not_modify_the_snapshot(repo_root: Path) -> None:
    """Loading is read-only: no rewrite, no mtime bump, no stray .pyc next to the data."""
    snapshot = _snapshot_path(repo_root)
    before = (snapshot.stat().st_mtime_ns, hashlib.sha256(snapshot.read_bytes()).hexdigest())
    load_taxonomy(use_cache=False)
    after = (snapshot.stat().st_mtime_ns, hashlib.sha256(snapshot.read_bytes()).hexdigest())
    assert after == before
    assert not list(snapshot.parent.glob("*.pyc"))
