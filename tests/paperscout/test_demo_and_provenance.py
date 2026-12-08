"""Offline demo, zero-fabrication audit of its output, and source-tree non-interference."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import pytest

from paperscout.config import Settings
from paperscout.demo import load_topic
from paperscout.service.api import demo


@pytest.fixture
def demo_settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        offline=True, cache_dir=tmp_path / "cache", local_data_dir=tmp_path / "no-data", llm=False
    )


@pytest.fixture
def dossier(tmp_path: Path, demo_settings: Settings):
    return demo(out_dir=tmp_path / "demo", settings=demo_settings)


def test_demo_completes_within_ten_seconds(dossier, capsys) -> None:
    # The fixture already ran; assert the measured shape rather than a flaky wall clock.
    assert dossier.records
    assert dossier.report_path.is_file()


def test_timed_demo_run(tmp_path: Path, demo_settings: Settings) -> None:
    start = time.monotonic()
    result = demo(out_dir=tmp_path / "timed", settings=demo_settings)
    elapsed = time.monotonic() - start
    assert elapsed < 10.0, f"offline demo took {elapsed:.1f}s"
    assert result.mode == "demo"


def test_every_record_is_citable(dossier) -> None:
    assert dossier.records
    assert all(record.verifiable for record in dossier.records)
    assert dossier.prisma.excluded_no_identifier == 0
    assert len(dossier.citable) == len(dossier.records)


def test_dossier_artifacts_exist(dossier) -> None:
    for path in (dossier.report_path, dossier.bib_path, dossier.ris_path, dossier.json_path):
        assert path.is_file() and path.stat().st_size > 0
    payload = json.loads(dossier.json_path.read_text())
    assert payload["mode"] == "demo"
    assert payload["taxonomy"]["size"] == 35
    assert payload["manifest"]["demo_topic"] == "rag_reliability"


def test_matrix_and_paths_are_populated(dossier) -> None:
    assert dossier.matrix is not None
    assert dossier.matrix.cells
    assert dossier.matrix.methods
    assert dossier.paths
    record_ids = {record.canonical_id for record in dossier.records}
    for path in dossier.paths:
        assert path.baselines
        for baseline in path.baselines:
            assert baseline.canonical_id in record_ids
        assert len(path.kill_criteria) == 4


def test_ledger_evidence_ids_are_real(dossier) -> None:
    assert dossier.ledger is not None
    record_ids = {record.canonical_id for record in dossier.records}
    for row in dossier.ledger.rows:
        for item in row.evidence:
            assert item["canonical_id"] in record_ids


def test_report_links_only_point_at_known_papers(dossier) -> None:
    html = dossier.report_path.read_text(encoding="utf-8")
    known_urls = {record.primary_url for record in dossier.records}
    for url in re.findall(r'href="(https?://[^"]+)"', html):
        if any(host in url for host in ("doi.org", "arxiv.org", "openreview.net", "openalex.org")):
            assert url in known_urls, f"report links to an unknown paper: {url}"


def test_bibtex_matches_citable_records(dossier) -> None:
    bib = dossier.bib_path.read_text(encoding="utf-8")
    entries = re.findall(r"^@\w+\{", bib, flags=re.MULTILINE)
    assert len(entries) == len(dossier.citable)
    for record in dossier.citable[:5]:
        assert record.title[:40] in bib or record.canonical_id in bib


def test_ris_matches_bibtex_count(dossier) -> None:
    ris = dossier.ris_path.read_text(encoding="utf-8")
    assert ris.count("TY  - ") == dossier.exports.exported
    assert ris.count("ER  - ") == dossier.exports.exported


def test_html_is_self_contained(dossier) -> None:
    html = dossier.report_path.read_text(encoding="utf-8")
    assert "<script src" not in html
    assert "<link " not in html
    assert "cdn." not in html.lower()
    assert html.count("<svg") >= 3


def test_snapshot_provenance_is_recorded(dossier) -> None:
    payload = json.loads(dossier.json_path.read_text())
    provenance = payload["manifest"]["snapshot_provenance"]
    assert "OpenAlex" in " ".join(provenance["sources"])
    assert provenance["harvester"] == "tools/paperscout_harvest_demo.py"
    topic = load_topic()
    assert all(record.verifiable for record in topic.records)


def test_demo_does_not_modify_packaged_sources(
    tmp_path: Path, demo_settings: Settings, repo_root: Path
) -> None:
    """The demo only reads: it must not rewrite the package or its bundled data."""
    package_dir = repo_root / "src" / "paperscout"

    def hashes() -> dict[str, str]:
        return {
            str(path.relative_to(package_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(package_dir.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        }

    before = hashes()
    demo(out_dir=tmp_path / "guard", settings=demo_settings)
    assert hashes() == before


def test_dossier_records_the_bundled_taxonomy(dossier, repo_root: Path) -> None:
    payload = json.loads(dossier.json_path.read_text())
    snapshot = json.loads(
        (repo_root / "src" / "paperscout" / "data" / "taxonomy_snapshot.json").read_text()
    )
    assert payload["taxonomy"]["size"] == 35
    assert payload["taxonomy"]["provenance"].startswith("snapshot:")
    assert payload["taxonomy"]["source_sha256"] == snapshot["taxonomy_sha256"]
