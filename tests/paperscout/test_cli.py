"""CLI behaviour: exit codes, artefacts, JSON mode, offline guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperscout.cli import main
from paperscout.models import PaperRecord
from paperscout.storage.library import Library


def test_demo_writes_all_artefacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "demo"
    code = main(["demo", "--offline", "--out", str(out), "--cache-dir", str(tmp_path / "cache")])
    assert code == 0
    assert (out / "brief.html").is_file()
    assert (out / "brief.json").is_file()
    assert (out / "references.bib").is_file()
    assert (out / "references.ris").is_file()
    captured = capsys.readouterr().out
    assert "PaperScout · demo" in captured
    assert "PRISMA" not in captured  # CLI summary stays compact


def test_demo_json_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["demo", "--offline", "--out", str(tmp_path / "d"), "--cache-dir", str(tmp_path / "c"), "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "demo"
    assert payload["citable"] == payload["records"]


def test_demo_list_topics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["demo", "--offline", "--out", str(tmp_path / "d"), "--list"])
    assert code == 0
    assert "rag_reliability" in capsys.readouterr().out


def test_demo_quiet(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["demo", "--offline", "--out", str(tmp_path / "d"), "--cache-dir", str(tmp_path / "c"), "--quiet"]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == ""


def test_offline_scout_without_sources_exits_no_records(tmp_path: Path) -> None:
    code = main(
        [
            "scout",
            "retrieval augmented generation",
            "--offline",
            "--sources",
            "openalex",
            "--out",
            str(tmp_path / "scout"),
            "--cache-dir",
            str(tmp_path / "c"),
            "--quiet",
        ]
    )
    assert code == 3
    assert (tmp_path / "scout" / "scout.html").is_file()


def test_export_from_existing_library(tmp_path: Path) -> None:
    db = tmp_path / "lib.duckdb"
    library = Library(path=db)
    try:
        library.upsert(
            [
                PaperRecord(title="A Real Paper", authors=["Ada Lovelace"], year=2024, doi="10.1000/a"),
                PaperRecord(title="No Identifier"),
            ]
        )
    finally:
        library.close()
    out = tmp_path / "bib"
    code = main(["export", "--out", str(out), "--db", str(db), "--format", "both", "--quiet"])
    assert code == 0
    bib = (out / "references.bib").read_text()
    assert "@" in bib and "A Real Paper" in bib
    assert "No Identifier" not in bib
    assert (out / "references.ris").is_file()


def test_export_empty_library_returns_no_records(tmp_path: Path) -> None:
    db = tmp_path / "empty.duckdb"
    Library(path=db).close()
    code = main(["export", "--out", str(tmp_path / "out"), "--db", str(db), "--quiet"])
    assert code == 3


def test_cache_info(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "lib.duckdb"
    Library(path=db).close()
    code = main(["cache", "info", "--db", str(db)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["papers"] == 0


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "paperscout" in capsys.readouterr().out


def test_missing_required_out_is_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["scout", "topic"])
    assert excinfo.value.code == 2
