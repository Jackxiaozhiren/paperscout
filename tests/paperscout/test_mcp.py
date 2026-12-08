"""MCP server: protocol handshake, tool catalogue, citation-safe tool calls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from paperscout.config import Settings
from paperscout.mcp_server import PROTOCOL_VERSION, MCPServer
from paperscout.models import PaperRecord
from paperscout.storage.library import Library


@pytest.fixture
def server(tmp_path: Path) -> tuple[MCPServer, Path]:
    db = tmp_path / "lib.duckdb"
    library = Library(path=db)
    try:
        library.upsert(
            [
                PaperRecord(title="Grounded Generation", authors=["Ada Lovelace"], year=2024, doi="10.1000/g"),
                PaperRecord(title="No Identifier"),
            ]
        )
    finally:
        library.close()
    settings = Settings.from_env(offline=True, cache_dir=tmp_path / "cache", local_data_dir=tmp_path / "no-data", llm=False)
    return MCPServer(settings=settings, out_root=tmp_path / "mcp", db_path=db), db


def test_initialize_handshake(server) -> None:
    mcp, _db = server
    response = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert response is not None
    result = response["result"]
    assert result["protocolVersion"] == PROTOCOL_VERSION
    assert result["serverInfo"]["name"] == "paperscout"
    assert "tools" in result["capabilities"]


def test_initialized_notification_has_no_response(server) -> None:
    mcp, _db = server
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_tools_list_exposes_four_tools(server) -> None:
    mcp, _db = server
    response = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [tool["name"] for tool in response["result"]["tools"]]
    assert names == ["scout_papers", "falsify_research_idea", "mine_research_gaps", "export_bibtex"]
    for tool in response["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"
        assert tool["description"]


def test_export_tool_respects_identifier_gate(server, tmp_path: Path) -> None:
    mcp, _db = server
    out = tmp_path / "export"
    response = mcp.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "export_bibtex",
                "arguments": {"format": "both", "out_dir": str(out)},
            },
        }
    )
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["exported"] == 1
    assert payload["skipped_no_identifier"] == 1
    assert "No Identifier" not in payload["bibtex"]
    assert (out / "references.bib").is_file()
    assert (out / "references.ris").is_file()


def test_unknown_tool_is_an_error_object(server) -> None:
    mcp, _db = server
    response = mcp.handle(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    )
    assert response["error"]["code"] == -32602


def test_unknown_method_error(server) -> None:
    mcp, _db = server
    response = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "prompts/list"})
    assert response["error"]["code"] == -32601


def test_ping(server) -> None:
    mcp, _db = server
    assert mcp.handle({"jsonrpc": "2.0", "id": 6, "method": "ping"})["result"] == {}


def test_stdio_serve_roundtrip(server, tmp_path: Path) -> None:
    mcp, _db = server
    import io

    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                "not json",
            ]
        )
        + "\n"
    )
    stdout = io.StringIO()
    assert mcp.serve(stdin, stdout) == 0
    lines = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
    assert lines[0]["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert lines[1]["result"]["tools"]
    assert lines[2]["error"]["code"] == -32700


def test_subprocess_stdio_handshake(tmp_path: Path, repo_root: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    env.pop("OPENALEX_API_KEY", None)
    process = subprocess.run(
        [sys.executable, "-m", "paperscout", "mcp", "--out", str(tmp_path / "mcp"), "--db", str(tmp_path / "x.duckdb")],
        input=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        cwd=tmp_path,
    )
    assert process.returncode == 0, process.stderr
    lines = [json.loads(line) for line in process.stdout.strip().splitlines()]
    assert lines[0]["result"]["serverInfo"]["name"] == "paperscout"
    assert {tool["name"] for tool in lines[1]["result"]["tools"]} == {
        "scout_papers",
        "falsify_research_idea",
        "mine_research_gaps",
        "export_bibtex",
    }
