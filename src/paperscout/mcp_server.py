"""Minimal, dependency-free MCP server over stdio (JSON-RPC 2.0).

Works with Claude Code, Cursor, WorkBuddy and any other MCP client that speaks
newline-delimited JSON-RPC: no SDK, no extra dependency, no stdout pollution (all logs go
to stderr, because stdout is the transport).

Exposed tools:

* ``scout_papers`` -- retrieve a topic and return the landscape summary;
* ``falsify_research_idea`` -- the kill-first collision audit;
* ``mine_research_gaps`` -- the method x flaw matrix;
* ``export_bibtex`` -- deterministic BibTeX/RIS from the local library.

Every tool returns JSON text inside a normal MCP ``content`` block. Errors are reported as
``isError: true`` with a stable message, never as a crashed server.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from paperscout.config import Settings
from paperscout.errors import PaperScoutError
from paperscout.export.bibtex import to_bibtex, to_ris
from paperscout.models import utcnow
from paperscout.service.api import falsify, mine_gaps, scout
from paperscout.storage.library import Library
from paperscout.version import __version__

__all__ = ["PROTOCOL_VERSION", "TOOLS", "MCPServer", "tool_catalog"]

PROTOCOL_VERSION = "2024-11-05"


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "scout_papers",
        "description": (
            "Retrieve a research topic across OpenAlex/arXiv/OpenReview, de-duplicate, mine unresolved "
            "flaws, build a method x flaw gap matrix and return the summary (plus paths to a full HTML brief)."
        ),
        "inputSchema": _schema(
            {
                "topic": {"type": "string", "description": "research topic, e.g. 'retrieval-augmented generation faithfulness'"},
                "since": {"type": "integer", "minimum": 1900, "maximum": 2100, "default": 2020},
                "until": {"type": "integer", "minimum": 1900, "maximum": 2100},
                "limit": {"type": "integer", "minimum": 5, "maximum": 300, "default": 50},
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["openalex", "arxiv", "semantic_scholar", "openreview_local"]},
                },
            },
            ["topic"],
        ),
    },
    {
        "name": "falsify_research_idea",
        "description": (
            "Kill-first novelty audit: expand one idea into adversarial queries, classify real papers as "
            "DIRECT_COLLISION / PARTIAL_OVERLAP / ADJACENT_CONTEXT and return an exclusion ledger. "
            "All cited records carry a DOI/arXiv/OpenAlex/OpenReview id."
        ),
        "inputSchema": _schema(
            {
                "idea": {"type": "string", "description": "the research idea, one or two sentences"},
                "since": {"type": "integer", "minimum": 1900, "maximum": 2100, "default": 2019},
                "max_queries": {"type": "integer", "minimum": 2, "maximum": 9, "default": 6},
                "per_query": {"type": "integer", "minimum": 5, "maximum": 50, "default": 15},
                "use_llm": {"type": "boolean", "default": False, "description": "enable optional LLM prose (citation-gated)"},
            },
            ["idea"],
        ),
    },
    {
        "name": "mine_research_gaps",
        "description": (
            "Return the Method x Unresolved-Flaw sparse matrix for a topic: red-ocean cells to exclude, "
            "candidate gaps ranked by pressure x scarcity, and the flaw evidence behind each cell."
        ),
        "inputSchema": _schema(
            {
                "topic": {"type": "string"},
                "since": {"type": "integer", "minimum": 1900, "maximum": 2100, "default": 2020},
                "limit": {"type": "integer", "minimum": 5, "maximum": 300, "default": 50},
            },
            ["topic"],
        ),
    },
    {
        "name": "export_bibtex",
        "description": (
            "Export the local library (or one topic's hits) as deterministic BibTeX/RIS. Records without a "
            "deterministic identifier are skipped and counted, never invented."
        ),
        "inputSchema": _schema(
            {
                "format": {"type": "string", "enum": ["bibtex", "ris", "both"], "default": "bibtex"},
                "out_dir": {"type": "string", "description": "optional directory to write references.bib/.ris"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5000, "default": 500},
            },
        ),
    },
]


def tool_catalog() -> list[dict[str, Any]]:
    return [
        {"name": tool["name"], "description": tool["description"], "inputSchema": tool["inputSchema"]}
        for tool in TOOLS
    ]


@dataclass
class MCPServer:
    """JSON-RPC dispatcher plus the tool implementations."""

    settings: Settings
    out_root: Path = field(default_factory=lambda: Path.cwd() / "paperscout-mcp")
    db_path: Path | None = None
    _initialized: bool = False

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = request.get("method")
        request_id = request.get("id")
        params = request.get("params") or {}
        is_notification = "id" not in request
        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "paperscout", "version": __version__},
                }
                self._initialized = True
            elif method in {"notifications/initialized", "initialized"}:
                return None
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": tool_catalog()}
            elif method == "tools/call":
                result = self._call_tool(params)
            else:
                return _error(request_id, -32601, f"method not found: {method}")
        except PaperScoutError as exc:
            return _error(request_id, -32000, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            return _error(request_id, -32602, f"invalid params: {exc}")
        except Exception as exc:
            return _error(request_id, -32603, f"internal error: {exc}")
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = self._handlers().get(str(name))
        if handler is None:
            raise KeyError(f"unknown tool {name!r}")
        payload = handler(arguments)
        text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def _handlers(self) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
        return {
            "scout_papers": self._scout,
            "falsify_research_idea": self._falsify,
            "mine_research_gaps": self._gaps,
            "export_bibtex": self._export,
        }

    # -- tools -------------------------------------------------------------
    def _out(self, name: str) -> Path:
        stamp = utcnow().strftime("%Y%m%d-%H%M%S")
        return self.out_root / f"{name}-{stamp}"

    def _scout(self, args: dict[str, Any]) -> dict[str, Any]:
        topic = str(args["topic"])
        dossier = scout(
            topic,
            out_dir=self._out("scout"),
            settings=self.settings,
            since=args.get("since", 2020),
            until=args.get("until"),
            limit=int(args.get("limit", 50)),
            sources=tuple(args["sources"]) if args.get("sources") else None,
            db_path=self.db_path,
        )
        return {
            "summary": dossier.summary(),
            "methods": dossier.matrix.methods if dossier.matrix else {},
            "candidate_gaps": [cell.as_dict() for cell in dossier.matrix.candidate_gaps[:5]]
            if dossier.matrix
            else [],
            "red_ocean": [cell.as_dict() for cell in dossier.matrix.red_ocean[:3]] if dossier.matrix else [],
            "paths": [path.as_dict() for path in dossier.paths],
            "report": str(dossier.report_path),
        }

    def _falsify(self, args: dict[str, Any]) -> dict[str, Any]:
        idea = str(args["idea"])
        dossier = falsify(
            idea,
            out_dir=self._out("falsify"),
            settings=self.settings,
            since=args.get("since", 2019),
            max_queries=int(args.get("max_queries", 6)),
            per_query=int(args.get("per_query", 15)),
            use_llm=bool(args.get("use_llm", False)),
            db_path=self.db_path,
        )
        ledger = dossier.ledger
        return {
            "verdict": ledger.verdict if ledger else "unknown",
            "headline": ledger.headline if ledger else "",
            "totals": ledger.totals if ledger else {},
            "rows": [row.as_dict() for row in ledger.rows] if ledger else [],
            "report": str(dossier.report_path),
            "bibliography": str(dossier.bib_path),
            "records": len(dossier.records),
            "prisma": dossier.prisma.as_dict(),
        }

    def _gaps(self, args: dict[str, Any]) -> dict[str, Any]:
        matrix = mine_gaps(
            str(args["topic"]),
            settings=self.settings,
            since=args.get("since", 2020),
            limit=int(args.get("limit", 50)),
        )
        return {
            "papers": matrix.papers,
            "methods": matrix.methods,
            "candidate_gaps": [cell.as_dict() for cell in matrix.candidate_gaps[:6]],
            "red_ocean": [cell.as_dict() for cell in matrix.red_ocean[:6]],
            "notes": matrix.notes,
        }

    def _export(self, args: dict[str, Any]) -> dict[str, Any]:
        db = self.db_path or (self.settings.cache_dir / "library.duckdb")
        library = Library(path=db)
        try:
            records = library.all_records(limit=int(args.get("limit", 500)))
        finally:
            library.close()
        fmt = str(args.get("format", "bibtex"))
        bibtex, bib_exported, bib_skipped = to_bibtex(records)
        ris, _ris_exported, _ris_skipped = to_ris(records)
        written: list[str] = []
        out_dir = args.get("out_dir")
        if out_dir:
            target = Path(str(out_dir)).expanduser()
            target.mkdir(parents=True, exist_ok=True)
            if fmt in {"bibtex", "both"}:
                (target / "references.bib").write_text(bibtex, encoding="utf-8")
                written.append(str(target / "references.bib"))
            if fmt in {"ris", "both"}:
                (target / "references.ris").write_text(ris, encoding="utf-8")
                written.append(str(target / "references.ris"))
        payload: dict[str, Any] = {
            "exported": bib_exported,
            "skipped_no_identifier": bib_skipped,
            "written": written,
            "format": fmt,
        }
        if fmt in {"bibtex", "both"}:
            payload["bibtex"] = bibtex[:20000]
        if fmt in {"ris", "both"}:
            payload["ris"] = ris[:20000]
        return payload

    # -- transport ---------------------------------------------------------
    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            response: dict[str, Any] | None
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                response = _error(None, -32700, "parse error")
            else:
                if not isinstance(request, dict):
                    response = _error(None, -32600, "invalid request")
                else:
                    response = self.handle(request)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
        return 0


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def main(settings: Settings | None = None, db_path: Path | None = None, out_root: Path | None = None) -> int:
    server = MCPServer(
        settings=settings or Settings.from_env(),
        out_root=out_root or (Path.cwd() / "paperscout-mcp"),
        db_path=db_path,
    )
    return server.serve()
