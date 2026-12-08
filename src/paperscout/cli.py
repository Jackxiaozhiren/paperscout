"""Command line interface.

Three commands cover the whole workflow::

    paperscout scout "retrieval-augmented generation faithfulness" --since 2023 --out ./dossier
    paperscout falsify "my idea in one sentence" --out ./audit
    paperscout demo --offline --out /tmp/paperscout-demo

Plus ``gaps`` (matrix only), ``export`` (BibTeX/RIS from the local library), ``cache`` and
``mcp`` (stdio MCP server for Claude Code / Cursor / WorkBuddy).

Output is human-readable by default and ``--json`` emits the dossier summary for piping.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from paperscout.config import Settings
from paperscout.errors import OfflineError, PaperScoutError
from paperscout.export.bibtex import to_bibtex, to_ris
from paperscout.service.api import Dossier, demo, falsify, mine_gaps, scout
from paperscout.storage.library import Library
from paperscout.version import __version__

__all__ = ["build_parser", "main"]

_EXIT_RUNTIME = 1
_EXIT_USAGE = 2
_EXIT_NO_RECORDS = 3
_EXIT_OFFLINE = 4


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache-dir", type=Path, default=None, help="library/cache directory")
    parser.add_argument("--db", type=Path, default=None, help="explicit DuckDB/SQLite library path")
    parser.add_argument("--offline", action="store_true", help="forbid network access")
    parser.add_argument("--quiet", action="store_true", help="only print errors")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON summary")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paperscout",
        description="Kill-first literature scouting, collision falsification and research path planning.",
    )
    parser.add_argument("--version", action="version", version=f"paperscout {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scout_parser = sub.add_parser("scout", help="topic -> corpus -> gap matrix -> paths -> HTML brief")
    scout_parser.add_argument("topic", help="research topic")
    scout_parser.add_argument("--out", type=Path, required=True, help="output directory")
    scout_parser.add_argument("--since", type=int, default=2020)
    scout_parser.add_argument("--until", type=int, default=None)
    scout_parser.add_argument("--limit", type=int, default=60)
    scout_parser.add_argument("--sources", default=None, help="comma list: openalex,arxiv,semantic_scholar,openreview_local")
    scout_parser.add_argument("--refresh", action="store_true", help="ignore the query cache")
    scout_parser.add_argument("--no-local-reviews", action="store_true", help="do not read the local ICLR review corpus")
    _add_common(scout_parser)

    falsify_parser = sub.add_parser("falsify", help="idea -> adversarial queries -> exclusion ledger")
    falsify_parser.add_argument("idea", help="the research idea, in one or two sentences")
    falsify_parser.add_argument("--out", type=Path, required=True)
    falsify_parser.add_argument("--since", type=int, default=2019)
    falsify_parser.add_argument("--per-query", type=int, default=20)
    falsify_parser.add_argument("--max-queries", type=int, default=8)
    falsify_parser.add_argument("--sources", default=None)
    falsify_parser.add_argument("--refresh", action="store_true")
    falsify_parser.add_argument("--llm", action="store_true", help="optional LLM prose, citation-gated")
    falsify_parser.add_argument("--no-local-reviews", action="store_true")
    _add_common(falsify_parser)

    gaps_parser = sub.add_parser("gaps", help="matrix only: red ocean vs candidate gaps")
    gaps_parser.add_argument("topic")
    gaps_parser.add_argument("--out", type=Path, default=None, help="write gaps.json here")
    gaps_parser.add_argument("--since", type=int, default=2020)
    gaps_parser.add_argument("--limit", type=int, default=60)
    gaps_parser.add_argument("--sources", default=None)
    _add_common(gaps_parser)

    demo_parser = sub.add_parser("demo", help="offline end-to-end run on bundled real metadata")
    demo_parser.add_argument("--out", type=Path, required=True)
    demo_parser.add_argument("--topic", default=None, help="demo topic id (see `paperscout demo --list`)")
    demo_parser.add_argument("--list", action="store_true", help="list bundled demo topics and exit")
    _add_common(demo_parser)

    export_parser = sub.add_parser("export", help="BibTeX/RIS from the local library")
    export_parser.add_argument("--out", type=Path, required=True)
    export_parser.add_argument("--limit", type=int, default=500)
    export_parser.add_argument("--format", choices=["bibtex", "ris", "both"], default="both")
    _add_common(export_parser)

    cache_parser = sub.add_parser("cache", help="inspect or clear the query cache")
    cache_parser.add_argument("action", choices=["info", "clear"])
    _add_common(cache_parser)

    mcp_parser = sub.add_parser("mcp", help="stdio MCP server (tools: scout_papers, falsify_research_idea, ...)")
    mcp_parser.add_argument("--out", type=Path, default=Path.cwd() / "paperscout-mcp")
    _add_common(mcp_parser)

    return parser


def _settings(args: argparse.Namespace) -> Settings:
    return Settings.from_env(offline=bool(args.offline), cache_dir=args.cache_dir)


def _print_summary(dossier: Dossier, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(dossier.summary(), indent=2, ensure_ascii=False))
        return
    print(f"\nPaperScout · {dossier.mode}")
    print(f"  title      : {dossier.title}")
    print(f"  records    : {len(dossier.records)} ({len(dossier.citable)} citable)")
    print(f"  prisma     : {dossier.prisma.as_dict()}")
    if dossier.ledger:
        print(f"  verdict    : {dossier.ledger.verdict} — {dossier.ledger.headline}")
        for row in dossier.ledger.rows[:6]:
            print(f"    - {row.label:<32} {row.verdict:<10} direct={row.direct} partial={row.partial}")
    if dossier.matrix:
        print(f"  methods    : {dossier.matrix.methods}")
        gaps = dossier.matrix.candidate_gaps[:5]
        if gaps:
            print("  gaps       :")
            for cell in gaps:
                print(
                    f"    - {cell.method:<24} x {cell.label[:34]:<34} "
                    f"gap={cell.gap_score:.2f} ({cell.papers}/{cell.family_papers})"
                )
        reds = dossier.matrix.red_ocean[:3]
        if reds:
            print("  red ocean  :")
            for cell in reds:
                print(f"    - {cell.method:<24} x {cell.label[:34]:<34} {cell.papers} papers")
    if dossier.paths:
        print("  paths      :")
        for path in dossier.paths:
            print(f"    {path.rank}. {path.title}  (gap {path.gap_score:.2f})")
    for warning in dossier.warnings[:6]:
        print(f"  ! {warning}")
    print(f"  report     : {dossier.report_path}")
    print(f"  bibliography: {dossier.bib_path} / {dossier.ris_path}")
    print(f"  data       : {dossier.json_path}")


def _run(args: argparse.Namespace) -> int:
    settings = _settings(args)
    if args.command == "scout":
        sources = tuple(item.strip() for item in args.sources.split(",")) if args.sources else None
        dossier = scout(
            args.topic,
            out_dir=args.out,
            settings=settings,
            since=args.since,
            until=args.until,
            limit=args.limit,
            sources=sources,
            refresh=args.refresh,
            use_reviews=not args.no_local_reviews,
            db_path=args.db,
        )
        if not args.quiet:
            _print_summary(dossier, as_json=args.json)
        return 0 if dossier.citable else _EXIT_NO_RECORDS

    if args.command == "falsify":
        sources = tuple(item.strip() for item in args.sources.split(",")) if args.sources else None
        dossier = falsify(
            args.idea,
            out_dir=args.out,
            settings=settings,
            since=args.since,
            per_query=args.per_query,
            max_queries=args.max_queries,
            sources=sources,
            refresh=args.refresh,
            use_llm=args.llm,
            use_reviews=not args.no_local_reviews,
            db_path=args.db,
        )
        if not args.quiet:
            _print_summary(dossier, as_json=args.json)
        return 0 if dossier.citable else _EXIT_NO_RECORDS

    if args.command == "gaps":
        matrix = mine_gaps(
            args.topic, settings=settings, since=args.since, limit=args.limit, out_dir=args.out
        )
        payload = matrix.as_dict()
        if args.out:
            Path(args.out).expanduser().mkdir(parents=True, exist_ok=True)
            (Path(args.out).expanduser() / "gaps.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        if not args.quiet:
            if args.json:
                print(json.dumps(payload, indent=2, ensure_ascii=False))
            else:
                print(f"papers={matrix.papers} unmapped={matrix.unmapped_papers}")
                print(f"methods={matrix.methods}")
                print("candidate gaps:")
                for cell in matrix.candidate_gaps[:8]:
                    print(f"  - {cell.method} x {cell.label}: gap {cell.gap_score:.2f} ({cell.papers}/{cell.family_papers})")
                print("red ocean:")
                for cell in matrix.red_ocean[:8]:
                    print(f"  - {cell.method} x {cell.label}: {cell.papers} papers")
        return 0

    if args.command == "demo":
        if args.list:
            from paperscout.demo import list_topics

            for topic in list_topics():
                print(f"{topic['id']}: {topic['title']} ({topic['records']} records)")
            return 0
        dossier = demo(out_dir=args.out, settings=settings.with_overrides(offline=True), topic_id=args.topic)
        if not args.quiet:
            _print_summary(dossier, as_json=args.json)
        return 0 if dossier.citable else _EXIT_NO_RECORDS

    if args.command == "export":
        db = args.db or (settings.cache_dir / "library.duckdb")
        library = Library(path=db)
        try:
            records = library.all_records(limit=args.limit)
        finally:
            library.close()
        out = Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        bibtex, exported, skipped = to_bibtex(records)
        ris, _exported_ris, _skipped_ris = to_ris(records)
        if args.format in {"bibtex", "both"}:
            (out / "references.bib").write_text(bibtex, encoding="utf-8")
        if args.format in {"ris", "both"}:
            (out / "references.ris").write_text(ris, encoding="utf-8")
        if not args.quiet:
            print(f"exported {exported} records, skipped {skipped} without a deterministic identifier")
            print(f"wrote {out}")
        return 0 if exported else _EXIT_NO_RECORDS

    if args.command == "cache":
        db = args.db or (settings.cache_dir / "library.duckdb")
        library = Library(path=db)
        try:
            if args.action == "clear":
                removed = library.cache_clear()
                print(f"cleared {removed} cached queries") if not args.quiet else None
            else:
                stats = library.stats()
                print(json.dumps(stats, indent=2, ensure_ascii=False)) if not args.quiet else None
        finally:
            library.close()
        return 0

    if args.command == "mcp":
        from paperscout.mcp_server import main as mcp_main

        return mcp_main(settings, db_path=args.db, out_root=args.out)

    raise AssertionError(f"unhandled command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except OfflineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _EXIT_OFFLINE
    except PaperScoutError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return _EXIT_RUNTIME
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
