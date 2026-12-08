"""Local library: DuckDB by default, SQLite where DuckDB is unavailable.

One schema, one set of SQL statements, two engines. The schema is intentionally plain
(TEXT/INTEGER/REAL plus JSON payloads) so that neither engine's dialect leaks into the
query layer; BM25 and TF-IDF run in Python over the loaded rows.

Everything is idempotent:

* papers key on ``canonical_id`` and upsert through the alias table, so re-running a
  query updates citation counts without creating a second row;
* query results are cached by ``query_hash`` with an explicit TTL, so "searched once,
  reused in milliseconds" holds across CLI invocations;
* runs are recorded for auditability, never overwritten.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from paperscout.errors import ConfigurationError, MigrationError
from paperscout.models import PaperRecord, utcnow
from paperscout.storage.dedupe import merge_records
from paperscout.storage.textindex import BM25Index, SearchHit, build_idf, cosine, tfidf_vector

__all__ = ["Library", "LibraryHit", "UpsertStats", "open_library"]

_SCHEMA_VERSION = "1"

_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS papers (
        canonical_id TEXT PRIMARY KEY,
        doi TEXT,
        arxiv_id TEXT,
        openalex_id TEXT,
        openreview_forum TEXT,
        title TEXT NOT NULL,
        year INTEGER,
        venue TEXT,
        venue_tier TEXT,
        abstract TEXT,
        citation_count INTEGER,
        url TEXT,
        source TEXT,
        fingerprint TEXT,
        payload TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE TABLE IF NOT EXISTS aliases (alias TEXT PRIMARY KEY, canonical_id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS query_cache (query_hash TEXT PRIMARY KEY, payload TEXT, fetched_at TEXT)",
    """
    CREATE TABLE IF NOT EXISTS flaws (
        canonical_id TEXT,
        class_id TEXT,
        weight REAL,
        evidence TEXT,
        origin TEXT,
        PRIMARY KEY (canonical_id, class_id, origin)
    )
    """,
    "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, kind TEXT, created_at TEXT, payload TEXT)",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)",
)

_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_papers_fp ON papers(fingerprint)",
    "CREATE INDEX IF NOT EXISTS idx_papers_year ON papers(year)",
    "CREATE INDEX IF NOT EXISTS idx_aliases_cid ON aliases(canonical_id)",
)


@dataclass(frozen=True)
class LibraryHit:
    """A paper plus its retrieval score."""

    record: PaperRecord
    score: float
    matched: tuple[str, ...] = ()


@dataclass
class UpsertStats:
    inserted: int = 0
    updated: int = 0
    merged: int = 0

    @property
    def total(self) -> int:
        return self.inserted + self.updated


@dataclass
class Library:
    """Persistent paper store."""

    path: Path | str = ":memory:"
    engine: str = "auto"
    _conn: Any = field(default=None, init=False, repr=False)
    _engine: str = field(default="", init=False, repr=False)
    _index: BM25Index | None = field(default=None, init=False, repr=False)
    _idf: dict[str, float] | None = field(default=None, init=False, repr=False)
    _docs: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        target = str(self.path)
        if self.engine not in {"auto", "duckdb", "sqlite"}:
            raise ConfigurationError(f"unknown storage engine: {self.engine!r}")
        chosen = self.engine
        if chosen == "auto":
            try:
                import duckdb
            except ImportError:  # pragma: no cover - environment dependent
                chosen = "sqlite"
            else:
                chosen = "duckdb"
        if target != ":memory:":
            Path(target).parent.mkdir(parents=True, exist_ok=True)
        self._engine = chosen
        if chosen == "duckdb":
            import duckdb

            self._conn = duckdb.connect(target)
        else:
            self._conn = sqlite3.connect(target)
        self._create_schema()

    # -- lifecycle ---------------------------------------------------------
    @property
    def engine_name(self) -> str:
        return self._engine

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Library:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        for statement in _SCHEMA:
            self._conn.execute(statement)
        try:
            for statement in _INDEXES:
                self._conn.execute(statement)
        except Exception:  # pragma: no cover - index support differs by engine version
            pass
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)", ["schema_version", _SCHEMA_VERSION]
            )
        elif str(row[0]) != _SCHEMA_VERSION:
            raise MigrationError(
                f"library schema {row[0]} != expected {_SCHEMA_VERSION}; use a new --db path"
            )
        self._commit()

    def _commit(self) -> None:
        commit = getattr(self._conn, "commit", None)
        if callable(commit):
            commit()

    # -- writes ------------------------------------------------------------
    def upsert(self, records: list[PaperRecord]) -> UpsertStats:
        stats = UpsertStats()
        for record in records:
            outcome = self._upsert_one(record)
            if outcome == "inserted":
                stats.inserted += 1
            elif outcome == "updated":
                stats.updated += 1
            else:
                stats.merged += 1
        if records:
            self._invalidate()
            self._commit()
        return stats

    def _upsert_one(self, record: PaperRecord) -> str:
        existing_id = self._alias_lookup(record)
        row = self._fetch_row(existing_id) if existing_id else None
        if row is None:
            self._insert_record(record)
            self._write_aliases(record)
            return "inserted"
        existing = PaperRecord.model_validate_json(row["payload"])
        merged = merge_records(existing, record)
        if merged.canonical_id == existing.canonical_id:
            self._update_record(merged)
            self._write_aliases(merged)
            return "updated"
        # A stronger identifier arrived (e.g. OpenAlex paper later matched to a DOI).
        self._delete_record(existing.canonical_id)
        self._insert_record(merged)
        self._repoint_aliases(existing.canonical_id, merged.canonical_id)
        self._write_aliases(merged)
        return "merged"

    def _alias_lookup(self, record: PaperRecord) -> str | None:
        keys = sorted(record.dedupe_keys())
        placeholders = ",".join("?" for _ in keys)
        rows = self._conn.execute(
            f"SELECT canonical_id FROM aliases WHERE alias IN ({placeholders})", keys
        ).fetchall()
        if not rows:
            return None
        # Deterministic: prefer an existing DOI/arXiv row if several aliases disagree.
        return sorted({str(row[0]) for row in rows})[0]

    def _fetch_row(self, canonical_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT canonical_id, payload FROM papers WHERE canonical_id = ?", [canonical_id]
        ).fetchone()
        if row is None:
            return None
        return {"canonical_id": row[0], "payload": row[1]}

    def _insert_record(self, record: PaperRecord) -> None:
        now = utcnow().isoformat()
        self._conn.execute(
            """
            INSERT INTO papers (canonical_id, doi, arxiv_id, openalex_id, openreview_forum,
                title, year, venue, venue_tier, abstract, citation_count, url, source,
                fingerprint, payload, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                record.canonical_id,
                record.doi,
                record.arxiv_id,
                record.openalex_id,
                record.openreview_forum,
                record.title,
                record.year,
                record.venue,
                record.venue_tier.value,
                record.abstract,
                record.citation_count,
                record.url,
                record.source.value,
                record.fingerprint,
                record.model_dump_json(),
                now,
            ],
        )

    def _update_record(self, record: PaperRecord) -> None:
        self._conn.execute(
            """
            UPDATE papers SET doi = ?, arxiv_id = ?, openalex_id = ?, openreview_forum = ?,
                title = ?, year = ?, venue = ?, venue_tier = ?, abstract = ?,
                citation_count = ?, url = ?, source = ?, fingerprint = ?, payload = ?,
                updated_at = ?
            WHERE canonical_id = ?
            """,
            [
                record.doi,
                record.arxiv_id,
                record.openalex_id,
                record.openreview_forum,
                record.title,
                record.year,
                record.venue,
                record.venue_tier.value,
                record.abstract,
                record.citation_count,
                record.url,
                record.source.value,
                record.fingerprint,
                record.model_dump_json(),
                utcnow().isoformat(),
                record.canonical_id,
            ],
        )

    def _delete_record(self, canonical_id: str) -> None:
        self._conn.execute("DELETE FROM papers WHERE canonical_id = ?", [canonical_id])
        self._conn.execute("DELETE FROM flaws WHERE canonical_id = ?", [canonical_id])

    def _write_aliases(self, record: PaperRecord) -> None:
        for alias in sorted(record.dedupe_keys()):
            self._conn.execute(
                "INSERT INTO aliases (alias, canonical_id) VALUES (?, ?) "
                "ON CONFLICT(alias) DO UPDATE SET canonical_id = excluded.canonical_id",
                [alias, record.canonical_id],
            )

    def _repoint_aliases(self, old: str, new: str) -> None:
        self._conn.execute("UPDATE aliases SET canonical_id = ? WHERE canonical_id = ?", [new, old])

    # -- reads -------------------------------------------------------------
    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM papers").fetchone()
        return int(row[0]) if row else 0

    def get(self, canonical_id: str) -> PaperRecord | None:
        row = self._conn.execute("SELECT payload FROM papers WHERE canonical_id = ?", [canonical_id]).fetchone()
        return PaperRecord.model_validate_json(row[0]) if row else None

    def find_by_alias(self, alias: str) -> PaperRecord | None:
        row = self._conn.execute(
            "SELECT p.payload FROM aliases a JOIN papers p ON p.canonical_id = a.canonical_id "
            "WHERE a.alias = ?",
            [alias],
        ).fetchone()
        return PaperRecord.model_validate_json(row[0]) if row else None

    def iter_records(self, *, limit: int | None = None) -> Iterator[PaperRecord]:
        sql = "SELECT payload FROM papers ORDER BY citation_count DESC, canonical_id"
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        for (payload,) in self._conn.execute(sql, params).fetchall():
            yield PaperRecord.model_validate_json(payload)

    def all_records(self, *, limit: int | None = None) -> list[PaperRecord]:
        return list(self.iter_records(limit=limit))

    def _ensure_index(self) -> BM25Index:
        if self._index is None:
            self._docs = {
                record.canonical_id: f"{record.title}. {record.title}. {record.abstract}"
                for record in self.iter_records()
            }
            self._index = BM25Index(self._docs)
            self._idf = build_idf(self._docs)
        return self._index

    def _invalidate(self) -> None:
        self._index = None
        self._idf = None
        self._docs = {}

    def search(self, query: str, *, limit: int = 20) -> list[LibraryHit]:
        index = self._ensure_index()
        hits: list[SearchHit] = index.search(query, limit=limit)
        out: list[LibraryHit] = []
        for hit in hits:
            record = self.get(hit.doc_id)
            if record is not None:
                out.append(LibraryHit(record=record, score=hit.score, matched=hit.matched))
        return out

    def similar(self, canonical_id: str, *, limit: int = 10) -> list[LibraryHit]:
        self._ensure_index()
        assert self._idf is not None
        target = self.get(canonical_id)
        if target is None:
            return []
        target_vector = tfidf_vector(f"{target.title} {target.abstract}", self._idf)
        scored: list[tuple[float, PaperRecord]] = []
        for record in self.iter_records():
            if record.canonical_id == canonical_id:
                continue
            score = cosine(target_vector, tfidf_vector(f"{record.title} {record.abstract}", self._idf))
            if score > 0:
                scored.append((score, record))
        scored.sort(key=lambda pair: (-pair[0], pair[1].canonical_id))
        return [LibraryHit(record=record, score=score) for score, record in scored[:limit]]

    # -- flaws -------------------------------------------------------------
    def add_flaws(
        self,
        canonical_id: str,
        observations: list[tuple[str, float, str]],
        *,
        origin: str,
    ) -> None:
        """Replace this origin's flaw rows for one paper (idempotent re-mining)."""
        self._conn.execute(
            "DELETE FROM flaws WHERE canonical_id = ? AND origin = ?", [canonical_id, origin]
        )
        for class_id, weight, evidence in observations:
            if weight <= 0:
                continue
            self._conn.execute(
                "INSERT INTO flaws (canonical_id, class_id, weight, evidence, origin) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(canonical_id, class_id, origin) "
                "DO UPDATE SET weight = excluded.weight, evidence = excluded.evidence",
                [canonical_id, class_id, float(weight), evidence[:600], origin],
            )
        self._commit()

    def flaws_for(self, canonical_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT class_id, weight, evidence, origin FROM flaws WHERE canonical_id = ? "
            "ORDER BY weight DESC",
            [canonical_id],
        ).fetchall()
        return [
            {"class_id": row[0], "weight": float(row[1]), "evidence": row[2], "origin": row[3]}
            for row in rows
        ]

    def all_flaws(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT canonical_id, class_id, weight, evidence, origin FROM flaws"
        ).fetchall()
        return [
            {
                "canonical_id": row[0],
                "class_id": row[1],
                "weight": float(row[2]),
                "evidence": row[3],
                "origin": row[4],
            }
            for row in rows
        ]

    # -- query cache -------------------------------------------------------
    def cache_get(self, query_hash: str, *, ttl_hours: float = 24 * 7) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload, fetched_at FROM query_cache WHERE query_hash = ?", [query_hash]
        ).fetchone()
        if row is None:
            return None
        try:
            fetched_at = utcnow().fromisoformat(row[1])
        except (TypeError, ValueError):
            return None
        if utcnow() - fetched_at > timedelta(hours=ttl_hours):
            return None
        payload = json.loads(row[0])
        return payload if isinstance(payload, dict) else None

    def cache_put(self, query_hash: str, payload: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO query_cache (query_hash, payload, fetched_at) VALUES (?, ?, ?) "
            "ON CONFLICT(query_hash) DO UPDATE SET payload = excluded.payload, "
            "fetched_at = excluded.fetched_at",
            [query_hash, json.dumps(payload, sort_keys=True), utcnow().isoformat()],
        )
        self._commit()

    def cache_clear(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()
        self._conn.execute("DELETE FROM query_cache")
        self._commit()
        return int(row[0]) if row else 0

    # -- runs --------------------------------------------------------------
    def record_run(self, kind: str, payload: dict[str, Any]) -> str:
        run_id = uuid.uuid4().hex[:16]
        self._conn.execute(
            "INSERT INTO runs (run_id, kind, created_at, payload) VALUES (?, ?, ?, ?)",
            [run_id, kind, utcnow().isoformat(), json.dumps(payload, sort_keys=True)],
        )
        self._commit()
        return run_id

    def list_runs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT run_id, kind, created_at, payload FROM runs ORDER BY created_at DESC LIMIT ?",
            [limit],
        ).fetchall()
        return [
            {"run_id": row[0], "kind": row[1], "created_at": row[2], "payload": json.loads(row[3])}
            for row in rows
        ]

    # -- stats -------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT COUNT(*), SUM(citation_count), MIN(year), MAX(year) FROM papers"
        ).fetchone()
        tiers = self._conn.execute(
            "SELECT venue_tier, COUNT(*) FROM papers GROUP BY venue_tier ORDER BY COUNT(*) DESC"
        ).fetchall()
        return {
            "engine": self._engine,
            "path": str(self.path),
            "papers": int(row[0] or 0) if row else 0,
            "citations": int(row[1] or 0) if row else 0,
            "year_min": row[2] if row else None,
            "year_max": row[3] if row else None,
            "by_tier": {str(tier): int(count) for tier, count in tiers},
        }


def open_library(path: Path | str, engine: str = "auto") -> Library:
    """Convenience constructor used by CLI/MCP/service."""
    return Library(path=path, engine=engine)
