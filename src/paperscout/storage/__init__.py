"""Storage layer: library, de-duplication and lexical retrieval."""

from __future__ import annotations

from paperscout.storage.dedupe import deduplicate, merge_records
from paperscout.storage.library import Library, LibraryHit, UpsertStats, open_library
from paperscout.storage.textindex import (
    BM25Index,
    SearchHit,
    build_idf,
    cosine,
    tfidf_vector,
    tokenize,
)

__all__ = [
    "BM25Index",
    "Library",
    "LibraryHit",
    "SearchHit",
    "UpsertStats",
    "build_idf",
    "cosine",
    "deduplicate",
    "merge_records",
    "open_library",
    "tfidf_vector",
    "tokenize",
]
