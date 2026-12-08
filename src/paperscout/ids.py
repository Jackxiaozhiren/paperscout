"""Deterministic identifier normalisation.

The zero-fabrication rule of this project is enforced structurally: a record is only
*citable* if at least one of ``doi`` / ``arxiv_id`` / ``openalex_id`` /
``openreview_forum`` survives normalisation here. Title fingerprints exist to help
de-duplicate, never to serve as a citation key.

Normalisation is intentionally conservative -- if a string does not match a known
shape it becomes ``None`` rather than a plausible-looking identifier.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from urllib.parse import unquote

__all__ = [
    "canonical_id",
    "extract_openalex_id",
    "is_verifiable_id",
    "normalize_arxiv_id",
    "normalize_doi",
    "normalize_openreview_forum",
    "title_fingerprint",
]

_DOI_BODY = re.compile(r"^10\.\d{4,9}/\S+$")
_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)

_ARXIV_NEW = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_ARXIV_OLD = re.compile(r"([a-z][a-z\-]*(?:\.[A-Za-z]{2})?/\d{7})(?:v\d+)?", re.IGNORECASE)
_ARXIV_URL = re.compile(
    r"^(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|arxiv:\s*)", re.IGNORECASE
)

_OPENALEX_WORK = re.compile(r"(?:openalex\.org/)?(W\d{6,})", re.IGNORECASE)
_OPENREVIEW_FORUM = re.compile(r"^[A-Za-z0-9_-]{6,24}$")

_VERIFIABLE_PREFIXES = ("doi:", "arxiv:", "openalex:", "openreview:")


def normalize_doi(value: str | None) -> str | None:
    """Return a lowercase bare DOI (``10.1145/...``) or ``None``."""
    if not value:
        return None
    text = unquote(value.strip())
    for _ in range(2):  # handles "https://doi.org/doi:10.x/y" style doubling
        text = _DOI_PREFIX.sub("", text)
    text = text.strip().rstrip(".,;)]}'\"").strip()
    if not _DOI_BODY.match(text):
        return None
    return text.lower()


def normalize_arxiv_id(value: str | None) -> str | None:
    """Return a version-less arXiv id (``2101.00001`` or ``cs/0112017``) or ``None``."""
    if not value:
        return None
    text = _ARXIV_URL.sub("", value.strip()).replace(".pdf", "")
    text = text.strip().strip("/").rstrip(".,;)]}")
    match = _ARXIV_NEW.search(text)
    if match:
        return match.group(1)
    match = _ARXIV_OLD.search(text)
    if match:
        return match.group(1)
    return None


def extract_openalex_id(value: str | None) -> str | None:
    """Return a bare OpenAlex work id (``W1234567890``) or ``None``."""
    if not value:
        return None
    match = _OPENALEX_WORK.search(value.strip())
    if not match:
        return None
    return "W" + match.group(1)[1:]


def normalize_openreview_forum(value: str | None) -> str | None:
    """Return a bare OpenReview forum id (``abcDEF1234``) or ``None``.

    OpenReview ids are opaque; we accept the common ``id=`` URL form and reject
    anything that is not a short alphanumeric token.
    """
    if not value:
        return None
    text = value.strip()
    text = re.sub(r"^https?://openreview\.net/(?:forum|pdf)\?id=", "", text, flags=re.I)
    text = text.split("&")[0].split("?")[0].strip()
    if not _OPENREVIEW_FORUM.match(text):
        return None
    return text


def title_fingerprint(title: str, year: int | None = None) -> str:
    """Stable 16-hex fingerprint of a title (optionally salted by year).

    Used only for de-duplication and local joins. NFKD folding plus removal of LaTeX
    math delimiters keeps ``$\\ell_2$`` and ``l2`` from splitting the same paper.
    """
    text = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode()
    text = text.lower()
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"\\[a-z]+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    if year is not None:
        text = f"{text}#{year}"
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def canonical_id(
    *,
    doi: str | None = None,
    arxiv_id: str | None = None,
    openalex_id: str | None = None,
    openreview_forum: str | None = None,
    title: str | None = None,
    year: int | None = None,
) -> str:
    """Pick the strongest deterministic id, in a fixed priority order.

    Priority is DOI > arXiv > OpenAlex > OpenReview > title fingerprint. The order is
    stable across runs because the same paper seen through different sources must land
    on the same primary key (the upsert path depends on it).
    """
    if doi:
        normalized = normalize_doi(doi)
        if normalized:
            return f"doi:{normalized}"
    if arxiv_id:
        normalized_arxiv = normalize_arxiv_id(arxiv_id)
        if normalized_arxiv:
            return f"arxiv:{normalized_arxiv}"
    if openalex_id:
        normalized_oa = extract_openalex_id(openalex_id)
        if normalized_oa:
            return f"openalex:{normalized_oa}"
    if openreview_forum:
        normalized_forum = normalize_openreview_forum(openreview_forum)
        if normalized_forum:
            return f"openreview:{normalized_forum}"
    if title:
        return f"title:{title_fingerprint(title, year)}"
    raise ValueError("cannot build canonical id without any identifier or title")


def is_verifiable_id(value: str) -> bool:
    """True when a canonical id can be checked by a human against a public registry."""
    return value.startswith(_VERIFIABLE_PREFIXES)
