"""Venue normalisation and tier assignment.

Tiering is deliberately coarse and auditable: a fixed, versioned token table rather
than an editorial judgement per paper. ``top`` means "a venue most ML/CS groups treat as
a flagship", ``strong`` means selective and respected, ``workshop`` is separated from
``strong`` on purpose so that workshop papers cannot inflate a "red ocean" cell.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from paperscout.enums import VenueTier

__all__ = ["VenueInfo", "classify_venue", "normalize_venue"]

_TOP_TOKENS: tuple[str, ...] = (
    "neurips", "nips", "neural information processing systems",
    "icml", "international conference on machine learning",
    "iclr", "international conference on learning representations",
    "acl", "annual meeting of the association for computational linguistics",
    "emnlp", "conference on empirical methods in natural language processing",
    "naacl", "cvpr", "computer vision and pattern recognition",
    "iccv", "international conference on computer vision",
    "eccv", "european conference on computer vision",
    "aaai", "ijcai", "kdd", "knowledge discovery and data mining",
    "sigir", "www", "the web conference", "uai", "uncertainty in artificial intelligence",
    "aistats", "artificial intelligence and statistics",
    "jmlr", "journal of machine learning research", "tmlr",
    "tpami", "pattern analysis and machine intelligence",
    "nature", "science", "cell", "pnas",
    "osdi", "sosp", "nsdi", "usenix security", "ieee symposium on security and privacy",
    "acm conference on computer and communications security", "ccs",
    "stoc", "focs", "soda", "icra", "rss", "robotics: science and systems",
    "miccai", "medical image computing and computer assisted intervention",
)

_STRONG_TOKENS: tuple[str, ...] = (
    "coling", "conll", "computational natural language learning",
    "wacv", "accv", "bmvc", "cikm", "wsdm", "recsys", "ecir", "ictir",
    "findings of acl", "findings of emnlp", "findings of naacl",
    "transactions of the association for computational linguistics", "tacl",
    "transactions on machine learning research",
    "neural computation", "pattern recognition", "artificial intelligence",
    "journal of artificial intelligence research", "jair",
    "machine learning", "data mining and knowledge discovery",
    "ieee transactions", "acm transactions", "springer", "elsevier",
    "omics", "bioinformatics", "briefings in bioinformatics",
)

_WORKSHOP_TOKENS: tuple[str, ...] = (
    "workshop", "tutorial", "doctoral consortium", "demo track", "extended abstract",
)

_PREPRINT_TOKENS: tuple[str, ...] = (
    "arxiv", "biorxiv", "medrxiv", "ssrn", "techrxiv", "chemrxiv", "research square",
    "preprint",
)

_STOP_PUNCT = re.compile(r"[^a-z0-9&:+\- ]+")


def normalize_venue(venue: str | None) -> str:
    """Lowercase, accent-fold and collapse punctuation/whitespace."""
    if not venue:
        return ""
    # Unicode dashes are not transliterated by NFKD and would otherwise glue words
    # together ("Conference—on" -> "conferenceon").
    text = re.sub(r"[\u2010-\u2015\u2212]", " ", venue)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower().replace("&", " and ")
    text = _STOP_PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _matches(text: str, token: str) -> bool:
    if not text or not token:
        return False
    # Token-boundary match: "acl" must not fire inside "oracle".
    pattern = r"(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


@dataclass(frozen=True)
class VenueInfo:
    """Normalised venue plus its tier and the token that decided the tier."""

    raw: str | None
    normalized: str
    tier: VenueTier
    matched_token: str | None

    @property
    def label(self) -> str:
        return self.raw.strip() if self.raw and self.raw.strip() else "unpublished"


def classify_venue(venue: str | None) -> VenueInfo:
    """Assign a tier from the fixed token tables. Longest tokens win.

    Order of precedence matters: workshop/preprint markers are checked before the
    flagship tokens so that "NeurIPS Workshop on X" is not recorded as a NeurIPS paper.
    """
    text = normalize_venue(venue)
    if not text:
        return VenueInfo(raw=venue, normalized="", tier=VenueTier.UNKNOWN, matched_token=None)
    for group, tier in (
        (_WORKSHOP_TOKENS, VenueTier.WORKSHOP),
        (_PREPRINT_TOKENS, VenueTier.PREPRINT),
    ):
        for token in sorted(group, key=len, reverse=True):
            if _matches(text, token):
                return VenueInfo(venue, text, tier, token)
    # "Findings of ACL" is a satellite track: selective, but not the main conference.
    if "findings of" in text:
        return VenueInfo(venue, text, VenueTier.STRONG, "findings of")
    for group, tier in ((_TOP_TOKENS, VenueTier.TOP), (_STRONG_TOKENS, VenueTier.STRONG)):
        for token in sorted(group, key=len, reverse=True):
            if _matches(text, token):
                return VenueInfo(venue, text, tier, token)
    return VenueInfo(venue, text, VenueTier.UNKNOWN, None)
