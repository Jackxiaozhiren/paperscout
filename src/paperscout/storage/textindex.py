"""Pure-Python BM25 and TF-IDF retrieval over the local library.

Deliberately dependency-free: the corpora PaperScout handles (hundreds to a few thousand
papers) are small enough that an in-process index is faster than a vector database and
removes any need for network or model downloads. Deterministic tie-breaking keeps
reports byte-identical across runs, which matters because reports are diffed in review.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

__all__ = ["BM25Index", "SearchHit", "cosine", "tfidf_vector", "tokenize"]

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]+")
_STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "in", "into", "is", "it", "its", "may", "might", "more", "most", "much", "must", "no", "not", "of", "on", "or", "our", "out", "over", "own", "same", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "why", "will", "with", "within", "without", "would", "you", "your", "using", "use", "used", "based", "via", "towards", "toward", "also", "however", "therefore", "thus", "although", "though", "among", "between", "across", "per", "each", "other", "both"]
)


def tokenize(text: str, *, min_length: int = 3) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords and 1-2 char noise removed."""
    tokens = _TOKEN.findall(text.lower())
    return [token for token in tokens if len(token) >= min_length and token not in _STOPWORDS]


@dataclass(frozen=True)
class SearchHit:
    """One retrieval result with its score and matched terms."""

    doc_id: str
    score: float
    matched: tuple[str, ...] = ()


@dataclass
class BM25Index:
    """Okapi BM25 over ``doc_id -> text``."""

    documents: dict[str, str]
    k1: float = 1.5
    b: float = 0.75
    _tokens: dict[str, list[str]] = field(default_factory=dict, init=False, repr=False)
    _freqs: dict[str, Counter[str]] = field(default_factory=dict, init=False, repr=False)
    _df: Counter[str] = field(default_factory=Counter, init=False, repr=False)
    _avgdl: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._build()

    def _build(self) -> None:
        self._tokens.clear()
        self._freqs.clear()
        self._df.clear()
        total = 0
        for doc_id, text in self.documents.items():
            tokens = tokenize(text)
            self._tokens[doc_id] = tokens
            self._freqs[doc_id] = Counter(tokens)
            self._df.update(set(tokens))
            total += len(tokens)
        self._avgdl = total / len(self.documents) if self.documents else 0.0

    @property
    def size(self) -> int:
        return len(self.documents)

    def _idf(self, term: str) -> float:
        n = self.size
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, *, limit: int = 20) -> list[SearchHit]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or not self.documents:
            return []
        scores: dict[str, float] = {}
        matches: dict[str, list[str]] = {}
        for doc_id, freqs in self._freqs.items():
            dl = len(self._tokens[doc_id]) or 1
            score = 0.0
            hit_terms: list[str] = []
            for term in terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1.0))
                score += self._idf(term) * (tf * (self.k1 + 1)) / denominator
                hit_terms.append(term)
            if score > 0:
                scores[doc_id] = score
                matches[doc_id] = hit_terms
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [SearchHit(doc_id=doc_id, score=score, matched=tuple(matches[doc_id])) for doc_id, score in ranked]

    def bm25(self, query: str, *, limit: int = 20) -> list[SearchHit]:
        """Alias kept for readability in calling code."""
        return self.search(query, limit=limit)


def tfidf_vector(text: str, idf: dict[str, float]) -> dict[str, float]:
    """L2-normalised TF-IDF vector for the terms present in ``idf``."""
    counts = Counter(token for token in tokenize(text) if token in idf)
    if not counts:
        return {}
    total = sum(counts.values())
    vector = {term: (count / total) * idf[term] for term, count in counts.items()}
    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return {}
    return {term: value / norm for term, value in vector.items()}


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    """Cosine similarity of two sparse vectors (both assumed L2-normalised)."""
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())


def build_idf(documents: dict[str, str]) -> dict[str, float]:
    """Smoothed IDF over the library; shared by similarity and overlap scoring."""
    df: Counter[str] = Counter()
    for text in documents.values():
        df.update(set(tokenize(text)))
    n = max(1, len(documents))
    return {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()}
