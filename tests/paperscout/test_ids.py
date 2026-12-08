"""Identifier normalisation: the gate that makes fabrication impossible."""

from __future__ import annotations

import pytest

from paperscout import ids


class TestDoi:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("10.1145/3292500.3330701", "10.1145/3292500.3330701"),
            ("https://doi.org/10.1145/3292500.3330701", "10.1145/3292500.3330701"),
            ("http://dx.doi.org/10.1000/ABC", "10.1000/abc"),
            ("doi: 10.1000/XYZ.", "10.1000/xyz"),
            ("  10.1000/xyz  ", "10.1000/xyz"),
            ("10.48550/arXiv.2005.14165", "10.48550/arxiv.2005.14165"),
        ],
    )
    def test_normalises_real_shapes(self, raw: str, expected: str) -> None:
        assert ids.normalize_doi(raw) == expected

    @pytest.mark.parametrize("raw", ["", None, "not-a-doi", "11.1000/xyz", "https://example.com"])
    def test_rejects_non_dois(self, raw: str | None) -> None:
        assert ids.normalize_doi(raw) is None


class TestArxiv:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("2101.00001", "2101.00001"),
            ("2101.00001v3", "2101.00001"),
            ("https://arxiv.org/abs/2101.00001v2", "2101.00001"),
            ("https://arxiv.org/pdf/2101.00001.pdf", "2101.00001"),
            ("arXiv:2101.00001", "2101.00001"),
            ("cs/0112017v1", "cs/0112017"),
        ],
    )
    def test_new_and_old_styles(self, raw: str, expected: str) -> None:
        assert ids.normalize_arxiv_id(raw) == expected

    @pytest.mark.parametrize("raw", ["", None, "2101", "hello", "https://example.com/paper"])
    def test_rejects_non_ids(self, raw: str | None) -> None:
        assert ids.normalize_arxiv_id(raw) is None


def test_openalex_and_openreview() -> None:
    assert ids.extract_openalex_id("https://openalex.org/W3030163527") == "W3030163527"
    assert ids.extract_openalex_id("W3030163527") == "W3030163527"
    assert ids.extract_openalex_id("nope") is None
    assert ids.normalize_openreview_forum("https://openreview.net/forum?id=abcDEF1234") == "abcDEF1234"
    assert ids.normalize_openreview_forum("abcDEF1234") == "abcDEF1234"
    assert ids.normalize_openreview_forum("not a forum!") is None


def test_title_fingerprint_is_stable_and_punctuation_insensitive() -> None:
    left = ids.title_fingerprint("On L2 Norms: A Study")
    right = ids.title_fingerprint("On l2 norms - a study")
    assert left == right
    assert left != ids.title_fingerprint("On l2 norms - a study", 2024)
    assert len(left) == 16


def test_canonical_priority_and_verifiability() -> None:
    assert ids.canonical_id(doi="https://doi.org/10.1000/abc", arxiv_id="2101.00001", title="T") == "doi:10.1000/abc"
    assert ids.canonical_id(arxiv_id="2101.00001v2", title="T") == "arxiv:2101.00001"
    assert ids.canonical_id(openalex_id="https://openalex.org/W1234567", title="T") == "openalex:W1234567"
    assert ids.canonical_id(openreview_forum="abcDEF1234", title="T") == "openreview:abcDEF1234"
    fallback = ids.canonical_id(title="Some Paper", year=2024)
    assert fallback.startswith("title:")
    assert not ids.is_verifiable_id(fallback)
    assert ids.is_verifiable_id("doi:10.1000/abc")
    assert ids.is_verifiable_id("arxiv:2101.00001")


def test_canonical_id_requires_something() -> None:
    with pytest.raises(ValueError):
        ids.canonical_id()
