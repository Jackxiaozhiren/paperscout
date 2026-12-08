"""Venue tiering: conservative, auditable, and resistant to substring accidents."""

from __future__ import annotations

import pytest

from paperscout.enums import VenueTier
from paperscout.venues import classify_venue, normalize_venue


@pytest.mark.parametrize(
    "venue",
    [
        "Neural Information Processing Systems",
        "Advances in Neural Information Processing Systems 36",
        "International Conference on Machine Learning",
        "ICLR 2024",
        "Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics",
        "CVPR",
        "Journal of Machine Learning Research",
    ],
)
def test_flagship_venues_are_top(venue: str) -> None:
    assert classify_venue(venue).tier is VenueTier.TOP


@pytest.mark.parametrize(
    "venue,expected",
    [
        ("NeurIPS 2023 Workshop on Distribution Shifts", VenueTier.WORKSHOP),
        ("arXiv preprint", VenueTier.PREPRINT),
        ("bioRxiv", VenueTier.PREPRINT),
        ("Findings of ACL 2024", VenueTier.STRONG),
        ("Some Random Symposium", VenueTier.UNKNOWN),
        (None, VenueTier.UNKNOWN),
        ("", VenueTier.UNKNOWN),
    ],
)
def test_other_tiers(venue: str | None, expected: VenueTier) -> None:
    assert classify_venue(venue).tier is expected


def test_workshop_is_not_counted_as_flagship() -> None:
    info = classify_venue("ICML 2024 Workshop on Foundation Models")
    assert info.tier is VenueTier.WORKSHOP
    assert info.matched_token == "workshop"


def test_substring_does_not_fire() -> None:
    """"oracle" contains "acl"; token boundaries must prevent a false TOP."""
    assert classify_venue("Oracle Database Conference").tier is VenueTier.UNKNOWN


def test_normalize_venue_strips_punctuation_and_accents() -> None:
    assert normalize_venue("  IEEE/CVF  Conference—on Computer Vision  ") == "ieee cvf conference on computer vision"
    assert normalize_venue(None) == ""


def test_matched_token_recorded_for_audit() -> None:
    info = classify_venue("NeurIPS")
    assert info.matched_token in {"neurips", "nips", "neural information processing systems"}
    assert info.raw == "NeurIPS"
