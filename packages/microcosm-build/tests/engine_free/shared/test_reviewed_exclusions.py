"""The one layout of committed exception lists (tracker task 7b · 10)."""

from __future__ import annotations

import pytest

from microcosm.build.reviewed_exclusions import (
    ReviewedExclusion,
    reviewed_exclusion_list,
)
from microcosm.build.uk_runtime.weighted_integrity import UKReviewedExclusion

RECEIPT = {
    "reason": "A reason.",
    "approved_by": "reviewer",
    "adjudication": "microcosm#610",
    "approved_on": "2026-10-01",
    "expires_on": "2027-01-01",
}


def _list(exclusions: dict, **overrides) -> dict:
    return {
        "schema_version": 2,
        "description": "A list.",
        "exclusions": exclusions,
        **overrides,
    }


def test_a_list_reads_into_receipts_sorted_by_key() -> None:
    loaded = reviewed_exclusion_list(
        _list({"b": RECEIPT, "a": RECEIPT}), label="list", receipt=ReviewedExclusion
    )

    assert list(loaded) == ["a", "b"]
    assert loaded["a"].policy_payload() == RECEIPT


def test_the_base_receipt_names_no_release_series() -> None:
    """Only a country's receipt names the series an entry may be scoped to."""

    with pytest.raises(ValueError, match="reviewed exclusion release_lines must be"):
        ReviewedExclusion(**RECEIPT, release_lines=("local",))
    scoped = UKReviewedExclusion(**RECEIPT, release_lines=("local",))
    assert scoped.applies_on("local") and not scoped.applies_on("national")


def test_a_country_receipt_seals_the_same_record() -> None:
    assert (
        UKReviewedExclusion(**RECEIPT).policy_payload()
        == ReviewedExclusion(**RECEIPT).policy_payload()
    )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (_list({}, extra={}), "fields must be exactly"),
        (_list({}, schema_version=3), "schema_version must be 2"),
        (_list({}, description=" "), "description must be a non-empty string"),
        (_list([]), "must carry an 'exclusions' object"),
        (_list({"a": {**RECEIPT, "note": "x"}}), "fields must be exactly"),
        (_list({"a": {**RECEIPT, "approved_by": ""}}), "approved_by must be"),
    ],
)
def test_a_list_out_of_layout_is_refused(payload, match) -> None:
    with pytest.raises(ValueError, match=match):
        reviewed_exclusion_list(payload, label="list", receipt=ReviewedExclusion)
