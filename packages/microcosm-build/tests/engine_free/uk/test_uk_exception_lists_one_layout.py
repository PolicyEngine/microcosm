"""The UK check exception lists in one layout, every entry unchanged
(tracker task 7b · 10).

``fixtures/uk_exception_lists_before_one_layout/`` holds the two lists that
had other layouts, as they were at commit 37c1df65e: the input-mass list,
keyed by reference build and then column, and the local-area support list,
which also held the families bound despite the support floor. Every entry
must load as it did, so every check reads the same exceptions and every
policy digest that seals them stays the same.
"""

from __future__ import annotations

import json
from importlib import resources

import pytest

from microcosm.build.reviewed_exclusions import reviewed_exclusion_list
from microcosm.build.uk_runtime.weighted_integrity import (
    UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE,
    UKReviewedExclusion,
    coerce_reviewed_exclusions,
    load_uk_local_area_support_exclusion_register,
    load_uk_reference_scoped_exclusion_register,
)
from test_support.paths import paths_for

_BEFORE = (
    paths_for("microcosm-build").tests
    / "fixtures"
    / "uk_exception_lists_before_one_layout"
)

#: Every UK exception list of approval receipts.
EXCEPTION_LISTS = (
    "target_fit_reviewed_exclusions.json",
    "local_target_fit_reviewed_exclusions.json",
    "degenerate_reviewed_exclusions.json",
    "input_mass_reviewed_exclusions.json",
    "local_area_support_exclusions.json",
    "local_area_support_bound_families.json",
)


def _before(name: str) -> dict:
    return json.loads((_BEFORE / name).read_text(encoding="utf-8"))


def _payloads(records) -> dict:
    return {key: record.policy_payload() for key, record in records.items()}


@pytest.mark.parametrize("name", EXCEPTION_LISTS)
def test_every_list_has_the_one_layout(name) -> None:
    text = resources.files("microcosm.build.uk").joinpath(name).read_text("utf-8")

    loaded = reviewed_exclusion_list(
        json.loads(text), label=name, receipt=UKReviewedExclusion
    )

    assert all(isinstance(record, UKReviewedExclusion) for record in loaded.values())


def test_the_input_mass_entries_are_unchanged() -> None:
    before = {
        reference: _payloads(coerce_reviewed_exclusions(columns, label=reference))
        for reference, columns in _before("input_mass_reviewed_exclusions.json")[
            "references"
        ].items()
    }

    loaded = load_uk_reference_scoped_exclusion_register(
        None, resource=UK_INPUT_MASS_EXCLUSION_REGISTER_RESOURCE
    )

    assert before
    assert {reference: _payloads(columns) for reference, columns in loaded.items()} == (
        before
    )


def test_the_area_support_entries_and_bound_families_are_unchanged() -> None:
    before = _before("local_area_support_exclusions.json")

    loaded = load_uk_local_area_support_exclusion_register(None)

    assert set(loaded) == {"exclusions", "bound_despite_support_floor"}
    for block in loaded:
        assert before[block]
        assert _payloads(loaded[block]) == _payloads(
            coerce_reviewed_exclusions(before[block], label=block)
        )
