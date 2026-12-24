"""The transfer contract an attested schema-9 pool sealed, as its scoring rebuilds it."""

import pytest

from microcosm.build.us_runtime import acs_transfer, stacked_spine

#: The structural target policies every transfer contract carried from
#: microcosm 01a80f49fe (27 Aug) until the federal pension share policy joined
#: them in microcosm#2173 (18 Dec). That span holds the contract the rebuild
#: reproduces: main's before #1068, which 3a653e5c13 matched bit for bit. A
#: literal, so the rebuilt history cannot follow the present.
_SCHEMA_9_STRUCTURAL_POLICIES = frozenset({"is_pregnant"})


@pytest.mark.parametrize(
    "targets",
    [
        ("is_pregnant",),
        ("taxable_public_pension_income",),
        ("taxable_federal_pension_income",),
        ("is_pregnant", "taxable_public_pension_income"),
    ],
)
def test_the_schema_9_contract_carries_only_the_policies_schema_9_sealed(
    targets: tuple[str, ...],
) -> None:
    legacy = stacked_spine._legacy_late_transfer_execution_contract_identity(
        targets=targets
    )
    current = acs_transfer.acs_transfer_execution_contract_identity(
        targets=targets, derive_schedule_d=False
    )

    assert set(legacy["structural_target_policies"]) == _SCHEMA_9_STRUCTURAL_POLICIES
    assert (
        legacy["structural_target_policies"]["is_pregnant"]
        == (current["structural_target_policies"]["is_pregnant"])
    )
    # The under-15 income rule (microcosm#2105) is younger than schema 9 too.
    assert "under_15_income" in current["post_transfer_structure"]
    assert "under_15_income" not in legacy["post_transfer_structure"]
    assert legacy["sha256"] == stacked_spine._canonical_sha256(
        {key: value for key, value in legacy.items() if key != "sha256"}
    )


def test_the_schema_9_contract_sums_the_columns_schema_9_sealed() -> None:
    """Today's donor reads the survey's ``RNT_VAL``. Schema 9 read the model
    input, so the rebuilt contract names it, in the order it was sealed."""

    targets = ("is_pregnant",)
    legacy = stacked_spine._legacy_late_transfer_execution_contract_identity(
        targets=targets
    )
    current = acs_transfer.acs_transfer_execution_contract_identity(targets=targets)
    feature = acs_transfer._INVESTMENT_FEATURE

    assert list(legacy["donor_combined_components"][feature]) == [
        "taxable_interest_income",
        "tax_exempt_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "rental_income",
        "estate_income",
    ]
    assert "RNT_VAL" in current["donor_combined_components"][feature]


def test_rebuilding_the_schema_9_contract_leaves_the_current_one_alone() -> None:
    targets = ("is_pregnant", "taxable_public_pension_income")
    before = acs_transfer.acs_transfer_execution_contract_identity(
        targets=targets, derive_schedule_d=False
    )
    stacked_spine._legacy_late_transfer_execution_contract_identity(targets=targets)
    after = acs_transfer.acs_transfer_execution_contract_identity(
        targets=targets, derive_schedule_d=False
    )

    assert after == before
    assert "taxable_federal_pension_income" in after["structural_target_policies"]
    assert "under_15_income" in after["post_transfer_structure"]
