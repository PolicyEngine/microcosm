"""UK terminal gate evaluators."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.national_frame import UK_TOTAL_COLUMNS
from microcosm.build.uk_runtime.terminal_gates import (
    UK_DEFAULT_ZERO_WEIGHT_STRATA,
    UKInputMassParityPolicy,
    UKInputMassReference,
    UKZeroWeightStratumDeclaration,
    uk_default_degenerate_reviewed_exclusions,
    uk_default_local_target_fit_reviewed_exclusions,
    uk_default_target_fit_reviewed_exclusions,
    uk_degenerate_release_surface_gate,
    uk_export_surface_gate,
    uk_input_mass_parity_gate,
    uk_named_target_fit_gate,
    uk_target_fit_gate,
    uk_target_surface_gate,
    uk_weight_ess_gate,
    uk_weight_ratio_gate,
    uk_zero_weight_strata_gate,
)
from microcosm.build.uk_runtime.weighted_integrity import (
    UK_CURRENT_BUILD_REFERENCE,
    UKInputMassReferenceDescriptor,
    UKReviewedExclusion,
)

TEST_MIN_ESS_FRACTION = 0.01
TEST_MAX_TO_MEDIAN_WEIGHT_RATIO = 1_151.2542195939373
VALIDATE_REFERENCE = (
    "microcosm.build.uk_runtime.weighted_integrity."
    "_validate_input_mass_reference_for_descriptor"
)


#: A synthetic approval window. The gates compare it with the real date when a
#: test passes no ``now``, so a real-looking window (it was 2026-08-10 to
#: 2027-02-10) would fail those tests once it lapsed, as the UK build
#: fixture's did on 2026-10-04 (microcosm#1103). Expiry itself is tested with
#: explicit dates.
SYNTHETIC_EXPIRY = "2099-12-31"


def _entry(reason: str, *, expires_on: str = SYNTHETIC_EXPIRY) -> dict[str, str]:
    """A valid schema-2 approval receipt around the fixture's reason."""

    return {
        "reason": reason,
        "approved_by": "test-reviewer",
        "adjudication": "microcosm#610",
        "approved_on": "2026-08-10",
        "expires_on": expires_on,
    }


def _dataset(
    *,
    n: int = 4,
    weights: np.ndarray | list[float] | None = None,
    signal: object | None = None,
):
    if weights is None:
        weights = np.ones(n, dtype=float)
    values = np.arange(1, n + 1, dtype=float) if signal is None else signal
    if not isinstance(values, (list, tuple, np.ndarray, pd.Series)):
        values = [values] * n
    household_ids = np.arange(1, n + 1, dtype=np.int64)
    return SimpleNamespace(
        person=pd.DataFrame(
            {
                "person_id": np.arange(101, 101 + n, dtype=np.int64),
                "person_household_id": household_ids,
                "person_benunit_id": np.arange(201, 201 + n, dtype=np.int64),
                "employment_income": values,
            }
        ),
        benunit=pd.DataFrame({"benunit_id": np.arange(201, 201 + n, dtype=np.int64)}),
        household=pd.DataFrame(
            {
                "household_id": household_ids,
                "household_weight": np.asarray(weights, dtype=float),
                "household_is_spi_synthetic": np.arange(n) % 2 == 1,
                "household_is_capital_gains_clone": np.arange(n) % 4 >= 2,
            }
        ),
    )


@pytest.mark.parametrize(
    ("signal", "detail_key"),
    [
        ([0.0] * 4, "all_zero_columns"),
        ([None] * 4, "all_null_columns"),
        ([7.0] * 4, "constant_columns"),
    ],
)
def test_each_degenerate_column_class_produces_its_named_finding(
    signal,
    detail_key,
) -> None:
    gate = uk_degenerate_release_surface_gate(_dataset(signal=signal))

    assert not gate.passed
    assert gate.details[detail_key] == ["person.employment_income"]


def test_reviewed_degenerate_exclusion_is_recorded_and_stale_entries_fail() -> None:
    reason = "Fixture intentionally broadcasts this reviewed input."
    live = uk_degenerate_release_surface_gate(
        _dataset(signal=7.0),
        reviewed_exclusions={"person.employment_income": _entry(reason)},
    )
    stale = uk_degenerate_release_surface_gate(
        _dataset(),
        reviewed_exclusions={"person.employment_income": _entry(reason)},
    )

    assert live.passed
    recorded = live.details["reviewed_exclusions"]["person.employment_income"]
    assert recorded["reason"] == reason
    assert recorded["approved_by"] == "test-reviewer"
    assert recorded["adjudication"] == "microcosm#610"
    assert recorded["expires_on"] == SYNTHETIC_EXPIRY
    assert not stale.passed
    assert stale.details["stale_exclusions"] == ["person.employment_income"]


def test_undeclared_zero_weight_stratum_produces_named_finding() -> None:
    dataset = _dataset(weights=[0.0, 1.0, 1.0, 1.0])
    gate = uk_zero_weight_strata_gate(dataset.household)

    assert not gate.passed
    assert gate.details["unmatched_zero_weight_rows"] == 1
    assert "match no declared stratum" in gate.failures[0]


def test_zero_weight_stratum_beyond_declaration_produces_named_finding() -> None:
    dataset = _dataset(weights=[0.0, 1.0, 1.0, 1.0])
    declaration = UKZeroWeightStratumDeclaration(
        name="fixture_base",
        selector={
            "household_is_spi_synthetic": False,
            "household_is_capital_gains_clone": False,
        },
        maximum_zero_weight_rows=0,
        reason="No zero rows are expected in the healthy fixture.",
    )

    gate = uk_zero_weight_strata_gate(dataset.household, declarations=(declaration,))

    assert not gate.passed
    assert gate.details["declared_strata"][0]["zero_weight_rows"] == 1
    assert "exceed the declared maximum" in gate.failures[0]


def test_missing_zero_weight_selector_columns_fail_even_with_positive_weights() -> None:
    dataset = _dataset()
    dataset.household.drop(
        columns=[
            "household_is_spi_synthetic",
            "household_is_capital_gains_clone",
        ],
        inplace=True,
    )

    gate = uk_zero_weight_strata_gate(dataset.household)

    assert not gate.passed
    assert all(
        row["missing_selector_columns"] for row in gate.details["declared_strata"]
    )
    assert "selector column(s) are missing" in gate.failures[0]


def test_default_declarations_cap_both_spi_synthetic_strata_at_zero() -> None:
    """No household may carry zero weight (microcosm#1095, re-declared from #688).

    The June caps of 100,000 counted the retired ten-clone grain; the national
    seam ships no zero-weight row, so both strata are capped at 0 and keep
    their selectors only to name a zero-weight row by stratum.
    """
    assert [row.name for row in UK_DEFAULT_ZERO_WEIGHT_STRATA] == [
        "spi_synthetic_base",
        "spi_synthetic_capital_gains",
    ]
    assert [row.maximum_zero_weight_rows for row in UK_DEFAULT_ZERO_WEIGHT_STRATA] == [
        0,
        0,
    ]
    assert [row.selector for row in UK_DEFAULT_ZERO_WEIGHT_STRATA] == [
        {
            "household_is_capital_gains_clone": False,
            "household_is_spi_synthetic": True,
        },
        {
            "household_is_capital_gains_clone": True,
            "household_is_spi_synthetic": True,
        },
    ]


def test_default_declarations_name_a_zero_weight_spi_row_by_stratum() -> None:
    dataset = _dataset(weights=[1.0, 0.0, 1.0, 1.0])

    gate = uk_zero_weight_strata_gate(dataset.household)

    assert not gate.passed
    strata = {row["name"]: row for row in gate.details["declared_strata"]}
    assert strata["spi_synthetic_base"]["zero_weight_rows"] == 1
    assert strata["spi_synthetic_capital_gains"]["zero_weight_rows"] == 0
    assert gate.details["unmatched_zero_weight_rows"] == 0
    assert "spi_synthetic_base" in gate.failures[0]
    assert "exceed the declared maximum" in gate.failures[0]


def test_ess_collapse_produces_named_finding() -> None:
    weights = np.ones(200, dtype=float)
    weights[0] = 10_000.0

    gate = uk_weight_ess_gate(
        weights,
        minimum_ess_fraction=TEST_MIN_ESS_FRACTION,
    )

    assert not gate.passed
    assert gate.details["ess_fraction"] < TEST_MIN_ESS_FRACTION
    assert "ESS fraction" in gate.failures[0]


def test_ratio_blowout_produces_named_finding() -> None:
    gate = uk_weight_ratio_gate(
        [1.0, 1.0, 1.0, 20.0],
        maximum_max_to_median_ratio=10.0,
    )

    assert not gate.passed
    assert gate.details["max_to_median_positive_weight"] == 20.0
    assert "Max/positive-median" in gate.failures[0]


def test_certified_june_weight_ratio_passes_at_the_inclusive_boundary() -> None:
    # Ratio-preserving replay of the certified June H5. The gate observes only
    # the positive median and maximum, so the full vector is trimmed to those
    # real values plus a representative shipped zero.
    positive_median = 16.202157974243164
    maximum = 18_652.802734375
    gate = uk_weight_ratio_gate(
        [0.0, positive_median, positive_median, maximum],
        maximum_max_to_median_ratio=TEST_MAX_TO_MEDIAN_WEIGHT_RATIO,
    )

    assert gate.details["max_to_median_positive_weight"] == (
        TEST_MAX_TO_MEDIAN_WEIGHT_RATIO
    )
    assert gate.details["maximum_max_to_median_ratio"] == (
        TEST_MAX_TO_MEDIAN_WEIGHT_RATIO
    )
    assert gate.passed


def test_immediate_nextafter_weight_ratio_fails_with_distinct_full_precision() -> None:
    just_above = math.nextafter(TEST_MAX_TO_MEDIAN_WEIGHT_RATIO, math.inf)

    gate = uk_weight_ratio_gate(
        [0.0, 1.0, 1.0, just_above],
        maximum_max_to_median_ratio=TEST_MAX_TO_MEDIAN_WEIGHT_RATIO,
    )

    assert just_above == 1_151.2542195939375
    assert gate.details["max_to_median_positive_weight"] == just_above
    assert not gate.passed
    assert repr(just_above) in gate.failures[0]
    assert repr(TEST_MAX_TO_MEDIAN_WEIGHT_RATIO) in gate.failures[0]


def test_ported_june_parity_gates_retain_their_named_failures() -> None:
    export = uk_export_surface_gate(
        {"person.age"},
        {"person.age", "person.attends_private_school"},
    )
    surface = uk_target_surface_gate(
        {"ons/population"},
        {"ons/population", "hmrc/income_tax"},
    )
    fit = uk_target_fit_gate({"ons/population": -0.40})

    assert not export.passed
    assert export.name == "export_surface"
    assert not surface.passed
    assert surface.name == "target_surface"
    assert not fit.passed
    assert fit.name == "target_fit"


def test_export_surface_allows_declared_extras_but_not_unreviewed_columns() -> None:
    reference = {"person.age"}
    assert uk_export_surface_gate(reference | {"household.lsoa_code"}, reference).passed
    unrelated = uk_export_surface_gate(
        reference | {"household.lsoa_code", "person.unreviewed_extra"}, reference
    )
    assert not unrelated.passed
    assert any("unreviewed_extra" in failure for failure in unrelated.failures)


def test_export_surface_reports_a_declared_extra_the_reference_now_carries() -> None:
    # microcosm#1095: a promotion moves the reference past a declared extra;
    # the entry is reported as redundant, never failed.
    reference = {"person.age", "household.lsoa_code"}
    result = uk_export_surface_gate(reference, reference)
    assert result.passed
    assert result.details["redundant_allowed_extra_columns"] == ["household.lsoa_code"]


def test_export_surface_names_the_reference_build() -> None:
    result = uk_export_surface_gate(
        {"person.age"},
        {"person.age", "person.dropped_input"},
        reference_name="microcosm-uk-2024-25-national@build-a",
    )
    assert not result.passed
    assert "microcosm-uk-2024-25-national@build-a" in result.failures[0]
    assert result.details["reference_name"] == "microcosm-uk-2024-25-national@build-a"


def test_export_surface_extras_are_not_exported_by_the_current_national_build() -> None:
    # The standing list holds only what the current national build does not
    # export (microcosm#1095): the dense line's geography and clone columns.
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
    )

    gates = json.loads(
        (
            Path(__file__).resolve().parents[3] / "src/microcosm/build/uk/checks.json"
        ).read_text()
    )
    entry = next(gate for gate in gates["checks"] if gate["id"] == "uk_export_surface")
    assert entry["parameters"]["allowed_extra_columns"] == list(
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    )
    assert len(UK_ALLOWED_EXTRA_EXPORT_COLUMNS) == len(
        set(UK_ALLOWED_EXTRA_EXPORT_COLUMNS)
    )


def test_export_candidate_columns_and_release_frame_carry_consumer_area_code_names() -> (
    None
):
    """microcosm#1114: the surface the export gate compares, and the frame the
    national boundary writes, name the three area codes as consumers read them."""
    import numpy as np
    import pandas as pd

    from microcosm.build.uk_runtime.geography_ladder import (
        UK_EXPORT_AREA_CODE_COLUMNS,
    )
    from microcosm.build.uk_runtime.national_frame import (
        uk_national_frame,
        uk_release_export_frame,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
        uk_export_candidate_columns,
    )

    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [1, 2],
                "age": [30, 40],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "region": ["LONDON", "SOUTH_EAST"],
                "constituency_code": ["E14000001", "E14000002"],
                "local_authority_code": ["E09000001", "E07000008"],
                "region_code": ["E12000007", "E12000008"],
                "ward_code": ["E05000001", "E05000002"],
            }
        ),
        time_period="2024",
        household_weights=np.asarray([1.0, 2.0]),
    )
    surface = uk_export_candidate_columns(frame)
    assert {
        "household.constituency_code_oa",
        "household.la_code_oa",
        "household.region_code_oa",
        "household.ward_code",
    } <= surface
    assert (
        not {
            "household.constituency_code",
            "household.local_authority_code",
            "household.region_code",
        }
        & surface
    )
    for export in UK_EXPORT_AREA_CODE_COLUMNS.values():
        assert f"household.{export}" in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    for ladder in UK_EXPORT_AREA_CODE_COLUMNS:
        assert f"household.{ladder}" not in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    exported = uk_release_export_frame(frame)
    household = exported.table("household")
    assert household["constituency_code_oa"].tolist() == ["E14000001", "E14000002"]
    assert household["la_code_oa"].tolist() == ["E09000001", "E07000008"]
    assert household["region_code_oa"].tolist() == ["E12000007", "E12000008"]
    assert "constituency_code" not in household.columns
    assert "constituency_code" in frame.table("household").columns
    assert exported.weights_for("household").values.tolist() == [1.0, 2.0]


def test_export_candidate_columns_strip_ids_and_carry_the_weight() -> None:
    """microcosm#1063 c9: the certifier rehearsal listed every id column as an
    unreviewed extra and the frame's weights as a missing reference column."""
    import numpy as np
    import pandas as pd

    from microcosm.build.uk_runtime.national_frame import (
        UK_BUILD_IDENTIFIER_COLUMNS,
        UK_RELEASE_EXPORT_DROPPED_COLUMNS,
        uk_national_frame,
        uk_release_export_frame,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_REVIEWED_EXPORT_EXCLUSIONS,
        uk_export_candidate_columns,
    )

    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [1, 2],
                "age": [30, 40],
                "incapacity_benefit_reported": [0.0, 0.0],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "region": ["LONDON"] * 2,
                "main_residence_value": [300_000.0, 0.0],
                "property_wealth": [350_000.0, 0.0],
            }
        ),
        time_period="2024",
        household_weights=np.asarray([1.0, 2.0]),
    )
    assert uk_export_candidate_columns(frame) == {
        "person.age",
        "person.incapacity_benefit_reported",
        "household.region",
        "household.main_residence_value",
        "household.property_wealth",
        "household.household_weight",
    }
    exported = uk_release_export_frame(frame)
    # microcosm#1106: the WAS total leaves; its engine components stay.
    # microcosm#1194: the build identifiers stay beside the renumbered ones;
    # the current national build exports them too, so since microcosm#1095
    # they are part of the reference surface, not declared extras.
    carriers = {
        f"{entity}.{column}" for entity, column in UK_BUILD_IDENTIFIER_COLUMNS.items()
    }
    assert uk_export_candidate_columns(exported) == {
        "person.age",
        "household.region",
        "household.main_residence_value",
        "household.household_weight",
        *carriers,
    }
    assert exported.weights_for("household").values.tolist() == [1.0, 2.0]
    assert exported.mass_log == frame.mass_log
    # The boundary drops the reviewed export exclusions, the internal
    # disability carriers, the salary-sacrifice pre-conversion pay carrier,
    # the landlord carrier, the FRS bonus carrier (microcosm#1340), the
    # in-household care hours carrier (microcosm#1418), the admin UC limited
    # capability carrier (microcosm#1095, Y1), the admin UC housing element
    # carrier (B1 of microcosm#1710), the limiting condition carrier
    # its imputation reads (PolicyEngine/microcosm#1663), the UC claim recency
    # carrier (microcosm#1095), the company car carriers
    # (PolicyEngine/uk-autumn-budget-dashboard-2026#316), the WAS chain's kept
    # draw of the main residence (microcosm#1112, microcosm#931), the household
    # ISA totals policyengine-uk sums from the person balances
    # (microcosm#1415), the root's IMD decile carrier (microcosm#931; its band
    # flag stays since microcosm#1521), the council-tax localisation's two
    # carriers, each bill's provenance and the paid bill kept from before the
    # localisation (microcosm#931), the LCFS licence gate's probability
    # tv_licence_holding draws from (microcosm#2040), and nothing else.
    from microcosm.build.uk_runtime.frs_council_tax import (
        FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
    )
    from microcosm.build.uk_runtime.frs_disability import (
        UK_INTERNAL_DISABILITY_REPORTED_COLUMNS,
    )
    from microcosm.build.uk_runtime.frs_spine import (
        FRS_BONUS_CARRIER_COLUMN,
        FRS_CARE_RECIPIENTS_COLUMN,
        FRS_COMPANY_CAR_CARRIER_COLUMNS,
        FRS_CONDITION_LIMITS_COLUMN,
        FRS_IMD_DECILE_COLUMN,
        FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN,
        FRS_LANDLORD_CARRIER_COLUMN,
        FRS_UC_CARER_ELEMENT_COLUMN,
        FRS_UC_CLAIM_MONTHS_COLUMN,
        FRS_UC_HOUSING_ELEMENT_COLUMN,
        FRS_UC_LCW_STATUS_COLUMN,
    )
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_TV_LICENCE_HOLDING_PROBABILITY,
    )
    from microcosm.build.uk_runtime.property_localisation import (
        RANK_BASIS_COLUMN,
        SLICE_POINT_COLUMN,
    )
    from microcosm.build.uk_runtime.salary_sacrifice import (
        SALSAC_PRE_CONVERSION_PAY_COLUMN,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        COUNCIL_TAX_FRS_BILL_COLUMN,
    )

    dropped = {
        f"{entity}.{column}"
        for entity, columns in UK_RELEASE_EXPORT_DROPPED_COLUMNS.items()
        for column in columns
    }
    # The all-zero incapacity layer left the reviewed exclusions, which never
    # matched the pinned reference (microcosm#1095); the boundary still drops it.
    assert "person.incapacity_benefit_reported" not in UK_REVIEWED_EXPORT_EXCLUSIONS
    assert dropped == (
        set(UK_REVIEWED_EXPORT_EXCLUSIONS)
        | {"person.incapacity_benefit_reported"}
        | {f"person.{column}" for column in UK_INTERNAL_DISABILITY_REPORTED_COLUMNS}
        | {f"person.{SALSAC_PRE_CONVERSION_PAY_COLUMN}"}
        | {f"person.{FRS_LANDLORD_CARRIER_COLUMN}"}
        | {f"person.{FRS_BONUS_CARRIER_COLUMN}"}
        | {f"person.{FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN}"}
        | {f"person.{FRS_CARE_RECIPIENTS_COLUMN}"}
        | {f"person.{FRS_UC_LCW_STATUS_COLUMN}"}
        | {f"person.{FRS_UC_HOUSING_ELEMENT_COLUMN}"}
        | {f"person.{FRS_CONDITION_LIMITS_COLUMN}"}
        | {f"person.{FRS_UC_CARER_ELEMENT_COLUMN}"}
        | {f"benunit.{FRS_UC_CLAIM_MONTHS_COLUMN}"}
        | {f"person.{column}" for column in FRS_COMPANY_CAR_CARRIER_COLUMNS}
        | {f"household.{RANK_BASIS_COLUMN}", f"household.{SLICE_POINT_COLUMN}"}
        | {"household.cash_isa", "household.stocks_and_shares_isa"}
        | {f"household.{FRS_IMD_DECILE_COLUMN}"}
        | {
            f"household.{FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN}",
            f"household.{COUNCIL_TAX_FRS_BILL_COLUMN}",
        }
        | {f"household.{UK_TV_LICENCE_HOLDING_PROBABILITY}"}
    )
    # A frame without the column passes through untouched.
    assert uk_release_export_frame(exported) is exported


def test_the_release_boundary_drops_the_imd_decile_and_keeps_the_band_flag() -> None:
    """The root's IMD decile leaves at the release boundary (microcosm#931):
    it is no engine input, and the clone-first spine's area assignment is its
    only reader. The band flag stays, a reviewed extra of the export surface
    (microcosm#1521): the household land overlay reads it to tell an observed
    band from a placeholder or a drawn one. Every other column stays."""
    import numpy as np
    import pandas as pd

    from microcosm.build.uk_runtime.frs_spine import (
        FRS_AREA_CONDITIONING_COLUMNS,
        FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
        FRS_IMD_DECILE_COLUMN,
    )
    from microcosm.build.uk_runtime.national_frame import (
        UK_RELEASE_EXPORT_DROPPED_COLUMNS,
        uk_national_frame,
        uk_release_export_frame,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
        uk_export_candidate_columns,
    )

    assert FRS_AREA_CONDITIONING_COLUMNS == (
        FRS_IMD_DECILE_COLUMN,
        FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
    )
    dropped = set(UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"])
    assert FRS_IMD_DECILE_COLUMN in dropped
    assert FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN not in dropped
    assert (
        f"household.{FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN}"
        in UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    )
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [1, 2],
                "age": [30, 40],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "region": ["LONDON", "WALES"],
                "council_tax_band": ["D", "I"],
                FRS_IMD_DECILE_COLUMN: np.asarray([0, 4], dtype="int64"),
                FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN: [False, True],
            }
        ),
        time_period="2024",
        household_weights=np.asarray([1.0, 2.0]),
    )

    exported = uk_release_export_frame(frame)

    household = exported.table("household")
    assert FRS_IMD_DECILE_COLUMN not in household.columns
    assert household[FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN].tolist() == [False, True]
    assert household["council_tax_band"].tolist() == ["D", "I"]
    candidates = uk_export_candidate_columns(exported)
    assert f"household.{FRS_IMD_DECILE_COLUMN}" not in candidates
    assert f"household.{FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN}" in candidates
    # The spine keeps both: the boundary drops the decile from the export alone.
    assert set(FRS_AREA_CONDITIONING_COLUMNS) <= set(frame.table("household").columns)


def test_the_release_boundary_drops_the_council_tax_localisations_carriers() -> None:
    """Each bill's provenance from frs_council_tax and the paid bill
    council_tax_localise keeps from before it localises leave at the release
    boundary on the dense and the national lines (microcosm#931): they are no
    engine inputs, the localisation and the WAS chain's bill predictor their
    only readers, and neither is a reviewed extra of the export surface. The
    localised bill, rebate and reduction stay."""
    import numpy as np
    import pandas as pd

    from microcosm.build.uk_runtime.frs_council_tax import (
        FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
        FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES,
    )
    from microcosm.build.uk_runtime.national_frame import (
        UK_RELEASE_EXPORT_DROPPED_COLUMNS,
        uk_national_frame,
        uk_release_export_frame,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        COUNCIL_TAX_FRS_BILL_COLUMN,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
        uk_export_candidate_columns,
    )

    carriers = (FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN, COUNCIL_TAX_FRS_BILL_COLUMN)
    assert set(carriers) <= set(UK_RELEASE_EXPORT_DROPPED_COLUMNS["household"])
    assert not {f"household.{column}" for column in carriers} & set(
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS
    )
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [1, 2],
                "age": [30, 40],
                "council_tax_benefit_reported": [0.0, 120.0],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "region": ["LONDON", "WALES"],
                "council_tax": [1_500.0, 1_000.0],
                "council_tax_rebate": [0.0, 120.0],
                FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN: pd.Series(
                    list(FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES[:2]),
                    dtype=pd.StringDtype("python"),
                ),
                COUNCIL_TAX_FRS_BILL_COLUMN: [1_400.0, 900.0],
            }
        ),
        time_period="2024",
        household_weights=np.asarray([1.0, 2.0]),
    )

    for line in ("local", "national", None):
        exported = uk_release_export_frame(frame, line=line)
        household = exported.table("household")
        assert set(carriers).isdisjoint(household.columns), line
        assert {f"household.{column}" for column in carriers}.isdisjoint(
            uk_export_candidate_columns(exported)
        ), line
        assert household["council_tax"].tolist() == [1_500.0, 1_000.0], line
        assert household["council_tax_rebate"].tolist() == [0.0, 120.0], line
        assert exported.table("person")["council_tax_benefit_reported"].tolist() == [
            0.0,
            120.0,
        ], line
    # The spine keeps them: the boundary drops them from the export alone.
    assert set(carriers) <= set(frame.table("household").columns)


def test_what_a_national_release_of_a_one_clone_spine_exports_is_allow_listed() -> None:
    """The national allow-list pin (microcosm#931), on the reference model of
    microcosm#1095. A national release of a geography-first spine of one
    clone keeps every lineage column but the geographic clone indices, and
    every column the spine's clone, key and area stages write, the three area
    codes under the consumers' names. The export-surface gate compares with
    the current build of the national line, which exports the lineage and
    build-id columns already, so UK_ALLOWED_EXTRA_EXPORT_COLUMNS reviews only
    what the spine adds beyond them: the area columns and the geography key.
    The national line needs no list change. The clone indices stay in the
    list, as the dense line's lineage."""
    from microcosm.build.uk_runtime.atomic_area_conditioning import (
        UK_SPINE_AREA_COLUMNS,
    )
    from microcosm.build.uk_runtime.geographic_clones import (
        GEOGRAPHY_HOUSEHOLD_KEY_COLUMN,
        UK_GEOGRAPHIC_SOURCE_COLUMNS,
        ladder_clone_index_column,
    )
    from microcosm.build.uk_runtime.geography_ladder import (
        UK_EXPORT_AREA_CODE_COLUMNS,
    )
    from microcosm.build.uk_runtime.household_lineage import (
        UK_HOUSEHOLD_LINEAGE_COLUMNS,
    )
    from microcosm.build.uk_runtime.national_frame import (
        UK_BUILD_IDENTIFIER_COLUMNS,
        uk_release_export_frame,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_ALLOWED_EXTRA_EXPORT_COLUMNS,
        uk_export_candidate_columns,
    )
    from test_support.microcosm_build.uk_full_population_graph import (
        source_frame,
        spine_frame,
    )

    allowed = set(UK_ALLOWED_EXTRA_EXPORT_COLUMNS)
    clone_indices = {
        f"{entity}.{ladder_clone_index_column(entity)}"
        for entity in ("person", "benunit", "household")
    }
    before = uk_export_candidate_columns(
        uk_release_export_frame(source_frame(), line="national")
    )
    after = uk_export_candidate_columns(
        uk_release_export_frame(spine_frame(1), line="national")
    )
    lineage = {
        f"household.{column}"
        for column in (
            *UK_HOUSEHOLD_LINEAGE_COLUMNS,
            *UK_GEOGRAPHIC_SOURCE_COLUMNS,
            GEOGRAPHY_HOUSEHOLD_KEY_COLUMN,
        )
    } - clone_indices
    lineage |= {
        f"{entity}.{column}" for entity, column in UK_BUILD_IDENTIFIER_COLUMNS.items()
    }
    areas = {
        f"household.{UK_EXPORT_AREA_CODE_COLUMNS.get(column, column)}"
        for column in (
            *UK_SPINE_AREA_COLUMNS,
            "local_authority",
            "in_rural_fuel_duty_relief_area",
        )
    }
    assert lineage | areas <= after
    assert areas | {f"household.{GEOGRAPHY_HOUSEHOLD_KEY_COLUMN}"} <= allowed
    assert not clone_indices & after
    assert clone_indices <= allowed
    added = after - before
    assert added - lineage <= allowed, sorted(added - lineage - allowed)


def test_no_spine_column_writes_an_input_signed_at_the_engine_default() -> None:
    """A signed engine default (microcosm#1095) holds only while no stage writes it."""

    import json

    from microcosm.frame.adapters.policyengine_uk_concepts import (
        UK_ENGINE_DEFAULT_INPUTS,
    )
    from test_support.paths import paths_for

    schema = json.loads(
        (
            paths_for("microcosm-graph").tests
            / "fixtures/parity/uk_spine/sources/schema.json"
        ).read_text()
    )
    written = {column for dtypes in schema["dtypes"].values() for column in dtypes}
    assert "self_employment_income" in written
    # A stage's declared outputs and rewrites count too: the H2 fixture holds
    # only the root sources' columns, and a later stage may write an input
    # (the review of microcosm#1422).
    stages = json.loads(
        (
            paths_for("microcosm-build").package
            / "src/microcosm/build/uk/source_stages.json"
        ).read_text()
    )["stages"]
    written |= {
        column
        for stage in stages
        for key in ("outputs", "rewrites")
        for column in stage.get(key, ())
    }
    assert "would_claim_tfc" in written
    # The company_cars stage writes six of the company car inputs
    # (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
    assert "company_car_list_price" in written
    assert not written & set(UK_ENGINE_DEFAULT_INPUTS)


def _target_fit_exclusion(
    *,
    approved_on: str = "2026-08-30",
    expires_on: str = "2026-09-30",
) -> UKReviewedExclusion:
    return UKReviewedExclusion(
        reason="Deferred defect tracked elsewhere.",
        approved_by="juaristi22",
        adjudication="microcosm#796",
        approved_on=approved_on,
        expires_on=expires_on,
    )


def test_target_fit_in_force_exclusion_defers_the_breach() -> None:
    fit = uk_target_fit_gate(
        {"dwp.uc.households_children_2@2025": -0.354, "ons/population": 0.01},
        reviewed_exclusions={
            "dwp.uc.households_children_2@2025": _target_fit_exclusion()
        },
        now=date(2026, 9, 15),
    )

    assert fit.passed
    assert fit.details["failing_targets"] == {}
    receipt = fit.details["reviewed_exclusions"]["dwp.uc.households_children_2@2025"]
    assert receipt["relative_error"] == -0.354
    assert receipt["approved_by"] == "juaristi22"
    assert receipt["expires_on"] == "2026-09-30"
    assert fit.details["exclusions_evaluated_on"] == "2026-09-15"


def test_target_fit_expired_exclusion_fails_with_renewal_context() -> None:
    fit = uk_target_fit_gate(
        {"dwp.uc.households_children_2@2025": -0.354},
        reviewed_exclusions={
            "dwp.uc.households_children_2@2025": _target_fit_exclusion()
        },
        now=date(2026, 10, 1),
    )

    assert not fit.passed
    assert fit.details["failing_targets"] == {
        "dwp.uc.households_children_2@2025": -0.354
    }
    assert fit.details["expired_exclusions"] == ["dwp.uc.households_children_2@2025"]
    assert any("expired 2026-09-30" in failure for failure in fit.failures)
    assert any("renew the adjudication" in failure for failure in fit.failures)


def test_target_fit_premature_exclusion_fails_with_receipt_context() -> None:
    fit = uk_target_fit_gate(
        {"dwp.uc.households_children_2@2025": -0.354},
        reviewed_exclusions={
            "dwp.uc.households_children_2@2025": _target_fit_exclusion()
        },
        now=date(2026, 8, 29),
    )

    assert not fit.passed
    assert fit.details["premature_exclusions"] == ["dwp.uc.households_children_2@2025"]
    assert any("takes force 2026-08-30" in failure for failure in fit.failures)


def test_target_fit_stale_exclusion_back_inside_the_bound_fails() -> None:
    fit = uk_target_fit_gate(
        {"dwp.uc.households_children_2@2025": -0.10},
        reviewed_exclusions={
            "dwp.uc.households_children_2@2025": _target_fit_exclusion()
        },
        now=date(2026, 9, 15),
    )

    assert not fit.passed
    assert fit.details["stale_exclusions"] == ["dwp.uc.households_children_2@2025"]
    assert any("back inside the bound" in failure for failure in fit.failures)


def test_target_fit_dormant_exclusion_is_reported_not_failed() -> None:
    fit = uk_target_fit_gate(
        {"ons/population": 0.01},
        reviewed_exclusions={
            "dwp.uc.households_children_2@2025": _target_fit_exclusion()
        },
        now=date(2026, 9, 15),
    )

    assert fit.passed
    assert fit.details["dormant_exclusions"] == ["dwp.uc.households_children_2@2025"]


def test_target_fit_out_of_force_exclusion_fails_even_without_a_breach() -> None:
    fit = uk_target_fit_gate(
        {"ons/population": 0.01},
        reviewed_exclusions={
            "dwp.uc.households_children_2@2025": _target_fit_exclusion()
        },
        now=date(2026, 10, 2),
    )

    assert not fit.passed
    assert fit.details["expired_exclusions"] == ["dwp.uc.households_children_2@2025"]


UC_TARGETS = ["dwp.uc.households", "obr.universal_credit"]


def test_named_target_fit_fails_a_row_whose_error_is_not_finite() -> None:
    result = uk_named_target_fit_gate(
        {"dwp.uc.households@2025": math.nan, "obr.universal_credit@2025": 0.0},
        targets=UC_TARGETS,
        max_abs_relative_error=0.1,
    )
    assert not result.passed
    assert list(result.details["failing_targets"]) == ["dwp.uc.households@2025"]
    assert result.failures[0].endswith("relative error is not finite (nan).")


def test_named_target_fit_reads_only_rows_of_exactly_the_named_targets() -> None:
    result = uk_named_target_fit_gate(
        {
            "dwp.uc.households@2025": 0.05,
            "dwp.uc.households_housing_element@2025": 0.9,
            "obr.universal_credit@2025": -0.02,
            "ons/population": 0.5,
        },
        targets=UC_TARGETS,
        max_abs_relative_error=0.1,
    )
    assert result.passed, result.failures
    assert result.details["relative_errors"] == {
        "dwp.uc.households@2025": 0.05,
        "obr.universal_credit@2025": -0.02,
    }


def test_named_target_fit_checks_every_period_row_of_a_named_target() -> None:
    result = uk_named_target_fit_gate(
        {
            "dwp.uc.households@2025": 0.0,
            "dwp.uc.households@2026": 0.2,
            "obr.universal_credit@2025": 0.0,
        },
        targets=UC_TARGETS,
        max_abs_relative_error=0.1,
    )
    assert not result.passed
    assert result.details["targets_checked"] == 3
    assert result.details["failing_targets"] == {"dwp.uc.households@2026": 0.2}


@pytest.mark.parametrize(
    ("targets", "max_abs_relative_error"),
    [
        ([], 0.1),
        ("dwp.uc.households", 0.1),
        (["dwp.uc.households", "dwp.uc.households"], 0.1),
        (["dwp.uc.households@2025"], 0.1),
        (UC_TARGETS, -0.1),
        (UC_TARGETS, math.inf),
    ],
)
def test_named_target_fit_refuses_malformed_parameters(
    targets, max_abs_relative_error
) -> None:
    with pytest.raises(ValueError):
        uk_named_target_fit_gate(
            {}, targets=targets, max_abs_relative_error=max_abs_relative_error
        )


def test_committed_target_fit_register_retains_only_live_deferrals() -> None:
    register = uk_default_target_fit_reviewed_exclusions()
    # The v21b (2026-09-23) national line on spine-u with the reserved income
    # band donors (PolicyEngine/chronicle#280 lane): the SE 20-30k deferral of 2026-09-18
    # is retired because the row is back inside the bound, and two
    # calibration-competition residuals are deferred for four weeks. The SE
    # 12,570-15,000 income-tax deferral is retired in turn (microcosm#1012):
    # with the SPI households' housing imputed from their own incomes the row
    # fits at +24.5 %, back inside the bound. The state-pension 50-70k
    # deferral (ruling D6) is retired in turn (microcosm#1069): with the SPI
    # channel's State Pension at 66 repaired the row fits at +23.0 % to +24.0 %
    # across the c5-fix and c6 arms, back inside the bound. The SE
    # 12,570-15,000 cell was deferred again on the microcosm#1063 stack
    # (2026-10-02, four weeks): its design-weight value sat on the target and
    # the solver's pull, the same as main's, crossed the bound at +32.0 %. It
    # is retired with the microcosm#1095 ports: with FRS respondents keeping
    # their reported dividends and SPI draws going to claimants and partners
    # only, the cell fits at +11.7 % on the rebased head, and the gate fails
    # the deferral as stale. The West Midlands 12,570-15,000 cell is deferred
    # on the second microcosm#1095 ports (2026-10-06, four weeks): the
    # regional cells slice on the engine's total_income, which leaves out the
    # other investment income that income tax charges, and on policyengine-uk
    # 2.122.2 the solver's pull on the cell stops at +27.4 %. The fix is
    # upstream in policyengine-uk's total_income (pe-uk#2174). It is retired
    # with microcosm#1106 (2026-10-11): on that head the cell sits at +23.1 %
    # to +23.4 % across the C3 and final arms, inside the bound, and the gate
    # fails the deferral as stale.
    assert set(register) == {
        "hmrc.spi.savings_interest_income.amount_by_total_income_band.band_12570@2025",
        "hmrc.spi.savings_interest_income.amount_by_total_income_band.band_15000@2025",
        "hmrc.spi.savings_interest_income.amount_by_total_income_band.band_20000@2025",
        "hmrc.spi.savings_interest_income.count_by_total_income_band.band_15000@2025",
        "hmrc/dividend_income_income_band_20_000_to_30_000@2025",
        "hmrc/dividend_income_income_band_30_000_to_40_000@2025",
        "hmrc/dividend_income_income_band_40_000_to_50_000@2025",
        "hmrc/dividend_income_income_band_50_000_to_70_000@2025",
        "hmrc/dividend_income_income_band_70_000_to_100_000@2025",
        "hmrc/private_pension_income_income_band_12_570_to_15_000@2025",
        "hmrc/state_pension_count_income_band_500_000_to_1_000_000@2025",
    }
    assert {record.release_lines for record in register.values()} == {("local",)}


def test_committed_local_target_fit_register_is_empty_and_well_formed() -> None:
    # The local cells' register (microcosm#1301) starts empty; a sign-off after
    # a build adds its entries and edits this pin in the same reviewed change.
    # Whatever it holds must name a cell the uk_local_target_fit gate reports,
    # family/area_code/metric over a crosswalk area, and its reasons carry no
    # figures: no per-area support figure and no cell estimate.
    from microcosm.build.uk_runtime.battery_bindings import _local_area_roster

    register = uk_default_local_target_fit_reviewed_exclusions()
    roster = _local_area_roster(
        "local_area_crosswalk.json", ("constituency", "local_authority")
    )
    area_codes = {code for codes in roster.values() for code in codes}
    for key, record in register.items():
        pieces = key.split("/", 2)
        assert len(pieces) == 3 and all(pieces), key
        assert pieces[1] in area_codes, key
        assert "%" not in record.reason, key
    assert uk_default_local_target_fit_reviewed_exclusions() is register
    assert set(register) == {
        "age_structure/E07000008/age/20_30",
        "age_structure/E07000178/age/20_30",
        "age_structure/E14001120/age/20_30",
        "age_structure/E14001131/age/20_30",
        "age_structure/E14001149/age/20_30",
        "age_structure/E14001182/age/20_30",
        "age_structure/E14001319/age/20_30",
        "age_structure/E14001327/age/20_30",
        "age_structure/E14001352/age/20_30",
        "age_structure/E14001353/age/20_30",
        "age_structure/E14001420/age/20_30",
        "age_structure/E14001467/age/20_30",
        "age_structure/S14000085/age/20_30",
        "council_tax/S12000013/council_tax/band_c",
        "domestic_energy/S12000013/energy/electricity_kwh",
        "domestic_energy/S12000027/energy/electricity_kwh",
        "domestic_energy/S14000027/energy/electricity_kwh",
        "hmrc_income_by_area/E09000015/hmrc/self_employment_income/count",
        "hmrc_income_by_area/E14001270/hmrc/self_employment_income/count",
        "hmrc_income_by_area/E14001563/hmrc/self_employment_income/count",
        "hmrc_income_by_area/S12000013/hmrc/self_employment_income/count",
        "hmrc_income_by_area/S14000027/hmrc/self_employment_income/count",
        "tenure/S12000039/tenure/private_rent",
        "tenure/S12000050/tenure/private_rent",
        "uc_households/E14001430/uc_hh_3plus_children",
    }
    assert {record.release_lines for record in register.values()} == {("local",)}


def _national_line_register() -> dict[str, UKReviewedExclusion]:
    """The committed target-fit register as the national line reads it.

    A gate-only sign-off between the two dense builds (microcosm#1301) adds
    entries scoped ``release_lines: ["local"]`` and approved after the fixed
    clocks below. The national line sets them aside, as
    ``battery_bindings._in_line`` does, so these national-row checks keep
    reading only the entries that apply to them.
    """

    return {
        name: record
        for name, record in uk_default_target_fit_reviewed_exclusions().items()
        if record.applies_on("national")
    }


def test_national_line_register_sets_local_sign_offs_aside(monkeypatch) -> None:
    # A local-line sign-off approved after the fixed clocks would read as
    # premature there and fail every national-row check.
    signed = UKReviewedExclusion(
        **{
            **_entry("Synthetic local-line sign-off."),
            "approved_on": "2026-10-22",
            "expires_on": "2026-11-19",
        },
        release_lines=("local",),
    )
    monkeypatch.setitem(
        globals(),
        "uk_default_target_fit_reviewed_exclusions",
        lambda: {"dwp.uc.households_children_1@2025": signed},
    )

    assert _national_line_register() == {}
    fit = uk_target_fit_gate(
        {"dwp.uc.households_children_1@2025": -0.1},
        reviewed_exclusions=_national_line_register(),
        now=date(2026, 10, 6),
    )
    assert fit.passed


# Aggregate errors from the fresh UC #882 development run: 1,500 epochs with
# the explicit family_equal override. This is not a default-doctrine fit claim.
_RESTORED_TARGET_FIT_ERRORS = {
    "hmrc/private_pension_income_count_income_band_100_000_to_150_000@2025": 0.00044351581258511325,
    "dwp.uc.households_children_1@2025": -0.19448861451075508,
    "dwp.uc.households_children_2@2025": -0.0642032515751263,
    "dwp.uc.households_children_5_or_more@2025": 0.00124633154479912,
    "dwp.uc.households_single_with_children@2025": -0.14006391059548154,
}


def test_restored_fit_checks_leave_empty_payment_tail_cells_blocked() -> None:
    empty_tail = {
        "dwp/uc_payment_dist/COUPLE_NO_CHILDREN_annual_payment_27_600_to_28_800@2025": -1.0,
        "dwp/uc_payment_dist/COUPLE_NO_CHILDREN_annual_payment_28_800_to_30_000@2025": -1.0,
    }
    fit = uk_target_fit_gate(
        {
            **_RESTORED_TARGET_FIT_ERRORS,
            **empty_tail,
        },
        reviewed_exclusions=_national_line_register(),
        now=date(2026, 10, 6),
    )

    assert not fit.passed
    assert fit.details["stale_exclusions"] == []
    assert fit.details["failing_targets"] == empty_tail
    assert fit.details["reviewed_exclusions"] == {}


@pytest.mark.parametrize("name", sorted(_RESTORED_TARGET_FIT_ERRORS))
@pytest.mark.parametrize(
    ("relative_error", "passes"),
    [(-0.25, True), (0.25, True), (-0.250001, False), (0.250001, False)],
)
def test_restored_fit_checks_apply_if_a_later_run_breaches_again(
    name, relative_error, passes
) -> None:
    # The fence consumes errors, not optimizer settings. A renewed breach from
    # a default 256/uniform or any override run must have no old deferral.
    fit = uk_target_fit_gate(
        {name: relative_error},
        reviewed_exclusions=_national_line_register(),
        now=date(2026, 10, 6),
    )

    assert fit.passed is passes
    assert fit.details["reviewed_exclusions"] == {}
    assert fit.details["failing_targets"] == ({} if passes else {name: relative_error})


def test_observed_liability_has_no_retired_cash_exemption() -> None:
    register = uk_default_target_fit_reviewed_exclusions()
    assert "obr.capital_gains_tax@2025" not in register
    assert "hmrc.cgt.liability_total@2025" not in register
    fit = uk_target_fit_gate(
        {"hmrc.cgt.liability_total@2025": 0.30},
        reviewed_exclusions=_national_line_register(),
        now=date(2026, 10, 6),
    )
    assert not fit.passed
    assert fit.details["failing_targets"] == {"hmrc.cgt.liability_total@2025": 0.30}
    assert "obr.capital_gains_tax@2025" not in fit.details["dormant_exclusions"]


def test_ported_june_parity_gates_reject_empty_evidence() -> None:
    export = uk_export_surface_gate((), ())
    surface = uk_target_surface_gate((), ())
    fit = uk_target_fit_gate({})

    assert not export.passed
    assert not surface.passed
    assert not fit.passed
    assert "evidence is empty" in " ".join(export.failures)
    assert "evidence is empty" in " ".join(surface.failures)
    assert "evidence is empty" in " ".join(fit.failures)


REFERENCE_BUILD = "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"


def _input_mass_reference(totals=None, carriers=None) -> UKInputMassReference:
    return UKInputMassReference(
        totals=({"employment_income": 10.0} if totals is None else totals),
        filename="microcosm_uk_2024_25.h5",
        revision=REFERENCE_BUILD,
        sha256="9" * 64,
        vintage="2024_25",
        label=f"microcosm-uk-2024-25-national@{REFERENCE_BUILD}",
        carriers=carriers,
    )


def _input_mass_descriptor() -> UKInputMassReferenceDescriptor:
    return UK_CURRENT_BUILD_REFERENCE.descriptor_for(_input_mass_reference())


def _input_mass_policy(**overrides) -> UKInputMassParityPolicy:
    fields = {
        "relative_tolerance": 0.5,
        "minimum_reference_total": 0.0,
        # Within a 0.5 tolerance a drop past 0.5 already fails; 1.0 adds none.
        "maximum_relative_drop": 1.0,
    }
    fields.update(overrides)
    return UKInputMassParityPolicy(**fields)


def _input_mass_gate(
    candidate_totals, reference=None, *, policy=None, candidate_carriers=None
):
    with patch(VALIDATE_REFERENCE, return_value=None):
        return uk_input_mass_parity_gate(
            candidate_totals,
            _input_mass_reference() if reference is None else reference,
            descriptor=_input_mass_descriptor(),
            policy=_input_mass_policy() if policy is None else policy,
            candidate_carriers=candidate_carriers,
        )


def test_zeroed_input_column_fails_by_name() -> None:
    gate = _input_mass_gate({"employment_income": 0.0})

    assert not gate.passed
    assert gate.name == "input_mass_parity"
    assert "employment_income" in gate.failures[0]
    assert "mass is zero" in gate.failures[0]
    assert gate.details["reference_identity"]["filename"] == "microcosm_uk_2024_25.h5"
    assert gate.details["reference_label"] == (
        f"microcosm-uk-2024-25-national@{REFERENCE_BUILD}"
    )


def test_999_permille_mass_loss_fails_by_name() -> None:
    gate = _input_mass_gate({"employment_income": 0.01})

    assert not gate.passed
    assert "employment_income" in gate.failures[0]
    assert "-99.9%" in gate.failures[0]


def test_stale_weighted_integrity_exclusions_fail() -> None:
    gate = _input_mass_gate(
        {"employment_income": 10.0},
        policy=_input_mass_policy(
            reviewed_exclusions={
                "employment_income": _entry("Seeded stale entry."),
            }
        ),
    )

    assert not gate.passed
    assert "Stale reviewed input-mass exclusions" in gate.failures[0]


def test_a_drop_past_the_limit_fails_inside_a_wide_tolerance() -> None:
    """The symmetric tolerance above one fails no drop short of zero; the drop
    limit bounds how much of its reference total a column may lose
    (microcosm#1095)."""

    policy = _input_mass_policy(relative_tolerance=6.0, maximum_relative_drop=0.9)
    within = _input_mass_gate({"employment_income": 1.5}, policy=policy)
    assert within.passed, within.failures
    assert within.details["excess_drops"] == []
    assert within.details["maximum_relative_drop"] == 0.9

    beyond = _input_mass_gate({"employment_income": 0.5}, policy=policy)
    assert not beyond.passed
    assert beyond.details["excess_drops"] == ["employment_income"]
    assert any(
        failure.startswith("employment_income:")
        and "beyond the reviewed maximum drop 0.9" in failure
        for failure in beyond.failures
    )
    # Growth inside the tolerance still passes.
    assert _input_mass_gate({"employment_income": 60.0}, policy=policy).passed


def test_a_reviewed_exclusion_covers_a_drop_and_stays_live() -> None:
    policy = _input_mass_policy(
        relative_tolerance=6.0,
        maximum_relative_drop=0.9,
        reviewed_exclusions={"employment_income": _entry("Seeded drop entry.")},
    )
    gate = _input_mass_gate({"employment_income": 0.5}, policy=policy)
    assert gate.passed, gate.failures
    assert gate.details["excess_drops"] == []
    # The column still drops past the limit, so the entry is not stale.
    assert gate.details["stale_exclusions"] == []


def test_a_thin_column_drop_fails_by_name_only() -> None:
    reference = _input_mass_reference(
        totals={"employment_income": 10.0, "rare_flag": 4.0},
        carriers={"employment_income": 900, "rare_flag": 40},
    )
    gate = _input_mass_gate(
        {"employment_income": 10.0, "rare_flag": 0.2},
        reference,
        policy=_input_mass_policy(relative_tolerance=6.0, maximum_relative_drop=0.9),
        candidate_carriers={"employment_income": 950, "rare_flag": 2},
    )
    assert not gate.passed
    rare = [failure for failure in gate.failures if failure.startswith("rare_flag:")]
    assert len(rare) == 1
    assert "figures are withheld" in rare[0]
    assert "0.95" not in rare[0]


@pytest.mark.parametrize("drop", [-0.1, 1.5, float("nan")])
def test_the_drop_limit_is_a_share(drop) -> None:
    with pytest.raises(ValueError, match="maximum_relative_drop"):
        _input_mass_policy(maximum_relative_drop=drop)


def test_a_thin_column_is_checked_but_its_figures_are_withheld() -> None:
    """One or two source households on the candidate side: the verdict
    stands, the figures never reach the report (microcosm#1095)."""

    reference = _input_mass_reference(
        totals={"employment_income": 10.0, "rare_flag": 4.0},
        carriers={"employment_income": 900, "rare_flag": 40},
    )
    gate = _input_mass_gate(
        {"employment_income": 30.0, "rare_flag": 40.0},
        reference,
        candidate_carriers={"employment_income": 950, "rare_flag": 1},
    )

    assert not gate.passed
    rare = [failure for failure in gate.failures if failure.startswith("rare_flag:")]
    assert rare == [
        "rare_flag: its mass check failed on a column one or two source "
        "households carry on one side; the figures are withheld."
    ]
    employment = [f for f in gate.failures if f.startswith("employment_income:")]
    assert employment and "30" in employment[0]
    assert "rare_flag" not in gate.details["worst_drifts"]
    assert "employment_income" in gate.details["worst_drifts"]
    assert gate.details["withheld_thin_columns"] == ["rare_flag"]
    assert gate.details["unjudged_thin_reference_columns"] == []


@pytest.mark.parametrize("candidate_carriers", [None, {"rare_flag": 40}])
def test_a_column_thin_on_the_reference_side_is_not_judged(
    candidate_carriers,
) -> None:
    """A reference total that one or two source households carry is no
    population mass to hold a candidate to: whatever the candidate's total,
    the column is not judged, its figures are withheld and an exclusion on
    it is dormant. The reference's carriers alone decide (microcosm#1765)."""

    reference = _input_mass_reference(
        totals={"employment_income": 10.0, "rare_flag": 4.0},
        carriers={"employment_income": 900, "rare_flag": 2},
    )
    policy = _input_mass_policy(
        reviewed_exclusions={"rare_flag": _entry("A reviewed rare column.")}
    )
    for total in (0.0, 0.4, 400.0):
        gate = _input_mass_gate(
            {"employment_income": 10.0, "rare_flag": total},
            reference,
            policy=policy,
            candidate_carriers=candidate_carriers,
        )
        assert gate.passed, gate.failures
        assert "rare_flag" not in gate.details["worst_drifts"]
        assert gate.details["withheld_thin_columns"] == ["rare_flag"]
        assert gate.details["unjudged_thin_reference_columns"] == ["rare_flag"]
        assert gate.details["dormant_exclusions"] == ["rare_flag"]
        assert gate.details["stale_exclusions"] == []
        assert gate.details["columns_checked"] == 1


@pytest.mark.parametrize("seed", range(6))
def test_the_gate_judges_as_if_reference_thin_columns_were_absent(seed) -> None:
    """Over random totals and carriers, the gate's verdict, failures and
    drifts are those of the same comparison without the columns one or two
    source households carry in the reference (microcosm#1765)."""

    rng = np.random.default_rng(seed)
    columns = [f"column_{index}" for index in range(12)]
    reference_totals = {c: float(rng.uniform(1.0, 100.0)) for c in columns}
    reference_carriers = {c: int(rng.choice([1, 2, 3, 9, 400])) for c in columns}
    candidate_totals = {
        c: float(reference_totals[c] * rng.choice([0.0, 0.05, 0.9, 1.1, 3.0]))
        for c in columns
    }
    candidate_carriers = {c: int(rng.choice([0, 1, 2, 5, 400])) for c in columns}
    excluded = [c for c in columns if rng.uniform() < 0.25]
    policy = _input_mass_policy(
        maximum_relative_drop=0.5,
        reviewed_exclusions={c: _entry("A reviewed column.") for c in excluded},
    )
    thin = {c for c in columns if 0 < reference_carriers[c] < 3}

    def keep(mapping):
        return {c: value for c, value in mapping.items() if c not in thin}

    full = _input_mass_gate(
        candidate_totals,
        _input_mass_reference(reference_totals, reference_carriers),
        policy=policy,
        candidate_carriers=candidate_carriers,
    )
    without = _input_mass_gate(
        keep(candidate_totals),
        _input_mass_reference(keep(reference_totals), keep(reference_carriers)),
        policy=policy,
        candidate_carriers=keep(candidate_carriers),
    )

    assert full.passed == without.passed
    assert full.failures == without.failures
    for key in ("worst_drifts", "excess_drops", "stale_exclusions", "columns_checked"):
        assert full.details[key] == without.details[key]
    assert set(full.details["dormant_exclusions"]) == set(
        without.details["dormant_exclusions"]
    )
    assert full.details["unjudged_thin_reference_columns"] == sorted(thin)
    assert without.details["unjudged_thin_reference_columns"] == []
    assert not any(failure.split(":", 1)[0] in thin for failure in full.failures)


def test_without_carriers_nothing_is_withheld() -> None:
    gate = _input_mass_gate({"employment_income": 0.0})

    assert gate.details["withheld_thin_columns"] == []
    assert "mass is zero" in gate.failures[0]


def test_weighted_integrity_type_errors_are_named() -> None:
    with pytest.raises(TypeError, match="reference must be UKInputMassReference"):
        uk_input_mass_parity_gate(
            {"employment_income": 10.0},
            object(),
            descriptor=_input_mass_descriptor(),
            policy=_input_mass_policy(),
        )


def test_committed_degenerate_register_is_the_policy_of_record() -> None:
    register = uk_default_degenerate_reviewed_exclusions()
    assert set(register) == {
        "household.atomic_area_basis",
        "household.beer_draught_share",
        "household.cider_draught_share",
        "household.source_year",
        "person.tax_free_childcare_spend_routed_share",
        "person.trading_allowance_full_relief",
        *(f"household.{column}" for column in UK_TOTAL_COLUMNS),
    }
    basis = register["household.atomic_area_basis"]
    assert basis.approved_by == "juaristi22"
    assert basis.approved_on == "2026-10-13"
    assert basis.expires_on == "2027-04-13"
    # Constant by construction on both lines: the national line's spine of one
    # clone draws its areas by the same spec (signed for it on 29 Nov 2026,
    # microcosm#931).
    assert basis.release_lines == ("local", "national")
    assert "national line signed by juaristi22 on 2026-11-29" in basis.adjudication
    record = register["household.source_year"]
    assert record.adjudication == (
        "microcosm#630; expiry moved to 2027-02-15 on 2026-12-01 by juaristi22 "
        "for review in January 2027; scoped to the national line on 2026-12-07 "
        "by juaristi22 for microcosm#1765, whose local line pools three FRS "
        "vintages, so the column is per-row identity there as in the US"
    )
    assert record.approved_by == "juaristi22"
    assert record.approved_on == "2026-08-10"
    assert record.expires_on == "2027-02-15"
    # The national line reads one FRS vintage; the pooled local line reads
    # three, where the column carries signal (microcosm#1765).
    assert record.release_lines == ("national",)
    assert record.reason.strip()
    routed_share = register["person.tax_free_childcare_spend_routed_share"]
    assert routed_share.adjudication == "microcosm#834"
    assert routed_share.approved_by == "juaristi22"
    assert routed_share.approved_on == "2026-09-05"
    assert routed_share.expires_on == "2027-03-05"
    assert routed_share.reason.strip()
    # The excise step writes HMRC's published draught-relief share to every
    # household (microcosm#1359), on both lines.
    for column in ("household.beer_draught_share", "household.cider_draught_share"):
        draught = register[column]
        assert draught.adjudication == "microcosm#1359"
        assert draught.approved_by == "juaristi22"
        assert draught.approved_on == "2026-10-27"
        assert draught.expires_on == "2027-04-27"
        assert not draught.release_lines
        assert draught.reason.strip()
    # The trading allowance receipts stage places no one in the full-relief
    # group by ruling (microcosm#1439), so its carrier is all zero on both lines.
    full_relief = register["person.trading_allowance_full_relief"]
    assert full_relief.adjudication == "microcosm#1439"
    assert full_relief.approved_by == "juaristi22"
    assert full_relief.approved_on == "2026-11-11"
    assert full_relief.expires_on == "2027-05-11"
    assert not full_relief.release_lines
    assert full_relief.reason.strip()
    # The release boundary writes each UK total the same on every row
    # (microcosm#1687), on both lines.
    for column in UK_TOTAL_COLUMNS:
        total = register[f"household.{column}"]
        assert total.adjudication.startswith("microcosm#1687 ")
        assert total.approved_by == "juaristi22"
        assert total.approved_on == "2026-11-22"
        assert total.expires_on == "2027-05-22"
        assert not total.release_lines
        assert total.reason.strip()


def test_committed_register_admits_the_uk_totals_the_release_writes() -> None:
    # microcosm#1687: every uk_total_* column the release writes is the same on
    # every row, and the gate refuses a constant column the register lacks.
    base = _dataset()
    dataset = SimpleNamespace(
        person=base.person,
        benunit=base.benunit,
        household=base.household.assign(
            **{column: 1.0e12 for column in UK_TOTAL_COLUMNS}
        ),
    )
    totals = sorted(f"household.{column}" for column in UK_TOTAL_COLUMNS)

    refused = uk_degenerate_release_surface_gate(
        dataset, reviewed_exclusions={}, now=date(2026, 11, 22)
    )
    admitted = uk_degenerate_release_surface_gate(
        dataset,
        reviewed_exclusions=uk_default_degenerate_reviewed_exclusions(),
        now=date(2026, 11, 22),
    )

    assert not refused.passed
    assert refused.details["constant_columns"] == totals
    assert admitted.passed, admitted.failures
    assert sorted(admitted.details["reviewed_exclusions"]) == totals


def test_policy_of_record_is_immutable_and_loaded_once() -> None:
    register = uk_default_degenerate_reviewed_exclusions()
    assert register is uk_default_degenerate_reviewed_exclusions()
    with pytest.raises(TypeError):
        register["household.source_year"] = None  # type: ignore[index]
    with pytest.raises(AttributeError):
        register.pop  # noqa: B018 - MappingProxyType exposes no mutators


def test_expired_degenerate_exclusion_fails_with_renewal_context() -> None:
    entry = _entry("Fixture broadcast, admitted.", expires_on="2027-02-10")
    honored = uk_degenerate_release_surface_gate(
        _dataset(signal=7.0),
        reviewed_exclusions={"person.employment_income": entry},
        now=date(2027, 2, 10),
    )
    expired = uk_degenerate_release_surface_gate(
        _dataset(signal=7.0),
        reviewed_exclusions={"person.employment_income": entry},
        now=date(2027, 2, 11),
    )

    assert honored.passed
    assert honored.details["expired_exclusions"] == []
    assert not expired.passed
    assert expired.details["expired_exclusions"] == ["person.employment_income"]
    assert expired.details["exclusions_evaluated_on"] == "2027-02-11"
    assert (
        "its reviewed exclusion expired 2027-02-10 (approved_by test-reviewer, "
        "microcosm#610) — renew the adjudication or remove the entry."
        in expired.failures[0]
    )
    assert expired.details["stale_exclusions"] == []


def test_out_of_force_exclusions_fail_at_every_column_state() -> None:
    after_expiry = date(2027, 2, 11)
    dormant = uk_degenerate_release_surface_gate(
        _dataset(signal=7.0),
        reviewed_exclusions={
            "person.employment_income": _entry(
                "Fixture broadcast, admitted.", expires_on="2027-02-10"
            ),
            "person.ghost_column": _entry(
                "Column since dropped.", expires_on="2027-02-10"
            ),
        },
        now=after_expiry,
    )
    assert not dormant.passed
    assert dormant.details["dormant_exclusions"] == ["person.ghost_column"]
    assert sorted(dormant.details["expired_exclusions"]) == [
        "person.employment_income",
        "person.ghost_column",
    ]
    combined = [f for f in dormant.failures if "person.ghost_column" in f]
    assert len(combined) == 1
    assert "renew the adjudication or remove the entries" in combined[0]

    regained = uk_degenerate_release_surface_gate(
        _dataset(),
        reviewed_exclusions={
            "person.employment_income": _entry(
                "Fixture broadcast, admitted.", expires_on="2027-02-10"
            )
        },
        now=after_expiry,
    )
    assert not regained.passed
    assert regained.details["expired_exclusions"] == ["person.employment_income"]
    assert regained.details["stale_exclusions"] == []
    assert len(regained.failures) == 1
    assert "renew the adjudication" in regained.failures[0]


def test_premature_degenerate_exclusion_never_suppresses() -> None:
    before_approval = date(2026, 8, 9)
    live = uk_degenerate_release_surface_gate(
        _dataset(signal=7.0),
        reviewed_exclusions={
            "person.employment_income": _entry("Fixture broadcast, admitted.")
        },
        now=before_approval,
    )
    assert not live.passed
    assert live.details["premature_exclusions"] == ["person.employment_income"]
    assert live.details["reviewed_exclusions"] == {}
    assert "takes force 2026-08-10" in live.failures[0]
    assert "correct the receipt's approved_on" in live.failures[0]

    dormant = uk_degenerate_release_surface_gate(
        _dataset(),
        reviewed_exclusions={"person.ghost_column": _entry("Not yet approved.")},
        now=before_approval,
    )
    assert not dormant.passed
    assert dormant.details["premature_exclusions"] == ["person.ghost_column"]
    assert "not yet in force" in dormant.failures[0]


def test_exclusion_clocks_reject_datetimes() -> None:
    with pytest.raises(TypeError, match="must be a datetime.date"):
        uk_degenerate_release_surface_gate(
            _dataset(),
            reviewed_exclusions={},
            now=datetime.now(UTC),
        )


def test_weight_gates_evaluate_on_family_folded_weights_and_report_rows_beside() -> (
    None
):
    """Item 2 of the #1045 review: the fence reads dispersion, not copy counts.

    Four rows at 1.0 (three of them one root's copies, 3.0 folded) and one at
    100.0: the row-level ratio is 100, the folded ratio 100 / 3.
    """
    rows = [1.0, 1.0, 1.0, 1.0, 100.0]
    folded = [3.0, 1.0, 100.0]
    fold = {"basis": "support_family_fold", "families": 3, "rows_folded": 2}

    ratio = uk_weight_ratio_gate(
        rows,
        maximum_max_to_median_ratio=50.0,
        family_weights=folded,
        family_fold=fold,
    )
    assert ratio.passed
    assert ratio.details["evaluated_on"] == "family_folded_weights"
    assert ratio.details["max_to_median_positive_weight"] == 100.0
    assert ratio.details["n_records"] == 5
    assert ratio.details["family_folded"]["max_to_median_positive_weight"] == (
        100.0 / 3.0
    )
    assert ratio.details["family_folded"]["n_records"] == 3
    assert ratio.details["family_folded"]["basis"] == "support_family_fold"
    assert ratio.details["maximum_max_to_median_ratio"] == 50.0

    failing = uk_weight_ratio_gate(
        rows,
        maximum_max_to_median_ratio=50.0,
        family_weights=[1.0, 1.0, 100.0],
        family_fold=fold,
    )
    assert not failing.passed
    assert "(family-folded)" in failing.failures[0]
    assert repr(100.0) in failing.failures[0]

    ess = uk_weight_ess_gate(
        [1.0] * 10 + [1000.0],
        minimum_ess_fraction=0.5,
        family_weights=[10.0, 1000.0],
        family_fold=fold,
    )
    assert ess.details["evaluated_on"] == "family_folded_weights"
    assert ess.details["ess_fraction"] < 0.5
    assert ess.details["family_folded"]["ess_fraction"] == (
        (1010.0**2 / (10.0**2 + 1000.0**2)) / 2
    )
    assert ess.passed == (ess.details["family_folded"]["ess_fraction"] >= 0.5)
    if not ess.passed:
        assert "(family-folded)" in ess.failures[0]

    plain = uk_weight_ratio_gate(rows, maximum_max_to_median_ratio=50.0)
    assert plain.details["evaluated_on"] == "row_weights"
    assert "family_folded" not in plain.details
    assert not plain.passed


def test_degenerate_gate_skips_columns_the_release_boundary_drops() -> None:
    """A gate fed the pre-export frame must not report a column the exported
    H5 never carries: the skipped names are recorded, nothing else changes."""
    dataset = _dataset(signal=0.0)  # person.employment_income is all-zero
    reported = uk_degenerate_release_surface_gate(dataset)
    assert reported.passed is False
    assert any("person.employment_income" in line for line in reported.failures)

    skipped = uk_degenerate_release_surface_gate(
        dataset, dropped_at_export={"person": ("employment_income",)}
    )
    assert skipped.passed is True
    assert skipped.details["dropped_at_export"] == ["person.employment_income"]
    assert skipped.details["columns_checked"] == reported.details["columns_checked"] - 1
    # a drop list naming an absent column is inert
    inert = uk_degenerate_release_surface_gate(
        _dataset(), dropped_at_export={"household": ("not_a_column",)}
    )
    assert inert.passed is True and inert.details["dropped_at_export"] == []


def test_the_gross_receipts_exclusions_are_signed_for_the_current_builds() -> None:
    """microcosm#1550 stops writing self_employment_gross_receipts; the current
    builds carry it, so it is excluded against them (María, 2026-11-10)."""

    from microcosm.build.uk_runtime.national_frame import (
        UK_LINEAGE_IDENTIFIER_COLUMNS,
    )
    from microcosm.build.uk_runtime.terminal_gates import (
        UK_REVIEWED_EXPORT_EXCLUSIONS,
    )
    from microcosm.build.uk_runtime.weighted_integrity import (
        uk_default_input_mass_reviewed_exclusions,
    )

    register = uk_default_input_mass_reviewed_exclusions()
    lines = {
        "microcosm-uk-2024-25-national@uk-frs-calibration-attempt-20261107T020434Z-eeb6093e": (
            "national",
        ),
        "microcosm-uk-2024-25-dense@uk-local-candidate-f100-s42-20261107T173210Z-38605444": (
            "local",
        ),
    }
    pooled_local_reference = "microcosm-uk-2024-25-dense@uk-local-candidate-f100-s42-20261123T075147Z-7081d968"
    assert set(register) == set(lines) | {pooled_local_reference}
    for label, line in lines.items():
        entry = register[label]["self_employment_gross_receipts"]
        assert entry.approved_by == "juaristi22"
        assert entry.approved_on == "2026-11-10"
        assert entry.release_lines == line
    # microcosm#1765 (D2, María, 2026-12-07): the pooled local line's older FRS
    # years carry the reported tax credits the one-year reference lacks.
    credits = {"child_tax_credit_reported", "working_tax_credit_reported"}
    # microcosm#1765 (María, 2026-12-10, at the first K = 5 sign-off): the
    # reference predates microcosm#931's skip of the lineage ids in input
    # mass, so a later candidate reads each one as absent.
    lineage = {*UK_LINEAGE_IDENTIFIER_COLUMNS, "source_household_id"}
    pooled = register[pooled_local_reference]
    assert set(pooled) == credits | lineage
    for name, entry in pooled.items():
        assert entry.approved_by == "juaristi22"
        assert (entry.approved_on, entry.expires_on) == (
            ("2026-12-07", "2027-06-07")
            if name in credits
            else ("2026-12-10", "2027-06-10")
        )
        assert entry.release_lines == ("local",)
    assert "person.self_employment_gross_receipts" in UK_REVIEWED_EXPORT_EXCLUSIONS
    gate = uk_export_surface_gate(
        {"person.age", "person.self_employment_gross_receipts"},
        {"person.age", "person.self_employment_gross_receipts"},
    )
    assert not gate.passed
    assert gate.details["forbidden_candidate_columns"] == [
        "person.self_employment_gross_receipts"
    ]
    assert uk_export_surface_gate(
        {"person.age"}, {"person.age", "person.self_employment_gross_receipts"}
    ).passed


def test_a_signed_input_mass_entry_covers_the_missing_column_for_its_build() -> None:
    policy = _input_mass_policy(
        relative_tolerance=6.0,
        maximum_relative_drop=0.9,
        reviewed_exclusions={
            "self_employment_gross_receipts": _entry("Seeded retired column.")
        },
    )
    reference = _input_mass_reference(
        totals={"employment_income": 10.0, "self_employment_gross_receipts": 5.0},
    )
    gate = _input_mass_gate({"employment_income": 10.0}, reference, policy=policy)
    assert gate.passed, gate.failures
    assert gate.details["stale_exclusions"] == []
    unsigned = _input_mass_gate(
        {"employment_income": 10.0},
        reference,
        policy=_input_mass_policy(relative_tolerance=6.0, maximum_relative_drop=0.9),
    )
    assert not unsigned.passed


def test_the_input_mass_gate_continues_the_change_since_the_baseline() -> None:
    """The review of microcosm#1574 (S5): each column's ratio to the fixed
    baseline is the reference's ratio times this comparison's."""

    import dataclasses

    reference = dataclasses.replace(
        _input_mass_reference(
            totals={"employment_income": 10.0, "rare_flag": 4.0, "gone": 2.0},
            carriers={"employment_income": 900, "rare_flag": 2, "gone": 50},
        ),
        since_baseline={
            "baseline": "microcosm-uk-2024-25-national@baseline",
            "ratios": {"employment_income": 0.5, "rare_flag": 1.0, "gone": 1.0},
            "left": {"earlier": _left("thin", 0.7, "earlier")},
        },
    )
    gate = _input_mass_gate(
        {"employment_income": 12.0, "rare_flag": 4.0},
        reference,
        policy=_input_mass_policy(relative_tolerance=6.0, maximum_relative_drop=0.9),
        candidate_carriers={"employment_income": 950, "rare_flag": 2},
    )
    # Thin and absent columns leave the chain and stay listed, beside the
    # columns that left before; the rest continue it.
    assert gate.details["since_baseline"] == {
        "baseline": "microcosm-uk-2024-25-national@baseline",
        "ratios": {"employment_income": pytest.approx(0.6)},
        "left": {
            "earlier": _left("thin", 0.7, "earlier"),
            "gone": _left("absent", 1.0, REFERENCE_BUILD),
            "rare_flag": _left("thin", 1.0, REFERENCE_BUILD),
        },
    }
    plain = _input_mass_gate({"employment_income": 10.0})
    assert "since_baseline" not in plain.details


def _left(reason: str, last_ratio: float, build: str) -> dict:
    return {
        "reason": reason,
        "last_ratio": last_ratio,
        "last_build": f"microcosm-uk-2024-25-national@{build}",
    }


def test_a_column_that_leaves_the_chain_stays_listed() -> None:
    """Round 2 of the review of microcosm#1574: a column driven down and then
    thin, or carried to zero, used to vanish from the record. Three cuts in a
    row, each comparing with the build before it."""

    import dataclasses

    policy = _input_mass_policy(relative_tolerance=6.0, maximum_relative_drop=0.9)

    def since_baseline(reference_totals, reference_carriers, chain, totals, carriers):
        reference = dataclasses.replace(
            _input_mass_reference(totals=reference_totals, carriers=reference_carriers),
            since_baseline=chain,
        )
        gate = _input_mass_gate(
            totals, reference, policy=policy, candidate_carriers=carriers
        )
        return gate.details["since_baseline"]

    # a falls to a fifth, b to a tenth on two source households, and c grows
    # from a zero reference total: only a's ratio continues.
    first = since_baseline(
        {"a": 100.0, "b": 100.0, "c": 0.0},
        {"a": 50, "b": 40, "c": 0},
        {
            "baseline": "microcosm-uk-2024-25-national@baseline",
            "ratios": {"a": 0.2, "b": 0.2, "c": 0.5},
            "left": {},
        },
        {"a": 20.0, "b": 10.0, "c": 5.0},
        {"a": 50, "b": 2, "c": 10},
    )
    assert first["ratios"] == {"a": pytest.approx(0.04)}
    assert first["left"] == {
        "b": _left("thin", 0.2, REFERENCE_BUILD),
        "c": _left("zero_reference_total", 0.5, REFERENCE_BUILD),
    }
    # Carried to zero, as under a reviewed exclusion: a records zero once.
    second = since_baseline(
        {"a": 20.0, "b": 10.0, "c": 5.0},
        {"a": 50, "b": 2, "c": 10},
        first,
        {"a": 0.0, "b": 10.0, "c": 5.0},
        {"a": 0, "b": 2, "c": 10},
    )
    assert second["ratios"] == {"a": 0.0}
    assert second["left"] == first["left"]
    # Then its reference total is zero; it leaves, and stays listed too.
    third = since_baseline(
        {"a": 0.0, "b": 10.0, "c": 5.0},
        {"a": 0, "b": 2, "c": 10},
        second,
        {"a": 0.0, "b": 10.0, "c": 5.0},
        {"a": 0, "b": 2, "c": 10},
    )
    assert third["ratios"] == {}
    assert third["left"] == {
        "a": _left("zero_reference_total", 0.0, REFERENCE_BUILD),
        **first["left"],
    }
