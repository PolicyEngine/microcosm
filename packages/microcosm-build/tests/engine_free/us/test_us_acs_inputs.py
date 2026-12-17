from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.acs_inputs import (
    ACS_WEEKS_WORKED_REFERENCE,
    map_acs_native_inputs,
    map_acs_weeks_worked,
)
from microcosm.build.us_runtime.operator_boundary import (
    assert_operator_free_source_frame,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights


def _acs_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": [1, 2],
            "person_household_id": [1, 1],
            "person_tax_unit_id": [1, 1],
            "person_spm_unit_id": [1, 1],
            "person_family_id": [1, 1],
            "person_marital_unit_id": [1, 2],
            "AGEP": [40, 12],
            "SEX": [2, 1],
            "RELSHIPP": [20, 25],
            "ADJINC": [1_100_000, 1_100_000],
            "WAGP": [50_000.0, np.nan],
            "SEMP": [-500.0, np.nan],
            "SSP": [1_000.0, np.nan],
            "SSIP": [200.0, np.nan],
            "RETP": [300.0, np.nan],
            "INTP": [-100.0, np.nan],
            # acs_pums synthesizes these: the child (RELSHIPP 25) is pointed
            # at the reference person's line.
            "PEPAR1": [0, 1],
            "PEPAR2": [0, 0],
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {
                "household_id": [1],
                "ADJHSG": [1_250_000],
                "TEN": [3],
                "RNTP": [1_000.0],
                "GRNTP": [1_200.0],
                "TAXAMT": [np.nan],
            }
        ),
        "tax_unit": pd.DataFrame(
            {"tax_unit_id": [1], "filing_status_input": ["HEAD_OF_HOUSEHOLD"]}
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": [1]}),
        "family": pd.DataFrame({"family_id": [1]}),
        "marital_unit": pd.DataFrame({"marital_unit_id": [1, 2]}),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.array([10.0]), WeightKind.DESIGN)},
        pd.Series(["acs_2024_1yr", "acs_2024_1yr"], name="stratum"),
    )


def test_acs_demographic_and_relationship_mapping_is_native() -> None:
    result = map_acs_native_inputs(_acs_frame())
    person = result.frame.table("person")

    assert person["age"].tolist() == [40.0, 12.0]
    assert person["is_female"].tolist() == [True, False]
    assert person["is_household_head"].tolist() == [True, False]
    assert result.native_inputs["age"]["source_columns"] == ["AGEP"]
    assert result.native_inputs["is_household_head"]["source_columns"] == ["RELSHIPP"]


def _hours_frame(**columns) -> Frame:
    before = _acs_frame()
    tables = {entity: before.table(entity).copy() for entity in before.entities}
    for column, values in columns.items():
        tables["person"][column] = values
    return Frame(
        tables,
        before.schema,
        {"household": before.weights_for("household")},
        before.strata,
    )


@pytest.mark.parametrize(
    ("relationship", "partner"),
    [(21, False), (22, True), (23, False), (24, True), (25, False), (34, False)],
)
def test_acs_unmarried_partner_is_native_relshipp(
    relationship: int, partner: bool
) -> None:
    # PUMS RELSHIPP 22 and 24: opposite-sex and same-sex unmarried partner of
    # the reference person (20); 21 and 23 are spouses, 34 a roommate.
    result = map_acs_native_inputs(_hours_frame(RELSHIPP=[20, relationship]))
    person = result.frame.table("person")
    column = "is_unmarried_partner_of_household_head"

    assert person[column].tolist() == [False, partner]
    assert person[column].dtype == bool
    assert result.native_inputs[column]["source_columns"] == ["RELSHIPP"]
    assert result.native_inputs[column]["transformation"] == "RELSHIPP in {22, 24}"


def test_acs_native_work_experience_preserves_source_rows_and_records_provenance():
    before = _hours_frame(
        OCCP=[1010, np.nan], INDP=[7380, np.nan], WKWN=[13, np.nan], ESR=[1, np.nan]
    )
    result = map_acs_native_inputs(before)
    person = result.frame.person

    assert person["detailed_occupation_recode"].tolist() == [8, 0]
    assert person["detailed_industry_recode"].tolist() == [13, 0]
    assert person["major_industry_recode"].tolist() == [9, 0]
    assert person["worked_last_year"].tolist() == [True, False]
    assert person["worked_last_year"].dtype == bool
    for column in ("OCCP", "INDP", "WKWN", "ESR"):
        pd.testing.assert_series_equal(person[column], before.person[column])
    assert result.native_inputs["detailed_industry_recode"]["source_columns"] == [
        "INDP",
        "AGEP",
        "ESR",
    ]
    assert result.native_inputs["worked_last_year"]["missing_rows"] == 0


def test_acs_partial_work_experience_surface_fails_closed():
    with pytest.raises(ValueError, match="needs.*INDP.*WKWN"):
        map_acs_native_inputs(_hours_frame(OCCP=[1010, np.nan], ESR=[1, np.nan]))


def test_acs_usual_hours_preserve_forty_and_allocation_despite_current_unemployment():
    before = _hours_frame(WKHP=[40, np.nan], WKL=[1, np.nan], FWKHP=[1, 0], ESR=[3, 0])
    result = map_acs_native_inputs(before)
    assert result.frame.person["weekly_hours_worked_before_lsr"].iloc[0] == 40
    assert pd.isna(result.frame.person["weekly_hours_worked_before_lsr"].iloc[1])
    assert "hours_worked_last_week" not in result.frame.person
    pd.testing.assert_series_equal(result.frame.person["WKHP"], before.person["WKHP"])
    pd.testing.assert_series_equal(result.frame.person["FWKHP"], before.person["FWKHP"])
    receipt = result.native_inputs["weekly_hours_worked_before_lsr"]
    assert receipt["source_value_rows"] == 1
    assert receipt["structural_zero_rows"] == 0
    assert receipt["source_universe_unavailable_rows"] == 1
    assert receipt["allocated_value_rows"] == 1
    assert receipt["allocation_unknown_value_rows"] == 0
    assert receipt["missing_rows"] == 1
    assert receipt["observed_rows"] == 1


@pytest.mark.parametrize("wkl", [2, 3])
def test_acs_blank_usual_hours_are_zero_for_confirmed_past_year_nonworkers(wkl):
    result = map_acs_native_inputs(_hours_frame(WKHP=[" ", np.nan], WKL=[wkl, np.nan]))
    assert result.frame.person["weekly_hours_worked_before_lsr"].iloc[0] == 0
    assert pd.isna(result.frame.person["weekly_hours_worked_before_lsr"].iloc[1])
    receipt = result.native_inputs["weekly_hours_worked_before_lsr"]
    assert receipt["structural_zero_rows"] == 1
    assert receipt["source_universe_unavailable_rows"] == 1


@pytest.mark.parametrize("wkl", [1, np.nan])
def test_acs_eligible_or_unknown_hours_blank_stays_unresolved(wkl):
    result = map_acs_native_inputs(
        _hours_frame(WKHP=[np.nan, np.nan], WKL=[wkl, np.nan])
    )
    assert pd.isna(result.frame.person["weekly_hours_worked_before_lsr"].iloc[0])
    assert result.native_inputs["weekly_hours_worked_before_lsr"]["missing_rows"] == 2


@pytest.mark.parametrize("age", [0, 12, 15])
def test_acs_under_sixteen_niu_is_unavailable_not_observed_nonwork(age):
    result = map_acs_native_inputs(
        _hours_frame(AGEP=[40, age], WKHP=[40, np.nan], WKL=[1, np.nan])
    )
    assert pd.isna(result.frame.person["weekly_hours_worked_before_lsr"].iloc[1])
    receipt = result.native_inputs["weekly_hours_worked_before_lsr"]
    assert receipt["source_universe_unavailable_rows"] == 1
    assert receipt["observed_rows"] == 1
    assert receipt["structural_zero_rows"] == 0


def test_acs_absent_hours_source_does_not_become_a_structural_zero():
    result = map_acs_native_inputs(_hours_frame(WKL=[2, np.nan]))
    assert "weekly_hours_worked_before_lsr" not in result.frame.person
    assert "weekly_hours_worked_before_lsr" not in result.native_inputs


def test_acs_usual_hours_topcode_and_unknown_allocation_are_explicit():
    result = map_acs_native_inputs(_hours_frame(WKHP=[99, np.nan], WKL=[1, np.nan]))
    assert result.frame.person["weekly_hours_worked_before_lsr"].iloc[0] == 99
    assert pd.isna(result.frame.person["weekly_hours_worked_before_lsr"].iloc[1])
    assert (
        result.native_inputs["weekly_hours_worked_before_lsr"][
            "allocation_unknown_value_rows"
        ]
        == 1
    )


@pytest.mark.parametrize("invalid", [0, -1, 100, 40.5, "unknown", np.inf])
def test_acs_ftp_hours_reject_invalid_codes_including_api_zero(invalid):
    with pytest.raises(ValueError, match="WKHP requires blank or integer"):
        map_acs_native_inputs(_hours_frame(WKHP=[invalid, np.nan]))


@pytest.mark.parametrize(
    "columns",
    [
        {"WKHP": [40, 10]},
        {"WKHP": [40, np.nan], "WKL": [2, np.nan]},
        {"WKHP": [40, np.nan], "WKL": [1, 2]},
        {"WKHP": [40, np.nan], "FWKHP": [2, 0]},
    ],
)
def test_acs_usual_hours_refuse_conflicting_universe_or_invalid_allocation(columns):
    with pytest.raises(ValueError):
        map_acs_native_inputs(_hours_frame(**columns))


# --- weeks worked (microcosm#1021, ACS local lane only) ---------------------


def test_acs_weeks_worked_is_native_paired_and_absent_from_the_shared_mapping():
    # The loader requires OCCP, INDP and ESR beside WKWN (microcosm#719).
    before = _hours_frame(
        WKHP=[40, np.nan],
        WKL=[1, np.nan],
        WKWN=[26, np.nan],
        OCCP=[1010, np.nan],
        INDP=[7380, np.nan],
        ESR=[1, np.nan],
    )
    result = map_acs_weeks_worked(before)
    weeks = result.frame.person["weeks_worked"]
    assert weeks.iloc[0] == 26
    assert pd.isna(weeks.iloc[1])
    pd.testing.assert_series_equal(result.frame.person["WKWN"], before.person["WKWN"])
    receipt = result.native_inputs["weeks_worked"]
    assert receipt["provenance"] == "acs_2024_1yr_native"
    assert receipt["source_columns"] == ["WKWN", "WKHP", "AGEP", "WKL"]
    assert receipt["source_value_rows"] == 1
    assert receipt["structural_zero_rows"] == 0
    assert receipt["source_universe_unavailable_rows"] == 1
    assert receipt["source_unresolved_rows"] == 0
    assert receipt["hours_paired_rows"] == 1
    assert receipt["observed_rows"] == 1
    assert receipt["missing_rows"] == 1
    assert receipt["reference"] == ACS_WEEKS_WORKED_REFERENCE
    # The 2024 dictionary codes the 2024 ACS rows (WKWN is on page 45, with WKHP).
    assert ACS_WEEKS_WORKED_REFERENCE == (
        "https://www2.census.gov/programs-surveys/acs/tech_docs/pums/"
        "data_dict/PUMS_Data_Dictionary_2024.pdf#page=45"
    )
    # The multispine pool shares map_acs_native_inputs; it never maps WKWN.
    shared = map_acs_native_inputs(before)
    assert "weeks_worked" not in shared.frame.person
    assert "weeks_worked" not in shared.native_inputs


@pytest.mark.parametrize("wkl", [2, 3])
def test_acs_blank_weeks_are_zero_for_confirmed_past_year_nonworkers(wkl):
    result = map_acs_weeks_worked(
        _hours_frame(WKHP=[" ", np.nan], WKWN=[" ", np.nan], WKL=[wkl, np.nan])
    )
    assert result.frame.person["weeks_worked"].iloc[0] == 0
    assert pd.isna(result.frame.person["weeks_worked"].iloc[1])
    receipt = result.native_inputs["weeks_worked"]
    assert receipt["structural_zero_rows"] == 1
    assert receipt["source_universe_unavailable_rows"] == 1


@pytest.mark.parametrize("wkl", [1, np.nan])
def test_acs_eligible_or_unknown_weeks_blank_stays_unresolved(wkl):
    result = map_acs_weeks_worked(
        _hours_frame(WKHP=[np.nan, np.nan], WKWN=[np.nan, np.nan], WKL=[wkl, np.nan])
    )
    assert pd.isna(result.frame.person["weeks_worked"].iloc[0])
    receipt = result.native_inputs["weeks_worked"]
    assert receipt["missing_rows"] == 2
    assert receipt["source_unresolved_rows"] == 1


@pytest.mark.parametrize("age", [0, 12, 15])
def test_acs_under_sixteen_weeks_are_unavailable_not_observed_nonwork(age):
    result = map_acs_weeks_worked(
        _hours_frame(
            AGEP=[40, age], WKHP=[40, np.nan], WKWN=[52, np.nan], WKL=[1, np.nan]
        )
    )
    assert pd.isna(result.frame.person["weeks_worked"].iloc[1])
    receipt = result.native_inputs["weeks_worked"]
    assert receipt["source_universe_unavailable_rows"] == 1
    assert receipt["observed_rows"] == 1
    assert receipt["structural_zero_rows"] == 0


def test_acs_absent_weeks_source_does_not_become_a_structural_zero():
    result = map_acs_weeks_worked(_hours_frame(WKHP=[40, np.nan], WKL=[1, np.nan]))
    assert "weeks_worked" not in result.frame.person
    assert result.native_inputs == {}


@pytest.mark.parametrize("invalid", [0, -1, 53, 26.5, "unknown", np.inf])
def test_acs_ftp_weeks_reject_invalid_codes_including_api_zero(invalid):
    with pytest.raises(ValueError, match="WKWN requires blank or integer"):
        map_acs_weeks_worked(
            _hours_frame(WKHP=[40, np.nan], WKL=[1, np.nan], WKWN=[invalid, np.nan])
        )


@pytest.mark.parametrize(
    "columns",
    [
        {"WKWN": [26, 10], "WKHP": [40, 10]},
        {"WKWN": [26, np.nan], "WKHP": [40, np.nan], "WKL": [2, np.nan]},
        {"WKWN": [26, np.nan], "WKHP": [40, np.nan], "WKL": [1, 2]},
    ],
    ids=["under-sixteen-value", "nonworker-value", "under-sixteen-wkl"],
)
def test_acs_weeks_refuse_conflicting_universe(columns):
    with pytest.raises(ValueError, match="WKWN/WKL contradict"):
        map_acs_weeks_worked(_hours_frame(**columns))


@pytest.mark.parametrize(
    "columns",
    [
        {"WKWN": [26, np.nan], "WKHP": [np.nan, np.nan], "WKL": [1, np.nan]},
        {"WKWN": [np.nan, np.nan], "WKHP": [40, np.nan], "WKL": [1, np.nan]},
    ],
    ids=["weeks-without-hours", "hours-without-weeks"],
)
def test_acs_weeks_and_hours_must_be_blank_together(columns):
    with pytest.raises(ValueError, match="must be blank together: 1 row"):
        map_acs_weeks_worked(_hours_frame(**columns))


def test_acs_weeks_require_the_hours_source_for_the_pairing():
    with pytest.raises(ValueError, match="WKWN requires WKHP"):
        map_acs_weeks_worked(_hours_frame(WKWN=[26, np.nan], WKL=[1, np.nan]))


def test_acs_weeks_mapping_refuses_existing_output_collision():
    with pytest.raises(ValueError, match="overwrite existing column 'weeks_worked'"):
        map_acs_weeks_worked(
            _hours_frame(
                WKHP=[40, np.nan], WKWN=[26, np.nan], weeks_worked=[1.0, np.nan]
            )
        )


def test_acs_income_mapping_adjusts_native_dollars_without_splitting_aggregates() -> (
    None
):
    result = map_acs_native_inputs(_acs_frame())
    person = result.frame.table("person")

    assert person.loc[0, "employment_income_before_lsr"] == pytest.approx(55_000.0)
    assert person.loc[0, "self_employment_income_before_lsr"] == pytest.approx(-550.0)
    assert person.loc[0, "ssi_reported"] == pytest.approx(220.0)
    assert person.loc[0, "acs_social_security_income"] == pytest.approx(1_100.0)
    assert person.loc[0, "acs_retirement_income"] == pytest.approx(330.0)
    assert person.loc[0, "acs_interest_dividend_rental_income"] == pytest.approx(-110.0)
    assert pd.isna(person.loc[1, "employment_income_before_lsr"])
    assert pd.isna(person.loc[1, "acs_retirement_income"])
    assert "social_security" not in person
    assert "taxable_private_pension_income" not in person
    assert "interest_income" not in person
    assert result.native_inputs["acs_social_security_income"]["transformation"] == (
        "SSP * ADJINC / 1_000_000"
    )
    assert result.native_inputs["employment_income_before_lsr"]["observed_rows"] == 1
    assert result.native_inputs["employment_income_before_lsr"]["missing_rows"] == 1


def test_acs_housing_mapping_preserves_rent_without_synthesizing_model_rent() -> None:
    result = map_acs_native_inputs(_acs_frame())
    person = result.frame.table("person")
    household = result.frame.table("household")
    spm_unit = result.frame.table("spm_unit")

    assert household["tenure_type"].tolist() == ["RENTED"]
    assert spm_unit["spm_unit_tenure_type"].tolist() == ["RENTER"]
    assert household["acs_monthly_contract_rent"].tolist() == [1_250.0]
    assert household["acs_monthly_gross_rent"].tolist() == [1_500.0]
    assert household["acs_annual_property_tax"].isna().all()
    assert "pre_subsidy_rent" not in person
    assert person["real_estate_taxes"].isna().all()
    assert result.native_inputs["acs_monthly_contract_rent"]["source_columns"] == [
        "RNTP",
        "ADJHSG",
    ]


def test_acs_owner_property_tax_mapping_places_observed_amount_on_head() -> None:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    household = tables["household"]
    household["TEN"] = 1
    household["RNTP"] = np.nan
    household["GRNTP"] = np.nan
    household["TAXAMT"] = 2_400.0
    owner = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )

    result = map_acs_native_inputs(owner)

    assert result.frame.table("household")["tenure_type"].tolist() == [
        "OWNED_WITH_MORTGAGE"
    ]
    assert result.frame.table("person")["real_estate_taxes"].tolist() == [
        3_000.0,
        0.0,
    ]


def _bedrooms_frame(value: object, **columns: object) -> Frame:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    household = tables["household"]
    household["BDSP"] = [value]
    for column, source in columns.items():
        household[column] = [source]
    household.index = pd.Index([17])
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )


@pytest.mark.parametrize(
    ("tenure", "bedrooms"),
    [(1, 0), (2, 2), (3, 5), (4, 8), (1, 6), (2, 7), (3, 99)],
)
def test_acs_bedrooms_preserve_counts_and_native_lineage(tenure, bedrooms):
    # Integer-valued CSV floats, including allocated values and state top
    # codes, remain native counts for every tenure (TEN 4 is rent-free).
    frame = _bedrooms_frame(float(bedrooms), TEN=tenure, FBDSP=1)
    before = frame.table("household").copy()
    result = map_acs_native_inputs(frame)
    household = result.frame.table("household")

    assert household["bedrooms"].tolist() == [bedrooms]
    assert household["bedrooms"].dtype == np.float64
    pd.testing.assert_index_equal(household.index, before.index)
    pd.testing.assert_frame_equal(household[before.columns], before)
    pd.testing.assert_frame_equal(frame.table("household"), before)
    assert result.native_inputs["bedrooms"] == {
        "entity": "household",
        "source_columns": ["BDSP"],
        "transformation": "ACS BDSP bedroom count; GQ blank stays missing",
        "provenance": "acs_2024_1yr_native",
        "observed_rows": 1,
        "missing_rows": 0,
    }
    assert "FBDSP" not in result.native_inputs
    assert_operator_free_source_frame(
        result.frame, label="ACS bedrooms fixture", native_inputs=result.native_inputs
    )


@pytest.mark.parametrize(
    "invalid", [-1, 0.5, 2.5, 99.5, 100, np.inf, -np.inf, "bad", "NaN", ""]
)
def test_acs_bedrooms_reject_invalid_nonnull_counts(invalid):
    with pytest.raises(ValueError, match="ACS BDSP must be an integer from 0 to 99"):
        map_acs_native_inputs(_bedrooms_frame(invalid))


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
@pytest.mark.parametrize("group_quarters", [2, 3])
def test_acs_bedrooms_preserve_group_quarters_blanks(missing, group_quarters):
    result = map_acs_native_inputs(
        _bedrooms_frame(missing, TYPEHUGQ=group_quarters, TEN=np.nan)
    )
    bedrooms = result.frame.table("household")["bedrooms"]
    assert bedrooms.isna().all()
    assert bedrooms.dtype == np.float64
    assert result.native_inputs["bedrooms"]["observed_rows"] == 0
    assert result.native_inputs["bedrooms"]["missing_rows"] == 1
    assert_operator_free_source_frame(
        result.frame, label="ACS GQ fixture", native_inputs=result.native_inputs
    )


def test_acs_bedrooms_mapping_refuses_existing_output_collision():
    with pytest.raises(ValueError, match="refuses to overwrite.*bedrooms"):
        map_acs_native_inputs(_bedrooms_frame(2, bedrooms=9))


@pytest.mark.parametrize("stored", [False, True])
def test_acs_bedrooms_absent_source_keeps_older_frame_behavior(stored):
    frame = _acs_frame()
    if stored:
        frame = frame.with_columns("household", bedrooms=3.0)
    result = map_acs_native_inputs(frame)
    assert "bedrooms" not in result.native_inputs
    if stored:
        pd.testing.assert_series_equal(
            result.frame.table("household")["bedrooms"],
            frame.table("household")["bedrooms"],
        )
    else:
        assert "bedrooms" not in result.frame.table("household")
        assert_operator_free_source_frame(
            result.frame,
            label="ACS older fixture",
            native_inputs=result.native_inputs,
        )


@pytest.mark.parametrize("tamper", ["raw_source", "source_columns", "row_counts"])
def test_acs_bedrooms_boundary_refuses_invalid_lineage(tamper):
    result = map_acs_native_inputs(_bedrooms_frame(2))
    frame = result.frame
    receipt = {name: dict(entry) for name, entry in result.native_inputs.items()}
    if tamper == "raw_source":
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        tables["household"] = tables["household"].drop(columns="BDSP")
        frame = Frame(
            tables,
            frame.schema,
            {"household": frame.weights_for("household")},
            frame.strata,
        )
    elif tamper == "source_columns":
        receipt["bedrooms"]["source_columns"] = ["TEN"]
    else:
        receipt["bedrooms"]["observed_rows"] = 0
    with pytest.raises(ValueError, match="native_inputs.*bedrooms"):
        assert_operator_free_source_frame(
            frame, label="ACS bedrooms fixture", native_inputs=receipt
        )


def test_acs_group_quarters_blank_tenure_is_not_synthesized() -> None:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    household = tables["household"]
    household["TEN"] = np.nan
    household["TYPEHUGQ"] = 3
    household[["RNTP", "GRNTP", "TAXAMT"]] = np.nan
    group_quarters = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )

    result = map_acs_native_inputs(group_quarters)

    assert result.frame.table("household")["tenure_type"].isna().all()
    assert result.frame.table("spm_unit")["spm_unit_tenure_type"].isna().all()
    assert result.native_inputs["tenure_type"]["observed_rows"] == 0
    assert result.native_inputs["tenure_type"]["missing_rows"] == 1


@pytest.mark.parametrize(
    ("factor", "invalid"),
    [("ADJINC", np.nan), ("ADJINC", np.inf), ("ADJHSG", np.nan)],
)
def test_acs_observed_dollars_require_finite_positive_adjustment(
    factor: str,
    invalid: float,
) -> None:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    entity = "person" if factor == "ADJINC" else "household"
    tables[entity][factor] = tables[entity][factor].astype(float)
    tables[entity].loc[0, factor] = invalid
    invalid_frame = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )

    with pytest.raises(ValueError, match=f"{factor} must be finite and positive"):
        map_acs_native_inputs(invalid_frame)


def test_acs_native_mapping_refuses_existing_output_collision() -> None:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"]["age"] = [999.0, 999.0]
    collision = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )

    with pytest.raises(ValueError, match="refuses to overwrite.*age"):
        map_acs_native_inputs(collision)


def test_acs_unmapped_missing_source_columns_stay_absent() -> None:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns=["RETP", "INTP"])
    sparse = Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )

    result = map_acs_native_inputs(sparse)

    assert "acs_retirement_income" not in result.frame.table("person")
    assert "acs_interest_dividend_rental_income" not in result.frame.table("person")
    assert "acs_retirement_income" not in result.native_inputs
    assert "acs_interest_dividend_rental_income" not in result.native_inputs


def test_acs_parent_pointers_map_to_the_declared_unknown_sentinel() -> None:
    # microcosm#884: the ACS PEPAR values are a synthesized reference-person
    # link, and an ACS-minted person_id is renumbered by the assembly offset
    # after this mapping runs. The spine therefore declares the pointer
    # unknown rather than exporting either construct as a parent id.
    result = map_acs_native_inputs(_acs_frame())
    person = result.frame.table("person")
    assert person["parent_1_id"].tolist() == [0, 0]
    assert person["parent_2_id"].tolist() == [0, 0]
    assert person["parent_1_id"].dtype == np.int64
    for output, source in (("parent_1_id", "PEPAR1"), ("parent_2_id", "PEPAR2")):
        receipt = result.native_inputs[output]
        assert receipt["entity"] == "person"
        assert receipt["source_columns"] == [source]
        assert receipt["missing_rows"] == 0
        assert receipt["observed_rows"] == 2


def test_acs_parent_pointer_receipt_satisfies_the_operator_boundary() -> None:
    result = map_acs_native_inputs(_acs_frame())
    assert_operator_free_source_frame(
        result.frame,
        label="ACS native-mapped pool input",
        native_inputs=result.native_inputs,
    )


def test_acs_parent_pointers_stay_absent_without_the_raw_pointers() -> None:
    frame = _acs_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns=["PEPAR1", "PEPAR2"])
    stripped = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
    )
    result = map_acs_native_inputs(stripped)
    person = result.frame.table("person")
    assert "parent_1_id" not in person.columns
    assert "parent_2_id" not in person.columns
