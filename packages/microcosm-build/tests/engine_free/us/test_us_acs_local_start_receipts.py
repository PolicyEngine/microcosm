"""Start receipts of the ACS local staging by spine and state (microcosm#2022)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime.acs_local_start_receipts import (
    ACS_LOCAL_START_RECEIPT_INPUTS,
    acs_local_start_receipt_columns,
    acs_local_start_receipts,
)
from microcosm.frame import put_frame_table
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
ACS = "acs_2024_1yr"
ASEC = "asec_puf"
NAN = np.nan


def _tables() -> dict[str, pd.DataFrame]:
    """Two states, two spines; weights 10 to 60 by household.

    Households 1 and 2 are support clones of one donor source household.
    Persons 9 and 10 share state 36's highest wage, so both count as top
    coded; person 7's wage is state 06's highest but no one shares it.
    """

    person = pd.DataFrame(
        {
            "person_household_id": [1, 1, 1, 2, 3, 3, 4, 4, 5, 6, 6],
            "person_tax_unit_id": [1, 1, 1, 3, 4, 5, 6, 6, 7, 8, 9],
            "age": [45, 43, 10, 70, 30, 22, 50, 12, 60, 35, 33],
            "person_spine": [ASEC] * 6 + [ACS] * 5,
            "tax_unit_role_input": [
                "HEAD",
                "SPOUSE",
                "DEPENDENT",
                "HEAD",
                "HEAD",
                "HEAD",
                "HEAD",
                "DEPENDENT",
                "HEAD",
                "HEAD",
                "HEAD",
            ],
            "A_EXPRRP": [1, 3, 5, 2, 1, 5, 1, 5, 2, 1, 13],
            "ssn_card_type": [
                "CITIZEN",
                "CITIZEN",
                "CITIZEN",
                "NONE",
                "CITIZEN",
                "CITIZEN",
                "CITIZEN",
                None,
                "NONE",
                "CITIZEN",
                "CITIZEN",
            ],
            "taxable_interest_income": [100.0, 0, 0, 40, 0, 5, 0, 0, 20, 0, 0],
            "rental_income": [-50.0, 0, 0, 0, 200, 0, 0, 0, 0, 0, 0],
            "farm_rent_income": [0.0] * 7 + [4.0, -10.0, 0, 0],
            # The raw CPS report: ACS rows don't have it.
            "RNT_VAL": [-50.0, 0, 0, 0, 200, 0] + [NAN] * 5,
            "acs_interest_dividend_rental_income": [NAN] * 6 + [300.0, NAN, 0, 0, 0],
            "INTP": [NAN] * 6 + [300.0, NAN, 0, 0, 0],
            "WAGP": [NAN] * 6 + [800.0, NAN, 1_000, 1_000, 500],
        }
    )
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": [1, 3, 4, 5, 6, 7, 8, 9],
            "filing_status_input": [
                "JOINT",
                "SINGLE",
                "SINGLE",
                "SINGLE",
                "HEAD_OF_HOUSEHOLD",
                "SINGLE",
                "SINGLE",
                "SINGLE",
            ],
            "would_file_taxes_voluntarily": pd.array(
                [True, False, None, True, False, True, True, None], dtype="boolean"
            ),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3, 4, 5, 6],
            "state_fips": [6, 6, 36, 6, 36, 36],
            "congressional_district_geoid": [601, 601, 3601, 601, 3601, 3602],
            # The pre-clone ID: R1's pool keeps the base's (shared by a donor
            # household's clones) and gives each ACS household its own, which
            # may repeat a donor's value.
            "household_source_id": [1, 1, 3, 1, 5, 6],
        }
    )
    return {"person": person, "tax_unit": tax_unit, "household": household}


_WEIGHTS = np.asarray([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])


def _receipts(tables: dict[str, pd.DataFrame] | None = None, weights=_WEIGHTS):
    tables = _tables() if tables is None else tables
    return acs_local_start_receipts(
        person=tables["person"],
        tax_unit=tables["tax_unit"],
        household=tables["household"],
        household_weights=weights,
    )


def test_header_counts_rows_spines_and_states() -> None:
    receipts = _receipts()

    assert receipts["status"] == "recorded"
    assert receipts["graded"] is False
    assert receipts["required_by_release"] is False
    assert receipts["spines"] == [ACS, ASEC]
    assert receipts["states"] == ["06", "36"]
    assert receipts["person_rows"] == 11
    assert receipts["tax_unit_rows"] == 8
    assert receipts["household_rows"] == 6
    assert receipts["persons_without_tax_unit"] == 0
    assert receipts["tax_units_spanning_households"] == 0


def test_transferred_inputs_by_spine_and_state_match_hand_values() -> None:
    block = _receipts()["transferred_inputs"]

    assert "bank_account_assets" in block["absent"]
    assert "taxable_interest_income" not in block["absent"]
    donor = block["by_spine"][ASEC]["taxable_interest_income"]
    # Persons 1, 4 and 6 hold interest (weights 10, 20, 30); every donor
    # person but the 10-year-old is 15 or over (weight 100).
    assert donor == {
        "rows": 6,
        "missing_rows": 0,
        "nonzero_rows": 3,
        "nonzero_households": 3,
        "negative_rows": 0,
        "weighted_nonzero_share_15_and_over": pytest.approx(0.6),
        "weighted_negative_share_15_and_over": 0.0,
        "weighted_total": pytest.approx(1_950.0),
        "weighted_negative_total": 0.0,
        "weighted_nonzero_persons": pytest.approx(60.0),
        "weighted_mean_nonzero": pytest.approx(32.5),
        "nonzero_tax_unit_rows": 3,
        "weighted_nonzero_tax_units": pytest.approx(60.0),
    }
    acs = block["by_spine"][ACS]["taxable_interest_income"]
    assert acs["nonzero_rows"] == 1
    assert acs["weighted_nonzero_share_15_and_over"] == pytest.approx(50 / 210)
    assert acs["weighted_total"] == pytest.approx(1_000.0)
    assert acs["weighted_nonzero_tax_units"] == pytest.approx(50.0)

    by_state = block["by_state_and_spine"]
    assert by_state["06"][ASEC]["taxable_interest_income"][
        "weighted_total"
    ] == pytest.approx(1_800.0)
    assert by_state["06"][ASEC]["taxable_interest_income"][
        "weighted_nonzero_share_15_and_over"
    ] == pytest.approx(0.75)
    assert by_state["36"][ASEC]["taxable_interest_income"][
        "weighted_total"
    ] == pytest.approx(150.0)

    # Farm rent has a line of its own (person 9, weight 50, and a dependent).
    farm = block["by_spine"]
    assert farm[ACS]["farm_rent_income"]["weighted_nonzero_tax_units"] == 90
    assert farm[ACS]["farm_rent_income"]["negative_rows"] == 1
    assert farm[ACS]["farm_rent_income"]["weighted_total"] == -340.0
    assert farm[ASEC]["farm_rent_income"]["nonzero_rows"] == 0

    # Rental income carries both signs: the loss and the gain apart.
    rental = block["by_spine"][ASEC]["rental_income"]
    assert rental["nonzero_rows"] == 2
    assert rental["negative_rows"] == 1
    assert rental["weighted_total"] == pytest.approx(5_500.0)
    assert rental["weighted_negative_total"] == pytest.approx(-500.0)
    assert rental["weighted_negative_share_15_and_over"] == pytest.approx(0.1)
    assert rental["weighted_nonzero_share_15_and_over"] == pytest.approx(0.4)


def test_survey_answers_sit_beside_each_spines_donor_component_sums() -> None:
    block = _receipts()["survey_answers"]
    column = "acs_interest_dividend_rental_income"

    assert block["items"][column] == "INTP"
    assert block["absent"] == ["acs_retirement_income", "acs_social_security_income"]
    national = block["national"][column]
    # Person 8 (aged 12) is the blank; person 7 (weight 40) reports $300.
    assert national["rows"] == 4
    assert national["missing_rows"] == 1
    assert national["nonzero_rows"] == 1
    assert national["weighted_nonzero_share_15_and_over"] == pytest.approx(40 / 210)
    assert national["weighted_total"] == pytest.approx(12_000.0)
    assert national["weighted_mean_nonzero"] == pytest.approx(300.0)
    assert national["weighted_nonzero_tax_units"] == pytest.approx(40.0)
    assert block["by_state"]["06"][column]["weighted_nonzero_share_15_and_over"] == 1.0
    assert block["by_state"]["36"][column]["nonzero_rows"] == 0
    assert block["by_state"]["36"][column]["weighted_mean_nonzero"] is None

    sums = block["donor_component_sums"]
    assert sums["components"][column] == [
        "taxable_interest_income",
        "tax_exempt_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "RNT_VAL",
        "estate_income",
    ]
    assert sums["acs_row_inputs"] == {"RNT_VAL": "rental_income"}
    assert sums["absent_components"][column] == [
        "tax_exempt_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "estate_income",
    ]
    # Interest plus rent per donor row: 50, 0, 0, 40, 200, 5.
    donor = sums["by_spine"][ASEC][column]
    assert donor["weighted_total"] == pytest.approx(7_450.0)
    assert donor["nonzero_rows"] == 4
    # No retirement or Social Security leaf is on the frame: nothing to sum.
    assert "acs_retirement_income" not in sums["by_spine"][ASEC]


def test_component_sums_read_the_drawn_rent_on_acs_rows() -> None:
    """Donor rows sum the survey report. ACS rows sum the transferred leaves,
    where a blank report column would drop their rent."""

    column = "acs_interest_dividend_rental_income"
    tables = _tables()
    person = tables["person"]
    # Line 26 on the donor's filers differs from what they reported.
    person["rental_income"] = [-70.0, 0, 0, 0, 900, 0, 0, 0, 0, 30, -10]
    acs = person["person_spine"] == ACS
    weights = _WEIGHTS[person["person_household_id"] - 1]
    transferred = person["taxable_interest_income"] + person["rental_income"]
    expected = float((transferred * weights)[acs].sum())
    assert expected == 2_200.0

    sums = _receipts(tables)["survey_answers"]["donor_component_sums"]
    assert sums["by_spine"][ACS][column]["weighted_total"] == pytest.approx(expected)
    assert sums["by_spine"][ACS][column]["nonzero_rows"] == 3
    assert sums["by_spine"][ACS][column]["missing_rows"] == 0
    assert sums["by_spine"][ASEC][column]["weighted_total"] == pytest.approx(7_450.0)

    # Each side stands without the other's column, and the receipt names it.
    for absent, donor_total, acs_total in (
        ("RNT_VAL", 1_950.0, expected),
        ("rental_income", 7_450.0, 1_000.0),
    ):
        short = {**tables, "person": person.drop(columns=absent)}
        sums = _receipts(short)["survey_answers"]["donor_component_sums"]
        assert absent in sums["absent_components"][column]
        for spine, total in ((ASEC, donor_total), (ACS, acs_total)):
            assert sums["by_spine"][spine][column]["weighted_total"] == pytest.approx(
                total
            )


def test_tax_unit_structure_by_role_status_filing_and_relationship() -> None:
    block = _receipts()["tax_unit_structure"]

    assert block["absent"] == []
    donor = block["by_spine"][ASEC]
    assert donor["person_rows"] == 6
    assert donor["households"] == 3
    assert donor["persons"] == pytest.approx(110.0)
    assert donor["tax_unit_rows"] == 4
    assert donor["tax_units"] == pytest.approx(90.0)
    assert donor["tax_units_per_person"] == pytest.approx(90 / 110)
    assert donor["dependents_per_tax_unit"] == pytest.approx(10 / 90)
    assert donor["persons_by_role"] == {
        "HEAD": {"rows": 4, "weighted": 90.0},
        "SPOUSE": {"rows": 1, "weighted": 10.0},
        "DEPENDENT": {"rows": 1, "weighted": 10.0},
    }
    assert donor["tax_units_by_filing_status"]["JOINT"] == {"rows": 1, "weighted": 10.0}
    assert donor["tax_units_by_filing_status"]["SINGLE"] == {
        "rows": 3,
        "weighted": 80.0,
    }
    assert donor["tax_units_by_voluntary_filing"] == {
        "true": {"rows": 2, "weighted": 40.0},
        "false": {"rows": 1, "weighted": 20.0},
        "missing": {"rows": 1, "weighted": 30.0},
    }
    relationship = donor["persons_by_relationship"]
    assert relationship["head"]["weighted"] == pytest.approx(60.0)
    assert relationship["spouse"]["weighted_by_role"]["SPOUSE"] == 10.0
    assert relationship["child_of_head_0_to_18"]["weighted_by_role"] == {
        "HEAD": 0.0,
        "SPOUSE": 0.0,
        "DEPENDENT": 10.0,
    }
    # The 22-year-old child of the head files on their own.
    assert relationship["child_of_head_19_to_23"]["weighted_by_role"]["HEAD"] == 30.0

    acs = block["by_spine"][ACS]
    assert acs["tax_unit_rows"] == 4
    assert acs["tax_units"] == pytest.approx(210.0)
    assert acs["persons_by_relationship"]["partner_or_roommate"] == {
        "rows": 1,
        "households": 1,
        "weighted": 60.0,
        "weighted_by_role": {"HEAD": 60.0, "SPOUSE": 0.0, "DEPENDENT": 0.0},
    }
    by_state = block["by_state_and_spine"]["36"][ACS]
    assert by_state["persons"] == pytest.approx(170.0)
    assert by_state["tax_units"] == pytest.approx(170.0)


def test_people_without_an_ssn_by_spine_and_state() -> None:
    block = _receipts()["people_without_ssn"]

    assert block["present"] is True
    assert block["by_spine"][ASEC] == {
        "rows": 1,
        "households": 1,
        "weighted": 20.0,
        "weighted_share": pytest.approx(20 / 110),
        "missing_rows": 0,
    }
    assert block["by_spine"][ACS]["weighted_share"] == pytest.approx(0.2)
    assert block["by_spine"][ACS]["missing_rows"] == 1
    assert block["by_state_and_spine"]["36"][ACS]["weighted_share"] == pytest.approx(
        50 / 170
    )


def test_top_coded_incomes_count_shared_state_maxima_on_acs_rows_only() -> None:
    block = _receipts()["top_coded_incomes"]

    assert "detection rule" in block["rule"]
    assert block["absent"] == ["SEMP", "RETP", "SSP"]
    wages = block["national"]["WAGP"]
    assert wages == {
        "rows": 2,
        "households": 2,
        "weighted": 110.0,
        "weighted_share_of_positive": pytest.approx(110 / 210),
        "states_with_a_shared_top_value": 1,
    }
    # State 06's highest wage rests on one person: no one is counted.
    assert block["by_state"]["06"]["WAGP"]["rows"] == 0
    assert block["by_state"]["36"]["WAGP"]["weighted_share_of_positive"] == (
        pytest.approx(110 / 170)
    )
    assert block["national"]["INTP"]["rows"] == 0


def test_districts_give_kish_ess_over_rows_and_source_households() -> None:
    block = _receipts()["districts"]

    assert block["present"] is True
    assert block["source_id_column"] == "household_source_id"
    assert block["source_household_ids"] is True
    lines = {
        (line["congressional_district_geoid"], line["spine"]): line
        for line in block["lines"]
    }
    assert list(lines) == [
        ("0601", ACS),
        ("0601", ASEC),
        ("3601", ACS),
        ("3601", ASEC),
        ("3602", ACS),
    ]
    clones = lines[("0601", ASEC)]
    # Two clones (weights 10 and 20) of one donor source household.
    assert clones["households"] == 2
    assert clones["weight"] == pytest.approx(30.0)
    assert clones["kish_ess_rows"] == pytest.approx(900 / 500)
    assert clones["source_households"] == 1
    assert clones["kish_ess_source_households"] == pytest.approx(1.0)
    assert clones["district_weight_share"] == pytest.approx(30 / 70)
    # An ACS household whose own ID repeats the donor's source ID stays on
    # its spine's line.
    assert lines[("0601", ACS)]["households"] == 1
    assert lines[("0601", ACS)]["source_households"] == 1
    assert lines[("3602", ACS)]["source_households"] == 1
    assert lines[("3602", ACS)]["district_weight_share"] == 1.0


def test_households_without_a_source_id_count_as_their_own_source() -> None:
    tables = _tables()
    # The two donor clones of district 0601 lose their source ID: they no
    # longer group, so the ESS over sources is the ESS over rows.
    tables["household"]["household_source_id"] = pd.array(
        [None, None, 3, 1, 5, 6], dtype="Int64"
    )

    lines = {
        (line["congressional_district_geoid"], line["spine"]): line
        for line in _receipts(tables)["districts"]["lines"]
    }

    clones = lines[("0601", ASEC)]
    assert clones["source_households"] == 2
    assert clones["kish_ess_source_households"] == pytest.approx(
        clones["kish_ess_rows"]
    )
    assert lines[("0601", ACS)]["source_households"] == 1


def test_absent_optional_columns_are_recorded_not_refused() -> None:
    tables = _tables()
    tables["person"] = tables["person"].drop(
        columns=["A_EXPRRP", "ssn_card_type", "WAGP", "INTP", "rental_income"]
    )
    tables["tax_unit"] = tables["tax_unit"].drop(
        columns=["filing_status_input", "would_file_taxes_voluntarily"]
    )
    tables["household"] = tables["household"].drop(
        columns=["congressional_district_geoid", "household_source_id"]
    )

    receipts = _receipts(tables)

    assert "rental_income" in receipts["transferred_inputs"]["absent"]
    assert receipts["tax_unit_structure"]["absent"] == [
        "filing_status_input",
        "would_file_taxes_voluntarily",
        "A_EXPRRP",
    ]
    donor = receipts["tax_unit_structure"]["by_spine"][ASEC]
    assert "persons_by_relationship" not in donor
    assert "tax_units_by_filing_status" not in donor
    assert receipts["people_without_ssn"] == {
        "column": "ssn_card_type",
        "value": "NONE",
        "present": False,
    }
    assert receipts["top_coded_incomes"]["national"] == {}
    assert receipts["districts"]["present"] is False
    json.dumps(receipts, allow_nan=False)


def test_districts_without_source_ids_still_give_the_row_ess() -> None:
    tables = _tables()
    tables["household"] = tables["household"].drop(columns=["household_source_id"])

    block = _receipts(tables)["districts"]

    assert block["source_id_column"] == "household_source_id"
    assert block["source_household_ids"] is False
    line = block["lines"][1]
    assert line["kish_ess_rows"] == pytest.approx(1.8)
    assert line["source_households"] is None
    assert line["kish_ess_source_households"] is None


def test_receipts_are_strict_json_and_do_not_depend_on_row_order() -> None:
    tables = _tables()
    receipts = _receipts(tables)
    rendered = json.dumps(receipts, allow_nan=False, sort_keys=True)

    order = np.random.default_rng(7).permutation(len(tables["household"]))
    shuffled = {
        "person": tables["person"].sample(frac=1.0, random_state=3),
        "tax_unit": tables["tax_unit"].sample(frac=1.0, random_state=5),
        "household": tables["household"].iloc[order],
    }

    again = json.dumps(
        _receipts(shuffled, _WEIGHTS[order]), allow_nan=False, sort_keys=True
    )
    assert again == rendered


def test_the_tables_are_read_not_changed() -> None:
    tables = _tables()
    before = {entity: table.copy() for entity, table in tables.items()}

    _receipts(tables)

    for entity, table in tables.items():
        pd.testing.assert_frame_equal(table, before[entity])


@pytest.mark.parametrize(
    ("entity", "column", "match"),
    [
        ("person", "person_tax_unit_id", "person_tax_unit_id"),
        ("person", "person_spine", "person spine tag"),
        ("household", "state_fips", "state_fips"),
        ("tax_unit", "tax_unit_id", "tax_unit_id"),
    ],
)
def test_required_columns_are_refused_by_name(entity, column, match) -> None:
    tables = _tables()
    tables[entity] = tables[entity].drop(columns=[column])

    with pytest.raises(ValueError, match=match):
        _receipts(tables)


def test_unknown_households_and_bad_weights_are_refused() -> None:
    tables = _tables()
    tables["person"].loc[0, "person_household_id"] = 99
    with pytest.raises(ValueError, match="1 person row"):
        _receipts(tables)

    with pytest.raises(ValueError, match="finite, non-negative"):
        _receipts(weights=np.asarray([10.0, -1.0, 30.0, 40.0, 50.0, 60.0]))
    with pytest.raises(ValueError, match="one weight per household"):
        _receipts(weights=_WEIGHTS[:5])


def test_the_reader_asks_for_every_input_and_the_spine_tag() -> None:
    columns = acs_local_start_receipt_columns()

    assert set(ACS_LOCAL_START_RECEIPT_INPUTS) <= set(columns["person"])
    assert "person_spine" in columns["person"]
    assert "traditional_401k_contributions_desired" in columns["person"]
    assert "would_file_taxes_voluntarily" in columns["tax_unit"]
    assert columns["household"] == (
        "household_id",
        "state_fips",
        "congressional_district_geoid",
        "household_source_id",
    )


def _load_reader_tool():
    path = _TEST_PATHS.repository / "tools" / "us_acs_staging_start_receipts.py"
    spec = importlib.util.spec_from_file_location("us_acs_staging_start_receipts", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_reader_tool_computes_the_same_receipts_from_a_staging_h5(
    tmp_path: Path,
) -> None:
    tool = _load_reader_tool()
    tables = _tables()
    # The staging's fixed-format tables, with the weights as a household
    # column, as the staging writer stores them.
    staging = tmp_path / "staging.h5"
    with pd.HDFStore(staging, mode="w") as store:
        for entity, table in tables.items():
            stored = table.copy()
            if entity == "household":
                stored["household_weight"] = _WEIGHTS
            stored["unread_column"] = 1.0
            put_frame_table(store, entity, stored, preferred_format="fixed")
    out = tmp_path / "receipts" / "start.json"

    assert tool.main(["--staging-h5", str(staging), "--out", str(out)]) == 0

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written.pop("staging_h5") == str(staging)
    assert written.pop("staging_h5_bytes") == staging.stat().st_size
    expected = json.loads(json.dumps(_receipts(tables), allow_nan=False))
    assert written == expected


def test_reader_tool_refuses_a_file_without_household_weights(
    tmp_path: Path,
) -> None:
    tool = _load_reader_tool()
    staging = tmp_path / "not_staging.h5"
    with pd.HDFStore(staging, mode="w") as store:
        for entity, table in _tables().items():
            put_frame_table(store, entity, table, preferred_format="fixed")

    with pytest.raises(ValueError, match="not a staging H5"):
        tool.staging_start_receipts(staging)
