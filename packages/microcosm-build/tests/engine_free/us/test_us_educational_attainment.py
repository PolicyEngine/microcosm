"""The auxiliary CPS educational-attainment column and its S1501 targets (#297)."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import educational_attainment as ea
from microcosm.build.us_runtime.fiscal_targets import (
    US_EDUCATIONAL_ATTAINMENT_TARGET_ROLE,
    compile_us_fiscal_target_registry,
    require_complete_us_s1501_attainment_cells,
)
from microcosm.build.us_runtime.spm_role_source import AsecSpmRoleSource
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.units import US_SCHEMA
from test_support.microcosm_build.us_declared_thresholds import at_declared_thresholds
from test_support.microcosm_build.us_fiscal_targets import (
    _dynamic_ledger_fact,
    packaged_reference_facts,
)
from test_support.microcosm_build.us_stored_input_register import (
    _load_builder_module,
)

# The battery calls the gate at the thresholds us/checks.json declares.
_attainment_gate = at_declared_thresholds(
    ea.us_cps_educational_attainment_signal_gate,
    "us_national_cps_educational_attainment",
)

# ---------------------------------------------------------------------------
# Code maps, checked against the Census dictionaries
# ---------------------------------------------------------------------------


def test_a_hga_map_covers_exactly_the_census_codes():
    """ASEC 2023-2026 data dictionaries, Item 18h: 0 (Children) and 31-46."""

    assert set(ea.ASEC_A_HGA_ATTAINMENT_CLASSES) == {0, *range(31, 47)}
    expected = {
        ea.NOT_IN_UNIVERSE: [0],
        ea.LESS_THAN_9TH_GRADE: [31, 32, 33, 34],
        ea.GRADE_9_TO_12_NO_DIPLOMA: [35, 36, 37, 38],
        ea.HIGH_SCHOOL_GRADUATE: [39],
        ea.SOME_COLLEGE_NO_DEGREE: [40],
        ea.ASSOCIATES_DEGREE: [41, 42],
        ea.BACHELORS_DEGREE: [43],
        ea.GRADUATE_OR_PROFESSIONAL_DEGREE: [44, 45, 46],
    }
    for label, codes in expected.items():
        assert [
            code
            for code, mapped in ea.ASEC_A_HGA_ATTAINMENT_CLASSES.items()
            if mapped == label
        ] == codes


def test_schl_map_covers_exactly_the_pums_codes():
    """2024 ACS PUMS data dictionary, SCHL: 01-24, blank under age 3."""

    assert set(ea.ACS_SCHL_ATTAINMENT_CLASSES) == set(range(1, 25))
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[11] == ea.LESS_THAN_9TH_GRADE
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[15] == ea.GRADE_9_TO_12_NO_DIPLOMA
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[17] == ea.HIGH_SCHOOL_GRADUATE
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[19] == ea.SOME_COLLEGE_NO_DEGREE
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[20] == ea.ASSOCIATES_DEGREE
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[21] == ea.BACHELORS_DEGREE
    assert ea.ACS_SCHL_ATTAINMENT_CLASSES[23] == ea.GRADUATE_OR_PROFESSIONAL_DEGREE
    assert set(ea.ACS_SCHL_ATTAINMENT_CLASSES.values()) == set(
        ea.US_EDUCATIONAL_ATTAINMENT_CLASSES
    )


def test_both_sources_map_onto_the_same_classes():
    a_hga = set(ea.ASEC_A_HGA_ATTAINMENT_CLASSES.values())
    assert a_hga == set(ea.US_EDUCATIONAL_ATTAINMENT_VALUES)
    assert set(ea.ACS_SCHL_ATTAINMENT_CLASSES.values()) | {ea.NOT_IN_UNIVERSE} == a_hga


def test_a_hga_refuses_codes_the_dictionary_does_not_list():
    assert list(ea.attainment_from_a_hga([0, 39, 42, 46])) == [
        ea.NOT_IN_UNIVERSE,
        ea.HIGH_SCHOOL_GRADUATE,
        ea.ASSOCIATES_DEGREE,
        ea.GRADUATE_OR_PROFESSIONAL_DEGREE,
    ]
    for bad in ([30], [47], [-1], [np.nan], [39.5]):
        with pytest.raises(ea.EducationalAttainmentError):
            ea.attainment_from_a_hga(bad)


def test_schl_puts_everyone_under_15_out_of_universe():
    classes = ea.attainment_from_schl(["", "03", "16", "21", "13"], [2, 5, 30, 40, 14])
    assert list(classes) == [
        ea.NOT_IN_UNIVERSE,
        ea.NOT_IN_UNIVERSE,
        ea.HIGH_SCHOOL_GRADUATE,
        ea.BACHELORS_DEGREE,
        ea.NOT_IN_UNIVERSE,
    ]
    with pytest.raises(ea.EducationalAttainmentError, match="blank"):
        ea.attainment_from_schl([""], [3])
    with pytest.raises(ea.EducationalAttainmentError):
        ea.attainment_from_schl(["25"], [40])


def test_the_six_requested_classes_and_the_roi_classes():
    assert sorted(set(ea.US_EDUCATIONAL_ATTAINMENT_SIX_CLASSES.values())) == sorted(
        {
            "less_than_high_school",
            ea.HIGH_SCHOOL_GRADUATE,
            ea.SOME_COLLEGE_NO_DEGREE,
            ea.ASSOCIATES_DEGREE,
            ea.BACHELORS_DEGREE,
            ea.GRADUATE_OR_PROFESSIONAL_DEGREE,
            ea.NOT_IN_UNIVERSE,
        }
    )
    assert dict(ea.US_DEGREE_ROI_CLASSES) == {
        "baseline": ea.HIGH_SCHOOL_GRADUATE,
        "two_year_degree": ea.ASSOCIATES_DEGREE,
        "four_year_degree": ea.BACHELORS_DEGREE,
    }


def test_s1501_categories_partition_the_classes_in_each_universe():
    categories = ea.S1501_ATTAINMENT_CATEGORY_CLASSES
    over_25 = [categories[label] for label in ea.US_EDUCATIONAL_ATTAINMENT_CLASSES]
    assert all(len(classes) == 1 for classes in over_25)
    under_25 = [
        categories["less_than_high_school_graduate"],
        categories[ea.HIGH_SCHOOL_GRADUATE],
        categories["some_college_or_associates_degree"],
        categories["bachelors_degree_or_higher"],
    ]
    for universe in (over_25, under_25):
        union = set().union(*universe)
        assert union == set(ea.US_EDUCATIONAL_ATTAINMENT_CLASSES)
        assert sum(len(classes) for classes in universe) == len(union)


# ---------------------------------------------------------------------------
# The exact Census join
# ---------------------------------------------------------------------------


def _peridnum(index: int) -> str:
    return f"{index:022d}"


def _member(year: int) -> pd.DataFrame:
    """One synthetic Census person member: three people in one household."""

    return pd.DataFrame(
        {
            "PERIDNUM": [_peridnum(year * 10 + line) for line in (1, 2, 3)],
            "PH_SEQ": [7, 7, 7],
            "P_SEQ": [1, 2, 3],
            "A_LINENO": [1, 2, 3],
            "A_AGE": [44, 41, 9],
            "A_HGA": [43, 41, 0],
        }
    )


def _pin(path, year: int, rows: int) -> AsecSpmRoleSource:
    data = path.read_bytes()
    return AsecSpmRoleSource(
        income_year=year,
        survey_year=year + 1,
        csv_sha256=hashlib.sha256(data).hexdigest(),
        csv_size_bytes=len(data),
        persons=rows,
        units=1,
        official_archive_url="https://example.org/asec.zip",
        archive_sha256="0" * 64,
        member=f"pppub{str(year + 1)[2:]}.csv",
    )


def _write_member(tmp_path, year: int, member: pd.DataFrame | None = None):
    member = _member(year) if member is None else member
    path = tmp_path / f"pppub{str(year + 1)[2:]}.csv"
    member.to_csv(path, index=False)
    return path, _pin(path, year, len(member))


def _sources(tmp_path, years=(2023, 2024)) -> pd.DataFrame:
    paths, pins = {}, {}
    for year in years:
        paths[year], pins[year] = _write_member(tmp_path, year)
    return ea.load_asec_attainment_sources(years, paths, pins=pins)


def _person(year: int, *, clone: bool = True) -> pd.DataFrame:
    """The member's people as a pooled frame stores them, plus a PUF clone."""

    rows = pd.DataFrame(
        {
            "source_year": year,
            "PERIDNUM": [_peridnum(year * 10 + line) for line in (1, 2, 3)],
            # Pooling globalizes PH_SEQ; source_household_id keeps Census's.
            "PH_SEQ": [900, 900, 900],
            "source_household_id": [7, 7, 7],
            "P_SEQ": [1, 2, 3],
            "A_LINENO": [1, 2, 3],
            "A_AGE": [44, 41, 9],
            "age": [44.0, 41.0, 9.0],
        }
    )
    if clone:
        rows = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    return rows


def test_every_person_takes_its_own_members_code(tmp_path):
    sources = _sources(tmp_path)
    person = pd.concat([_person(2023), _person(2024, clone=False)], ignore_index=True)

    a_hga, classes, record = ea.derive_cps_educational_attainment(person, sources)

    assert a_hga.tolist() == [43, 41, 0, 43, 43, 41, 0]
    assert classes.tolist() == [
        ea.BACHELORS_DEGREE,
        ea.ASSOCIATES_DEGREE,
        ea.NOT_IN_UNIVERSE,
        ea.BACHELORS_DEGREE,
        ea.BACHELORS_DEGREE,
        ea.ASSOCIATES_DEGREE,
        ea.NOT_IN_UNIVERSE,
    ]
    assert record["column_role"] == "auxiliary"
    assert record["joined_persons_by_income_year"] == {"2023": 4, "2024": 3}
    assert set(record["identity_columns_verified"]) == {
        "source_household_id",
        "P_SEQ",
        "A_LINENO",
        "A_AGE",
    }
    assert record["sources"]["2023"]["a_hga_counts"]["43"] == 1


def test_the_join_refuses_a_person_whose_identity_disagrees(tmp_path):
    sources = _sources(tmp_path)
    person = _person(2023)
    person.loc[1, "A_LINENO"] = 5
    with pytest.raises(ea.EducationalAttainmentError, match="A_LINENO"):
        ea.derive_cps_educational_attainment(person, sources)
    person = _person(2023)
    person.loc[0, "source_household_id"] = 8
    with pytest.raises(ea.EducationalAttainmentError, match="source_household_id"):
        ea.derive_cps_educational_attainment(person, sources)


def test_the_join_checks_raw_ph_seq_on_an_unpooled_table(tmp_path):
    sources = _sources(tmp_path)
    person = _person(2023).drop(columns="source_household_id")
    with pytest.raises(ea.EducationalAttainmentError, match="PH_SEQ"):
        ea.derive_cps_educational_attainment(person, sources)
    person["PH_SEQ"] = 7
    ea.derive_cps_educational_attainment(person, sources)


def test_the_join_refuses_acs_rows_unknown_keys_and_uncovered_years(tmp_path):
    sources = _sources(tmp_path)
    acs = _person(2023)
    acs.loc[2, "PERIDNUM"] = None
    with pytest.raises(ea.EducationalAttainmentError, match="SCHL"):
        ea.derive_cps_educational_attainment(acs, sources)
    unknown = _person(2023)
    unknown.loc[2, "PERIDNUM"] = _peridnum(1)
    with pytest.raises(ea.EducationalAttainmentError, match="no row"):
        ea.derive_cps_educational_attainment(unknown, sources)
    with pytest.raises(ea.EducationalAttainmentError, match="2022"):
        ea.derive_cps_educational_attainment(_person(2022), sources)


def test_the_loader_refuses_a_member_off_its_pin_or_universe(tmp_path):
    path, pin = _write_member(tmp_path, 2023)
    short = dataclasses.replace(pin, persons=4)
    with pytest.raises(ea.EducationalAttainmentError, match="persons"):
        ea.load_asec_attainment_sources([2023], {2023: path}, pins={2023: short})
    stale = dataclasses.replace(pin, csv_sha256="1" * 64)
    with pytest.raises(ea.EducationalAttainmentError):
        ea.load_asec_attainment_sources([2023], {2023: path}, pins={2023: stale})

    adult_zero = _member(2023)
    adult_zero.loc[1, "A_HGA"] = 0
    path, pin = _write_member(tmp_path, 2023, adult_zero)
    with pytest.raises(ea.EducationalAttainmentError, match="15 and over"):
        ea.load_asec_attainment_sources([2023], {2023: path}, pins={2023: pin})

    unlisted = _member(2023)
    unlisted.loc[0, "A_HGA"] = 47
    path, pin = _write_member(tmp_path, 2023, unlisted)
    with pytest.raises(ea.EducationalAttainmentError, match="reviewed Census"):
        ea.load_asec_attainment_sources([2023], {2023: path}, pins={2023: pin})
    with pytest.raises(ea.EducationalAttainmentError, match="income year 2031"):
        ea.load_asec_attainment_sources([2031])


# ---------------------------------------------------------------------------
# The frame stage and its gate
# ---------------------------------------------------------------------------


def _frame(person: pd.DataFrame, weights=None) -> Frame:
    n = len(person)
    ids = np.arange(1, n + 1, dtype=np.int64)
    person = person.copy()
    person["person_id"] = ids
    person["person_household_id"] = ids
    for entity, factor in (
        ("tax_unit", 10),
        ("spm_unit", 100),
        ("family", 1_000),
        ("marital_unit", 10_000),
    ):
        person[f"person_{entity}_id"] = ids * factor
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {"household_id": ids, "state_fips": np.full(n, 6, dtype=np.int64)}
        ),
        **{
            entity: pd.DataFrame({f"{entity}_id": ids * factor})
            for entity, factor in (
                ("tax_unit", 10),
                ("spm_unit", 100),
                ("family", 1_000),
                ("marital_unit", 10_000),
            )
        },
    }
    household_weights = (
        np.full(n, 1_000.0) if weights is None else np.asarray(weights, dtype=float)
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(household_weights, WeightKind.CALIBRATED)},
    )


def _realistic_person() -> pd.DataFrame:
    """Ten adults 25+ in the national mix: one below a diploma, four BA+."""

    codes = [37, 39, 39, 40, 41, 43, 43, 44, 46, 39]
    return pd.DataFrame(
        {
            "source_year": 2023,
            "PERIDNUM": [_peridnum(500 + index) for index in range(10)],
            "source_household_id": 5,
            "P_SEQ": range(1, 11),
            "A_LINENO": range(1, 11),
            "A_AGE": 40,
            "age": 40.0,
            "A_HGA": codes,
        }
    )


def _realistic_sources(tmp_path, person: pd.DataFrame) -> pd.DataFrame:
    member = person.drop(columns=["source_year", "age", "source_household_id"])
    member.insert(1, "PH_SEQ", 5)
    path, pin = _write_member(tmp_path, 2023, member)
    return ea.load_asec_attainment_sources([2023], {2023: path}, pins={2023: pin})


def test_the_stage_appends_both_columns_and_passes_its_gate(tmp_path):
    person = _realistic_person()
    sources = _realistic_sources(tmp_path, person)
    frame = _frame(person.drop(columns="A_HGA"))

    staged, record = ea.with_us_cps_educational_attainment(frame, sources=sources)

    out = staged.table("person")
    assert out["A_HGA"].tolist() == person["A_HGA"].tolist()
    assert out[ea.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN].tolist()[:2] == [
        ea.GRADE_9_TO_12_NO_DIPLOMA,
        ea.HIGH_SCHOOL_GRADUATE,
    ]
    assert record["columns_added"] == ["A_HGA", ea.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN]
    gate = _attainment_gate(staged)
    assert gate.passed, gate.failures
    assert gate.details["bachelors_or_higher_share_25_plus"] == pytest.approx(0.4)
    assert gate.details["less_than_high_school_share_25_plus"] == pytest.approx(0.1)


def test_the_stage_never_overwrites_a_differing_column(tmp_path):
    person = _realistic_person()
    sources = _realistic_sources(tmp_path, person)
    carried = person.copy()
    staged, record = ea.with_us_cps_educational_attainment(
        _frame(carried), sources=sources
    )
    assert record["columns_verified_equal"] == ["A_HGA"]
    carried.loc[0, "A_HGA"] = 39
    with pytest.raises(ea.EducationalAttainmentError, match="never overwritten"):
        ea.with_us_cps_educational_attainment(_frame(carried), sources=sources)


def _pointer_sources(tmp_path, pointers=(2, 1, -1)) -> pd.DataFrame:
    """The 2023 member, read with the partner pointer."""

    member = _member(2023).assign(PECOHAB=pointers)
    path, pin = _write_member(tmp_path, 2023, member)
    return ea.load_asec_attainment_sources(
        [2023], {2023: path}, pins={2023: pin}, partner_pointer=True
    )


def _staged(person: pd.DataFrame, sources: pd.DataFrame):
    frame, record = ea.with_us_cps_educational_attainment(
        _frame(person), sources=sources
    )
    return frame.table("person"), record


def test_the_stage_fills_blank_partner_pointers(tmp_path):
    sources = _pointer_sources(tmp_path)
    assert sources["PECOHAB"].tolist() == [2, 1, -1]
    # Three people and a clone of the first; one value is there already.
    person = _person(2023).assign(PECOHAB=[np.nan, 1.0, np.nan, np.nan])
    out, record = _staged(person, sources)
    assert out["PECOHAB"].tolist() == [2, 1, -1, 2]
    assert record["partner_pointer"] == {"2023": {"rows_filled": 3, "rows_compared": 1}}
    assert "PECOHAB" not in record["columns_added"]

    # A table without the column gets it.
    out, record = _staged(_person(2023), sources)
    assert out["PECOHAB"].tolist() == [2, 1, -1, 2]
    assert record["partner_pointer"] == {"2023": {"rows_filled": 4, "rows_compared": 0}}
    assert "PECOHAB" in record["columns_added"]


def test_the_stage_refuses_a_partner_pointer_that_differs(tmp_path):
    sources = _pointer_sources(tmp_path)
    equal = _person(2023).assign(PECOHAB=[2.0, 1.0, -1.0, 2.0])
    out, record = _staged(equal, sources)
    pd.testing.assert_series_equal(out["PECOHAB"], equal["PECOHAB"])
    assert record["partner_pointer"] == {"2023": {"rows_filled": 0, "rows_compared": 4}}

    # The table says nobody, the Census line 2.
    nobody = _person(2023).assign(PECOHAB=[0.0, 1.0, -1.0, 2.0])
    with pytest.raises(ea.EducationalAttainmentError, match=r"PECOHAB.*\{'2023': 1\}"):
        _staged(nobody, sources)


def test_sources_without_the_pointer_leave_the_column_alone(tmp_path):
    blank = _person(2023).assign(PECOHAB=np.nan)
    out, record = _staged(blank, _sources(tmp_path, (2023,)))
    assert out["PECOHAB"].isna().all()
    assert "partner_pointer" not in record
    out, _ = _staged(_person(2023), _sources(tmp_path, (2023,)))
    assert "PECOHAB" not in out


def test_the_loader_refuses_a_broken_partner_pointer(tmp_path):
    for broken in ([2, None, -1], [2, "x", -1], [2, 1.5, -1]):
        with pytest.raises(ea.EducationalAttainmentError, match="PECOHAB"):
            _pointer_sources(tmp_path, broken)


def test_the_gate_refuses_an_implausible_mix(tmp_path):
    person = _realistic_person()
    person["A_HGA"] = 43
    sources = _realistic_sources(tmp_path, person)
    staged, _ = ea.with_us_cps_educational_attainment(
        _frame(person.drop(columns="A_HGA")), sources=sources
    )
    gate = _attainment_gate(staged)
    assert not gate.passed
    assert any("bachelors_or_higher" in failure for failure in gate.failures)


# ---------------------------------------------------------------------------
# The S1501 compile path
# ---------------------------------------------------------------------------


def _s1501_fact(
    *,
    category: str,
    value: float,
    universe: str = "25_plus",
    fips: str = "06",
    age_constraints: list[dict[str, object]] | None = None,
    year: int = 2024,
    geography_fips: str | None = None,
    record_kind: str | None = None,
    attainment_constraint: bool | None = None,
    groupby_value_id: str | None = None,
) -> dict[str, object]:
    """One S1501 consumer fact, shaped as the Chronicle package writes it.

    The overrides build the shapes the binder must refuse: a geography naming
    another state than the record set, a row without an attainment constraint
    that is not the total, or a total row's record kind on a detail row.
    """
    record_set_id = f"census_acs.acs1_{year}.s1501.state_attainment_{universe}.{fips}"
    if age_constraints is None:
        age_constraints = (
            [{"variable": "age", "operator": ">=", "value": 25, "role": "filter"}]
            if universe == "25_plus"
            else [
                {"variable": "age", "operator": ">=", "value": 18, "role": "filter"},
                {"variable": "age", "operator": "<", "value": 25, "role": "filter"},
            ]
        )
    constraints = list(age_constraints)
    if attainment_constraint is None:
        attainment_constraint = category != "all"
    if attainment_constraint:
        constraints.insert(
            0,
            {
                "variable": "educational_attainment",
                "operator": "==",
                "value": category,
                "role": "filter",
            },
        )
    fact = _dynamic_ledger_fact(
        source_record_id=f"{record_set_id}.{category}.population",
        source_name="census_acs",
        measure_id="population",
        value=value,
        period_value=year,
        geography_level="state",
        geography_id=f"0400000US{geography_fips or fips}",
        groupby_dimension="educational_attainment",
        groupby_value_id=groupby_value_id or category,
        layout_record_set_id=record_set_id,
        universe_constraints=constraints,
    )
    fact["layout"]["table_record_kind"] = record_kind or (
        "total" if category == "all" else "detail"
    )
    # The feed keys each fact's universe on its domain and constraints
    # (chronicle consumer_contract.build_universe_constraint_set_key), so each
    # class's row is a calibration cell of its own (microcosm.build.ledger_cells).
    payload = json.dumps(
        sorted(constraints, key=lambda row: json.dumps(row, sort_keys=True)),
        sort_keys=True,
    )
    fact["universe_constraint_set_key"] = (
        "ledger.universe_constraint_set.v2:"
        + hashlib.sha256(payload.encode()).hexdigest()[:24]
    )
    return fact


def _compile(*facts, attainment_targets=True):
    return compile_us_fiscal_target_registry(
        [*packaged_reference_facts(), *facts],
        allow_unaged_dollar_targets=True,
        attainment_targets=attainment_targets,
    )


def _attainment_specs(registry):
    return [
        spec
        for spec in registry.specs
        if spec.family == ea.US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY
    ]


def test_only_state_25_plus_detail_rows_bind():
    registry = _compile(
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=6_355_683),
        _s1501_fact(category=ea.ASSOCIATES_DEGREE, value=2_200_000),
        _s1501_fact(category="all", value=27_000_000),
        _s1501_fact(
            category="bachelors_degree_or_higher", value=1, universe="18_to_24"
        ),
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=5, fips="72"),
    )
    attainment = [
        spec
        for spec in registry.specs
        if spec.family == ea.US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY
    ]
    assert sorted(spec.value for spec in attainment) == [2_200_000, 6_355_683]
    bachelors = next(spec for spec in attainment if spec.value == 6_355_683)
    metadata = bachelors.metadata
    assert metadata["materializer"] == ea.US_EDUCATIONAL_ATTAINMENT_TARGET_MATERIALIZER
    assert metadata["target_role"] == US_EDUCATIONAL_ATTAINMENT_TARGET_ROLE
    assert metadata["measure_mode"] == "indicator_sum"
    assert metadata["state_fips"] == "06"
    assert metadata["age_lower_bound"] == "25"
    assert metadata["age_upper_bound"] == "inf"
    assert metadata[ea.US_EDUCATIONAL_ATTAINMENT_CLASSES_METADATA_KEY] == (
        ea.BACHELORS_DEGREE
    )
    assert bachelors.name == (
        "census_acs.acs1_2024.s1501.state_attainment_25_plus.06."
        "bachelors_degree.population"
    )
    names = {spec.name for spec in attainment}
    assert {spec.name for spec in registry.specs if "s1501" in spec.name} == names


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"category": "doctorate_only"},
            "not one of the seven 25-and-over classes",
        ),
        (
            {
                "category": ea.BACHELORS_DEGREE,
                "age_constraints": [
                    {"variable": "age", "operator": ">=", "value": 18, "role": "filter"}
                ],
            },
            "not the 25_plus universe",
        ),
        # The geography names New York; the record set names California.
        (
            {"category": ea.BACHELORS_DEGREE, "geography_fips": "36"},
            "names state '36' in its geography",
        ),
        # A detail row that lost its constraint is not a total to skip.
        (
            {"category": ea.BACHELORS_DEGREE, "attainment_constraint": False},
            "is not the universe total row",
        ),
        (
            {"category": "all", "record_kind": "detail"},
            "is not the universe total row",
        ),
        (
            {"category": ea.BACHELORS_DEGREE, "record_kind": "total"},
            "has table_record_kind 'total', not 'detail'",
        ),
        # An 18-to-24 merged category on a 25-and-over row.
        (
            {"category": "bachelors_degree_or_higher"},
            "not one of the seven 25-and-over classes",
        ),
        # A row whose constraint was swapped with another row's: the group-by
        # value still names its own class.
        (
            {"category": ea.ASSOCIATES_DEGREE, "groupby_value_id": ea.BACHELORS_DEGREE},
            "names class 'bachelors_degree' in its group-by value but "
            "'associates_degree' in its educational_attainment constraint",
        ),
    ],
)
def test_a_changed_package_raises_instead_of_binding_wrong(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _compile(_s1501_fact(value=1, **kwargs))


def test_only_a_build_that_runs_the_stage_compiles_the_cells():
    facts = (
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=6_355_683),
        _s1501_fact(category="all", value=27_000_000),
    )
    with_stage = _compile(*facts)
    without_stage = _compile(*facts, attainment_targets=False)
    assert [spec.value for spec in _attainment_specs(with_stage)] == [6_355_683]
    assert _attainment_specs(without_stage) == []
    # Everything else compiles the same either way.
    assert [
        spec.name
        for spec in with_stage.specs
        if spec.family != ea.US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY
    ] == [spec.name for spec in without_stage.specs]


def test_a_build_without_the_flag_never_reads_an_s1501_fact():
    """A malformed S1501 row stops only a build that opts in: without the flag
    the compile and the exclusion receipt skip S1501 facts before building
    their references."""

    from microcosm.build.us_runtime.fiscal_targets import (
        us_fiscal_target_exclusion_receipt,
    )

    malformed = _s1501_fact(category=ea.BACHELORS_DEGREE, value=1, geography_fips="36")
    facts = [*packaged_reference_facts(), malformed]
    off = _compile(malformed, attainment_targets=False)
    assert _attainment_specs(off) == []
    us_fiscal_target_exclusion_receipt(facts)
    with pytest.raises(ValueError, match="names state '36' in its geography"):
        _compile(malformed)
    with pytest.raises(ValueError, match="names state '36' in its geography"):
        us_fiscal_target_exclusion_receipt(facts, attainment_targets=True)


def test_each_cell_binds_one_vintage():
    registry = _compile(
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=2023, year=2023),
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=2024, year=2024),
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=2025, year=2025),
        _s1501_fact(category=ea.ASSOCIATES_DEGREE, value=1, year=2023),
    )
    assert sorted(
        (spec.metadata["educational_attainment_category"], spec.value)
        for spec in _attainment_specs(registry)
    ) == [(ea.ASSOCIATES_DEGREE, 1), (ea.BACHELORS_DEGREE, 2024)]


def _full_s1501_facts():
    return [
        _s1501_fact(category=category, value=1_000 + index, fips=fips)
        for fips in US_STATE_FIPS_TO_POSTAL
        for index, category in enumerate(("all", *ea.US_EDUCATIONAL_ATTAINMENT_CLASSES))
    ]


def test_a_compile_binds_none_or_every_reviewed_cell():
    full = _attainment_specs(_compile(*_full_s1501_facts()))
    assert len(full) == 357 == 51 * 7
    require_complete_us_s1501_attainment_cells(full)
    require_complete_us_s1501_attainment_cells([])
    with pytest.raises(ValueError, match="1 missing"):
        require_complete_us_s1501_attainment_cells(full[1:])
    with pytest.raises(ValueError, match="1 bound more than once"):
        require_complete_us_s1501_attainment_cells([*full, full[0]])
    # One compiled cell is not enough, though the parity family is present.
    with pytest.raises(ValueError, match="356 missing"):
        require_complete_us_s1501_attainment_cells(full[:1])
    stray = SimpleNamespace(
        family=ea.US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY,
        metadata={
            "state_fips": "72",
            "educational_attainment_category": ea.BACHELORS_DEGREE,
        },
    )
    with pytest.raises(ValueError, match="1 unreviewed"):
        require_complete_us_s1501_attainment_cells([*full, stray])


def test_zero_cells_pass_only_when_the_facts_carry_no_s1501():
    """A feed without S1501 facts compiles none, which passes; zero cells from
    facts that carry a reviewed state's 25-and-over record set mean the
    binder dropped every row."""

    other = [
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=1, universe="18_to_24"),
        _s1501_fact(category=ea.BACHELORS_DEGREE, value=1, fips="72"),
    ]
    require_complete_us_s1501_attainment_cells([], packaged_reference_facts())
    require_complete_us_s1501_attainment_cells([], other)
    with pytest.raises(ValueError, match="bound no attainment cell"):
        require_complete_us_s1501_attainment_cells(
            [], [*other, _s1501_fact(category=ea.BACHELORS_DEGREE, value=1)]
        )


def test_the_tool_checks_the_cells_of_every_attainment_compile(builder):
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(builder._main))
    (compile_call,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == "compile_us_fiscal_target_registry"
    ]
    keywords = {kw.arg: ast.unparse(kw.value) for kw in compile_call.keywords}
    assert keywords["attainment_targets"] == "args.cps_educational_attainment"
    (check,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "args.cps_educational_attainment"
        and "require_complete_us_s1501_attainment_cells" in ast.unparse(node)
    ]
    assert ast.unparse(check.body[0]) == (
        "require_complete_us_s1501_attainment_cells(target_registry.specs, "
        "ledger_artifact.facts)"
    )
    # The exclusion receipt replays the compile's opt-in.
    (receipt_call,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == "us_fiscal_target_exclusion_receipt"
    ]
    receipt_keywords = {kw.arg: ast.unparse(kw.value) for kw in receipt_call.keywords}
    assert receipt_keywords["attainment_targets"] == "args.cps_educational_attainment"
    # The parity contract reads neither opt-in family.
    assert builder.US_OPT_IN_TARGET_FAMILIES >= {
        ea.US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY
    }
    registry = _compile(_s1501_fact(category=ea.ASSOCIATES_DEGREE, value=1))
    assert _attainment_specs(builder._without_opt_in_target_families(registry)) == []


# ---------------------------------------------------------------------------
# The release tool's materializer
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


def _attainment_spec():
    registry = _compile(_s1501_fact(category=ea.ASSOCIATES_DEGREE, value=2_200_000))
    return next(
        spec
        for spec in registry.specs
        if spec.family == ea.US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY
    )


def test_the_tool_accepts_the_compiled_age_restatement(builder):
    spec = _attainment_spec()
    assert spec.metadata["ledger_filter_age_lower_bound"] == "25"
    assert builder._unsupported_ledger_filter_metadata([spec]) == {}


def test_the_tool_counts_persons_in_class_band_and_state(builder):
    spec = _attainment_spec()
    person = pd.DataFrame(
        {
            ea.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN: [
                ea.ASSOCIATES_DEGREE,
                ea.ASSOCIATES_DEGREE,
                ea.BACHELORS_DEGREE,
                ea.ASSOCIATES_DEGREE,
            ],
            "age": [30.0, 24.0, 50.0, 60.0],
        }
    )
    frame = _frame(person)
    household = frame.table("household").copy()
    household.loc[3, "state_fips"] = 36
    values = builder._population_attainment_household_values(
        frame=frame,
        household=household,
        age=person["age"].to_numpy(),
        metadata=spec.metadata,
    )
    assert values.tolist() == [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(RuntimeError, match="--cps-educational-attainment"):
        builder._population_attainment_household_values(
            frame=_frame(person.drop(columns=ea.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN)),
            household=household,
            age=person["age"].to_numpy(),
            metadata=spec.metadata,
        )


def _dispatched_household_columns(builder, monkeypatch, frame, specs):
    """Run the tool's base-simulation dispatch with a stand-in engine.

    Only ``age`` is an engine variable here, so every other branch of the
    dispatch computes zeros or skips, and the columns the specs ask for come
    from the materializers the dispatch chooses.
    """

    person = frame.table("person")
    n_tax_units = frame.n("tax_unit")
    person_values = {
        "age": person["age"].to_numpy(dtype=np.float64),
        "rental_income": np.zeros(len(person)),
        "farm_rent_income": np.zeros(len(person)),
    }

    def fake_calculate_array(simulation, variable, *, map_to=None):
        if variable in person_values:
            return person_values[variable]
        if variable == "filing_status":
            return np.asarray(["SINGLE"] * n_tax_units, dtype=object)
        return np.zeros(n_tax_units)

    monkeypatch.setattr(builder, "_calculate_array", fake_calculate_array)
    monkeypatch.setattr(
        builder,
        "_household_values",
        lambda **kwargs: np.zeros(frame.n("household")),
    )
    return builder._base_simulation_household_columns(
        frame,
        tuple(specs),
        simulation=object(),
        system=SimpleNamespace(variables={"age": object()}),
    )


def _materializer_person() -> pd.DataFrame:
    return pd.DataFrame(
        {
            ea.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN: [
                ea.ASSOCIATES_DEGREE,
                ea.ASSOCIATES_DEGREE,
                ea.BACHELORS_DEGREE,
                ea.ASSOCIATES_DEGREE,
            ],
            "age": [30.0, 24.0, 50.0, 60.0],
        }
    )


def test_the_dispatch_materializes_a_compiled_s1501_spec(builder, monkeypatch):
    spec = _attainment_spec()
    frame = _frame(_materializer_person())
    columns = _dispatched_household_columns(builder, monkeypatch, frame, [spec])
    # Persons 25 and over with an associate's degree, in California.
    assert columns[spec.measure].tolist() == [1.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("base", ["ordinary", "carries_the_class"])
def test_a_build_without_the_flag_binds_no_cell_whatever_its_base(
    builder, monkeypatch, tmp_path, base
):
    """Review of #1356: without --cps-educational-attainment an ordinary base
    used to fail at materialization, and a --base-h5 already carrying the class
    skipped the join and the gate and still bound the cells."""

    person = _materializer_person()
    if base == "ordinary":
        person = person.drop(columns=ea.US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN)
    frame = _frame(person)
    args = builder._parse_args(
        ["--ledger-facts", "facts.jsonl", "--out", str(tmp_path / "out")]
    )
    assert args.cps_educational_attainment is False
    # The stage neither joins nor gates: the frame comes back as it was.
    staged = builder._cps_educational_attainment_stage_if_requested(
        frame, args=args, telemetry=None, receipt_path=None
    )
    assert staged is frame
    registry = _compile(
        _s1501_fact(category=ea.ASSOCIATES_DEGREE, value=2_200_000),
        attainment_targets=args.cps_educational_attainment,
    )
    assert _attainment_specs(registry) == []
    # The ordinary base would refuse an S1501 spec; none reaches the dispatch.
    specs = [
        spec
        for spec in registry.specs
        if spec.metadata.get("materializer")
        == ea.US_EDUCATIONAL_ATTAINMENT_TARGET_MATERIALIZER
    ]
    assert specs == []
    columns = _dispatched_household_columns(builder, monkeypatch, frame, specs)
    assert not any("s1501" in name for name in columns)


def test_the_tool_parses_attainment_sources(builder):
    assert builder._asec_attainment_source_paths(["2024=a.zip", "2023=b.csv"]) == {
        2024: Path("a.zip"),
        2023: Path("b.csv"),
    }
    for bad in (["2024"], ["x=a.zip"], ["2024=a", "2024=b"]):
        with pytest.raises(SystemExit):
            builder._asec_attainment_source_paths(bad)
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--cps-educational-attainment",
            "--attainment-asec-source",
            "2024=a.zip",
        ]
    )
    assert args.cps_educational_attainment
    assert args.attainment_asec_source == ["2024=a.zip"]


_BY_ATTAINMENT = "--scf-education-debt-by-attainment"


def _parsed(builder, *flags: str):
    return builder._parse_args(
        ["--ledger-facts", "facts.jsonl", "--out", "release", *flags]
    )


def test_loans_by_attainment_need_both_other_options(builder, capsys):
    assert _parsed(builder).scf_education_debt_by_attainment is False
    both = ("--scf-education-debt", "--cps-educational-attainment")
    assert _parsed(builder, *both).scf_education_debt_by_attainment is False
    assert _parsed(builder, *both, _BY_ATTAINMENT).scf_education_debt_by_attainment
    for given in ((), both[:1], both[1:]):
        with pytest.raises(SystemExit):
            _parsed(builder, *given, _BY_ATTAINMENT)
        message = capsys.readouterr().err.splitlines()[-1]
        assert all(option in message for option in both)


@pytest.mark.parametrize("option", [False, True])
def test_the_attainment_stage_asks_for_the_pointer_with_the_option(
    builder, monkeypatch, option
):
    asked = []

    def load(years, paths, **options):
        asked.append(options)
        return "sources"

    monkeypatch.setattr(builder, "load_asec_attainment_sources", load)
    monkeypatch.setattr(
        builder,
        "with_us_cps_educational_attainment",
        lambda frame, *, sources: (frame, {}),
    )
    monkeypatch.setattr(builder, "_national_check", lambda *args, **options: None)
    builder._with_cps_educational_attainment_stage(
        _frame(_person(2023)),
        args=SimpleNamespace(
            attainment_asec_source=[], scf_education_debt_by_attainment=option
        ),
        telemetry=None,
        receipt_path=None,
    )
    assert asked == [{"partner_pointer": option}]


@pytest.mark.parametrize("option", [False, True])
def test_the_loan_stage_draws_and_writes_by_the_option(
    builder, monkeypatch, tmp_path, option
):
    asked, messages = [], []
    monkeypatch.setattr(
        builder, "load_scf_2025_education_debt_donor", lambda *paths: "donor"
    )
    monkeypatch.setattr(
        builder,
        "with_us_scf_education_debt_inputs",
        lambda frame, **options: asked.append(options["by_attainment"]) or frame,
    )
    monkeypatch.setattr(builder, "_national_check", lambda *args, **options: None)
    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_fit_table",
        lambda frame, **options: {"asked": options},
    )
    path = tmp_path / "fit.json"
    builder._with_scf_education_debt_stage(
        object(),
        args=SimpleNamespace(
            seed=0,
            scf_2025_summary_extract="summary",
            scf_2025_full_extract="full",
            scf_education_debt_by_attainment=option,
        ),
        telemetry=SimpleNamespace(
            stage=lambda name, *, message: messages.append(message)
        ),
        fit_path=path,
    )
    assert asked == [option]
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "weights": "pre_calibration_household_weights",
        "drawn_by_attainment": option,
        "fit": {"asked": {"by_attainment": True} if option else {}},
    }
    assert ("education" in messages[0]) is option
    # The other fit file, at the calibrated weights, is written by _main.
    (call,) = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(builder._main)))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "_write_us_scf_education_debt_fit"
    ]
    assert {kw.arg: ast.unparse(kw.value) for kw in call.keywords}[
        "by_attainment"
    ] == "args.scf_education_debt_by_attainment"


def test_main_joins_education_before_it_draws_the_loans(builder):
    source = inspect.getsource(builder._main)
    education = source.index("_cps_educational_attainment_stage_if_requested(")
    assert education < source.index("_with_scf_education_debt_stage(")


def test_main_s_asec_abbreviation_still_resolves(builder):
    """Review of #1356: on main, --asec abbreviates
    --asec-2023-weeks-unemployed-source, the only option with that prefix;
    the attainment option must not share it."""

    args = builder._parse_args(
        ["--ledger-facts", "facts.jsonl", "--out", "release", "--asec", "w.csv"]
    )
    assert args.asec_2023_weeks_unemployed_source == Path("w.csv")
