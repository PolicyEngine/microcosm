"""Held-out population-structure reporting without a country engine."""

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import population_structure_holdout as holdout_module
from microcosm.build.us_runtime.population_structure_holdout import (
    ACS_2024_B09021_65_PLUS_ADULTS,
    ACS_2024_B09021_65_PLUS_LIVES_ALONE,
    ACS_2024_B12002_65_PLUS,
    ACS_2024_DP02_HOUSEHOLDS,
    ACS_2024_DP02_TOTAL_HOUSEHOLDS,
    SOCIAL_SECURITY_COMPONENTS,
    SSA_SNAPSHOT_2024_12_TABLE_1,
    SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT,
    SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL,
    population_structure_holdout_from_h5,
    population_structure_holdout_payload,
    population_structure_holdout_unavailable,
    write_population_structure_holdout,
)
from tools import report_us_population_structure


def _components(n, **positive):
    values = {name: np.zeros(n) for name in SOCIAL_SECURITY_COMPONENTS}
    for name, array in positive.items():
        values[name] = np.asarray(array, dtype=np.float64)
    return values


def _status(payload, sex, label):
    row = next(
        r for r in payload["marital_status_65_plus"]["by_sex"] if r["sex"] == sex
    )
    return next(s for s in row["statuses"] if s["status"] == label)


def test_acs_counts_reproduce_the_published_shares():
    men, women = ACS_2024_B12002_65_PLUS["male"], ACS_2024_B12002_65_PLUS["female"]
    both = men + women
    assert both.total == 61_245_283
    assert both.shares()["married"] == pytest.approx(0.5616, abs=5e-5)
    assert both.shares()["widowed"] == pytest.approx(0.2019, abs=5e-5)
    assert men.shares()["married"] == pytest.approx(0.6794, abs=5e-5)
    assert women.shares()["widowed"] == pytest.approx(0.2840, abs=5e-5)
    for counts in (men, women, both):
        assert sum(counts.shares().values()) == pytest.approx(1.0)
    assert ACS_2024_B09021_65_PLUS_LIVES_ALONE / ACS_2024_B09021_65_PLUS_ADULTS == (
        pytest.approx(0.2657, abs=5e-5)
    )


def test_ssa_snapshot_constants_add_up():
    table_1 = SSA_SNAPSHOT_2024_12_TABLE_1
    assert table_1["all"].total == 68_055_000
    assert table_1["65_plus"].total == 54_998_000
    assert table_1["under_65"].total == 13_057_000
    assert table_1["65_plus"].total + table_1["under_65"].total == table_1["all"].total
    grouped = sum(
        sum(types.values())
        for types in SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT.values()
    )
    # Table 2 rounds each row to thousands; the rows sum one above the total.
    assert abs(grouped - SSA_SNAPSHOT_2024_12_TABLE_2_TOTAL) <= 1
    assert set(SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT) == set(
        SOCIAL_SECURITY_COMPONENTS
    )
    with pytest.raises(TypeError):
        SSA_SNAPSHOT_2024_12_TABLE_1["new"] = table_1["all"]


def _fixture():
    # Household 1: a married couple 70/68, one with retirement benefits.
    # Household 2: a widow 80 living alone, survivor benefits.
    # Household 3: a divorced man 66 living with his daughter (40), and the
    #   daughter carries an imputed benefit split across all four components.
    # Household 4: a never-married man 30 living alone, no benefits.
    return dict(
        age=np.array([70, 68, 80, 66, 40, 30]),
        is_female=np.array([False, True, True, False, True, False]),
        household_id=np.array([1, 1, 2, 3, 3, 4]),
        marital_unit_id=np.array([10, 10, 20, 30, 31, 40]),
        marital_code=np.array([1, 1, 4, 5, 7, 7]),
        components=_components(
            6,
            social_security_retirement=[20_000, 0, 0, 0, 100, 0],
            social_security_survivors=[0, 0, 15_000, 0, 100, 0],
            social_security_dependents=[0, 0, 0, 0, 100, 0],
            social_security_disability=[0, 0, 0, 0, 100, 0],
        ),
        weights=np.array([2.0, 2.0, 3.0, 5.0, 5.0, 7.0]),
    )


def test_fixture_shares_counts_and_structure(tmp_path):
    payload = population_structure_holdout_payload(
        **_fixture(), period=2024, release_id="fixture"
    )
    assert payload["marital_status_65_plus"]["benchmark"]["married"] == (
        "now married, spouse present or absent (not separated)"
    )
    # People 65+: the couple (2 + 2), the widow (3), the divorced man (5).
    assert _status(payload, "all", "married")["share"] == pytest.approx(4 / 12)
    assert _status(payload, "all", "widowed")["share"] == pytest.approx(3 / 12)
    assert _status(payload, "all", "divorced")["share"] == pytest.approx(5 / 12)
    assert _status(payload, "female", "widowed")["share"] == pytest.approx(3 / 5)
    assert _status(payload, "male", "married")["share"] == pytest.approx(2 / 7)
    married = _status(payload, "all", "married")
    assert married["difference_percentage_points"] == pytest.approx(
        100 * (4 / 12 - married["benchmark_share"])
    )
    alone = payload["living_alone_65_plus"]
    assert alone["weighted_people_65_plus"] == 12
    assert alone["share"] == pytest.approx(3 / 12)

    by_age = {
        r["age_group"]: r for r in payload["social_security_beneficiaries"]["by_age"]
    }
    assert by_age["all"]["weighted_beneficiaries"] == 10
    assert by_age["65_plus"]["weighted_beneficiaries"] == 5
    assert by_age["under_65"]["weighted_beneficiaries"] == 5
    assert by_age["all"]["relative_difference"] == pytest.approx(10 / 68_055_000 - 1)
    by_component = {
        r["component"]: r
        for r in payload["social_security_beneficiaries"]["by_component"]
    }
    assert (
        by_component["social_security_retirement"]["weighted_people_with_component"]
        == 7
    )
    assert (
        by_component["social_security_retirement"][
            "weighted_people_with_only_this_component"
        ]
        == 2
    )
    assert (
        by_component["social_security_survivors"]["benchmark_beneficiaries"]
        == 5_786_000
    )

    structure = payload["social_security_component_structure"]
    assert structure["records_with_multiple_components"] == 1
    assert structure["weighted_people_with_multiple_components"] == 5
    assert structure["share_of_beneficiaries_with_multiple_components"] == 0.5
    assert structure["people_by_positive_component_count"]["4"]["records"] == 1

    assert payload["enforced"] is False
    assert payload["used_for_calibration"] is False
    assert payload["target_role"] == "validation"
    assert payload["release_id"] == "fixture"
    assert "gate" not in payload
    assert "December 2024" in payload["comparability"]
    path = write_population_structure_holdout(payload, tmp_path / "diagnostic.json")
    assert json.loads(path.read_text()) == payload


def test_without_a_maritl_the_measure_falls_back_to_unit_structure():
    fixture = _fixture()
    fixture.pop("marital_code")
    payload = population_structure_holdout_payload(
        **fixture,
        is_surviving_spouse=np.array([False, False, True, False, False, False]),
        is_separated=np.zeros(6, dtype=bool),
        period=2024,
    )
    section = payload["marital_status_65_plus"]
    assert "marital-unit" in section["measure"]
    # The benchmark text names the marriage the measure can see.
    assert section["benchmark"]["married"].startswith("now married, spouse present (")
    assert "other_unmarried_or_spouse_absent" in section["benchmark"]["married"]
    married = _status(payload, "all", "married_spouse_present")
    assert married["share"] == pytest.approx(4 / 12)
    assert _status(payload, "all", "widowed")["share"] == pytest.approx(3 / 12)
    lumped = _status(payload, "all", "other_unmarried_or_spouse_absent")
    assert lumped["share"] == pytest.approx(5 / 12)
    # Without A_MARITL the model can only see a resident spouse, so the
    # benchmark's spouse-absent married people move to the lumped row.
    acs = ACS_2024_B12002_65_PLUS["male"] + ACS_2024_B12002_65_PLUS["female"]
    assert married["benchmark_share"] == pytest.approx(
        acs.married_spouse_present / acs.total
    )
    assert lumped["benchmark_share"] == pytest.approx(
        (acs.divorced + acs.never_married + acs.married_spouse_absent_other) / acs.total
    )


def test_fallback_flags_treat_missing_values_as_false():
    fixture = _fixture()
    fixture.pop("marital_code")
    payload = population_structure_holdout_payload(
        **fixture,
        is_surviving_spouse=np.array([np.nan, np.nan, 1.0, np.nan, np.nan, np.nan]),
        is_separated=None,
        period=2024,
    )
    assert _status(payload, "all", "widowed")["share"] == pytest.approx(3 / 12)


def test_unknown_marital_codes_are_reported_and_excluded_from_shares():
    fixture = _fixture()
    # The divorced man (66, weight 5) carries a non-CPS code.
    fixture["marital_code"] = np.array([1, 1, 4, np.nan, 7, 7])
    payload = population_structure_holdout_payload(**fixture, period=2024)
    row = next(
        r for r in payload["marital_status_65_plus"]["by_sex"] if r["sex"] == "all"
    )
    assert row["weighted_people_unknown_status"] == 5
    assert row["weighted_people"] == 7
    assert _status(payload, "all", "married")["share"] == pytest.approx(4 / 7)
    # The other sections do not depend on marital status.
    assert payload["living_alone_65_plus"]["share"] == pytest.approx(3 / 12)


def test_misaligned_or_invalid_arrays_refuse():
    fixture = _fixture()
    fixture["weights"] = fixture["weights"][:-1]
    with pytest.raises(ValueError, match="aligned"):
        population_structure_holdout_payload(**fixture, period=2024)
    fixture = _fixture()
    fixture["weights"] = -fixture["weights"]
    with pytest.raises(ValueError, match="nonnegative"):
        population_structure_holdout_payload(**fixture, period=2024)
    fixture = _fixture()
    del fixture["components"]["social_security_dependents"]
    with pytest.raises(ValueError, match="component"):
        population_structure_holdout_payload(**fixture, period=2024)
    # Each weight stays finite, but their total overflows float64.
    fixture = _fixture()
    fixture["weights"] = np.full(6, 1e308)
    with pytest.raises(ValueError, match="finite weight total"):
        population_structure_holdout_payload(**fixture, period=2024)


def test_summation_residue_never_pushes_a_share_past_one():
    # Nine men 65+, all married except the one with zero weight. Summing the
    # married weights and the known-status weights in different orders gives
    # a ratio of 1.0000000000000002 before the clip.
    weights = np.array([0.1, 0.1, 1000, 100, 0, 10, 0.1, 100, 0.1])
    n = len(weights)
    payload = population_structure_holdout_payload(
        age=np.full(n, 70),
        is_female=np.zeros(n, dtype=bool),
        household_id=np.arange(n),
        marital_unit_id=np.arange(n),
        marital_code=np.where(weights > 0, 1, 7),
        components=_components(n),
        weights=weights,
        period=2024,
    )
    assert _status(payload, "male", "married")["share"] == 1.0
    assert _status(payload, "all", "married")["share"] == 1.0
    assert payload["living_alone_65_plus"]["share"] == 1.0


def test_a_share_refuses_a_non_finite_total():
    assert holdout_module._share(0.0, 0.0) is None
    assert holdout_module._share(3.0, 2.0) == 1.0
    for numerator, denominator in [(np.nan, 1.0), (1.0, np.inf), (np.inf, np.inf)]:
        with pytest.raises(ValueError, match="finite totals"):
            holdout_module._share(numerator, denominator)


def test_require_finite_walks_the_whole_payload():
    holdout_module._require_finite({"a": [1, 2.5, {"b": (0.0, "x", None, True)}]})
    for bad in (
        {"a": float("inf")},
        {"a": [1.0, {"b": float("nan")}]},
        [np.float64("-inf")],
    ):
        with pytest.raises(ValueError, match="only finite numbers"):
            holdout_module._require_finite(bad)


@pytest.mark.filterwarnings("ignore:overflow encountered in reduce:RuntimeWarning")
@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("share_total", "shares need finite totals"),
        ("component_count", "reports only finite numbers"),
    ],
)
def test_no_payload_carries_a_non_finite_number_near_the_float_limit(case, refusal):
    # Pairwise summation keeps these weights' total finite, but summing a
    # subset of them in another order reaches infinity.
    t = 0.9 * 2.0**968
    weights = np.array([t, t, t, t, t, t, 0.0, np.finfo(np.float64).max])
    n = len(weights)
    assert np.isfinite(weights.sum())
    if case == "share_total":
        # The 65+ subset overflows inside a share's total.
        age = np.where(weights > 0, 70, 30)
        components = _components(n)
    else:
        # The retirement beneficiaries' weighted count overflows, though no
        # share divides by it.
        age = np.full(n, 40)
        components = _components(
            n,
            social_security_retirement=np.where(weights > 0, 1.0, 0.0),
            social_security_survivors=np.where(weights > 0, 0.0, 1.0),
        )
    with pytest.raises(ValueError, match=refusal):
        population_structure_holdout_payload(
            age=age,
            is_female=np.zeros(n, dtype=bool),
            household_id=np.arange(n),
            marital_unit_id=np.arange(n),
            marital_code=np.ones(n),
            components=components,
            weights=weights,
            period=2024,
        )


def test_no_weighted_older_people_reports_null_shares():
    fixture = _fixture()
    fixture["weights"] = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    payload = population_structure_holdout_payload(**fixture, period=2025)
    for row in payload["marital_status_65_plus"]["by_sex"]:
        assert row["weighted_people"] == 0
        assert all(s["share"] is None for s in row["statuses"])
        assert all(s["difference_percentage_points"] is None for s in row["statuses"])
    assert payload["living_alone_65_plus"]["share"] is None


def test_h5_reader_matches_the_array_payload(tmp_path):
    fixture = _fixture()
    person = pd.DataFrame(
        {
            "person_id": np.arange(6),
            "person_household_id": fixture["household_id"],
            "person_marital_unit_id": fixture["marital_unit_id"],
            "age": fixture["age"].astype(float),
            "is_female": fixture["is_female"],
            "A_MARITL": fixture["marital_code"],
            **fixture["components"],
        }
    )
    household = pd.DataFrame(
        {"household_id": [1, 2, 3, 4], "household_weight": [2.0, 3.0, 5.0, 7.0]}
    )
    path = tmp_path / "release.h5"
    with pd.HDFStore(path, "w") as store:
        store["person"] = person
        store["household"] = household
    from_h5 = population_structure_holdout_from_h5(path, period=2024, release_id="h5")
    from_arrays = population_structure_holdout_payload(
        **fixture, period=2024, release_id="h5"
    )
    assert from_h5 == from_arrays
    assert from_h5["zero_weeks_worked_18_59"]["status"] == "unavailable"


def test_zero_weeks_by_full_spm_roster_in_report_tool(tmp_path):
    # Two unrelated adults in household 1 have separate SPM units. The
    # 17-year-old in unit 60 makes the 38-year-old a multi-person member.
    person = pd.DataFrame(
        {
            "person_household_id": [1, 2, 3, 4, 5, 6, 6, 7, 7, 1],
            "person_marital_unit_id": np.arange(10),
            "person_spm_unit_id": [10, 20, 30, 40, 50, 60, 60, 70, 70, 11],
            "SPM_ID": [101, 102, 103, 104, 105, 106, 106, np.nan, np.nan, 111],
            "age": [18, 59, 60, 40, 42, 38, 17, 32, 39, 30],
            "is_female": False,
            "worked_last_year": [0, 1, 0, np.nan, 2, 0, 0, 1, 1, 1],
            "weeks_worked": [0, 20, 0, 0, 0, 0, 0, 10, 1, 52],
            **_components(10),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": [7, 6, 5, 4, 3, 2, 1],
            "household_weight": [13, 5, 11, 7, 100, 3, 2],
        }
    )
    path = tmp_path / "release.h5"
    with pd.HDFStore(path, "w") as store:
        store.put("person", person, format="table")
        store.put("household", household, format="table")
    report = tmp_path / "holdout.json"
    assert report_us_population_structure.main([str(path), "--out", str(report)]) == 0
    payload = json.loads(report.read_text())
    assert payload["enforced"] is payload["used_for_calibration"] is False
    work = payload["zero_weeks_worked_18_59"]
    assert work["benchmark"] is None
    assert "benchmark_us_zero_weeks.py" in work["benchmark_note"]
    assert work["work_source"] == "worked_last_year"
    assert work["one_person"] == {
        "records": 5,
        "numerator_records": 1,
        "denominator_records": 3,
        "unknown_work_records": 2,
        "weighted_numerator": 2,
        "weighted_denominator": 7,
        "weighted_unknown_work": 18,
        "share": pytest.approx(2 / 7),
        "fallback_spm_units": 0,
    }
    multi = work["multi_person"]
    assert multi["records"] == multi["denominator_records"] == 3
    assert multi["numerator_records"] == 1
    assert multi["weighted_numerator"] == 5
    assert multi["weighted_denominator"] == 31
    assert multi["share"] == pytest.approx(5 / 31)
    assert multi["fallback_spm_units"] == 1


def test_missing_native_id_flags_only_its_own_unit(tmp_path):
    person = pd.DataFrame(
        {
            "person_household_id": [1, 2, 2],
            "person_marital_unit_id": [10, 20, 21],
            "person_spm_unit_id": [1, 2, 2],
            "SPM_ID": [101, 102, np.nan],
            "A_AGE": [30, 30, 5],
            "A_SEX": [1, 2, 1],
            "weeks_worked": [0, 0, 0],
            **_components(3),
        }
    )
    path = tmp_path / "legacy.h5"
    with pd.HDFStore(path, "w") as store:
        store["person"] = person
        store["household"] = pd.DataFrame(
            {"household_id": [1, 2], "household_weight": [3, 7]}
        )
    work = population_structure_holdout_from_h5(path, period=2024)[
        "zero_weeks_worked_18_59"
    ]
    # Only unit 2 has a member without a native SPM_ID.
    assert work["one_person"]["fallback_spm_units"] == 0
    assert work["multi_person"]["fallback_spm_units"] == 1
    for group in ("one_person", "multi_person"):
        assert work[group]["unknown_work_records"] == 1
        assert work[group]["numerator_records"] == 0
        assert work[group]["share"] is None


def test_zero_weeks_requires_valid_work_and_positive_weight():
    fixture = _fixture()
    fixture.update(age=np.full(6, 30), spm_unit_id=np.arange(6))
    work = population_structure_holdout_payload(**fixture, period=2024)[
        "zero_weeks_worked_18_59"
    ]
    assert work["work_source"] is None
    assert work["one_person"]["unknown_work_records"] == 6
    assert work["one_person"]["weighted_numerator"] == 0
    assert work["one_person"]["share"] is None
    assert work["one_person"]["fallback_spm_units"] is None
    assert work["multi_person"]["share"] is None

    # When only raw WKSWORK survives, apply the same 0–52 integer rule.
    fixture["wkswork"] = np.array([0, 52, -1, 53, 2.5, np.nan])
    row = population_structure_holdout_payload(**fixture, period=2024)[
        "zero_weeks_worked_18_59"
    ]["one_person"]
    assert row["unknown_work_records"] == 4
    assert row["share"] == 0.5
    fixture["weights"] = np.zeros(6)
    fixture["worked_last_year"] = np.zeros(6, dtype=bool)
    row = population_structure_holdout_payload(**fixture, period=2024)[
        "zero_weeks_worked_18_59"
    ]["one_person"]
    assert row["numerator_records"] == 6
    assert row["share"] is None


def test_only_visibly_missing_native_ids_count_as_fallbacks():
    fixture = _fixture()
    common = dict(
        period=2024,
        spm_unit_id=fixture["household_id"],
        worked_last_year=np.array([True, True, True, False, False, True]),
    )
    # Without the SPM_ID column there is no evidence either way.
    no_column = holdout_module._spm_id_fallback(pd.DataFrame({"age": fixture["age"]}))
    assert no_column is None
    work = population_structure_holdout_payload(
        **fixture, **common, spm_id_fallback=no_column
    )["zero_weeks_worked_18_59"]
    assert work["one_person"]["fallback_spm_units"] is None
    assert work["multi_person"]["fallback_spm_units"] is None

    # A missing ID flags its own unit: the 30-year-old's, not the 40-year-old's.
    person = pd.DataFrame({"SPM_ID": [1, 1, 2, 3, 3, np.nan]})
    work = population_structure_holdout_payload(
        **fixture,
        **common,
        spm_id_fallback=holdout_module._spm_id_fallback(person),
    )["zero_weeks_worked_18_59"]
    assert work["one_person"]["fallback_spm_units"] == 1
    assert work["one_person"]["share"] == 0
    assert work["multi_person"]["fallback_spm_units"] == 0
    assert work["multi_person"]["share"] == 1


def _homes(**changes):
    # Household 1: a married couple and their son, 10.
    # Household 2: a woman, her unmarried partner and his daughter, 12.
    # Household 3: a woman with her son, 7, and her own mother, 70.
    # Household 4: a man living alone.
    # Household 5: a man whose only child at home, a daughter, is 25.
    n = 12
    values = dict(
        age=np.array([40, 38, 10, 35, 36, 12, 30, 7, 70, 50, 60, 25]),
        is_female=np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1], dtype=bool),
        household_id=np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 5]),
        marital_unit_id=np.array([1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        marital_code=np.array([1, 1, 7, 7, 7, 7, 7, 7, 4, 7, 5, 7]),
        is_household_head=np.array([1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=bool),
        is_unmarried_partner=np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool),
        # 40 and 41 the householder, 42 spouse, 43 partner, 48 child, 50 parent,
        # 54 the partner's child: anyone else's child isn't the householder's.
        relationship_code=np.array([40, 42, 48, 40, 43, 54, 40, 48, 50, 41, 40, 48]),
        components=_components(n),
        weights=np.array([4.0] * 3 + [2.0] * 3 + [3.0] * 3 + [1.0] + [10.0] * 2),
        starting_weights=np.array([6.0] * 3 + [1.0] * 6 + [2.0] + [10.0] * 2),
    )
    return values | changes


def _types(payload):
    return {r["household_type"]: r for r in payload["household_types"]["by_type"]}


def test_dp02_types_add_up_to_all_households():
    counts = ACS_2024_DP02_HOUSEHOLDS.values()
    assert sum(c.households for c in counts) == ACS_2024_DP02_TOTAL_HOUSEHOLDS
    assert all(c.with_own_children_under_18 < c.households for c in counts)


def test_household_types_at_starting_and_final_weights():
    payload = population_structure_holdout_payload(**_homes(), period=2024)
    section = payload["household_types"]
    assert section["status"] == "available"
    assert section["starting_weights_note"] is None
    assert section["weighted_households"] == {"final": 20.0, "starting": 20.0}
    types = _types(payload)
    want = {
        # type: (starting, final), then the same with own children under 18
        "married_couple": ((6, 4), (6, 4)),
        "cohabiting_couple": ((1, 2), (0, 0)),
        "man_no_spouse_or_partner": ((12, 11), (0, 0)),
        "woman_no_spouse_or_partner": ((1, 3), (1, 3)),
    }
    assert set(types) == set(want)
    for name, (everyone, parents) in want.items():
        for key, (starting, final) in (
            ("all", everyone),
            ("with_own_children_under_18", parents),
        ):
            row = types[name][key]
            assert row["starting"]["weighted_households"] == starting, (name, key)
            assert row["final"]["weighted_households"] == final, (name, key)
            assert row["final"]["share"] == pytest.approx(final / 20)
            assert row["final"]["difference_percentage_points"] == pytest.approx(
                100 * (final / 20 - row["benchmark_share"])
            )


@pytest.mark.parametrize("codes", [None, [40.0] * 11 + [np.nan]])
def test_without_relationship_codes_only_the_children_rows_are_null(codes):
    payload = population_structure_holdout_payload(
        **_homes(relationship_code=codes, starting_weights=None), period=2024
    )
    for row in _types(payload).values():
        assert row["all"]["final"] is not None and row["all"]["starting"] is None
        assert row["with_own_children_under_18"]["final"] is None
    section = payload["household_types"]
    assert section["starting_weights_note"] == "No calibration file was given."


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"is_household_head": None}, "is_household_head"),
        ({"is_unmarried_partner": None}, "is_unmarried_partner_of_household_head"),
        (
            {"is_household_head": np.array([1, 1] + [0] * 10, dtype=bool)},
            "5 of 5 household(s) don't have exactly one householder",
        ),
    ],
    ids=["no-head-flag", "no-partner-flag", "two-heads-and-none"],
)
def test_an_unusable_roster_leaves_only_household_types_out(change, reason):
    payload = population_structure_holdout_payload(**_homes(**change), period=2024)
    assert payload["status"] == "available"
    assert payload["household_types"]["status"] == "unavailable"
    assert reason in payload["household_types"]["reason"]
    assert payload["living_alone_65_plus"]["share"] is not None


def _write_homes(tmp_path, homes):
    first = pd.Series(homes["household_id"]).drop_duplicates().index
    person = pd.DataFrame(
        {
            "person_household_id": homes["household_id"],
            "person_marital_unit_id": homes["marital_unit_id"],
            "age": homes["age"].astype(float),
            "is_female": homes["is_female"],
            "A_MARITL": homes["marital_code"],
            "is_household_head": homes["is_household_head"],
            "is_unmarried_partner_of_household_head": homes["is_unmarried_partner"],
            "PERRP": homes["relationship_code"],
            **homes["components"],
        }
    )
    # The household table isn't sorted, so an index mix-up shows.
    order = [3, 0, 4, 2, 1]
    household = pd.DataFrame(
        {
            "household_id": homes["household_id"][first],
            "household_weight": homes["weights"][first],
        }
    ).iloc[order]
    path = tmp_path / "release.h5"
    with pd.HDFStore(path, "w") as store:
        store["person"] = person
        store["household"] = household
    return path, homes["weights"][first][order], homes["starting_weights"][first][order]


def test_h5_reader_takes_starting_weights_from_the_calibration_file(tmp_path):
    homes = _homes()
    path, final, starting = _write_homes(tmp_path, homes)
    npz = tmp_path / "calibration.npz"
    # The release's file also holds names as objects, which must stay unread.
    np.savez_compressed(
        npz,
        household_weight=final,
        initial_household_weight=starting,
        target_names=np.array(["a"], dtype=object),
    )
    from_h5 = population_structure_holdout_from_h5(
        path, period=2024, calibration_path=npz
    )
    assert from_h5 == population_structure_holdout_payload(**homes, period=2024)
    out = tmp_path / "report.json"
    assert (
        report_us_population_structure.main(
            [str(path), "--calibration", str(npz), "--out", str(out)]
        )
        == 0
    )
    assert json.loads(out.read_text())["household_types"] == from_h5["household_types"]


@pytest.mark.parametrize("fault", ["another-build", "another-length", "no-file"])
def test_a_calibration_file_that_does_not_match_is_left_out(tmp_path, fault):
    path, final, starting = _write_homes(tmp_path, _homes())
    npz = tmp_path / "calibration.npz"
    if fault == "another-build":
        # The same weights in another order: the totals match, the rows don't.
        final = final[::-1]
    elif fault == "another-length":
        final, starting = final[:-1], starting[:-1]
    if fault != "no-file":
        np.savez(npz, household_weight=final, initial_household_weight=starting)
    payload = population_structure_holdout_from_h5(
        path, period=2024, calibration_path=npz
    )
    assert payload["status"] == "available"
    section = payload["household_types"]
    assert section["status"] == "available"
    assert all(row["all"]["starting"] is None for row in section["by_type"])
    assert section["starting_weights_note"].startswith(
        "FileNotFoundError" if fault == "no-file" else "ValueError"
    )


def test_unavailable_receipt_is_observational():
    payload = population_structure_holdout_unavailable(
        OSError("missing"), period=2024, release_id="r"
    )
    assert payload["status"] == "unavailable"
    assert payload["enforced"] is False
    assert payload["used_for_calibration"] is False
    assert payload["error"] == "OSError: missing"


@st.composite
def populations(draw):
    n_households = draw(st.integers(min_value=1, max_value=12))
    sizes = draw(
        st.lists(st.integers(1, 4), min_size=n_households, max_size=n_households)
    )
    household_id = np.repeat(np.arange(n_households), sizes)
    n = len(household_id)
    age = np.array(draw(st.lists(st.integers(0, 95), min_size=n, max_size=n)))
    marital_unit_id = np.array(
        [10 * h + draw(st.integers(0, 2)) for h in household_id], dtype=np.int64
    )
    marital_code = np.array(draw(st.lists(st.integers(1, 7), min_size=n, max_size=n)))
    is_female = np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n)))
    household_weight = np.array(
        draw(
            st.lists(
                st.one_of(st.just(0.0), st.floats(1e-3, 1e4)),
                min_size=n_households,
                max_size=n_households,
            )
        )
    )
    components = {
        name: np.array(
            draw(
                st.lists(
                    st.sampled_from([0.0, 0.0, 0.0, 1.0, 1_000.0, 25_000.0]),
                    min_size=n,
                    max_size=n,
                )
            )
        )
        for name in SOCIAL_SECURITY_COMPONENTS
    }
    return dict(
        age=age,
        is_female=is_female,
        household_id=household_id,
        marital_unit_id=marital_unit_id,
        marital_code=marital_code,
        components=components,
        weights=household_weight[household_id],
    )


def _numbers(payload):
    """Every share and weighted count, for invariance comparisons."""
    out = {}
    for row in payload["marital_status_65_plus"]["by_sex"]:
        out[f"total.{row['sex']}"] = row["weighted_people"]
        for status in row["statuses"]:
            out[f"share.{row['sex']}.{status['status']}"] = status["share"]
    out["alone"] = payload["living_alone_65_plus"]["share"]
    for row in payload["social_security_beneficiaries"]["by_age"]:
        out[f"ben.{row['age_group']}"] = row["weighted_beneficiaries"]
    for row in payload["social_security_beneficiaries"]["by_component"]:
        out[f"comp.{row['component']}"] = row["weighted_people_with_component"]
    structure = payload["social_security_component_structure"]
    out["multiple"] = structure["weighted_people_with_multiple_components"]
    return out


def _close(a, b, scale=1.0):
    for key in a:
        if a[key] is None or b[key] is None:
            assert a[key] is None and b[key] is None, key
        elif key.startswith(("share", "alone")):
            assert b[key] == pytest.approx(a[key], rel=1e-9, abs=1e-12), key
        else:
            assert b[key] == pytest.approx(scale * a[key], rel=1e-9, abs=1e-9), key


@settings(max_examples=100, deadline=None)
@given(populations(), st.floats(0.01, 1e3))
def test_shares_are_invariant_to_weight_scale(population, factor):
    base = _numbers(population_structure_holdout_payload(**population, period=2024))
    scaled = dict(population, weights=population["weights"] * factor)
    _close(
        base,
        _numbers(population_structure_holdout_payload(**scaled, period=2024)),
        factor,
    )


@settings(max_examples=100, deadline=None)
@given(populations(), st.randoms(use_true_random=False))
def test_results_are_invariant_to_person_order(population, rng):
    order = np.arange(len(population["age"]))
    rng.shuffle(order)
    shuffled = {
        key: (
            {name: values[order] for name, values in value.items()}
            if key == "components"
            else value[order]
        )
        for key, value in population.items()
    }
    _close(
        _numbers(population_structure_holdout_payload(**population, period=2024)),
        _numbers(population_structure_holdout_payload(**shuffled, period=2024)),
    )


@settings(max_examples=100, deadline=None)
@given(populations())
def test_accounting_identities(population):
    payload = population_structure_holdout_payload(**population, period=2024)
    weights = population["weights"]
    for row in payload["marital_status_65_plus"]["by_sex"]:
        shares = [s["share"] for s in row["statuses"]]
        if row["weighted_people"] > 0:
            assert sum(shares) == pytest.approx(1.0)
            assert all(0.0 <= s <= 1.0 for s in shares)
        else:
            assert all(s is None for s in shares)
    sexes = {
        r["sex"]: r["weighted_people"]
        for r in payload["marital_status_65_plus"]["by_sex"]
    }
    assert sexes["male"] + sexes["female"] == pytest.approx(sexes["all"])
    by_age = {
        r["age_group"]: r["weighted_beneficiaries"]
        for r in payload["social_security_beneficiaries"]["by_age"]
    }
    assert by_age["65_plus"] + by_age["under_65"] == pytest.approx(by_age["all"])
    counts = payload["social_security_component_structure"][
        "people_by_positive_component_count"
    ]
    assert sum(c["weighted_people"] for c in counts.values()) == pytest.approx(
        weights.sum()
    )
    assert sum(c["records"] for c in counts.values()) == len(weights)
    beneficiaries = sum(c["weighted_people"] for k, c in counts.items() if k != "0")
    assert beneficiaries == pytest.approx(by_age["all"])
    alone = payload["living_alone_65_plus"]["share"]
    assert alone is None or 0.0 <= alone <= 1.0


@settings(max_examples=50, deadline=None)
@given(populations())
def test_single_component_populations_report_no_multiple_components(population):
    stacked = np.column_stack(
        [population["components"][c] for c in SOCIAL_SECURITY_COMPONENTS]
    )
    keep_first = np.zeros_like(stacked)
    first = np.argmax(stacked > 0, axis=1)
    rows = np.arange(len(stacked))
    keep_first[rows, first] = stacked[rows, first]
    population = dict(
        population,
        components={
            c: keep_first[:, i] for i, c in enumerate(SOCIAL_SECURITY_COMPONENTS)
        },
    )
    structure = population_structure_holdout_payload(**population, period=2024)[
        "social_security_component_structure"
    ]
    assert structure["records_with_multiple_components"] == 0
    assert structure["weighted_people_with_multiple_components"] == 0
