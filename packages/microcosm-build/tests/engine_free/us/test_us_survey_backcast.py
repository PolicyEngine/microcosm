"""The survey-to-survey backcast pieces on synthetic CPS ASEC files.

Two synthetic income years hold the same people; the later year weights
people 63 and over 1.3 times as heavily, so retirement recipients grow 30%
while the population grows less. Static aging, which reweights to the later
year's age cells, recovers that growth; per-capita uniform growth, the known
wrong method, does not. Nothing here reads a real ASEC file.
"""

from __future__ import annotations

import math
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import cps_carried
from microcosm.build.us_runtime import static_aging_backcast as us
from microcosm.build.us_runtime import survey_backcast as sb
from microcosm.build.us_runtime.static_aging_backcast import (
    AGE_CELL_COLUMN,
    us_methods,
    us_quantity,
)
from microcosm.calibrate.backcast import (
    _NUMPY_FLOAT_TYPES,
    _NUMPY_INTEGER_TYPES,
    AMOUNT,
    AVERAGE,
    COUNT,
    HELD_OUT,
    TARGETED,
    BackcastInputError,
    Source,
    _selected_cells,
    backcast,
)

pytest.importorskip("microunit")
pytest.importorskip("tables")

BASE, TARGET = 2018, 2023
SOURCE = Source(
    url="https://www.census.gov/data/datasets/time-series/demo/cps/cps-asec.html",
    retrieved="2026-12-08",
    sha256="0" * 64,
    locator="synthetic test files",
    publisher="synthetic",
)


def _people() -> list[dict]:
    """Single-person households: (age, sex, SS reason, SS amount)."""
    rows = []
    for index in range(240):
        age = (5, 12, 30, 45, 55, 63, 70, 80, 85, 90)[index % 10]
        sex = 1 + index % 2
        reason, amount = 0, 0.0
        if age >= 63:
            reason, amount = 1, 20_000.0
        elif age == 55 and index % 4 == 0:
            reason, amount = 2, 15_000.0
        elif age == 12 and index % 3 == 0:
            reason, amount = 4, 6_000.0
        elif age == 45 and index % 20 == 3:
            reason, amount = 3, 12_000.0
        rows.append({"age": age, "sex": sex, "reason": reason, "amount": amount})
    return rows


def _write_asec(path: Path, *, old_weight: float, growth: float, div_val: float = 0.0) -> None:
    person_rows, household_rows = [], []
    for household_id, row in enumerate(_people(), start=1):
        old = row["age"] >= 63
        household_rows.append(
            {
                "H_SEQ": household_id,
                "HSUP_WGT": 100_000 * (old_weight if old else 1.0),
                "GESTFIPS": 6,
                "H_TENURE": 1,
            }
        )
        person_rows.append(
            {
                "PERIDNUM": f"{household_id}-1",
                "PH_SEQ": household_id,
                "P_SEQ": 1,
                "A_LINENO": 1,
                "PF_SEQ": 1,
                "A_AGE": row["age"],
                "A_SEX": row["sex"],
                "A_MARITL": 7,
                "A_SPOUSE": 0,
                "PEPAR1": 0,
                "PEPAR2": 0,
                "SPM_ID": household_id,
                "A_EXPRRP": 2,
                "A_FNLWGT": 10_000,
                "SS_VAL": row["amount"] * growth,
                "RESNSS1": row["reason"],
                "RESNSS2": 0,
                "OI_VAL": 0,
                "OI_OFF": 0,
                "DIV_VAL": div_val,
            }
        )
    pd.DataFrame(person_rows).to_hdf(path, key="person", mode="w")
    pd.DataFrame(household_rows).to_hdf(path, key="household", mode="a")


#: The Census counts a static-aging method fits through its cells: the
#: population total and the six age-by-sex groups.
CENSUS_COUNTS = tuple(
    name
    for name in sb.SURVEY_BACKCAST_QUANTITIES
    if name.startswith("census_population")
)


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    root = tmp_path_factory.mktemp("asec")
    _write_asec(root / "census_cps_2018.h5", old_weight=1.0, growth=1.0)
    _write_asec(root / "census_cps_2023.h5", old_weight=1.3, growth=1.2)
    base = sb.read_asec_year_frame(root / "census_cps_2018.h5", BASE)
    target = sb.read_asec_year_frame(root / "census_cps_2023.h5", TARGET)
    return base, target


def test_an_asec_year_reads_as_a_frame_with_carried_inputs(frames):
    survey, _ = frames
    assert survey.income_year == BASE
    assert survey.provenance["path"].endswith("census_cps_2018.h5")
    base = survey.frame
    person = base.person
    for column in (
        "age",
        "is_female",
        AGE_CELL_COLUMN,
        "social_security_retirement",
        "social_security_disability",
        "social_security_survivors",
        "social_security_dependents",
    ):
        assert column in person.columns
    # The four-way split follows RESNSS1: every 63+ person is a retiree here.
    retired = person["social_security_retirement"] > 0
    assert (person.loc[retired, "age"] >= 63).all()
    assert retired.sum() == sum(1 for row in _people() if row["age"] >= 63)
    # HSUP_WGT carries two implied decimals.
    weights = base.resolve_weights("person").values
    assert weights.sum() == pytest.approx(240 * 1_000.0)


def test_inputs_and_actuals_carry_one_survey_series(frames):
    base, target = frames
    inputs = sb.survey_backcast_inputs(base, target)
    assert inputs.vintage == "realized"
    assert inputs.described()["totals"] == {sb.SOCIAL_SECURITY_TOTAL: sb.ASEC_SERIES}
    assert inputs.demographics_series == inputs.population_series == sb.ASEC_SERIES
    actuals = sb.survey_backcast_actuals(base, target, source=SOURCE)
    assert {a.series for a in actuals} == {sb.ASEC_SERIES}
    assert {a.year for a in actuals} == {BASE, TARGET}
    retired = us_quantity("ssa_retirement")
    growth = (
        actuals.get(retired.name, TARGET).values[COUNT]
        / actuals.get(retired.name, BASE).values[COUNT]
    )
    assert growth == pytest.approx(1.3)
    with pytest.raises(BackcastInputError, match="must follow the base"):
        sb.survey_backcast_inputs(target, base)


#: The four Social Security benefit types the survey splits.
BENEFIT_TYPES = ("ssa_retirement", "ssa_disability", "ssa_survivors", "ssa_dependents")


def test_the_known_wrong_method_fails_where_static_aging_does_not(frames):
    base, target = frames
    inputs = sb.survey_backcast_inputs(base, target)
    actuals = sb.survey_backcast_actuals(base, target, source=SOURCE)
    methods = us_methods([sb.KNOWN_WRONG_METHOD, "static_aging"])
    result = backcast(
        base.frame,
        base_year=BASE,
        target_year=TARGET,
        methods=methods,
        inputs=inputs,
        quantities=[us_quantity(name) for name in sb.SURVEY_BACKCAST_QUANTITIES],
        actuals=actuals,
    )
    rows = result.table.set_index(["method", "quantity", "metric"])

    def row(method, quantity, metric):
        return rows.loc[(method, quantity, metric)]

    # Recipients by type, and all beneficiaries, are held out under both
    # methods: they are the test.
    for method in (sb.KNOWN_WRONG_METHOD, "static_aging"):
        for name in BENEFIT_TYPES:
            for metric in (COUNT, AMOUNT, AVERAGE):
                role = row(method, name, metric)["role"]
                assert role == HELD_OUT, (method, name, metric)
        assert row(method, "ssa_beneficiaries", COUNT)["role"] == HELD_OUT
        # Both fit the later year's Social Security total by construction.
        assert row(method, "ssa_oasdi_benefit_payments", AMOUNT)["role"] == TARGETED
    # Static aging fits the later year's cells. The population total and
    # each age-by-sex group select several cells of the grid (in this
    # fixture each under-18 group has persons in only one of them), so each
    # is held out with its constituents fitted. The cells' inputs are measured on the same two
    # frames as the actuals, so each cell's target is the later frame's own
    # count: each error is the calibration's residual (under 1e-3 here),
    # not evidence. Uniform growth fits only the total; here it misses five
    # of the six groups by more than 0.12.
    for name in CENSUS_COUNTS:
        fitted = row("static_aging", name, COUNT)
        assert fitted["role"] == HELD_OUT, name
        assert fitted["constituents_fitted"], name
        assert abs(fitted["log_growth_error"]) < 1e-3, name
    for name in CENSUS_COUNTS:
        wrong_role = row(sb.KNOWN_WRONG_METHOD, name, COUNT)["role"]
        total = name == "census_population_total"
        assert wrong_role == (TARGETED if total else HELD_OUT), name
    wrong = row(sb.KNOWN_WRONG_METHOD, "ssa_retirement", COUNT)
    aging = row("static_aging", "ssa_retirement", COUNT)
    population_growth = inputs.population[TARGET] / inputs.population[BASE]
    assert wrong["predicted_growth"] == pytest.approx(population_growth)
    assert abs(wrong["log_growth_error"]) == pytest.approx(
        abs(math.log(1.3 / population_growth))
    )
    assert abs(wrong["log_growth_error"]) > 0.1
    assert abs(aging["log_growth_error"]) < 0.01
    # The average absorbs the count's miss under uniform growth.
    assert (
        abs(row(sb.KNOWN_WRONG_METHOD, "ssa_retirement", AVERAGE)["log_growth_error"])
        > 0.05
    )


def test_the_reader_passes_both_sidecars_to_the_carried_inputs(
    frames, tmp_path, monkeypatch
):
    """The PAW_TYP and pension-source sidecars reach the carried inputs as
    given: main's pension split refuses a person with a public and a private
    pension unless the source amounts come with the file or the sidecar."""
    survey, _ = frames
    seen = {}
    carried = sb.derive_us_cps_carried_inputs

    def recording(frame, **sidecars):
        seen.update(sidecars)
        return carried(frame)

    monkeypatch.setattr(sb, "derive_us_cps_carried_inputs", recording)
    path = Path(survey.provenance["path"])
    paw = pd.DataFrame()
    pensions = pd.DataFrame()
    sb.read_asec_year_frame(
        path, BASE, public_assistance_type_source=paw, pension_source=pensions
    )
    assert seen["public_assistance_type_source"] is paw
    assert seen["pension_source"] is pensions
    sb.read_asec_year_frame(path, BASE)
    assert seen == {"public_assistance_type_source": None, "pension_source": None}


def test_cell_counts_refuse_a_missing_or_coded_sex(frames):
    """Each person's cell was read with ``astype(bool)``, so a missing sex,
    or a sex coded 2, counted as female; each is refused by name."""
    survey, _ = frames
    person = survey.frame.person
    first = np.arange(len(person)) == 0
    female = person["is_female"].to_numpy()
    sb._cell_counts(survey.frame, BASE)
    missing = survey.frame.with_columns(
        "person", is_female=np.where(first, np.nan, female.astype(float))
    )
    with pytest.raises(BackcastInputError, match="1 persons with no age cell or sex"):
        sb._cell_counts(missing, BASE)
    coded = survey.frame.with_columns(
        "person", is_female=np.where(first, 2, female.astype(int))
    )
    with pytest.raises(BackcastInputError, match="is_female holds a value other"):
        sb._cell_counts(coded, BASE)


def test_age_cells_are_read_before_they_are_grouped(frames):
    """The round-19 review. Age cells were grouped as given, so an age cell
    whose type compared and hashed as another number (18 as 17) joined that
    number's cell. Each is now read by its exact value; one that is not a
    whole number of a Python or NumPy integer or float type is refused."""
    survey, _ = frames
    cells = survey.frame.person[sb.AGE_CELL_COLUMN].to_numpy()
    plain = sb._cell_counts(survey.frame, BASE)

    def counted(values):
        return sb._cell_counts(
            survey.frame.with_columns("person", **{sb.AGE_CELL_COLUMN: values}),
            BASE,
        )

    class Lower(int):
        def __eq__(self, other):
            return other == int(self) - 1

        def __hash__(self):
            return hash(int(self) - 1)

    odd = cells.astype(object)
    odd[0] = Lower(int(cells[0]))
    with pytest.raises(BackcastInputError, match="holds a value that is not a whole"):
        counted(odd)
    for bad, shown in ((30.5, "30.5"), (2.0**63, "9.223372036854776e")):
        wrong = cells.astype(np.float64)
        wrong[0] = bad
        with pytest.raises(BackcastInputError, match=f"for example {shown}"):
            counted(wrong)
    # int64 holds -2**63, as a float or a Python integer too.
    for low in (np.array([-(2.0**63)]), np.array([-(2**63)], dtype=object)):
        assert sb._age_cells(low).tolist() == [-(2**63)]
    # Object and float cells count as the native int64 ones.
    pd.testing.assert_frame_equal(
        counted(np.array(cells.tolist(), dtype=object)), plain
    )
    pd.testing.assert_frame_equal(counted(cells.astype(np.float64)), plain)


@pytest.mark.parametrize(
    ("column", "value"),
    [("A_SEX", 3), ("A_SEX", np.nan), ("A_AGE", np.nan), ("A_AGE", 30.5)],
    ids=["sex-coded-3", "sex-missing", "age-missing", "age-fractional"],
)
def test_the_reader_refuses_a_raw_age_or_sex_it_would_invent(tmp_path, column, value):
    """The round-16 review's microcosm#1954 finding. The carried inputs read A_SEX and
    A_AGE with a missing or unreadable value as 0, so a sex coded 3, or
    missing, read as male, and a missing age as 0, before the cell counts'
    own check could see them. Since round 17 the reader refuses each by
    column before unit construction, which would otherwise stop first on a
    missing age (its tax units read ages as integers)."""
    path = tmp_path / "census_cps_2018.h5"
    _write_asec(path, old_weight=1.0, growth=1.0)
    person = pd.read_hdf(path, "person")
    household = pd.read_hdf(path, "household")
    person[column] = person[column].astype(float)
    person.loc[0, column] = value
    person.to_hdf(path, key="person", mode="w")
    household.to_hdf(path, key="household", mode="a")
    with pytest.raises(BackcastInputError, match=f"{column} has 1 value that is"):
        sb.read_asec_year_frame(path, BASE)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("A_SEX", "1.99999999999999999999"),
        ("A_SEX", True),
        ("A_SEX", 2.5),
        ("A_AGE", np.timedelta64(64, "ns")),
        ("A_AGE", 30 + 0j),
        ("A_AGE", "30"),
        ("A_AGE", -1),
        ("A_AGE", 30.5),
        ("A_AGE", Fraction(64)),
        ("A_SEX", Decimal("2")),
    ],
    ids=[
        "sex-long-decimal-text",
        "sex-boolean",
        "sex-fractional",
        "age-duration",
        "age-complex",
        "age-text",
        "age-negative",
        "age-fractional",
        "age-whole-fraction",
        "sex-whole-decimal",
    ],
)
def test_raw_codes_are_read_as_the_file_holds_them(column, value):
    """The round-17 review's microcosm#1954 finding. The check converted each value
    with pandas first, so the text "1.99999999999999999999" read as sex 2, a
    64 ns duration as age 64, and a complex age passed; and it skipped A_AGE
    when a derived age existed, though the Social Security split reads A_AGE
    itself. Each value is now read as the file holds it, by column, whatever
    derived columns the table carries."""
    person = pd.DataFrame(
        {"A_AGE": [30, 64], "A_SEX": [1, 2], "age": [30, 64]}, dtype=object
    )
    person.loc[0, column] = value
    with pytest.raises(BackcastInputError, match=f"{column} has 1 value that is"):
        sb._require_raw_age_and_sex(person)
    # Python and NumPy integers and whole floats pass, a float 64.0 among
    # them; the guard refuses a Fraction or a decimal of any value.
    sb._require_raw_age_and_sex(
        pd.DataFrame({"A_AGE": [30.0, 64.0], "A_SEX": np.array([1, 2], "int8")})
    )
    with pytest.raises(BackcastInputError, match="A_SEX has 2 values"):
        sb._require_raw_age_and_sex(
            pd.DataFrame({"A_AGE": [30, 64], "A_SEX": [True, False]})
        )
    with pytest.raises(BackcastInputError, match="has no A_SEX"):
        sb._require_raw_age_and_sex(pd.DataFrame({"A_AGE": [30, 64]}))


def test_registered_pairs_and_quantities_are_named():
    assert sb.REGISTERED_PAIRS["social_security"] == (2018, 2023)
    assert sb.REGISTERED_PAIRS["other"] == (2022, 2025)
    for name in sb.SURVEY_BACKCAST_QUANTITIES:
        us_quantity(name)
    assert [m.name for m in us_methods([sb.KNOWN_WRONG_METHOD])] == [
        sb.KNOWN_WRONG_METHOD
    ]
    assert np.isfinite(len(sb.SURVEY_BACKCAST_QUANTITIES))


def test_every_registered_count_of_cells_sums_several_cells():
    """The survey's cells are the SSA age cells by sex, the grid the Census
    estimates use. Every registered quantity with a count margin selects
    several of them in every year, so none is a one-cell count."""
    demographics = us.census_demographics(
        us.census_population(us.read_capture(us.CENSUS_CAPTURE))
    )
    counted = [
        us_quantity(name)
        for name in sb.SURVEY_BACKCAST_QUANTITIES
        if us_quantity(name).count_margin
    ]
    assert len(counted) == 7
    for quantity in counted:
        assert set(quantity.count_margin) == {AGE_CELL_COLUMN, "is_female"}
        for year in us.CENSUS_YEARS:
            cells = _selected_cells(demographics, quantity, year)
            assert len(cells) > 1, (quantity.name, year, cells)


def test_is_female_is_read_by_its_exact_value():
    """The round-18 verify pass's contract-09 and contract-10. The cell
    counts checked is_female with pandas' isin and read it with
    astype(bool), so a complex 1+0j or a 1 ns duration counted as female;
    and the income year was read through int(). Each value is now read by
    its exact value, and the year only as an integer."""
    from decimal import Decimal
    from fractions import Fraction

    assert sb._female(np.array([True, False])).tolist() == [True, False]
    assert sb._female(np.array([1, 0], dtype="int8")).tolist() == [True, False]
    assert sb._female(np.array([1.0, 0.0])).tolist() == [True, False]
    given = np.array([True, 0, Decimal("1.0"), Fraction(0), np.int64(1)], dtype=object)
    assert sb._female(given).tolist() == [True, False, True, False, True]

    class One(int):
        pass

    for bad in (
        np.array([2, 1]),
        np.array([0.5, 1.0]),
        np.array([1 + 0j]),
        np.array([1], dtype="timedelta64[ns]"),
        np.array([1 + 0j], dtype=object),
        np.array([np.timedelta64(1, "ns")], dtype=object),
        np.array(["1"], dtype=object),
        np.array([One(1)], dtype=object),
    ):
        with pytest.raises(BackcastInputError, match="other than a boolean, 0 or 1"):
            sb._female(bad)
    for year in (2023.0, True):
        with pytest.raises(BackcastInputError, match="income year must be an integer"):
            sb.read_asec_year_frame("/nonexistent.h5", year)

    class Year(int):
        pass

    with pytest.raises(BackcastInputError, match=r"2023 \(a Year\)"):
        sb.read_asec_year_frame("/nonexistent.h5", Year(2023))
    with pytest.raises(BackcastInputError, match="The ASEC H5 is a path, not"):
        sb.read_asec_year_frame(5, 2023)


def test_survey_years_and_names_are_read_where_they_enter(frames):
    """The round-19 table. A survey year's income year, its class and the
    quantity names were taken as given."""

    class Year(int):
        pass

    base, target = frames
    with pytest.raises(BackcastInputError, match="must be an integer"):
        sb.SurveyYear(frame=base.frame, income_year=Year(BASE))
    with pytest.raises(BackcastInputError, match="frame is a Frame"):
        sb.SurveyYear(frame=None, income_year=BASE)

    class Later(sb.SurveyYear):
        pass

    later = Later(frame=target.frame, income_year=target.income_year)
    with pytest.raises(BackcastInputError, match="is a SurveyYear, not a Later"):
        sb.survey_backcast_inputs(base, later)
    with pytest.raises(BackcastInputError, match="not one string"):
        sb.survey_backcast_actuals(
            base, target, source=SOURCE, quantities="census_population_total"
        )
    # Only registered quantities: a tax-unit or SPM-unit quantity reads raw
    # columns the reader does not check.
    for name in ("soi_wages", "fns_snap_households"):
        with pytest.raises(BackcastInputError, match="only its registered quantities"):
            sb.survey_backcast_actuals(
                base,
                target,
                source=SOURCE,
                quantities=("census_population_total", name),
            )
    some = sb.survey_backcast_actuals(
        base, target, source=SOURCE, quantities=("census_population_total",)
    )
    assert {actual.quantity for actual in some} == {"census_population_total"}


@pytest.mark.parametrize(
    "kind",
    [int, float, *_NUMPY_INTEGER_TYPES, *_NUMPY_FLOAT_TYPES],
    ids=lambda kind: kind.__name__,
)
def test_every_accepted_code_type_converts_unchanged(kind):
    """The round-18 review's microcosm#1954 finding. The raw guard accepted a whole
    Fraction(64) or Decimal("2"), which the carried inputs convert with
    pandas. The guard now accepts only the types this test runs through the
    carried inputs' own conversion (``pd.to_numeric`` and an integer cast)
    and finds unchanged, in an object column and in a column of the type's
    own dtype."""
    for person in (
        pd.DataFrame(
            {
                "A_AGE": pd.Series([kind(64), 30], dtype=object),
                "A_SEX": pd.Series([kind(2), 1], dtype=object),
            }
        ),
        pd.DataFrame(
            {
                "A_AGE": np.array([64, 30]).astype(kind),
                "A_SEX": np.array([2, 1]).astype(kind),
            }
        ),
    ):
        sb._require_raw_age_and_sex(person)
        assert cps_carried._integer_source(person, "A_AGE").tolist() == [64, 30]
        assert cps_carried._integer_source(person, "A_SEX").tolist() == [2, 1]
        assert cps_carried._source(person, "A_AGE").tolist() == [64.0, 30.0]


def _rewrite(path: Path, *, person=None, household=None) -> None:
    """Rewrite a synthetic ASEC file after editing its tables in place."""
    person = pd.read_hdf(path, "person") if person is None else person
    household = pd.read_hdf(path, "household") if household is None else household
    person.to_hdf(path, key="person", mode="w")
    household.to_hdf(path, key="household", mode="a")


def test_the_reader_refuses_a_missing_household_weight(tmp_path):
    """Sol's round-21 finding on microcosm#1954. Unit construction read a
    missing HSUP_WGT as 0, so a household that lost its weight vanished from
    every count and total. The reader now refuses it by column, as it
    refuses every raw value unit construction or the carried inputs would
    coerce or fill."""
    path = tmp_path / "census_cps_2018.h5"
    _write_asec(path, old_weight=1.0, growth=1.0)
    household = pd.read_hdf(path, "household")
    household["HSUP_WGT"] = household["HSUP_WGT"].astype(float)
    household.loc[0, "HSUP_WGT"] = np.nan
    _rewrite(path, household=household)
    with pytest.raises(
        BackcastInputError, match="household HSUP_WGT has 1 value that is"
    ):
        sb.read_asec_year_frame(path, BASE)


def _raw_tables(*, relationship: bool = False) -> dict[str, pd.DataFrame]:
    """Two persons in two households, every raw column valid. With
    ``relationship``, the file has no A_EXPRRP, so unit construction's
    relationship recode reads the line, spouse and parent codes too."""
    person = pd.DataFrame(
        {
            "PERIDNUM": ["1-1", "2-1"],
            "PH_SEQ": [1, 2],
            "A_LINENO": [1, 1],
            "A_SPOUSE": [0, 0],
            "PEPAR1": [-1, 0],
            "PEPAR2": [-1, 1],
            "A_AGE": [30, 70],
            "A_SEX": [1, 2],
            "SS_VAL": [0.0, 20_000.0],
            "RESNSS1": [0, 1],
            "RESNSS2": [0, 0],
        }
    )
    if not relationship:
        person["A_EXPRRP"] = [2, 2]
    household = pd.DataFrame(
        {
            "H_SEQ": [1, 2],
            "HSUP_WGT": [100.0, 0.0],
            "GESTFIPS": [6, 6],
            "H_TENURE": [1, 1],
        }
    )
    return {"person": person, "household": household}


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        ("household", "HSUP_WGT", np.nan),
        ("household", "HSUP_WGT", np.inf),
        ("household", "HSUP_WGT", -1.0),
        ("household", "HSUP_WGT", "100"),
        ("household", "HSUP_WGT", True),
        ("household", "HSUP_WGT", Decimal("100")),
        ("household", "HSUP_WGT", 2**53 + 1),
        ("household", "GESTFIPS", 6.5),
        ("household", "GESTFIPS", -6),
        ("person", "SS_VAL", np.nan),
        ("person", "SS_VAL", -1.0),
        ("person", "RESNSS1", 1.5),
        ("person", "RESNSS1", np.nan),
        ("person", "RESNSS2", -1),
        ("person", "RESNSS2", 2**63),
        ("person", "RESNSS1", 2**53 + 1),
        ("household", "GESTFIPS", 2.0**54),
        ("person", "A_SPOUSE", -1),
        ("person", "PEPAR1", -2),
        ("person", "A_LINENO", 2**53 + 1),
    ],
)
def test_raw_columns_are_refused_where_they_would_be_coerced(table, column, value):
    """Round-22 ruling 3: a missing, nonfinite, negative, non-numeric or
    lossy value in a raw column unit construction or the carried inputs
    coerce or fill is refused by column, never read as 0 or rounded: a code
    above 2**53 too, since its readers take it through float64."""
    tables = _raw_tables()
    frame = tables[table]
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(
        BackcastInputError, match=f"{table} {column} has 1 value that is"
    ):
        sb._require_raw_columns(tables)


@pytest.mark.parametrize(
    ("table", "column", "values"),
    [
        ("person", "RESNSS1", np.array([0, 2**53 + 1], dtype=np.int64)),
        ("person", "RESNSS2", np.array([0, 2**53 + 1], dtype=np.uint64)),
        ("household", "GESTFIPS", np.array([6.0, 2.0**53 + 2])),
        ("household", "HSUP_WGT", np.array([100, 2**53 + 1], dtype=np.int64)),
        ("household", "H_SEQ", np.array([1.0, 2.0**53 + 2])),
        ("person", "PH_SEQ", np.array([1, 2**53 + 1], dtype=np.int64)),
    ],
)
def test_typed_raw_columns_are_refused_just_past_their_bounds(table, column, values):
    """Each bound on the integer and float paths, just outside, with no cast
    to object: a code or household id past 2**53, which its readers take
    through float64, and an integer weight a float rounds."""
    tables = _raw_tables()
    tables[table][column] = values
    with pytest.raises(
        BackcastInputError, match=f"{table} {column} has 1 value that is"
    ):
        sb._require_raw_columns(tables)


def test_household_ids_of_different_types_past_2_53_are_refused():
    """Round-22b pre-review P0: unit construction joins persons to
    households through float64 when PH_SEQ and H_SEQ differ in type, so a
    person whose PH_SEQ is 2**53 + 1 took the weight and state of household
    2**53 and the pool's orphan check passed. Ids past 2**53 are refused;
    ids up to 2**53 of either type join exactly and pass."""
    tables = _raw_tables()
    tables["household"]["H_SEQ"] = np.array([2.0**53, 5.0])
    tables["person"]["PH_SEQ"] = np.array([2**53 + 1, 5], dtype=np.int64)
    with pytest.raises(BackcastInputError, match="person PH_SEQ has 1 value"):
        sb._require_raw_columns(tables)
    tables["person"]["PH_SEQ"] = np.array([2**53, 5], dtype=np.int64)
    sb._require_raw_columns(tables)


def test_raw_columns_accept_values_just_inside_their_bounds():
    """Just inside each bound: a weight of 0 and of 2**53, a whole float
    code, a code of 2**53, a parent code of -1 (none) and an integer person
    id."""
    tables = _raw_tables(relationship=True)
    tables["household"]["HSUP_WGT"] = np.array([0, 2**53], dtype=np.int64)
    tables["person"]["RESNSS1"] = [0.0, 1.0]
    tables["person"]["RESNSS2"] = np.array([0, 2**53], dtype=np.uint64)
    tables["household"]["GESTFIPS"] = [6.0, 2.0**53]
    tables["person"]["PERIDNUM"] = np.array([11, 12], dtype=np.int64)
    sb._require_raw_columns(tables)
    for kind in _NUMPY_FLOAT_TYPES:
        tables = _raw_tables()
        tables["household"]["HSUP_WGT"] = np.array([1.5, 0.0], dtype=kind)
        sb._require_raw_columns(tables)


def test_relationship_codes_are_checked_in_every_file():
    """Round-22 pre-review P3: unit construction's marital units read the
    line and spouse codes in every file (a missing or negative one as 0),
    and its tax units the parent codes, not only when the file has no
    A_EXPRRP. A parent code of -1 (no parent) passes; -2, a fraction, a
    negative spouse line and a missing line number are refused, with
    A_EXPRRP and without it."""
    for column, value in (
        ("PEPAR1", -2),
        ("PEPAR2", 0.5),
        ("A_SPOUSE", -1),
        ("A_LINENO", np.nan),
    ):
        for relationship in (True, False):
            tables = _raw_tables(relationship=relationship)
            tables["person"][column] = tables["person"][column].astype(object)
            tables["person"].loc[0, column] = value
            with pytest.raises(
                BackcastInputError, match=f"person {column} has 1 value"
            ):
                sb._require_raw_columns(tables)


def test_a_repeated_or_missing_household_id_is_refused():
    """Round-22 pre-review P0: unit construction keeps the first household
    row of a repeated H_SEQ, so both households' persons took its weight
    (and state), and it matches a missing H_SEQ to a missing PH_SEQ. Each
    is refused by name; distinct ids pass."""
    tables = _raw_tables()
    tables["household"]["H_SEQ"] = [7, 7]
    tables["person"]["PH_SEQ"] = [7, 7]
    with pytest.raises(BackcastInputError, match="H_SEQ has 0 missing and 2 repeated"):
        sb._require_raw_columns(tables)
    tables = _raw_tables()
    tables["household"]["H_SEQ"] = [1.0, np.nan]
    tables["person"]["PH_SEQ"] = [1.0, np.nan]
    with pytest.raises(BackcastInputError, match="H_SEQ has 1 missing and 0 repeated"):
        sb._require_raw_columns(tables)
    sb._require_raw_columns(_raw_tables())


@pytest.mark.skipif(
    sys.platform != "linux", reason="long double is wider than float64 on Linux"
)
def test_a_long_double_the_reader_would_round_is_refused():
    """Round-22 pre-review P1 (Linux): a long double weight or amount passed
    the finite and nonnegative check and was rounded to float64 by its
    reader. Such a column is read value by value: a value float64 holds
    passes, one it does not is refused. It skips only off Linux, and on
    Linux it first asserts that a long double is wider than float64, so it
    cannot skip there silently."""
    assert np.finfo(np.longdouble).nmant > 52
    tables = _raw_tables()
    tables["household"]["HSUP_WGT"] = np.array([1.5, 0.0], dtype=np.longdouble)
    sb._require_raw_columns(tables)
    lossy = np.longdouble(1) + np.longdouble(2) ** -60
    tables["household"]["HSUP_WGT"] = np.array([lossy, 0.0], dtype=np.longdouble)
    with pytest.raises(BackcastInputError, match="household HSUP_WGT has 1 value"):
        sb._require_raw_columns(tables)
    tables = _raw_tables()
    tables["person"]["SS_VAL"] = np.array(
        [0, np.longdouble(20_000) + np.longdouble(2) ** -40], dtype=np.longdouble
    )
    with pytest.raises(BackcastInputError, match="person SS_VAL has 1 value"):
        sb._require_raw_columns(tables)


def test_absent_carried_columns_and_unreadable_ids_are_refused():
    """The carried inputs read an absent SS_VAL, RESNSS1 or RESNSS2 as all
    zeros, and unit construction reads PERIDNUM as text, where a missing id
    stays missing and a float reads as its float text (1e16 as "1e+16"),
    matching no integer id: each is refused by name."""
    for column in ("SS_VAL", "RESNSS1", "RESNSS2"):
        tables = _raw_tables()
        tables["person"] = tables["person"].drop(columns=[column])
        with pytest.raises(BackcastInputError, match=f"person table has no {column}"):
            sb._require_raw_columns(tables)
    for value in (None, np.nan, 1.0e16, True):
        tables = _raw_tables()
        tables["person"]["PERIDNUM"] = tables["person"]["PERIDNUM"].astype(object)
        tables["person"].loc[0, "PERIDNUM"] = value
        with pytest.raises(BackcastInputError, match="PERIDNUM has 1 value that is"):
            sb._require_raw_columns(tables)


def _grid(year: int, cells: dict[tuple[int, bool], float]) -> pd.DataFrame:
    rows = [
        {"year": year, AGE_CELL_COLUMN: age, "is_female": female, "count": count}
        for (age, female), count in sorted(cells.items())
    ]
    return pd.DataFrame(rows)


def test_two_years_must_hold_the_same_age_and_sex_cells(tmp_path, frames):
    """Round-22 ruling 4. Both years must hold the same cells, each with
    positive weight in both or in neither. A cell one year holds and the
    other does not would give the projection different cells by year, which
    every reader now refuses; the survey inputs refuse it first by name, and
    a cell with positive weight in one year only, before a projection is
    built. A cell of zero weight only in both years passes."""
    base_counts = _grid(BASE, {(5, False): 2.0, (5, True): 3.0, (6, False): 0.0})
    sb._require_same_grid(
        base_counts,
        BASE,
        _grid(TARGET, {(5, False): 1.0, (5, True): 4.0, (6, False): 0.0}),
        TARGET,
    )
    for cells, match in (
        (
            {(5, False): 1.0, (6, False): 0.0},
            r"age cell 5, female \(positive weight in 2018, no persons in 2023\)",
        ),
        (
            {(5, False): 1.0, (5, True): 0.0, (6, False): 0.0},
            r"age cell 5, female \(positive weight in 2018, zero weight only in 2023\)",
        ),
        (
            {(5, False): 1.0, (5, True): 1.0},
            r"age cell 6, male \(zero weight only in 2018, no persons in 2023\)",
        ),
    ):
        with pytest.raises(BackcastInputError, match=match):
            sb._require_same_grid(base_counts, BASE, _grid(TARGET, cells), TARGET)
    # Through the survey inputs: a later file with nobody aged 5.
    path = tmp_path / "census_cps_2023.h5"
    _write_asec(path, old_weight=1.3, growth=1.2)
    person = pd.read_hdf(path, "person")
    household = pd.read_hdf(path, "household")
    kept = person["A_AGE"] != 5
    _rewrite(
        path,
        person=person[kept].reset_index(drop=True),
        household=household[
            household["H_SEQ"].isin(person.loc[kept, "PH_SEQ"])
        ].reset_index(drop=True),
    )
    target = sb.read_asec_year_frame(path, TARGET)
    with pytest.raises(BackcastInputError, match="hold different age-by-sex cells"):
        sb.survey_backcast_inputs(frames[0], target)


@pytest.mark.parametrize("kind", ["int64", "uint64", "float64"])
def test_ids_stored_as_int64_uint64_or_float64_pass(kind):
    """Round 22b (Sol r22): household and person ids are read as the file
    stores them only as NumPy int64, uint64 or float64, which hold every
    whole id up to 2**53 exactly and match in every pairing."""
    tables = _raw_tables()
    tables["household"]["H_SEQ"] = np.array([1, 2], dtype=kind)
    tables["person"]["PH_SEQ"] = np.array([1, 2], dtype=kind)
    sb._require_raw_columns(tables)


@pytest.mark.parametrize("table", ["household", "person"])
@pytest.mark.parametrize(
    "storage",
    ["int32", "uint32", "float32", "object", "category", "Int64"],
)
def test_ids_stored_any_other_way_are_refused_by_name(table, storage):
    """Round 22b (Sol r22): a float16 id rounded 2049 to 2048 and joined a
    person to the wrong household. Any id storage but int64, uint64 and
    float64 is refused by name, naming the column and its type: narrower
    integers and floats, an object column of Python ints, a categorical and
    a pandas extension type."""
    tables = _raw_tables()
    column = "H_SEQ" if table == "household" else "PH_SEQ"
    if storage == "object":
        tables[table][column] = pd.Series([1, 2], dtype=object)
        assert all(type(value) is int for value in tables[table][column])
    else:
        tables[table][column] = tables[table][column].astype(storage)
    with pytest.raises(
        BackcastInputError,
        match=f"The survey file's {table} {column} is stored as "
        f"{tables[table][column].dtype}",
    ):
        sb._require_raw_columns(tables)


LEAST_WEIGHT = 100 * 2.0**-1022


@pytest.mark.parametrize("weight", [0.0, LEAST_WEIGHT, 2.0**53])
def test_household_weights_at_their_bounds_pass(weight):
    """Round 22b (Sol r22): 0, 100·2**-1022 (the least raw weight whose
    scaled weight is a normal float) and 2**53 pass, as float64 and as a
    Python float in an object column."""
    assert LEAST_WEIGHT * 0.01 >= 2.0**-1022
    for storage in ("float64", "object"):
        tables = _raw_tables()
        tables["household"]["HSUP_WGT"] = pd.Series([weight, 100.0], dtype=storage)
        sb._require_raw_columns(tables)


@pytest.mark.parametrize(
    "weight",
    [
        2.0**-1074,
        float(np.nextafter(LEAST_WEIGHT, 0.0)),
        float(np.nextafter(2.0**53, math.inf)),
    ],
    ids=["least-subnormal", "below-least", "above-2-53"],
)
def test_household_weights_past_their_bounds_are_refused(weight):
    """Round 22b (Sol r22): a raw weight above 0 and below 100·2**-1022
    scaled to a subnormal float, and a weight past 2**53 is past the cap;
    each is refused by name, as float64 and as a Python float in an object
    column."""
    assert float(np.nextafter(LEAST_WEIGHT, 0.0)) * 0.01 < 2.0**-1022
    for storage in ("float64", "object"):
        tables = _raw_tables()
        tables["household"]["HSUP_WGT"] = pd.Series([weight, 100.0], dtype=storage)
        if storage == "object":
            assert type(tables["household"]["HSUP_WGT"][0]) is float
        with pytest.raises(
            BackcastInputError,
            match=r"household HSUP_WGT has 1 value that is above 0 and below "
            r"100 \* 2\*\*-1022, or above 2\*\*53",
        ):
            sb._require_raw_columns(tables)


def test_a_long_double_weight_is_compared_exactly():
    """Round 22b: a long double weight is compared with the bounds by its
    exact value, where long doubles are wider than float64."""
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip("long double is float64 on this platform")
    tables = _raw_tables()
    tables["household"]["HSUP_WGT"] = np.array(
        [np.longdouble(2.0**-1074), 0.0], dtype=np.longdouble
    )
    with pytest.raises(BackcastInputError, match="HSUP_WGT has 1 value that is above"):
        sb._require_raw_columns(tables)
    tables["household"]["HSUP_WGT"] = np.array(
        [np.longdouble(LEAST_WEIGHT), 0.0], dtype=np.longdouble
    )
    sb._require_raw_columns(tables)


def test_an_unrelated_extra_person_column_passes(tmp_path):
    """Round 22b (Sol r22): a raw person column the carried inputs do not
    derive passes through unit construction and is read as given."""
    path = tmp_path / "census_cps_2018.h5"
    _write_asec(path, old_weight=1.0, growth=1.0)
    person = pd.read_hdf(path, "person")
    person["EXTRA_CODE"] = 1
    _rewrite(path, person=person)
    survey = sb.read_asec_year_frame(path, BASE)
    assert "EXTRA_CODE" in survey.frame.person.columns


@pytest.mark.parametrize("column", ["age", "is_female", "social_security_retirement"])
def test_a_pooled_column_the_carried_inputs_derive_is_refused(tmp_path, column):
    """Round 22b (Sol r22): the carried inputs keep a column they find, so a
    raw person column named for a carried input stood in for the value they
    derive (a social_security_retirement of 0 hid every retirement payment).
    The pooled frame is checked just before the carried inputs run, and
    every such column is named."""
    path = tmp_path / "census_cps_2018.h5"
    _write_asec(path, old_weight=1.0, growth=1.0)
    person = pd.read_hdf(path, "person")
    person[column] = 0
    _rewrite(path, person=person)
    with pytest.raises(
        BackcastInputError,
        match=f"already holds 1 column the carried inputs derive: person {column}\\.",
    ):
        sb.read_asec_year_frame(path, BASE)


def test_qualified_dividend_share_follows_income_year(tmp_path):
    # Issue #2095: one 0.448 share for every year understated
    # qualified dividends. 2022 -> 0.760, 2023 -> 0.667.
    path_2022 = tmp_path / "census_cps_2022.h5"
    path_2023 = tmp_path / "census_cps_2023.h5"
    _write_asec(path_2022, old_weight=1.0, growth=1.0, div_val=1000.0)
    _write_asec(path_2023, old_weight=1.0, growth=1.0, div_val=1000.0)
    person_2022 = sb.read_asec_year_frame(path_2022, 2022).frame.person
    person_2023 = sb.read_asec_year_frame(path_2023, 2023).frame.person
    assert person_2022["qualified_dividend_income"].mean() == pytest.approx(760.0)
    assert person_2022["non_qualified_dividend_income"].mean() == pytest.approx(240.0)
    assert person_2023["qualified_dividend_income"].mean() == pytest.approx(667.0)
    assert person_2023["non_qualified_dividend_income"].mean() == pytest.approx(333.0)
