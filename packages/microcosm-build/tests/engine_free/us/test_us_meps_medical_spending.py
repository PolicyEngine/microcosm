"""MEPS medical spending by payer: donors, recipients, draw and comparison."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import meps_medical_spending as stage
from microcosm.build.us_runtime.spm_role_source import ASEC_SPM_ROLE_SOURCES
from test_support.paths import paths_for

PAYERS = list(stage.PAYER_COLUMNS)
MEDICAID = "meps_medicaid_paid_medical_spending"


def _meps_rows(rows: int = 3, **overrides) -> pd.DataFrame:
    """HC-256 rows for healthy, privately insured adults with known amounts."""

    values = {column: [0] * rows for column in stage._MEPS_COLUMNS}
    values |= {
        "DUPERSID": [f"{i:010d}" for i in range(rows)],
        "PERWT24F": [1000.0] * rows,
        "VARSTR": [2001] * rows,
        "VARPSU": [1 + i % 2 for i in range(rows)],
        "AGELAST": [40] * rows,
        "SEX": [1] * rows,
        **{column: [2] * rows for column in stage._MEPS_COVERAGE},
        **{column: [2] * rows for column in stage._MEPS_DIFFICULTIES},
        **{column: [2] * rows for column in stage._MEPS_HEALTH},
        "PRVEV24": [1] * rows,
    }
    values |= overrides
    return pd.DataFrame(values)


def _asec_rows(rows: int = 3, **overrides) -> pd.DataFrame:
    values = {
        "PERIDNUM": [f"{i:022d}" for i in range(rows)],
        "PH_SEQ": list(range(1, rows + 1)),
        "P_SEQ": [1] * rows,
        "A_LINENO": [1] * rows,
        "A_AGE": [40] * rows,
        "HEA": [2] * rows,
        "SSI_YN": [2] * rows,
        **{column: [2] * rows for column in stage._ASEC_COVERAGE},
        **{column: [2] * rows for column in stage._ASEC_COVERAGE.values()},
        **{column: [2] * rows for column in stage._ASEC_DIFFICULTIES},
    }
    values |= overrides
    return pd.DataFrame(values)


# --- Donors -----------------------------------------------------------------


def test_every_meps_payer_lands_in_one_output_and_the_total_is_their_sum():
    sources = [source for group in stage.PAYER_COLUMNS.values() for source in group]
    assert len(sources) == len(set(sources)) == 10
    amounts = {source: [2**i] * 3 for i, source in enumerate(sources)}
    donors = stage.meps_medical_spending_donors(
        _meps_rows(**amounts, TOTEXP24=[2**10 - 1] * 3)
    )
    row = donors.iloc[0]
    assert row["meps_out_of_pocket_medical_spending"] == amounts["TOTSLF24"][0]
    assert row["meps_private_paid_medical_spending"] == amounts["TOTPRV24"][0]
    assert row["meps_medicare_paid_medical_spending"] == amounts["TOTMCR24"][0]
    assert row[MEDICAID] == amounts["TOTMCD24"][0]
    assert row[stage.TOTAL_COLUMN] == 2**10 - 1 == row[PAYERS].sum()


def test_total_may_differ_from_meps_by_rounding_only():
    kept = stage.meps_medical_spending_donors(
        _meps_rows(TOTSLF24=[100] * 3, TOTEXP24=[103] * 3)
    )
    assert kept[stage.TOTAL_COLUMN].tolist() == [100.0] * 3
    with pytest.raises(ValueError, match="do not sum to TOTEXP24"):
        stage.meps_medical_spending_donors(
            _meps_rows(TOTSLF24=[100] * 3, TOTEXP24=[106] * 3)
        )


def test_respondents_outside_the_2024_population_are_not_donors():
    donors = stage.meps_medical_spending_donors(_meps_rows(PERWT24F=[0.0, 5.0, 7.0]))
    assert donors.weight.tolist() == [5.0, 7.0]
    with pytest.raises(ValueError, match="no positive-weight"):
        stage.meps_medical_spending_donors(_meps_rows(PERWT24F=[0.0] * 3))


@pytest.mark.parametrize(
    ("age", "held", "coverage"),
    [
        (40, (), 0),
        (40, ("PRVEV24",), 1),
        (40, ("MCREV24",), 2),
        (40, ("MCDEV24",), 4),
        (70, ("PRVEV24", "MCREV24", "MCDEV24"), 7),
        (40, ("TRIEV24",), 8),
        (40, ("VAEV24",), 8),
        (40, ("TRIEV24", "MCDEV24"), 4),
        (18, ("MCREV24",), 4),
        (18, ("MCREV24", "PRVEV24"), 1),
        (18, ("MCREV24", "MCDEV24"), 4),
        (19, ("MCREV24",), 2),
    ],
)
def test_coverage_classes(age, held, coverage):
    flags = {c: [1 if c in held else 2] * 3 for c in stage._MEPS_COVERAGE}
    donors = stage.meps_medical_spending_donors(_meps_rows(AGELAST=[age] * 3, **flags))
    assert donors.coverage.tolist() == [coverage] * 3


def test_health_reads_the_latest_answered_round():
    donors = stage.meps_medical_spending_donors(
        _meps_rows(RTHLTH53=[1, -1, -1], RTHLTH42=[5, 4, -1], RTHLTH31=[5, 1, -1])
    )
    assert donors.poor_health.tolist() == [0, 1, 0]


def test_unknown_coverage_code_is_refused():
    with pytest.raises(ValueError, match="MCDEV24 has codes outside"):
        stage.meps_medical_spending_donors(_meps_rows(MCDEV24=[1, 2, -8]))


def _pinned_zip(raw: pd.DataFrame):
    stream = io.BytesIO()
    raw.to_stata(stream, write_index=False)
    member = stream.getvalue()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("toy.dta", member)
    return archive.getvalue(), stage.MepsPublicFile(
        name="toy",
        year=2024,
        url="https://example.invalid/toy.zip",
        zip_sha256=hashlib.sha256(archive.getvalue()).hexdigest(),
        member="toy.dta",
        member_sha256=hashlib.sha256(member).hexdigest(),
        rows=len(raw),
    )


def test_public_file_is_verified_cached_and_loaded(tmp_path, monkeypatch):
    payload, pin = _pinned_zip(_meps_rows())
    source = tmp_path / "toy.zip"
    source.write_bytes(payload)
    monkeypatch.setattr(
        stage.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network call")
    )
    path = stage.fetch_meps_public_file(pin, source=source, cache_dir=tmp_path / "c")
    assert stage.fetch_meps_public_file(pin, cache_dir=tmp_path / "c") == path
    assert len(stage.load_meps_medical_spending_donors(path, pin)) == 3

    for bad in ("zip_sha256", "member_sha256"):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            stage.fetch_meps_public_file(
                replace(pin, **{bad: "0" * 64}), source=source, cache_dir=tmp_path / bad
            )
        assert not (tmp_path / bad / "toy.dta").exists()
    with pytest.raises(ValueError, match="expected 4"):
        stage.load_meps_medical_spending_donors(path, replace(pin, rows=4))


# --- Recipients -------------------------------------------------------------


def test_both_surveys_give_one_person_the_same_predictors():
    """One description, coded each survey's way, must land in the same cell."""

    meps = stage.meps_medical_spending_donors(
        _meps_rows(
            AGELAST=[40, 70, 10],
            PRVEV24=[1, 2, 2],
            MCREV24=[2, 1, 2],
            MCDEV24=[2, 1, 1],
            DFWLKC42=[1, 2, 1],
            SSIP24X=[0, 9000, 9000],
            RTHLTH53=[4, 2, 5],
        )
    )
    asec = stage.asec_medical_spending_predictors(
        _asec_rows(
            A_AGE=[40, 70, 10],
            GRP=[1, 2, 2],
            MCARE=[2, 1, 2],
            CAID=[2, 1, 2],
            PCHIP=[2, 2, 1],
            PEDISPHY=[1, 2, -1],
            SSI_YN=[2, 1, 0],
            HEA=[4, 2, 5],
        )
    )
    predictors = list(stage.PREDICTORS)
    pd.testing.assert_frame_equal(meps[predictors], asec[predictors], check_dtype=False)
    assert asec.coverage.tolist() == [1, 6, 4]
    # Difficulties and SSI are asked from 15, so a child of 10 carries neither.
    assert asec.disabled.tolist() == [1, 0, 0]
    assert asec.ssi.tolist() == [0, 1, 0]


@pytest.mark.parametrize("column", ["MIL", "CHAMPVA", "VACARE"])
def test_military_care_counts_only_without_other_coverage(column):
    alone = stage.asec_medical_spending_predictors(_asec_rows(**{column: [1] * 3}))
    beside = stage.asec_medical_spending_predictors(
        _asec_rows(**{column: [1] * 3, "DIR": [1] * 3})
    )
    assert alone.coverage.tolist() == [8] * 3
    assert beside.coverage.tolist() == [1] * 3


def test_infant_born_after_the_year_takes_coverage_at_interview():
    raw = _asec_rows(A_AGE=[0] * 3, NOW_CAID=[1] * 3)
    for column in stage._ASEC_COVERAGE:
        raw[column] = [0, 2, 0]
    assert stage.asec_medical_spending_predictors(raw).coverage.tolist() == [4, 0, 4]


@pytest.mark.parametrize(
    ("column", "value"),
    [("CAID", 3), ("HEA", 0), ("SSI_YN", 9), ("PEDISDRS", 0), ("GRP", np.nan)],
)
def test_unknown_asec_codes_are_refused(column, value):
    raw = _asec_rows()
    raw[column] = [value, *raw[column][1:]]
    with pytest.raises(ValueError, match=f"ASEC {column} has codes outside"):
        stage.asec_medical_spending_predictors(raw)


@pytest.fixture
def pooled(tmp_path):
    """Two pinned toy ASEC years and a build that pools them, out of order."""

    sources, pins = {}, {}
    for year, caid in ((2023, [1, 2, 2]), (2024, [2, 1, 2])):
        path = tmp_path / f"{year}.csv"
        _asec_rows(CAID=caid).to_csv(path, index=False)
        sources[year] = path
        pins[year] = replace(
            ASEC_SPM_ROLE_SOURCES[year],
            csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            csv_size_bytes=path.stat().st_size,
        )
    persons = pd.DataFrame(
        {
            "source_year": [2024, 2023, 2024, 2023],
            "PERIDNUM": [f"{i:022d}" for i in (1, 0, 0, 2)],
            "source_household_id": [2, 1, 1, 3],
            "P_SEQ": 1,
            "A_LINENO": 1,
            "A_AGE": 40,
        },
        index=[11, 7, 5, 3],
    )
    return persons, sources, pins


def test_persons_join_their_own_source_year(pooled):
    persons, sources, pins = pooled
    got = stage.person_medical_spending_predictors(persons, sources, pins=pins)
    assert got.coverage.to_dict() == {11: 4, 7: 4, 5: 0, 3: 0}
    assert got.index.tolist() == persons.index.tolist()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("PERIDNUM", "9" * 22, "lacks 1 of the build's persons"),
        ("A_AGE", 41, "A_AGE differs from A_AGE"),
        ("source_household_id", 9, "PH_SEQ differs from source_household_id"),
        ("source_year", 2025, "give a pinned ASEC file for each"),
    ],
)
def test_a_person_the_census_file_does_not_confirm_is_refused(
    pooled, column, value, message
):
    persons, sources, pins = pooled
    persons.loc[11, column] = value
    with pytest.raises(ValueError, match=message):
        stage.person_medical_spending_predictors(persons, sources, pins=pins)


# --- Draw -------------------------------------------------------------------


def _people(draw, size: int, coverages) -> pd.DataFrame:
    def column(values):
        return draw(st.lists(st.sampled_from(values), min_size=size, max_size=size))

    held = column(coverages)
    return stage._predictors(
        age=pd.Series(column([0, 10, 17, 30, 50, 70, 90])),
        private=pd.Series([bool(c & 1) for c in held]),
        medicare=pd.Series([bool(c & 2) for c in held]),
        medicaid=pd.Series([bool(c & 4) for c in held]),
        military=pd.Series([c == 8 for c in held]),
        difficulty=pd.Series(column([False, False, True])),
        ssi=pd.Series(column([False, False, True])),
        poor_health=pd.Series(column([False, False, True])),
    )


@st.composite
def _donors(draw, smallest: int = 8):
    count = draw(st.integers(smallest, 90))
    donors = _people(draw, count, [0, 1, 4])
    amounts = st.lists(
        st.sampled_from([0, 0, 1, 250, 90_000]), min_size=count, max_size=count
    )
    for payer in PAYERS:
        donors[payer] = np.asarray(draw(amounts), float)
    donors[stage.TOTAL_COLUMN] = donors[PAYERS].sum(axis=1)
    weights = st.lists(
        st.sampled_from([1.0, 900.0, 40_000.0]), min_size=count, max_size=count
    )
    donors["weight"] = draw(weights)
    donors["meps_person_id"] = [f"{i:04d}" for i in range(count)]
    return donors


@st.composite
def _matches(draw):
    donors = draw(_donors())
    recipients = _people(draw, draw(st.integers(1, 30)), [0, 1, 4])
    held = set(donors.coverage)
    recipients = recipients[recipients.coverage.isin(held)]
    return donors, recipients


@settings(max_examples=60, deadline=None)
@given(match=_matches(), seed=st.integers(0, 5))
def test_every_person_copies_one_donor_with_the_same_coverage(match, seed):
    donors, people = match
    ids = [f"p{i}" for i in range(len(people))]
    got = stage.impute_meps_medical_spending(people, donors, ids, seed=seed)
    source = donors.set_index("meps_person_id").loc[got.meps_person_id]
    columns = list(stage.SPENDING_COLUMNS)
    np.testing.assert_array_equal(got[columns], source[columns])
    np.testing.assert_array_equal(source.coverage, people.coverage)
    np.testing.assert_allclose(got[PAYERS].sum(axis=1), got[stage.TOTAL_COLUMN])
    assert got.index.equals(people.index)


@settings(max_examples=40, deadline=None)
@given(match=_matches(), order=st.randoms(use_true_random=False))
def test_order_and_clones_do_not_change_a_draw(match, order):
    donors, people = match
    ids = pd.Series([f"p{i}" for i in range(len(people))], index=people.index)
    got = stage.impute_meps_medical_spending(people, donors, ids)
    shuffled = list(people.index)
    order.shuffle(shuffled)
    rows = shuffled + shuffled
    again = stage.impute_meps_medical_spending(
        people.loc[rows].reset_index(drop=True),
        donors.sample(frac=1, random_state=1),
        ids.loc[rows],
    )
    pd.testing.assert_frame_equal(again, got.loc[rows].reset_index(drop=True))


@settings(max_examples=60, deadline=None)
@given(match=_matches())
def test_rungs_serve_everyone_once_and_never_split_a_cell(match):
    donors, people = match
    served = []
    for cells in stage.donor_cells(people, donors, minimum=5):
        columns = list(stage.CELL_LADDER[cells.rung])
        last = not cells.pooled and cells.rung == len(stage.CELL_LADDER) - 1
        for row, cell in zip(cells.recipients, cells.cell, strict=True):
            pool = donors.iloc[cells.donors[cells.start[cell] : cells.stop[cell]]]
            assert len(pool) >= (1 if last else 5)
            assert (pool[columns] == people.iloc[row][columns]).all(axis=None)
        served.extend(cells.recipients)
    assert sorted(served) == list(range(len(people)))


@settings(max_examples=60, deadline=None)
@given(donors=_donors(smallest=30))
def test_pooled_cells_return_the_survey_its_own_totals(donors):
    """Donors matched to themselves keep each pooled rung's weighted totals."""

    columns = list(stage.SPENDING_COLUMNS)
    expected = stage.expected_medical_spending(donors, donors, minimum=5)
    for cells in stage.donor_cells(donors, donors, minimum=5):
        if cells.pooled:
            rows = cells.recipients
            weight = donors.weight.to_numpy()[rows, None]
            np.testing.assert_allclose(
                (expected.to_numpy()[rows] * weight).sum(axis=0),
                (donors[columns].to_numpy()[rows] * weight).sum(axis=0),
                atol=1e-3,
            )


def _cell(count: int, spending: float, prefix: str, **traits) -> pd.DataFrame:
    base = dict.fromkeys(stage.PREDICTORS, 0) | {"coverage": 4} | traits
    frame = pd.DataFrame([base] * count)
    for payer in PAYERS:
        frame[payer] = spending if payer == MEDICAID else 0.0
    frame[stage.TOTAL_COLUMN] = spending
    frame["weight"] = 1.0
    frame["meps_person_id"] = [f"{prefix}{i:03d}" for i in range(count)]
    return frame


def test_sparse_sick_cells_are_not_diluted_by_the_healthy_majority():
    healthy = _cell(200, 1_000.0, "h")
    sick = [
        _cell(12, 90_000.0, f"s{band}", poor_health=1, age_band=band) for band in (2, 3)
    ]
    donors = pd.concat([healthy, *sick], ignore_index=True)
    expected = stage.expected_medical_spending(donors, donors)
    assert set(expected[MEDICAID][200:]) == {90_000.0}
    assert set(expected[MEDICAID][:200]) == {1_000.0}


def test_draws_follow_the_survey_weights():
    donors = pd.concat([_cell(20, 0.0, "a"), _cell(20, 100.0, "b")], ignore_index=True)
    donors["weight"] = [1.0] * 20 + [3.0] * 20
    people = pd.concat([donors[list(stage.PREDICTORS)]] * 200, ignore_index=True)
    got = stage.impute_meps_medical_spending(people, donors, range(len(people)))
    assert stage.expected_medical_spending(people, donors)[MEDICAID].eq(75.0).all()
    # 8,000 draws of a 0.75 share: four standard errors is 0.019.
    assert got[MEDICAID].gt(0).mean() == pytest.approx(0.75, abs=0.019)


def test_the_draw_refuses_what_it_cannot_match():
    donors = _cell(30, 1.0, "a")
    people = donors[list(stage.PREDICTORS)].iloc[:2]
    with pytest.raises(ValueError, match="coverage no MEPS donor has"):
        stage.impute_meps_medical_spending(people.assign(coverage=1), donors, "ab")
    with pytest.raises(ValueError, match="one identity per recipient"):
        stage.impute_meps_medical_spending(people, donors, "abc")
    with pytest.raises(ValueError, match="weights must be positive"):
        stage.impute_meps_medical_spending(people, donors.assign(weight=0.0), "ab")
    with pytest.raises(ValueError, match="must not be missing"):
        stage.impute_meps_medical_spending(people.assign(ssi=np.nan), donors, "ab")


# --- Comparison with published totals ---------------------------------------


def test_published_totals_add_up():
    anchors = stage.load_medical_spending_anchors()
    accounts = stage.national_accounts_in_meps_scope()
    published = anchors["national_accounts_2024"]["published_total_billions"]
    assert accounts.as_published[stage.TOTAL_COLUMN] == pytest.approx(
        published, abs=0.005
    )
    assert accounts.in_meps_scope[stage.TOTAL_COLUMN] == pytest.approx(
        accounts.in_meps_scope[PAYERS].sum()
    )
    assert (accounts.in_meps_scope < accounts.as_published).all()

    # The reconciliation's own totals (Tables 1 and 5).
    scope = anchors["ahrq_reconciliation_2012"]
    assert sum(scope["unadjusted_billions"].values()) == pytest.approx(2366.9, abs=0.2)
    assert sum(scope["adjusted_billions"].values()) == pytest.approx(1717.9, abs=0.2)
    macpac = anchors["macpac_fiscal_year_2024"]["billions"]
    assert sum(macpac.values()) == pytest.approx(888.617, abs=0.1)
    ages = anchors["national_accounts_by_age_2020"]["millions"]
    assert sum(map(sum, ages.values())) == pytest.approx(3_366_975, abs=10)


def test_accounts_by_age_keep_each_payer_total_and_move_chip_to_children():
    table = stage.national_accounts_by_age()
    accounts = stage.national_accounts_in_meps_scope().as_published
    np.testing.assert_allclose(table["all"], accounts.loc[table.index])
    np.testing.assert_allclose(table.loc[PAYERS].sum(), table.loc[stage.TOTAL_COLUMN])
    anchors = stage.load_medical_spending_anchors()
    chip = anchors["national_accounts_2024"]["billions"]["chip"]
    medicaid = anchors["national_accounts_by_age_2020"]["millions"]["medicaid_and_chip"]
    level = accounts[MEDICAID] - chip
    assert table.loc[MEDICAID, "0-18"] == pytest.approx(
        level * medicaid[0] / sum(medicaid) + chip
    )


def test_payer_age_table_groups_ages_as_the_accounts_do():
    ages = pd.Series([0, 18, 19, 44, 45, 64, 65, 84, 85])
    spending = pd.DataFrame(1e9, index=ages.index, columns=list(stage.SPENDING_COLUMNS))
    table = stage.payer_age_table(spending, pd.Series(2.0, index=ages.index), ages)
    assert table.loc[MEDICAID].tolist() == [4.0, 4.0, 4.0, 4.0, 2.0, 18.0]


# --- The tool ---------------------------------------------------------------


@pytest.fixture(scope="module")
def tool():
    path = (
        paths_for("microcosm-build").repository
        / "tools"
        / "build_us_meps_medical_spending.py"
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dataset(path, year: int = 2024, **person):
    columns = {
        "person_id": [1, 2],
        "person_household_id": [10, 20],
        "source_year": 2024,
        "PERIDNUM": ["0" * 22, "1" * 22],
        "source_household_id": [1, 2],
        "P_SEQ": 1,
        "A_LINENO": 1,
        "A_AGE": [3, 70],
    }
    with pd.HDFStore(path, mode="w") as store:
        store["_time_period"] = pd.Series([year])
        store["person"] = pd.DataFrame(columns | person)
        store["household"] = pd.DataFrame(
            {"household_id": [20, 10], "household_weight": [7.0, 5.0]}
        )
    return path


def test_tool_reads_household_weights_and_refuses_other_years(tool, tmp_path):
    pytest.importorskip("tables")
    assert tool.read_persons(_dataset(tmp_path / "a.h5")).weight.tolist() == [5.0, 7.0]
    with pytest.raises(ValueError, match="no uprating is defined"):
        tool.read_persons(_dataset(tmp_path / "b.h5", year=2026))
    with pytest.raises(ValueError, match="household weight"):
        tool.read_persons(_dataset(tmp_path / "c.h5", person_household_id=[10, 30]))


def test_tool_tables_compare_imputed_with_published(tool):
    donors = pd.concat([_cell(20, 5e6, "a"), _cell(20, 5e6, "b", ssi=1)])
    donors = donors.reset_index(drop=True).assign(age=10, weight=1e4)
    imputed = stage.impute_meps_medical_spending(donors, donors, donors.meps_person_id)
    tables = tool.comparison_tables(
        imputed=imputed,
        expected=stage.expected_medical_spending(donors, donors),
        weight=donors.weight,
        age=donors.age,
        predictors=donors,
        donors=donors,
    )
    payer = tables["payer"].loc["Medicaid and CHIP"]
    assert payer["Imputed, drawn"] == payer["MEPS respondents"] == 2000.0
    assert payer["Drawn / accounts published"] == pytest.approx(2000 / 879.324)
    assert tables["medicaid_group"]["Imputed, drawn"].to_dict() == {
        "Child": 1000.0,
        "Adult": 0.0,
        "Disabled": 1000.0,
        "Aged": 0.0,
        "All": 2000.0,
    }
    report = tool.render(tables, "stamp")
    assert "| Medicaid and CHIP | 2,000.0 / " in report
    assert "nan" not in report
