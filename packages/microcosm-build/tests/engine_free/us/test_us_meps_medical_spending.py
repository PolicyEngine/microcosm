"""MEPS medical spending by payer: donors, recipients, draw and comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import zipfile
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import meps_medical_spending as stage
from microcosm.build.us_runtime.spm_role_source import ASEC_SPM_ROLE_SOURCES
from test_support.paths import paths_for

PAYERS = list(stage.PAYER_COLUMNS)
MEDICAID = "meps_medicaid_paid_medical_spending"
#: Building a toy survey row by row can trip Hypothesis's input-speed check.
PROPERTY = settings(
    max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)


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
        **{column: [2] * rows for column in stage._ASEC_COVERAGE},
        **{column: [2] * rows for column in stage._ASEC_COVERAGE.values()},
        **{column: [2] * rows for column in stage._ASEC_DIFFICULTIES},
    }
    values |= overrides
    return pd.DataFrame(values)


def _engine_rows(rows: int = 3, **overrides) -> pd.DataFrame:
    """What PolicyEngine-US calculates for people it gives nothing."""

    values = {column: [False] * rows for column in stage.CALCULATED_COLUMNS}
    return pd.DataFrame(values | {"ssi": [0.0] * rows} | overrides)


def _recipients(asec: pd.DataFrame, **calculated) -> pd.DataFrame:
    return stage.asec_medical_spending_predictors(
        asec, _engine_rows(len(asec), **calculated)
    )


# --- Donors -----------------------------------------------------------------


def test_every_meps_payer_lands_in_one_output_and_the_total_is_their_sum():
    """HC-256's ten source-of-payment totals, as its codebook names them."""

    direct = {
        "TOTSLF24": "meps_out_of_pocket_medical_spending",
        "TOTPRV24": "meps_private_paid_medical_spending",
        "TOTMCR24": "meps_medicare_paid_medical_spending",
        "TOTMCD24": MEDICAID,
    }
    other = ("TOTVA24", "TOTTRI24", "TOTOFD24", "TOTSTL24", "TOTWCP24", "TOTOSR24")
    amounts = {source: 2**i for i, source in enumerate((*direct, *other))}
    raw = _meps_rows(**{k: [v] * 3 for k, v in amounts.items()}, TOTEXP24=[1023] * 3)
    row = stage.meps_medical_spending_donors(raw).iloc[0]
    for source, output in direct.items():
        assert row[output] == amounts[source]
    assert row["meps_other_paid_medical_spending"] == sum(amounts[k] for k in other)
    assert row[stage.TOTAL_COLUMN] == 1023 == row[PAYERS].sum()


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
        (40, ("GVAEV24",), 16),
        (40, ("GVAEV24", "VAEV24"), 8),
        (40, ("GVAEV24", "PRVEV24"), 1),
        (18, ("MCREV24",), 4),
        (18, ("MCREV24", "PRVEV24"), 1),
        (18, ("MCREV24", "MCDEV24"), 4),
        (18, ("MCREV24", "TRIEV24"), 8),
        (18, ("MCREV24", "GVAEV24"), 16),
        (19, ("MCREV24",), 2),
    ],
)
def test_coverage_classes_agree_between_the_surveys(age, held, coverage):
    flags = {c: [1 if c in held else 2] * 3 for c in stage._MEPS_COVERAGE}
    donors = stage.meps_medical_spending_donors(_meps_rows(AGELAST=[age] * 3, **flags))
    assert donors.coverage.tolist() == [coverage] * 3

    reported = {
        "PRVEV24": "GRP",
        "TRIEV24": "MIL",
        "VAEV24": "VACARE",
        "GVAEV24": "OTHMT",
    }
    calculated = {"MCREV24": "medicare_enrolled", "MCDEV24": "medicaid_enrolled"}
    people = _recipients(
        _asec_rows(
            A_AGE=[age] * 3, **{reported[c]: [1] * 3 for c in held if c in reported}
        ),
        **{calculated[c]: [True] * 3 for c in held if c in calculated},
    )
    assert people.coverage.tolist() == [coverage] * 3


@pytest.mark.parametrize("position", range(6))
def test_any_one_difficulty_counts_from_age_15(position):
    meps = {stage._MEPS_DIFFICULTIES[position]: [1] * 3}
    asec = {stage._ASEC_DIFFICULTIES[position]: [1] * 3}
    donors = stage.meps_medical_spending_donors(
        _meps_rows(AGELAST=[14, 15, 70], **meps)
    )
    people = _recipients(_asec_rows(A_AGE=[14, 15, 70], **asec))
    assert donors.disabled.tolist() == people.disabled.tolist() == [0, 1, 1]
    assert len(set(stage._MEPS_DIFFICULTIES)) == len(set(stage._ASEC_DIFFICULTIES)) == 6


def test_any_ssi_income_counts():
    donors = stage.meps_medical_spending_donors(_meps_rows(SSIP24X=[0, 1, 9000]))
    people = _recipients(_asec_rows(), ssi=[0.0, 0.5, 9000.0])
    assert donors.ssi.tolist() == people.ssi.tolist() == [0, 1, 1]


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
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage.load_meps_medical_spending_donors(
            path, replace(pin, member_sha256="0" * 64)
        )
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
    asec = _recipients(
        _asec_rows(
            A_AGE=[40, 70, 10], GRP=[1, 2, 2], PEDISPHY=[1, 2, -1], HEA=[4, 2, 5]
        ),
        medicare_enrolled=[False, True, False],
        medicaid_enrolled=[False, True, False],
        chip_enrolled=[False, False, True],
        ssi=[0.0, 9000.0, 9000.0],
    )
    predictors = list(stage.PREDICTORS)
    pd.testing.assert_frame_equal(meps[predictors], asec[predictors], check_dtype=False)
    assert asec.coverage.tolist() == [1, 6, 4]
    # Difficulties and SSI count from 15, so a child of 10 has neither.
    assert asec.disabled.tolist() == [1, 0, 0]
    assert asec.ssi.tolist() == [0, 1, 0]


@pytest.mark.parametrize("column", ["MIL", "CHAMPVA", "VACARE"])
def test_military_care_counts_only_without_other_coverage(column):
    alone = _recipients(_asec_rows(**{column: [1] * 3}))
    beside = _recipients(_asec_rows(**{column: [1] * 3, "NONM": [1] * 3}))
    assert alone.coverage.tolist() == [8] * 3
    assert beside.coverage.tolist() == [1] * 3


@pytest.mark.parametrize(
    ("column", "coverage"),
    [
        ("medicaid_enrolled", 4),
        ("chip_enrolled", 4),
        ("basic_health_program_enrolled", 4),
        ("or_healthier_oregon_eligible", 4),
        ("medicare_enrolled", 2),
        ("person_receives_aca", 1),
        ("aca_enrollee_without_premium", 1),
        ("co_omnisalud_eligible", 1),
        ("ssi", 0),
    ],
)
def test_each_calculated_program_sets_its_own_class(column, coverage):
    people = _recipients(_asec_rows(), **{column: [1.0, 0.0, 1.0]})
    assert people.coverage.tolist() == [coverage, 0, coverage]
    assert people.ssi.tolist() == ([1, 0, 1] if column == "ssi" else [0, 0, 0])


def test_calculated_marketplace_enrollment_replaces_the_answer_on_full_price_plans():
    """Without the build's take-up flag nobody calculates who pays full price."""

    asec = _asec_rows(MRKUN=[1, 1, 2])
    assert _recipients(asec).coverage.tolist() == [1, 1, 0]
    people = _recipients(asec, marketplace_enrolled=[True, False, True])
    assert people.coverage.tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="must be true or false"):
        _recipients(asec, marketplace_enrolled=[0.5, 0.0, 0.0])


#: CPS answers about programs PolicyEngine-US calculates, for the year and now.
ANSWERS_ABOUT_CALCULATED_PROGRAMS = [
    f"{prefix}{item}"
    for prefix in ("", "NOW_")
    for item in ("CAID", "PCHIP", "MCAID", "MCARE", "MRK", "MRKS", "DIR", "PUB", "COV")
] + ["SSI_YN", "SSI_VAL"]


@pytest.mark.parametrize("answer", ANSWERS_ABOUT_CALCULATED_PROGRAMS)
def test_a_survey_answer_about_a_calculated_program_changes_nothing(answer):
    """Whatever else reads such an answer, the match does not."""

    assert answer not in stage.ASEC_PREDICTOR_COLUMNS
    asec = _asec_rows(A_AGE=[0, 40, 70])
    pd.testing.assert_frame_equal(
        _recipients(asec.assign(**{answer: 1})), _recipients(asec)
    )


def test_infant_born_after_the_year_takes_employer_coverage_at_interview():
    raw = _asec_rows(A_AGE=[0] * 3, NOW_GRP=[1] * 3)
    for column in stage._ASEC_COVERAGE:
        raw[column] = [0, 2, 0]
    people = _recipients(raw, medicaid_enrolled=[False, True, True])
    assert people.coverage.tolist() == [1, 4, 5]


@pytest.mark.parametrize(
    ("column", "coverage"),
    [
        ("NOW_GRP", 1),
        ("NOW_MRKUN", 1),
        ("NOW_NONM", 1),
        ("NOW_MIL", 8),
        ("NOW_CHAMPVA", 8),
        ("NOW_VACARE", 8),
        ("NOW_OTHMT", 16),
    ],
)
def test_each_interview_answer_sets_an_infants_own_class(column, coverage):
    unasked = {held: [0] * 3 for held in stage._ASEC_COVERAGE}
    raw = _asec_rows(A_AGE=[0] * 3, **unasked, **{column: [1] * 3})
    assert _recipients(raw).coverage.tolist() == [coverage] * 3


@pytest.mark.parametrize(
    ("column", "value"),
    [("NONM", 3), ("HEA", 0), ("OTHMT", 9), ("PEDISDRS", 0), ("GRP", np.nan)],
)
def test_unknown_asec_codes_are_refused(column, value):
    raw = _asec_rows()
    raw[column] = [value, *raw[column][1:]]
    with pytest.raises(ValueError, match=f"ASEC {column} has codes outside"):
        _recipients(raw)


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("medicaid_enrolled", [1.0, 0.0, 0.5], "must be true or false"),
        ("medicaid_enrolled", [1.0, 0.0, 2.0], "must be true or false"),
        ("ssi", [0.0, -1.0, 0.0], "finite and nonnegative"),
        ("ssi", [0.0, np.nan, 0.0], "finite and nonnegative"),
        ("chip_enrolled", [np.nan, 0.0, 0.0], "finite and nonnegative"),
    ],
)
def test_impossible_calculated_values_are_refused(column, values, message):
    with pytest.raises(ValueError, match=message):
        _recipients(_asec_rows(), **{column: values})


def test_calculated_coverage_must_cover_the_same_people():
    asec, engine = _asec_rows(), _engine_rows()
    with pytest.raises(ValueError, match="missing columns .'ssi'"):
        stage.asec_medical_spending_predictors(asec, engine.drop(columns="ssi"))
    for other in (engine.iloc[:2], engine.iloc[::-1], engine.set_axis([1, 2, 3])):
        with pytest.raises(ValueError, match="one row per person, in their order"):
            stage.asec_medical_spending_predictors(asec, other)


@pytest.fixture
def pooled(tmp_path):
    """Two pinned toy ASEC years, a build that pools them out of order, and what the
    engine gives its persons."""

    sources, pins = {}, {}
    for year, group_plan in ((2023, [1, 2, 2]), (2024, [2, 1, 2])):
        path = tmp_path / f"{year}.csv"
        _asec_rows(GRP=group_plan).to_csv(path, index=False)
        sources[year] = path
        pins[year] = replace(
            ASEC_SPM_ROLE_SOURCES[year],
            csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            csv_size_bytes=path.stat().st_size,
        )
    persons = pd.DataFrame(
        {
            "person_id": [101, 102, 103, 104],
            "source_year": [2024, 2023, 2024, 2023],
            "PERIDNUM": [f"{i:022d}" for i in (1, 0, 0, 2)],
            "source_household_id": [2, 1, 1, 3],
            "P_SEQ": 1,
            "A_LINENO": 1,
            "A_AGE": 40,
        },
        index=[11, 7, 5, 3],
    )
    engine = _engine_rows(4, medicaid_enrolled=[True, False, True, False])
    engine["person_id"] = persons.person_id.tolist()
    return persons, sources, engine.set_axis(persons.index), pins


def test_persons_join_their_own_source_year_and_calculated_coverage(pooled):
    persons, sources, engine, pins = pooled
    got = stage.person_medical_spending_predictors(persons, sources, engine, pins=pins)
    assert got.coverage.to_dict() == {11: 5, 7: 1, 5: 4, 3: 0}
    assert got.index.tolist() == persons.index.tolist()
    # The last has the right index, but each row is another person's.
    for other in (engine.sort_index(), engine.iloc[::-1].set_axis(engine.index)):
        with pytest.raises(ValueError, match="one row per person, in their order"):
            stage.person_medical_spending_predictors(persons, sources, other, pins=pins)
    with pytest.raises(ValueError, match="missing columns .'person_id'"):
        stage.person_medical_spending_predictors(
            persons, sources, engine.drop(columns="person_id"), pins=pins
        )


def test_clones_of_one_respondent_can_hold_different_calculated_coverage(pooled):
    persons, sources, engine, pins = pooled
    clones = pd.concat([persons, persons], ignore_index=True)
    clones["person_id"] = range(8)
    given = pd.concat([engine, engine.assign(medicaid_enrolled=False)])
    given["person_id"] = range(8)
    got = stage.person_medical_spending_predictors(
        clones, sources, given.reset_index(drop=True), pins=pins
    )
    assert got.coverage.tolist() == [5, 1, 4, 0, 1, 1, 0, 0]


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("PERIDNUM", "9" * 22, "lacks 1 of the build's persons"),
        ("A_AGE", 41, "A_AGE differs from A_AGE"),
        ("source_household_id", 9, "PH_SEQ differs from source_household_id"),
        ("P_SEQ", 2, "P_SEQ differs from P_SEQ"),
        ("A_LINENO", 2, "A_LINENO differs from A_LINENO"),
        ("source_year", 2025, "give a pinned ASEC file for each"),
    ],
)
def test_a_person_the_census_file_does_not_confirm_is_refused(
    pooled, column, value, message
):
    persons, sources, engine, pins = pooled
    persons.loc[11, column] = value
    with pytest.raises(ValueError, match=message):
        stage.person_medical_spending_predictors(persons, sources, engine, pins=pins)


def _write_coverage(folder, person_id, **receipt):
    pytest.importorskip("pyarrow")
    folder.mkdir(exist_ok=True)
    table = _engine_rows(len(person_id), ssi=[float(i) for i in person_id])
    path = folder / stage.CALCULATED_COVERAGE_FILE
    table.assign(person_id=person_id).to_parquet(path, index=False)
    receipt = {
        "dataset_sha256": "d" * 64,
        "period": 2024,
        "policyengine_us": "2.145.3",
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    } | receipt
    text = json.dumps(receipt)
    (folder / stage.CALCULATED_COVERAGE_RECEIPT).write_text(text)
    return folder


def test_calculated_coverage_is_read_by_person_id(tmp_path):
    folder = _write_coverage(tmp_path / "c", [30, 10, 20])
    persons = pd.Series([10, 20, 30], index=[7, 8, 9])
    table, receipt = stage.read_calculated_coverage(folder, persons, "d" * 64)
    assert table.ssi.to_dict() == {7: 10.0, 8: 20.0, 9: 30.0}
    assert table.person_id.to_dict() == persons.to_dict()
    assert set(table.columns) == {"person_id", *stage.CALCULATED_COLUMNS}
    assert receipt["policyengine_us"] == "2.145.3"


def test_calculated_coverage_of_another_dataset_year_or_file_is_refused(tmp_path):
    persons = pd.Series([1, 2, 3])
    for receipt, message in (
        ({"dataset_sha256": "e" * 64}, "for another dataset"),
        ({"period": 2026}, "for 2026, not 2024"),
        ({"file_sha256": "0" * 64}, "differs from its receipt"),
    ):
        folder = _write_coverage(tmp_path / "c", [1, 2, 3], **receipt)
        with pytest.raises(ValueError, match=message):
            stage.read_calculated_coverage(folder, persons, "d" * 64)
    for ids in ([1, 2], [1, 2, 4], [1, 2, 3, 4], [1, 2, 3, 3]):
        folder = _write_coverage(tmp_path / "c", ids)
        with pytest.raises(ValueError, match="exactly the dataset's persons"):
            stage.read_calculated_coverage(folder, persons, "d" * 64)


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
        other_public=pd.Series([c == 16 for c in held]),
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


@PROPERTY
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


@PROPERTY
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


@PROPERTY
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


@PROPERTY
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


def test_a_sick_person_with_too_few_like_them_falls_back_to_the_full_cell():
    """The dilution the first pass avoids returns when small cells run short."""

    donors = pd.concat(
        [_cell(20, 1_000.0, "h"), _cell(1, 22_000.0, "s", poor_health=1)],
        ignore_index=True,
    )
    expected = stage.expected_medical_spending(donors, donors)
    np.testing.assert_allclose(expected[MEDICAID], [1_000.0] * 20 + [2_000.0])


def test_draws_follow_the_survey_weights():
    donors = pd.concat([_cell(20, 0.0, "a"), _cell(20, 100.0, "b")], ignore_index=True)
    donors["weight"] = [1.0] * 20 + [3.0] * 20
    people = pd.concat([donors[list(stage.PREDICTORS)]] * 200, ignore_index=True)
    got = stage.impute_meps_medical_spending(people, donors, range(len(people)))
    expected = stage.expected_medical_spending(people, donors)[MEDICAID]
    np.testing.assert_allclose(expected, 75.0)
    # 8,000 draws of a 0.75 share: four standard errors is 0.019.
    assert got[MEDICAID].gt(0).mean() == pytest.approx(0.75, abs=0.019)


def test_another_seed_gives_another_draw():
    donors = _cell(40, 1.0, "a")
    first, same, other = (
        stage.impute_meps_medical_spending(donors, donors, range(40), seed=seed)
        for seed in (0, 0, 1)
    )
    assert first.meps_person_id.equals(same.meps_person_id)
    assert not first.meps_person_id.equals(other.meps_person_id)


@pytest.mark.parametrize("uniform", [0.0, np.nextafter(1.0, 0.0), 1.0])
def test_a_draw_at_a_cell_edge_stays_in_the_cell(uniform, monkeypatch):
    """Rounding can carry a target to the edge, where the next cell begins."""

    monkeypatch.setattr(
        stage,
        "stable_identity_uniforms",
        lambda identities, **_: np.full(len(identities), uniform),
    )
    donors = pd.concat(
        [_cell(21, float(band), f"d{band}", age_band=band) for band in range(1, 8)],
        ignore_index=True,
    ).assign(weight=0.1)
    got = stage.impute_meps_medical_spending(donors, donors, donors.meps_person_id)
    assert got[MEDICAID].tolist() == donors.age_band.tolist()


def test_a_light_donor_in_a_later_cell_keeps_its_place(monkeypatch):
    monkeypatch.setattr(
        stage,
        "stable_identity_uniforms",
        lambda identities, **_: np.zeros(len(identities)),
    )
    donors = pd.concat([_cell(20, 1.0, "a"), _cell(20, 1.0, "b", ssi=1)])
    donors = donors.reset_index(drop=True)
    donors.loc[20, "weight"] = 1e-9
    got = stage.impute_meps_medical_spending(donors, donors, donors.meps_person_id)
    assert got.meps_person_id.tolist() == ["a000"] * 20 + ["b000"] * 20


@pytest.mark.parametrize("light", range(20))
def test_the_lightest_donor_allowed_can_still_be_drawn(light, monkeypatch):
    """Its slice of the cell stays open however heavy the donors around it."""

    donors = _cell(20, 1.0, "a")
    donors.loc[light, "weight"] = 1e-9
    below = light / (19 + 1e-9)
    monkeypatch.setattr(
        stage,
        "stable_identity_uniforms",
        lambda identities, **_: np.full(len(identities), below + 2.5e-11),
    )
    got = stage.impute_meps_medical_spending(donors, donors, donors.meps_person_id)
    assert set(got.meps_person_id) == {f"a{light:03d}"}


def test_a_draw_on_the_boundary_takes_the_later_donor(monkeypatch):
    monkeypatch.setattr(
        stage,
        "stable_identity_uniforms",
        lambda identities, **_: np.full(len(identities), 0.5),
    )
    donors = _cell(32, 1.0, "a")
    got = stage.impute_meps_medical_spending(donors, donors, donors.meps_person_id)
    assert set(got.meps_person_id) == {"a016"}


def test_equal_weights_of_any_size_give_the_same_spending():
    donors = pd.concat([_cell(20, 2.0, "a"), _cell(20, 4.0, "b")], ignore_index=True)
    for weight in (1e-300, 1.0, 1e308):
        expected = stage.expected_medical_spending(donors, donors.assign(weight=weight))
        np.testing.assert_allclose(expected[MEDICAID], 3.0)


@pytest.mark.parametrize("scale", [1e6, 1e9])
def test_a_heavy_cell_does_not_swallow_a_light_one(scale):
    heavy = _cell(20, 100_000.0, "a").assign(weight=scale)
    donors = pd.concat([heavy, _cell(20, 1.0, "b", ssi=1)], ignore_index=True)
    expected = stage.expected_medical_spending(donors, donors)[MEDICAID]
    drawn = stage.impute_meps_medical_spending(donors, donors, range(40))
    np.testing.assert_allclose(expected, [100_000.0] * 20 + [1.0] * 20)
    assert drawn[MEDICAID].tolist() == [100_000.0] * 20 + [1.0] * 20
    assert drawn.meps_person_id.nunique() > 20


def test_the_draw_refuses_what_it_cannot_match():
    donors = _cell(30, 1.0, "a")
    people = donors[list(stage.PREDICTORS)].iloc[:2]
    with pytest.raises(ValueError, match="coverage no MEPS donor has"):
        stage.impute_meps_medical_spending(people.assign(coverage=1), donors, "ab")
    with pytest.raises(ValueError, match="one identity per recipient"):
        stage.impute_meps_medical_spending(people, donors, "abc")
    with pytest.raises(ValueError, match="weights must be positive"):
        stage.impute_meps_medical_spending(people, donors.assign(weight=0.0), "ab")
    wide = donors.assign(weight=[1.0] * 29 + [1e-10])
    with pytest.raises(ValueError, match="within a factor of 1e\\+09"):
        stage.impute_meps_medical_spending(people, wide, "ab")
    with pytest.raises(ValueError, match="must not be missing"):
        stage.impute_meps_medical_spending(people.assign(ssi=np.nan), donors, "ab")
    for minimum in (0, 1.5, True):
        with pytest.raises(ValueError, match="whole number from 1"):
            stage.expected_medical_spending(people, donors, minimum=minimum)


def test_a_minimum_of_one_lets_every_donor_stand_alone():
    donors = pd.concat(
        [_cell(1, 5.0 * band, f"d{band}", age_band=band) for band in range(1, 8)],
        ignore_index=True,
    )
    expected = stage.expected_medical_spending(donors, donors, minimum=1)
    np.testing.assert_allclose(expected[MEDICAID], donors[MEDICAID])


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
    # Each payer keeps its own 2012 share, adjusted over unadjusted (Tables 1, 5).
    share = (accounts.in_meps_scope / accounts.as_published)[PAYERS]
    np.testing.assert_allclose(
        share,
        [210.0 / 318.3, 742.8 / 815.2, 424.2 / 534.9, 226.2 / 399.1, 114.8 / 299.3],
    )

    # The reconciliation's own totals (Tables 1 and 5).
    scope = anchors["ahrq_reconciliation_2012"]
    assert sum(scope["unadjusted_billions"].values()) == pytest.approx(2366.9, abs=0.2)
    assert sum(scope["adjusted_billions"].values()) == pytest.approx(1717.9, abs=0.2)
    # MACPAC's own total is in Exhibit 21, in millions.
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
    ages = anchors["national_accounts_by_age_2020"]["millions"]
    for output, payer, moved in (
        (MEDICAID, "medicaid_and_chip", chip),
        ("meps_other_paid_medical_spending", "other", -chip),
    ):
        shares = np.array(ages[payer]) / sum(ages[payer])
        expected = (accounts[output] - moved) * shares + [moved, 0, 0, 0, 0]
        np.testing.assert_allclose(table.loc[output].drop("all"), expected)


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


@pytest.mark.parametrize("worktree", [False, True])
def test_tool_refuses_to_write_person_rows_inside_a_repository(
    tool, tmp_path, monkeypatch, capsys, worktree
):
    """A clone has a ``.git`` folder; a linked worktree has a ``.git`` file."""

    repository = tmp_path / "repository"
    (repository / "inner").mkdir(parents=True)
    marker = repository / ".git"
    marker.write_text("gitdir: elsewhere") if worktree else marker.mkdir()
    (tmp_path / "link").symlink_to(repository / "inner")
    monkeypatch.setattr(
        tool, "fetch_meps_public_file", lambda **_: pytest.fail("the tool ran")
    )
    for out in ("repository", "repository/new/folder", "link/new"):
        arguments = ["--dataset=x.h5", "--build-id=b", "--asec-source=2024=x.zip"]
        arguments.append("--coverage=c")
        monkeypatch.setattr("sys.argv", ["tool", *arguments, f"--out={tmp_path / out}"])
        with pytest.raises(SystemExit):
            tool.main()
        assert "must stay out of repositories" in capsys.readouterr().err
    assert not (repository / "new").exists()
    outside = tmp_path / "outside" / "new"
    assert tool._private_directory(str(outside)) == outside.resolve()


@pytest.fixture
def toy_run(tool, tmp_path, monkeypatch):
    """The whole tool on 80 toy people, writing to ``out`` in ``tmp_path``."""

    pytest.importorskip("pyarrow")
    donors = _cell(80, 1e6, "m").assign(age=40, weight=1e4)
    persons = pd.DataFrame(
        {
            "person_id": range(1, 81),
            "source_year": 2024,
            "PERIDNUM": [f"{i:022d}" for i in range(80)],
            "A_AGE": 40,
            "weight": 1e4,
        }
    )
    for name, value in {
        "fetch_meps_public_file": None,
        "load_meps_medical_spending_donors": donors,
        "read_persons": persons,
        "read_calculated_coverage": (None, {"policyengine_us": "2.145.3"}),
        "person_medical_spending_predictors": donors[list(stage.PREDICTORS)],
        "_commit": "0" * 40,
    }.items():
        monkeypatch.setattr(tool, name, lambda *_, value=value, **__: value)
    (tmp_path / "x.h5").write_bytes(b"")
    out = tmp_path / "out"
    arguments = [f"--dataset={tmp_path / 'x.h5'}", "--build-id=b", f"--out={out}"]
    arguments.append("--coverage=c")
    monkeypatch.setattr("sys.argv", ["tool", *arguments, "--asec-source=2024=x.zip"])
    return donors, persons, out


def test_tool_writes_person_rows_only_to_its_own_folder(tool, tmp_path, toy_run):
    """A link left at the file's name must not carry the rows elsewhere."""

    donors, persons, out = toy_run
    repository = tmp_path / "repository"
    (repository / ".git").mkdir(parents=True)
    out.mkdir()
    leaked = repository / "rows.parquet"
    leaked.write_text("before")
    file = out / "meps_medical_spending.parquet"
    file.symlink_to(leaked)
    tool.main()
    assert leaked.read_text() == "before"
    assert not file.is_symlink()
    rows = pd.read_parquet(file)
    assert rows.person_id.tolist() == persons.person_id.tolist()
    assert set(rows.meps_person_id) <= set(donors.meps_person_id)
    groups = ["meps_medical_spending_receipt.json", "meps_medical_spending_tables.md"]
    assert sorted(path.name for path in out.iterdir()) == sorted([file.name, *groups])
    for name in groups:
        text = (out / name).read_text()
        assert not any(donor in text for donor in donors.meps_person_id)


def test_a_failed_write_leaves_the_old_person_file(tool, toy_run, monkeypatch):
    _donors, _persons, out = toy_run
    out.mkdir()
    file = out / "meps_medical_spending.parquet"
    file.write_bytes(b"old")

    def fail(_rows, path, **_):
        path.write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    with pytest.raises(OSError, match="disk full"):
        tool.main()
    assert [path.name for path in out.iterdir()] == [file.name]
    assert file.read_bytes() == b"old"


def test_a_repository_that_appears_during_the_run_gets_no_rows(
    tool, toy_run, monkeypatch
):
    donors, _persons, out = toy_run

    def load(_path):
        (out / ".git").mkdir(parents=True)
        return donors

    monkeypatch.setattr(tool, "load_meps_medical_spending_donors", load)
    with pytest.raises(argparse.ArgumentTypeError, match="must stay out of"):
        tool.main()
    assert [path.name for path in out.iterdir()] == [".git"]


def test_tool_reads_household_weights_and_refuses_other_years(tool, tmp_path):
    pytest.importorskip("tables")
    assert tool.read_persons(_dataset(tmp_path / "a.h5")).weight.tolist() == [5.0, 7.0]
    with pytest.raises(ValueError, match="no uprating is defined"):
        tool.read_persons(_dataset(tmp_path / "b.h5", year=2026))
    with pytest.raises(ValueError, match="household weight"):
        tool.read_persons(_dataset(tmp_path / "c.h5", person_household_id=[10, 30]))


def test_tool_tables_compare_imputed_with_published(tool):
    donors = pd.concat([_cell(100, 1e6, "a"), _cell(100, 1e6, "b", ssi=1)])
    donors = donors.reset_index(drop=True).assign(age=10, weight=1e4)
    imputed = stage.impute_meps_medical_spending(donors, donors, donors.meps_person_id)
    tables = tool.comparison_tables(
        # Every respondent once, so that no cell of the drawn table is thin.
        imputed=imputed.assign(meps_person_id=donors.meps_person_id),
        expected=stage.expected_medical_spending(donors, donors),
        weight=donors.weight,
        age=donors.age,
        predictors=donors,
        donors=donors,
    )
    payer = tables["payer"].loc["Medicaid and CHIP"]
    assert payer["Imputed, drawn"] == payer["MEPS respondents"] == 2000.0
    assert payer["MEPS matched to itself"] == pytest.approx(2000.0)
    assert payer["Drawn / accounts published"] == pytest.approx(2000 / 879.324)
    groups = tables["medicaid_group"]["Imputed, drawn"]
    assert groups.dropna().to_dict() == {
        "Child": 1000.0,
        "Disabled": 1000.0,
        "All": 2000.0,
    }
    report = tool.render(tables, "stamp")
    assert "| Medicaid and CHIP | 2,000.0 / " in report
    assert "nan" not in report


def test_tool_shows_what_matching_meps_to_itself_loses(tool):
    """One sick person of 70 among 60 healthy people of 70 draws on all 61."""

    young = _cell(60, 1e6, "y", age_band=5, age_third=1).assign(age=30)
    old = _cell(60, 1e6, "o", age_band=9, age_third=2).assign(age=70)
    sick = _cell(1, 62e6, "s", age_band=9, age_third=2, poor_health=1).assign(age=70)
    donors = pd.concat([young, old, sick], ignore_index=True).assign(weight=1e4)
    tables = tool.comparison_tables(
        imputed=donors,
        expected=donors,
        weight=donors.weight,
        age=donors.age,
        predictors=donors,
        donors=donors,
    )
    payer = tables["payer"].loc["Medicaid and CHIP"]
    assert payer["MEPS respondents"] == pytest.approx(1820.0)
    assert payer["MEPS matched to itself"] == pytest.approx(1220.0)
    report = tool.render(tables, "stamp")
    by_age = report.split("MEPS matched to itself / MEPS")[1].split("##")[0]
    assert "| 600.0 / 600.0 (1.00) |" in by_age
    assert "| 620.0 / 1,220.0 (0.51) |" in by_age


@pytest.mark.parametrize(("respondents", "shown"), [(59, False), (60, True)])
def test_tool_hides_what_rests_on_fewer_respondents_than_ahrq_publishes(
    tool, respondents, shown
):
    """Only respondents with a positive amount count, and each counts once."""

    many = _cell(80, 1e6, "m").assign(age=30)
    few = _cell(respondents, 1e6, "f", ssi=1, coverage=16).assign(age=70)
    unpaid = _cell(40, 0.0, "z", ssi=1, coverage=16).assign(age=70)
    donors = pd.concat([many, few, unpaid], ignore_index=True).assign(weight=1e4)
    drawn = pd.concat([donors, donors], ignore_index=True)
    tables = tool.comparison_tables(
        imputed=drawn,
        expected=drawn,
        weight=drawn.weight,
        age=drawn.age,
        predictors=drawn,
        donors=donors,
    )
    payer = "Medicaid and CHIP"
    for name in ("age_imputed", "age_meps", "age_meps_rematched"):
        assert pd.notna(tables[name].loc[payer, "65-84"]) == shown
        assert pd.notna(tables[name].loc[payer, "19-44"])
    groups = tables["medicaid_group"]
    for column in ("MEPS respondents", "Imputed, drawn"):
        assert pd.notna(groups.loc["Aged", column]) == shown
    # A hidden cell still counts in the totals around it.
    total = (80 + respondents) * 10.0
    assert tables["age_meps"].loc[payer, "all"] == pytest.approx(total)
    assert groups.loc["All", "MEPS respondents"] == pytest.approx(total)
    by_age = tool.render(tables, "stamp").split("## By payer and age")[1]
    row = next(line for line in by_age.splitlines() if line.startswith(f"| {payer} |"))
    # Ages 0-18, 45-64 and 85+ have no respondents at all.
    assert row.count("too few") == (3 if shown else 4)


@pytest.mark.parametrize(("respondents", "shown"), [(59, False), (60, True)])
def test_tool_hides_a_mean_over_too_few_respondents(tool, respondents, shown):
    donors = _cell(respondents, 1e6, "a").assign(age=40, weight=1e4)
    tables = tool.comparison_tables(
        imputed=donors,
        expected=donors,
        weight=donors.weight,
        age=donors.age,
        predictors=donors,
        donors=donors,
    )
    shares = tables["payer"].loc["Medicaid and CHIP"]
    assert pd.notna(shares["Imputed, mean over donors"]) == shown
    assert pd.notna(shares["Imputed, drawn"]) == shown


def test_tool_hides_thin_classes_of_respondents_but_not_of_the_dataset(tool):
    donors = pd.concat(
        [_cell(59, 0.0, "a", coverage=16), _cell(60, 0.0, "b", coverage=8)],
        ignore_index=True,
    ).assign(age=40, weight=1e5)
    people = tool.comparison_tables(
        imputed=donors,
        expected=donors,
        weight=donors.weight,
        age=donors.age,
        predictors=donors,
        donors=donors,
    )["people"]
    assert pd.isna(people.loc["Other public program", "MEPS respondents"])
    assert people.loc["Other public program", "Dataset"] == pytest.approx(5.9)
    assert people.loc["TRICARE, CHAMPVA or VA", "MEPS respondents"] == 6.0


def test_tool_counts_only_people_with_no_coverage_as_uncovered(tool):
    size = {0: 20, 4: 30, 6: 40, 8: 50, 16: 60}
    donors = pd.concat(
        [_cell(n, 0.0, f"c{held}", coverage=held) for held, n in size.items()],
        ignore_index=True,
    ).assign(age=40, weight=1e5)
    people = tool.comparison_tables(
        imputed=donors,
        expected=donors,
        weight=donors.weight,
        age=donors.age,
        predictors=donors,
        donors=donors,
    )["people"]["Dataset"]
    assert people["All"] == 20.0
    assert people["Medicaid or CHIP"] == 7.0
    assert people["Medicare"] == 4.0
    assert people["TRICARE, CHAMPVA or VA"] == 5.0
    assert people["Other public program"] == 6.0
    assert people["No coverage"] == 2.0
