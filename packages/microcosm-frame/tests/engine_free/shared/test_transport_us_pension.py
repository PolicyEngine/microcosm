"""Donor profile version 5: the two rank-only US pension concepts.

Version 5 is version 4 plus ``us_pension_record`` and ``us_pension_rank``. The
rank's oracle works in exact fractions and shares no code with the reader. Every
donor here is made up.
"""

import json
from fractions import Fraction
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import microcosm.frame.transport as transport_module
from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES, stored_tables
from microcosm.frame.concepts import (
    US_PENSION_RANKED_RECORDS,
    US_PENSION_RECORD_DOMAIN,
    TransportRule,
    concept_for_column,
    split_for_transport,
    validate_concept_tables,
)
from microcosm.frame.transport import (
    DONOR_PROFILE_CHOICES,
    DONOR_PROFILE_FORMAT,
    parse_donor_profile,
    read_populace_us_donor,
)
from test_support.paths import paths_for

FIXTURE = paths_for("microcosm-frame").tests / "fixtures/transport/synthetic_donor.json"
PROPERTY = settings(
    max_examples=80,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
NAME = "populace-us-cps-asec"
PENSION_CONCEPTS = ["us_pension_record", "us_pension_rank"]
RAW = ["SS_VAL", "RESNSS1", "RESNSS2"]
CHOICES = {
    1: {
        "assisted_renter_tenure": "rented_public_authority",
        "blank_full_time_study": "read_false",
        "housing_cost_contradicting_tenure": "tenure_wins",
    }
}
CHOICES[2] = {
    **CHOICES[1],
    "school_enrollment_college": "tertiary",
    "school_enrollment_high_school": "upper_secondary",
    "school_enrollment_under_16": "assumed_universal_schooling",
}
CHOICES[3] = {**CHOICES[1], "zero_rent_in_rented_tenure": "keep_zero"}
CHOICES[4] = {**CHOICES[2], "weeks_looking_not_asked": "read_zero"}
CHOICES[5] = CHOICES[4]
#: What each reason code alone gives, written out independently of the module.
#: Code 2 is disability.
REASONS = {
    1: "retirement",
    2: "none",
    3: "survivor",
    4: "dependent",
    5: "survivor",
    6: "dependent",
    7: "dependent",
    8: "no_reason",
}
ORDER = ("retirement", "survivor", "dependent", "no_reason", "none")
#: A made-up amount that no count, code or age in this file looks like.
AMOUNT = 7654321


def _tables() -> dict[str, pd.DataFrame]:
    """The synthetic donor with the raw answers version 5 reads.

    The two women of 65 to 69 are one group. The man of 72 is alone in his.
    """
    document = json.loads(FIXTURE.read_text())
    tables = {name: pd.DataFrame(rows) for name, rows in document["tables"].items()}
    person = tables["person"]
    person["age"] = [72, 68, 10, 45, 66, 12]
    person["source_year"] = [2024] * 6
    person["home_mortgage_interest"] = [12.0, 0.0, 0.0, 7.0, 0.0, 0.0]
    person["person_spm_unit_id"] = [11, 11, 11, 21, 22, 22]
    person["A_MARITL"] = [1, 1, 7, 1, 1, 7]
    person["A_HSCOL"] = [0, 0, 0, 0, 0, 0]
    person["A_ENRLW"] = [0, 0, 0, 0, 0, 0]
    person["A_FTPT"] = [0, 0, 0, 0, 0, 0]
    person["LKWEEKS"] = [0, 0, 0, 12, 0, 0]
    person["PEMLR"] = [5, 5, 0, 3, 5, 0]
    person["HRSWK"] = [0, 0, 0, 35, 0, 0]
    person["SS_VAL"] = [900, 400, 0, 300, 700, 50]
    person["RESNSS1"] = [1, 3, 0, 2, 8, 6]
    person["RESNSS2"] = [0, 0, 0, 0, 0, 0]
    household = tables["household"]
    household["tenure_type"] = ["OWNED_WITH_MORTGAGE", "RENTED"]
    household["H_TENURE"] = [1, 2]
    tables["spm_unit"] = pd.DataFrame(
        {
            "spm_unit_id": [11, 21, 22],
            "spm_unit_tenure_type": ["OWNER_WITH_MORTGAGE", "RENTER", "RENTER"],
            "receives_housing_assistance": [False, False, True],
        }
    )
    return tables


def _add_clones(tables) -> None:
    """Copy every household with its people, who keep their source ids."""
    half = {"asec": "puf_tax_detail", "puf_tax_detail": "asec"}
    person, household = tables["person"].copy(), tables["household"].copy()
    unit = tables["spm_unit"].copy()
    for table, columns in (
        (person, ("person_id", "person_household_id", "person_spm_unit_id")),
        (household, ("household_id",)),
        (unit, ("spm_unit_id",)),
    ):
        for column in columns:
            table[column] += 1000
    for table, column in (
        (person, "person_support_channel"),
        (household, "household_support_channel"),
    ):
        table[column] = table[column].map(half)
    for name, copy in (
        ("person", person),
        ("household", household),
        ("spm_unit", unit),
    ):
        tables[name] = pd.concat([tables[name], copy], ignore_index=True)


def _read(tmp_path, tables, version=5):
    path = tmp_path / "donor.h5"
    with pd.HDFStore(path, mode="w") as store:
        for name, table in tables.items():
            store.put(name, table, format="table")
    digest = sha256(path.read_bytes()).hexdigest()
    if version is None:
        return read_populace_us_donor(path, sha256=digest, size=path.stat().st_size)
    document = {
        "format": DONOR_PROFILE_FORMAT,
        "profile": NAME,
        "version": version,
        "donor_sha256": digest,
        "choices": CHOICES[version],
    }
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return read_populace_us_donor(
        path,
        sha256=digest,
        size=path.stat().st_size,
        profile=parse_donor_profile(text),
    )


def _people(count, **columns) -> pd.DataFrame:
    """``count`` made-up survey persons, each their own source person."""
    return pd.DataFrame(
        {
            "SS_VAL": [100] * count,
            "RESNSS1": [1] * count,
            "RESNSS2": [0] * count,
            "age": [70] * count,
            "sex": ["female"] * count,
            "weight": [1.0] * count,
            "source_year": [2024] * count,
            "source_household_id": list(range(count)),
            "source_person_id": [f"p{row}" for row in range(count)],
            **columns,
        }
    )


def _place(people: pd.DataFrame):
    """Both concepts and both counts, from the reader's two steps."""
    years = transport_module._source_years(people)
    staged, record = transport_module._us_pension_records(people, years)
    ranks, counts = transport_module._us_pension_ranks(
        staged,
        people["age"].to_numpy(dtype=np.int64),
        people["sex"].to_numpy(dtype=object),
        people["weight"].to_numpy(dtype=np.float64),
    )
    return staged["record"].tolist(), ranks, record["us_pension_record"], counts


# --- The document -----------------------------------------------------------


def test_version_5_declares_version_4s_choices_and_no_other():
    assert dict(DONOR_PROFILE_CHOICES[NAME, 5]) == dict(DONOR_PROFILE_CHOICES[NAME, 4])


# --- Reading a donor --------------------------------------------------------


def test_version_5_is_version_4_plus_the_two_pension_concepts(tmp_path):
    version4, version5 = (_read(tmp_path, _tables(), version) for version in (4, 5))
    person = version5.tables["person"]
    assert list(person) == [*version4.tables["person"], *PENSION_CONCEPTS]
    pd.testing.assert_frame_equal(
        person.drop(columns=PENSION_CONCEPTS),
        version4.tables["person"],
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        version5.tables["household"], version4.tables["household"], check_exact=True
    )
    assert dict(zip(person["age"], person["us_pension_record"], strict=True)) == {
        72: "retirement",
        68: "survivor",
        10: "none",
        45: "none",
        66: "no_reason",
        12: "dependent",
    }
    # The household weights are 1 and 3.
    assert dict(zip(person["age"], person["us_pension_rank"], strict=True)) == {
        72: 0.5,
        68: 0.125,
        10: 0.0,
        45: 0.0,
        66: 0.625,
        12: 0.0,
    }
    assert person["us_pension_rank"].dtype == np.float64
    assert person["us_pension_record"].dtype == person["sex"].dtype
    assert validate_concept_tables(version5.tables) == ()
    kept, _ = split_for_transport(version5.tables)
    assert set(PENSION_CONCEPTS) <= set(kept["person"])
    for column in PENSION_CONCEPTS:
        rule = concept_for_column("person", column).transport
        assert rule is TransportRule.RANK_ONLY


def test_version_5s_record_is_version_4s_plus_two_counts(tmp_path):
    before, after = (
        _read(tmp_path, _tables(), version).donor_profile for version in (4, 5)
    )
    assert set(after) == set(before) | set(PENSION_CONCEPTS)
    for key in set(before) - {"version", "document_sha256", "donor_sha256"}:
        assert after[key] == before[key], key
    assert after["us_pension_record"] == {
        "source_columns": ["RESNSS1", "RESNSS2", "SS_VAL"],
        "by_source_year": {
            "none": {"2024": 2},
            "retirement": {"2024": 1},
            "survivor": {"2024": 1},
            "dependent": {"2024": 1},
            "no_reason": {"2024": 1},
        },
    }
    assert after["us_pension_rank"] == {
        "source_column": "SS_VAL",
        "ranked_records": ["retirement", "survivor", "no_reason"],
        "first_age": 60,
        "ranked_by_source_year": {"2024": 3},
        "groups": 2,
        "smallest_group": 1,
    }


@pytest.mark.parametrize(
    "columns",
    [
        ("SS_VAL",),
        ("RESNSS1",),
        ("RESNSS2",),
        ("is_female",),
        ("source_person_id",),
        # The reader itself refuses a donor with only one of these two.
        ("source_year", "source_household_id"),
    ],
)
def test_a_missing_column_refuses_version_5(tmp_path, columns):
    tables = _tables()
    tables["person"] = tables["person"].drop(columns=list(columns))
    with pytest.raises(ValueError, match="needs donor columns") as refusal:
        _read(tmp_path, tables)
    for column in columns:
        assert f"'person.{column}'" in str(refusal.value)


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_the_older_versions_never_read_the_raw_answers(tmp_path, version):
    absent, broken = _tables(), _tables()
    for column in RAW:
        del absent["person"][column]
        broken["person"][column] = [np.nan, -1.0, 99.0, 0.5, np.inf, 3.0]
    first, second = (_read(tmp_path, t, version) for t in (absent, broken))
    assert not set(PENSION_CONCEPTS) & set(first.tables["person"])
    assert not set(PENSION_CONCEPTS) & set(first.donor_profile)
    pd.testing.assert_frame_equal(
        first.tables["person"], second.tables["person"], check_exact=True
    )


def _split_tables(first: float = 900.0) -> dict[str, pd.DataFrame]:
    """The synthetic donor with the US build's four split amounts."""
    tables = _tables()
    for step, column in enumerate(REPORTED_SOCIAL_SECURITY_NAMES):
        tables["person"][column] = [first + step, 0.0, 0.0, 300.0, 700.0, 50.0]
    return tables


class _Decoder:
    """The US mapping, with a note of the columns that each decode was given."""

    def __init__(self, mapping):
        self.mapping, self.person, self.decoded = mapping, [], []

    def decode(self, tables):
        self.person.append(list(tables["person"]))
        decoded = self.mapping.decode(tables)
        self.decoded.append(list(decoded["person"]))
        return decoded


@pytest.fixture
def decoder(monkeypatch):
    spy = _Decoder(transport_module.POLICYENGINE_US_CONCEPT_MAPPING)
    monkeypatch.setattr(transport_module, "POLICYENGINE_US_CONCEPT_MAPPING", spy)
    return spy


@pytest.mark.parametrize("reported", [False, True], ids=["build", "reported"])
def test_no_split_amount_reaches_version_5s_donor_table(tmp_path, decoder, reported):
    tables = _split_tables()
    donor = _read(tmp_path, stored_tables(tables) if reported else tables)
    (person,), (decoded,) = decoder.person, decoder.decoded
    # Neither what the mapping is given, nor the table it makes, nor the bank.
    assert set(REPORTED_SOCIAL_SECURITY_NAMES).isdisjoint(person)
    assert set(REPORTED_SOCIAL_SECURITY_NAMES.values()).isdisjoint(person)
    assert "SS_VAL" in person
    assert "public_pension_income" not in decoded
    assert "public_pension_income" not in donor.tables["person"]
    kept, dropped = split_for_transport(donor.tables)
    assert "public_pension_income" not in {*kept["person"], *dropped["person"]}


def test_version_5_reads_the_same_donor_with_and_without_the_split(tmp_path):
    donors = [
        _read(tmp_path, tables)
        for tables in (_tables(), _split_tables(), _split_tables(5.0))
    ]
    for donor in donors[1:]:
        for entity in ("person", "household"):
            pd.testing.assert_frame_equal(
                donor.tables[entity], donors[0].tables[entity], check_exact=True
            )


@pytest.mark.parametrize("version", [None, 1, 2, 3, 4])
@pytest.mark.parametrize("reported", [False, True], ids=["build", "reported"])
def test_every_other_reading_decodes_the_split_as_before(
    tmp_path, decoder, version, reported
):
    tables = _split_tables()
    donor = _read(tmp_path, stored_tables(tables) if reported else tables, version)
    (person,) = decoder.person
    assert person == list(tables["person"])
    amounts = dict(
        zip(
            donor.tables["person"]["person_id"],
            donor.tables["person"]["public_pension_income"],
            strict=True,
        )
    )
    assert amounts == dict(
        zip(
            tables["person"]["person_id"],
            tables["person"]["social_security_retirement"],
            strict=True,
        )
    )


def test_the_concepts_follow_decoded_rows_and_not_raw_rows(tmp_path):
    tables = _tables()
    straight = _read(tmp_path, tables).tables["person"]
    tables["person"] = tables["person"].iloc[[4, 2, 0, 5, 1, 3]].reset_index(drop=True)
    tables["household"] = tables["household"].iloc[::-1].reset_index(drop=True)
    shuffled = _read(tmp_path, tables).tables["person"]
    for column in PENSION_CONCEPTS:
        first, second = (
            table.set_index("person_id")[column].sort_index().tolist()
            for table in (straight, shuffled)
        )
        assert first == second


def test_the_reader_opens_only_five_columns_for_the_record():
    class Spy:
        def __init__(self, table):
            self.table, self.read = table, set()

        def __len__(self):
            return len(self.table)

        def __getitem__(self, column):
            self.read.add(column)
            return self.table[column]

    people = _people(3)
    spy = Spy(people)
    transport_module._us_pension_records(spy, transport_module._source_years(people))
    assert spy.read == {*RAW, "source_household_id", "source_person_id"}


# --- Copies of one person ---------------------------------------------------


def test_every_copy_of_a_source_person_gets_one_record_and_one_rank(tmp_path):
    tables = _tables()
    alone = _read(tmp_path, tables).tables["person"]
    _add_clones(tables)
    donor = _read(tmp_path, tables)
    person = donor.tables["person"].assign(source=donor.source_person_ids)
    assert len(person) == 12
    copies = person.groupby("source")
    assert len(copies) == 6
    for column in PENSION_CONCEPTS:
        assert (copies[column].nunique() == 1).all()
        # One copy of everybody at the same weight moves nobody.
        originals = person.set_index("person_id")[column].loc[alone["person_id"]]
        assert originals.tolist() == alone[column].tolist()


@pytest.mark.parametrize(
    ("column", "value"),
    [
        # The copy of the man of 72 is a widower, not retired.
        ("RESNSS1", (6, 3)),
        # The copy of the woman of 68 passes the woman of 66.
        ("SS_VAL", (7, 800)),
    ],
)
def test_copies_that_differ_in_record_or_rank_refuse(tmp_path, column, value):
    tables = _tables()
    _add_clones(tables)
    row, new = value
    tables["person"].loc[row, column] = new
    with pytest.raises(ValueError, match="Copies of 1 source persons differ in their"):
        _read(tmp_path, tables)


APART = (
    "Copies of 1 source persons with a Social Security record to be ranked differ "
    "in sex or in five-year age band"
)


@pytest.mark.parametrize(
    ("column", "value"),
    # The copy of the woman of 68 is 71, in another band, and then a man.
    [("age", 71), ("is_female", False)],
)
def test_copies_that_differ_in_band_or_sex_refuse_the_donor(tmp_path, column, value):
    tables = _tables()
    _add_clones(tables)
    tables["person"].loc[7, column] = value
    with pytest.raises(ValueError, match=APART):
        _read(tmp_path, tables)


@pytest.mark.parametrize(
    "columns",
    [
        {"age": [64, 65]},
        {"sex": ["female", "male"]},
        # Only one of the two is old enough to be ranked.
        {"age": [59, 60]},
    ],
)
@pytest.mark.parametrize("reason", [1, 3, 8])
def test_two_copies_alone_in_two_groups_refuse(columns, reason):
    """Each copy alone would be the middle of its group, with rank 0.5 for both."""
    people = _people(2, RESNSS1=[reason] * 2, **columns)
    apart = _place(people)[1].tolist()
    assert apart == ([0.0, 0.5] if columns.get("age") == [59, 60] else [0.5, 0.5])
    copies = people.assign(source_household_id=7, source_person_id="a")
    with pytest.raises(ValueError, match=APART):
        _place(copies)


@pytest.mark.parametrize(
    "columns",
    [
        # One band, on both sides of a birthday.
        {"age": [65, 69]},
        {"age": [85, 97]},
        # Nobody under 60 is ranked, so the younger bands say nothing.
        {"age": [44, 59]},
        # Nobody with these records is ranked.
        {"age": [64, 65], "RESNSS1": [4, 4]},
        {"sex": ["female", "male"], "RESNSS1": [2, 2]},
    ],
)
def test_copies_that_can_only_get_one_rank_pass(columns):
    people = _people(2, source_household_id=7, source_person_id="a", **columns)
    first, second = _place(people)[1].tolist()
    assert first == second


def test_a_person_is_named_by_year_household_and_person_with_the_ids_type():
    people = _people(
        5,
        source_year=[2023, 2024, 2024, 2024, 2024],
        source_household_id=pd.Series([1, 1, 1, "1", 2], dtype=object),
        source_person_id=["a", "a", "b", "a", "a"],
        RESNSS1=[1, 3, 4, 8, 2],
    )
    # Five people with five different records: nobody is another's copy.
    record, *_ = _place(people)
    assert record == ["retirement", "survivor", "dependent", "no_reason", "none"]


# --- The record -------------------------------------------------------------


@pytest.mark.parametrize("first", range(9))
@pytest.mark.parametrize("second", range(9))
def test_the_first_reason_in_the_order_decides_from_either_column(first, second):
    given_reasons = [code for code in (first, second) if code]
    people = _people(1, RESNSS1=[first], RESNSS2=[second])
    if not given_reasons:
        people["SS_VAL"] = 0
    record, *_ = _place(people)
    assert record == [
        min((REASONS[code] for code in given_reasons), key=ORDER.index, default="none")
    ]


@pytest.mark.parametrize(
    "columns", [("RESNSS1",), ("RESNSS2",), ("RESNSS1", "RESNSS2")]
)
@pytest.mark.parametrize("age", [59, 60, 66, 90])
def test_code_2_alone_is_no_record_and_no_rank(columns, age):
    people = _people(3, age=[age] * 3, SS_VAL=[100, 200, 300])
    people.loc[1, ["RESNSS1", "RESNSS2"]] = 0
    for column in columns:
        people.loc[1, column] = 2
    record, ranks, counts, _ = _place(people)
    assert record[1] == "none"
    assert ranks[1] == 0.0
    assert counts["by_source_year"]["none"] == {"2024": 1}
    # Nobody else moves when that person leaves the donor.
    without = _place(people.drop(index=1).reset_index(drop=True))[1]
    assert ranks[[0, 2]].tolist() == without.tolist()


def test_code_2_with_another_reason_takes_the_other():
    people = _people(3, RESNSS1=[2, 1, 2], RESNSS2=[1, 2, 6])
    assert _place(people)[0] == ["retirement", "retirement", "dependent"]


# --- Refusals ---------------------------------------------------------------


@pytest.mark.parametrize("age", [12, 45, 70])
@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("SS_VAL", np.nan, "SS_VAL has 1 blank values"),
        ("SS_VAL", -1.0, "SS_VAL is negative or not finite for 1 persons"),
        ("SS_VAL", np.inf, "SS_VAL is negative or not finite for 1 persons"),
        ("RESNSS1", np.nan, "RESNSS1 has 1 blank values"),
        ("RESNSS1", 9.0, "RESNSS1 holds codes outside"),
        ("RESNSS1", -1.0, "RESNSS1 holds codes outside"),
        ("RESNSS1", 1.5, "RESNSS1 holds codes outside"),
        ("RESNSS2", np.nan, "RESNSS2 has 1 blank values"),
        ("RESNSS2", 9.0, "RESNSS2 holds codes outside"),
    ],
)
def test_a_blank_or_unknown_raw_answer_refuses_at_any_age(column, value, match, age):
    people = _people(3, age=[age] * 3).astype({column: "float64"})
    _place(people)
    people.loc[1, column] = value
    with pytest.raises(ValueError, match=match):
        _place(people)


@pytest.mark.parametrize("column", RAW)
@pytest.mark.parametrize("dtype", ["bool", "str", "object"])
def test_answers_in_storage_that_is_not_a_number_refuse(column, dtype):
    people = _people(2)
    people[column] = people[column].astype(dtype)
    with pytest.raises(ValueError, match=f"Donor {column} must hold"):
        _place(people)


@pytest.mark.parametrize("dtype", ["int64", "float64", "Int64", "Float32"])
def test_the_answers_read_the_same_from_any_real_storage(dtype):
    people = _people(4, SS_VAL=[0, 30, 20, 10], RESNSS1=[0, 1, 3, 2])
    expected = _place(people)
    got = _place(people.astype(dict.fromkeys(RAW, dtype)))
    assert got[0] == expected[0]
    assert got[1].tolist() == expected[1].tolist()
    assert got[2:] == expected[2:]


@pytest.mark.parametrize("age", [12, 45, 70])
@pytest.mark.parametrize("code", range(1, 9))
def test_a_reason_without_dollars_refuses(age, code):
    for column in ("RESNSS1", "RESNSS2"):
        people = _people(3, age=[age] * 3, SS_VAL=[100, 0, 100])
        people.loc[1, ["RESNSS1", "RESNSS2"]] = 0
        people.loc[1, column] = code
        with pytest.raises(ValueError, match="no amount.*'2024': 1.*'2024': 0"):
            _place(people)


@pytest.mark.parametrize("age", [12, 45, 70])
def test_dollars_without_a_reason_refuse(age):
    people = _people(3, age=[age] * 3, RESNSS1=[1, 0, 1])
    with pytest.raises(ValueError, match="no amount.*'2024': 0.*'2024': 1"):
        _place(people)


def test_a_group_without_any_weight_refuses():
    people = _people(3, age=[70, 70, 80], weight=[0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="group of 2 donor persons .* has no weight"):
        _place(people)
    # The rank reads nobody else's weight.
    for change in ({"age": 59}, {"RESNSS1": 2}, {"RESNSS1": 4}):
        others = people.copy()
        for column, value in change.items():
            others.loc[[0, 1], column] = value
        assert _place(others)[1].tolist() == [0.0, 0.0, 0.5]


def test_a_person_without_weight_still_has_a_place_among_others():
    people = _people(3, SS_VAL=[1, 2, 3], weight=[0.0, 4.0, 0.0])
    ranks = _place(people)[1]
    assert (0 < ranks).all() and (ranks < 1).all()
    assert ranks[1] == 0.5
    assert ranks[0] < ranks[1] < ranks[2]


def test_no_message_and_no_count_holds_an_amount():
    refused = [
        _people(2, SS_VAL=[AMOUNT, 0]),
        _people(2, SS_VAL=[AMOUNT, 1], RESNSS1=[0, 1]),
        _people(2, SS_VAL=[-AMOUNT, 1]),
        _people(2, SS_VAL=[AMOUNT, 1], weight=[0.0, 0.0]),
        _people(2, SS_VAL=[AMOUNT, 1], source_household_id=7, source_person_id="a"),
        _people(
            2,
            SS_VAL=[AMOUNT, AMOUNT],
            age=[64, 65],
            source_household_id=7,
            source_person_id="a",
        ),
        _people(2, SS_VAL=[AMOUNT, np.nan]),
    ]
    for people in refused:
        with pytest.raises(ValueError) as refusal:
            _place(people)
        assert str(AMOUNT) not in str(refusal.value)
    *_, record, counts = _place(_people(2, SS_VAL=[AMOUNT, 1]))
    assert str(AMOUNT) not in json.dumps([record, counts])


# --- The rank ---------------------------------------------------------------


def test_the_rank_starts_at_60_and_85_and_over_is_one_band():
    ages = [59, 60, 64, 65, 84, 85, 89, 90, 110]
    people = _people(9, age=ages, SS_VAL=[1, 1, 2, 3, 4, 1, 2, 3, 4])
    _, ranks, _, counts = _place(people)
    assert ranks.tolist() == [0.0, 0.25, 0.75, 0.5, 0.5, 0.125, 0.375, 0.625, 0.875]
    assert (counts["groups"], counts["smallest_group"]) == (4, 1)


def test_year_and_sex_are_groups_of_their_own():
    people = _people(
        4,
        SS_VAL=[1, 2, 3, 4],
        sex=["female", "female", "male", "female"],
        source_year=[2023, 2023, 2023, 2024],
    )
    assert _place(people)[1].tolist() == [0.25, 0.75, 0.5, 0.5]


def test_nobody_to_rank_is_no_group():
    _, ranks, _, counts = _place(_people(2, age=[30, 40]))
    assert ranks.tolist() == [0.0, 0.0]
    assert (counts["groups"], counts["smallest_group"]) == (0, 0)


def test_a_rank_stays_strictly_between_0_and_1():
    people = _people(3, SS_VAL=[1, 2, 3], weight=[1e-300, 1e300, 1e-300])
    ranks = _place(people)[1]
    assert (0 < ranks).all() and (ranks < 1).all()


@st.composite
def crowds(draw):
    """Up to 40 made-up persons, with ties, every reason and every age band."""
    count = draw(st.integers(1, 40))

    def each(values):
        return draw(st.lists(values, min_size=count, max_size=count))

    reasons = each(st.integers(0, 8))
    amounts = each(st.integers(1, 6))
    return _people(
        count,
        RESNSS1=reasons,
        SS_VAL=[
            amount if code else 0 for amount, code in zip(amounts, reasons, strict=True)
        ],
        age=each(st.integers(55, 95)),
        sex=each(st.sampled_from(["female", "male"])),
        source_year=each(st.sampled_from([2023, 2024])),
        weight=each(st.floats(min_value=1e-3, max_value=1e6)),
    )


@PROPERTY
@given(people=crowds())
def test_every_rank_matches_an_exact_oracle(people):
    record, ranks, _, counts = _place(people)
    rows = people.assign(
        record=record, rank=ranks, band=people["age"].clip(upper=85) // 5
    )
    ranked = rows["record"].isin(US_PENSION_RANKED_RECORDS) & (rows["age"] >= 60)
    assert (rows.loc[~ranked, "rank"] == 0).all()
    groups = 0
    for _, group in rows[ranked].groupby(["source_year", "sex", "band"]):
        groups += 1
        people_there = list(
            zip(
                group["SS_VAL"].tolist(),
                map(Fraction, group["weight"].tolist()),
                group["rank"].tolist(),
                strict=True,
            )
        )
        total = sum(weight for _, weight, _ in people_there)
        for amount, _, rank in people_there:
            below = sum(w for other, w, _ in people_there if other < amount)
            equal = sum(w for other, w, _ in people_there if other == amount)
            assert rank == pytest.approx(
                float((below + equal / 2) / total), rel=1e-12, abs=1e-12
            )
    assert counts["groups"] == groups
    assert sum(counts["ranked_by_source_year"].values()) == int(ranked.sum())


@PROPERTY
@given(
    people=crowds(),
    stretch=st.sampled_from(
        [
            lambda amount: amount * 1000 + 7,
            lambda amount: amount**5,
            lambda amount: amount / 3,
            lambda amount: np.log1p(amount),
        ]
    ),
)
def test_stretched_dollars_move_no_record_and_no_rank(people, stretch):
    stretched = people.copy()
    stretched["SS_VAL"] = [
        stretch(amount) if amount else 0 for amount in people["SS_VAL"].tolist()
    ]
    before, after = _place(people), _place(stretched)
    assert after[0] == before[0]
    assert after[1].tobytes() == before[1].tobytes()
    assert after[2:] == before[2:]


@PROPERTY
@given(people=crowds(), data=st.data())
def test_no_order_of_the_rows_changes_a_rank(people, data):
    order = data.draw(st.permutations(range(len(people))))
    ranks = _place(people)[1]
    shuffled = _place(people.iloc[order].reset_index(drop=True))[1]
    assert shuffled.tobytes() == ranks[list(order)].tobytes()


@PROPERTY
@given(people=crowds())
def test_a_copy_of_everybody_at_half_the_weight_moves_nobody(people):
    record, ranks, *_ = _place(people)
    halved = people.assign(weight=people["weight"] / 2)
    twice = pd.concat([halved, halved], ignore_index=True)
    records, both, *_ = _place(twice)
    assert records == [*record, *record]
    assert both.tobytes() == np.concatenate([ranks, ranks]).tobytes()


@PROPERTY
@given(people=crowds())
def test_every_result_meets_the_two_concepts_own_rules(people):
    record, ranks, counts, _ = _place(people)
    assert set(record) <= set(US_PENSION_RECORD_DOMAIN)
    assert ((ranks >= 0) & (ranks < 1)).all()
    ranked = np.isin(record, US_PENSION_RANKED_RECORDS) & (people["age"] >= 60)
    assert ((ranks > 0) == ranked.to_numpy()).all()
    assert list(counts["by_source_year"]) == list(US_PENSION_RECORD_DOMAIN)
    assert sum(sum(row.values()) for row in counts["by_source_year"].values()) == len(
        people
    )
