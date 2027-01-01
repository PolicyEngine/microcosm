"""Related subfamilies in invented ACS archives, through the real unit builder."""

from random import Random
from zipfile import ZipFile

import pandas as pd
import pytest

from microcosm.build.serialization_dtypes import canonicalize_frame_string_dtypes
from microcosm.build.us_runtime.acs_local_spm_units import (
    split_acs_adult_nonrelative_spm_units,
)
from microcosm.build.us_runtime.acs_pums import AcsPumsSource, build_acs_pums_unit_frame
from microcosm.frame import WeightKind, Weights
from microcosm.frame.units import assign_us_unit_structure

POINTERS = ["A_SPOUSE", "A_MARITL", "PEPAR1", "PEPAR2"]


def _member(rel, age, role=None, number=1, *, sex=1, married=None):
    if married is None:
        married = role in (1, 2)
    return {
        "RELSHIPP": rel,
        "AGEP": age,
        "MAR": 1 if married else 5,
        "SEX": sex,
        "SFN": number if role is not None else None,
        "SFR": role,
        "PWGTP": 11,
        "ADJINC": 1_000_000,
        "WAGP": 30_000 if age >= 18 else 0,
        "SEMP": 0,
        "SSP": 0,
        "SSIP": 0,
        "RETP": 0,
        "INTP": 0,
        "OCCP": 1010 if age >= 18 else None,
        "INDP": 7380 if age >= 18 else None,
        "WKWN": 52 if age >= 18 else None,
        "ESR": 1 if age >= 18 else None,
    }


def _archive(path, *homes, missing=(), shuffle=False):
    households, people = [], []
    for i, home in enumerate(homes):
        serial = f"home{i:04d}"
        households.append(
            dict(
                SERIALNO=serial,
                NP=len(home),
                ST="06",
                PUMA="00100",
                WGTP=10,
                ADJHSG=1_000_000,
                TEN=3,
                BDSP=2,
                RNTP=1000,
                GRNTP=1200,
                TAXAMT=None,
                TYPEHUGQ=1,
            )
        )
        for line, row in enumerate(home, 1):
            people.append(dict(row, SERIALNO=serial, SPORDER=line))
    if shuffle:
        Random(42).shuffle(people)
        households.reverse()
    source = AcsPumsSource(path / "h.zip", path / "p.zip")
    with ZipFile(source.household_zip, "w") as archive:
        archive.writestr("psam_husa.csv", pd.DataFrame(households).to_csv(index=False))
    with ZipFile(source.person_zip, "w") as archive:
        table = pd.DataFrame(people).drop(columns=list(missing))
        archive.writestr("psam_pusa.csv", table.to_csv(index=False))
    return source


REF = _member(20, 55)
DAUGHTER = _member(25, 28, 3, sex=2)
GRANDCHILD = _member(30, 6, 5)
COUPLE = [_member(25, 30, 2), _member(32, 28, 2, sex=2)]
FAMILY = [REF, *COUPLE, _member(30, 4, 4)]


def _units(frame):
    person = frame.table("person")
    status = frame.table("tax_unit").set_index("tax_unit_id")["filing_status_input"]
    return {
        tuple(group.SPORDER): status.loc[unit]
        for unit, group in person.groupby("person_tax_unit_id")
    }


@pytest.mark.parametrize("age", [6, 16])
def test_grandchild_changes_tax_unit_only_when_enabled(tmp_path, age):
    source = _archive(tmp_path, [REF, DAUGHTER, _member(30, age, 5)])
    default, metadata = build_acs_pums_unit_frame(source)
    off, explicit = build_acs_pums_unit_frame(source, family_links=False)
    assert metadata == explicit
    assert "family_links" not in metadata
    for entity in default.entities:
        pd.testing.assert_frame_equal(default.table(entity), off.table(entity))
    assert _units(default) == (
        {(1, 3): "HEAD_OF_HOUSEHOLD", (2,): "SINGLE"}
        if age == 6
        else {(1,): "SINGLE", (2,): "SINGLE", (3,): "SINGLE"}
    )
    linked, _ = build_acs_pums_unit_frame(source, family_links=True)
    assert _units(linked) == {(1,): "SINGLE", (2, 3): "HEAD_OF_HOUSEHOLD"}
    person = linked.table("person")
    assert person.tax_unit_role_input.tolist() == ["HEAD", "HEAD", "DEPENDENT"]
    assert person.PEPAR1.tolist() == [0, 1, 2]


def test_two_subfamilies_keep_their_own_children(tmp_path):
    home = [REF, DAUGHTER, dict(DAUGHTER, SFN=2), dict(GRANDCHILD, SFN=2), GRANDCHILD]
    frame, _ = build_acs_pums_unit_frame(_archive(tmp_path, home), family_links=True)
    assert frame.table("person").PEPAR1.tolist() == [0, 1, 1, 3, 2]
    assert _units(frame) == {
        (1,): "SINGLE",
        (2, 5): "HEAD_OF_HOUSEHOLD",
        (3, 4): "HEAD_OF_HOUSEHOLD",
    }


@pytest.mark.parametrize(
    ("links", "students", "units"),
    [
        (False, False, {(1, 4): "HEAD_OF_HOUSEHOLD", (2,): "SINGLE", (3,): "SINGLE"}),
        (True, False, {(1,): "SINGLE", (2, 4): "HEAD_OF_HOUSEHOLD", (3,): "SINGLE"}),
        (False, True, {(1, 3, 4): "HEAD_OF_HOUSEHOLD", (2,): "SINGLE"}),
        (True, True, {(1, 3): "HEAD_OF_HOUSEHOLD", (2, 4): "HEAD_OF_HOUSEHOLD"}),
    ],
)
def test_students_and_links_in_one_home(tmp_path, links, students, units):
    """A son of 20 in college stays with his parent, the grandchild with hers."""
    son = dict(_member(25, 20), SCHG=15, WAGP=0)
    source = _archive(tmp_path, [REF, DAUGHTER, son, GRANDCHILD])
    frame, metadata = build_acs_pums_unit_frame(
        source, family_links=links, student_rule=students
    )
    assert _units(frame) == units
    assert ("family_links" in metadata, "student_rule" in metadata) == (links, students)


@pytest.mark.parametrize("relations", [(25, 32, 30), (29, 29, 28)])
@pytest.mark.parametrize("child", [False, True])
def test_married_relatives(tmp_path, relations, child):
    a, b, c = relations
    role = 2 if child else 1
    home = [
        _member(20, 27 if a == 29 else 55),
        _member(a, 52 if a == 29 else 30, role),
        _member(b, 50 if a == 29 else 28, role, sex=2),
    ]
    if child:
        home.append(_member(c, 12 if a == 29 else 4, 4))
    frame, _ = build_acs_pums_unit_frame(_archive(tmp_path, home), family_links=True)
    assert _units(frame) == {(1,): "SINGLE", (2, 3, 4) if child else (2, 3): "JOINT"}
    p = frame.table("person")
    assert p.A_SPOUSE.tolist()[1:3] == [3, 2]
    assert p.A_MARITL.tolist()[1:3] == [1, 1]
    assert p.person_marital_unit_id.iloc[1] == p.person_marital_unit_id.iloc[2]
    if child:
        assert (p.PEPAR1.iloc[3], p.PEPAR2.iloc[3]) == (2, 3)


def test_father_is_sibling_of_reference_person(tmp_path):
    home = [REF, _member(28, 40, 3), _member(33, 9, 6)]
    frame, _ = build_acs_pums_unit_frame(_archive(tmp_path, home), family_links=True)
    assert _units(frame) == {(1,): "SINGLE", (2, 3): "HEAD_OF_HOUSEHOLD"}


def test_minor_mother_and_baby_are_dependents_of_reference(tmp_path):
    home = [REF, _member(25, 17, 3, sex=2), _member(30, 0, 5)]
    frame, _ = build_acs_pums_unit_frame(_archive(tmp_path, home), family_links=True)
    assert _units(frame) == {(1, 2, 3): "HEAD_OF_HOUSEHOLD"}
    assert frame.table("person").tax_unit_role_input.tolist() == [
        "HEAD",
        "DEPENDENT",
        "DEPENDENT",
    ]
    assert frame.table("person").PEPAR1.tolist() == [0, 1, 2]


def test_grandchild_outside_subfamily(tmp_path):
    source = _archive(tmp_path, [REF, _member(30, 6)])
    frame, _ = build_acs_pums_unit_frame(source, family_links=True)
    assert _units(frame) == {(1, 2): "HEAD_OF_HOUSEHOLD"}


def test_equivalent_cps_records(tmp_path):
    cps = pd.DataFrame(
        {
            "PH_SEQ": [1] * 4,
            "A_LINENO": [1, 2, 3, 4],
            "A_AGE": [55, 30, 28, 4],
            "A_MARITL": [7, 1, 1, 7],
            "A_EXPRRP": [1, 5, 10, 7],
            "PEPAR1": [0, 1, 0, 2],
            "PEPAR2": [0, 0, 0, 3],
            "A_SPOUSE": [0, 3, 2, 0],
            "WSAL_VAL": [30_000, 30_000, 30_000, 0],
        }
    )
    expected = assign_us_unit_structure(
        cps, year=2024, household_weights=Weights([10], WeightKind.DESIGN)
    )
    expected = canonicalize_frame_string_dtypes(
        expected, boundary="CPS fixture", in_place=True
    )
    actual, _ = build_acs_pums_unit_frame(_archive(tmp_path, FAMILY), family_links=True)
    for entity in expected.entities:
        if entity != "person":
            key = f"person_{entity}_id"
            assert actual.table("person")[key].equals(expected.table("person")[key])
    assert _units(actual) == {(1,): "SINGLE", (2, 3, 4): "JOINT"}
    assert actual.table("tax_unit").equals(expected.table("tax_unit"))


def test_tax_units_stay_inside_poverty_units(tmp_path):
    source = _archive(tmp_path, [*FAMILY, _member(34, 33)])
    frame, _ = build_acs_pums_unit_frame(source, family_links=True)
    split, _ = split_acs_adult_nonrelative_spm_units(frame)
    p = split.table("person")
    assert p.person_spm_unit_id.nunique() == 2
    assert p.groupby("person_tax_unit_id").person_spm_unit_id.nunique().eq(1).all()


@pytest.mark.parametrize("column", ["SFN", "SFR"])
def test_missing_column_matters_only_with_links(tmp_path, column):
    source = _archive(tmp_path, FAMILY, missing=[column])
    frame, _ = build_acs_pums_unit_frame(source)
    assert not {"SFN", "SFR"}.intersection(frame.table("person"))
    with pytest.raises(ValueError, match=column):
        build_acs_pums_unit_frame(source, family_links=True)


@pytest.mark.parametrize(
    "number,role",
    [
        (5, 1),
        (1, 7),
        (1, 0),
        (0, 1),
        (1, 1.5),
        (1.5, 1),
        (1, "bad"),
        ("NA", 1),
        (1, None),
        (None, 1),
    ],
)
def test_bad_codes(tmp_path, number, role):
    source = _archive(tmp_path, [REF, dict(DAUGHTER, SFN=number, SFR=role)])
    with pytest.raises(ValueError, match="SFN|SFR"):
        build_acs_pums_unit_frame(source, family_links=True)


def test_row_order_and_chunk_boundaries(tmp_path):
    homes = [FAMILY, [REF, DAUGHTER, GRANDCHILD]]
    normal, meta = build_acs_pums_unit_frame(
        _archive(tmp_path, *homes), family_links=True
    )
    shuffled, other = build_acs_pums_unit_frame(
        _archive(tmp_path, *homes, shuffle=True), chunksize=1, family_links=True
    )
    assert meta == other
    for entity in normal.entities:
        pd.testing.assert_frame_equal(normal.table(entity), shuffled.table(entity))
    assert meta["family_links"] == {
        "patterns": {
            "couple_with_children": {"records": 1, "weighted": 10},
            "single_parent": {"records": 1, "weighted": 10},
        },
        "people_by_relshipp": {
            "25": {"records": 2, "weighted": 22},
            "30": {"records": 2, "weighted": 22},
            "32": {"records": 1, "weighted": 11},
        },
        "skipped": {},
    }


def test_broken_patterns_unchanged_and_counted(tmp_path):
    spouse = _member(29, 76, 1)
    source = _archive(
        tmp_path,
        [REF, spouse],
        [REF, spouse, spouse, spouse],
        [REF, GRANDCHILD],
        [REF, DAUGHTER, DAUGHTER, GRANDCHILD],
        [REF, *COUPLE],
        [REF, spouse, dict(spouse, MAR=4)],
        [_member(20, 55, 1), spouse],
        [_member(20, 55, married=True), _member(21, 54, 1), spouse],
    )
    normal, _ = build_acs_pums_unit_frame(source)
    linked, meta = build_acs_pums_unit_frame(source, family_links=True)
    for entity in normal.entities:
        pd.testing.assert_frame_equal(normal.table(entity), linked.table(entity))
    assert meta["family_links"] == {
        "patterns": {},
        "people_by_relshipp": {},
        "skipped": {
            "invalid_pattern": {"records": 5, "weighted": 50},
            "unmarried": {"records": 1, "weighted": 10},
            "reference_or_spouse": {"records": 2, "weighted": 20},
        },
    }


def _slow_links(home):
    """Independent line-by-line oracle for homes with one unmarried reference."""
    result = {}
    groups = {}
    for line, row in enumerate(home, 1):
        parent = int(row["RELSHIPP"] in (25, 26, 27))
        result[line] = [0, 3 if row["MAR"] == 1 else 7, parent, 0]
        if row["SFN"] is not None:
            groups.setdefault(row["SFN"], []).append(line)
    for lines in groups.values():
        roles = {line: home[line - 1]["SFR"] for line in lines}
        ordered = sorted(roles.values())
        adults = [line for line in lines if roles[line] <= 3]
        children = [line for line in lines if roles[line] >= 4]
        if ordered == [1, 1] or (children and ordered == [2, 2] + [4] * len(children)):
            a, b = adults
            if any(home[line - 1]["MAR"] != 1 for line in adults):
                continue
            result[a][:2] = [b, 1]
            result[b][:2] = [a, 1]
        elif not children or ordered not in (
            [3] + [5] * len(children),
            [3] + [6] * len(children),
        ):
            continue
        for line in children:
            result[line][2:] = (adults + [0])[:2]
    return list(result.values())


def test_arrays_match_home_by_home_and_preserve_source_columns(tmp_path):
    rng = Random(2443)
    homes = []
    for _ in range(64):
        relatives = []
        for number in rng.sample(range(1, 5), rng.randint(1, 3)):
            n = rng.randint(1, 3)
            roles = rng.choice(
                [
                    [1, 1],
                    [2, 2] + [4] * n,
                    [3] + [5] * n,
                    [3] + [6] * n,
                    [1],
                    [2, 4],
                    [3, 3, 6],
                ]
            )
            for role in roles:
                rel = rng.choice([25, 26, 27, 28, 29, 32]) if role <= 3 else 30
                age = rng.randint(25, 55) if role <= 3 else rng.randint(0, 17)
                married = role in (1, 2) and rng.random() > 0.15
                relatives.append(_member(rel, age, role, number, married=married))
        rng.shuffle(relatives)
        homes.append([REF, *relatives])
    source = _archive(tmp_path, *homes)
    linked, _ = build_acs_pums_unit_frame(source, family_links=True)
    normal, _ = build_acs_pums_unit_frame(source)
    p = linked.table("person")
    assert p[POINTERS].values.tolist() == [
        row for home in homes for row in _slow_links(home)
    ]
    # These memberships and flags are derived after the loader adds pointers.
    derived = [
        "person_tax_unit_id",
        "person_marital_unit_id",
        "tax_unit_role_input",
        "is_related_to_head_or_spouse",
    ]
    assert not {"SFN", "SFR"}.intersection(p)
    pd.testing.assert_frame_equal(
        p.drop(columns=POINTERS + derived),
        normal.table("person").drop(columns=POINTERS + derived),
    )


def test_seeded_dependent_income_before_and_after(tmp_path):
    from microcosm.build.us_runtime.acs_local_dependent_income import (
        with_acs_local_dependent_income,
    )

    rng = Random(884)
    homes = []
    for _ in range(120):
        age = rng.randrange(18)
        parents, role = rng.choice([([DAUGHTER], 5), (COUPLE, 4), ([], None)])
        homes.append([REF, *parents, _member(30, age, role)])
    source = _archive(tmp_path, *homes)

    def reconcile(enabled):
        frame, _ = build_acs_pums_unit_frame(source, family_links=enabled)
        p = frame.table("person")
        frame = frame.replace_tables(
            person=p.assign(
                age=p.AGEP,
                acs_interest_dividend_rental_income=p.INTP,
                acs_retirement_income=p.RETP,
                OIP=0.0,
                taxable_interest_income=100.0,
                taxable_private_pension_income=0.0,
                miscellaneous_income=0.0,
            )
        )
        adjusted, _ = with_acs_local_dependent_income(frame)
        return adjusted.table("person")

    before, after = reconcile(False), reconcile(True)
    # Under 15 the draw is always cleared. From 15 a new dependent's own
    # zero survey answer replaces the draw that a separate filer kept.
    changed = before.taxable_interest_income.ne(after.taxable_interest_income)
    assert changed.any()
    assert changed.equals(
        before.tax_unit_role_input.eq("HEAD")
        & after.tax_unit_role_input.eq("DEPENDENT")
        & after.AGEP.between(15, 17)
    )
    assert before.taxable_interest_income[changed].eq(100).all()
    assert after.taxable_interest_income[changed].eq(0).all()


PARENTS = [_member(20, 40), _member(29, 70, 1), _member(29, 68, 1, sex=2)]
MOTHER = [_member(20, 27), _member(29, 52, 3, sex=2), _member(28, 12, 5)]


@pytest.mark.parametrize(
    "home,draw,expected",
    [
        (PARENTS, 3, [3, 1, 1]),
        (MOTHER, 3, [3, 2, 3]),
        ([*MOTHER, _member(28, 25)], 0, [0, 2, 0, 0]),
        ([*MOTHER, _member(28, 25)], 3, [3, 3, 3, 3]),
        ([*PARENTS, _member(28, 25, 3, 2), _member(33, 2, 6, 2)], 2, [2, 2, 2, 1, 2]),
    ],
)
def test_linked_parent_counts(tmp_path, home, draw, expected):
    from microcosm.build.us_runtime.acs_multispine import _with_linked_own_children

    tables = {}
    frame, _ = build_acs_pums_unit_frame(
        _archive(tmp_path, home), family_links=True, family_link_tables=tables
    )
    frame = frame.with_columns("person", own_children_in_household=draw)
    result = _with_linked_own_children(frame, tables["members"])
    for entity in frame.entities:
        before = frame.table(entity)
        if entity == "person":
            before = before.assign(own_children_in_household=expected)
        pd.testing.assert_frame_equal(result.table(entity), before)


@pytest.mark.parametrize("home", [PARENTS, MOTHER])
def test_reference_parent_pointers_stay_absent(tmp_path, home):
    source = _archive(tmp_path, home)
    for links in (False, True):
        frame, _ = build_acs_pums_unit_frame(source, family_links=links)
        people = frame.table("person")
        reference = people.loc[people.RELSHIPP.eq(20), ["PEPAR1", "PEPAR2"]]
        assert reference.values.tolist() == [[0, 0]]


STUDENT_PARENT_HOME = [
    _member(20, 48, married=True),
    _member(21, 46, married=True, sex=2),
    dict(_member(25, 20, 3, sex=2), SCHG=15, WAGP=0),
    _member(30, 1, 5),
]


@pytest.mark.parametrize(
    "links,students,units",
    [
        (False, False, {(1, 2, 4): "JOINT", (3,): "SINGLE"}),
        (True, False, {(1, 2): "JOINT", (3, 4): "HEAD_OF_HOUSEHOLD"}),
        (False, True, {(1, 2, 3, 4): "JOINT"}),
        (True, True, {(1, 2, 3, 4): "JOINT"}),
    ],
)
def test_student_parent_units(tmp_path, links, students, units):
    source = _archive(tmp_path, STUDENT_PARENT_HOME)
    frame, metadata = build_acs_pums_unit_frame(
        source, family_links=links, student_rule=students
    )
    assert _units(frame) == units
    assert frame.table("person").PEPAR1.iloc[3] == (3 if links else 0)
    if not links and not students:
        legacy, original = build_acs_pums_unit_frame(
            _archive(tmp_path, STUDENT_PARENT_HOME, missing=("SFN", "SFR"))
        )
        assert metadata == original
        for entity in legacy.entities:
            pd.testing.assert_frame_equal(frame.table(entity), legacy.table(entity))
        assert frame.weights_for("household").values.tolist() == [10]


@pytest.mark.parametrize("rent", [False, True])
def test_student_parent_counts_final_before_wic(tmp_path, monkeypatch, rent):
    from dataclasses import make_dataclass

    from microcosm.build.us_runtime import acs_multispine

    source = _archive(tmp_path, STUDENT_PARENT_HOME)
    base, _ = build_acs_pums_unit_frame(source)
    base = base.with_columns(
        "person", takes_up_wic_if_eligible=False, farm_rent_income=[9.0, 0, 0, 0]
    )
    column = "own_children_in_household"

    drawn = {
        "imputed_inputs": (),
        "fit_records": (),
        "deferred_inputs": (),
        "resolved_donor_channel": "puf_support",
    }
    result_type = make_dataclass("Transferred", ["frame", *drawn])
    student = "is_full_time_college_student"
    flags = [False, True, True, False]
    investment = {"rule": "investment"}

    def transfer(recipient, donor, **options):
        return result_type(
            frame=recipient.with_columns("person", own_children_in_household=4), **drawn
        )

    def own_investment(frame):
        assert not rent
        return frame.with_columns("person", investment_marker=5), investment

    def investment_and_rent(frame, donor):
        assert rent and donor.person_amounts.tolist() == [9, 0, 0, 0]
        frame = frame.with_columns("person", investment_marker=5)
        return frame, investment, {"rule": "rent"}

    def student_flag(frame, donor, **options):
        # Only after the investment rule, and before the family links.
        assert frame.table("person").investment_marker.eq(5).all()
        assert frame.table("person")[column].tolist() == [4] * 4
        return frame.with_columns("person", **{student: flags}), {"rule": "student"}

    def wic(frame, **options):
        assert frame.table("person")[column].tolist() == [1, 1, 1, 4]
        assert frame.table("person")[student].tolist() == flags
        # A sentinel exposes even a repeat write of the same counts.
        return frame.with_columns(
            "person", own_children_in_household=7, takes_up_wic_if_eligible=False
        ), {}

    monkeypatch.setattr(acs_multispine, "normalize_acs_pension_donor", lambda f: f)
    monkeypatch.setattr(acs_multispine, "transfer_acs_inputs", transfer)
    monkeypatch.setattr(acs_multispine, "with_own_investment", own_investment)
    monkeypatch.setattr(
        acs_multispine, "with_own_investment_and_farm_rent_holders", investment_and_rent
    )
    monkeypatch.setattr(acs_multispine, "with_acs_local_student_flag", student_flag)
    monkeypatch.setattr(acs_multispine, "with_acs_local_wic_take_up", wic)
    monkeypatch.setattr(acs_multispine, "with_optional_acs_spine", lambda b, f, **kw: f)
    result = acs_multispine.build_optional_acs_multispine(
        base,
        source,
        own_investment=True,
        farm_rent_holders=rent,
        student_rule=True,
        family_links=True,
        own_children_from_relationship=True,
        wic_take_up=True,
    )
    person = result.frame.table("person")
    assert person[column].tolist() == [7] * 4
    assert person[student].tolist() == flags
    assert person.investment_marker.tolist() == [5] * 4
    found = result.provenance.get("acs_local_farm_rent_holders")
    assert found == ({"rule": "rent"} if rent else None)
    receipts = ("own_investment", "student_flag", "own_children")
    assert {key: result.provenance[key] for key in receipts} == {
        "own_investment": investment,
        "student_flag": {"rule": "student"},
        "own_children": {
            "changed": 2,
            "transitions": [{"old": 4, "new": 1, "records": 2}],
        },
    }


SPOUSES = [_member(20, 32, married=True), _member(21, 30, married=True, sex=2)]
IN_LAWS = [_member(31, 65, 1), _member(31, 62, 1, sex=2)]
MOTHER_IN_LAW = [_member(31, 53, 3, sex=2), _member(33, 13, 5)]


def _assert_in_law_counts(tmp_path, home, draw, expected):
    from microcosm.build.us_runtime.acs_multispine import _with_linked_own_children

    tables = {}
    frame, _ = build_acs_pums_unit_frame(
        _archive(tmp_path, home), family_links=True, family_link_tables=tables
    )
    people = frame.table("person")
    couple = people.RELSHIPP.isin([20, 21, 23])
    assert people.loc[couple, ["PEPAR1", "PEPAR2"]].eq(0).all().all()
    frame = frame.with_columns("person", own_children_in_household=draw)
    result = _with_linked_own_children(frame, tables["members"])
    for entity in frame.entities:
        before = frame.table(entity)
        if entity == "person":
            before = before.assign(own_children_in_household=expected)
        pd.testing.assert_frame_equal(result.table(entity), before)


@pytest.mark.parametrize(
    "home,expected",
    [
        ([*SPOUSES, *IN_LAWS], [3, 3, 1, 1]),
        ([SPOUSES[0], _member(23, 30, married=True), *IN_LAWS], [3, 3, 1, 1]),
        ([REF, *IN_LAWS], [3, 0, 0]),
        ([*SPOUSES, *MOTHER_IN_LAW], [3, 3, 2, 3]),
        (
            [*SPOUSES, *MOTHER_IN_LAW, _member(29, 55, 3, 2), _member(28, 14, 5, 2)],
            [3, 3, 2, 3, 2, 3],
        ),
    ],
)
def test_in_law_counts_resident_spouse(tmp_path, home, expected):
    _assert_in_law_counts(tmp_path, home, 3, expected)


def test_in_law_links_off(tmp_path):
    home = [*SPOUSES, *IN_LAWS]
    tables = {}
    off, _ = build_acs_pums_unit_frame(
        _archive(tmp_path, home), family_links=False, family_link_tables=tables
    )
    assert tables == {}
    legacy, _ = build_acs_pums_unit_frame(
        _archive(tmp_path, home, missing=("SFN", "SFR"))
    )
    for entity in off.entities:
        pd.testing.assert_frame_equal(off.table(entity), legacy.table(entity))


@pytest.mark.parametrize("draw,expected", [(0, 2), (3, 3)])
def test_in_law_other_relative_outside_subfamily(tmp_path, draw, expected):
    # Only the younger child and the spouse are known children. The other
    # relative could be another sibling of the spouse.
    home = [*SPOUSES, *MOTHER_IN_LAW, _member(33, 25)]
    _assert_in_law_counts(tmp_path, home, draw, [draw, draw, expected, draw, draw])
