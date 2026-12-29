"""Donor-decoding profiles: the closed document and the reader's staging.

A synthetic donor carries the raw survey answers a profile reads. Without a
profile the reader reads exactly what it did before; with one it stages
tenure, marital status and full-time study, reconciles housing costs with
tenure, and records what it did. The property tests drive the staging
against an independent oracle. No test opens a real donor.
Version 2 also stages school enrollment from the pinned survey code and age.
Version 3 counts each housing cost's zeros in its paying tenures and can
fill a zero rent from the rented households that pay one.
Version 4 is version 2 plus weeks looking for work and labour force status,
both read from raw survey codes and never from a US benefit.
Version 5 is version 4 plus the two rank-only concepts that
``test_transport_us_pension.py`` tests.
"""

import itertools
import json
import os
import pickle
import re
import subprocess
import sys
from hashlib import sha256
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import microcosm.frame.transport as transport_module
from microcosm.frame.concepts import (
    ENROLLMENT_DOMAIN,
    LABOUR_FORCE_STATUS_DOMAIN,
    MARITAL_STATUS_DOMAIN,
    RENTED_TENURES,
    SOURCE_HOUSEHOLD_ID_COLUMN,
    TENURE_DOMAIN,
    validate_concept_tables,
)
from microcosm.frame.transport import (
    DONOR_PROFILE_CHOICES,
    DONOR_PROFILE_FORMAT,
    DonorProfile,
    parse_donor_profile,
    read_populace_us_donor,
)
from test_support.microcosm_frame.shared_source_literals import (
    country_or_digest_literals,
)
from test_support.paths import paths_for

FIXTURE = paths_for("microcosm-frame").tests / "fixtures/transport/synthetic_donor.json"
PROPERTY = settings(
    max_examples=60,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
NAME, VERSION = "populace-us-cps-asec", 1
OFFERED = {
    "assisted_renter_tenure": ("rented_public_authority", "rented_private"),
    "blank_full_time_study": ("refuse", "read_false"),
    "housing_cost_contradicting_tenure": ("tenure_wins", "refuse"),
}
CHOICES = {
    "assisted_renter_tenure": "rented_public_authority",
    "blank_full_time_study": "read_false",
    "housing_cost_contradicting_tenure": "tenure_wins",
}
SCHOOL_OFFERED = {
    "school_enrollment_college": ("tertiary", "post_secondary_non_tertiary"),
    "school_enrollment_high_school": ("upper_secondary", "lower_secondary"),
    "school_enrollment_under_16": ("assumed_universal_schooling", "not_enrolled"),
}
SCHOOL_CHOICES = {field: values[0] for field, values in SCHOOL_OFFERED.items()}
RENT_ZERO_OFFERED = {
    "zero_rent_in_rented_tenure": ("keep_zero", "draw_from_paying_renters"),
}
WEEKS_OFFERED = {"weeks_looking_not_asked": ("read_zero", "refuse")}
WEEKS_CHOICES = {"weeks_looking_not_asked": "read_zero"}
STAGED = {
    "person": ("legal_marital_status", "enrolled_full_time"),
    "household": ("tenure",),
}
#: The codes the oracle reads, written out independently of the module. The
#: official 2025 CPS ASEC data dictionary, printed page 6C-3
#: (https://www2.census.gov/programs-surveys/cps/datasets/2025/march/asec2025_ddl_pub_full.pdf),
#: maps codes 1 to 3 to married, 4 widowed, 5 divorced, 6 separated and 7
#: never married.
A_MARITL = {
    1: "married",
    2: "married",
    3: "married",
    4: "widowed",
    5: "divorced",
    6: "separated",
    7: "never_married",
}


def _canonical(document: dict) -> str:
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _document(donor_sha256: str, *, version=VERSION, **choices) -> dict:
    return {
        "format": DONOR_PROFILE_FORMAT,
        "profile": NAME,
        "version": version,
        "donor_sha256": donor_sha256,
        "choices": {
            **CHOICES,
            **(SCHOOL_CHOICES if version in (2, 4, 5) else {}),
            **(WEEKS_CHOICES if version in (4, 5) else {}),
            **choices,
        },
    }


def _profile(donor_sha256: str, **choices) -> DonorProfile:
    return parse_donor_profile(_canonical(_document(donor_sha256, **choices)))


def _raw_tables() -> dict[str, pd.DataFrame]:
    """The synthetic donor plus the raw columns a profile reads.

    Household 101 owns with a mortgage and carries rent; household 202 rents,
    with one assisted and one unassisted SPM unit, and carries mortgage
    interest. Person 4 (source year 2024) has blank enrollment answers.
    """
    document = json.loads(FIXTURE.read_text())
    tables = {name: pd.DataFrame(rows) for name, rows in document["tables"].items()}
    person = tables["person"]
    person["home_mortgage_interest"] = [12.0, 0.0, 0.0, 7.0, 0.0, 0.0]
    person["person_spm_unit_id"] = [11, 11, 11, 21, 22, 22]
    person["A_MARITL"] = [1, 1, 7, 1, 1, 7]
    person["A_ENRLW"] = [2.0, 1.0, 1.0, np.nan, 0.0, 1.0]
    person["A_FTPT"] = [0.0, 1.0, 1.0, np.nan, 0.0, 2.0]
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


def _write(path: Path, tables: dict[str, pd.DataFrame], *, fixed=()) -> dict:
    """Write and pin a donor. Tables named in ``fixed`` use PyTables' fixed
    format, which can hold an object column of mixed types."""
    with pd.HDFStore(path, mode="w") as store:
        for name, table in tables.items():
            store.put(name, table, format="fixed" if name in fixed else "table")
    return {
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "size": path.stat().st_size,
    }


def _read(tmp_path, tables=None, **choices):
    path = tmp_path / "donor.h5"
    pin = _write(path, _raw_tables() if tables is None else tables)
    return read_populace_us_donor(
        path, **pin, profile=_profile(pin["sha256"], **choices)
    )


# --- The document -----------------------------------------------------------


def test_the_value_sets_live_in_one_place_and_name_the_donor_family():
    assert DONOR_PROFILE_FORMAT == "microcosm.donor-profile/1"
    assert {key: dict(value) for key, value in DONOR_PROFILE_CHOICES.items()} == {
        (NAME, VERSION): OFFERED,
        (NAME, 2): {**OFFERED, **SCHOOL_OFFERED},
        (NAME, 3): {**OFFERED, **RENT_ZERO_OFFERED},
        (NAME, 4): {**OFFERED, **SCHOOL_OFFERED, **WEEKS_OFFERED},
        (NAME, 5): {**OFFERED, **SCHOOL_OFFERED, **WEEKS_OFFERED},
    }
    # Every tenure a choice can write is a schema tenure.
    assert set(OFFERED["assisted_renter_tenure"]) <= set(TENURE_DOMAIN)


def test_version_5_document_includes_the_school_and_job_search_choices():
    profile = _profile("a" * 64, version=5)
    assert dict(profile.choices) == {**CHOICES, **SCHOOL_CHOICES, **WEEKS_CHOICES}


def test_the_document_parses_once_into_its_canonical_text_and_digest():
    text = _canonical(_document("a" * 64))
    profile = parse_donor_profile(text)
    assert (profile.name, profile.version, profile.donor_sha256) == (
        NAME,
        VERSION,
        "a" * 64,
    )
    assert dict(profile.choices) == CHOICES
    assert profile.canonical_text == text
    assert profile.sha256 == sha256(text.encode("utf-8")).hexdigest()
    assert parse_donor_profile(text) == profile
    # The document carries no target_references key, which composition trims.
    assert "target_references" not in json.loads(text)


@pytest.mark.parametrize(
    "values", list(itertools.product(*OFFERED.values())), ids=lambda v: "-".join(v)
)
def test_every_offered_choice_value_parses(values):
    choices = dict(zip(OFFERED, values, strict=True))
    profile = _profile("b" * 64, **choices)
    assert dict(profile.choices) == choices


def _without(document, *path):
    document = json.loads(json.dumps(document))
    target = document
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return document


def _with(document, value, *path):
    document = json.loads(json.dumps(document))
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return document


BASE = _document("c" * 64)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([BASE], "must be a JSON object"),
        ("text", "must be a JSON object"),
        (_with(BASE, "x", "target_references"), r"unknown field\(s\) \['target_"),
        (_with(BASE, "nz", "country"), r"unknown field\(s\) \['country'\]"),
        (_with(BASE, "d" * 64, "donor_profile_sha256"), "unknown field"),
        (_without(BASE, "format"), r"lacks field\(s\) \['format'\]"),
        (_without(BASE, "profile"), r"lacks field\(s\) \['profile'\]"),
        (_without(BASE, "version"), r"lacks field\(s\) \['version'\]"),
        (_without(BASE, "donor_sha256"), r"lacks field\(s\) \['donor_sha256'\]"),
        (_without(BASE, "choices"), r"lacks field\(s\) \['choices'\]"),
        (
            _with(BASE, "microcosm.donor-profile/2", "format"),
            "Unknown donor profile format",
        ),
        (_with(BASE, "populace-us", "profile"), "Unknown donor profile"),
        (_with(BASE, 99, "version"), "Unknown donor profile"),
        (_with(BASE, "1", "version"), "int version"),
        (_with(BASE, True, "version"), "int version"),
        (_with(BASE, 1.0, "version"), "int version"),
        (_with(BASE, "C" * 64, "donor_sha256"), "64 lowercase hexadecimal"),
        (_with(BASE, "c" * 63, "donor_sha256"), "64 lowercase hexadecimal"),
        (_with(BASE, None, "donor_sha256"), "64 lowercase hexadecimal"),
        (_with(BASE, [], "choices"), "choices must be an object"),
        (_with(BASE, "x", "choices", "rent_rule"), r"declares no choice field\(s\)"),
        (
            _without(BASE, "choices", "blank_full_time_study"),
            r"requires choice field\(s\) \['blank_full_time_study'\]",
        ),
        (
            _with(BASE, "rented_nonprofit_social", "choices", "assisted_renter_tenure"),
            "must be one of",
        ),
        (_with(BASE, "impute", "choices", "blank_full_time_study"), "must be one of"),
        (_with(BASE, "keep", "choices", "housing_cost_contradicting_tenure"), "one of"),
        (_with(BASE, 1, "choices", "blank_full_time_study"), "must be one of"),
    ],
)
def test_an_unknown_or_missing_part_of_the_document_refuses(document, message):
    with pytest.raises(ValueError, match=message):
        parse_donor_profile(_canonical(document))


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(BASE, sort_keys=True),
        json.dumps(BASE, separators=(",", ":")),
        _canonical(BASE) + "\n",
        _canonical(BASE).replace('"profile"', '"\\u0070rofile"'),
    ],
)
def test_a_non_canonical_spelling_refuses(text):
    assert json.loads(text) == BASE
    with pytest.raises(ValueError, match="must be canonical JSON"):
        parse_donor_profile(text)


@pytest.mark.parametrize(
    ("text", "error", "message"),
    [
        (None, TypeError, "must be JSON text"),
        (b"{}", TypeError, "must be JSON text"),
        ("{", ValueError, "is not JSON"),
        ('{"format":NaN}', ValueError, "cannot hold NaN"),
        (
            _canonical(BASE)[:-1] + ',"version":1}',
            ValueError,
            "repeats a key",
        ),
    ],
)
def test_a_document_that_is_not_one_json_object_refuses(text, error, message):
    with pytest.raises(error, match=message):
        parse_donor_profile(text)


def test_a_profile_built_directly_is_held_to_the_same_closed_sets():
    with pytest.raises(ValueError, match="must be one of"):
        DonorProfile(NAME, VERSION, "a" * 64, {**CHOICES, "blank_full_time_study": "x"})
    with pytest.raises(ValueError, match="Unknown donor profile"):
        DonorProfile("populace-us-cps-asec-nz", VERSION, "a" * 64, CHOICES)


BASE_2 = _document("c" * 64, version=2)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (_with(BASE, 2, "version"), "requires choice field"),
        *(
            (_with(BASE, values[0], "choices", field), "declares no choice field")
            for field, values in SCHOOL_OFFERED.items()
        ),
        *(
            (
                _without(BASE_2, "choices", field),
                rf"requires choice field\(s\) \['{field}'\]",
            )
            for field in SCHOOL_OFFERED
        ),
        *(
            (_with(BASE_2, "guess", "choices", field), "must be one of")
            for field in SCHOOL_OFFERED
        ),
        # A value another field offers is still outside this field's set.
        (
            _with(BASE_2, "tertiary", "choices", "school_enrollment_high_school"),
            "must be one of",
        ),
        (
            _with(BASE_2, "lower_secondary", "choices", "school_enrollment_under_16"),
            "must be one of",
        ),
    ],
)
def test_school_enrollment_choices_are_closed_and_require_version_2(document, message):
    with pytest.raises(ValueError, match=message):
        parse_donor_profile(_canonical(document))


@PROPERTY
@given(
    values=st.tuples(*(st.sampled_from(values) for values in OFFERED.values())),
    digest=st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
    position=st.integers(min_value=0, max_value=300),
)
def test_canonical_text_round_trips_and_any_inserted_space_refuses(
    values, digest, position
):
    choices = dict(zip(OFFERED, values, strict=True))
    text = _canonical(_document(digest, **choices))
    profile = parse_donor_profile(text)
    assert profile.canonical_text == text
    assert dict(profile.choices) == choices
    # A space anywhere either breaks the JSON, changes a name or value, or
    # respells the same document; each refuses.
    cut = position % (len(text) + 1)
    with pytest.raises(ValueError):
        parse_donor_profile(text[:cut] + " " + text[cut:])


# --- The reader without a profile -------------------------------------------


def test_without_a_profile_the_reader_opens_no_spm_unit_and_stages_nothing(
    tmp_path, monkeypatch
):
    path = tmp_path / "donor.h5"
    pin = _write(path, _raw_tables())
    opened = []
    real = transport_module.read_frame_table

    def spy(store, key):
        opened.append(key)
        return real(store, key)

    monkeypatch.setattr(transport_module, "read_frame_table", spy)
    plain = read_populace_us_donor(path, **pin)
    explicit = read_populace_us_donor(path, **pin, profile=None)
    assert opened == ["person", "household"] * 2
    for donor in (plain, explicit):
        assert donor.donor_profile is None
        for entity, columns in STAGED.items():
            assert not set(columns) & set(donor.tables[entity].columns)
    for entity in ("person", "household"):
        pd.testing.assert_frame_equal(plain.tables[entity], explicit.tables[entity])
    # The unprofiled frame keeps the donor's rent on the owner household.
    assert plain.tables["household"]["rent"].tolist() == [25.0, 0.0]
    assert plain.tables["household"]["mortgage_interest"].tolist() == [12.0, 7.0]
    assert validate_concept_tables(plain.tables) == ()


# --- The reader with a profile ----------------------------------------------


def _school_tables(ages, school_codes):
    tables = _raw_tables()
    person = tables["person"]
    person["age"] = ages
    person["A_HSCOL"] = school_codes
    observed_full_time = (person["age"] >= 16) & person["A_HSCOL"].isin([1, 2])
    person["A_ENRLW"] = observed_full_time.astype(int)
    person["A_FTPT"] = observed_full_time.astype(int)
    return tables


@pytest.mark.parametrize(
    ("ages", "school_codes", "choices", "expected"),
    [
        (
            [2, 3, 5, 6, 11, 12],
            [0, 0, 0, 0, 0, 0],
            {},
            [
                "not_enrolled",
                "early_childhood",
                "early_childhood",
                "primary",
                "primary",
                "lower_secondary",
            ],
        ),
        (
            [0, 15, 16, 16, 16, 78],
            [2, 1, 0, 1, 2, 0],
            {},
            [
                "not_enrolled",
                "lower_secondary",
                "not_enrolled",
                "upper_secondary",
                "tertiary",
                "not_enrolled",
            ],
        ),
        (
            [0, 15, 16, 16, 16, 78],
            [2, 1, 0, 1, 2, 0],
            {field: values[1] for field, values in SCHOOL_OFFERED.items()},
            [
                "not_enrolled",
                "not_enrolled",
                "not_enrolled",
                "lower_secondary",
                "post_secondary_non_tertiary",
                "not_enrolled",
            ],
        ),
        # Each choice alone: the under-16 choice leaves adults as they were,
        # and an adult choice leaves the age rule as it was.
        (
            [0, 15, 16, 16, 16, 78],
            [2, 1, 0, 1, 2, 0],
            {"school_enrollment_under_16": "not_enrolled"},
            [
                "not_enrolled",
                "not_enrolled",
                "not_enrolled",
                "upper_secondary",
                "tertiary",
                "not_enrolled",
            ],
        ),
        (
            [0, 15, 16, 16, 16, 78],
            [2, 1, 0, 1, 2, 0],
            {"school_enrollment_high_school": "lower_secondary"},
            [
                "not_enrolled",
                "lower_secondary",
                "not_enrolled",
                "lower_secondary",
                "tertiary",
                "not_enrolled",
            ],
        ),
        (
            [0, 15, 16, 16, 16, 78],
            [2, 1, 0, 1, 2, 0],
            {"school_enrollment_college": "post_secondary_non_tertiary"},
            [
                "not_enrolled",
                "lower_secondary",
                "not_enrolled",
                "upper_secondary",
                "post_secondary_non_tertiary",
                "not_enrolled",
            ],
        ),
    ],
)
def test_stages_school_enrollment_with_version_2(
    tmp_path, ages, school_codes, choices, expected
):
    path = tmp_path / "donor.h5"
    pin = _write(path, _school_tables(ages, school_codes))
    version1 = read_populace_us_donor(path, **pin, profile=_profile(pin["sha256"]))
    version2 = read_populace_us_donor(
        path, **pin, profile=_profile(pin["sha256"], version=2, **choices)
    )
    assert "education_enrollment" not in version1.donor_profile
    person = version2.tables["person"]
    assert person["education_enrollment"].tolist() == expected
    assert person["education_enrollment"].dtype == person["sex"].dtype
    pd.testing.assert_frame_equal(
        person.drop(columns="education_enrollment"), version1.tables["person"]
    )
    assert validate_concept_tables(version2.tables) == ()
    assert version2.donor_profile["education_enrollment"] == {
        "source_column": "A_HSCOL",
        "count_by_enrollment": {
            value: expected.count(value) for value in ENROLLMENT_DOMAIN
        },
        "under_16_persons": sum(age < 16 for age in ages),
        "under_16_codes_replaced": sum(
            age < 16 and code != 0 for age, code in zip(ages, school_codes, strict=True)
        ),
    }


@pytest.mark.parametrize(
    ("code", "match"),
    [(np.nan, "blank values"), (3, "codes outside"), (1.5, "codes outside")],
)
def test_version_2_rejects_bad_school_codes_even_under_16(tmp_path, code, match):
    tables = _school_tables([2, 3, 5, 6, 11, 12], [code, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match=rf"A_HSCOL.*{match}"):
        _read(tmp_path, tables=tables, version=2)


@pytest.mark.parametrize("column", ["A_HSCOL", "age"])
def test_version_2_requires_school_code_and_age_columns(tmp_path, column):
    tables = _school_tables([2, 3, 5, 6, 11, 12], [0, 0, 0, 0, 0, 0])
    del tables["person"][column]
    with pytest.raises(ValueError, match=rf"needs donor columns.*person\.{column}"):
        _read(tmp_path, tables=tables, version=2)


def test_version_2_refuses_full_time_without_enrollment(tmp_path):
    tables = _school_tables([16, 18, 21, 6, 11, 12], [0, 1, 2, 0, 0, 0])
    tables["person"].loc[0, ["A_ENRLW", "A_FTPT"]] = 1
    with pytest.raises(ValueError, match="Full time needs an enrollment"):
        _read(tmp_path, tables=tables, version=2)


def test_version_2_stages_a_full_time_child_only_with_an_enrollment(tmp_path):
    """A full-time 14-year-old stages under the age rule, and refuses when
    the under-16 choice stages every child as not enrolled."""
    tables = _school_tables([14, 3, 5, 6, 11, 40], [1, 0, 0, 0, 0, 0])
    tables["person"].loc[0, ["A_ENRLW", "A_FTPT"]] = 1
    donor = _read(tmp_path, tables=tables, version=2)
    person = donor.tables["person"].set_index("person_id")
    child = tables["person"].loc[0, "person_id"]
    assert person.loc[child, "education_enrollment"] == "lower_secondary"
    assert person.loc[child, "enrolled_full_time"]
    assert person["enrolled_full_time"].sum() == 1
    assert validate_concept_tables(donor.tables) == ()
    assert donor.donor_profile["education_enrollment"]["under_16_codes_replaced"] == 1
    with pytest.raises(ValueError, match="Full time needs an enrollment"):
        _read(
            tmp_path,
            tables=tables,
            version=2,
            school_enrollment_under_16="not_enrolled",
        )


def test_a_profile_stages_reconciles_and_records(tmp_path):
    donor = _read(tmp_path)
    household = donor.tables["household"]
    person = donor.tables["person"]
    assert household["tenure"].tolist() == [
        "owned_with_mortgage",
        "rented_public_authority",
    ]
    assert household["rent"].tolist() == [0.0, 0.0]
    assert household["mortgage_interest"].tolist() == [12.0, 0.0]
    assert person["legal_marital_status"].tolist() == [
        "married",
        "married",
        "never_married",
        "married",
        "married",
        "never_married",
    ]
    assert person["enrolled_full_time"].tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
    ]
    # Staged text has the dtype decode gives its own text concepts.
    assert household["tenure"].dtype == person["sex"].dtype
    assert person["legal_marital_status"].dtype == person["sex"].dtype
    assert validate_concept_tables(donor.tables) == ()
    record = donor.donor_profile
    assert record["profile"] == NAME and record["version"] == VERSION
    assert record["choices"] == CHOICES
    assert record["document_sha256"] == _profile(record["donor_sha256"]).sha256
    assert set(record["tenure"]) == set(TENURE_DOMAIN)
    assert record["tenure"]["owned_with_mortgage"] == {"households": 1, "weight": 1.0}
    assert record["tenure"]["rented_public_authority"] == {
        "households": 1,
        "weight": 3.0,
    }
    assert record["household_tenure_type"] == {
        "OWNED_WITH_MORTGAGE": 1,
        "RENTED": 1,
        "NONE": 0,
    }
    assert record["spm_units"] == {
        "units": 3,
        "units_without_members": 0,
        "assistance_rule": "any_spm_unit_in_household",
        "households_with_mixed_assistance": 1,
        "assisted_renter_households": 1,
        "assisted_other_households": 0,
        "rent_free_households_with_spm_owner_tenure": 0,
        "renter_households_with_spm_owner_tenure": 0,
    }
    assert record["reconciliation"] == {
        "rent": {
            "column": "present",
            "contradicting_households": 1,
            "contradicting_amount": 25.0,
            "contradicting_weighted_amount": 25.0,
            "total_amount": 25.0,
            "weighted_total_amount": 25.0,
            "zeroed": True,
        },
        "mortgage_interest": {
            "column": "present",
            "contradicting_households": 1,
            "contradicting_amount": 7.0,
            "contradicting_weighted_amount": 21.0,
            "total_amount": 19.0,
            "weighted_total_amount": 33.0,
            "zeroed": True,
        },
        # Absent, not unreconciled: the donor carries no principal.
        "mortgage_principal": {"column": "absent"},
    }
    assert record["full_time_study"] == {
        "enrolled_full_time": 2,
        "blank_a_enrlw_by_source_year": {"2024": 1},
        "blank_a_ftpt_by_source_year": {"2024": 1},
        "read_false_by_source_year": {"2024": 1},
    }
    assert record["legal_marital_status"] == {
        "never_married": 2,
        "married": 4,
        "separated": 0,
        "divorced": 0,
        "widowed": 0,
    }
    assert set(record["legal_marital_status"]) == set(MARITAL_STATUS_DOMAIN)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("value", OFFERED["assisted_renter_tenure"])
def test_assisted_renter_tenure_takes_each_offered_value(tmp_path, value):
    donor = _read(tmp_path, assisted_renter_tenure=value)
    assert donor.tables["household"]["tenure"].tolist() == [
        "owned_with_mortgage",
        value,
    ]
    # Both values are rented tenures, so the renter's rent survives either.
    assert value in RENTED_TENURES
    assert donor.donor_profile["choices"]["assisted_renter_tenure"] == value
    assert donor.donor_profile["tenure"][value]["households"] == 1


def test_an_unassisted_renter_is_a_private_renter_under_either_value(tmp_path):
    tables = _raw_tables()
    tables["spm_unit"]["receives_housing_assistance"] = [False, False, False]
    for value in OFFERED["assisted_renter_tenure"]:
        donor = _read(tmp_path, tables, assisted_renter_tenure=value)
        assert donor.tables["household"]["tenure"].tolist()[1] == "rented_private"


def test_read_false_reads_blanks_as_not_studying_and_counts_them_by_year(tmp_path):
    tables = _raw_tables()
    tables["person"]["A_ENRLW"] = [np.nan, 1.0, 1.0, np.nan, 0.0, 1.0]
    tables["person"]["A_FTPT"] = [np.nan, 1.0, np.nan, 1.0, 0.0, 2.0]
    # One source year per household, as lineage requires.
    tables["person"]["source_year"] = [2022, 2022, 2022, 2023, 2023, 2023]
    donor = _read(tmp_path, tables, blank_full_time_study="read_false")
    assert donor.tables["person"]["enrolled_full_time"].tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert donor.donor_profile["full_time_study"] == {
        "enrolled_full_time": 1,
        "blank_a_enrlw_by_source_year": {"2022": 1, "2023": 1},
        "blank_a_ftpt_by_source_year": {"2022": 2, "2023": 0},
        "read_false_by_source_year": {"2022": 2, "2023": 1},
    }


def test_refuse_refuses_a_blank_full_time_study_answer_with_its_counts(tmp_path):
    with pytest.raises(ValueError, match=r"blank .*\{'2024': 1\}.*refuses"):
        _read(tmp_path, blank_full_time_study="refuse")


def test_refuse_accepts_a_donor_with_no_blank_answers(tmp_path):
    tables = _raw_tables()
    tables["person"]["A_ENRLW"] = [2.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    tables["person"]["A_FTPT"] = [0.0, 1.0, 1.0, 0.0, 0.0, 2.0]
    donor = _read(tmp_path, tables, blank_full_time_study="refuse")
    assert donor.donor_profile["full_time_study"]["read_false_by_source_year"] == {
        "2024": 0
    }


@pytest.mark.filterwarnings("ignore::pandas.errors.PerformanceWarning")
def test_an_integer_year_and_its_string_spelling_count_as_one_year(tmp_path):
    """The lineage contract admits an exact integer or a nonempty string as a
    source year, so one donor can spell 2022 both ways. The counts key each
    year by its text and count every blank answer once, in the record and in
    the refusal."""
    tables = _raw_tables()
    # One spelling per household, as lineage requires.
    tables["person"]["source_year"] = pd.Series(
        [2022, 2022, 2022, "2022", "2022", "2022"], dtype=object
    )
    tables["person"]["A_ENRLW"] = [np.nan, 1.0, 1.0, np.nan, 0.0, 1.0]
    tables["person"]["A_FTPT"] = [np.nan, 1.0, 1.0, np.nan, 0.0, 2.0]
    path = tmp_path / "donor.h5"
    pin = _write(path, tables, fixed={"person"})
    with pd.HDFStore(path, mode="r") as store:
        stored = store["person"]["source_year"].tolist()
    assert [type(value) for value in stored] == [int] * 3 + [str] * 3
    donor = read_populace_us_donor(
        path, **pin, profile=_profile(pin["sha256"], blank_full_time_study="read_false")
    )
    assert donor.donor_profile["full_time_study"] == {
        "enrolled_full_time": 2,
        "blank_a_enrlw_by_source_year": {"2022": 2},
        "blank_a_ftpt_by_source_year": {"2022": 2},
        "read_false_by_source_year": {"2022": 2},
    }
    with pytest.raises(
        ValueError, match=r"by source year \{'2022': 2\}, which this donor profile"
    ):
        read_populace_us_donor(
            path, **pin, profile=_profile(pin["sha256"], blank_full_time_study="refuse")
        )


def test_tenure_wins_zeroes_contradicting_costs_and_refuse_refuses_them(tmp_path):
    donor = _read(tmp_path, housing_cost_contradicting_tenure="tenure_wins")
    assert donor.tables["household"]["rent"].tolist() == [0.0, 0.0]
    with pytest.raises(
        ValueError,
        match=r"\{'rent': 1, 'mortgage_interest': 1\}, which this donor profile refuses",
    ):
        _read(tmp_path, housing_cost_contradicting_tenure="refuse")


def test_refuse_keeps_costs_that_agree_with_tenure(tmp_path):
    tables = _raw_tables()
    tables["person"]["pre_subsidy_rent"] = 0.0
    tables["person"].loc[3, "pre_subsidy_rent"] = 40.0
    tables["person"]["home_mortgage_interest"] = [12.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for value in OFFERED["housing_cost_contradicting_tenure"]:
        donor = _read(tmp_path, tables, housing_cost_contradicting_tenure=value)
        assert donor.tables["household"]["rent"].tolist() == [0.0, 40.0]
        assert donor.tables["household"]["mortgage_interest"].tolist() == [12.0, 0.0]
        rent = donor.donor_profile["reconciliation"]["rent"]
        assert rent["column"] == "present"
        assert rent["contradicting_households"] == 0
        assert rent["zeroed"] is False


@pytest.mark.parametrize("choice", OFFERED["housing_cost_contradicting_tenure"])
@pytest.mark.parametrize(
    ("column", "values", "violation"),
    [
        # Owner household 101 carries a negative rent.
        (
            "pre_subsidy_rent",
            [-12.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "household.rent: rent is below 0.0.",
        ),
        # Renter household 202 carries negative mortgage interest.
        (
            "home_mortgage_interest",
            [12.0, 0.0, 0.0, -5.0, 0.0, 0.0],
            "household.mortgage_interest: mortgage_interest is below 0.0.",
        ),
    ],
)
def test_a_cost_below_its_bound_refuses_as_without_a_profile(
    tmp_path, column, values, violation, choice
):
    """A cost that contradicts tenure is checked against its own concept's
    bounds before reconciliation, so ``tenure_wins`` cannot zero it out of
    sight. Under ``refuse`` the bound refuses first: the amount is invalid
    whatever the tenure, and the reader without a profile refuses it with
    the same message."""
    tables = _raw_tables()
    tables["person"][column] = values
    path = tmp_path / "donor.h5"
    pin = _write(path, tables)
    message = f"Invalid donor concepts: {violation}"
    with pytest.raises(ValueError) as plain:
        read_populace_us_donor(path, **pin)
    assert str(plain.value) == message
    profile = _profile(pin["sha256"], housing_cost_contradicting_tenure=choice)
    with pytest.raises(ValueError) as profiled:
        read_populace_us_donor(path, **pin, profile=profile)
    assert str(profiled.value) == message


def test_a_profile_naming_other_bytes_refuses_before_the_file_is_opened(
    tmp_path, monkeypatch
):
    path = tmp_path / "donor.h5"
    pin = _write(path, _raw_tables())

    def never(*_, **__):
        raise AssertionError("A mismatched profile must refuse before any read.")

    monkeypatch.setattr(Path, "open", never)
    monkeypatch.setattr(pd, "HDFStore", never)
    with pytest.raises(ValueError, match="names donor bytes other than"):
        read_populace_us_donor(path, **pin, profile=_profile("e" * 64))
    with pytest.raises(TypeError, match="must be a parsed DonorProfile"):
        read_populace_us_donor(
            path, **pin, profile=_canonical(_document(pin["sha256"]))
        )


def _edited(edit):
    tables = _raw_tables()
    edit(tables)
    return tables


def _set(table, column, values):
    def edit(tables):
        tables[table][column] = values

    return edit


def _drop(table, column):
    def edit(tables):
        tables[table].pop(column)

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda t: t.pop("spm_unit"), "needs the donor's spm_unit table"),
        (_drop("household", "H_TENURE"), r"\['household.H_TENURE'\]"),
        (_drop("household", "tenure_type"), r"\['household.tenure_type'\]"),
        (_drop("person", "person_spm_unit_id"), r"\['person.person_spm_unit_id'\]"),
        (_drop("person", "A_FTPT"), r"\['person.A_FTPT'\]"),
        (_drop("person", "A_MARITL"), r"\['person.A_MARITL'\]"),
        (
            _drop("spm_unit", "receives_housing_assistance"),
            r"\['spm_unit.receives_housing_assistance'\]",
        ),
        (_set("person", "A_MARITL", [1, 1, 7, 1, 1, 8]), "A_MARITL holds codes"),
        (_set("person", "A_MARITL", [0, 1, 7, 1, 1, 7]), "A_MARITL holds codes"),
        (_set("person", "A_MARITL", [1.0, 1, 7, 1, 1, np.nan]), "A_MARITL has 1 blank"),
        (_set("person", "A_MARITL", [1.5, 1, 7, 1, 1, 7]), "A_MARITL holds codes"),
        (_set("person", "A_ENRLW", [2.0, 1.0, 1.0, np.nan, 0.0, 3.0]), "A_ENRLW holds"),
        (_set("person", "A_ENRLW", [np.inf, 1, 1, np.nan, 0, 1]), "A_ENRLW holds"),
        (_set("person", "A_FTPT", [0.0, 1.5, 1.0, np.nan, 0.0, 2.0]), "A_FTPT holds"),
        (_set("household", "tenure_type", ["OWNED_WITH_MORTGAGE", "LEASED"]), "labels"),
        (_set("household", "tenure_type", ["OWNED_OUTRIGHT", "RENTED"]), "labels"),
        (_set("household", "tenure_type", ["NONE", None]), "labels outside"),
        (_set("household", "H_TENURE", [1, 3]), "disagrees with H_TENURE in 1"),
        (_set("household", "H_TENURE", [1.0, np.nan]), "H_TENURE has 1 blank"),
        (_set("household", "H_TENURE", [1, 4]), "H_TENURE holds codes"),
        (
            _set("spm_unit", "spm_unit_tenure_type", ["OWNER", "RENTER", "RENTER"]),
            "spm_unit_tenure_type holds labels",
        ),
        (
            _set("spm_unit", "receives_housing_assistance", [0, 0, 1]),
            "must be boolean",
        ),
        (_set("spm_unit", "spm_unit_id", [11, 21, 21]), "must be unique"),
        (_set("spm_unit", "spm_unit_id", [11.0, 21.0, np.nan]), "integer ids"),
        (_set("person", "person_spm_unit_id", [11.0] * 3 + [21.0] + [22.0] * 2), "ids"),
        (_set("spm_unit", "spm_unit_id", [11, 21, 23]), "2 donor persons belong"),
        (
            _set("person", "person_spm_unit_id", [11, 11, 11, 11, 22, 22]),
            "1 donor SPM units span more than one household",
        ),
        (
            _set("person", "person_spm_unit_id", [11, 11, 21, 21, 22, 22]),
            "span more than one household",
        ),
        (
            _set(
                "spm_unit",
                "spm_unit_tenure_type",
                ["OWNER_WITH_MORTGAGE", "RENTER", "OWNER_WITH_MORTGAGE"],
            ),
            "1 donor households have SPM units that disagree on tenure",
        ),
        (
            _set("spm_unit", "spm_unit_tenure_type", ["RENTER", "RENTER", "RENTER"]),
            "owner households have SPM renter tenure",
        ),
        # Reject the source value before summing rent across the household.
        (
            _set("person", "pre_subsidy_rent", [np.inf, 0, 0, 0, 0, 0]),
            r"^Column 'pre_subsidy_rent' contains infinite costs\.$",
        ),
        # Complex storage refuses in the id, label and assistance checks too.
        (
            _set("spm_unit", "spm_unit_id", np.array([11, 21, 22], dtype=complex)),
            "integer ids",
        ),
        (
            _set("household", "tenure_type", np.array([1, 2], dtype=complex)),
            "labels outside",
        ),
        (
            _set(
                "spm_unit",
                "receives_housing_assistance",
                np.array([0, 0, 1], dtype=complex),
            ),
            "must be boolean",
        ),
    ],
)
def test_unexpected_values_and_failed_joins_refuse(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        _read(tmp_path, _edited(edit))


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        # A blank H_TENURE refuses as a blank, not as a disagreement.
        (_set("household", "H_TENURE", [np.nan, 3.0]), "H_TENURE has 1 blank"),
        # An unknown label refuses before H_TENURE is compared with it.
        (_set("household", "tenure_type", ["NONE", "LEASED"]), "labels outside"),
        # An invalid code refuses before any join or tenure is built.
        (
            lambda t: (
                _set("person", "A_MARITL", [9, 1, 7, 1, 1, 7])(t),
                _set("spm_unit", "spm_unit_id", [11, 21, 21])(t),
            ),
            "A_MARITL holds codes",
        ),
    ],
)
def test_raw_checks_fire_before_any_comparison_reads_the_value(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        _read(tmp_path, _edited(edit))


@pytest.mark.parametrize("imaginary", [99.0, 0.0])
@pytest.mark.parametrize(
    ("table", "column"),
    [
        ("person", "A_MARITL"),
        ("person", "A_ENRLW"),
        ("person", "A_FTPT"),
        ("household", "H_TENURE"),
    ],
)
def test_a_complex_survey_code_refuses_through_the_reader(
    tmp_path, table, column, imaginary
):
    """Complex storage refuses whatever its values. A cast to float would
    drop ``1+99j`` onto the valid code 1 before any check saw it."""
    tables = _raw_tables()
    values = tables[table][column].to_numpy(dtype=np.float64).astype(complex)
    values[0] += 1j * imaginary
    tables[table][column] = values
    path = tmp_path / "donor.h5"
    pin = _write(path, tables)
    with pd.HDFStore(path, mode="r") as store:
        assert store[table][column].dtype.kind == "c"
    with pytest.raises(
        ValueError, match=rf"{column} must hold numeric survey codes in real"
    ):
        read_populace_us_donor(path, **pin, profile=_profile(pin["sha256"]))


def test_a_memberless_spm_unit_is_counted_and_stages_nothing(tmp_path):
    """A unit with no member reaches no household, so it cannot change a
    staged value: the reader counts it rather than refusing it."""
    (tmp_path / "plain").mkdir()
    (tmp_path / "extra").mkdir()
    plain = _read(tmp_path / "plain")
    tables = _raw_tables()
    tables["spm_unit"] = pd.concat(
        [
            tables["spm_unit"],
            pd.DataFrame(
                {
                    "spm_unit_id": [99],
                    "spm_unit_tenure_type": ["OWNER_WITHOUT_MORTGAGE"],
                    "receives_housing_assistance": [True],
                }
            ),
        ],
        ignore_index=True,
    )
    extra = _read(tmp_path / "extra", tables)
    for entity in ("person", "household"):
        pd.testing.assert_frame_equal(plain.tables[entity], extra.tables[entity])
    assert extra.donor_profile["spm_units"]["units"] == 4
    assert extra.donor_profile["spm_units"]["units_without_members"] == 1
    # The new bytes change the donor and document digests, and nothing else.
    differ = {"spm_units", "donor_sha256", "document_sha256"}
    assert {k: v for k, v in extra.donor_profile.items() if k not in differ} == {
        k: v for k, v in plain.donor_profile.items() if k not in differ
    }


def test_validation_still_runs_on_the_staged_frame(tmp_path, monkeypatch):
    seen = []
    real = transport_module.validate_concept_tables

    def spy(tables):
        seen.append({entity: set(table.columns) for entity, table in tables.items()})
        return real(tables)

    monkeypatch.setattr(transport_module, "validate_concept_tables", spy)
    _read(tmp_path)
    assert any("tenure" in columns["household"] for columns in seen)
    monkeypatch.setattr(transport_module, "validate_concept_tables", real)
    tables = _raw_tables()
    tables["person"]["age"] = [40, 38, -1, 45, 42, 12]
    with pytest.raises(ValueError, match="Invalid donor concepts"):
        _read(tmp_path, tables)


def _copy_household(tables, source, copy, weight):
    """Append household ``source`` and its persons again as household ``copy``."""
    person, household = tables["person"], tables["household"]
    members = person.loc[person["person_household_id"] == source].copy()
    first = len(person) + 1
    members["person_id"] = person["person_id"].max() + np.arange(1, len(members) + 1)
    members["person_household_id"] = copy
    members["source_household_id"] = copy
    numbers = [f"{n:022d}" for n in range(first, first + len(members))]
    members["source_person_id"] = numbers
    members["person_source_id"] = numbers
    row = household.loc[household["household_id"] == source].copy()
    row["household_id"] = copy
    row["household_weight"] = weight
    tables["person"] = pd.concat([person, members], ignore_index=True)
    tables["household"] = pd.concat([household, row], ignore_index=True)


def _five_households() -> dict[str, pd.DataFrame]:
    """Five households that give every SPM counter of the record a value.

    101 (weight 1) owns with a mortgage; its two SPM units differ in
    assistance. 202 (weight 3) rents; its two SPM units differ in
    assistance. 303 (weight 2, 101's persons again) lives rent free in an
    unassisted SPM unit that owns without a mortgage. 404 (weight 5, 202's
    persons again) lives rent free in an assisted SPM unit that owns with a
    mortgage. 505 (weight 4, 202's persons again) rents, in an unassisted SPM
    unit that owns without a mortgage.
    """
    tables = _raw_tables()
    _copy_household(tables, 101, 303, weight=2.0)
    _copy_household(tables, 202, 404, weight=5.0)
    _copy_household(tables, 202, 505, weight=4.0)
    household = tables["household"]
    household["tenure_type"] = [
        "OWNED_WITH_MORTGAGE",
        "RENTED",
        "NONE",
        "NONE",
        "RENTED",
    ]
    household["H_TENURE"] = [1, 2, 3, 3, 2]
    tables["person"]["person_spm_unit_id"] = [
        *(11, 11, 12),
        *(21, 22, 22),
        *(31, 31, 31),
        *(41, 41, 41),
        *(51, 51, 51),
    ]
    tables["spm_unit"] = pd.DataFrame(
        {
            "spm_unit_id": [11, 12, 21, 22, 31, 41, 51],
            "spm_unit_tenure_type": [
                "OWNER_WITH_MORTGAGE",
                "OWNER_WITH_MORTGAGE",
                "RENTER",
                "RENTER",
                "OWNER_WITHOUT_MORTGAGE",
                "OWNER_WITH_MORTGAGE",
                "OWNER_WITHOUT_MORTGAGE",
            ],
            "receives_housing_assistance": [
                True,
                False,
                False,
                True,
                False,
                True,
                False,
            ],
        }
    )
    return tables


def test_rent_free_assisted_owner_and_mixed_households_give_the_whole_record(
    tmp_path,
):
    path = tmp_path / "donor.h5"
    pin = _write(path, _five_households())
    profile = _profile(pin["sha256"])
    donor = read_populace_us_donor(path, **pin, profile=profile)
    household = donor.tables["household"]
    assert household["household_id"].tolist() == [101, 202, 303, 404, 505]
    assert household["tenure"].tolist() == [
        "owned_with_mortgage",
        "rented_public_authority",
        "rent_free",
        "rent_free",
        "rented_private",
    ]
    # Rent survives only for renters, interest only for the mortgaged owner.
    assert household["rent"].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert household["mortgage_interest"].tolist() == [12.0, 0.0, 0.0, 0.0, 0.0]
    assert validate_concept_tables(donor.tables) == ()
    empty = {"households": 0, "weight": 0.0}
    assert donor.donor_profile == {
        "profile": NAME,
        "version": VERSION,
        "document_sha256": profile.sha256,
        "donor_sha256": pin["sha256"],
        "choices": CHOICES,
        "tenure": {
            "owned_with_mortgage": {"households": 1, "weight": 1.0},
            "owned_outright": empty,
            "rented_private": {"households": 1, "weight": 4.0},
            "rented_public_authority": {"households": 1, "weight": 3.0},
            "rented_nonprofit_social": empty,
            "rent_free": {"households": 2, "weight": 7.0},
        },
        "household_tenure_type": {
            "OWNED_WITH_MORTGAGE": 1,
            "RENTED": 2,
            "NONE": 2,
        },
        "spm_units": {
            "units": 7,
            "units_without_members": 0,
            "assistance_rule": "any_spm_unit_in_household",
            # 101 and 202.
            "households_with_mixed_assistance": 2,
            # 202.
            "assisted_renter_households": 1,
            # 101, an owner, and 404, rent free.
            "assisted_other_households": 2,
            # 303 and 404.
            "rent_free_households_with_spm_owner_tenure": 2,
            # 505.
            "renter_households_with_spm_owner_tenure": 1,
        },
        "full_time_study": {
            "enrolled_full_time": 4,
            "blank_a_enrlw_by_source_year": {"2024": 3},
            "blank_a_ftpt_by_source_year": {"2024": 3},
            "read_false_by_source_year": {"2024": 3},
        },
        "legal_marital_status": {
            "married": 10,
            "widowed": 0,
            "divorced": 0,
            "separated": 0,
            "never_married": 5,
        },
        "reconciliation": {
            # 25 each on owner 101 (weight 1) and rent-free 303 (weight 2).
            "rent": {
                "column": "present",
                "contradicting_households": 2,
                "contradicting_amount": 50.0,
                "contradicting_weighted_amount": 75.0,
                "total_amount": 50.0,
                "weighted_total_amount": 75.0,
                "zeroed": True,
            },
            # 7 on 202 (weight 3), 12 on 303 (weight 2), 7 on 404 (weight 5),
            # 7 on 505 (weight 4); 101 keeps its 12.
            "mortgage_interest": {
                "column": "present",
                "contradicting_households": 4,
                "contradicting_amount": 33.0,
                "contradicting_weighted_amount": 108.0,
                "total_amount": 45.0,
                "weighted_total_amount": 120.0,
                "zeroed": True,
            },
            "mortgage_principal": {"column": "absent"},
        },
    }
    assert set(donor.donor_profile["tenure"]) == set(TENURE_DOMAIN)


# Each A_MARITL code against the status the data dictionary cited at
# A_MARITL above gives it.
@pytest.mark.parametrize(
    ("code", "status"),
    [
        (1, "married"),
        (2, "married"),
        (3, "married"),
        (4, "widowed"),
        (5, "divorced"),
        (6, "separated"),
        (7, "never_married"),
    ],
)
def test_each_a_maritl_code_reads_as_its_codebook_status(tmp_path, code, status):
    assert A_MARITL[code] == status
    tables = _raw_tables()
    tables["person"]["A_MARITL"] = [code] * 6
    donor = _read(tmp_path, tables)
    assert donor.tables["person"]["legal_marital_status"].tolist() == [status] * 6
    assert donor.donor_profile["legal_marital_status"] == {
        value: 6 if value == status else 0 for value in MARITAL_STATUS_DOMAIN
    }


# --- Staging properties against an independent oracle ---------------------


@st.composite
def _donors(draw, *, blanks=True, costs_agree=False):
    """Raw households, SPM units and persons, and the decoded household rows.

    With ``blanks=False`` no enrollment answer is blank. With
    ``costs_agree=True`` only renters carry rent and only owners whose SPM
    units hold a mortgage carry mortgage interest, so no cost contradicts
    the staged tenure.
    """
    enrollment = [0.0, 1.0, 2.0, np.nan] if blanks else [0.0, 1.0, 2.0]
    n_households = draw(st.integers(1, 6))
    households, units, persons = [], [], []
    for h in range(n_households):
        label = draw(st.sampled_from(["OWNED_WITH_MORTGAGE", "RENTED", "NONE"]))
        owner = label == "OWNED_WITH_MORTGAGE"
        spm_tenure = draw(
            st.sampled_from(
                ["OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE"]
                if owner
                else ["OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", "RENTER"]
            )
        )
        pays_rent = label == "RENTED" or not costs_agree
        pays_interest = (
            owner and spm_tenure == "OWNER_WITH_MORTGAGE"
        ) or not costs_agree
        households.append(
            {
                "household_id": 100 + h,
                "tenure_type": label,
                "H_TENURE": {"OWNED_WITH_MORTGAGE": 1, "RENTED": 2, "NONE": 3}[label],
                "rent": draw(st.sampled_from([0.0, 1.0, 250.5])) if pays_rent else 0.0,
                "mortgage_interest": (
                    draw(st.sampled_from([0.0, 3.0, 99.25])) if pays_interest else 0.0
                ),
                "weight": draw(st.sampled_from([0.5, 1.0, 4.0])),
            }
        )
        for u in range(draw(st.integers(1, 2))):
            unit_id = 1000 + 10 * h + u
            units.append(
                {
                    "spm_unit_id": unit_id,
                    "spm_unit_tenure_type": spm_tenure,
                    "receives_housing_assistance": draw(st.booleans()),
                }
            )
            for _ in range(draw(st.integers(1, 2))):
                persons.append(
                    {
                        "person_id": len(persons) + 1,
                        "person_household_id": 100 + h,
                        "person_spm_unit_id": unit_id,
                        "source_year": draw(st.sampled_from([2022, 2023, 2024])),
                        "A_MARITL": draw(st.integers(1, 7)),
                        "A_ENRLW": draw(st.sampled_from(enrollment)),
                        "A_FTPT": draw(st.sampled_from(enrollment)),
                    }
                )
    person_order = draw(st.permutations(range(len(persons))))
    household_order = draw(st.permutations(range(n_households)))
    return (
        pd.DataFrame(households),
        pd.DataFrame(units),
        pd.DataFrame([persons[i] for i in person_order]),
        list(household_order),
    )


def _stage(households, units, persons, profile, decoded_order=None):
    """Run the raw staging, then attach to decoded tables in another order."""
    raw_household = households[["household_id", "tenure_type", "H_TENURE"]].copy()
    staged = transport_module._stage_donor_profile(
        profile, persons, raw_household, units
    )
    order = list(range(len(households))) if decoded_order is None else decoded_order
    decoded = households.iloc[order].reset_index(drop=True)
    # Version 2 reads age from the decoded persons.
    person_columns = ["person_id", "person_household_id"]
    if "age" in persons:
        person_columns.append("age")
    tables = {
        "person": persons[person_columns].iloc[::-1].reset_index(drop=True),
        "household": decoded[["household_id", "rent", "mortgage_interest"]].copy(),
    }
    weights = households["weight"].to_numpy(dtype=np.float64)
    record = transport_module._attach_donor_profile(staged, tables, weights)
    return tables, record


def _oracle_tenure(row, units, assisted_renter_tenure):
    own = units.loc[units.spm_unit_id // 10 == row.household_id]
    if row.tenure_type == "NONE":
        return "rent_free"
    if row.tenure_type == "RENTED":
        assisted = own.receives_housing_assistance.any()
        return assisted_renter_tenure if assisted else "rented_private"
    if own.spm_unit_tenure_type.iloc[0] == "OWNER_WITH_MORTGAGE":
        return "owned_with_mortgage"
    return "owned_outright"


def _pays(tenure: str, column: str) -> bool:
    if column == "rent":
        return tenure in RENTED_TENURES
    return tenure == "owned_with_mortgage"


def _three_households():
    """Three households, one SPM unit and one person each."""
    households = pd.DataFrame(
        {
            "household_id": [100, 101, 102],
            "tenure_type": ["OWNED_WITH_MORTGAGE", "RENTED", "NONE"],
            "H_TENURE": [1, 2, 3],
            "rent": [10.0, 250.5, 1.0],
            "mortgage_interest": [3.0, 99.25, 0.0],
            "weight": [0.5, 4.0, 1.0],
        }
    )
    units = pd.DataFrame(
        {
            "spm_unit_id": [1000, 1010, 1020],
            "spm_unit_tenure_type": [
                "OWNER_WITH_MORTGAGE",
                "RENTER",
                "OWNER_WITHOUT_MORTGAGE",
            ],
            "receives_housing_assistance": [False, True, False],
        }
    )
    persons = pd.DataFrame(
        {
            "person_id": [1, 2, 3],
            "person_household_id": [100, 101, 102],
            "person_spm_unit_id": [1000, 1010, 1020],
            "source_year": [2024, 2024, 2024],
            "A_MARITL": [1, 4, 7],
            "A_ENRLW": [1.0, 1.0, 2.0],
            "A_FTPT": [1.0, 2.0, 1.0],
        }
    )
    return households, units, persons


def test_weighted_record_values_follow_decoded_rows_not_raw_rows():
    """Decoded rows in another order than the raw rows, unequal weights."""
    households, units, persons = _three_households()
    # Decoded rows 102, 100, 101 against raw weights 0.5, 4.0, 1.0.
    tables, record = _stage(households, units, persons, _profile("f" * 64), [2, 0, 1])
    household = tables["household"]
    assert household["household_id"].tolist() == [102, 100, 101]
    assert household["tenure"].tolist() == [
        "rent_free",
        "owned_with_mortgage",
        "rented_public_authority",
    ]
    assert household["rent"].tolist() == [0.0, 0.0, 250.5]
    assert household["mortgage_interest"].tolist() == [0.0, 3.0, 0.0]
    empty = {"households": 0, "weight": 0.0}
    assert record["tenure"] == {
        "owned_with_mortgage": {"households": 1, "weight": 0.5},
        "owned_outright": empty,
        "rented_private": empty,
        "rented_public_authority": {"households": 1, "weight": 4.0},
        "rented_nonprofit_social": empty,
        "rent_free": {"households": 1, "weight": 1.0},
    }
    assert record["reconciliation"] == {
        # 1.0 on rent-free 102 (weight 1) and 10.0 on owner 100 (weight 0.5).
        "rent": {
            "column": "present",
            "contradicting_households": 2,
            "contradicting_amount": 11.0,
            "contradicting_weighted_amount": 6.0,
            "total_amount": 261.5,
            "weighted_total_amount": 1008.0,
            "zeroed": True,
        },
        # 99.25 on renter 101 (weight 4); owner 100 keeps its 3.0.
        "mortgage_interest": {
            "column": "present",
            "contradicting_households": 1,
            "contradicting_amount": 99.25,
            "contradicting_weighted_amount": 397.0,
            "total_amount": 102.25,
            "weighted_total_amount": 398.5,
            "zeroed": True,
        },
        "mortgage_principal": {"column": "absent"},
    }
    # The helper hands persons to the attach step in reverse order.
    person = tables["person"]
    assert person["person_id"].tolist() == [3, 2, 1]
    assert person["legal_marital_status"].tolist() == [
        "never_married",
        "widowed",
        "married",
    ]
    assert person["enrolled_full_time"].tolist() == [False, False, True]


def test_version_2_enrollment_follows_decoded_person_rows_not_raw_rows():
    """Persons reach the attach step in reverse order. A code read in raw
    order would give person 1 code 0 and person 3 code 1."""
    households, units, persons = _three_households()
    persons["age"] = [17, 30, 9]
    persons["A_HSCOL"] = [1, 2, 0]
    profile = _profile("f" * 64, version=2)
    tables, record = _stage(households, units, persons, profile, [2, 0, 1])
    person = tables["person"]
    assert person["person_id"].tolist() == [3, 2, 1]
    assert dict(
        zip(person["person_id"], person["education_enrollment"], strict=True)
    ) == {1: "upper_secondary", 2: "tertiary", 3: "primary"}
    assert dict(
        zip(person["person_id"], person["enrolled_full_time"], strict=True)
    ) == {1: True, 2: False, 3: False}
    assert record["education_enrollment"] == {
        "source_column": "A_HSCOL",
        "count_by_enrollment": {
            value: int(value in {"upper_secondary", "tertiary", "primary"})
            for value in ENROLLMENT_DOMAIN
        },
        "under_16_persons": 1,
        "under_16_codes_replaced": 0,
    }


@PROPERTY
@given(
    values=st.tuples(*(st.sampled_from(values) for values in OFFERED.values())),
    data=st.data(),
)
def test_staging_follows_the_rules_and_leaves_a_consistent_frame(values, data):
    """Each drawn donor stages: under a refusing choice the donor has no
    blank answer, or no cost that contradicts its tenure."""
    choices = dict(zip(OFFERED, values, strict=True))
    households, units, persons, order = data.draw(
        _donors(
            blanks=choices["blank_full_time_study"] == "read_false",
            costs_agree=choices["housing_cost_contradicting_tenure"] == "refuse",
        )
    )
    profile = _profile("f" * 64, **choices)
    blank = (persons.A_ENRLW.isna() | persons.A_FTPT.isna()).to_numpy()
    tenure_by_id = {
        row.household_id: _oracle_tenure(row, units, choices["assisted_renter_tenure"])
        for row in households.itertuples()
    }
    rented = np.asarray(
        [tenure_by_id[i] in RENTED_TENURES for i in households.household_id]
    )
    mortgaged = np.asarray(
        [tenure_by_id[i] == "owned_with_mortgage" for i in households.household_id]
    )
    rent = households["rent"].to_numpy()
    interest = households["mortgage_interest"].to_numpy()
    contradicts = ((~rented) & (rent != 0)).any() or (
        (~mortgaged) & (interest != 0)
    ).any()
    assert not (blank.any() and choices["blank_full_time_study"] == "refuse")
    assert not (
        contradicts and choices["housing_cost_contradicting_tenure"] == "refuse"
    )
    tables, record = _stage(households, units, persons, profile, order)
    household = tables["household"]
    assert household["tenure"].tolist() == [
        tenure_by_id[i] for i in household["household_id"]
    ]
    assert "rented_nonprofit_social" not in household["tenure"].tolist()
    by_id = households.set_index("household_id")
    expected_rent = [
        by_id.rent[i] if tenure_by_id[i] in RENTED_TENURES else 0.0
        for i in household["household_id"]
    ]
    expected_interest = [
        by_id.mortgage_interest[i] if tenure_by_id[i] == "owned_with_mortgage" else 0.0
        for i in household["household_id"]
    ]
    assert household["rent"].tolist() == expected_rent
    assert household["mortgage_interest"].tolist() == expected_interest
    weights = households["weight"].to_numpy()
    for column, values_, keep in (
        ("rent", rent, rented),
        ("mortgage_interest", interest, mortgaged),
    ):
        zeroed = ~keep & (values_ != 0)
        assert record["reconciliation"][column] == {
            "column": "present",
            "contradicting_households": int(zeroed.sum()),
            "contradicting_amount": fsum(values_[zeroed]),
            "contradicting_weighted_amount": fsum((values_ * weights)[zeroed]),
            "total_amount": fsum(values_),
            "weighted_total_amount": fsum(values_ * weights),
            "zeroed": bool(zeroed.any()),
        }
    assert record["reconciliation"]["mortgage_principal"] == {"column": "absent"}
    assert sum(item["households"] for item in record["tenure"].values()) == len(
        households
    )
    person = tables["person"]
    by_person = persons.set_index("person_id")
    assert person["legal_marital_status"].tolist() == [
        A_MARITL[by_person.A_MARITL[i]] for i in person["person_id"]
    ]
    assert person["enrolled_full_time"].tolist() == [
        bool(by_person.A_ENRLW[i] == 1 and by_person.A_FTPT[i] == 1)
        for i in person["person_id"]
    ]
    by_year = record["full_time_study"]["read_false_by_source_year"]
    for year in (2022, 2023, 2024):
        in_year = (persons.source_year == year).to_numpy()
        assert by_year.get(str(year), 0) == int((blank & in_year).sum())
    staged = {"tenure", "rent", "mortgage_interest", *STAGED["person"]}
    assert [v for v in validate_concept_tables(tables) if v.column in staged] == []


@PROPERTY
@given(donor=_donors(), data=st.data())
def test_a_refusing_choice_refuses_with_its_counts(donor, data):
    """A blank answer under ``blank_full_time_study=refuse``, or a cost that
    contradicts the staged tenure under ``refuse``, refuses with its counts.
    A blank refuses first, because it refuses during staging."""
    households, units, persons, order = donor
    households, persons = households.copy(), persons.copy()
    refusing = data.draw(st.sampled_from([{"blank"}, {"cost"}, {"blank", "cost"}]))
    if "blank" in refusing:
        who = data.draw(st.integers(0, len(persons) - 1))
        column = data.draw(st.sampled_from(["A_ENRLW", "A_FTPT"]))
        persons.loc[who, column] = np.nan
    if "cost" in refusing:
        # Every tenure contradicts rent or mortgage interest, so this does.
        where = data.draw(st.integers(0, len(households) - 1))
        households.loc[where, ["rent", "mortgage_interest"]] = [1.0, 3.0]
    choices = {
        "assisted_renter_tenure": data.draw(
            st.sampled_from(OFFERED["assisted_renter_tenure"])
        ),
        "blank_full_time_study": "refuse" if "blank" in refusing else "read_false",
        "housing_cost_contradicting_tenure": (
            "refuse" if "cost" in refusing else "tenure_wins"
        ),
    }
    if "blank" in refusing:
        blank = (persons.A_ENRLW.isna() | persons.A_FTPT.isna()).to_numpy()
        by_year = {
            str(year): int((blank & (persons.source_year == year).to_numpy()).sum())
            for year in sorted(set(persons.source_year))
        }
        message = f"blank for persons by source year {by_year}, which"
    else:
        tenure_by_id = {
            row.household_id: _oracle_tenure(
                row, units, choices["assisted_renter_tenure"]
            )
            for row in households.itertuples()
        }
        counts = {
            column: sum(
                int(
                    bool(getattr(row, column) != 0)
                    and not _pays(tenure_by_id[row.household_id], column)
                )
                for row in households.itertuples()
            )
            for column in ("rent", "mortgage_interest")
        }
        contradicted = {column: n for column, n in counts.items() if n}
        message = f"contradict the staged tenure in households {contradicted}, which"
    with pytest.raises(ValueError, match=re.escape(message)):
        _stage(households, units, persons, _profile("f" * 64, **choices), order)


@PROPERTY
@given(donor=_donors(), data=st.data())
def test_a_missing_spm_join_refuses_and_never_falls_through(donor, data):
    """A household the join cannot reach would otherwise read as
    rented_private (no assistance) or owned_outright (no mortgage flag)."""
    households, units, persons, _ = donor
    profile = _profile("f" * 64)
    target = data.draw(st.sampled_from(households.household_id.tolist()))
    detached = persons.copy()
    detached.loc[detached.person_household_id == target, "person_spm_unit_id"] = 999
    with pytest.raises(ValueError, match="belong to no known SPM unit"):
        _stage(households, units, detached, profile)
    label = data.draw(st.sampled_from(["OWNED_WITH_MORTGAGE", "RENTED", "NONE"]))
    orphan = pd.DataFrame(
        [
            {
                "household_id": 999,
                "tenure_type": label,
                "H_TENURE": {"OWNED_WITH_MORTGAGE": 1, "RENTED": 2, "NONE": 3}[label],
                "rent": 0.0,
                "mortgage_interest": 0.0,
                "weight": 1.0,
            }
        ]
    )
    with pytest.raises(ValueError, match="1 donor households have no SPM unit"):
        _stage(
            pd.concat([households, orphan], ignore_index=True), units, persons, profile
        )


@PROPERTY
@given(
    values=st.lists(
        st.one_of(
            st.integers(-2, 9).map(float),
            st.sampled_from([0.5, 1.5, np.nan, np.inf, -np.inf, 2.0000001]),
        ),
        min_size=1,
        max_size=8,
    ),
    missing_ok=st.booleans(),
)
def test_survey_codes_refuse_anything_outside_the_codebook(values, missing_ok):
    series = pd.Series(np.asarray(values, dtype=np.float64), name="A_TEST")
    numbers = series.to_numpy()
    blank = np.isnan(numbers)
    invalid = ~blank & ~np.isin(numbers, [1.0, 2.0, 3.0])
    if invalid.any() or (blank.any() and not missing_ok):
        with pytest.raises(ValueError, match="A_TEST"):
            transport_module._profile_codes(
                series, frozenset({1, 2, 3}), missing_ok=missing_ok
            )
        return
    codes, mask = transport_module._profile_codes(
        series, frozenset({1, 2, 3}), missing_ok=missing_ok
    )
    assert mask.tolist() == blank.tolist()
    assert codes.tolist() == [
        -1 if m else int(v) for v, m in zip(numbers, blank, strict=True)
    ]


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([1, 2, 3], dtype="int8"),
        pd.Series([3, 1, 2], dtype="uint64"),
        pd.Series([1.0, 2.0, 3.0], dtype="float32"),
        pd.Series([1, None, 3], dtype="Int64"),
        pd.Series([2.0, None, 1.0], dtype="Float64"),
    ],
    ids=lambda values: str(values.dtype),
)
def test_survey_codes_read_from_real_integer_or_float_storage(values):
    codes, blank = transport_module._profile_codes(
        values.rename("A_TEST"), frozenset({1, 2, 3}), missing_ok=True
    )
    assert blank.tolist() == values.isna().tolist()
    assert codes.tolist() == [-1 if pd.isna(v) else int(v) for v in values]


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([1 + 99j, 2, 3]),
        pd.Series([1 + 0j, 2, 3]),
        pd.Series([True, False, True]),
        pd.Series([True, None, True], dtype="boolean"),
        pd.Series([1, 2, 3], dtype=object),
        pd.Series(["1", "2", "3"], dtype="string"),
    ],
    ids=lambda values: str(values.dtype),
)
def test_survey_codes_refuse_storage_that_is_not_real_numbers(values):
    with pytest.raises(ValueError, match="A_TEST must hold numeric survey codes"):
        transport_module._profile_codes(
            values.rename("A_TEST"), frozenset({1, 2, 3}), missing_ok=True
        )


def test_survey_codes_compare_in_their_own_storage():
    """An integer next to a code is never rounded onto it: 2**53 + 1 is
    compared as an integer, where a float cast would read 2**53."""
    big = 2**53
    values = pd.Series([big + 1, 1], dtype="int64", name="A_TEST")
    with pytest.raises(ValueError, match="A_TEST holds codes outside"):
        transport_module._profile_codes(values, frozenset({big, 1}))
    codes, _ = transport_module._profile_codes(
        pd.Series([big, 1], dtype="int64", name="A_TEST"), frozenset({big, 1})
    )
    assert codes.tolist() == [big, 1]


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, 3])
def test_a_missing_or_non_text_label_refuses(missing):
    values = pd.Series(["RENTED", missing], name="tenure_type", dtype=object)
    with pytest.raises(ValueError, match="labels outside"):
        transport_module._profile_labels(values, {"RENTED"})


@pytest.mark.parametrize(
    "assistance",
    [
        pd.Series([False, None, True], dtype="boolean"),
        pd.Series([False, None, True], dtype=object),
        pd.Series([0.0, 0.0, 1.0]),
    ],
)
def test_assistance_must_be_boolean_with_no_nulls(assistance):
    tables = _raw_tables()
    tables["spm_unit"]["receives_housing_assistance"] = assistance
    with pytest.raises(ValueError, match="must be boolean with no nulls"):
        transport_module._stage_donor_profile(
            _profile("a" * 64),
            tables["person"],
            tables["household"],
            tables["spm_unit"],
        )


def test_the_shared_reader_names_no_country_and_no_donor_digest():
    """No country name or code, node id, or donor digest or digest prefix."""
    source = Path(transport_module.__file__).read_text()
    assert country_or_digest_literals(source) == []
    for name, _ in DONOR_PROFILE_CHOICES:
        assert not re.search(r"(?i)\b(nz|be|uk)\b", name)


@pytest.mark.parametrize(
    "planted",
    [
        'chosen = country == "nz"',
        'BY_COUNTRY = {"be": 1}',
        'BY_COUNTRY = {"BE": 1, "us": 2}',
        'KNOWN = "48b9d479"',
        'KNOWN = "sha256:48B9D479FB"',
        'KNOWN = b"48b9d479fb4f"',
        f'KNOWN = "{"a1" * 32}"',
        'NODE = "us.create"',
        'NOTE = "New Zealand rules"',
        'NOTE = f"{left}-uk-{right}"',
        # Node ids in any letter case.
        'NODE = "BE.create"',
        'NODE = "Nz.create"',
        # A hex run of eight or more letters, and a 64-character run of
        # digits or of letters alone.
        'KNOWN = "deadbeef"',
        f'KNOWN = "{"1" * 64}"',
        f'KNOWN = "{"ab" * 32}"',
        # "gb" as a whole string, and "gbr" anywhere.
        'COUNTRY = "GB"',
        'COUNTRY = "gb"',
        'NOTE = "GBR rules"',
        # Other names for the countries the guard watches, in any case.
        'NOTE = "United Kingdom rules"',
        'KEY = "united_kingdom"',
        'NOTE = "Britain"',
        'NOTE = "british"',
        'NOTE = "England"',
        'NOTE = "SCOTLAND"',
        'NOTE = "Aotearoa"',
    ],
)
def test_the_literal_guard_finds_a_planted_country_or_digest(planted):
    assert country_or_digest_literals(planted)


@pytest.mark.parametrize(
    "allowed",
    [
        'MESSAGE = "must be finite"',
        'ALPHABET = "0123456789abcdef"',
        'DONOR_COUNTRY = "us"',
        'NAME = "populace-us-cps-asec"',
        'DAY = "20260101"',
        'COLUMN = "A_ENRLW"',
        # Runs of fewer than 64 digits are dates and counts.
        'COUNT = "12345678"',
        f'COUNT = "{"9" * 63}"',
        # "GB" in prose is a unit.
        'NOTE = "Memory budget of 32 GB"',
        # The donor's own code passes, even in a branch: the module
        # docstring names this as something the heuristic does not catch.
        'chosen = country == "us"',
    ],
)
def test_the_literal_guard_passes_ordinary_strings(allowed):
    assert country_or_digest_literals(allowed) == []


# --- Version 3: the rent payer-zero fill -----------------------------------
#
# Every test here uses synthetic rows built in this file. The design's
# property numbers (P4 to P22) name what each test checks; P1 to P3 and P23
# are CREATE-level and live in the build package's tests.

FILL = "draw_from_paying_renters"
#: Written out here rather than read from the module, so the tests pin them.
STREAM = "donor-profile.payer-zero-fill:rent"
MAP_TAG = "microcosm.donor-profile.payer-zero-fill-map/1"
RENTS = (0.0, 1.0, 250.5, 999.75)
#: The record fields a version change alone moves.
DECLARED_ONLY = {"version", "document_sha256", "choices"}
#: The payer_zeros fields that read the design weights.
WEIGHTED = {
    "payer_weight",
    "zero_weight",
    "pool_weighted_amount",
    "filled_weighted_amount",
    "weighted_total_amount_after",
}
BY_TENURE = {
    "zero_households_by_tenure",
    "excluded_households_by_tenure",
    "filled_households_by_tenure",
}
_H_TENURE = {"OWNED_WITH_MORTGAGE": 1, "RENTED": 2, "NONE": 3}
BASE_3 = _document("c" * 64, version=3, zero_rent_in_rented_tenure="keep_zero")


def _v3(value, digest="f" * 64, **choices):
    return _profile(digest, version=3, zero_rent_in_rented_tenure=value, **choices)


def _stage3(
    households,
    units,
    persons,
    profile,
    decoded_order=None,
    *,
    drop=(),
    extra=None,
    weights=None,
):
    """``_stage`` with three options: drop decoded household columns, add
    decoded household columns given by household id, or pass other design
    weights in raw household order."""
    raw_household = households[["household_id", "tenure_type", "H_TENURE"]].copy()
    staged = transport_module._stage_donor_profile(
        profile, persons, raw_household, units
    )
    order = list(range(len(households))) if decoded_order is None else decoded_order
    decoded = households.iloc[order].reset_index(drop=True)
    columns = [
        column
        for column in ("household_id", "rent", "mortgage_interest")
        if column not in drop
    ]
    household = decoded[columns].copy()
    for name, by_id in (extra or {}).items():
        household[name] = [by_id[i] for i in household["household_id"].tolist()]
    tables = {
        "person": persons[["person_id", "person_household_id"]]
        .iloc[::-1]
        .reset_index(drop=True),
        "household": household,
    }
    raw_weights = households["weight"].to_numpy(dtype=np.float64)
    record = transport_module._attach_donor_profile(
        staged, tables, raw_weights if weights is None else weights
    )
    return tables, record


def _float_bits(values) -> list[int]:
    return np.asarray(values, dtype=np.float64).view(np.uint64).tolist()


def _frame_bits(table):
    """Every column's name, dtype and exact values (floats as bit patterns)."""
    return [
        (
            name,
            str(table[name].dtype),
            _float_bits(table[name])
            if table[name].dtype.kind == "f"
            else table[name].tolist(),
        )
        for name in table.columns
    ]


def _rent_bits_by_id(tables) -> dict[int, int]:
    household = tables["household"]
    return dict(
        zip(
            household["household_id"].tolist(),
            _float_bits(household["rent"]),
            strict=True,
        )
    )


def _map_digest(pairs):
    if not pairs:
        return None
    text = json.dumps([MAP_TAG, sorted(pairs)], separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def _expected_fill(ids, tenures, rents, conflicting):
    """The fill worked out independently of the module.

    ``rents`` are the amounts after ``tenure_wins``. Returns each household's
    rent after the fill, the pool sorted by (amount, id), each recipient's
    pool index, the sorted recipient-donor pairs, the eligible and excluded
    ids, and the refusal text the reader must raise instead, if any.
    """
    rows = list(zip(ids, tenures, rents, conflicting, strict=True))
    pool = sorted((r, i) for i, t, r, _ in rows if t in RENTED_TENURES and r > 0)
    zero = [(i, c) for i, t, r, c in rows if t in RENTED_TENURES and r == 0]
    eligible = [i for i, c in zero if not c]
    excluded = [i for i, c in zero if c]
    n = len(pool)
    refusal = None
    if eligible and not n:
        refusal = (
            f"Donor rent is zero in {len(eligible)} eligible households in "
            f"tenures that pay it ({len(excluded)} more excluded), and none pays "
            "a positive rent, so zero_rent_in_rented_tenure="
            "draw_from_paying_renters has an empty pool."
        )
    elif len(eligible) > 4 * n:
        refusal = (
            f"Donor rent is zero in {len(eligible)} eligible households against "
            f"a pool of {n} that pay it, more than 4 per pool member, which "
            "zero_rent_in_rented_tenure=draw_from_paying_renters refuses."
        )
    after = dict(zip(ids, rents, strict=True))
    picks = {}
    if refusal is None:
        for i in eligible:
            seed = transport_module.derive_transport_seed([i], STREAM)[0]
            # Floor division, not a shift: the module's spelling is not reused.
            picks[i] = int(float(seed) * 2**53) * n // 2**53
            after[i] = pool[picks[i]][0]
    return {
        "after": after,
        "pool": pool,
        "picks": picks,
        "pairs": sorted([i, pool[index][1]] for i, index in picks.items()),
        "eligible": eligible,
        "excluded": excluded,
        "refusal": refusal,
    }


def _row_tenure(label, spm_tenure, assisted, assisted_renter_tenure):
    if label == "NONE":
        return "rent_free"
    if label == "RENTED":
        return assisted_renter_tenure if assisted else "rented_private"
    if spm_tenure == "OWNER_WITH_MORTGAGE":
        return "owned_with_mortgage"
    return "owned_outright"


def _spec_tables(rows):
    """Raw tables from rows of (household id, tenure_type, SPM unit tenure,
    assisted, rent, mortgage interest, weight). Each household has one SPM
    unit, numbered ten times its id as ``_oracle_tenure`` expects, and one
    person."""
    households = pd.DataFrame(
        [
            {
                "household_id": h,
                "tenure_type": label,
                "H_TENURE": _H_TENURE[label],
                "rent": rent,
                "mortgage_interest": interest,
                "weight": weight,
            }
            for h, label, _, _, rent, interest, weight in rows
        ]
    )
    units = pd.DataFrame(
        [
            {
                "spm_unit_id": 10 * h,
                "spm_unit_tenure_type": spm_tenure,
                "receives_housing_assistance": assisted,
            }
            for h, _, spm_tenure, assisted, *_ in rows
        ]
    )
    persons = pd.DataFrame(
        [
            {
                "person_id": n + 1,
                "person_household_id": h,
                "person_spm_unit_id": 10 * h,
                "source_year": 2024,
                "A_MARITL": 7,
                "A_ENRLW": 0.0,
                "A_FTPT": 0.0,
            }
            for n, (h, *_) in enumerate(rows)
        ]
    )
    return households, units, persons


def _expected_from_rows(rows, assisted_renter_tenure="rented_public_authority"):
    tenures = [
        _row_tenure(label, spm, assisted, assisted_renter_tenure)
        for _, label, spm, assisted, *_ in rows
    ]
    rents = [
        rent if tenure in RENTED_TENURES else 0.0
        for (*_, rent, _, _), tenure in zip(rows, tenures, strict=True)
    ]
    conflicting = [label == "RENTED" and spm != "RENTER" for _, label, spm, *_ in rows]
    return _expected_fill([h for h, *_ in rows], tenures, rents, conflicting)


def _drawn_expected(households, units, assisted_renter_tenure):
    """``_expected_fill`` for a donor drawn by ``_renting_donors``."""
    tenures = [
        _oracle_tenure(row, units, assisted_renter_tenure)
        for row in households.itertuples()
    ]
    rents = [
        rent if tenure in RENTED_TENURES else 0.0
        for rent, tenure in zip(households["rent"].tolist(), tenures, strict=True)
    ]
    conflicting = [
        row.tenure_type == "RENTED"
        and bool(
            (
                units.loc[
                    units.spm_unit_id // 10 == row.household_id,
                    "spm_unit_tenure_type",
                ]
                != "RENTER"
            ).any()
        )
        for row in households.itertuples()
    ]
    return _expected_fill(
        households["household_id"].tolist(), tenures, rents, conflicting
    )


#: Household kinds ``_renting_donors`` draws, weighted toward paying and
#: zero-rent renters so most examples hold an eligible zero and a pool of two
#: or more: (``tenure_type``, SPM unit tenures it may draw, rents it may draw).
_KINDS = {
    "payer": ("RENTED", ("RENTER",), RENTS[1:]),
    "zero": ("RENTED", ("RENTER",), (0.0,)),
    "conflict": ("RENTED", ("OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE"), RENTS),
    "owner": (
        "OWNED_WITH_MORTGAGE",
        ("OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE"),
        RENTS,
    ),
    "rent_free": (
        "NONE",
        ("OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", "RENTER"),
        RENTS,
    ),
}


@st.composite
def _renting_donors(draw, *, max_households=8):
    """Donors in ``_donors``'s layout with at least one rented household that
    pays a positive rent, so the pool is never empty.

    The other households draw a kind from ``_KINDS``: paying and zero-rent
    renters twice as often as the rest. A renter whose SPM units say owner
    draws any rent, zero included, and is excluded from the fill when zero;
    ``tenure_wins`` zeroes the rents of owners and rent-free households.
    Amounts repeat, so the pool has ties. Enrollment answers are never blank.
    """
    n_households = draw(st.integers(1, max_households))
    payer = draw(st.integers(0, n_households - 1))
    households, units, persons = [], [], []
    for h in range(n_households):
        kind = (
            "payer"
            if h == payer
            else draw(
                st.sampled_from(
                    ["zero", "payer", "zero", "payer", "conflict", "owner", "rent_free"]
                )
            )
        )
        label, spm_tenures, rents = _KINDS[kind]
        spm_tenure = draw(st.sampled_from(spm_tenures))
        rent = draw(st.sampled_from(rents))
        households.append(
            {
                "household_id": 100 + h,
                "tenure_type": label,
                "H_TENURE": _H_TENURE[label],
                "rent": rent,
                "mortgage_interest": draw(st.sampled_from([0.0, 3.0, 99.25])),
                "weight": draw(st.sampled_from([0.5, 1.0, 4.0])),
            }
        )
        for u in range(draw(st.integers(1, 2))):
            unit_id = 1000 + 10 * h + u
            units.append(
                {
                    "spm_unit_id": unit_id,
                    "spm_unit_tenure_type": spm_tenure,
                    "receives_housing_assistance": draw(st.booleans()),
                }
            )
            for _ in range(draw(st.integers(1, 2))):
                persons.append(
                    {
                        "person_id": len(persons) + 1,
                        "person_household_id": 100 + h,
                        "person_spm_unit_id": unit_id,
                        "source_year": 2024,
                        "A_MARITL": draw(st.integers(1, 7)),
                        "A_ENRLW": draw(st.sampled_from([0.0, 1.0, 2.0])),
                        "A_FTPT": draw(st.sampled_from([0.0, 1.0, 2.0])),
                    }
                )
    person_order = draw(st.permutations(range(len(persons))))
    household_order = draw(st.permutations(range(n_households)))
    return (
        pd.DataFrame(households),
        pd.DataFrame(units),
        pd.DataFrame([persons[i] for i in person_order]),
        list(household_order),
    )


def _with_household(households, units, persons, label, spm_tenure, assisted, rent):
    """The donor plus one household with a fresh id, one SPM unit and one
    person."""
    h = int(households["household_id"].max()) + 1
    person_id = int(persons["person_id"].max()) + 1
    household = {
        "household_id": h,
        "tenure_type": label,
        "H_TENURE": _H_TENURE[label],
        "rent": rent,
        "mortgage_interest": 0.0,
        "weight": 1.0,
    }
    unit = {
        "spm_unit_id": 10 * h,
        "spm_unit_tenure_type": spm_tenure,
        "receives_housing_assistance": assisted,
    }
    person = {
        "person_id": person_id,
        "person_household_id": h,
        "person_spm_unit_id": 10 * h,
        "source_year": 2024,
        "A_MARITL": 7,
        "A_ENRLW": 0.0,
        "A_FTPT": 0.0,
    }
    return (
        pd.concat([households, pd.DataFrame([household])], ignore_index=True),
        pd.concat([units, pd.DataFrame([unit])], ignore_index=True),
        pd.concat([persons, pd.DataFrame([person])], ignore_index=True),
    )


def _without_household(households, units, persons, household_id):
    return (
        households[households["household_id"] != household_id].reset_index(drop=True),
        units[units["spm_unit_id"] // 10 != household_id].reset_index(drop=True),
        persons[persons["person_household_id"] != household_id].reset_index(drop=True),
    )


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            assert type(key) is str, path
            yield from _leaves(item, (*path, key))
    else:
        yield path, value


def _check_payer_zeros(block, household, before, weights):
    """P13 and P18 on one version 3 record.

    ``household`` is the decoded table after the fill, ``before`` the same
    rows under version 1 (after ``tenure_wins``, before any fill), and
    ``weights`` the design weights in decoded order.
    """
    assert list(block) == ["rent", "mortgage_interest", "mortgage_principal"]
    assert block["mortgage_principal"] == {"column": "absent"}
    tenure = household["tenure"].to_numpy(dtype=object)
    for column, payers in (
        ("rent", RENTED_TENURES),
        ("mortgage_interest", ("owned_with_mortgage",)),
    ):
        entry = block[column]
        prior = before[column].to_numpy(dtype=np.float64)
        after = household[column].to_numpy(dtype=np.float64)
        paying = np.isin(tenure, payers)
        changed = paying & (prior == 0.0) & (after != 0.0)
        assert entry["paying_tenures"] == list(payers)
        for key in BY_TENURE:
            assert list(entry[key]) == list(payers)
            assert sum(entry[key].values()) == entry[key.removesuffix("_by_tenure")]
        assert (
            entry["pool_households"] + entry["zero_households"]
            == (entry["payer_households"])
        )
        assert entry["zero_households_after"] == (
            entry["zero_households"] - entry["filled_households"]
        )
        assert entry["donor_households_used"] <= entry["pool_households"]
        assert entry["filled_households"] == int(changed.sum())
        if entry["choice"] == FILL:
            assert entry["filled_households"] == (
                entry["zero_households"] - entry["excluded_households"]
            )
        else:
            assert entry["filled_households"] == 0
            assert entry["fill_map_sha256"] is None and entry["draw"] is None
        if column != "rent":
            assert entry["choice"] == "not_offered"
            assert entry["excluded_households"] == 0
        assert entry["payer_households"] == int(paying.sum())
        assert entry["payer_weight"] == fsum(weights[paying])
        assert entry["zero_weight"] == fsum(weights[paying & (prior == 0.0)])
        assert entry["pool_amount"] == fsum(prior[paying & (prior > 0.0)])
        assert entry["pool_weighted_amount"] == fsum(
            (prior * weights)[paying & (prior > 0.0)]
        )
        assert entry["filled_amount"] == fsum(after[changed])
        assert entry["filled_weighted_amount"] == fsum((after * weights)[changed])
        # fsum rounds the exact sum once, so both spellings agree exactly.
        assert (
            entry["total_amount_after"]
            == fsum(after)
            == fsum([*prior[prior > 0.0], *after[changed]])
        )
        assert (
            entry["weighted_total_amount_after"]
            == fsum(after * weights)
            == fsum([*(prior * weights)[prior > 0.0], *(after * weights)[changed]])
        )
    # P18: aggregate leaves only; the one list is the paying tenures.
    for path, leaf in _leaves(block):
        if path[-1] == "paying_tenures":
            assert type(leaf) is list and all(type(label) is str for label in leaf)
            continue
        assert type(leaf) in (int, float, bool, str, type(None)), path
        assert type(leaf) is not str or len(leaf) <= 64, path


def test_version_3_parses_each_offered_value_and_is_built_on_version_1():
    for value in RENT_ZERO_OFFERED["zero_rent_in_rented_tenure"]:
        profile = _v3(value)
        assert profile.version == 3
        assert dict(profile.choices) == {
            **CHOICES,
            "zero_rent_in_rented_tenure": value,
        }
    # The unknown-version and unknown-name refusals list every declared pair,
    # versions 3, 4 and 5 now among them, in full.
    declared = (
        "declared: [('populace-us-cps-asec', 1), ('populace-us-cps-asec', 2), "
        "('populace-us-cps-asec', 3), ('populace-us-cps-asec', 4), "
        "('populace-us-cps-asec', 5)]."
    )
    for document, unknown in (
        (_with(BASE, 99, "version"), "'populace-us-cps-asec' version 99"),
        (_with(BASE, "populace-us", "profile"), "'populace-us' version 1"),
    ):
        with pytest.raises(ValueError) as refusal:
            parse_donor_profile(_canonical(document))
        assert str(refusal.value) == f"Unknown donor profile {unknown}; {declared}"


@pytest.mark.parametrize(
    ("document", "message"),
    [
        # Versions 1 and 2 do not declare the field.
        (
            _with(BASE, "keep_zero", "choices", "zero_rent_in_rented_tenure"),
            r"version 1 declares no choice field\(s\) \['zero_rent_in_rented_tenure'\]",
        ),
        (
            _with(BASE_2, FILL, "choices", "zero_rent_in_rented_tenure"),
            r"version 2 declares no choice field\(s\) \['zero_rent_in_rented_tenure'\]",
        ),
        # A version 3 document with version 1 or 2 choices.
        (
            _with(BASE, 3, "version"),
            r"version 3 requires choice field\(s\) \['zero_rent_in_rented_tenure'\]",
        ),
        (_with(BASE_2, 3, "version"), r"version 3 declares no choice field\(s\)"),
        (
            _without(BASE_3, "choices", "zero_rent_in_rented_tenure"),
            r"requires choice field\(s\) \['zero_rent_in_rented_tenure'\]",
        ),
        # Version 3 is built on version 1: no school field.
        *(
            (_with(BASE_3, values[0], "choices", field), "declares no choice field")
            for field, values in SCHOOL_OFFERED.items()
        ),
        (_with(BASE_3, "impute", "choices", "zero_rent_in_rented_tenure"), "one of"),
        (_with(BASE_3, "refuse", "choices", "zero_rent_in_rented_tenure"), "one of"),
        (_with(BASE_3, None, "choices", "zero_rent_in_rented_tenure"), "one of"),
        (_with(BASE_3, 99, "version"), "Unknown donor profile"),
    ],
)
def test_the_rent_zero_choice_is_closed_and_requires_version_3(document, message):
    """P16."""
    with pytest.raises(ValueError, match=message):
        parse_donor_profile(_canonical(document))


@PROPERTY
@given(
    donor=_renting_donors(),
    value=st.sampled_from(OFFERED["assisted_renter_tenure"]),
)
def test_keep_zero_gives_the_version_1_frame_and_record_plus_counts(donor, value):
    """P4 at the frame level, and P1's no-key check: a ``keep_zero`` read
    changes no byte of the version 1 frame; its record differs only in the
    declared fields and the added ``payer_zeros``, which fills nothing."""
    households, units, persons, order = donor
    v1_tables, v1 = _stage3(
        households,
        units,
        persons,
        _profile("f" * 64, assisted_renter_tenure=value),
        order,
    )
    v3_tables, v3 = _stage3(
        households,
        units,
        persons,
        _v3("keep_zero", assisted_renter_tenure=value),
        order,
    )
    assert "payer_zeros" not in v1
    for entity in ("household", "person"):
        assert _frame_bits(v3_tables[entity]) == _frame_bits(v1_tables[entity])
    assert list(v3) == [*v1, "payer_zeros"]
    assert {
        k: v for k, v in v3.items() if k not in {*DECLARED_ONLY, "payer_zeros"}
    } == {k: v for k, v in v1.items() if k not in DECLARED_ONLY}
    assert v3["version"] == 3
    rent = v3["payer_zeros"]["rent"]
    assert (rent["choice"], rent["filled_households"]) == ("keep_zero", 0)
    weights = households.set_index("household_id")["weight"]
    _check_payer_zeros(
        v3["payer_zeros"],
        v3_tables["household"],
        v1_tables["household"],
        weights[v3_tables["household"]["household_id"]].to_numpy(dtype=np.float64),
    )


def _oracle_enrollment(age, code, choices):
    """Version 2's ``education_enrollment``, worked out independently of the
    module's code from the age bands and code map its documentation states."""
    if age >= 16:
        return {
            0: "not_enrolled",
            1: choices["school_enrollment_high_school"],
            2: choices["school_enrollment_college"],
        }[code]
    if choices["school_enrollment_under_16"] == "not_enrolled" or age <= 2:
        return "not_enrolled"
    if age <= 5:
        return "early_childhood"
    if age <= 11:
        return "primary"
    return "lower_secondary"


@PROPERTY
@given(
    donor=_renting_donors(),
    value=st.sampled_from(OFFERED["assisted_renter_tenure"]),
    school=st.tuples(*(st.sampled_from(values) for values in SCHOOL_OFFERED.values())),
    data=st.data(),
)
def test_version_2_on_drawn_donors_matches_its_oracle_without_payer_zeros(
    donor, value, school, data
):
    """P2's drawn-donor half (the frozen toy pairs live in the build
    package): on the donors the fill tests draw, version 2 stages the
    oracle's tenure, rent and enrollment, gives version 1's household frame
    bit for bit and version 1's person frame plus enrollment, and its record
    is version 1's plus ``education_enrollment``, with no ``payer_zeros``
    key. Its zero rents stay zero."""
    households, units, persons, order = donor
    n_persons = len(persons)
    persons = persons.assign(
        age=data.draw(
            st.lists(
                st.integers(0, 20) | st.integers(21, 90),
                min_size=n_persons,
                max_size=n_persons,
            )
        ),
        A_HSCOL=data.draw(
            st.lists(st.sampled_from([0, 1, 2]), min_size=n_persons, max_size=n_persons)
        ),
    )
    choices = dict(zip(SCHOOL_OFFERED, school, strict=True))
    v1_tables, v1 = _stage(
        households,
        units,
        persons,
        _profile("f" * 64, assisted_renter_tenure=value),
        order,
    )
    v2_tables, v2 = _stage(
        households,
        units,
        persons,
        _profile("f" * 64, version=2, assisted_renter_tenure=value, **choices),
        order,
    )
    assert "payer_zeros" not in v1
    assert "payer_zeros" not in v2
    household = v2_tables["household"]
    assert _frame_bits(household) == _frame_bits(v1_tables["household"])
    tenure_by_id = {
        row.household_id: _oracle_tenure(row, units, value)
        for row in households.itertuples()
    }
    by_id = households.set_index("household_id")
    assert household["tenure"].tolist() == [
        tenure_by_id[i] for i in household["household_id"]
    ]
    assert _float_bits(household["rent"]) == _float_bits(
        [
            by_id.rent[i] if tenure_by_id[i] in RENTED_TENURES else 0.0
            for i in household["household_id"]
        ]
    )
    person = v2_tables["person"]
    assert _frame_bits(person.drop(columns="education_enrollment")) == _frame_bits(
        v1_tables["person"]
    )
    by_person = persons.set_index("person_id")
    expected = [
        _oracle_enrollment(int(by_person.age[i]), int(by_person.A_HSCOL[i]), choices)
        for i in person["person_id"]
    ]
    assert person["education_enrollment"].tolist() == expected
    assert [key for key in v2 if key != "education_enrollment"] == list(v1)
    assert {
        k: v for k, v in v2.items() if k not in {*DECLARED_ONLY, "education_enrollment"}
    } == {k: v for k, v in v1.items() if k not in DECLARED_ONLY}
    assert (v2["version"], v2["choices"]) == (
        2,
        {**CHOICES, "assisted_renter_tenure": value, **choices},
    )
    under_16 = persons["age"] < 16
    assert v2["education_enrollment"] == {
        "source_column": "A_HSCOL",
        "count_by_enrollment": {
            enrollment: expected.count(enrollment) for enrollment in ENROLLMENT_DOMAIN
        },
        "under_16_persons": int(under_16.sum()),
        "under_16_codes_replaced": int((under_16 & (persons["A_HSCOL"] != 0)).sum()),
    }


@PROPERTY
@given(
    donor=_renting_donors(),
    value=st.sampled_from(OFFERED["assisted_renter_tenure"]),
)
def test_the_fill_draws_each_eligible_zero_rent_from_the_paying_renters(donor, value):
    """P9, P10, P11, P13, P14, P15 and P18 against the independent oracle, or
    the refusal the oracle expects when zeros outnumber four per payer."""
    households, units, persons, order = donor
    expected = _drawn_expected(households, units, value)
    profile = _v3(FILL, assisted_renter_tenure=value)
    if expected["refusal"]:
        with pytest.raises(ValueError, match=re.escape(expected["refusal"])):
            _stage3(households, units, persons, profile, order)
        return
    base_tables, _ = _stage3(
        households,
        units,
        persons,
        _profile("f" * 64, assisted_renter_tenure=value),
        order,
    )
    tables, record = _stage3(households, units, persons, profile, order)
    household, before = tables["household"], base_tables["household"]
    ids = household["household_id"].tolist()
    after = household["rent"].to_numpy(dtype=np.float64)
    prior = before["rent"].to_numpy(dtype=np.float64)
    rented = np.isin(household["tenure"].to_numpy(dtype=object), RENTED_TENURES)
    # P9: outside the rented tenures rent is exactly +0.0, and every column
    # other than rent is version 1's, mortgage interest included (P15).
    assert set(_float_bits(after[~rented])) <= {0}
    assert _frame_bits(household.drop(columns="rent")) == _frame_bits(
        before.drop(columns="rent")
    )
    assert _frame_bits(tables["person"]) == _frame_bits(base_tables["person"])
    # P10: every positive rent keeps its bits.
    positive = prior > 0.0
    assert _float_bits(after[positive]) == _float_bits(prior[positive])
    # P11: every eligible zero takes a pool member's value, bit for bit, and
    # the positive range does not move; P22 for the excluded renters.
    eligible = np.isin(ids, expected["eligible"])
    pool_bits = set(_float_bits([amount for amount, _ in expected["pool"]]))
    assert (after[eligible] > 0.0).all()
    assert set(_float_bits(after[eligible])) <= pool_bits
    assert (after[after > 0.0].min(), after.max()) == (
        prior[positive].min(),
        prior.max(),
    )
    assert set(_float_bits(after[np.isin(ids, expected["excluded"])])) <= {0}
    # Each value is the oracle's pick, bit for bit.
    assert _float_bits(after) == _float_bits([expected["after"][i] for i in ids])
    weights = households.set_index("household_id")["weight"]
    _check_payer_zeros(
        record["payer_zeros"],
        household,
        before,
        weights[ids].to_numpy(dtype=np.float64),
    )
    rent = record["payer_zeros"]["rent"]
    assert rent["fill_map_sha256"] == _map_digest(expected["pairs"])
    assert rent["excluded_households"] == len(expected["excluded"])
    assert rent["donor_households_used"] == len({d for _, d in expected["pairs"]})
    assert rent["draw"] == {
        "key": "structural household id",
        "stream": STREAM,
        "pool_order": "amount, then structural household id",
        "pool_weighting": "unweighted",
        "max_ratio": 4,
    }
    # P14: the staged and filled columns pass the concept rules.
    staged = {"tenure", "rent", "mortgage_interest", *STAGED["person"]}
    assert [v for v in validate_concept_tables(tables) if v.column in staged] == []


@PROPERTY
@given(donor=_renting_donors(), data=st.data())
def test_the_fill_keys_on_household_ids_not_row_order(donor, data):
    """P6: permuting raw households, SPM units, persons and decoded rows
    leaves every household's rent, the whole record and the digest alone."""
    households, units, persons, order = donor
    profile = _v3(FILL)
    shuffled = (
        households.iloc[
            list(data.draw(st.permutations(range(len(households)))))
        ].reset_index(drop=True),
        units.iloc[list(data.draw(st.permutations(range(len(units)))))].reset_index(
            drop=True
        ),
        persons.iloc[list(data.draw(st.permutations(range(len(persons)))))].reset_index(
            drop=True
        ),
    )
    other_order = list(data.draw(st.permutations(range(len(households)))))
    expected = _drawn_expected(households, units, CHOICES["assisted_renter_tenure"])
    if expected["refusal"]:
        for raw, decoded in (
            ((households, units, persons), order),
            (shuffled, other_order),
        ):
            with pytest.raises(ValueError, match=re.escape(expected["refusal"])):
                _stage3(*raw, profile, decoded)
        return
    first_tables, first = _stage3(households, units, persons, profile, order)
    second_tables, second = _stage3(*shuffled, profile, other_order)
    assert _rent_bits_by_id(second_tables) == _rent_bits_by_id(first_tables)
    assert second == first


@PROPERTY
@given(donor=_renting_donors(), assisted=st.booleans())
def test_a_new_zero_rent_household_changes_no_other_households_rent(donor, assisted):
    """P7: a zero-rent renter with a fresh id draws from the pool and moves
    no other household. Adding a recipient can only add a refusal."""
    households, units, persons, order = donor
    profile = _v3(FILL)
    assisted_renter_tenure = CHOICES["assisted_renter_tenure"]
    grown = _with_household(
        households, units, persons, "RENTED", "RENTER", assisted, 0.0
    )
    before = _drawn_expected(households, units, assisted_renter_tenure)
    after = _drawn_expected(grown[0], grown[1], assisted_renter_tenure)
    if after["refusal"]:
        with pytest.raises(ValueError, match=re.escape(after["refusal"])):
            _stage3(*grown, profile)
        if before["refusal"]:
            with pytest.raises(ValueError, match=re.escape(before["refusal"])):
                _stage3(households, units, persons, profile, order)
        return
    old = _rent_bits_by_id(_stage3(households, units, persons, profile, order)[0])
    new = _rent_bits_by_id(_stage3(*grown, profile)[0])
    new_id = int(grown[0]["household_id"].max())
    assert {i: bits for i, bits in new.items() if i != new_id} == old
    pool_bits = set(_float_bits([amount for amount, _ in after["pool"]]))
    assert new[new_id] in pool_bits and new[new_id] != 0


@PROPERTY
@given(donor=_renting_donors(), amount=st.sampled_from(RENTS[1:]), data=st.data())
def test_one_pool_change_moves_each_filled_value_at_most_one_pool_rank(
    donor, amount, data
):
    """P8: adding or removing one paying renter changes the pool by one, and
    each filled value stays within one rank of its old pick in the larger of
    the two pools: between that pool's neighbours of the old pick. An added
    amount above the old maximum can be drawn, so the old pool alone does not
    bound an addition. The pairing itself may change."""
    households, units, persons, _ = donor
    profile = _v3(FILL)
    base = _drawn_expected(households, units, CHOICES["assisted_renter_tenure"])
    if base["refusal"]:
        with pytest.raises(ValueError, match=re.escape(base["refusal"])):
            _stage3(households, units, persons, profile)
        return
    _, base_record = _stage3(households, units, persons, profile)
    victim = data.draw(st.sampled_from([i for _, i in base["pool"]]))
    for variant, delta in (
        (
            _with_household(
                households, units, persons, "RENTED", "RENTER", False, amount
            ),
            1,
        ),
        (_without_household(households, units, persons, victim), -1),
    ):
        expected = _drawn_expected(
            variant[0], variant[1], CHOICES["assisted_renter_tenure"]
        )
        if expected["refusal"]:
            with pytest.raises(ValueError, match=re.escape(expected["refusal"])):
                _stage3(*variant, profile)
            continue
        tables, record = _stage3(*variant, profile)
        assert record["payer_zeros"]["rent"]["pool_households"] == (
            base_record["payer_zeros"]["rent"]["pool_households"] + delta
        )
        rent = dict(
            zip(
                tables["household"]["household_id"].tolist(),
                tables["household"]["rent"].tolist(),
                strict=True,
            )
        )
        larger = expected["pool"] if delta > 0 else base["pool"]
        for recipient, index in base["picks"].items():
            rank = larger.index(base["pool"][index])
            low = larger[max(rank - 1, 0)][0]
            high = larger[min(rank + 1, len(larger) - 1)][0]
            assert low <= rent[recipient] <= high


@PROPERTY
@given(
    donor=_renting_donors(),
    scale=st.sampled_from([0.25, 3.0, 1e6]),
    data=st.data(),
)
def test_the_fill_ignores_weights_lineage_and_the_assisted_renter_label(
    donor, scale, data
):
    """P20: scaling or permuting the design weights, adding the lineage
    column the reader may carry, or switching the assisted-renter label
    leaves the filled values and the map digest alone. Only weighted sums,
    and under the label switch only by-tenure counts, may move."""
    households, units, persons, order = donor
    profile = _v3(FILL)
    expected = _drawn_expected(households, units, CHOICES["assisted_renter_tenure"])
    if expected["refusal"]:
        with pytest.raises(ValueError, match=re.escape(expected["refusal"])):
            _stage3(households, units, persons, profile, order)
        return
    base_tables, base = _stage3(households, units, persons, profile, order)
    base_rent = base["payer_zeros"]["rent"]

    def without(entry, keys):
        return {k: v for k, v in entry.items() if k not in keys}

    weights = households["weight"].to_numpy(dtype=np.float64)
    permuted = np.asarray(data.draw(st.permutations(weights.tolist())))
    for other in (weights * scale, permuted):
        tables, record = _stage3(
            households, units, persons, profile, order, weights=other
        )
        assert _rent_bits_by_id(tables) == _rent_bits_by_id(base_tables)
        assert without(record["payer_zeros"]["rent"], WEIGHTED) == without(
            base_rent, WEIGHTED
        )
    # Copies of one source household share a lineage value; the key reads
    # the structural id, so the column changes nothing.
    lineage = {i: i // 2 for i in households["household_id"].tolist()}
    tables, record = _stage3(
        households,
        units,
        persons,
        profile,
        order,
        extra={SOURCE_HOUSEHOLD_ID_COLUMN: lineage},
    )
    assert _rent_bits_by_id(tables) == _rent_bits_by_id(base_tables)
    assert record["payer_zeros"] == base["payer_zeros"]
    other_label = next(
        label
        for label in OFFERED["assisted_renter_tenure"]
        if label != CHOICES["assisted_renter_tenure"]
    )
    tables, record = _stage3(
        households,
        units,
        persons,
        _v3(FILL, assisted_renter_tenure=other_label),
        order,
    )
    assert _rent_bits_by_id(tables) == _rent_bits_by_id(base_tables)
    for column in ("rent", "mortgage_interest"):
        assert without(record["payer_zeros"][column], BY_TENURE) == without(
            base["payer_zeros"][column], BY_TENURE
        )


#: Pool members 11 to 16 hold one amount each and far from equal weights;
#: 21 to 25 and 2**53 + 7 are eligible zeros (22 assisted); 31 rents while its
#: SPM unit says owner; 41 and 42 are mortgaged owners. Rows: (household id,
#: tenure_type, SPM unit tenure, assisted, rent, mortgage interest, weight).
FIXED_ROWS = [
    (11, "RENTED", "RENTER", False, 100.0, 0.0, 9.0),
    (12, "RENTED", "RENTER", True, 200.0, 0.0, 1.0),
    (13, "RENTED", "RENTER", False, 300.0, 0.0, 1.0),
    (14, "RENTED", "RENTER", True, 400.0, 0.0, 1.0),
    (15, "RENTED", "RENTER", False, 500.0, 0.0, 0.5),
    (16, "RENTED", "RENTER", False, 600.0, 0.0, 4.0),
    (21, "RENTED", "RENTER", False, 0.0, 0.0, 2.0),
    (22, "RENTED", "RENTER", True, 0.0, 0.0, 2.0),
    (23, "RENTED", "RENTER", False, 0.0, 0.0, 2.0),
    (24, "RENTED", "RENTER", False, 0.0, 0.0, 2.0),
    (25, "RENTED", "RENTER", False, 0.0, 0.0, 2.0),
    (2**53 + 7, "RENTED", "RENTER", False, 0.0, 0.0, 2.0),
    (31, "RENTED", "OWNER_WITH_MORTGAGE", False, 0.0, 0.0, 3.0),
    (41, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", False, 0.0, 0.0, 1.0),
    (42, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", False, 0.0, 7.5, 2.0),
]


def test_fixed_picks_use_the_unweighted_pool_and_skip_conflicting_renters():
    """P11 and P22 on fixed rows. The picks follow from each recipient's
    seed (P21 pins seeds) and the pool sorted by amount: 100 to 600 at
    positions 0 to 5. A pool weighted by design weight would give 21, 22 and
    23 the 100 rent, and an index off by one would shift every pick below
    the top."""
    households, units, persons = _spec_tables(FIXED_ROWS)
    tables, record = _stage3(households, units, persons, _v3(FILL))
    household = tables["household"]
    rent = dict(
        zip(household["household_id"].tolist(), household["rent"].tolist(), strict=True)
    )
    assert {i: rent[i] for i in (21, 22, 23, 24, 25, 2**53 + 7, 31)} == {
        21: 300.0,
        22: 400.0,
        23: 200.0,
        24: 500.0,
        25: 600.0,
        2**53 + 7: 100.0,
        31: 0.0,
    }
    assert household["mortgage_interest"].tolist()[-2:] == [0.0, 7.5]
    pairs = [[21, 13], [22, 14], [23, 12], [24, 15], [25, 16], [2**53 + 7, 11]]
    rented = {label: 0 for label in RENTED_TENURES}
    assert record["payer_zeros"] == {
        "rent": {
            "column": "present",
            "choice": FILL,
            "paying_tenures": list(RENTED_TENURES),
            "payer_households": 13,
            "payer_weight": 31.5,
            "zero_households": 7,
            "zero_households_by_tenure": {
                **rented,
                "rented_public_authority": 1,
                "rented_private": 6,
            },
            "zero_weight": 15.0,
            "excluded_households": 1,
            "excluded_households_by_tenure": {**rented, "rented_private": 1},
            "pool_households": 6,
            "pool_distinct_amounts": 6,
            "pool_amount": 2100.0,
            "pool_weighted_amount": 4450.0,
            "filled_households": 6,
            "filled_households_by_tenure": {
                **rented,
                "rented_public_authority": 1,
                "rented_private": 5,
            },
            "filled_amount": 2100.0,
            "filled_weighted_amount": 4200.0,
            "donor_households_used": 6,
            "max_donor_reuse": 1,
            "zero_households_after": 1,
            "total_amount_after": 4200.0,
            "weighted_total_amount_after": 8650.0,
            "draw": {
                "key": "structural household id",
                "stream": STREAM,
                "pool_order": "amount, then structural household id",
                "pool_weighting": "unweighted",
                "max_ratio": 4,
            },
            "fill_map_sha256": _map_digest(pairs),
        },
        "mortgage_interest": {
            "column": "present",
            "choice": "not_offered",
            "paying_tenures": ["owned_with_mortgage"],
            "payer_households": 2,
            "payer_weight": 3.0,
            "zero_households": 1,
            "zero_households_by_tenure": {"owned_with_mortgage": 1},
            "zero_weight": 1.0,
            "excluded_households": 0,
            "excluded_households_by_tenure": {"owned_with_mortgage": 0},
            "pool_households": 1,
            "pool_distinct_amounts": 1,
            "pool_amount": 7.5,
            "pool_weighted_amount": 15.0,
            "filled_households": 0,
            "filled_households_by_tenure": {"owned_with_mortgage": 0},
            "filled_amount": 0.0,
            "filled_weighted_amount": 0.0,
            "donor_households_used": 0,
            "max_donor_reuse": 0,
            "zero_households_after": 1,
            "total_amount_after": 7.5,
            "weighted_total_amount_after": 15.0,
            "draw": None,
            "fill_map_sha256": None,
        },
        "mortgage_principal": {"column": "absent"},
    }
    # The fixed picks agree with the independent oracle too.
    assert _expected_from_rows(FIXED_ROWS)["pairs"] == pairs


def test_a_conflicting_renter_is_counted_under_keep_zero_too():
    """P22 under ``keep_zero``: the exclusion is a count of the data, so both
    arms of a twin run report it."""
    _, record = _stage3(*_spec_tables(FIXED_ROWS), _v3("keep_zero"))
    rent = record["payer_zeros"]["rent"]
    assert (rent["zero_households"], rent["excluded_households"]) == (7, 1)
    assert (rent["filled_households"], rent["zero_households_after"]) == (0, 7)
    assert record["spm_units"]["renter_households_with_spm_owner_tenure"] == 1


def test_sparse_pools_refuse_or_pass_with_their_counts():
    """P12 on fixed rows."""
    zero = [(20 + n, "RENTED", "RENTER", n == 0, 0.0, 0.0, 1.0) for n in range(5)]
    conflict = (30, "RENTED", "OWNER_WITHOUT_MORTGAGE", False, 0.0, 0.0, 1.0)
    owner = (40, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", False, 30.0, 5.0, 1.0)
    payer = (10, "RENTED", "RENTER", False, 80.0, 0.0, 1.0)
    # Zeros meet an empty pool: the owner's rent was zeroed, not pooled.
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Donor rent is zero in 2 eligible households in tenures that pay it "
            "(1 more excluded), and none pays a positive rent, so "
            "zero_rent_in_rented_tenure=draw_from_paying_renters has an empty pool."
        ),
    ):
        _stage3(*_spec_tables([*zero[:2], conflict, owner]), _v3(FILL))
    # Four eligible zeros per payer pass; a fifth refuses. The conflicting
    # renter's zero counts toward neither.
    tables, record = _stage3(*_spec_tables([payer, *zero[:4], conflict]), _v3(FILL))
    assert tables["household"]["rent"].tolist() == [80.0] * 5 + [0.0]
    rent = record["payer_zeros"]["rent"]
    assert (
        rent["filled_households"],
        rent["excluded_households"],
        rent["pool_households"],
        rent["donor_households_used"],
        rent["max_donor_reuse"],
    ) == (4, 1, 1, 1, 4)
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Donor rent is zero in 5 eligible households against a pool of 1 "
            "that pay it, more than 4 per pool member, which "
            "zero_rent_in_rented_tenure=draw_from_paying_renters refuses."
        ),
    ):
        _stage3(*_spec_tables([payer, *zero, conflict]), _v3(FILL))
    # keep_zero only counts, so neither pool rule applies to it.
    for rows in ([*zero, conflict], [payer, *zero, conflict]):
        _, kept = _stage3(*_spec_tables(rows), _v3("keep_zero"))
        assert kept["payer_zeros"]["rent"]["zero_households"] == 6
    # No zeros and an empty pool pass with zero counts.
    rent_free = (50, "NONE", "OWNER_WITHOUT_MORTGAGE", False, 0.0, 0.0, 1.0)
    tables, record = _stage3(*_spec_tables([rent_free, owner]), _v3(FILL))
    assert tables["household"]["rent"].tolist() == [0.0, 0.0]
    rent = record["payer_zeros"]["rent"]
    assert {key: rent[key] for key in rent if key not in BY_TENURE | {"draw"}} == {
        "column": "present",
        "choice": FILL,
        "paying_tenures": list(RENTED_TENURES),
        "payer_households": 0,
        "payer_weight": 0.0,
        "zero_households": 0,
        "zero_weight": 0.0,
        "excluded_households": 0,
        "pool_households": 0,
        "pool_distinct_amounts": 0,
        "pool_amount": 0.0,
        "pool_weighted_amount": 0.0,
        "filled_households": 0,
        "filled_amount": 0.0,
        "filled_weighted_amount": 0.0,
        "donor_households_used": 0,
        "max_donor_reuse": 0,
        "zero_households_after": 0,
        "total_amount_after": 0.0,
        "weighted_total_amount_after": 0.0,
        "fill_map_sha256": None,
    }


def test_a_fill_without_a_rent_column_refuses_and_keep_zero_records_it_absent():
    """P12: the fill needs the rent column; ``keep_zero`` records it absent,
    as reconciliation does."""
    rows = [
        (1, "RENTED", "RENTER", False, 0.0, 0.0, 1.0),
        (2, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", False, 0.0, 4.0, 1.0),
    ]
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Donor profile choice zero_rent_in_rented_tenure=draw_from_paying_renters"
            " fills rent, but the donor has no rent column; 1 households are in "
            "tenures that pay it."
        ),
    ):
        _stage3(*_spec_tables(rows), _v3(FILL), drop=("rent",))
    tables, record = _stage3(*_spec_tables(rows), _v3("keep_zero"), drop=("rent",))
    assert "rent" not in tables["household"]
    assert record["reconciliation"]["rent"] == {"column": "absent"}
    assert record["payer_zeros"]["rent"] == {"column": "absent"}
    assert record["payer_zeros"]["mortgage_principal"] == {"column": "absent"}
    assert record["payer_zeros"]["mortgage_interest"]["choice"] == "not_offered"


def test_a_negative_zero_rent_counts_as_a_zero():
    """A rent of -0.0 in a rented tenure equals 0.0, as ``tenure_wins``
    reads it: ``keep_zero`` keeps its bits and counts it, and the fill fills
    it like any other zero."""
    rows = [
        (10, "RENTED", "RENTER", False, 80.0, 0.0, 1.0),
        (20, "RENTED", "RENTER", False, -0.0, 0.0, 1.0),
        (30, "RENTED", "RENTER", False, 0.0, 0.0, 1.0),
    ]
    ids = [10, 20, 30]
    kept_tables, kept = _stage3(*_spec_tables(rows), _v3("keep_zero"))
    assert _rent_bits_by_id(kept_tables) == dict(
        zip(ids, _float_bits([80.0, -0.0, 0.0]), strict=True)
    )
    rent = kept["payer_zeros"]["rent"]
    assert (
        rent["zero_households"],
        rent["pool_households"],
        rent["zero_households_after"],
    ) == (2, 1, 2)
    filled_tables, filled = _stage3(*_spec_tables(rows), _v3(FILL))
    assert _rent_bits_by_id(filled_tables) == dict(
        zip(ids, _float_bits([80.0, 80.0, 80.0]), strict=True)
    )
    rent = filled["payer_zeros"]["rent"]
    assert (
        rent["zero_households"],
        rent["filled_households"],
        rent["zero_households_after"],
        rent["fill_map_sha256"],
    ) == (2, 2, 0, _map_digest([[20, 10], [30, 10]]))


def test_refuse_with_the_fill_refuses_a_contradiction_before_the_fill_runs(
    monkeypatch,
):
    rows = [
        (10, "RENTED", "RENTER", False, 80.0, 0.0, 1.0),
        (20, "RENTED", "RENTER", False, 0.0, 0.0, 1.0),
        (40, "OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", False, 30.0, 5.0, 1.0),
    ]

    def never(*_, **__):
        raise AssertionError("The fill must not run before reconciliation refuses.")

    monkeypatch.setattr(transport_module, "_payer_zero_costs", never)
    with pytest.raises(
        ValueError, match=re.escape("{'rent': 1}, which this donor profile refuses")
    ):
        _stage3(
            *_spec_tables(rows),
            _v3(FILL, housing_cost_contradicting_tenure="refuse"),
        )


def _reader_tables():
    """``_five_households`` with rent 40 on renter 202 and a zero-rent,
    unassisted renter 606 (202's persons again in a new SPM unit). Renter
    505's SPM unit says owner, so its zero rent is excluded."""
    tables = _five_households()
    _copy_household(tables, 202, 606, weight=2.0)
    person = tables["person"]
    person["pre_subsidy_rent"] = 0.0
    person.loc[3, "pre_subsidy_rent"] = 40.0
    person.loc[person["person_household_id"] == 606, "person_spm_unit_id"] = 61
    tables["spm_unit"] = pd.concat(
        [
            tables["spm_unit"],
            pd.DataFrame(
                {
                    "spm_unit_id": [61],
                    "spm_unit_tenure_type": ["RENTER"],
                    "receives_housing_assistance": [False],
                }
            ),
        ],
        ignore_index=True,
    )
    return tables


def test_the_reader_validates_the_filled_frame(tmp_path):
    """P14 through the reader: its final concept validation passes on the
    filled frame, and version 1 keeps 606 at zero."""
    path = tmp_path / "donor.h5"
    pin = _write(path, _reader_tables())
    v1 = read_populace_us_donor(path, **pin, profile=_profile(pin["sha256"]))
    filled = read_populace_us_donor(path, **pin, profile=_v3(FILL, pin["sha256"]))
    ids = filled.tables["household"]["household_id"].tolist()
    assert ids == [101, 202, 303, 404, 505, 606]
    assert v1.tables["household"]["rent"].tolist() == [0.0, 40.0, 0.0, 0.0, 0.0, 0.0]
    assert filled.tables["household"]["rent"].tolist() == [
        0.0,
        40.0,
        0.0,
        0.0,
        0.0,
        40.0,
    ]
    assert validate_concept_tables(filled.tables) == ()
    rent = filled.donor_profile["payer_zeros"]["rent"]
    assert (
        rent["payer_households"],
        rent["zero_households"],
        rent["excluded_households"],
        rent["filled_households"],
        rent["fill_map_sha256"],
    ) == (3, 2, 1, 1, _map_digest([[606, 202]]))
    for entity in ("person", "household"):
        for column in v1.tables[entity].columns.drop("rent", errors="ignore"):
            pd.testing.assert_series_equal(
                filled.tables[entity][column],
                v1.tables[entity][column],
                check_exact=True,
            )
    json.dumps(filled.donor_profile, allow_nan=False)


def test_the_reader_refuses_eligible_zeros_with_an_empty_pool(tmp_path):
    """The base synthetic donor's one renter has zero rent, and the owner's
    rent is zeroed as a contradiction, so the fill has no pool."""
    path = tmp_path / "donor.h5"
    pin = _write(path, _raw_tables())
    with pytest.raises(ValueError, match="zero in 1 eligible households.*empty pool"):
        read_populace_us_donor(path, **pin, profile=_v3(FILL, pin["sha256"]))
    kept = read_populace_us_donor(path, **pin, profile=_v3("keep_zero", pin["sha256"]))
    assert kept.donor_profile["payer_zeros"]["rent"]["zero_households"] == 1


@pytest.mark.parametrize("n", [1, 2, 1024, 1025, 2049, 6419, 2**20])
@pytest.mark.parametrize("k", [0, 1, 2**52, 2**53 - 1])
def test_the_pool_index_is_exact_integer_arithmetic(k, n):
    """P21: every product stays exact, so the index lands in range."""
    index = transport_module._payer_zero_index(k, n)
    assert type(index) is int
    assert index == k * n // 2**53
    assert 0 <= index <= n - 1


@pytest.mark.parametrize(
    ("k", "n", "index"),
    [(189433229379971, 6419, 134), (1063288887632839, 1025, 120)],
)
def test_the_pool_index_is_not_the_float_product(k, n, index):
    """P21: at these keys the float form ``int(k / 2**53 * n)`` lands one
    rank too high, so only the exact integer index passes."""
    assert int(k / 2**53 * n) == index + 1
    assert transport_module._payer_zero_index(k, n) == index == k * n // 2**53


def test_the_pool_index_takes_python_ints_only():
    assert transport_module._payer_zero_index(2**53 - 1, 1025) == 1024
    assert transport_module._payer_zero_index(2**52, 6419) == 3209
    assert transport_module._payer_zero_index(2**53 - 1, 2**20) == 2**20 - 1
    for k, n in ((np.int64(1), 2), (1, np.int64(2)), (2**53, 2), (-1, 2), (1, 0)):
        with pytest.raises(ValueError, match="payer-zero draw"):
            transport_module._payer_zero_index(k, n)


@pytest.mark.parametrize(
    ("household_id", "k", "index"),
    [
        (1, 1089147732375097, 776),
        (202, 8209528331369569, 5850),
        (2**53 + 1, 8429381158356190, 6007),
        (2**62, 5080951822480290, 3620),
    ],
)
def test_fixed_ids_draw_fixed_keys_and_pool_positions(household_id, k, index):
    """P21: each id's seed on the fill's stream, as an exact integer, and its
    position in a pool of 6,419."""
    seed = transport_module.derive_transport_seed([household_id], STREAM)[0]
    assert int(float(seed) * 2**53) == k
    assert transport_module._payer_zero_index(k, 6419) == index


def _large_rows():
    """1,500 paying renters (tied amounts), 400 zero-rent renters, 20
    zero-rent renters whose SPM unit says owner, and 30 mortgaged owners with
    rent that ``tenure_wins`` zeroes. Ids cross 2**53."""
    rows = []
    for n in range(1950):
        h = 2**53 - 7000 + 7 * n
        if n < 1500:
            row = ("RENTED", "RENTER", n % 3 == 0, 100.0 + (n % 700) * 1.25, 0.0)
        elif n < 1900:
            row = ("RENTED", "RENTER", n % 2 == 0, 0.0, 0.0)
        elif n < 1920:
            row = ("RENTED", "OWNER_WITHOUT_MORTGAGE", False, 0.0, 0.0)
        else:
            row = ("OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", False, 55.5, 12.0)
        rows.append((h, *row, 0.5 + n % 4))
    return rows


def test_a_pool_above_1024_draws_with_exact_integer_indices():
    """P21 at the fill: with 1,500 pool members ``k * n`` passes the int64
    maximum, and every pick still matches the Python-integer oracle."""
    rows = _large_rows()
    expected = _expected_from_rows(rows)
    tables, record = _stage3(*_spec_tables(rows), _v3(FILL))
    assert _rent_bits_by_id(tables) == dict(
        zip(
            expected["after"],
            _float_bits(list(expected["after"].values())),
            strict=True,
        )
    )
    rent = record["payer_zeros"]["rent"]
    assert (
        rent["pool_households"],
        rent["pool_distinct_amounts"],
        rent["filled_households"],
        rent["excluded_households"],
    ) == (1500, 700, 400, 20)
    assert rent["fill_map_sha256"] == _map_digest(expected["pairs"])


_READ_IN_A_SUBPROCESS = """
import json
import pickle
import sys

import numpy as np

import microcosm.frame.transport as transport

with open(sys.argv[1], "rb") as handle:
    households, units, persons, text = pickle.load(handle)
profile = transport.parse_donor_profile(text)
raw = households[["household_id", "tenure_type", "H_TENURE"]].copy()
staged = transport._stage_donor_profile(profile, persons, raw, units)
tables = {
    "person": persons[["person_id", "person_household_id"]]
    .iloc[::-1]
    .reset_index(drop=True),
    "household": households[["household_id", "rent", "mortgage_interest"]].copy(),
}
weights = households["weight"].to_numpy(dtype=np.float64)
record = transport._attach_donor_profile(staged, tables, weights)


def frame_bits(table):
    return [
        [
            name,
            str(table[name].dtype),
            table[name].to_numpy(dtype=np.float64).view(np.uint64).tolist()
            if table[name].dtype.kind == "f"
            else table[name].tolist(),
        ]
        for name in table.columns
    ]


print(
    json.dumps(
        {
            "household": frame_bits(tables["household"]),
            "person": frame_bits(tables["person"]),
            "payer_zeros": record["payer_zeros"],
        },
        allow_nan=False,
        sort_keys=True,
    )
)
"""


def test_two_reads_and_two_subprocess_reads_give_identical_fills(tmp_path):
    """P5: two reads in this process, and one each in subprocesses with
    PYTHONHASHSEED 0 and 4242 (at least one differs from this process's),
    give identical household and person frames (every column's name, dtype
    and values, floats as float64 bit views), records and map digests."""
    households, units, persons = _spec_tables(_large_rows())
    profile = _v3(FILL)
    runs = []
    for _ in range(2):
        tables, record = _stage3(households, units, persons, profile)
        runs.append(
            json.loads(
                json.dumps(
                    {
                        "household": _frame_bits(tables["household"]),
                        "person": _frame_bits(tables["person"]),
                        "payer_zeros": record["payer_zeros"],
                    }
                )
            )
        )
    path = tmp_path / "donor.pickle"
    with path.open("wb") as handle:
        pickle.dump((households, units, persons, profile.canonical_text), handle)
    for seed in ("0", "4242"):
        completed = subprocess.run(
            [sys.executable, "-c", _READ_IN_A_SUBPROCESS, str(path)],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
            cwd=tmp_path,
        )
        runs.append(json.loads(completed.stdout))
    assert all(run == runs[0] for run in runs)
    assert [column[0] for column in runs[0]["household"]] == [
        "household_id",
        "rent",
        "mortgage_interest",
        "tenure",
    ]
    assert [column[0] for column in runs[0]["person"]] == [
        "person_id",
        "person_household_id",
        *STAGED["person"],
    ]
    assert runs[0]["payer_zeros"]["rent"]["fill_map_sha256"] is not None


# --- Version 4: weeks looking for work and labour force status --------------

JOB_CONCEPTS = ["weeks_looking_for_work", "labour_force_status"]
#: The PEMLR codes the oracle reads, written out independently of the module.
PEMLR = {
    0: "not_classified",
    1: "employed",
    2: "employed",
    3: "unemployed",
    4: "unemployed",
    5: "retired",
    6: "disabled",
    7: "other_inactive",
}
WEEKS = [-1, 0, 7, 52, -1, 1]
STATUSES = [1, 2, 3, 4, 5, 6]
HOURS = [40, 20, 35, 0, 0, 0]


def _job_tables(weeks=WEEKS, statuses=STATUSES, hours=HOURS):
    tables = _school_tables([40, 38, 10, 45, 42, 12], [0, 2, 1, 0, 0, 0])
    person = tables["person"]
    person["source_year"] = [2023, 2023, 2023, 2024, 2024, 2024]
    person["LKWEEKS"] = weeks
    person["PEMLR"] = statuses
    person["HRSWK"] = hours
    return tables


def _by_id(donor, column):
    person = donor.tables["person"]
    return dict(zip(person["person_id"].tolist(), person[column], strict=True))


@pytest.mark.parametrize(
    ("document", "message"),
    [
        (_with(BASE_2, 4, "version"), r"requires choice field\(s\) \['weeks_looking"),
        (_with(BASE, 4, "version"), r"requires choice field\(s\) \['school_"),
        *(
            (
                _with(document, "read_zero", "choices", "weeks_looking_not_asked"),
                rf"version {version} declares no choice field",
            )
            for version, document in ((1, BASE), (2, BASE_2))
        ),
        (
            _document("c" * 64, version=4, weeks_looking_not_asked="impute"),
            "must be one of",
        ),
        (
            _document("c" * 64, version=4, zero_rent_in_rented_tenure="keep_zero"),
            r"version 4 declares no choice field\(s\) \['zero_rent",
        ),
    ],
)
def test_the_weeks_choice_is_closed_and_requires_version_4(document, message):
    with pytest.raises(ValueError, match=message):
        parse_donor_profile(_canonical(document))


def test_version_4_is_version_2_plus_the_two_job_search_concepts(tmp_path):
    path = tmp_path / "donor.h5"
    pin = _write(path, _job_tables())
    version2, version4 = (
        read_populace_us_donor(
            path, **pin, profile=_profile(pin["sha256"], version=version)
        )
        for version in (2, 4)
    )
    person = version4.tables["person"]
    assert [c for c in person if c not in JOB_CONCEPTS] == list(
        version2.tables["person"]
    )
    pd.testing.assert_frame_equal(
        person.drop(columns=JOB_CONCEPTS), version2.tables["person"]
    )
    pd.testing.assert_frame_equal(
        version4.tables["household"], version2.tables["household"]
    )
    assert person["weeks_looking_for_work"].tolist() == [0, 0, 7, 52, 0, 1]
    assert person["weeks_looking_for_work"].dtype == np.int64
    assert person["labour_force_status"].tolist() == [PEMLR[c] for c in STATUSES]
    assert person["labour_force_status"].dtype == person["sex"].dtype
    assert validate_concept_tables(version4.tables) == ()
    declared = {"version", "document_sha256", "choices"}
    record2, record4 = version2.donor_profile, version4.donor_profile
    assert set(record4) == set(record2) | set(JOB_CONCEPTS)
    for key in set(record2) - declared:
        assert record4[key] == record2[key], key
    assert not set(JOB_CONCEPTS) & set(record2)
    assert record4["choices"] == {**CHOICES, **SCHOOL_CHOICES, **WEEKS_CHOICES}


@pytest.mark.parametrize(("code", "status"), PEMLR.items())
def test_each_pemlr_code_reads_as_its_status(tmp_path, code, status):
    tables = _job_tables(statuses=[code, 1, 1, 1, 1, 1])
    donor = _read(tmp_path, tables=tables, version=4)
    assert donor.tables["person"]["labour_force_status"].tolist() == [
        status,
        *["employed"] * 5,
    ]


def test_every_whole_week_from_0_to_52_is_carried_and_minus_1_reads_zero():
    codes = np.arange(-1, 53)
    person = pd.DataFrame({"LKWEEKS": codes, "PEMLR": 1, "HRSWK": 40})
    values, _ = transport_module._job_search(person, None, WEEKS_CHOICES)
    assert values["weeks_looking_for_work"].tolist() == [0, *range(53)]


@pytest.mark.parametrize("dtype", ["int64", "int8", "float64", "Int64", "Float32"])
def test_job_search_codes_read_the_same_from_any_real_storage(dtype):
    person = pd.DataFrame({"LKWEEKS": WEEKS, "PEMLR": STATUSES, "HRSWK": HOURS})
    expected, record = transport_module._job_search(person, None, WEEKS_CHOICES)
    values, again = transport_module._job_search(
        person.astype(dtype), None, WEEKS_CHOICES
    )
    assert again == record
    for name in JOB_CONCEPTS:
        assert values[name].tolist() == expected[name].tolist()
        assert values[name].dtype == expected[name].dtype


@pytest.mark.parametrize(
    ("weeks", "not_asked", "zero"),
    [
        (WEEKS, {"2023": 1, "2024": 1}, {"2023": 1, "2024": 0}),
        # Only -1, then only 0: either one is enough. The last is how the real
        # donor looks: no -1, and a 0 that can mean either.
        ([3, -1, 7, 52, 9, 1], {"2023": 1, "2024": 0}, {"2023": 0, "2024": 0}),
        ([3, 4, 7, 51, 0, 1], {"2023": 0, "2024": 0}, {"2023": 0, "2024": 1}),
    ],
)
def test_refuse_refuses_any_minus_1_or_0_and_says_why(tmp_path, weeks, not_asked, zero):
    with pytest.raises(ValueError) as refusal:
        _read(
            tmp_path,
            tables=_job_tables(weeks=weeks),
            version=4,
            weeks_looking_not_asked="refuse",
        )
    assert str(refusal.value) == (
        f"Donor LKWEEKS is -1 (not asked) for persons by source year {not_asked} "
        f"and 0 for persons by source year {zero}, which this donor profile "
        "refuses: the survey asks only people who worked part of the year, and "
        "the column cannot tell a 0 that means no weeks from a 0 that means not "
        "asked."
    )


def test_refuse_accepts_a_donor_where_everyone_looked(tmp_path):
    tables = _job_tables(weeks=[3, 4, 7, 52, 9, 1])
    refuse = _read(tmp_path, tables=tables, version=4, weeks_looking_not_asked="refuse")
    read_zero = _read(tmp_path, tables=tables, version=4)
    pd.testing.assert_frame_equal(refuse.tables["person"], read_zero.tables["person"])


@pytest.mark.parametrize("choice", WEEKS_OFFERED["weeks_looking_not_asked"])
@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("LKWEEKS", np.nan, "1 blank values"),
        ("LKWEEKS", -2, "codes outside"),
        ("LKWEEKS", -0.5, "codes outside"),
        ("LKWEEKS", 53, "codes outside"),
        ("LKWEEKS", 1.5, "codes outside"),
        ("LKWEEKS", np.inf, "codes outside"),
        ("PEMLR", np.nan, "1 blank values"),
        ("PEMLR", -1, "codes outside"),
        ("PEMLR", 8, "codes outside"),
        ("PEMLR", 1.5, "codes outside"),
    ],
)
def test_version_4_refuses_a_bad_raw_code(tmp_path, column, value, match, choice):
    # No -1 or 0 weeks, so only the planted value can refuse.
    tables = _job_tables(weeks=[3, 4, 7, 52, 9, 1])
    codes = tables["person"][column].astype("float64")
    codes.iloc[0] = value
    tables["person"][column] = codes
    with pytest.raises(ValueError, match=rf"Donor {column} .*{match}"):
        _read(tmp_path, tables=tables, version=4, weeks_looking_not_asked=choice)


@pytest.mark.parametrize("column", ["LKWEEKS", "PEMLR"])
def test_a_missing_job_search_column_refuses_version_4_only(tmp_path, column):
    tables = _job_tables()
    del tables["person"][column]
    # The unread weeks_unemployed never stands in for the raw answer.
    tables["person"]["weeks_unemployed"] = 3.0
    with pytest.raises(
        ValueError, match=rf"needs donor columns \['person\.{column}'\]"
    ):
        _read(tmp_path, tables=tables, version=4)
    older = {1: {}, 2: {}, 3: {"zero_rent_in_rented_tenure": "keep_zero"}}
    for version, choices in older.items():
        donor = _read(tmp_path, tables=tables, version=version, **choices)
        assert donor.donor_profile["version"] == version


ZERO_HOURS = "positive_with_zero_usual_hours_by_source_year"
UNUSABLE_HOURS = "unusable_usual_hours_by_source_year"


@pytest.mark.parametrize("choice", WEEKS_OFFERED["weeks_looking_not_asked"])
@pytest.mark.parametrize("value", [np.nan, -1, -0.5, 0.5, 100, 1e300, np.inf])
def test_a_blank_or_odd_usual_hours_value_is_counted_and_never_refused(
    tmp_path, value, choice
):
    # Every person has positive weeks and zero hours, so each odd value must
    # leave that count as well as join its own.
    tables = _job_tables(weeks=[3, 4, 7, 52, 9, 1], hours=[0.0] * 6)
    plain = _read(tmp_path, tables=tables, version=4, weeks_looking_not_asked=choice)
    tables["person"]["HRSWK"] = [value, 0.0, 0.0, value, value, 99.0]
    odd = _read(tmp_path, tables=tables, version=4, weeks_looking_not_asked=choice)
    pd.testing.assert_frame_equal(odd.tables["person"], plain.tables["person"])
    before, after = (
        donor.donor_profile["weeks_looking_for_work"] for donor in (plain, odd)
    )
    assert before[ZERO_HOURS] == {"2023": 3, "2024": 3}
    assert before[UNUSABLE_HOURS] == {"2023": 0, "2024": 0}
    assert after == {
        **before,
        ZERO_HOURS: {"2023": 2, "2024": 0},
        UNUSABLE_HOURS: {"2023": 1, "2024": 2},
    }


@pytest.mark.parametrize(
    ("hours", "zero", "unusable"),
    [
        (pd.array([0, None, 99, 100], dtype="Int64"), 1, 2),
        (pd.array([0.0, None, 98.5, 99.0], dtype="Float32"), 1, 2),
        (np.array([0, 1, 99, 200], dtype="uint8"), 1, 1),
        (np.array([0, 0.5, np.nan, 99], dtype="float16"), 1, 2),
        # Text, booleans and objects are not survey codes, whatever they spell.
        (["0", "0", "40", ""], 0, 4),
        ([False, False, True, True], 0, 4),
        (np.array([0, 0, None, "x"], dtype=object), 0, 4),
    ],
)
def test_usual_hours_in_any_storage_only_move_their_counts(hours, zero, unusable):
    person = pd.DataFrame({"LKWEEKS": 5, "PEMLR": 1, "HRSWK": hours})
    _, record = transport_module._job_search(person, None, WEEKS_CHOICES)
    weeks = record["weeks_looking_for_work"]
    assert weeks[ZERO_HOURS] == {"unrecorded": zero}
    assert weeks[UNUSABLE_HOURS] == {"unrecorded": unusable}


def test_unusable_hours_count_whatever_the_weeks_and_zero_hours_do_not():
    person = pd.DataFrame(
        {
            "LKWEEKS": [-1, 0, 5, -1, 0, 5],
            "PEMLR": 1,
            "HRSWK": [np.nan, 100, -1, 0, 0, 0],
        }
    )
    _, record = transport_module._job_search(person, None, WEEKS_CHOICES)
    weeks = record["weeks_looking_for_work"]
    assert weeks[UNUSABLE_HOURS] == {"unrecorded": 3}
    assert weeks[ZERO_HOURS] == {"unrecorded": 1}


def test_without_usual_hours_the_counts_say_not_measured(tmp_path):
    tables = _job_tables()
    full = _read(tmp_path, tables=tables, version=4)
    del tables["person"]["HRSWK"]
    donor = _read(tmp_path, tables=tables, version=4)
    pd.testing.assert_frame_equal(donor.tables["person"], full.tables["person"])
    assert donor.donor_profile["weeks_looking_for_work"] == {
        **full.donor_profile["weeks_looking_for_work"],
        ZERO_HOURS: "not_measured",
        UNUSABLE_HOURS: "not_measured",
    }


def test_version_4_counts_job_search_codes_by_source_year(tmp_path):
    record = _read(tmp_path, tables=_job_tables(), version=4).donor_profile
    assert record["weeks_looking_for_work"] == {
        "source_column": "LKWEEKS",
        "not_asked_by_source_year": {"2023": 1, "2024": 1},
        "zero_by_source_year": {"2023": 1, "2024": 0},
        "positive_by_source_year": {"2023": 1, "2024": 2},
        "usual_hours_column": "HRSWK",
        "positive_with_zero_usual_hours_by_source_year": {"2023": 0, "2024": 2},
        "unusable_usual_hours_by_source_year": {"2023": 0, "2024": 0},
    }
    assert record["labour_force_status"] == {
        "source_column": "PEMLR",
        "by_source_year": {
            "employed": {"2023": 2, "2024": 0},
            "unemployed": {"2023": 1, "2024": 1},
            "retired": {"2023": 0, "2024": 1},
            "disabled": {"2023": 0, "2024": 1},
            "other_inactive": {"2023": 0, "2024": 0},
            "not_classified": {"2023": 0, "2024": 0},
        },
    }


def test_a_donor_without_source_years_counts_under_unrecorded():
    person = pd.DataFrame({"LKWEEKS": WEEKS, "PEMLR": STATUSES, "HRSWK": HOURS})
    _, record = transport_module._job_search(person, None, WEEKS_CHOICES)
    assert record["weeks_looking_for_work"]["positive_by_source_year"] == {
        "unrecorded": 3
    }


def test_job_search_follows_decoded_person_rows_not_raw_rows():
    """Persons reach the attach step in reverse order."""
    households, units, persons = _three_households()
    persons["age"] = [17, 30, 9]
    persons["A_HSCOL"] = [1, 2, 0]
    persons["LKWEEKS"] = [5, -1, 9]
    persons["PEMLR"] = [3, 1, 0]
    persons["HRSWK"] = [10, 40, 0]
    tables, _ = _stage(
        households, units, persons, _profile("f" * 64, version=4), [2, 0, 1]
    )
    person = tables["person"]
    assert person["person_id"].tolist() == [3, 2, 1]
    assert person["weeks_looking_for_work"].tolist() == [9, 0, 5]
    assert person["labour_force_status"].tolist() == [
        "not_classified",
        "employed",
        "unemployed",
    ]


def _add_clones(tables):
    """Copy every household as the other donor half, sharing its lineage.

    A clone keeps its source person's raw survey answers. The columns the US
    build imputes on that half, benefits among them, differ on every clone.
    """
    person, household = tables["person"], tables["household"]
    half = {"asec": "puf_tax_detail", "puf_tax_detail": "asec"}
    persons, households = person.copy(), household.copy()
    persons["person_id"] = person["person_id"] + 1000
    persons["person_household_id"] += 1000
    persons["person_spm_unit_id"] += 1000
    persons["person_support_channel"] = person["person_support_channel"].map(half)
    for column in US_BENEFITS:
        person[column] = 0.0
        persons[column] = np.arange(1.0, len(person) + 1)
    households["household_id"] += 1000
    households["household_support_channel"] = household[
        "household_support_channel"
    ].map(half)
    units = tables["spm_unit"].copy()
    units["spm_unit_id"] += 1000
    tables["person"] = pd.concat([person, persons], ignore_index=True)
    tables["household"] = pd.concat([household, households], ignore_index=True)
    tables["spm_unit"] = pd.concat([tables["spm_unit"], units], ignore_index=True)


#: US benefit columns the donor can carry, raw and derived, with the imputed
#: ``weeks_unemployed``.
US_BENEFITS = (
    "weeks_unemployed",
    "unemployment_compensation",
    "UC_VAL",
    "UC_YN",
    "SS_VAL",
    "SSI_VAL",
    "PAW_VAL",
    "VET_VAL",
    "WC_VAL",
    "DIS_VAL1",
    "SPM_SNAPSUB",
    "social_security_retirement",
    "social_security_disability",
    "ssi_reported",
    "tanf_reported",
    "veterans_benefits",
    "workers_compensation",
)


def test_every_copy_of_a_source_person_gets_the_same_two_values(tmp_path):
    tables = _job_tables()
    _add_clones(tables)
    donor = _read(tmp_path, tables=tables, version=4)
    person = donor.tables["person"]
    copies = person.assign(
        source=donor.source_person_ids,
        half=tables["person"]
        .set_index("person_id")["person_support_channel"]
        .loc[person["person_id"]]
        .to_numpy(),
    ).groupby("source")
    assert len(copies) == 6
    assert (copies["half"].nunique() == 2).all()
    for column in JOB_CONCEPTS:
        assert (copies[column].nunique() == 1).all(), column
        # Not a constant column: the values do vary between source persons.
        assert person[column].nunique() > 1


@pytest.mark.parametrize("benefit", US_BENEFITS)
def test_no_us_benefit_column_changes_a_job_search_concept(tmp_path, benefit):
    plain = _job_tables()
    changed = _job_tables()
    changed["person"][benefit] = [900.0, 0.0, 30.0, 0.0, 12.0, 52.0]
    before = _read(tmp_path, tables=plain, version=4)
    after = _read(tmp_path, tables=changed, version=4)
    for column in JOB_CONCEPTS:
        assert _by_id(after, column) == _by_id(before, column)
        assert after.donor_profile[column] == before.donor_profile[column]


def test_the_job_search_staging_opens_only_its_three_raw_columns():
    class Spy:
        def __init__(self, table):
            self.table, self.read = table, set()

        def __contains__(self, column):
            return column in self.table

        def __getitem__(self, column):
            self.read.add(column)
            return self.table[column]

    spy = Spy(_job_tables()["person"])
    transport_module._job_search(spy, None, WEEKS_CHOICES)
    assert spy.read == {"LKWEEKS", "PEMLR", "HRSWK"}


@PROPERTY
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from([2022, 2023, 2024]),
            st.integers(-1, 52),
            st.integers(0, 7),
            st.integers(-2, 101),
        ),
        min_size=1,
        max_size=30,
    )
)
def test_job_search_staging_and_counts_match_the_oracle(rows):
    person = pd.DataFrame(rows, columns=["source_year", "LKWEEKS", "PEMLR", "HRSWK"])
    years = transport_module._source_years(person)
    values, record = transport_module._job_search(person, years, WEEKS_CHOICES)
    assert values["weeks_looking_for_work"].tolist() == [
        max(w, 0) for _, w, _, _ in rows
    ]
    assert values["labour_force_status"].tolist() == [PEMLR[c] for _, _, c, _ in rows]

    def count(test):
        return {
            str(year): sum(row[0] == year and test(row) for row in rows)
            for year in sorted({row[0] for row in rows})
        }

    weeks = record["weeks_looking_for_work"]
    assert weeks["not_asked_by_source_year"] == count(lambda r: r[1] == -1)
    assert weeks["zero_by_source_year"] == count(lambda r: r[1] == 0)
    assert weeks["positive_by_source_year"] == count(lambda r: r[1] > 0)
    assert weeks["positive_with_zero_usual_hours_by_source_year"] == count(
        lambda r: r[1] > 0 and r[3] == 0
    )
    assert weeks["unusable_usual_hours_by_source_year"] == count(
        lambda r: not 0 <= r[3] <= 99
    )
    assert record["labour_force_status"]["by_source_year"] == {
        status: count(lambda r, status=status: PEMLR[r[2]] == status)
        for status in LABOUR_FORCE_STATUS_DOMAIN
    }
