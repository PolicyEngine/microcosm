"""Tests split from packages/microcosm-build/tests/test_us_spm_universe_source.py."""

# ruff: noqa: F403, F405
from decimal import Decimal
from types import SimpleNamespace

from microcosm.build.us_runtime.asec_household_type import (
    ASEC_GROUP_QUARTERS_KINDS,
    ASEC_HOUSING_UNIT_KINDS,
)
from test_support.microcosm_build.us_spm_universe_source import *


def test_acs_housing_unit_is_included():
    statuses = _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": ACS_HOUSING_UNIT_KIND},
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": ACS_HOUSING_UNIT_KIND},
        ]
    )
    assert statuses == {1: INCLUDED}


@pytest.mark.parametrize("kind", ACS_GROUP_QUARTERS_KINDS)
def test_acs_group_quarters_are_outside_for_each_code(kind):
    statuses = _classify([{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": kind}])
    assert statuses == {1: OUTSIDE}


def test_asec_records_are_included():
    """The ASEC sample frame equals the CPS SPM universe.

    This ruling covers the whole spine. HRHTYPE is validated separately
    when present and does not decide inclusion.
    """
    statuses = _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
            {"hid": 1, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 12},
            {"hid": 2, "unit": 3, "chan": _ASEC_CHANNEL, "spm_id": 13},
        ]
    )
    assert statuses == {1: INCLUDED, 2: INCLUDED, 3: INCLUDED}


def test_a_zero_adult_housing_unit_is_included():
    """The anti-inference test.

    A housing unit whose only members are children is a household-unit data
    defect, not an out-of-universe record. Marking it ``OUTSIDE`` would hide
    the defect and make the universe move whenever the role column moved. Only
    the record type decides: the identical composition under ``TYPEHUGQ`` 2 is
    ``OUTSIDE``, and it is the record type that moved it.
    """
    children = [
        {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": ACS_HOUSING_UNIT_KIND},
        {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": ACS_HOUSING_UNIT_KIND},
    ]
    ages = {"age": [3, 7], "is_spm_independent_minor_role": [False, False]}
    assert _classify(children, person_extra_columns=ages) == {1: INCLUDED}

    group_quarters = [dict(spec, kind=2) for spec in children[:1]]
    assert _classify(group_quarters, person_extra_columns={"age": [3]}) == {1: OUTSIDE}


def test_the_declaration_is_invariant_to_age_and_role():
    """Composition cannot move the answer, in either direction."""
    persons = [
        {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": ACS_HOUSING_UNIT_KIND},
        {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 2},
    ]
    children = _classify(
        persons,
        person_extra_columns={
            "age": [2, 3],
            "is_spm_independent_minor_role": [False, False],
        },
    )
    adults = _classify(
        persons,
        person_extra_columns={
            "age": [44, 51],
            "is_spm_independent_minor_role": [True, True],
        },
    )
    assert children == adults == {1: INCLUDED, 2: OUTSIDE}


def test_a_clone_inherits_its_native_rows_status():
    """Cloning a record carries its record type, so it carries its universe."""
    statuses = _classify(
        [
            # Native group-quarters placeholder and its clone.
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": 0},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 2, "clone": 1},
            # Native housing unit and its clone.
            {"hid": 3, "unit": 3, "chan": _ACS_CHANNEL, "kind": 1, "clone": 0},
            {"hid": 4, "unit": 4, "chan": _ACS_CHANNEL, "kind": 1, "clone": 1},
        ]
    )
    assert statuses == {1: OUTSIDE, 2: OUTSIDE, 3: INCLUDED, 4: INCLUDED}


def test_a_pooled_frame_declares_each_arm_from_its_own_rule():
    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 3},
            {"hid": 3, "unit": 3, "chan": _ASEC_CHANNEL, "spm_id": 31},
        ]
    )
    result = classify_spm_universe(
        household=household, person=person, unit_ids=unit_ids
    )
    assert result.status.tolist() == [INCLUDED, OUTSIDE, INCLUDED]
    assert result.household_kind.name == "TYPEHUGQ"
    assert result.provenance["households_by_arm"] == {ACS_ARM: 2, ASEC_ARM: 1}
    assert result.provenance["households_by_acs_record_type"] == {1: 1, 3: 1}
    assert result.provenance["acs_group_quarters_households"] == 1
    assert result.provenance["units_included"] == 2
    assert result.provenance["units_outside"] == 1
    assert result.provenance["units_unresolved"] == 0


@pytest.mark.parametrize("dtype", ["Int64", "object", "int64[pyarrow]"])
def test_interleaved_arms_keep_acs_evidence_at_household_positions(dtype):
    if dtype == "int64[pyarrow]":
        pytest.importorskip("pyarrow")
    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL},
            {"hid": 3, "unit": 3, "chan": _ASEC_CHANNEL, "spm_id": 31},
            {"hid": 4, "unit": 4, "chan": _ACS_CHANNEL},
        ]
    )
    index = pd.Index(["b", "a", "a", "b"], name="row")
    household.index = index
    household["TYPEHUGQ"] = pd.array([pd.NA, 3, pd.NA, 1], dtype=dtype)

    result = classify_spm_universe(
        household=household, person=person, unit_ids=unit_ids
    )
    pd.testing.assert_series_equal(
        result.household_kind,
        pd.Series([np.nan, 3.0, np.nan, 1.0], index=index, name="TYPEHUGQ"),
    )
    assert result.provenance["households_by_acs_record_type"] == {3: 1, 1: 1}
    assert result.status.tolist() == [INCLUDED, OUTSIDE, INCLUDED, INCLUDED]


@pytest.mark.parametrize(
    "dtype", ["int64", "float64", "Int64", "Float64", "int64[pyarrow]", "object"]
)
def test_accepts_real_number_typehugq_storage(dtype):
    if dtype.endswith("[pyarrow]"):
        pytest.importorskip("pyarrow")
    rows = [{"hid": i, "unit": i, "chan": _ACS_CHANNEL} for i in (1, 2, 3)]
    codes = [2, np.int64(3), 1]
    expected = [OUTSIDE, OUTSIDE, INCLUDED]
    # Plain int64 cannot hold null padding for the ASEC arm.
    if dtype != "int64":
        rows.append({"hid": 4, "unit": 4, "chan": _ASEC_CHANNEL, "spm_id": 41})
        codes.append(None)
        expected.append(INCLUDED)
    household, person, unit_ids = _tables(rows)
    household["TYPEHUGQ"] = pd.Series(codes, dtype=dtype)

    result = classify_spm_universe(
        household=household, person=person, unit_ids=unit_ids
    )
    assert result.status.tolist() == expected


def test_the_support_channel_column_is_read_when_no_spine_tag_is_present():
    statuses = _classify(
        [
            {"hid": 1, "unit": 1, "chan": "acs", "kind": 1},
            {"hid": 2, "unit": 2, "chan": "asec", "spm_id": 21},
        ],
        channel_column=HOUSEHOLD_SUPPORT_CHANNEL_COLUMN,
    )
    assert statuses == {1: INCLUDED, 2: INCLUDED}


def test_the_spine_tag_takes_precedence_over_the_support_channel():
    """A PUF clone's support channel names its operator role, not its spine."""
    statuses = _classify(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
        household_extra={1: {HOUSEHOLD_SUPPORT_CHANNEL_COLUMN: "puf_tax_detail"}},
    )
    assert statuses == {1: INCLUDED}


def test_an_explicit_channel_column_overrides_the_default_order():
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2}],
        household_extra={1: {"operator_channel": _ACS_CHANNEL}},
    )
    result = classify_spm_universe(
        household=household.drop(columns=[HOUSEHOLD_SPINE_COLUMN]).assign(
            **{HOUSEHOLD_SUPPORT_CHANNEL_COLUMN: "puf_tax_detail"}
        ),
        person=person,
        unit_ids=unit_ids,
        channel_column="operator_channel",
    )
    assert result.status.tolist() == [OUTSIDE]
    assert result.provenance["channel_source"] == "operator_channel"


@pytest.mark.parametrize(
    ("channel_column", "declared_channel", "reason"),
    [
        ("operator_channel", None, "no requested channel column"),
        (HOUSEHOLD_SPINE_COLUMN, _ACS_CHANNEL, "mutually exclusive"),
    ],
)
def test_refuses_a_bad_explicit_channel_column(
    channel_column, declared_channel, reason
):
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}]
    )
    with pytest.raises(
        ValueError, match=rf"^SPM_UNIVERSE_UNDECLARED_SPINE: .*{reason}"
    ):
        classify_spm_universe(
            household=household,
            person=person,
            unit_ids=unit_ids,
            channel_column=channel_column,
            declared_channel=declared_channel,
        )


def test_an_untagged_table_accepts_an_explicit_caller_declaration():
    household = pd.DataFrame(
        {"household_id": [1], ACS_HOUSEHOLD_KIND_COLUMN: [2]},
    )
    person = pd.DataFrame(
        {"person_id": [1], "person_household_id": [1], "person_spm_unit_id": [1]}
    )
    result = classify_spm_universe(
        household=household,
        person=person,
        unit_ids=np.asarray([1]),
        declared_channel=_ACS_CHANNEL,
    )
    assert result.status.tolist() == [OUTSIDE]
    assert result.provenance["channel_source"] == f"declared:{_ACS_CHANNEL}"


def test_the_status_is_stored_as_the_enum_member_name():
    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 2},
        ]
    )
    status = classify_spm_universe(
        household=household, person=person, unit_ids=unit_ids
    ).status
    assert status.dtype == np.dtype(object)
    assert status.tolist() == ["INCLUDED", "OUTSIDE"]
    # Negative controls: not the integer index, not repr(), not the label.
    assert 2 not in set(status.tolist())
    assert "SPMUniverseStatus.OUTSIDE" not in set(status.tolist())
    assert not any(" " in value for value in status.tolist())
    # UNRESOLVED is the engine's absence sentinel; a producer never emits it.
    assert UNRESOLVED not in set(status.tolist())


def test_refuses_a_preexisting_declaration():
    frame = _frame([{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}])
    declared = attach_spm_universe_status(frame).frame
    with _refuses("SPM_UNIVERSE_COLUMN_EXISTS"):
        attach_spm_universe_status(declared)


def test_refuses_a_declaration_already_on_another_entity_table():
    frame = _frame(
        [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
        person_extra_columns={UNIVERSE_INPUT: [INCLUDED]},
    )
    with _refuses("SPM_UNIVERSE_COLUMN_EXISTS"):
        attach_spm_universe_status(frame)


def test_refuses_a_channel_with_no_universe_ruling():
    with _refuses("SPM_UNIVERSE_UNDECLARED_SPINE"):
        _classify([{"hid": 1, "unit": 1, "chan": "puf_tax_detail", "kind": 1}])


def test_refuses_a_frame_with_no_provenance_tag_and_no_declaration():
    household = pd.DataFrame({"household_id": [1], ACS_HOUSEHOLD_KIND_COLUMN: [1]})
    person = pd.DataFrame(
        {"person_id": [1], "person_household_id": [1], "person_spm_unit_id": [1]}
    )
    with _refuses("SPM_UNIVERSE_UNDECLARED_SPINE"):
        classify_spm_universe(
            household=household, person=person, unit_ids=np.asarray([1])
        )


def test_refuses_a_caller_declaration_over_a_tagged_frame():
    with _refuses("SPM_UNIVERSE_UNDECLARED_SPINE"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
            declared_channel=_ASEC_CHANNEL,
        )


@pytest.mark.parametrize("kind", [4, 0, -1, None, float("nan"), "junk"])
def test_refuses_an_unknown_acs_record_type(kind):
    with _refuses("SPM_UNIVERSE_UNKNOWN_HOUSEHOLD_KIND"):
        _classify([{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": kind}])


def test_refuses_an_acs_record_type_on_a_non_acs_row():
    """``TYPEHUGQ == 1`` means "ACS housing unit", never "not group quarters"."""
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "kind": 1, "spm_id": 11}]
        )


@pytest.mark.parametrize("with_hrhtype", [False, True])
@pytest.mark.parametrize("kind", ["junk", ACS_HOUSING_UNIT_KIND, "", 0])
def test_refuses_non_null_typehugq_on_asec_households(kind, with_hrhtype):
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "kind": kind, "spm_id": 11}],
            household_extra={1: {"HRHTYPE": 9}} if with_hrhtype else None,
        )


@pytest.mark.parametrize("with_hrhtype", [False, True])
@pytest.mark.parametrize("kind", [None, np.nan, pd.NA])
def test_accepts_null_typehugq_on_asec_households(kind, with_hrhtype):
    assert _classify(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "kind": kind, "spm_id": 11}],
        household_extra={1: {"HRHTYPE": 9}} if with_hrhtype else None,
    ) == {1: INCLUDED}


def _classify_asec_with_datetime_typehugq(value):
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}]
    )
    household[ACS_HOUSEHOLD_KIND_COLUMN] = pd.Series([value], dtype="datetime64[ns]")
    return classify_spm_universe(household=household, person=person, unit_ids=unit_ids)


def test_asec_nat_typehugq_is_missing_from_acs_evidence():
    result = _classify_asec_with_datetime_typehugq(pd.NaT)
    assert result.status.tolist() == [INCLUDED]
    assert pd.isna(result.household_kind.iloc[0])
    assert result.provenance["households_by_acs_record_type"] == {}


def test_refuses_non_null_datetime_typehugq_on_asec_households():
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify_asec_with_datetime_typehugq(pd.Timestamp("2024-01-01"))


@pytest.mark.parametrize(
    ("dtype", "value"),
    [
        ("complex128", 2 + 7j),
        ("object", pd.Timestamp(2)),
        ("object", pd.Timedelta(2, unit="ns")),
        ("object", np.timedelta64(2, "ns")),
        ("object", complex(2, 0)),
        ("object", Decimal(2)),
        ("object", "1"),
        ("object", True),
        ("object", np.bool_(True)),
        ("boolean", True),
        ("string", "1"),
        ("category", 2),
        ("category", pd.Timestamp(2)),
        ("period[D]", pd.Period(ordinal=2, freq="D")),
        ("interval", pd.Interval(1, 2)),
        ("datetime64[ns]", 2),
        ("datetime64[ns, UTC]", 2),
        ("timedelta64[ns]", 2),
        ("timestamp[ns][pyarrow]", 2),
        ("duration[ns][pyarrow]", 2),
        ("date32[pyarrow]", 2),
        ("time64[ns][pyarrow]", 2),
        ("decimal[pyarrow]", Decimal(2)),
        ("string[pyarrow]", "1"),
    ],
)
def test_refuses_invalid_typehugq_storage_on_acs_rows_of_a_mixed_frame(dtype, value):
    if dtype.endswith("[pyarrow]"):
        pa = pytest.importorskip("pyarrow")
        if dtype == "decimal[pyarrow]":
            dtype = pd.ArrowDtype(pa.decimal128(4, 2))
        elif dtype == "string[pyarrow]":
            dtype = pd.ArrowDtype(pa.string())
    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL},
            {"hid": 2, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 11},
        ]
    )
    # The complex ASEC value is missing even though its real part is 1.
    padding = complex(1, np.nan) if dtype == "complex128" else None
    codes = pd.Series([value, padding], dtype=dtype)
    household["TYPEHUGQ"] = codes
    with _refuses("SPM_UNIVERSE_UNKNOWN_HOUSEHOLD_KIND") as exc:
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)
    storage = (
        f"type {type(value).__name__}" if dtype == "object" else f"dtype {codes.dtype}"
    )
    assert storage in str(exc.value)
    assert repr(codes.iloc[0]) not in str(exc.value)


def test_refuses_off_arm_typehugq_before_checking_acs_values():
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": "junk"},
                {"hid": 2, "unit": 2, "chan": _ASEC_CHANNEL, "kind": 1, "spm_id": 11},
            ]
        )


def test_refuses_a_household_resolving_to_more_than_one_kind():
    household = pd.DataFrame(
        {
            "household_id": [1, 1],
            HOUSEHOLD_SPINE_COLUMN: [_ACS_CHANNEL, _ACS_CHANNEL],
            ACS_HOUSEHOLD_KIND_COLUMN: [1, 2],
        }
    )
    person = pd.DataFrame(
        {"person_id": [1], "person_household_id": [1], "person_spm_unit_id": [1]}
    )
    with _refuses("SPM_UNIVERSE_MIXED_HOUSEHOLD"):
        classify_spm_universe(
            household=household, person=person, unit_ids=np.asarray([1])
        )


def test_refuses_a_group_quarters_placeholder_with_two_native_persons():
    with _refuses("SPM_UNIVERSE_GQ_MULTI_PERSON"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": 0},
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": 0},
            ]
        )


def test_a_group_quarters_placeholder_with_a_clone_is_accepted():
    """Negative control for the refusal above: clones are expected."""
    statuses = _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": 0},
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": 1},
        ]
    )
    assert statuses == {1: OUTSIDE}


def test_refuses_a_member_of_no_declared_unit():
    with _refuses("SPM_UNIVERSE_ORPHAN_MEMBER"):
        household, person, _ = _tables(
            [{"hid": 1, "unit": 7, "chan": _ACS_CHANNEL, "kind": 1}]
        )
        classify_spm_universe(
            household=household, person=person, unit_ids=np.asarray([1])
        )


def test_refuses_a_member_of_no_declared_household():
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}]
    )
    person["person_household_id"] = [9]
    with _refuses("SPM_UNIVERSE_ORPHAN_MEMBER"):
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)


@pytest.mark.parametrize("order", [[0, 1], [1, 0]], ids=["asec-first", "acs-first"])
def test_refuses_missing_household_ids_in_either_arm_order(order):
    household = pd.DataFrame(
        {
            "household_id": [np.nan, np.nan],
            HOUSEHOLD_SPINE_COLUMN: [_ASEC_CHANNEL, _ACS_CHANNEL],
            "HRHTYPE": [9, np.nan],
            "TYPEHUGQ": [np.nan, 2],
        }
    )
    person = pd.DataFrame(
        {"person_household_id": [np.nan], "person_spm_unit_id": [1], "SPM_ID": [11]}
    )
    with _refuses("SPM_UNIVERSE_MISSING_HOUSEHOLD_ID"):
        classify_spm_universe(
            household=household.iloc[order], person=person, unit_ids=np.asarray([1])
        )


def test_refuses_a_missing_household_id_even_without_members():
    with _refuses("SPM_UNIVERSE_MISSING_HOUSEHOLD_ID"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            extra_household_rows=[
                {"household_id": np.nan, HOUSEHOLD_SPINE_COLUMN: _ASEC_CHANNEL}
            ],
        )


def test_refuses_a_missing_household_membership_id():
    with _refuses("SPM_UNIVERSE_MISSING_HOUSEHOLD_ID"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
            person_extra_columns={"person_household_id": [np.nan]},
        )


@pytest.mark.parametrize("table", ["household", "person"])
@pytest.mark.parametrize("storage", ["unmasked", "arrow", "masked"])
def test_refuses_missing_household_ids_in_nullable_storage(table, storage):
    if storage == "unmasked":
        ids = pd.arrays.FloatingArray(np.array([1.0, np.nan]), np.array([False, False]))
    elif storage == "arrow":
        pa = pytest.importorskip("pyarrow")
        ids = pd.arrays.ArrowExtensionArray(pa.array([1.0, np.nan]))
    else:
        ids = pd.array([1.0, pd.NA], dtype="Float64")
    assert ids.isna().tolist() == [False, storage == "masked"]

    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
            {"hid": 2, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 12},
        ]
    )
    household["HRHTYPE"] = [1, 9]
    if table == "household":
        household["household_id"] = ids
        # No person references the missing id, so a lookup alone would miss it.
        person = person.iloc[:1]
        unit_ids = unit_ids[:1]
    else:
        person["person_household_id"] = ids
    with _refuses("SPM_UNIVERSE_MISSING_HOUSEHOLD_ID") as exc:
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)
    assert f"{table} table" in str(exc.value)


def test_missing_household_ids_refuse_before_conflicting_hrhtype():
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
        extra_household_rows=[
            {"household_id": 2, HOUSEHOLD_SPINE_COLUMN: _ASEC_CHANNEL}
        ],
    )
    household["household_id"] = [np.nan, np.nan]
    household["HRHTYPE"] = [9, 10]
    with _refuses("SPM_UNIVERSE_MISSING_HOUSEHOLD_ID"):
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)


@pytest.mark.parametrize(
    ("table", "column"), [("household", "hh"), ("person", "member_of")]
)
def test_attach_refuses_missing_household_ids_in_schema_columns(table, column):
    # Frame construction itself rejects missing ids and fixes the column names.
    tables = {
        "household": pd.DataFrame({"hh": [1], HOUSEHOLD_SPINE_COLUMN: [_ASEC_CHANNEL]}),
        "person": pd.DataFrame({"member_of": [1], "unit": [1], "SPM_ID": [11]}),
        "spm_unit": pd.DataFrame({"uid": [1]}),
    }
    tables[table][column] = np.nan
    schema = SimpleNamespace(
        person_entity="person",
        id_column={"household": "hh", "spm_unit": "uid"}.__getitem__,
        membership_column={"household": "member_of", "spm_unit": "unit"}.__getitem__,
    )
    frame = SimpleNamespace(
        schema=schema, entities=tuple(tables), table=tables.__getitem__
    )
    with _refuses("SPM_UNIVERSE_MISSING_HOUSEHOLD_ID") as exc:
        attach_spm_universe_status(frame)
    assert f"{table} table" in str(exc.value)
    assert repr(column) in str(exc.value)


def test_refuses_a_unit_with_no_members():
    with _refuses("SPM_UNIVERSE_EMPTY_UNIT"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
            extra_unit_ids=[2],
        )


def test_refuses_a_unit_spanning_two_record_types():
    """Natively unreachable; a majority vote here would fabricate a universe."""
    with _refuses("SPM_UNIVERSE_UNIT_SPANS_KINDS"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
                {"hid": 2, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2},
            ]
        )


def test_refuses_a_unit_spanning_two_arms():
    with _refuses("SPM_UNIVERSE_UNIT_SPANS_KINDS"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
                {"hid": 2, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 21},
            ]
        )


def test_refuses_an_asec_arm_with_no_native_unit_column():
    with _refuses("SPM_UNIVERSE_DEGRADED_PARTITION"):
        _classify([{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL}])


def test_refuses_a_missing_native_unit_id_on_the_asec_arm():
    """One missing ``SPM_ID`` degrades every SPM unit in the frame."""
    with _refuses("SPM_UNIVERSE_DEGRADED_PARTITION"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
                {"hid": 2, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": np.nan},
            ]
        )


def test_refuses_an_asec_partition_that_is_not_the_native_one():
    """Two native units collapsed into one frame unit: the fallback's shape."""
    with _refuses("SPM_UNIVERSE_DEGRADED_PARTITION"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
                {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 12},
            ]
        )


def test_a_support_cloned_asec_frame_keeps_its_native_partition():
    """Each support-clone copy is its own instance of the native partition.

    ``puf_support._clone_entity_table`` deep-copies the person table and remaps
    only the id and membership columns, so clone copy 1 carries the native
    ``SPM_ID`` under new unit ids. Keying the check on ``SPM_ID`` alone read
    every support-cloned ASEC frame as degraded.
    """
    statuses = _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11, "clone": 0},
            {"hid": 1, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 12, "clone": 0},
            {"hid": 2, "unit": 3, "chan": _ASEC_CHANNEL, "spm_id": 21, "clone": 0},
            {"hid": 11, "unit": 11, "chan": _ASEC_CHANNEL, "spm_id": 11, "clone": 1},
            {"hid": 11, "unit": 12, "chan": _ASEC_CHANNEL, "spm_id": 12, "clone": 1},
            {"hid": 12, "unit": 13, "chan": _ASEC_CHANNEL, "spm_id": 21, "clone": 1},
        ]
    )
    assert statuses == dict.fromkeys((1, 2, 3, 11, 12, 13), INCLUDED)


@pytest.mark.parametrize(
    "clone_rows",
    [
        pytest.param(
            [
                {"hid": 11, "unit": 11, "chan": _ASEC_CHANNEL, "spm_id": 11},
                {"hid": 11, "unit": 11, "chan": _ASEC_CHANNEL, "spm_id": 12},
            ],
            id="two-native-units-collapsed-inside-the-clone-copy",
        ),
        pytest.param(
            [
                {"hid": 11, "unit": 11, "chan": _ASEC_CHANNEL, "spm_id": 11},
                {"hid": 11, "unit": 12, "chan": _ASEC_CHANNEL, "spm_id": 11},
            ],
            id="one-native-unit-split-inside-the-clone-copy",
        ),
    ],
)
def test_the_clone_copy_key_still_refuses_a_degraded_clone_copy(clone_rows):
    """Negative control: keying on the copy does not relax the check within it."""
    native = [
        {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11, "clone": 0},
        {"hid": 1, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 12, "clone": 0},
    ]
    with _refuses("SPM_UNIVERSE_DEGRADED_PARTITION"):
        _classify(native + [dict(row, clone=1) for row in clone_rows])


def test_a_missing_clone_index_is_refused_on_the_asec_arm():
    """A clone row that lost its index has an undecidable copy: refused."""
    with _refuses("SPM_UNIVERSE_INVALID_CLONE_INDEX"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11, "clone": 0},
                {
                    "hid": 11,
                    "unit": 11,
                    "chan": _ASEC_CHANNEL,
                    "spm_id": 11,
                    "clone": None,
                },
            ]
        )


def test_a_missing_clone_index_is_refused_in_group_quarters():
    """A lost clone index cannot make the one-person GQ check pass vacuously."""
    with _refuses("SPM_UNIVERSE_INVALID_CLONE_INDEX"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": None},
                {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2, "clone": None},
            ]
        )


def test_a_missing_clone_index_cannot_collapse_a_cross_copy_collision():
    """The gate's counterexample: two copies sharing one frame unit.

    With both indices present the rows are two native keys in one frame unit
    and the partition check refuses. Reading the missing indices as native
    would merge them into one key and accept; the module refuses first.
    """
    rows = [
        {"hid": 1, "unit": 5, "chan": _ASEC_CHANNEL, "spm_id": 11},
        {"hid": 1, "unit": 5, "chan": _ASEC_CHANNEL, "spm_id": 11},
    ]
    with _refuses("SPM_UNIVERSE_DEGRADED_PARTITION"):
        _classify([dict(rows[0], clone=1), dict(rows[1], clone=2)])
    with _refuses("SPM_UNIVERSE_INVALID_CLONE_INDEX"):
        _classify([dict(row, clone=None) for row in rows])


@pytest.mark.parametrize("bad", [-1.0, 0.5, float("inf"), float(2**63), 2**63])
def test_an_invalid_clone_index_is_refused(bad):
    with _refuses("SPM_UNIVERSE_INVALID_CLONE_INDEX"):
        _classify(
            [
                {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11, "clone": 0},
                {
                    "hid": 2,
                    "unit": 2,
                    "chan": _ASEC_CHANNEL,
                    "spm_id": 11,
                    "clone": bad,
                },
            ]
        )


@pytest.mark.parametrize(
    "missing_column",
    ["person_support_clone_index", "person_support_channel"],
)
def test_assembled_missing_support_provenance_is_refused(missing_column):
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
        person_extra_columns={
            "person_source_id": [10],
            "person_spine_source_id": [10],
            "person_support_channel": ["asec"],
        },
    )
    person = person.drop(columns=[missing_column])

    with _refuses("SPM_UNIVERSE_INVALID_CLONE_INDEX"):
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)


def test_large_assembled_clone_indices_keep_distinct_native_partitions():
    statuses = _classify(
        [
            {
                "hid": 1,
                "unit": 1,
                "chan": _ASEC_CHANNEL,
                "spm_id": 11,
                "clone": 2**62,
            },
            {
                "hid": 2,
                "unit": 2,
                "chan": _ASEC_CHANNEL,
                "spm_id": 11,
                "clone": 2**62 + 1,
            },
        ],
        person_extra_columns={
            "person_source_id": [10, 10],
            "person_spine_source_id": [10, 10],
            "person_support_channel": ["asec", "asec"],
        },
    )

    assert statuses == {1: INCLUDED, 2: INCLUDED}


def test_the_degraded_partition_check_does_not_fire_on_the_acs_arm():
    """ACS PUMS supplies no ``SPM_ID``; one unit per household is native there."""
    assert _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 1},
        ]
    ) == {1: INCLUDED, 2: INCLUDED}


@pytest.mark.parametrize("field", ASEC_RECORD_TYPE_FIELDS)
def test_refuses_an_asec_vintage_carrying_a_record_type_field(field):
    with _refuses("SPM_UNIVERSE_ASEC_RECORD_TYPE_UNREVIEWED"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            household_extra={1: {field: 1}},
        )


def test_asec_housing_and_group_quarters_codes():
    assert ASEC_HOUSING_UNIT_KINDS == tuple(range(1, 9))
    assert ASEC_GROUP_QUARTERS_KINDS == (9, 10)


@pytest.mark.parametrize("field", ["H_TYPE", "H_HHTYPE", "HUNITS", "H_LIVQRT"])
@pytest.mark.parametrize("table", ["person", "household"])
def test_hrhtype_does_not_clear_unreviewed_record_types(field, table):
    household = {"HRHTYPE": 9}
    person = {}
    if table == "household":
        household[field] = 1
    else:
        person[field] = [1]
    with _refuses("SPM_UNIVERSE_ASEC_RECORD_TYPE_UNREVIEWED"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            household_extra={1: household},
            person_extra_columns=person,
        )


def test_refuses_hrhtype_on_the_person_table():
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            person_extra_columns={"HRHTYPE": [9]},
        )


def test_refuses_all_null_person_hrhtype_on_an_acs_only_frame():
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
            person_extra_columns={"HRHTYPE": [np.nan]},
        )


@pytest.mark.parametrize("table", ["household", "person"])
@pytest.mark.parametrize(("column", "value"), [("HRHTYPE", 9), ("TYPEHUGQ", np.nan)])
def test_refuses_duplicate_household_kind_columns(table, column, value):
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}]
    )
    target = household if table == "household" else person
    target[column] = value
    target.insert(0, column, value, allow_duplicates=True)
    with _refuses("SPM_UNIVERSE_DUPLICATE_HOUSEHOLD_KIND_COLUMN") as exc:
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)
    assert f"{table} table" in str(exc.value)
    assert column in str(exc.value)


def test_refuses_duplicate_hrhtype_and_typehugq_before_applying_arm_mask():
    household, person, unit_ids = _tables(
        [{"hid": i, "unit": i, "chan": _ASEC_CHANNEL, "spm_id": i} for i in (1, 2, 3)]
    )
    household["HRHTYPE"] = 9
    household["TYPEHUGQ"] = np.nan
    household = pd.concat([household, household[["HRHTYPE", "TYPEHUGQ"]]], axis=1)
    with _refuses("SPM_UNIVERSE_DUPLICATE_HOUSEHOLD_KIND_COLUMN"):
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)


def test_refuses_duplicate_person_hrhtype_before_off_arm_typehugq():
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11, "kind": "junk"}],
        person_extra_columns={"HRHTYPE": [9]},
    )
    person.insert(0, "HRHTYPE", 9, allow_duplicates=True)
    with _refuses("SPM_UNIVERSE_DUPLICATE_HOUSEHOLD_KIND_COLUMN") as exc:
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)
    assert "person table" in str(exc.value)
    assert "HRHTYPE" in str(exc.value)


@pytest.mark.parametrize("kind", [0, 11, 9.5, np.nan, True, "9", "9.0", "9e0"])
def test_refuses_invalid_hrhtype_on_an_asec_household(kind):
    with _refuses("SPM_UNIVERSE_UNKNOWN_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            household_extra={1: {"HRHTYPE": kind}},
        )


@pytest.mark.parametrize("dtype", ["object", "float64[pyarrow]"])
def test_accepts_padded_floating_point_household_codes(dtype):
    if dtype.endswith("[pyarrow]"):
        pytest.importorskip("pyarrow")
    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL},
            {"hid": 2, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 21},
        ]
    )
    household["TYPEHUGQ"] = pd.Series([np.float64(2), None], dtype=dtype)
    household["HRHTYPE"] = pd.Series([None, np.float64(9)], dtype=dtype)
    result = classify_spm_universe(
        household=household, person=person, unit_ids=unit_ids
    )
    assert result.status.tolist() == [OUTSIDE, INCLUDED]


@pytest.mark.parametrize("column", ["TYPEHUGQ", "HRHTYPE"])
@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        Decimal(2),
        np.timedelta64(2, "ns"),
        "2",
        complex(2, 0),
        pd.Timestamp(2),
        2.5,
    ],
)
def test_refuses_invalid_second_household_code_in_object_storage(column, bad):
    acs = column == "TYPEHUGQ"
    household, person, unit_ids = _tables(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2},
            {
                "hid": 2,
                "unit": 2,
                "chan": _ACS_CHANNEL if acs else _ASEC_CHANNEL,
                "spm_id": 21,
            },
            {"hid": 3, "unit": 3, "chan": _ASEC_CHANNEL, "spm_id": 31},
        ]
    )
    household[column] = pd.Series(
        [2, bad, None] if acs else [None, 9, bad], dtype=object
    )
    with _refuses("SPM_UNIVERSE_UNKNOWN_HOUSEHOLD_KIND") as exc:
        classify_spm_universe(household=household, person=person, unit_ids=unit_ids)
    message = str(exc.value)
    assert column in message
    assert repr(bad) not in message
    if not isinstance(bad, float):
        assert f"type {type(bad).__name__}" in message
    if not acs:
        assert "dtype object" in message
        assert "all-null household HRHTYPE column of any dtype" in message
        assert "person table may not carry HRHTYPE" in message


def test_refuses_hrhtype_on_an_acs_household():
    with _refuses("SPM_UNIVERSE_OFF_ARM_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
            household_extra={1: {"HRHTYPE": 9}},
        )


def test_hrhtype_accepts_null_padding_on_the_acs_arm():
    assert _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 2},
            {"hid": 2, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 22},
        ],
        household_extra={1: {"HRHTYPE": np.nan}, 2: {"HRHTYPE": 9.0}},
    ) == {1: OUTSIDE, 2: INCLUDED}


@pytest.mark.parametrize("dtype", ["string", "boolean"])
def test_acs_only_frame_accepts_all_null_hrhtype_of_any_dtype(dtype):
    household, person, unit_ids = _tables(
        [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}]
    )
    household["HRHTYPE"] = pd.Series([pd.NA], dtype=dtype)
    result = classify_spm_universe(
        household=household, person=person, unit_ids=unit_ids
    )
    assert result.status.tolist() == [INCLUDED]


@pytest.mark.parametrize("kind", range(1, 11))
def test_reviewed_hrhtype_does_not_change_the_cps_spm_universe(kind):
    # Filtering housing targets by HRHTYPE is future work. The CPS SPM
    # sample includes both housing units and group quarters.
    assert _classify(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
        household_extra={1: {"HRHTYPE": kind}},
    ) == {1: INCLUDED}


def test_one_native_asec_unit_can_span_housing_and_group_quarters():
    assert _classify(
        [
            {"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
            {"hid": 2, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
        ],
        household_extra={1: {"HRHTYPE": 1}, 2: {"HRHTYPE": 9}},
    ) == {1: INCLUDED}


def test_refuses_conflicting_hrhtype_for_one_household_id():
    with _refuses("SPM_UNIVERSE_CONFLICTING_HOUSEHOLD_KIND"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            household_extra={1: {"HRHTYPE": 1}},
            extra_household_rows=[
                {"household_id": 1, HOUSEHOLD_SPINE_COLUMN: _ASEC_CHANNEL, "HRHTYPE": 9}
            ],
        )


def test_repeated_household_id_with_matching_hrhtype_is_included():
    assert _classify(
        [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
        household_extra={1: {"HRHTYPE": 9}},
        extra_household_rows=[
            {"household_id": 1, HOUSEHOLD_SPINE_COLUMN: _ASEC_CHANNEL, "HRHTYPE": 9}
        ],
    ) == {1: INCLUDED}


def _classify_repeated_asec_household_with_permuted_index(codes):
    household, person, unit_ids = _tables(
        [
            {"hid": 7, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11},
            {"hid": 8, "unit": 2, "chan": _ASEC_CHANNEL, "spm_id": 12},
        ],
        extra_household_rows=[
            {"household_id": 7, HOUSEHOLD_SPINE_COLUMN: _ASEC_CHANNEL}
        ],
    )
    household.index = [2, 0, 1]
    household["HRHTYPE"] = codes
    return classify_spm_universe(household=household, person=person, unit_ids=unit_ids)


def test_matching_hrhtype_for_repeated_id_with_permuted_index_is_accepted():
    result = _classify_repeated_asec_household_with_permuted_index([9, 1, 9])
    assert result.status.tolist() == [INCLUDED, INCLUDED]


def test_refuses_conflicting_group_quarters_codes_for_repeated_id_with_permuted_index():
    with _refuses("SPM_UNIVERSE_CONFLICTING_HOUSEHOLD_KIND"):
        _classify_repeated_asec_household_with_permuted_index([9, 9, 10])


def test_refuses_an_asec_record_type_field_on_the_person_table():
    with _refuses("SPM_UNIVERSE_ASEC_RECORD_TYPE_UNREVIEWED"):
        _classify(
            [{"hid": 1, "unit": 1, "chan": _ASEC_CHANNEL, "spm_id": 11}],
            person_extra_columns={"H_TYPE": [1]},
        )


def test_an_acs_only_frame_is_unaffected_by_the_asec_record_type_guard():
    """Negative control: the guard is scoped to the arm whose ruling it guards."""
    assert _classify(
        [{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}],
        household_extra={1: {"H_LIVQRT": 1}},
    ) == {1: INCLUDED}


def test_attach_declares_the_status_and_changes_nothing_else():
    frame = _frame(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 2},
            {"hid": 3, "unit": 3, "chan": _ACS_CHANNEL, "kind": 3},
        ]
    )
    result = attach_spm_universe_status(frame)
    declared = result.frame

    assert declared.table("spm_unit")[UNIVERSE_INPUT].tolist() == [
        INCLUDED,
        OUTSIDE,
        OUTSIDE,
    ]
    # The input frame is untouched: this is a new frame, not a mutation.
    assert UNIVERSE_INPUT not in frame.table("spm_unit").columns
    # No weight, no membership, no row moves.
    assert declared.weights_for("household").total == pytest.approx(
        frame.weights_for("household").total
    )
    for entity in frame.entities:
        assert declared.n(entity) == frame.n(entity)
        before = frame.table(entity)
        after = declared.table(entity)
        assert set(after.columns) - set(before.columns) <= {UNIVERSE_INPUT}
        pd.testing.assert_frame_equal(after[before.columns], before)
    assert declared.metadata == frame.metadata
    assert declared.mass_log == frame.mass_log


def test_attach_reports_the_classification_it_declared():
    frame = _frame(
        [
            {"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1},
            {"hid": 2, "unit": 2, "chan": _ACS_CHANNEL, "kind": 2},
        ]
    )
    result = attach_spm_universe_status(frame)
    assert result.status.tolist() == [INCLUDED, OUTSIDE]
    assert result.provenance["declared_variable"] == UNIVERSE_INPUT
    assert result.provenance["declared_entity"] == "spm_unit"
    assert result.provenance["stored_encoding"] == "enum member name string"


def test_the_provenance_states_what_the_producer_is_not():
    frame = _frame([{"hid": 1, "unit": 1, "chan": _ACS_CHANNEL, "kind": 1}])
    provenance = attach_spm_universe_status(frame).provenance
    assert provenance["weights_used"] is False
    assert provenance["ages_changed"] is False
    assert provenance["composition_read"] is False
    assert provenance["is_calibration_target"] is False
    assert provenance["is_spine_agreement_surface"] is False


@pytest.mark.parametrize(
    ("module", "constant", "arm"),
    [
        ("acs_pums.py", "ACS_2024_1YR_SPINE", ACS_ARM),
        ("stacked_spine.py", "ACS_STACKED_SUPPORT_CHANNEL", ACS_ARM),
        ("base_pool.py", "ASEC_PUF_SPINE", ASEC_ARM),
        ("support_provenance.py", "BASE_ASEC_SUPPORT_CHANNEL", ASEC_ARM),
    ],
)
def test_every_ruled_channel_matches_its_canonical_definition(module, constant, arm):
    value = _module_constant(module, constant)
    assert SPM_UNIVERSE_CHANNEL_ARMS.get(value) == arm, (
        f"{module}:{constant} == {value!r}, which this producer rules as "
        f"{SPM_UNIVERSE_CHANNEL_ARMS.get(value)!r} rather than {arm!r}"
    )


def test_the_ruling_table_declares_nothing_beyond_the_canonical_channels():
    canonical = {
        _module_constant("acs_pums.py", "ACS_2024_1YR_SPINE"),
        _module_constant("stacked_spine.py", "ACS_STACKED_SUPPORT_CHANNEL"),
        _module_constant("base_pool.py", "ASEC_PUF_SPINE"),
        _module_constant("support_provenance.py", "BASE_ASEC_SUPPORT_CHANNEL"),
    }
    assert set(SPM_UNIVERSE_CHANNEL_ARMS) == canonical


def test_the_spine_column_name_matches_its_canonical_factory():
    tree = ast.parse((_US_RUNTIME / "base_pool.py").read_text())
    factory = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "spine_column"
    )
    template = next(
        node for node in ast.walk(factory) if isinstance(node, ast.JoinedStr)
    )
    suffix = "".join(
        part.value for part in template.values if isinstance(part, ast.Constant)
    )
    assert HOUSEHOLD_SPINE_COLUMN == f"household{suffix}"


def test_every_refusal_the_module_raises_is_declared():
    """No refusal code may exist only inside a message string."""
    source = (_US_RUNTIME / "spm_universe_source.py").read_text()
    tree = ast.parse(source)
    raised = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_require"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
        ):
            raised.add(node.args[1].value)
    assert raised, "the producer raises no named refusal at all"
    assert raised <= set(SPM_UNIVERSE_REFUSALS), sorted(
        raised - set(SPM_UNIVERSE_REFUSALS)
    )
    assert len(SPM_UNIVERSE_REFUSALS) == len(set(SPM_UNIVERSE_REFUSALS))
    # SPM_UNIVERSE_COLUMN_EXISTS is raised by the frame wrapper, every other
    # declared code by the classifier; together they must cover the tuple.
    assert raised == set(SPM_UNIVERSE_REFUSALS)
