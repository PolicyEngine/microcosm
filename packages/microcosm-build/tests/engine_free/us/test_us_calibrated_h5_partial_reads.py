"""Loading some columns, or some households, of a calibrated US H5.

``load_legacy_calibrated_us_h5_columns`` and ``LegacyCalibratedUSH5Households``
(``microcosm.build.us_runtime.h5_io``) read part of the file that
``load_legacy_calibrated_us_h5`` reads whole. These tests hold them to the
whole load: the values, dtypes and row labels they give are the whole load's,
and every file the whole load refuses, they refuse.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.h5_io as h5_io
from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.us_runtime.h5_io import (
    LegacyCalibratedUSH5Households,
    content_identity_of_household_weights,
    load_legacy_calibrated_us_h5,
    load_legacy_calibrated_us_h5_columns,
    pool_h5_content_identity,
    write_nullable_us_h5,
)
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.materialize import put_frame_table
from microcosm.frame.units import US_SCHEMA
from test_support.microcosm_build.frame_contents import (
    frame_constructor_calls,
    frame_contents_sha256,
    h5_datasets_sha256,
    number_columns_not_in_one_piece,
    numpy_columns,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="PyTables is required for HDF5 frame tables",
)

#: Household of each person, in stored person order. Persons of one household
#: are not next to each other, so a household selection's persons are
#: scattered rows of the person table.
_PERSON_HOUSEHOLDS = np.array(
    [3, 1, 3, 2, 1, 5, 4, 2, 6, 7, 5, 8, 3, 8], dtype=np.int64
)
_HOUSEHOLDS = np.arange(1, 9, dtype=np.int64)


def _strings(values) -> pd.arrays.StringArray:
    return pd.array(values, dtype=CANONICAL_STRING_DTYPE)


def _calibrated_frame() -> Frame:
    """A small calibrated frame with each kind of column the US tables store."""

    persons = len(_PERSON_HOUSEHOLDS)
    generator = np.random.default_rng(11)
    person = pd.DataFrame(
        {
            "person_id": np.arange(101, 101 + persons, dtype=np.int64),
            "person_household_id": _PERSON_HOUSEHOLDS,
            "person_tax_unit_id": _PERSON_HOUSEHOLDS * 10,
            "person_spm_unit_id": _PERSON_HOUSEHOLDS * 100,
            "person_family_id": _PERSON_HOUSEHOLDS * 1000,
            "person_marital_unit_id": np.arange(1, persons + 1, dtype=np.int64),
            "person_spine": _strings(
                [
                    "asec_puf" if household < 4 else "acs_2024_1yr"
                    for household in _PERSON_HOUSEHOLDS
                ]
            ),
            "age": generator.integers(0, 90, persons).astype(np.float64),
            "employment_income": generator.normal(30_000, 9_000, persons),
            "is_disabled": generator.random(persons) < 0.3,
            "detailed_occupation_recode": generator.integers(0, 50, persons).astype(
                np.int32
            ),
            "ssi_reported": pd.array(
                [
                    True,
                    None,
                    False,
                    False,
                    None,
                    True,
                    # Household 4's only person: a selection of household 4
                    # holds no non-missing value of this column.
                    None,
                    False,
                    None,
                    False,
                    True,
                    False,
                    False,
                    None,
                ],
                dtype="boolean",
            ),
            "takes_up_snap_if_eligible_person": pd.array(
                [True] * persons, dtype="boolean"
            ),
            "immigration_status_str": _strings(
                [None if row % 5 == 0 else "CITIZEN" for row in range(persons)]
            ),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": _HOUSEHOLDS,
            "household_spine": _strings(
                [
                    "asec_puf" if household < 4 else "acs_2024_1yr"
                    for household in _HOUSEHOLDS
                ]
            ),
            "state_fips": np.array([6, 6, 36, 36, 48, 48, 6, 36], dtype=np.int64),
            "county_fips": _strings(
                ["06037", "06001", None, "36061", "48201", "48113", "06037", "36047"]
            ),
            "VEH": np.array([1.0, 2.0, np.nan, 0.0, 3.0, 1.0, 2.0, 1.0]),
        }
    )
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": _HOUSEHOLDS * 100,
            "spm_unit_spine": household["household_spine"].array,
            "receives_snap": pd.array(
                [True, None, False, True, False, None, True, False], dtype="boolean"
            ),
        }
    )
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": _HOUSEHOLDS * 10,
            "filing_status_input": _strings(["SINGLE"] * 8),
        }
    )
    family = pd.DataFrame({"family_id": _HOUSEHOLDS * 1000})
    marital_unit = pd.DataFrame(
        {"marital_unit_id": np.arange(1, persons + 1, dtype=np.int64)}
    )
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": tax_unit,
            "spm_unit": spm_unit,
            "family": family,
            "marital_unit": marital_unit,
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.array([10.5, 3.25, 7.0, 1.0, 22.0, 4.5, 9.75, 2.0]),
                WeightKind.CALIBRATED,
            )
        },
    )


def _write_calibrated(path: Path, frame: Frame | None = None) -> Path:
    write_nullable_us_h5(
        frame if frame is not None else _calibrated_frame(),
        path,
        period=2024,
        artifact_kind="calibrated_local_area_artifact",
    )
    return path


def _write_tables(path: Path, tables: dict[str, pd.DataFrame]) -> Path:
    """Write entity tables as given, without the writer's own refusals, so a
    test can store a file that the loaders must refuse."""

    with pd.HDFStore(path, mode="w") as store:
        for entity, table in tables.items():
            put_frame_table(store, entity, table, preferred_format="fixed")
    return path


def _stored_tables() -> dict[str, pd.DataFrame]:
    frame = _calibrated_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["household"]["household_weight"] = frame.weights_for("household").values
    return tables


def _loaded_columns(whole: Frame, entity: str, requested) -> list[str]:
    """The columns the column loader keeps: requested ones the file stores,
    plus ids and memberships, in stored order."""

    always = {US_SCHEMA.entity_id_column(entity)}
    if entity == US_SCHEMA.person_entity:
        always |= {
            US_SCHEMA.membership_column(group) for group in US_SCHEMA.group_entities
        }
    wanted = always | set(requested.get(entity, ()))
    return [column for column in whole.table(entity).columns if column in wanted]


def _assert_tables_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        pd.DataFrame(actual), pd.DataFrame(expected), check_exact=True
    )
    pd.testing.assert_index_equal(actual.index, expected.index, exact=True)
    assert list(actual.dtypes) == list(expected.dtypes)


# --- Column subsets ----------------------------------------------------------


@pytest.mark.parametrize(
    "requested",
    [
        {},
        {"person": ["age", "ssi_reported"], "household": ["VEH"]},
        {
            "person": ["person_spine", "immigration_status_str", "never_stored"],
            "household": ["county_fips", "household_spine", "state_fips"],
            "spm_unit": ["receives_snap", "spm_unit_spine"],
            "tax_unit": ["filing_status_input"],
        },
        {
            entity: list(_calibrated_frame().table(entity).columns)
            for entity in US_SCHEMA.entities
        },
    ],
)
def test_column_load_is_the_whole_load_restricted_to_its_columns(
    tmp_path, requested
) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    whole = load_legacy_calibrated_us_h5(path)
    loaded = load_legacy_calibrated_us_h5_columns(path, requested)

    for entity in US_SCHEMA.entities:
        columns = _loaded_columns(whole, entity, requested)
        assert list(loaded.table(entity).columns) == columns
        _assert_tables_equal(loaded.table(entity), whole.table(entity)[columns])
    assert loaded.weights_for("household").kind is WeightKind.CALIBRATED
    assert (
        loaded.weights_for("household").values.tobytes()
        == whole.weights_for("household").values.tobytes()
    )
    assert "household_weight" not in loaded.table("household")


def test_column_load_refuses_reads_of_stored_columns_it_left_out(tmp_path) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    loaded = load_legacy_calibrated_us_h5_columns(path, {"person": ["age"]})
    person = loaded.table("person")
    assert "age" in person
    assert "never_stored" not in person
    with pytest.raises(KeyError, match="employment_income"):
        "employment_income" in person  # noqa: B015
    with pytest.raises(KeyError, match="state_fips"):
        loaded.table("household").get("state_fips")
    # Row selections the checks make keep the refusal.
    with pytest.raises(KeyError, match="employment_income"):
        person.loc[person["age"] > 0]["employment_income"]


def test_column_load_rejects_an_unknown_entity(tmp_path) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    with pytest.raises(ValueError, match="benefit_unit"):
        load_legacy_calibrated_us_h5_columns(path, {"benefit_unit": ["age"]})


# --- Household selections ----------------------------------------------------


def _whole_selection(whole: Frame, household_positions: np.ndarray) -> Frame:
    """What qa gives the engine today for these households."""

    position_by_id = pd.Series(
        np.arange(whole.n("household")),
        index=whole.table("household")["household_id"].to_numpy(),
    )
    person_positions = position_by_id.reindex(
        whole.table("person")["person_household_id"].to_numpy()
    ).to_numpy()
    return whole.select(np.isin(person_positions, household_positions))


@pytest.mark.parametrize(
    "household_positions",
    [
        list(range(8)),
        [0, 1, 2],
        [3, 4, 5],
        [6, 7],
        [0, 2, 7],
        [3],
        [4],
    ],
)
def test_household_selection_is_select_on_the_whole_load(
    tmp_path, household_positions
) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    whole = load_legacy_calibrated_us_h5(path)
    positions = np.asarray(household_positions, dtype=np.int64)
    expected = _whole_selection(whole, positions)
    with LegacyCalibratedUSH5Households(path) as households:
        selected = households.select(positions)
    for entity in US_SCHEMA.entities:
        assert list(selected.table(entity).columns) == list(
            expected.table(entity).columns
        )
        _assert_tables_equal(selected.table(entity), expected.table(entity))
    assert (
        selected.weights_for("household").values.tobytes()
        == expected.weights_for("household").values.tobytes()
    )
    assert selected.weights_for("household").kind is WeightKind.CALIBRATED
    pd.testing.assert_series_equal(selected.strata, expected.strata, check_exact=True)


def test_household_reader_gives_the_whole_load_ids_and_weights(tmp_path) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    whole = load_legacy_calibrated_us_h5(path)
    with LegacyCalibratedUSH5Households(path) as households:
        assert households.n_households == whole.n("household")
        assert (
            households.household_ids.tobytes()
            == whole.table("household")["household_id"].to_numpy().tobytes()
        )
        assert (
            households.household_weights.tobytes()
            == whole.weights_for("household").values.tobytes()
        )
        assert (
            households.person_household_ids.tobytes()
            == whole.table("person")["person_household_id"].to_numpy().tobytes()
        )


@pytest.mark.parametrize("positions", [[], [2, 1], [1, 1], [-1], [8]])
def test_household_reader_refuses_positions_that_are_not_its_households(
    tmp_path, positions
) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    with LegacyCalibratedUSH5Households(path) as households:
        with pytest.raises(ValueError, match="household positions"):
            households.select(np.asarray(positions, dtype=np.int64))


def test_household_reader_refuses_a_file_changed_while_it_was_read(
    tmp_path, monkeypatch
) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    digests = iter(["a" * 64, "b" * 64])
    monkeypatch.setattr(h5_io, "_file_sha256_stream", lambda _path: next(digests))
    with pytest.raises(ValueError, match="changed while being read"):
        with LegacyCalibratedUSH5Households(path) as households:
            households.select(np.arange(households.n_households))


# --- Refusals: every file the whole load refuses ----------------------------


def _with_column(entity: str, column: str, values) -> dict[str, pd.DataFrame]:
    tables = _stored_tables()
    tables[entity] = tables[entity].assign(**{column: values})
    return tables


def _file_with_a_column_on_two_tables(path: Path) -> Path:
    tables = _stored_tables()
    tables["person"]["VEH"] = 1.0
    return _write_tables(path, tables)


def _file_with_a_reserved_weight_column(path: Path) -> Path:
    return _write_tables(path, _with_column("person", "person_weight", 1.0))


def _file_with_a_non_boolean_codec_value(path: Path) -> Path:
    """A column the nullable-Boolean codec names that holds a number."""

    tables = _stored_tables()
    person = tables.pop("person")
    person["ssi_reported"] = pd.Series(
        [
            True,
            pd.NA,
            3,
            False,
            pd.NA,
            True,
            False,
            False,
            pd.NA,
            False,
            True,
            False,
            False,
            pd.NA,
        ],
        dtype=object,
    )
    # Stored as put_frame_table stores a complete nullable Boolean column.
    person["takes_up_snap_if_eligible_person"] = person[
        "takes_up_snap_if_eligible_person"
    ].to_numpy(dtype=bool)
    _write_tables(path, tables)
    with pd.HDFStore(path, mode="a") as store:
        store.put("person", person, format="fixed")
        store.get_storer(
            "person"
        ).attrs._microcosm_frame_table_codec = (
            '{"codec_version":1,"nullable_boolean_columns":["ssi_reported"]}'
        )
    return path


def _file_with_a_mixed_object_column(path: Path) -> Path:
    mixed = pd.Series(["a", 1, None, "b", "c", "d", "e", "f"], dtype=object)
    return _write_tables(
        path, _with_column("household", "mixed_codes", mixed.to_numpy())
    )


def _file_with_an_unreferenced_household(path: Path) -> Path:
    tables = _stored_tables()
    extra = tables["household"].iloc[[-1]].copy()
    extra["household_id"] = 99
    tables["household"] = pd.concat([tables["household"], extra], ignore_index=True)
    return _write_tables(path, tables)


def _file_with_duplicate_person_ids(path: Path) -> Path:
    tables = _stored_tables()
    tables["person"].loc[3, "person_id"] = tables["person"].loc[2, "person_id"]
    return _write_tables(path, tables)


def _file_without_a_family_table(path: Path) -> Path:
    tables = _stored_tables()
    del tables["family"]
    return _write_tables(path, tables)


def _file_without_a_membership_column(path: Path) -> Path:
    tables = _stored_tables()
    tables["person"] = tables["person"].drop(columns=["person_family_id"])
    return _write_tables(path, tables)


def _file_with_an_empty_family_table(path: Path) -> Path:
    tables = _stored_tables()
    tables["family"] = tables["family"].iloc[:0]
    return _write_tables(path, tables)


def _replace_node(group, name: str, values) -> None:
    """Replace one stored node, keeping its attributes."""

    node = getattr(group, name)
    attributes = {key: node._v_attrs[key] for key in node._v_attrs._f_list("user")}
    node._f_remove()
    group._v_file.create_array(group, name, values)
    for key, value in attributes.items():
        getattr(group, name)._v_attrs[key] = value


def _block_holding(path: Path, entity: str, column: str) -> int:
    with pd.HDFStore(path, mode="r") as store:
        storer = store.get_storer(entity)
        for number in range(int(storer.group._v_attrs.nblocks)):
            if column in list(storer.read_index(f"block{number}_items")):
                return number
    raise AssertionError(column)


def _file_with_a_number_array_of_another_width(path: Path, *, extra: int) -> Path:
    """The person float array one column wider (or narrower) than its labels."""

    import tables

    _write_tables(path, _stored_tables())
    number = _block_holding(path, "person", "employment_income")
    with tables.open_file(path, mode="a") as handle:
        group = handle.get_node("/person")
        values = getattr(group, f"block{number}_values").read()
        changed = (
            np.hstack([values, values[:, :extra]]) if extra > 0 else values[:, :extra]
        )
        _replace_node(group, f"block{number}_values", changed)
    return path


def _file_with_a_string_block_of_two_labels(path: Path) -> Path:
    """A pickled string column whose block names two columns."""

    import tables

    _write_tables(path, _stored_tables())
    number = _block_holding(path, "household", "county_fips")
    with pd.HDFStore(path, mode="r") as store:
        labels = list(store.get_storer("household").read_index("axis0"))
    with tables.open_file(path, mode="a") as handle:
        group = handle.get_node("/household")
        _replace_node(group, "axis0", np.array([*labels, "county_name"], dtype="S32"))
        _replace_node(
            group,
            f"block{number}_items",
            np.array(["county_fips", "county_name"], dtype="S32"),
        )
    return path


def _file_with_negative_weights(path: Path) -> Path:
    tables = _stored_tables()
    tables["household"].loc[0, "household_weight"] = -1.0
    return _write_tables(path, tables)


_REFUSED_FILES = {
    "column on two tables": _file_with_a_column_on_two_tables,
    "reserved weight column": _file_with_a_reserved_weight_column,
    "non-boolean codec value": _file_with_a_non_boolean_codec_value,
    "mixed object column": _file_with_a_mixed_object_column,
    "unreferenced household": _file_with_an_unreferenced_household,
    "duplicate person ids": _file_with_duplicate_person_ids,
    "missing family table": _file_without_a_family_table,
    "missing membership column": _file_without_a_membership_column,
    "empty family table": _file_with_an_empty_family_table,
    "negative weight": _file_with_negative_weights,
    "number array wider than its labels": lambda path: (
        _file_with_a_number_array_of_another_width(path, extra=1)
    ),
    "number array narrower than its labels": lambda path: (
        _file_with_a_number_array_of_another_width(path, extra=-1)
    ),
    "string block of two labels": _file_with_a_string_block_of_two_labels,
}


@pytest.mark.parametrize("refused", list(_REFUSED_FILES))
def test_partial_loads_refuse_every_file_the_whole_load_refuses(
    tmp_path, refused
) -> None:
    """The bad column is never one the partial loads are asked for."""

    path = _REFUSED_FILES[refused](tmp_path / "refused.h5")
    with pytest.raises(Exception) as whole_refusal:
        load_legacy_calibrated_us_h5(path)
    with pytest.raises(type(whole_refusal.value)) as column_refusal:
        load_legacy_calibrated_us_h5_columns(path, {"person": ["age"]})
    with pytest.raises(type(whole_refusal.value)) as household_refusal:
        LegacyCalibratedUSH5Households(path)
    for refusal in (column_refusal, household_refusal):
        assert str(refusal.value) == str(whole_refusal.value)


@pytest.mark.parametrize("identity", ["bytes", "content"])
def test_partial_loads_refuse_a_denied_pool(tmp_path, monkeypatch, identity) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    weights = _calibrated_frame().weights_for("household").values
    denied = h5_io.DeniedPoolPublication(
        manifest_sha256="0" * 64,
        pool_h5_sha256=(
            h5_io._file_sha256_stream(path) if identity == "bytes" else "1" * 64
        ),
        content_identity_sha256=(
            content_identity_of_household_weights(weights)
            if identity == "content"
            else "2" * 64
        ),
        release_id="fixture-release",
        reason="fixture pool is denied",
        reference="fixture",
    )
    monkeypatch.setattr(h5_io, "DENIED_POOL_PUBLICATIONS", {"denied-run": denied})
    with pytest.raises(ValueError, match="denied-run"):
        load_legacy_calibrated_us_h5_columns(path, {})
    with pytest.raises(ValueError, match="denied-run"):
        LegacyCalibratedUSH5Households(path)


def test_column_load_refuses_a_file_changed_while_it_was_read(
    tmp_path, monkeypatch
) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    digests = iter(["a" * 64, "b" * 64])
    monkeypatch.setattr(h5_io, "_file_sha256_stream", lambda _path: next(digests))
    with pytest.raises(ValueError, match="changed while being read"):
        load_legacy_calibrated_us_h5_columns(path, {})


# --- Files the whole load accepts that cannot be read in parts --------------


def _file_with_a_table_format_family(path: Path) -> Path:
    tables = _stored_tables()
    family = tables.pop("family")
    _write_tables(path, tables)
    with pd.HDFStore(path, mode="a") as store:
        store.put("family", family, format="table")
    return path


def _file_with_a_date_column(path: Path) -> Path:
    tables = _stored_tables()
    tables["household"]["moved_in"] = pd.to_datetime(["2020-01-01"] * 8)
    return _write_tables(path, tables)


def _file_with_inferred_extension_dtypes(path: Path) -> Path:
    """Object columns pandas reads back as period and interval dtypes."""

    tables = _stored_tables()
    tables["household"]["survey_month"] = pd.Series(
        [pd.Period("2024-01", freq="M")] * 8, dtype=object
    )
    tables["household"]["income_band"] = pd.Series(
        [pd.Interval(0, 10)] * 8, dtype=object
    )
    return _write_tables(path, tables)


def _file_with_an_integer_column_label(path: Path) -> Path:
    tables = _stored_tables()
    tables["household"][7] = 1.5
    return _write_tables(path, tables)


_ACCEPTED_FILES = {
    "table-format family": _file_with_a_table_format_family,
    "date column": _file_with_a_date_column,
    "inferred extension dtypes": _file_with_inferred_extension_dtypes,
    "integer column label": _file_with_an_integer_column_label,
}


@pytest.mark.parametrize("accepted", list(_ACCEPTED_FILES))
def test_partial_loads_accept_every_file_the_whole_load_accepts(
    tmp_path, accepted
) -> None:
    path = _ACCEPTED_FILES[accepted](tmp_path / "accepted.h5")
    whole = load_legacy_calibrated_us_h5(path)
    requested = {
        entity: list(whole.table(entity).columns) for entity in US_SCHEMA.entities
    }
    loaded = load_legacy_calibrated_us_h5_columns(path, requested)
    for entity in US_SCHEMA.entities:
        _assert_tables_equal(loaded.table(entity), whole.table(entity))
    positions = np.array([0, 3, 6], dtype=np.int64)
    expected = _whole_selection(whole, positions)
    with LegacyCalibratedUSH5Households(path) as households:
        selected = households.select(positions)
    for entity in US_SCHEMA.entities:
        _assert_tables_equal(selected.table(entity), expected.table(entity))


def test_household_selection_groups_columns_by_dtype(tmp_path) -> None:
    """A selection's tables hold one array per NumPy dtype, as a whole-loaded
    table does, not one per column (which pandas warns about when a column is
    then added)."""

    path = _write_calibrated(tmp_path / "calibrated.h5")
    with LegacyCalibratedUSH5Households(path) as households:
        person = households.select(np.arange(8)).table("person")
    numpy_dtypes = {
        str(dtype) for dtype in person.dtypes if isinstance(dtype, np.dtype)
    }
    extension_columns = sum(not isinstance(dtype, np.dtype) for dtype in person.dtypes)
    assert person._mgr.nblocks == len(numpy_dtypes) + extension_columns


def _traced_selection_peak(path: Path, household_positions: np.ndarray) -> int:
    """The traced peak, in bytes, of one household selection, above what was
    held when it started."""

    import gc
    import tracemalloc

    with LegacyCalibratedUSH5Households(path) as households:
        gc.collect()
        tracemalloc.start()
        try:
            held_before = tracemalloc.get_traced_memory()[0]
            households.select(household_positions)
            return tracemalloc.get_traced_memory()[1] - held_before
        finally:
            tracemalloc.stop()


def test_household_selection_holds_its_number_columns_about_twice(tmp_path) -> None:
    """A selection reads its number columns and builds its tables with at most
    about two copies of them held at once (tracker task 3.1 · 7).

    The take-up runs read each household batch with a selection, so its peak
    is part of theirs. The same households are selected from a file and from
    the file with 200 more person number columns; the wide selection's traced
    peak exceeds the plain one's by less than three times the bytes the added
    columns hold in the selection. Building the person table from a Series of
    each column held about four such copies at once.
    """

    from test_support.microcosm_build.us_pool_stand_ins import staging_frame

    added_columns = 200
    peaks = {}
    for name, extra in (("plain", 0), ("wide", added_columns)):
        frame = staging_frame(
            households_per_stratum=500,
            persons_in_household_order=True,
            extra_person_number_columns=extra,
        )
        path = _write_calibrated(tmp_path / f"{name}.h5", frame)
        household_positions = np.arange(1_200, 1_500, dtype=np.int64)
        with LegacyCalibratedUSH5Households(path) as households:
            persons = households.select(household_positions).n("person")
        peaks[name] = _traced_selection_peak(path, household_positions)
    added_bytes = persons * added_columns * 8
    assert peaks["wide"] - peaks["plain"] < 3 * added_bytes, (peaks, added_bytes)


# --- Columns named by a prefix -------------------------------------------------


def test_column_load_loads_every_stored_column_a_prefix_names(tmp_path) -> None:
    tables = _stored_tables()
    tables["household"]["congressional_district_geoid__cd118"] = "0601"
    tables["household"]["congressional_district_geoid__cd119"] = "0602"
    path = _write_tables(tmp_path / "plans.h5", tables)
    loaded = load_legacy_calibrated_us_h5_columns(
        path,
        {"household": ["state_fips"]},
        column_prefixes={"household": ["congressional_district_geoid__"]},
    )
    assert list(loaded.table("household").columns) == [
        "household_id",
        "state_fips",
        "congressional_district_geoid__cd118",
        "congressional_district_geoid__cd119",
    ]


# --- The on-disk content identity reads one column ----------------------------


def test_content_identity_reads_only_the_household_weight_column(
    tmp_path, monkeypatch
) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    expected = content_identity_of_household_weights(
        _calibrated_frame().weights_for("household").values
    )

    def refuse_whole_table_reads(store, key, *args, **kwargs):
        raise AssertionError(f"read the whole {key} table")

    monkeypatch.setattr(pd.HDFStore, "get", refuse_whole_table_reads)
    monkeypatch.setattr(pd.HDFStore, "__getitem__", refuse_whole_table_reads)
    assert pool_h5_content_identity(path) == expected


def test_content_identity_still_refuses_non_numeric_weights(tmp_path) -> None:
    """A household_weight column that is not numbers raised before; it still
    raises, rather than reading as a file without weights."""

    tables = _stored_tables()
    tables["household"]["household_weight"] = pd.array(
        ["heavy"] * 8, dtype=CANONICAL_STRING_DTYPE
    )
    path = _write_tables(tmp_path / "words.h5", tables)
    with pytest.raises(ValueError):
        pool_h5_content_identity(path)


def test_content_identity_still_reads_a_table_format_household(tmp_path) -> None:
    path = tmp_path / "table_format.h5"
    weights = np.array([1.5, 2.5, 4.0])
    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "household",
            pd.DataFrame({"household_id": [1, 2, 3], "household_weight": weights}),
            format="table",
        )
    assert pool_h5_content_identity(path) == content_identity_of_household_weights(
        weights
    )


# ---------------------------------------------------------------------------
# Frames are built without copying every table (2.2 · 5).

#: The columns the load tests below ask for.
_SOME_COLUMNS = {
    "person": ["person_spine", "immigration_status_str", "age"],
    "household": ["county_fips", "household_spine", "state_fips"],
    "spm_unit": ["receives_snap", "spm_unit_spine"],
}

#: Digests measured before the loads stopped copying their tables:
#: ``frame_contents_sha256`` of each load of the fixture files, and
#: ``h5_datasets_sha256`` of the whole load written back.
_LOAD_DIGESTS = {
    "whole": "656e9010cb1d1a678f93b5762a1fdc1a186b0d4c04be54505cdf6272fe6cc121",
    "columns": "2c5da7726b9dbd14fc00c3bd232a3c70a134169b693229d1781755c7f7f50bc9",
    "columns of the whole load": "2c5da7726b9dbd14fc00c3bd232a3c70a134169b693229d1781755c7f7f50bc9",
    "household selection": "0b2fcb2c9544461854ba1b7b8c4bcef19de2617351c46e97f9e3720d3a7ba8e6",
    "whole load written back": "684e20f6b5106831d6c18ec9fc9e84043decef2a5a2f314121a8e5eb39a1cb96",
}


def _calibrated_frame_with_exact_incomes() -> Frame:
    """``_calibrated_frame`` with incomes that are multiples of 0.25.

    ``Generator.normal`` returns ``loc + scale * draw``. numpy's build for
    macOS on arm64 computes that with one rounding, as a fused multiply-add,
    and its build for Linux on x86-64 with two, so the fixture's first income
    differs in its last bit between the two, and so would the digests of every
    load that holds it. These incomes are exact, so the digests are the same on
    both.
    """

    frame = _calibrated_frame()
    person = frame.table("person").copy()
    person["employment_income"] = (
        np.arange(1, len(person) + 1, dtype=np.float64) * 2_500.25
    )
    return frame.replace_tables(person=person)


def test_loads_build_no_frame_by_copying_every_table(tmp_path, monkeypatch) -> None:
    path = _write_calibrated(tmp_path / "calibrated.h5")
    table_format = _file_with_a_table_format_family(tmp_path / "table-format.h5")
    calls = frame_constructor_calls(monkeypatch)

    load_legacy_calibrated_us_h5(path)
    load_legacy_calibrated_us_h5_columns(path, _SOME_COLUMNS)
    load_legacy_calibrated_us_h5_columns(table_format, _SOME_COLUMNS)
    with LegacyCalibratedUSH5Households(path) as households:
        households.select(np.array([0, 3, 6], dtype=np.int64))

    assert calls == []


def test_a_loaded_files_number_columns_each_lie_in_one_piece_of_memory(
    tmp_path,
) -> None:
    """What the UK loaders' tests require of a loaded file, for the US one:
    ``load_legacy_calibrated_us_h5`` keeps the tables it reads, so the reader
    itself must give number columns that are not spread out."""

    loaded = load_legacy_calibrated_us_h5(_write_calibrated(tmp_path / "pool.h5"))

    tables = {entity: loaded.table(entity) for entity in loaded.entities}
    assert number_columns_not_in_one_piece(tables) == {}


def test_column_load_of_a_file_read_whole_holds_none_of_the_whole_load(
    tmp_path, monkeypatch
) -> None:
    """A file the reader cannot read in parts is loaded whole, then limited to
    the wanted columns. The returned frame holds those columns in memory of its
    own, so none of the whole load's arrays stays allocated after the call."""

    table_format = _file_with_a_table_format_family(tmp_path / "table-format.h5")
    whole_loads: list[Frame] = []
    load_whole = h5_io.load_legacy_calibrated_us_h5

    def load_whole_and_record(*args, **kwargs) -> Frame:
        whole_load = load_whole(*args, **kwargs)
        whole_loads.append(whole_load)
        return whole_load

    monkeypatch.setattr(h5_io, "load_legacy_calibrated_us_h5", load_whole_and_record)
    loaded = load_legacy_calibrated_us_h5_columns(table_format, _SOME_COLUMNS)

    (whole_load,) = whole_loads
    columns_sharing_memory = {
        entity: [
            column
            for column in numpy_columns(loaded.table(entity))
            if np.shares_memory(
                loaded.table(entity)[column].to_numpy(),
                whole_load.table(entity)[column].to_numpy(),
            )
        ]
        for entity in US_SCHEMA.entities
    }
    assert {
        entity: columns for entity, columns in columns_sharing_memory.items() if columns
    } == {}


def test_load_contents_are_unchanged(tmp_path) -> None:
    path = _write_calibrated(
        tmp_path / "calibrated.h5", _calibrated_frame_with_exact_incomes()
    )
    table_format = _file_with_a_table_format_family(tmp_path / "table-format.h5")
    whole = load_legacy_calibrated_us_h5(path)
    rewritten = _write_calibrated(tmp_path / "rewritten.h5", whole)
    with LegacyCalibratedUSH5Households(path) as households:
        selection = households.select(np.array([0, 3, 6], dtype=np.int64))

    assert {
        "whole": frame_contents_sha256(whole),
        "columns": frame_contents_sha256(
            load_legacy_calibrated_us_h5_columns(path, _SOME_COLUMNS)
        ),
        "columns of the whole load": frame_contents_sha256(
            load_legacy_calibrated_us_h5_columns(table_format, _SOME_COLUMNS)
        ),
        "household selection": frame_contents_sha256(selection),
        "whole load written back": h5_datasets_sha256(rewritten),
    } == _LOAD_DIGESTS
