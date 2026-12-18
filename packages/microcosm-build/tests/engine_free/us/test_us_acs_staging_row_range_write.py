"""The ACS local-area staging tool writes its staging H5 a row range at a time.

``tools/_legacy/build_us_acs_multispine_base.py`` writes the staging H5 from the
pooled frame of about 1.59 million households. It used to hand each entity
table whole to pandas, which merges a table's columns into one array per dtype
(a copy of the table), copies that array again on the way to PyTables, and then
read every table back whole. Tracker task 2.5 · 3 of "15. US build memory, CPU
and run time" writes each number and Boolean array a row range at a time
through ``write_streamed_nullable_us_h5`` instead, and compares every stored
value with the frame.

These tests compare the new write with the old one, kept below as
``_whole_table_write``: the same decoded tables, period, metadata and root
attributes (decision 1.1 · 1: the staging H5's decoded data stays identical),
on a fixture frame with every column kind and on the frame the staging build's
own code makes from small donor and ACS fixtures. They also check what
changed: the write holds one row range of a table rather than whole-table
copies, refuses a stored value that differs from the frame, and the export
estimate counts the row-range write.
"""

from __future__ import annotations

import importlib.util
import json
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.fixed_frame_tables import FixedFrameTableReader
from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.us_runtime import h5_io
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from microcosm.frame.materialize import put_frame_table, read_frame_table
from test_support.microcosm_build.us_acs_local_esi_premiums import (
    ACS,
    ASEC_PUF,
    build_lane,
    income_donor,
    raw_acs,
    with_person_values,
)
from test_support.paths import paths_for

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="pandas' HDF backend (PyTables) is not installed",
)

_TEST_PATHS = paths_for("microcosm-build")
_BLOCK_LOCATION_ATTRIBUTES = {
    "populace_location_rule": "block_v1",
    "populace_location_seed": "11",
    "populace_location_clones": "1",
    "populace_puma_ladder_vintages": json.dumps({"puma": "2020"}, sort_keys=True),
}


def _load_builder_module():
    path = (
        _TEST_PATHS.repository / "tools" / "_legacy" / "build_us_acs_multispine_base.py"
    )
    spec = importlib.util.spec_from_file_location(
        "legacy_build_us_acs_multispine_base_row_range_write", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _whole_table_write(
    frame: Frame,
    path: Path,
    *,
    period: int,
    artifact_kind: str = "nullable_precalibration_staging_h5",
    root_attributes: dict[str, str] | None = None,
) -> None:
    """The staging tool's ``_write_dataset`` before task 2.5 · 3, without its
    read-back: every entity table handed whole to ``put_frame_table``."""

    with pd.HDFStore(path, mode="w") as store:
        for entity in frame.entities:
            table = frame.table(entity)
            if entity == "household":
                table = table.copy()
                table["household_weight"] = frame.weights_for("household").values
            if len(table):
                put_frame_table(store, entity, table, preferred_format="fixed")
        store.put("_time_period", pd.Series([int(period)]), format="table")
        store.put(
            "_populace_staging_metadata",
            pd.Series(
                [
                    json.dumps(
                        {
                            "artifact_kind": artifact_kind,
                            "entity_hdf_format": "fixed_nullable",
                            "household_weight_kind": frame.weights_for(
                                "household"
                            ).kind.value,
                        },
                        sort_keys=True,
                    )
                ]
            ),
            format="table",
        )
        if root_attributes:
            node_attributes = store.get_node("/")._v_attrs
            for key, value in root_attributes.items():
                node_attributes[key] = str(value)


def _staging_frame(
    households: int = 23,
    *,
    persons_per_household: int = 2,
    wide_person_columns: int = 0,
    string_person_columns: int = 0,
    object_string_tables: bool = False,
) -> Frame:
    """A small pooled frame with every column kind the staging frame holds.

    Person columns are added one at a time, so pandas keeps them in separate
    arrays until it writes, as in the real frame. ``object_string_tables`` adds
    object columns holding only strings and missing values to the SPM unit
    table, one of them all missing, and an all-missing object column as the
    tax unit table's only object column.
    """

    generator = np.random.default_rng(2_5_3)
    group_ids = np.arange(1, households + 1, dtype=np.int64)
    persons = households * persons_per_household
    person = pd.DataFrame({"person_id": np.arange(1, persons + 1, dtype=np.int64)})
    for entity in US_SCHEMA.group_entities:
        person[US_SCHEMA.membership_column(entity)] = np.repeat(
            group_ids, persons_per_household
        )
    incomes = generator.normal(30_000, 9_000, persons)
    incomes[::7] = np.nan
    person["employment_income"] = incomes
    person["age"] = generator.integers(0, 90, persons).astype(np.int32)
    person["detailed_occupation_recode"] = generator.integers(0, 60, persons).astype(
        np.uint8
    )
    person["weekly_hours_worked"] = generator.uniform(0, 60, persons).astype(np.float32)
    person["is_disabled"] = generator.random(persons) < 0.1
    person["takes_up_snap_if_eligible"] = pd.array(
        generator.random(persons) < 0.5, dtype="boolean"
    )
    person["would_claim_wic"] = pd.array(
        np.where(
            generator.random(persons) < 0.2, None, generator.random(persons) < 0.5
        ),
        dtype="boolean",
    )
    person["is_snap_abawd_discretionary_exempt"] = pd.Series(
        np.where(
            generator.random(persons) < 0.3,
            np.nan,
            generator.random(persons) < 0.5,
        ).astype(object),
        dtype=object,
    ).map(lambda value: value if pd.isna(value) else bool(value))
    person["spine"] = np.where(np.arange(persons) % 3 == 0, "asec_puf", "acs_2024_1yr")
    person["county_fips"] = pd.array(
        np.where(np.arange(persons) % 4 == 0, None, "06037"),
        dtype=CANONICAL_STRING_DTYPE,
    )
    person["occupation_label"] = pd.Series(
        np.where(np.arange(persons) % 5 == 0, None, "sales"), dtype=object
    )
    person["unclassified_note"] = pd.Series([np.nan] * persons, dtype=object)
    person["second_income"] = generator.normal(5_000, 1_000, persons)
    for number in range(wide_person_columns):
        person[f"wide_amount_{number}"] = generator.normal(size=persons)
    for number in range(string_person_columns):
        person[f"label_{number}"] = np.where(
            np.arange(persons) % 9 == 0,
            None,
            np.char.add(f"code-{number}-", (np.arange(persons) % 97).astype(str)),
        )
    tables = {"person": person}
    for entity in US_SCHEMA.group_entities:
        tables[entity] = pd.DataFrame({US_SCHEMA.id_column(entity): group_ids})
    household = tables["household"]
    household["state_fips"] = generator.integers(1, 57, households).astype(np.int64)
    household["tenure_type"] = np.where(np.arange(households) % 4 == 0, None, "RENTED")
    household["TYPEHUGQ"] = generator.choice([1.0, 3.0], households)
    tables["spm_unit"]["spm_unit_tenure_type"] = np.where(
        np.arange(households) % 5 == 0, None, "RENTER"
    )
    if object_string_tables:
        tables["spm_unit"]["spm_unit_tenure_label"] = pd.Series(
            np.where(np.arange(households) % 3 == 0, None, "OWNER"), dtype=object
        )
        tables["spm_unit"]["spm_unit_note"] = pd.Series(
            [None] * households, dtype=object
        )
        tables["tax_unit"]["tax_unit_note"] = pd.Series(
            [np.nan] * households, dtype=object
        )
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                generator.uniform(10, 500, households), WeightKind.CALIBRATED
            )
        },
    )


def _decoded_file(path: Path) -> dict[str, object]:
    """Everything a reader decodes from a staging H5."""

    import tables

    with pd.HDFStore(path, mode="r") as store:
        keys = sorted(store.keys())
        decoded: dict[str, object] = {"keys": keys}
        for key in keys:
            name = key.lstrip("/")
            if name.startswith("_"):
                decoded[name] = store[name]
            else:
                decoded[name] = read_frame_table(store, name)
    with tables.open_file(path, mode="r") as handle:
        root = handle.root._v_attrs
        decoded["root_attributes"] = {name: root[name] for name in root._f_list("user")}
    return decoded


def _assert_same_decoded_file(written: Path, expected: Path) -> None:
    written_file = _decoded_file(written)
    expected_file = _decoded_file(expected)
    assert written_file["keys"] == expected_file["keys"]
    assert written_file["root_attributes"] == expected_file["root_attributes"]
    for key in expected_file["keys"]:
        name = key.lstrip("/")
        if isinstance(expected_file[name], pd.DataFrame):
            pd.testing.assert_frame_equal(
                written_file[name], expected_file[name], check_exact=True
            )
        else:
            pd.testing.assert_series_equal(
                written_file[name], expected_file[name], check_exact=True
            )


def _assert_same_stored_columns(written: Path, expected: Path) -> None:
    """Each column is stored the same way: row-readable or pickled, with the
    same dtype, the same bytes and the same nullable-Boolean codec."""

    with (
        pd.HDFStore(written, mode="r") as written_store,
        pd.HDFStore(expected, mode="r") as expected_store,
    ):
        for key in expected_store.keys():
            name = key.lstrip("/")
            if name.startswith("_"):
                continue
            written_reader = FixedFrameTableReader(written_store, name)
            expected_reader = FixedFrameTableReader(expected_store, name)
            assert written_reader.columns == expected_reader.columns
            assert (
                written_reader.nullable_boolean_columns
                == expected_reader.nullable_boolean_columns
            )
            pd.testing.assert_index_equal(
                written_reader.index(), expected_reader.index(), exact=True
            )
            for column in expected_reader.columns:
                assert written_reader.is_row_readable(
                    column
                ) == expected_reader.is_row_readable(column), (name, column)
                assert written_reader.dtype(column) == expected_reader.dtype(column), (
                    name,
                    column,
                )
                if expected_reader.is_row_readable(column):
                    written_values = written_reader.read_rows(
                        [column], 0, written_reader.nrows
                    )[column]
                    expected_values = expected_reader.read_rows(
                        [column], 0, expected_reader.nrows
                    )[column]
                    assert written_values.tobytes() == expected_values.tobytes()


@pytest.mark.parametrize(
    "range_bytes",
    # The widest array is the person table's six int64 id columns, 48 bytes a
    # row, so 7 * 48 bytes write seven rows at a time.
    [1, 7 * 48, 128 * 1024 * 1024],
    ids=["one-row-ranges", "seven-row-ranges", "production-ranges"],
)
@pytest.mark.parametrize(
    "root_attributes",
    [None, _BLOCK_LOCATION_ATTRIBUTES],
    ids=["legacy-location", "block-location"],
)
def test_row_range_write_decodes_like_the_whole_table_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    range_bytes: int,
    root_attributes: dict[str, str] | None,
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_STAGING_EXPORT_RANGE_BYTES", range_bytes)
    frame = _staging_frame()
    written = tmp_path / "staging.h5"
    expected = tmp_path / "whole-table-staging.h5"
    options = {} if root_attributes is None else {"root_attributes": root_attributes}

    builder._write_dataset(frame, written, period=2024, **options)
    _whole_table_write(frame, expected, period=2024, **options)

    _assert_same_decoded_file(written, expected)
    _assert_same_stored_columns(written, expected)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "staging.h5",
        "whole-table-staging.h5",
    ]


def test_row_range_write_keeps_arrow_and_python_strings_as_pandas_stores_them(
    tmp_path: Path,
) -> None:
    builder = _load_builder_module()
    frame = _staging_frame()
    person = frame.table("person")
    assert person["spine"].dtype.storage == "pyarrow"
    assert person["county_fips"].dtype == CANONICAL_STRING_DTYPE
    assert person["occupation_label"].dtype == np.dtype(object)
    written = tmp_path / "staging.h5"
    expected = tmp_path / "whole-table-staging.h5"

    builder._write_dataset(frame, written, period=2024)
    _whole_table_write(frame, expected, period=2024)

    with (
        pd.HDFStore(written, mode="r") as written_store,
        pd.HDFStore(expected, mode="r") as expected_store,
    ):
        for column in ("spine", "county_fips", "occupation_label"):
            written_column = FixedFrameTableReader(
                written_store, "person"
            ).read_columns([column])[column]
            expected_column = FixedFrameTableReader(
                expected_store, "person"
            ).read_columns([column])[column]
            pd.testing.assert_series_equal(
                written_column, expected_column, check_exact=True
            )


def test_an_all_missing_object_column_is_compared_as_pandas_reads_it_back(
    tmp_path: Path,
) -> None:
    """pandas reads a table's object columns back as strings when every value
    in them is a string or missing, an all-missing column included, so the
    value check must read the frame's columns the same way."""

    builder = _load_builder_module()
    frame = _staging_frame(object_string_tables=True)
    assert frame.table("spm_unit")["spm_unit_note"].dtype == np.dtype(object)
    assert frame.table("tax_unit")["tax_unit_note"].dtype == np.dtype(object)
    written = tmp_path / "staging.h5"
    expected = tmp_path / "whole-table-staging.h5"
    _whole_table_write(frame, expected, period=2024)
    with pd.HDFStore(expected, mode="r") as expected_store:
        for entity, column in (
            ("spm_unit", "spm_unit_note"),
            ("tax_unit", "tax_unit_note"),
        ):
            decoded = read_frame_table(expected_store, entity)[column]
            assert isinstance(decoded.dtype, pd.StringDtype), (entity, column)

    try:
        builder._write_dataset(frame, written, period=2024)
    except RuntimeError as refusal:
        pytest.fail(
            "The row-range write refused a table that pandas writes and reads "
            f"back: {refusal}"
        )

    _assert_same_decoded_file(written, expected)
    _assert_same_stored_columns(written, expected)


#: Seven targets of the declared plan the staging build passes, which the
#: donor fixture is given; the fixtures lack the plan's other targets. They
#: are number and Boolean person targets, a number tax-unit target, and number
#: and Boolean SPM-unit targets.
_FIXTURE_TRANSFER_PLAN = {
    "person": {
        "fixture_person_numbers": ("bank_account_assets", "stock_assets"),
        "fixture_person_booleans": ("has_esi", "is_full_time_college_student"),
    },
    "tax_unit": {"fixture_tax_unit_numbers": ("health_savings_account_ald",)},
    "spm_unit": {
        "fixture_spm_unit_numbers": ("spm_unit_pre_subsidy_childcare_expenses",),
        "fixture_spm_unit_booleans": ("receives_snap",),
    },
}


def _with_fixture_transfer_targets(donor: Frame) -> Frame:
    """The donor with every target of ``_FIXTURE_TRANSFER_PLAN``."""

    person_rows = np.arange(donor.n("person"))
    frame = with_person_values(
        donor,
        {
            "bank_account_assets": 900.0 + 13.0 * (person_rows % 37),
            "stock_assets": np.where(
                person_rows % 3 == 0, 25_000.0 + 7.0 * person_rows, 0.0
            ),
            "has_esi": person_rows % 4 < 2,
            "is_full_time_college_student": person_rows % 7 == 0,
        },
    )
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tax_units = np.arange(len(tables["tax_unit"]))
    tables["tax_unit"] = tables["tax_unit"].assign(
        health_savings_account_ald=50.0 * (tax_units % 11)
    )
    spm_units = np.arange(len(tables["spm_unit"]))
    tables["spm_unit"] = tables["spm_unit"].assign(
        spm_unit_pre_subsidy_childcare_expenses=np.where(
            spm_units % 6 == 0, 4_000.0 + spm_units, 0.0
        ),
        receives_snap=spm_units % 7 == 0,
    )
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )


@pytest.fixture(scope="module")
def built_staging_frame(tmp_path_factory: pytest.TempPathFactory) -> Frame:
    """The pooled frame the staging build's own code makes from a donor H5.

    The donor fixture is stored in pandas' fixed format and read back with the
    staging tool's ``_load_base_frame``. (The donor files a real build reads
    come from another writer, which needs policyengine-us.) The production
    ``build_optional_acs_multispine`` then runs on it, with only the PUMS
    loader replaced by the ACS fixture: the ACS field mapping, the main
    transfer of ``_FIXTURE_TRANSFER_PLAN``, the ESI premium transfer, the
    income transfer and the pooling.

    The fixtures lack the inputs of the rest of the staging build, so here:
    - the ACS field mapping maps only the PUMS fields the ACS fixture has: no
      relationship flags from ``RELSHIPP``, no tenure from ``TEN``, no
      occupation, industry or worked-last-year codes from ``OCCP``,
      ``INDP``, ``ESR`` and ``WKWN``, and no hours or housing amounts;
    - the SPM independence role (``is_spm_independent_minor_role``), which
      the build requires of its donor, is not added to the ACS rows;
    - the declared plan's other targets are not transferred;
    - the PUMA geography assignment, which needs a PUMA ladder, and the
      block location step of ``--location-rule block_v1`` do not run;
    - the WIC, hours-donor, work-disability, receipt-anchor, immigration and
      SSI-disability steps do not run.
    The build's partnership-income and group-quarters-children options are
    left out, because they change nothing on these fixtures.
    """

    donor_file = tmp_path_factory.mktemp("donor") / "donor.h5"
    _whole_table_write(
        _with_fixture_transfer_targets(income_donor()), donor_file, period=2024
    )
    builder = _load_builder_module()
    return build_lane(
        builder._load_base_frame(donor_file),
        raw_acs(income_sources=True, children=4),
        n_estimators=5,
        target_families=_FIXTURE_TRANSFER_PLAN,
        income_transfer=True,
    ).frame


@pytest.mark.parametrize(
    "range_bytes",
    # The person table's widest array is its float64 columns, a few hundred
    # bytes a row, so 4 KiB ranges write each array in many ranges.
    [4 * 1024, 128 * 1024 * 1024],
    ids=["four-kibibyte-ranges", "production-ranges"],
)
def test_the_staging_builds_own_frame_writes_as_the_whole_table_write_did(
    built_staging_frame: Frame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    range_bytes: int,
) -> None:
    """The frame the staging build's code makes passes the export estimate's
    column-type check and is stored as the whole-table write stored it.

    The tool's build tests replace ``_write_dataset`` with a stand-in, so
    without this test a column type the row-range write refuses would first
    show at the export of a full staging run.
    """

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_STAGING_EXPORT_RANGE_BYTES", range_bytes)
    frame = built_staging_frame
    assert set(frame.table("person")[spine_column("person")].unique()) == {
        ASEC_PUF,
        ACS,
    }
    # The main transfer ran: every ACS row carries every plan target.
    for entity, families in _FIXTURE_TRANSFER_PLAN.items():
        table = frame.table(entity)
        acs_rows = table[spine_column(entity)].eq(ACS)
        assert acs_rows.any(), entity
        for targets in families.values():
            for target in targets:
                assert table.loc[acs_rows, target].notna().all(), (entity, target)
    column_types = {
        str(dtype) for entity in frame.entities for dtype in frame.table(entity).dtypes
    }
    assert {"bool", "float64", "int64", "str"} <= column_types
    written = tmp_path / "staging.h5"
    expected = tmp_path / "whole-table-staging.h5"

    # The export estimate refuses a column type the write does not store.
    builder._preflight_staging_export(frame)
    builder._write_dataset(frame, written, period=2024)
    _whole_table_write(frame, expected, period=2024)

    _assert_same_decoded_file(written, expected)
    _assert_same_stored_columns(written, expected)


def _row_range_requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Record every row range the H5 writer asks the staging tool for."""

    requests: list[tuple] = []
    real_writer = h5_io.write_fixed_frame_table

    def recording_writer(store, key, columns, *, row_values, **options):
        def recorded_row_values(names, start, stop):
            requests.append((key, tuple(names), start, stop))
            return row_values(names, start, stop)

        return real_writer(
            store, key, columns, row_values=recorded_row_values, **options
        )

    monkeypatch.setattr(h5_io, "write_fixed_frame_table", recording_writer)
    return requests


def test_number_and_boolean_arrays_are_written_in_row_ranges_of_the_range_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder_module()
    frame = _staging_frame(households=200, wide_person_columns=8)
    range_bytes = 4 * 1024
    monkeypatch.setattr(builder, "_STAGING_EXPORT_RANGE_BYTES", range_bytes)
    requests = _row_range_requests(monkeypatch)

    builder._write_dataset(frame, tmp_path / "staging.h5", period=2024)

    assert requests
    person_rows = frame.n("person")
    float_columns = [
        column
        for column in frame.table("person").columns
        if frame.table("person")[column].dtype == np.dtype(np.float64)
    ]
    float_requests = [
        (start, stop)
        for key, names, start, stop in requests
        if key == "person" and set(names) == set(float_columns)
    ]
    # The widest array (the person table's float64 columns) is asked for in
    # ranges of at most range_bytes, covering every row once.
    assert float_requests
    assert all(
        (stop - start) * 8 * len(float_columns) <= range_bytes
        for start, stop in float_requests
    )
    assert float_requests[0][0] == 0
    assert float_requests[-1][1] == person_rows
    assert all(
        previous[1] == following[0]
        for previous, following in zip(float_requests, float_requests[1:], strict=False)
    )
    assert max(stop - start for _, _, start, stop in requests) < person_rows


def _traced_write_peak(write, frame: Frame, path: Path) -> int:
    path.unlink(missing_ok=True)
    tracemalloc.start()
    try:
        write(frame, path, period=2024)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak


def test_widening_the_person_table_barely_raises_the_write_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_STAGING_EXPORT_RANGE_BYTES", 1024 * 1024)
    narrow = _staging_frame(households=25_000, wide_person_columns=20)
    wide = _staging_frame(households=25_000, wide_person_columns=60)
    added_bytes = 40 * 8 * wide.n("person")

    narrow_peak = _traced_write_peak(
        builder._write_dataset, narrow, tmp_path / "narrow.h5"
    )
    wide_peak = _traced_write_peak(builder._write_dataset, wide, tmp_path / "wide.h5")
    whole_narrow_peak = _traced_write_peak(
        _whole_table_write, narrow, tmp_path / "whole-narrow.h5"
    )
    whole_wide_peak = _traced_write_peak(
        _whole_table_write, wide, tmp_path / "whole-wide.h5"
    )

    # The whole-table write copies the added columns; the row-range write
    # holds about one 1 MiB range of them.
    assert whole_wide_peak - whole_narrow_peak > added_bytes
    assert wide_peak - narrow_peak < added_bytes / 10


def test_a_stored_value_that_differs_from_the_frame_is_refused_and_no_file_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_builder_module()
    frame = _staging_frame()
    output = tmp_path / "staging.h5"
    output.write_bytes(b"an earlier staging file")
    real_writer = h5_io.write_fixed_frame_table

    def writer_storing_other_incomes(store, key, columns, *, row_values, **options):
        def shifted_row_values(names, start, stop):
            values = dict(row_values(names, start, stop))
            if "employment_income" in values:
                values["employment_income"] = values["employment_income"] + 1.0
            return values

        return real_writer(
            store, key, columns, row_values=shifted_row_values, **options
        )

    monkeypatch.setattr(h5_io, "write_fixed_frame_table", writer_storing_other_incomes)

    with pytest.raises(RuntimeError, match="employment_income"):
        builder._write_dataset(frame, output, period=2024)

    assert list(tmp_path.iterdir()) == []


def _with_first_present_value_changed(values):
    """A copy of ``values`` whose first non-missing value is another of its
    kind: a Boolean negated, a string extended."""

    changed = values.copy()
    present = np.flatnonzero(~pd.isna(np.asarray(changed, dtype=object)))
    position = int(present[0])
    current = (
        changed.iloc[position] if isinstance(changed, pd.Series) else changed[position]
    )
    replacement = (
        not current if isinstance(current, (bool, np.bool_)) else f"{current}-changed"
    )
    if isinstance(changed, pd.Series):
        changed.iloc[position] = replacement
    else:
        changed[position] = replacement
    return changed


@pytest.mark.parametrize(
    "column",
    [
        "spine",
        "county_fips",
        "occupation_label",
        "is_snap_abawd_discretionary_exempt",
        "would_claim_wic",
    ],
)
def test_a_stored_string_or_object_value_that_differs_from_the_frame_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    builder = _load_builder_module()
    frame = _staging_frame()
    output = tmp_path / "staging.h5"
    real_writer = h5_io.write_fixed_frame_table

    def writer_storing_another_value(store, key, columns, *, whole_columns, **options):
        def changed_whole_columns(names):
            values = dict(whole_columns(names))
            if column in values:
                values[column] = _with_first_present_value_changed(values[column])
            return values

        return real_writer(
            store, key, columns, whole_columns=changed_whole_columns, **options
        )

    monkeypatch.setattr(h5_io, "write_fixed_frame_table", writer_storing_another_value)

    with pytest.raises(RuntimeError, match=column):
        builder._write_dataset(frame, output, period=2024)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "values",
    [
        pd.array(["a", None] * 23, dtype="string"),
        pd.to_datetime(["2024-01-01"] * 46),
        np.full(46, 1 + 2j),
    ],
    ids=["string-with-pd-na", "datetime", "complex-number"],
)
def test_a_column_type_the_row_range_write_does_not_store_is_refused(
    tmp_path: Path, values
) -> None:
    builder = _load_builder_module()
    frame = _staging_frame()
    frame = frame.with_columns("person", odd_column=values)
    output = tmp_path / "staging.h5"

    with pytest.raises(TypeError, match="person.odd_column"):
        builder._preflight_staging_export(frame)
    with pytest.raises(TypeError, match="person.odd_column"):
        builder._write_dataset(frame, output, period=2024)

    assert list(tmp_path.iterdir()) == []


def test_a_household_weight_column_on_the_household_table_is_refused(
    tmp_path: Path,
) -> None:
    builder = _load_builder_module()
    frame = _staging_frame()
    frame = frame.with_columns("household", household_weight=1.0)

    with pytest.raises(RuntimeError, match="household_weight"):
        builder._write_dataset(frame, tmp_path / "staging.h5", period=2024)

    assert list(tmp_path.iterdir()) == []


def _resident_bytes(frame: Frame) -> int:
    resident = sum(
        int(frame.table(entity).memory_usage(index=True, deep=True).sum())
        for entity in frame.entities
    )
    resident += sum(
        frame.weights_for(entity).values.nbytes for entity in frame.weighted_entities
    )
    return resident + int(frame.strata.memory_usage(index=True, deep=True))


def test_export_estimate_counts_row_ranges_instead_of_whole_table_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_STAGING_EXPORT_RANGE_BYTES", 1024 * 1024)
    frame = _staging_frame(households=25_000, wide_person_columns=60)
    person_bytes = int(frame.table("person").memory_usage(index=True, deep=True).sum())

    estimate = builder._preflight_staging_export(frame)

    # The whole-table write's estimate added twice the largest table and a
    # copy of the household table to the frame; the row-range write adds a
    # few row ranges and the largest column written whole. Both add the same
    # fixed allowance.
    variable_part = estimate - builder._STAGING_EXPORT_FIXED_OVERHEAD_BYTES
    assert variable_part >= _resident_bytes(frame)
    assert variable_part < _resident_bytes(frame) + person_bytes


@pytest.mark.parametrize(
    "frame_options",
    [
        {"households": 25_000, "wide_person_columns": 60},
        {"households": 25_000, "string_person_columns": 12},
    ],
    ids=["wide-numbers", "many-strings"],
)
def test_export_estimate_covers_the_traced_write_peak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame_options: dict[str, int],
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_STAGING_EXPORT_RANGE_BYTES", 1024 * 1024)
    frame = _staging_frame(**frame_options)

    estimate = builder._preflight_staging_export(frame)
    peak = _traced_write_peak(builder._write_dataset, frame, tmp_path / "staging.h5")

    assert peak <= (
        estimate - builder._STAGING_EXPORT_FIXED_OVERHEAD_BYTES - _resident_bytes(frame)
    )
