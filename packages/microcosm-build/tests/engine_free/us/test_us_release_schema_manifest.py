"""The release schema manifest: description, round trips, diffs and Markdown."""

from __future__ import annotations

import json
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import materialize
from test_support.microcosm_build.us_county_files import (
    FakeDataset,
    fake_microsimulation_class,
    fake_system,
    load_tool,
    population_tables,
    write_population_h5,
)

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

_SETTINGS = settings(
    max_examples=40,
    deadline=None,
    derandomize=True,
    # Generation is slow only on a loaded host.
    suppress_health_check=[
        HealthCheck.function_scoped_fixture,
        HealthCheck.too_slow,
        HealthCheck.data_too_large,
    ],
)


@pytest.fixture(scope="module")
def manifest_tool():
    return load_tool("us_release_schema_manifest")


@pytest.fixture(scope="module")
def measures_tool():
    return load_tool("us_household_measures")


# ---------------------------------------------------------------------------
# Generated tables and manifests
# ---------------------------------------------------------------------------

_DTYPES = ("int64", "float64", "bool", "str", "float32", "int16")


@st.composite
def _frames(draw, max_rows: int = 30):
    rows = draw(st.integers(1, max_rows))
    n_columns = draw(st.integers(1, 6))
    data = {}
    for index in range(n_columns):
        kind = draw(st.sampled_from(("int64", "float64", "bool", "str")))
        name = f"c{index}_{kind}"
        if kind == "int64":
            data[name] = np.asarray(
                draw(st.lists(st.integers(-1000, 1000), min_size=rows, max_size=rows)),
                dtype=np.int64,
            )
        elif kind == "bool":
            data[name] = np.asarray(
                draw(st.lists(st.booleans(), min_size=rows, max_size=rows)), dtype=bool
            )
        elif kind == "float64":
            values = draw(
                st.lists(
                    st.one_of(st.none(), st.floats(-1e6, 1e6)),
                    min_size=rows,
                    max_size=rows,
                )
            )
            data[name] = np.asarray(
                [np.nan if value is None else value for value in values], np.float64
            )
        else:
            values = draw(
                st.lists(
                    st.one_of(st.none(), st.sampled_from(["06001", "36061", "x"])),
                    min_size=rows,
                    max_size=rows,
                )
            )
            data[name] = pd.Series(values, dtype="str")
    return pd.DataFrame(data)


@st.composite
def _manifests(draw):
    tables = draw(
        st.lists(
            st.sampled_from(["person", "household", "tax_unit", "spm_unit", "family"]),
            min_size=1,
            max_size=5,
            unique=True,
        )
    )
    entry_tables = []
    for table in tables:
        names = draw(
            st.lists(
                st.from_regex(r"[a-z][a-z_]{0,11}", fullmatch=True),
                min_size=1,
                max_size=8,
                unique=True,
            )
        )
        entry_tables.append(
            {
                "name": table,
                "storage": "table",
                "rows": draw(st.integers(0, 10**7)),
                "columns": [
                    {
                        "name": name,
                        "dtype": draw(st.sampled_from(_DTYPES)),
                        "null_count": draw(st.integers(0, 100)),
                    }
                    for name in names
                ],
            }
        )
    return {
        "name": "release.h5",
        "format": "hdf5",
        "sha256": "0" * 64,
        "size_bytes": draw(st.integers(0, 10**10)),
        "tables": entry_tables,
        "other_keys": [
            {
                "key": "_time_period",
                "pandas_type": "series_table",
                "rows": 1,
                "value": 2026,
            }
        ],
    }


# ---------------------------------------------------------------------------
# Describing files
# ---------------------------------------------------------------------------


@_SETTINGS
@given(_frames(), _frames(), st.integers(1, 7), st.booleans())
def test_h5_description_matches_pandas_whatever_the_chunking(
    manifest_tool, tmp_path_factory, person, household, chunk, data_columns
):
    path = tmp_path_factory.mktemp("h5") / "f.h5"
    with pd.HDFStore(str(path), mode="w") as store:
        store.put(
            "household",
            household,
            format="table",
            data_columns=True if data_columns else None,
        )
        store.put(
            "person",
            person,
            format="table",
            data_columns=True if data_columns else None,
        )
        store.put("_time_period", pd.Series([2027]), format="table")
    entry = manifest_tool.describe_h5(path, chunk_rows=chunk)

    assert [table["name"] for table in entry["tables"]] == ["person", "household"]
    assert entry["other_keys"] == [
        {"key": "_time_period", "pandas_type": "series_table", "rows": 1, "value": 2027}
    ]
    for table in entry["tables"]:
        whole = pd.read_hdf(path, table["name"])
        assert table["rows"] == len(whole)
        assert table["storage"] == "table"
        assert [column["name"] for column in table["columns"]] == list(whole.columns)
        for column in table["columns"]:
            assert column["dtype"] == str(whole[column["name"]].dtype)
            assert column["null_count"] == int(whole[column["name"]].isna().sum())
            assert "logical_dtype" not in column


@pytest.mark.parametrize("layout", ["table", "table_data_columns", "fixed"])
@_SETTINGS
@example(3, ["06001", "06001", "06001"], 3)
@given(
    st.integers(1, 8),
    st.lists(st.sampled_from(["06001", "36061", "x"]), min_size=1, max_size=8),
    st.integers(1, 9),
)
def test_missing_string_chunks_and_mixed_object_blocks_match_whole_reads(
    manifest_tool, tmp_path_factory, layout, missing, strings, chunk
):
    """Inference is per column on whole reads, even across mixed object blocks."""
    table = pd.DataFrame({"s": pd.Series([None] * missing + strings, dtype=object)})
    if layout == "fixed":
        table["b"] = pd.Series([True] * missing + [None] * len(strings), dtype=object)
    path = tmp_path_factory.mktemp("inferred") / "f.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "person",
            table,
            format="fixed" if layout == "fixed" else "table",
            data_columns=True if layout == "table_data_columns" else None,
        )
    (actual,) = manifest_tool.describe_h5(path, chunk_rows=chunk)["tables"]
    whole = pd.read_hdf(path, "person")
    for column in actual["columns"]:
        assert column["dtype"] == str(whole[column["name"]].dtype)
        assert column["null_count"] == int(whole[column["name"]].isna().sum())


def test_default_read_selects_each_fixed_table_once(
    manifest_tool, tmp_path, monkeypatch
):
    path = tmp_path / "fixed.h5"
    mixed = pd.DataFrame(
        {
            "s": pd.Series([None, "x"], dtype=object),
            "b": pd.Series([True, None], dtype=object),
        }
    )
    with pd.HDFStore(path, mode="w") as store:
        for key in ("person", "household"):
            store.put(key, mixed, format="fixed")

    selected = []
    original_select = pd.HDFStore.select

    def record_select(store, key, *args, **kwargs):
        selected.append(key)
        return original_select(store, key, *args, **kwargs)

    monkeypatch.setattr(pd.HDFStore, "select", record_select)
    manifest_tool.describe_h5(path)
    assert selected == ["person", "household"]


def test_frame_codec_booleans_get_a_logical_dtype(manifest_tool, tmp_path):
    table = pd.DataFrame(
        {
            "person_id": np.arange(5, dtype=np.int64),
            "flag": pd.array([True, None, False, None, True], dtype="boolean"),
        }
    )
    path = tmp_path / "codec.h5"
    with pd.HDFStore(str(path), mode="w") as store:
        materialize.put_frame_table(
            store, "person", table, preferred_format="table", data_columns=True
        )
    entry = manifest_tool.describe_h5(path, chunk_rows=2)
    (person,) = entry["tables"]
    assert person["storage"] == "fixed"
    assert person["rows"] == 5
    flag = person["columns"][1]
    assert flag == {
        "name": "flag",
        "dtype": "object",
        "null_count": 2,
        "logical_dtype": "boolean",
    }


@_SETTINGS
@given(
    st.lists(st.one_of(st.none(), st.booleans()), min_size=1, max_size=25).filter(
        lambda values: None in values
    ),
    _frames(max_rows=1),
    st.integers(1, 9),
)
def test_fixed_tables_count_rows_whatever_block_comes_first(
    manifest_tool, tmp_path_factory, flags, extra, chunk
):
    """A fixed frame whose first block holds objects still counts every row.

    pandas' fixed storer reports its first block's physical leading dimension
    as ``shape[0]``. A pickled object block has one stored item, whatever the
    frame's row count.
    """
    rows = len(flags)
    table = pd.DataFrame({"flag": pd.array(flags, dtype="boolean")})
    for name in extra.columns:
        table[name] = np.resize(extra[name].to_numpy(), rows)
    path = tmp_path_factory.mktemp("fixed") / "f.h5"
    with pd.HDFStore(str(path), mode="w") as store:
        materialize.put_frame_table(
            store, "person", table, preferred_format="table", data_columns=True
        )
    (person,) = manifest_tool.describe_h5(path, chunk_rows=chunk)["tables"]
    whole = pd.read_hdf(path, "person")
    assert person["storage"] == "fixed"
    assert person["rows"] == rows == len(whole)
    for column in person["columns"]:
        assert column["dtype"] == str(whole[column["name"]].dtype)
        assert column["null_count"] == int(whole[column["name"]].isna().sum())
    assert person["columns"][0]["logical_dtype"] == "boolean"
    assert person["columns"][0]["null_count"] == flags.count(None)


@pytest.mark.parametrize("chunk", [1000, 1500, 4000, 7])
def test_a_long_run_of_missing_codec_booleans_reads_as_object(
    manifest_tool, tmp_path, chunk
):
    """A chunk where the column is all missing reads as ``str`` in pandas 3.

    The manifest reads fixed frames whole, preserving pandas' inference for
    the entire object column.
    """
    flags = [True] * 1000 + [None] * 2000 + [False] * 1000
    table = pd.DataFrame(
        {"flag": pd.array(flags, dtype="boolean"), "x": np.arange(4000)}
    )
    path = tmp_path / "codec.h5"
    with pd.HDFStore(str(path), mode="w") as store:
        materialize.put_frame_table(
            store, "person", table, preferred_format="table", data_columns=True
        )
    (person,) = manifest_tool.describe_h5(path, chunk_rows=chunk)["tables"]
    assert str(pd.read_hdf(path, "person")["flag"].dtype) == "object"
    assert person["rows"] == 4000
    assert person["columns"][0] == {
        "name": "flag",
        "dtype": "object",
        "null_count": 2000,
        "logical_dtype": "boolean",
    }


def test_the_local_release_layout(manifest_tool, tmp_path):
    """The layout ``h5_io.write_nullable_us_h5`` gives the local release.

    Fixed-format entity tables (nullable booleans under the frame codec),
    ``_time_period`` and the JSON ``_populace_staging_metadata`` row as
    table-format series, and string root attributes. Only the entities are
    tables; the rest is file metadata.
    """
    tables = population_tables([3, 1, 2], tax_unit_splits=[True, False, True])
    tables["person"]["is_blind"] = pd.array(
        [True, None, False, None, False, True], dtype="boolean"
    )
    metadata = json.dumps({"artifact_kind": "calibrated_local_area_artifact"})
    path = tmp_path / "microcosm_us_2026_acs_local.h5"
    with pd.HDFStore(str(path), mode="w") as store:
        for entity, frame in tables.items():
            materialize.put_frame_table(store, entity, frame, preferred_format="fixed")
        store.put("_time_period", pd.Series([2026]), format="table")
        store.put("_populace_staging_metadata", pd.Series([metadata]), format="table")
        store.get_node("/")._v_attrs["block_v1_crosswalk_sha256"] = "ab" * 32
        store.get_node("/")._v_attrs["long_note"] = "x" * 5_000
    entry = manifest_tool.describe_h5(path, chunk_rows=2)

    assert [table["name"] for table in entry["tables"]] == list(
        manifest_tool.ENTITY_ORDER
    )
    assert entry["other_keys"] == [
        {
            "key": "_populace_staging_metadata",
            "pandas_type": "series_table",
            "rows": 1,
            "value": metadata,
        },
        {
            "key": "_time_period",
            "pandas_type": "series_table",
            "rows": 1,
            "value": 2026,
        },
    ]
    assert entry["root_attributes"] == {
        "block_v1_crosswalk_sha256": "ab" * 32,
        "long_note": "<str, not shown>",
    }
    for table in entry["tables"]:
        whole = pd.read_hdf(path, table["name"])
        assert table["storage"] == "fixed"
        assert table["rows"] == len(whole)
        assert [c["name"] for c in table["columns"]] == list(whole.columns)
        for column in table["columns"]:
            assert column["dtype"] == str(whole[column["name"]].dtype)
            assert column["null_count"] == int(whole[column["name"]].isna().sum())
    person = entry["tables"][0]
    blind = next(c for c in person["columns"] if c["name"] == "is_blind")
    assert blind["logical_dtype"] == "boolean" and blind["null_count"] == 2
    markdown = manifest_tool.render_markdown(manifest_tool.build_manifest([entry]))
    assert "## Metadata" in markdown
    assert "root attribute `block_v1_crosswalk_sha256`" in markdown


def test_the_codec_attribute_is_the_frames(manifest_tool):
    assert (
        manifest_tool.FRAME_TABLE_CODEC_ATTR
        == materialize._PYTABLES_FRAME_TABLE_CODEC_ATTR
    )


def test_a_measures_sidecar_is_described_with_its_declared_dtypes(
    manifest_tool, measures_tool, tmp_path
):
    tables = population_tables([2, 1, 3])
    h5 = write_population_h5(tables, tmp_path / "c.h5", year=2026)
    measures_tool.run_compute(
        h5,
        engine_factory=lambda: (
            fake_microsimulation_class(),
            FakeDataset,
            fake_system(),
        ),
        log=lambda message: None,
    )
    sidecar, _ = measures_tool.sidecar_paths(h5)
    entry = manifest_tool.describe_csv(sidecar)
    (table,) = entry["tables"]
    assert table["name"] == "household_measures"
    assert table["rows"] == 3
    assert [(c["name"], c["dtype"]) for c in table["columns"]] == list(
        measures_tool.SIDECAR_COLUMNS
    )
    assert all(column["null_count"] == 0 for column in table["columns"])


@_SETTINGS
@given(st.lists(st.integers(-1000, 1000), min_size=1, max_size=12, unique=True))
def test_sidecar_declared_dtypes_override_csv_integer_inference(
    manifest_tool, measures_tool, tmp_path_factory, ids
):
    path = tmp_path_factory.mktemp("declared") / "x.household_measures.csv.gz"
    table = pd.DataFrame(
        {
            name: np.asarray(ids, dtype=dtype)
            for name, dtype in measures_tool.SIDECAR_COLUMNS
        }
    )
    table.to_csv(path, index=False, float_format="%.0f")
    (actual,) = manifest_tool.describe_csv(path, chunk_rows=1)["tables"]
    assert [(c["name"], c["dtype"]) for c in actual["columns"]] == list(
        measures_tool.SIDECAR_COLUMNS
    )


@_SETTINGS
@given(
    st.sampled_from(["int64", "float32", "object", "str"]),
    st.integers(1, 10),
)
def test_empty_fixed_frames_and_metadata_series_have_zero_rows(
    manifest_tool, tmp_path_factory, dtype, chunk
):
    path = tmp_path_factory.mktemp("empty") / "f.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", pd.DataFrame({"x": pd.Series([], dtype=dtype)}))
        store.put("_empty", pd.Series([], dtype=dtype))
    entry = manifest_tool.describe_h5(path, chunk_rows=chunk)
    (table,) = entry["tables"]
    assert table["rows"] == 0
    assert table["columns"] == [
        {
            "name": "x",
            "dtype": str(pd.read_hdf(path, "person")["x"].dtype),
            "null_count": 0,
        }
    ]
    assert entry["other_keys"] == [
        {"key": "_empty", "pandas_type": "series", "rows": 0}
    ]


@_SETTINGS
@given(st.integers(1, 10), st.integers(1, 5))
def test_underscore_frames_are_metadata_even_with_rows(
    manifest_tool, tmp_path_factory, rows, chunk
):
    path = tmp_path_factory.mktemp("metadata") / "f.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("_private", pd.DataFrame({"value": range(rows)}))
    entry = manifest_tool.describe_h5(path, chunk_rows=chunk)
    assert entry["tables"] == []
    assert entry["other_keys"] == [
        {"key": "_private", "pandas_type": "frame", "rows": rows, "columns": ["value"]}
    ]


@_SETTINGS
@given(
    st.sampled_from(
        [
            "not-json",
            "null",
            "[]",
            "{}",
            '{"codec_version": 1, "nullable_boolean_columns": "flag"}',
            '{"codec_version": 1, "nullable_boolean_columns": [1]}',
            '{"codec_version": 2, "nullable_boolean_columns": ["flag"]}',
            '{"codec_version": true, "nullable_boolean_columns": ["flag"]}',
            '{"codec_version": 1, "nullable_boolean_columns": []}',
            '{"codec_version": 1, "nullable_boolean_columns": ["flag", "flag"]}',
        ]
    )
)
def test_malformed_codec_metadata_always_refuses(manifest_tool, raw):
    storer = SimpleNamespace(
        attrs=SimpleNamespace(**{manifest_tool.FRAME_TABLE_CODEC_ATTR: raw})
    )
    with pytest.raises(manifest_tool.ManifestError, match="malformed frame codec"):
        manifest_tool._codec_columns(storer, "person")


@_SETTINGS
@given(st.integers(-1000, 1000), st.booleans())
def test_non_string_and_multiindex_column_names_refuse_as_manifest_error(
    manifest_tool, tmp_path_factory, label, multiindex
):
    columns = pd.MultiIndex.from_tuples([("x", label)]) if multiindex else [label]
    path = tmp_path_factory.mktemp("names") / "f.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", pd.DataFrame([[1]], columns=columns))
    with pytest.raises(manifest_tool.ManifestError, match="string column names"):
        manifest_tool.describe_h5(path, chunk_rows=1)


@pytest.mark.parametrize("layout", ["fixed", "table"])
@_SETTINGS
@given(st.integers(1, 20), st.integers(1, 8))
def test_reader_row_count_must_match_the_storer(
    manifest_tool, tmp_path_factory, monkeypatch, layout, rows, chunk
):
    path = tmp_path_factory.mktemp("rows") / "f.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", pd.DataFrame({"x": range(rows)}), format=layout)
    original_select = pd.HDFStore.select

    def incomplete_read(store, *args, **kwargs):
        frame = original_select(store, *args, **kwargs)
        return frame.iloc[:-1] if len(frame) else frame

    with monkeypatch.context() as patch:
        patch.setattr(pd.HDFStore, "select", incomplete_read)
        with pytest.raises(manifest_tool.ManifestError, match="its storer says"):
            manifest_tool.describe_h5(path, chunk_rows=chunk)


def _write_identity_input(path, column):
    frame = pd.DataFrame({column: range(2), "y": [None, 1.0]})
    if path.suffix == ".h5":
        with pd.HDFStore(path, mode="w") as store:
            store.put("person", frame)
    else:
        frame.to_csv(path, index=False)


@pytest.mark.parametrize("suffix", [".h5", ".csv"])
def test_replacement_after_first_hash_refuses(
    manifest_tool, tmp_path, monkeypatch, suffix
):
    path = tmp_path / f"original{suffix}"
    replacement = tmp_path / f"replacement{suffix}"
    _write_identity_input(path, "x")
    _write_identity_input(replacement, "z")
    original_hash = manifest_tool.sha256_file

    def replace_after_hash(file_path):
        digest = original_hash(file_path)
        if replacement.exists():
            replacement.replace(path)
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(manifest_tool, "sha256_file", replace_after_hash)
        with pytest.raises(manifest_tool.ManifestError, match="changed") as error:
            manifest_tool.describe_file(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("suffix", [".h5", ".csv"])
def test_file_identity_brackets_the_read(manifest_tool, tmp_path, monkeypatch, suffix):
    path = tmp_path / f"f{suffix}"
    _write_identity_input(path, "x")
    events = []
    original_hash = manifest_tool.sha256_file
    original_stat = Path.stat
    reader_name = "HDFStore" if suffix == ".h5" else "read_csv"
    original_reader = getattr(pd, reader_name)

    def record_hash(file_path):
        result = original_hash(file_path)
        events.append("sha256")
        return result

    def record_stat(file_path, *args, **kwargs):
        result = original_stat(file_path, *args, **kwargs)
        if file_path == path:
            events.append("size")
        return result

    @contextmanager
    def read_after_identity(*args, **kwargs):
        assert events[:2] == ["sha256", "size"]
        with original_reader(*args, **kwargs) as reader:
            yield reader
        events.append("closed")

    monkeypatch.setattr(manifest_tool, "sha256_file", record_hash)
    monkeypatch.setattr(Path, "stat", record_stat)
    monkeypatch.setattr(pd, reader_name, read_after_identity)
    entry = manifest_tool.describe_file(path)
    assert events[-2:] == ["closed", "sha256"]
    assert entry["sha256"] == original_hash(path)
    assert entry["size_bytes"] == original_stat(path).st_size
    (table,) = entry["tables"]
    assert table["columns"] == [
        {"name": "x", "dtype": "int64", "null_count": 0},
        {"name": "y", "dtype": "float64", "null_count": 1},
    ]


# ---------------------------------------------------------------------------
# Round trips and diffs
# ---------------------------------------------------------------------------


@_SETTINGS
@given(_manifests())
def test_a_manifest_round_trips_and_diffs_empty_against_itself(
    manifest_tool, tmp_path_factory, entry
):
    manifest = manifest_tool.build_manifest([entry])
    text = manifest_tool.manifest_json(manifest)
    assert json.loads(text) == manifest
    path = tmp_path_factory.mktemp("m") / "m.json"
    path.write_text(text)
    loaded = manifest_tool.load_manifest(path)
    assert loaded == manifest
    assert manifest_tool.manifest_json(loaded) == text

    diff = manifest_tool.diff_manifests(manifest, loaded, renames=())
    assert manifest_tool.diff_is_empty(diff)
    assert diff["declared_renames_not_applied"] == []

    column_list = tmp_path_factory.mktemp("c") / "columns.csv"
    column_list.write_text(manifest_tool.manifest_column_list(manifest))
    prior = manifest_tool.load_prior(column_list)
    assert manifest_tool.diff_is_empty(
        manifest_tool.diff_manifests(prior, manifest, renames=())
    )


@_SETTINGS
@given(_manifests(), st.data())
def test_the_diff_reports_exactly_the_set_differences(manifest_tool, entry, data):
    current = manifest_tool.build_manifest([entry])
    index = manifest_tool.column_index(current)
    keys = sorted(index)
    dropped = set(data.draw(st.lists(st.sampled_from(keys), unique=True)))
    retyped = set(data.draw(st.lists(st.sampled_from(keys), unique=True))) - dropped
    prior_entry = json.loads(json.dumps(entry))
    invented = set()
    for table in prior_entry["tables"]:
        columns = []
        for column in table["columns"]:
            key = (table["name"], column["name"])
            if key in dropped:
                continue
            if key in retyped:
                column["dtype"] = column["dtype"] + "_old"
            columns.append(column)
        name = f"zz_prior_only_{table['name']}"
        columns.append({"name": name, "dtype": "int64", "null_count": 0})
        invented.add((table["name"], name))
        table["columns"] = columns
    prior = manifest_tool.build_manifest([prior_entry])

    diff = manifest_tool.diff_manifests(prior, current, renames=())
    assert {(i["table"], i["column"]) for i in diff["added"]} == dropped
    assert {(i["table"], i["column"]) for i in diff["removed"]} == invented
    assert {(i["table"], i["column"]) for i in diff["dtype_changed"]} == retyped
    assert diff["renamed"] == []
    for item in diff["dtype_changed"]:
        assert item["dtype_before"] == item["dtype_after"] + "_old"


@_SETTINGS
@given(
    st.sets(st.sampled_from(["person", "household", "family", "tax_unit"])),
    st.sets(st.sampled_from(["person", "household", "family", "tax_unit"])),
)
def test_table_diffs_include_empty_tables_and_exact_set_differences(
    manifest_tool, before, after
):
    prior = manifest_tool.build_manifest([_entry(dict.fromkeys(before, []))])
    current = manifest_tool.build_manifest([_entry(dict.fromkeys(after, []))])
    diff = manifest_tool.diff_manifests(prior, current, renames=())
    assert diff["tables_added"] == sorted(after - before)
    assert diff["tables_removed"] == sorted(before - after)
    assert manifest_tool.diff_is_empty(diff) == (before == after)


@_SETTINGS
@given(st.from_regex(r"[a-z][a-z_]{0,11}", fullmatch=True))
def test_dtype_changes_keep_the_current_logical_dtype(manifest_tool, column):
    prior = manifest_tool.build_manifest([_entry({"person": [(column, "bool")]})])
    entry = _entry({"person": [(column, "object")]})
    entry["tables"][0]["columns"][0]["logical_dtype"] = "boolean"
    current = manifest_tool.build_manifest([entry])
    diff = manifest_tool.diff_manifests(prior, current, renames=())
    assert diff["dtype_changed"] == [
        {
            "table": "person",
            "column": column,
            "dtype_before": "bool",
            "dtype_after": "object",
            "logical_dtype_after": "boolean",
        }
    ]


def _entry(tables):
    return {
        "name": "f.h5",
        "format": "hdf5",
        "sha256": None,
        "size_bytes": 0,
        "tables": [
            {
                "name": name,
                "storage": "table",
                "rows": 1,
                "columns": [
                    {"name": column, "dtype": dtype, "null_count": 0}
                    for column, dtype in columns
                ],
            }
            for name, columns in tables.items()
        ],
        "other_keys": [],
    }


def test_the_wic_rename_and_the_weeks_worked_removal(manifest_tool, tmp_path):
    prior_csv = tmp_path / "sample_columns.csv"
    prior_csv.write_text(
        "table,column,dtype\n"
        "household,household_id,int64\n"
        "person,person_id,int64\n"
        "person,would_claim_wic,bool\n"
        "person,weeks_worked,float64\n"
        "person,age,float32\n"
    )
    current = manifest_tool.build_manifest(
        [
            _entry(
                {
                    "household": [("household_id", "int64")],
                    "person": [
                        ("person_id", "int64"),
                        ("takes_up_wic_if_eligible", "bool"),
                        ("age", "float64"),
                    ],
                }
            )
        ]
    )
    diff = manifest_tool.diff_manifests(manifest_tool.load_prior(prior_csv), current)
    assert diff["renamed"] == [
        {
            "table": "person",
            "from": "would_claim_wic",
            "to": "takes_up_wic_if_eligible",
            "dtype_before": "bool",
            "dtype_after": "bool",
            "reason": manifest_tool.DECLARED_RENAMES[0]["reason"],
        }
    ]
    assert diff["removed"] == [
        {"table": "person", "column": "weeks_worked", "dtype": "float64"}
    ]
    assert diff["added"] == []
    assert diff["dtype_changed"] == [
        {
            "table": "person",
            "column": "age",
            "dtype_before": "float32",
            "dtype_after": "float64",
        }
    ]
    markdown = manifest_tool.render_markdown({**current, "diff": diff})
    assert "### Columns renamed" in markdown
    assert "`would_claim_wic`" in markdown and "`takes_up_wic_if_eligible`" in markdown
    assert "### Columns removed" in markdown and "`weeks_worked`" in markdown


def test_the_social_security_renames(manifest_tool, tmp_path):
    """A projected year stores the four Social Security amounts under their
    ``_reported`` names; against a prior column list with the build names,
    each pair is a declared rename, not a removal and an addition."""

    from microcosm.data.us_stored_names import REPORTED_SOCIAL_SECURITY_NAMES

    prior_csv = tmp_path / "sample_columns.csv"
    prior_csv.write_text(
        "table,column,dtype\n"
        "person,person_id,int64\n"
        + "".join(
            f"person,{build_name},float64\n"
            for build_name in REPORTED_SOCIAL_SECURITY_NAMES
        )
    )
    current = manifest_tool.build_manifest(
        [
            _entry(
                {
                    "person": [
                        ("person_id", "int64"),
                        *(
                            (stored_name, "float64")
                            for stored_name in REPORTED_SOCIAL_SECURITY_NAMES.values()
                        ),
                    ]
                }
            )
        ]
    )

    diff = manifest_tool.diff_manifests(manifest_tool.load_prior(prior_csv), current)

    assert diff["removed"] == [] and diff["added"] == []
    assert sorted(
        (item["from"], item["to"], item["dtype_before"], item["dtype_after"])
        for item in diff["renamed"]
    ) == sorted(
        (build_name, stored_name, "float64", "float64")
        for build_name, stored_name in REPORTED_SOCIAL_SECURITY_NAMES.items()
    )
    assert all("policyengine-us" in item["reason"] for item in diff["renamed"])


@pytest.mark.parametrize(
    ("prior", "current", "why"),
    [
        ({"person": [("a", "bool")]}, {"person": [("a", "bool")]}, "no column 'from'"),
        (
            {"person": [("would_claim_wic", "bool")]},
            {"person": [("would_claim_wic", "bool")]},
            "still has 'from'",
        ),
        (
            {"person": [("would_claim_wic", "bool")]},
            {"person": [("age", "float64")]},
            "the current has no column 'to'",
        ),
        (
            {
                "person": [
                    ("would_claim_wic", "bool"),
                    ("takes_up_wic_if_eligible", "bool"),
                ]
            },
            {"person": [("takes_up_wic_if_eligible", "bool")]},
            "already has 'to'",
        ),
    ],
)
def test_a_declared_rename_that_does_not_apply_says_why(
    manifest_tool, prior, current, why
):
    diff = manifest_tool.diff_manifests(
        manifest_tool.build_manifest([_entry(prior)]),
        manifest_tool.build_manifest([_entry(current)]),
    )
    assert diff["renamed"] == []
    (item,) = [
        item
        for item in diff["declared_renames_not_applied"]
        if item["from"] == "would_claim_wic"
    ]
    assert why in item["why"]


@_SETTINGS
@given(
    st.lists(
        st.from_regex(r"[a-z][a-z_]{0,11}", fullmatch=True),
        min_size=3,
        max_size=3,
        unique=True,
    )
)
def test_a_rename_whose_destination_is_absent_explains_why(manifest_tool, names):
    source, target, other = names
    prior = manifest_tool.build_manifest([_entry({"person": [(source, "bool")]})])
    current = manifest_tool.build_manifest([_entry({"person": [(other, "bool")]})])
    diff = manifest_tool.diff_manifests(
        prior, current, renames=[{"table": "person", "from": source, "to": target}]
    )
    assert diff["renamed"] == []
    assert diff["declared_renames_not_applied"] == [
        {
            "table": "person",
            "from": source,
            "to": target,
            "why": "the current has no column 'to'",
        }
    ]


@pytest.mark.parametrize(
    "renames",
    [
        [{"table": "person", "from": "a", "to": "a"}],
        [
            {"table": "person", "from": "a", "to": "b"},
            {"table": "person", "from": "a", "to": "c"},
        ],
        [
            {"table": "person", "from": "a", "to": "b"},
            {"table": "person", "from": "b", "to": "c"},
        ],
        [{"table": "person", "from": "a"}],
        [{"table": "person", "from": "a", "to": "b", "extra": "x"}],
    ],
)
def test_malformed_rename_declarations_refuse(manifest_tool, renames):
    with pytest.raises(manifest_tool.ManifestError):
        manifest_tool.validate_renames(renames)


def test_extra_renames_load_from_a_file(manifest_tool, tmp_path):
    path = tmp_path / "renames.json"
    path.write_text(json.dumps([{"table": "tax_unit", "from": "x", "to": "y"}]))
    renames = manifest_tool.load_renames(path)
    declared = [item["from"] for item in manifest_tool.DECLARED_RENAMES]
    assert declared[0] == "would_claim_wic"
    assert [item["from"] for item in renames] == [*declared, "x"]


def test_a_table_named_in_two_files_refuses(manifest_tool):
    entry = _entry({"person": [("a", "int64")]})
    with pytest.raises(manifest_tool.ManifestError, match="appears in both"):
        manifest_tool.build_manifest([entry, {**entry, "name": "g.csv"}])


@_SETTINGS
@given(st.from_regex(r"[a-z][a-z_]{0,11}", fullmatch=True), st.sampled_from(_DTYPES))
def test_a_manifest_column_listed_twice_refuses(manifest_tool, name, dtype):
    entry = _entry({"person": [(name, dtype), (name, dtype)]})
    with pytest.raises(manifest_tool.ManifestError, match="listed twice"):
        manifest_tool.build_manifest([entry])


@_SETTINGS
@given(
    st.text(alphabet='abc,"\n', min_size=1, max_size=15).filter(
        lambda text: bool(text.strip()) and text == text.strip()
    ),
    st.sampled_from(["str", "object", "float64"]),
    st.booleans(),
    st.booleans(),
)
def test_column_lists_quote_csv_fields_and_accept_bom_and_suffix_case(
    manifest_tool, tmp_path_factory, name, dtype, bom, uppercase
):
    manifest = manifest_tool.build_manifest([_entry({name: [(name, dtype)]})])
    path = tmp_path_factory.mktemp("quoted") / (
        "prior.CSV" if uppercase else "prior.csv"
    )
    text = manifest_tool.manifest_column_list(manifest)
    path.write_text(("\ufeff" if bom else "") + text, encoding="utf-8")
    prior = manifest_tool.load_prior(path)
    assert manifest_tool.diff_is_empty(
        manifest_tool.diff_manifests(prior, manifest, renames=())
    )


@_SETTINGS
@given(st.from_regex(r"[a-z][a-z_]{0,11}", fullmatch=True))
def test_a_read_frame_with_duplicate_columns_refuses(manifest_tool, name):
    tally = manifest_tool._ColumnTally("person")
    with pytest.raises(manifest_tool.ManifestError, match="repeats a column name"):
        tally.add(pd.DataFrame([[1, 2]], columns=[name, name]))


@pytest.mark.parametrize(
    "text",
    [
        "table,column\nperson,a\n",
        "table,column,dtype\nperson,,int64\n",
        "table,column,dtype\nperson,a,int64,extra\n",
        "table,column,dtype\nperson,a\n",
    ],
)
def test_a_malformed_column_list_refuses(manifest_tool, tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(manifest_tool.ManifestError):
        manifest_tool.load_column_list(path)


def test_a_manifest_of_another_kind_refuses(manifest_tool, tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"kind": "something_else", "schema_version": 1}))
    with pytest.raises(manifest_tool.ManifestError, match="is not a"):
        manifest_tool.load_manifest(path)


# ---------------------------------------------------------------------------
# Markdown and the command line
# ---------------------------------------------------------------------------


@_SETTINGS
@given(_manifests())
def test_the_markdown_lists_every_column(manifest_tool, entry):
    manifest = manifest_tool.build_manifest([entry])
    markdown = manifest_tool.render_markdown(manifest)
    assert markdown == manifest_tool.render_markdown(manifest)
    for table in entry["tables"]:
        assert f"### `{table['name']}`" in markdown
        for column in table["columns"]:
            assert f"| `{column['name']}` | {column['dtype']} |" in markdown
    assert "No prior schema was given." in markdown


def test_the_cli_writes_json_and_markdown_and_never_overwrites(
    manifest_tool, measures_tool, tmp_path
):
    tables = population_tables([1, 2])
    h5 = write_population_h5(tables, tmp_path / "county_2027.h5", year=2027)
    measures_tool.run_compute(
        h5,
        engine_factory=lambda: (
            fake_microsimulation_class(),
            FakeDataset,
            fake_system(),
        ),
        log=lambda message: None,
    )
    sidecar, _ = measures_tool.sidecar_paths(h5)
    prior = tmp_path / "prior.csv"
    prior.write_text(
        "table,column,dtype\nperson,person_id,int64\nperson,weeks_worked,float64\n"
    )
    out_json, out_md = tmp_path / "out" / "m.json", tmp_path / "out" / "m.md"
    arguments = [
        "--h5", str(h5),
        "--sidecar", str(sidecar),
        "--prior", str(prior),
        "--output-json", str(out_json),
        "--output-md", str(out_md),
    ]  # fmt: skip
    assert manifest_tool.main(arguments) == 0
    manifest = manifest_tool.load_manifest(out_json)
    assert [entry["name"] for entry in manifest["files"]] == [
        "county_2027.h5",
        "county_2027.household_measures.csv.gz",
    ]
    tables_described = [t["name"] for e in manifest["files"] for t in e["tables"]]
    assert tables_described[-1] == "household_measures"
    assert {
        "table": "person",
        "column": "weeks_worked",
        "dtype": "float64",
    } in manifest["diff"]["removed"]
    assert out_md.read_text() == manifest_tool.render_markdown(manifest)
    with pytest.raises(FileExistsError):
        manifest_tool.main(arguments)


@_SETTINGS
@given(st.integers(0, 0o777))
def test_exclusive_manifest_writes_obey_the_umask(
    manifest_tool, tmp_path_factory, mask
):
    path = tmp_path_factory.mktemp("mode") / "m.json"
    previous = os.umask(mask)
    try:
        manifest_tool._write_exclusive(path, "{}\n")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~mask


@pytest.mark.parametrize("dangling", [False, True])
def test_exclusive_manifest_write_checks_existing_paths_before_writing(
    manifest_tool, tmp_path, monkeypatch, dangling
):
    path = tmp_path / "m.json"
    if dangling:
        path.symlink_to(tmp_path / "nonexistent-manifest-target")
    else:
        path.write_text("incumbent")

    def unexpected_link(*args):
        pytest.fail("an existing output reached the link layer")

    monkeypatch.setattr(manifest_tool.os, "link", unexpected_link)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        manifest_tool._write_exclusive(path, "replacement")
    assert path.is_symlink() if dangling else path.read_text() == "incumbent"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["m.json"]


def test_exclusive_manifest_link_refuses_a_destination_created_after_precheck(
    manifest_tool, tmp_path, monkeypatch
):
    path = tmp_path / "m.json"

    def create_destination(_size):
        path.write_text("racing incumbent")
        return "deterministic"

    monkeypatch.setattr(manifest_tool.secrets, "token_hex", create_destination)
    with pytest.raises(FileExistsError):
        manifest_tool._write_exclusive(path, "replacement")
    assert path.read_text() == "racing incumbent"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["m.json"]


def test_exclusive_manifest_write_preserves_a_colliding_temporary_path(
    manifest_tool, tmp_path, monkeypatch
):
    path = tmp_path / "m.json"
    temporary = tmp_path / ".m.json.deterministic.partial"
    temporary.write_text("another writer's temporary file")
    monkeypatch.setattr(
        manifest_tool.secrets, "token_hex", lambda _size: "deterministic"
    )
    with pytest.raises(FileExistsError):
        manifest_tool._write_exclusive(path, "replacement")
    assert temporary.read_text() == "another writer's temporary file"
    assert not path.exists()


def _cli_arguments(tmp_path, json_path=None, md_path=None):
    return [
        "--h5", str(tmp_path / "nonexistent-county-file.h5"),
        "--output-json", str(json_path or tmp_path / "m.json"),
        "--output-md", str(md_path or tmp_path / "m.md"),
    ]  # fmt: skip


@pytest.mark.parametrize("suffix", ["json", "md"])
@pytest.mark.parametrize("dangling", [False, True])
def test_cli_prechecks_each_output_before_describing_or_writing(
    manifest_tool, tmp_path, monkeypatch, suffix, dangling
):
    path = tmp_path / f"m.{suffix}"
    if dangling:
        path.symlink_to(tmp_path / "nonexistent-manifest-target")
    else:
        path.write_text("incumbent")

    def unexpected_work(*args, **kwargs):
        pytest.fail("an existing output reached description or writing")

    monkeypatch.setattr(manifest_tool, "emit", unexpected_work)
    monkeypatch.setattr(manifest_tool, "_write_exclusive", unexpected_work)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        manifest_tool.main(_cli_arguments(tmp_path))
    assert path.is_symlink() if dangling else path.read_text() == "incumbent"
    assert sorted(item.name for item in tmp_path.iterdir()) == [f"m.{suffix}"]


@pytest.mark.parametrize("alias", [False, True])
def test_cli_refuses_equal_output_paths_before_description(
    manifest_tool, tmp_path, monkeypatch, alias
):
    path = tmp_path / "m.json"
    md_path = tmp_path / "subdir" / ".." / "m.json" if alias else path

    def unexpected_description(**kwargs):
        pytest.fail("equal output paths reached description")

    monkeypatch.setattr(manifest_tool, "emit", unexpected_description)
    with pytest.raises(manifest_tool.ManifestError, match="must be different"):
        manifest_tool.main(_cli_arguments(tmp_path, path, md_path))
    assert list(tmp_path.iterdir()) == []


def test_cli_removes_json_if_markdown_write_fails(manifest_tool, tmp_path, monkeypatch):
    manifest = manifest_tool.build_manifest([])
    monkeypatch.setattr(manifest_tool, "emit", lambda **kwargs: manifest)
    original_write = manifest_tool._write_exclusive

    def fail_markdown(path, text):
        if path.suffix == ".md":
            assert (tmp_path / "m.json").is_file()
            raise OSError("simulated markdown write failure")
        original_write(path, text)

    monkeypatch.setattr(manifest_tool, "_write_exclusive", fail_markdown)
    with pytest.raises(OSError, match="simulated markdown write failure"):
        manifest_tool.main(_cli_arguments(tmp_path))
    assert list(tmp_path.iterdir()) == []
