"""The shared engine-tables materializer: typed weights are authoritative.

Both engine adapters delegate here, and country build runtimes without an
adapter class (the UK writer) call it directly, so this is the one place the
weight-column contract is enforced: any existing ``{entity}_weight`` column
is overwritten in place (preserving its position), an absent one is appended,
and a stale column can never override calibrated weights on export.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from microcosm.frame import (
    EntitySchema,
    Frame,
    WeightKind,
    Weights,
    engine_tables,
    materialize_nullable_booleans_for_pytables,
    nullable_boolean_values_and_mask,
    put_frame_table,
    read_frame_table,
    table_with_weights,
)
from test_support.microcosm_build.fragmented_tables import with_fragmented_table
from test_support.microcosm_frame.table_layouts import shares_memory


def _uk_frame(*, stale_weight_column: bool) -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.asarray([10, 11, 12], dtype="int64"),
            "person_benunit_id": np.asarray([1, 1, 2], dtype="int64"),
            "person_household_id": np.asarray([5, 5, 6], dtype="int64"),
            "age": [34.0, 3.0, 61.0],
        }
    )
    benunit = pd.DataFrame({"benunit_id": np.asarray([1, 2], dtype="int64")})
    household_columns: dict[str, object] = {
        "household_id": np.asarray([5, 6], dtype="int64"),
        "region": ["North East", "Wales"],
    }
    if stale_weight_column:
        # Deliberately wrong values, placed *between* other columns so the
        # in-place overwrite (position preserved) is observable.
        household_columns = {
            "household_id": np.asarray([5, 6], dtype="int64"),
            "household_weight": [1.0, 1.0],
            "region": ["North East", "Wales"],
        }
    household = pd.DataFrame(household_columns)
    return Frame(
        tables={"person": person, "benunit": benunit, "household": household},
        schema=EntitySchema(group_entities=("benunit", "household")),
        weights={
            "household": Weights(
                values=np.array([120.0, 250.0]), kind=WeightKind.DESIGN
            )
        },
    )


def test_stale_weight_column_is_overwritten_in_place() -> None:
    frame = _uk_frame(stale_weight_column=True)

    tables = engine_tables(frame)

    household = tables["household"]
    np.testing.assert_array_equal(
        household["household_weight"].to_numpy(), np.array([120.0, 250.0])
    )
    # Overwriting assigns in place: the column keeps its original position.
    assert list(household.columns) == ["household_id", "household_weight", "region"]
    # The frame's own table is untouched — the materializer copies.
    np.testing.assert_array_equal(
        frame.table("household")["household_weight"].to_numpy(), np.array([1.0, 1.0])
    )


def test_absent_weight_column_is_appended_and_order_follows_entities() -> None:
    frame = _uk_frame(stale_weight_column=False)

    tables = engine_tables(frame)

    assert list(tables) == ["person", "benunit", "household"]
    assert list(tables["household"].columns) == [
        "household_id",
        "region",
        "household_weight",
    ]
    # Only entities carrying explicit typed weights are materialized.
    assert "person_weight" not in tables["person"].columns
    assert "benunit_weight" not in tables["benunit"].columns


def test_weighted_entities_pin_rejects_unweighted_entity() -> None:
    frame = _uk_frame(stale_weight_column=False)

    pinned = engine_tables(frame, weighted_entities=("household",))
    np.testing.assert_array_equal(
        pinned["household"]["household_weight"].to_numpy(), np.array([120.0, 250.0])
    )

    # Inherited weights are never materialized implicitly: pinning an entity
    # without its own explicit vector raises, exactly as weights_for does.
    with pytest.raises(ValueError):
        engine_tables(frame, weighted_entities=("person",))


@pytest.mark.parametrize("stale_weight_column", [True, False])
def test_table_with_weights_is_the_table_engine_tables_gives(
    stale_weight_column: bool,
) -> None:
    frame = _uk_frame(stale_weight_column=stale_weight_column)

    household = table_with_weights(frame, "household")

    pd.testing.assert_frame_equal(
        household, engine_tables(frame)["household"], check_exact=True
    )
    # Only the weight column is new; the others are the frame's memory. The text
    # column is left out: pandas may hold it in pyarrow buffers, which even a
    # deep copy shares.
    compared = household.drop(columns="region")
    assert shares_memory(compared, frame.table("household")) == ["household_id"]


def test_table_with_weights_leaves_the_frame_unchanged() -> None:
    frame = _uk_frame(stale_weight_column=True)
    before = frame.table("household").copy(deep=True)

    household = table_with_weights(frame, "household")
    household["region"] = "London"
    household.loc[0, "household_weight"] = -1.0

    pd.testing.assert_frame_equal(frame.table("household"), before)
    np.testing.assert_array_equal(
        frame.weights_for("household").values, np.array([120.0, 250.0])
    )


def test_table_with_weights_resolves_an_inherited_weight() -> None:
    frame = _uk_frame(stale_weight_column=False)

    person = table_with_weights(frame, "person")

    assert person["person_weight"].tolist() == [120.0, 120.0, 250.0]
    assert "person_weight" not in frame.table("person")


def test_table_with_weights_adds_to_a_fragmented_table_without_a_warning() -> None:
    frame = with_fragmented_table(_uk_frame(stale_weight_column=False), "household")

    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        weighted = table_with_weights(frame, "household")

    assert weighted["household_weight"].tolist() == [120.0, 250.0]


def test_simple_schema_bundle_matches_typed_weights(make_bundle) -> None:
    bundle = make_bundle(kind=WeightKind.CALIBRATED)

    tables = engine_tables(bundle)

    np.testing.assert_array_equal(
        tables["household"]["household_weight"].to_numpy(),
        bundle.weights_for("household").values,
    )


def test_nullable_boolean_values_are_canonical_under_the_null_mask() -> None:
    series = pd.Series([True, pd.NA, False], dtype="boolean")

    values, mask = nullable_boolean_values_and_mask(series)

    assert values.dtype == np.dtype(np.bool_)
    assert (
        values.tobytes() == np.asarray([True, False, False], dtype=np.bool_).tobytes()
    )
    np.testing.assert_array_equal(mask, np.asarray([False, True, False]))


def test_pytables_boolean_materialization_is_lossless_and_non_mutating() -> None:
    source = pd.DataFrame(
        {
            "native": np.asarray([False, True, False], dtype=np.bool_),
            "complete": pd.Series([True, False, True], dtype="boolean"),
            "missing": pd.Series([True, pd.NA, False], dtype="boolean"),
        }
    )
    before = source.copy(deep=True)

    materialized = materialize_nullable_booleans_for_pytables(source)

    pd.testing.assert_frame_equal(source, before, check_exact=True, check_dtype=True)
    assert materialized.table is not source
    assert materialized.nullable_columns == ("complete", "missing")
    assert materialized.missing_columns == ("missing",)
    assert materialized.table["native"].dtype == np.dtype(np.bool_)
    assert materialized.table["complete"].dtype == np.dtype(np.bool_)
    assert materialized.table["complete"].to_numpy(copy=False).tobytes() == (
        source["complete"].to_numpy(dtype=np.bool_, copy=False).tobytes()
    )
    assert materialized.table["missing"].dtype == np.dtype(object)
    assert materialized.table["missing"].tolist() == [True, pd.NA, False]
    assert materialized.hdf_format("table") == "fixed"
    assert materialized.hdf_format("fixed") == "fixed"


def test_pytables_writer_uses_native_bool_or_fixed_explicit_na(tmp_path) -> None:
    pytest.importorskip("tables")
    path = tmp_path / "nullable-booleans.h5"
    complete = pd.DataFrame({"flag": pd.Series([True, False, True], dtype="boolean")})
    missing = pd.DataFrame({"flag": pd.Series([True, pd.NA, False], dtype="boolean")})

    with pd.HDFStore(path, mode="w") as store:
        put_frame_table(
            store,
            "complete",
            complete,
            preferred_format="table",
            data_columns=True,
        )
        put_frame_table(
            store,
            "missing",
            missing,
            preferred_format="table",
            data_columns=True,
        )
        assert store.get_storer("complete").is_table is True
        assert store.get_storer("missing").is_table is False

    with pd.HDFStore(path, mode="r") as store:
        stored_complete = store["complete"]["flag"]
        stored_missing = store["missing"]["flag"]
    assert stored_complete.dtype == np.dtype(np.bool_)
    assert (
        stored_complete.to_numpy(copy=False).tobytes()
        == np.asarray([True, False, True], dtype=np.bool_).tobytes()
    )
    assert stored_missing.dtype == np.dtype(object)
    assert stored_missing.tolist() == [True, pd.NA, False]


def test_pytables_reader_restores_all_missing_nullable_boolean(tmp_path) -> None:
    pytest.importorskip("tables")
    path = tmp_path / "all-missing-nullable-boolean.h5"
    source = pd.DataFrame({"flag": pd.Series([pd.NA, pd.NA, pd.NA], dtype="boolean")})

    with pd.HDFStore(path, mode="w") as store:
        put_frame_table(store, "person", source, preferred_format="fixed")

    with pd.HDFStore(path, mode="r") as store:
        raw = store["person"]
        restored = read_frame_table(store, "person")

    assert raw["flag"].dtype.kind in {"O", "U"}
    assert restored["flag"].dtype == np.dtype(object)
    assert restored["flag"].tolist() == [pd.NA, pd.NA, pd.NA]
    pd.testing.assert_series_equal(
        restored["flag"].astype("boolean"),
        source["flag"],
    )


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("not-json", "malformed dtype codec"),
        (
            '{"codec_version":2,"nullable_boolean_columns":["flag"]}',
            "unsupported dtype codec version",
        ),
        (
            '{"codec_version":1,"nullable_boolean_columns":["absent"]}',
            "names absent column",
        ),
    ],
)
def test_pytables_reader_rejects_invalid_dtype_codec(
    tmp_path, payload: str, match: str
) -> None:
    pytest.importorskip("tables")
    path = tmp_path / "invalid-codec.h5"
    with pd.HDFStore(path, mode="w") as store:
        store.put("person", pd.DataFrame({"flag": [True]}), format="fixed")
        store.get_storer("person").attrs._microcosm_frame_table_codec = payload

    with pd.HDFStore(path, mode="r") as store:
        with pytest.raises(ValueError, match=match):
            read_frame_table(store, "person")
