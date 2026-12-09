"""Unit tests for the generic pure-NumPy GeographySpine engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from microcosm.geo.spine import (
    GeographyConflictError,
    load_flat_spine_npz,
    write_flat_spine_npz,
)


def test_flat_spine_roundtrip_resolve_and_lookup(tmp_path: Path):
    npz_path = tmp_path / "toy_oa_spine.npz"
    write_flat_spine_npz(
        npz_path,
        anchors=["E00000003", "E00000001", "E00000002", "S00000001"],
        columns={
            "region": ["LONDON", "LONDON", "LONDON", "SCOTLAND"],
            "la_code": ["E09000001", "E09000001", "E09000033", "S12000036"],
            "brma": ["CENTRAL_LONDON", "CENTRAL_LONDON", "CENTRAL_LONDON", "LOTHIAN"],
            "band": np.array([1, 2, 1, 3], dtype=np.int16),
        },
        populated=[True, False, True, True],
        anchor_name="oa_code",
        country="uk",
        metadata={"vintage": "test"},
    )

    spine = load_flat_spine_npz(npz_path)
    assert spine.mode == "flat_str"
    assert spine.anchor_name == "oa_code"
    assert spine.n_rows == 4
    assert spine.metadata["vintage"] == "test"
    assert len(spine.sha256) == 64

    # E00000001 is unpopulated, so LONDON resolves to the next smallest populated OA: E00000002.
    idx, anchor = spine.resolve_mask([lambda s: s.column_mask("region", "LONDON")])
    assert anchor == "E00000002"
    assert spine.get_value_at(idx, "la_code") == "E09000033"

    # Intersecting LONDON + E09000001 skips unpopulated E00000001 and picks E00000003.
    idx2, anchor2 = spine.resolve_mask(
        [
            lambda s: s.column_mask("region", "LONDON"),
            lambda s: s.column_mask("la_code", "E09000001"),
        ]
    )
    assert anchor2 == "E00000003"
    assert spine.get_value_at(idx2, "band") == 1

    # Conflicting intersection raises GeographyConflictError.
    with pytest.raises(GeographyConflictError):
        spine.resolve_mask(
            [
                lambda s: s.column_mask("region", "SCOTLAND"),
                lambda s: s.column_mask("la_code", "E09000001"),
            ]
        )

    # Vectorized lookup handles known, unknown, overlong malformed, and empty strings cleanly.
    indices = spine.find_anchor_indices(
        ["S00000001", "E00000002", "E00000002typo", "NOPE", ""]
    )
    assert indices.tolist() == [3, 1, -1, -1, -1]
    assert spine.find_anchor_index("E00000002typo") is None
    assert spine.lookup_column(indices, "brma").tolist() == [
        "LOTHIAN",
        "CENTRAL_LONDON",
        "",
        "",
        "",
    ]
    assert spine.lookup_column(indices, "band").tolist() == [3, 1, 0, 0, 0]


def test_generic_spine_empty_populated_mask_raises():
    from microcosm.geo.spine import GeographySpine

    empty_spine = GeographySpine(
        mode="flat_str",
        anchor_name="oa_code",
        anchors=np.array(["E00000001"], dtype="U9"),
        populated_mask=np.array([False], dtype=bool),
        int_columns={},
        cat_columns={},
        metadata={},
    )
    with pytest.raises(GeographyConflictError):
        empty_spine.resolve_mask([])


def test_geography_conflict_error_carries_field_names():
    err = GeographyConflictError(
        "state and county disagree", fields=["state_code", "county_fips"]
    )
    assert str(err) == "state and county disagree"
    assert err.fields == ("state_code", "county_fips")
    assert isinstance(err, ValueError)
    assert GeographyConflictError("no fields known").fields == ()


def test_geography_conflict_error_refuses_a_bare_string_for_fields():
    with pytest.raises(TypeError):
        GeographyConflictError("conflict", fields="state_code")


def test_geography_conflict_error_keeps_fields_through_pickle():
    import pickle

    err = GeographyConflictError("conflict", fields=("region", "brma"))
    restored = pickle.loads(pickle.dumps(err))
    assert restored.fields == ("region", "brma")
    assert str(restored) == "conflict"


def _toy_spine(tmp_path: Path):
    npz_path = tmp_path / "toy_fields_spine.npz"
    write_flat_spine_npz(
        npz_path,
        anchors=["E00000001", "E00000002", "S00000001"],
        columns={
            "region": ["LONDON", "LONDON", "SCOTLAND"],
            "la_code": ["E09000001", "E09000033", "S12000036"],
        },
        anchor_name="oa_code",
        country="uk",
    )
    return load_flat_spine_npz(npz_path)


def _equals(column: str, value: str):
    return lambda s: s.column_mask(column, value)


def test_resolve_mask_names_the_fields_applied_until_the_mask_empties(tmp_path: Path):
    spine = _toy_spine(tmp_path)
    region = _equals("region", "SCOTLAND")
    la_code = _equals("la_code", "E09000001")
    with pytest.raises(GeographyConflictError) as caught:
        spine.resolve_mask(
            [region, la_code, region], fields=["region", "la_code", "region"]
        )
    assert caught.value.fields == ("region", "la_code")
    assert str(caught.value) == "No populated oa_code matches constraints."

    # Without names the error still raises, naming nothing.
    with pytest.raises(GeographyConflictError) as caught:
        spine.resolve_mask([region, la_code])
    assert caught.value.fields == ()

    # A name repeated before the mask empties is named once.
    with pytest.raises(GeographyConflictError) as caught:
        spine.resolve_mask(
            [region, region, la_code], fields=["region", "region", "la_code"]
        )
    assert caught.value.fields == ("region", "la_code")

    # The first predicate alone can empty the mask.
    with pytest.raises(GeographyConflictError) as caught:
        spine.resolve_mask(
            [_equals("la_code", "W06000015"), region],
            fields=["la_code", "region"],
        )
    assert caught.value.fields == ("la_code",)

    with pytest.raises(ValueError, match="fields names 1 inputs for 2 predicates"):
        spine.resolve_mask([region, la_code], fields=["region"])


def test_a_spine_with_no_populated_rows_names_no_fields():
    from microcosm.geo.spine import GeographySpine

    empty_spine = GeographySpine(
        mode="flat_str",
        anchor_name="oa_code",
        anchors=np.array(["E00000001"], dtype="U9"),
        populated_mask=np.array([False], dtype=bool),
        int_columns={},
        cat_columns={},
        metadata={},
    )
    with pytest.raises(GeographyConflictError) as caught:
        empty_spine.resolve_mask([lambda s: np.ones(1, dtype=bool)], fields=["region"])
    assert caught.value.fields == ()
