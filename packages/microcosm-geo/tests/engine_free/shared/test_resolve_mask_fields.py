"""Which inputs ``GeographySpine.resolve_mask`` names when an intersection empties."""

from __future__ import annotations

import numpy as np
import pytest

from microcosm.geo.spine import GeographyConflictError, GeographySpine


def _spine() -> GeographySpine:
    # E00000002 is the only row with band 2, and it is unpopulated.
    return GeographySpine(
        mode="flat_str",
        anchor_name="oa_code",
        anchors=np.array(["E00000001", "E00000002", "S00000001"]),
        populated_mask=np.array([True, False, True]),
        int_columns={"band": np.array([1, 2, 3])},
        cat_columns={
            "region": (
                np.array([0, 0, 1]),
                np.array(["LONDON", "SCOTLAND"]),
                {"LONDON": 0, "SCOTLAND": 1},
            )
        },
        metadata={},
    )


def _equals(column: str, value: object):
    return lambda s: s.column_mask(column, value)


@pytest.mark.parametrize(
    ("band", "fields"),
    [
        # Band 9 matches no row, so it alone is at fault.
        (9, ("band",)),
        # Band 2 matches only an unpopulated row, so it alone matches no populated row.
        (2, ("band",)),
        # Band 1 matches a populated row in London, so both inputs are named.
        (1, ("region", "band")),
    ],
)
def test_an_input_that_matches_no_populated_row_alone_is_named_alone(band, fields):
    with pytest.raises(GeographyConflictError) as caught:
        _spine().resolve_mask(
            [_equals("region", "SCOTLAND"), _equals("band", band)],
            fields=["region", "band"],
        )
    assert caught.value.fields == fields
    assert str(caught.value) == "No populated oa_code matches constraints."


def test_an_unnamed_intersection_still_names_nothing():
    with pytest.raises(GeographyConflictError) as caught:
        _spine().resolve_mask([_equals("region", "SCOTLAND"), _equals("band", 9)])
    assert caught.value.fields == ()
