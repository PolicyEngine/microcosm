"""A root frame (one entity, no groups) through a frame checkpoint (#2090, B1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.frame_checkpoint import (
    load_frame_checkpoint,
    write_frame_checkpoint,
)
from microcosm.frame import EntitySchema, Frame
from microcosm.frame.weights import WeightKind, Weights


def test_a_root_frame_round_trips_through_a_checkpoint(tmp_path: Path) -> None:
    frame = Frame(
        {
            "firm": pd.DataFrame(
                {"firm_id": np.arange(1, 6), "turnover": np.linspace(1.0, 5.0, 5)}
            )
        },
        EntitySchema.root("firm"),
        {"firm": Weights(np.full(5, 3.0), kind=WeightKind.DESIGN)},
    )
    loaded = load_frame_checkpoint(write_frame_checkpoint(tmp_path / "ck", frame))
    back = loaded.frame
    assert back.schema == EntitySchema.root("firm")
    assert back.schema.is_root
    pd.testing.assert_frame_equal(back.table("firm"), frame.table("firm"))
    np.testing.assert_array_equal(
        back.resolve_weights("firm").values, frame.resolve_weights("firm").values
    )
