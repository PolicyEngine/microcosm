"""Root frames (one entity, no groups) through the content store and codecs.

microcosm#2090, step B1. A root schema is stored as ``{"person_entity":
<entity>, "group_entities": [], "links": []}``; these tests pin that form and
the round trip.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.frame import EntitySchema, Frame
from microcosm.frame.weights import WeightKind, Weights
from microcosm.graph.codecs import _entity_schema
from microcosm.graph.store import ContentStore


def _root_frame() -> Frame:
    return Frame(
        {
            "firm": pd.DataFrame(
                {"firm_id": np.arange(1, 6), "turnover": np.linspace(1.0, 5.0, 5)}
            )
        },
        EntitySchema.root("firm"),
        {"firm": Weights(np.full(5, 3.0), kind=WeightKind.DESIGN)},
    )


def test_codec_reads_the_stored_form_of_a_root_schema() -> None:
    stored = {"person_entity": "firm", "group_entities": [], "links": []}
    assert _entity_schema(stored) == EntitySchema.root("firm")
    assert _entity_schema({"schema": stored}).is_root


def test_a_root_frame_round_trips_through_the_content_store(tmp_path: Path) -> None:
    frame = _root_frame()
    store = ContentStore(tmp_path / "store")
    path = store.put_frame("a" * 64, frame)
    back = store.load_frame("a" * 64)
    assert back.schema == EntitySchema.root("firm")
    pd.testing.assert_frame_equal(back.table("firm"), frame.table("firm"))
    np.testing.assert_array_equal(
        back.resolve_weights("firm").values, frame.resolve_weights("firm").values
    )
    stored = [
        json.loads(p.read_text())
        for p in Path(path).rglob("*.json")
        if "group_entities" in p.read_text()
    ]
    assert stored, "the store wrote no schema document"
    for document in stored:
        raw = document.get("schema", document)
        assert raw["person_entity"] == "firm"
        assert raw["group_entities"] == []
        assert raw["links"] == []
