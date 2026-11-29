"""Synthetic frames and a K=1 transcript for frozen-support selection tests.

The fixture builders are tiny US-schema frames keyed on stable source
identity (source year, source household, support channel and clone). A
source ASEC household appears once per support copy; ``located`` repeats
every household ``K`` times through the real
``block_location.clone_frame_for_location``.

``k1_selection_transcript`` replays the selection module's pre-location
behaviour (results, receipts, manifest bytes and refusal messages) on these
fixtures and returns one sha256 per case. It calls only APIs that existed
before location clones, so the same function run against the pre-change
code produced the pinned golden in ``test_us_warm_start_selection.py``.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.warm_start_selection import (
    DEFAULT_SELECTION_JOIN_KEY,
    SelectionSource,
    load_selection_source_from_h5,
    load_selection_source_from_manifest,
    select_frozen_support,
    write_selection_source_manifest,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

LOCATION_COLUMN = "household_location_clone_index"
LOCATED_JOIN_KEY: tuple[str, ...] = (*DEFAULT_SELECTION_JOIN_KEY, LOCATION_COLUMN)

#: Support copies a source household may appear as: (clone index, channel).
SUPPORT_COPIES: tuple[tuple[int, str], ...] = (
    (0, "asec"),
    (1, "puf_tax_detail"),
    (2, "puf_tax_detail"),
)


def record(
    *,
    person_id: int,
    household_id: int,
    source_year: int,
    source_household_id: int,
    source_person_id: str,
    channel: str,
    clone: int,
) -> dict[str, object]:
    return {
        "person_id": person_id,
        "person_household_id": household_id,
        "person_tax_unit_id": household_id,
        "person_spm_unit_id": household_id,
        "person_family_id": household_id,
        "person_marital_unit_id": person_id,
        "source_year": source_year,
        "source_household_id": source_household_id,
        "source_person_id": source_person_id,
        "person_support_channel": channel,
        "person_support_clone_index": clone,
        "household_id": household_id,
        "household_support_channel": channel,
        "household_support_clone_index": clone,
    }


def frame_from_records(records: list[dict[str, object]]) -> Frame:
    """Build a minimal US-schema frame, one person per household, from records.

    One person per household keeps the household identity unambiguous while still
    exercising the person->household expansion in the selector.
    """
    df = pd.DataFrame(records)
    person = pd.DataFrame(
        {
            "person_id": df["person_id"].to_numpy(dtype="int64"),
            "person_household_id": df["person_household_id"].to_numpy(dtype="int64"),
            "person_tax_unit_id": df["person_tax_unit_id"].to_numpy(dtype="int64"),
            "person_spm_unit_id": df["person_spm_unit_id"].to_numpy(dtype="int64"),
            "person_family_id": df["person_family_id"].to_numpy(dtype="int64"),
            "person_marital_unit_id": df["person_marital_unit_id"].to_numpy(
                dtype="int64"
            ),
            "source_year": df["source_year"].to_numpy(dtype="int64"),
            "source_household_id": df["source_household_id"].to_numpy(dtype="int64"),
            "source_person_id": df["source_person_id"].astype(str).to_numpy(),
            "person_support_channel": df["person_support_channel"]
            .astype(str)
            .to_numpy(),
            "person_support_clone_index": df["person_support_clone_index"].to_numpy(
                dtype="int64"
            ),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": df["household_id"].to_numpy(dtype="int64"),
            "household_support_channel": df["household_support_channel"]
            .astype(str)
            .to_numpy(),
            "household_support_clone_index": df[
                "household_support_clone_index"
            ].to_numpy(dtype="int64"),
        }
    )
    n = len(df)
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": df["person_tax_unit_id"].to_numpy(dtype="int64")}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": df["person_spm_unit_id"].to_numpy(dtype="int64")}
            ),
            "family": pd.DataFrame(
                {"family_id": df["person_family_id"].to_numpy(dtype="int64")}
            ),
            "marital_unit": pd.DataFrame(
                {
                    "marital_unit_id": df["person_marital_unit_id"].to_numpy(
                        dtype="int64"
                    )
                }
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.full(n, 100.0, dtype="float64"), WeightKind.CALIBRATED
            )
        },
    )


def pool_records() -> list[dict[str, object]]:
    """A 4-source-household × 2-clone base = 8 households across two years."""
    records: list[dict[str, object]] = []
    hid = 1
    pid = 1
    for source_year, source_hh in [(2024, 11), (2024, 22), (2023, 11), (2023, 44)]:
        for clone, channel in [(0, "asec"), (1, "puf_tax_detail")]:
            records.append(
                record(
                    person_id=pid,
                    household_id=hid,
                    source_year=source_year,
                    source_household_id=source_hh,
                    source_person_id=f"{source_year}{source_hh:04d}0101",
                    channel=channel,
                    clone=clone,
                )
            )
            hid += 1
            pid += 1
    return records


def reassigned_ids(
    records: list[dict[str, object]], order: list[int]
) -> list[dict[str, object]]:
    """Re-emit the same source identities in a different arrangement.

    ``order`` permutes which source record lands at each ascending household id,
    so the assigned ``household_id``/``person_id`` differ from the natural build
    while the stable source identity of each record is unchanged. The Frame
    invariant (household ids sorted ascending) is preserved.
    """
    out: list[dict[str, object]] = []
    for row_position, source_index in enumerate(order, start=1):
        rec = dict(records[source_index])
        rec["person_id"] = row_position
        rec["household_id"] = row_position
        rec["person_household_id"] = row_position
        rec["person_tax_unit_id"] = row_position
        rec["person_spm_unit_id"] = row_position
        rec["person_family_id"] = row_position
        rec["person_marital_unit_id"] = row_position
        out.append(rec)
    return out


def frame_from_households(households: Sequence[dict[str, object]]) -> Frame:
    """A US-schema frame with several persons per household and varied weights.

    Each spec names ``source_year``, ``source_household_id``, ``clone``,
    ``channel``, ``n_persons`` and ``weight``. Households get ascending ids;
    each household is one tax unit, SPM unit and family, and each person its
    own marital unit.
    """
    people: list[dict[str, object]] = []
    homes: list[dict[str, object]] = []
    weights: list[float] = []
    person_id = 1
    for household_id, spec in enumerate(households, start=1):
        homes.append(
            {
                "household_id": household_id,
                "household_support_channel": str(spec["channel"]),
                "household_support_clone_index": int(spec["clone"]),
            }
        )
        weights.append(float(spec["weight"]))
        for member in range(int(spec["n_persons"])):
            people.append(
                {
                    "person_id": person_id,
                    "person_household_id": household_id,
                    "person_tax_unit_id": household_id,
                    "person_spm_unit_id": household_id,
                    "person_family_id": household_id,
                    "person_marital_unit_id": person_id,
                    "source_year": int(spec["source_year"]),
                    "source_household_id": int(spec["source_household_id"]),
                    "source_person_id": (
                        f"{spec['source_year']}{spec['source_household_id']:04d}"
                        f"{member + 1:02d}"
                    ),
                    "person_support_channel": str(spec["channel"]),
                    "person_support_clone_index": int(spec["clone"]),
                }
            )
            person_id += 1
    person = pd.DataFrame(people)
    household = pd.DataFrame(homes)
    ids = household["household_id"].to_numpy(dtype="int64")
    return Frame(
        {
            "person": person.astype(
                {
                    column: "int64"
                    for column in person.columns
                    if column not in ("source_person_id", "person_support_channel")
                }
            ),
            "household": household,
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": person["person_id"].to_numpy(dtype="int64")}
            ),
        },
        US_SCHEMA,
        {"household": Weights(np.asarray(weights), WeightKind.CALIBRATED)},
    )


def located(frame: Frame, clones: int) -> Frame:
    """``frame`` with every household repeated ``clones`` times (real cloner)."""

    from microcosm.build.us_runtime.block_location import clone_frame_for_location

    return clone_frame_for_location(frame, clones)


def person_mask(frame: Frame, household_mask: np.ndarray) -> np.ndarray:
    """Persons whose household is selected by ``household_mask``."""

    household_ids = frame.table("household")["household_id"].to_numpy()
    return np.isin(
        frame.table("person")["person_household_id"].to_numpy(),
        household_ids[np.asarray(household_mask, dtype=bool)],
    )


def select_households(frame: Frame, household_mask: np.ndarray) -> Frame:
    return frame.select(person_mask(frame, household_mask))


def household_identities(
    frame: Frame, key: Sequence[str] = DEFAULT_SELECTION_JOIN_KEY
) -> list[tuple]:
    """Each household's identity under ``key``, in household-row order."""

    source = load_selection_source_from_h5(frame, join_key=key)
    return [tuple(row) for row in source.identities]


def mass_by_identity(frame: Frame) -> dict[tuple, float]:
    """Household weight summed per source identity (over every location copy)."""

    identities = household_identities(frame)
    weights = frame.weights_for("household").values
    out: dict[tuple, float] = {}
    for identity, weight in zip(
        [row[: len(DEFAULT_SELECTION_JOIN_KEY)] for row in identities],
        weights,
        strict=True,
    ):
        out[identity] = out.get(identity, 0.0) + float(weight)
    return out


def all_copies_source(
    identities: Sequence[Sequence[object]], clones: int
) -> SelectionSource:
    """A location-aware source naming every copy ``0..clones-1`` of each row."""

    return SelectionSource(
        join_key=LOCATED_JOIN_KEY,
        identities=[[*row, k] for row in identities for k in range(clones)],
        provenance={"kind": "test"},
    )


def with_duplicated_household(frame: Frame, position: int) -> Frame:
    """Append a copy of household row ``position`` (and its persons) under new ids.

    Every non-id column, including the source identity and any location
    index, is copied, so the new household repeats an existing identity.
    """

    schema = frame.schema
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    household = tables["household"]
    source_id = int(household["household_id"].iloc[position])
    new_household_id = int(household["household_id"].max()) + 1
    tables["household"] = pd.concat(
        [household, household.iloc[[position]].assign(household_id=new_household_id)],
        ignore_index=True,
    )
    person = tables["person"]
    members = person[person["person_household_id"] == source_id].copy()
    first_person = int(person["person_id"].max()) + 1
    members["person_id"] = np.arange(first_person, first_person + len(members))
    members["person_marital_unit_id"] = members["person_id"].to_numpy()
    for group in ("tax_unit", "spm_unit", "family"):
        members[schema.membership_column(group)] = new_household_id
    members["person_household_id"] = new_household_id
    tables["person"] = pd.concat([person, members], ignore_index=True)
    for group in ("tax_unit", "spm_unit", "family"):
        table = tables[group]
        id_column = schema.id_column(group)
        extra = table.iloc[[0]].copy()
        extra[id_column] = new_household_id
        tables[group] = pd.concat([table, extra], ignore_index=True)
    marital = tables["marital_unit"]
    tables["marital_unit"] = pd.concat(
        [
            marital,
            pd.DataFrame({"marital_unit_id": members["person_id"].to_numpy()}),
        ],
        ignore_index=True,
    )
    weights = frame.weights_for("household").values
    return Frame(
        tables,
        schema,
        {
            "household": Weights(
                np.append(weights, weights[position]), WeightKind.CALIBRATED
            )
        },
    )


def frame_values(frame: Frame) -> dict[str, object]:
    """Every table's columns, dtypes and values, plus weights and strata."""

    payload: dict[str, object] = {}
    for entity in frame.entities:
        table = frame.table(entity).reset_index(drop=True)
        payload[entity] = {
            "columns": list(table.columns),
            "dtypes": [str(dtype) for dtype in table.dtypes],
            "values": json.loads(table.to_json(orient="values")),
        }
    payload["weights"] = {
        entity: {
            "kind": str(frame.weights_for(entity).kind),
            "values": frame.weights_for(entity).values.tolist(),
        }
        for entity in frame.weighted_entities
    }
    payload["strata"] = frame.strata.astype(str).tolist()
    return payload


# ---------------------------------------------------------------------------
# K=1 transcript (golden computed on the pre-location code)
# ---------------------------------------------------------------------------


def _digest(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _refusal(call: Callable[[], object]) -> dict[str, str]:
    try:
        call()
    except Exception as exc:  # noqa: BLE001 - the transcript records any refusal
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError("expected a refusal")


def _selection_payload(base: Frame, source: SelectionSource) -> dict[str, object]:
    mask, report = source.base_selection_mask(base, mode="frozen_support")
    reduced, reduced_report = select_frozen_support(base, source)
    return {
        "mask": mask.astype(int).tolist(),
        "report": report.as_manifest(),
        "reduced_report": reduced_report.as_manifest(),
        "reduced": frame_values(reduced),
        "reduced_person_index": reduced.table("person").index.tolist(),
    }


def _source_payload(source: SelectionSource) -> dict[str, object]:
    return {
        "join_key": list(source.join_key),
        "identities": source.identities,
        "identities_sha256": source.identities_sha256,
        "provenance": dict(source.provenance),
        "n_identities": source.n_identities,
    }


_MANIFEST_PROVENANCE = {
    "kind": "h5",
    "path": "source.h5",
    "sha256": "d" * 64,
    "content_identity_sha256": "e" * 64,
}


def _manifest_payload() -> dict[str, object]:
    source = load_selection_source_from_h5(
        frame_from_records(pool_records()),
        join_key=DEFAULT_SELECTION_JOIN_KEY,
        provenance=dict(_MANIFEST_PROVENANCE),
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "selection.json"
        write_selection_source_manifest(source, path)
        text = path.read_text()
        reloaded = load_selection_source_from_manifest(path)
        payload = json.loads(text)
        payload["identities_sha256"] = "0" * 64
        path.write_text(json.dumps(payload))
        integrity = _refusal(lambda: load_selection_source_from_manifest(path))
    return {
        "manifest_text": text,
        "reloaded": _source_payload(reloaded),
        "integrity_refusal": integrity,
    }


def _test_source(identities: list[list[object]], key=DEFAULT_SELECTION_JOIN_KEY):
    return SelectionSource(
        join_key=key, identities=identities, provenance={"kind": "test"}
    )


def k1_selection_transcript() -> dict[str, str]:
    """One sha256 per K=1 case: results, receipts, manifests and refusals."""

    records = pool_records()
    base = frame_from_records(records)
    reassigned = frame_from_records(reassigned_ids(records, [7, 5, 3, 1, 6, 4, 2, 0]))
    duplicated = records[0] | {
        "person_id": 999,
        "household_id": 999,
        "person_household_id": 999,
        "person_tax_unit_id": 999,
        "person_spm_unit_id": 999,
        "person_family_id": 999,
        "person_marital_unit_id": 999,
    }
    ambiguous_base = frame_from_records([*records, duplicated])
    named = _test_source(
        [[2024, 11, "asec", 0], [2024, 22, "puf_tax_detail", 1], [2023, 44, "asec", 0]]
    )
    shuffled = _test_source([[2024, 11, "asec", 0], [2023, 11, "puf_tax_detail", 1]])
    unmappable = _test_source([[2024, 11, "asec", 0], [1999, 99, "asec", 0]])
    informed_mask, informed_report = unmappable.base_selection_mask(
        base, mode="informed_init"
    )
    multi = frame_from_households(
        [
            {
                "source_year": 2024,
                "source_household_id": 7,
                "clone": 0,
                "channel": "asec",
                "n_persons": 3,
                "weight": 12.5,
            },
            {
                "source_year": 2024,
                "source_household_id": 7,
                "clone": 1,
                "channel": "puf_tax_detail",
                "n_persons": 3,
                "weight": 2.25,
            },
            {
                "source_year": 2023,
                "source_household_id": 9,
                "clone": 0,
                "channel": "asec",
                "n_persons": 1,
                "weight": 40.0,
            },
        ]
    )
    cases: dict[str, object] = {
        "default_join_key": list(DEFAULT_SELECTION_JOIN_KEY),
        "named_support": _selection_payload(base, named),
        "reassigned_support": _selection_payload(reassigned, shuffled),
        "whole_pool_support": _selection_payload(
            base, load_selection_source_from_h5(base)
        ),
        "multi_person_support": _selection_payload(
            multi, _test_source([[2024, 7, "puf_tax_detail", 1], [2023, 9, "asec", 0]])
        ),
        "informed_init": {
            "mask": informed_mask.astype(int).tolist(),
            "report": informed_report.as_manifest(),
        },
        "load_from_h5_2024": _source_payload(
            load_selection_source_from_h5(
                frame_from_records([r for r in records if r["source_year"] == 2024]),
                join_key=DEFAULT_SELECTION_JOIN_KEY,
            )
        ),
        "load_from_h5_person_key": _source_payload(
            load_selection_source_from_h5(
                multi,
                join_key=(
                    "source_year",
                    "source_person_id",
                    "household_support_clone_index",
                ),
                provenance={"kind": "h5", "path": "multi.h5"},
            )
        ),
        "manifest": _manifest_payload(),
        "refuse_unmapped": _refusal(lambda: select_frozen_support(base, unmappable)),
        "refuse_non_unique_base_key": _refusal(
            lambda: select_frozen_support(
                base,
                _test_source(
                    [[2024, 11], [2023, 44]], key=("source_year", "source_household_id")
                ),
            )
        ),
        "refuse_ambiguous_base": _refusal(
            lambda: select_frozen_support(
                ambiguous_base, _test_source([[2024, 11, "asec", 0]])
            )
        ),
        "refuse_duplicate_source_identities": _refusal(
            lambda: select_frozen_support(
                base, _test_source([[2024, 11, "asec", 0], [2024, 11, "asec", 0]])
            )
        ),
        "refuse_non_unique_source_frame": _refusal(
            lambda: load_selection_source_from_h5(
                base, join_key=("source_year", "source_household_id")
            )
        ),
        "refuse_missing_household_column": _refusal(
            lambda: select_frozen_support(
                base, _test_source([[5]], key=("household_source_id",))
            )
        ),
        "refuse_bad_mode": _refusal(
            lambda: named.base_selection_mask(base, mode="bogus")  # type: ignore[arg-type]
        ),
        "refuse_row_length": _refusal(lambda: _test_source([[2024, 11, "asec"]])),
        "refuse_duplicate_key_columns": _refusal(
            lambda: _test_source([[2024, 2024]], key=("source_year", "source_year"))
        ),
        "refuse_empty_key": _refusal(lambda: _test_source([], key=())),
        "refuse_non_us_source_frame": _refusal(
            lambda: load_selection_source_from_h5(_household_only_frame())
        ),
    }
    return {name: _digest(payload) for name, payload in cases.items()}


def _household_only_frame() -> Frame:
    """A valid frame on a non-US schema (persons and households only)."""

    from microcosm.frame import EntitySchema

    return Frame(
        {
            "person": pd.DataFrame({"person_id": [1], "person_household_id": [1]}),
            "household": pd.DataFrame({"household_id": [1]}),
        },
        EntitySchema(group_entities=("household",)),
    )


#: The refusal for a join key naming a column outside the whitelist, verbatim
#: from the pre-location code. Adding ``household_location_clone_index`` to the
#: whitelist extends only the listed columns, by design.
PRE_LOCATION_UNKNOWN_COLUMN_REFUSAL = (
    "selection join key may only reference stable identity columns "
    "['household_source_id', 'household_support_channel', "
    "'household_support_clone_index', 'source_household_id', 'source_person_id', "
    "'source_year']; got unsupported ['household_id']. Assigned row ids are "
    "rejected because they are order-dependent."
)
