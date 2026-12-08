#!/usr/bin/env python3
"""Write a seeded sample of a US base H5, drawing whole source households.

The 5% national run (tracker substage 1.9) runs the national release on a
sample of a full base H5 (``tools/build_us_puf_support_base.py``'s output),
so a change to the release can be run and compared in hours instead of a
day. This tool writes that sample and its receipt.

A base H5 holds each source household in two or three copies, which share
``household_source_id`` and are told apart by
``household_support_clone_index``: copy 0 is the ASEC record, copy 1 its PUF
tax-detail copy, and copy 2, on some source households only, the
capital-gains copy, which takes part of copy 1's weight. The design:

- **Unit.** The draw's unit is the source household: a source household
  enters with every copy, and every copy with its persons and every group
  unit they reference. A source household must hold at most one base
  household per copy index, or the tool refuses.
- **Groups.** Source households are grouped by ``source_year`` (constant over
  every person of every copy, or the tool refuses) and by whether they have
  a capital-gains copy, so the capital-gains copies, which carry little
  weight and much of the weighted capital gains, are drawn in their own
  groups.
- **Kept source households**, kept with every copy at their source weights
  and receipted with their reasons, by the export sampler's two rules
  (``tools/sample_us_export_households.py``), applied to source households:

  - *Rare inputs.* A source household carries a reform-coverage probe's
    input when any of its copies holds a nonzero value of it. When
    ``fraction * carriers`` is below ``--certainty-threshold`` (default 30),
    every carrier is kept.
  - *Dominant households.* A source household's amount of a probe's inputs
    is the sum, over its copies' rows, of the row's absolute input value
    times that copy's household weight. Probe by probe, every carrier whose
    amount is at least ``--size-certainty-multiplier`` (default 2) times the
    amount one sampled carrier would stand for is kept, repeated on the rest
    until none qualifies. The rule also runs on the two main capital-gains
    amounts together (:data:`CAPITAL_GAINS_INPUTS`), which no probe checks.

- **Draw.** In each group, ``min(N, max(2, floor(fraction * N)))`` of its
  ``N`` source households not kept are drawn without replacement, from one
  ``numpy.random.default_rng(seed)`` stream over sorted source household IDs.
- **Weights.** Every copy of a drawn source household in group ``h`` is
  multiplied by ``X_h / x_h``, ``X_h`` the group's weight not kept (summed
  over copies) and ``x_h`` the drawn source households'. So every group's
  weight total is kept exactly, and the weight ratios between a source
  household's copies are unchanged.
- **Root attributes.** The base's own root attributes (the
  congressional-district crosswalk the release checks on every run among
  them) are copied onto the sample, since the writer sets none.

Memory: the tool never loads the whole base. It reads the household table's
ID, weight and copy columns, the person membership columns, ``source_year``
and the input columns in one chunked pass, then each table's selected rows in
a second. The sample is written through ``PolicyEngineUSEngine().write_dataset``,
the release's own writer, and the written file is read again and checked:
household IDs, weights, group totals, row counts, stored columns and their
dtype kinds, whole source households and the root attributes.

Usage::

    .venv/bin/python tools/sample_us_base_households.py \\
        --base <base_populace_us_2024_puf_support.h5> --out <dir>

writes ``<dir>/<the base's file name>`` and ``<dir>/sample_receipt.json``, at
``--fraction 0.05`` and ``--seed 0`` unless given.

The receipt (``kind`` :data:`RECEIPT_KIND`) keeps the export sampler's layout
where the meaning is the same: ``strata`` holds the groups, keyed by label,
and ``certainty`` the kept source households with their reasons. A count
named ``source_households`` counts source households and one named
``households`` counts base households (copies). Each group's
``sampled_weight_total`` is the total of the weights written.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_TOOLS = Path(__file__).resolve().parent
EXPORT_SAMPLER_PATH = "tools/sample_us_export_households.py"
_EXPORT_SAMPLER_MODULE = "sample_us_export_households"


def _load_export_sampler():
    """``tools/sample_us_export_households.py``, loaded by path (``tools/`` is
    not a package), or the copy already loaded under its module name.

    The file is read once and those bytes run, so the export sampler's own
    receipt of its source (``_TOOL_SOURCE``) hashes the code that ran.
    """
    if _EXPORT_SAMPLER_MODULE in sys.modules:
        return sys.modules[_EXPORT_SAMPLER_MODULE]
    path = _TOOLS / Path(EXPORT_SAMPLER_PATH).name
    spec = importlib.util.spec_from_file_location(_EXPORT_SAMPLER_MODULE, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {EXPORT_SAMPLER_PATH}")
    module = importlib.util.module_from_spec(spec)
    source = path.read_bytes()
    module.__loaded_source__ = source
    sys.modules[_EXPORT_SAMPLER_MODULE] = module
    try:
        exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except BaseException:
        sys.modules.pop(_EXPORT_SAMPLER_MODULE, None)
        raise
    return module


# This file's bytes, read before anything else, then the export sampler
# (which reads the repository state and imports numpy and pandas), then the
# repository state again for this tool's own record.
_SOURCE_AT_LOAD = globals().pop("__loaded_source__", None)
if _SOURCE_AT_LOAD is None:
    _SOURCE_AT_LOAD = Path(__file__).read_bytes()
export_sampler = _load_export_sampler()
export_sampler._pin_traceback_source(
    (__file__, sys._getframe(0).f_code.co_filename), _SOURCE_AT_LOAD
)
_STATE_AT_LOAD = export_sampler._git_state()
_TOOL_SOURCE: dict[str, object] = {
    "commit": _STATE_AT_LOAD[0],
    "dirty": _STATE_AT_LOAD[1],
    "changes_sha256": _STATE_AT_LOAD[2],
    "sha256": hashlib.sha256(_SOURCE_AT_LOAD).hexdigest(),
    "installed_distributions": export_sampler._installed_distributions(),
}

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RECEIPT_KIND = "us_base_source_household_sample"
#: Bump with any change to the draw, the weights or the receipt layout.
RECEIPT_SCHEMA_VERSION = 1
RECEIPT_FILENAME = export_sampler.RECEIPT_FILENAME
DEFAULT_FRACTION = 0.05
DEFAULT_SEED = 0

#: ``support_source_id_column("household")`` in
#: ``microcosm.build.us_runtime.support_provenance``, spelled here because
#: importing that package builds the engine; a test pins the three names.
SOURCE_ID_COLUMN = "household_source_id"
#: ``support_clone_index_column("household")``.
COPY_INDEX_COLUMN = "household_support_clone_index"
#: ``PUF_CAPITAL_GAINS_TAIL_CLONE_INDEX``: the capital-gains copy.
CAPITAL_GAINS_COPY_INDEX = 2
SOURCE_YEAR_COLUMN = "source_year"
#: The amounts the dominant-household rule also checks, as one input set.
CAPITAL_GAINS_INPUTS = (
    "long_term_capital_gains_before_response",
    "short_term_capital_gains",
)
CAPITAL_GAINS_SET_ID = "capital_gains"
HOUSEHOLD_WEIGHT_COLUMN = export_sampler.HOUSEHOLD_WEIGHT_COLUMN
US_ENTITIES = export_sampler.US_ENTITIES
US_GROUP_ENTITIES = export_sampler.US_GROUP_ENTITIES
US_PERSON_ENTITY = export_sampler.US_PERSON_ENTITY

UNIT_RULE = (
    "the draw's unit is the source household: every base household sharing "
    f"its {SOURCE_ID_COLUMN} (copy 0, the ASEC record; copy 1, its PUF "
    f"tax-detail copy; copy {CAPITAL_GAINS_COPY_INDEX}, its capital-gains copy, "
    "when present) enters together, each with its persons and every group "
    "unit they reference"
)
GROUP_RULE = (
    f"source households are grouped by {SOURCE_YEAR_COLUMN} (constant over "
    "every person of every copy) and by whether they have a capital-gains "
    f"copy ({COPY_INDEX_COLUMN} {CAPITAL_GAINS_COPY_INDEX})"
)
CERTAINTY_RULE = (
    "a probe's carriers are the source households with a nonzero value of any "
    "of its binding inputs on any copy (booleans count as 1, missing as 0); "
    "every carrier of a probe with 0 < fraction * carriers < threshold is kept "
    "with every copy at its source weights"
)
SIZE_CERTAINTY_RULE = (
    "a source household's amount of an input set is the sum over its copies' "
    "rows of the absolute input value times that copy's household weight; "
    "input set by input set (each probe's binding inputs, and "
    f"{list(CAPITAL_GAINS_INPUTS)} as '{CAPITAL_GAINS_SET_ID}'), every carrier "
    "with amount >= multiplier * residual amount / (fraction * residual "
    "carriers) is kept with every copy at its source weights, repeated on the "
    "rest until none qualifies"
)
NONCERTAINTY_COUNT_RULE = (
    "min(N, max(2, floor(fraction * N))) of a group's N source households not "
    "kept (N when N < 2); 0 for a group whose source households are all kept"
)
DRAW_RULE = (
    "numpy.random.default_rng(seed).choice(sorted IDs of a group's source "
    "households not kept, size, replace=False) per group, groups in sorted "
    "label order; a group that takes all of them consumes no draws"
)
WEIGHT_RULE = (
    "every copy of a kept source household keeps its weight; every copy of a "
    "drawn source household in group h is multiplied by X_h / x_h, X_h the "
    "group's weight not kept and x_h the drawn source households' (each summed "
    "over copies): every group's weight total is kept exactly, and the weight "
    "ratios between a source household's copies are unchanged"
)


# ---------------------------------------------------------------------------
# Source households (no H5, no engine)
# ---------------------------------------------------------------------------


def _nonnegative_integers(values: pd.Series, column: str) -> np.ndarray:
    """``values`` as int64, refusing a missing, negative, fractional or
    out-of-range one. Integer columns are compared as integers, so IDs past
    2**53 are not rounded through float64."""
    numeric = pd.to_numeric(values, errors="coerce")
    if pd.api.types.is_integer_dtype(numeric.dtype):
        invalid = ~(numeric.ge(0) & numeric.le(np.iinfo(np.int64).max)).fillna(False)
        invalid = invalid.to_numpy(dtype=bool)
        converted = None if invalid.any() else numeric.to_numpy(dtype=np.int64)
    else:
        as_float = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        invalid = ~(
            np.isfinite(as_float)
            & (as_float >= 0.0)
            & (as_float < float(2**63))
            & (as_float == np.floor(as_float))
        )
        converted = None if invalid.any() else as_float.astype(np.int64)
    if converted is None:
        raise ValueError(
            f"{column} holds {int(invalid.sum())} value(s) that are not "
            "nonnegative integers."
        )
    return converted


def household_sources(household: pd.DataFrame) -> pd.DataFrame:
    """Each base household's source household ID and copy index, refusing a
    base without them, with an invalid value, or with a source household
    holding more than one base household of one copy index."""
    missing = [
        column
        for column in (SOURCE_ID_COLUMN, COPY_INDEX_COLUMN)
        if column not in household.columns
    ]
    if missing:
        raise ValueError(
            f"The base stores no {missing} on its household table, so its "
            "copies of one source household cannot be told apart; this tool "
            "samples a base H5 (tools/build_us_puf_support_base.py's output)."
        )
    table = pd.DataFrame(
        {
            "household_id": household[export_sampler.id_column("household")]
            .to_numpy()
            .astype(np.int64),
        }
    )
    for name, column in (("source_id", SOURCE_ID_COLUMN), ("copy", COPY_INDEX_COLUMN)):
        table[name] = _nonnegative_integers(household[column], column)
    repeated = table.duplicated(["source_id", "copy"], keep=False)
    if repeated.any():
        examples = sorted(set(table.loc[repeated, "source_id"].tolist()))[:5]
        raise ValueError(
            f"{len(set(table.loc[repeated, 'source_id']))} source household(s) "
            "hold more than one household with the same copy index "
            f"({COPY_INDEX_COLUMN}), e.g. {SOURCE_ID_COLUMN} {examples}."
        )
    return table


def source_household_groups(
    sources: pd.DataFrame,
    household_labels: np.ndarray,
    household_weights: np.ndarray,
) -> pd.DataFrame:
    """One row per source household, sorted by ID: its summed weight, its
    group label and whether it has a capital-gains copy.

    ``household_labels`` are the source-year labels of the base households
    (``household_stratum_labels``), aligned to ``sources``; every copy of a
    source household must carry the same one.
    """
    table = sources.assign(
        year_label=np.asarray(household_labels, dtype=object),
        weight=np.asarray(household_weights, dtype=np.float64),
    )
    mixed = table.groupby("source_id")["year_label"].nunique()
    mixed = mixed[mixed > 1]
    if len(mixed):
        raise ValueError(
            f"{SOURCE_YEAR_COLUMN} differs between the copies of {len(mixed)} "
            f"source household(s), e.g. {SOURCE_ID_COLUMN} "
            f"{mixed.index[:5].tolist()}; a source household is drawn whole, "
            "so its copies must share one group."
        )
    table["capital_gains_copy"] = table["copy"].to_numpy() == CAPITAL_GAINS_COPY_INDEX
    grouped = table.groupby("source_id", sort=True)
    result = pd.DataFrame(
        {
            "weight": grouped["weight"].sum(),
            "year_label": grouped["year_label"].first(),
            "capital_gains_copy": grouped["capital_gains_copy"].any(),
            "households": grouped.size(),
        }
    )
    capital_gains_label = np.where(
        result["capital_gains_copy"].to_numpy(),
        "capital_gains_copy=yes",
        "capital_gains_copy=no",
    )
    result["label"] = [
        part if year == "all" else f"{year}|{part}"
        for year, part in zip(result["year_label"], capital_gains_label, strict=True)
    ]
    return result


def inputs_by_source(
    leaf_households: Mapping[str, tuple[str, np.ndarray, np.ndarray]],
    source_of_household: pd.Series,
    weight_of_household: pd.Series,
) -> tuple[
    dict[str, tuple[str, np.ndarray, np.ndarray]],
    dict[str, tuple[str, np.ndarray, np.ndarray]],
]:
    """Each input's rows keyed by source household instead of base household.

    Returns ``(values, amounts)``: the stored values, for the rare-input rule,
    and the numeric values times each row's copy weight, for the
    dominant-household rule (which then counts every source household at
    weight 1). Weighting by the copy's own weight matters: a capital-gains
    copy holds large amounts at a small part of its source household's
    weight.
    """
    values: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    amounts: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for leaf, (entity, stored_values, households) in leaf_households.items():
        households = np.asarray(households)
        source_ids = source_of_household.reindex(households).to_numpy()
        copy_weights = weight_of_household.reindex(households).to_numpy(
            dtype=np.float64
        )
        if pd.isna(source_ids).any() or np.isnan(copy_weights).any():
            raise ValueError(
                f"input {leaf!r} has rows in households the household table "
                "does not list."
            )
        source_ids = source_ids.astype(np.int64)
        values[leaf] = (entity, stored_values, source_ids)
        amounts[leaf] = (
            entity,
            export_sampler.numeric_support_values(stored_values) * copy_weights,
            source_ids,
        )
    return values, amounts


def _source_keys(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``record`` with each key that counts draw units renamed from
    households to source households (the export sampler's draw unit is the
    household)."""
    if record is None:
        return None
    return {
        (
            key.replace("households", "source_households")
            if "households" in key
            else key
        ): (value)
        for key, value in record.items()
    }


def _ids_sha256(ids: Iterable[int]) -> str:
    return hashlib.sha256(
        json.dumps([int(value) for value in ids], separators=(",", ":")).encode()
    ).hexdigest()


# ---------------------------------------------------------------------------
# Root attributes
# ---------------------------------------------------------------------------


def read_root_attributes(path: Path) -> dict[str, Any]:
    """The file's own root attributes (PyTables' system attributes left out)."""
    with pd.HDFStore(str(path), mode="r") as store:
        attributes = store.get_node("/")._v_attrs
        return {name: attributes[name] for name in attributes._f_list("user")}


def write_root_attributes(path: Path, attributes: Mapping[str, Any]) -> None:
    with pd.HDFStore(str(path), mode="a") as store:
        root = store.get_node("/")._v_attrs
        for name, value in attributes.items():
            root[name] = value


def _attribute_text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _attribute_identity(attributes: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    return {
        name: (type(value).__name__, _attribute_text(value))
        for name, value in attributes.items()
    }


# ---------------------------------------------------------------------------
# Tool source
# ---------------------------------------------------------------------------


def _moved(commit, changes) -> bool | None:
    if commit is None or _TOOL_SOURCE["commit"] is None:
        return None
    return (commit, changes) != (_TOOL_SOURCE["commit"], _TOOL_SOURCE["changes_sha256"])


def _tool_source_record() -> dict[str, object]:
    """This tool's ``_TOOL_SOURCE``, the export sampler's sha256 (the bytes it
    ran) and the repository state when the receipt is written."""
    commit, dirty, changes = export_sampler._git_state()
    return {
        **_TOOL_SOURCE,
        "tools": {EXPORT_SAMPLER_PATH: export_sampler._TOOL_SOURCE["sha256"]},
        "commit_at_write": commit,
        "dirty_at_write": dirty,
        "changes_sha256_at_write": changes,
        "moved_since_load": _moved(commit, changes),
    }


# ---------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------


def sample_base(
    base_path: Path | str,
    out_dir: Path | str,
    *,
    fraction: float = DEFAULT_FRACTION,
    seed: int = DEFAULT_SEED,
    certainty_threshold: float = export_sampler.DEFAULT_CERTAINTY_THRESHOLD,
    size_certainty_multiplier: float = export_sampler.DEFAULT_SIZE_CERTAINTY_MULTIPLIER,
    probes: Iterable[Any] | None = None,
    write_dataset: Callable[[Any, Path, int], None] | None = None,
    chunk_bytes: int = export_sampler.DEFAULT_CHUNK_BYTES,
    chunk_rows: int | None = None,
    dataset_filename: str | None = None,
    refuse_denied: bool = True,
) -> dict[str, object]:
    """Write the sample H5 and its receipt; return the receipt as written."""
    from microcosm.frame import Frame, WeightKind, Weights
    from microcosm.frame.units import US_SCHEMA

    fraction = export_sampler.validate_fraction(fraction)
    seed = export_sampler.validate_seed(seed)
    if not (np.isfinite(float(certainty_threshold)) and certainty_threshold >= 0):
        raise ValueError("certainty_threshold must be finite and non-negative.")
    given_name = Path(base_path).name
    base_path = Path(base_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (dataset_filename or given_name)
    if out_path == base_path or out_path.resolve() == base_path:
        raise ValueError("The sample would overwrite its source base.")
    clock = export_sampler._PhaseClock()
    write = write_dataset or export_sampler._default_write_dataset

    def import_release_modules() -> tuple[Any, ...]:
        loaded = tuple(export_sampler._default_probes() if probes is None else probes)
        if refuse_denied:
            import microcosm.build.us_runtime.h5_io  # noqa: F401
        if write_dataset is None:
            import policyengine_us  # noqa: F401
        return loaded

    probes = clock.run("import_release_modules", import_release_modules)
    consumer = "US base source-household sampler (tools/sample_us_base_households.py)"

    def identify() -> str:
        if refuse_denied:
            from microcosm.build.us_runtime.h5_io import refuse_denied_pool_h5

            return refuse_denied_pool_h5(base_path, consumer=consumer)
        return export_sampler.sha256_file(base_path)

    source_sha256 = clock.run("hash_source", identify)
    gains_set = SimpleNamespace(
        id=CAPITAL_GAINS_SET_ID, binding_inputs=CAPITAL_GAINS_INPUTS
    )
    binding_inputs = sorted(
        {str(leaf) for probe in probes for leaf in probe.binding_inputs}
        | set(CAPITAL_GAINS_INPUTS)
    )

    def read_selection_inputs():
        read = export_sampler.read_table_rows
        with pd.HDFStore(str(base_path), mode="r") as store:
            keys = {key.strip("/") for key in store.keys()}
            missing = [entity for entity in US_ENTITIES if entity not in keys]
            if missing:
                raise ValueError(f"{base_path} lacks entity table(s) {missing}.")
            time_period = int(store[export_sampler.TIME_PERIOD_KEY].iloc[0])
            columns = {
                entity: export_sampler.table_columns(store, entity)
                for entity in US_ENTITIES
            }
            nrows = {
                entity: export_sampler.table_nrows(store, entity)
                for entity in US_ENTITIES
            }
            if HOUSEHOLD_WEIGHT_COLUMN not in columns["household"]:
                raise ValueError(f"{base_path} stores no {HOUSEHOLD_WEIGHT_COLUMN}.")
            household_columns = [
                export_sampler.id_column("household"),
                HOUSEHOLD_WEIGHT_COLUMN,
                *[
                    column
                    for column in (
                        SOURCE_ID_COLUMN,
                        COPY_INDEX_COLUMN,
                        SOURCE_YEAR_COLUMN,
                    )
                    if column in columns["household"]
                ],
                *[leaf for leaf in binding_inputs if leaf in columns["household"]],
            ]
            household = read(
                store,
                "household",
                columns=list(dict.fromkeys(household_columns)),
                chunk_bytes=chunk_bytes,
                chunk_rows=chunk_rows,
            )
            sources = household_sources(household)
            person_columns = [
                *export_sampler.PERSON_MEMBERSHIP_COLUMNS,
                *(
                    [SOURCE_YEAR_COLUMN]
                    if SOURCE_YEAR_COLUMN in columns[US_PERSON_ENTITY]
                    and SOURCE_YEAR_COLUMN not in columns["household"]
                    else []
                ),
                *[leaf for leaf in binding_inputs if leaf in columns[US_PERSON_ENTITY]],
            ]
            person = read(
                store,
                US_PERSON_ENTITY,
                columns=list(dict.fromkeys(person_columns)),
                chunk_bytes=chunk_bytes,
                chunk_rows=chunk_rows,
            )
            groups: dict[str, pd.DataFrame] = {"household": household}
            for entity in US_GROUP_ENTITIES[1:]:
                wanted = [export_sampler.id_column(entity)] + [
                    leaf for leaf in binding_inputs if leaf in columns[entity]
                ]
                groups[entity] = read(
                    store,
                    entity,
                    columns=wanted,
                    chunk_bytes=chunk_bytes,
                    chunk_rows=chunk_rows,
                )
        root_attributes = read_root_attributes(base_path)
        return time_period, columns, nrows, sources, person, groups, root_attributes

    (
        time_period,
        source_columns,
        source_nrows,
        sources,
        person,
        groups,
        root_attributes,
    ) = clock.run("read_selection_inputs", read_selection_inputs)
    household = groups["household"]
    unit_counts = export_sampler.assert_units_nest_in_households(person)
    household_ids = sources["household_id"].to_numpy()
    household_weights = household[HOUSEHOLD_WEIGHT_COLUMN].to_numpy(dtype=np.float64)
    if not np.isfinite(household_weights).all() or (household_weights < 0).any():
        raise ValueError("household weights must be finite and non-negative.")
    year_labels, strata_columns = export_sampler.household_stratum_labels(
        household, person, (SOURCE_YEAR_COLUMN,)
    )
    by_source = source_household_groups(sources, year_labels, household_weights)
    source_of_household = pd.Series(
        sources["source_id"].to_numpy(), index=household_ids
    )
    weight_of_household = pd.Series(household_weights, index=household_ids)

    leaf_households: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for leaf in binding_inputs:
        for entity in US_ENTITIES:
            table = person if entity == US_PERSON_ENTITY else groups[entity]
            if leaf in table.columns:
                ids = (
                    None
                    if entity == US_PERSON_ENTITY
                    else table[export_sampler.id_column(entity)].to_numpy()
                )
                leaf_households[leaf] = (
                    entity,
                    table[leaf].to_numpy(),
                    export_sampler.household_of_rows(entity, person, ids),
                )
                break
    leaf_values, leaf_amounts = inputs_by_source(
        leaf_households, source_of_household, weight_of_household
    )
    source_ids = by_source.index.to_numpy(dtype=np.int64)
    probe_records, certainty_reasons = export_sampler.probe_carriers(
        probes, leaf_values, fraction=fraction, threshold=certainty_threshold
    )
    size_reasons, size_records = export_sampler.size_certainty_households(
        (*probes, gains_set),
        leaf_amounts,
        source_ids,
        np.ones(len(source_ids), dtype=np.float64),
        fraction=fraction,
        multiplier=size_certainty_multiplier,
    )
    for source_id, why in size_reasons.items():
        certainty_reasons.setdefault(source_id, []).extend(why)
    gains_record = export_sampler.probe_carriers(
        (gains_set,), leaf_values, fraction=fraction, threshold=0.0
    )[0][0]

    draw = clock.run(
        "draw",
        lambda: export_sampler.draw_households(
            source_ids,
            by_source["weight"].to_numpy(dtype=np.float64),
            by_source["label"].to_numpy(dtype=object),
            sorted(certainty_reasons),
            fraction=fraction,
            seed=seed,
        ),
    )

    # Every copy of a selected source household, at its source weight times
    # its group's factor (1 for a kept source household).
    selected_sources = pd.Series(draw.certainty, index=draw.selected_ids)
    label_of_source = by_source["label"]
    selected_households = sources[sources["source_id"].isin(draw.selected_ids)]
    selected_households = selected_households.sort_values("household_id")
    selected_household_ids = selected_households["household_id"].to_numpy(np.int64)
    copy_source_ids = selected_households["source_id"].to_numpy()
    kept = selected_sources.reindex(copy_source_ids).to_numpy(dtype=bool)
    copy_labels = label_of_source.reindex(copy_source_ids).to_numpy(dtype=object)
    factors = np.where(
        kept,
        1.0,
        [
            float(draw.strata[label]["noncertainty_weight_factor"])
            for label in copy_labels
        ],
    )
    copy_source_weights = weight_of_household.reindex(selected_household_ids).to_numpy(
        dtype=np.float64
    )
    copy_weights = copy_source_weights * factors
    household_draw = export_sampler.HouseholdDraw(
        selected_ids=selected_household_ids,
        adjusted_weights=copy_weights,
        source_weights=copy_source_weights,
        certainty=kept,
        labels=copy_labels,
        strata=draw.strata,
    )
    group_ids = {
        entity: groups[entity][export_sampler.id_column(entity)].to_numpy()
        for entity in US_GROUP_ENTITIES
    }
    masks = export_sampler.entity_row_masks(person, group_ids, selected_household_ids)
    expected_copies = set(
        zip(
            selected_households["source_id"].tolist(),
            sources.loc[selected_households.index, "copy"].tolist(),
            strict=True,
        )
    )
    copies_record = {
        str(copy): {
            "households": int(len(rows)),
            "weight_total": float(
                weight_of_household.reindex(rows["household_id"]).sum()
            ),
        }
        for copy, rows in sources.groupby("copy", sort=True)
    }
    selected_copy_index = sources.loc[selected_households.index, "copy"].to_numpy()
    selected_copies_record = {
        str(copy): {
            "households": int((selected_copy_index == copy).sum()),
            "weight_total": float(copy_weights[selected_copy_index == copy].sum()),
        }
        for copy in sorted(set(selected_copy_index.tolist()))
    }
    households_per_source = by_source["households"]
    del person, groups, leaf_households, leaf_values, leaf_amounts

    def read_selected_rows() -> dict[str, pd.DataFrame]:
        with pd.HDFStore(str(base_path), mode="r") as store:
            return {
                entity: export_sampler.read_table_rows(
                    store,
                    entity,
                    row_mask=masks[entity],
                    chunk_bytes=chunk_bytes,
                    chunk_rows=chunk_rows,
                )
                for entity in US_ENTITIES
            }

    tables = clock.run("read_selected_rows", read_selected_rows)
    if refuse_denied:
        from microcosm.build.us_runtime.h5_io import assert_h5_unchanged

        assert_h5_unchanged(base_path, source_sha256, consumer=consumer)
    elif export_sampler.sha256_file(base_path) != source_sha256:
        raise ValueError(f"{base_path} changed while being read.")

    household_table = tables["household"]
    adjusted = (
        household_draw.weight_of()
        .reindex(household_table[export_sampler.id_column("household")].to_numpy())
        .to_numpy(dtype=np.float64)
    )
    if np.isnan(adjusted).any():
        raise AssertionError("A selected household row has no drawn weight.")
    tables["household"] = household_table.drop(columns=[HOUSEHOLD_WEIGHT_COLUMN])
    frame = Frame(
        tables, US_SCHEMA, {"household": Weights(adjusted, WeightKind.CALIBRATED)}
    )
    del tables
    if out_path.exists():
        out_path.unlink()
    written_rows = {entity: int(frame.n(entity)) for entity in US_ENTITIES}
    clock.run("write_sample", lambda: write(frame, out_path, time_period))
    frame = None
    clock.run(
        "copy_root_attributes", lambda: write_root_attributes(out_path, root_attributes)
    )

    def verify() -> dict[str, object]:
        verification = export_sampler._verify_written_subsample(
            out_path,
            draw=household_draw,
            expected_rows=written_rows,
            source_path=base_path,
            chunk_bytes=chunk_bytes,
            chunk_rows=chunk_rows,
        )
        failures: list[str] = []
        if _attribute_identity(read_root_attributes(out_path)) != _attribute_identity(
            root_attributes
        ):
            failures.append("the sample's root attributes differ from the base's")
        with pd.HDFStore(str(out_path), mode="r") as store:
            written = export_sampler.read_table_rows(
                store,
                "household",
                columns=[SOURCE_ID_COLUMN, COPY_INDEX_COLUMN],
                chunk_bytes=chunk_bytes,
                chunk_rows=chunk_rows,
            )
        written_copies = set(
            zip(
                written[SOURCE_ID_COLUMN].astype(np.int64).tolist(),
                written[COPY_INDEX_COLUMN].astype(np.int64).tolist(),
                strict=True,
            )
        )
        if written_copies != expected_copies:
            failures.append(
                "the sample's copies are not every copy of the selected source "
                "households"
            )
        if failures:
            raise AssertionError(
                "The written sample failed verification: " + "; ".join(failures)
            )
        return {
            **verification,
            "root_attributes_match_source": True,
            "source_households_whole": True,
        }

    verification = clock.run("verify_sample", verify)
    output_sha256 = export_sampler.sha256_file(out_path)

    certainty_ids = sorted(certainty_reasons)
    strata = {}
    for label, record in draw.strata.items():
        members = by_source.index[by_source["label"].to_numpy() == label]
        # The group's total as written (every copy at its written weight),
        # not the draw's per-source-household vector: they differ by rounding.
        written_total = float(verification["stratum_weight_totals"][label])
        source_total = float(record["source_weight_total"])
        strata[label] = {
            **_source_keys(record),
            "sampled_weight_total": written_total,
            "conservation_abs_error": written_total - source_total,
            "conservation_rel_error": (
                0.0
                if source_total == 0.0
                else (written_total - source_total) / source_total
            ),
            "households": int(households_per_source.reindex(members).sum()),
            "sampled_households": int((copy_labels == label).sum()),
        }
    receipt: dict[str, object] = {
        "kind": RECEIPT_KIND,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": "tools/sample_us_base_households.py",
        "tool_source": _tool_source_record(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            # Generator streams may change across NumPy releases (NEP 19), so
            # the draw is reproducible given the seed and these versions.
            "libraries": export_sampler._library_versions(),
        },
        "source": {
            "path": str(base_path),
            "sha256": source_sha256,
            "size_bytes": base_path.stat().st_size,
            "time_period": time_period,
            "rows": source_nrows,
            "stored_columns": {
                entity: len(columns) for entity, columns in source_columns.items()
            },
            "group_units": unit_counts,
            "household_weight_total": float(household_weights.sum()),
            "source_households": int(len(by_source)),
            "capital_gains_source_households": int(
                by_source["capital_gains_copy"].sum()
            ),
            "copies": copies_record,
            "root_attributes": {
                name: _attribute_text(value) for name, value in root_attributes.items()
            },
        },
        "design": {
            "unit": "source_household",
            "unit_rule": UNIT_RULE,
            "fraction": fraction,
            "seed": seed,
            "group_rule": GROUP_RULE,
            "strata_columns": strata_columns,
            "certainty_threshold": float(certainty_threshold),
            "certainty_rule": CERTAINTY_RULE,
            "size_certainty_multiplier": float(size_certainty_multiplier),
            "size_certainty_rule": SIZE_CERTAINTY_RULE,
            "noncertainty_count_rule": NONCERTAINTY_COUNT_RULE,
            "draw_rule": DRAW_RULE,
            "weight_rule": WEIGHT_RULE,
            "conservation_rtol": export_sampler.CONSERVATION_RTOL,
        },
        "strata": strata,
        "certainty": {
            "source_households": len(certainty_ids),
            "households": int(households_per_source.reindex(certainty_ids).sum()),
            "probes_with_certainty": sorted(
                record.probe_id for record in probe_records if record.certainty
            ),
            "source_household_ids": certainty_ids,
            "source_household_reasons": {
                str(source_id): certainty_reasons[source_id]
                for source_id in certainty_ids
            },
        },
        "probes": [
            {
                **_source_keys(record.record()),
                "size_certainty": _source_keys(size_records.get(record.probe_id)),
                "sampled_carrier_source_households": int(
                    np.isin(record.carrier_household_ids, draw.selected_ids).sum()
                ),
            }
            for record in probe_records
        ],
        "capital_gains": {
            "inputs": list(CAPITAL_GAINS_INPUTS),
            "absent_inputs": list(gains_record.absent_inputs),
            "carrier_source_households": int(len(gains_record.carrier_household_ids)),
            "size_certainty": _source_keys(size_records.get(CAPITAL_GAINS_SET_ID)),
            "sampled_carrier_source_households": int(
                np.isin(gains_record.carrier_household_ids, draw.selected_ids).sum()
            ),
        },
        "selection": {
            "source_households": int(len(draw.selected_ids)),
            "certainty_source_households": int(draw.certainty.sum()),
            "drawn_source_households": int((~draw.certainty).sum()),
            "selected_source_household_ids_sha256": _ids_sha256(draw.selected_ids),
            "households": int(len(selected_household_ids)),
            "selected_household_ids_sha256": _ids_sha256(selected_household_ids),
            "copies": selected_copies_record,
            "rows": written_rows,
            "household_weight_total": float(copy_weights.sum()),
        },
        "output": {
            "path": str(out_path),
            "sha256": output_sha256,
            "size_bytes": out_path.stat().st_size,
            "root_attributes": sorted(root_attributes),
        },
        "verification": verification,
        "timing": clock.phases,
        "process_peak_rss_gib": round(export_sampler._rss_peak_bytes() / 2**30, 3),
    }
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    (out_dir / RECEIPT_FILENAME).write_text(text)
    return json.loads(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="source base H5")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--fraction",
        type=float,
        default=DEFAULT_FRACTION,
        help="share of each group's source households to draw (default 0.05)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--certainty-threshold",
        type=float,
        default=export_sampler.DEFAULT_CERTAINTY_THRESHOLD,
        help="keep every carrier of a probe with fraction x carriers below this",
    )
    parser.add_argument(
        "--size-certainty-multiplier",
        type=float,
        default=export_sampler.DEFAULT_SIZE_CERTAINTY_MULTIPLIER,
        help="keep every source household whose weighted amount of an input set "
        "is at least this many times the amount one sampled carrier stands for "
        "(0: off)",
    )
    parser.add_argument(
        "--chunk-mib", type=int, default=export_sampler.DEFAULT_CHUNK_BYTES // 2**20
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=None,
        help="rows per chunked read (default: sized from --chunk-mib)",
    )
    parser.add_argument(
        "--dataset-filename",
        default=None,
        help="output H5 name (default: the name of the --base path as given)",
    )
    args = parser.parse_args(argv)
    receipt = sample_base(
        args.base,
        args.out,
        fraction=args.fraction,
        seed=args.seed,
        certainty_threshold=args.certainty_threshold,
        size_certainty_multiplier=args.size_certainty_multiplier,
        chunk_bytes=int(args.chunk_mib) * 2**20,
        chunk_rows=args.chunk_rows,
        dataset_filename=args.dataset_filename,
    )
    selection = receipt["selection"]
    print(
        f"Wrote {selection['source_households']:,} source households "
        f"({selection['certainty_source_households']:,} kept whole) as "
        f"{selection['households']:,} households to {receipt['output']['path']}; "
        f"receipt {Path(args.out) / RECEIPT_FILENAME}.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
