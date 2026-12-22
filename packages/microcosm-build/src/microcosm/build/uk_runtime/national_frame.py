"""The UK national build's Frame carrier: schema, construction, provenance.

DESIGN.md makes :class:`microcosm.frame.Frame` the atom of the stack —
structure established once at assembly, every operator working on the
validated bundle. This module is the UK national build's construction seam
for that carrier (#612): the schema constant, the constructor helper (which
is where Frame's linkage validation runs), the metadata accessors, the UK
residue validation, and the provenance record that travels *beside* the
Frame. Provenance cannot live in the Frame: ``Frame.metadata`` freezes to
plain values (no ``Path``), ``__slots__`` blocks attributes, and Frame
operations hard-construct ``Frame(...)`` so a subclass sheds its type.

Mass accounting rule for stages: a table-reshaping stage builds a new Frame
via :func:`uk_national_frame`, which shares the columns it is given, with an
explicitly extended ``mass_log``; a weight-only update on unchanged tables
goes through :meth:`Frame.with_weights`, which enforces the forward-only kind
transition and appends the record itself.

The ``household_weight`` column itself is a materialized export contract,
not carrier state (``engine_tables`` regenerates it from the typed weights
at every export boundary). The H5 loader validates stored-vs-typed
agreement before consuming the column into the Frame's typed vector.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.frame import (
    EntitySchema,
    Frame,
    MassChange,
    MassChangeRecord,
    WeightKind,
    Weights,
    copy_for_pandas_writes,
    engine_tables,
    fragmentation_warnings_silenced,
    put_frame_table,
    read_frame_table,
)
from microcosm.frame.table_copies import copy_table

__all__ = [
    "UK_BUILD_IDENTIFIER_COLUMNS",
    "UK_ENGINE_IDENTIFIER_MAX",
    "UK_ENERGY_PRICE_BASIS",
    "UK_ENERGY_PRICE_BASIS_ATTR",
    "UK_ENERGY_PRICE_BASIS_COLUMNS",
    "UK_EXPORTED_WEIGHT_COLUMNS",
    "UK_HOUSEHOLD_WEIGHT_KIND_ATTR",
    "UK_LINEAGE_IDENTIFIER_COLUMNS",
    "UK_MASS_LOG_ATTR",
    "UK_NATIONAL_EXPORT_DROPPED_COLUMNS",
    "UK_NATIONAL_H5_TABLES",
    "UK_NATIONAL_SCHEMA",
    "UK_RELEASE_LINES",
    "UK_TIME_PERIOD_METADATA_KEY",
    "UKNationalStage",
    "UKStagingProvenance",
    "load_uk_national_frame",
    "uk_build_identifier_frame",
    "uk_build_identifier_tables",
    "uk_build_identifiers",
    "require_uk_producer_isa_income_contract",
    "uk_household_weight_kind",
    "uk_identifier_range_failures",
    "uk_isa_income_contract",
    "uk_savings_income_projection",
    "uk_national_frame",
    "uk_release_identifier_tables",
    "uk_household_mass_conservation_receipt",
    "uk_time_period",
    "validate_uk_national_frame",
    "uk_published_release_frame",
    "uk_release_band_observation",
    "uk_release_export_dropped_columns",
    "uk_release_export_frame",
    "write_uk_national_frame",
]

UK_NATIONAL_SCHEMA = EntitySchema(group_entities=("benunit", "household"))

UK_TIME_PERIOD_METADATA_KEY = "time_period"

UK_NATIONAL_H5_TABLES = ("person", "benunit", "household", "time_period")
UK_HOUSEHOLD_WEIGHT_KIND_ATTR = "populace_household_weight_kind"
UK_MASS_LOG_ATTR = "populace_mass_log_json"
#: The root attribute in which policyengine-uk reads the price period of a
#: dataset's stored energy spending (policyengine-uk 2.148.1,
#: PolicyEngine/policyengine-uk#2571): a JSON object of ``period_type`` and
#: ``period_value``. The engine projects declared energy spending from that
#: period by its consumer price index; spending without a declaration stays
#: at its stored prices in every later year (PolicyEngine/policyengine-uk#2526).
UK_ENERGY_PRICE_BASIS_ATTR = "energy_price_basis"
#: The household spending the declaration describes: the three columns
#: policyengine-uk projects only from a declared period.
UK_ENERGY_PRICE_BASIS_COLUMNS = (
    "domestic_energy_consumption",
    "electricity_consumption",
    "gas_consumption",
)
#: Their price period. ``lcfs_consumption``, the one stage that writes them,
#: sets every household spend column at calendar-2024 prices, and the
#: stage-time gate ``uk_stage_lcfs_consumption_basis`` holds each step that
#: sets a level to that year (microcosm#1113).
UK_ENERGY_PRICE_BASIS: Mapping[str, object] = MappingProxyType(
    {"period_type": "calendar_year", "period_value": 2024}
)

# The persisted weight columns of the materialized export contract above:
# real columns on the tables, but plumbing rather than input mass. Consumers
# that total column mass (the input-mass parity surface, its reference
# emitter) must exclude them — the frame schema cannot, because the column
# is deliberately load-bearing here.
UK_EXPORTED_WEIGHT_COLUMNS = frozenset({"household_weight"})


def _assert_uk_benunit_nesting(person: pd.DataFrame) -> None:
    required = {"person_benunit_id", "person_household_id"}
    if not required.issubset(person.columns):
        # Belt-and-braces, not an escape hatch: at the validator seam the
        # Frame guarantees both membership columns exist, and at the
        # construction seam a missing column is refused a line later by the
        # kernel's own linkage validation, which names it.
        return
    placements = person[["person_benunit_id", "person_household_id"]].drop_duplicates()
    split = placements.loc[
        placements["person_benunit_id"].duplicated(keep=False),
        "person_benunit_id",
    ].drop_duplicates()
    if not split.empty:
        raise ValueError(
            "each benunit must belong to exactly one household; split "
            f"benunit id(s): {split.head(5).tolist()}."
        )


@dataclass(frozen=True)
class _UKSourceFileFingerprint:
    """Cheap stable-file identity used to bind a prior hash to an H5 load.

    Scope-reduced by #612 increment 3: stat identity (device/inode/mtime)
    cannot survive a file copy or a machine move, so it no longer carries
    any *run* identity — that role belongs to content addressing
    (``uk_frame_content_identity`` in the descent fences, the checkpointed
    build's content-addressed run config). What stays here is exactly what
    stat identity is good at: the mid-read race guard (the file must not
    change while it is being loaded) and re-binding the certified-candidate
    hash to the same on-disk file within one process.
    """

    device: int
    inode: int
    size_bytes: int
    modified_ns: int
    changed_ns: int


def _uk_source_file_fingerprint(path: Path) -> _UKSourceFileFingerprint:
    stat = path.stat()
    return _UKSourceFileFingerprint(
        device=stat.st_dev,
        inode=stat.st_ino,
        size_bytes=stat.st_size,
        modified_ns=stat.st_mtime_ns,
        changed_ns=stat.st_ctime_ns,
    )


def _weight_kind_from_stored(value: object) -> WeightKind:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    try:
        return WeightKind(str(value))
    except ValueError as exc:
        raise ValueError(f"Unknown stored UK household weight kind {value!r}.") from exc


def _read_weight_metadata(path: Path) -> tuple[object, object]:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to read UK national metadata.") from exc
    with h5py.File(path, mode="r") as file:
        return (
            file.attrs.get(
                UK_HOUSEHOLD_WEIGHT_KIND_ATTR,
                WeightKind.DESIGN.value,
            ),
            file.attrs.get(UK_MASS_LOG_ATTR, "[]"),
        )


def _write_weight_metadata(
    path: Path,
    *,
    weight_kind: WeightKind,
    mass_log: tuple[MassChangeRecord, ...],
) -> None:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to write UK national metadata.") from exc
    with h5py.File(path, mode="r+") as file:
        file.attrs[UK_HOUSEHOLD_WEIGHT_KIND_ATTR] = weight_kind.value
        file.attrs[UK_MASS_LOG_ATTR] = json.dumps(
            [_mass_change_record_payload(record) for record in mass_log],
            sort_keys=True,
        )


def _write_energy_price_basis(path: Path, household: pd.DataFrame) -> None:
    """Declare the energy spending's price period in an H5 that stores it.

    The JSON is written as policyengine-uk writes its own declaration, keys
    sorted, so the engine reads the basis the build priced the columns at.
    """

    if not any(column in household.columns for column in UK_ENERGY_PRICE_BASIS_COLUMNS):
        return
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to write UK national metadata.") from exc
    with h5py.File(path, mode="r+") as file:
        file.attrs[UK_ENERGY_PRICE_BASIS_ATTR] = json.dumps(
            dict(UK_ENERGY_PRICE_BASIS), sort_keys=True
        )


def _write_isa_income_contract(path: Path, contract: Mapping[str, object]) -> None:
    """Declare how the H5's savings interest holds ISA interest.

    policyengine-uk 2.162.2 reads the contract from this root attribute: the
    frame's own declaration, so a file never claims a layout its columns do not
    hold. Written as the engine writes its own declaration, keys sorted
    (microcosm#1095, microcosm#1360).
    """

    from microcosm.frame.adapters.policyengine_uk import (
        UK_ISA_INCOME_CONTRACT_ATTR,
        uk_isa_income_contract_from,
    )

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to write UK national metadata.") from exc
    with h5py.File(path, mode="r+") as file:
        file.attrs[UK_ISA_INCOME_CONTRACT_ATTR] = json.dumps(
            uk_isa_income_contract_from(contract), sort_keys=True
        )


def _write_savings_income_projection(path: Path, rule: str) -> None:
    """Declare the path the H5's savings income was calibrated to grow by.

    policyengine-uk 2.165.2 reads the rule from this root attribute and grows
    savings interest, other investment income and ISA interest by it in the
    years it covers (microcosm#1095, microcosm#1418).
    """

    from microcosm.frame.adapters.policyengine_uk import (
        UK_SAVINGS_INCOME_PROJECTION_ATTR,
        uk_savings_income_projection_from,
    )

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to write UK national metadata.") from exc
    with h5py.File(path, mode="r+") as file:
        file.attrs[UK_SAVINGS_INCOME_PROJECTION_ATTR] = (
            uk_savings_income_projection_from(rule)
        )


def _read_savings_income_projection(path: Path) -> str:
    """The H5's declared rule; a file declaring none reads as GDP per head."""

    from microcosm.frame.adapters.policyengine_uk import (
        UK_DEFAULT_SAVINGS_INCOME_PROJECTION,
        UK_SAVINGS_INCOME_PROJECTION_ATTR,
        uk_savings_income_projection_from,
    )

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to read UK national metadata.") from exc
    with h5py.File(path, mode="r") as file:
        stored = file.attrs.get(UK_SAVINGS_INCOME_PROJECTION_ATTR)
    if stored is None:
        return UK_DEFAULT_SAVINGS_INCOME_PROJECTION
    return uk_savings_income_projection_from(stored)


def _read_isa_income_contract(path: Path) -> dict[str, object]:
    """The H5's declared contract; a file declaring none reads as legacy gross."""

    from microcosm.frame.adapters.policyengine_uk import (
        UK_ISA_INCOME_CONTRACT_ATTR,
        UK_LEGACY_ISA_INCOME_CONTRACT,
        uk_isa_income_contract_from,
    )

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - UK H5 runtime dependency
        raise RuntimeError("h5py is required to read UK national metadata.") from exc
    with h5py.File(path, mode="r") as file:
        stored = file.attrs.get(UK_ISA_INCOME_CONTRACT_ATTR)
    if stored is None:
        return dict(UK_LEGACY_ISA_INCOME_CONTRACT)
    return uk_isa_income_contract_from(stored)


def _mass_log_from_stored(value: object) -> tuple[MassChangeRecord, ...]:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    try:
        payload = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError("Stored UK microcosm mass log is not valid JSON.") from exc
    if not isinstance(payload, list):
        raise ValueError("Stored UK microcosm mass log must be a JSON list.")
    records: list[MassChangeRecord] = []
    for entry in payload:
        if not isinstance(entry, dict):
            raise ValueError("Stored UK microcosm mass-log entries must be objects.")
        try:
            records.append(
                MassChangeRecord(
                    entity=str(entry["entity"]),
                    old_total=float(entry["old_total"]),
                    new_total=float(entry["new_total"]),
                    declared_factor=(
                        None
                        if entry.get("declared_factor") is None
                        else float(entry["declared_factor"])
                    ),
                    reason=str(entry["reason"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Stored UK microcosm mass-log entry is malformed."
            ) from exc
    return tuple(records)


def _mass_change_record_payload(record: MassChangeRecord) -> dict[str, object]:
    return {
        "entity": record.entity,
        "old_total": record.old_total,
        "new_total": record.new_total,
        "declared_factor": record.declared_factor,
        "reason": record.reason,
    }


@dataclass(frozen=True)
class UKStagingProvenance:
    """Where a UK national frame's bytes came from, carried beside it.

    The same idiom as ``UKCertifiedCandidateIdentity``: provenance is its own
    frozen record next to the data, never a field smuggled into the carrier.
    """

    source_h5: Path
    fingerprint: _UKSourceFileFingerprint


@dataclass(frozen=True)
class UKNationalStage:
    """One named ``Frame -> Frame`` national transform.

    The June national driver is retired, but a few stage factories still expose
    this small callable container as their compatibility surface.
    """

    name: str
    transform: Callable[[Frame], Frame]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("UKNationalStage.name must be non-empty.")
        if not callable(self.transform):
            raise TypeError("UKNationalStage.transform must be callable.")

    def run(self, frame: Frame) -> Frame:
        result = self.transform(frame)
        if not isinstance(result, Frame):
            raise TypeError(
                f"UK national stage {self.name!r} must return a microcosm Frame, "
                f"got {type(result).__name__}."
            )
        return result


def _read_uk_national_tables(
    path: str | Path,
) -> tuple[dict[str, Any], _UKSourceFileFingerprint, Path]:
    """Read a compact UK single-year H5's payload with the race guard."""

    requested_path = Path(path).expanduser()
    if requested_path.suffix != ".h5":
        raise ValueError("UK national dataset path must end with '.h5'.")
    input_path = requested_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"UK national dataset not found: {input_path}.")

    fingerprint_before = _uk_source_file_fingerprint(input_path)
    stored_kind, stored_mass_log = _read_weight_metadata(input_path)
    isa_income_contract = _read_isa_income_contract(input_path)
    savings_income_projection = _read_savings_income_projection(input_path)
    with pd.HDFStore(input_path, mode="r") as store:
        keys = {key.lstrip("/") for key in store.keys()}
        missing = sorted(set(UK_NATIONAL_H5_TABLES) - keys)
        if missing:
            raise ValueError(f"UK national dataset is missing table(s): {missing}.")
        raw_period = store["time_period"]
        if len(raw_period) != 1:
            raise ValueError(
                "UK national dataset time_period must contain exactly one value."
            )
        payload = {
            "person": read_frame_table(store, "person"),
            "benunit": read_frame_table(store, "benunit"),
            "household": read_frame_table(store, "household"),
            "time_period": str(raw_period.iloc[0]),
            "household_weight_kind": _weight_kind_from_stored(stored_kind),
            "mass_log": _mass_log_from_stored(stored_mass_log),
            "isa_income_contract": isa_income_contract,
            "savings_income_projection": savings_income_projection,
        }
    fingerprint_after = _uk_source_file_fingerprint(input_path)
    if fingerprint_after != fingerprint_before:
        raise RuntimeError(
            "UK national source H5 changed while it was being loaded; refusing "
            "to bind mixed or stale bytes to build stages."
        )
    return payload, fingerprint_after, input_path


def load_uk_national_frame(
    path: str | Path,
) -> tuple[Frame, UKStagingProvenance]:
    """Load a compact UK single-year H5 as a validated Frame plus provenance."""

    payload, fingerprint, input_path = _read_uk_national_tables(path)
    frame = _with_contiguous_tables(
        uk_national_frame(
            person=payload["person"],
            benunit=payload["benunit"],
            household=payload["household"],
            time_period=payload["time_period"],
            weight_kind=payload["household_weight_kind"],
            mass_log=payload["mass_log"],
            isa_income_contract=payload["isa_income_contract"],
            savings_income_projection=payload["savings_income_projection"],
        )
    )
    validate_uk_national_frame(frame)
    return frame, UKStagingProvenance(source_h5=input_path, fingerprint=fingerprint)


def _with_contiguous_tables(frame: Frame) -> Frame:
    """``frame`` with each table copied once, so each column lies in one piece.

    A UK single-year H5 is stored in PyTables' table format, which gives back
    a table's rows one after another: the values of one number column lie a
    whole row apart. NumPy can round a sum of products over such a column
    differently from one over a contiguous column, so both UK loaders make this
    one copy, in the block layout ``DataFrame.copy(deep=True)`` gives.
    """

    return Frame.adopt(
        {entity: copy_table(frame.table(entity)) for entity in frame.entities},
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def uk_national_frame(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    time_period: int | str,
    weight_kind: WeightKind = WeightKind.DESIGN,
    household_weights: Sequence[float] | np.ndarray | pd.Series | None = None,
    mass_log: tuple[MassChangeRecord, ...] = (),
    isa_income_contract: Mapping[str, object] | None = None,
    savings_income_projection: str | None = None,
) -> Frame:
    """Assemble the UK national tables into a validated Frame.

    ``isa_income_contract`` is how the savings columns hold ISA interest; the
    producer's own contract unless the tables came from a file declaring
    another (``load_uk_national_frame``). ``savings_income_projection`` is the
    path their savings income was calibrated to grow by, the producer's unless
    a file declared another or none; only a rule other than the producer's is
    kept in the frame's metadata.

    The typed household weights are built from ``household_weights`` when
    supplied, otherwise from a legacy input ``household_weight`` column. The
    stored carrier table never keeps that export column; materialization
    regenerates it from the typed vector. ``Frame.adopt`` enforces the
    structural invariants the shadow carrier never checked: group ids unique
    and sorted ascending, membership equality in both directions, global
    column uniqueness, weight health, and the UK invariant that a benunit's
    members share a household.

    No table is copied: the frame holds DataFrames of its own over the memory
    of the columns it is given. The caller may go on writing to its DataFrames
    through pandas, which copies a column before it changes it. A write into
    the memory itself (``np.copyto``, ``ufunc.at``, an array made writable)
    would reach the frame, so a step makes those only on arrays it built,
    before it calls this. As with ``Frame.replace_tables``, the columns are
    recorded for ``Frame.check_shared_columns`` only once a later operation
    shares them. Nor does this compare the columns an earlier operation
    recorded, as the ``Frame`` constructor does: a later check of the new
    frame compares those it still holds.

    Tables read straight from a UK single-year H5 have number columns that are
    spread out in memory, which can change the last digit of a sum of products
    over them. Load such a file with ``load_uk_national_frame`` or
    ``load_uk_rowwise_dataset``, which copy each table once.
    """

    period = "" if time_period is None else str(time_period)
    if not period.strip():
        raise ValueError("UK national frame time_period must be a non-empty string.")
    if household_weights is None and "household_weight" not in household.columns:
        raise ValueError(
            "uk_national_frame requires household_weights or a household_weight "
            "input column to seed the typed household vector."
        )
    weight_values = (
        household_weights
        if household_weights is not None
        else household["household_weight"].to_numpy(dtype="float64")
    )
    weights = Weights(
        values=np.asarray(weight_values, dtype="float64"),
        kind=weight_kind,
    )
    _assert_uk_benunit_nesting(person)
    carrier_household = copy_for_pandas_writes(household)
    if "household_weight" in carrier_household.columns:
        # ``del`` leaves the other columns where they are; ``DataFrame.drop``
        # can copy the columns that share a pandas block with the dropped one.
        del carrier_household["household_weight"]
    from microcosm.frame.adapters.policyengine_uk import (
        UK_ISA_INCOME_CONTRACT,
        UK_ISA_INCOME_CONTRACT_ATTR,
        UK_SAVINGS_INCOME_PROJECTION,
        UK_SAVINGS_INCOME_PROJECTION_ATTR,
        uk_isa_income_contract_from,
        uk_savings_income_projection_from,
    )

    contract = uk_isa_income_contract_from(
        UK_ISA_INCOME_CONTRACT if isa_income_contract is None else isa_income_contract
    )
    # The contract travels as the H5 attribute's JSON, which the graph's
    # frame-metadata store serialises as it is.
    metadata = {
        UK_TIME_PERIOD_METADATA_KEY: period,
        UK_ISA_INCOME_CONTRACT_ATTR: json.dumps(contract, sort_keys=True),
    }
    if savings_income_projection is not None:
        rule = uk_savings_income_projection_from(savings_income_projection)
        if rule != UK_SAVINGS_INCOME_PROJECTION:
            metadata[UK_SAVINGS_INCOME_PROJECTION_ATTR] = rule
    return Frame.adopt(
        tables={
            "person": copy_for_pandas_writes(person),
            "benunit": copy_for_pandas_writes(benunit),
            "household": carrier_household,
        },
        schema=UK_NATIONAL_SCHEMA,
        weights={"household": weights},
        mass_log=mass_log,
        metadata=metadata,
    )


def uk_isa_income_contract(frame: Frame) -> dict[str, object]:
    """How the frame's savings columns hold ISA interest (microcosm#1360)."""

    from microcosm.frame.adapters.policyengine_uk import frame_isa_income_contract

    return frame_isa_income_contract(frame)


def uk_savings_income_projection(frame: Frame) -> str:
    """The path the frame's savings income was calibrated to grow by.

    policyengine-uk 2.165.2 reads it from the H5 (microcosm#1095).
    """

    from microcosm.frame.adapters.policyengine_uk import (
        frame_savings_income_projection,
    )

    return frame_savings_income_projection(frame)


def require_uk_producer_isa_income_contract(frame: Frame, *, label: str) -> None:
    """Refuse a build input whose savings columns are not the producer's.

    A stage writes the producer's columns under the producer's declaration, so
    an input holding another layout (an older gross-interest file) would come
    out mislabelled; it is rebuilt from source instead.
    """

    from microcosm.frame.adapters.policyengine_uk import UK_ISA_INCOME_CONTRACT

    declared = uk_isa_income_contract(frame)
    if declared != dict(UK_ISA_INCOME_CONTRACT):
        raise ValueError(
            f"{label} declares the ISA income contract {declared}, not the "
            f"producer's {dict(UK_ISA_INCOME_CONTRACT)}; rebuild it from source."
        )


def uk_household_mass_conservation_receipt(
    frame: Frame, reason: str
) -> MassChangeRecord:
    """The receipt a column-writing stage records: the household weights pass
    through untouched, so old and new totals agree and the declared factor is
    1.0. The terminal family gate requires exactly this record under the
    stage's own reason, so a build whose stage moved household mass, or never
    ran, fails by name (the E8 pattern, now on every source stage). It is the
    record :meth:`Frame.with_weights` appends for the same weights, made
    without building a frame."""

    return frame._checked_weight_change(
        "household",
        frame.weights_for("household"),
        mass=MassChange(factor=1.0, reason=reason),
    )


def uk_time_period(frame: Frame) -> str:
    """The frame's UK time period label (e.g. ``"2023"``), from metadata."""

    period = frame.metadata.get(UK_TIME_PERIOD_METADATA_KEY)
    if not isinstance(period, str) or not period.strip():
        raise ValueError(
            "UK national frame time_period metadata must be a non-empty string."
        )
    return period


def uk_household_weight_kind(frame: Frame) -> WeightKind:
    """The kind of the frame's explicit household weights."""

    return frame.weights_for("household").kind


def _write_uk_single_year_tables(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    time_period: str,
    weight_kind: WeightKind,
    mass_log: tuple[MassChangeRecord, ...],
    isa_income_contract: Mapping[str, object],
    path: Path,
    savings_income_projection: str | None = None,
) -> Path:
    """The one physical writer for every UK single-year H5.

    ``savings_income_projection`` defaults to the producer's rule.
    """

    from microcosm.frame.adapters.policyengine_uk import UK_SAVINGS_INCOME_PROJECTION

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.h5")
    try:
        with pd.HDFStore(temporary_path) as store:
            put_frame_table(
                store,
                "person",
                person,
                preferred_format="table",
                data_columns=True,
            )
            put_frame_table(
                store,
                "benunit",
                benunit,
                preferred_format="table",
                data_columns=True,
            )
            put_frame_table(
                store,
                "household",
                household,
                preferred_format="table",
                data_columns=True,
            )
            store.put(
                "time_period",
                pd.Series([time_period]),
                format="table",
                data_columns=True,
            )
        _write_weight_metadata(
            temporary_path, weight_kind=weight_kind, mass_log=mass_log
        )
        _write_energy_price_basis(temporary_path, household)
        _write_isa_income_contract(temporary_path, isa_income_contract)
        _write_savings_income_projection(
            temporary_path,
            UK_SAVINGS_INCOME_PROJECTION
            if savings_income_projection is None
            else savings_income_projection,
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


#: Columns the release boundary drops from the written candidate (microcosm#1063
#: c9): the enhanced FRS stores ``incapacity_benefit_reported`` as an all-zero
#: legacy layer, so the pinned parity reference leaves it off the export
#: surface as a zero-share input, and the export-surface gate would refuse it
#: as an unlisted extra (microcosm#1095 retired its reviewed exclusion, which
#: never matched). The spine keeps the column (the SPI income stage reads it);
#: only the release H5 and its readback expectation lose it. The
#: five internal disability carriers (``frs_disability``'s
#: ``UK_INTERNAL_DISABILITY_REPORTED_COLUMNS``) are stage-internal inputs
#: that the export registers keep off the release (review of #1089).
#:
#: ``household.property_wealth`` (microcosm#1106, the uk-data#543 defect) is
#: formula-owned in policyengine-uk: it adds ``residential_property_value``
#: (itself ``main_residence_value`` + ``other_residential_property_value``)
#: and ``non_residential_property_value``. A persisted copy overrides that
#: sum, and the variable has no uprating index, so a saved WAS total stays at
#: its base-year level in every later year while the components grow (the
#: published aa31bdf6 year files hold it at growth 1.0000 from 2026 to 2030
#: against 1.1303 for the sum), and it also counts ``owned_land`` and the
#: ``other_property_value`` remainder the engine sum leaves out. The spine
#: keeps it (the WAS stage's identity gate, donor-range cap and later
#: segments read it); the engine derives it from the persisted components.
UK_RELEASE_EXPORT_DROPPED_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "person": (
        "incapacity_benefit_reported",
        "attendance_allowance_reported",
        "dla_sc_reported",
        "dla_m_reported",
        "pip_m_reported",
        "pip_dl_reported",
        # The salary-sacrifice conversion's pre-conversion pay carrier
        # (salary_sacrifice.SALSAC_PRE_CONVERSION_PAY_COLUMN): it exists so
        # the identity receipts can reverse the stage's in-place rewrite of a
        # converted record's pay, and is no engine input.
        "salary_sacrifice_pre_conversion_pay",
        # The landlord carrier (frs_spine.frs_reports_rent_from_other_property)
        # that keeps loss-making landlords in the CGT residential signal; it is
        # no engine input.
        "reports_rent_from_other_property",
        # The FRS bonus carrier (frs_spine.FRS_BONUS_CARRIER_COLUMN) the bonus
        # sacrifice conversion reads (microcosm#1340); it is no engine input.
        "frs_bonus_amount",
        # The in-household care hours carrier
        # (frs_spine.FRS_IN_HOUSEHOLD_CARE_HOURS_COLUMN) the Carer's Allowance
        # draw reads (microcosm#1418); it is no engine input.
        "frs_care_hours_in_household",
        # The care recipients carrier (frs_spine.FRS_CARE_RECIPIENTS_COLUMN)
        # frs_disability reads to write cares_for_severely_disabled_person
        # (microcosm#1095, A3); it is no engine input.
        "frs_care_recipients",
        # The admin UC limited capability carrier
        # (frs_spine.FRS_UC_LCW_STATUS_COLUMN) the uc_limited_capability stage
        # reads (microcosm#1095, Y1); it is no engine input.
        "frs_uc_lcw_status",
        # The admin UC housing element carrier
        # (frs_spine.FRS_UC_HOUSING_ELEMENT_COLUMN) the uc_housing_costs_claim
        # stage reads (B1 of microcosm#1710); it is no engine input.
        "frs_uc_housing_element_status",
        # The limiting condition carrier (frs_spine.FRS_CONDITION_LIMITS_COLUMN)
        # the uc_limited_capability stage's imputation cells read
        # (PolicyEngine/microcosm#1663); it is no engine input.
        "frs_condition_limits_activities",
        # The admin UC carer element carrier (frs_spine.FRS_UC_CARER_ELEMENT_COLUMN)
        # frs_disability checks the carer link against (microcosm#1095, A3 (f));
        # it is no engine input.
        "frs_uc_carer_element",
        # The gross receipts microcosm#1550 (microcosm#1439) stops writing:
        # the trading allowance stage stores the claim status instead. A frame
        # from an older spine would carry the receipts encoding into the
        # release, which the export gate refuses (microcosm#1095).
        "self_employment_gross_receipts",
        # The company car carriers (frs_spine.FRS_COMPANY_CAR_CARRIER_COLUMNS)
        # the company_cars stage reads to set policyengine-uk's company car
        # inputs (PolicyEngine/uk-autumn-budget-dashboard-2026#316); they are
        # no engine inputs.
        "frs_company_car_price_band",
        "frs_company_car_fuel_code",
        "frs_company_car_private_fuel",
        "frs_company_car_contribution",
        # The PIP categories (microcosm#1095, P1): policyengine-uk derives them
        # from pip_dl_points and pip_m_points, which the pip_points stage draws
        # within the stored awards; a persisted category would override the
        # points in every projected year. The spine keeps both, for the VED
        # exemption and the carer link.
        "pip_dl_category",
        "pip_m_category",
        # policyengine-uk's sum of the ISA interest parts (microcosm#1360). The
        # producer stores individual_savings_account_interest_income instead,
        # so no stage writes it; a persisted copy would override the sum and
        # never be uprated, so the boundary drops one should it appear.
        "tax_free_savings_income",
        # The tax credit severe disability condition (microcosm#1095, A4):
        # policyengine-uk's formula reads the disability categories and Armed
        # Forces Independence Payment, so no stage writes it; a persisted copy
        # would override the formula in every projected year, so the boundary
        # drops one should it appear.
        "is_severely_disabled_for_benefits",
    ),
    "benunit": (
        # The UC claim recency carrier (frs_spine.FRS_UC_CLAIM_MONTHS_COLUMN)
        # the uc_new_claimant_draw stage orders its draw by (microcosm#1095);
        # it is no engine input.
        "frs_uc_claim_months",
    ),
    "household": (
        "property_wealth",
        # The WAS chain's own draw of the main residence (microcosm#1112,
        # microcosm#931): was_wealth ranks England and Wales owners on it to
        # localise their homes and keeps it beside the localised value, and
        # regional_property_uprating divides by it. It is no engine input.
        "main_residence_value_rank_basis",
        # The point each owner read its cell or constituency knots at.
        # was_wealth keeps it so a high-value support copy can read its home
        # at a new key (microcosm#1815, microcosm#1521). It is no engine input.
        "main_residence_value_slice_point",
        # Since policyengine-uk 2.164.0 these add the person cash_isa_balance
        # and stocks_and_shares_isa_balance, which the isa_subscriptions stage
        # splits them into (microcosm#1415). A stored total would override the
        # sum, so a reform or situation that edits a person's balance would
        # leave it unchanged. The spine keeps both (the WAS stage writes them
        # and the split reads them); the engine sums the person balances.
        "cash_isa",
        "stocks_and_shares_isa",
        # The root's IMD decile carrier
        # (frs_spine.FRS_AREA_CONDITIONING_COLUMNS, microcosm#931): each
        # household's IMD decile within its nation, which the clone-first
        # spine's area assignment reads; it is no engine input. The root's
        # other area-conditioning carrier, council_tax_band_observed, leaves
        # with the release (microcosm#1521): the household land overlay reads
        # it to tell a band the survey gave from a placeholder or a drawn one
        # (terminal_gates.UK_ALLOWED_EXTRA_EXPORT_COLUMNS).
        "imd_decile",
        # The council-tax localisation's two carriers (microcosm#931): each
        # bill's provenance from frs_council_tax
        # (frs_council_tax.FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN), which
        # council_tax_localise reads to choose a household's path, and the
        # paid bill council_tax_localise keeps from before it localises
        # (spine_council_tax.COUNCIL_TAX_FRS_BILL_COLUMN), which was_wealth's
        # council-tax predictor reads. They are no engine inputs.
        "council_tax_bill_provenance",
        "council_tax_frs_bill",
        # The LCFS licence gate's probability that each household pays for a
        # licence, which lcfs_consumption stores and tv_licence_holding draws
        # the TV licence inputs from (microcosm#2040). It is no engine input.
        "tv_licence_holding_probability",
    ),
}

#: What the national line's release boundary drops beside
#: :data:`UK_RELEASE_EXPORT_DROPPED_COLUMNS` (microcosm#931): each entity's
#: geographic clone index (``geographic_clones.ladder_clone_index_column``).
#: The national line builds on a spine of one geographic clone, so every index
#: is zero there: a constant column the degenerate-surface gate would fail,
#: which tells a consumer nothing. The dense line's export keeps them, as the
#: lineage of its clones.
UK_NATIONAL_EXPORT_DROPPED_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        entity: (ladder_clone_index_column(entity),)
        for entity in ("person", "benunit", "household")
    }
)

#: The UK release lines: the national seam and the geographic K-clone pool of
#: the local line. A gate context declares one as its ``release_line``
#: (``weighted_integrity``), and an export is cut for one.
UK_RELEASE_LINES = frozenset({"national", "local"})


def uk_release_export_dropped_columns(
    line: str | None = None,
) -> Mapping[str, tuple[str, ...]]:
    """What the release boundary drops on ``line``, by entity (microcosm#931).

    On every line the reviewed export exclusions
    (:data:`UK_RELEASE_EXPORT_DROPPED_COLUMNS`); on the national line each
    entity's geographic clone index as well
    (:data:`UK_NATIONAL_EXPORT_DROPPED_COLUMNS`), after them. ``line`` is a
    gate context's ``release_line``: ``"national"``, ``"local"`` (the dense
    line's K-clone pool) or ``None``, a caller that declares no line, which
    the boundary treats as the local line. Any other is refused.
    """

    if line is not None and line not in UK_RELEASE_LINES:
        raise ValueError(
            f"A release export's line must be one of {sorted(UK_RELEASE_LINES)} "
            f"or None, got {line!r}."
        )
    if line != "national":
        return UK_RELEASE_EXPORT_DROPPED_COLUMNS
    return MappingProxyType(
        {
            entity: (
                *UK_RELEASE_EXPORT_DROPPED_COLUMNS.get(entity, ()),
                *UK_NATIONAL_EXPORT_DROPPED_COLUMNS.get(entity, ()),
            )
            for entity in ("person", "benunit", "household")
        }
    )


#: The largest identifier policyengine-uk stores. Its five identifier
#: variables (``person_id``, ``benunit_id``, ``household_id``,
#: ``person_benunit_id``, ``person_household_id``) are 32-bit integers, and a
#: larger stored value wraps (microcosm#1194, pe-uk#2273).
UK_ENGINE_IDENTIFIER_MAX = 2_147_483_647

#: The column that keeps each entity's build identifier beside its release
#: identifier. The clone stages number copies by adding a power of ten per
#: copy, so a built frame's identifiers run far past the engine's range; every
#: draw in the build is keyed on them, so the build keeps them and the release
#: boundary renumbers. The lineage columns (``*_source_id``, the clone
#: indices) describe the build identifier.
UK_BUILD_IDENTIFIER_COLUMNS: Mapping[str, str] = {
    "person": "person_build_id",
    "benunit": "benunit_build_id",
    "household": "household_build_id",
}

#: Every identifier column of a built UK frame beside the schema's id and
#: membership columns and the household's true source
#: (``source_household_id``, which the shared helper skips for every country):
#: each entity's build identifier and pre-clone source id
#: (``{entity}_source_id``). They label records rather than measure them, so
#: input mass skips them as it skips entity ids
#: (:func:`microcosm.build.input_mass.input_mass_structural_columns`): the
#: copy id table renumbers copy rows, which moves their weighted sums with no
#: change in the data (microcosm#931).
UK_LINEAGE_IDENTIFIER_COLUMNS: tuple[str, ...] = (
    *UK_BUILD_IDENTIFIER_COLUMNS.values(),
    *(f"{entity}_source_id" for entity in UK_BUILD_IDENTIFIER_COLUMNS),
)

_UK_ENTITY_IDENTIFIER_COLUMNS: Mapping[str, str] = {
    "person": "person_id",
    "benunit": "benunit_id",
    "household": "household_id",
}
_UK_PERSON_MEMBERSHIP_COLUMNS: Mapping[str, str] = {
    "benunit": "person_benunit_id",
    "household": "person_household_id",
}


def _uk_build_identifier_state(tables: Mapping[str, pd.DataFrame]) -> bool:
    """Whether the tables carry the build-identifier columns: all or none."""

    present = [
        entity
        for entity, column in UK_BUILD_IDENTIFIER_COLUMNS.items()
        if column in tables[entity].columns
    ]
    if present and len(present) != len(UK_BUILD_IDENTIFIER_COLUMNS):
        missing = sorted(set(UK_BUILD_IDENTIFIER_COLUMNS) - set(present))
        raise ValueError(
            "UK tables carry a build identifier on some entities only; "
            f"{missing} lack theirs."
        )
    return bool(present)


def _uk_mapped_identifiers(
    values: np.ndarray, source: np.ndarray, target: np.ndarray, *, label: str
) -> np.ndarray:
    """``values`` read through the one-to-one map ``source[i] -> target[i]``."""

    order = np.argsort(source, kind="stable")
    ordered = source[order]
    if len(ordered) > 1 and (ordered[1:] == ordered[:-1]).any():
        raise ValueError(f"UK {label} identifiers are not unique.")
    position = np.searchsorted(ordered, values)
    inside = position < len(ordered)
    if not inside.all() or not (ordered[position[inside]] == values[inside]).all():
        raise ValueError(f"UK {label} memberships name an identifier with no row.")
    return target[order][position]


def uk_release_identifier_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    universe: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """The three tables with identifiers inside the engine's range (microcosm#1194).

    Per entity the release identifier is one plus the rank of the build
    identifier among the entity's rows, so row order is untouched and the
    numbering depends on nothing but the identifiers themselves. The person
    table's two memberships map through the same arrays. The build identifier
    stays beside each release identifier (``UK_BUILD_IDENTIFIER_COLUMNS``).

    ``universe`` is the tables the release holds when ``tables`` are a subset
    of their rows (a per-clone engine block): the rank is then taken in the
    universe, so each row gets the identifier it has in the release.

    Idempotent: tables that already carry the build identifiers are returned
    as they are.
    """

    if _uk_build_identifier_state(tables):
        return dict(tables)
    whole = tables if universe is None else universe
    result: dict[str, pd.DataFrame] = {}
    whole_build: dict[str, np.ndarray] = {}
    whole_release: dict[str, np.ndarray] = {}
    for entity, column in _UK_ENTITY_IDENTIFIER_COLUMNS.items():
        whole_build[entity] = whole[entity][column].to_numpy(dtype=np.int64)
        order = np.argsort(whole_build[entity], kind="stable")
        ordered = whole_build[entity][order]
        if len(ordered) > 1 and (ordered[1:] == ordered[:-1]).any():
            raise ValueError(f"UK {entity} identifiers are not unique.")
        whole_release[entity] = np.empty(len(order), dtype=np.int64)
        whole_release[entity][order] = np.arange(1, len(order) + 1, dtype=np.int64)
        table = tables[entity]
        build = table[column].to_numpy(dtype=np.int64)
        release = (
            whole_release[entity]
            if universe is None
            else _uk_mapped_identifiers(
                build, whole_build[entity], whole_release[entity], label=entity
            )
        )
        renumbered = copy_for_pandas_writes(table)
        renumbered[column] = release.astype(table[column].dtype)
        with fragmentation_warnings_silenced():
            renumbered.insert(
                renumbered.columns.get_loc(column) + 1,
                UK_BUILD_IDENTIFIER_COLUMNS[entity],
                build,
            )
        result[entity] = renumbered
    person = result["person"]
    for entity, column in _UK_PERSON_MEMBERSHIP_COLUMNS.items():
        person[column] = _uk_mapped_identifiers(
            person[column].to_numpy(dtype=np.int64),
            whole_build[entity],
            whole_release[entity],
            label=entity,
        ).astype(tables["person"][column].dtype)
    return result


def uk_build_identifier_tables(
    tables: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """The inverse of :func:`uk_release_identifier_tables`.

    A reader that replays the build's identifier-keyed draws, or joins a
    release to its spine, needs the build identifiers back. Tables that
    carry none are returned as they are.
    """

    if not _uk_build_identifier_state(tables):
        return dict(tables)
    result: dict[str, pd.DataFrame] = {}
    build: dict[str, np.ndarray] = {}
    release: dict[str, np.ndarray] = {}
    for entity, column in _UK_ENTITY_IDENTIFIER_COLUMNS.items():
        table = tables[entity]
        carrier = UK_BUILD_IDENTIFIER_COLUMNS[entity]
        build[entity] = table[carrier].to_numpy(dtype=np.int64)
        release[entity] = table[column].to_numpy(dtype=np.int64)
        restored = table.drop(columns=[carrier])
        restored[column] = build[entity].astype(table[column].dtype)
        result[entity] = restored
    person = result["person"]
    for entity, column in _UK_PERSON_MEMBERSHIP_COLUMNS.items():
        person[column] = _uk_mapped_identifiers(
            person[column].to_numpy(dtype=np.int64),
            release[entity],
            build[entity],
            label=entity,
        ).astype(tables["person"][column].dtype)
    return result


def uk_identifier_range_failures(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """Why written identifiers would not survive policyengine-uk, if they would not.

    The engine stores them as 32-bit integers: a value above
    ``UK_ENGINE_IDENTIFIER_MAX`` wraps, and two that wrap to the same value
    merge. The messages name the column only: never an identifier, and never a
    count of rows.
    """

    failures: list[str] = []
    columns = [
        *(
            (entity, column, True)
            for entity, column in _UK_ENTITY_IDENTIFIER_COLUMNS.items()
        ),
        *(
            ("person", column, False)
            for column in _UK_PERSON_MEMBERSHIP_COLUMNS.values()
        ),
    ]
    for entity, column, unique in columns:
        if column not in tables[entity].columns:
            failures.append(f"Written {entity} table lacks {column!r}.")
            continue
        values = pd.to_numeric(tables[entity][column], errors="coerce")
        if values.isna().any() or (values != np.floor(values)).any():
            failures.append(f"Written {column!r} is not a whole number on every row.")
            continue
        if (values < 1).any():
            failures.append(f"Written {column!r} has a value below 1.")
        if (values > UK_ENGINE_IDENTIFIER_MAX).any():
            failures.append(
                f"Written {column!r} has a value above the 32-bit range "
                "policyengine-uk stores."
            )
        if unique and values.duplicated().any():
            failures.append(f"Written {column!r} repeats a value.")
    return failures


def uk_build_identifiers(table: pd.DataFrame, entity: str) -> np.ndarray:
    """One entity table's build identifiers, whether or not it was renumbered."""

    carrier = UK_BUILD_IDENTIFIER_COLUMNS[entity]
    column = (
        carrier if carrier in table.columns else _UK_ENTITY_IDENTIFIER_COLUMNS[entity]
    )
    return table[column].to_numpy(dtype=np.int64)


def uk_build_identifier_frame(frame: Frame) -> Frame:
    """A loaded release frame back on its build identifiers; others unchanged."""

    tables = {
        entity: frame.table(entity) for entity in ("person", "benunit", "household")
    }
    if not _uk_build_identifier_state(tables):
        return frame
    restored = uk_build_identifier_tables(tables)
    return uk_national_frame(
        person=restored["person"],
        benunit=restored["benunit"],
        household=restored["household"],
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )


#: The components of policyengine-uk's two share keys, whose UK totals a
#: release carries (policyengine-uk 2.178.0, PolicyEngine/policyengine-uk#2901):
#: corporate_sector_wealth adds the first two and consumption the twelve
#: spending categories (``policyengine_uk.utils.uk_totals.components``). The
#: engine tier checks this list, and the sums, against policyengine-uk's own.
UK_TOTAL_COMPONENTS: tuple[str, ...] = (
    "corporate_wealth",
    "private_pension_wealth",
    "food_and_non_alcoholic_beverages_consumption",
    "alcohol_and_tobacco_consumption",
    "clothing_and_footwear_consumption",
    "housing_water_and_electricity_consumption",
    "household_furnishings_consumption",
    "health_consumption",
    "transport_consumption",
    "communication_consumption",
    "recreation_consumption",
    "education_consumption",
    "restaurants_and_hotels_consumption",
    "miscellaneous_consumption",
)
UK_TOTAL_PREFIX = "uk_total_"
UK_TOTAL_COLUMNS: tuple[str, ...] = tuple(
    f"{UK_TOTAL_PREFIX}{component}" for component in UK_TOTAL_COMPONENTS
)


def uk_household_totals(household: pd.DataFrame, weights: Any) -> pd.DataFrame:
    """The household table with the UK total of each share-key component.

    policyengine-uk's ``shareholding`` and ``consumption_shareholding`` divide
    a household's corporate wealth and spending by the UK's totals where the
    data carries them, so a simulation of part of the file (a region, an
    extract, a household subset) gives each household its share of the UK's
    totals. Without them, each part shares the national totals out among its
    own households. A release holds every UK household, so it carries them:
    each ``uk_total_*`` column is the same on every row, its component's sum
    at ``weights``, as ``policyengine_uk.utils.uk_totals.uk_totals`` sums it
    (María's call of 19 November 2026; her ruling D-e on
    PolicyEngine/policyengine-uk#2896). The table comes back as it is when it
    already carries these totals, or holds none of the components (a test
    frame); one holding only some of them is refused.
    """

    present = [column for column in UK_TOTAL_COMPONENTS if column in household]
    if not present:
        return household
    if len(present) != len(UK_TOTAL_COMPONENTS):
        missing = sorted(set(UK_TOTAL_COMPONENTS) - set(present))
        raise ValueError(
            "The UK totals need every component of policyengine-uk's share "
            f"keys; the household table lacks {missing}."
        )
    weight = np.asarray(weights, dtype=np.float64)
    if weight.shape != (len(household),):
        raise ValueError("The UK totals need one household weight per household.")
    totals: dict[str, float] = {}
    for component in UK_TOTAL_COMPONENTS:
        values = pd.to_numeric(household[component], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(values).all():
            raise ValueError(f"The UK total of {component} needs finite values.")
        totals[f"{UK_TOTAL_PREFIX}{component}"] = float(np.sum(values * weight))
    if all(
        column in household
        and np.array_equal(
            household[column].to_numpy(dtype=np.float64),
            np.full(len(household), total),
        )
        for column, total in totals.items()
    ):
        return household
    return household.assign(**totals)


def uk_release_band_observation(household: pd.DataFrame) -> pd.DataFrame:
    """Mark the bands drawn by the SPI housing shell as unobserved at export.

    SPI households inherit their FRS parent's observation flag on the spine,
    even when the shell draws a different band. Both release lines report
    the provenance of the band they actually export (microcosm#1521).
    """

    from .frs_area_draw_columns import FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN
    from .spi_support import SPI_SYNTHETIC_SUPPORT_CHANNEL, support_channel_column

    flag = FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN
    channel = support_channel_column("household")
    if flag not in household or channel not in household:
        return household
    drawn = household[channel].eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).fillna(False)
    if not (drawn & household[flag]).any():
        return household
    return household.assign(**{flag: household[flag].mask(drawn, False)})


def uk_release_export_frame(frame: Frame, *, line: str | None = None) -> Frame:
    """The frame the release boundary writes: reviewed export exclusions dropped.

    ``line`` is a gate context's ``release_line``; the boundary drops what
    :func:`uk_release_export_dropped_columns` lists for it, on the national
    line each entity's geographic clone index too (microcosm#931). The three
    area codes leave under the consumers' names on every line (microcosm#1114,
    ``geography_ladder.UK_EXPORT_AREA_CODE_COLUMNS``). The identifiers leave
    inside the 32-bit range the engine stores, with the build identifiers
    beside them (microcosm#1194, :func:`uk_release_identifier_tables`). The
    households carry the UK totals of the share keys' components at the
    frame's weights (:func:`uk_household_totals`); the dataset-year division
    sums them again at the weights the file stores
    (``weight_year.uk_dataset_year_frame``). A frame that already left on
    ``line`` passes unchanged: a household table with a consumer name and no
    ladder name is not renamed again, since the release cut's gates re-export
    the candidate they load (microcosm#931), and one with both is refused.
    The columns this frame shares are checked first, because a later check of
    the new frame can't see those that are dropped or built anew below.
    """

    from .geography_ladder import UK_EXPORT_AREA_CODE_COLUMNS, export_area_code_columns

    frame.check_shared_columns()
    drops = uk_release_export_dropped_columns(line)
    tables: dict[str, pd.DataFrame] = {}
    changed = False
    for entity in ("person", "benunit", "household"):
        table = frame.table(entity)
        dropped = [
            column for column in drops.get(entity, ()) if column in table.columns
        ]
        if dropped:
            table = table.drop(columns=dropped)
            changed = True
        if entity == "household":
            observed = uk_release_band_observation(table)
            if observed is not table:
                table = observed
                changed = True
            if any(ladder in table.columns for ladder in UK_EXPORT_AREA_CODE_COLUMNS):
                table = export_area_code_columns(table)
                changed = True
            totalled = uk_household_totals(table, frame.weights_for("household").values)
            if totalled is not table:
                table = totalled
                changed = True
        tables[entity] = table
    if not _uk_build_identifier_state(tables):
        tables = uk_release_identifier_tables(tables)
        changed = True
    if not changed:
        return frame
    return uk_national_frame(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
        isa_income_contract=uk_isa_income_contract(frame),
        savings_income_projection=uk_savings_income_projection(frame),
    )


def uk_published_release_frame(frame: Frame) -> Frame:
    """A published release file read back, through today's export boundary.

    A cut compares with the current build of its line (microcosm#1095), whose
    file already left through the export boundary of its own build. A dense
    file carries the consumers' area-code names (microcosm#1114), and so does
    a national file built since microcosm#931. Those names go back to the
    ladder's first, so the boundary writes them again and the reference leaves
    with today's drops and names, exactly as the candidate does. A national
    file built before microcosm#931 carries none and only takes the drops.
    """

    from .geography_ladder import UK_EXPORT_AREA_CODE_COLUMNS

    household = frame.table("household")
    published = {
        export: ladder
        for ladder, export in UK_EXPORT_AREA_CODE_COLUMNS.items()
        if export in household.columns
    }
    shadowed = sorted(
        ladder for ladder in published.values() if ladder in household.columns
    )
    if shadowed:
        raise ValueError(
            "A published release file carries both the ladder and the consumer "
            f"names of the area code(s) {shadowed}; it did not leave through "
            "the export boundary."
        )
    if published:
        frame = uk_national_frame(
            person=frame.table("person"),
            benunit=frame.table("benunit"),
            household=household.rename(columns=published),
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=frame.weights_for("household").values,
            mass_log=frame.mass_log,
            isa_income_contract=uk_isa_income_contract(frame),
            savings_income_projection=uk_savings_income_projection(frame),
        )
    return uk_release_export_frame(frame)


def write_uk_national_frame(frame: Frame, path: str | Path) -> Path:
    """Atomically write a validated UK national Frame as a staging H5."""

    validate_uk_national_frame(frame)
    output_path = Path(path)
    if output_path.suffix != ".h5":
        raise ValueError("UK national staging path must end with '.h5'.")
    tables = engine_tables(frame, weighted_entities=("household",))
    return _write_uk_single_year_tables(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        mass_log=frame.mass_log,
        isa_income_contract=uk_isa_income_contract(frame),
        path=output_path,
        savings_income_projection=uk_savings_income_projection(frame),
    )


@dataclass(frozen=True)
class _UKGateSurface:
    """The duck-attr evidence surface the legacy UK gate modules read.

    Mirrors the national build's gate-evidence adapter: the three entity
    tables plus the metadata gates consult (``time_period``,
    ``household_weight_kind``, ``mass_log``). Lives here — the Frame-carrier
    seam — as the single copy shared by the battery bindings and the legacy
    report evaluator, neither of which may import the other.
    """

    person: pd.DataFrame
    benunit: pd.DataFrame
    household: pd.DataFrame
    time_period: str
    household_weight_kind: WeightKind
    mass_log: tuple[MassChangeRecord, ...]


def _uk_gate_surface(frame: Frame) -> _UKGateSurface:
    if not isinstance(frame, Frame):
        raise TypeError("UK gate evidence must be a Frame instance.")
    tables = engine_tables(frame)
    return _UKGateSurface(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        time_period=uk_time_period(frame),
        household_weight_kind=uk_household_weight_kind(frame),
        mass_log=frame.mass_log,
    )


def validate_uk_national_frame(frame: Frame) -> None:
    """Structural revalidation plus the UK residue, at every seam.

    ``Frame.table`` returns a new table that cannot change the stored one,
    but a write into ``Frame._tables``, or by ``ufunc.at``, can still break
    the invariants construction proved — the retired shadow-carrier
    validator rechecked structure at every seam,
    and this validator must be no weaker: it re-runs every constructor
    invariant via :meth:`Frame.revalidate`, then checks what only the UK
    contract knows — the exact export schema (person/benunit/household,
    household-only typed weights, no links), the time-period metadata,
    the UK invariant that a benunit's members share a household, and
    agreement between the weight total and the latest household
    :class:`MassChangeRecord`.
    """

    if not isinstance(frame, Frame):
        raise TypeError("UK national stages must operate on Frame instances.")
    frame.revalidate()
    if tuple(frame.entities) != UK_NATIONAL_SCHEMA.entities:
        raise ValueError(
            f"UK national frame entities must be {UK_NATIONAL_SCHEMA.entities}; "
            f"got {tuple(frame.entities)}."
        )
    if tuple(frame.weighted_entities) != ("household",):
        raise ValueError(
            "UK national frames carry household typed weights only; got "
            f"explicit weights for {tuple(frame.weighted_entities)}. The "
            "staging artifact exports household_weight alone, and the loader "
            "rejects any other reserved weight column."
        )
    if frame.schema.links:
        raise ValueError(
            "UK national frames declare no links; the staging writer "
            "persists entity tables only and would silently drop them."
        )
    _assert_uk_benunit_nesting(frame.table("person"))
    uk_time_period(frame)
    weights = frame.weights_for("household")
    household = frame.table("household")
    reserved = sorted(UK_EXPORTED_WEIGHT_COLUMNS & set(household.columns))
    if reserved:
        raise ValueError(
            "UK national Frame carrier must not persist exported weight "
            f"column(s): {reserved}; use typed weights instead."
        )
    household_records = [
        record for record in frame.mass_log if record.entity == "household"
    ]
    if household_records and not np.isclose(
        household_records[-1].new_total,
        float(weights.values.sum()),
        rtol=1e-9,
        atol=0.0,
    ):
        raise ValueError(
            "UK national frame household weight total disagrees with the "
            "latest household MassChangeRecord."
        )
