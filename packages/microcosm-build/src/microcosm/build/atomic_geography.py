"""Country-neutral atomic geography support, assignment and functional lookups.

Publisher adapters supply one row per atomic area. Country declarations choose
constraints, sampling stages and output names. Observed geography is never
overwritten. This module does not acquire sources or certify their authority.
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from types import MappingProxyType
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd

from microcosm.graph.canonical import canonical_json
from microcosm.graph.randomness import keyed_uniform

RELATIONS = frozenset({"exact", "best_fit", "official_tabulation", "inferred_modal"})
#: The scope :func:`validate_geography`'s receipt records for its checks.
ATOMIC_GEOGRAPHY_VALIDATION_SCOPE = "atomic_geography_mapping_integrity"
_U53 = 2**53


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("Atomic geography: " + message)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.strip() == value


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate metadata key")
        result[key] = value
    return result


@dataclass(frozen=True)
class AtomicSupport:
    """Validated, immutable arrays decoded from a pinned support artifact."""

    metadata: Mapping
    arrays: Mapping[str, np.ndarray]
    sha256: str


def encode_atomic_support(metadata: Mapping, arrays: Mapping[str, np.ndarray]) -> bytes:
    """Create deterministic NPZ bytes; validate through the same decoder as readers."""
    _require("metadata_json" not in arrays, "reserved metadata array")
    output = BytesIO()
    members = {**arrays, "metadata_json": np.asarray(canonical_json(metadata).decode())}
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name, array in sorted(members.items()):
            _require(_text(name) and name.isidentifier(), "invalid array name")
            member = BytesIO()
            np.lib.format.write_array(member, np.asarray(array), allow_pickle=False)
            info = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, member.getvalue())
    payload = output.getvalue()
    decode_atomic_support(payload)
    return payload


def decode_atomic_support(payload: bytes) -> AtomicSupport:
    """Refuse ambiguous mappings, object arrays, untyped columns and invalid weights."""
    _require(type(payload) is bytes, "support requires immutable bytes")
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        _require(len(set(archive.files)) == len(archive.files), "duplicate array")
        meta_array = archive["metadata_json"]
        _require(
            meta_array.shape == () and meta_array.dtype.kind == "U", "metadata encoding"
        )
        metadata = json.loads(str(meta_array.item()), object_pairs_hook=_unique_json)
        _require(
            isinstance(metadata, dict)
            and set(metadata)
            == {"version", "system", "level", "code_system", "vintage", "columns"}
            and type(metadata["version"]) is int
            and metadata["version"] == 1,
            "metadata schema",
        )
        _require(
            all(
                _text(metadata[k])
                for k in ("system", "level", "code_system", "vintage")
            ),
            "area identity",
        )
        columns = metadata["columns"]
        _require(
            isinstance(columns, dict) and "area" in columns and bool(columns),
            "column metadata",
        )
        _require(set(archive.files) == {"metadata_json", *columns}, "undeclared array")
        arrays = {}
        for name, description in columns.items():
            _require(
                _text(name) and name.isidentifier() and name != "metadata_json",
                "column name",
            )
            _require(isinstance(description, dict), "column description")
            array = archive[name]
            _require(
                array.ndim == 1 and len(array) > 0, "nonempty one-dimensional support"
            )
            kind = description.get("kind")
            if kind == "code":
                _require(
                    set(description) == {"kind", "source", "vintage", "relation"},
                    "code metadata",
                )
                _require(
                    array.dtype.kind == "U" and np.all(np.char.str_len(array) > 0),
                    "nonempty string codes",
                )
                _require(np.all(np.char.strip(array) == array), "whitespace in codes")
                _require(
                    _text(description["vintage"])
                    and description["relation"] in RELATIONS,
                    "mapping relation or vintage",
                )
            else:
                _require(
                    kind == "weight"
                    and set(description) == {"kind", "source", "basis"},
                    "weight metadata",
                )
                _require(
                    array.dtype.kind in "iu" and np.all(array >= 0),
                    "nonnegative integer weights",
                )
                _require(_text(description["basis"]), "sampling basis")
                # Python accumulation cannot wrap before the bound is checked.
                total = sum(int(value) for value in array)
                _require(0 < total <= _U53, "weight total outside exact sampling range")
                array = array.astype(np.int64)
            _require(_text(description["source"]), "source identity")
            # Bytes-backed arrays cannot be made writable by changing flags.
            arrays[name] = np.frombuffer(array.tobytes(), dtype=array.dtype)
        area = arrays["area"]
        _require(columns["area"]["kind"] == "code", "atomic area must be a code")
        _require(
            columns["area"]["vintage"] == metadata["vintage"], "atomic vintage mismatch"
        )
        _require(
            columns["area"]["relation"] == "exact", "atomic identity must be exact"
        )
        _require(
            all(len(a) == len(area) for a in arrays.values()), "array lengths differ"
        )
        _require(len(np.unique(area)) == len(area), "atomic codes must be unique")
        _require(
            any(c["kind"] == "weight" for c in columns.values()),
            "missing sampling weights",
        )
    frozen = {
        **metadata,
        "columns": MappingProxyType(
            {k: MappingProxyType(v) for k, v in columns.items()}
        ),
    }
    return AtomicSupport(
        MappingProxyType(frozen),
        MappingProxyType(arrays),
        hashlib.sha256(payload).hexdigest(),
    )


def _stage_schema(stage) -> bool:
    """A stage samples by one weight column, or by one chosen per household.

    ``weight_by`` reads each household's ``input`` code and samples by the
    weight column ``map`` names for it, or by ``default`` where the code is
    missing (microcosm#931). A stage declares one form, never both, so a
    declaration without ``weight_by`` keeps its canonical bytes and draws.
    """
    if not isinstance(stage, dict) or not _text(stage.get("level")):
        return False
    if set(stage) == {"level", "weight"}:
        return _text(stage["weight"])
    rule = stage.get("weight_by")
    return (
        set(stage) == {"level", "weight_by"}
        and isinstance(rule, dict)
        and set(rule) == {"input", "map", "default"}
        and _text(rule["input"])
        and _text(rule["default"])
        and isinstance(rule["map"], dict)
        and bool(rule["map"])
        and all(_text(code) and _text(weight) for code, weight in rule["map"].items())
    )


def _stage_weights(stage: Mapping) -> tuple[str, ...]:
    """Every weight column a stage can sample by."""
    if "weight" in stage:
        return (stage["weight"],)
    rule = stage["weight_by"]
    return (*rule["map"].values(), rule["default"])


def validate_assignment_spec(spec: Mapping) -> dict:
    """Normalize a graph parameter mapping without accepting undeclared options.

    All geography code columns use strings, preserving leading zeroes. A later
    engine adapter may declare a separate storage conversion when needed.
    """
    value = json.loads(canonical_json(spec))
    _require(
        set(value) == {"version", "identity", "stream", "outputs", "systems"}
        and value["version"] == 1
        and type(value["version"]) is int,
        "assignment schema",
    )
    identity, outputs, systems = value["identity"], value["outputs"], value["systems"]
    _require(
        isinstance(identity, list)
        and bool(identity)
        and all(_text(c) for c in identity)
        and len(set(identity)) == len(identity),
        "stable identity columns",
    )
    _require(
        isinstance(outputs, dict)
        and set(outputs) == {"area", "system", "basis"}
        and all(_text(c) for c in outputs.values())
        and len(set(outputs.values())) == 3,
        "assignment outputs",
    )
    keyed_uniform(stream=tuple(value["stream"]), keys=[])
    _require(isinstance(systems, list) and bool(systems), "area systems")
    ids, layers = set(), {}
    for system in systems:
        _require(
            isinstance(system, dict)
            and set(system)
            == {
                "id",
                "level",
                "code_system",
                "vintage",
                "source",
                "selector",
                "constraints",
                "observed_area",
                "stages",
                "layers",
            },
            "system schema",
        )
        _require(
            all(
                _text(system[k])
                for k in ("id", "level", "code_system", "vintage", "source")
            ),
            "system identity",
        )
        _require(system["id"] not in ids, "duplicate system")
        ids.add(system["id"])
        selector = system["selector"]
        _require(
            isinstance(selector, dict)
            and all(
                _text(c)
                and isinstance(v, list)
                and bool(v)
                and all(_text(x) for x in v)
                and len(set(v)) == len(v)
                for c, v in selector.items()
            ),
            "system selector",
        )
        _require(
            system["observed_area"] is None or _text(system["observed_area"]),
            "observed atomic column",
        )
        constraints = system["constraints"]
        _require(isinstance(constraints, list), "constraints")
        seen = set()
        for c in constraints:
            _require(
                isinstance(c, dict)
                and set(c) == {"input", "support", "required"}
                and _text(c["input"])
                and _text(c["support"])
                and type(c["required"]) is bool,
                "constraint schema",
            )
            _require(
                c["support"] not in seen and c["support"] != "area",
                "duplicate or atomic constraint",
            )
            seen.add(c["support"])
        stages = system["stages"]
        _require(isinstance(stages, list) and bool(stages), "sampling stages")
        _require(all(_stage_schema(s) for s in stages), "stage schema")
        _require(
            stages[-1]["level"] == "area"
            and len({s["level"] for s in stages}) == len(stages),
            "stages must end at the unique atomic level",
        )
        _require(isinstance(system["layers"], list), "layers")
        local_layers = set()
        for layer in system["layers"]:
            _require(
                isinstance(layer, dict)
                and set(layer) == {"input", "output", "vintage", "relation", "source"}
                and all(_text(x) for x in layer.values())
                and layer["relation"] in RELATIONS,
                "layer schema",
            )
            name = layer["output"]
            _require(
                name not in outputs.values() and name not in local_layers,
                "duplicate layer output",
            )
            local_layers.add(name)
            layers.setdefault(name, []).append(layer)
    required = set(identity)
    for system in systems:
        required.update(system["selector"])
        required.update(c["input"] for c in system["constraints"])
        required.update(
            s["weight_by"]["input"] for s in system["stages"] if "weight_by" in s
        )
        if system["observed_area"]:
            required.add(system["observed_area"])
    _require(
        not required.intersection({*outputs.values(), *layers}),
        "observed or identity columns would be overwritten",
    )
    return value


def _bind(spec: Mapping, supports: Mapping[str, AtomicSupport]):
    spec = validate_assignment_spec(spec)
    _require(
        set(supports) == {s["id"] for s in spec["systems"]}, "support systems differ"
    )
    for system in spec["systems"]:
        support = supports[system["id"]]
        _require(
            all(
                support.metadata[k] == system[v]
                for k, v in (
                    ("system", "id"),
                    ("level", "level"),
                    ("code_system", "code_system"),
                    ("vintage", "vintage"),
                )
            ),
            "support identity differs from declaration",
        )
        columns = support.metadata["columns"]
        for c in system["constraints"]:
            _require(
                c["support"] in columns and columns[c["support"]]["kind"] == "code",
                "unknown constraint",
            )
        for s in system["stages"]:
            _require(
                s["level"] in columns
                and columns[s["level"]]["kind"] == "code"
                and all(
                    weight in columns and columns[weight]["kind"] == "weight"
                    for weight in _stage_weights(s)
                ),
                "unknown stage column",
            )
        for layer in system["layers"]:
            description = columns.get(layer["input"], {})
            _require(
                description.get("kind") == "code"
                and all(
                    description[k] == layer[k]
                    for k in ("source", "vintage", "relation")
                ),
                "layer source, relation or vintage differs",
            )
    return spec


def _route(households: pd.DataFrame, spec: Mapping) -> dict[str, np.ndarray]:
    masks, claimed = {}, np.zeros(len(households), dtype=np.int64)
    for system in spec["systems"]:
        mask = np.ones(len(households), dtype=bool)
        for name, accepted in system["selector"].items():
            mask &= households[name].isin(accepted).to_numpy()
        masks[system["id"]] = np.flatnonzero(mask)
        claimed += mask
    _require(np.all(claimed == 1), "every household must match exactly one area system")
    return masks


def _constraints(row, system) -> tuple:
    values = []
    for c in system["constraints"]:
        value = row[c["input"]]
        if pd.isna(value):
            _require(not c["required"], "missing required observed geography")
        else:
            _require(_text(value), "observed codes require nonempty strings")
            values.append((c["support"], value))
    return tuple(sorted(values))


def _household_stage(row, stage: Mapping) -> Mapping:
    """The stage with the one weight column this household samples by."""
    rule = stage.get("weight_by")
    if rule is None:
        return stage
    value = row[rule["input"]]
    if pd.isna(value):
        return {"level": stage["level"], "weight": rule["default"]}
    _require(_text(value), "weight-by codes require nonempty strings")
    _require(value in rule["map"], "weight-by code has no declared weight")
    return {"level": stage["level"], "weight": rule["map"][value]}


class _SupportIndex:
    """Index each observed-column pattern once, rather than scanning per household."""

    def __init__(self, support):
        self.support = support
        self.groupings = {}
        self.area_index = pd.Index(support.arrays["area"])
        self.draw_cells = {}

    def rows(self, constraints):
        columns = tuple(k for k, _ in constraints)
        if columns not in self.groupings:
            if columns:
                table = pd.DataFrame({c: self.support.arrays[c] for c in columns})
                # Always group by a list: normalize pandas' single-column key below.
                groups = table.groupby(list(columns), sort=False, observed=True).indices
                self.groupings[columns] = {
                    (k,) if len(columns) == 1 and not isinstance(k, tuple) else k: v
                    for k, v in groups.items()
                }
            else:
                self.groupings[columns] = {(): np.arange(len(self.area_index))}
        key = tuple(v for _, v in constraints)
        _require(
            key in self.groupings[columns],
            "observed constraints have no common support",
        )
        return self.groupings[columns][key]

    def cell(self, constraints, stage):
        """The levels of one draw cell and their cumulative sampling mass."""
        key = (constraints, stage["level"], stage["weight"])
        if key not in self.draw_cells:
            rows = self.rows(constraints)
            levels, inverse = np.unique(
                self.support.arrays[stage["level"]][rows], return_inverse=True
            )
            weights = np.zeros(len(levels), dtype=np.int64)
            np.add.at(weights, inverse, self.support.arrays[stage["weight"]][rows])
            cumulative = np.cumsum(weights).tolist()
            _require(cumulative[-1] > 0, "constraint cell has zero sampling mass")
            self.draw_cells[key] = levels, cumulative
        return self.draw_cells[key]

    def pick(self, constraints, stage, u):
        levels, cumulative = self.cell(constraints, stage)
        # Integer inverse CDF: no floating-point rounding across a cell boundary.
        threshold = (int(u * _U53) * cumulative[-1]) // _U53
        return str(levels[bisect.bisect_right(cumulative, threshold)])

    def pick_many(self, constraints, stage, uniforms: np.ndarray) -> np.ndarray:
        """:meth:`pick` for every uniform of one cell's households, as strings."""
        levels, cumulative = self.cell(constraints, stage)
        thresholds = _thresholds(np.asarray(uniforms, dtype=np.float64), cumulative[-1])
        picked = np.searchsorted(
            np.asarray(cumulative, dtype=np.int64), thresholds, side="right"
        )
        return levels[picked].astype(object)


def _thresholds(uniforms: np.ndarray, total: int) -> np.ndarray:
    """``(int(u * 2**53) * total) // 2**53`` for every uniform, exactly.

    The product passes 64 bits, so it is taken in two halves of the scaled
    uniform ``m = hi * 2**26 + lo``: ``floor(m * total / 2**53)`` is
    ``(hi * total + floor(lo * total / 2**26)) // 2**27``, and with ``total``
    below ``2**31`` each term stays below ``2**63``. A larger total takes
    Python's integers.
    """
    scaled = (uniforms * float(_U53)).astype(np.int64)
    if total >= 2**31:
        return np.asarray(
            [(int(m) * total) // _U53 for m in scaled.tolist()], dtype=np.int64
        )
    high = scaled >> 26
    low = scaled & ((1 << 26) - 1)
    return (high * total + ((low * total) >> 26)) >> 27


def _codes(values: np.ndarray) -> np.ndarray:
    """Integer codes of an object column, a missing value as -1."""
    return pd.factorize(values, use_na_sentinel=True)[0].astype(np.int64)


def _require_codes(values: np.ndarray, message: str) -> None:
    for value in pd.unique(values):
        _require(_text(value), message)


def _system_inputs(rows: pd.DataFrame, system: Mapping):
    """Each constraint's observed values and where they are present, checked
    as :func:`_constraints` checks one household's."""
    inputs = []
    for c in system["constraints"]:
        values = rows[c["input"]].to_numpy(dtype=object)
        present = ~pd.isna(values)
        _require(
            bool(present.all()) or not c["required"],
            "missing required observed geography",
        )
        _require_codes(values[present], "observed codes require nonempty strings")
        inputs.append((c["support"], values, present))
    return inputs


def _assign_system(
    rows: pd.DataFrame,
    system: Mapping,
    support: AtomicSupport,
    draws: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """One system's households' areas and whether each was observed.

    The households are grouped by what a draw reads of them (their observed
    constraints and their weight-by codes), then, stage by stage, by the area
    the stage before drew, so each draw cell's households take their areas
    in one integer inverse-CDF read. A household's area depends on its own
    uniforms and its own cell, as when each was drawn alone.
    """
    index = _SupportIndex(support)
    count = len(rows)
    inputs = _system_inputs(rows, system)
    areas = np.full(count, None, dtype=object)
    observed = np.zeros(count, dtype=bool)
    if system["observed_area"]:
        original = rows[system["observed_area"]].to_numpy(dtype=object)
        observed = ~pd.isna(original)
        if observed.any():
            _require_codes(original[observed], "invalid observed atomic code")
            match = index.area_index.get_indexer(original[observed])
            agrees = match >= 0
            if agrees.all():
                for name, values, present in inputs:
                    held = present[observed]
                    agrees[held] &= (
                        support.arrays[name][match[held]].astype(object)
                        == values[observed][held]
                    )
            _require(
                bool(agrees.all()), "observed atomic code is unsupported or conflicts"
            )
            areas[observed] = original[observed]
    drawn = np.flatnonzero(~observed)
    if not len(drawn):
        return areas, observed
    # What a draw reads of a household: its observed constraints, then each
    # stage's weight-by code. Households that agree on all of them share
    # every draw cell until the areas they draw part them.
    read = [_codes(values[drawn]) for _, values, _ in inputs]
    read += [
        _codes(rows[stage["weight_by"]["input"]].to_numpy(dtype=object)[drawn])
        for stage in system["stages"]
        if stage.get("weight_by") is not None
    ]
    if read:
        _, first, group = np.unique(
            np.column_stack(read), axis=0, return_index=True, return_inverse=True
        )
        group = np.asarray(group, dtype=np.int64).reshape(-1)
    else:
        first, group = np.zeros(1, dtype=np.int64), np.zeros(len(drawn), dtype=np.int64)
    representatives = [rows.iloc[drawn[position]] for position in first.tolist()]
    constraints = [_constraints(row, system) for row in representatives]
    stages = [
        [_household_stage(row, stage) for stage in system["stages"]]
        for row in representatives
    ]
    # A cell is one group's households that have drawn the same areas so far.
    cell = group.copy()
    cell_group = np.arange(len(representatives), dtype=np.int64)
    picked = np.full(len(drawn), None, dtype=object)
    for number, stage in enumerate(system["stages"]):
        uniforms = np.asarray(draws[number], dtype=np.float64)[drawn]
        order = np.argsort(cell, kind="stable")
        bounds = np.flatnonzero(np.diff(cell[order])) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(order)]))
        for begin, end in zip(starts.tolist(), ends.tolist(), strict=True):
            members = order[begin:end]
            identity = int(cell[members[0]])
            picked[members] = index.pick_many(
                constraints[identity],
                stages[int(cell_group[identity])][number],
                uniforms[members],
            )
        if number == len(system["stages"]) - 1:
            break
        # The next stage's cells: this stage's, parted by the area drawn.
        area_codes, area_values = pd.factorize(picked)
        pairs, parted = np.unique(
            np.column_stack((cell, area_codes)), axis=0, return_inverse=True
        )
        constraints = [
            tuple(
                sorted(
                    {
                        **dict(constraints[int(former)]),
                        stage["level"]: str(area_values[int(code)]),
                    }.items()
                )
            )
            for former, code in pairs.tolist()
        ]
        cell_group = cell_group[pairs[:, 0]]
        cell = np.asarray(parted, dtype=np.int64).reshape(-1)
    areas[drawn] = picked
    return areas, observed


def assign_atomic(
    households: pd.DataFrame, spec: Mapping, supports: Mapping[str, AtomicSupport]
) -> pd.DataFrame:
    """Select atomic areas without changing row order, ids or observed geography.

    Each system's households are drawn cell by cell on arrays
    (:func:`_assign_system`), where each was once drawn alone in a loop over
    the rows; the areas are the same, bit for bit (microcosm#1815). A table
    with more than one defect is refused for one of them, by the check that
    meets it first, which need not be the first row's.
    """
    spec = _bind(spec, supports)
    _require(
        not set(spec["outputs"].values()).intersection(households.columns),
        "assignment output already exists",
    )
    _require(
        not households[spec["identity"]].isna().any().any()
        and not households.duplicated(spec["identity"]).any(),
        "null or duplicate draw identity",
    )
    routing = _route(households, spec)
    written = {
        key: np.full(len(households), None, dtype=object) for key in spec["outputs"]
    }
    definition = hashlib.sha256(canonical_json(spec)).hexdigest()
    for system in spec["systems"]:
        positions = routing[system["id"]]
        support = supports[system["id"]]
        rows = households.iloc[positions]
        identities = list(rows[spec["identity"]].itertuples(index=False, name=None))
        draws = [
            np.asarray(
                keyed_uniform(
                    stream=tuple(spec["stream"]),
                    keys=[
                        (
                            *identity,
                            system["id"],
                            stage["level"],
                            definition,
                            support.sha256,
                        )
                        for identity in identities
                    ],
                ),
                dtype=np.float64,
            )
            for stage in system["stages"]
        ]
        areas, observed = _assign_system(rows, system, support, draws)
        written["area"][positions] = areas
        written["system"][positions] = system["id"]
        written["basis"][positions] = np.where(observed, "observed", "assigned")
    result = pd.DataFrame(index=households.index)
    for key, name in spec["outputs"].items():
        result[name] = pd.array(written[key], dtype="string")
    return result


def derive_geography(
    households: pd.DataFrame, spec: Mapping, supports: Mapping[str, AtomicSupport]
) -> pd.DataFrame:
    """Functional area lookups, including explicitly identified non-nesting conventions."""
    spec = _bind(spec, supports)
    routing = _route(households, spec)
    result = pd.DataFrame(index=households.index)
    for name in sorted(
        {layer["output"] for s in spec["systems"] for layer in s["layers"]}
    ):
        result[name] = pd.array([pd.NA] * len(households), dtype="string")
    for system in spec["systems"]:
        positions = routing[system["id"]]
        rows = households.iloc[positions]
        support = supports[system["id"]]
        assigned_system = rows[spec["outputs"]["system"]]
        _require(
            assigned_system.notna().all() and assigned_system.eq(system["id"]).all(),
            "assigned system disagrees with routing",
        )
        locations = pd.Index(support.arrays["area"]).get_indexer(
            rows[spec["outputs"]["area"]]
        )
        _require(np.all(locations >= 0), "missing atomic mapping")
        for layer in system["layers"]:
            result.iloc[positions, result.columns.get_loc(layer["output"])] = (
                support.arrays[layer["input"]][locations]
            )
    return result


def validate_geography(
    households: pd.DataFrame, spec: Mapping, supports: Mapping[str, AtomicSupport]
) -> dict:
    """Recheck constraints and functional mappings on a full or pruned population.

    Draws are not repeated. Initial support clones receive their own assignment
    after expansion; subsequent views retain it. Structural lineage verification
    remains the executor's responsibility. This gate is not a population-quality
    certificate. Each system's households are checked on arrays, check by
    check, where each household was once checked alone (microcosm#1815).
    """
    spec = _bind(spec, supports)
    expected = derive_geography(households, spec, supports)
    for name in expected:
        _require(
            households[name].astype("string").equals(expected[name]),
            "derived geography differs from atomic mapping",
        )
    routing = _route(households, spec)
    for system in spec["systems"]:
        support = supports[system["id"]]
        rows = households.iloc[routing[system["id"]]]
        assigned = rows[spec["outputs"]["area"]].to_numpy(dtype=object)
        positions = pd.Index(support.arrays["area"]).get_indexer(assigned)
        for name, values, present in _system_inputs(rows, system):
            _require(
                bool(
                    np.all(
                        support.arrays[name][positions[present]].astype(object)
                        == values[present]
                    )
                ),
                "assigned area violates observed geography",
            )
        if system["observed_area"]:
            original = rows[system["observed_area"]].to_numpy(dtype=object)
            observed = ~pd.isna(original)
        else:
            original = np.full(len(rows), None, dtype=object)
            observed = np.zeros(len(rows), dtype=bool)
        basis = rows[spec["outputs"]["basis"]].to_numpy(dtype=object)
        _require(
            all(
                isinstance(stated, str)
                and stated == ("observed" if seen else "assigned")
                for stated, seen in zip(basis, observed.tolist(), strict=True)
            ),
            "assignment basis differs",
        )
        _require(
            all(
                isinstance(value, str) and value == kept
                for value, kept in zip(
                    assigned[observed], original[observed], strict=True
                )
            ),
            "observed atomic area changed",
        )
    return {
        "outcome": "pass",
        "scope": ATOMIC_GEOGRAPHY_VALIDATION_SCOPE,
        "households": len(households),
        "support_sha256": {k: v.sha256 for k, v in sorted(supports.items())},
        "definition_sha256": hashlib.sha256(canonical_json(spec)).hexdigest(),
    }
