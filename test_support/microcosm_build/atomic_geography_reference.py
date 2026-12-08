"""The row-by-row area draw and mapping check, kept as the tests' reference.

``microcosm.build.atomic_geography`` ran these two loops, one household at a
time, until microcosm#1815 rewrote them on arrays. They stay here unchanged,
apart from their names and the module prefix on what they import, so that
tests can hold the array code to the same areas, bit for bit, and the same
receipt.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import pandas as pd

from microcosm.build.atomic_geography import (
    ATOMIC_GEOGRAPHY_VALIDATION_SCOPE,
    AtomicSupport,
    _bind,
    _constraints,
    _household_stage,
    _require,
    _route,
    _SupportIndex,
    _text,
    derive_geography,
)
from microcosm.graph.canonical import canonical_json
from microcosm.graph.randomness import keyed_uniform

__all__ = ["reference_assign_atomic", "reference_validate_geography"]


def reference_assign_atomic(
    households: pd.DataFrame, spec: Mapping, supports: Mapping[str, AtomicSupport]
) -> pd.DataFrame:
    """Select atomic areas without changing row order, ids or observed geography."""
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
    result = pd.DataFrame(index=households.index)
    for name in spec["outputs"].values():
        result[name] = pd.array([pd.NA] * len(households), dtype="string")
    definition = hashlib.sha256(canonical_json(spec)).hexdigest()
    for system in spec["systems"]:
        positions = routing[system["id"]]
        support = supports[system["id"]]
        index = _SupportIndex(support)
        identities = list(
            households.iloc[positions][spec["identity"]].itertuples(
                index=False, name=None
            )
        )
        draws = [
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
            )
            for stage in system["stages"]
        ]
        for local, position in enumerate(positions):
            row = households.iloc[position]
            constraints = _constraints(row, system)
            area = row[system["observed_area"]] if system["observed_area"] else None
            observed = area is not None and not pd.isna(area)
            if observed:
                _require(_text(area), "invalid observed atomic code")
                match = index.area_index.get_indexer([area])[0]
                _require(
                    match >= 0
                    and all(
                        support.arrays[c][match] == value for c, value in constraints
                    ),
                    "observed atomic code is unsupported or conflicts",
                )
            else:
                for stage, uniforms in zip(system["stages"], draws, strict=True):
                    area = index.pick(
                        constraints, _household_stage(row, stage), uniforms[local]
                    )
                    constraints = tuple(
                        sorted({**dict(constraints), stage["level"]: area}.items())
                    )
            for key, value in (
                ("area", area),
                ("system", system["id"]),
                ("basis", "observed" if observed else "assigned"),
            ):
                result.iloc[position, result.columns.get_loc(spec["outputs"][key])] = (
                    value
                )
    return result


def reference_validate_geography(
    households: pd.DataFrame, spec: Mapping, supports: Mapping[str, AtomicSupport]
) -> dict:
    """Recheck constraints and functional mappings on a full or pruned population.

    Draws are not repeated. Initial support clones receive their own assignment
    after expansion; subsequent views retain it. Structural lineage verification
    remains the executor's responsibility. This gate is not a population-quality
    certificate.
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
        positions = pd.Index(support.arrays["area"]).get_indexer(
            rows[spec["outputs"]["area"]]
        )
        for (_, row), position in zip(rows.iterrows(), positions, strict=True):
            _require(
                all(
                    support.arrays[c][position] == v
                    for c, v in _constraints(row, system)
                ),
                "assigned area violates observed geography",
            )
            original = row[system["observed_area"]] if system["observed_area"] else None
            observed = original is not None and not pd.isna(original)
            _require(
                row[spec["outputs"]["basis"]]
                == ("observed" if observed else "assigned"),
                "assignment basis differs",
            )
            if observed:
                _require(
                    row[spec["outputs"]["area"]] == original,
                    "observed atomic area changed",
                )
    return {
        "outcome": "pass",
        "scope": ATOMIC_GEOGRAPHY_VALIDATION_SCOPE,
        "households": len(households),
        "support_sha256": {k: v.sha256 for k, v in sorted(supports.items())},
        "definition_sha256": hashlib.sha256(canonical_json(spec)).hexdigest(),
    }
