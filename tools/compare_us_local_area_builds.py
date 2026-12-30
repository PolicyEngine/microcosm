#!/usr/bin/env python3
"""Compare two builds of the US local-area release on the results they stored.

Usage::

    uv run python tools/compare_us_local_area_builds.py \\
        --candidate <build folder> --reference <build folder> \\
        [--candidate-calibration-summary <checkpoints/calibration_summary.json>] \\
        [--reference-calibration-summary <...>] [--releases-json <releases.json>] \\
        [--blocking-mode <local mode>] [--limit <text> ...] \\
        --out-prefix <path prefix>

A build folder is one build's folder of the release on the Hub
(``releases/microcosm-us-2024-local/<build>/``). The tool reads its
``calibration_diagnostics.json``, ``build_manifest.json`` and
``release_manifest.json``, and ``run_identity.json`` and ``gate_summary.json``
when they are there. It reads no dataset file and imports no engine: the
comparison is of the per-target results each build stored, in seconds, by the
country-neutral :mod:`microcosm.build.stored_target_comparison`. This file is
its US adapter:

- **Rows.** Each stored row becomes a target spec again (name, family, entity,
  period, filter, value, metadata), so the release's own rules can read it.
  The level is the US level rule of ``us/spec/target_sets.yaml``
  (``ledger_geography_level``, then ``geography_level``). The area is the
  state FIPS, the four-digit district code or the county FIPS; the parent area
  is the state.
- **One yardstick.** The compared rows are weighed by the local release's own
  rule (``us_runtime.target_loss_weights.us_acs_local_target_loss_weights``,
  row mapping ``us_acs_local.v1``; the county mapping
  ``us_acs_local_county.v2`` of ``tools/us_acs_local_county_surface.py`` when
  county or ACS household rows are compared), computed from those rows alone,
  so both builds carry the same weights. The tool checks that the reference's
  copies of the rows give the same weights. The loss cap is 10, the local
  release's county-mode cap (``COUNTY_TARGET_LOSS_CAP``) and the UK scorers';
  each other cap a build calibrated with (1.0 for a state-mode build) is
  reported as a sensitivity line. A build whose county rows had their own cap
  (``--county-target-loss-cap-scope county_rows``) is read under the caps it
  declared, not under the solver's one-cap equivalent of them.
- **Own weights.** As a check on the reading, the tool recomputes each build's
  weights over its own whole surface under the mapping it recorded, and
  compares their digest with the one the build recorded, if it recorded one.
- **Blocking subset.** Each row is marked with the clause of the local
  product's declared mode that keeps it (``compiled:<clause>``): the
  candidate's recorded ``--soi-mode`` unless ``--blocking-mode`` names
  another. A row no clause accepts is outside the subset. Builds made before
  the compile made the population rows (microcosm#1760) stored each area's
  total population (the ladder's ``pop_state_``, ``pop_cd_`` and
  ``pop_county_`` rows) without the ``target_role`` the population clauses
  now test; each such row is tested as ``target_role: population_total``.
- **Identity.** Each build's diagnostics SHA-256 (checked against its release
  manifest), feed and county-facts digests where recorded, target registry,
  ladder, engine, code and mode; and whether the two agree.
- **Reports.** Effective sample size by state and district from each build's
  ``weight_origin`` gate; held-out county rows from a checkpoint
  ``calibration_summary.json`` that records the build's diagnostics SHA-256.

It writes ``<out-prefix>.json`` (the scorecard, with per-row values) and
``<out-prefix>.md`` (totals and breakdowns, no per-row values). The decision
is the owner's: no threshold is applied, and the scorecard records what each
candidate rule would have decided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from microcosm.build.stored_target_comparison import (
    LEFT_OUT_IDENTITY_DIFFERS,
    LEFT_OUT_TARGET_VALUE_DIFFERS,
    AreaEffectiveSampleSize,
    HeldOutResults,
    HeldOutTarget,
    StoredBuild,
    StoredTarget,
    compare_stored_builds,
    render_markdown,
    signed_relative_error,
)
from microcosm.build.us_runtime.target_loss_weights import (
    ACS_LOCAL_POPULATION_PREFIXES,
)
from microcosm.build.us_runtime.target_nesting import (
    POPULATION_FAMILY,
    POPULATION_TOTAL_ROLE,
)

RELEASE = "microcosm-us-2024-local"
LOCAL_PRODUCT = "local"
DIAGNOSTICS_FILENAME = "calibration_diagnostics.json"
BUILD_MANIFEST_FILENAME = "build_manifest.json"
RELEASE_MANIFEST_FILENAME = "release_manifest.json"
RUN_IDENTITY_FILENAME = "run_identity.json"
GATE_SUMMARY_FILENAME = "gate_summary.json"
#: The yardstick's loss cap: the local release's county-mode cap
#: (``tools/build_us_acs_local_release.py`` ``COUNTY_TARGET_LOSS_CAP``), which
#: is also the cap of both UK scorers (``UK_SCORE_LOSS_CAP``,
#: ``UK_LOCAL_TARGET_LOSS_CAP``). Read from the constant's source in the tests,
#: not imported: the release tool loads the engine.
DEFAULT_LOSS_CAP = 10.0
STATE = "state"
CONGRESSIONAL_DISTRICT = "congressional_district"
COUNTY = "county"
ACS_HOUSEHOLDS_FAMILY = "acs_households"
#: The group of a ladder population row, which names no Ledger measure.
POPULATION_GROUP = "total_population"
#: The basis of the effective sample size by area that both builds'
#: ``weight_origin`` gate stores.
ESS_BASIS = (
    "Kish effective sample size of the calibrated household-row weights in "
    "each area (gate_summary.json gates.weight_origin.detail.calibrated)"
)
_ESS_LEVELS = (
    ("effective_sample_size_by_state", STATE, 2),
    ("effective_sample_size_by_district", CONGRESSIONAL_DISTRICT, 4),
)
#: A compiled (Ledger) target carries this metadata key; a population total a
#: build made from the ladder does not.
_LEDGER_ROW_KEY = "ledger_fact_key"
#: The metadata key the declared population clauses test for
#: ``POPULATION_TOTAL_ROLE``, an area's total population.
_TARGET_ROLE_KEY = "target_role"
#: The names of the population totals a build made from the ladder: the state
#: and district prefixes the target-loss weights read, and the county totals'
#: (``pop_county_SSCCC``, as ``tools/us_acs_local_county_surface.py`` names them).
_LADDER_POPULATION_PREFIXES = (
    *(prefix for prefix, _ in ACS_LOCAL_POPULATION_PREFIXES.values()),
    "pop_county_",
)
_TOOLS_DIR = Path(__file__).resolve().parent


class ComparisonInputError(ValueError):
    """The two builds' files cannot be compared as given."""


# ---------------------------------------------------------------------------
# Reading a build
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetSpec:
    """The fields of a compiled target spec that the US rules read.

    Rebuilt from one stored diagnostics row: the level rule, the weight rule
    and the declared target sets read nothing else. ``name`` is the target
    name without the period.
    """

    name: str
    family: str | None
    entity: str | None
    period: Any
    filter: str | None
    value: float
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class LoadedBuild:
    """One build's files, read and checked against its release manifest."""

    build: str
    diagnostics: Mapping[str, Any]
    diagnostics_sha256: str
    build_manifest: Mapping[str, Any]
    release_manifest: Mapping[str, Any]
    run_identity: Mapping[str, Any]
    gate_summary: Mapping[str, Any]
    specs: tuple[TargetSpec, ...]

    @property
    def rows(self) -> Sequence[Mapping[str, Any]]:
        return self.diagnostics["targets"]

    @property
    def options(self) -> Mapping[str, Any]:
        """The build's recorded ``--soi-mode``, ``--geographies`` and
        ``--families``, from its diagnostics, else its manifest."""

        recorded = self.diagnostics.get("build") or {}
        calibration = self.build_manifest.get("calibration") or {}
        return {
            key: recorded.get(key, calibration.get(key))
            for key in ("soi_mode", "geographies", "families")
        }

    @property
    def target_loss(self) -> Mapping[str, Any]:
        return (self.build_manifest.get("calibration") or {}).get("target_loss") or {}

    @property
    def declared_caps(self) -> Mapping[str, Any]:
        """The caps a build declared by level, or nothing if it declared none.

        A build run with ``--county-target-loss-cap-scope county_rows``
        declares them (``tools/build_us_acs_local_release.py``
        ``target_loss_caps_receipt``). Its other cap fields then hold the
        solver's one-cap equivalent, a weighted mean of the declared caps.
        """

        return (self.diagnostics.get("build") or {}).get("target_loss_caps") or {}

    @property
    def loss_caps_by_level(self) -> dict[str, float]:
        """The cap of each level that does not take :attr:`loss_cap`.

        A level declared at the same cap as the other rows is left out: the
        build calibrated under one cap.
        """

        by_level = self.declared_caps.get("by_level") or {}
        return {
            str(level): float(cap)
            for level, cap in sorted(by_level.items())
            if float(cap) != self.loss_cap
        }

    @property
    def net_income_scale(self) -> Mapping[str, Any]:
        """What a build run with ``--net-income-scale-rows`` recorded, or nothing.

        ``rows`` names the state totals it measured against estimated gains
        plus losses, ``n_rows`` counts them and ``cap`` is their own loss cap
        (``None`` when they kept the cap of their level).
        """

        return self.target_loss.get("net_income_scale") or {}

    @property
    def net_income_cap(self) -> float | None:
        """The cap of the :attr:`net_income_scale` rows, where it isn't
        :attr:`loss_cap`."""

        cap = self.net_income_scale.get("cap")
        return None if cap is None or float(cap) == self.loss_cap else float(cap)

    @property
    def loss_cap(self) -> float | None:
        """The cap of every row, but for the levels of :attr:`loss_caps_by_level`
        and the rows of :attr:`net_income_cap`."""

        if self.declared_caps:
            return float(self.declared_caps["default"])
        recorded = (self.diagnostics.get("target_loss_basis") or {}).get("cap")
        if recorded is None:
            recorded = (self.diagnostics.get("build") or {}).get("target_loss_cap")
        return None if recorded is None else float(recorded)

    @property
    def engine(self) -> str | None:
        return (self.build_manifest.get("runtime") or {}).get("policyengine_us")


def _read_json(path: Path) -> tuple[Any, str]:
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _freeze(value: Any) -> Any:
    """A JSON value made hashable, equal exactly where the JSON values are."""

    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    return value


def target_spec(row: Mapping[str, Any]) -> TargetSpec:
    """The target spec of one stored diagnostics row."""

    name = row.get("target_name") or str(row["name"]).rsplit("@", 1)[0]
    registry = row.get("registry") or {}
    family = registry.get("family", row.get("family"))
    metadata = {
        str(key): _freeze(value) for key, value in (row.get("metadata") or {}).items()
    }
    return TargetSpec(
        name=str(name),
        family=None if family is None else str(family),
        entity=row.get("entity"),
        period=row.get("period"),
        filter=row.get("filter"),
        value=float(row["target"]),
        metadata=MappingProxyType(metadata),
    )


def load_build(folder: Path, *, release: str) -> LoadedBuild:
    """Read one build folder and check it is the build its manifests name.

    Raises:
        ComparisonInputError: If a required file is missing, the release or
            build ids disagree, or the diagnostics digest is not the one the
            release manifest records.
    """

    folder = Path(folder)
    for filename in (
        DIAGNOSTICS_FILENAME,
        BUILD_MANIFEST_FILENAME,
        RELEASE_MANIFEST_FILENAME,
    ):
        if not (folder / filename).is_file():
            raise ComparisonInputError(f"{folder} has no {filename}.")
    diagnostics, diagnostics_sha256 = _read_json(folder / DIAGNOSTICS_FILENAME)
    build_manifest, _ = _read_json(folder / BUILD_MANIFEST_FILENAME)
    release_manifest, _ = _read_json(folder / RELEASE_MANIFEST_FILENAME)
    run_identity = {}
    if (folder / RUN_IDENTITY_FILENAME).is_file():
        run_identity, _ = _read_json(folder / RUN_IDENTITY_FILENAME)
    gate_summary = {}
    if (folder / GATE_SUMMARY_FILENAME).is_file():
        gate_summary, _ = _read_json(folder / GATE_SUMMARY_FILENAME)

    build = release_manifest.get("build")
    if not build:
        raise ComparisonInputError(
            f"{folder / RELEASE_MANIFEST_FILENAME} names no build."
        )
    if release_manifest.get("release") != release:
        raise ComparisonInputError(
            f"{build} belongs to release {release_manifest.get('release')!r}, "
            f"not {release!r}."
        )
    if build_manifest.get("build") not in (None, build):
        raise ComparisonInputError(
            f"{folder}: the build manifest names {build_manifest.get('build')!r} "
            f"and the release manifest {build!r}."
        )
    recorded = [
        ((release_manifest.get("calibration_diagnostics") or {}).get("sha256")),
        (
            (release_manifest.get("artifacts") or {}).get("calibration_diagnostics")
            or {}
        ).get("sha256"),
    ]
    recorded = [value for value in recorded if value]
    if not recorded:
        raise ComparisonInputError(
            f"The release manifest of {build} records no calibration diagnostics digest."
        )
    if any(value != diagnostics_sha256 for value in recorded):
        raise ComparisonInputError(
            f"{folder / DIAGNOSTICS_FILENAME} has SHA-256 {diagnostics_sha256}, "
            f"but the release manifest of {build} records {sorted(set(recorded))}."
        )
    rows = diagnostics.get("targets")
    if not isinstance(rows, list) or not rows:
        raise ComparisonInputError(f"The diagnostics of {build} store no target rows.")
    return LoadedBuild(
        build=str(build),
        diagnostics=diagnostics,
        diagnostics_sha256=diagnostics_sha256,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        run_identity=run_identity,
        gate_summary=gate_summary,
        specs=tuple(target_spec(row) for row in rows),
    )


# ---------------------------------------------------------------------------
# Level, area and the declared target set
# ---------------------------------------------------------------------------


def _code(value: Any, width: int) -> str | None:
    if value is None or value == "":
        return None
    return str(value).zfill(width)


def target_area(spec: TargetSpec, level: str) -> tuple[str | None, str | None]:
    """``(area, parent area)`` of a US target: its place and its state."""

    metadata = spec.metadata
    state = _code(metadata.get("state_fips"), 2)
    if level == COUNTY:
        county = _code(metadata.get("county_fips"), 5)
        return county, state or (county[:2] if county else None)
    if level == CONGRESSIONAL_DISTRICT:
        if spec.name.startswith("pop_cd_"):
            district = spec.name.removeprefix("pop_cd_")
        else:
            district = _code(metadata.get("congressional_district_geoid"), 4)
        return district, state or (district[:2] if district else None)
    if level == STATE:
        if state is None and spec.name.startswith("pop_state_"):
            state = spec.name.removeprefix("pop_state_")
        return state, state
    return None, None


def is_unmarked_ladder_total(spec: TargetSpec) -> bool:
    """Whether ``spec`` is a population total stored without its role.

    Builds made before the compile made the population rows (microcosm#1760)
    stored each area's total population from the ladder (``pop_state_SS``,
    ``pop_cd_SSDD`` and ``pop_county_SSCCC``) with no Ledger metadata and no
    ``target_role``, and their mode kept these rows by a built entry. The
    clauses that keep population totals now test ``target_role:
    population_total``.
    """

    return (
        spec.family == POPULATION_FAMILY
        and _TARGET_ROLE_KEY not in spec.metadata
        and _LEDGER_ROW_KEY not in spec.metadata
        and spec.name.startswith(_LADDER_POPULATION_PREFIXES)
    )


def declared_reading(spec: TargetSpec) -> TargetSpec:
    """``spec`` as the declared clauses test it.

    A population total stored without its role
    (:func:`is_unmarked_ladder_total`) is tested as ``target_role:
    population_total``, the role that names an area's total population;
    every other spec is tested as stored.
    """

    if not is_unmarked_ladder_total(spec):
        return spec
    return replace(
        spec,
        metadata=MappingProxyType(
            {**spec.metadata, _TARGET_ROLE_KEY: POPULATION_TOTAL_ROLE}
        ),
    )


class BlockingMembership:
    """Which clause of one declared local mode keeps a stored row.

    A row a compiled clause accepts (as :func:`declared_reading` gives it) is
    ``compiled:<clause id>``; no clause accepting it, the row is outside the
    blocking subset.
    """

    def __init__(self, declaration: Any) -> None:
        from microcosm.calibrate.target_sets import clause_predicate

        if declaration.built:
            raise ComparisonInputError(
                f"{declaration.product}/{declaration.mode} declares built rows "
                f"{[entry.built_id for entry in declaration.built]}; this tool "
                "tests stored rows against compiled clauses only."
            )
        for clause in declaration.compiled:
            if clause.exclude:
                raise ComparisonInputError(
                    f"{declaration.product}/{declaration.mode} clause "
                    f"{clause.clause_id!r} excludes by {list(clause.exclude)}; stored "
                    "rows cannot be tested by those predicates here."
                )
        self.declaration = declaration
        self._accepts = [
            (clause.clause_id, clause_predicate(declaration, clause.clause_id))
            for clause in declaration.compiled
        ]

    def clause_of(self, spec: TargetSpec) -> str | None:
        tested = declared_reading(spec)
        for clause_id, accepts in self._accepts:
            if accepts(tested):
                return f"compiled:{clause_id}"
        return None

    def describe(self) -> dict[str, Any]:
        declaration = self.declaration
        return {
            "country": declaration.country,
            "product": declaration.product,
            "mode": declaration.mode,
            "source": "us/spec/target_sets.yaml",
            "description": declaration.description,
            "compiled_clauses": list(declaration.clause_ids),
            "membership_rule": (
                "compiled:<clause> when a compiled clause accepts the row, else "
                "outside; a ladder population total stored without target_role "
                "(by a build made before microcosm#1760) is "
                f"tested as target_role {POPULATION_TOTAL_ROLE}"
            ),
        }

    def rows_by_clause(
        self, rows_by_side: Mapping[str, Sequence[StoredTarget]]
    ) -> dict[str, Any]:
        """Each build's rows by clause, and the declared clauses neither uses.

        A clause that a build's options turned off (for example the ``age``
        clause without ``--families age``) has no rows.
        """

        declared = [f"compiled:{clause}" for clause in self.declaration.clause_ids]
        used: set[str] = set()
        counts = {}
        for side, rows in rows_by_side.items():
            counter = Counter(row.blocking_clause or "outside" for row in rows)
            counts[side] = dict(sorted(counter.items()))
            used.update(counter)
        return {
            **counts,
            "declared_without_rows": [entry for entry in declared if entry not in used],
        }


# ---------------------------------------------------------------------------
# The release's weight rule
# ---------------------------------------------------------------------------


def _county_surface_module() -> Any:
    """``tools/us_acs_local_county_surface.py``, which holds the county mapping."""

    added = str(_TOOLS_DIR) not in sys.path
    if added:
        sys.path.insert(0, str(_TOOLS_DIR))
    try:
        import us_acs_local_county_surface as county_surface
    finally:
        if added:
            sys.path.remove(str(_TOOLS_DIR))
    return county_surface


def _needs_county_mapping(specs: Iterable[TargetSpec], level_of: Any) -> bool:
    return any(
        level_of(spec) == COUNTY or spec.family == ACS_HOUSEHOLDS_FAMILY
        for spec in specs
    )


def release_row_mapping(specs: Sequence[TargetSpec], level_of: Any) -> Any:
    """The local release's row mapping for these rows, as its builds choose it."""

    from microcosm.build.us_runtime import target_loss_weights as weighting

    if _needs_county_mapping(specs, level_of):
        return _county_surface_module().loss_row_mapping(specs)
    return weighting.US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING


def release_loss_weights(
    specs: Sequence[TargetSpec],
    level_of: Any,
    *,
    rule: str | None = None,
    family_multipliers: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, str]:
    """The local release's weights for ``specs`` and the mapping's id."""

    from microcosm.build.us_runtime import target_loss_weights as weighting

    mapping = release_row_mapping(specs, level_of)
    weights = weighting.target_loss_weights(
        specs,
        family_multipliers or None,
        row_mapping=mapping,
        rule=weighting.acs_local_target_weight_rule(
            rule or weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
        ),
    )
    return np.asarray(weights, dtype=np.float64), mapping.mapping_id


def recorded_weight_rule(target_loss: Mapping[str, Any]) -> str | None:
    """The weight rule a build asked for by name, or ``None`` for the default.

    A build run with another declared rule (``--target-weight-rule``) records
    the rule's name as its ``weighting`` and the rule itself as ``rule``; a
    default build records neither.
    """

    if target_loss.get("rule") is None:
        return None
    return str(target_loss.get("weighting"))


def own_weights_check(build: LoadedBuild, level_of: Any) -> dict[str, Any]:
    """Recompute a build's weights over its whole surface and compare digests.

    ``reproduced`` is ``None`` for a build that recorded no digest: there is
    nothing to compare with.
    """

    from microcosm.build.us_runtime import target_loss_weights as weighting

    target_loss = build.target_loss
    recorded_digest = target_loss.get("weights_sha256")
    recorded_rule = recorded_weight_rule(target_loss)
    rule = recorded_rule or weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
    rule_entries = {"rule": rule, "rule_recorded": recorded_rule is not None}
    names = [str(row["name"]) for row in build.rows]
    try:
        weights, mapping_id = release_loss_weights(
            build.specs,
            level_of,
            rule=rule,
            family_multipliers=target_loss.get("family_multipliers") or None,
        )
    except ValueError as error:
        return {
            "reproduced": None if recorded_digest is None else False,
            **rule_entries,
            "error": str(error),
        }
    if build.net_income_scale:
        # The release raised the weights of these rows by the square root of
        # the rise in their scale before it took the digest.
        rule_entries["net_income_scale_rows"] = build.net_income_scale.get("rows")
        recorded = (build.diagnostics.get("build") or {}).get("net_income_scale") or {}
        listed = [
            (index, recorded["rows"][spec.name])
            for index, spec in enumerate(build.specs)
            if spec.name in recorded.get("rows", ())
        ]
        weights = np.array(weights, dtype=np.float64)
        weights[[index for index, _row in listed]] *= np.sqrt(
            np.asarray([row["scale"] for _index, row in listed], dtype=np.float64)
            / np.asarray(
                [row["default_scale"] for _index, row in listed], dtype=np.float64
            )
        )
    digest = weighting.target_loss_weights_sha256(names, weights)
    stored = np.asarray(
        [row.get("target_loss_weight", math.nan) for row in build.rows],
        dtype=np.float64,
    )
    return {
        **rule_entries,
        "recorded_row_mapping": target_loss.get("row_mapping"),
        "row_mapping": mapping_id,
        "recorded_weights_sha256": recorded_digest,
        "weights_sha256": digest,
        "reproduced": None if recorded_digest is None else digest == recorded_digest,
        # With caps by level, or a cap for the net income rows alone, the rows
        # store the weights of the solver's one-cap equivalent, which are not
        # the release rule's.
        "max_abs_difference_from_stored_row_weights": (
            float(np.max(np.abs(weights - stored)))
            if np.isfinite(stored).all()
            and not build.loss_caps_by_level
            and build.net_income_cap is None
            else None
        ),
    }


class Yardstick:
    """The release's rule over the compared rows, from each build's copy."""

    def __init__(
        self,
        candidate: Mapping[tuple[str, Any], TargetSpec],
        reference: Mapping[tuple[str, Any], TargetSpec],
        level_of: Any,
    ) -> None:
        self._candidate = candidate
        self._reference = reference
        self._level_of = level_of
        self._description: dict[str, Any] | None = None

    def weigh(self, rows: Sequence[StoredTarget]) -> np.ndarray:
        from microcosm.build.us_runtime import target_loss_weights as weighting

        candidate = [self._candidate[row.key] for row in rows]
        reference = [self._reference[row.key] for row in rows]
        weights, mapping_id = release_loss_weights(candidate, self._level_of)
        reference_weights, reference_mapping_id = release_loss_weights(
            reference, self._level_of
        )
        difference = float(np.max(np.abs(weights - reference_weights)))
        names = [f"{spec.name}@{spec.period}" for spec in candidate]
        self._description = {
            "name": "the US local-area release's own target-loss weights",
            "function": (
                "tools/us_acs_local_county_surface.target_loss_weights"
                if mapping_id
                != weighting.US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING.mapping_id
                else "microcosm.build.us_runtime.target_loss_weights."
                "us_acs_local_target_loss_weights"
            ),
            "rule": weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE,
            "weighting": weighting.US_FISCAL_TARGET_LOSS_WEIGHTING,
            "row_mapping": mapping_id,
            "family_multipliers": {},
            "rows": len(rows),
            "weights_sha256": weighting.target_loss_weights_sha256(names, weights),
            "reference_rows_row_mapping": reference_mapping_id,
            "same_weights_from_reference_rows": bool(
                difference <= 1e-12 and reference_mapping_id == mapping_id
            ),
            "max_abs_difference_from_reference_rows": difference,
        }
        return weights

    def describe(self) -> dict[str, Any]:
        if self._description is None:
            raise RuntimeError("The yardstick has weighed no rows yet.")
        return self._description


# ---------------------------------------------------------------------------
# Rows, reports and identity
# ---------------------------------------------------------------------------


def target_group(spec: TargetSpec) -> str | None:
    """The row's Ledger measure, for a breakdown within its family.

    The ladder's population rows (``pop_state_SS``, ``pop_cd_SSDD``,
    ``pop_county_SSCCC``) carry no Ledger measure: each is its area's total
    population.
    """

    measure = spec.metadata.get("source_measure_id")
    if measure:
        return str(measure)
    if spec.family == POPULATION_FAMILY:
        return POPULATION_GROUP
    return None


def stored_targets(
    build: LoadedBuild,
    level_of: Any,
    membership: BlockingMembership,
) -> tuple[list[StoredTarget], dict[tuple[str, Any], TargetSpec], int]:
    """The build's rows for the core, its specs by key, and how many stored
    relative errors disagree with the ones recomputed from target and estimate."""

    try:
        mapping = release_row_mapping(build.specs, level_of)
    except ValueError:
        mapping = None
    targets: list[StoredTarget] = []
    specs: dict[tuple[str, Any], TargetSpec] = {}
    mismatches = 0
    for row, spec in zip(build.rows, build.specs, strict=True):
        level = level_of(spec)
        area, parent = target_area(spec, level)
        estimate = float(row["final_estimate"])
        recorded = row.get("relative_error")
        if recorded is not None and not math.isclose(
            float(recorded),
            signed_relative_error(spec.value, estimate),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            mismatches += 1
        basis = None
        if mapping is not None:
            try:
                basis = mapping.value_basis(spec)
            except ValueError:
                basis = None
        target = StoredTarget(
            name=spec.name,
            period=spec.period,
            family=spec.family,
            level=level,
            area=area,
            parent_area=parent,
            target=spec.value,
            estimate=estimate,
            basis=basis,
            blocking_clause=membership.clause_of(spec),
            group=target_group(spec),
        )
        targets.append(target)
        specs[target.key] = spec
    return targets, specs, mismatches


def area_effective_sample_size(build: LoadedBuild) -> AreaEffectiveSampleSize | None:
    detail = ((build.gate_summary.get("gates") or {}).get("weight_origin") or {}).get(
        "detail"
    ) or {}
    calibrated = detail.get("calibrated") or {}
    by_level = {}
    for key, level, width in _ESS_LEVELS:
        values = calibrated.get(key)
        if isinstance(values, Mapping) and values:
            by_level[level] = {
                str(code).zfill(width): float(value) for code, value in values.items()
            }
    if not by_level:
        return None
    return AreaEffectiveSampleSize(
        basis=ESS_BASIS,
        by_level=by_level,
        source=f"{GATE_SUMMARY_FILENAME} gates.weight_origin.detail.calibrated",
    )


def _family_of_name(name: str | None, families: Mapping[str, str | None]) -> str | None:
    if not name:
        return None
    if name in families:
        return families[name]
    if name.startswith("irs_soi."):
        return "irs_soi"
    if name.startswith("acs_households_"):
        return ACS_HOUSEHOLDS_FAMILY
    if name.startswith("pop_"):
        return POPULATION_FAMILY
    return None


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def county_held_out(summary_path: Path, build: LoadedBuild) -> HeldOutResults:
    """The held-out county rows of a checkpoint ``calibration_summary.json``.

    Raises:
        ComparisonInputError: If the summary does not record the build's
            diagnostics digest, so it is not this build's checkpoint.
    """

    summary, summary_sha256 = _read_json(Path(summary_path))
    recorded = (summary.get("calibration_diagnostics") or {}).get("sha256")
    if recorded != build.diagnostics_sha256:
        raise ComparisonInputError(
            f"{Path(summary_path).name} records calibration diagnostics "
            f"{recorded!r}, not {build.build}'s {build.diagnostics_sha256}: it is "
            "not this build's checkpoint summary."
        )
    holdout = summary.get("county_holdout") or {}
    families = {spec.name: spec.family for spec in build.specs}
    targets = []
    for row in holdout.get("targets") or []:
        county = _code(row.get("county_fips"), 5)
        name = str(row["name"])
        parent_name = name.split("__", 1)[1] if "__" in name else None
        targets.append(
            HeldOutTarget(
                name=name,
                level=COUNTY,
                area=county,
                parent_area=county[:2] if county else None,
                family=_family_of_name(parent_name, families),
                target=float(row["target"]),
                calibrated=float(row["calibrated"]),
                baseline=_number(row.get("pro_rata")),
                design=_number(row.get("design")),
            )
        )
    return HeldOutResults(
        targets=tuple(targets),
        baseline=holdout.get("baseline"),
        source=(
            f"{Path(summary_path).name} county_holdout (file SHA-256 "
            f"{summary_sha256[:12]}; it records this build's diagnostics SHA-256)"
        ),
    )


def release_record_check(
    path: Path, *, release: str, candidate: str, reference: str
) -> dict[str, Any]:
    """Both builds offered by the release record; whether the reference is current.

    Raises:
        ComparisonInputError: If the record does not list a build or lists it
            as withdrawn.
    """

    from microcosm.data.releases_record import build_refusal, parse_releases_record

    data = Path(path).read_bytes()
    try:
        record = parse_releases_record(data)
    except ValueError as error:
        raise ComparisonInputError(
            f"{Path(path).name} is not a releases record the writer accepts: {error}."
        ) from None
    refusals = {
        side: build_refusal(record, release=release, build=build)
        for side, build in (("candidate", candidate), ("reference", reference))
    }
    refused = {side: reason for side, reason in refusals.items() if reason}
    if refused:
        raise ComparisonInputError(
            "; ".join(
                f"the {side}: {reason}" for side, reason in sorted(refused.items())
            )
        )
    entry = record.releases[release]
    return {
        "source": Path(path).name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "release_role": entry.role,
        "current_build": entry.current,
        "reference_is_current": entry.current == reference,
        "candidate_is_current": entry.current == candidate,
        "listed_builds": len(entry.builds),
        "withdrawn_builds": sum(
            1 for listed in entry.builds.values() if listed.withdrawn
        ),
    }


#: The release manifest's artifact key of the dataset file starts with one of
#: these (``populace_us_2024_acs_local`` before the rename, then
#: ``microcosm_us_2024_acs_local``).
_DATASET_ARTIFACT_PREFIXES = ("populace_", "microcosm_")


def _dataset_sha256(release_manifest: Mapping[str, Any]) -> str | None:
    for key, value in sorted((release_manifest.get("artifacts") or {}).items()):
        if key.startswith(_DATASET_ARTIFACT_PREFIXES) and isinstance(value, Mapping):
            return value.get("sha256")
    return None


def build_identity(
    build: LoadedBuild, *, own_weights: Mapping[str, Any], mismatches: int
) -> dict[str, Any]:
    """The JSON-safe record of what a build is, for the scorecard."""

    manifest = build.build_manifest
    run_identity = build.run_identity or manifest.get("run_identity") or {}
    county_facts = run_identity.get("county_facts") or {}
    surface = build.diagnostics.get("target_surface") or {}
    runtime = manifest.get("runtime") or {}
    feed = run_identity.get("feed")
    weight_origin = (
        (build.gate_summary.get("gates") or {}).get("weight_origin") or {}
    ).get("detail") or {}
    options = build.options
    return {
        "release": build.release_manifest.get("release"),
        "build": build.build,
        "commit": manifest.get("build_sha"),
        "built_at": build.release_manifest.get("built_at"),
        "policyengine_us": runtime.get("policyengine_us"),
        "policyengine_core": runtime.get("policyengine_core"),
        "calibration_diagnostics_sha256": build.diagnostics_sha256,
        "calibration_diagnostics_schema_version": build.diagnostics.get(
            "schema_version"
        ),
        "dataset_sha256": _dataset_sha256(build.release_manifest),
        "feed": Path(str(feed)).name if feed else None,
        "feed_sha256": run_identity.get("feed_sha256"),
        "county_facts_sha256": county_facts.get("facts_sha256"),
        "county_facts_source_commit": (county_facts.get("pin") or {}).get(
            "source_commit"
        ),
        "target_registry_sha256": run_identity.get("target_registry_sha256"),
        "ladder_sha256": run_identity.get("ladder_sha256"),
        "target_surface_sha256": surface.get("sha256"),
        "target_values_sha256": surface.get("values_sha256"),
        "soi_mode": options.get("soi_mode"),
        "geographies": options.get("geographies"),
        "families": options.get("families"),
        "households": surface.get("n_records"),
        "targets": len(build.specs),
        "own_loss_cap": build.loss_cap,
        "own_loss_caps_by_level": (
            None if build.loss_cap is None else build.loss_caps_by_level
        ),
        "own_row_mapping": build.target_loss.get("row_mapping"),
        "own_weights_sha256": build.target_loss.get("weights_sha256"),
        "own_final_loss": build.diagnostics.get("final_loss"),
        "own_fraction_within_10pct": build.diagnostics.get("fraction_within_10pct"),
        "calibrated_effective_sample_size_rows": (
            (weight_origin.get("calibrated") or {}).get("effective_sample_size_rows")
        ),
        "own_weights_reproduced": own_weights.get("reproduced"),
        "stored_relative_error_mismatches": mismatches,
        "own_weights_check": dict(own_weights),
    }


_IDENTITY_FIELDS = (
    "release",
    "policyengine_us",
    "policyengine_core",
    "feed_sha256",
    "county_facts_sha256",
    "target_registry_sha256",
    "ladder_sha256",
    "soi_mode",
    "geographies",
    "families",
    "own_loss_cap",
    "own_loss_caps_by_level",
    "own_row_mapping",
)


def identity_comparison(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Which identity fields the builds share, and whether shared targets match."""

    fields = {}
    for name in _IDENTITY_FIELDS:
        left, right = candidate.get(name), reference.get(name)
        fields[name] = {
            "candidate": left,
            "reference": right,
            "same": None if left is None or right is None else left == right,
        }
    left_out = payload["surface"]["left_out"]
    shared = payload["surface"]["shared_names"]
    # A row set aside because the builds disagree on its identity is counted
    # by its values too: the core records whether they match.
    set_aside = [
        row for row in left_out["rows"] if row["reason"] == LEFT_OUT_IDENTITY_DIFFERS
    ]
    differing = left_out["by_reason"].get(LEFT_OUT_TARGET_VALUE_DIFFERS, 0) + sum(
        not row["target_values_match"] for row in set_aside
    )
    return {
        "fields": fields,
        "shared_target_names": shared,
        "shared_targets_with_equal_values": shared - differing,
        "shared_targets_with_different_values": differing,
        "shared_targets_set_aside_for_identity": len(set_aside),
        "target_values_match": differing == 0,
    }


def _cap_text(build: LoadedBuild) -> str:
    """A build's own loss caps for a sentence; a build may record none."""

    cap = "not recorded" if build.loss_cap is None else f"{build.loss_cap:g}"
    others = [
        f"{level_cap:g} for {level} rows"
        for level, level_cap in build.loss_caps_by_level.items()
    ]
    if build.net_income_cap is not None:
        others.append(f"{build.net_income_cap:g} for {_net_income_text(build)}")
    return f"{cap} ({', '.join(others)})" if others else cap


def _declared_caps(build: LoadedBuild) -> tuple[Any, ...]:
    """A build's own loss caps and the rows each one holds for."""

    cap = build.net_income_cap
    rows = None if cap is None else _net_income_text(build)
    return (build.loss_cap, build.loss_caps_by_level, cap, rows)


def _net_income_names(build: LoadedBuild) -> frozenset[str] | None:
    """The names of a build's listed net income rows, where it recorded them."""

    recorded = (build.diagnostics.get("build") or {}).get("net_income_scale") or {}
    return frozenset(recorded.get("rows") or ()) or None


def _other_net_income_rows(candidate: LoadedBuild, reference: LoadedBuild) -> bool:
    """Whether two builds list as many rows of one kind, but not the same ones.

    Only builds whose manifests both declare the option can: without it, a
    build lists no rows, whatever its diagnostics name.
    """

    if not (candidate.net_income_scale and reference.net_income_scale):
        return False
    names = _net_income_names(candidate), _net_income_names(reference)
    return (
        None not in names
        and names[0] != names[1]
        and _net_income_text(candidate) == _net_income_text(reference)
    )


def _net_income_text(build: LoadedBuild) -> str:
    """The state totals measured against gains plus losses, for a sentence."""

    scale = build.net_income_scale
    if not scale:
        return "no rows"
    kinds = {"rental": "state rental", "net_income": "state net income"}
    kind = kinds.get(str(scale.get("rows")), str(scale.get("rows")))
    return f"{scale.get('n_rows')} {kind} rows"


def adapter_limits(
    candidate: LoadedBuild,
    reference: LoadedBuild,
    candidate_rows: Sequence[StoredTarget],
    reference_rows: Sequence[StoredTarget],
    record: Mapping[str, Any] | None,
) -> list[str]:
    """What this pair of builds keeps the comparison from showing."""

    limits = []
    if candidate.engine != reference.engine:
        limits.append(
            f"The builds ran different engines (policyengine-us {reference.engine} "
            f"for the reference, {candidate.engine} for the candidate)."
        )
    for side, build in (("reference", reference), ("candidate", candidate)):
        if not (build.run_identity or {}).get("feed_sha256"):
            limits.append(
                f"The {side} build records no feed digest, so the feed its targets "
                "came from cannot be named; shared targets are matched on their "
                "values row by row instead."
            )
    candidate_levels = Counter(row.level for row in candidate_rows)
    reference_levels = Counter(row.level for row in reference_rows)
    for level in sorted(set(candidate_levels) - set(reference_levels)):
        limits.append(
            f"The reference has no rows at level {level}: the candidate's "
            f"{candidate_levels[level]:,} rows there are not compared."
        )
    for level in sorted(set(reference_levels) - set(candidate_levels)):
        limits.append(
            f"The candidate has no rows at level {level}: the reference's "
            f"{reference_levels[level]:,} rows there are not compared."
        )
    district_families = {
        row.family
        for row in (*candidate_rows, *reference_rows)
        if row.level == CONGRESSIONAL_DISTRICT
    }
    if district_families == {POPULATION_FAMILY}:
        limits.append(
            "Neither build has district rows other than the population totals, so "
            "the district comparison is of population totals only."
        )
    differences = []
    other_rows = _other_net_income_rows(candidate, reference)
    if _declared_caps(candidate) != _declared_caps(reference):
        differences.append(
            f"loss caps (reference {_cap_text(reference)}, candidate "
            f"{_cap_text(candidate)})"
        )
    measured = [_net_income_text(build) for build in (reference, candidate)]
    if other_rows:
        capped = "" if candidate.net_income_cap is None else " and caps"
        differences.append(
            f"loss scales{capped} (both list {measured[0]}, but not the same ones)"
        )
    elif measured[0] != measured[1]:
        differences.append(
            f"loss scales (gains plus losses instead of the target for {measured[0]} "
            f"in the reference, for {measured[1]} in the candidate)"
        )
    mappings = [
        build.target_loss.get("row_mapping") or "not recorded"
        for build in (reference, candidate)
    ]
    if mappings[0] != mappings[1]:
        differences.append(
            f"row mappings (reference {mappings[0]}, candidate {mappings[1]})"
        )
    if differences:
        limits.append(
            f"The builds calibrated under different {' and '.join(differences)}, so "
            "their own recorded losses are not comparable; the yardstick scores "
            "both under one cap and one weighting."
        )
    if record is not None and not record["reference_is_current"]:
        limits.append(
            f"The reference is not the release's current build "
            f"({record['current_build']})."
        )
    return limits


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """``value`` with tuples as lists and non-finite floats as ``None``."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _identity_lines(comparison: Mapping[str, Any]) -> list[str]:
    lines = []
    for name, entry in comparison["fields"].items():
        same = {True: "same", False: "different", None: "not recorded by both"}[
            entry["same"]
        ]
        shown = {
            side: "not recorded"
            if entry[side] is None
            else "none"
            if entry[side] == {}
            else entry[side]
            for side in ("reference", "candidate")
        }
        lines.append(
            f"- {name}: {same} (reference `{shown['reference']}`, candidate "
            f"`{shown['candidate']}`)"
        )
    line = (
        f"- Shared target names: {comparison['shared_target_names']:,}; equal values "
        f"{comparison['shared_targets_with_equal_values']:,}, different values "
        f"{comparison['shared_targets_with_different_values']:,}"
    )
    set_aside = comparison["shared_targets_set_aside_for_identity"]
    if set_aside:
        line += (
            f" ({set_aside:,} set aside because the builds disagree on the row's "
            "family, level or area are counted by their values)"
        )
    lines.append(line + ".")
    return lines


def _run_lines(metadata: Mapping[str, Any], weighting: Mapping[str, Any]) -> list[str]:
    clause_rows = metadata["blocking_clause_rows"]
    lines = [
        f"- Blocking mode: `{metadata['blocking_mode']}` ({metadata['blocking_mode_from']}).",
        *(
            f"- {side.capitalize()}'s rows by clause of the declared mode: "
            + ", ".join(f"`{clause}` {n:,}" for clause, n in clause_rows[side].items())
            + "."
            for side in ("reference", "candidate")
        ),
        "- Declared, with no row in either build: "
        + (
            ", ".join(f"`{entry}`" for entry in clause_rows["declared_without_rows"])
            or "none"
        )
        + ".",
    ]
    unmarked = metadata["population_totals_without_role"]
    if any(unmarked.values()):
        lines.append(
            "- Population totals stored without `target_role` (the ladder's "
            "`pop_*` rows of builds made before microcosm#1760), tested as "
            f"`{POPULATION_TOTAL_ROLE}`: reference "
            f"{unmarked['reference']:,}, candidate {unmarked['candidate']:,}."
        )
    lines.append(
        f"- Yardstick weights: rule `{weighting['rule']}`, row mapping "
        f"`{weighting['row_mapping']}`, {weighting['rows']:,} rows; the reference's "
        "copies of the rows give the same weights: "
        f"{weighting['same_weights_from_reference_rows']}."
    )
    for side in ("reference", "candidate"):
        check = metadata["own_weights"][side]
        rule = (
            f"under the weight rule it recorded, `{check['rule']}`"
            if check["rule_recorded"]
            else f"under the release's default weight rule `{check['rule']}` (it "
            "records no other)"
        )
        if check.get("net_income_scale_rows"):
            rule += (
                ", with the higher weights of its `--net-income-scale-rows "
                f"{check['net_income_scale_rows']}`"
            )
        lines.append(
            f"- {side.capitalize()}'s own weights recomputed over its own surface "
            f"{rule}: "
            + (
                f"not recomputed ({check['error']})."
                if "error" in check
                else "the build recorded no digest to compare with."
                if check["reproduced"] is None
                else f"digest reproduced: {check['reproduced']} (mapping "
                f"`{check.get('row_mapping')}`)."
            )
        )
    lines.append(
        f"- Reading, checking and comparing took {metadata['seconds']['total']:.1f} s "
        "after the tool's imports, with a peak resident memory of "
        f"{metadata['peak_rss_bytes'] / 2**20:,.0f} MiB until then (the whole "
        "process, writing included, is timed outside the tool)."
    )
    return lines


def write_scorecard(
    payload: Mapping[str, Any], markdown: str, out_prefix: Path
) -> None:
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_name(out_prefix.name + ".json")
    json_path.write_text(
        json.dumps(_json_safe(payload), indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    out_prefix.with_name(out_prefix.name + ".md").write_text(markdown, encoding="utf-8")


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------


def compare_builds(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    release: str = RELEASE,
    candidate_summary: Path | None = None,
    reference_summary: Path | None = None,
    releases_json: Path | None = None,
    blocking_mode: str | None = None,
    loss_cap: float = DEFAULT_LOSS_CAP,
    sensitivity_caps: Sequence[float] | None = None,
    extra_limits: Sequence[str] = (),
) -> tuple[dict[str, Any], str]:
    """The scorecard (JSON payload and Markdown) of one candidate build."""

    from microcosm.build.us_runtime.target_sets import us_target_set_declarations

    started = time.perf_counter()
    candidate = load_build(candidate_folder, release=release)
    reference = load_build(reference_folder, release=release)
    if candidate.build == reference.build:
        raise ComparisonInputError(
            f"The candidate and the reference are both {candidate.build}."
        )
    record = (
        release_record_check(
            releases_json,
            release=release,
            candidate=candidate.build,
            reference=reference.build,
        )
        if releases_json is not None
        else None
    )
    declarations = us_target_set_declarations()
    mode = blocking_mode or candidate.options.get("soi_mode")
    if not mode:
        raise ComparisonInputError(
            f"{candidate.build} records no --soi-mode; name the blocking mode."
        )
    mode_from = (
        "named on the command line"
        if blocking_mode
        else "the candidate's recorded --soi-mode"
    )
    try:
        declaration = declarations.declaration(LOCAL_PRODUCT, mode)
    except KeyError as error:
        # A mode main no longer declares (``totals``), or a mistyped
        # --blocking-mode.
        raise ComparisonInputError(
            f"The blocking mode {mode!r} ({mode_from}) is not declared: "
            f"{error.args[0]} Name a declared mode with --blocking-mode."
        ) from None
    membership = BlockingMembership(declaration)
    level_of = declarations.level_rule.read
    candidate_rows, candidate_specs, candidate_mismatches = stored_targets(
        candidate, level_of, membership
    )
    reference_rows, reference_specs, reference_mismatches = stored_targets(
        reference, level_of, membership
    )
    own_weights = {
        "candidate": own_weights_check(candidate, level_of),
        "reference": own_weights_check(reference, level_of),
    }
    held_out = {
        side: county_held_out(path, build) if path is not None else None
        for side, path, build in (
            ("candidate", candidate_summary, candidate),
            ("reference", reference_summary, reference),
        )
    }
    read_seconds = time.perf_counter() - started

    yardstick = Yardstick(candidate_specs, reference_specs, level_of)
    if sensitivity_caps is None:
        sensitivity_caps = sorted(
            {
                cap
                for build in (reference, candidate)
                for cap in (
                    build.loss_cap,
                    *build.loss_caps_by_level.values(),
                    build.net_income_cap,
                )
                if cap is not None and cap != loss_cap
            }
        )
    limits = [
        *adapter_limits(candidate, reference, candidate_rows, reference_rows, record),
        *extra_limits,
    ]
    compare_started = time.perf_counter()
    payload = compare_stored_builds(
        StoredBuild(
            build=candidate.build,
            targets=tuple(candidate_rows),
            identity=build_identity(
                candidate,
                own_weights=own_weights["candidate"],
                mismatches=candidate_mismatches,
            ),
            held_out=held_out["candidate"],
            effective_sample_size=area_effective_sample_size(candidate),
        ),
        StoredBuild(
            build=reference.build,
            targets=tuple(reference_rows),
            identity=build_identity(
                reference,
                own_weights=own_weights["reference"],
                mismatches=reference_mismatches,
            ),
            held_out=held_out["reference"],
            effective_sample_size=area_effective_sample_size(reference),
        ),
        weigh=yardstick.weigh,
        weighting=yardstick.describe,
        loss_cap=loss_cap,
        blocking_subset=membership.describe(),
        sensitivity_caps=sensitivity_caps,
        limits=limits,
    )
    compare_seconds = time.perf_counter() - compare_started
    comparison = identity_comparison(
        payload["artifacts"]["candidate"]["identity"],
        payload["artifacts"]["reference"]["identity"],
        payload,
    )
    payload["identity_comparison"] = comparison
    payload["run_metadata"] = {
        "tool": "tools/compare_us_local_area_builds.py",
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "release": release,
        "blocking_mode": mode,
        "blocking_mode_from": mode_from,
        "blocking_clause_rows": membership.rows_by_clause(
            {"candidate": candidate_rows, "reference": reference_rows}
        ),
        "population_totals_without_role": {
            side: sum(is_unmarked_ladder_total(spec) for spec in build.specs)
            for side, build in (("candidate", candidate), ("reference", reference))
        },
        "release_record": record,
        "own_weights": own_weights,
        "seconds": {
            "read_and_check": read_seconds,
            "compare": compare_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    labels = {}
    for spec in candidate.specs:
        name = spec.metadata.get("ledger_geography_name")
        if level_of(spec) == STATE and isinstance(name, str):
            area, _ = target_area(spec, STATE)
            if area:
                labels.setdefault(area, f"{area} {name}")
    markdown = render_markdown(
        payload,
        title="US local-area release: stored-results comparison",
        parent_area_heading="State",
        parent_area_labels=labels,
        extra_sections=(
            ("Identity comparison", _identity_lines(comparison)),
            (
                "How this run weighed and checked the rows",
                _run_lines(payload["run_metadata"], payload["yardstick"]["weighting"]),
            ),
        ),
    )
    return payload, markdown


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "--candidate", type=Path, required=True, help="Candidate build folder."
    )
    parser.add_argument(
        "--reference", type=Path, required=True, help="Reference build folder."
    )
    parser.add_argument(
        "--candidate-calibration-summary",
        type=Path,
        help="The candidate's checkpoint calibration_summary.json (held-out rows).",
    )
    parser.add_argument(
        "--reference-calibration-summary",
        type=Path,
        help="The reference's checkpoint calibration_summary.json (held-out rows).",
    )
    parser.add_argument(
        "--releases-json",
        type=Path,
        help="The Hub's releases.json: both builds must be listed and not withdrawn.",
    )
    parser.add_argument("--release", default=RELEASE)
    parser.add_argument(
        "--blocking-mode",
        help="The local mode whose declared set is the blocking subset "
        "(default: the candidate's recorded --soi-mode).",
    )
    parser.add_argument("--loss-cap", type=float, default=DEFAULT_LOSS_CAP)
    parser.add_argument(
        "--sensitivity-cap",
        type=float,
        action="append",
        help="Another cap to report the losses under (default: the builds' own "
        "caps other than --loss-cap). Repeatable.",
    )
    parser.add_argument(
        "--limit",
        action="append",
        default=[],
        help="A statement of what the comparison cannot show, added to the "
        "scorecard's limits. Repeatable.",
    )
    parser.add_argument("--out-prefix", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload, markdown = compare_builds(
            args.candidate,
            args.reference,
            release=args.release,
            candidate_summary=args.candidate_calibration_summary,
            reference_summary=args.reference_calibration_summary,
            releases_json=args.releases_json,
            blocking_mode=args.blocking_mode,
            loss_cap=args.loss_cap,
            sensitivity_caps=args.sensitivity_cap,
            extra_limits=args.limit,
        )
    except ComparisonInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    write_scorecard(payload, markdown, args.out_prefix)
    loss = payload["comparison"]["weighted_loss"]
    blocking = payload["comparison"]["blocking_subset"]["totals"]
    print(
        f"compared {payload['surface']['compared']:,} rows; weighted loss "
        f"candidate {loss['candidate']:.6f}, reference {loss['reference']:.6f}"
        + (
            f"; blocking subset {blocking['target_count']:,} rows, candidate "
            f"{blocking['weighted_loss']['candidate']:.6f}, reference "
            f"{blocking['weighted_loss']['reference']:.6f}"
            if blocking
            else ""
        )
    )
    print(f"wrote {args.out_prefix}.json and {args.out_prefix}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
