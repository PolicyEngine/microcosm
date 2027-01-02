"""Read two stored builds of a UK release for the stored-results comparison.

Each UK build stores, for every calibration target, the target value and the
build's own final estimate (``calibration_diagnostics.json`` in the build's
folder). The readers here read two such folders of one release, check each
against its release manifest, and return what
:func:`microcosm.build.stored_target_comparison.compare_stored_builds` takes
for that pair, a
:class:`~microcosm.build.stored_target_comparison.StoredComparisonInputs`:

- :func:`uk_national_comparison_inputs`: the national release
  (``microcosm-uk-2024-25-national``).
- :func:`uk_local_area_comparison_inputs`: the local-area release, the full
  dense build (``microcosm-uk-2024-25-dense``), whose solve binds the national
  rows beside the constituency, local-authority and BRMA rows.

Both read no dataset file and import no engine. The folder checks are the US
readers' (:func:`microcosm.build.us_runtime.stored_builds.load_build`): the
three files must be there, the diagnostics' SHA-256 must be the one the
release manifest records, the manifest must name the release read, and the
two folders must hold two builds. A pair they cannot read raises
:class:`~microcosm.build.us_runtime.stored_builds.ComparisonInputError`, a
``ValueError``.

How a stored row is read:

- **Model figures.** A row stored without a final estimate (builds before
  2026-10-26 stored some rows with no model figures) is left out of its
  build's rows, and ``limits`` names it.
- **Level and area.** A local row (``area_type`` one of ``constituency``,
  ``la`` or ``brma``) is at the level its ``area_type`` names, and its area is
  its ``area_code``. A national row's level is the UK level rule's
  (``uk/spec/target_sets.yaml``: ``geography_level``, then
  ``ledger_geography_level``) and its area its ``geography_id`` or
  ``ledger_geography_id``. No row has a parent area.
- **Weights.** The compared rows are weighed by the release's own rule,
  computed from those rows alone, so both builds carry the same weights; the
  reader checks that the reference's copies of the rows give the same
  weights. The national release's rule is
  :func:`~microcosm.build.uk_runtime.national_doctrine.uk_national_target_loss_weights`
  (``loss_family_sized``) and its cap 10; the local-area release's rule is
  :func:`~microcosm.build.uk_runtime.target_weights.uk_target_loss_weights_for_rows`
  (``nation_nested_loss_family_sized_sqrt_count``) and its cap 10. Each other
  cap a build calibrated with is reported as a sensitivity cap.
- **Blocking subset.** For the national release, the rows that the
  ``calibration_line`` product's mode ``national`` keeps (``compiled:on_line``):
  every row but those of the contract targets that bind on the local solve
  only. For the local-area release, the rows that the ``full`` product's mode
  ``levels`` keeps at the levels the candidate requested (``compiled:<level>``),
  less the national rows that the ``calibration_line`` product's mode
  ``local`` leaves out (the contract targets that bind on the national solve
  only). The predicate ``off_calibration_line`` of both is bound to
  :func:`~microcosm.build.uk_runtime.ledger_targets.uk_off_calibration_line_target_ids`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from microcosm.build.stored_target_comparison import (
    StoredBuild,
    StoredComparisonInputs,
    StoredTarget,
    signed_relative_error,
)
from microcosm.build.uk_runtime.local_doctrine import (
    UK_LOCAL_TARGET_LOSS_CAP,
    UK_LOCAL_TARGET_WEIGHT_RULE,
)
from microcosm.build.uk_runtime.national_doctrine import (
    UK_NATIONAL_TARGET_LOSS_CAP,
    UK_NATIONAL_TARGET_WEIGHT_RULE,
)
from microcosm.build.uk_runtime.release_identity import (
    UK_DENSE_RELEASE_ID,
    UK_NATIONAL_RELEASE_ID,
)
from microcosm.build.uk_runtime.target_sets import (
    CALIBRATION_LINE_PRODUCT,
    FULL_LEVELS_MODE,
    FULL_PRODUCT,
    OFF_CALIBRATION_LINE,
    uk_target_set_declarations,
)
from microcosm.build.us_runtime.stored_builds import (
    ComparisonInputError,
    LoadedBuild,
    SpecYardstick,
    TargetSpec,
    load_build_pair,
)

__all__ = [
    "LOCAL_AREA_TYPES",
    "UK_LOCAL_AREA_RELEASE",
    "UK_NATIONAL_RELEASE",
    "ComparisonInputError",
    "UKLocalAreaYardstick",
    "UKNationalYardstick",
    "uk_local_area_comparison_inputs",
    "uk_national_comparison_inputs",
]

UK_NATIONAL_RELEASE = UK_NATIONAL_RELEASE_ID
UK_LOCAL_AREA_RELEASE = UK_DENSE_RELEASE_ID
#: The local grains a local row names in ``area_type``
#: (``uk_runtime.local_targets.AREA_TYPES``, not imported: that module loads
#: pandas).
LOCAL_AREA_TYPES = ("constituency", "la", "brma")
#: The UK level rule's first key, which a local row is given from its
#: ``area_type`` when it records no level.
_LEVEL_KEY = "geography_level"
#: How many rows without model figures a limit names before it says how many
#: more there are.
_NAMED_ROWS = 10
_SOURCE = "uk/spec/target_sets.yaml"


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _is_local(spec: TargetSpec) -> bool:
    return spec.metadata.get("area_type") in LOCAL_AREA_TYPES


def _contract_target_id(spec: TargetSpec) -> str:
    """A national row's contract target, as ``uk_registry_on_calibration_line``
    reads it."""

    return str(spec.metadata.get("contract_target_id") or spec.name)


def _declared_reading(spec: TargetSpec) -> TargetSpec:
    """``spec`` as the UK level rule and the declared clauses test it.

    A local row that records no level is given the level its ``area_type``
    names; every other row is tested as stored.
    """

    if not _is_local(spec) or spec.metadata.get(_LEVEL_KEY):
        return spec
    return replace(
        spec,
        metadata=MappingProxyType(
            {**spec.metadata, _LEVEL_KEY: spec.metadata["area_type"]}
        ),
    )


def _area(spec: TargetSpec) -> str | None:
    metadata = spec.metadata
    if _is_local(spec):
        code = metadata.get("area_code")
    else:
        code = metadata.get("geography_id") or metadata.get("ledger_geography_id")
    return None if code in (None, "") else str(code)


def _group(spec: TargetSpec) -> str | None:
    """The row's metric (local) or contract target (national), for a
    breakdown within its family."""

    if _is_local(spec):
        metric = spec.metadata.get("metric")
        return None if metric is None else str(metric)
    return _contract_target_id(spec)


def _weight_metadata(spec: TargetSpec) -> dict[str, Any]:
    """The metadata the local weight rule reads, with a national row's
    register family (``uk_target_rows_from_targets`` passes it the same
    way)."""

    if _is_local(spec):
        return dict(spec.metadata)
    return {**spec.metadata, "family": spec.family}


class _Membership:
    """Which clause keeps a stored UK row; ``None`` for a row none keeps.

    ``clauses`` are ``(label, accepts)`` pairs tried in order; ``also`` are
    predicates that a row must pass as well, whichever clause keeps it.
    """

    def __init__(
        self,
        clauses: Sequence[tuple[str, Callable[[Any], bool]]],
        also: Sequence[Callable[[Any], bool]],
        description: Mapping[str, Any],
    ) -> None:
        self._clauses = tuple(clauses)
        self._also = tuple(also)
        self._description = dict(description)

    def clause_of(self, spec: TargetSpec) -> str | None:
        tested = _declared_reading(spec)
        if not all(accepts(tested) for accepts in self._also):
            return None
        for label, accepts in self._clauses:
            if accepts(tested):
                return label
        return None

    def describe(self) -> dict[str, Any]:
        return dict(self._description)

    def rows_by_clause(
        self, rows_by_side: Mapping[str, Sequence[StoredTarget]]
    ) -> dict[str, Any]:
        return {
            side: dict(
                sorted(
                    Counter(row.blocking_clause or "outside" for row in rows).items()
                )
            )
            for side, rows in rows_by_side.items()
        }


def _off_calibration_line(mode: str) -> Callable[[Any], bool]:
    from microcosm.build.uk_runtime.ledger_targets import (
        uk_off_calibration_line_target_ids,
    )

    off = uk_off_calibration_line_target_ids(mode)

    def is_off(spec: Any) -> bool:
        if _is_local(spec):
            return False
        return _contract_target_id(spec) in off

    return is_off


def _calibration_line_clause(mode: str) -> tuple[Any, str, Callable[[Any], bool]]:
    """The ``calibration_line`` product's mode ``mode``: its declaration, its
    one clause's id, and that clause with ``off_calibration_line`` bound."""

    from microcosm.calibrate.target_sets import clause_predicate

    declaration = uk_target_set_declarations().declaration(
        CALIBRATION_LINE_PRODUCT, mode
    )
    (clause_id,) = declaration.clause_ids
    accepts = clause_predicate(
        declaration,
        clause_id,
        predicates={OFF_CALIBRATION_LINE: _off_calibration_line(mode)},
    )
    return declaration, clause_id, accepts


def _national_membership() -> _Membership:
    declaration, clause_id, accepts = _calibration_line_clause("national")
    return _Membership(
        [(f"compiled:{clause_id}", accepts)],
        (),
        {
            "country": declaration.country,
            "product": declaration.product,
            "mode": declaration.mode,
            "source": _SOURCE,
            "description": declaration.description,
            "compiled_clauses": list(declaration.clause_ids),
            "predicates": {
                OFF_CALIBRATION_LINE: "microcosm.build.uk_runtime.ledger_targets."
                'uk_off_calibration_line_target_ids("national")'
            },
            "membership_rule": (
                "compiled:on_line when the clause accepts the row, else outside: "
                "a row whose contract target binds on the local solve only is "
                "outside"
            ),
        },
    )


def _requested_levels(build: LoadedBuild) -> list[str] | None:
    """The levels a local-area build requested (``--target-geographies``),
    or ``None`` when it requested every level."""

    scope = (build.diagnostics.get("build") or {}).get("target_scope") or {}
    levels = scope.get("geography_levels")
    return None if levels is None else sorted(str(level) for level in levels)


def _local_area_membership(levels: Sequence[str] | None) -> _Membership:
    from microcosm.calibrate.target_sets import clause_predicate

    declaration = uk_target_set_declarations().declaration(
        FULL_PRODUCT, FULL_LEVELS_MODE
    )
    declared = list(declaration.clause_ids)
    if levels is not None:
        undeclared = sorted(set(levels) - set(declared))
        if undeclared:
            raise ComparisonInputError(
                f"The candidate requested the levels {undeclared}, which "
                f"{FULL_PRODUCT}/{FULL_LEVELS_MODE} does not declare "
                f"(it declares {declared})."
            )
    # A level mode has one clause for each level, its id the level
    # (``select_by_levels`` refuses any other), so the requested levels name
    # the clauses kept, as they do for the build.
    kept = (
        declared if levels is None else [level for level in declared if level in levels]
    )
    line, line_clause, line_accepts = _calibration_line_clause("local")
    return _Membership(
        [
            (f"compiled:{clause_id}", clause_predicate(declaration, clause_id))
            for clause_id in kept
        ],
        (line_accepts,),
        {
            "country": declaration.country,
            "product": declaration.product,
            "mode": declaration.mode,
            "source": _SOURCE,
            "description": declaration.description,
            "compiled_clauses": declared,
            "geography_levels": sorted(kept),
            "geography_levels_from": (
                "the candidate's recorded target_scope (every level)"
                if levels is None
                else "the candidate's recorded target_scope"
            ),
            "national_rows": {
                "product": line.product,
                "mode": line.mode,
                "compiled_clause": line_clause,
                "description": line.description,
            },
            "predicates": {
                OFF_CALIBRATION_LINE: "microcosm.build.uk_runtime.ledger_targets."
                'uk_off_calibration_line_target_ids("local")'
            },
            "membership_rule": (
                "compiled:<level> when the clause of the row's level is one the "
                "candidate requested and accepts the row, and the national rows' "
                "clause (calibration_line/local on_line) accepts it too, else "
                "outside; a local row is at the level its area_type names"
            ),
        },
    )


def _stored_targets(
    build: LoadedBuild, membership: _Membership
) -> tuple[list[StoredTarget], dict[tuple[str, Any], TargetSpec], list[str], int]:
    """The build's rows with model figures for the core, its specs by key,
    the names of the rows stored without them, and how many stored relative
    errors disagree with the ones recomputed from target and estimate."""

    level_of = uk_target_set_declarations().level_rule.read
    targets: list[StoredTarget] = []
    specs: dict[tuple[str, Any], TargetSpec] = {}
    without_figures: list[str] = []
    mismatches = 0
    for row, spec in zip(build.rows, build.specs, strict=True):
        estimate = row.get("final_estimate")
        if estimate is None:
            without_figures.append(str(row.get("name") or spec.name))
            continue
        estimate = float(estimate)
        recorded = row.get("relative_error")
        if recorded is not None and not np.isclose(
            float(recorded),
            signed_relative_error(spec.value, estimate),
            rtol=1e-9,
            atol=1e-12,
        ):
            mismatches += 1
        target = StoredTarget(
            name=spec.name,
            period=spec.period,
            family=spec.family,
            level=level_of(_declared_reading(spec)),
            area=_area(spec),
            parent_area=None,
            target=spec.value,
            estimate=estimate,
            blocking_clause=membership.clause_of(spec),
            group=_group(spec),
        )
        targets.append(target)
        specs[target.key] = spec
    return targets, specs, without_figures, mismatches


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


class UKNationalYardstick(SpecYardstick):
    """The national release's rule over the compared rows, from each build's
    copy: ``uk_national_target_loss_weights`` over the rows' register
    families and contract targets."""

    def _weights(self, specs: Sequence[TargetSpec]) -> tuple[np.ndarray, None]:
        from microcosm.build.uk_runtime.national_doctrine import (
            uk_national_target_loss_weights,
        )

        weights = uk_national_target_loss_weights(
            [str(spec.family or "") for spec in specs],
            rule=UK_NATIONAL_TARGET_WEIGHT_RULE,
            contract_target_ids=[_contract_target_id(spec) for spec in specs],
        )
        if weights is None:  # the uniform rule: the kernel's equal weights
            weights = np.ones(len(specs))
        return np.asarray(weights, dtype=np.float64), None

    def _rule_description(self, mapping_id: str | None) -> dict[str, Any]:
        return {
            "name": "the UK national release's own target-loss weights",
            "function": "microcosm.build.uk_runtime.national_doctrine."
            "uk_national_target_loss_weights",
            "rule": UK_NATIONAL_TARGET_WEIGHT_RULE,
            "row_mapping": mapping_id,
            "family_multipliers": {},
        }


class UKLocalAreaYardstick(SpecYardstick):
    """The local-area release's rule over the compared rows, from each
    build's copy: ``uk_target_loss_weights_for_rows`` over the rows' grains,
    families, areas and values."""

    def _weights(self, specs: Sequence[TargetSpec]) -> tuple[np.ndarray, None]:
        from microcosm.build.uk_runtime.target_weights import (
            uk_target_loss_weights_for_rows,
            uk_target_rows,
        )

        rows = uk_target_rows(
            [f"{spec.name}@{spec.period}" for spec in specs],
            [_weight_metadata(spec) for spec in specs],
            [spec.value for spec in specs],
            local=[_is_local(spec) for spec in specs],
        )
        weights = uk_target_loss_weights_for_rows(
            rows, rule=UK_LOCAL_TARGET_WEIGHT_RULE
        )
        return np.asarray(weights, dtype=np.float64), None

    def _rule_description(self, mapping_id: str | None) -> dict[str, Any]:
        return {
            "name": "the UK local-area release's own target-loss weights",
            "function": "microcosm.build.uk_runtime.target_weights."
            "uk_target_loss_weights_for_rows",
            "rule": UK_LOCAL_TARGET_WEIGHT_RULE,
            "row_mapping": mapping_id,
            "family_multipliers": {},
        }


# ---------------------------------------------------------------------------
# Identity, caps and limits
# ---------------------------------------------------------------------------


def _own_loss_cap(build: LoadedBuild) -> float | None:
    """The cap a UK build calibrated with: its loss basis's, else its
    options'."""

    recorded = (build.diagnostics.get("target_loss_basis") or {}).get("cap")
    if recorded is None:
        recorded = (build.diagnostics.get("options") or {}).get("target_loss_cap")
    return None if recorded is None else float(recorded)


def _engine(build: LoadedBuild) -> str | None:
    runtime = build.build_manifest.get("runtime") or {}
    return runtime.get("policyengine-uk", runtime.get("policyengine_uk"))


def _identity(
    build: LoadedBuild, *, without_figures: Sequence[str], mismatches: int
) -> dict[str, Any]:
    """The JSON-safe record of what a UK build is, for the scorecard."""

    manifest = build.build_manifest
    runtime = manifest.get("runtime") or {}
    return {
        "release": build.release_manifest.get("release"),
        "build": build.build,
        "commit": manifest.get("build_sha"),
        "built_at": build.release_manifest.get("built_at"),
        "policyengine_uk": _engine(build),
        "policyengine_core": runtime.get(
            "policyengine-core", runtime.get("policyengine_core")
        ),
        "calibration_diagnostics_sha256": build.diagnostics_sha256,
        "calibration_diagnostics_schema_version": build.diagnostics.get(
            "schema_version"
        ),
        "build_kind": (build.diagnostics.get("build") or {}).get("build_kind"),
        "geography_levels": _requested_levels(build),
        "targets": len(build.specs),
        "targets_without_model_figures": len(without_figures),
        "own_loss_cap": _own_loss_cap(build),
        "own_final_loss": build.diagnostics.get("final_loss"),
        "own_fraction_within_10pct": build.diagnostics.get("fraction_within_10pct"),
        "stored_relative_error_mismatches": mismatches,
    }


def _limits(
    candidate: LoadedBuild,
    reference: LoadedBuild,
    rows: Mapping[str, Sequence[StoredTarget]],
    without_figures: Mapping[str, Sequence[str]],
) -> list[str]:
    """What this pair of UK builds keeps the comparison from showing."""

    limits = []
    engines = {"reference": _engine(reference), "candidate": _engine(candidate)}
    if engines["reference"] != engines["candidate"]:
        limits.append(
            f"The builds ran different engines (policyengine-uk "
            f"{engines['reference']} for the reference, {engines['candidate']} "
            "for the candidate)."
        )
    for side in ("reference", "candidate"):
        names = without_figures[side]
        if not names:
            continue
        shown = ", ".join(names[:_NAMED_ROWS])
        more = len(names) - _NAMED_ROWS
        limits.append(
            f"The {side} build stored {len(names):,} rows without model figures "
            "(no final estimate), so they are left out of its rows: "
            + shown
            + (f", and {more:,} more." if more > 0 else ".")
        )
    levels = {side: Counter(row.level for row in rows[side]) for side in rows}
    for side, other in (("reference", "candidate"), ("candidate", "reference")):
        for level in sorted(set(levels[other]) - set(levels[side])):
            limits.append(
                f"The {side} has no rows at level {level}: the {other}'s "
                f"{levels[other][level]:,} rows there are not compared."
            )
    caps = {
        "reference": _own_loss_cap(reference),
        "candidate": _own_loss_cap(candidate),
    }
    if caps["reference"] != caps["candidate"]:
        limits.append(
            f"The builds calibrated under different loss caps (reference "
            f"{caps['reference']}, candidate {caps['candidate']}), so their own "
            "recorded losses are not comparable; the yardstick scores both under "
            "one cap and one weighting."
        )
    scopes = [_requested_levels(build) for build in (reference, candidate)]
    if scopes[0] != scopes[1]:
        limits.append(
            f"The builds requested different levels (reference "
            f"{scopes[0] or 'every level'}, candidate {scopes[1] or 'every level'}); "
            "the blocking subset is the candidate's."
        )
    return limits


def _comparison_inputs(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    release: str,
    loss_cap: float,
    membership_of: Callable[[LoadedBuild], _Membership],
    yardstick_type: type[SpecYardstick],
) -> StoredComparisonInputs:
    candidate, reference = load_build_pair(
        candidate_folder,
        reference_folder,
        release=release,
        read_local_check_results=False,
    )
    membership = membership_of(candidate)
    candidate_rows, candidate_specs, candidate_without, candidate_mismatches = (
        _stored_targets(candidate, membership)
    )
    reference_rows, reference_specs, reference_without, reference_mismatches = (
        _stored_targets(reference, membership)
    )
    yardstick = yardstick_type(candidate_specs, reference_specs)
    rows = {"reference": reference_rows, "candidate": candidate_rows}
    without_figures = {"reference": reference_without, "candidate": candidate_without}
    sensitivity_caps = tuple(
        sorted(
            {
                cap
                for build in (reference, candidate)
                if (cap := _own_loss_cap(build)) is not None and cap != loss_cap
            }
        )
    )
    return StoredComparisonInputs(
        candidate=StoredBuild(
            build=candidate.build,
            targets=tuple(candidate_rows),
            identity=_identity(
                candidate,
                without_figures=candidate_without,
                mismatches=candidate_mismatches,
            ),
        ),
        reference=StoredBuild(
            build=reference.build,
            targets=tuple(reference_rows),
            identity=_identity(
                reference,
                without_figures=reference_without,
                mismatches=reference_mismatches,
            ),
        ),
        weigh=yardstick.weigh,
        weighting=yardstick.describe,
        loss_cap=loss_cap,
        blocking_subset=membership.describe(),
        sensitivity_caps=sensitivity_caps,
        limits=tuple(_limits(candidate, reference, rows, without_figures)),
        run_metadata={
            "release": release,
            "blocking_clause_rows": membership.rows_by_clause(
                {"candidate": candidate_rows, "reference": reference_rows}
            ),
            "rows_without_model_figures": {
                side: len(names) for side, names in without_figures.items()
            },
        },
    )


# ---------------------------------------------------------------------------
# The readers
# ---------------------------------------------------------------------------


def uk_national_comparison_inputs(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    loss_cap: float = UK_NATIONAL_TARGET_LOSS_CAP,
) -> StoredComparisonInputs:
    """:func:`compare_stored_builds`' arguments for two UK national builds.

    The weights are the national rule's (:class:`UKNationalYardstick`), the
    cap ``loss_cap`` (by default the national release's, 10), and the
    blocking subset the ``calibration_line`` product's mode ``national``.

    Raises:
        ComparisonInputError: If a folder cannot be read as a build of
            ``microcosm-uk-2024-25-national``, or both are one build.
    """

    return _comparison_inputs(
        candidate_folder,
        reference_folder,
        release=UK_NATIONAL_RELEASE,
        loss_cap=loss_cap,
        membership_of=lambda candidate: _national_membership(),
        yardstick_type=UKNationalYardstick,
    )


def uk_local_area_comparison_inputs(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    loss_cap: float = UK_LOCAL_TARGET_LOSS_CAP,
) -> StoredComparisonInputs:
    """:func:`compare_stored_builds`' arguments for two UK local-area builds.

    The weights are the local rule's over local and national rows alike
    (:class:`UKLocalAreaYardstick`), the cap ``loss_cap`` (by default the
    local release's, 10), and the blocking subset the ``full`` product's mode
    ``levels`` at the levels the candidate requested, less the national rows
    the ``calibration_line`` product's mode ``local`` leaves out.

    Raises:
        ComparisonInputError: If a folder cannot be read as a build of
            ``microcosm-uk-2024-25-dense``, both are one build, or the
            candidate requested a level the declaration does not name.
    """

    return _comparison_inputs(
        candidate_folder,
        reference_folder,
        release=UK_LOCAL_AREA_RELEASE,
        loss_cap=loss_cap,
        membership_of=lambda candidate: _local_area_membership(
            _requested_levels(candidate)
        ),
        yardstick_type=UKLocalAreaYardstick,
    )
