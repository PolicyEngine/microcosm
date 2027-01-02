"""Read two stored builds of a national release built from a country's
specifications, for the stored-results comparison.

Belgium's builds store, for every calibration target, the target value and
the build's own final estimate (``calibration_diagnostics.json`` in the
build's folder), as the US and UK builds do.
:func:`spec_national_comparison_inputs` reads two such folders of one
release, checks each against its release manifest, and returns what
:func:`microcosm.build.stored_target_comparison.compare_stored_builds` takes
for that pair. It reads no dataset file, imports no engine and none of the
US or UK runtime modules, whose readers hold rules of those countries.

How a stored row is read:

- **Schema.** Only schema 9 diagnostics are read
  (:class:`~microcosm.diagnostics.CalibrationDiagnosticsV9`), whose rows
  name their target and their geography. A build that stored another schema,
  as the builds of the builder before the specifications did, has no rows
  here; ``limits`` names its ``schema_version``, and the comparison, left
  with nothing to compare, reports its evidence as absent.
- **Level and area.** The geography the row's ``hierarchy`` names in the
  file's ``hierarchy_catalogs``: its ``level`` and its ``id``.
- **Model figures.** A row stored without a target or a final estimate is
  left out of its build's rows, and ``limits`` says how many were.
- **Weights and cap.** Every row weighs the same and the cap is 10: the
  calibration of these countries (``calibrate.ordered_adam@1``) passes no
  target weights and keeps the solver's default cap.
- **Blocking subset.** Every row. These countries declare no smaller target
  set, and their calibration binds every compiled target.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from microcosm.build.stored_target_comparison import (
    StoredBuild,
    StoredComparisonInputs,
    StoredTarget,
)
from microcosm.diagnostics import CalibrationDiagnosticsV9

__all__ = ["SPEC_LOSS_CAP", "spec_national_comparison_inputs"]

#: The solver's default cap of one row's scaled error
#: (``microcosm.calibrate.solve``), which no specification overrides.
SPEC_LOSS_CAP = 10.0

_DIAGNOSTICS = "calibration_diagnostics.json"
_RELEASE_MANIFEST = "release_manifest.json"
_SCHEMA_VERSION = 9
#: The clause every row is kept by: the calibration binds every compiled target.
_EVERY_TARGET = "calibration_targets"


@dataclass(frozen=True)
class _ReadBuild:
    """One build folder, checked against its release manifest."""

    release: str
    build: str
    schema_version: object
    targets: tuple[StoredTarget, ...]
    without_figures: int
    identity: Mapping[str, Any]


def _object(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        content = path.read_bytes()
        document = json.loads(content)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} could not be read: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a JSON object.")
    return document, content


def _stored_targets(
    diagnostics: CalibrationDiagnosticsV9,
) -> tuple[tuple[StoredTarget, ...], int]:
    """The rows with a target and an estimate, and how many have neither."""

    geographies = {
        geography.id: geography
        for geography in diagnostics.hierarchy_catalogs.geographies
    }
    targets = []
    for row in diagnostics.targets:
        if row.target is None or row.final_estimate is None:
            continue
        geography = geographies[row.hierarchy.geography_id]
        targets.append(
            StoredTarget(
                name=row.target_name,
                period=row.period,
                family=None if row.registry is None else row.registry.family,
                level=geography.level,
                area=geography.id,
                parent_area=None,
                target=row.target,
                estimate=row.final_estimate,
                blocking_clause=_EVERY_TARGET,
            )
        )
    return tuple(targets), len(diagnostics.targets) - len(targets)


def _read_build(folder: Path) -> _ReadBuild:
    manifest, _ = _object(folder / _RELEASE_MANIFEST)
    document, content = _object(folder / _DIAGNOSTICS)
    release, build = manifest.get("release"), manifest.get("build")
    if not isinstance(release, str) or not isinstance(build, str):
        raise ValueError(
            f"{folder / _RELEASE_MANIFEST} does not name its release and build."
        )
    digest = hashlib.sha256(content).hexdigest()
    artifact = (manifest.get("artifacts") or {}).get("calibration_diagnostics") or {}
    if artifact.get("sha256") != digest:
        raise ValueError(
            f"{folder / _DIAGNOSTICS} has SHA-256 {digest}, but the release "
            f"manifest of {build} records {artifact.get('sha256')}."
        )
    schema_version = document.get("schema_version")
    identity: dict[str, Any] = {
        "release": release,
        "build": build,
        "built_at": manifest.get("built_at"),
        "calibration_diagnostics_sha256": digest,
        "calibration_diagnostics_schema_version": schema_version,
    }
    if schema_version != _SCHEMA_VERSION:
        return _ReadBuild(release, build, schema_version, (), 0, identity)
    diagnostics = CalibrationDiagnosticsV9.model_validate(document)
    targets, without_figures = _stored_targets(diagnostics)
    identity |= {
        "targets": len(diagnostics.targets),
        "targets_without_model_figures": without_figures,
        "own_final_loss": diagnostics.final_loss,
        "own_fraction_within_10pct": diagnostics.fraction_within_10pct,
    }
    return _ReadBuild(
        release, build, schema_version, targets, without_figures, identity
    )


def _limits(builds: Mapping[str, _ReadBuild]) -> tuple[str, ...]:
    """What the two builds' files keep the comparison from showing."""

    limits = []
    for side, build in builds.items():
        if build.schema_version != _SCHEMA_VERSION:
            limits.append(
                f"The {side} build {build.build} stored calibration diagnostics of "
                f"schema_version {build.schema_version!r}; only schema "
                f"{_SCHEMA_VERSION} is read, so none of its targets can be compared."
            )
        elif build.without_figures:
            limits.append(
                f"The {side} build {build.build} stored {build.without_figures:,} "
                "targets without a target value or a final estimate, which are "
                "left out."
            )
    return tuple(limits)


def _equal_weights(rows: Sequence[StoredTarget]) -> np.ndarray:
    return np.ones(len(rows), dtype=np.float64)


def spec_national_comparison_inputs(
    candidate_folder: str | PathLike[str],
    reference_folder: str | PathLike[str],
    *,
    loss_cap: float = SPEC_LOSS_CAP,
) -> StoredComparisonInputs:
    """``compare_stored_builds``' arguments for two builds of one release.

    Raises:
        ValueError: A folder's manifest or diagnostics cannot be read, the
            diagnostics are not the ones the release manifest records, or the
            folders hold one build or two releases' builds.
    """

    candidate = _read_build(Path(candidate_folder))
    reference = _read_build(Path(reference_folder))
    if candidate.release != reference.release:
        raise ValueError(
            f"{candidate.build} is a build of {candidate.release} and "
            f"{reference.build} of {reference.release}: only two builds of one "
            "release are compared."
        )
    if candidate.build == reference.build:
        raise ValueError(f"The candidate and the reference are both {candidate.build}.")
    return StoredComparisonInputs(
        candidate=StoredBuild(
            candidate.build, candidate.targets, identity=candidate.identity
        ),
        reference=StoredBuild(
            reference.build, reference.targets, identity=reference.identity
        ),
        weigh=_equal_weights,
        weighting={
            "name": "equal weights, as the calibration passes no target weights",
            "rule": "uniform",
        },
        loss_cap=loss_cap,
        blocking_subset={
            "description": "Every target the build calibrated.",
            "membership_rule": f"{_EVERY_TARGET}: every stored target",
        },
        limits=_limits({"candidate": candidate, "current": reference}),
        run_metadata={"release": candidate.release},
    )
