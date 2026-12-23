"""Household-base check results for UK tests.

A household base (the UK spine) records its own checks in a household-base
(``spine``) part file, which its build sidecar binds by file name and
SHA-256 beside the spine part's three digests. These helpers write such a
file through the real check runner, with stand-in checks that pass every
entry, and bind it into a stand-in sidecar, so a test reads a household base
that passed its checks the way a real one did.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from microcosm.build.check_run import open_check_run
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import (
    EvaluatorBinding,
    EvidenceContext,
    GatesManifest,
    part_manifest,
)
from microcosm.build.gates import GateResult

#: The stand-in household base's part file, beside its H5 ``spine.h5``.
SPINE_CHECK_RESULTS_NAME = "spine.spine.check_results.json"


def passing_registry(manifest: GatesManifest) -> dict[str, EvaluatorBinding]:
    """A binding for each check ``manifest`` uses that passes every entry,
    reading no frame and no evidence."""

    parameter_keys: dict[str, set[str]] = {}
    for entry in manifest.gates:
        parameter_keys.setdefault(entry.gate, set()).update(entry.parameters)

    def passing(name: str):
        return lambda context, parameters: GateResult(name=name, passed=True)

    return {
        name: EvaluatorBinding(
            name=name,
            evaluator=passing(name),
            parameter_keys=frozenset(keys),
            needs_frame=False,
        )
        for name, keys in parameter_keys.items()
    }


def write_passing_spine_check_results(path: Path) -> bytes:
    """Write a finished household-base (``spine``) part file whose every
    entry passed to ``path``, and return its bytes."""

    manifest = part_manifest(load_country_spec("uk").gates, "spine")
    with open_check_run(
        manifest,
        "spine",
        release_id="uk-household-base-fixture",
        results_path=path,
        release_candidate=False,
        registry=passing_registry(manifest),
    ) as run:
        for stage in manifest.phases:
            run.run_stage(stage, EvidenceContext())
        run.finish()
    return path.read_bytes()


def bind_spine_check_results(sidecar: dict, path: Path) -> dict:
    """Record the part file at ``path`` in ``sidecar`` as a household-base
    build records its own: the file's name and SHA-256, and the spine part's
    current digests. Returns ``sidecar``."""

    from microcosm.build.uk_runtime.calibration_run import (
        uk_spine_checkpoint_gate_digests,
    )

    sidecar["spine_check_results"] = {
        "filename": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    sidecar["spine_check_digests"] = uk_spine_checkpoint_gate_digests()
    return sidecar


def passing_household_base(directory: Path, sidecar: dict) -> dict:
    """Write a passing part file into ``directory`` beside the stand-in
    household base and bind it into ``sidecar``; returns ``sidecar``."""

    path = directory / SPINE_CHECK_RESULTS_NAME
    write_passing_spine_check_results(path)
    return bind_spine_check_results(sidecar, path)
