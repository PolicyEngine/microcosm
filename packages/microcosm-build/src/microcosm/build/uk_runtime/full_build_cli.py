"""Execute the single UK full build; all geographies are selected by default.

Numerical operations and verdicts belong to the composed graph. This module
resolves requests, executes graph endpoints and atomically materializes their
stored artifacts. Publication remains an explicit external service.

``--release-role`` declares which UK dataset line the run builds and is
required (microcosm#823): ``dense`` is the K-clone joint national + local
surface under the local doctrine; ``national`` is the certified national
line, the bound spine checkpoint solved as bound under the national doctrine
(:mod:`microcosm.build.uk_runtime.graph_national`), with the seam-shaped
evidence (``build_record.json``, the calibration-seam gate report,
the diagnostics, the frozen registries, the schema-4 national manifest;
:mod:`microcosm.build.uk_runtime.national_role`) materialised from the
graph's stored artifacts. Both lines are built here through the graph. The
role supplies every unset solve default and refuses the other role's flags
through :mod:`microcosm.build.uk_runtime.rowwise_cli`. The dense line builds
only on a geography-first spine: stage ``calibration.household_base`` of its
calibration part, which :func:`prepare_full_build` runs before it composes the
build's graph, stops any other with the part file written
(:mod:`microcosm.build.uk_runtime.spine_posture`, microcosm#931). It takes the
spine's geographic clone count, sampling and areas as its own: its targets,
measures and pool run on the spine's version as it stands, and the run's
recorded clone count and rung are the spine's. Its engine blocks are one or
the spine's K, and a release candidate needs an unsampled spine; the same
stage's entry ``uk_local_household_base_release_candidate`` holds it to the
doctrine's K, built as a release candidate, whose geography binding is a
release's (:func:`~microcosm.build.uk_runtime.country_adapter.uk_spine_geography_binding_failures`),
and on a bound spine its recorded resource and stage artifact pins to the
package's and its area definition to the one the conditioned supports, which
the build then takes, compose (2.1 · 2).
The national line builds only on a geography-first spine of one geographic
clone, and only once the degenerate-surface register's area-basis exclusion
is signed for the national line and in force on the build's review date:
:func:`prepare_national_build` refuses otherwise before it pins the input or
does any engine work (microcosm#931).
``tools/build_uk_rowwise_candidate.py`` and ``tools/build_uk_full.py`` are
stubs over :func:`main`, so every UK line is built by this one command.

A non-dry dense run is wrapped in the rowwise tool's operational envelope:
the Logbook attempt (a spooled row under ``<out>/logbook-spool`` on every
terminal outcome, an error receipt on failure), the version 2 staging
telemetry with the run's sampling evidence, stage events around each graph
phase and per-epoch rows from the dense solve and, with
``--dataset-households``, the size search and refit (rows tagged with their
``phase``), and the staged-dataset delivery of the published bundle.
The bundle carries ``rowwise_candidate_manifest.json`` projected from the
graph's stored artifacts
(:func:`~microcosm.build.uk_runtime.graph_terminal.rowwise_candidate_manifest_from_graph`),
so the dense release pre-flight and assembler read a graph build as they
read a rowwise-tool build.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from microcosm.build import host_resources
from microcosm.build.artifact_files import file_artifact, materialize_bytes
from microcosm.build.resource_plan import HouseholdRecipe, SampleSize, resource_plan
from microcosm.build.run_outcome import (
    BuildRefusedError,
    Classified,
    GateBlock,
    RunOutcome,
    classify_failure,
    classify_return,
)
from microcosm.build.termination import BuildTerminatedError, raise_on_sigterm
from microcosm.data.registry import spec_for_release
from microcosm.graph import (
    ArtifactInput,
    CompiledGraph,
    ContentStore,
    Graph,
    KernelRegistry,
    SourceRef,
    StoreMiss,
    compile_graph,
    graph_to_json,
    run_graph,
)
from microcosm.graph.canonical import canonical_json

from ..logbook_adoption import (
    AttemptState,
    append_phase,
    git_code_pin,
    local_artifact_reference,
    preflight_digest,
    resolve_predecessor,
    role_pins_digest,
    sha256_argument,
)
from ..staging_cli import (
    add_staged_dataset_arguments,
    add_staging_arguments,
    validate_staged_dataset_arguments,
    validate_staging_arguments,
)
from ..staging_dataset import (
    AT_BUILD_RECORD_KEY,
    HANDOVER_RECORD_KEY,
    SHA256SUMS_FILENAME,
    StagedBundleHandOver,
    at_build_record,
    handover_record,
    refresh_sha256sums_entry,
)
from . import national_role
from .calibration_run import (
    _write_json,
    load_bound_spine_checkpoint,
    new_uk_calibration_attempt_id,
    runtime_provenance,
    spine_provenance_from_sidecar,
)
from .chronicle_feed import load_uk_chronicle_feed
from .dataset_size import (
    UK_SIZE_L2_ANCHORS,
    UK_SIZE_L2_BASES,
    uk_size_search_bracket,
)
from .frs_pool import parse_frs_years, uk_frs_pool
from .frs_release import load_uk_frs_release, uk_frs_anchor_vintage
from .graph_build import (
    SPINE_PROVENANCE_TYPE,
    UKFullBuildConfig,
    UKFullGraph,
    bound_spine_graph,
    register_uk_full_kernels,
    uk_full_graph,
)
from .graph_calibration import UKGraphCalibrationConfig
from .graph_national import (
    NATIONAL_GATES_NODE,
    NATIONAL_READBACK_NODE,
    NATIONAL_TARGETS_NODE,
    UKNationalBuildConfig,
    UKNationalGraph,
    add_uk_national_readback,
    finish_uk_national_checks,
    graph_payload,
    national_build_record,
    national_result_from_manifest,
    national_run_config,
    register_uk_national_kernels,
    replay_uk_dense_gate_battery,
    solved_national_measure_exclusions,
    solved_national_registry,
    uk_national_graph,
)
from .graph_targets import TARGET_SELECTION_TYPE, registry_from_payload
from .graph_terminal import (
    FULL_DIAGNOSTICS_CSV_TYPE,
    FULL_DIAGNOSTICS_TYPE,
    FULL_GATE_REPORT_TYPE,
    FULL_HOLDOUT_TYPE,
    FULL_SUPPORT_CSV_TYPE,
    add_uk_export_continuation,
    add_uk_export_preparation,
    append_uk_full_gate_nodes,
    decode_full_gate_report,
    materialize_uk_export,
    materialize_uk_terminal_artifacts,
    register_uk_full_gate_kernels,
    register_uk_terminal_kernels,
    rowwise_candidate_manifest_from_graph,
)
from .household_land_leaf import (
    add_uk_household_land_leaf,
    register_uk_household_land_kernel,
)
from .inspection_export import (
    register_uk_inspection_export_kernel,
    use_inspection_export,
)
from .local_doctrine import UK_LOCAL_L0_SEARCH_FLOOR, UK_LOCAL_ROW_METADATA_RULES
from .national_build_folder import (
    national_artifacts_directory,
    national_build_files_directory,
    national_build_record_path,
)
from .national_doctrine import uk_doctrine_with_overrides
from .national_frame import (
    load_uk_national_frame,
    uk_release_export_frame,
    write_uk_national_frame,
)
from .national_sampling import UK_SAMPLE_RUNG_TOKENS
from .orrery_contract import persist_uk_run_evidence, save_uk_graph_schema
from .purchase_report_leaf import (
    add_uk_purchase_report_leaf,
    register_uk_purchase_report_kernel,
)
from .rowwise_cli import (
    MANIFEST_FILENAME,
    REPOSITORY,
    build_files_directory,
    candidate_clone_counts_argument,
    candidate_identity_digest,
    cli_size_l2,
    git_commit,
    git_dirty,
    json_text,
    new_candidate_build_id,
    output_paths,
    posture_of,
    record_candidate_attempt,
    record_candidate_error,
    refuse_national_role_arguments,
    resolve_role_arguments,
    rowwise_parameters,
    validate_cli_args,
)
from .rowwise_posture import (
    UK_ROWWISE_DENSE_POSTURE,
    UK_ROWWISE_RELEASE_ROLES,
    check_results_filename,
    uk_rowwise_posture,
)
from .rowwise_staging import (
    STAGE_RESOURCE_USE_DIRECTORY,
    STAGED_DATASET_PHASES,
    block_staging_run_bundle,
    create_staging_run_bundle,
    emit_calibration_progress,
    fail_staging_run_bundle,
    finalize_staging_run_bundle,
    gate_statuses,
    graph_progress,
    keep_stage_resource_file,
    preflight_staged_dataset,
    replace_manifest,
    stage,
    stage_dataset,
    stage_resource_use,
    stage_sample,
    staging_delivery,
    staging_epoch_every,
    start_telemetry_emitter,
    thinned_epochs,
)
from .size_checkpoint import uk_size_checkpoint_identity
from .solve_scope import UK_GATE_ONLY_RESOURCES, UK_POST_SOLVE_RESOURCES
from .spine_posture import (
    stage_roster,
)
from .staging import UK_STAGING_REPOSITORY
from .weight_year import uk_dataset_year_frame

if TYPE_CHECKING:
    from microcosm.build.check_run import StageResult
    from microcosm.build.gate_battery import EvidenceContext, ReducedBuild
    from microcosm.build.staging_v2 import StagingRunBundleWriterV2

    from .rowwise_posture import UKRowwisePosture

# The names the rowwise tool's tests call on either driver.
_validate_cli_args = validate_cli_args
_refuse_national_role_arguments = refuse_national_role_arguments
__all__ = [
    "UK_ROWWISE_DENSE_POSTURE",
    "PreparedUKFullBuild",
    "PreparedUKNationalBuild",
    "SolveReuseError",
    "execute_full_build",
    "execute_national_build",
    "main",
    "parse_args",
    "prepare_full_build",
    "prepare_national_build",
    "uk_rowwise_posture",
]

#: The graph's full terminal gate document (every declared UK gate), as the
#: evidence materialization names it. The package binds its bytes; the
#: local battery report takes the posture's ``*.local_gates.json`` name.
FULL_GATE_REPORT_FILENAME = "uk.full.gates.calibrated.gate_report.json"


def _run_graph_with_progress(compiled, *, retain_populations, execution=None, **kwargs):
    """Run a graph and emit one lightweight update per completed node.

    ``retain_populations`` names the versions the caller reads from the
    returned manifest, often none. The run frees every other version once
    nothing reads it, so each phase says what it keeps.

    ``execution`` (node id to cache hit) collects how this attempt reached each
    node. The first run to reach a node decides: a later run in the same
    attempt reports a hit for a node this attempt itself just computed.
    """

    completed = 0
    previous = time.monotonic()
    total = len(compiled.order)

    def observe(node_id, _population) -> None:
        nonlocal completed, previous
        now = time.monotonic()
        completed += 1
        graph_progress(
            node_id=node_id,
            done=completed,
            total=total,
            elapsed_seconds=now - previous,
        )
        previous = now

    manifest = run_graph(
        compiled,
        retain_populations=retain_populations,
        _population_observer=observe,
        _population_observer_detach=False,
        **kwargs,
    )
    if execution is not None:
        for node_id, receipt in manifest.nodes.items():
            execution.setdefault(str(node_id), bool(receipt.hit))
    return manifest


def _attempt_request(bindings: Mapping, state: AttemptState | None, telemetry) -> dict:
    """The attempt's request evidence: its bindings and the ids that name it.

    The Logbook build id and the staging run id tie the attempt directory to
    its row and its dashboard run, so a later attempt on the same graph store
    can name the attempts before it.
    """
    return {
        **bindings,
        "attempt": {
            "build_id": None if state is None else state.build_id,
            "run_id": getattr(telemetry, "run_id", None),
        },
    }


def _execution_counts(execution: Mapping[str, bool]) -> dict[str, int]:
    reused = sum(1 for hit in execution.values() if hit)
    return {
        "nodes_total": len(execution),
        "nodes_reused": reused,
        "nodes_computed": len(execution) - reused,
    }


#: How many earlier attempts of the same request the lineage names; the counts
#: cover every attempt on the store.
_EARLIER_ATTEMPTS_LIMIT = 20


def _graph_execution(
    args: argparse.Namespace, execution: Mapping[str, bool], *, bindings: Mapping
) -> dict:
    """How this attempt ran its graph: the store, its counts, the attempts before.

    A resumed build reuses the stored results of earlier attempts on the same
    store; recording the store, the attempt directory, how many nodes were
    reused rather than computed, and the earlier attempts that ran the same
    request (their directories and the Logbook and staging ids their request
    evidence carries, most recent first, at most ``_EARLIER_ATTEMPTS_LIMIT``)
    links the attempt to the work it built on. Attempts of other requests on
    the store are counted, not listed: a long-lived store holds many. The
    block sits outside the run parameters, so the candidate identity is
    unchanged.
    """
    attempt = Path(args.attempt_evidence)
    request = json.loads(canonical_json(bindings))
    siblings = (
        [path for path in attempt.parent.iterdir() if path.is_dir() and path != attempt]
        if attempt.parent.is_dir()
        else []
    )
    same_request: list[dict[str, object]] = []
    for directory in sorted(
        siblings,
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    ):
        try:
            recorded = json.loads((directory / "request.json").read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(recorded, Mapping):
            continue
        if {key: value for key, value in recorded.items() if key != "attempt"} != (
            request
        ):
            continue
        entry: dict[str, object] = {"directory": str(directory)}
        identity = recorded.get("attempt")
        if isinstance(identity, Mapping):
            entry["build_id"] = identity.get("build_id")
            entry["run_id"] = identity.get("run_id")
        same_request.append(entry)
    return {
        "graph_store": str(attempt.parent.parent),
        "attempt_directory": str(attempt),
        **_execution_counts(execution),
        "earlier_attempts_on_store": len(siblings),
        "earlier_attempts_same_request": len(same_request),
        "earlier_attempts": same_request[:_EARLIER_ATTEMPTS_LIMIT],
    }


def _stage_graph_execution(telemetry, record: Mapping) -> None:
    """Emit the attempt's reuse counts before its staging run closes."""
    execution = record.get("graph_execution")
    if execution:
        stage(telemetry, "graph_execution", "completed", **_execution_counts(execution))


def _target_geographies(value: str) -> tuple[str, ...] | None:
    if value == "all":
        return None
    levels = tuple(value.split(","))
    if (
        not levels
        or len(levels) != len(set(levels))
        or set(levels) - {"country", "region", "constituency", "la", "brma"}
    ):
        raise argparse.ArgumentTypeError(
            "Use all or a comma-separated subset of "
            "country,region,constituency,la,brma."
        )
    return levels


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the request and bind the declared role's defaults.

    Value checks that need the whole namespace (the refusal tables, the
    size-selection rules, the mandatory Ledger pins) run in
    :func:`~microcosm.build.uk_runtime.rowwise_cli.validate_cli_args` from
    :func:`main`, as on the rowwise tool, so the role tests can parse and
    validate in two steps.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-role",
        choices=UK_ROWWISE_RELEASE_ROLES,
        required=True,
        help=(
            "Which UK dataset line this run builds: 'dense' (the K-clone joint "
            "national + local surface under the local doctrine, built through "
            "the graph) or 'national' (the certified national line, dispatched "
            "to the retained calibration seam). The role supplies every unset "
            "solve default and refuses the other role's flags."
        ),
    )
    population = parser.add_mutually_exclusive_group(required=True)
    population.add_argument(
        "--input-h5",
        type=Path,
        help="Canonical spine checkpoint with bound build and gate sidecars.",
    )
    population.add_argument(
        "--spine-request",
        type=Path,
        help="JSON array of raw FRS spine arguments; these stages execute in the same graph.",
    )
    parser.add_argument("--input-sidecar", type=Path)
    parser.add_argument("--input-spine-gates", type=Path)
    parser.add_argument(
        "--input-sha256",
        type=sha256_argument,
        help="Pinned SHA-256 of --input-h5 (required with --input-h5).",
    )
    # The supports a release candidate on a bound spine recomputes the
    # spine's area definition from. They bind nothing: the dense line takes
    # its areas from the spine (microcosm#931).
    from .spine_build import SPINE_SUPPORT_FLAGS

    for system, flag in SPINE_SUPPORT_FLAGS.items():
        parser.add_argument(
            flag,
            type=Path,
            help=(
                f"With --input-h5 and --release-candidate only: the {system} "
                "conditioned atomic-area support the bound spine's areas were "
                "drawn on, held to sources.yaml's conditioned register. The "
                "build recomputes the spine's area definition from the three "
                "and refuses a spine whose geography binding names another; "
                "nothing is drawn from them (microcosm#931)."
            ),
        )
    parser.add_argument(
        "--ladder",
        type=Path,
        help="Full-UK OA geography ladder NPZ (required by the dense role).",
    )
    parser.add_argument("--ladder-sha256", type=sha256_argument)
    parser.add_argument(
        "--ledger-facts",
        type=Path,
        help="Complete Chronicle artifact directory matching the committed feed pins.",
    )
    parser.add_argument("--ledger-facts-sha256", type=sha256_argument)
    parser.add_argument("--ledger-manifest-sha256", type=sha256_argument)
    parser.add_argument("--measure-exclusions", type=Path)
    parser.add_argument("--register-json", type=Path)
    parser.add_argument("--input-mass-reference", type=Path)
    parser.add_argument(
        "--reference-surface",
        type=Path,
        help=(
            "Dense role: the export surface and carried inputs of the dense "
            "line's current build (reference_surface.json from "
            "tools/resolve_uk_reference.py), which the export-surface and "
            "input-coverage gates compare with (microcosm#1095)."
        ),
    )
    parser.add_argument(
        "--target-geographies",
        type=_target_geographies,
        default=None,
        metavar="all|country,...",
        help="Default all: calibrate all applicable geographies together. country is an explicit filter in this same build; brma (Scotland's BRMA rent rows) binds on the BRMAs the spine reads off its areas. In the dense role, a selection without country stops the build at uk_universal_credit_coverage, which needs the two country-level Universal Credit rows.",
    )
    parser.add_argument(
        "--households-only",
        action="store_true",
        help="Bind only Chronicle census-household constituency targets.",
    )
    parser.add_argument(
        "--n-clones",
        type=int,
        help=(
            "Dense role: an assertion of the bound spine's geographic clone "
            "count K, which the build takes from the spine; refused where it "
            "differs from the spine's, and with --candidate-clone-counts."
        ),
    )
    parser.add_argument(
        "--candidate-clone-counts",
        type=candidate_clone_counts_argument,
        help=(
            "Dry-run only, with --spine-request: comma-separated candidate "
            "clone counts, each planned as the spine request's --n-clones."
        ),
    )
    parser.add_argument(
        "--dataset-households",
        type=int,
        help="Exact exported household count k via informed L0, draw and refit.",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help=(
            "Refused other than 1.0: the dense line takes its sampling from "
            "the spine it binds; sample the spine at its own build."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        help="Refused: the dense line takes its sampling seed from its spine.",
    )
    parser.add_argument("--seed", type=int, help="Defaults to the role's seed.")
    parser.add_argument("--selection-seed", type=int)
    parser.add_argument(
        "--selection-pi-hi",
        type=float,
        default=None,
        help=(
            "Inclusion-probability ceiling of the exact-count draw. Defaults to the "
            "doctrine's 0.5 with --dataset-households, 1.0 otherwise."
        ),
    )
    size_bracket = "[{:g}, {:g}]".format(*uk_size_search_bracket())
    parser.add_argument(
        "--selection-initial-lambda",
        type=float,
        default=None,
        help=(
            "Warm-start the informed L0 budget search at this penalty (the "
            "selected_l0_lambda of a previous search on the same pool and "
            "targets, microcosm#1115). The search probes it first and stops "
            "there when the draw is feasible and within tolerance; a stale "
            "value costs probes, not feasibility (a warm and a cold search may "
            "settle on different penalties inside the budget window). Requires "
            "--dataset-households, and must lie in the size search's L0 bracket "
            f"{size_bracket} (microcosm#1301): refused outside it, never clamped."
        ),
    )
    parser.add_argument(
        "--baseline-pi-floor",
        type=float,
        default=None,
        help=(
            "Floor on the inclusion probability the refit's Horvitz-Thompson "
            "baseline divides each selected row's dense weight by (microcosm#355). "
            "Defaults to the doctrine's 0.5 with --dataset-households; 0 is the "
            "untrimmed baseline. Requires --dataset-households."
        ),
    )
    for size_stage, weights, default_note in (
        (
            "selection",
            "the informed L0 size search's pre-gate weights",
            "off by default",
        ),
        (
            "refit",
            "the exact-count refit's weights",
            "with --dataset-households and no refit L2 flag, the doctrine's "
            "chi-square penalty toward uniform weights at λ 0.0216; 0 turns it off",
        ),
    ):
        parser.add_argument(
            f"--{size_stage}-l2-lambda",
            type=float,
            default=None,
            help=(
                f"A chi-square L2 penalty on {weights} toward their anchor "
                f"(microcosm#1124); {default_note}. Candidate-only; requires "
                "--dataset-households."
            ),
        )
        parser.add_argument(
            f"--{size_stage}-l2-anchor",
            choices=UK_SIZE_L2_ANCHORS,
            default=None,
            help=(
                "'initial' (the stage's starting weights; the refit's is the "
                "normalized Horvitz-Thompson baseline) or 'uniform' (their mean)."
            ),
        )
        parser.add_argument(
            f"--{size_stage}-l2-basis", choices=UK_SIZE_L2_BASES, default=None
        )
    parser.add_argument(
        "--no-size-checkpoint",
        action="store_true",
        help=(
            "Do not materialize the dense solve and the informed L0 search as "
            "size_selection_checkpoint.{npz,json} in --out after a "
            "--dataset-households run."
        ),
    )
    parser.add_argument(
        "--epochs", type=int, help="Defaults to the role's doctrine solve length."
    )
    parser.add_argument(
        "--learning-rate", type=float, help="Defaults to the role's learning rate."
    )
    parser.add_argument(
        "--target-weight-rule",
        choices=(
            "uniform",
            "grain_equal",
            "family_equal",
            "loss_family_equal",
            "loss_family_sized",
            *UK_LOCAL_ROW_METADATA_RULES,
        ),
        help="Defaults to the role's doctrine; any other admitted rule is a receipted override.",
    )
    parser.add_argument(
        "--engine-blocks",
        type=int,
        default=1,
        help=(
            "Dense role: engine resolution blocks, 1 (the default) or one per "
            "geographic clone, the spine's K; any other count is refused."
        ),
    )
    parser.add_argument("--source-year", type=int)
    parser.add_argument("--calibration-year", type=int)
    parser.add_argument(
        "--rotated-holdout",
        action="store_true",
        help=(
            "Dense only: run the five-fold rotated local holdout, an opt-in "
            "report-only diagnostic (microcosm#1301). Each fold repeats the "
            "dense solve and, in a sized build, the size search and refit. "
            "Without it the holdout is recorded as not requested and the "
            "release claims no out-of-sample fit."
        ),
    )
    parser.add_argument(
        "--allow-no-household-land",
        action="store_true",
        help=(
            "Dense only: build a population that lacks the area home values' "
            "keyed point (household.main_residence_value_slice_point, which "
            "the WAS stage writes) without the household land leaf, and one "
            "that lacks a column the main-home purchase report reads (the "
            "home's value, or a purchase rate or flag of the property "
            "purchases stage) without that report (microcosm#1521). Without "
            "it the dense line refuses such a population before any node "
            "runs, so no dense build exports without its land columns or its "
            "purchase report unnoticed. A population that carries a leaf's "
            "inputs composes that leaf either way. The request records the "
            "leave."
        ),
    )
    parser.add_argument(
        "--inspection-export",
        action="store_true",
        help=(
            "Candidate-only: export, package and stage the H5 for inspection "
            "even when a structural full-build gate blocks the artifact. The "
            "bundle stays unreleasable and the exit status still reports the "
            "block. Refused with --release-candidate."
        ),
    )
    parser.add_argument(
        "--release-candidate",
        action="store_true",
        help=(
            "Dense role: certify a release candidate. The spine must be "
            "unsampled, at the doctrine's "
            f"{UK_ROWWISE_DENSE_POSTURE.clone_count} geographic clones, built "
            "as a release candidate, with a release's geography binding "
            "(microcosm#931)."
        ),
    )
    parser.add_argument(
        "--review-date",
        type=date.fromisoformat,
        default=date.today(),
        help=(
            "The solve clock (default today): the date target compilation and "
            "the source preflight evaluate reviewed entries on, and the "
            "calibrated gates too unless --gate-review-date is given. A build "
            "that reuses an earlier build's solve repeats its review date, so "
            "a build whose solve a second build will reuse should name it."
        ),
    )
    parser.add_argument(
        "--gate-review-date",
        type=date.fromisoformat,
        default=None,
        help=(
            "Dense only: the calibrated gates' clock, the date they evaluate "
            "their reviewed exclusions on (microcosm#1301); defaults to "
            "--review-date. Never earlier than it, nor later than today. Only "
            "the calibrated gate node and what follows it re-key, so a second "
            "build at a gate-only sign-off reuses the first build's solve."
        ),
    )
    parser.add_argument(
        "--resume-size-checkpoint",
        type=Path,
        help="Import an identity-verified historical size search, skipping its dense solve and search.",
    )
    # The national role's own knobs: the dense refusal table names them and
    # the national dispatch (``national_role``) reads them.
    parser.add_argument(
        "--target-loss-cap",
        type=float,
        help="National role only: receipted override of the seam doctrine's per-target loss cap.",
    )
    parser.add_argument(
        "--allow-unpinned-feed",
        action="store_true",
        help="National role only: allow a Ledger artifact whose feed commit is not the committed Chronicle pin.",
    )
    parser.add_argument(
        "--reference-h5",
        type=Path,
        help=(
            "National role only: the current national build the finished "
            "candidate is compared with (microcosm#1095)."
        ),
    )
    parser.add_argument(
        "--reference-record",
        type=Path,
        help=(
            "National role only: the cut's record of that build "
            "(tools/resolve_uk_reference.py), checked against the file."
        ),
    )
    parser.add_argument(
        "--logbook-prev-row-digest",
        type=sha256_argument,
        help=(
            "Optional current Logbook chain head. If omitted, "
            "POPULACE_LOGBOOK_PREV_ROW_DIGEST is used, then genesis null."
        ),
    )
    parser.add_argument(
        "--graph-store",
        type=Path,
        help=(
            "Persistent shared graph store; default <out>/.graph-store "
            "(<out>/build/.graph-store for the national role). A "
            "build whose solve a second build will reuse should name it, and "
            "--require-solve-reuse requires it."
        ),
    )
    parser.add_argument(
        "--resume", choices=("auto", "require", "forbid"), default="auto"
    )
    parser.add_argument(
        "--require-solve-reuse",
        action="store_true",
        help=(
            "Dense only: before calibrating, require every node the calibrated "
            "gates depend on (the spine, targets, preflight, solve, size stages "
            "and holdout) from --graph-store, and fail with SolveReuseError "
            "naming the missing nodes rather than re-solve (microcosm#1301). "
            "The calibrated gates and export still run. Needs "
            "build 1's store named by --graph-store and an --out that holds no "
            "earlier attempt (no build.json, failure.json or Logbook spool "
            "row), and refuses a gate clock (--gate-review-date, else "
            "--review-date) outside the window of an entry the build depends "
            "on: before an in-line gate-only or degenerate-register sign-off's "
            "approved_on, or after the expiry of one of them or of a measure "
            "exclusion the solve applied. Refused with --resume forbid."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=(
            "The output directory. The national role's is its build folder: "
            "the dataset in artifacts/, build_record.json at the top and "
            "every other file in build/."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the request and print the compiled operation inventory without fitting or writing files.",
    )
    add_staging_arguments(parser, repository=UK_STAGING_REPOSITORY)
    add_staged_dataset_arguments(parser)
    args = parser.parse_args(argv)
    validate_staging_arguments(parser, args)
    if args.input_h5 is None and any(
        (args.input_sidecar, args.input_spine_gates, args.input_sha256)
    ):
        parser.error("Input H5 sidecar/pin options require --input-h5.")
    if args.resume_size_checkpoint and args.input_h5 is None:
        parser.error(
            "Historical size checkpoints bind an input H5; raw builds resume using --graph-store."
        )
    posture = resolve_role_arguments(args)
    if args.staged_dataset_repo_id is None:
        # The release's registry entry names where its bundles are staged; a
        # release with no entry leaves the option unset, which remote
        # staging refuses below.
        try:
            args.staged_dataset_repo_id = spec_for_release(
                posture.release_id
            ).staged_bundle_repo
        except ValueError:
            pass
    validate_staged_dataset_arguments(parser, args)
    return args


_parse_args = parse_args


def _pin(path: Path, expected: str | None = None) -> dict:
    record = file_artifact(path)
    if expected is not None and expected != record["sha256"]:
        raise ValueError(f"Input digest differs from the requested pin: {path}.")
    return {"sha256": record["sha256"], "size_bytes": record["size_bytes"]}


def _input_record(path: Path, pin: dict, *, pinned: bool) -> dict:
    """The rowwise manifest's input record: path, digest, bytes and the pin flag."""
    return {
        "path": str(path.resolve()),
        "sha256": str(pin["sha256"]),
        "bytes": int(pin["size_bytes"]),
        "pin_verified": bool(pinned),
    }


@dataclass(frozen=True)
class PreparedUKFullBuild:
    full: UKFullGraph
    kernels: KernelRegistry
    sources: dict[str, Path]
    bindings: dict
    spine_provenance: ArtifactInput | None = None
    pins: dict | None = None
    inputs: dict | None = None


def _stderr_progress(line: str) -> None:
    """Solver progress (epoch losses), as the rowwise tool prints them."""
    print(line, file=sys.stderr, flush=True)


def _solve_observer(args: argparse.Namespace, telemetry):
    """Readable stderr lines plus the thinned staging rows of every solve.

    The dense solve, the informed size search and the refit share this one
    observer; the size events carry the ``phase`` the stderr line names and
    the staging row records.
    """
    from .solve_progress import uk_solve_progress_callback

    sinks = [uk_solve_progress_callback(_stderr_progress)]
    sinks.append(
        thinned_epochs(emit_calibration_progress, every=staging_epoch_every(args))
    )
    if telemetry is not None:
        sinks.append(
            thinned_epochs(
                telemetry.calibration_progress, every=staging_epoch_every(args)
            )
        )

    def observer(event: dict[str, object]) -> None:
        for sink in sinks:
            sink(event)

    return observer


def _require_gate_kernel_completed(manifest, node_id: str) -> None:
    """Surface a gate battery that recorded an exception instead of a report.

    A GATE kernel preserves a failure inside its receipt rather than raising,
    so the executor completes the node with no artifacts; the driver then met
    the missing artifact as a bare KeyError (first licensed graph build). Name
    the node and the recorded exception instead.
    """

    receipt = dict(manifest.nodes[node_id].receipt or {})
    evidence = receipt.get("evidence")
    if receipt.get("outcome") == "fail" and isinstance(evidence, dict):
        exception_type = evidence.get("exception_type")
        if exception_type:
            raise RuntimeError(
                f"{node_id} failed inside the gate battery: {exception_type}: "
                f"{evidence.get('message')}"
            )


def _read_spine_sidecar(path: Path) -> dict:
    """A bound spine's build sidecar as a JSON object.

    The refusals are ``load_bound_spine_checkpoint``'s, word for word, so a
    sidecar that cannot be read is refused alike whichever reader meets it
    first.
    """
    if not path.is_file():
        raise ValueError(f"input H5 build sidecar absent: {path}")
    try:
        sidecar = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"input H5 build sidecar is invalid JSON: {path}") from exc
    if not isinstance(sidecar, dict):
        raise ValueError(f"input H5 build sidecar must be a JSON object: {path}")
    return sidecar


def _spine_request_arguments(args: argparse.Namespace) -> list[str]:
    """The spine request's command arguments, as the spine build parses them.

    ``--spine-h5`` is an output control of the checkpoint command: where the
    request names none, one under ``--out`` is added. Preparation uses it only
    for path configuration; the full graph writes its own H5.
    """
    raw_arguments = json.loads(args.spine_request.read_text())
    if not isinstance(raw_arguments, list) or not all(
        isinstance(x, str) for x in raw_arguments
    ):
        raise ValueError("The spine request must be a JSON array of command arguments.")
    if "--spine-h5" not in raw_arguments and not any(
        x.startswith("--spine-h5=") for x in raw_arguments
    ):
        raw_arguments += ["--spine-h5", str(args.out / "spine.h5")]
    return raw_arguments


def _spine_rung_token(args: argparse.Namespace) -> str:
    """The rung token a dense attempt's build id carries: its spine's.

    The id is minted before preparation reads the spine, so the rung is read
    ahead, unauthenticated and for the label only: off the bound spine's build
    sidecar (``--input-h5``) or the spine request's ``--sample-fraction``.
    Where this early read cannot place the spine, the label is f100, and
    preparation then reports the real error; it also refuses an attempt whose
    label is not its bound spine's rung (microcosm#931).
    """
    fraction: object = 1.0
    try:
        if args.input_h5 is not None:
            sidecar = _read_spine_sidecar(
                Path(args.input_sidecar or args.input_h5.with_suffix(".build.json"))
            )
            sampling = sidecar.get("sampling") or {}
            if isinstance(sampling, Mapping):
                fraction = float(sampling.get("fraction", 1.0))
        elif args.spine_request is not None:
            from .spine_build import parse_uk_spine_args

            # The spine's own parser, quietly: a request it refuses exits
            # through argparse, and preparation reports that refusal.
            with contextlib.redirect_stderr(io.StringIO()):
                fraction = float(
                    parse_uk_spine_args(_spine_request_arguments(args)).sample_fraction
                )
    except (
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        SystemExit,
    ):
        fraction = 1.0
    return UK_SAMPLE_RUNG_TOKENS.get(fraction, UK_SAMPLE_RUNG_TOKENS[1.0])


def _spine_sampling(fraction: float, seed: object) -> dict[str, object]:
    """A spine's sampling as the dense build binds it: its rung, and the seed
    it drew with (none at f100, where the root draws nothing).

    A fraction that is not a scale-ladder rung is refused here, before the
    run records it, naming the rungs only (microcosm#931).
    """
    fraction = float(fraction)
    if fraction not in UK_SAMPLE_RUNG_TOKENS:
        raise ValueError(
            "The spine's sampling fraction is not a scale-ladder rung (one of "
            + ", ".join(sorted(UK_SAMPLE_RUNG_TOKENS.values()))
            + "): the dense line's rung is its spine's (microcosm#931)."
        )
    sampled = fraction != 1.0
    return {
        "fraction": fraction,
        "seed": int(seed) if sampled and seed is not None else None,
        "sampled": sampled,
        "rung_token": UK_SAMPLE_RUNG_TOKENS[fraction],
    }


def _bound_spine_binding(sidecar: Mapping[str, object]) -> dict[str, object]:
    """What a bound spine's authenticated sidecar binds the dense build to.

    Its geographic clone count K (one where a sidecar predates the record, and
    held to the frame's by the checkpoint authentication), its sampling (its
    root's receipt, none at f100), its release posture and its geography block
    with K beside it (microcosm#931).
    """
    clones = int(sidecar.get("geographic_clone_count", 1))
    sampling = sidecar.get("sampling") or {}
    # A pooled spine records its FRS years; one without the record pooled the
    # anchor alone (microcosm#1765).
    recorded_years = sidecar.get("frs_vintages")
    frs_vintages = (
        [str(vintage) for vintage in recorded_years]
        if isinstance(recorded_years, list)
        else [uk_frs_anchor_vintage()]
    )
    return {
        "geographic_clone_count": clones,
        "frs_vintages": frs_vintages,
        "sampling": _spine_sampling(
            sampling.get("fraction", 1.0), sampling.get("seed")
        ),
        "release_posture": sidecar.get("release_posture"),
        "geography": {
            **dict(sidecar.get("geography") or {}),
            "geographic_clone_count": clones,
        },
    }


def _early_spine_binding(args: argparse.Namespace) -> dict[str, object] | None:
    """What ``--input-h5``'s build record binds, read before the run starts.

    For the run's resource plan only: its survey years, copies and sample.
    A calibration from ``--spine-request`` builds its own households, and a
    record that cannot be read here gives ``None``; the build goes on, and
    :func:`~microcosm.build.uk_runtime.calibration_run.load_bound_spine_checkpoint`
    refuses such a record later, as before.
    """
    if getattr(args, "input_h5", None) is None:
        return None
    try:
        return _bound_spine_binding(
            _read_spine_sidecar(
                Path(args.input_sidecar or args.input_h5.with_suffix(".build.json"))
            )
        )
    except (
        AttributeError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
    ):
        return None


def _calibration_resource_plan(
    args: argparse.Namespace, budget: host_resources.ResourceBudget
) -> dict[str, object]:
    """The resource plan the calibration's first telemetry event carries.

    With ``--input-h5``, the survey years and copies its spine's record
    names, which the per-stage cost model keeps builds apart by, and the
    sample of a sampled spine; a record read early that names none it can
    take plans neither. A calibration resumed from a stored size search
    (``--resume-size-checkpoint``) skips the dense solve and the search, so
    its figures are not a whole build's: it plans no recipe, and the cost
    model's readings skip it for that.
    """
    binding = _early_spine_binding(args)
    recipe: HouseholdRecipe | None = None
    sample: SampleSize | None = None
    if binding is not None:
        if getattr(args, "resume_size_checkpoint", None) is None:
            try:
                recipe = HouseholdRecipe(
                    survey_years=len(binding["frs_vintages"]),
                    household_copies=binding["geographic_clone_count"],
                )
            except ValueError:
                recipe = None
        fraction = binding["sampling"]["fraction"]
        if fraction < 1:
            sample = SampleSize(fraction)
    return resource_plan(budget, options=args, sample=sample, household_recipe=recipe)


def _requested_spine_binding(
    raw: argparse.Namespace, geography: Mapping[str, object] | None
) -> dict[str, object]:
    """What a spine request binds the dense build to: the request's
    ``--n-clones``, ``--sample-fraction`` and ``--sample-seed``, the release
    posture the spine build's sidecar writer gives the same request, and the
    ``geography`` block its preparation composed, through the helper the
    sidecar writer calls (``country_adapter.uk_spine_geography_binding``),
    with K beside it (microcosm#931). The in-graph spine writes no sidecar,
    so its preparation's block stands in for one: a spine whose roster runs
    no area draw composes none, and its binding carries K alone."""
    clones = int(raw.n_clones)
    years = getattr(raw, "frs_years", None)
    return {
        "geographic_clone_count": clones,
        "frs_vintages": list(
            uk_frs_pool(parse_frs_years(years) if years else None).vintages
        ),
        "sampling": _spine_sampling(raw.sample_fraction, raw.sample_seed),
        "release_posture": (
            "non_release_smoke"
            if raw.smoke
            else "release_candidate"
            if raw.release_candidate
            else "development"
        ),
        "geography": {**dict(geography or {}), "geographic_clone_count": clones},
    }


def _without_spine_option(arguments: list[str], flag: str) -> list[str]:
    """A spine request's arguments without ``flag`` and its value."""
    kept: list[str] = []
    skip = False
    for item in arguments:
        if skip:
            skip = False
        elif item == flag:
            skip = True
        elif not item.startswith(f"{flag}="):
            kept.append(item)
    return kept


def _bind_spine_arguments(
    args: argparse.Namespace,
    binding: Mapping[str, object],
    *,
    requested: bool = False,
) -> None:
    """Make the run's clone count and sampling the bound spine's (microcosm#931).

    The dense line takes K, the sampling rung and its seed from the spine it
    binds, so the recorded run parameters, the identity digest, the size
    checkpoint's identity and the Logbook rung are the spine's. An explicit
    ``--n-clones`` is an assertion of the spine's K: one that differs is
    refused, naming both K, and on a spine request (``requested``) pointing
    at the request's own ``--n-clones``. ``--engine-blocks`` must be one or
    the spine's K, and is refused otherwise, naming K.
    """
    clones = int(binding["geographic_clone_count"])
    explicit = getattr(args, "_explicit_arguments", frozenset())
    if "n_clones" in explicit and args.n_clones != clones:
        if requested:
            raise ValueError(
                f"--n-clones {args.n_clones} differs from the spine request's "
                f"--n-clones K = {clones}: the dense line takes K from its "
                "spine; set the clone count in the spine request (microcosm#931)."
            )
        raise ValueError(
            f"--n-clones {args.n_clones} differs from the bound spine's "
            f"geographic clone count K = {clones}: the dense line takes K "
            "from its spine (microcosm#931)."
        )
    if args.engine_blocks not in {1, clones}:
        raise ValueError(
            "--engine-blocks is neither one nor the spine's geographic clone "
            f"count K = {clones}: the engine resolves the pool in one block or "
            "one block per clone (microcosm#931)."
        )
    sampling = binding["sampling"]
    args.n_clones = clones
    args.sample_fraction = float(sampling["fraction"])
    if sampling["seed"] is not None:
        args.sample_seed = int(sampling["seed"])


def _bound_spine_release_supports(
    args: argparse.Namespace,
) -> dict[str, bytes] | None:
    """The conditioned supports a release candidate on a bound spine is held
    to, by system, or ``None`` for any other build (microcosm#931).

    A bound spine's sidecar names the definition its areas were drawn under
    by its SHA-256, which the build recomputes from the conditioned supports
    (``country_adapter.uk_spine_definition_failures``). So a release
    candidate on ``--input-h5`` requires the three ``--spine-support-*``
    flags (``spine_build.SPINE_SUPPORT_FLAGS``), each a file sources.yaml's
    conditioned register holds
    (``spine_build.registered_atomic_support_payloads``). A spine request's
    preparation composes the definition from its own supports, and a build
    that is not a release candidate reads nothing from them, so the flags are
    refused on both. The refusals name flags only, and come before any input
    is pinned.
    """
    from .spine_build import (
        SPINE_SUPPORT_FLAGS,
        _atomic_support_argument,
        registered_atomic_support_payloads,
    )

    paths = {
        system: getattr(args, _atomic_support_argument(flag), None)
        for system, flag in SPINE_SUPPORT_FLAGS.items()
    }
    if not (args.release_candidate and args.input_h5 is not None):
        given = [
            flag
            for system, flag in SPINE_SUPPORT_FLAGS.items()
            if paths[system] is not None
        ]
        if given:
            raise ValueError(
                f"{', '.join(given)}: only a release candidate on a bound spine "
                "(--input-h5 with --release-candidate) reads the conditioned "
                "supports, to recompute that spine's area definition "
                "(microcosm#931)."
            )
        return None
    missing = [
        flag for system, flag in SPINE_SUPPORT_FLAGS.items() if paths[system] is None
    ]
    if missing:
        raise ValueError(
            f"--release-candidate on a bound spine requires {', '.join(missing)}: "
            "the conditioned atomic-area supports its areas were drawn on, from "
            "which the build recomputes its area definition (microcosm#931)."
        )
    return registered_atomic_support_payloads(paths, flags=SPINE_SUPPORT_FLAGS)


def _require_bound_spine_local_support(
    frame,
    *,
    local_rows: bool,
    sample_fraction: float,
    geography_levels: tuple[str, ...] | None,
    households_only: bool,
) -> dict[str, object] | None:
    """The early support check on a bound spine's frame (microcosm#1815).

    A full-sample build with local target rows counts, from the spine's
    stored household columns, the households that support each active local
    cell whose support is a plain fact of the frame (council tax bands and
    tenures by local authority, household counts by area), and refuses a
    cell without any (``local_support_preflight``). The dense problem
    refuses the same rows, but after the target surface is compiled and the
    engine has computed the measures. Returns what was checked, or ``None``
    where nothing is: a role without local rows, a build whose levels and
    families hold no such cell, and a spine below the full sample, whose
    unreachable cells the dense problem drops and receipts.
    """

    from .local_support_preflight import (
        require_uk_spine_supports_plain_fact_cells,
        uk_build_plain_fact_scope,
    )

    if not local_rows or sample_fraction != 1.0:
        return None
    grains, metrics = uk_build_plain_fact_scope(
        geography_levels, households_only=households_only
    )
    if not grains:
        return None
    return require_uk_spine_supports_plain_fact_cells(
        frame.table("household"), grains=grains, metrics=metrics
    )


def local_household_base_paths(
    out: Path, *, posture: UKRowwisePosture, vintage: str
) -> tuple[Path, Path]:
    """Where a local-area build under ``out`` writes its calibration part
    file (``<dataset stem>.calibration.check_results.json``) and where its
    preparation saves stage ``calibration.household_base``
    (``.check_runs/calibration.household_base.json``)."""

    files = build_files_directory(out, posture=posture)
    stem = posture.dataset_filename(vintage).removesuffix(".h5")
    return (
        files / f"{stem}.calibration.check_results.json",
        files / ".check_runs" / "calibration.household_base.json",
    )


def local_part_results_path(
    out: Path, *, posture: UKRowwisePosture, vintage: str, part: str
) -> Path:
    """Where a local-area build under ``out`` writes ``part``'s part file:
    ``<dataset stem>.<part>.check_results.json``, beside the dataset."""

    files = build_files_directory(out, posture=posture)
    stem = posture.dataset_filename(vintage).removesuffix(".h5")
    return files / f"{stem}.{part}.check_results.json"


def _node_saved_stages(
    manifest, store: ContentStore, node: str, step: str
) -> list[tuple[str, bytes]]:
    """Each stage a full check node ran, with the bytes its own check run
    saved it as (``check_results_<part>``), in declared order."""

    from .full_gates import uk_full_gate_manifest
    from .graph_terminal import check_results_artifact, full_gate_step_stages

    return [
        (
            stage,
            _payload(
                manifest, store, node, check_results_artifact(stage.split(".", 1)[0])
            ),
        )
        for stage in full_gate_step_stages(uk_full_gate_manifest(), step)
    ]


def _local_part_settings(
    args: argparse.Namespace, gate_document: Mapping[str, Any], part: str
) -> dict[str, Any]:
    """The settings every run of the local-area build's ``part`` states: the
    release-candidate setting, sampling and target selection ``gate_document``
    records, and whether the household base came from a file."""

    from microcosm.build.gate_battery import ReducedBuild

    from .full_gates import uk_full_build_part_conditions

    fraction = float(gate_document["sample_fraction"])
    return {
        "release_candidate": bool(gate_document["release_candidate"]),
        "reduced_build": (
            ReducedBuild(sample_fraction=fraction) if fraction < 1.0 else None
        ),
        "synthetic_smoke": False,
        "conditions": uk_full_build_part_conditions(
            part,
            gate_document["selection_receipt"],
            household_base_from_file=args.input_h5 is not None,
        ),
    }


def _recorded_preflight_stages(
    args: argparse.Namespace,
    *,
    posture: UKRowwisePosture,
    preflight_report: bytes,
) -> list[tuple[str, bytes]]:
    """The source preflight's stages, saved from the outcomes its report
    holds, in declared order.

    The preflight node evaluates its stage outside any check run, so its key,
    which the dense solve's holds, has none of the check runner's code; the
    build records the outcomes after the graph instead (2.1 · 2).
    """

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import part_manifest

    from ..graph_check_runs import saved_stage_from_outcomes
    from .graph_terminal import decode_full_gate_report

    document = json.loads(preflight_report)
    reports, _ = decode_full_gate_report(document)
    declared = load_country_spec("uk").gates
    saved: list[tuple[str, bytes]] = []
    for report in reports:
        part = report.phase.split(".", 1)[0]
        saved.append(
            (
                report.phase,
                saved_stage_from_outcomes(
                    part_manifest(declared, part),
                    part,
                    report.phase,
                    report.outcomes,
                    release_id=posture.release_id,
                    **_local_part_settings(args, document, part),
                ),
            )
        )
    return saved


def _finish_local_parts(
    args: argparse.Namespace,
    *,
    posture: UKRowwisePosture,
    vintage: str,
    household_base_save_path: Path,
    node_stages: Sequence[tuple[str, bytes]],
    gate_document: Mapping[str, Any],
) -> dict[str, Path]:
    """Finish the local-area build's parts with the stages its runs saved,
    and write each part file under ``args.out``.

    ``calibration`` carries the household-base stage the preparation saved
    (``household_base_save_path``); each stage of ``node_stages``, the bytes
    the calibrated check node or the source preflight's recording
    (:func:`_recorded_preflight_stages`) saved it as, goes to its part in run
    order. Every part is finished in a run that enforces, in the settings
    every run of it states (:func:`_local_part_settings`): a stage saved in
    other settings is recorded as missing evidence. A blocking stage stops its part, which the
    part file records; the build's export decision stays the gate report's
    (``full_gates.classify_full_gate_outcomes``), so this never raises for
    it.

    Returns:
        Each finished part's file, by part, in run order.
    """

    from microcosm.build.check_run import StageBlockedError
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import part_manifest

    from ..graph_check_runs import finish_part
    from .household_base_checks import HOUSEHOLD_BASE_PART, HOUSEHOLD_BASE_STAGE

    carried: dict[str, list[tuple[str, bytes | Path]]] = {
        HOUSEHOLD_BASE_PART: [(HOUSEHOLD_BASE_STAGE, household_base_save_path)]
    }
    for stage_name, saved in node_stages:
        carried.setdefault(stage_name.split(".", 1)[0], []).append((stage_name, saved))
    declared = load_country_spec("uk").gates
    written: dict[str, Path] = {}
    for part, stages in carried.items():
        results_path = local_part_results_path(
            args.out, posture=posture, vintage=vintage, part=part
        )
        try:
            finish_part(
                part_manifest(declared, part),
                part,
                release_id=posture.release_id,
                results_path=results_path,
                carried=stages,
                **_local_part_settings(args, gate_document, part),
            )
        except StageBlockedError:
            pass
        written[part] = results_path
    return written


def _run_local_household_base_stage(
    args: argparse.Namespace,
    frame,
    sidecar: Mapping[str, object],
    *,
    spine_check_results: Mapping[str, object] | None,
    spine_binding: Mapping[str, object],
    release_supports: Mapping[str, bytes] | None,
    posture: UKRowwisePosture,
    vintage: str,
    household_base_from_file: bool,
) -> tuple[StageResult, Path]:
    """Run stage ``calibration.household_base`` for a local-area build.

    On a household base read from a file (``--input-h5``) ``frame`` and
    ``sidecar`` are its own, authenticated, and ``spine_check_results`` its
    household-base part file; on a spine request ``frame`` and
    ``spine_check_results`` are ``None`` and ``sidecar`` holds the
    ``stages`` and ``operations`` of the spine the request composes.

    The run states the build's release-candidate setting, a reduction when
    the household base is sampled (its sampling rung below 1), and the
    conditions every run of the build's calibration part states
    (:func:`~microcosm.build.uk_runtime.full_gates.uk_full_build_part_conditions`):
    the national build's entries do not apply, and the checks of a
    household-base file apply only to one. On a release candidate, entry
    ``uk_local_household_base_release_candidate`` holds ``spine_binding``
    to the doctrine's clone count and FRS years (microcosm#931,
    microcosm#1765), and a household-base file also to this checkout's
    package and to the definition ``release_supports`` compose. Nothing
    finishes the part yet: a block stops the build with the part file
    written; otherwise the stage is saved.
    """

    from microcosm.build.gate_battery import ReducedBuild

    from .full_gates import uk_full_build_part_conditions
    from .household_base_checks import household_base_evidence

    sample_fraction = float(spine_binding["sampling"]["fraction"])
    evidence = household_base_evidence(
        frame,
        sidecar=sidecar,
        spine_check_results=spine_check_results,
        role="dense",
        review_date=None,
        local_release_candidate=bool(args.release_candidate),
        spine_binding=spine_binding,
        doctrine_clone_count=int(posture.clone_count),
        doctrine_frs_vintages=posture.frs_vintages,
        conditioned_supports=release_supports,
        from_file=household_base_from_file,
    )
    return _run_household_base_stage(
        args,
        evidence,
        release_id=posture.release_id,
        paths=lambda out: local_household_base_paths(
            out, posture=posture, vintage=vintage
        ),
        release_candidate=bool(args.release_candidate),
        reduced_build=(
            ReducedBuild(sample_fraction=sample_fraction)
            if sample_fraction < 1.0
            else None
        ),
        conditions=uk_full_build_part_conditions(
            "calibration", household_base_from_file=household_base_from_file
        ),
    )


def prepare_full_build(
    args: argparse.Namespace, *, telemetry=None, attempt: dict | None = None
) -> PreparedUKFullBuild:
    from .calibration_run import (
        load_bound_spine_checkpoint,
        load_household_base_check_results,
    )
    from .graph import uk_spine_endpoint
    from .hmrc_uprating import assert_installed_engine_is_pinned
    from .spine_build import (
        _rules_engine,
        _rules_engine_provenance,
        parse_uk_spine_args,
        prepare_uk_spine_execution,
    )

    # The engine freeze, before any input is read (microcosm#1095).
    assert_installed_engine_is_pinned()
    posture = posture_of(args)
    # The supports a release candidate on a bound spine recomputes its area
    # definition from, held to the register before any input is pinned
    # (microcosm#931); None for any other build.
    release_supports = _bound_spine_release_supports(args)
    release = load_uk_frs_release()
    pins = {"ladder": _pin(args.ladder, args.ladder_sha256)}
    inputs = {
        "ladder": _input_record(
            args.ladder, pins["ladder"], pinned=args.ladder_sha256 is not None
        )
    }
    sources = {"uk_ladder": args.ladder, "uk_ledger_facts": args.ledger_facts}
    provenance = None
    bound_frame = None
    if args.input_h5 is not None:
        pins["dataset"] = _pin(args.input_h5, args.input_sha256)
        inputs["dataset"] = _input_record(
            args.input_h5, pins["dataset"], pinned=args.input_sha256 is not None
        )
        frame, _ = load_uk_national_frame(args.input_h5)
        bound_frame = frame
        sidecar_path = args.input_sidecar or args.input_h5.with_suffix(".build.json")
        gates_path = args.input_spine_gates or args.input_h5.with_suffix(
            ".spine_gates.json"
        )
        sidecar = load_bound_spine_checkpoint(
            sidecar_path,
            frame,
            gate_report_path=gates_path,
            input_sha256=pins["dataset"]["sha256"],
        )
        # The checkpoint authentication held the sidecar's clone count to the
        # frame's, so either is the spine's K.
        spine_binding = _bound_spine_binding(sidecar)
        # The household base's checks, on the authenticated sidecar the build
        # binds, before any graph is composed or engine work done: under the
        # settings the local-area build's calibration part runs with, its
        # release-candidate setting and its spine's sampling rung. On a
        # release candidate they hold the base to a release's (microcosm#931).
        _run_local_household_base_stage(
            args,
            frame,
            sidecar,
            spine_check_results=load_household_base_check_results(
                Path(sidecar_path), sidecar
            ),
            spine_binding=spine_binding,
            release_supports=release_supports,
            posture=posture,
            vintage=str(release.vintage),
            household_base_from_file=True,
        )
        spine = bound_spine_graph(frame)
        endpoint = "uk.full.spine_checkpoint"
        time_period = str(frame.metadata["time_period"])
        stages = tuple(sidecar["stages"])
        _rules_engine()  # the uk extra must be installed; the identity is provenance
        engine_identity = hashlib.sha256(
            canonical_json(_rules_engine_provenance())
        ).hexdigest()
        kernels = KernelRegistry()
        sources.update(
            uk_spine=args.input_h5,
            uk_spine_evidence=sidecar_path,
            uk_spine_gates=gates_path,
        )
        provenance = ArtifactInput(
            "spine_provenance", endpoint, "spine_provenance", SPINE_PROVENANCE_TYPE
        )
    else:
        raw_arguments = _spine_request_arguments(args)
        # A dry run over candidate clone counts plans each one as the spine
        # request's own K (microcosm#931).
        candidate = getattr(args, "_candidate_clone_count", None)
        if candidate is not None:
            raw_arguments = [
                *_without_spine_option(raw_arguments, "--n-clones"),
                "--n-clones",
                str(int(candidate)),
            ]
        raw = parse_uk_spine_args(raw_arguments)
        if args.release_candidate:
            raw.release_candidate = True
        prepared = prepare_uk_spine_execution(raw)
        request_stages, request_operations = stage_roster(prepared.stages)
        spine, kernels = prepared.graph, prepared.kernels
        sources.update(prepared.sources)
        endpoint = uk_spine_endpoint(spine).population
        time_period = prepared.frs_release.time_period
        spine_binding = _requested_spine_binding(raw, prepared.geography)
        stages = prepared.stage_names
        engine_identity = prepared.engine_identity
        inputs["dataset"] = {
            "path": None,
            "sha256": None,
            "bytes": None,
            "pin_verified": False,
            "spine_request": str(args.spine_request.resolve()),
        }
    # The attempt's build id was minted with the spine's rung, read ahead of
    # this; one that is not the bound spine's is refused, naming both rung
    # tokens (microcosm#931).
    labelled = getattr(args, "_build_id_rung", None)
    rung = spine_binding["sampling"]["rung_token"]
    if labelled is not None and labelled != rung:
        raise ValueError(
            f"The attempt's build id carries rung {labelled}, but the spine it "
            f"binds is at rung {rung}: a dense build id takes its spine's rung "
            "(microcosm#931)."
        )
    # The spine's clone count, sampling and geography binding are the build's
    # (microcosm#931): they enter the recorded run parameters, and so the
    # identity digest, before anything records them.
    _bind_spine_arguments(args, spine_binding, requested=args.input_h5 is None)
    stage(
        telemetry,
        "input_pinning",
        "completed",
        dataset_sha256=inputs["dataset"]["sha256"],
        ladder_sha256=pins["ladder"]["sha256"],
    )
    config = UKFullBuildConfig(
        calibration_year=args.calibration_year or release.calibration_year,
        time_period=time_period,
        source_year=args.source_year
        if args.source_year is not None
        else int(time_period),
        geography_levels=args.target_geographies,
        target_families=("census_households/constituency",)
        if args.households_only
        else None,
        n_clones=int(spine_binding["geographic_clone_count"]),
        source_sample_fraction=float(spine_binding["sampling"]["fraction"]),
        seed=args.seed,
        engine_blocks=args.engine_blocks,
        calibration=UKGraphCalibrationConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            seed=args.seed,
            dataset_households=args.dataset_households,
            selection_seed=args.selection_seed,
            selection_pi_hi=args.selection_pi_hi,
            selection_initial_lambda=args.selection_initial_lambda,
            # microcosm#1301: the doctrine's L0 floor, which the warm start
            # above is checked against; it has no command-line setting.
            selection_l0_search_floor=UK_LOCAL_L0_SEARCH_FLOOR,
            baseline_pi_floor=args.baseline_pi_floor,
            target_weight_rule=args.target_weight_rule,
            selection_l2=cli_size_l2(args, "selection"),
            refit_l2=cli_size_l2(args, "refit"),
        ),
    )
    args._calibration_year = int(config.calibration_year)
    if attempt is not None:
        state = attempt["state"]
        attempt["code_pin"] = git_code_pin(REPOSITORY)
        state.input_pins_digest = role_pins_digest(pins)
        append_phase(state, "configured")
        append_phase(state, "inputs_pinned")
        state.identity_digest = candidate_identity_digest(
            pins=pins, args=args, source_year=config.source_year
        )
    # The spine's rung (its sidecar's sampling, or the request's
    # --sample-fraction): the dense line samples nothing more (microcosm#931).
    if args.release_candidate and config.effective_sample_fraction != 1.0:
        raise ValueError(
            "Sampled builds cannot request release-candidate certification."
        )
    # A spine request's household-base checks, on the spine it composes,
    # before any graph is composed around it: its roster assigns areas, and a
    # release candidate's binding is the doctrine's K and FRS years
    # (microcosm#1765), a release-candidate spine and a release's areas
    # (microcosm#931). A household base read from a file ran them when it was
    # authenticated.
    if args.input_h5 is None:
        _run_local_household_base_stage(
            args,
            None,
            {
                "stages": list(request_stages),
                "operations": {
                    name: list(kinds) for name, kinds in request_operations.items()
                },
            },
            spine_check_results=None,
            spine_binding=spine_binding,
            release_supports=release_supports,
            posture=posture,
            vintage=str(release.vintage),
            household_base_from_file=False,
        )
    feed = load_uk_chronicle_feed()
    for supplied, committed in (
        (args.ledger_facts_sha256, feed.facts_sha256),
        (args.ledger_manifest_sha256, feed.manifest_sha256),
    ):
        if supplied is not None and supplied != committed:
            raise ValueError(
                "Requested Chronicle pin differs from the committed full-build feed."
            )
    # The early support check, after the refusals that read no frame and
    # before any graph is composed or any engine runs (microcosm#1815).
    if bound_frame is not None:
        _require_bound_spine_local_support(
            bound_frame,
            local_rows=posture.local_rows,
            sample_fraction=config.effective_sample_fraction,
            geography_levels=config.geography_levels,
            households_only=bool(args.households_only),
        )
    optional = []
    for name, path in (
        ("uk_measure_exclusions", args.measure_exclusions),
        ("uk_frozen_register", args.register_json),
    ):
        if path is not None:
            sources[name] = path
            optional.append(name)
    for name, path in (
        ("uk_input_mass_reference", args.input_mass_reference),
        # The reference build's surface (microcosm#1095): the export-surface
        # and input-coverage gates read it, and are evidence_absent without.
        ("uk_reference_surface", getattr(args, "reference_surface", None)),
    ):
        if path is None:
            continue
        sources[name] = path
        spine = replace(
            spine,
            sources=(*spine.sources, SourceRef(name, "raw-bytes-v1")),
        )
    checkpoint_identity = (
        None
        if args.resume_size_checkpoint is None
        else uk_size_checkpoint_identity(
            args, pins=pins, source_year=config.source_year
        )
    )
    full = uk_full_graph(
        config,
        spine=spine,
        spine_population=endpoint,
        optional_target_sources=tuple(optional),
        review_date=args.review_date.isoformat(),
        checkpoint_identity=checkpoint_identity,
    )
    if args.resume_size_checkpoint:
        from .size_checkpoint import (
            SIZE_CHECKPOINT_ARRAYS_FILENAME,
            SIZE_CHECKPOINT_MANIFEST_FILENAME,
        )

        sources["uk_size_checkpoint_manifest"] = (
            args.resume_size_checkpoint / SIZE_CHECKPOINT_MANIFEST_FILENAME
        )
        sources["uk_size_checkpoint_arrays"] = (
            args.resume_size_checkpoint / SIZE_CHECKPOINT_ARRAYS_FILENAME
        )
    graph = append_uk_full_gate_nodes(
        full.graph,
        calibration=full.calibration,
        spine_stage_names=stages,
        engine_identity=engine_identity,
        review_date=args.review_date,
        gate_review_date=getattr(args, "gate_review_date", None),
        sample_fraction=config.effective_sample_fraction,
        release_candidate=args.release_candidate,
        spine_provenance=provenance,
        skip_holdout=args.skip_holdout,
    )
    # The household land leaf (microcosm#1521): after the solve and its
    # gates, before the export, so the export carries its column and the
    # leaf is no ancestor of the calibrated gates. It refuses here, before
    # any node runs, a population without the area home values' keyed point
    # (unless the request allows a build without it) and what else it can
    # refuse from its inputs alone.
    allow_no_household_land = bool(getattr(args, "allow_no_household_land", False))
    graph = add_uk_household_land_leaf(
        graph, population=full.population, required=not allow_no_household_land
    )
    # The main-home purchase report (microcosm#1521, workstream 6), beside
    # the land leaf and under the same rules: after the solve and its gates,
    # and refused here where the population lacks a column it reads, unless
    # the same leave allows a build without it. It writes no column; its
    # receipts checks charge at this engine's main-home SDLT schedule, and
    # its check of the first purchase share at the calibration year's, the
    # one the solve's SDLT target is charged at.
    graph = add_uk_purchase_report_leaf(
        graph,
        population=full.population,
        engine_identity=engine_identity,
        calibration_year=int(config.calibration_year),
        required=not allow_no_household_land,
    )
    bindings = {
        "schema": "microcosm.uk.full-build-request.v1",
        "release_role": posture.role,
        "configuration": asdict(config),
        "target_scope": "all"
        if config.geography_levels is None
        else list(config.geography_levels),
        # Both clocks (microcosm#1301): the solve's, and the calibrated
        # gates' (the solve's unless --gate-review-date moved it).
        "review_date": args.review_date.isoformat(),
        "gate_review_date": _gate_review_date(args).isoformat(),
        "engine_identity": engine_identity,
        "release_candidate": args.release_candidate,
        "skip_holdout": args.skip_holdout,
        # Recorded only when on, so a default request (and the export node's
        # key) is unchanged.
        **(
            {"inspection_export": True}
            if getattr(args, "inspection_export", False)
            else {}
        ),
        "targets": {
            "chronicle": {
                "facts_sha256": feed.facts_sha256,
                "manifest_sha256": feed.manifest_sha256,
            },
            "paired_ladder_sha256": pins["ladder"]["sha256"],
        },
        # The spine the build binds and its geography binding (microcosm#931):
        # the rowwise manifest reads its sampling and areas from here.
        "spine": {
            **{
                key: spine_binding[key]
                for key in ("geographic_clone_count", "sampling", "release_posture")
            },
            # A pooled spine's FRS years (microcosm#1765); a one-year
            # binding is as before.
            **(
                {"frs_vintages": list(spine_binding["frs_vintages"])}
                if len(spine_binding["frs_vintages"]) > 1
                else {}
            ),
        },
        "geography": dict(spine_binding["geography"]),
    }
    if allow_no_household_land:
        # Only a request that allows a build without the household land leaf
        # records it, so every other request keeps its bindings and the
        # export's key (microcosm#1521).
        bindings["allow_no_household_land"] = True
    graph = add_uk_export_preparation(
        graph,
        population=full.population,
        bindings=bindings,
        solve_year=int(config.calibration_year),
        artifact_inputs=(
            ArtifactInput(
                "full_gates",
                "uk.full.gates.calibrated",
                "gate_report",
                FULL_GATE_REPORT_TYPE,
            ),
        ),
    )
    if getattr(args, "inspection_export", False):
        graph = use_inspection_export(graph)
        register_uk_inspection_export_kernel(kernels)
    register_uk_full_kernels(
        kernels,
        progress_callback=None if args.dry_run else _solve_observer(args, telemetry),
    )
    # The gate batteries take the coverage engine, as the release-cut producer
    # hands them (uk_runtime.release_cut_certifier): its variables() enumerates
    # the loadable inputs the coverage manifest is checked against, whereas the
    # spine adapter's enumerates the frame's non-computed columns (found by the
    # first licensed graph build: sixteen live inputs reported as drift).
    from .release_input_coverage import PolicyEngineUKCoverageEngine

    register_uk_full_gate_kernels(
        kernels,
        coverage_engine=PolicyEngineUKCoverageEngine(),
        engine_identity=engine_identity,
    )
    register_uk_terminal_kernels(kernels)
    register_uk_household_land_kernel(kernels)
    register_uk_purchase_report_kernel(kernels)
    full = replace(full, graph=graph)
    compile_graph(graph)
    return PreparedUKFullBuild(
        full, kernels, sources, bindings, provenance, pins, inputs
    )


def _through(graph: Graph, endpoint: str) -> Graph:
    """Execute an actual ancestor-closed checkpoint of the one declared graph."""
    compiled = compile_graph(graph)
    needed, pending = {endpoint}, [endpoint]
    while pending:
        for parent in compiled.predecessors[pending.pop()]:
            if parent not in needed:
                needed.add(parent)
                pending.append(parent)
    return replace(
        graph, nodes=tuple(node for node in graph.nodes if node.id in needed)
    )


def _gate_review_date(args: argparse.Namespace) -> date:
    """The calibrated gates' clock: ``--gate-review-date``, else the solve's."""
    gate_clock = getattr(args, "gate_review_date", None)
    return args.review_date if gate_clock is None else gate_clock


#: The node the solve sub-graph ends before: its strict ancestors are the
#: solve, and it and its descendants are what a gate-only sign-off re-runs.
_SOLVE_BOUNDARY = "uk.full.gates.calibrated"


def _solve_subgraph(graph: Graph) -> Graph:
    """The solve: every strict ancestor of the calibrated gates (microcosm#1301).

    The spine, the target surface, the source preflight, the dense solve,
    the size search, draw and refit, the installed population and the
    holdout: everything a second build at a gate-only sign-off must find in
    the graph store rather than compute.
    """
    through = _through(graph, _SOLVE_BOUNDARY)
    return replace(
        through,
        nodes=tuple(node for node in through.nodes if node.id != _SOLVE_BOUNDARY),
    )


class SolveReuseError(RuntimeError):
    """``--require-solve-reuse`` found the solve absent from the graph store."""


def _solve_reuse_failure(miss: StoreMiss) -> SolveReuseError:
    return SolveReuseError(
        "--require-solve-reuse: the graph store does not hold the solve this "
        f"build would reuse ({miss}). A solve is reused only when everything "
        "that keys it matches the earlier build: the solve code at this "
        "commit; --review-date, --release-candidate, the size, seed, epoch "
        "and --selection-initial-lambda arguments and --engine-blocks; every "
        "packaged UK resource but the gate-only registers "
        f"({', '.join(sorted(UK_GATE_ONLY_RESOURCES))}) and the stock "
        f"cells' land side ({', '.join(sorted(UK_POST_SOLVE_RESOURCES))}); the virtual "
        "environment and platform; and --graph-store."
    )


def _run_solve_phase(compiled, *, required: bool, **kwargs):
    """Run a phase of the solve, as a cache replay when reuse is required."""
    if not required:
        return _run_graph_with_progress(compiled, **kwargs)
    try:
        return _run_graph_with_progress(compiled, **{**kwargs, "resume": "require"})
    except StoreMiss as miss:
        raise _solve_reuse_failure(miss) from miss


def refuse_occupied_solve_reuse_output(args: argparse.Namespace) -> None:
    """Refuse a solve-reuse build into an ``--out`` that holds an attempt.

    A second build writes its own bundle beside build 1's (microcosm#1301).
    Publishing into build 1's ``--out`` would replace the bundle its
    sign-off was drafted from, which ``draft_uk_dense_signoff.py --verify
    --build-1`` compares build 2 with. A directory holds a bundle once its
    ``build.json`` completion marker is published, whether the build passed,
    was blocked or was refused. A failed attempt leaves ``failure.json`` and
    a Logbook spool row (``logbook-spool/*.json``) instead, and a retry into
    that ``--out`` would spool a second attempt's row beside the first:
    ``--verify`` refuses a run directory whose spool names two attempts, and
    the assembler takes the last row by file name. So any of the three
    refuses the directory. As on the national line
    (:func:`refuse_occupied_national_output`), the refusal runs before the
    attempt opens and writes nothing into the directory. Dry runs write
    nothing and are not refused.
    """

    if not getattr(args, "require_solve_reuse", False):
        return
    out = Path(args.out)
    held = [
        path.relative_to(out).as_posix()
        for path in (
            out / "build.json",
            out / "failure.json",
            *sorted((out / "logbook-spool").glob("*.json")),
        )
        if path.is_file()
    ]
    if held:
        shown = ", ".join(held[:3]) + (
            f" and {len(held) - 3} more" if len(held) > 3 else ""
        )
        raise FileExistsError(
            f"--require-solve-reuse: --out {args.out} already holds a build "
            f"attempt ({shown}). A second build publishes its own bundle and "
            "Logbook row: here it would replace build 1's bundle, or spool its "
            "row beside an earlier attempt's, and --verify refuses a run "
            "directory whose spool names two attempts. Pass a new --out and "
            "name build 1's store with --graph-store."
        )


def _payload(manifest, store, node: str, artifact: str) -> bytes:
    return store.load_bytes(manifest.nodes[node].opaque_artifacts[artifact])


def _materialize_evidence(manifest, store, out: Path) -> dict:
    inventory = {}
    for node_id, receipt in manifest.nodes.items():
        for name, key in receipt.opaque_artifacts.items():
            payload = store.load_bytes(key)
            suffix = ".json" if payload.startswith((b"{", b"[")) else ".artifact"
            filename = f"{node_id}.{name}{suffix}"
            if Path(filename).name != filename:
                raise ValueError(
                    "Graph artifact name cannot be materialized as a bundle filename."
                )
            inventory[f"{node_id}/{name}"] = {
                "key": key,
                **materialize_bytes(payload, out / filename),
            }
    materialize_bytes(canonical_json(inventory), out / "evidence-index.json")
    return inventory


def _record_capture_cost(
    out: Path, phase: str, started: float, rss_before: int
) -> None:
    """Append the evidence-capture cost of one phase; a measurement, not a gate."""
    import resource

    record = {
        "phase": phase,
        "wall_s": round(time.perf_counter() - started, 3),
        "maxrss_before_bytes": rss_before,
        "maxrss_after_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with (out / "evidence-capture-timing.jsonl").open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(record, sort_keys=True) + "\n")
    print(
        f"evidence capture {phase}: {record['wall_s']:.1f}s, "
        f"peak RSS {record['maxrss_after_bytes'] / 2**30:.2f} GiB",
        file=sys.stderr,
        flush=True,
    )


def _persist_checkpoint(manifest, store, args, phase: str, *, graph: Graph) -> None:
    """Keep receipts and small evidence durable if a later kernel refuses."""
    import resource

    payload = manifest.to_json_bytes()
    files = _build_files(args)
    materialize_bytes(payload, files / f"{phase}.graph.json")
    attempt = Path(args.attempt_evidence)
    materialize_bytes(payload, attempt / f"{phase}.graph.json")
    started = time.perf_counter()
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    persist_uk_run_evidence(graph, manifest, store, args, phase=phase, directory=files)
    _record_capture_cost(files, phase, started, rss_before)
    evidence = {}
    for node_id, receipt in manifest.nodes.items():
        for name, key in receipt.opaque_artifacts.items():
            if name not in {"gate_report", "stage_evidence", "spine_provenance"}:
                continue
            filename = f"{node_id}.{name}.json"
            if Path(filename).name != filename:
                raise ValueError("Checkpoint artifact names must be simple filenames.")
            evidence[f"{node_id}/{name}"] = {
                "key": key,
                **materialize_bytes(store.load_bytes(key), attempt / filename),
            }
    materialize_bytes(
        canonical_json({"phase": phase, "artifacts": evidence}),
        attempt / "evidence-index.json",
    )


def _save_graph_presentation(graph: Graph, args, *, scope: str) -> None:
    sidecar = getattr(args, "input_sidecar", None)
    input_h5 = getattr(args, "input_h5", None)
    if sidecar is None and input_h5 is not None:
        sidecar = input_h5.with_suffix(".build.json")
    save_uk_graph_schema(graph, _build_files(args), scope=scope, sidecar_path=sidecar)
    save_uk_graph_schema(
        graph, Path(args.attempt_evidence), scope=scope, sidecar_path=sidecar
    )


def _build_files(args: argparse.Namespace, *, published: bool = False) -> Path:
    """Where a build writes every file but its dataset and build record.

    The national role writes them into its build folder's ``build/``, the
    dense role into ``--out`` itself (``rowwise_cli.build_files_directory``).
    The directory is under the build's staging directory (``args.out``), or
    with ``published`` under the one its files are published to
    (``published_out``). Arguments that carry no release role (the graph
    step's own tests) write into the directory itself.
    """

    out = Path(getattr(args, "published_out", args.out) if published else args.out)
    posture = getattr(args, "_posture", None)
    return out if posture is None else build_files_directory(out, posture=posture)


def _written_locations(output: Path, args: argparse.Namespace) -> tuple[Path, ...]:
    """The directories and files under ``output`` a build writes or replaces.

    A national build writes only its dataset folder, its build-files folder
    and its build record: its ``--out`` is the build folder, which also
    holds the spine and the reference it reads (``tools/run_uk_cut.py``).
    """

    posture = getattr(args, "_posture", None)
    if posture is None or posture.role != "national":
        return (output,)
    return (
        national_artifacts_directory(output),
        build_files_directory(output, posture=posture),
        national_build_record_path(output),
    )


def _argument_sources(args: argparse.Namespace) -> dict[str, Path]:
    """The path-valued request arguments, for the output-location check
    before (or without) a prepared build."""
    return {
        name: path
        for name, path in (
            ("input_h5", args.input_h5),
            ("spine_request", args.spine_request),
            ("input_sidecar", args.input_sidecar),
            ("input_spine_gates", args.input_spine_gates),
            ("ladder", args.ladder),
            ("ledger_facts", args.ledger_facts),
            ("measure_exclusions", args.measure_exclusions),
            ("register_json", args.register_json),
            ("input_mass_reference", args.input_mass_reference),
            ("reference_surface", getattr(args, "reference_surface", None)),
            ("resume_size_checkpoint", args.resume_size_checkpoint),
        )
        if path is not None
    }


def _output_locations(prepared: PreparedUKFullBuild | None, args: argparse.Namespace):
    output = args.out.resolve()
    graph_store = (args.graph_store or _build_files(args) / ".graph-store").resolve()
    written = _written_locations(output, args)
    sources = _argument_sources(args) if prepared is None else prepared.sources
    for source in sources.values():
        source = source.resolve()
        if any(source.is_relative_to(location) for location in written):
            raise ValueError(
                "Full-build output directory must not contain an input source."
            )
        if source.is_dir() and (
            output.is_relative_to(source) or graph_store.is_relative_to(source)
        ):
            raise ValueError(
                "Output files and graph store cannot alter a declared source directory."
            )
    return output, graph_store


def _release_stem(posture) -> tuple[str, str]:
    """The role's dataset stem and gate-report filename for the FRS vintage."""
    vintage = load_uk_frs_release().vintage
    return (
        posture.dataset_filename(vintage).removesuffix(".h5"),
        posture.gate_report_filename(vintage),
    )


class _BuildKernel[Prepared](Protocol):
    """A UK build body run inside its temporary output directory."""

    def __call__(
        self,
        prepared: Prepared,
        args: argparse.Namespace,
        *,
        telemetry: StagingRunBundleWriterV2 | None = None,
        attempt: dict | None = None,
        record: dict | None = None,
    ) -> int: ...


def _run_with_graph_inputs[Prepared](
    execute: _BuildKernel[Prepared],
    prepared: Prepared,
    args: argparse.Namespace,
    *,
    telemetry: StagingRunBundleWriterV2 | None,
    attempt: dict | None,
    record: dict,
) -> int:
    """Write the Orrery inputs before temporary files disappear, even if a kernel raises."""
    from .orrery_inputs import finalize_graph

    try:
        status = execute(
            prepared, args, telemetry=telemetry, attempt=attempt, record=record
        )
    except BaseException as failure:
        # An interrupt still preserves local evidence, but does not start
        # Hugging Face staging.
        interrupted = not isinstance(failure, Exception)
        try:
            _publish_failure_evidence(
                args,
                record,
                telemetry=telemetry,
                interrupted=interrupted,
                build_id=getattr((attempt or {}).get("state"), "build_id", None),
            )
        except Exception as error:
            print(
                f"Graph failure evidence was not preserved ({type(error).__name__}); "
                "the build's own error follows.",
                file=sys.stderr,
            )
        raise
    finalize_graph(
        args,
        manifest=record.get("manifest"),
        published_root=_build_files(args, published=True),
        output=_build_files(args),
    )
    return status


def _publish_failure_evidence(
    args: argparse.Namespace,
    record: dict,
    *,
    telemetry: StagingRunBundleWriterV2 | None,
    interrupted: bool,
    build_id: str | None = None,
) -> None:
    """Publish a failed build's graph evidence beside its attempt evidence.

    ``build_id`` is the attempt's build ID, which the staged evidence bundle
    names for the collector.

    A failed build leaves the output directory, including any earlier
    successful bundle and its completion marker, unchanged. The graph files go
    to a new directory under this attempt's durable evidence, which
    ``failure.json`` already names. Incomplete H5 files and arbitrary
    temporary JSON are never published.
    """
    from microcosm.build.artifact_files import publish_staged_bundle

    from .orrery_inputs import (
        EVIDENCE_MANIFEST_NAME,
        FAILURE_BUNDLE_DIRECTORY,
        FAILURE_MARKER_NAME,
        finalize_graph,
        stage_graph_evidence,
    )

    output = Path(args.attempt_evidence) / FAILURE_BUNDLE_DIRECTORY
    files = _build_files(args)
    graph = finalize_graph(
        args,
        manifest=record.get("manifest"),
        published_root=output,
        output=files,
    )
    names = [*graph.files, EVIDENCE_MANIFEST_NAME]
    staged = {name: files / name for name in names if (files / name).is_file()}
    marker = files / FAILURE_MARKER_NAME
    materialize_bytes(
        canonical_json(
            {
                "schema_version": 1,
                "kind": "uk_build_failed",
                "releasable": False,
                "outputs": {name: file_artifact(path) for name, path in staged.items()},
            }
        ),
        marker,
    )
    staged["manifest"] = marker
    publish_staged_bundle(
        staged,
        {role: output / path.name for role, path in staged.items()},
        completion_role="manifest",
    )
    if interrupted:
        return
    try:
        stage_graph_evidence(
            args,
            output,
            run_id=(
                telemetry.run_id
                if telemetry is not None
                else Path(args.attempt_evidence).name
            ),
            build_id=build_id,
        )
    except Exception as error:
        print(
            f"Graph evidence staging failed ({type(error).__name__}); files remain local.",
            file=sys.stderr,
        )


def execute_full_build(
    prepared: PreparedUKFullBuild,
    args: argparse.Namespace,
    *,
    telemetry=None,
    attempt: dict | None = None,
) -> int:
    """Stage complete files, then publish their completion marker last.

    With an ``attempt`` (a non-dry run from :func:`main`) the published
    bundle is then staged as a dataset, the staging telemetry is closed, the
    rowwise manifest gains both receipts and the Logbook row is spooled.
    """
    if args.dry_run:
        return _execute_full_build(prepared, args)
    from microcosm.build.artifact_files import publish_staged_bundle

    # The rung is known once the source spine's own sampling has been read
    # (preparation); it is staged before any graph phase, where the rowwise
    # tool staged it after its sampling step.
    stage_sample(
        telemetry, sample_fraction=prepared.full.config.effective_sample_fraction
    )
    output, graph_store = _output_locations(prepared, args)
    if attempt is not None:
        _keep_stage_resource_file(args, attempt, prepared=prepared)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Operational attempt identity never enters a scientific node/cache key.
    args.attempt_evidence = graph_store / "uk-full-attempts" / uuid.uuid4().hex
    record: dict = {}
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.full-build-", dir=output.parent
    ) as temporary:
        staged_args = argparse.Namespace(**vars(args))
        staged_args.out = Path(temporary)
        staged_args.graph_store = graph_store
        staged_args.published_out = output
        status = _run_with_graph_inputs(
            _execute_full_build,
            prepared,
            staged_args,
            telemetry=telemetry,
            attempt=attempt,
            record=record,
        )
        if not (staged_args.out / "build.json").exists():
            materialize_bytes(
                canonical_json(
                    {
                        "schema_version": 1,
                        "kind": "uk_full_build_refused",
                        "request": prepared.bindings,
                        "release_authorized": False,
                        "artifact_permitted": False,
                    }
                ),
                staged_args.out / "build.json",
            )
        staged = {
            ("manifest" if path.name == "build.json" else path.name): path
            for path in staged_args.out.iterdir()
            if path.is_file()
        }
        destinations = {role: output / path.name for role, path in staged.items()}
        publish_staged_bundle(staged, destinations, completion_role="manifest")
    stem, _ = _release_stem(posture_of(args))
    if status == 0:
        print(
            f"UK full build: {output / f'{stem}.h5'}; "
            f"target scope {prepared.bindings['target_scope']}.",
            file=sys.stderr,
        )
    if attempt is not None:
        _close_attempt(
            args,
            attempt,
            output=output,
            stem=stem,
            status=status,
            record=record,
            telemetry=telemetry,
        )
    return status


def _refresh_completion(output: Path, roles: Mapping[str, Path]) -> None:
    """Re-issue the completion marker over the files the close step rewrote.

    ``publish_staged_bundle`` places ``build.json`` last, binding the staged
    bytes. The close step then appends the staging receipts to the rowwise
    manifest (both lines) and the delivery summary to the build record (the
    national line, whose release assembler reads it there), so the marker is
    re-issued with those files' final digests: it stays the bundle's binding
    of what is on disk rather than of what was published a moment earlier.
    """
    marker = output / "build.json"
    completion = json.loads(marker.read_text())
    for role, path in roles.items():
        entry = dict(completion.get(role) or {})
        entry.pop("note", None)
        completion[role] = {**entry, **file_artifact(path)}
    materialize_bytes(canonical_json(completion), marker)


def _kept_for_emitter(staged: StagedBundleHandOver, path: Path) -> bool:
    """Whether ``path`` must keep its bytes because the emitter reads it later.

    The emitter copies a bundle's small files when the bundle is handed over
    and uploads every other file from disk; a changed one would make it refuse
    the upload (``PRESERVED_BYTES_CHANGED``). Such a file keeps its handed-over
    bytes; the staging records it would have gained are in the staging run's
    ``staged_dataset`` artifact and in the manifest printed at the end.
    """
    if staged.may_rewrite(path.name):
        return False
    print(
        f"warning: {path.name} stays as handed over: the emitter uploads it "
        "from disk, so the build leaves it unchanged; its staging records are "
        "in the staging run's artifacts and in the manifest printed below.",
        file=sys.stderr,
    )
    return True


def _record_staged_dataset(
    manifest: dict, staged: StagedBundleHandOver, delivery: Mapping
) -> None:
    """The manifest's staging records: the delivery, and the emitter's hand-over.

    The hand-over block lets a later re-stage ask for that hand-over's
    outcome instead of handing over a second bundle; the at-build block keeps
    what the staging run and Logbook row recorded, which re-stages leave.
    """
    manifest["staging_delivery"] = delivery
    manifest["staged_dataset"] = staged.delivery
    manifest[AT_BUILD_RECORD_KEY] = at_build_record(staged.delivery)
    record = handover_record(staged)
    if record is not None:
        manifest[HANDOVER_RECORD_KEY] = record


def _close_attempt(
    args: argparse.Namespace,
    attempt: dict,
    *,
    output: Path,
    stem: str,
    status: int,
    record: dict,
    telemetry,
) -> None:
    """Stage a blocked attempt's bundle, close the telemetry, write the Logbook row.

    Only an attempt its checks blocked stages its own bundle. A finished
    attempt leaves that to ``run_uk_cut.py local``'s ``stage`` step, which
    stages the verified release folder once, with its verification report;
    its manifest still records the delivery of its run files
    (``staging_delivery``), which the release assembler requires.
    """
    state: AttemptState = attempt["state"]
    _stage_graph_execution(telemetry, record)
    manifest = record.get("manifest")
    blocked = bool(record.get("blocking_failures"))
    classified = classify_return(status, record.get("gate_block"))
    if manifest is not None:
        append_phase(state, "published")
        staged: StagedBundleHandOver | None = None
        if blocked:
            args._gate_report = {"gates": record.get("gate_rows", {})}
            staged = stage_dataset(
                args,
                manifest=manifest,
                output_paths={"manifest": output / MANIFEST_FILENAME},
                run_id=state.build_id if telemetry is None else telemetry.run_id,
                staging_bundle=telemetry,
                build_id=state.build_id,
            )
            append_phase(state, STAGED_DATASET_PHASES[staged.delivery["status"]])

        def may_rewrite(path: Path) -> bool:
            return staged is None or not _kept_for_emitter(staged, path)

        try:
            _close_staging(args, telemetry, classified, record)
        finally:
            if staged is None:
                manifest["staging_delivery"] = staging_delivery(telemetry)
            else:
                _record_staged_dataset(manifest, staged, staging_delivery(telemetry))
            manifest_path = output / MANIFEST_FILENAME
            sums_path = output / SHA256SUMS_FILENAME
            # Only files the emitter copied, or that are not in the bundle,
            # may change now.
            if may_rewrite(manifest_path):
                _with_stage_resources(args, manifest)
                replace_manifest(manifest_path, manifest)
                if sums_path.is_file() and may_rewrite(sums_path):
                    refresh_sha256sums_entry(output, MANIFEST_FILENAME)
                if may_rewrite(output / "build.json"):
                    _refresh_completion(
                        output, {"rowwise_candidate_manifest": manifest_path}
                    )
        state.artifact_location = local_artifact_reference(
            output / f"{stem}.h5", repository_hint=REPOSITORY
        )
    else:
        from .orrery_inputs import stage_graph_evidence

        stage_graph_evidence(
            args,
            output,
            run_id=state.build_id if telemetry is None else telemetry.run_id,
            build_id=state.build_id,
        )
        _close_staging(args, telemetry, classified, record)
    spool_path = record_candidate_attempt(
        state=state,
        started_at=attempt["started_at"],
        started_ts=attempt["started_ts"],
        seed=args.seed,
        code_pin=str(attempt["code_pin"]),
        disposition=classified.disposition,
        predecessor=attempt["predecessor"],
        spool_dir=output / "logbook-spool",
        # The spine's rung: preparation set the run's fraction to the spine's
        # (microcosm#931).
        rung=UK_SAMPLE_RUNG_TOKENS[args.sample_fraction],
    )
    print(f"Wrote Logbook row: {spool_path}", file=sys.stderr)
    if manifest is not None:
        print(json_text(manifest), end="")
    if blocked:
        print(
            "Gate battery blocked the artifact at f100; evidence bundle "
            f"written, artifact unreleasable: {record['blocking_failures'][:5]}",
            file=sys.stderr,
        )
    elif classified.block is not None:
        print(
            f"Gate battery refused the candidate at {classified.block.phase}: "
            f"{list(classified.block.blocking_gate_ids)[:5]}",
            file=sys.stderr,
        )


def _apply_graph_gate_verdicts(
    state: AttemptState,
    gate_rows: dict,
    report_path: Path,
    *,
    outcome_index: Mapping[str, str] | None = None,
    scoped_report_path: Path | None = None,
    scoped_gate_ids: Collection[str] = (),
) -> None:
    """Record each gate's verdict with a receipt that resolves in its report.

    A battery report keys its gates (``#/gates/<id>``); a graph gate document
    lists outcomes in its stage reports
    (``#/stage_reports/<n>/outcomes/<m>``), so its caller passes each
    outcome's position. Gates a part report also carries (the dense
    line's local battery) point at that report instead.
    """
    receipt = local_artifact_reference(report_path, repository_hint=REPOSITORY)
    scoped_receipt = (
        None
        if scoped_report_path is None
        else local_artifact_reference(scoped_report_path, repository_hint=REPOSITORY)
    )

    def reference(gate_id: str) -> str:
        if scoped_receipt is not None and gate_id in scoped_gate_ids:
            return f"{scoped_receipt}#/gates/{gate_id}"
        if outcome_index is not None and gate_id in outcome_index:
            return f"{receipt}#/{outcome_index[gate_id]}"
        return f"{receipt}#/gates/{gate_id}"

    state.gate_verdicts = {
        str(gate_id): {
            "verdict": str(payload["status"]),
            "receipt": reference(str(gate_id)),
        }
        for gate_id, payload in gate_rows.items()
    }


#: Why a filtered dense build ships no local gate report.
LOCAL_GATE_REPORT_ABSENCE = (
    "The target filter selected no local targets, so the local fit claim the "
    "local gate report attests does not apply; no report is written."
)


def _local_gate_report_state(report: Mapping | None) -> str:
    """Whether the build wrote its local gate report."""
    return "not_written" if report is None else "written"


def _check_results_rows(path: Path) -> tuple[dict, dict[str, str]]:
    """A one-part ``check_results.json``'s outcomes as rows by entry id, with
    their positions.

    The rows hold every stage's outcomes in file order; each position is the
    JSON pointer path ``parts/0/stages/<n>/outcomes/<m>``.
    """
    (part,) = json.loads(Path(path).read_text(encoding="utf-8"))["parts"]
    rows: dict = {}
    positions: dict[str, str] = {}
    for stage_index, stage_row in enumerate(part["stages"]):
        for outcome_index, outcome in enumerate(stage_row["outcomes"]):
            rows[str(outcome["entry"])] = outcome
            positions[str(outcome["entry"])] = (
                f"parts/0/stages/{stage_index}/outcomes/{outcome_index}"
            )
    return rows, positions


def _graph_gate_rows(document: Mapping) -> tuple[dict, dict[str, str]]:
    """A graph gate document's outcomes as rows by gate id, with their positions.

    The rows hold every stage report's outcomes in declared order; each
    position is the JSON pointer path ``stage_reports/<n>/outcomes/<m>``.
    """
    rows: dict = {}
    positions: dict[str, str] = {}
    for report_index, report in enumerate(document["stage_reports"]):
        for outcome_index, outcome in enumerate(report["outcomes"]):
            gate_id = str(outcome["id"])
            rows[gate_id] = {k: v for k, v in outcome.items() if k != "id"}
            positions[gate_id] = (
                f"stage_reports/{report_index}/outcomes/{outcome_index}"
            )
    return rows, positions


def _earliest_blocking_stage(document: Mapping, blocking: Collection[str]) -> str:
    """The earliest declared stage whose report holds a blocking entry.

    Reads the document's upstream stage reports and its own, and walks the
    stages in the order ``uk/checks.json`` declares them; a document whose
    blocking entries none of its reports hold names its first own stage.
    """
    from microcosm.build.country_spec import load_country_spec

    blocking = set(blocking)
    held: dict[str, set[str]] = {}
    for report in (
        *dict(document.get("upstream_phase_reports") or {}).values(),
        *document["stage_reports"],
    ):
        held.setdefault(str(report["phase"]), set()).update(
            str(outcome["id"]) for outcome in report["outcomes"]
        )
    for declared_stage in load_country_spec("uk").gates.phases:
        if held.get(declared_stage, set()) & blocking:
            return declared_stage
    return str(document["stage_reports"][0]["phase"])


def _uk_part_gate_ids(part: str) -> tuple[str, ...]:
    """The ids of one part of ``uk/checks.json``, in file order."""
    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.gate_battery import part_manifest

    return tuple(
        entry.id for entry in part_manifest(load_country_spec("uk").gates, part).gates
    )


def _close_staging(
    args: argparse.Namespace, telemetry, classified: Classified, record: dict
) -> None:
    """Close both telemetry destinations the way the attempt ended."""
    if classified.outcome is RunOutcome.BLOCKED:
        block_staging_run_bundle(
            args,
            telemetry,
            classified.block,
            gate_statuses=record.get("gate_statuses"),
        )
    elif classified.outcome is RunOutcome.COMPLETED:
        finalize_staging_run_bundle(args, telemetry)
    else:
        fail_staging_run_bundle(
            telemetry,
            BuildRefusedError(
                "The build returned a non-zero status without a recorded gate block."
            ),
        )


#: The size search, and the pool version it reads. The size checkpoint is
#: materialized from both, so the numerical phase keeps that pool for it.
_SIZE_SEARCH = "uk.full.size_search"
_SIZE_SEARCH_POOL = "uk.full.pool"


def _writes_size_checkpoint(args: argparse.Namespace) -> bool:
    """Whether the build may write the size checkpoint after the solve."""
    return (
        args.dataset_households is not None
        and not args.no_size_checkpoint
        and args.resume_size_checkpoint is None
    )


def _size_checkpoint_populations(
    args: argparse.Namespace, compiled: CompiledGraph
) -> tuple[str, ...]:
    """The versions :func:`_materialize_size_checkpoint` may read from this run.

    It may read the pool, and only when the build may write the checkpoint and
    the graph runs the size search. A full-pool search writes none, and then
    the pool is kept for nothing.
    """
    if _writes_size_checkpoint(args) and _SIZE_SEARCH in compiled.order:
        return (_SIZE_SEARCH_POOL,)
    return ()


def _materialize_size_checkpoint(
    manifest, store, *, args: argparse.Namespace, pins: dict, source_year: int
) -> dict | None:
    """Write ``size_selection_checkpoint.{npz,json}`` from the stored solve.

    The dense result and the informed L0 search are graph artifacts; the
    checkpoint the rowwise tool writes before the exact-count draw is
    materialized from them with the same identity a resume presents through
    ``--resume-size-checkpoint``. A full-pool search (k equal to the pool)
    carries no gate probabilities and writes no checkpoint.
    """
    from microcosm.calibrate.artifacts import (
        decode_calibration_result,
        decode_problem,
    )

    from .dataset_size import UKSizeSelection
    from .size_checkpoint import write_uk_size_checkpoint

    if _SIZE_SEARCH not in manifest.nodes:
        return None
    selection_meta = json.loads(_payload(manifest, store, _SIZE_SEARCH, "selection"))
    if selection_meta.get("method") != "contribution_informed_l0":
        return None
    pool = manifest.population(_SIZE_SEARCH_POOL)
    problem = decode_problem(_payload(manifest, store, "uk.full.problem", "problem"))
    initial = pool.replace_tables(
        weights={"household": problem.problem.initial_weights}
    )
    dense = decode_calibration_result(
        _payload(manifest, store, "uk.full.dense", "result"),
        frame=initial,
        problem=problem,
    )
    search = decode_calibration_result(
        _payload(manifest, store, _SIZE_SEARCH, "result"),
        frame=initial,
        problem=problem,
    )
    selection = UKSizeSelection(
        selection=search,
        protected=np.asarray(selection_meta["protected"], dtype=bool),
        households=int(selection_meta["households"]),
        epochs=int(selection_meta["epochs"]),
        learning_rate=float(selection_meta["learning_rate"]),
        seed=int(selection_meta["seed"]),
        search_pi_hi=float(selection_meta["pi_hi"]),
    )
    return write_uk_size_checkpoint(
        args.out,
        frame=initial,
        dense=dense,
        selection=selection,
        identity=uk_size_checkpoint_identity(args, pins=pins, source_year=source_year),
        provenance={
            "graph_artifacts": {
                "dense": manifest.nodes["uk.full.dense"].opaque_artifacts["result"],
                "search": manifest.nodes[_SIZE_SEARCH].opaque_artifacts["result"],
            }
        },
    )


def _execute_full_build(
    prepared: PreparedUKFullBuild,
    args: argparse.Namespace,
    *,
    telemetry=None,
    attempt: dict | None = None,
    record: dict | None = None,
) -> int:
    full, kernels, sources = prepared.full, prepared.kernels, prepared.sources
    if args.dry_run:
        print(json.dumps(full.operation_inventory(), indent=2))
        return 0
    posture = posture_of(args)
    state: AttemptState | None = None if attempt is None else attempt["state"]
    record = {} if record is None else record
    execution = record.setdefault("graph_execution", {})
    stem, gate_report_name = _release_stem(posture)
    published_root = Path(getattr(args, "published_out", args.out))
    vintage = str(load_uk_frs_release().vintage)
    # Where the preparation saved stage calibration.household_base: under the
    # build's own output folder, which it ran before staging began.
    _, household_base_save_path = local_household_base_paths(
        published_root, posture=posture, vintage=vintage
    )
    args.out.mkdir(parents=True, exist_ok=True)
    store = ContentStore(args.graph_store or args.out / ".graph-store")
    graph = full.graph
    _save_graph_presentation(
        graph,
        args,
        scope="checkpoint_dense" if args.input_h5 is not None else "full_dense",
    )
    materialize_bytes(graph_to_json(graph).encode(), args.out / "graph.json")
    materialize_bytes(
        canonical_json(full.operation_inventory()), args.out / "operations.json"
    )
    materialize_bytes(
        canonical_json(_attempt_request(prepared.bindings, state, telemetry)),
        args.attempt_evidence / "request.json",
    )
    # Preserve source evidence before downstream transforms can raise. Each is
    # an ancestor-closed checkpoint of this graph, with the same node keys/RNG.
    resume = args.resume
    # microcosm#1301: with --require-solve-reuse every phase up to the
    # calibrated gates is a cache replay, and a miss stops the build before
    # any node computes.
    reuse = bool(getattr(args, "require_solve_reuse", False))
    node_ids = {node.id for node in graph.nodes}
    for endpoint in (
        "spine.gates.assembled",
        "spine.gates.transferred",
        "uk.full.spine_checkpoint",
    ):
        if endpoint not in node_ids:
            continue
        checkpoint = _run_solve_phase(
            compile_graph(_through(graph, endpoint)),
            required=reuse,
            retain_populations=(),
            sources=sources,
            store=store,
            kernels=kernels,
            resume=resume,
            execution=execution,
        )
        _persist_checkpoint(
            checkpoint, store, args, endpoint, graph=_through(graph, endpoint)
        )
        resume = "require" if args.resume == "require" else "auto"
    # Persist preflight outcomes before any solver can reject them.
    stage(telemetry, "target_compilation", "started")
    preflight_graph = _through(graph, "uk.full.gates.preflight")
    preflight = _run_solve_phase(
        compile_graph(preflight_graph),
        required=reuse,
        retain_populations=(),
        sources=sources,
        store=store,
        kernels=kernels,
        resume=resume,
        execution=execution,
    )
    _persist_checkpoint(preflight, store, args, "preflight", graph=preflight_graph)
    _materialize_evidence(preflight, store, args.out)
    if "uk.full.target_selection" in preflight.nodes:
        selection = json.loads(
            _payload(preflight, store, "uk.full.target_selection", "selection")
        )
        included = selection.get("receipt", {}).get("included", [])
        stage(
            telemetry,
            "target_compilation",
            "completed",
            selected_target_count=len(included),
        )
    if state is not None:
        append_phase(state, "targets_bound")
    preflight_bytes = _payload(
        preflight, store, "uk.full.gates.preflight", "gate_report"
    )
    _, admission = decode_full_gate_report(preflight_bytes)
    preflight_stages = _recorded_preflight_stages(
        args, posture=posture, preflight_report=preflight_bytes
    )
    if not admission["artifact_permitted"]:
        # Refused before solving: a gate block at stage ``national.preflight``,
        # recorded the way the end check's is, so no record reads it as a pass.
        # The parts the build ran so far are finished with what they hold, so
        # their files record where the build stopped (2.1 · 2).
        _finish_local_parts(
            args,
            posture=posture,
            vintage=vintage,
            household_base_save_path=household_base_save_path,
            node_stages=preflight_stages,
            gate_document=json.loads(preflight_bytes),
        )
        preflight_rows, preflight_index = _graph_gate_rows(json.loads(preflight_bytes))
        blocking = list(admission["enforced_blocking"])
        record["gate_rows"] = preflight_rows
        record["gate_statuses"] = gate_statuses({"gates": preflight_rows})
        record["gate_block"] = GateBlock.of("national.preflight", blocking)
        if state is not None:
            _apply_graph_gate_verdicts(
                state,
                preflight_rows,
                published_root / "uk.full.gates.preflight.gate_report.json",
                outcome_index=preflight_index,
            )
            append_phase(state, "candidate_blocked_at_preflight")
        stage(
            telemetry,
            "preflight_gates",
            "completed",
            gate_statuses=record["gate_statuses"],
            blocking_failure_count=len(blocking),
        )
        return 1
    if reuse:
        # The whole solve sub-graph, required from the store before the
        # calibrated gates run on it; the manifest is dropped at once, since
        # the numerical phase below replays the same nodes as hits.
        _run_solve_phase(
            compile_graph(_solve_subgraph(graph)),
            required=True,
            retain_populations=(),
            sources=sources,
            store=store,
            kernels=kernels,
            resume="require",
            execution=execution,
        )
    stage(
        telemetry,
        "calibration",
        "started",
        dataset_households=args.dataset_households,
        epochs=int(args.epochs),
        epoch_every=staging_epoch_every(args),
        resumed_from_checkpoint=args.resume_size_checkpoint is not None,
    )
    numerical = compile_graph(_through(graph, "uk.full.gates.calibrated"))
    manifest = _run_graph_with_progress(
        numerical,
        retain_populations=_size_checkpoint_populations(args, numerical),
        sources=sources,
        store=store,
        kernels=kernels,
        resume="require" if args.resume == "require" else "auto",
        execution=execution,
    )
    _persist_checkpoint(
        manifest,
        store,
        args,
        "numerical",
        graph=_through(graph, "uk.full.gates.calibrated"),
    )
    _materialize_evidence(manifest, store, args.out)
    _require_gate_kernel_completed(manifest, "uk.full.gates.calibrated")
    terminal_files = materialize_uk_terminal_artifacts(
        manifest, store, directory=args.out, stem=stem
    )
    gate_report_bytes = _payload(
        manifest, store, "uk.full.gates.calibrated", "gate_report"
    )
    full_gate_report_path = args.out / FULL_GATE_REPORT_FILENAME
    gate_report_path = args.out / gate_report_name
    terminal_files["full_gates"] = {
        **materialize_bytes(gate_report_bytes, full_gate_report_path),
        "graph_artifact_key": manifest.nodes[
            "uk.full.gates.calibrated"
        ].opaque_artifacts["gate_report"],
    }
    if state is not None:
        append_phase(state, "solved")
    diagnostics = json.loads(
        _payload(manifest, store, "uk.full.gates.calibrated", "calibration_diagnostics")
    )
    stage(
        telemetry,
        "calibration",
        "completed",
        final_loss=diagnostics.get("final_loss"),
        n_nonzero=diagnostics.get("n_nonzero"),
        realized_households=diagnostics.get("n_records"),
    )
    if _writes_size_checkpoint(args):
        receipt = _materialize_size_checkpoint(
            manifest,
            store,
            args=args,
            pins=prepared.pins or {},
            source_year=full.config.source_year,
        )
        if receipt is not None and state is not None:
            append_phase(state, "size_selection_checkpointed")
    end_stages = _node_saved_stages(manifest, store, "uk.full.gates.calibrated", "end")
    # The numerical manifest can hold the pool, and nothing reads it again.
    # It goes now, so the pool is not resident through the export run.
    del manifest
    _, enforcement = decode_full_gate_report(gate_report_bytes)
    gate_document = json.loads(gate_report_bytes)
    # The build's four parts, finished with every stage the build ran, before
    # the export decision: a blocked candidate leaves them too (2.1 · 2).
    part_files = _finish_local_parts(
        args,
        posture=posture,
        vintage=vintage,
        household_base_save_path=household_base_save_path,
        node_stages=[*preflight_stages, *end_stages],
        gate_document=gate_document,
    )
    # The local battery report, written before any refusal so a
    # blocked candidate leaves it too; the graph's enforcement still decides
    # the exit status. A filtered build that drops the local fit claim writes
    # none.
    local_report = replay_uk_dense_gate_battery(
        gate_document,
        report_path=gate_report_path,
        release_id=None if state is None else state.build_id,
        release_candidate=bool(args.release_candidate),
        posture=posture,
    )
    gate_rows, gate_index = _graph_gate_rows(gate_document)
    record["gate_rows"] = gate_rows
    record["blocking_failures"] = list(enforcement["enforced_blocking"])
    record["gate_statuses"] = gate_statuses({"gates": gate_rows})
    if enforcement["enforced_blocking"]:
        record["gate_block"] = GateBlock.of(
            _earliest_blocking_stage(gate_document, enforcement["enforced_blocking"]),
            enforcement["enforced_blocking"],
        )
    if state is not None:
        _apply_graph_gate_verdicts(
            state,
            gate_rows,
            published_root / FULL_GATE_REPORT_FILENAME,
            outcome_index=gate_index,
            scoped_report_path=None
            if local_report is None
            else published_root / gate_report_name,
            scoped_gate_ids=_uk_part_gate_ids(posture.gate_part),
        )
        append_phase(
            state,
            "candidate_blocked"
            if enforcement["enforced_blocking"]
            else "candidate_gated",
        )
    stage(
        telemetry,
        "gate_battery",
        "completed",
        gate_statuses=record["gate_statuses"],
        blocking_failure_count=len(enforcement["enforced_blocking"]),
        diagnostic_failure_count=len(enforcement["diagnostic_failures"]),
        local_gate_report=_local_gate_report_state(local_report),
    )
    if not enforcement["artifact_permitted"]:
        if not getattr(args, "inspection_export", False):
            return 1
        print(
            "warning: structural gates blocked the artifact "
            f"({', '.join(enforcement['structural_failures'])}); "
            "--inspection-export continues to an unreleasable inspection bundle.",
            file=sys.stderr,
            flush=True,
        )
    stage(telemetry, "output_bundle", "started")
    manifest = _run_graph_with_progress(
        compile_graph(graph),
        retain_populations=(full.population,),
        sources=sources,
        store=store,
        kernels=kernels,
        resume="require" if args.resume == "require" else "auto",
        execution=execution,
    )
    _persist_checkpoint(manifest, store, args, "export", graph=graph)
    descriptor = json.loads(
        _payload(manifest, store, "uk.full.export.prepare", "export_descriptor")
    )
    dataset = args.out / f"{stem}.h5"
    frame = manifest.population(full.population)
    materialize_uk_export(frame, descriptor, dataset)
    graph = add_uk_export_continuation(
        graph,
        population=full.population,
        manifest_binding={
            "graph_sha256": hashlib.sha256(graph_to_json(graph).encode()).hexdigest()
        },
        artifact_inputs=(
            ArtifactInput(
                "full_gates",
                "uk.full.gates.calibrated",
                "gate_report",
                FULL_GATE_REPORT_TYPE,
            ),
            ArtifactInput(
                "diagnostics",
                "uk.full.gates.calibrated",
                "calibration_diagnostics",
                FULL_DIAGNOSTICS_TYPE,
            ),
            ArtifactInput("holdout", "uk.full.holdout", "holdout", FULL_HOLDOUT_TYPE),
            ArtifactInput(
                "target_diagnostics",
                "uk.full.gates.calibrated",
                "target_diagnostics_csv",
                FULL_DIAGNOSTICS_CSV_TYPE,
            ),
            ArtifactInput(
                "area_support",
                "uk.full.gates.calibrated",
                "area_support_csv",
                FULL_SUPPORT_CSV_TYPE,
            ),
            ArtifactInput(
                "target_registry",
                "uk.full.target_selection",
                "selection",
                TARGET_SELECTION_TYPE,
            ),
        ),
        evidence_files={
            "full_gates": FULL_GATE_REPORT_FILENAME,
            "diagnostics": terminal_files["calibration_diagnostics"]["filename"],
            "holdout": terminal_files["holdout"]["filename"],
            "target_diagnostics": terminal_files["target_diagnostics"]["filename"],
            "area_support": terminal_files["area_support"]["filename"],
            "target_registry": terminal_files["target_registry"]["filename"],
        },
    )
    evidence_sources = {
        "exported_evidence_full_gates": full_gate_report_path,
        "exported_evidence_diagnostics": args.out
        / terminal_files["calibration_diagnostics"]["filename"],
        "exported_evidence_holdout": args.out / terminal_files["holdout"]["filename"],
        "exported_evidence_target_diagnostics": args.out
        / terminal_files["target_diagnostics"]["filename"],
        "exported_evidence_area_support": args.out
        / terminal_files["area_support"]["filename"],
        "exported_evidence_target_registry": args.out
        / terminal_files["target_registry"]["filename"],
    }
    final = _run_graph_with_progress(
        compile_graph(graph),
        retain_populations=(),
        sources={
            **sources,
            "exported_dataset": dataset,
            **evidence_sources,
        },
        store=store,
        kernels=kernels,
        resume="auto",
        execution=execution,
    )
    final.save(args.out / "build.graph.json")
    _persist_checkpoint(final, store, args, "final", graph=graph)
    _save_graph_presentation(
        graph,
        args,
        scope="checkpoint_dense" if args.input_h5 is not None else "full_dense",
    )
    materialize_bytes(
        canonical_json(replace(full, graph=graph).operation_inventory()),
        args.out / "operations.json",
    )
    materialize_bytes(graph_to_json(graph).encode(), args.out / "graph.json")
    _materialize_evidence(final, store, args.out)
    package = json.loads(_payload(final, store, "uk.full.package", "package_inventory"))
    candidate_file = materialize_bytes(
        canonical_json(package), args.out / "candidate.json"
    )

    def output_record(path: Path) -> dict:
        artifact = file_artifact(path)
        return {
            "path": str(published_root / path.name),
            "sha256": artifact["sha256"],
            "bytes": int(artifact["size_bytes"]),
        }

    outputs = {
        "dataset": output_record(dataset),
        "calibration_diagnostics": output_record(
            args.out / terminal_files["calibration_diagnostics"]["filename"]
        ),
        "local_gate_report": None
        if local_report is None
        else output_record(gate_report_path),
        "full_gate_report": output_record(full_gate_report_path),
        "solve_diagnostics": output_record(
            args.out / terminal_files["target_diagnostics"]["filename"]
        ),
        "area_support_summary": output_record(
            args.out / terminal_files["area_support"]["filename"]
        ),
        "holdout": output_record(args.out / terminal_files["holdout"]["filename"]),
        "target_registry": output_record(
            args.out / terminal_files["target_registry"]["filename"]
        ),
        **{
            f"{part}_check_results": output_record(path)
            for part, path in part_files.items()
        },
    }
    inputs = prepared.inputs or {
        "dataset": {"path": None, "sha256": None, "bytes": None, "pin_verified": False},
        "ladder": {"path": None, "sha256": None, "bytes": None, "pin_verified": False},
    }
    rowwise_manifest = rowwise_candidate_manifest_from_graph(
        final,
        store,
        args=args,
        posture=posture,
        pins=prepared.pins or {},
        terminal_files=terminal_files,
        frame=frame,
        outputs=outputs,
        source_year=full.config.source_year,
        inputs=inputs,
        ladder_provenance=json.loads(
            _payload(final, store, "uk.full.target_compilation", "surface")
        ).get("ladder_provenance", {}),
        code={"git_commit": git_commit(), "git_dirty": git_dirty()},
        runtime=runtime_provenance(),
        created_at=datetime.now(UTC).isoformat(),
        local_gate_report_absence=None
        if local_report is not None
        else LOCAL_GATE_REPORT_ABSENCE,
    )
    rowwise_manifest["execution"] = _graph_execution(
        args, execution, bindings=prepared.bindings
    )
    _with_stage_resources(args, rowwise_manifest)
    materialize_bytes(
        json_text(rowwise_manifest).encode(), args.out / MANIFEST_FILENAME
    )
    record["manifest"] = rowwise_manifest
    completion = {
        **package,
        "kind": "uk_full_build_completion",
        "release_role": posture.role,
        "candidate_manifest": candidate_file,
        "rowwise_candidate_manifest": {
            **file_artifact(args.out / MANIFEST_FILENAME),
            "note": "staging receipts are appended after publication",
        },
    }
    materialize_bytes(canonical_json(completion), args.out / "build.json")
    stage(
        telemetry,
        "output_bundle",
        "completed",
        output_bytes={
            key: int(entry["bytes"])
            for key, entry in outputs.items()
            if entry is not None
        },
    )
    return (
        0 if package["readback_passed"] and not enforcement["enforced_blocking"] else 1
    )


# ---------------------------------------------------------------------------
# The national release role through the graph
# ---------------------------------------------------------------------------


@dataclass
class PreparedUKNationalBuild:
    national: UKNationalGraph
    kernels: KernelRegistry
    sources: dict[str, Path]
    bindings: dict
    pins: dict
    inputs: dict
    sidecar_path: Path
    gates_path: Path
    engine_identity: str
    source_pins: dict
    #: Stage ``calibration.household_base`` as this process ran it, before the
    #: graph; the national driver records it in ``terminal_gates.json`` and
    #: finishes the calibration part with its saved file.
    household_base: StageResult | None = None
    #: Where the preparation saved that stage, for the driver to carry.
    household_base_save_path: Path | None = None


def national_household_base_paths(out: Path, *, vintage: str) -> tuple[Path, Path]:
    """Where a national build under ``out`` writes its calibration part file
    (``build/microcosm_uk_<vintage>.calibration.check_results.json``) and
    where its preparation saves stage ``calibration.household_base``
    (``build/.check_runs/calibration.household_base.json``)."""

    files = national_build_files_directory(out)
    return (
        files / check_results_filename(vintage, "calibration"),
        files / ".check_runs" / "calibration.household_base.json",
    )


def national_feed_part_path(out: Path, *, vintage: str) -> Path:
    """Where a national build under ``out`` writes its ``national_feed`` part
    file, beside its calibration part file
    (``build/microcosm_uk_<vintage>.national_feed.check_results.json``)."""

    return national_build_files_directory(out) / check_results_filename(
        vintage, "national_feed"
    )


def _ledger_facts_pin(path: Path) -> dict:
    facts = path / "consumer_facts.jsonl" if path.is_dir() else path
    artifact = file_artifact(facts)
    return {"sha256": artifact["sha256"], "size_bytes": int(artifact["size_bytes"])}


def refuse_occupied_national_output(args: argparse.Namespace) -> None:
    """Refuse an occupied ``--out`` before any national attempt exists.

    The publication step replaces whatever is at ``--out``, so a second run into
    a candidate's directory would silently replace the first candidate's bytes
    under the Logbook row that names them (review C2); the retired seam refused
    it before any work (``_validate_output_paths``). The refusal runs with the
    other argument refusals, before the attempt id is minted and telemetry
    opens, so it writes nothing into the occupied directory: no failure
    sidecar, no Logbook row, no staging run (microcosm#1057 review round 2,
    item 9). Dry runs write nothing and are not refused.
    """

    national_role.validate_output_paths(
        output_paths(
            args.out,
            posture=posture_of(args),
            vintage=str(load_uk_frs_release().vintage),
        ),
        # The input's existence is checked inside the attempt, as before; the
        # collision check needs only its path.
        input_h5=Path(args.input_h5).expanduser(),
        ladder_path=None,
    )


def prepare_national_build(
    args: argparse.Namespace, *, telemetry=None, attempt: dict | None = None
) -> PreparedUKNationalBuild:
    """Bind the national request to its graph: the checkpoint, the doctrine, the register.

    Once the household base is pinned and authenticated, stage
    ``calibration.household_base`` runs once, before any engine work: the
    national line builds only on a household base whose own checks passed,
    of one geographic clone and a geography-first roster, whose savings
    declaration is today's, and only once the degenerate-surface register's
    area-basis exclusion is signed for it and in force on ``--review-date``,
    the build's own review date (the release cut reads the register again on
    the day it certifies; microcosm#931). The register decides: an entry
    signed for the national line, in force on the review date, passes that
    entry with no code change. A blocking entry stops the build there
    (``StageBlockedError``), with the calibration part file written stopped
    at the stage; otherwise the stage is saved for the driver, which records
    it and finishes the part after the graph. A dry run saves it in a
    temporary folder and writes nothing under ``--out``.
    """
    from .hmrc_uprating import assert_installed_engine_is_pinned
    from .spine_build import _rules_engine, _rules_engine_provenance

    # The engine freeze, before the input H5 is read (microcosm#1095).
    assert_installed_engine_is_pinned()
    posture = posture_of(args)
    national_role.require_bound_input(args)
    release = load_uk_frs_release()
    input_h5 = national_role.require_file(args.input_h5, label="--input-h5")
    sidecar_path = args.input_sidecar or input_h5.with_suffix(".build.json")
    gates_path = args.input_spine_gates or input_h5.with_suffix(".spine_gates.json")
    pins = {"dataset": _pin(input_h5, args.input_sha256)}
    inputs = {"dataset": _input_record(input_h5, pins["dataset"], pinned=True)}
    frame, _ = load_uk_national_frame(input_h5)
    sidecar = load_bound_spine_checkpoint(
        sidecar_path,
        frame,
        gate_report_path=gates_path,
        input_sha256=pins["dataset"]["sha256"],
    )
    # The household base's checks, on the authenticated sidecar the build
    # binds, before any engine work.
    household_base, household_base_save_path = _run_national_household_base_stage(
        args,
        frame,
        sidecar,
        sidecar_path=Path(sidecar_path),
        release_id=posture.release_id,
        vintage=str(release.vintage),
    )
    spine = bound_spine_graph(frame)
    _rules_engine()  # the uk extra must be installed; the identity is provenance
    engine_identity = hashlib.sha256(
        canonical_json(_rules_engine_provenance())
    ).hexdigest()
    stage(
        telemetry,
        "input_pinning",
        "completed",
        dataset_sha256=pins["dataset"]["sha256"],
    )
    time_period = str(frame.metadata["time_period"])
    calibration_year = int(args.calibration_year or release.calibration_year)
    doctrine, overrides = uk_doctrine_with_overrides(
        **national_role.national_doctrine_overrides(args)
    )
    if doctrine.target_weight_rule != args.target_weight_rule:
        raise RuntimeError(
            "national doctrine override did not bind the requested rule."
        )
    args._calibration_year = calibration_year
    args._frs_vintage = str(release.vintage)
    args._doctrine_override_receipt = overrides
    # An occupied ``--out`` is refused in ``_national_main`` before the attempt
    # opens (``refuse_occupied_national_output``), so a refused run leaves
    # nothing in the first candidate's directory.
    config = UKNationalBuildConfig(
        calibration_year=calibration_year,
        time_period=time_period,
        source_year=national_role.source_year(
            args.source_year, time_period=str(release.time_period)
        ),
        doctrine=doctrine,
        doctrine_overrides=overrides,
        allow_unpinned_feed=bool(args.allow_unpinned_feed),
    )
    sources = {
        "uk_spine": input_h5,
        "uk_spine_evidence": sidecar_path,
        "uk_spine_gates": gates_path,
        "uk_ledger_facts": args.ledger_facts,
    }
    optional = []
    for name, path in (
        ("uk_measure_exclusions", args.measure_exclusions),
        ("uk_frozen_register", args.register_json),
    ):
        if path is not None:
            sources[name] = path
            optional.append(name)
    national = uk_national_graph(
        config,
        spine=spine,
        spine_population="uk.full.spine_checkpoint",
        optional_target_sources=tuple(optional),
        review_date=args.review_date.isoformat(),
        posture=posture,
        ledger_pins={
            "facts_sha256": args.ledger_facts_sha256,
            "manifest_sha256": args.ledger_manifest_sha256,
        },
    )
    kernels = KernelRegistry()
    register_uk_full_kernels(
        kernels,
        progress_callback=None if args.dry_run else _solve_observer(args, telemetry),
    )
    register_uk_national_kernels(kernels)
    compile_graph(national.graph)
    source_pins = {
        "input_h5": {
            "sha256": pins["dataset"]["sha256"],
            "size_bytes": int(pins["dataset"]["size_bytes"]),
        },
        "ledger_facts": _ledger_facts_pin(Path(args.ledger_facts)),
    }
    bindings = {
        "schema": "microcosm.uk.national-build-request.v1",
        "release_role": posture.role,
        "release_id": posture.release_id,
        "configuration": config.payload(),
        "review_date": args.review_date.isoformat(),
        "engine_identity": engine_identity,
        "inputs": inputs,
        "targets": {"ledger": dict(source_pins["ledger_facts"])},
    }
    if attempt is not None:
        state = attempt["state"]
        attempt["code_pin"] = git_code_pin(REPOSITORY)
        state.input_pins_digest = role_pins_digest(source_pins)
        append_phase(state, "configured")
        append_phase(state, "input_sha_verified")
        append_phase(state, "input_loaded")
        append_phase(state, "input_sidecar_bound")
    return PreparedUKNationalBuild(
        national,
        kernels,
        sources,
        bindings,
        pins,
        inputs,
        sidecar_path,
        gates_path,
        engine_identity,
        source_pins,
        household_base=household_base,
        household_base_save_path=household_base_save_path,
    )


def _run_national_household_base_stage(
    args: argparse.Namespace,
    frame,
    sidecar: Mapping[str, object],
    *,
    sidecar_path: Path,
    release_id: str,
    vintage: str,
) -> tuple[StageResult, Path]:
    """Run stage ``calibration.household_base`` for the national build.

    Its runs are never a release candidate and never reduced (the national
    role refuses ``--sample-fraction`` other than 1.0), and run the entries
    for the national build (``uk_national_role``). The stage is saved under
    ``--out`` beside where the driver writes the calibration part file
    (:func:`national_household_base_paths`).
    """

    from .calibration_run import load_household_base_check_results
    from .graph_national import NATIONAL_CHECK_CONDITIONS
    from .household_base_checks import household_base_evidence

    return _run_household_base_stage(
        args,
        household_base_evidence(
            frame,
            sidecar=sidecar,
            spine_check_results=load_household_base_check_results(
                sidecar_path, sidecar
            ),
            role="national",
            review_date=args.review_date,
            local_release_candidate=False,
        ),
        release_id=release_id,
        paths=lambda out: national_household_base_paths(out, vintage=vintage),
        release_candidate=False,
        reduced_build=None,
        conditions=NATIONAL_CHECK_CONDITIONS,
    )


def _run_household_base_stage(
    args: argparse.Namespace,
    evidence: EvidenceContext,
    *,
    release_id: str,
    paths: Callable[[Path], tuple[Path, Path]],
    release_candidate: bool,
    reduced_build: ReducedBuild | None,
    conditions: Mapping[str, bool],
) -> tuple[StageResult, Path]:
    """Run and save stage ``calibration.household_base`` on ``evidence``
    (``household_base_checks.household_base_evidence``).

    ``paths`` maps a build folder to the calibration part file and the save
    file under it. The stage runs under ``--out``; a dry run runs it in a
    temporary folder it then removes, so it writes nothing under ``--out``.

    Returns:
        The stage's result and where it was saved (for a dry run, a path that
        no longer exists, which no driver carries).

    Raises:
        StageBlockedError: An entry blocks; the part file is written,
            stopped at the stage.
    """

    from .calibration_run import run_household_base_stage

    def run(out: Path) -> tuple[StageResult, Path]:
        results_path, save_path = paths(out)
        return (
            run_household_base_stage(
                evidence,
                release_id=release_id,
                results_path=results_path,
                save_path=save_path,
                release_candidate=release_candidate,
                reduced_build=reduced_build,
                conditions=conditions,
            ),
            save_path,
        )

    if getattr(args, "dry_run", False):
        with tempfile.TemporaryDirectory(
            prefix="microcosm-uk-household-base-"
        ) as scratch:
            return run(Path(scratch))
    return run(Path(args.out))


def execute_national_build(
    prepared: PreparedUKNationalBuild,
    args: argparse.Namespace,
    *,
    telemetry=None,
    attempt: dict | None = None,
) -> int:
    """Stage complete files, then publish their completion marker last.

    ``--out`` is the build folder (:mod:`national_build_folder`): the files
    are staged in a temporary folder of the same layout, then published to
    the same places under ``--out``, the completion marker ``build/build.json``
    last.
    """
    if args.dry_run:
        return _execute_national_build(prepared, args)
    from microcosm.build.artifact_files import publish_staged_bundle

    posture = posture_of(args)
    stage_sample(telemetry, sample_fraction=args.sample_fraction)
    output, graph_store = _output_locations(None, args)
    output.parent.mkdir(parents=True, exist_ok=True)
    args.attempt_evidence = graph_store / "uk-national-attempts" / uuid.uuid4().hex
    record: dict = {}
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.national-build-", dir=output.parent
    ) as temporary:
        staged_args = argparse.Namespace(**vars(args))
        staged_args.out = Path(temporary)
        staged_args.graph_store = graph_store
        staged_args.published_out = output
        status = _run_with_graph_inputs(
            _execute_national_build,
            prepared,
            staged_args,
            telemetry=telemetry,
            attempt=attempt,
            record=record,
        )
        staged_root = staged_args.out
        staged_files = build_files_directory(staged_root, posture=posture)
        completion = staged_files / "build.json"
        if not completion.exists():
            materialize_bytes(
                canonical_json(
                    {
                        "schema_version": 1,
                        "kind": "uk_national_build_refused",
                        "request": prepared.bindings,
                        "release_authorized": False,
                        "artifact_permitted": False,
                    }
                ),
                completion,
            )
        # The files directly in the staged artifacts/ and build/ folders and
        # the build record, each published to its own place under --out.
        candidates = [national_build_record_path(staged_root)]
        for directory in (national_artifacts_directory(staged_root), staged_files):
            if directory.is_dir():
                candidates.extend(sorted(directory.iterdir()))
        staged = {
            (
                "manifest"
                if path == completion
                else path.relative_to(staged_root).as_posix()
            ): path
            for path in candidates
            if path.is_file()
        }
        destinations = {
            role: output / path.relative_to(staged_root)
            for role, path in staged.items()
        }
        publish_staged_bundle(staged, destinations, completion_role="manifest")
    if status == 0:
        dataset = national_artifacts_directory(output) / record["dataset_name"]
        print(
            f"UK national build: {dataset}; the release verdict is "
            "tools/certify_build.py's.",
            file=sys.stderr,
        )
    if attempt is not None:
        _close_national_attempt(
            args,
            attempt,
            output=output,
            status=status,
            record=record,
            telemetry=telemetry,
        )
    return status


def _execute_national_build(
    prepared: PreparedUKNationalBuild,
    args: argparse.Namespace,
    *,
    telemetry=None,
    attempt: dict | None = None,
    record: dict | None = None,
) -> int:
    from microcosm.build.gate_battery import GateBatteryBlockedError
    from microcosm.build.logbook import canonical_json_bytes
    from microcosm.diagnostics import DiagnosticsWriteFailure

    from .diagnostics import write_uk_calibration_diagnostics
    from .target_support import write_uk_target_support_sidecars

    national, kernels, sources = prepared.national, prepared.kernels, prepared.sources
    if args.dry_run:
        print(json.dumps(national.operation_inventory(), indent=2))
        return 0
    posture = posture_of(args)
    state: AttemptState | None = None if attempt is None else attempt["state"]
    record = {} if record is None else record
    execution = record.setdefault("graph_execution", {})
    vintage = args._frs_vintage
    paths = output_paths(args.out, posture=posture, vintage=vintage)
    published = output_paths(
        Path(getattr(args, "published_out", args.out)),
        posture=posture,
        vintage=vintage,
    )
    record["dataset_name"] = paths["dataset"].name
    # The build folder's layout: every file in build/ but the dataset, in
    # artifacts/, and the build record, at the top.
    files = _build_files(args)
    for directory in (files, paths["dataset"].parent):
        directory.mkdir(parents=True, exist_ok=True)
    store = ContentStore(args.graph_store or files / ".graph-store")
    graph = national.graph
    _save_graph_presentation(graph, args, scope="national")
    materialize_bytes(graph_to_json(graph).encode(), files / "graph.json")
    materialize_bytes(
        canonical_json(national.operation_inventory()), files / "operations.json"
    )
    materialize_bytes(
        canonical_json(_attempt_request(prepared.bindings, state, telemetry)),
        args.attempt_evidence / "request.json",
    )
    build_id = "dry-run" if state is None else state.build_id
    resume = args.resume
    # 1. The bound checkpoint: its provenance artifact is the solve's admission.
    stage(telemetry, "input_loading", "started")
    checkpoint = _run_graph_with_progress(
        compile_graph(_through(graph, "uk.full.spine_checkpoint")),
        retain_populations=("uk.full.spine_checkpoint",),
        sources=sources,
        store=store,
        kernels=kernels,
        resume=resume,
        execution=execution,
    )
    _persist_checkpoint(
        checkpoint,
        store,
        args,
        "uk.full.spine_checkpoint",
        graph=_through(graph, "uk.full.spine_checkpoint"),
    )
    resume = "require" if args.resume == "require" else "auto"
    spine_frame = checkpoint.population("uk.full.spine_checkpoint")
    stage(
        telemetry,
        "input_loading",
        "completed",
        entity_row_counts={
            entity: int(len(spine_frame.table(entity)))
            for entity in spine_frame.entities
        },
    )
    # Nothing reads the loaded checkpoint again: each later run loads its own.
    # It goes now, so the targets run and the solve do not hold a second spine.
    del spine_frame, checkpoint
    # 2. The register: compiled inside the graph, frozen beside the outputs.
    stage(telemetry, "target_compilation", "started")
    targets = _run_graph_with_progress(
        compile_graph(_through(graph, NATIONAL_TARGETS_NODE)),
        retain_populations=(),
        sources=sources,
        store=store,
        kernels=kernels,
        resume=resume,
        execution=execution,
    )
    _persist_checkpoint(
        targets, store, args, "targets", graph=_through(graph, NATIONAL_TARGETS_NODE)
    )
    registry_document = json.loads(
        graph_payload(targets, store, NATIONAL_TARGETS_NODE, "registry")
    )
    national_registry = registry_from_payload(registry_document["national_registry"])
    band_edge_registry = registry_from_payload(registry_document["band_edge_registry"])
    stage(
        telemetry,
        "target_compilation",
        "completed",
        compiled_target_count=len(band_edge_registry.specs),
        active_target_count=len(national_registry.specs),
    )
    # The frozen register is the scorer's input: the same artifact this run
    # solved against, by content hash; the full compiled register beside it
    # keeps the band edges a pruned scoring surface must never redraw (#803).
    national_registry.to_json(paths["national_registry"])
    band_edge_registry.to_json(paths["contract_registry"])
    source_year = national.config.source_year
    run_config = national_run_config(
        posture=posture,
        config=national.config,
        registry_document=registry_document,
        driver_parameters=rowwise_parameters(args, source_year=source_year),
    )
    if state is not None:
        state.identity_digest = hashlib.sha256(
            canonical_json_bytes(run_config)
        ).hexdigest()
        append_phase(state, "targets_bound")
    inputs = {
        "national_registry": national_registry,
        "band_edge_registry": band_edge_registry,
        "calibration_year": int(registry_document["calibration_year"]),
        "measure_exclusions": dict(registry_document["measure_exclusions"]),
        "chronicle_provenance": dict(registry_document["chronicle_provenance"]),
    }
    record["inputs"] = inputs
    record["reference"] = national_role.reference_arguments(args)
    # 3. The solve and the seam battery, evaluated in the graph.
    stage(
        telemetry,
        "calibration",
        "started",
        epochs=int(args.epochs),
        epoch_every=staging_epoch_every(args),
    )
    manifest = _run_graph_with_progress(
        compile_graph(_through(graph, NATIONAL_GATES_NODE)),
        retain_populations=(national.population,),
        sources=sources,
        store=store,
        kernels=kernels,
        resume=resume,
        execution=execution,
    )
    _persist_checkpoint(
        manifest,
        store,
        args,
        "numerical",
        graph=_through(graph, "uk.full.gates.calibrated"),
    )
    _materialize_evidence(manifest, store, files)
    _require_gate_kernel_completed(manifest, NATIONAL_GATES_NODE)
    if state is not None:
        append_phase(state, "national_calibration_solved")
    frame = manifest.population(national.population)
    result, problem = national_result_from_manifest(
        manifest, store, frame=frame, registry_document=registry_document
    )
    # The support floor drops rows on the frame (microcosm#1095 U3): the
    # diagnostics and the build record describe the rows the problem solved
    # and every exclusion it bound; the written register stays the approved
    # one, the scoring surface a frozen-register check re-derives.
    inputs["measure_exclusions"] = solved_national_measure_exclusions(
        registry_document, problem.bindings
    )
    solved_registry = solved_national_registry(
        registry_document, inputs["measure_exclusions"]
    )
    evidence = json.loads(
        graph_payload(manifest, store, NATIONAL_GATES_NODE, "calibration_evidence")
    )
    stage(
        telemetry,
        "calibration",
        "completed",
        target_count=len(solved_registry.specs),
        entity_row_counts={
            entity: int(len(frame.table(entity))) for entity in frame.entities
        },
    )
    # 4. The seam diagnostics, written through the seam writer with the
    # build block; the digest is measured from the file, never declared.
    sidecar = json.loads(prepared.sidecar_path.read_text(encoding="utf-8"))
    spine_provenance = spine_provenance_from_sidecar(prepared.sidecar_path, sidecar)
    input_posture = {
        "tier": "staging_candidate",
        "sha256": prepared.source_pins["input_h5"]["sha256"],
        "size_bytes": prepared.source_pins["input_h5"]["size_bytes"],
    }
    build_block = {
        "build_id": build_id,
        "code_pin": "unresolved-local-git-code-pin"
        if attempt is None
        else str(attempt["code_pin"]),
        "runtime": runtime_provenance(),
        "source_pins": dict(prepared.source_pins),
        "ledger": run_config["ledger"],
        "input_posture": input_posture,
        "doctrine": run_config["doctrine"],
        "doctrine_overrides": run_config["doctrine_overrides"],
        "measure_exclusions": inputs["measure_exclusions"],
        "measure_resolution": evidence["calibration"].get("measure_resolution"),
        "register": evidence["register"],
        "spine_provenance": spine_provenance,
    }
    stage(telemetry, "diagnostics", "started")
    diagnostics_outcome = write_uk_calibration_diagnostics(
        result,
        paths["calibration_diagnostics"],
        frame,
        target_geography_levels=evidence["target_geography_levels"],
        target_registry=solved_registry,
        build=build_block,
    )
    if isinstance(diagnostics_outcome, DiagnosticsWriteFailure):
        raise RuntimeError(
            "UK release validation requires calibration diagnostics, but their "
            f"canonical write failed [{diagnostics_outcome.error_code}]: "
            f"{diagnostics_outcome.message}"
        )
    diagnostics_sha = diagnostics_outcome.sha256
    if state is not None:
        append_phase(state, "diagnostics_written")
    stage(
        telemetry,
        "diagnostics",
        "completed",
        target_count=len(evidence["diagnostics"]),
    )
    # 5. The solve's compiled system beside the diagnostics, before the
    # terminal battery, so a blocked attempt keeps its anatomy readable.
    stage(telemetry, "target_support_sidecars", "started")
    sidecars = write_uk_target_support_sidecars(result, files)
    if state is not None:
        append_phase(state, "target_support_sidecars_written")
    stage(
        telemetry,
        "target_support_sidecars",
        "completed",
        files=sorted(str(path.name) for path in sidecars.values()),
    )
    # 6. The calibration part's checks: terminal_gates.json from the
    # household-base stage the preparation ran and the graph's stage report,
    # then the part file, finished from both saved stages, which stops the
    # build on a block.
    stage(telemetry, "release_check_evaluation", "started")
    gate_report_path = paths["terminal_gates"]
    part_file_path, _ = national_household_base_paths(args.out, vintage=vintage)
    published_part_file, _ = national_household_base_paths(
        Path(getattr(args, "published_out", args.out)), vintage=vintage
    )
    try:
        gate_report = finish_uk_national_checks(
            manifest,
            store,
            household_base=prepared.household_base,
            household_base_save_path=prepared.household_base_save_path,
            report_path=gate_report_path,
            results_path=part_file_path,
            feed_results_path=national_feed_part_path(args.out, vintage=vintage),
            allow_unpinned_feed=bool(args.allow_unpinned_feed),
            release_id=posture.release_id,
            diagnostics_sha256=diagnostics_sha,
            posture=posture,
        )
    except GateBatteryBlockedError as blocked:
        record["blocking_failures"] = list(blocked.failures)
        written = json.loads(gate_report_path.read_text(encoding="utf-8"))
        # The verdicts are the part file's, which finishing the part wrote.
        gate_rows, positions = _check_results_rows(part_file_path)
        record["gate_report"] = written
        record["gate_statuses"] = gate_statuses({"gates": gate_rows})
        record["gate_block"] = GateBlock.of(
            blocked.phase,
            blocked.blocking_gate_ids
            or [
                gate_id
                for gate_id, row in gate_rows.items()
                if row.get("status") not in {"passed", "not_applicable"}
            ],
            blocking_failure_count=len(blocked.failures),
        )
        if state is not None:
            _apply_graph_gate_verdicts(
                state, gate_rows, published_part_file, outcome_index=positions
            )
            append_phase(state, "calibration_gates_evaluated")
            append_phase(state, "candidate_blocked")
        stage(
            telemetry,
            "release_check_evaluation",
            "completed",
            check_count=len(gate_rows),
            gate_statuses=record["gate_statuses"],
            blocking_failure_count=len(blocked.failures),
        )
        print(
            "Calibration-seam battery blocked the national artifact; evidence "
            f"bundle written, no H5: {blocked.failures[:5]}",
            file=sys.stderr,
        )
        return 1
    gate_rows = gate_report["gates"]
    record["gate_report"] = gate_report
    if state is not None:
        _apply_graph_gate_verdicts(state, gate_rows, published["terminal_gates"])
        append_phase(state, "calibration_gates_evaluated")
    stage(
        telemetry,
        "release_check_evaluation",
        "completed",
        check_count=len(gate_rows),
    )
    # 7. The H5, then the graph's readback of it.
    stage(telemetry, "candidate_h5_creation", "started")
    # The release boundary (microcosm#1063 c9): the reviewed export exclusions
    # leave the candidate here, with the national line's geographic clone
    # indices (microcosm#931), and the graph readback expects the same. The
    # weights are written at the dataset's year, so policyengine-uk's own
    # projection returns the solved weights at the solve year (microcosm#796
    # A19); the solve, its gates and its evidence keep the solved weights.
    solve_year = int(registry_document["calibration_year"])
    write_uk_national_frame(
        uk_dataset_year_frame(
            uk_release_export_frame(frame, line="national"), solve_year=solve_year
        ),
        paths["dataset"],
    )
    if state is not None:
        append_phase(state, "staging_h5_written")
    stage(
        telemetry,
        "candidate_h5_creation",
        "completed",
        size_bytes=paths["dataset"].stat().st_size,
    )
    continued = add_uk_national_readback(
        graph, population=national.population, solve_year=solve_year
    )
    final = _run_graph_with_progress(
        compile_graph(continued),
        retain_populations=(),
        sources={**sources, "exported_dataset": paths["dataset"]},
        store=store,
        kernels=kernels,
        resume="auto",
        execution=execution,
    )
    _persist_checkpoint(final, store, args, "final", graph=continued)
    _save_graph_presentation(continued, args, scope="national")
    materialize_bytes(graph_to_json(continued).encode(), files / "graph.json")
    materialize_bytes(
        canonical_json(replace(national, graph=continued).operation_inventory()),
        files / "operations.json",
    )
    _require_gate_kernel_completed(final, NATIONAL_READBACK_NODE)
    readback = json.loads(
        graph_payload(final, store, NATIONAL_READBACK_NODE, "readback")
    )
    if not readback["passed"]:
        raise RuntimeError(
            "UK national H5 readback failed: " + "; ".join(readback["failures"])
        )
    final.save(files / "build.graph.json")
    _materialize_evidence(final, store, files)
    # 8. The build record the release-cut certifier reads.
    stage(telemetry, "build_record_creation", "started")
    artifacts = {
        "staging_h5": {
            "path": str(published["dataset"]),
            "sha256": file_artifact(paths["dataset"])["sha256"],
        },
        "diagnostics_json": {
            "path": str(published["calibration_diagnostics"]),
            "sha256": diagnostics_sha,
        },
        "terminal_gate_json": {
            "path": str(published["terminal_gates"]),
            "sha256": file_artifact(gate_report_path)["sha256"],
        },
    }
    graph_keys = {
        node_id: dict(receipt.opaque_artifacts)
        for node_id, receipt in final.nodes.items()
    }
    build_record = national_build_record(
        posture=posture,
        build_id=build_id,
        run_config=run_config,
        source_pins=prepared.source_pins,
        input_posture=input_posture,
        spine_provenance=spine_provenance,
        register=evidence["register"],
        calibration=evidence["calibration"],
        gate_report=gate_report,
        artifacts=artifacts,
        staging_delivery=staging_delivery(telemetry),
        graph={"artifacts": graph_keys, "readback": readback},
        # Certification writes its record beside the build's other files.
        certification_path=_build_files(args, published=True)
        / f"{paths['dataset'].stem}.release_certification.json",
    )
    _with_stage_resources(args, build_record)
    _write_json(paths["build_record"], build_record)
    if state is not None:
        append_phase(state, "build_record_written")
        state.artifact_location = local_artifact_reference(
            published["dataset"], repository_hint=REPOSITORY
        )
    stage(
        telemetry,
        "build_record_creation",
        "completed",
        size_bytes=paths["build_record"].stat().st_size,
    )
    # 9. The national manifest over the seam-shaped evidence.
    diagnostics = json.loads(paths["calibration_diagnostics"].read_text())
    manifest_payload = national_role.national_manifest(
        args,
        posture=posture,
        build_id=build_id,
        build_record=build_record,
        build_record_path=paths["build_record"],
        gate_report=gate_report,
        diagnostics=diagnostics,
        inputs=inputs,
        doctrine_overrides=national.config.doctrine_overrides,
        output_paths=paths,
        input_artifact=prepared.inputs["dataset"],
        source_year=source_year,
        reported_paths=published,
        graph={"artifacts": graph_keys, "readback": readback},
    )
    manifest_payload["execution"] = _graph_execution(
        args, execution, bindings=prepared.bindings
    )
    materialize_bytes(json_text(manifest_payload).encode(), paths["manifest"])
    record["manifest"] = manifest_payload
    record["build_record"] = build_record
    completion = {
        "schema_version": 1,
        "kind": "uk_national_build_completion",
        "release_role": posture.role,
        "release_id": posture.release_id,
        "build_id": build_id,
        "dataset": {
            **file_artifact(paths["dataset"]),
            "path": str(published["dataset"]),
        },
        "build_record": {
            **file_artifact(paths["build_record"]),
            "path": str(published["build_record"]),
        },
        "rowwise_candidate_manifest": {
            **file_artifact(paths["manifest"]),
            "note": "staging receipts are appended after publication",
        },
        "graph": {"artifacts": graph_keys, "readback": readback},
        "release_authorized": False,
    }
    materialize_bytes(canonical_json(completion), files / "build.json")
    return 0


def _national_attempt_stages_its_own_bundle(outcome: RunOutcome) -> bool:
    """Whether a national attempt with ``outcome`` stages its own bundle.

    Only an attempt its checks stopped does (tracker task 3.1 · 6): a finished
    attempt is staged once, by the UK driver's ``stage`` step, with its
    verification report. Builds of earlier commits staged every finished
    attempt themselves; the re-stage command
    (``tools/stage_uk_rowwise_candidate.py``) still reads those builds' own
    hand-overs.
    """

    return outcome is RunOutcome.BLOCKED


def _close_national_attempt(
    args: argparse.Namespace,
    attempt: dict,
    *,
    output: Path,
    status: int,
    record: dict,
    telemetry,
) -> None:
    """Evaluate, close the telemetry, spool the row; stage a stopped attempt.

    A finished attempt stages no bundle of its own: the UK driver's
    ``stage`` step stages the verified release folder with its verification
    report (``tools/run_uk_cut.py``). Only an attempt its checks stopped
    stages its bundle here; in this path none reaches the hand-over, since a
    blocked build returns before it sets a manifest, and an attempt without
    one stages its failure evidence instead.

    The seam's order: the manifest and any staged bundle's hand-over first,
    then the comparison with the reference, which waits for no upload and runs before
    the telemetry completes, then the build record and the manifest rewritten
    with the delivery summary and the sums refreshed. The build record is
    rewritten after the hand-over, so the bundle the emitter holds keeps the
    earlier build record; a re-stage asks the emitter for that hand-over's
    outcome (the manifest's ``staged_dataset_handover``) rather than hand
    over the changed directory again.
    """
    from microcosm.build.staging_v2 import validate_staging_delivery

    posture = posture_of(args)
    state: AttemptState = attempt["state"]
    _stage_graph_execution(telemetry, record)
    manifest = record.get("manifest")
    classified = classify_return(status, record.get("gate_block"))
    paths = output_paths(output, posture=posture, vintage=args._frs_vintage)
    # Every file but the dataset and the build record is in build/.
    files = build_files_directory(output, posture=posture)
    if manifest is not None:
        append_phase(state, "published")
        args._gate_report = record["gate_report"]
        staged: StagedBundleHandOver | None = None
        if _national_attempt_stages_its_own_bundle(classified.outcome):
            staged = stage_dataset(
                args,
                manifest=manifest,
                output_paths=paths,
                run_id=state.build_id if telemetry is None else telemetry.run_id,
                staging_bundle=telemetry,
                build_id=state.build_id,
            )
            append_phase(state, STAGED_DATASET_PHASES[staged.delivery["status"]])

        def may_rewrite(path: Path) -> bool:
            return staged is None or not _kept_for_emitter(staged, path)

        evaluation = national_role.evaluate_against_reference(
            args,
            reference=record.get("reference"),
            inputs=record["inputs"],
            output_paths=paths,
            telemetry=telemetry,
            calibration_year=int(record["inputs"]["calibration_year"]),
            out_dir=files,
        )
        try:
            _close_staging(args, telemetry, classified, record)
        finally:
            delivery = staging_delivery(telemetry)
            if staged is None:
                manifest["staging_delivery"] = delivery
            else:
                _record_staged_dataset(manifest, staged, delivery)
            manifest["evaluation"] = evaluation
            if evaluation.get("status") == "completed":
                manifest["outputs"]["score_receipt"] = evaluation["receipt"]
            # Only files the emitter copied, or that are not in the bundle,
            # may change now. The manifest records the build record's digest,
            # so the build record changes only with the manifest.
            rewritten: dict[str, Path] = {}
            if may_rewrite(paths["manifest"]):
                if may_rewrite(paths["build_record"]):
                    build_record = json.loads(paths["build_record"].read_text())
                    build_record["staging_delivery"] = validate_staging_delivery(
                        delivery
                    )
                    _with_stage_resources(args, build_record)
                    _write_json(paths["build_record"], build_record)
                    manifest["outputs"]["build_record"] = national_role.artifact_info(
                        paths["build_record"]
                    )
                    manifest["build_record"] = {
                        "path": str(paths["build_record"]),
                        "sha256": manifest["outputs"]["build_record"]["sha256"],
                    }
                    rewritten["build_record"] = paths["build_record"]
                replace_manifest(paths["manifest"], manifest)
                rewritten["rowwise_candidate_manifest"] = paths["manifest"]
            # The sums file lists the bundle by name, as it is staged; the
            # build record is listed with the files in build/.
            sums_path = files / SHA256SUMS_FILENAME
            if sums_path.is_file() and may_rewrite(sums_path):
                if "build_record" in rewritten:
                    refresh_sha256sums_entry(
                        files,
                        paths["build_record"].name,
                        path=paths["build_record"],
                    )
                if evaluation.get("status") == "completed":
                    national_role.list_sha256sums_entry(
                        files, paths["score_receipt"].name
                    )
                if "rowwise_candidate_manifest" in rewritten:
                    refresh_sha256sums_entry(files, MANIFEST_FILENAME)
            if rewritten and may_rewrite(files / "build.json"):
                _refresh_completion(files, rewritten)
    else:
        from .orrery_inputs import stage_graph_evidence

        stage_graph_evidence(
            args,
            files,
            run_id=state.build_id if telemetry is None else telemetry.run_id,
            build_id=state.build_id,
        )
        _close_staging(args, telemetry, classified, record)
    spool_path = record_candidate_attempt(
        state=state,
        started_at=attempt["started_at"],
        started_ts=attempt["started_ts"],
        seed=args.seed,
        code_pin=str(attempt["code_pin"]),
        disposition=classified.disposition,
        predecessor=attempt["predecessor"],
        spool_dir=files / "logbook-spool",
        rung="f100",
        pipeline=posture.pipeline,
    )
    print(f"Wrote Logbook row: {spool_path}", file=sys.stderr)
    if manifest is not None:
        print(json_text(manifest), end="")


def _run_with_telemetry(
    args: argparse.Namespace, *, build_id: str, operation: Callable[[], int]
) -> int:
    """Report the command's actual outcome, then release its telemetry handle.

    The run's first event carries its resource plan, which its records keep
    too (``args._resource_plan``). A ``MICROCOSM_MEMORY_BUDGET`` or
    ``MICROCOSM_MAX_CORES`` that :mod:`~microcosm.build.host_resources`
    refuses stops the command before its telemetry starts. Each outcome
    reaches the adapter whether or not its emitter runs, so the step open
    when the build ends gets its figures.
    """
    plan = _calibration_resource_plan(args, host_resources.report_resource_budget(args))
    args._resource_plan = plan
    emitter = start_telemetry_emitter(
        args,
        build_id=build_id,
        pipeline=posture_of(args).pipeline,
        run_kind="dry_run" if args.dry_run else "calibration",
        resource_plan=plan,
        close_service_on_finish=False,
    )
    emitter.transition_stage(
        "preflight",
        message=f"Validating UK {posture_of(args).role} build inputs and configuration.",
    )
    try:
        status = operation()
    except BaseException as error:
        # The attempt's own close-out has normally closed the emitter with its
        # classification already; an error raised before the attempt took over
        # (its preflight digest, say) is classified the same way here.
        classified = classify_failure(error)
        if classified.block is not None:
            emitter.block(
                phase=classified.block.phase,
                blocking_gate_ids=list(classified.block.blocking_gate_ids),
                blocking_failure_count=classified.block.blocking_failure_count,
                gate_statuses=classified.block.gate_statuses,
            )
        else:
            emitter.fail(
                error,
                failure_class=classified.failure_class or "build_failure",
                error_code=classified.error_code,
            )
        raise
    else:
        if status == 0:
            emitter.complete()
        else:
            # The same vocabulary as the attempt's own close-outs.
            refused = classify_return(status, None)
            emitter.fail(
                RuntimeError(f"UK build returned exit status {status}."),
                failure_class=refused.failure_class,
                error_code=refused.error_code,
            )
        return status
    finally:
        emitter.close()


def _national_main(args: argparse.Namespace) -> int:
    """Run the national build with one telemetry lifecycle."""
    started_at = time.perf_counter()
    started_ts = datetime.now(UTC)
    build_id = new_uk_calibration_attempt_id(timestamp=started_ts)
    return _run_with_telemetry(
        args,
        build_id=build_id,
        operation=lambda: _national_attempt(
            args, build_id=build_id, started_at=started_at, started_ts=started_ts
        ),
    )


def _national_attempt(
    args: argparse.Namespace, *, build_id: str, started_at: float, started_ts: datetime
) -> int:
    """Prepare, execute, and record the national build's artifacts."""
    posture = posture_of(args)
    digest = preflight_digest(posture.pipeline)
    state = AttemptState(
        # The staging run id and Logbook row use the same attempt id.
        build_id=build_id,
        identity_digest=digest,
        input_pins_digest=digest,
        phases_reached=["attempt_started"],
        gate_verdicts={
            "pipeline": {
                "verdict": "running",
                "receipt": "pending-build-scoped-terminal-receipt",
            }
        },
    )
    if args.dry_run:
        try:
            status = national_role.national_dry_run(
                args,
                operation_inventory=lambda: prepare_national_build(
                    args
                ).national.operation_inventory(),
            )
        except BaseException as error:
            fail_staging_run_bundle(None, error)
            raise
        finalize_staging_run_bundle(args, None)
        return status

    try:
        national_role.require_bound_input(args)
        # These checks must precede input loading. The emitter is already
        # running so a refusal is visible as a failed attempt.
        refuse_occupied_national_output(args)
        preflight_staged_dataset(args)
        predecessor = resolve_predecessor(args.logbook_prev_row_digest)
        telemetry = create_staging_run_bundle(args, build_id=state.build_id)
    except BaseException as error:
        fail_staging_run_bundle(None, error)
        raise
    attempt = {
        "state": state,
        "started_at": started_at,
        "started_ts": started_ts,
        "code_pin": "unresolved-local-git-code-pin",
        "predecessor": predecessor,
    }
    try:
        # Before the input is loaded: this role's output check reads the
        # arguments alone.
        _keep_stage_resource_file(args, attempt)
        prepared = prepare_national_build(args, telemetry=telemetry, attempt=attempt)
        return execute_national_build(
            prepared, args, telemetry=telemetry, attempt=attempt
        )
    except KeyboardInterrupt as interrupt:
        # An operator interrupt is a discarded attempt, not a failed one; the
        # seam recorded the row so and re-raised (every terminal disposition
        # records a row), and the staging run closes as failed (INTERRUPTED).
        _record_failure(
            args,
            interrupt,
            state=state,
            attempt=attempt,
            pipeline=posture.pipeline,
            disposition=classify_failure(interrupt).disposition,
        )
        fail_staging_run_bundle(telemetry, interrupt)
        raise
    except Exception as error:
        _record_failure(
            args,
            error,
            state=state,
            attempt=attempt,
            pipeline=posture.pipeline,
            disposition=classify_failure(error).disposition,
        )
        fail_staging_run_bundle(telemetry, error)
        print(f"UK national build failed: {error}", file=sys.stderr)
        return 1


def _keep_stage_resource_file(
    args: argparse.Namespace,
    attempt: dict,
    *,
    prepared: PreparedUKFullBuild | None = None,
) -> None:
    """Keep each step's figures in ``stage-resource-use/<build ID>.json`` in
    the files folder of the real ``--out``, not the temporary folder the
    build runs in, as each step ends: a build stopped for lack of memory
    writes no record, but leaves this file. The published bundle does not
    hold it.

    The attempt opens it once, after every check that can refuse to write
    into ``--out``, and it takes the steps that ended before. An ``--out``
    that :func:`_output_locations` refuses gets no file: one inside a
    declared source folder would change that folder's content key.
    """
    if attempt.get("stage_resource_file") is not None:
        return
    try:
        output, _ = _output_locations(prepared, args)
    except ValueError:
        return
    files = build_files_directory(output, posture=posture_of(args))
    attempt["stage_resource_file"] = keep_stage_resource_file(
        files / STAGE_RESOURCE_USE_DIRECTORY / f"{attempt['state'].build_id}.json"
    )


def _with_stage_resources(args: argparse.Namespace, record: dict) -> dict:
    """``record`` with the run's plan and the figures of each step that has
    ended so far: run metadata, which no output depends on."""
    plan = getattr(args, "_resource_plan", None)
    if plan is not None:
        record["resource_plan"] = plan
    figures = stage_resource_use()
    if figures is not None:
        record["stage_resource_use"] = figures
    return record


def _record_failure(
    args: argparse.Namespace,
    error: BaseException,
    *,
    state: AttemptState,
    attempt: dict,
    pipeline: str,
    prepared: PreparedUKFullBuild | None = None,
    disposition: str = "failed",
) -> None:
    """The failure sidecar and the terminal Logbook row, when the output is safe.

    ``disposition`` is ``failed`` for an error and ``discarded`` for an
    operator interrupt; the dense line passes its ``prepared`` build so the
    output check sees the declared sources.
    """
    try:
        _output_locations(prepared, args)
    except ValueError:
        return
    # A build that failed while it prepared: the step open now ends after
    # this.
    _keep_stage_resource_file(args, attempt, prepared=prepared)
    # The national role's failure files are in its build folder's build/.
    files = _build_files(args)
    materialize_bytes(
        canonical_json(
            {
                "schema": "microcosm.uk.full-build-failure.v1",
                "error_type": type(error).__name__,
                "message": str(error),
                "evidence_directory": str(args.attempt_evidence)
                if hasattr(args, "attempt_evidence")
                else None,
                "release_authorized": False,
            }
        ),
        files / "failure.json",
    )
    if state.spool_path is None:
        record_candidate_error(
            error=error,
            state=state,
            started_at=attempt["started_at"],
            started_ts=attempt["started_ts"],
            seed=args.seed,
            code_pin=str(attempt["code_pin"]),
            predecessor=attempt["predecessor"],
            base_dir=files.resolve(),
            spool_dir=files.resolve() / "logbook-spool",
            # The attempt's rung, its build id's: the spine's, read ahead of
            # preparation and held there to the bound spine's, so a refusal
            # before the spine is bound records it too (microcosm#931).
            rung=getattr(args, "_build_id_rung", None)
            or UK_SAMPLE_RUNG_TOKENS[args.sample_fraction],
            pipeline=pipeline,
            disposition=disposition,
        )


def _dry_run(args: argparse.Namespace) -> int:
    """Plan without solving or writing.

    With ``--candidate-clone-counts`` (a spine request only), the spine
    request is planned once per candidate, each as its own ``--n-clones``:
    the dense line's K is its spine's (microcosm#931).
    """
    counts = args.candidate_clone_counts
    if counts is None:
        return execute_full_build(prepare_full_build(args), args)
    inventories = []
    for count in counts:
        planned = argparse.Namespace(**vars(args))
        planned._candidate_clone_count = int(count)
        prepared = prepare_full_build(planned)
        inventories.append(
            {"n_clones": int(planned.n_clones), **prepared.full.operation_inventory()}
        )
    print(json.dumps(inventories, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one UK build; a SIGTERM is recorded like Ctrl-C, then exits 143."""
    with raise_on_sigterm():
        try:
            return _main(argv)
        except BuildTerminatedError as terminated:
            raise SystemExit(terminated.exit_code) from terminated


def _main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_cli_args(args)
    posture = posture_of(args)
    if posture.role == "national":
        # The national line: the bound checkpoint solved as bound under the
        # national doctrine, on the same graph (microcosm#823 line).
        return _national_main(args)
    if args.candidate_clone_counts is not None and not args.dry_run:
        raise ValueError("--candidate-clone-counts is valid only with --dry-run.")
    started_at = time.perf_counter()
    started_ts = datetime.now(UTC)
    # The id carries the spine's rung, read ahead of preparation, which
    # refuses an attempt whose label is not its bound spine's (microcosm#931).
    args._build_id_rung = _spine_rung_token(args)
    build_id = new_candidate_build_id(
        seed=args.seed, timestamp=started_ts, rung=args._build_id_rung
    )
    return _run_with_telemetry(
        args,
        build_id=build_id,
        operation=lambda: _dense_attempt(
            args, build_id=build_id, started_at=started_at, started_ts=started_ts
        ),
    )


def _dense_attempt(
    args: argparse.Namespace, *, build_id: str, started_at: float, started_ts: datetime
) -> int:
    """Prepare, execute, and record the dense build's artifacts."""
    posture = posture_of(args)
    digest = preflight_digest(posture.pipeline)
    state = AttemptState(
        build_id=build_id,
        identity_digest=digest,
        input_pins_digest=digest,
        phases_reached=["attempt_started"],
        gate_verdicts={
            "pipeline": {
                "verdict": "running",
                "receipt": "pending-build-scoped-terminal-receipt",
            }
        },
    )
    if args.dry_run:
        # Dry runs plan without solving or writing and record no Logbook row,
        # but their hosted telemetry still has a complete lifecycle.
        try:
            status = _dry_run(args)
        except BaseException as error:
            fail_staging_run_bundle(None, error)
            raise
        finalize_staging_run_bundle(args, None)
        return status

    try:
        # The credential and chain checks still precede input loading, while
        # the emitter records their failures; a second build's occupied
        # --out is refused first, before anything is written into it.
        refuse_occupied_solve_reuse_output(args)
        preflight_staged_dataset(args)
        predecessor = resolve_predecessor(args.logbook_prev_row_digest)
        telemetry = create_staging_run_bundle(args, build_id=state.build_id)
    except BaseException as error:
        fail_staging_run_bundle(None, error)
        raise
    attempt = {
        "state": state,
        "started_at": started_at,
        "started_ts": started_ts,
        "code_pin": "unresolved-local-git-code-pin",
        "predecessor": predecessor,
    }
    prepared = None
    try:
        prepared = prepare_full_build(args, telemetry=telemetry, attempt=attempt)
        return execute_full_build(prepared, args, telemetry=telemetry, attempt=attempt)
    except KeyboardInterrupt as interrupt:
        # As on the national line: a discarded row, the staging run failed,
        # the interrupt re-raised.
        _record_failure(
            args,
            interrupt,
            state=state,
            attempt=attempt,
            pipeline=posture.pipeline,
            prepared=prepared,
            disposition=classify_failure(interrupt).disposition,
        )
        fail_staging_run_bundle(telemetry, interrupt)
        raise
    except Exception as error:
        _record_failure(
            args,
            error,
            state=state,
            attempt=attempt,
            pipeline=posture.pipeline,
            prepared=prepared,
            disposition=classify_failure(error).disposition,
        )
        fail_staging_run_bundle(telemetry, error)
        print(f"UK full build failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
