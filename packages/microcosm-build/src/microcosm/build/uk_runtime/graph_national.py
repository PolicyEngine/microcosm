"""The UK national release role on the shared executable graph.

The certified national line (microcosm#823) used to run through the
calibration seam library, an in-process pipeline the graph driver dispatched
to before preparing any graph. This module composes the same computation as
graph nodes over the bound spine checkpoint, so the national and the dense
line share one executor, one content store and one evidence discipline:

* ``uk.full.national_targets`` compiles the national register from the
  pinned Chronicle artifact (measure exclusions, band edges, the optional
  frozen scoring register); no ladder and no local surface.
* ``uk.full.national_problem`` refuses a bound spine the national line cannot
  build on (one that is not geography-first, or not of one geographic clone;
  microcosm#931), then resolves the engine measures on the bound frame,
  materialises the register and encodes one ordered problem whose bindings
  carry the national doctrine's loss weights, mass reason and bounds.
* ``uk.full.dense`` / ``uk.full.calibrated`` are the existing calibration
  nodes; the dense node's admission is the bound spine's provenance
  artifact rather than a source preflight battery, because the national
  line runs no pre-solve battery (its source and reference gates belong to
  the release-cut certification producer).
* ``uk.full.gates.calibrated`` evaluates the calibration-seam gate scope on
  the calibrated population and stores the calibration manifest block and
  the per-target diagnostic rows beside the phase report.

The driver (:mod:`.full_build_cli`) materialises the seam-shaped files from
those artifacts: the diagnostics through the seam writer, the battery
replayed from the stored phase report, the H5, the build record,
the registries and the manifest (:mod:`.national_role`).
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np

from microcosm.build.check_run import StageResult
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import (
    EvidenceContext,
    GatePhaseReport,
    _gates_binding_payload,
    _json_safe,
    gate_phase_report_payload,
    part_manifest,
)
from microcosm.build.target_materialization import assert_calibration_input_finite
from microcosm.calibrate import TargetRegistry, build_constraint_matrix
from microcosm.calibrate.artifacts import (
    PROBLEM_TYPE,
    RESULT_TYPE,
    SOLUTION_TYPE,
    decode_calibration_result,
    decode_problem,
    decode_solution,
    encode_problem,
)
from microcosm.frame import Frame, WeightKind
from microcosm.graph import (
    ArtifactInput,
    ArtifactOutput,
    ArtifactType,
    Capabilities,
    Determinism,
    Graph,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    KernelRole,
    Node,
    SourceRef,
    compile_graph,
    source_hash,
)
from microcosm.graph.canonical import canonical_json

from ..check_registry import check_bindings
from . import (
    calibration_run,
    full_measure,
    full_targets,
    ledger_targets,
    loss_families,
    measure_simulation,
    national_calibration,
    national_doctrine,
)
from . import support_floor as support_floor_rules
from .battery_bindings import UK_CHRONICLE_FEED_PIN_MISMATCHES, uk_gate_registry_modules
from .cgt_projection import UK_CGT_PROJECTION_ARTIFACT_KEY
from .content_identity import uk_frame_content_identity
from .diagnostics import uk_target_geography_levels
from .full_targets import CHRONICLE_SOURCE_CODEC, load_uk_national_target_inputs
from .graph_build import SPINE_PROVENANCE_TYPE
from .graph_calibration import (
    UKCalibrationNodes,
    UKGraphCalibrationConfig,
    uk_calibration_nodes,
)
from .graph_check_runs import (
    CHECK_RESULTS_STAGE_TYPE,
    NODE_RUN_RELEASE_ID,
    finish_part,
    run_stage_in_node,
)
from .graph_population import context_frame, population_columns, population_slices
from .graph_targets import (
    register_uk_source_codecs,
    registry_from_payload,
    registry_payload,
)
from .local_rowwise import UKRowwiseNationalRows
from .measure_simulation import UKMeasureResolver
from .national_calibration import (
    CalibrationFrameAdapter,
    national_calibration_mass_reason,
)
from .national_doctrine import UKNationalSolveDoctrine, uk_national_target_loss_weights
from .national_frame import (
    load_uk_national_frame,
    uk_identifier_range_failures,
    uk_release_export_frame,
    uk_time_period,
)
from .rowwise_posture import (
    UK_ROWWISE_DENSE_POSTURE,
    UK_ROWWISE_NATIONAL_POSTURE,
    UKRowwisePosture,
)
from .target_sets import uk_target_level
from .weight_year import uk_dataset_year_frame, uk_weight_projection_factor

NATIONAL_TARGET_TYPE = ArtifactType("microcosm.uk.national-target-registry", 1)
#: Version 2 names the ``part`` it evaluated in place of version 1's
#: ``policy_suffix``, ``scope`` and ``scope_exclusions`` (1.1 · 4).
NATIONAL_GATE_REPORT_TYPE = ArtifactType("microcosm.uk.national-gate-report", 2)
#: The national check node's saved stage: one unfinished ``calibration`` part
#: file holding ``calibration.end``.
NATIONAL_CHECK_RESULTS_TYPE = CHECK_RESULTS_STAGE_TYPE
NATIONAL_GATE_DOCUMENT_SCHEMA_VERSION = 2
NATIONAL_EVIDENCE_TYPE = ArtifactType("microcosm.uk.national-calibration-evidence", 1)
NATIONAL_READBACK_TYPE = ArtifactType("microcosm.uk.national-export-readback", 1)
NATIONAL_MATERIALIZATION = "uk_national_measure"

#: The doctrine fields every national evidence block records, in the seam's
#: order (``calibration_run._doctrine_payload``); the problem node binds the
#: solve-shaping ones so the ordered problem carries its own doctrine.
_DOCTRINE_FIELDS = (
    "epochs",
    "learning_rate",
    "max_weight_ratio",
    "seed",
    "target_loss_cap",
    "scale_rule",
    "target_weight_rule",
    "mass_rule",
    "l0_lambda",
)


def national_doctrine_payload(doctrine: UKNationalSolveDoctrine) -> dict[str, object]:
    """The seam's nine-field doctrine block."""

    return {field: getattr(doctrine, field) for field in _DOCTRINE_FIELDS}


def national_doctrine_from_payload(
    payload: Mapping[str, object],
) -> UKNationalSolveDoctrine:
    return UKNationalSolveDoctrine(
        **{field: payload[field] for field in _DOCTRINE_FIELDS}
    )


# ---------------------------------------------------------------------------
# Configuration and composition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UKNationalBuildConfig:
    """The national posture's declared build: one doctrine, one register."""

    calibration_year: int
    time_period: str
    source_year: int
    doctrine: UKNationalSolveDoctrine
    doctrine_overrides: Mapping[str, Mapping[str, object]]
    allow_unpinned_feed: bool = False

    def __post_init__(self) -> None:
        if type(self.calibration_year) is not int or self.calibration_year <= 0:
            raise ValueError("calibration_year must be a positive integer.")
        if not str(self.time_period).strip():
            raise ValueError("time_period must be non-empty.")
        if type(self.source_year) is not int or self.source_year <= 0:
            raise ValueError("source_year must be a positive integer.")
        if not isinstance(self.doctrine, UKNationalSolveDoctrine):
            raise TypeError("doctrine must be a UKNationalSolveDoctrine.")
        object.__setattr__(
            self,
            "doctrine_overrides",
            {str(k): dict(v) for k, v in dict(self.doctrine_overrides).items()},
        )

    @property
    def calibration(self) -> UKGraphCalibrationConfig:
        """The solve settings the shared calibration nodes bind."""

        return UKGraphCalibrationConfig(
            epochs=self.doctrine.epochs,
            learning_rate=self.doctrine.learning_rate,
            seed=self.doctrine.seed,
            target_weight_rule=self.doctrine.target_weight_rule,
        )

    def payload(self) -> dict[str, object]:
        return {
            **asdict(self),
            "doctrine": national_doctrine_payload(self.doctrine),
            "doctrine_overrides": dict(self.doctrine_overrides),
        }


@dataclass(frozen=True)
class UKNationalGraph:
    graph: Graph
    calibration: UKCalibrationNodes
    config: UKNationalBuildConfig
    posture: UKRowwisePosture

    @property
    def population(self) -> str:
        return self.calibration.population

    def operation_inventory(self) -> dict:
        compiled = compile_graph(self.graph)
        return {
            "schema": "microcosm.uk.national-build-operations.v1",
            "release_role": self.posture.role,
            "configuration": self.config.payload(),
            "nodes": [
                {
                    "id": node_id,
                    "kernel": self.graph.node(node_id).kernel,
                    "description": self.graph.node(node_id).description,
                    "population": compiled.versions[node_id],
                    "dependencies": list(compiled.predecessors[node_id]),
                    "artifacts": [
                        o.name for o in self.graph.node(node_id).artifact_outputs
                    ],
                }
                for node_id in compiled.order
            ],
        }


NATIONAL_TARGETS_NODE = "uk.full.national_targets"
NATIONAL_PROBLEM_NODE = "uk.full.national_problem"
NATIONAL_GATES_NODE = "uk.full.gates.calibrated"
NATIONAL_READBACK_NODE = "uk.full.national.readback"
#: The stage the national check node runs, after ``calibration.household_base``,
#: which the build runs before its graph.
NATIONAL_GATE_STAGE = "calibration.end"
#: The conditions every run of the national build's calibration part states:
#: the entries that apply to the national build run, and it reads its
#: household base from a file. Its runs are never a release candidate and
#: never reduced.
NATIONAL_CHECK_CONDITIONS: Mapping[str, bool] = MappingProxyType(
    {"uk_household_base_from_file": True, "uk_national_role": True}
)


def uk_national_gate_manifest(posture: UKRowwisePosture = UK_ROWWISE_NATIONAL_POSTURE):
    """The posture's part of ``uk/checks.json`` (``calibration`` for the seam)."""

    return _uk_part_manifest(posture.gate_part)


def _uk_part_manifest(part: str):
    return part_manifest(load_country_spec("uk").gates, part)


#: The part and the one stage the national targets node runs: the check of
#: the Ledger artifact it loaded against the committed feed pin.
NATIONAL_FEED_PART = "national_feed"
NATIONAL_FEED_STAGE = "national_feed.pin"
#: The entry ``--allow-unpinned-feed`` waives, and the option.
NATIONAL_FEED_PIN_WAIVER: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"uk_national_ledger_feed_pin": ("--allow-unpinned-feed",)}
)
#: The conditions every run of the ``national_feed`` part states: none, since
#: its entry applies to every run. Its runs are never a release candidate and
#: never reduced, as the calibration part's.
_NATIONAL_FEED_CHECK_CONDITIONS: Mapping[str, bool] = MappingProxyType({})


def _national_feed_waivers(allow_unpinned_feed: bool) -> Mapping[str, Sequence[str]]:
    return NATIONAL_FEED_PIN_WAIVER if allow_unpinned_feed else MappingProxyType({})


def run_national_feed_stage(
    mismatches: Sequence[str],
    *,
    allow_unpinned_feed: bool,
    registry: Mapping[str, Any] | None = None,
) -> tuple[StageResult, bytes]:
    """Run stage ``national_feed.pin`` as the national targets node does, in
    a run of its own that records without stopping (``run_stage_in_node``).

    Args:
        mismatches: The lines ``uk_chronicle_feed_pin_mismatches`` gave for
            the loaded feed, none on the committed one.
        allow_unpinned_feed: The build's ``--allow-unpinned-feed``, which
            waives the entry.
        registry: The part's bindings, for a test that brings its own; by
            default the UK's.

    Returns:
        The stage's result and its saved file's bytes, which the build
        carries into the part it finishes after the graph
        (:func:`finish_uk_national_feed`).
    """

    return run_stage_in_node(
        _uk_part_manifest(NATIONAL_FEED_PART),
        NATIONAL_FEED_PART,
        NATIONAL_FEED_STAGE,
        release_id=NODE_RUN_RELEASE_ID,
        release_candidate=False,
        reduced_build=None,
        synthetic_smoke=False,
        conditions=_NATIONAL_FEED_CHECK_CONDITIONS,
        evidence=EvidenceContext(
            artifacts={UK_CHRONICLE_FEED_PIN_MISMATCHES: tuple(mismatches)}
        ),
        registry=check_bindings("uk") if registry is None else registry,
        waivers=_national_feed_waivers(allow_unpinned_feed),
    )


def finish_uk_national_feed(
    saved: bytes,
    *,
    release_id: str,
    results_path: Path,
    allow_unpinned_feed: bool,
    registry: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Finish the ``national_feed`` part with the stage the targets node
    saved, under the node's settings and the build's waivers, and write its
    part file at ``results_path``.

    Returns:
        The finished part file's document.

    Raises:
        StageBlockedError: The entry blocks: the feed is not the committed
            one and the build has no ``--allow-unpinned-feed``. The part file
            is written first.
    """

    return finish_part(
        _uk_part_manifest(NATIONAL_FEED_PART),
        NATIONAL_FEED_PART,
        release_id=release_id,
        results_path=results_path,
        carried=((NATIONAL_FEED_STAGE, saved),),
        release_candidate=False,
        reduced_build=None,
        synthetic_smoke=False,
        conditions=_NATIONAL_FEED_CHECK_CONDITIONS,
        registry=registry,
        waivers=_national_feed_waivers(allow_unpinned_feed),
    )


def uk_national_graph(
    config: UKNationalBuildConfig,
    *,
    spine: Graph,
    spine_population: str,
    optional_target_sources: tuple[str, ...] = (),
    review_date: str | None = None,
    posture: UKRowwisePosture = UK_ROWWISE_NATIONAL_POSTURE,
    ledger_pins: Mapping[str, str | None] | None = None,
) -> UKNationalGraph:
    """Append the national line to a bound spine checkpoint graph.

    ``spine`` must end in a node that emits the bound spine's provenance
    artifact (:class:`~.graph_build.UKBoundSpineKernel`): the national line
    solves the checkpoint as bound, never a sampled or cloned pool. The build
    refuses a spine it cannot build on before the graph, in stage
    ``calibration.household_base`` (microcosm#931).
    """

    if posture.role != "national":
        raise ValueError("uk_national_graph composes the national posture only.")
    holder = spine.node(spine_population)
    if not any(
        output.name == "spine_provenance" and output.type == SPINE_PROVENANCE_TYPE
        for output in holder.artifact_outputs
    ):
        raise ValueError(
            "The national line requires a bound spine checkpoint population "
            "that emits its spine_provenance artifact."
        )
    review_date = date.today().isoformat() if review_date is None else review_date
    date.fromisoformat(review_date)
    cells = population_columns(spine, spine_population)
    slices = population_slices(cells)
    contract_identity = load_country_spec("uk").fingerprint
    compile_sources = ("uk_ledger_facts", *optional_target_sources)
    registry_input = ArtifactInput(
        "registry", NATIONAL_TARGETS_NODE, "registry", NATIONAL_TARGET_TYPE
    )
    provenance_input = ArtifactInput(
        "spine_provenance", spine_population, "spine_provenance", SPINE_PROVENANCE_TYPE
    )
    doctrine = config.doctrine
    nodes: list[Node] = [
        Node(
            NATIONAL_TARGETS_NODE,
            UKNationalTargetKernel.ref,
            population=spine_population,
            sources=compile_sources,
            params={
                "calibration_year": int(config.calibration_year),
                "review_date": review_date,
                "country_contract_sha256": contract_identity,
                "allow_unpinned_feed": bool(config.allow_unpinned_feed),
                # The request's Ledger pins: the artifact must measure them,
                # as the seam's loader required (the source identity binds
                # the bytes; the pins bind what the operator asked for).
                "ledger_facts_sha256": (ledger_pins or {}).get("facts_sha256"),
                "ledger_manifest_sha256": (ledger_pins or {}).get("manifest_sha256"),
            },
            artifact_outputs=(
                ArtifactOutput("registry", NATIONAL_TARGET_TYPE),
                # Stage national_feed.pin, saved: the feed pin check.
                ArtifactOutput("check_results", CHECK_RESULTS_STAGE_TYPE),
            ),
            description="Compile the pinned national register, its exclusions and band edges.",
        ),
        Node(
            NATIONAL_PROBLEM_NODE,
            UKNationalProblemKernel.ref,
            population=spine_population,
            inputs=slices,
            params={
                "time_period": str(config.time_period),
                "target_weight_rule": doctrine.target_weight_rule,
                "target_loss_cap": float(doctrine.target_loss_cap),
                "max_weight_ratio": doctrine.max_weight_ratio,
                "l0_lambda": float(doctrine.l0_lambda),
                "mass_rule": doctrine.mass_rule,
                "scale_rule": doctrine.scale_rule,
            },
            artifact_inputs=(registry_input,),
            artifact_outputs=(ArtifactOutput("problem", PROBLEM_TYPE),),
            description="Resolve engine measures on the bound spine and build the one ordered national problem.",
        ),
    ]
    calibration = uk_calibration_nodes(
        base=spine_population,
        columns=cells,
        problem_producer=NATIONAL_PROBLEM_NODE,
        config=config.calibration,
    )
    for node in calibration.nodes:
        if node.id == calibration.dense_producer:
            node = replace(
                node,
                params={**node.params, "admission": "bound_spine"},
                artifact_inputs=(*node.artifact_inputs, provenance_input),
                description="Solve the national doctrine on the bound spine checkpoint.",
            )
        nodes.append(node)
    gates = uk_national_gate_manifest(posture)
    nodes.append(
        Node(
            NATIONAL_GATES_NODE,
            UKNationalGateKernel.ref,
            population=calibration.population,
            inputs=population_slices(population_columns(spine, spine_population)),
            params={
                "time_period": str(config.time_period),
                "review_date": review_date,
                "gate_posture": posture.gate_posture,
                # The part of uk/checks.json the kernel evaluates is the
                # posture's, read from the node; the manifest digest below
                # pins its compilation.
                "gate_part": posture.gate_part,
                "gate_manifest": canonical_json(_gates_binding_payload(gates)).decode(),
                "doctrine": canonical_json(
                    national_doctrine_payload(doctrine)
                ).decode(),
            },
            artifact_inputs=(
                registry_input,
                ArtifactInput(
                    "problem", NATIONAL_PROBLEM_NODE, "problem", PROBLEM_TYPE
                ),
                ArtifactInput(
                    "result", calibration.result_producer, "result", RESULT_TYPE
                ),
                ArtifactInput(
                    "solution", calibration.solution_producer, "solution", SOLUTION_TYPE
                ),
            ),
            artifact_outputs=(
                ArtifactOutput("gate_report", NATIONAL_GATE_REPORT_TYPE),
                ArtifactOutput("calibration_evidence", NATIONAL_EVIDENCE_TYPE),
                ArtifactOutput("check_results", NATIONAL_CHECK_RESULTS_TYPE),
            ),
            description="Evaluate the calibration-seam gate scope on the calibrated national population.",
        )
    )
    existing = {source.name for source in spine.sources}
    sources = tuple(
        SourceRef(
            name,
            CHRONICLE_SOURCE_CODEC if name == "uk_ledger_facts" else "raw-bytes-v1",
        )
        for name in compile_sources
        if name not in existing
    )
    graph = replace(
        spine, nodes=(*spine.nodes, *nodes), sources=(*spine.sources, *sources)
    )
    compile_graph(graph)
    return UKNationalGraph(graph, calibration, config, posture)


def add_uk_national_readback(
    graph: Graph,
    *,
    population: str,
    solve_year: int,
    dataset_source: str = "exported_dataset",
) -> Graph:
    """Continue the graph over the written H5: a readback gate on its content.

    ``solve_year`` is the year the weights were solved at. The file carries
    them at the dataset's year (``uk_runtime.weight_year``), and the readback
    expects exactly that division of the calibrated population.
    """

    node = Node(
        NATIONAL_READBACK_NODE,
        UKNationalReadbackKernel.ref,
        population=population,
        inputs=population_slices(population_columns(graph, population)),
        sources=(dataset_source,),
        params={"dataset_source": dataset_source, "solve_year": int(solve_year)},
        artifact_outputs=(ArtifactOutput("readback", NATIONAL_READBACK_TYPE),),
        description="Read the written national H5 back and compare its content identity with the calibrated population.",
    )
    return replace(
        graph,
        nodes=(*graph.nodes, node),
        sources=(
            *graph.sources,
            SourceRef(
                dataset_source,
                "uk-spine-h5-v1",
                "Materialized UK national H5; graph-owned readback.",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


class _NationalKernel(KernelBase):
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, dependencies=("policyengine-uk",)
    )

    def implementation_hash(self) -> str:
        import microcosm.calibrate.artifacts as calibrate_artifacts
        import microcosm.calibrate.matrix as calibrate_matrix
        import microcosm.calibrate.target_loss_rules as calibrate_target_loss_rules
        import microcosm.calibrate.target_sets as calibrate_target_sets
        from microcosm.build import (
            chronicle_epoch,
            declared_registers,
            reviewed_exclusions,
        )

        from . import graph_targets, receipt_counts, target_sets, weighted_integrity
        from .target_compile_modules import uk_target_compile_modules

        implementation = source_hash(
            type(self),
            sys.modules[__name__],
            full_measure,
            full_targets,
            ledger_targets,
            # full_targets applies the measure exclusions, and full_measure
            # resolves the problem's measures, in measure_simulation; the
            # dense target kernels hash it too (microcosm#1301). An edit there
            # alone must re-key the national targets, the problem and all
            # they feed.
            measure_simulation,
            national_calibration,
            national_doctrine,
            # national_doctrine computes the problem's loss weights with the
            # shared rules (microcosm#1729), on the loss families the UK
            # declares: an edit to either must re-key the national problem.
            calibrate_target_loss_rules,
            loss_families,
            # The national problem writes each row's level, which the
            # declared UK level rule gives (uk/spec/target_sets.yaml through the
            # shared target sets, microcosm#1759).
            calibrate_target_sets,
            target_sets,
            # The review windows and canonical dates that measure_simulation
            # and support_floor check their signed entries with (microcosm#1759).
            declared_registers,
            support_floor_rules,
            # The constraint matrices and their encoding, as the dense kernels
            # hash them (microcosm#1492). Not calibrate.solve: neither the
            # national target nor the problem path calls it. Its one caller
            # here, national_calibration_manifest, runs in
            # uk.full.national-gates@1, which reads the solve's result, whose
            # key moves with calibrate.solve through calibrate.adam@1.
            calibrate_matrix,
            calibrate_artifacts,
            # full_targets takes its exclusion clock from here; hashed
            # directly, as the dense target kernels do. Its input-mass gate
            # counts source households with receipt_counts (microcosm#1095),
            # hashed beside it so every import it makes is hashed, with the
            # shared reviewed exclusions its receipts' windows come from
            # (microcosm#2088).
            weighted_integrity,
            receipt_counts,
            reviewed_exclusions,
            *uk_target_compile_modules(),
            # What both kernels also compute through (microcosm#931): the
            # Chronicle schema versions and fact-key epochs the facts are
            # checked against (chronicle_epoch), the register codec
            # (graph_targets) and the canonical encoding of their artifacts.
            # What only the problem computes through, it hashes in its own
            # implementation hash below, and the targets compute through
            # nothing else; test_uk_graph derives each kernel's set from what
            # its code names.
            chronicle_epoch,
            graph_targets,
            canonical_json,
        )
        return hashlib.sha256(
            canonical_json(
                {
                    "implementation": implementation,
                    "country_spec": load_country_spec("uk").fingerprint,
                }
            )
        ).hexdigest()


class UKNationalTargetKernel(_NationalKernel):
    # The national register is compiled through ledger_targets, which checks
    # the household-type bindings against the ONS household type domain
    # (frs_relationships) before it compiles. That check only refuses, so
    # test_uk_graph lists it refusal-only (microcosm#931, ruled 9 Nov
    # (late)). The kernel also runs stage national_feed.pin, so its hash
    # adds the check run that stage runs in and the UK bindings to the
    # shared hash (2.1 · 4).
    ref = "uk.full.national_targets@1"

    def implementation_hash(self) -> str:
        from microcosm.diagnostics import check_constants, check_results

        from .. import check_run, gate_battery
        from . import battery_bindings, graph_check_runs

        return hashlib.sha256(
            canonical_json(
                {
                    "national": super().implementation_hash(),
                    # The check run stage national_feed.pin runs in, the
                    # saved file it returns, and the bindings it evaluates.
                    "code": source_hash(
                        graph_check_runs,
                        check_run,
                        check_results,
                        gate_battery,
                        check_constants,
                        battery_bindings,
                        *uk_gate_registry_modules(),
                    ),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        inputs = load_uk_national_target_inputs(
            context.sources["uk_ledger_facts"],
            measure_exclusions=context.sources.get("uk_measure_exclusions"),
            register_json=context.sources.get("uk_frozen_register"),
            calibration_year=int(context.params["calibration_year"]),
            exclusions_evaluated_on=date.fromisoformat(
                str(context.params["review_date"])
            ),
            allow_unpinned_feed=bool(context.params["allow_unpinned_feed"]),
            expected_facts_sha256=context.params.get("ledger_facts_sha256"),
            expected_manifest_sha256=context.params.get("ledger_manifest_sha256"),
        )
        payload = {
            "schema_version": 1,
            "kind": "uk_national_target_registry",
            "calibration_year": int(inputs["calibration_year"]),
            "national_registry": registry_payload(inputs["national_registry"]),
            "band_edge_registry": registry_payload(inputs["band_edge_registry"]),
            "measure_exclusions": inputs["measure_exclusions"],
            "support_floor": inputs["support_floor"],
            "register_completeness": inputs["register_completeness"],
            "ledger_provenance": inputs["ledger_provenance"],
            "chronicle_feed_pin": inputs["chronicle_feed_pin"],
            "chronicle_provenance": inputs["chronicle_provenance"],
            "allow_unpinned_feed": bool(context.params["allow_unpinned_feed"]),
        }
        # The loader refused a feed that is not the pin unless the option
        # admitted it; the stage records what the option admitted, and the
        # option waives it. The build carries the saved stage into the
        # national_feed part it finishes after the graph.
        _result, saved = run_national_feed_stage(
            inputs["chronicle_feed_pin_mismatches"],
            allow_unpinned_feed=bool(context.params["allow_unpinned_feed"]),
        )
        return KernelResult(
            artifacts={"registry": canonical_json(payload), "check_results": saved}
        )


def _registry_artifact(context: KernelContext) -> dict[str, Any]:
    payload = json.loads(context.artifacts["registry"].payload)
    if (
        payload.get("kind") != "uk_national_target_registry"
        or payload.get("schema_version") != 1
    ):
        raise ValueError("Unsupported UK national target registry artifact.")
    return payload


def solved_national_measure_exclusions(
    registry_document: Mapping[str, Any], bindings: Mapping[str, Any]
) -> dict[str, dict[str, str]]:
    """The run's measure exclusions as its problem binds them.

    The register's per-row entries, unchanged, and the rows the support
    floor dropped on this frame (microcosm#1095 U3), which only the problem
    node could measure.
    """

    declared = registry_document["measure_exclusions"]
    bound = bindings.get("measure_exclusions", declared)
    changed = sorted(
        name for name, record in declared.items() if bound.get(name) != record
    )
    added = support_floor_rules.uk_support_floor_names(bound)
    unexplained = sorted(set(bound) - set(declared) - added)
    if changed or unexplained:
        raise ValueError(
            "The national problem's measure exclusions differ from the register's "
            f"beyond the support floor: changed {changed}, added {unexplained}."
        )
    return {name: dict(record) for name, record in bound.items()}


def solved_national_registry(
    registry_document: Mapping[str, Any],
    measure_exclusions: Mapping[str, Mapping[str, str]],
) -> TargetRegistry:
    """The register the national problem solved: the approved register less
    the support floor's drops, checked against the declared floor."""

    floor = registry_document.get("support_floor")
    return support_floor_rules.narrow_uk_registry_by_support_floor(
        registry_from_payload(registry_document["national_registry"]),
        measure_exclusions,
        None
        if floor is None
        else support_floor_rules.uk_support_floor_from_payload(floor["declaration"]),
    )


def materialize_uk_national_rows(
    frame: Frame,
    registry: TargetRegistry,
    *,
    period: int,
    band_edge_registry: TargetRegistry,
    resolver_factory=UKMeasureResolver,
    scratch_dir: Path | None = None,
) -> tuple[Frame, Any, UKRowwiseNationalRows, dict[str, Any]]:
    """Resolve, materialise and return the national rows over a prepared frame.

    With a resolver factory the engine route of
    :func:`~.full_measure.resolve_uk_full_measures` runs (one block, no local
    grains), on a frame that must hold one geographic clone: the national
    line builds at K = 1 (microcosm#931). Without one (``None``) the register
    materialises from the frame's own columns, as scoring does with no
    resolved measures (``prepare_uk_target_frame`` with ``resolution=None``):
    the hermetic tests' path, and a data-only environment's.
    """

    if resolver_factory is None:
        adapter = CalibrationFrameAdapter(frame)
        materialized = ledger_targets.materialize_uk_ledger_targets(
            adapter, registry, period=period, band_edge_registry=band_edge_registry
        )
        if materialized.skipped:
            raise RuntimeError(
                "UK national calibration could not materialize every activated "
                f"target reference: skipped={[s.__dict__ for s in materialized.skipped]}."
            )
        rows = UKRowwiseNationalRows(
            targets=registry.to_target_set(),
            registry=registry,
            families=tuple(sorted({spec.family for spec in registry.specs})),
        )
        evidence = {
            "mode": "frame_only",
            "national_inputs": 0,
            "target_materialization": materialized.report(),
        }
        return adapter.prepared_frame(), adapter.restore, rows, evidence
    if scratch_dir is None:
        raise ValueError("engine measure resolution needs a scratch directory.")
    prepared, restore, rows, _metrics, evidence = full_measure.resolve_uk_full_measures(
        frame,
        registry,
        period=period,
        scratch_dir=scratch_dir,
        band_edge_registry=band_edge_registry,
        resolver_factory=resolver_factory,
        blocks=1,
        clones=1,
        local_grains=(),
    )
    return prepared, restore, rows, dict(evidence)


class UKNationalProblemKernel(_NationalKernel):
    """One ordered national problem with the doctrine bound into it.

    ``resolver_factory`` is instance state like the gate kernels' coverage
    engine: the engine identity the run stands on is provenance recorded by
    the driver, and the dependency declaration on the capabilities binds the
    installed engine version into the node key. The build refuses a bound
    spine that is not geography-first or not of one geographic clone before
    the graph, in stage ``calibration.household_base`` (microcosm#931).
    """

    ref = "uk.full.national_problem@1"

    def __init__(self, *, resolver_factory=UKMeasureResolver) -> None:
        self.resolver_factory = resolver_factory

    def implementation_hash(self) -> str:
        import microcosm.calibrate.monetary_binding as monetary_binding
        from microcosm.diagnostics import check_constants
        from microcosm.frame import materialize as frame_materialize
        from microcosm.frame import shared_columns as frame_shared_columns
        from microcosm.frame import table_copies as frame_table_copies
        from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

        from .. import gate_battery
        from . import (
            annuity_trust_column,
            atomic_area_support,
            dfe_spring_term,
            diagnostics,
            frs_annual_income,
            graph_population,
            hmrc_income,
            income_tax_rate_classes,
            lcfs_consumption,
            local_rowwise,
            national_frame,
            uc_target_measurements,
        )

        # The problem also computes through what the measure resolver and the
        # engine run on the bound frame (microcosm#931), as the dense line's
        # measures do: the frame it rebuilds on national_frame's schema
        # (graph_population, national_frame), the engine's scratch frame
        # (atomic_area_support, frame_materialize and the engine adapter's
        # contracts), the resolver's inputs and measures (dfe_spring_term,
        # frs_annual_income, hmrc_income, income_tax_rate_classes,
        # lcfs_consumption and uc_target_measurements), the national rows
        # (local_rowwise), the constraint matrix's monetary check
        # (monetary_binding), and the target geography levels (diagnostics)
        # and JSON-safe values (gate_battery) its payload records. As the
        # dense measures do, it binds the annuity and trust column's name,
        # since the resolver reads zeros where a frame lacks the column. The
        # name lives in annuity_trust_column, which holds nothing else, so
        # this hash leaves frs_spine out, and an edit there does not re-solve
        # the national line (microcosm#931, ruled 9 Nov (late)). The frames it
        # writes check their shared columns' digests before each write
        # (frame_shared_columns, microcosm#1683).
        return hashlib.sha256(
            canonical_json(
                {
                    "national": super().implementation_hash(),
                    "problem": source_hash(
                        annuity_trust_column,
                        atomic_area_support,
                        dfe_spring_term,
                        diagnostics,
                        frs_annual_income,
                        graph_population,
                        frame_table_copies,
                        hmrc_income,
                        income_tax_rate_classes,
                        lcfs_consumption,
                        local_rowwise,
                        national_frame,
                        uc_target_measurements,
                        gate_battery,
                        check_constants,
                        monetary_binding,
                        frame_materialize,
                        frame_shared_columns,
                        uk_engine_adapter,
                    ),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        frame = context_frame(context)
        registry_document = _registry_artifact(context)
        with tempfile.TemporaryDirectory(
            prefix="microcosm-uk-national-measures-"
        ) as scratch:
            payload = encode_uk_national_problem(
                frame,
                national_registry=registry_from_payload(
                    registry_document["national_registry"]
                ),
                band_edge_registry=registry_from_payload(
                    registry_document["band_edge_registry"]
                ),
                period=int(registry_document["calibration_year"]),
                measure_exclusions=registry_document["measure_exclusions"],
                support_floor=registry_document.get("support_floor"),
                doctrine={
                    "target_weight_rule": str(context.params["target_weight_rule"]),
                    "target_loss_cap": float(context.params["target_loss_cap"]),
                    "max_weight_ratio": context.params["max_weight_ratio"],
                    "l0_lambda": float(context.params["l0_lambda"]),
                    "mass_rule": str(context.params["mass_rule"]),
                    "scale_rule": str(context.params["scale_rule"]),
                },
                resolver_factory=self.resolver_factory,
                scratch_dir=Path(scratch),
            )
        return KernelResult(artifacts={"problem": payload})


def encode_uk_national_problem(
    frame: Frame,
    *,
    national_registry: TargetRegistry,
    band_edge_registry: TargetRegistry,
    period: int,
    doctrine: Mapping[str, object],
    measure_exclusions: Mapping[str, Mapping[str, str]] | None = None,
    support_floor: Mapping[str, Any] | None = None,
    resolver_factory=UKMeasureResolver,
    scratch_dir: Path | None = None,
) -> bytes:
    """One ordered national problem, the doctrine bound into it.

    The seam stage's route up to the solve: refuse non-finite inputs,
    resolve the engine measures (or materialise from the frame's own
    columns with ``resolver_factory=None``), materialise the register on
    the adapter, compile the constraint matrix row for row, restore the
    pristine tables, and encode the problem with the national doctrine's
    loss weights (its ``target_weight_rule``), mass reason and bounds in its
    bindings, which the shared dense solve node reads.

    ``support_floor`` (the register's signed floor and its evaluation date,
    microcosm#1095 U3) drops the in-scope rows the frame supports with too
    few source households before the loss weights, families and metadata
    are drawn; the per-row exclusions in its scope are compiled beside the
    register only to measure their support, and leave the problem again.
    """

    assert_calibration_input_finite(frame)
    if not len(national_registry.specs):
        raise ValueError("The national register selects no target.")
    exclusions = {
        name: dict(record) for name, record in (measure_exclusions or {}).items()
    }
    floor = (
        None
        if support_floor is None
        else support_floor_rules.uk_support_floor_from_payload(
            support_floor["declaration"]
        )
    )
    probes = (
        ()
        if floor is None
        else tuple(
            spec
            for spec in band_edge_registry.specs
            if spec.name in exclusions and floor.in_scope(spec)
        )
    )
    compiled = (
        TargetRegistry([*national_registry.specs, *probes], country="uk")
        if probes
        else national_registry
    )
    prepared, restore, rows, evidence = materialize_uk_national_rows(
        frame,
        compiled,
        period=period,
        band_edge_registry=band_edge_registry,
        resolver_factory=resolver_factory,
        scratch_dir=scratch_dir,
    )
    problem = build_constraint_matrix(prepared, rows.targets, "household")
    if problem.skipped:
        failures = "; ".join(
            f"{item.target.key}: {item.reason}" for item in problem.skipped
        )
        raise ValueError("National constraints failed to compile: " + failures)
    # The restored frame holds the frame's own tables, which share their
    # columns with the adapter's working tables, and restore refuses a raw
    # write into any of them. Comparing the tables with the frame's would
    # compare each column with itself.
    restore(prepared)
    if len(problem.targets) != len(compiled.specs):
        raise ValueError(
            "UK national calibration matrix did not contain every activated "
            f"reference: declared={len(compiled.specs)}, "
            f"rows={len(problem.targets)}."
        )
    registry = national_registry
    floor_receipt = None
    if floor is not None:
        applied = support_floor_rules.apply_uk_support_floor(
            compiled,
            problem,
            source_ids=lambda: support_floor_rules.uk_household_source_ids(frame),
            floor=floor,
            evaluated_on=date.fromisoformat(str(support_floor["evaluated_on"])),
            row_excluded={spec.name for spec in probes},
        )
        registry, problem = applied.registry, applied.problem
        exclusions.update(applied.exclusions)
        floor_receipt = applied.receipt
    families = [spec.family for spec in registry.specs]
    rule = str(doctrine["target_weight_rule"])
    # The loss-family rules place a split family's rows by contract target
    # (microcosm#1710); the register family stays every row's family below.
    target_loss_weights = uk_national_target_loss_weights(
        families,
        rule=rule,
        contract_target_ids=[
            (spec.metadata or {}).get("contract_target_id") for spec in registry.specs
        ],
    )
    mass_reason = national_calibration_mass_reason(families)
    ids = frame.table("household")["household_id"].tolist()
    levels = national_target_geography_levels(registry)
    target_metadata = [
        {
            **spec.metadata,
            "family": spec.family,
            "source": spec.source,
            "geography_level": levels[spec.to_target().row_name],
            "materialization": NATIONAL_MATERIALIZATION,
        }
        for spec in registry.specs
    ]
    return encode_problem(
        problem,
        entity_ids=ids,
        target_metadata=target_metadata,
        bindings={
            "release_role": "national",
            "mass_reason": mass_reason,
            "mass_rule": str(doctrine["mass_rule"]),
            "max_weight_ratio": doctrine["max_weight_ratio"],
            "target_loss_cap": float(doctrine["target_loss_cap"]),
            "target_loss_weights": (
                np.ones(problem.n_targets, dtype=np.float64)
                if target_loss_weights is None
                else target_loss_weights
            ).tolist(),
            "target_weight_rule": rule,
            "scale_rule": str(doctrine["scale_rule"]),
            "l0_lambda": float(doctrine["l0_lambda"]),
            "bound_families": [
                f"national/{family}" for family in sorted(set(families))
            ],
            "measure_resolution": _json_safe(evidence),
            "measure_exclusions": exclusions,
            "support_floor": floor_receipt,
            "register_sha256": national_registry.version,
            "band_edge_register_sha256": band_edge_registry.version,
            "calibration_year": int(period),
            "activated_reference_count": len(registry.specs),
            "resolved_reference_count": len(registry.specs),
        },
    )


def _axis(frame: Frame) -> list:
    return frame.table("household")["household_id"].tolist()


def national_target_geography_levels(registry: TargetRegistry) -> dict[str, str]:
    """Each national row's geography level, by row name.

    A compiled national spec that declares its level (``geography_level`` or
    ``ledger_geography_level``, as the Chronicle compiler writes) resolves
    through the shared rule; one that declares none, as the fixture registers
    do, resolves through the population-target contract, the seam
    diagnostics' rule (:func:`~.diagnostics.uk_target_geography_levels`).
    """

    declared = {
        spec.to_target().row_name: uk_target_level(spec)
        for spec in registry.specs
        if spec.metadata.get("geography_level") is not None
        or spec.metadata.get("ledger_geography_level") is not None
    }
    if len(declared) == len(registry.specs):
        return declared
    contract = uk_target_geography_levels(
        TargetRegistry(
            [
                spec
                for spec in registry.specs
                if spec.to_target().row_name not in declared
            ],
            country="uk",
        )
    )
    return {**contract, **declared}


def national_calibration_manifest(
    result,
    frame: Frame,
    *,
    problem,
    doctrine: Mapping[str, object],
) -> dict[str, object]:
    """The seam's ``calibration`` evidence block, from the graph's artifacts.

    ``result`` is the decoded dense result rebound to the calibrated
    population ``frame``; ``problem`` its ordered problem, whose bindings
    carry the materialisation evidence and the activation counts.
    """

    from microcosm.calibrate import effective_sample_size

    bindings = problem.bindings
    weights = frame.weights_for("household")
    if weights.kind is not WeightKind.CALIBRATED:
        raise RuntimeError(
            "UK national calibration returned household weights whose kind is "
            f"{weights.kind.value!r}, not 'calibrated'."
        )
    if not frame.mass_log:
        raise RuntimeError("UK national calibration must append one mass record.")
    record = frame.mass_log[-1]
    if record.entity != "household" or "calibration" not in record.reason:
        raise RuntimeError(
            "UK national calibration latest mass record is not the calibration "
            f"record: entity={record.entity!r}, reason={record.reason!r}."
        )
    before_count = len(frame.mass_log) - 1
    ratios = np.asarray(result.weights, dtype=np.float64) / np.asarray(
        result.initial_weights, dtype=np.float64
    )
    old_total = float(record.old_total)
    new_total = float(record.new_total)
    before_kind = problem.problem.initial_weights.kind
    measure_resolution = dict(bindings.get("measure_resolution", {}))
    materialization = measure_resolution.pop("target_materialization", None)
    # The seam manifest carried the resolution loop's own receipt (attached
    # routes, rounds, the provider's receipt); the wider engine receipt stays
    # in the problem bindings.
    resolutions = measure_resolution.get("resolution")
    if isinstance(resolutions, list) and len(resolutions) == 1:
        seam_block = dict(resolutions[0])
    else:
        seam_block = measure_resolution
    manifest: dict[str, object] = {
        "activated_reference_count": int(bindings["activated_reference_count"]),
        "resolved_reference_count": int(bindings["resolved_reference_count"]),
        "matrix_target_count": len(result.problem.names),
        "loss": float(result.final_loss),
        "effective_sample_size": effective_sample_size(result.weights),
        "max_weight_ratio": float(ratios.max()),
        "max_weight_ratio_bound": doctrine["max_weight_ratio"],
        "target_materialization": materialization,
        "weights": {
            "household_weight_kind": weights.kind.value,
            "household_weight_kind_chain": [
                {"stage": "staging", "kind": before_kind.value},
                {"stage": "national_calibration", "kind": weights.kind.value},
            ],
            "mass_log_records_before_calibration": before_count,
            "mass_log_records": len(frame.mass_log),
            "calibration_mass_change": {
                "entity": str(record.entity),
                "old_total": old_total,
                "new_total": new_total,
                "relative_shift": (new_total - old_total) / old_total,
                "declared_factor": record.declared_factor,
                "reason": str(record.reason),
            },
        },
        "solve": {
            "n_targets": len(result.problem.names),
            "n_households": len(frame.table("household")),
            "initial_loss": float(result.initial_loss),
            "final_loss": float(result.final_loss),
            "n_nonzero": int(np.count_nonzero(result.weights)),
        },
        "parameters": {"doctrine": dict(doctrine)},
    }
    if measure_resolution.get("mode") != "frame_only":
        manifest["measure_resolution"] = seam_block
    return manifest


def decode_national_result(context: KernelContext, frame: Frame):
    """The dense result and its ordered problem, rebound to ``frame``."""

    problem = decode_problem(context.artifacts["problem"].payload)
    solution = decode_solution(
        context.artifacts["solution"].payload,
        problem_sha256=problem.sha256,
        entity_ids=_axis(frame),
    )
    initial_frame = frame.replace_tables(
        weights={"household": problem.problem.initial_weights}, mass_log=()
    )
    result = decode_calibration_result(
        context.artifacts["result"].payload, frame=initial_frame, problem=problem
    )
    if not np.array_equal(result.weights, solution.weights):
        raise ValueError(
            "Final diagnostics result differs from the installed solution."
        )
    if not np.array_equal(frame.weights_for("household").values, solution.weights):
        raise ValueError("Gate population does not carry the bound solution weights.")
    return replace(result, frame=frame), problem


class UKNationalGateKernel(_NationalKernel):
    ref = "uk.full.national-gates@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        role=KernelRole.GATE,
        dependencies=("policyengine-uk",),
    )

    def implementation_hash(self) -> str:
        import microcosm.calibrate.artifacts as calibrate_artifacts
        import microcosm.calibrate.hierarchy as calibrate_hierarchy
        import microcosm.calibrate.matrix as calibrate_matrix
        import microcosm.calibrate.monetary_binding as monetary_binding
        import microcosm.calibrate.registry as calibrate_registry
        import microcosm.calibrate.solve as calibrate_solve
        import microcosm.calibrate.target as calibrate_target
        from microcosm.diagnostics import check_constants, check_results
        from microcosm.frame import table_copies as frame_table_copies

        from .. import check_run, declared_registers, gate_battery, gates
        from . import (
            battery_bindings,
            cgt_projection,
            diagnostics,
            donor_aging,
            etb_services,
            geographic_clones,
            graph_check_runs,
            graph_population,
            graph_targets,
            national_frame,
            receipt_counts,
            spi_support,
            weighted_integrity,
        )

        # The battery evaluates whichever part of the check file its node names,
        # so it keys on everything the gate registry's bindings compute
        # through (uk_gate_registry_modules; microcosm#931 ruling 6). Its own
        # code also computes through the shared gates' evaluators (gates),
        # the solved result and registry it decodes (microcosm.calibrate's
        # artifacts, matrix, registry, target and hierarchy, graph_targets),
        # the frame it rebuilds (graph_population, national_frame), the
        # manifest's effective sample size (calibrate.solve), the admin
        # totals' derived anchors (etb_services), the CGT projection
        # (cgt_projection, donor_aging) and the canonical encoding of its
        # artifacts (microcosm#931). Its support-family fold reads the
        # geographic clone index columns the national frame carries from a
        # clone-first spine, by the names geographic_clones gives them
        # (diagnostics.uk_support_family_geographic_clone_column).
        return hashlib.sha256(
            canonical_json(
                {
                    "code": source_hash(
                        type(self),
                        sys.modules[__name__],
                        # The check run its stage runs in, and the saved
                        # file it returns.
                        graph_check_runs,
                        check_run,
                        check_results,
                        gate_battery,
                        check_constants,
                        battery_bindings,
                        calibration_run,
                        weighted_integrity,
                        # The reviewed exclusions' strict reader and windows
                        # (microcosm#1759).
                        declared_registers,
                        # The input-mass gate's source-household counts.
                        receipt_counts,
                        diagnostics,
                        geographic_clones,
                        support_floor_rules,
                        gates,
                        calibrate_artifacts,
                        calibrate_matrix,
                        calibrate_registry,
                        calibrate_target,
                        calibrate_hierarchy,
                        monetary_binding,
                        calibrate_solve,
                        graph_targets,
                        graph_population,
                        frame_table_copies,
                        national_frame,
                        etb_services,
                        cgt_projection,
                        donor_aging,
                        # The export's band flag uses the SPI channel names.
                        spi_support,
                        canonical_json,
                        *uk_gate_registry_modules(),
                    ),
                    "country_resources": load_country_spec("uk").fingerprint,
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        frame = context_frame(context)
        registry_document = _registry_artifact(context)
        result, problem = decode_national_result(context, frame)
        measure_exclusions = solved_national_measure_exclusions(
            registry_document, problem.bindings
        )
        national = solved_national_registry(registry_document, measure_exclusions)
        doctrine = json.loads(str(context.params["doctrine"]))
        part = str(context.params["gate_part"])
        gates = _uk_part_manifest(part)
        # The node runs the part's last stage; the build ran the household
        # base's before the graph.
        stage = NATIONAL_GATE_STAGE
        if stage not in gates.phases:
            raise ValueError(f"UK national check part {part!r} has no stage {stage!r}.")
        if (
            canonical_json(_gates_binding_payload(gates)).decode()
            != context.params["gate_manifest"]
        ):
            raise ValueError(
                "UK national gate manifest differs from its declared binding."
            )
        manifest_block = national_calibration_manifest(
            result, frame, problem=problem, doctrine=doctrine
        )
        diagnostics_rows = [
            {
                "name": row.name,
                "estimate": row.final_estimate,
                "target": row.target,
                "relative_error": row.relative_error,
            }
            for row in result.diagnostics
        ]
        admin_totals, admin_receipt = calibration_run.uk_aggregate_admin_totals(
            frame, gates
        )
        projection = calibration_run.uk_cgt_projection_artifact(frame, gates)
        artifacts = {
            "national_calibration": manifest_block,
            "parity_evidence": SimpleNamespace(
                target_relative_errors={
                    str(row["name"]): float(row["relative_error"])
                    for row in diagnostics_rows
                },
            ),
            "aggregate_admin": admin_totals,
            UK_CGT_PROJECTION_ARTIFACT_KEY: projection,
            "exclusions_evaluated_on": date.fromisoformat(
                str(context.params["review_date"])
            ),
            "release_line": "national",
        }
        # The stage runs in a check run of the node's own, which records it
        # without stopping; the build carries the saved stage into the part it
        # finishes after the graph (graph_check_runs).
        result, saved = run_stage_in_node(
            gates,
            part,
            stage,
            release_id=NODE_RUN_RELEASE_ID,
            release_candidate=False,
            reduced_build=None,
            synthetic_smoke=False,
            conditions=NATIONAL_CHECK_CONDITIONS,
            evidence=EvidenceContext(frame=frame, artifacts=artifacts),
            registry=check_bindings("uk"),
        )
        report = GatePhaseReport(stage, tuple(result.outcomes.values()))
        blocking = result.blocking
        report_payload = gate_phase_report_payload(report, gates=gates)
        payload = {
            "schema_version": NATIONAL_GATE_DOCUMENT_SCHEMA_VERSION,
            "kind": "uk_national_gate_report",
            "posture": str(context.params["gate_posture"]),
            "part": part,
            "report": report_payload,
            "aggregate_admin_measurement": _json_safe(admin_receipt),
            "blocking": list(blocking),
            "artifact_permitted": not blocking,
            "artifacts": {name: value.key for name, value in context.artifacts.items()},
        }
        evidence = {
            "schema_version": 1,
            "kind": "uk_national_calibration_evidence",
            "calibration": _json_safe(manifest_block),
            "diagnostics": _json_safe(diagnostics_rows),
            "target_geography_levels": uk_target_geography_levels(national),
            "register": calibration_run._register_census(national, measure_exclusions),
        }
        return KernelResult(
            artifacts={
                "gate_report": canonical_json(_json_safe(payload)),
                "calibration_evidence": canonical_json(evidence),
                "check_results": saved,
            },
            receipt={"outcome": "pass" if not blocking else "fail"},
        )


class UKNationalReadbackKernel(KernelBase):
    ref = "uk.full.national-readback@1"
    capabilities = Capabilities(Determinism.DETERMINISTIC, role=KernelRole.GATE)

    def implementation_hash(self) -> str:
        from microcosm.frame import materialize as frame_materialize
        from microcosm.frame import table_copies as frame_table_copies
        from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

        from .. import artifact_files, trace
        from . import (
            content_identity,
            frs_area_draw_columns,
            geography_ladder,
            graph_population,
            hmrc_uprating,
            national_frame,
            spi_support,
            weight_year,
        )

        # The readback also computes through the file record it takes
        # (artifact_files, trace's file digest), the H5 it reads back
        # (frame_materialize, the engine adapter's contracts), the export
        # frame's area codes (geography_ladder), the frame it rebuilds
        # (graph_population), the engine's weight projection factor
        # (hmrc_uprating's pins) and the canonical encoding of its report
        # (microcosm#931).
        return source_hash(
            type(self),
            content_identity,
            national_frame,
            frs_area_draw_columns,
            spi_support,
            weight_year,
            artifact_files,
            trace,
            frame_materialize,
            uk_engine_adapter,
            geography_ladder,
            graph_population,
            frame_table_copies,
            hmrc_uprating,
            canonical_json,
        )

    def run(self, context: KernelContext) -> KernelResult:
        from ..artifact_files import file_artifact

        frame = context_frame(context)
        path = Path(context.sources[str(context.params["dataset_source"])])
        dataset = file_artifact(path)
        written, _provenance = load_uk_national_frame(path)
        failures = []
        # The writer drops the reviewed export exclusions (microcosm#1063 c9)
        # and, on the national line, the geographic clone indices of its
        # one-clone spine (microcosm#931), and writes the weights at the
        # dataset's year (microcosm#796 A19), so the expectation is that
        # export frame, not the raw population.
        solve_year = int(context.params["solve_year"])
        release = uk_dataset_year_frame(
            uk_release_export_frame(frame, line="national"), solve_year=solve_year
        )
        expected = uk_frame_content_identity(release)
        actual = uk_frame_content_identity(written)
        if actual != expected:
            failures.append(
                "Written national H5 content identity differs from the calibrated population."
            )
        if written.weights_for("household").kind is not WeightKind.CALIBRATED:
            failures.append("Written national H5 household weights are not calibrated.")
        if written.mass_log != release.mass_log:
            failures.append(
                "Written national H5 mass log differs from the calibrated population."
            )
        # The identifiers must survive the engine's 32-bit storage
        # (microcosm#1194), whatever wrote the file.
        failures.extend(
            uk_identifier_range_failures(
                {entity: written.table(entity) for entity in written.entities}
            )
        )
        if file_artifact(path) != dataset:
            raise ValueError("UK national H5 changed during graph readback validation.")
        report = {
            "schema_version": 1,
            "kind": "uk_national_export_readback",
            "passed": not failures,
            "failures": failures,
            "dataset": dataset,
            "content_identity": actual,
            "expected_content_identity": expected,
            # The year the weights were solved at, the year the file carries
            # them at, and the engine's own factor between the two.
            "weight_year": {
                "solve_year": solve_year,
                "dataset_year": int(uk_time_period(release)),
                "engine_projection_factor": uk_weight_projection_factor(
                    int(uk_time_period(release)), solve_year
                ),
            },
        }
        return KernelResult(
            artifacts={"readback": canonical_json(report)},
            receipt={"outcome": "pass" if not failures else "fail"},
        )


#: "The module's engine resolver at registration time": the default the
#: driver registers with, resolved when the registry is built so a hermetic
#: suite that stands the resolver in (or out, ``None``) on this module is
#: honoured, as the seam's tests stood theirs in on the role module.
ENGINE_RESOLVER = object()


def register_uk_national_kernels(
    registry: KernelRegistry, *, resolver_factory=ENGINE_RESOLVER
) -> KernelRegistry:
    """Register the national kernels beside the shared ones the graph binds."""

    if resolver_factory is ENGINE_RESOLVER:
        resolver_factory = UKMeasureResolver
    register_uk_source_codecs()
    for kernel in (
        UKNationalTargetKernel(),
        UKNationalProblemKernel(resolver_factory=resolver_factory),
        UKNationalGateKernel(),
        UKNationalReadbackKernel(),
    ):
        try:
            registry.get(kernel.ref)
        except KeyError:
            registry.register(kernel)
    return registry


# ---------------------------------------------------------------------------
# Driver-side projections: the seam-shaped files from the stored artifacts
# ---------------------------------------------------------------------------


def graph_payload(manifest, store, node: str, artifact: str) -> bytes:
    return store.load_bytes(manifest.nodes[node].opaque_artifacts[artifact])


def national_result_from_manifest(
    manifest,
    store,
    *,
    frame: Frame,
    registry: TargetRegistry | None = None,
    registry_document: Mapping[str, Any] | None = None,
):
    """The dense result and its ordered problem, rebound to the calibrated frame.

    With ``registry`` the result's target descriptors are the register's
    (each spec's entity and column measure), as the seam's result carried
    them: the graph solves the compiled rows, whose descriptors would
    otherwise read as callables on the weight entity in the diagnostics.
    The numbers are the compiled rows' either way. With ``registry_document``
    (the national targets node's artifact) the register is the one the
    problem solved, less the support floor's drops.
    """

    problem = decode_problem(
        graph_payload(manifest, store, NATIONAL_PROBLEM_NODE, "problem")
    )
    if registry_document is not None:
        if registry is not None:
            raise ValueError("Pass a register or a register artifact, not both.")
        registry = solved_national_registry(
            registry_document,
            solved_national_measure_exclusions(registry_document, problem.bindings),
        )
    dense = manifest.nodes["uk.full.dense"].opaque_artifacts
    solution = decode_solution(
        store.load_bytes(dense["solution"]),
        problem_sha256=problem.sha256,
        entity_ids=_axis(frame),
    )
    initial_frame = frame.replace_tables(
        weights={"household": problem.problem.initial_weights}, mass_log=()
    )
    result = decode_calibration_result(
        store.load_bytes(dense["result"]), frame=initial_frame, problem=problem
    )
    if not np.array_equal(result.weights, solution.weights):
        raise ValueError("Stored national result differs from the installed solution.")
    if not np.array_equal(frame.weights_for("household").values, solution.weights):
        raise ValueError(
            "Calibrated national population does not carry the bound solution weights."
        )
    result = replace(result, frame=frame)
    if registry is not None:
        described = tuple(spec.to_target() for spec in registry.specs)
        if tuple(target.row_name for target in described) != tuple(
            result.problem.names
        ):
            raise ValueError(
                "The register's rows do not align with the solved national problem."
            )
        result = replace(result, problem=replace(result.problem, targets=described))
    return result, problem


def replay_uk_national_gate_battery(
    report_document: Mapping[str, Any],
    *,
    report_path: Path,
    release_id: str,
    diagnostics_sha256: str,
    household_base: StageResult | None,
    posture: UKRowwisePosture = UK_ROWWISE_NATIONAL_POSTURE,
) -> dict[str, object]:
    """Write ``terminal_gates.json`` from the household-base stage and the
    graph's ``calibration.end`` report.

    The build ran stage ``calibration.household_base`` before its graph
    (``household_base``, the result ``calibration_run.run_household_base_stage``
    returned) and the graph evaluated ``calibration.end`` once
    (``uk.full.gates.calibrated``). Both are recorded, in order, through the
    same write-then-block boundary the seam used
    (``GateBatteryRun.record_phase``, microcosm#901), under the national
    build's condition (``uk_national_role``); the diagnostics digest measured
    from the written file rides its attestation, and the part report's fields
    are grafted exactly as the seam grafted them. A blocking stage is marked
    (``BlockingMode.MARKS_ARTIFACT``): the report, block included, is written
    without the grafted fields, as before, and returned without raising. The
    build stops when it finishes the calibration part
    (:func:`finish_uk_national_checks`).

    Raises:
        ValueError: ``household_base`` is not the result of stage
            ``calibration.household_base``, or the report document is not the
            national check node's for the posture's part.
    """

    from microcosm.build.gate_battery import (
        BlockingMode,
        GateBatteryRun,
        gate_phase_report_from_payload,
    )

    from .household_base_checks import HOUSEHOLD_BASE_STAGE

    if household_base is None or household_base.stage != HOUSEHOLD_BASE_STAGE:
        given = "none" if household_base is None else repr(household_base.stage)
        raise ValueError(
            "The national replay records stage "
            f"{HOUSEHOLD_BASE_STAGE!r}, which the build runs before its graph, "
            f"before the graph's stage; it was given {given}."
        )
    if (
        report_document.get("kind") != "uk_national_gate_report"
        or report_document.get("schema_version")
        != NATIONAL_GATE_DOCUMENT_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported UK national gate report artifact.")
    gates = _uk_part_manifest(posture.gate_part)
    if report_document.get("part") != posture.gate_part:
        raise ValueError("UK national gate report was evaluated for another part.")
    report = gate_phase_report_from_payload(report_document["report"], gates=gates)
    battery = GateBatteryRun(
        gates,
        release_id=release_id,
        report_path=report_path,
        # The seam never runs release-candidate posture: its scoped battery
        # must never make a shippability claim; shippability comes only from
        # the release-cut certification.
        release_candidate=False,
        registry=check_bindings("uk"),
        conditions=NATIONAL_CHECK_CONDITIONS,
        release_evidence={"calibration_diagnostics_sha256": diagnostics_sha256},
    )
    for stage_report in (
        GatePhaseReport(HOUSEHOLD_BASE_STAGE, tuple(household_base.outcomes.values())),
        report,
    ):
        battery.record_phase(stage_report)
        if battery.enforce(stage_report.phase, mode=BlockingMode.MARKS_ARTIFACT):
            return battery.report_payload()
    payload = battery.report_payload()
    calibration_run.finalize_uk_scoped_gate_report(
        payload,
        posture=str(report_document["posture"]),
        aggregate_admin_measurement=report_document["aggregate_admin_measurement"],
    )
    calibration_run._write_json(report_path, payload)
    return payload


def finish_uk_national_checks(
    manifest: Any,
    store: Any,
    *,
    household_base: StageResult | None,
    household_base_save_path: Path,
    report_path: Path,
    results_path: Path,
    feed_results_path: Path,
    allow_unpinned_feed: bool,
    release_id: str,
    diagnostics_sha256: str,
    posture: UKRowwisePosture = UK_ROWWISE_NATIONAL_POSTURE,
    registry: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Write ``terminal_gates.json`` and finish the national build's
    ``national_feed`` and calibration parts, after its graph.

    The replay (:func:`replay_uk_national_gate_battery`) writes
    ``terminal_gates.json`` from the household-base stage and the check
    node's report. The ``national_feed`` part is then finished with the stage
    the targets node saved, under the build's ``--allow-unpinned-feed``
    (``allow_unpinned_feed``), which writes its part file at
    ``feed_results_path`` (:func:`finish_uk_national_feed`). The calibration
    part is finished last with the stage the preparation saved
    (``household_base_save_path``) and the stage the check node saved, which
    writes the part file at ``results_path`` and stops the build on a block.

    Returns:
        The ``terminal_gates.json`` payload.

    Raises:
        StageBlockedError: A stage blocks; both files are written first.
    """

    from .household_base_checks import HOUSEHOLD_BASE_STAGE

    artifacts = manifest.nodes[NATIONAL_GATES_NODE].opaque_artifacts
    document = json.loads(store.load_bytes(artifacts["gate_report"]))
    saved = store.load_bytes(artifacts["check_results"])
    payload = replay_uk_national_gate_battery(
        document,
        report_path=report_path,
        release_id=release_id,
        diagnostics_sha256=diagnostics_sha256,
        household_base=household_base,
        posture=posture,
    )
    # The feed pin's part first: it blocks only a feed the loader would
    # have refused, so the calibration part's block, if any, still stops the
    # build after both part files are written.
    finish_uk_national_feed(
        store.load_bytes(
            manifest.nodes[NATIONAL_TARGETS_NODE].opaque_artifacts["check_results"]
        ),
        release_id=release_id,
        results_path=feed_results_path,
        allow_unpinned_feed=allow_unpinned_feed,
    )
    finish_part(
        _uk_part_manifest(posture.gate_part),
        posture.gate_part,
        release_id=release_id,
        results_path=results_path,
        carried=(
            (HOUSEHOLD_BASE_STAGE, Path(household_base_save_path)),
            (NATIONAL_GATE_STAGE, saved),
        ),
        release_candidate=False,
        reduced_build=None,
        synthetic_smoke=False,
        conditions=NATIONAL_CHECK_CONDITIONS,
        registry=registry,
    )
    return payload


#: The release id of a dense gate report no Logbook attempt bound (a direct
#: ``execute_full_build`` call). It is never a build id, so the dense
#: contract's release-id binding cannot accept it, and the report is never
#: shippable.
UK_DENSE_UNBOUND_RELEASE_ID = "unbound-uk-dense-attempt"


def replay_uk_dense_gate_battery(
    gate_document: Mapping[str, Any],
    *,
    report_path: Path,
    release_id: str | None,
    release_candidate: bool,
    posture: UKRowwisePosture = UK_ROWWISE_DENSE_POSTURE,
) -> dict[str, object] | None:
    """Write the local gate report the dense release contract verifies.

    The graph evaluated every UK gate once (``uk.full.gates.calibrated``);
    the dense line ships the six-gate local battery, bound to its Logbook
    attempt by release id. The outcomes of the full document's ``local.end``
    stage report are projected onto the ``local`` part in the part's order —
    nothing is re-evaluated: both manifests hold the same frozen
    declarations, and the projection checks it — then replayed through the
    battery's write boundary under ``MARKS_ARTIFACT`` (the graph's own
    enforcement decides the build's exit status, so the replay never raises a
    block), and the part report's fields are grafted as the legacy local
    battery grafted them.

    A build no attempt bound (``release_id`` is ``None``) writes the report
    under :data:`UK_DENSE_UNBOUND_RELEASE_ID`, and it is never shippable.

    A target filter that selects no local targets drops the local fit claim:
    the graph recorded the local fit entries ``not_applicable`` (their run
    condition ``uk_local_targets_selected`` is false), which would read as
    shippable, so no report is written and ``None`` is returned.
    """

    from microcosm.build.gate_battery import (
        BlockingMode,
        GateBatteryRun,
        GatePhaseReport,
    )

    from .full_gates import UK_LOCAL_TARGETS_SELECTED, uk_full_gate_scope_receipt
    from .graph_terminal import decode_full_gate_report

    stage_reports, _ = decode_full_gate_report(gate_document)
    gates = _uk_part_manifest(posture.gate_part)
    (stage,) = gates.phases
    by_stage = {report.phase: report for report in stage_reports}
    if stage not in by_stage:
        raise ValueError(
            f"The dense gate report replays the full document's {stage} stage "
            "report; the document holds none."
        )
    report = by_stage[stage]
    if bool(gate_document["release_candidate"]) != bool(release_candidate):
        raise ValueError("The graph evaluated the gates under another release posture.")
    scope = uk_full_gate_scope_receipt(gate_document["selection_receipt"])
    if not scope["local_fit_claim"]:
        return None
    by_id = {outcome.entry.id: outcome for outcome in report.outcomes}
    missing = [entry.id for entry in gates.gates if entry.id not in by_id]
    if missing:
        raise ValueError(
            f"The graph's {stage} stage report has no outcome for local gate(s) "
            f"{missing}."
        )
    projected = tuple(by_id[entry.id] for entry in gates.gates)
    if tuple(outcome.entry for outcome in projected) != gates.gates:
        raise ValueError(
            "The graph evaluated a local gate under a different declaration."
        )
    # The replay runs only when the selection claims local fit, so the local
    # fit entries apply (full_gates.uk_full_gate_conditions).
    battery = GateBatteryRun(
        gates,
        release_id=release_id or UK_DENSE_UNBOUND_RELEASE_ID,
        report_path=report_path,
        release_candidate=release_candidate,
        registry=check_bindings("uk"),
        conditions={UK_LOCAL_TARGETS_SELECTED: True},
    )
    battery.record_phase(GatePhaseReport(stage, projected))
    battery.enforce(stage, mode=BlockingMode.MARKS_ARTIFACT)
    payload = battery.report_payload()
    if release_id is None:
        payload["shippable"] = False
    calibration_run.finalize_uk_scoped_gate_report(
        payload,
        posture="local_candidate",
        aggregate_admin_measurement=None,
    )
    calibration_run._write_json(report_path, payload)
    return payload


def national_run_config(
    *,
    posture: UKRowwisePosture,
    config: UKNationalBuildConfig,
    registry_document: Mapping[str, Any],
    driver_parameters: Mapping[str, Any],
) -> dict[str, object]:
    """The seam's ``run_config``: the attempt identity every record carries."""

    if not registry_document.get("national_registry"):
        raise ValueError(
            "The national run_config requires a compiled national register."
        )
    return {
        "pipeline": posture.pipeline,
        "release_id": posture.release_id,
        "register_sha256": registry_from_payload(
            registry_document["national_registry"]
        ).version,
        "calibration_year": int(config.calibration_year),
        "doctrine": national_doctrine_payload(config.doctrine),
        "doctrine_overrides": dict(config.doctrine_overrides),
        "ledger": dict(registry_document["ledger_provenance"]),
        "release_role": posture.role,
        "allow_unpinned_feed": bool(config.allow_unpinned_feed),
        "chronicle_feed_pin": dict(registry_document["chronicle_feed_pin"]),
        "rowwise_driver_parameters": dict(driver_parameters),
        "band_edge_register_sha256": registry_from_payload(
            registry_document["band_edge_registry"]
        ).version,
    }


def national_build_record(
    *,
    posture: UKRowwisePosture,
    build_id: str,
    run_config: Mapping[str, object],
    source_pins: Mapping[str, Mapping[str, object]],
    input_posture: Mapping[str, object],
    spine_provenance: Mapping[str, object],
    register: Mapping[str, object],
    calibration: Mapping[str, object],
    gate_report: Mapping[str, object],
    artifacts: Mapping[str, Mapping[str, object]],
    staging_delivery: Mapping[str, object] | None,
    graph: Mapping[str, object],
    certification_path: Path,
) -> dict[str, object]:
    """The seam-shaped ``build_record.json`` the release-cut certifier reads.

    ``certification_path`` is where certification writes its record: the
    build folder's ``build/`` (``national_build_folder``).
    """

    from microcosm.build.logbook_adoption import role_pins_digest
    from microcosm.build.staging_v2 import validate_staging_delivery

    record: dict[str, object] = {
        "schema_version": 1,
        "pipeline": posture.pipeline,
        "build_id": build_id,
        "run_config": dict(run_config),
        "source_pins": {k: dict(v) for k, v in source_pins.items()},
        "role_pins_digest": role_pins_digest(source_pins),
        "input_posture": dict(input_posture),
        "spine_provenance": dict(spine_provenance),
        "register": dict(register),
        "calibration": dict(calibration),
        "gate_summary": calibration_run._gate_summary(gate_report),
        # No shippability claim lives here: the calibration-scoped battery
        # covers eight of the declared gate entries. The release verdict is
        # the release-cut certification's, produced over this record.
        "certification": {
            "expected_artifact": str(certification_path),
            "producer": "tools/certify_build.py",
        },
        "artifacts": {k: dict(v) for k, v in artifacts.items()},
        "graph": dict(graph),
    }
    if staging_delivery is not None:
        record["staging_delivery"] = validate_staging_delivery(staging_delivery)
    return record
