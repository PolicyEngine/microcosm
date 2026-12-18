"""UK solver bindings over shared, ordered calibration artifacts.

Every solver consumes the original pool. Dense weights are not a selection
prior; filtering and installing the completed solution are separate structural
operations. Completed search and draw artifacts resume without repeating RNG.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from microcosm.calibrate import artifacts as calibration_artifacts
from microcosm.calibrate import calibrate
from microcosm.calibrate.artifacts import (
    PROBLEM_TYPE,
    RESULT_TYPE,
    SOLUTION_TYPE,
    decode_calibration_result,
    decode_problem,
    decode_solution,
    encode_calibration_result,
    encode_problem,
    encode_solution,
)
from microcosm.calibrate.exact_k import select_exact_k
from microcosm.calibrate.gates import HardConcrete
from microcosm.calibrate.initialization import contribution_initialization
from microcosm.calibrate.kernels import CalibrateAdamKernel
from microcosm.frame import Frame, MassChangeRecord, WeightKind, Weights
from microcosm.graph import (
    ArtifactInput,
    ArtifactOutput,
    ArtifactType,
    Capabilities,
    Determinism,
    KernelBase,
    KernelContext,
    KernelRegistry,
    KernelResult,
    Node,
    SeedSource,
    StructuralDelta,
    WeightTransition,
    source_hash,
)
from microcosm.graph.canonical import canonical_json

from . import dataset_size, size_checkpoint
from .dataset_size import UKSizeDraw, UKSizeL2, UKSizeSelection
from .graph_population import context_frame, population_slices
from .local_doctrine import (
    UK_LOCAL_L0_SEARCH_FLOOR,
    UK_LOCAL_SOLVE_EPOCHS,
    UK_LOCAL_TARGET_WEIGHT_RULES,
)
from .national_doctrine import UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS

SIZE_SEARCH_TYPE = ArtifactType("microcosm.uk.size-search", 1)
SIZE_DRAW_TYPE = ArtifactType("microcosm.uk.size-draw", 1)
SIZE_RECEIPT_TYPE = ArtifactType("microcosm.uk.size-receipt", 1)
_DEPENDENCIES = ("numpy", "pandas", "scipy", "torch")


@dataclass(frozen=True)
class UKGraphCalibrationConfig:
    """Solve and sizing settings, each a parameter of the node that uses it.

    ``baseline_pi_floor`` (#921) trims the refit's Horvitz–Thompson baseline
    (see :func:`~microcosm.build.uk_runtime.dataset_size.refit_uk_dataset_size`);
    it is a parameter of the size-refit node and of the rotated holdout that
    resizes with it, never of the search or the draw, so a resumed selection
    may refit under a different floor. ``0.0`` is the untrimmed default.
    """

    epochs: int = UK_LOCAL_SOLVE_EPOCHS
    learning_rate: float = 0.15
    seed: int = 42
    dataset_households: int | None = None
    selection_seed: int | None = None
    selection_pi_hi: float = 1.0
    selection_initial_lambda: float | None = None
    #: microcosm#1301: the lowest L0 penalty the size search may probe, a
    #: parameter of the search, draw and refit nodes beside the warm start
    #: (which must lie inside its bracket). Only a sized build reads it.
    selection_l0_search_floor: float = UK_LOCAL_L0_SEARCH_FLOOR
    baseline_pi_floor: float = 0.0
    target_weight_rule: str = "uniform"
    #: microcosm#1124: each size stage's L2 penalty (``None``: off). The
    #: selection's is a parameter of the search, draw and refit nodes; the
    #: refit's of the refit node alone, like ``baseline_pi_floor``. Off adds
    #: no node parameter, so a default build's node keys keep their params.
    selection_l2: UKSizeL2 | None = None
    refit_l2: UKSizeL2 | None = None

    def __post_init__(self):
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("Calibration epochs must be a positive integer.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Calibration learning rate must be positive and finite.")
        for seed in (self.seed, self.selection_seed):
            if seed is not None and (type(seed) is not int or seed < 0):
                raise ValueError("Calibration seeds must be nonnegative integers.")
        if self.dataset_households is not None and (
            type(self.dataset_households) is not int or self.dataset_households < 1
        ):
            raise ValueError("Dataset household count must be a positive integer.")
        dataset_size._check_pi_hi(self.selection_pi_hi)
        floor = dataset_size._check_l0_search_floor(self.selection_l0_search_floor)
        dataset_size._check_initial_lambda(self.selection_initial_lambda, floor=floor)
        dataset_size._check_baseline_pi_floor(self.baseline_pi_floor)
        for stage, l2 in (("selection", self.selection_l2), ("refit", self.refit_l2)):
            if l2 is None:
                continue
            if not isinstance(l2, UKSizeL2) or l2.stage != stage:
                raise ValueError(
                    f"{stage}_l2 must be a {stage}-stage UKSizeL2 or None."
                )
            if self.dataset_households is None:
                raise ValueError(f"A {stage} L2 penalty requires a dataset size.")
        admitted = (
            *UK_LOCAL_TARGET_WEIGHT_RULES,
            *(
                rule
                for rule in UK_NATIONAL_TARGET_WEIGHT_RULE_DECLARATIONS
                if rule not in UK_LOCAL_TARGET_WEIGHT_RULES
            ),
        )
        if self.target_weight_rule not in admitted:
            raise ValueError(
                f"Unknown target_weight_rule {self.target_weight_rule!r}; admitted: "
                f"{admitted}."
            )


@dataclass(frozen=True)
class UKCalibrationNodes:
    nodes: tuple[Node, ...]
    population: str
    result_producer: str
    problem_producer: str
    solution_producer: str
    size_producer: str | None
    dense_producer: str


def _axis(frame: Frame) -> list:
    return frame.table("household")["household_id"].tolist()


def _inputs(context: KernelContext):
    frame = context_frame(context)
    problem = decode_problem(context.artifacts["problem"].payload)
    if (
        tuple(_axis(frame)) != problem.entity_ids
        or problem.problem.weight_entity != "household"
    ):
        raise ValueError("UK solve requires its exact original household axis.")
    weights = frame.weights_for("household")
    if weights.kind != problem.problem.initial_weights.kind or not np.array_equal(
        weights.values, problem.problem.initial_weights.values
    ):
        raise ValueError("UK solve requires the original pool weights.")
    if problem.problem.skipped:
        raise ValueError("UK solve cannot silently omit selected targets.")
    return frame, problem


def _dense(context, frame, problem):
    return decode_calibration_result(
        context.artifacts["dense"].payload, frame=frame, problem=problem
    )


def _solution(result, frame, problem):
    if result.frame.mass_log[: len(frame.mass_log)] != frame.mass_log:
        raise ValueError("Calibration replaced the original pool mass ledger.")
    return encode_solution(
        result.weights,
        entity_ids=_axis(result.frame),
        problem_sha256=problem.sha256,
        diagnostics={
            "frame_mass_log_append": [
                asdict(record)
                for record in result.frame.mass_log[len(frame.mass_log) :]
            ]
        },
    )


def restore_uk_graph_result(
    pool: Frame,
    *,
    problem_payload: bytes,
    result_payload: bytes,
    solution_payload: bytes,
    original_problem_payload: bytes | None = None,
):
    """Rebuild completed diagnostics and exact legacy mass evidence, never solve.

    A compact result has its own HT-normalized initial weights and matrix.
    Its original problem is required to authenticate the supplied full pool.
    ``solution_payload`` is the original-bound installation solution.
    """
    problem = decode_problem(problem_payload)
    original = (
        problem
        if original_problem_payload is None
        else decode_problem(original_problem_payload)
    )
    if (
        tuple(_axis(pool)) != original.entity_ids
        or not np.array_equal(
            pool.weights_for("household").values,
            original.problem.initial_weights.values,
        )
        or pool.weights_for("household").kind != original.problem.initial_weights.kind
    ):
        raise ValueError("Completed result requires its authenticated original pool.")
    if (
        problem.sha256 != original.sha256
        and problem.bindings.get("original_problem_sha256") != original.sha256
    ):
        raise ValueError(
            "Compact result is not bound to the supplied original problem."
        )
    solution = decode_solution(
        solution_payload, problem_sha256=original.sha256, entity_ids=problem.entity_ids
    )
    ids = set(problem.entity_ids)
    selected = pool.select(
        pool.table("person")["person_household_id"].isin(ids).to_numpy()
    )
    if tuple(_axis(selected)) != problem.entity_ids:
        raise ValueError("Completed result is not an ordered subset of the pool.")
    initial_frame = Frame(
        {e: selected.table(e) for e in selected.entities},
        selected.schema,
        {"household": problem.problem.initial_weights},
        selected.strata,
        mass_log=pool.mass_log,
        metadata=pool.metadata,
    )
    result = decode_calibration_result(
        result_payload, frame=initial_frame, problem=problem
    )
    if not np.array_equal(result.weights, solution.weights):
        raise ValueError("Completed result disagrees with its installed solution.")
    records = tuple(
        MassChangeRecord(**dict(row))
        for row in solution.diagnostics["frame_mass_log_append"]
    )
    if records and (
        not np.isclose(records[0].old_total, selected.weights_for("household").total)
        or not np.isclose(records[-1].new_total, float(result.weights.sum()))
    ):
        raise ValueError("Completed result mass evidence differs from its boundary.")
    final_frame = Frame(
        {e: selected.table(e) for e in selected.entities},
        selected.schema,
        {"household": result.frame.weights_for("household")},
        selected.strata,
        mass_log=(*pool.mass_log, *records),
        metadata=pool.metadata,
    )
    return replace(result, frame=final_frame)


def _size_solve_modules() -> tuple[object, ...]:
    """What the size search and refit compute through beyond the shared hash:
    the target weights, with the doctrine, local target areas and UK-wide
    geography their solves read (microcosm#931)."""

    import microcosm.calibrate.geography_constants as geography_constants
    import microcosm.calibrate.target_loss_rules as calibrate_target_loss_rules

    from . import (
        local_doctrine,
        local_targets,
        loss_families,
        national_doctrine,
        target_weights,
    )

    return (
        target_weights,
        local_doctrine,
        local_targets,
        national_doctrine,
        geography_constants,
        # target_weights and national_doctrine compute every weight with the
        # shared rules (microcosm#1729), on the loss families the UK declares.
        calibrate_target_loss_rules,
        loss_families,
    )


def _calibration_hash(kernel: KernelBase, *modules: object) -> str:
    """The implementation hash every solve kernel shares, over ``modules`` too.

    Every solve kernel computes through the frame it rebuilds on
    national_frame's schema, the targets' hierarchy and monetary checks in
    microcosm.calibrate, the compiler ``calibrate`` calls for target rows
    stored before calibration (microcosm.calibrate.stored_rows) and the
    canonical encoding of its artifacts. The size
    search and refit add what :func:`_size_solve_modules` names, which the
    dense solve and the other kernels sharing this hash do not compute
    through (microcosm#931). test_uk_graph derives each kernel's set.
    """

    import microcosm.calibrate.hierarchy as calibrate_hierarchy
    import microcosm.calibrate.monetary_binding as monetary_binding
    import microcosm.calibrate.stored_rows as calibrate_stored_rows
    from microcosm.frame import table_copies as frame_table_copies

    from . import national_frame

    return hashlib.sha256(
        canonical_json(
            {
                "solver": CalibrateAdamKernel().implementation_hash(),
                "adapter": source_hash(
                    type(kernel),
                    dataset_size,
                    size_checkpoint,
                    calibration_artifacts,
                    context_frame,
                    # context_frame copies each table once (microcosm#1746).
                    frame_table_copies,
                    select_exact_k,
                    HardConcrete,
                    contribution_initialization,
                    national_frame,
                    calibrate_hierarchy,
                    monetary_binding,
                    calibrate_stored_rows,
                    canonical_json,
                    *modules,
                    dependencies=kernel.capabilities.dependencies,
                ),
            }
        )
    ).hexdigest()


class _CalibrationKernel(KernelBase):
    def implementation_hash(self):
        return _calibration_hash(self)


class UKSizeCheckpointImportKernel(_CalibrationKernel):
    """Authenticate existing external checkpoints as explicit graph sources."""

    ref = "uk.full.size_checkpoint_import@1"
    capabilities = Capabilities(Determinism.DETERMINISTIC, dependencies=_DEPENDENCIES)

    def run(self, context):
        frame, problem = _inputs(context)
        manifest_path = context.sources[context.params["manifest_source"]]
        arrays_path = context.sources[context.params["arrays_source"]]
        identity = json.loads(context.params["identity_json"])
        stored = json.loads(manifest_path.read_bytes())
        # The historical loader accepts requested subsets. Graph import must
        # authenticate every stored caller pin rather than leave old source,
        # selector or K settings outside the comparison.
        if set(identity) != set(stored.get("identity", {})):
            raise ValueError(
                "Size checkpoint import requires every original identity field."
            )
        restored = size_checkpoint.load_uk_size_checkpoint_files(
            manifest_path,
            arrays_path,
            frame=frame,
            target_set=problem.to_target_set(),
            identity=identity,
        )
        dense, selection = restored.dense, restored.selection
        for key in ("epochs", "learning_rate"):
            if dense.options[key] != context.params[key]:
                raise ValueError(f"Imported dense solve has different {key}.")
        if dense.options["seed"] != context.params["dense_seed"]:
            raise ValueError("Imported dense solve has a different seed.")
        for key in ("households", "epochs", "learning_rate", "seed"):
            if getattr(selection, key) != context.params[key]:
                raise ValueError(f"Imported size search has different {key}.")
        binding = problem.bindings
        if (
            dense.options["mass"] != "free"
            or dense.options["mass_reason"] != binding["mass_reason"]
            or dense.options["max_weight_ratio"] != binding["max_weight_ratio"]
            or dense.target_loss_cap != binding["target_loss_cap"]
            or not np.array_equal(
                dense.target_loss_weights, binding["target_loss_weights"]
            )
            or (
                binding.get("target_loss_scales") is not None
                and not np.allclose(
                    dense.target_loss_scales, binding["target_loss_scales"]
                )
            )
        ):
            raise ValueError("Imported dense solve has a different solve doctrine.")
        metadata = {
            "method": "contribution_informed_l0",
            "problem_sha256": problem.sha256,
            "protected": selection.protected.tolist(),
            "households": selection.households,
            "epochs": selection.epochs,
            "learning_rate": selection.learning_rate,
            "seed": selection.seed,
            "pi_hi": selection.search_pi_hi,
        }
        return KernelResult(
            artifacts={
                "dense": encode_calibration_result(
                    dense, entity_ids=problem.entity_ids, problem_sha256=problem.sha256
                ),
                "search": encode_calibration_result(
                    selection.selection,
                    entity_ids=problem.entity_ids,
                    problem_sha256=problem.sha256,
                ),
                "selection": canonical_json(metadata),
            }
        )


class _ObservedSolveKernel(_CalibrationKernel):
    """A solving kernel whose epochs an operational observer may watch.

    ``progress_callback`` receives the calibrator's progress events (progress
    lines, staging telemetry rows). It is registered like the gate kernels'
    coverage engine: instance state, never part of the node key or the
    implementation hash, so an observed and an unobserved solve share one
    cache entry. The size kernels' events carry the ``phase``
    (``size_search``, ``size_refit``) that :mod:`.dataset_size` tags; the
    dense solve's carry none.
    """

    def __init__(self, *, progress_callback=None):
        self.progress_callback = progress_callback


#: The doctrine fields the dense node does not pass to the solver, with the
#: one value it solves under: free mass, the default target-loss scales with
#: the reviewed family floors (microcosm#1240) and no L0 penalty. A problem that binds another value would record a doctrine
#: the solve did not honour, so the node refuses it instead.
UK_DENSE_SOLVE_FIXED_DOCTRINE: Mapping[str, object] = {
    "mass_rule": "free",
    "scale_rule": "default_target_loss_scales_with_family_floors",
    "l0_lambda": 0.0,
}


#: The scale rules the dense node honours: its own (the default with the
#: family floors, which a problem binds together with the row scales it
#: yields) and the plain default, which a problem binds without row scales
#: and which coincides with the floors rule wherever no floored family has a
#: row (the national seam).
UK_DENSE_HONOURED_SCALE_RULES = (
    "default_target_loss_scales_with_family_floors",
    "default_target_loss_scales",
)


def refuse_unhonoured_solve_doctrine(binding: Mapping[str, object]) -> None:
    """Refuse a problem whose bound doctrine the dense solve cannot honour."""

    for key, honoured in UK_DENSE_SOLVE_FIXED_DOCTRINE.items():
        if key not in binding:
            continue
        bound = binding[key]
        if key == "l0_lambda":
            bound = float(bound)
        if key == "scale_rule":
            if bound not in UK_DENSE_HONOURED_SCALE_RULES:
                raise ValueError(
                    f"UK dense solve cannot honour {key}={binding[key]!r}: it solves "
                    f"under {honoured!r}."
                )
            continue
        if bound != honoured:
            raise ValueError(
                f"UK dense solve cannot honour {key}={binding[key]!r}: it solves "
                f"under {honoured!r}."
            )


class UKDenseSolveKernel(_ObservedSolveKernel):
    ref = "uk.full.dense@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        seed_source=SeedSource.PARAM,
        dependencies=_DEPENDENCIES,
    )

    @staticmethod
    def _admit(context) -> None:
        """The solve's admission, declared by the node.

        The dense line (the default, ``admission`` absent) solves only after
        its source preflight battery permitted the artifact. The national
        line (``admission="bound_spine"``) runs no pre-solve battery: it
        solves the bound spine checkpoint, whose provenance artifact the
        bound-spine node emits only after the sidecar, content identity and
        gate report authenticated (microcosm#823 through the graph).
        """
        from .graph_terminal import decode_full_gate_report

        admission = str(context.params.get("admission", "preflight"))
        if admission == "bound_spine":
            if "spine_provenance" not in context.artifacts:
                raise ValueError(
                    "National calibration requires the bound spine's provenance artifact."
                )
            provenance = json.loads(context.artifacts["spine_provenance"].payload)
            binding = provenance.get("spine_gate_report")
            if not isinstance(binding, Mapping) or not binding.get("sha256"):
                raise ValueError(
                    "National calibration requires a spine provenance bound to its gate report."
                )
            return
        if admission != "preflight":
            raise ValueError(f"Unknown dense calibration admission {admission!r}.")
        if "preflight" not in context.artifacts:
            raise ValueError(
                "Dense calibration requires its source preflight artifact."
            )
        stage_reports, classification = decode_full_gate_report(
            context.artifacts["preflight"].payload
        )
        if [report.phase for report in stage_reports] != ["national.preflight"]:
            raise ValueError(
                "Dense calibration requires the one national.preflight stage report."
            )
        if not classification["artifact_permitted"]:
            raise ValueError("Dense calibration refused by the source preflight.")

    def run(self, context):
        self._admit(context)
        frame, problem = _inputs(context)
        if "imported_dense" in context.artifacts:
            result = decode_calibration_result(
                context.artifacts["imported_dense"].payload,
                frame=frame,
                problem=problem,
            )
            return KernelResult(
                artifacts={
                    "result": context.artifacts["imported_dense"].payload,
                    "solution": _solution(result, frame, problem),
                }
            )
        binding = problem.bindings
        # These are the maintained full-build doctrine values carried by the
        # selected problem, regardless of the geographic scope of its rows.
        required = {
            "mass_reason",
            "max_weight_ratio",
            "target_loss_weights",
            "target_loss_cap",
        }
        if not required <= set(binding):
            raise ValueError("UK ordered problem is missing its solve doctrine.")
        refuse_unhonoured_solve_doctrine(binding)
        bound_scales = binding.get("target_loss_scales")
        # A problem under the floors rule binds the row scales the rule
        # yields; one under the plain default binds none and solves under
        # the solver's default, which coincides with the floors rule there.
        floors_rule = UK_DENSE_SOLVE_FIXED_DOCTRINE["scale_rule"]
        bound_rule = binding.get("scale_rule")
        if bound_rule == floors_rule and bound_scales is None:
            raise ValueError(
                f"UK ordered problem binds scale_rule={bound_rule!r} without its "
                "target_loss_scales."
            )
        if bound_rule == "default_target_loss_scales" and bound_scales is not None:
            raise ValueError(
                "UK ordered problem binds target_loss_scales under the plain default "
                "scale rule."
            )
        result = calibrate(
            frame,
            problem.to_target_set(),
            weight_entity="household",
            epochs=context.params["epochs"],
            learning_rate=context.params["learning_rate"],
            seed=context.params["seed"],
            mass="free",
            mass_reason=binding["mass_reason"],
            max_weight_ratio=binding["max_weight_ratio"],
            target_loss_weights=np.asarray(
                binding["target_loss_weights"], dtype=np.float64
            ),
            target_loss_scales=(
                None
                if bound_scales is None
                else np.asarray(bound_scales, dtype=np.float64)
            ),
            target_loss_cap=binding["target_loss_cap"],
            progress_callback=self.progress_callback,
        )
        return KernelResult(
            artifacts={
                "result": encode_calibration_result(
                    result, entity_ids=problem.entity_ids, problem_sha256=problem.sha256
                ),
                "solution": _solution(result, frame, problem),
            }
        )


def _full_pool(frame, context):
    k = context.params["households"]
    if k > frame.n("household"):
        raise ValueError(
            "Requested dataset size exceeds the original pool; never clamped."
        )
    return k == frame.n("household")


class UKSizeSearchKernel(_ObservedSolveKernel):
    ref = "uk.full.size_search@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        seed_source=SeedSource.PARAM,
        dependencies=_DEPENDENCIES,
    )

    def implementation_hash(self):
        return _calibration_hash(self, *_size_solve_modules())

    def run(self, context):
        frame, problem = _inputs(context)
        dense = _dense(context, frame, problem)
        if "search" in context.artifacts:
            _selection(context, frame, problem)
            return KernelResult(
                artifacts={
                    "result": context.artifacts["search"].payload,
                    "selection": context.artifacts["selection"].payload,
                }
            )
        if _full_pool(frame, context):
            metadata = {
                "method": "full_pool",
                "problem_sha256": problem.sha256,
                **dict(context.params),
            }
            result_payload = context.artifacts["dense"].payload
        else:
            selection = dataset_size.select_uk_dataset_size(
                frame,
                dense,
                progress_callback=self.progress_callback,
                **dict(context.params),
            )
            metadata = {
                "method": "contribution_informed_l0",
                "problem_sha256": problem.sha256,
                "protected": selection.protected.tolist(),
                **dict(context.params),
            }
            result_payload = encode_calibration_result(
                selection.selection,
                entity_ids=problem.entity_ids,
                problem_sha256=problem.sha256,
            )
        return KernelResult(
            artifacts={"result": result_payload, "selection": canonical_json(metadata)}
        )


def _selection(context, frame, problem):
    metadata = json.loads(context.artifacts["selection"].payload)
    if metadata["problem_sha256"] != problem.sha256:
        raise ValueError("Size search belongs to a different ordered problem.")
    for key in ("households", "epochs", "learning_rate", "seed"):
        if metadata[key] != context.params[key]:
            raise ValueError(f"Size search has a different {key}.")
    if metadata["method"] == "full_pool":
        if not _full_pool(frame, context):
            raise ValueError("Full-pool receipt used for a compact request.")
        return None
    if metadata["method"] != "contribution_informed_l0":
        raise ValueError("Unknown UK size-search method.")
    raw_protected = np.asarray(metadata["protected"])
    if raw_protected.dtype != np.bool_ or raw_protected.shape != (
        frame.n("household"),
    ):
        raise ValueError("Size search protected mask is not aligned.")
    return UKSizeSelection(
        decode_calibration_result(
            context.artifacts["search"].payload, frame=frame, problem=problem
        ),
        raw_protected,
        metadata["households"],
        metadata["epochs"],
        metadata["learning_rate"],
        metadata["seed"],
        metadata["pi_hi"],
    )


class UKSizeDrawKernel(_CalibrationKernel):
    ref = "uk.full.size_draw@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        seed_source=SeedSource.PARAM,
        dependencies=_DEPENDENCIES,
    )

    def run(self, context):
        frame, problem = _inputs(context)
        dense = _dense(context, frame, problem)
        selection = _selection(context, frame, problem)
        if selection is None:
            draw = {"method": "full_pool", "support": list(range(frame.n("household")))}
        else:
            result = dataset_size.draw_uk_dataset_size(
                frame,
                dense,
                selection=selection,
                households=context.params["households"],
                seed=context.params["seed"],
                pi_hi=context.params["pi_hi"],
            )
            draw = {"method": "exact_count", **asdict(result)}
            for key in ("support", "inclusion_probabilities"):
                draw[key] = draw[key].tolist()
        return KernelResult(
            artifacts={
                "draw": canonical_json({"problem_sha256": problem.sha256, **draw})
            }
        )


class UKSizeRefitKernel(_ObservedSolveKernel):
    ref = "uk.full.size_refit@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        seed_source=SeedSource.PARAM,
        dependencies=_DEPENDENCIES,
    )

    def implementation_hash(self):
        return _calibration_hash(self, *_size_solve_modules())

    def run(self, context):
        frame, problem = _inputs(context)
        dense = _dense(context, frame, problem)
        selection = _selection(context, frame, problem)
        draw = json.loads(context.artifacts["draw"].payload)
        if selection is None:
            if draw.get("problem_sha256") != problem.sha256:
                raise ValueError("Exact-count draw belongs to another ordered problem.")
            if draw.get("method") != "full_pool" or draw.get("support") != list(
                range(frame.n("household"))
            ):
                raise ValueError("Full-pool draw has a different support.")
            cached_draw = None
        else:
            cached_draw = UKSizeDraw.from_payload(draw, problem_sha256=problem.sha256)
            if cached_draw is None:
                raise ValueError("Compact refit requires a completed exact-count draw.")
        compact = dataset_size.refit_uk_dataset_size(
            frame,
            dense,
            selection=selection,
            draw=cached_draw,
            progress_callback=self.progress_callback,
            **dict(context.params),
        )
        result = compact.result
        ids = _axis(result.frame)
        if selection is None:
            compact_payload = context.artifacts["problem"].payload
            result_payload = context.artifacts["dense"].payload
            compact_problem = problem
        else:
            compact_payload = encode_problem(
                result.problem,
                entity_ids=ids,
                target_metadata=problem.target_metadata,
                bindings={
                    **dict(problem.bindings),
                    "original_problem_sha256": problem.sha256,
                },
            )
            compact_problem = decode_problem(compact_payload)
            result_payload = encode_calibration_result(
                result, entity_ids=ids, problem_sha256=compact_problem.sha256
            )
        return KernelResult(
            artifacts={
                "problem": compact_payload,
                "result": result_payload,
                "solution": _solution(result, frame, problem),
                "refit_solution": _solution(result, frame, compact_problem),
                "size": canonical_json(
                    {
                        **compact.receipt,
                        "problem_sha256": problem.sha256,
                        "household_ids": ids,
                    }
                ),
            }
        )


class UKSizeFilterKernel(_CalibrationKernel):
    ref = "uk.full.selected@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        structural=StructuralDelta.FILTER,
        dependencies=_DEPENDENCIES,
    )

    def run(self, context):
        frame = context_frame(context)
        problem = decode_problem(context.artifacts["problem"].payload)
        solution = decode_solution(
            context.artifacts["solution"].payload, problem_sha256=problem.sha256
        )
        selected = set(solution.entity_ids)
        if [i for i in _axis(frame) if i in selected] != list(solution.entity_ids):
            raise ValueError("Selected household IDs are not an ordered pool subset.")
        person = frame.table("person")
        keep = pd.Series(
            person["person_household_id"].isin(selected).to_numpy(),
            index=pd.Index(person["person_id"], name="person_id"),
            dtype=bool,
        )
        return KernelResult(keep=keep)


class UKInstallCalibrationKernel(_CalibrationKernel):
    ref = "uk.full.calibrated@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        structural=StructuralDelta.REWEIGHT,
        dependencies=_DEPENDENCIES,
    )

    def run(self, context):
        frame = context_frame(context)
        problem = decode_problem(context.artifacts["problem"].payload)
        solution = decode_solution(
            context.artifacts["solution"].payload,
            problem_sha256=problem.sha256,
            entity_ids=_axis(frame),
        )
        return KernelResult(
            weights=Weights(solution.weights, kind=WeightKind.CALIBRATED),
            receipt={
                "frame_mass_log_append": solution.diagnostics["frame_mass_log_append"]
            },
        )


def uk_calibration_nodes(
    *,
    base: str,
    columns: Mapping[tuple[str, str], str],
    problem_producer: str,
    problem_artifact: str = "problem",
    prefix: str = "uk.full",
    config: UKGraphCalibrationConfig | None = None,
    checkpoint_identity: Mapping | None = None,
    checkpoint_sources: tuple[str, str] = (
        "uk_size_checkpoint_manifest",
        "uk_size_checkpoint_arrays",
    ),
) -> UKCalibrationNodes:
    """Compose the same numerical route for every selected target scope."""
    config = UKGraphCalibrationConfig() if config is None else config
    inputs = population_slices(columns)
    problem_input = ArtifactInput(
        "problem", problem_producer, problem_artifact, PROBLEM_TYPE
    )
    dense_id = f"{prefix}.dense"
    checkpoint_id = f"{prefix}.size_checkpoint_import"
    imported_dense = (
        ()
        if checkpoint_identity is None
        else (ArtifactInput("imported_dense", checkpoint_id, "dense", RESULT_TYPE),)
    )
    nodes = [
        Node(
            id=dense_id,
            kernel=UKDenseSolveKernel.ref,
            population=base,
            inputs=inputs,
            params={
                "epochs": config.epochs,
                "learning_rate": config.learning_rate,
                "seed": config.seed,
            },
            artifact_inputs=(problem_input, *imported_dense),
            artifact_outputs=(
                ArtifactOutput("result", RESULT_TYPE),
                ArtifactOutput("solution", SOLUTION_TYPE),
            ),
        )
    ]
    if checkpoint_identity is not None:
        if config.dataset_households is None:
            raise ValueError(
                "Importing a size checkpoint requires an explicit dataset size."
            )
        nodes.insert(
            0,
            Node(
                id=checkpoint_id,
                kernel=UKSizeCheckpointImportKernel.ref,
                population=base,
                inputs=inputs,
                sources=checkpoint_sources,
                params={
                    "identity_json": canonical_json(checkpoint_identity).decode(),
                    "manifest_source": checkpoint_sources[0],
                    "arrays_source": checkpoint_sources[1],
                    "epochs": config.epochs,
                    "learning_rate": config.learning_rate,
                    "dense_seed": config.seed,
                    "seed": config.seed
                    if config.selection_seed is None
                    else config.selection_seed,
                    "households": config.dataset_households,
                },
                artifact_inputs=(problem_input,),
                artifact_outputs=(
                    ArtifactOutput("dense", RESULT_TYPE),
                    ArtifactOutput("search", RESULT_TYPE),
                    ArtifactOutput("selection", SIZE_SEARCH_TYPE),
                ),
            ),
        )
    solution_producer = result_producer = dense_id
    result_problem_producer = problem_producer
    size_producer = None
    final_base = base
    if config.dataset_households is not None:
        params = {
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "seed": config.seed
            if config.selection_seed is None
            else config.selection_seed,
            "households": config.dataset_households,
            "pi_hi": config.selection_pi_hi,
            # microcosm#1115: a warm-start penalty for the budget search; the
            # search verifies it like any probe, so it is a parameter of the
            # search node and of the nodes that reuse its selection.
            "initial_lambda": config.selection_initial_lambda,
            # microcosm#1301: the search's L0 floor. The doctrine module is not
            # in the kernels' code hash, so the floor keys the nodes here.
            "l0_search_floor": config.selection_l0_search_floor,
            **({} if config.selection_l2 is None else config.selection_l2.params()),
        }
        dense_input = ArtifactInput("dense", dense_id, "result", RESULT_TYPE)
        search_id, draw_id, refit_id = (
            f"{prefix}.{s}" for s in ("size_search", "size_draw", "size_refit")
        )
        nodes.append(
            Node(
                id=search_id,
                kernel=UKSizeSearchKernel.ref,
                population=base,
                inputs=inputs,
                params=params,
                artifact_inputs=(
                    problem_input,
                    dense_input,
                    *(
                        ()
                        if checkpoint_identity is None
                        else (
                            ArtifactInput(
                                "search", checkpoint_id, "search", RESULT_TYPE
                            ),
                            ArtifactInput(
                                "selection",
                                checkpoint_id,
                                "selection",
                                SIZE_SEARCH_TYPE,
                            ),
                        )
                    ),
                ),
                artifact_outputs=(
                    ArtifactOutput("result", RESULT_TYPE),
                    ArtifactOutput("selection", SIZE_SEARCH_TYPE),
                ),
            )
        )
        search_inputs = (
            problem_input,
            dense_input,
            ArtifactInput("search", search_id, "result", RESULT_TYPE),
            ArtifactInput("selection", search_id, "selection", SIZE_SEARCH_TYPE),
        )
        nodes.append(
            Node(
                id=draw_id,
                kernel=UKSizeDrawKernel.ref,
                population=base,
                inputs=inputs,
                params=params,
                artifact_inputs=search_inputs,
                artifact_outputs=(ArtifactOutput("draw", SIZE_DRAW_TYPE),),
            )
        )
        nodes.append(
            Node(
                id=refit_id,
                kernel=UKSizeRefitKernel.ref,
                population=base,
                inputs=inputs,
                params={
                    **params,
                    "baseline_pi_floor": config.baseline_pi_floor,
                    **({} if config.refit_l2 is None else config.refit_l2.params()),
                },
                artifact_inputs=(
                    *search_inputs,
                    ArtifactInput("draw", draw_id, "draw", SIZE_DRAW_TYPE),
                ),
                artifact_outputs=(
                    ArtifactOutput("result", RESULT_TYPE),
                    ArtifactOutput("problem", PROBLEM_TYPE),
                    ArtifactOutput("solution", SOLUTION_TYPE),
                    ArtifactOutput("refit_solution", SOLUTION_TYPE),
                    ArtifactOutput("size", SIZE_RECEIPT_TYPE),
                ),
            )
        )
        solution_producer = result_producer = result_problem_producer = (
            size_producer
        ) = refit_id
        final_base = f"{prefix}.selected"
        nodes.append(
            Node(
                id=final_base,
                kernel=UKSizeFilterKernel.ref,
                base=base,
                inputs=inputs,
                structural=StructuralDelta.FILTER,
                mass="free",
                artifact_inputs=(
                    problem_input,
                    ArtifactInput("solution", refit_id, "solution", SOLUTION_TYPE),
                ),
            )
        )
    calibrated = f"{prefix}.calibrated"
    nodes.append(
        Node(
            id=calibrated,
            kernel=UKInstallCalibrationKernel.ref,
            base=final_base,
            inputs=inputs,
            structural=StructuralDelta.REWEIGHT,
            mass="free",
            weights=WeightTransition("household", "calibrated", mass="free"),
            artifact_inputs=(
                problem_input,
                ArtifactInput("solution", solution_producer, "solution", SOLUTION_TYPE),
            ),
        )
    )
    return UKCalibrationNodes(
        tuple(nodes),
        calibrated,
        result_producer,
        result_problem_producer,
        solution_producer,
        size_producer,
        dense_id,
    )


def register_uk_calibration_kernels(
    registry: KernelRegistry, *, progress_callback=None
) -> KernelRegistry:
    """Register the calibration kernels; ``progress_callback`` observes every solve.

    The one observer is handed to the dense solve, the size search and the
    refit (see :class:`_ObservedSolveKernel`); the import, draw, filter and
    install kernels solve nothing and take none.
    """
    for kernel in (UKDenseSolveKernel, UKSizeSearchKernel, UKSizeRefitKernel):
        registry.register(kernel(progress_callback=progress_callback))
    for kernel in (
        UKSizeCheckpointImportKernel,
        UKSizeDrawKernel,
        UKSizeFilterKernel,
        UKInstallCalibrationKernel,
    ):
        registry.register(kernel())
    return registry
