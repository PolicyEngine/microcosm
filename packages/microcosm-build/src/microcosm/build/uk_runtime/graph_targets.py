"""One full UK target surface: source compilation, selection and contributions."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

import microcosm.calibrate.artifacts as calibrate_artifacts
import microcosm.calibrate.matrix as calibrate_matrix
import microcosm.calibrate.target_sets as calibrate_target_sets
from microcosm.build import cross_grain, declared_registers
from microcosm.calibrate import CalibrationHierarchy, TargetRegistry, TargetSpec
from microcosm.calibrate.artifacts import (
    PROBLEM_TYPE,
    _pack,
    _unpack,
    decode_problem,
    encode_problem,
)
from microcosm.calibrate.target_sets import select_by_levels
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
    Node,
    SourceRef,
    source_hash,
)
from microcosm.graph.canonical import canonical_json
from microcosm.graph.codecs import SOURCE_CODECS

from . import (
    full_measure,
    full_problem,
    ladder_targets,
    ledger_targets,
    local_doctrine,
    support_floor,
    target_sets,
    target_weights,
)
from .full_measure import resolve_uk_full_national_problem
from .full_problem import build_uk_full_local_problem
from .full_targets import CHRONICLE_SOURCE_CODEC, load_chronicle_source_bytes
from .geography_ladder import load_uk_oa_ladder, uk_area_region_codes
from .graph_population import (
    context_frame,
    population_columns,
    population_slices,
)
from .ladder_targets import (
    ladder_target_provenance,
    ladder_vs_chronicle_household_dispersion,
)
from .ledger_targets import (
    load_uk_local_target_reference_membership,
    uk_census_household_uprating,
    uk_nation_households_reference,
    uk_off_surface_cells,
    uk_small_cell_deferred_cells,
)
from .local_rowwise import (
    UKRowwiseNationalRows,
    compile_uk_full_problem,
    prepare_uk_full_solve,
)
from .solve_scope import uk_solve_fingerprint

TARGET_SURFACE_TYPE = ArtifactType("microcosm.uk.full-target-surface", 1)
TARGET_SELECTION_TYPE = ArtifactType("microcosm.uk.full-target-selection", 1)
MEASURE_TYPE = ArtifactType("microcosm.uk.full-measured-contributions", 1)


def register_uk_source_codecs(registry=SOURCE_CODECS) -> None:
    """Register the UK raw-byte source codecs the target nodes bind.

    Registration is explicit and idempotent: importing this module leaves the
    shared registry untouched, and the driver's kernel registration is the one
    place the chronicle consumer-facts codec joins ``SOURCE_CODECS`` before a
    graph runs. The shared codec suite checks that the shipped raw-bytes codec
    is present and behaves, and tolerates a country codec registered beside it
    (it no longer asserts the shipped set is the whole registry); the registry
    itself refuses a name claimed by a different loader, and re-registering the
    same loader is a no-op by its own rule.
    """

    registry.register_bytes(CHRONICLE_SOURCE_CODEC, load_chronicle_source_bytes)


def registry_payload(registry: TargetRegistry) -> dict:
    return {"country": "uk", "specs": [spec.to_dict() for spec in registry.specs]}


def registry_from_payload(payload: Mapping) -> TargetRegistry:
    if payload.get("country") != "uk" or not isinstance(payload.get("specs"), list):
        raise ValueError("Invalid UK target registry artifact.")
    return TargetRegistry(
        [TargetSpec.from_dict(spec) for spec in payload["specs"]], country="uk"
    )


def target_geography(spec: TargetSpec) -> str:
    """Resolve explicit metadata without interpreting legacy registry buckets.

    The rule is declared in ``uk/spec/target_sets.yaml`` (microcosm#1759): the
    level is ``geography_level`` or ``ledger_geography_level``, the two must
    agree when both are set, and it must be one of the five UK grains.
    """

    return target_sets.uk_target_level(spec)


def _surface_records(frame: pd.DataFrame) -> list[dict]:
    def native(value):
        if isinstance(value, np.generic):
            value = value.item()
        if value is pd.NA or (isinstance(value, float) and np.isnan(value)):
            return None
        return value

    def encode(key, value):
        # #855: the local surface carries each spec's CalibrationHierarchy;
        # store it exactly as TargetSpec.to_dict does.
        if key == "hierarchy":
            return None if value is None else value.to_dict()
        return native(value)

    # Preserve the exact binary float values; decimal-rounding table codecs
    # can silently change target values on their first graph registration.
    return [
        {key: encode(key, value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _surface_frame(payload: Mapping) -> pd.DataFrame:
    """Rebuild the stored local surface, decoding what ``_surface_records`` encoded.

    The frame crosses a graph node boundary as JSON, so a spec's
    ``CalibrationHierarchy`` comes back as a mapping; the problem assembly
    hands each row's hierarchy to ``Target``, which refuses a mapping (found by
    the first licensed graph build). Main's rowwise tool never serialises the
    frame and never saw this.
    """

    surface = pd.DataFrame(payload["surface"], columns=payload["surface_columns"])
    if "hierarchy" in surface.columns:
        surface["hierarchy"] = [
            CalibrationHierarchy.from_dict(dict(value))
            if isinstance(value, Mapping)
            else value
            for value in surface["hierarchy"]
        ]
    return surface


def _local_specs(surface: pd.DataFrame) -> list[TargetSpec]:
    return [
        TargetSpec(
            name=str(row["target_name"]),
            entity="household",
            measure=str(row["metric"]),
            value=float(row["value"]),
            period=row.get("period", 0),
            source=str(row.get("source", "uk_rowwise_local_surface")),
            family=str(row["family"]),
            # #855: schema-8 diagnostics need the hierarchy on every
            # registry-backed target; decode it as TargetSpec.from_dict does.
            hierarchy=(
                CalibrationHierarchy.from_dict(row["hierarchy"])
                if row.get("hierarchy") is not None
                else None
            ),
            metadata={
                **{key: value for key, value in row.items() if key != "hierarchy"},
                "geography_level": str(row["area_type"]),
                "geography_id": str(row["area_code"]),
                "materialization": "uk_local_surface",
            },
        )
        for row in _surface_records(surface)
    ]


def _selected_local_surface(surface: pd.DataFrame, specs) -> pd.DataFrame:
    """Keep exact selected facts, including repeated names in different years."""
    keys = {spec.key for spec in specs}
    periods = surface["period"] if "period" in surface else [0] * len(surface)
    keep = [
        (str(name), period) in keys
        for name, period in zip(surface["target_name"], periods, strict=True)
    ]
    return surface.loc[keep].reset_index(drop=True)


class _TargetKernel(KernelBase):
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, dependencies=("policyengine-uk",)
    )

    def implementation_hash(self) -> str:
        from .. import reviewed_exclusions
        from . import (
            full_targets,
            high_value_homes,
            measure_simulation,
            receipt_counts,
            weighted_integrity,
        )
        from .target_compile_modules import uk_target_compile_modules

        implementation = source_hash(
            type(self),
            full_measure,
            full_problem,
            full_targets,
            cross_grain,
            high_value_homes,
            ladder_targets,
            ledger_targets,
            local_doctrine,
            # The measures full_measure and full_targets resolve, the high-value
            # homes region rows among them (microcosm#1301): an edit there
            # alone must re-key the measures and everything they feed.
            measure_simulation,
            support_floor,
            # The review windows and canonical dates that measure_simulation
            # and support_floor check their signed entries with (microcosm#1759).
            declared_registers,
            # The selection, the constraint matrices and their encoding, as
            # the transport kernels hash them (microcosm#1492). The selection
            # and the level rule read uk/spec/target_sets.yaml through the
            # shared target sets (microcosm#1759); the file's normative
            # content is in the solve fingerprint below.
            calibrate_target_sets,
            target_sets,
            calibrate_matrix,
            calibrate_artifacts,
            # full_targets takes its exclusion clock from here. Hashed
            # directly, not listed: the module also loads the registers only
            # the validation checks read, which no listed module may. Its
            # input-mass gate counts source households with receipt_counts
            # (microcosm#1095), hashed beside it, and its receipts' windows
            # are the shared reviewed exclusions' (microcosm#2088).
            weighted_integrity,
            receipt_counts,
            reviewed_exclusions,
            *uk_target_compile_modules(),
            # The canonical encoding of the artifacts all four kernels store
            # and read (microcosm#931). What only one of them computes
            # through, it hashes in its own implementation hash below;
            # test_uk_graph derives each kernel's set from what its code names.
            canonical_json,
        )
        # The solve fingerprint: every packaged resource but the gate-only
        # registers, which no compile module reads (microcosm#1301), so a
        # sign-off between two release builds leaves the surface a cache hit.
        return hashlib.sha256(
            canonical_json(
                {
                    "implementation": implementation,
                    "country_spec": uk_solve_fingerprint(),
                }
            )
        ).hexdigest()


class UKFullTargetCompilationKernel(_TargetKernel):
    ref = "uk.full.target_compilation@1"

    def implementation_hash(self) -> str:
        from microcosm.build import chronicle_epoch

        # The compilation also computes through the Chronicle schema versions
        # and fact-key epochs ledger_artifact checks the facts against and
        # records in their provenance (chronicle_epoch) (microcosm#931). It
        # does not compute through the ONS household type domain
        # (frs_relationships): ledger_targets checks the household-type
        # bindings against it before it compiles, and that check only
        # refuses, so test_uk_graph lists it refusal-only (microcosm#931,
        # ruled 9 Nov (late)).
        return hashlib.sha256(
            canonical_json(
                {
                    "targets": super().implementation_hash(),
                    "compilation": source_hash(chronicle_epoch),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        from .full_targets import load_uk_full_target_inputs

        inputs = load_uk_full_target_inputs(
            context.sources["uk_ledger_facts"],
            measure_exclusions=context.sources.get("uk_measure_exclusions"),
            register_json=context.sources.get("uk_frozen_register"),
            calibration_year=int(context.params["calibration_year"]),
            exclusions_evaluated_on=date.fromisoformat(
                str(context.params["review_date"])
            ),
        )
        payload = compile_uk_full_target_surface(inputs, context.sources["uk_ladder"])
        return KernelResult(artifacts={"surface": canonical_json(payload)})


def compile_uk_full_target_surface(
    inputs: Mapping[str, Any], ladder_path: str | Path
) -> dict[str, Any]:
    """The target-compilation node's payload from loaded inputs and a ladder.

    Shared with ``tools/uk_target_surface_receipt.py`` so a receipt reads the
    surface the graph would compile, uprating and reconciliation included.
    """

    from .ledger_targets import uk_local_target_surface
    from .national_reconciliation import (
        assert_uk_national_rows_unmoved,
        assert_uk_subset_relations,
    )

    ladder = load_uk_oa_ladder(ladder_path)
    period = int(inputs["calibration_year"])
    with Path(ladder_path).open("rb") as stream:
        ladder_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    national = inputs["national_registry"]
    local = inputs["local_registry"]
    # microcosm#1123: the census household cells are uprated to the nations'
    # official estimates summed (the nation and region bridge then places the
    # level per leg); the LFS UK total stays a diagnostic with its gap.
    uprating = uk_census_household_uprating(
        local,
        uk_nation_households_reference(
            national, inputs["artifact"].facts, period=period
        ),
        period=period,
    )
    dispersion = ladder_vs_chronicle_household_dispersion(ladder, local.specs)
    ladder_provenance = ladder_target_provenance(ladder)
    surface, reconciliation = uk_local_target_surface(
        full_problem._joint_surface_registry(local, national),
        bound_national_target_ids=full_problem._national_contract_target_ids(national),
        period=period,
        reviewed_unbound_higher_targets=inputs["reviewed_unbound_higher_targets"],
        census_household_uprating=uprating,
        area_region_codes=uk_area_region_codes(ladder),
        fanout_sum_controls=(inputs.get("national_reconciliation") or {}).get(
            "fanout_sum_controls"
        ),
        deferred_cells=uk_small_cell_deferred_cells(
            load_uk_local_target_reference_membership()
        ),
        off_surface_cells=uk_off_surface_cells(
            load_uk_local_target_reference_membership()
        ),
    )
    assert_uk_national_rows_unmoved(reconciliation)
    # Parts <= whole on the values the solve binds: the full national register
    # (measure-excluded bands included) against the reconciled local surface.
    reconciliation["subset_relations"] = assert_uk_subset_relations(
        inputs["band_edge_registry"], local_surface=surface
    )
    full = TargetRegistry(
        [
            *_local_specs(surface),
            *[
                replace(
                    spec,
                    metadata={
                        **spec.metadata,
                        "materialization": "uk_national_measure",
                        "geography_level": target_geography(spec),
                    },
                )
                for spec in national.specs
            ],
        ],
        country="uk",
    )
    payload = {
        "registry": registry_payload(full),
        "local_registry": registry_payload(local),
        "national_registry": registry_payload(national),
        "band_edge_registry": registry_payload(inputs["band_edge_registry"]),
        "surface": _surface_records(surface),
        "surface_columns": surface.columns.tolist(),
        "cross_geography": reconciliation,
        "census_household_uprating": reconciliation["census_household_uprating"],
        "household_dispersion": dispersion,
        "ladder_provenance": ladder_provenance,
        "measure_exclusions": inputs["measure_exclusions"],
        "support_floor": inputs.get("support_floor"),
        "reviewed_unbound_higher_targets": inputs["reviewed_unbound_higher_targets"],
        "source_validation": {
            "national_source_pin": inputs["national_source_pin"],
            "local_source_pin": inputs["local_source_pin"],
            "register_completeness": inputs["register_completeness"],
            "ledger_provenance": inputs["ledger_provenance"],
            "derived_fact_provenance": inputs.get("derived_fact_provenance"),
            "targets": {
                "chronicle": inputs["ledger_provenance"],
                "paired_ladder_sha256": ladder_sha256,
            },
        },
        "uk_ledger_compiled_registries": {
            str(period): registry_payload(registry)
            for period, registry in inputs["uk_ledger_compiled_registries"].items()
        },
        "uk_ledger_compiled_local_registries": {
            str(period): registry_payload(registry)
            for period, registry in inputs[
                "uk_ledger_compiled_local_registries"
            ].items()
        },
        "uk_ledger_compile_unsupported": {
            str(period): [dict(row) for row in rows]
            for period, rows in inputs["uk_ledger_compile_unsupported"].items()
        },
        "uk_ledger_compile_local_unsupported": {
            str(period): [dict(row) for row in rows]
            for period, rows in inputs["uk_ledger_compile_local_unsupported"].items()
        },
        "calibration_year": period,
    }
    return payload


class UKFullTargetSelectionKernel(_TargetKernel):
    ref = "uk.full.target_selection@1"

    def run(self, context: KernelContext) -> KernelResult:
        full = json.loads(context.artifacts["surface"].payload)
        registry = registry_from_payload(full["registry"])
        levels = context.params.get("geography_levels")
        families = context.params.get("target_families")
        if families is not None:
            # An explicit family filter (``--households-only`` binds only
            # ``census_households/constituency``) narrows the compiled
            # registry before the geography selector; a token names either
            # a family or a family at one grain.
            registry = registry.select(
                predicate=lambda spec: (
                    spec.family in families
                    or f"{spec.family}/{target_geography(spec)}" in families
                )
            )
        selected = select_by_levels(
            registry, target_sets.uk_full_level_selection(), levels
        )
        if not len(selected.registry):
            raise ValueError("Full build target selection contains no constraints.")
        payload = {
            "registry": registry_payload(selected.registry),
            "receipt": selected.receipt,
            "target_families": None if families is None else list(families),
        }
        return KernelResult(artifacts={"selection": canonical_json(payload)})


class UKFullMeasureKernel(_TargetKernel):
    ref = "uk.full.measures@1"

    def implementation_hash(self) -> str:
        import microcosm.calibrate.monetary_binding as monetary_binding
        from microcosm.build import chronicle_epoch
        from microcosm.frame import materialize as frame_materialize
        from microcosm.frame import shared_columns as frame_shared_columns
        from microcosm.frame import table_copies as frame_table_copies
        from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

        from . import (
            annuity_trust_column,
            atomic_area_support,
            dfe_spring_term,
            frs_annual_income,
            graph_population,
            hmrc_income,
            income_tax_rate_classes,
            lcfs_consumption,
            local_rowwise,
            national_calibration,
            national_frame,
            uc_target_measurements,
        )

        # The measures also compute through what the measure resolver and the
        # engine blocks run (microcosm#931): the frame they rebuild on
        # national_frame's schema (graph_population, national_frame), the
        # engine's scratch frame (atomic_area_support, frame_materialize and
        # the engine adapter's contracts), the resolver's inputs and measures
        # (dfe_spring_term, frs_annual_income, hmrc_income,
        # income_tax_rate_classes, lcfs_consumption and
        # uc_target_measurements), the vendored facts' schema checks
        # (chronicle_epoch), the measure inputs the calibration frame adapter
        # injects (national_calibration), the national rows (local_rowwise)
        # and the constraint matrix's monetary check (monetary_binding). The
        # resolver reads the annuity and trust column where the frame carries
        # it and zeros where it does not, so the measures bind its name too.
        # It lives in annuity_trust_column, which holds nothing else, not in
        # frs_spine, which writes the column, so this hash leaves frs_spine
        # out, and on a bound spine an edit there leaves the measures' key
        # alone (microcosm#931, ruled 9 Nov (late)). The frames the measures
        # write check their shared columns' digests before each write
        # (frame_shared_columns, microcosm#1683).
        return hashlib.sha256(
            canonical_json(
                {
                    "targets": super().implementation_hash(),
                    "measures": source_hash(
                        annuity_trust_column,
                        atomic_area_support,
                        chronicle_epoch,
                        dfe_spring_term,
                        frs_annual_income,
                        graph_population,
                        frame_table_copies,
                        hmrc_income,
                        income_tax_rate_classes,
                        lcfs_consumption,
                        local_rowwise,
                        national_calibration,
                        national_frame,
                        uc_target_measurements,
                        monetary_binding,
                        frame_materialize,
                        frame_shared_columns,
                        uk_engine_adapter,
                    ),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        from .graph_evidence import require_uk_spine_gate_admission

        # The spine's transferred gates admit the measures before they read
        # the spine's version, where the composed spine declares them
        # (microcosm#931). The dense line's own geography gate retired with
        # its area draw; the spine's geography gates, registered later in
        # #931, check the areas.
        require_uk_spine_gate_admission(context)
        frame = context_frame(context)
        full = json.loads(context.artifacts["surface"].payload)
        selected = registry_from_payload(
            json.loads(context.artifacts["selection"].payload)["registry"]
        )
        national = selected.select(
            predicate=lambda spec: (
                spec.metadata["materialization"] == "uk_national_measure"
            )
        )
        grains = tuple(
            sorted(
                {
                    target_geography(spec)
                    for spec in selected
                    if spec.metadata["materialization"] == "uk_local_surface"
                }
            )
        )
        with tempfile.TemporaryDirectory(
            prefix="microcosm-uk-full-measures-"
        ) as scratch:
            # The national problem is compiled per engine block and stitched
            # in the pool's household order; the whole pool is never
            # materialized (microcosm#932 follow-up, 2026-10-05). The frame
            # must hold the spine's K geographic clones at every block count
            # (microcosm#931).
            national_problem, rows, metrics, evidence = (
                resolve_uk_full_national_problem(
                    frame,
                    national,
                    period=int(full["calibration_year"]),
                    scratch_dir=Path(scratch),
                    band_edge_registry=registry_from_payload(
                        full["band_edge_registry"]
                    ),
                    blocks=int(context.params["engine_blocks"]),
                    clones=int(context.params["geographic_clones"]),
                    local_grains=grains,
                )
            )
        floor_document = full.get("support_floor")
        floor_evidence = None
        if national_problem is not None and floor_document is not None:
            # microcosm#1095 U3: the pool's clones share their spine
            # household's source id, so support counts spine households.
            applied = support_floor.apply_uk_support_floor(
                national,
                national_problem,
                source_ids=lambda: support_floor.uk_household_source_ids(frame),
                floor=support_floor.uk_support_floor_from_payload(
                    floor_document["declaration"]
                ),
                evaluated_on=date.fromisoformat(str(floor_document["evaluated_on"])),
            )
            national_problem = applied.problem
            floor_evidence = {
                "exclusions": applied.exclusions,
                "receipt": applied.receipt,
            }
        arrays = {
            f"metrics_{grain}": metrics[grain].to_numpy(dtype=np.float64)
            for grain in grains
        }
        if national_problem is not None:
            arrays["national_problem"] = np.frombuffer(
                encode_problem(
                    national_problem,
                    entity_ids=frame.table("household")["household_id"].tolist(),
                ),
                dtype=np.uint8,
            )
        metadata = {
            "schema": MEASURE_TYPE.name + ".v1",
            "household_ids": frame.table("household")["household_id"].tolist(),
            "grains": {grain: metrics[grain].columns.tolist() for grain in grains},
            "has_national": national_problem is not None,
            "evidence": evidence,
            "support_floor": floor_evidence,
        }
        return KernelResult(artifacts={"measures": _pack(metadata, arrays)})


def decode_measures(payload: bytes, *, selected: TargetRegistry) -> tuple[dict, dict]:
    grains = {
        target_geography(spec)
        for spec in selected
        if spec.metadata["materialization"] == "uk_local_surface"
    }
    has_national = any(
        spec.metadata["materialization"] == "uk_national_measure" for spec in selected
    )
    members = {f"metrics_{grain}" for grain in grains}
    if has_national:
        members.add("national_problem")
    return _unpack(payload, schema=MEASURE_TYPE.name + ".v1", members=members)


@dataclass(frozen=True)
class UKFullProblemInputs:
    """The exact admitted problem inputs shared by solve and holdout branches."""

    frame: object
    local_problem: object
    national_rows: UKRowwiseNationalRows | None
    bound_families: tuple[str, ...]
    metadata: dict
    full: dict
    selection: dict
    cross: dict
    rung: object
    national: TargetRegistry
    selected: TargetRegistry
    #: The selection admits no local-surface spec (an explicit country-level
    #: filter), so the local binding declaration is empty by construction and
    #: the binding check is told so; every other selection keeps the refusal
    #: of a declaration that names nothing.
    country_only: bool = False


def reconstruct_uk_full_problem_inputs(context: KernelContext) -> UKFullProblemInputs:
    """Reconstruct stored contributions without evaluating engine measures again."""
    frame = context_frame(context)
    full = json.loads(context.artifacts["surface"].payload)
    selection = json.loads(context.artifacts["selection"].payload)
    selected = registry_from_payload(selection["registry"])
    national = selected.select(
        predicate=lambda spec: spec.metadata["materialization"] == "uk_national_measure"
    )
    local_specs = [
        spec
        for spec in selected
        if spec.metadata["materialization"] == "uk_local_surface"
    ]
    metadata, arrays = decode_measures(
        context.artifacts["measures"].payload, selected=selected
    )
    floor_document = full.get("support_floor")
    national = support_floor.narrow_uk_registry_by_support_floor(
        national,
        (metadata.get("support_floor") or {}).get("exclusions", {}),
        None
        if floor_document is None
        else support_floor.uk_support_floor_from_payload(floor_document["declaration"]),
    )
    ids = frame.table("household")["household_id"].tolist()
    if ids != metadata["household_ids"]:
        raise ValueError("Measured contributions belong to a different household axis.")
    metrics = {
        grain: pd.DataFrame(arrays[f"metrics_{grain}"], columns=columns, index=ids)
        for grain, columns in metadata["grains"].items()
    }
    surface = _surface_frame(full)
    surface = _selected_local_surface(surface, local_specs)
    ladder = load_uk_oa_ladder(context.sources["uk_ladder"])
    _, local_problem, cross, bound_families, rung = build_uk_full_local_problem(
        SimpleNamespace(result=SimpleNamespace(frame=frame), ladder=ladder),
        local_registry=registry_from_payload(full["local_registry"]),
        national_registry=national,
        local_metrics=metrics,
        period=int(full["calibration_year"]),
        sample_fraction=float(context.params["sample_fraction"]),
        reviewed_unbound_higher_targets=full["reviewed_unbound_higher_targets"],
        selected_surface=surface,
        surface_receipt=full["cross_geography"],
    )
    national_rows = None
    if metadata["has_national"]:
        national_problem = decode_problem(arrays["national_problem"].tobytes())
        national_rows = UKRowwiseNationalRows(
            national_problem.to_target_set(),
            national,
            tuple(sorted({spec.family for spec in national})),
        )
    return UKFullProblemInputs(
        frame,
        local_problem,
        national_rows,
        tuple(bound_families),
        metadata,
        full,
        selection,
        cross,
        rung,
        national,
        selected,
        country_only=not local_specs,
    )


class UKFullProblemKernel(_TargetKernel):
    ref = "uk.full.problem@1"

    def implementation_hash(self) -> str:
        import microcosm.calibrate.monetary_binding as monetary_binding
        from microcosm.frame import table_copies as frame_table_copies

        from . import graph_population, local_geography, national_frame
        from .target_compile_modules import uk_full_problem_loss_weight_modules

        # Beside the target modules, the problem hashes the modules that
        # decide the loss weights and scales it binds, so an edit to one of
        # them re-keys the problem instead of replaying a stale vector.
        # ``target_compile_modules`` names them and says why each is there.
        # They are named, not imported here: the other kernels of this module
        # run none of that code (microcosm#1729). The problem also computes
        # through the frame it rebuilds on national_frame's schema
        # (graph_population, national_frame), the area columns of the local
        # surface matrix local_rowwise builds (local_geography) and the
        # constraint matrix's monetary check (monetary_binding) (microcosm#931).
        return hashlib.sha256(
            canonical_json(
                {
                    "targets": super().implementation_hash(),
                    "weights": source_hash(*uk_full_problem_loss_weight_modules()),
                    "problem": source_hash(
                        graph_population,
                        frame_table_copies,
                        national_frame,
                        local_geography,
                        monetary_binding,
                    ),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        inputs = reconstruct_uk_full_problem_inputs(context)
        frame, local_problem = inputs.frame, inputs.local_problem
        national_rows, bound_families = inputs.national_rows, inputs.bound_families
        selection, selected = inputs.selection, inputs.selected
        metadata, full = inputs.metadata, inputs.full
        cross, rung = inputs.cross, inputs.rung
        ids = frame.table("household")["household_id"].tolist()
        prepared = prepare_uk_full_solve(
            frame,
            local_problem,
            bound_families=bound_families,
            national_rows=national_rows,
            target_weight_rule=str(context.params["target_weight_rule"]),
            allow_empty_local_binding=inputs.country_only,
            # The local binding adjudications are reviewed on the build's
            # review date, not the wall clock (microcosm#1278).
            now=date.fromisoformat(str(context.params["review_date"])),
        )
        # The local-area rows compile from the local-area matrix built above,
        # not again from their declarative targets.
        problem = compile_uk_full_problem(prepared)
        if problem.skipped:
            raise ValueError("Selected full-build constraints failed to compile.")
        by_key = {spec.key: spec for spec in selected}
        target_metadata = []
        for target in problem.targets:
            spec = by_key[target.key]
            target_metadata.append(
                {
                    **spec.metadata,
                    "family": spec.family,
                    "source": spec.source,
                    "geography_level": target_geography(spec),
                }
            )
        doctrine = local_doctrine.UK_LOCAL_SOLVE_DOCTRINE
        weight_receipt = (
            {}
            if prepared.target_rows is None
            else {
                "target_loss_weight_receipt": target_weights.uk_target_loss_weight_receipt(
                    prepared.target_rows,
                    prepared.target_loss_weights,
                    rule=str(context.params["target_weight_rule"]),
                ),
                # microcosm#1207: the family loss-share floors' record, report-only
                # since microcosm#1765.
                "family_loss_share_floors": prepared.family_loss_share_floor_receipt,
            }
        )
        payload = encode_problem(
            problem,
            entity_ids=ids,
            target_metadata=target_metadata,
            bindings={
                "target_selection": selection["receipt"],
                "target_selection_sha256": hashlib.sha256(
                    canonical_json(selection["receipt"])
                ).hexdigest(),
                "source_surface_sha256": context.artifacts["surface"].key,
                "target_loss_weights": (
                    np.ones(problem.n_targets, dtype=np.float64)
                    if prepared.target_loss_weights is None
                    else prepared.target_loss_weights
                ).tolist(),
                "mass_reason": prepared.mass_reason,
                "target_loss_cap": doctrine.target_loss_cap,
                "max_weight_ratio": doctrine.max_weight_ratio,
                # microcosm#1240: the doctrine's scale rule and the row scales
                # it yields (the default with the family floors), so the dense
                # node solves under the rule the problem binds.
                "scale_rule": doctrine.scale_rule,
                "target_loss_scales": (
                    None
                    if prepared.target_loss_scales is None
                    else np.asarray(
                        prepared.target_loss_scales, dtype=np.float64
                    ).tolist()
                ),
                "target_loss_scale_receipt": prepared.target_loss_scale_receipt,
                "binding_adjudications": prepared.binding_adjudications,
                "rung_surface": rung,
                "bound_families": list(bound_families),
                "measure_resolution": metadata["evidence"],
                "cross_geography": cross,
                "measure_exclusions": {
                    **full["measure_exclusions"],
                    **(metadata.get("support_floor") or {}).get("exclusions", {}),
                },
                "support_floor": (metadata.get("support_floor") or {}).get("receipt"),
                "calibration_year": full["calibration_year"],
                **weight_receipt,
            },
        )
        return KernelResult(artifacts={"problem": payload})


def append_uk_target_nodes(
    graph: Graph,
    *,
    population: str,
    calibration_year: int,
    time_period: str,
    geography_levels: tuple[str, ...] | None = None,
    target_families: tuple[str, ...] | None = None,
    engine_blocks: int = 1,
    geographic_clones: int = 1,
    sample_fraction: float = 1.0,
    target_weight_rule: str = "uniform",
    optional_sources: tuple[str, ...] = (),
    review_date: str | None = None,
) -> Graph:
    """Default all geographies. Scope is independent of K, k and solver outcomes.

    ``population`` is the spine's version the targets read, the full build's
    pool (microcosm#931). Where the graph declares the spine's transferred
    gates, the measures take their admission: they refuse to read the version
    unless that stored report admits it. ``geographic_clones`` is the spine's
    clone count K: the measures refuse a frame that does not hold K clones,
    at every block count, and ``engine_blocks`` must be one or K.
    """

    if geography_levels is not None and not geography_levels:
        raise ValueError("An explicit geography selector must contain levels.")
    if target_families is not None and not target_families:
        raise ValueError("An explicit family selector must contain families.")
    if (
        isinstance(geographic_clones, bool)
        or not isinstance(geographic_clones, int)
        or geographic_clones < 1
    ):
        raise ValueError(
            "The spine's geographic clone count K must be a positive integer."
        )
    if engine_blocks not in {1, geographic_clones}:
        raise ValueError(
            "Engine blocks must be one or one per geographic clone, "
            f"K = {geographic_clones} (microcosm#931)."
        )
    cells = population_columns(graph, population)
    slices = population_slices(cells)
    compile_sources = ("uk_ladder", "uk_ledger_facts", *optional_sources)
    common = {"time_period": time_period}
    spine_gate_inputs: tuple[ArtifactInput, ...] = ()
    spine_gate_params: dict[str, object] = {}
    if any(node.id == "spine.gates.transferred" for node in graph.nodes):
        from .graph_evidence import SPINE_GATE_REPORT_TYPE

        gate = graph.node("spine.gates.transferred")
        spine_gate_inputs = (
            ArtifactInput("spine_gate", gate.id, "gate_report", SPINE_GATE_REPORT_TYPE),
        )
        spine_gate_params = {
            "spine_gate_phase": "transferred",
            "spine_gate_release_candidate": bool(gate.params["release_candidate"]),
            "spine_gate_synthetic_smoke": bool(gate.params["synthetic_smoke"]),
        }
    review_date = date.today().isoformat() if review_date is None else review_date
    date.fromisoformat(review_date)
    # The solve fingerprint, as the target kernels hash it (microcosm#1301).
    contract_identity = uk_solve_fingerprint()
    surface = ArtifactInput(
        "surface", "uk.full.target_compilation", "surface", TARGET_SURFACE_TYPE
    )
    selection = ArtifactInput(
        "selection", "uk.full.target_selection", "selection", TARGET_SELECTION_TYPE
    )
    nodes = (
        Node(
            "uk.full.target_compilation",
            UKFullTargetCompilationKernel.ref,
            population=population,
            sources=compile_sources,
            params={
                "calibration_year": calibration_year,
                "review_date": review_date,
                "country_contract_sha256": contract_identity,
            },
            artifact_outputs=(ArtifactOutput("surface", TARGET_SURFACE_TYPE),),
            description="Compile Chronicle national and local targets and validate the paired assignment ladder.",
        ),
        Node(
            "uk.full.target_selection",
            UKFullTargetSelectionKernel.ref,
            population=population,
            params={
                "geography_levels": geography_levels,
                "target_families": target_families,
            },
            artifact_inputs=(surface,),
            artifact_outputs=(ArtifactOutput("selection", TARGET_SELECTION_TYPE),),
            description="Select all geographies unless a target filter is explicitly requested.",
        ),
        Node(
            "uk.full.measures",
            UKFullMeasureKernel.ref,
            population=population,
            inputs=slices,
            params={
                **common,
                "engine_blocks": engine_blocks,
                "geographic_clones": geographic_clones,
                **spine_gate_params,
            },
            artifact_inputs=(surface, selection, *spine_gate_inputs),
            artifact_outputs=(ArtifactOutput("measures", MEASURE_TYPE),),
            description="Evaluate selected measures and compile temporary national contributions.",
        ),
        Node(
            "uk.full.problem",
            UKFullProblemKernel.ref,
            population=population,
            inputs=slices,
            params={
                **common,
                "sample_fraction": float(sample_fraction),
                "target_weight_rule": target_weight_rule,
                # The binding adjudications' review date; the rotated holdout
                # inherits it with these parameters (microcosm#1278).
                "review_date": review_date,
            },
            sources=("uk_ladder",),
            artifact_inputs=(
                surface,
                selection,
                ArtifactInput("measures", "uk.full.measures", "measures", MEASURE_TYPE),
            ),
            artifact_outputs=(ArtifactOutput("problem", PROBLEM_TYPE),),
            description="Build the one ordered selected-target problem and admission receipts.",
        ),
    )
    existing = {source.name for source in graph.sources}
    sources = tuple(
        SourceRef(
            name,
            CHRONICLE_SOURCE_CODEC if name == "uk_ledger_facts" else "raw-bytes-v1",
        )
        for name in compile_sources
        if name not in existing
    )
    return replace(
        graph, nodes=(*graph.nodes, *nodes), sources=(*graph.sources, *sources)
    )


def register_uk_target_kernels(registry: KernelRegistry) -> None:
    register_uk_source_codecs()
    for kernel in (
        UKFullTargetCompilationKernel(),
        UKFullTargetSelectionKernel(),
        UKFullMeasureKernel(),
        UKFullProblemKernel(),
    ):
        registry.register(kernel)
