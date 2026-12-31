"""Full-build terminal artifacts, with streamed H5 materialization and readback.

Graph kernels describe and validate the exact numerical export. Atomic disk
materialization is an outer service, so a cache hit cannot silently skip a
required file write. The resulting H5 is a content-bound source to the graph
continuation; large H5 payloads are never duplicated in a byte artifact.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, replace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from microcosm.calibrate import TargetRegistry
from microcosm.frame import (
    Frame,
    MassChangeRecord,
    WeightKind,
    copy_for_pandas_writes,
    engine_tables,
    fragmentation_warnings_silenced,
)
from microcosm.frame.adapters.policyengine_uk import (
    UK_ISA_INCOME_CONTRACT,
    UK_SAVINGS_INCOME_PROJECTION,
)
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
    Numeric,
    SeedSource,
    SourceRef,
    source_hash,
)
from microcosm.graph.canonical import canonical_json
from microcosm.graph.codecs import SOURCE_CODECS

from ..artifact_files import file_artifact
from . import geography_ladder, national_frame, weight_year
from .atomic_area_support import uk_area_code_frames, without_uk_native_alias_columns
from .dataset_size import UK_SIZE_L2_PARAM_KEYS
from .geographic_clones import ARTIFACT_CLONE_INDEX_COLUMN, ladder_clone_index_column
from .geography_ladder import (
    UK_EXPORT_AREA_CODE_COLUMNS,
    export_area_code_columns,
    uk_geography_ladder_gate,
)
from .graph_population import context_frame, population_columns, population_slices
from .high_value_home_gates import uk_high_value_home_evidence
from .high_value_homes import (
    load_uk_high_value_home_stock_facts,
    load_vendored_obr_hvcts_facts,
)
from .local_doctrine import UK_LOCAL_L0_SEARCH_FLOOR
from .national_frame import (
    UK_RELEASE_EXPORT_DROPPED_COLUMNS,
    _read_uk_national_tables,
    _write_uk_single_year_tables,
    uk_household_weight_kind,
    uk_identifier_range_failures,
    uk_isa_income_contract,
    uk_release_band_observation,
    uk_release_identifier_tables,
    uk_savings_income_projection,
    uk_time_period,
    validate_uk_national_frame,
)
from .rowwise_dataset import load_uk_rowwise_dataset
from .weight_year import uk_dataset_year_frame, uk_weight_projection_factor

EXPORT_DESCRIPTOR_TYPE = ArtifactType("microcosm.uk.full-export-descriptor", 1)
EXPORT_READBACK_TYPE = ArtifactType("microcosm.uk.full-export-readback", 1)
PACKAGE_INVENTORY_TYPE = ArtifactType("microcosm.full-package-inventory", 1)
EXPORT_SOURCE_CODEC = "uk-single-year-h5@1"


def _ladder_tables(frame: Frame) -> dict[str, pd.DataFrame]:
    """The export tables before the area codes take their consumer names.

    The geography ladder gate reads the ladder names, so it runs on these;
    :func:`_tables` is what the artifact carries.
    """
    tables = engine_tables(frame, weighted_entities=("household",))
    renamed = {}
    for entity in ("person", "benunit", "household"):
        column = ladder_clone_index_column(entity)
        if column not in tables[entity]:
            raise ValueError(
                f"Full-build export lacks {entity} geographic replicate lineage {column!r}."
            )
        renamed[entity] = tables[entity].rename(
            columns={column: ARTIFACT_CLONE_INDEX_COLUMN}
        )
    # Nation-native aliases of derived layers are NA outside their own nation;
    # the single-year artifact carries the ladder columns plus the
    # identity-keyed assignment columns, never the aliases.
    renamed["household"] = without_uk_native_alias_columns(renamed["household"])
    renamed["household"] = uk_release_band_observation(renamed["household"])
    # The reviewed export exclusions leave at the same boundary (microcosm#1063 c9).
    for entity, columns in UK_RELEASE_EXPORT_DROPPED_COLUMNS.items():
        dropped = [c for c in columns if c in renamed[entity]]
        if dropped:
            renamed[entity] = renamed[entity].drop(columns=dropped)
    # The identifiers leave inside the range policyengine-uk stores, with the
    # build identifiers beside them (microcosm#1194).
    return uk_release_identifier_tables(renamed)


def _tables(frame: Frame) -> dict[str, pd.DataFrame]:
    tables = _ladder_tables(frame)
    # The three area codes leave under the consumers' names (microcosm#1114).
    tables["household"] = export_area_code_columns(tables["household"])
    return tables


def _area_codes_block(household: pd.DataFrame) -> dict[str, object]:
    """The exported area-code columns and the code frames behind them."""
    columns = {
        ladder: export
        for ladder, export in UK_EXPORT_AREA_CODE_COLUMNS.items()
        if export in household.columns
    }
    if not columns:
        return {"columns": {}, "frames": {}}
    frames = uk_area_code_frames()
    return {
        "columns": columns,
        "frames": {export: dict(frames[export]) for export in columns.values()},
    }


def _area_code_failures(
    household: pd.DataFrame, descriptor: Mapping[str, object]
) -> list[str]:
    """microcosm#1114: the written table carries the consumer names, filled, and no ladder name."""
    failures = []
    for ladder, export in UK_EXPORT_AREA_CODE_COLUMNS.items():
        if ladder in household.columns:
            failures.append(
                f"Exported household table carries the ladder area code {ladder!r}; "
                f"the artifact name is {export!r}."
            )
    declared = dict(descriptor.get("area_codes", {}).get("columns", {}))
    for export in declared.values():
        if export not in household.columns:
            failures.append(
                f"Exported household table lacks the declared area code {export!r}."
            )
            continue
        values = household[export]
        empty = int(values.isna().sum()) + int(
            (values.astype(str).str.len() == 0).sum()
        )
        if empty:
            failures.append(
                f"Exported area code {export!r} is empty on {empty} household(s)."
            )
    return failures


def _table_description(table: pd.DataFrame) -> dict[str, object]:
    descriptor = {
        "rows": len(table),
        "columns": list(table.columns),
        "dtypes": [str(dtype) for dtype in table.dtypes],
        "index_dtype": str(table.index.dtype),
    }
    digest = hashlib.sha256(canonical_json(descriptor))
    digest.update(
        np.ascontiguousarray(
            pd.util.hash_pandas_object(table, index=True).to_numpy()
        ).tobytes()
    )
    return {**descriptor, "content_sha256": digest.hexdigest()}


def _content_descriptor(
    tables, *, time_period, weight_kind, mass_log
) -> dict[str, object]:
    descriptor = {
        "tables": {
            entity: _table_description(tables[entity])
            for entity in ("person", "benunit", "household")
        },
        "time_period": str(time_period),
        "weight_kind": weight_kind.value,
        "mass_log": [asdict(record) for record in mass_log],
        "hash_environment": {
            "pandas": metadata.version("pandas"),
            "numpy": metadata.version("numpy"),
        },
    }
    return {
        **descriptor,
        "content_sha256": hashlib.sha256(canonical_json(descriptor)).hexdigest(),
    }


def describe_uk_export(
    frame: Frame, *, bindings: Mapping[str, object], solve_year: int
) -> dict[str, object]:
    """Validate and describe the maintained H5 layout without serializing it.

    ``solve_year`` is the year the weights were solved at. The artifact
    carries them at the dataset's year (``uk_runtime.weight_year``,
    microcosm#796 A19); the geography gate reads the solved weights.
    """
    validate_uk_national_frame(frame)
    release = uk_dataset_year_frame(frame, solve_year=solve_year)
    ladder = _ladder_tables(release)
    gate = uk_geography_ladder_gate(
        ladder["household"], frame.weights_for("household").values
    )
    if not gate.passed:
        raise ValueError(
            "UK export geography integrity failed: " + "; ".join(gate.failures)
        )
    tables = {**ladder, "household": export_area_code_columns(ladder["household"])}
    dataset_year = int(uk_time_period(release))
    return {
        "schema_version": 1,
        "kind": "uk_full_build_export",
        **_content_descriptor(
            tables,
            time_period=uk_time_period(release),
            weight_kind=uk_household_weight_kind(release),
            mass_log=release.mass_log,
        ),
        # The year the weights were solved at, the year the file carries them
        # at, and the engine's own factor between the two. The division itself
        # is inside the content identity, as the last record of the mass log.
        "weight_year": {
            "solve_year": int(solve_year),
            "dataset_year": dataset_year,
            "engine_projection_factor": uk_weight_projection_factor(
                dataset_year, int(solve_year)
            ),
        },
        "bindings": dict(bindings),
        "geography_integrity": {"passed": gate.passed, "failures": list(gate.failures)},
        "area_codes": _area_codes_block(tables["household"]),
        "graph_only_metadata": [
            "strata",
            "metadata_other_than_time_period",
            "structural_ancestry",
        ],
    }


def _check_descriptor(descriptor: Mapping[str, object]) -> None:
    if (
        descriptor.get("schema_version") != 1
        or descriptor.get("kind") != "uk_full_build_export"
    ):
        raise ValueError("Unsupported UK export descriptor.")
    fields = ("tables", "time_period", "weight_kind", "mass_log", "hash_environment")
    payload = {key: descriptor[key] for key in fields}
    if hashlib.sha256(canonical_json(payload)).hexdigest() != descriptor.get(
        "content_sha256"
    ):
        raise ValueError("UK export descriptor content identity is inconsistent.")


def materialize_uk_export(
    frame: Frame, descriptor: Mapping[str, object], path: str | Path
) -> dict[str, object]:
    """Perform only the declared serialization, recreating files on cache hits."""
    _check_descriptor(descriptor)
    # The weights leave at the dataset's year, as the descriptor declared.
    frame = uk_dataset_year_frame(
        frame, solve_year=int(descriptor["weight_year"]["solve_year"])
    )
    tables = _tables(frame)
    current = _content_descriptor(
        tables,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        mass_log=frame.mass_log,
    )
    if current["content_sha256"] != descriptor["content_sha256"]:
        raise ValueError("UK export population differs from its graph descriptor.")
    destination = Path(path)
    if destination.suffix != ".h5":
        raise ValueError("UK full-build dataset must have an .h5 filename.")
    _write_uk_single_year_tables(
        **tables,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        mass_log=frame.mass_log,
        isa_income_contract=uk_isa_income_contract(frame),
        path=destination,
        savings_income_projection=uk_savings_income_projection(frame),
    )
    return file_artifact(destination)


def validate_uk_export(
    path: str | Path, descriptor: Mapping[str, object]
) -> dict[str, object]:
    """Compare actual written table values/dtypes/weights/periods to the request."""
    _check_descriptor(descriptor)
    dataset = file_artifact(path)
    payload, _, _ = _read_uk_national_tables(path)
    actual = _content_descriptor(
        payload,
        time_period=payload["time_period"],
        weight_kind=payload["household_weight_kind"],
        mass_log=payload["mass_log"],
    )
    failures = [
        f"Exported {entity} table differs from its graph descriptor."
        for entity in ("person", "benunit", "household")
        if actual["tables"][entity] != descriptor["tables"][entity]
    ]
    for key in ("time_period", "weight_kind", "mass_log", "hash_environment"):
        if actual[key] != descriptor[key]:
            failures.append(f"Exported {key} differs from its graph descriptor.")
    if payload["isa_income_contract"] != dict(UK_ISA_INCOME_CONTRACT):
        failures.append("Exported ISA income contract is not the producer's.")
    if payload["savings_income_projection"] != UK_SAVINGS_INCOME_PROJECTION:
        failures.append("Exported savings income projection is not the producer's.")
    failures.extend(_area_code_failures(payload["household"], descriptor))
    failures.extend(uk_identifier_range_failures(payload))
    if file_artifact(path) != dataset:
        raise ValueError("UK exported file changed during graph readback validation.")
    return {
        "schema_version": 1,
        "kind": "uk_full_build_export_readback",
        "passed": not failures,
        "failures": failures,
        "dataset": dataset,
        "content_sha256": actual["content_sha256"],
        "expected_content_sha256": descriptor["content_sha256"],
        "bindings": dict(descriptor["bindings"]),
    }


class UKExportPrepareKernel(KernelBase):
    ref = "uk.full-export.prepare@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, numeric=Numeric.BITWISE, seed_source=SeedSource.NONE
    )

    def implementation_hash(self) -> str:
        from microcosm.frame import materialize as frame_materialize
        from microcosm.frame import table_copies as frame_table_copies
        from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

        from .. import gates
        from . import (
            atomic_area_support,
            frs_area_draw_columns,
            geographic_clones,
            graph_population,
            hmrc_uprating,
            local_authority_input,
            rowwise_dataset,
            rowwise_geography,
            spi_support,
        )

        # The descriptor also computes through the ladder gate's results and
        # region codes (gates, rowwise_geography, local_authority_input), the
        # area code frames (atomic_area_support), the engine tables
        # (frame_materialize) and the clone index columns geographic_clones
        # names, the engine's weight projection factor (hmrc_uprating's
        # pins), the frame it rebuilds (graph_population) and the canonical
        # encoding of the descriptor (microcosm#931). The dataset year's frame
        # is rebuilt with the UK totals and carries the ISA income contract
        # and the savings income projection the engine adapter defines
        # (weight_year.uk_dataset_year_frame). The gate report it reads only
        # admits it (_require_full_gate_admission).
        return source_hash(
            sys.modules[__name__],
            national_frame,
            # The band observation flag and the SPI channel that draws a band.
            frs_area_draw_columns,
            spi_support,
            geography_ladder,
            weight_year,
            gates,
            atomic_area_support,
            graph_population,
            frame_table_copies,
            hmrc_uprating,
            local_authority_input,
            rowwise_dataset,
            geographic_clones,
            rowwise_geography,
            frame_materialize,
            uk_engine_adapter,
            canonical_json,
        )

    def run(self, context: KernelContext) -> KernelResult:
        for value in context.artifacts.values():
            if value.type == FULL_GATE_REPORT_TYPE:
                _require_full_gate_admission(
                    value.payload,
                    "UK export preparation refused by a structural full-build gate.",
                )
        bindings = json.loads(str(context.params["bindings"]))
        bindings["artifacts"] = {
            name: value.key for name, value in context.artifacts.items()
        }
        descriptor = describe_uk_export(
            context_frame(context),
            bindings=bindings,
            solve_year=int(context.params["solve_year"]),
        )
        return KernelResult(artifacts={"export_descriptor": canonical_json(descriptor)})


class UKExportReadbackKernel(KernelBase):
    ref = "uk.full-export.readback@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.NONE,
        role=KernelRole.GATE,
    )

    def implementation_hash(self) -> str:
        from microcosm.frame import materialize as frame_materialize
        from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

        from .. import artifact_files, trace

        # The readback also computes through the file record it takes
        # (artifact_files, trace's file digest), the H5 it reads back
        # (frame_materialize's table reader, the engine adapter's contracts),
        # the area code columns it checks (geography_ladder) and the
        # canonical encoding of its report (microcosm#931).
        return source_hash(
            sys.modules[__name__],
            national_frame,
            artifact_files,
            trace,
            frame_materialize,
            uk_engine_adapter,
            geography_ladder,
            canonical_json,
        )

    def run(self, context: KernelContext) -> KernelResult:
        descriptor = json.loads(context.artifacts["export_descriptor"].payload)
        report = validate_uk_export(context.sources["exported_dataset"], descriptor)
        return KernelResult(
            artifacts={"export_readback": canonical_json(report)},
            receipt={"outcome": "pass" if report["passed"] else "fail"},
        )


class UKPackageInventoryKernel(KernelBase):
    ref = "uk.full-export.package@1"
    capabilities = Capabilities(
        Determinism.DETERMINISTIC, numeric=Numeric.BITWISE, seed_source=SeedSource.NONE
    )

    def implementation_hash(self) -> str:
        from .. import artifact_files, trace

        # The inventory records each evidence file through artifact_files
        # (trace's file digest) and encodes itself canonically (microcosm#931).
        return source_hash(
            type(self),
            artifact_files,
            trace,
            canonical_json,
            dependencies=self.capabilities.dependencies,
        )

    def run(self, context: KernelContext) -> KernelResult:
        report = json.loads(context.artifacts["export_readback"].payload)
        if (
            report.get("kind") != "uk_full_build_export_readback"
            or report.get("schema_version") != 1
        ):
            raise ValueError(
                "Package inventory requires a typed export readback report."
            )
        if not report["passed"]:
            raise ValueError("UK package refused because exported H5 readback failed.")
        manifest = json.loads(str(context.params["manifest_binding"]))
        files = {}
        for alias, filename in json.loads(
            str(context.params.get("evidence_files", "{}"))
        ).items():
            record = file_artifact(context.sources["exported_evidence_" + alias])
            payload = context.artifacts[alias].payload
            if (
                record["filename"] != filename
                or record["sha256"] != hashlib.sha256(payload).hexdigest()
                or record["size_bytes"] != len(payload)
            ):
                raise ValueError(
                    f"Materialized UK evidence {alias!r} differs from its graph artifact."
                )
            files[alias] = {
                **record,
                "graph_artifact_key": context.artifacts[alias].key,
            }
        return KernelResult(
            artifacts={
                "package_inventory": canonical_json(
                    {
                        "schema_version": 1,
                        "kind": "uk_full_build_package",
                        "readback_passed": report["passed"],
                        "dataset": report["dataset"],
                        "content_sha256": report["content_sha256"],
                        "build_bindings": report["bindings"],
                        "numerical_graph": manifest,
                        "artifacts": {
                            name: value.key for name, value in context.artifacts.items()
                        },
                        "evidence_files": files,
                        "release_authorized": False,
                    }
                )
            }
        )


def add_uk_export_preparation(
    graph: Graph,
    *,
    population: str,
    bindings: Mapping[str, object],
    solve_year: int,
    artifact_inputs: tuple[ArtifactInput, ...] = (),
) -> Graph:
    node = Node(
        id="uk.full.export.prepare",
        kernel=UKExportPrepareKernel.ref,
        population=population,
        inputs=population_slices(population_columns(graph, population)),
        params={
            "bindings": canonical_json(dict(bindings)).decode(),
            "solve_year": int(solve_year),
        },
        artifact_inputs=artifact_inputs,
        artifact_outputs=(ArtifactOutput("export_descriptor", EXPORT_DESCRIPTOR_TYPE),),
        description="Validate and describe exact H5 values, schema, weights and geographic lineage.",
    )
    return replace(graph, nodes=(*graph.nodes, node))


def add_uk_export_continuation(
    graph: Graph,
    *,
    population: str,
    manifest_binding: Mapping[str, object],
    artifact_inputs: tuple[ArtifactInput, ...] = (),
    evidence_files: Mapping[str, str] | None = None,
) -> Graph:
    """Continue the same graph after its declared H5 materialization boundary."""
    evidence_files = {} if evidence_files is None else dict(evidence_files)
    aliases = {item.name for item in artifact_inputs}
    for alias, filename in evidence_files.items():
        if alias not in aliases or not alias.replace("_", "").isalnum():
            raise ValueError(
                "Materialized evidence must name a declared simple artifact alias."
            )
        if not filename or Path(filename).name != filename:
            raise ValueError(
                "Materialized evidence filenames must be simple path components."
            )
    evidence_sources = tuple("exported_evidence_" + alias for alias in evidence_files)
    readback = Node(
        id="uk.full.export.readback",
        kernel=UKExportReadbackKernel.ref,
        population=population,
        sources=("exported_dataset",),
        artifact_inputs=(
            ArtifactInput(
                "export_descriptor",
                "uk.full.export.prepare",
                "export_descriptor",
                EXPORT_DESCRIPTOR_TYPE,
            ),
        ),
        artifact_outputs=(ArtifactOutput("export_readback", EXPORT_READBACK_TYPE),),
        description="Read the written H5 and compare exact exported tables to the graph descriptor.",
    )
    package = Node(
        id="uk.full.package",
        sources=evidence_sources,
        kernel=UKPackageInventoryKernel.ref,
        population=population,
        artifact_inputs=(
            ArtifactInput(
                "export_readback", readback.id, "export_readback", EXPORT_READBACK_TYPE
            ),
            *artifact_inputs,
        ),
        artifact_outputs=(ArtifactOutput("package_inventory", PACKAGE_INVENTORY_TYPE),),
        params={
            "manifest_binding": canonical_json(dict(manifest_binding)).decode(),
            "evidence_files": canonical_json(evidence_files).decode(),
        },
        description="Bind output bytes, numerical graph identity, scope/sizing and terminal evidence.",
    )
    return replace(
        graph,
        sources=(
            *graph.sources,
            *(SourceRef(name, "raw-bytes-v1") for name in evidence_sources),
            SourceRef(
                "exported_dataset",
                EXPORT_SOURCE_CODEC,
                "Materialized UK H5; streamed identity and graph-owned readback.",
            ),
        ),
        nodes=(*graph.nodes, readback, package),
    )


def _load_export_frame(path: Path) -> Frame:
    return load_uk_rowwise_dataset(path)[0]


def register_uk_terminal_kernels(registry: KernelRegistry) -> None:
    SOURCE_CODECS.register(EXPORT_SOURCE_CODEC, _load_export_frame)
    for kernel in (
        UKExportPrepareKernel(),
        UKExportReadbackKernel(),
        UKPackageInventoryKernel(),
    ):
        registry.register(kernel)


#: Version 2 holds one stage report per stage of the node's step
#: (``stage_reports``) in place of version 1's one ``report`` (1.1 · 4).
FULL_GATE_REPORT_TYPE = ArtifactType("microcosm.uk.full-gate-report", 2)
FULL_GATE_DOCUMENT_SCHEMA_VERSION = 2
FULL_DIAGNOSTICS_TYPE = ArtifactType("microcosm.uk.full-calibration-diagnostics", 1)
FULL_DIAGNOSTICS_CSV_TYPE = ArtifactType("microcosm.uk.full-target-diagnostics-csv", 1)
FULL_SUPPORT_CSV_TYPE = ArtifactType("microcosm.uk.full-area-support-csv", 1)
FULL_HIGH_VALUE_SUPPORT_CSV_TYPE = ArtifactType(
    "microcosm.uk.full-high-value-home-support-csv", 1
)
FULL_HOLDOUT_TYPE = ArtifactType("microcosm.uk.full-rotated-holdout", 1)


def _step(stage: str) -> str:
    return stage.split(".", 1)[1]


def full_gate_step_stages(gates, step: str) -> tuple[str, ...]:
    """The full manifest's stages with ``step`` (``preflight`` or ``end``), in
    declared order: what one full check node evaluates."""

    return tuple(stage for stage in gates.phases if _step(stage) == step)


def check_results_artifact(part: str) -> str:
    """The full check node's output holding ``part``'s saved stage: the
    stage's results, saved by the node's own check run of the part
    (``graph_check_runs.run_stage_in_node``; 2.1 · 2)."""

    return f"check_results_{part}"


def full_gate_step_parts(step: str) -> tuple[str, ...]:
    """The parts of the full manifest's stages with ``step``, in declared
    order. Each holds one of the step's stages, so a node saves one stage per
    part."""

    from .full_gates import uk_full_gate_manifest

    parts = [
        stage.split(".", 1)[0]
        for stage in full_gate_step_stages(uk_full_gate_manifest(), step)
    ]
    if len(set(parts)) != len(parts):
        raise ValueError(
            f"The full build's {step!r} step holds two stages of one part: {parts}."
        )
    return tuple(parts)


def check_results_outputs(step: str) -> tuple[ArtifactOutput, ...]:
    """The full check node's outputs of its parts' saved stages, one per part
    of ``step`` (:func:`full_gate_step_parts`)."""

    from ..graph_check_runs import CHECK_RESULTS_STAGE_TYPE

    return tuple(
        ArtifactOutput(check_results_artifact(part), CHECK_RESULTS_STAGE_TYPE)
        for part in full_gate_step_parts(step)
    )


def _full_gate_enforcement(document: Mapping, stage_reports, *, step: str):
    """Carry earlier stages' policy forward without reevaluating their population.

    ``stage_reports`` are the node's own, one per stage of ``step``; the
    upstream reports are the spine's two stages and, for the ``end`` step,
    the preflight's ``national.preflight``. Every report is classified and
    the classifications merged.
    """
    from ..country_spec import load_country_spec
    from ..gate_battery import gate_phase_report_from_payload
    from .full_gates import classify_full_gate_outcomes, uk_full_gate_manifest
    from .graph_evidence import uk_spine_gate_manifest

    upstream = document.get("upstream_phase_reports", {})
    allowed = {
        "spine_assembled": "spine.assembled",
        "spine_transferred": "spine.transferred",
    }
    if step == "end":
        allowed["full_preflight"] = "national.preflight"
    if not isinstance(upstream, Mapping) or set(upstream) - set(allowed):
        raise ValueError("Unexpected upstream stage in the full gate artifact.")
    reports = []
    for name, payload in upstream.items():
        gates = (
            uk_full_gate_manifest(document["selection_receipt"])
            if name == "full_preflight"
            else uk_spine_gate_manifest(load_country_spec("uk"))
        )
        previous = gate_phase_report_from_payload(payload, gates=gates)
        if previous.phase != allowed[name]:
            raise ValueError("Upstream full gate report has a different stage.")
        reports.append(previous)
    reports.extend(stage_reports)
    classifications = [
        classify_full_gate_outcomes(
            item.outcomes,
            sample_fraction=document["sample_fraction"],
            release_candidate=document["release_candidate"],
        )
        for item in reports
    ]
    enforcement = dict(classifications[-1])
    for key in (
        "structural_failures",
        "enforced_blocking",
        "exportable_blocking",
        "unenforced_release_failures",
        "diagnostic_failures",
    ):
        enforcement[key] = list(
            dict.fromkeys(value for item in classifications for value in item[key])
        )
    enforcement["artifact_permitted"] = all(
        item["artifact_permitted"] for item in classifications
    )
    enforcement["release_blocking_gates_passed"] = all(
        item["release_blocking_gates_passed"] for item in classifications
    )
    return enforcement


def decode_full_gate_report(payload: bytes | Mapping):
    """Restore a full check document's stage reports after checking them.

    Each stage report is restored against the full manifest, which refuses
    one naming another manifest digest; together they must be every declared
    stage of one step, in declared order, and the document's enforcement must
    be what they give.

    Returns:
        The stage reports, in declared order, and the enforcement.
    """
    from ..gate_battery import gate_phase_report_from_payload
    from .full_gates import uk_full_gate_manifest

    document = json.loads(payload) if isinstance(payload, bytes) else dict(payload)
    if (
        document.get("schema_version") != FULL_GATE_DOCUMENT_SCHEMA_VERSION
        or document.get("kind") != "uk_full_gate_report"
    ):
        raise ValueError("Unsupported UK full gate artifact.")
    gates = uk_full_gate_manifest(document["selection_receipt"])
    rows = document.get("stage_reports")
    if not isinstance(rows, list) or not rows:
        raise ValueError("A UK full gate artifact holds no stage reports.")
    reports = tuple(gate_phase_report_from_payload(row, gates=gates) for row in rows)
    stages = [report.phase for report in reports]
    step = _step(stages[0])
    if stages != list(full_gate_step_stages(gates, step)):
        raise ValueError(
            f"A UK full gate artifact's stage reports {stages} are not every "
            f"declared stage of the step {step!r}, in order."
        )
    enforcement = _full_gate_enforcement(document, reports, step=step)
    if enforcement != document["enforcement"]:
        raise ValueError("UK gate enforcement differs from its bound stage reports.")
    return reports, enforcement


def _require_one_reference(supporting: Mapping[str, Any]) -> None:
    """Refuse references of two builds, or of another line than the dense one.

    The dense line compares with one build, its current one (microcosm#1095):
    both files come from ``tools/resolve_uk_reference.py`` for that build. A
    national build's files agree with each other, so the line is checked too
    (the review of microcosm#1574).
    """

    from .release_identity import UK_DENSE_RELEASE_ID

    mass = supporting.get("input_mass_reference")
    surface = supporting.get("reference_surface")
    for name, evidence in (("input-mass reference", mass), ("surface", surface)):
        if evidence is not None and not str(evidence.label).startswith(
            f"{UK_DENSE_RELEASE_ID}@"
        ):
            raise ValueError(
                f"The dense build's {name} names {evidence.label}, not a build of "
                f"{UK_DENSE_RELEASE_ID}; resolve it with tools/resolve_uk_reference.py "
                f"--release {UK_DENSE_RELEASE_ID}."
            )
    if mass is None or surface is None:
        return
    if (mass.label, mass.sha256) != (surface.label, surface.sha256):
        raise ValueError(
            f"The input-mass reference names {mass.label} ({mass.sha256}) but the "
            f"reference surface names {surface.label} ({surface.sha256}); write "
            "both from one reference with tools/resolve_uk_reference.py."
        )


def _require_full_gate_admission(payload: bytes | Mapping, refusal: str) -> None:
    """Refuse with ``refusal`` unless a full gate report permits the artifact.

    An admission read only: its caller computes nothing from the report.
    """
    _, enforcement = decode_full_gate_report(payload)
    if not enforcement["artifact_permitted"]:
        raise ValueError(refusal)


def _spine_gate_evidence(context: KernelContext):
    from ..stage_evidence import decode_stage_evidence

    names = tuple(context.params["spine_stage_names"])
    if "spine_provenance" in context.artifacts:
        provenance = json.loads(context.artifacts["spine_provenance"].payload)
        if tuple(provenance["stages"]) != names:
            raise ValueError(
                "Bound spine stage roster differs from its declared gate input."
            )
        evidence = {
            name: provenance.get("stage_evidence", {}).get(name) for name in names
        }
        records = provenance.get("fit_weight_records")
        return evidence, records
    documents = {
        name: decode_stage_evidence(context.artifacts[name].payload, stage=name)
        for name in names
    }
    return (
        {name: document["evidence"] for name, document in documents.items()},
        {
            name: document["fit_weight_records"]
            for name, document in documents.items()
            if "fit_weight_records" in document
        },
    )


def _source_gate_evidence(context: KernelContext, engine):
    from datetime import date

    from .graph_targets import registry_from_payload

    surface = json.loads(context.artifacts["surface"].payload)
    return {
        "coverage_engine": engine,
        "build_stage_names": tuple(context.params["spine_stage_names"]),
        "reference_registry": registry_from_payload(surface["national_registry"]),
        "uk_ledger_compiled_registries": {
            int(period): registry_from_payload(registry)
            for period, registry in surface["uk_ledger_compiled_registries"].items()
        },
        "uk_ledger_compiled_local_registries": {
            int(period): registry_from_payload(registry)
            for period, registry in surface[
                "uk_ledger_compiled_local_registries"
            ].items()
        },
        "uk_ledger_compile_unsupported": {
            int(period): tuple(rows)
            for period, rows in surface["uk_ledger_compile_unsupported"].items()
        },
        "uk_ledger_compile_local_unsupported": {
            int(period): tuple(rows)
            for period, rows in surface["uk_ledger_compile_local_unsupported"].items()
        },
        "exclusions_evaluated_on": date.fromisoformat(
            str(context.params["review_date"])
        ),
    }


class UKFullGateKernel(KernelBase):
    """The calibrated gate battery: every terminal gate, on the final weights.

    Its terminal gates read the gate-only registers, so it keys on the full
    country fingerprint and a sign-off re-keys it. The source preflight runs
    under :class:`UKFullPreflightGateKernel` (microcosm#1301). Both phases
    key on the code both compute through, this kernel's hash, and each on
    its own, which its node carries as ``<phase>_code`` and the kernel
    checks before it evaluates anything
    (:data:`.gate_phase_codes.UK_FULL_GATE_PHASE_CODE`,
    :func:`.gate_phase_codes.require_current_phase_code`; microcosm#931
    ruling 6, and the module as ruled on 9 Nov (late)).
    """

    ref = "uk.full-gates@1"
    #: The battery phases this kernel evaluates; any other is refused.
    phases: tuple[str, ...] = ("end",)
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        numeric=Numeric.BITWISE,
        seed_source=SeedSource.NONE,
        role=KernelRole.GATE,
        dependencies=("policyengine-uk",),
    )

    def __init__(self, *, coverage_engine, engine_identity: str):
        self.engine = coverage_engine
        self.engine_identity = engine_identity

    def _country_resources(self) -> str:
        """Every packaged UK resource, the gate-only registers included."""
        from ..country_spec import load_country_spec

        return load_country_spec("uk").fingerprint

    def implementation_hash(self) -> str:
        # The code both phases compute through (microcosm#931 ruling 6), as
        # test_uk_graph derives it from the gates each declares and the branch
        # of run each takes: this kernel's run, with the manifests,
        # enforcement and source registries it reads and the reports it
        # encodes; the battery, the check registry and the UK bindings it
        # hands a UK run, and the shared gates' evaluators; and what both
        # phases' gates compute through, among it the release input coverage
        # manifest, the target surfaces and their expected sets, and the
        # register loaders (terminal_gates). What only one
        # phase computes through is that phase's own code, a node param that
        # run checks
        # (UK_FULL_GATE_PHASE_CODE, in gate_phase_codes, which this hash
        # leaves out), so the preflight's own key, and with it the dense
        # solve's, carries none of the terminal phase's; an edit to one of
        # those still re-solves wherever a node upstream of the solve hashes
        # it (gate_phase_codes.uk_terminal_only_code_hash). Only the
        # calibrated phase runs its stages in check runs of its own (2.1 · 2),
        # so the shared check runner is that phase's own code: the preflight
        # adds none of it to the solve's key, though a node upstream of the
        # solve that hashes it still re-solves on an edit to it.
        import microcosm.calibrate.geography_constants as geography_constants
        import microcosm.calibrate.hierarchy as calibrate_hierarchy
        import microcosm.calibrate.registry as calibrate_registry
        import microcosm.calibrate.target as calibrate_target
        import microcosm.graph.canonical as canonical_encoder
        from microcosm.diagnostics import check_constants

        from .. import check_registry, gate_battery, gates, stage_evidence
        from . import (
            battery_bindings,
            council_tax_constants,
            frs_area_draw_columns,
            full_gates,
            graph_evidence,
            graph_targets,
            high_value_homes,
            ledger_targets,
            local_targets,
            parity_reference,
            release_identity,
            release_input_coverage,
            spi_support,
            terminal_gates,
        )

        return hashlib.sha256(
            canonical_json(
                {
                    "code": source_hash(
                        sys.modules[__name__],
                        gate_battery,
                        check_constants,
                        gates,
                        check_registry,
                        battery_bindings,
                        full_gates,
                        terminal_gates,
                        stage_evidence,
                        graph_evidence,
                        graph_targets,
                        release_input_coverage,
                        frs_area_draw_columns,
                        spi_support,
                        release_identity,
                        parity_reference,
                        ledger_targets,
                        local_targets,
                        high_value_homes,
                        council_tax_constants,
                        geography_constants,
                        calibrate_registry,
                        calibrate_target,
                        calibrate_hierarchy,
                        canonical_encoder,
                    ),
                    "country_resources": self._country_resources(),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        from microcosm.calibrate.artifacts import decode_problem, decode_solution

        phase = str(context.params["phase"])
        if phase not in self.phases:
            # Each phase keys on its own country resources (microcosm#1301):
            # a node bound to the other kernel would be keyed on the wrong set.
            raise ValueError(
                f"{type(self).__name__} evaluates the {', '.join(self.phases)} "
                f"phase only, not {phase!r}."
            )

        from ..check_registry import check_bindings
        from ..gate_battery import (
            EvidenceContext,
            GatePhaseReport,
            evaluate_phase,
            gate_phase_report_payload,
        )
        from ..stage_evidence import encode_stage_evidence
        from .battery_bindings import uk_area_support_below_floor
        from .full_gates import (
            build_full_gate_context,
            uk_full_gate_conditions,
            uk_full_gate_manifest,
            uk_full_gate_scope_receipt,
        )
        from .gate_phase_codes import require_current_phase_code
        from .geography_ladder import load_uk_oa_ladder
        from .local_rowwise import uk_ladder_area_support_summary
        from .reference_surface import load_uk_reference_surface
        from .release_certification import rehydrate_uk_fit_weight_records
        from .weighted_integrity import load_uk_input_mass_reference

        if context.params["engine_identity"] != self.engine_identity:
            raise ValueError(
                "UK full gate engine identity differs from its declared binding."
            )
        require_current_phase_code(context.params, phase, battery="full")
        selection = json.loads(context.artifacts["selection"].payload)["receipt"]
        gates = uk_full_gate_manifest(selection)
        from ..gate_battery import _gates_binding_payload, _json_safe

        if (
            canonical_json(_gates_binding_payload(uk_full_gate_manifest())).decode()
            != context.params["gate_manifest"]
        ):
            raise ValueError("UK full gate manifest differs from its declared binding.")
        stage_evidence, fit_weight_records = _spine_gate_evidence(context)
        supporting = _source_gate_evidence(context, self.engine)
        if "spine_build_state" in context.artifacts:
            state = json.loads(context.artifacts["spine_build_state"].payload)
            supporting["spine_build_state"] = SimpleNamespace(
                household_weight_kind=WeightKind(str(state["household_weight_kind"])),
                time_period=str(state["time_period"]),
                mass_log=tuple(
                    MassChangeRecord(**record) for record in state["mass_log"]
                ),
            )
        diagnostics = []
        support = []
        output_artifacts = {}
        upstream_reports = {
            name: json.loads(context.artifacts[name].payload)
            for name in ("spine_assembled", "spine_transferred")
            if name in context.artifacts
        }
        if phase == "preflight":
            # These source/reference and roster checks have no final-weight or
            # contribution-matrix dependency. They run before dense calibration.
            evidence = EvidenceContext(artifacts=supporting)
        elif phase == "end":
            preflight_document = json.loads(context.artifacts["preflight"].payload)
            preflight_reports, preflight = decode_full_gate_report(preflight_document)
            if [report.phase for report in preflight_reports] != ["national.preflight"]:
                raise ValueError(
                    "The source preflight's document must hold the one "
                    "national.preflight stage report."
                )
            if not preflight["artifact_permitted"]:
                raise ValueError(
                    "Full calibration reached terminal gates despite a "
                    "blocking source preflight."
                )
            upstream_reports = {
                **preflight_document.get("upstream_phase_reports", {}),
                "full_preflight": preflight_document["stage_reports"][0],
            }
            frame = context_frame(context)
            problem = decode_problem(context.artifacts["problem"].payload)
            solution = decode_solution(context.artifacts["solution"].payload)
            from microcosm.calibrate.artifacts import decode_calibration_result

            # The ordered result binds its initial weights. Rehydrate against
            # the same selected table axis, then install the actual graph Frame
            # so scoring uses the graph-owned mass ledger and final population.
            initial_frame = frame.replace_tables(
                weights={"household": problem.problem.initial_weights}, mass_log=()
            )
            result = decode_calibration_result(
                context.artifacts["result"].payload,
                frame=initial_frame,
                problem=problem,
            )
            if not np.array_equal(result.weights, solution.weights):
                raise ValueError(
                    "Final diagnostics result differs from the installed solution."
                )
            result = replace(result, frame=frame)
            supporting["calibration_result"] = result
            fit_records = rehydrate_uk_fit_weight_records(
                {"fit_weight_records": fit_weight_records}
            )
            if fit_records is not None:
                supporting["fit_weight_records"] = fit_records
            if "uk_input_mass_reference" in context.sources:
                supporting["input_mass_reference"] = load_uk_input_mass_reference(
                    context.sources["uk_input_mass_reference"]
                )
            if "uk_reference_surface" in context.sources:
                supporting["reference_surface"] = load_uk_reference_surface(
                    context.sources["uk_reference_surface"]
                )
            _require_one_reference(supporting)
            household = copy_for_pandas_writes(frame.table("household"))
            with fragmentation_warnings_silenced():
                household["household_weight"] = frame.weights_for("household").values
            summaries = uk_ladder_area_support_summary(
                household, load_uk_oa_ladder(context.sources["uk_ladder"])
            )
            support_frame = pd.concat(
                (
                    summaries["constituency"].assign(geography_level="constituency"),
                    summaries["la"].assign(geography_level="local_authority"),
                ),
                ignore_index=True,
            )
            # Consumers of the local file see which areas sit below the
            # support floor, under the gate's own floors (microcosm#1278).
            support_frame["support_below_floor"] = uk_area_support_below_floor(
                support_frame
            )
            supporting["uk_area_support_summary"] = support_frame
            # microcosm#1240 fix 8: the high-value homes evidence, once, on the
            # calibrated pool; the per-area table is a candidate artifact only.
            initial = np.asarray(problem.problem.initial_weights.values, dtype=float)
            hv_evidence = uk_high_value_home_evidence(
                household,
                weights=household["household_weight"].to_numpy(dtype=float),
                facts=load_uk_high_value_home_stock_facts(),
                initial_weights=initial if len(initial) == len(household) else None,
                obr_rows=load_vendored_obr_hvcts_facts(),
            )
            supporting["uk_high_value_home_evidence"] = hv_evidence.summary
            evidence = build_full_gate_context(
                frame,
                ordered_problem=problem,
                solution=solution,
                selection_receipt=selection,
                stage_evidence=stage_evidence,
                supporting_evidence=supporting,
            )
            diagnostics = evidence.artifacts["target_diagnostics"]
            support = support_frame.to_dict(orient="records")
            from microcosm.diagnostics import (
                CalibrationDiagnosticsV8,
                catalog_calibration_diagnostics,
            )

            from .diagnostics import (
                uk_calibration_diagnostics_payload,
                uk_hierarchy_label_choices,
            )
            from .graph_targets import registry_from_payload

            selected_registry = registry_from_payload(
                json.loads(context.artifacts["selection"].payload)["registry"]
            )
            # The diagnostics partition the registry that entered the solve, as
            # the rowwise tool's diagnostics registry does: below the f100 rung
            # the problem drops cells unreachable in the sample, so the selected
            # registry is wider than the solved one (found by the first licensed
            # graph build: the local-authority UC rows were neither compiled nor
            # skipped and the battery refused).
            solved = {
                (target.name, target.period) for target in problem.problem.targets
            }
            target_registry = TargetRegistry(
                [
                    spec
                    for spec in selected_registry.specs
                    if (spec.name, spec.period) in solved
                ],
                country="uk",
            )
            holdout = json.loads(context.artifacts["holdout"].payload)
            complete_diagnostics = uk_calibration_diagnostics_payload(
                result,
                frame,
                target_geography_levels={
                    target.row_name: str(row["geography_level"])
                    for target, row in zip(
                        problem.problem.targets, problem.target_metadata, strict=True
                    )
                },
                target_registry=target_registry,
                local_area_support=support_frame,
                rotated_holdout=diagnostics_rotated_holdout(holdout),
                build={
                    "build_kind": "uk_full_build",
                    "target_scope": selection["selector"],
                },
            )
            # Published as schema 9, as the canonical writer publishes it:
            # one label per area, whichever publisher named it
            # (uk_hierarchy_label_choices); an unresolved second label is
            # refused (HierarchyLabelConflictError).
            published_diagnostics = catalog_calibration_diagnostics(
                CalibrationDiagnosticsV8.model_validate(complete_diagnostics),
                label_choices=uk_hierarchy_label_choices(),
            ).model_dump(mode="python", exclude_defaults=True)
            output_artifacts.update(
                {
                    "calibration_diagnostics": encode_stage_evidence(
                        _json_safe(published_diagnostics)
                    ),
                    "target_diagnostics_csv": pd.DataFrame(diagnostics)
                    .to_csv(index=False)
                    .encode(),
                    "area_support_csv": support_frame.to_csv(index=False).encode(),
                    "high_value_home_support_csv": hv_evidence.support.to_csv(
                        index=False
                    ).encode(),
                }
            )
        else:
            raise ValueError(f"Unknown full gate phase {phase!r}.")
        # Every stage of the node's step, in declared order, without stopping
        # between them: the build decides on all of them together.
        registry = check_bindings("uk")
        reports: list[GatePhaseReport] = []
        for stage in full_gate_step_stages(gates, phase):
            if phase == "end":
                # Each calibrated stage runs in a check run of the node's own,
                # under the settings every run of its part states, and its
                # saved results are the node's ``check_results_<part>``, which
                # the build carries into the part it finishes after the graph
                # (graph_check_runs; 2.1 · 2).
                from ..country_spec import load_country_spec
                from ..gate_battery import ReducedBuild, part_manifest
                from ..graph_check_runs import NODE_RUN_RELEASE_ID, run_stage_in_node
                from .full_gates import uk_full_build_part_conditions

                part = stage.split(".", 1)[0]
                fraction = float(context.params["sample_fraction"])
                result, saved = run_stage_in_node(
                    part_manifest(load_country_spec("uk").gates, part),
                    part,
                    stage,
                    release_id=NODE_RUN_RELEASE_ID,
                    release_candidate=bool(context.params["release_candidate"]),
                    reduced_build=(
                        ReducedBuild(sample_fraction=fraction)
                        if fraction < 1.0
                        else None
                    ),
                    synthetic_smoke=False,
                    conditions=uk_full_build_part_conditions(
                        part,
                        selection,
                        household_base_from_file=bool(
                            context.params["household_base_from_file"]
                        ),
                    ),
                    evidence=evidence,
                    registry=registry,
                )
                reports.append(GatePhaseReport(stage, tuple(result.outcomes.values())))
                output_artifacts[check_results_artifact(part)] = saved
            else:
                # The source preflight evaluates its stage outside any check
                # run, so its key, and the dense solve's, holds none of the
                # check runner's code; the build records the stage's outcomes
                # into its part after the graph (2.1 · 2).
                reports.append(
                    evaluate_phase(
                        gates,
                        phase=stage,
                        context=evidence,
                        registry=registry,
                        conditions=uk_full_gate_conditions(selection),
                    )
                )
        stage_reports = tuple(reports)
        payload = {
            "schema_version": FULL_GATE_DOCUMENT_SCHEMA_VERSION,
            "kind": "uk_full_gate_report",
            "selection_receipt": selection,
            "sample_fraction": float(context.params["sample_fraction"]),
            "release_candidate": bool(context.params["release_candidate"]),
            "scope": uk_full_gate_scope_receipt(selection),
            "stage_reports": [
                gate_phase_report_payload(report, gates=gates)
                for report in stage_reports
            ],
            "upstream_phase_reports": upstream_reports,
            "target_diagnostics": _json_safe(diagnostics),
            "area_support": _json_safe(support),
            "artifacts": {name: value.key for name, value in context.artifacts.items()},
        }
        enforcement = _full_gate_enforcement(payload, stage_reports, step=phase)
        payload["enforcement"] = enforcement
        return KernelResult(
            artifacts={
                "gate_report": encode_stage_evidence(payload),
                **output_artifacts,
            },
            receipt={
                "outcome": "pass" if enforcement["artifact_permitted"] else "fail"
            },
        )


class UKFullPreflightGateKernel(UKFullGateKernel):
    """The source preflight, keyed on the solve's country resources.

    The dense solve takes the preflight report as an input, so the
    preflight's key is part of the solve's. Its gates read no gate-only
    register (``solve_scope``), so it keys on the solve fingerprint: a
    sign-off between the two release builds leaves it, and so the solve, a
    cache hit (microcosm#1301). The code it runs is the calibrated kernel's,
    and it keys on that kernel's hash and on its own code, which its node
    carries as ``preflight_code`` (microcosm#931 ruling 6).
    """

    ref = "uk.full-gates.preflight@1"
    phases = ("preflight",)

    def _country_resources(self) -> str:
        """Every packaged UK resource but the gate-only registers."""
        from .solve_scope import uk_solve_fingerprint

        return uk_solve_fingerprint()


def append_uk_full_gate_nodes(
    graph: Graph,
    *,
    calibration,
    spine_stage_names: tuple[str, ...],
    engine_identity: str,
    review_date,
    gate_review_date=None,
    sample_fraction: float = 1.0,
    release_candidate: bool = False,
    spine_provenance: ArtifactInput | None = None,
    input_population: str = "uk.full.pool",
    skip_holdout: bool = True,
) -> Graph:
    """Own source preflight before solve and final diagnostics after installation.

    ``review_date`` is the solve clock: target compilation and the source
    preflight evaluate reviewed entries on it. ``gate_review_date`` (default:
    the solve clock) is the calibrated gates' clock, the date their reviewed
    exclusions are evaluated on (microcosm#1301). It may not precede the
    solve clock, and only the calibrated node carries it, so a later gate
    clock re-keys the calibrated gates and what follows them, never the solve.
    """
    from datetime import date

    from microcosm.calibrate.artifacts import PROBLEM_TYPE, RESULT_TYPE, SOLUTION_TYPE

    from ..gate_battery import _gates_binding_payload
    from ..stage_evidence import STAGE_EVIDENCE_TYPE
    from .full_gates import uk_full_gate_manifest
    from .gate_phase_codes import UK_FULL_GATE_PHASE_CODE
    from .graph_evidence import SPINE_BUILD_STATE_TYPE, SPINE_GATE_REPORT_TYPE
    from .graph_targets import TARGET_SELECTION_TYPE, TARGET_SURFACE_TYPE

    if not engine_identity:
        raise ValueError("Full-build gates require a declared engine identity.")
    if any(node.id == "uk.full.gates.preflight" for node in graph.nodes):
        raise ValueError("Full gate nodes are already registered.")
    params = {
        "spine_stage_names": tuple(spine_stage_names),
        "engine_identity": engine_identity,
        "review_date": str(review_date),
        "sample_fraction": sample_fraction,
        "release_candidate": release_candidate,
        "gate_manifest": canonical_json(
            _gates_binding_payload(uk_full_gate_manifest())
        ).decode(),
    }
    # The calibrated gates' own clock; absent or equal to the solve clock, the
    # calibrated node's parameters are the shared ones, byte for byte.
    gate_params = params
    if gate_review_date is not None:
        gate_clock = str(gate_review_date)
        if date.fromisoformat(gate_clock) < date.fromisoformat(params["review_date"]):
            raise ValueError(
                f"The gate review date {gate_clock} precedes the solve review "
                f"date {params['review_date']}: the calibrated gates may not "
                "evaluate reviewed exclusions before the solve's own clock."
            )
        if gate_clock != params["review_date"]:
            gate_params = {**params, "review_date": gate_clock}
    provenance = (
        (replace(spine_provenance, name="spine_provenance"),)
        if spine_provenance
        else tuple(
            ArtifactInput(
                name,
                "create_uk_frs" if name == "frs_spine" else name,
                "stage_evidence",
                STAGE_EVIDENCE_TYPE,
            )
            for name in spine_stage_names
        )
    )
    common = (
        ArtifactInput(
            "surface", "uk.full.target_compilation", "surface", TARGET_SURFACE_TYPE
        ),
        ArtifactInput(
            "selection", "uk.full.target_selection", "selection", TARGET_SELECTION_TYPE
        ),
        *provenance,
        *(
            ArtifactInput(
                f"spine_{phase}",
                f"spine.gates.{phase}",
                "gate_report",
                SPINE_GATE_REPORT_TYPE,
            )
            for phase in ("assembled", "transferred")
            if any(node.id == f"spine.gates.{phase}" for node in graph.nodes)
        ),
    )
    preflight = Node(
        "uk.full.gates.preflight",
        UKFullPreflightGateKernel.ref,
        population=input_population,
        # The preflight keys on its own code, as the calibrated node keys on
        # its own, so neither phase's own key carries the other's
        # (microcosm#931 ruling 6). Key chaining still re-keys a phase wherever
        # a node upstream of it hashes the edited module, as gate_phase_codes'
        # docstrings say.
        params={
            **params,
            "phase": "preflight",
            "preflight_code": UK_FULL_GATE_PHASE_CODE["preflight"](),
        },
        artifact_inputs=common,
        artifact_outputs=(ArtifactOutput("gate_report", FULL_GATE_REPORT_TYPE),),
        description="Validate complete source/reference registries and spine stage ownership before dense calibration.",
    )
    prerequisite = ArtifactInput(
        "preflight", preflight.id, "gate_report", FULL_GATE_REPORT_TYPE
    )
    nodes = tuple(
        replace(node, artifact_inputs=(*node.artifact_inputs, prerequisite))
        if node.id == calibration.dense_producer
        else node
        for node in graph.nodes
    )
    sources = ("uk_ladder",) + tuple(
        name
        for name in ("uk_input_mass_reference", "uk_reference_surface")
        if any(source.name == name for source in graph.sources)
    )
    # The spine checkpoint's build state, when the bound checkpoint publishes
    # it: the input-coverage gate reads the stages' importance weights and
    # mass receipts from it rather than from the calibrated release frame.
    build_state: tuple[ArtifactInput, ...] = ()
    if spine_provenance is not None:
        producer = next(
            (node for node in graph.nodes if node.id == spine_provenance.producer),
            None,
        )
        if producer is not None and any(
            output.name == "spine_build_state" for output in producer.artifact_outputs
        ):
            build_state = (
                ArtifactInput(
                    "spine_build_state",
                    spine_provenance.producer,
                    "spine_build_state",
                    SPINE_BUILD_STATE_TYPE,
                ),
            )
    final = Node(
        "uk.full.gates.calibrated",
        UKFullGateKernel.ref,
        population=calibration.population,
        inputs=population_slices(population_columns(graph, calibration.population)),
        sources=sources,
        # Only the calibrated node keys on the code only it runs, so the
        # preflight's own key, and the solve's, leave it out; an edit to it
        # still re-solves wherever a node upstream of the solve hashes the
        # module (gate_phase_codes.uk_terminal_only_code_hash).
        params={
            **gate_params,
            "phase": "end",
            "end_code": UK_FULL_GATE_PHASE_CODE["end"](),
            # The conditions its check runs state: a household base the build
            # binds from a file carries its provenance; a spine request
            # composes its own (2.1 · 2).
            "household_base_from_file": spine_provenance is not None,
        },
        artifact_inputs=(
            *common,
            *build_state,
            prerequisite,
            ArtifactInput(
                "problem", calibration.problem_producer, "problem", PROBLEM_TYPE
            ),
            ArtifactInput(
                "solution",
                calibration.solution_producer,
                "refit_solution" if calibration.size_producer else "solution",
                SOLUTION_TYPE,
            ),
        ),
        artifact_outputs=(
            ArtifactOutput("gate_report", FULL_GATE_REPORT_TYPE),
            *check_results_outputs("end"),
        ),
        description="Compute final identified-row diagnostics once and evaluate all applicable national/local release gates.",
    )
    holdout = uk_full_holdout_node(
        graph,
        calibration=calibration,
        input_population=input_population,
        skip_holdout=skip_holdout,
    )
    final = replace(
        final,
        artifact_inputs=(
            *final.artifact_inputs,
            ArtifactInput("result", calibration.result_producer, "result", RESULT_TYPE),
            ArtifactInput("holdout", holdout.id, "holdout", FULL_HOLDOUT_TYPE),
        ),
        artifact_outputs=(
            *final.artifact_outputs,
            ArtifactOutput("calibration_diagnostics", FULL_DIAGNOSTICS_TYPE),
            ArtifactOutput("target_diagnostics_csv", FULL_DIAGNOSTICS_CSV_TYPE),
            ArtifactOutput("area_support_csv", FULL_SUPPORT_CSV_TYPE),
            ArtifactOutput(
                "high_value_home_support_csv", FULL_HIGH_VALUE_SUPPORT_CSV_TYPE
            ),
        ),
    )
    return replace(graph, nodes=(*nodes, preflight, holdout, final))


def register_uk_full_gate_kernels(
    registry: KernelRegistry, *, coverage_engine, engine_identity: str
) -> None:
    for kernel in (UKFullPreflightGateKernel, UKFullGateKernel):
        registry.register(
            kernel(coverage_engine=coverage_engine, engine_identity=engine_identity)
        )

    registry.register(UKFullHoldoutKernel())


class UKFullHoldoutKernel(KernelBase):
    ref = "uk.full.rotated-holdout@1"
    # Declared like the dense solve it rotates (graph_calibration's kernels:
    # the default numeric class with the same solver dependencies). Declaring
    # platform-bitwise here made the holdout report unreadable by the
    # calibrated gate battery and the certification node, which claim the
    # default class (found by the first licensed graph build).
    capabilities = Capabilities(
        Determinism.DETERMINISTIC,
        seed_source=SeedSource.PARAM,
        dependencies=("policyengine-uk", "torch"),
    )

    def implementation_hash(self) -> str:
        import microcosm.calibrate.artifacts as calibrate_artifacts
        import microcosm.calibrate.exact_k as calibrate_exact_k
        import microcosm.calibrate.gates as calibrate_gates
        import microcosm.calibrate.geography_constants as geography_constants
        import microcosm.calibrate.hierarchy as calibrate_hierarchy
        import microcosm.calibrate.initialization as calibrate_initialization
        import microcosm.calibrate.matrix as calibrate_matrix
        import microcosm.calibrate.monetary_binding as monetary_binding
        import microcosm.calibrate.registry as calibrate_registry
        import microcosm.calibrate.solve as calibrate_solve
        import microcosm.calibrate.stored_rows as calibrate_stored_rows
        import microcosm.calibrate.target as calibrate_target
        import microcosm.calibrate.target_loss_rules as calibrate_target_loss_rules
        import microcosm.calibrate.target_sets as calibrate_target_sets
        from microcosm.diagnostics import check_constants
        from microcosm.frame import table_copies as frame_table_copies
        from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

        from .. import (
            cross_grain,
            declared_registers,
            gate_battery,
            holdout,
            reviewed_exclusions,
            stage_evidence,
        )
        from . import (
            council_tax_constants,
            cross_grain_declarations,
            dataset_size,
            full_problem,
            graph_population,
            graph_targets,
            high_value_homes,
            ledger_targets,
            local_doctrine,
            local_geography,
            local_rowwise,
            local_target_census,
            local_targets,
            loss_families,
            national_doctrine,
            off_surface_cells,
            scotland_brma_la_overlap,
            size_checkpoint,
            solve_progress,
            support_floor,
            target_sets,
            target_weights,
            uprating_holds,
            weighted_integrity,
        )
        from .solve_scope import uk_solve_fingerprint

        # The holdout also computes through the problem it reconstructs (the
        # local surface: full_problem, ledger_targets, local_targets,
        # cross_grain and its declarations, the off-surface cells, the
        # uprating holds, the Scotland BRMA overlap, the council tax bands,
        # high-value homes' metric names, the support floor, local_geography,
        # geography_ladder, and the frame on national_frame's schema through
        # graph_population), the folds and rowwise solves it runs (holdout,
        # local_target_census, size_checkpoint, solve_progress,
        # weighted_integrity, the engine adapter's contracts, and
        # microcosm.calibrate's solver, matrix, the compiler the solver calls
        # for target rows stored before calibration, gates, exact-K,
        # initialisation, targets, registry, hierarchy, monetary checks and
        # UK-wide geography),
        # the problem it decodes (calibrate's artifacts), and its report's
        # encoding (gate_battery's _json_safe, stage_evidence and the
        # canonical encoder) (microcosm#931). The preflight report only
        # admits it (_require_full_gate_admission).
        return hashlib.sha256(
            canonical_json(
                {
                    "code": source_hash(
                        sys.modules[__name__],
                        graph_targets,
                        local_rowwise,
                        dataset_size,
                        local_doctrine,
                        national_doctrine,
                        target_weights,
                        # The shared rules that compute the weights the
                        # holdout re-applies (microcosm#1729), and the UK
                        # loss families they read.
                        calibrate_target_loss_rules,
                        loss_families,
                        full_problem,
                        ledger_targets,
                        local_targets,
                        cross_grain,
                        cross_grain_declarations,
                        off_surface_cells,
                        uprating_holds,
                        scotland_brma_la_overlap,
                        council_tax_constants,
                        high_value_homes,
                        support_floor,
                        local_geography,
                        geography_ladder,
                        graph_population,
                        frame_table_copies,
                        national_frame,
                        holdout,
                        local_target_census,
                        size_checkpoint,
                        solve_progress,
                        weighted_integrity,
                        uk_engine_adapter,
                        calibrate_solve,
                        calibrate_matrix,
                        calibrate_stored_rows,
                        calibrate_gates,
                        calibrate_exact_k,
                        calibrate_initialization,
                        calibrate_target,
                        calibrate_registry,
                        calibrate_hierarchy,
                        monetary_binding,
                        geography_constants,
                        calibrate_artifacts,
                        gate_battery,
                        check_constants,
                        stage_evidence,
                        canonical_json,
                        # The holdout rebuilds the problem inputs
                        # (graph_targets.reconstruct_uk_full_problem_inputs):
                        # each row's level comes from the declared level rule
                        # (calibrate.target_sets through the UK adapter), and
                        # the support floor's window from the review core
                        # (microcosm#1759), and weighted_integrity's
                        # exclusion clock from the shared reviewed
                        # exclusions (microcosm#2088).
                        calibrate_target_sets,
                        target_sets,
                        declared_registers,
                        reviewed_exclusions,
                        dependencies=self.capabilities.dependencies,
                    ),
                    # The holdout repeats the solve: it keys on the solve
                    # fingerprint, as the target kernels do (microcosm#1301).
                    "country_resources": uk_solve_fingerprint(),
                }
            )
        ).hexdigest()

    def run(self, context: KernelContext) -> KernelResult:
        from datetime import date

        from microcosm.calibrate.artifacts import decode_problem

        from ..gate_battery import _json_safe
        from ..stage_evidence import encode_stage_evidence
        from .graph_targets import reconstruct_uk_full_problem_inputs
        from .local_rowwise import rotated_uk_local_holdout

        _require_full_gate_admission(
            context.artifacts["preflight"].payload,
            "Rotated holdout cannot run after a blocking source preflight.",
        )
        if context.params["skip_holdout"]:
            report = {
                "report_only": True,
                "skipped": True,
                "reason": "Not requested: opt-in diagnostic; no out-of-sample claim.",
            }
        else:
            # microcosm#1301: each fold's size search runs under the doctrine
            # floor (select_uk_dataset_size's default); refuse a holdout that
            # would measure folds under another floor than the build's search.
            floor = context.params.get("selection_l0_search_floor")
            if floor is not None and floor != UK_LOCAL_L0_SEARCH_FLOOR:
                raise ValueError(
                    f"The size search ran under an L0 floor of {floor!r}; the "
                    "rotated holdout's fold searches run under the doctrine's "
                    f"{UK_LOCAL_L0_SEARCH_FLOOR!r}."
                )
            inputs = reconstruct_uk_full_problem_inputs(context)
            original = decode_problem(context.artifacts["problem"].payload)
            if original.entity_ids != tuple(
                inputs.frame.table("household")["household_id"]
            ):
                raise ValueError(
                    "Holdout original pool differs from its bound problem axis."
                )
            report = rotated_uk_local_holdout(
                inputs.frame,
                inputs.local_problem,
                bound_families=inputs.bound_families,
                national_rows=inputs.national_rows,
                target_weight_rule=str(context.params["target_weight_rule"]),
                epochs=int(context.params["epochs"]),
                learning_rate=float(context.params["learning_rate"]),
                conserve_mass=False,
                target_records=None,
                l0_lambda=0.0,
                budget_iters=10,
                dataset_households=context.params.get("dataset_households"),
                solve_seed=int(context.params["seed"]),
                selection_seed=context.params.get("selection_seed"),
                selection_pi_hi=float(context.params["selection_pi_hi"]),
                baseline_pi_floor=float(context.params["baseline_pi_floor"]),
                selection_initial_lambda=context.params.get("selection_initial_lambda"),
                # Every fold reviews the binding on the build's review date,
                # inherited from uk.full.problem (microcosm#1278).
                now=date.fromisoformat(str(context.params["review_date"])),
                **{
                    key: context.params[key]
                    for key in UK_SIZE_L2_PARAM_KEYS
                    if key in context.params
                },
            )
        report = {
            **report,
            "graph_binding": {
                "original_problem_artifact": context.artifacts["problem"].key,
                "artifacts": {
                    name: value.key for name, value in context.artifacts.items()
                },
            },
        }
        return KernelResult(
            artifacts={"holdout": encode_stage_evidence(_json_safe(report))}
        )


def uk_full_holdout_node(
    graph: Graph, *, calibration, input_population: str, skip_holdout: bool
) -> Node:
    from microcosm.calibrate.artifacts import PROBLEM_TYPE

    original = graph.node("uk.full.problem")
    dense = graph.node(calibration.dense_producer)
    size = (
        None
        if calibration.size_producer is None
        else graph.node(calibration.size_producer)
    )
    return Node(
        "uk.full.holdout",
        UKFullHoldoutKernel.ref,
        population=input_population,
        inputs=population_slices(population_columns(graph, input_population)),
        sources=original.sources,
        params={
            **original.params,
            **dense.params,
            "skip_holdout": skip_holdout,
            "dataset_households": None if size is None else size.params["households"],
            "selection_seed": None if size is None else size.params["seed"],
            "selection_pi_hi": 1.0 if size is None else size.params["pi_hi"],
            "baseline_pi_floor": (
                0.0 if size is None else size.params["baseline_pi_floor"]
            ),
            # microcosm#1124: each fold's budget search starts where the main
            # search started, so five folds do not each search from zero.
            "selection_initial_lambda": (
                None if size is None else size.params.get("initial_lambda")
            ),
            # microcosm#1301: and under the same L0 search floor.
            "selection_l0_search_floor": (
                None if size is None else size.params.get("l0_search_floor")
            ),
            # microcosm#1124: the size stages' L2 penalties, present only when on.
            **(
                {}
                if size is None
                else {
                    key: size.params[key]
                    for key in UK_SIZE_L2_PARAM_KEYS
                    if key in size.params
                }
            ),
        },
        artifact_inputs=(
            *original.artifact_inputs,
            ArtifactInput("problem", original.id, "problem", PROBLEM_TYPE),
            ArtifactInput(
                "preflight",
                "uk.full.gates.preflight",
                "gate_report",
                FULL_GATE_REPORT_TYPE,
            ),
        ),
        artifact_outputs=(ArtifactOutput("holdout", FULL_HOLDOUT_TYPE),),
        description="Optional (--rotated-holdout): preserve five rotated local-target holdouts with national constraints fixed in training and unchanged sizing doctrine; otherwise record that none was requested.",
    )


def diagnostics_rotated_holdout(report: Mapping[str, Any]) -> dict[str, Any]:
    """The graph's holdout report as the diagnostics schema declares it.

    The ``uk.full.holdout`` artifact carries the kernel's own binding
    (``graph_binding``) and, when the holdout was skipped, the reason. The
    diagnostics records forbid undeclared fields and state a skipped holdout
    as the bare marker, so the first K=25 build (2026-10-06) reached its
    terminal gates after 28 hours and the battery refused the marker with
    nineteen validation errors. The holdout artifact keeps the full report;
    the diagnostics receive the schema's shape.
    """

    if report.get("skipped") is True:
        return {"skipped": True}
    return {key: value for key, value in report.items() if key != "graph_binding"}


def materialize_uk_terminal_artifacts(
    manifest, store, *, directory: str | Path, stem: str
) -> dict[str, dict[str, object]]:
    """Write graph-produced diagnostic bytes atomically, including after cache hits."""
    from ..artifact_files import materialize_bytes

    if not stem or Path(stem).name != stem:
        raise ValueError(
            "UK terminal artifact stem must be a simple filename component."
        )
    root = Path(directory)
    artifacts = {
        "calibration_diagnostics": (
            "uk.full.gates.calibrated",
            "calibration_diagnostics",
            ".diagnostics.json",
        ),
        "target_diagnostics": (
            "uk.full.gates.calibrated",
            "target_diagnostics_csv",
            ".targets.csv",
        ),
        "area_support": (
            "uk.full.gates.calibrated",
            "area_support_csv",
            ".area_support.csv",
        ),
        "high_value_home_support": (
            "uk.full.gates.calibrated",
            "high_value_home_support_csv",
            ".high_value_home_support.csv",
        ),
        "holdout": ("uk.full.holdout", "holdout", ".holdout.json"),
        "target_registry": (
            "uk.full.target_selection",
            "selection",
            ".target_selection.json",
        ),
    }
    inventory = {}
    for role, (node, output, suffix) in artifacts.items():
        key = manifest.nodes[node].opaque_artifacts[output]
        inventory[role] = {
            **materialize_bytes(store.load_bytes(key), root / (stem + suffix)),
            "graph_artifact_key": key,
        }
    return inventory


# ---------------------------------------------------------------------------
# The rowwise candidate manifest projected from a finished graph
# ---------------------------------------------------------------------------
#
# ``rowwise_candidate_manifest.json`` is the dense line's evidence contract:
# the release pre-flight (``tools/preflight_uk_local_release_candidate.py``),
# the dense release assembler (``tools/assemble_uk_dense_release_dir.py``) and
# the staged-dataset lane read its schema-4 shape. The rowwise tool renders
# it from live objects (the solve, the clone, the problem); the graph keeps
# those as stored artifacts, so this projection reads the same facts back
# from the run manifest and the content store. It is new UK code by
# necessity: main's ``_manifest`` cannot run without the live objects. The
# projection adds one ``graph`` block naming the artifacts it stood on.
#
# Per-epoch ``calibration_progress`` rows: the dense solve, size search and
# size refit nodes forward their epochs through the one observer registered
# on the calibration kernels (``register_uk_calibration_kernels``), the size
# rows tagged with their ``phase``; the manifest's ``graph.epoch_rows`` field
# names the three solves whose rows a size run stages.

_LADDER_TARGET_PREFIX = "ons.census.households@"
_NATIONAL_MATERIALIZATION = "uk_national_measure"


def _graph_payload(manifest, store, node: str, artifact: str) -> bytes:
    return store.load_bytes(manifest.nodes[node].opaque_artifacts[artifact])


def _optional_graph_json(manifest, store, node: str, artifact: str):
    if node not in manifest.nodes:
        return None
    return json.loads(_graph_payload(manifest, store, node, artifact))


#: The status of an entry the run's conditions leave out (``applies_when``).
_NOT_APPLICABLE = "not_applicable"


def _gate_rows(document: Mapping) -> dict[str, dict]:
    """The battery-shaped ``gates`` mapping of one graph gate document.

    Holds every stage report's outcomes, in declared order.
    """
    rows = {}
    for report in document["stage_reports"]:
        for outcome in report["outcomes"]:
            entry = dict(outcome)
            rows[str(entry.pop("id"))] = entry
    return rows


def _reviewed_exclusions_stood_on(gate_rows: Mapping[str, Mapping]) -> dict:
    """The names of the reviewed exclusions each signed-exclusion gate stood on.

    One sorted list per gate a dense release names in its limitations, empty
    when the gate stood on none or the report lacks it; dormant entries are
    left out, as the release assembler leaves them out. The full gate report
    does not ship, so the release contract holds the coverage's names and
    the manifest's limitations to this record (microcosm#1301).
    """
    from microcosm.data.contract import _UK_DENSE_SIGNED_EXCLUSION_GATES

    record: dict[str, list[str]] = {}
    for gate_id in _UK_DENSE_SIGNED_EXCLUSION_GATES:
        row = gate_rows.get(gate_id)
        details = row.get("details") if isinstance(row, Mapping) else None
        details = details if isinstance(details, Mapping) else {}
        excluded = details.get("reviewed_exclusions")
        dormant = set(map(str, details.get("dormant_exclusions") or ()))
        record[gate_id] = (
            sorted(set(map(str, excluded)) - dormant)
            if isinstance(excluded, Mapping)
            else []
        )
    return record


def _fit_rows(target_rows: pd.DataFrame, materialization: Mapping[str, str]):
    """Split the terminal target diagnostics into local and national rows."""
    kinds = target_rows["name"].map(materialization)
    if kinds.isna().any():
        raise ValueError(
            "Terminal target diagnostics name targets the ordered problem lacks."
        )
    national = target_rows[kinds == _NATIONAL_MATERIALIZATION].reset_index(drop=True)
    local = target_rows[kinds != _NATIONAL_MATERIALIZATION].reset_index(drop=True)
    return local, national


def rowwise_candidate_manifest_from_graph(
    final_manifest,
    store,
    *,
    args,
    posture,
    pins: Mapping[str, Mapping[str, object]],
    terminal_files: Mapping[str, Mapping[str, object]],
    frame: Frame,
    outputs: Mapping[str, Mapping[str, object] | None],
    source_year: int,
    inputs: Mapping[str, Mapping[str, object]],
    ladder_provenance: Mapping[str, object],
    code: Mapping[str, object],
    runtime: Mapping[str, str],
    created_at: str,
    local_gate_report_absence: str | None = None,
) -> dict:
    """Project the schema-4 rowwise candidate manifest from stored artifacts.

    ``frame`` is the exported population, ``outputs`` the published file
    records (``path``/``sha256``/``bytes``) keyed as the rowwise tool keys
    them, ``inputs`` the ``dataset``/``ladder`` artifact records with their
    ``pin_verified`` flags and ``code``/``runtime`` the git and package pins.
    Every numerical fact comes from a graph artifact named in ``graph``.
    """
    from microcosm.calibrate.artifacts import decode_problem

    from ..country_spec import load_country_spec
    from ..gate_battery import part_manifest
    from .battery_bindings import uk_area_support_below_floor
    from .diagnostics import uk_fit_by_family, uk_support_limited_misses
    from .geographic_expand import GEOGRAPHIC_EXPAND_STAGE_NAME
    from .graph_targets import registry_from_payload
    from .national_sampling import UK_SAMPLE_RUNG_TOKENS
    from .rowwise_cli import (
        gate_failures_by_criticality,
        local_vintage_census,
        release_verdict,
        rowwise_parameters,
        size_doctrine_drift,
    )

    nodes = final_manifest.nodes
    problem = decode_problem(
        _graph_payload(final_manifest, store, "uk.full.problem", "problem")
    )
    bindings = dict(problem.bindings)
    surface = json.loads(
        _graph_payload(final_manifest, store, "uk.full.target_compilation", "surface")
    )
    gate_document = json.loads(
        _graph_payload(final_manifest, store, "uk.full.gates.calibrated", "gate_report")
    )
    diagnostics = json.loads(
        _graph_payload(
            final_manifest, store, "uk.full.gates.calibrated", "calibration_diagnostics"
        )
    )
    target_rows = pd.read_csv(
        io.BytesIO(
            _graph_payload(
                final_manifest,
                store,
                "uk.full.gates.calibrated",
                "target_diagnostics_csv",
            )
        )
    )
    support = pd.read_csv(
        io.BytesIO(
            _graph_payload(
                final_manifest, store, "uk.full.gates.calibrated", "area_support_csv"
            )
        )
    )
    # The gate node writes each area's floor flag (microcosm#1278); a table
    # without one is flagged here under the same floors.
    if "support_below_floor" not in support.columns:
        support["support_below_floor"] = uk_area_support_below_floor(support)
    support["support_below_floor"] = support["support_below_floor"].astype(bool)
    holdout = json.loads(
        _graph_payload(final_manifest, store, "uk.full.holdout", "holdout")
    )
    size_receipt = _optional_graph_json(
        final_manifest, store, "uk.full.size_refit", "size"
    )
    spine_provenance = (
        _optional_graph_json(
            final_manifest, store, "uk.full.spine_checkpoint", "spine_provenance"
        )
        or {}
    )
    # The request's bindings travel in the export descriptor: the spine the
    # build binds (its clone count, its sampling and its release posture) and
    # the spine's geography binding (assignment, identity column, definition
    # digest, support pins, stream, register and clone count), since the
    # dense line takes its pool, sampling and areas from the spine
    # (microcosm#931). The ladder gate is the descriptor's own geography
    # integrity check, on the calibrated release frame.
    export_descriptor = (
        _optional_graph_json(
            final_manifest, store, "uk.full.export.prepare", "export_descriptor"
        )
        or {}
    )
    request_bindings = dict(export_descriptor.get("bindings") or {})
    geography_binding = dict(request_bindings.get("geography") or {})
    spine_binding = dict(request_bindings.get("spine") or {})
    if not isinstance(spine_binding.get("sampling"), Mapping):
        raise ValueError(
            "The export descriptor's request binds no spine sampling: the dense "
            "line's rung is its spine's (microcosm#931)."
        )
    sampling = dict(spine_binding["sampling"])
    spine_fraction = float(sampling["fraction"])
    ladder_gate = {
        **dict(export_descriptor.get("geography_integrity") or {}),
        "phase": "post_calibration",
    }
    enforcement = dict(gate_document["enforcement"])
    gate_rows = _gate_rows(gate_document)
    # An entry whose run condition is false (the local fit entries of a build
    # without local targets) is neither failing nor in the local scope.
    local_scope = {
        entry.id: gate_rows[entry.id]
        for entry in part_manifest(load_country_spec("uk").gates, "local").gates
        if entry.id in gate_rows
        and gate_rows[entry.id].get("status") != _NOT_APPLICABLE
    }
    blocking_lines, diagnostic_lines = gate_failures_by_criticality(
        {"gates": gate_rows}
    )
    enforced = set(enforcement["enforced_blocking"])
    unenforced = set(enforcement["unenforced_release_failures"])
    blocking_failures = [
        line for line in blocking_lines if line[1:].split("]")[0] in enforced
    ]
    unenforced_failures = [
        line for line in blocking_lines if line[1:].split("]")[0] in unenforced
    ]
    representation = dict(bindings.get("measure_resolution", {})).get(
        "engine_population_representation"
    )
    size_drift = size_doctrine_drift(args)
    releasable, release_posture = release_verdict(
        sample_fraction=spine_fraction,
        engine_blocks=args.engine_blocks,
        release_blocking_gates_passed=bool(
            enforcement["release_blocking_gates_passed"]
        ),
        engine_population_exact=bool(
            isinstance(representation, Mapping) and representation.get("exact")
        ),
    )
    materialization = {
        str(problem.problem.targets[index].row_name): str(row.get("materialization"))
        for index, row in enumerate(problem.target_metadata)
    }
    ladder_rows = sum(
        1
        for name, kind in materialization.items()
        if kind != _NATIONAL_MATERIALIZATION and name.startswith(_LADDER_TARGET_PREFIX)
    )
    national_rows = sum(
        1 for kind in materialization.values() if kind == _NATIONAL_MATERIALIZATION
    )
    local_rows = len(materialization) - ladder_rows - national_rows
    local_fit, national_fit = _fit_rows(target_rows, materialization)
    abs_errors = target_rows["abs_relative_error"].to_numpy(dtype=np.float64)
    if not np.isfinite(abs_errors).all():
        raise ValueError("A target row has a non-finite relative error.")
    support_by_grain = {
        ("la" if grain == "local_authority" else str(grain)): rows.reset_index(
            drop=True
        )
        for grain, rows in support.groupby("geography_level", sort=True)
    }
    household_weights = np.asarray(
        frame.weights_for("household").values, dtype=np.float64
    )
    design = pd.Series(
        np.asarray(problem.problem.initial_weights.values, dtype=np.float64),
        index=pd.Index(list(problem.entity_ids)),
    )
    exported_ids = frame.table("household")["household_id"].tolist()
    design_weights = design.reindex(exported_ids).to_numpy(dtype=np.float64)
    if np.isnan(design_weights).any():
        raise ValueError("Exported households are not a subset of the ordered pool.")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_vs_design = float(np.nanmax(np.divide(household_weights, design_weights)))
    calibration_record = frame.mass_log[-1]
    if "calibration" not in str(calibration_record.reason):
        raise ValueError(
            "exported frame's latest mass record is not the calibration record: "
            f"{calibration_record.reason!r}."
        )
    old_total = float(calibration_record.old_total)
    new_total = float(calibration_record.new_total)
    area_gate = gate_rows.get("uk_local_area_support", {})
    area_details = (
        area_gate.get("details", {}) if isinstance(area_gate, Mapping) else {}
    )
    past_cap = diagnostics.get("past_cap_census") or {}
    weight_kind = uk_household_weight_kind(frame).value
    graph_keys = {
        node_id: dict(receipt.opaque_artifacts)
        for node_id, receipt in nodes.items()
        if node_id
        in {
            "uk.full.problem",
            "uk.full.target_compilation",
            "uk.full.target_selection",
            "uk.full.gates.calibrated",
            "uk.full.holdout",
            "uk.full.package",
            "uk.full.export.prepare",
            "uk.full.size_refit",
            "uk.full.spine_checkpoint",
        }
    }
    return {
        "schema_version": 4,
        "build_kind": "uk_rowwise_calibrated_candidate",
        "release_role": posture.role,
        "release_id": posture.release_id,
        "candidate_scope": "adjudicated_partial",
        "created_at": created_at,
        "git_commit": code.get("git_commit"),
        "git_dirty": code.get("git_dirty"),
        "bound_target_families": list(bindings.get("bound_families", ())),
        "binding_adjudications": dict(bindings.get("binding_adjudications", {})),
        "cross_grain": dict(bindings.get("cross_geography", {})),
        "ladder_assignment_provenance": dict(ladder_provenance),
        # microcosm#1114: the area-code columns the artifact carries and the
        # code frames behind them, from the export descriptor.
        "area_codes": dict(
            (
                _optional_graph_json(
                    final_manifest, store, "uk.full.export.prepare", "export_descriptor"
                )
                or {}
            ).get("area_codes", {"columns": {}, "frames": {}})
        ),
        "household_dispersion": dict(surface.get("household_dispersion", {})),
        "parameters": rowwise_parameters(args, source_year=source_year),
        "inputs": {
            "dataset": dict(inputs["dataset"]),
            "ladder": dict(inputs["ladder"]),
        },
        "identity": {
            "spine": {
                **dict(inputs["dataset"]),
                "spine_provenance": dict(spine_provenance),
            },
            "ladder": {
                **dict(inputs["ladder"]),
                "layer_vintages": dict(ladder_provenance),
                "matches_local_area_crosswalk_pin": True,
            },
            "targets": dict(surface["source_validation"]["targets"]),
            "code": dict(code),
            "runtime": dict(runtime),
            "sampling": dict(sampling),
            "survey_year": int(source_year),
            "calibration_year": int(surface["calibration_year"]),
        },
        "sampling": dict(sampling),
        "rung_surface": {
            **dict(bindings.get("rung_surface", {})),
            "rung": UK_SAMPLE_RUNG_TOKENS[spine_fraction],
            "fraction": spine_fraction,
            "unreachable_check": "completed",
        },
        "outputs": {
            key: None if value is None else dict(value)
            for key, value in outputs.items()
        },
        # A filtered build that drops the local fit claim writes no local
        # gate report (``outputs.local_gate_report`` is null); this says why.
        **(
            {}
            if local_gate_report_absence is None
            else {"local_gate_report_absence": local_gate_report_absence}
        ),
        "geography": {
            "constituencies_assigned": int(
                support.loc[
                    support["geography_level"] == "constituency", "area_code"
                ].nunique()
            ),
            "local_authorities_assigned": int(
                support.loc[
                    support["geography_level"] == "local_authority", "area_code"
                ].nunique()
            ),
            "missing_geography_rows": 0,
            "ladder_gate": dict(ladder_gate),
            "assignment": geography_binding,
        },
        "gate": dict(ladder_gate),
        "weights": {
            "household_weight_kind": weight_kind,
            # The household weights' kind at each step, in the graph's order
            # (microcosm#931): the spine samples its FRS root below f100 and
            # makes its geographic clones on the survey's design weights,
            # before its SPI support channel makes them importance weights;
            # the dense line stages the bound spine with those and calibrates.
            "household_weight_kind_chain": [
                *(
                    []
                    if spine_fraction == 1.0
                    else [{"stage": "sample", "kind": WeightKind.DESIGN.value}]
                ),
                {
                    "stage": GEOGRAPHIC_EXPAND_STAGE_NAME,
                    "kind": WeightKind.DESIGN.value,
                },
                {"stage": "staging", "kind": WeightKind.IMPORTANCE.value},
                {"stage": "rowwise_calibration", "kind": weight_kind},
            ],
            "mass_log_records_before_calibration": len(frame.mass_log) - 1,
            "mass_log_records": len(frame.mass_log),
            "calibration_mass_change": {
                "entity": str(calibration_record.entity),
                "old_total": old_total,
                "new_total": new_total,
                "relative_shift": (new_total - old_total) / old_total,
                "declared_factor": calibration_record.declared_factor,
                "reason": str(calibration_record.reason),
            },
            "abs_delta": abs(new_total - old_total),
            "declared_stretch_bound": float(posture.doctrine.max_weight_ratio),
            "stretch_reference": "pool_design"
            if size_receipt is None
            else "normalized_horvitz_thompson_w_over_q",
            "realized_max_weight_ratio_vs_stretch_reference": (
                ratio_vs_design
                if size_receipt is None
                else float(diagnostics["realized_max_weight_ratio"])
            ),
            "realized_max_weight_ratio_vs_design": ratio_vs_design,
        },
        "solve": {
            "n_targets": int(len(materialization)),
            "n_targets_by_kind": {
                "local": int(local_rows),
                "ladder": int(ladder_rows),
                "national": int(national_rows),
            },
            "n_households": int(frame.n("household")),
            "pool_households": int(len(problem.entity_ids)),
            "dataset_size": None if size_receipt is None else dict(size_receipt),
            "initial_loss": diagnostics["initial_loss"],
            "final_loss": diagnostics["final_loss"],
            "max_abs_relative_error": float(abs_errors.max())
            if len(abs_errors)
            else None,
            "median_abs_relative_error": float(np.median(abs_errors))
            if len(abs_errors)
            else None,
            "n_nonzero": int(diagnostics["n_nonzero"]),
            "past_cap": {
                "n_targets": past_cap.get("n_targets"),
                "past_at_init": past_cap.get("initial_past_cap"),
                "past_at_final": past_cap.get("final_past_cap"),
                "escaped": past_cap.get("escaped"),
                "frozen": past_cap.get("frozen"),
                "pushed_out": past_cap.get("pushed_out"),
            },
            "loss_shape": "capped_relative_error",
            "target_weight_rule": args.target_weight_rule,
            "target_weight_rule_override": (
                {}
                if args.target_weight_rule == posture.target_weight_rule
                else {
                    "target_weight_rule": {
                        "default": posture.target_weight_rule,
                        "effective": args.target_weight_rule,
                    }
                }
            ),
            **(
                {}
                if "target_loss_weight_receipt" not in bindings
                else {
                    "target_loss_weight_receipt": dict(
                        bindings["target_loss_weight_receipt"]
                    )
                }
            ),
            "measure_resolution": dict(bindings.get("measure_resolution", {})),
            "cross_grain": dict(bindings.get("cross_geography", {})),
            "binding_adjudications": dict(bindings.get("binding_adjudications", {})),
            "area_support_exclusions": {
                "resource": "local_area_support_exclusions.json",
                "entries_stood_on": sorted(area_details.get("reviewed_exclusions", {})),
                "stale": list(area_details.get("stale_exclusions", [])),
                "unknown": list(area_details.get("unknown_exclusions", [])),
            },
        },
        "diagnostics": {
            "schema_version": diagnostics["schema_version"],
            "target_registry": diagnostics.get("target_registry"),
            "weakest_families": diagnostics["uk_diagnostics"].get("weakest_families"),
            "weakest_areas_by_fit": diagnostics["uk_diagnostics"].get(
                "weakest_areas_by_fit"
            ),
            "rotated_holdout": diagnostics["uk_diagnostics"].get("rotated_holdout"),
        },
        # The counts and the minima: María's ruling of 2026-10-26 dropped the
        # withholding of per-area support figures (microcosm#1301).
        "support": {
            "areas_checked": int(len(support)),
            "areas_below_floor": int(support["support_below_floor"].sum()),
            "min_assigned_households": int(support["assigned_households"].min()),
            "min_nonzero_households": int(support["nonzero_households"].min()),
            "min_effective_sample_size": float(support["effective_sample_size"].min()),
            "by_geography_level": {
                str(level): {
                    "areas_checked": int(len(rows)),
                    "areas_below_floor": int(rows["support_below_floor"].sum()),
                    "min_assigned_households": int(rows["assigned_households"].min()),
                    "min_nonzero_households": int(rows["nonzero_households"].min()),
                    "min_effective_sample_size": float(
                        rows["effective_sample_size"].min()
                    ),
                    "min_nonzero_source_households": int(
                        rows["nonzero_source_households"].min()
                    ),
                }
                for level, rows in support.groupby("geography_level", sort=True)
            },
        },
        "fit": {
            "local_by_family": uk_fit_by_family(local_fit),
            "national_by_family": uk_fit_by_family(national_fit),
            "weakest_families": sorted(
                [*uk_fit_by_family(local_fit), *uk_fit_by_family(national_fit)],
                key=lambda row: (
                    -float(row["worst_abs_relative_error"]),
                    row["family"],
                ),
            )[:10],
            "weakest_areas_by_fit": dict(
                diagnostics["uk_diagnostics"].get("weakest_areas_by_fit") or {}
            ),
            "support_limited_misses": dict(
                uk_support_limited_misses(
                    local_fit, support_by_grain, max_abs_relative_error=0.25
                )
                if len(local_fit)
                else {}
            ),
            "rotated_holdout": dict(holdout),
        },
        "vintages": local_vintage_census(
            registry_from_payload(surface["local_registry"])
        ),
        "failing_gate_ids": sorted(
            gate_id
            for gate_id, payload in gate_rows.items()
            if not isinstance(payload, Mapping)
            or payload.get("status") not in ("passed", _NOT_APPLICABLE)
        ),
        # microcosm#1124 (2026-10-13): a sized build is releasable only at the
        # local size doctrine; no matched-size certification is required.
        "releasable": bool(releasable and not size_drift),
        "release_posture": {
            **release_posture,
            **(
                {}
                if args.dataset_households is None
                else {
                    "size_certification_present": False,
                    "size_doctrine": not size_drift,
                }
            ),
        },
        "census_household_uprating": dict(
            surface.get("census_household_uprating")
            or {"applied": False, "reason": "no cross-grain receipt"}
        ),
        "measure_exclusions": {
            str(name): dict(record)
            for name, record in sorted(
                (surface.get("measure_exclusions") or {}).items()
            )
        },
        "reviewed_exclusions_stood_on": _reviewed_exclusions_stood_on(gate_rows),
        "blocked_at_f100": bool(blocking_failures),
        "blocking_failures": blocking_failures,
        "diagnostic_failures": diagnostic_lines,
        "release_gate_failures_not_enforced": unenforced_failures,
        "local_gate_scope": sorted(local_scope),
        "graph": {
            "artifacts": graph_keys,
            "terminal_files": {
                key: dict(value) for key, value in terminal_files.items()
            },
            "enforcement": enforcement,
            "epoch_rows": "dense_solve,size_search,size_refit",
        },
    }
