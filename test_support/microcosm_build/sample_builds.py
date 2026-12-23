"""Small stand-ins for a finished ``route_a.sh --sample`` run, for the
before-and-after comparison tests.

A side's root holds what one sample run leaves: ``ROUTE_A_SAMPLED.json``
naming the build directory, the run's own ``before_after_side.json`` (the
record ``tools/run_us_before_after.py`` writes), and under
``route-a/sample-<commit>/release-out/<release ID>/`` a build laid out as
``tools/build_us_fiscal_refresh_release.py`` lays it out:
``build_record.json`` at the top; in ``artifacts/`` the H5 (a household
table in PyTables' table format, a person table in its fixed format, and a
tax unit table whose nullable Boolean column holds a missing value, which
the frame writer stores in fixed format with ``pd.NA``) and the calibration
archive with the release's arrays (``target_names`` an object array); in
``build/`` ``calibration_diagnostics.json``, a check's evidence file, and,
for a build that failed its release checks only, the final household
weights with their IDs and their metadata, which names the target-frame
identity; and in ``gate_battery_shadow/`` the two records of
the release checks evaluated a second way, as builds made before the gate
battery decided the release's checks (microcosm#1585 item 11) left them: a
report holding the release ID, and a comparison record holding the report
file's SHA-256. Each side differs from another side in its folder,
commit, release ID, times and file digests; a test changes the data it
checks.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.frame.materialize import put_frame_table

DATASET_FILENAME = "microcosm_us_2024.h5"
CALIBRATION_FILENAME = "microcosm_us_2024_calibration.npz"
#: Each file's path in the build folder, as the release writes it.
DATASET_PATH = f"artifacts/{DATASET_FILENAME}"
CALIBRATION_PATH = f"artifacts/{CALIBRATION_FILENAME}"
DIAGNOSTICS_PATH = "build/calibration_diagnostics.json"
EVIDENCE_PATH = "build/us_ssi_take_up.json"
FINAL_WEIGHTS_PATH = "build/final_household_weights.npy"
FINAL_WEIGHT_IDS_PATH = "build/final_household_weight_ids.npy"
FINAL_WEIGHTS_METADATA_PATH = "build/final_household_weights.json"
SHADOW_REPORT_PATH = "gate_battery_shadow/us_national.gate_battery_shadow_report.json"
SHADOW_COMPARISON_PATH = (
    "gate_battery_shadow/us_national.gate_battery_shadow_comparison.json"
)
SIDE_RECORD_FILENAME = "before_after_side.json"
SAMPLED_RECORD_FILENAME = "ROUTE_A_SAMPLED.json"

#: The sample both sides read unless a test says otherwise.
SAMPLE_SHA256 = "5" * 64
SAMPLED_BASE_SHA256 = "b" * 64


def default_households() -> dict[str, list[Any]]:
    return {
        "household_id": [101, 102, 103, 104],
        "household_weight": [1250.5, 980.25, 0.0, 2010.0],
        "employment_income": [1234.5, 52000.0, 0.0, 18000.5],
        "state_fips": [6, 36, 48, 6],
        "is_renting": [True, False, False, True],
    }


def default_persons() -> dict[str, list[Any]]:
    return {
        "person_id": [1, 2, 3, 4, 5, 6],
        "person_household_id": [101, 101, 102, 103, 104, 104],
        "age": [34, 36, 51, 80, 22, 19],
        "wage_income": [500.0, 500.25, 52000.0, 0.0, 9000.0, 9000.5],
        "occupation_label": ["a", "b", "c", "d", "e", "f"],
    }


def default_tax_units() -> dict[str, list[Any]]:
    """``is_filer`` is a nullable Boolean column with a missing value."""

    return {
        "tax_unit_id": [201, 202, 203],
        "is_filer": [True, None, False],
        "filer_count": [1, 0, 2],
    }


def default_targets() -> list[dict[str, Any]]:
    return [
        {
            "name": f"irs_soi/amount_{index}@2024",
            "target_name": f"irs_soi/amount_{index}",
            "period": 2024,
            "entity": "household",
            "target": 1000.0 * (index + 1),
            "compiled_target": 1000.0 * (index + 1),
            "initial_estimate": 900.0 * (index + 1),
            "final_estimate": 995.5 * (index + 1),
            "relative_error": -0.0045,
        }
        for index in range(3)
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_h5(
    path: Path,
    *,
    households: Mapping[str, list[Any]],
    persons: Mapping[str, list[Any]],
    tax_units: Mapping[str, list[Any]],
    root_attributes: Mapping[str, str],
    tables_in_reverse_order: bool,
) -> None:
    tax_unit_frame = pd.DataFrame(tax_units)
    tax_unit_frame["is_filer"] = tax_unit_frame["is_filer"].astype("boolean")
    writes: list[Callable[[pd.HDFStore], None]] = [
        lambda store: store.put(
            "household", pd.DataFrame(households), format="table", data_columns=True
        ),
        lambda store: store.put("person", pd.DataFrame(persons), format="fixed"),
        lambda store: put_frame_table(
            store,
            "tax_unit",
            tax_unit_frame,
            preferred_format="table",
            data_columns=True,
        ),
        lambda store: store.put("_time_period", pd.Series([2024]), format="table"),
    ]
    if tables_in_reverse_order:
        writes.reverse()
    with pd.HDFStore(path, mode="w") as store:
        for write in writes:
            write(store)
        root = store.get_node("/")._v_attrs
        for name, value in root_attributes.items():
            root[name] = value


def write_sample_side(
    root: Path,
    *,
    commit: str,
    built_at: str = "2026-12-01T10:00:00+00:00",
    threads: int = 4,
    operating_system: str = "Darwin",
    architecture: str = "arm64",
    cpu_model: str = "Apple M3 Pro",
    side_record: bool = True,
    sample_sha256: str = SAMPLE_SHA256,
    sample_h5: str = "/fixture/before/route-a/sample-x/sample/base.h5",
    households: Mapping[str, list[Any]] | None = None,
    persons: Mapping[str, list[Any]] | None = None,
    tax_units: Mapping[str, list[Any]] | None = None,
    weights: list[float] | None = None,
    targets: list[dict[str, Any]] | None = None,
    root_attributes: Mapping[str, str] | None = None,
    tables_in_reverse_order: bool = False,
    worktree: Path | None = None,
    package_versions: Mapping[str, str] | None = None,
    build_record_changes: Callable[[dict[str, Any]], None] | None = None,
    diagnostics_changes: Callable[[dict[str, Any]], None] | None = None,
    evidence_changes: Callable[[dict[str, Any]], None] | None = None,
    weights_metadata_changes: Callable[[dict[str, Any]], None] | None = None,
    shadow_report_changes: Callable[[dict[str, Any]], None] | None = None,
    shadow_comparison_changes: Callable[[dict[str, Any], Path], None] | None = None,
    extra_files: Mapping[str, str] | None = None,
    release_gates_failed: bool = False,
) -> Path:
    """Write a finished sample run under ``root`` and return its build directory.

    The ``*_changes`` callables edit the JSON payload before it is written;
    ``shadow_comparison_changes`` is also given the build directory, whose
    other files are written by then.
    ``tables_in_reverse_order`` writes the same H5 tables in the other order,
    which places them elsewhere in the file: other bytes, same datasets.
    """

    root.mkdir(parents=True, exist_ok=True)
    stamp = built_at[:19].replace("-", "").replace(":", "") + "Z"
    release_id = f"populace-us-2024-{SAMPLED_BASE_SHA256[:7]}-{commit[:12]}-{stamp}"
    run = root / "route-a" / f"sample-{commit[:12]}"
    build_dir = run / "release-out" / release_id
    artifacts = build_dir / "artifacts"
    build_files = build_dir / "build"
    artifacts.mkdir(parents=True, exist_ok=True)
    build_files.mkdir(parents=True, exist_ok=True)
    worktree = (
        worktree or root.parent / "worktrees" / f"microcosm-route-a-{commit[:12]}"
    )

    dataset = artifacts / DATASET_FILENAME
    _write_h5(
        dataset,
        households=households or default_households(),
        persons=persons or default_persons(),
        tax_units=tax_units or default_tax_units(),
        root_attributes=root_attributes
        or {"populace_congressional_district_vintage_target": "cd119"},
        tables_in_reverse_order=tables_in_reverse_order,
    )
    household_ids = np.asarray(
        (households or default_households())["household_id"], dtype=np.int64
    )
    initial_weights = np.asarray(
        (households or default_households())["household_weight"], dtype=np.float64
    )
    final_weights = np.asarray(weights or initial_weights, dtype=np.float64)
    if release_gates_failed:
        # The release keeps these only for a build that failed its checks.
        np.save(build_dir / FINAL_WEIGHTS_PATH, final_weights)
        np.save(build_dir / FINAL_WEIGHT_IDS_PATH, household_ids)
        # As _write_final_household_weight_evidence writes it.
        weights_metadata: dict[str, Any] = {
            "artifact_kind": "populace_final_household_weight_evidence",
            "schema_version": 1,
            "measurement_phase": "release_final",
            "entity": "household",
            "weight_kind": "calibrated",
            "identity": {
                "schema_version": 2,
                "materializer_version": 13,
                "kind": "us_fiscal_refresh_target_frame",
                "country": "us",
                "base_dataset_sha256": sample_sha256,
                "staged_frame_sha256": "a" * 64,
                "weeks_unemployed_source_sha256": "e" * 64,
                "policyengine_us_version": "2.145.3",
                "seed": 0,
                "target_period": 2024,
                "target_registry_version": "us-registry-2026.11",
                "ssi_take_up_assignment_sha256": "d" * 64,
                "selection_identities_sha256": None,
                "congressional_district_vintage_crosswalk_sha256": "c" * 64,
                "ssi_take_up_prior_weight_basis_sha256": None,
            },
            "values": {
                "file": Path(FINAL_WEIGHTS_PATH).name,
                "dtype": "float64",
                "shape": [len(final_weights)],
                "sha256": _sha256(build_dir / FINAL_WEIGHTS_PATH),
            },
            "household_ids": {
                "file": Path(FINAL_WEIGHT_IDS_PATH).name,
                "dtype": "int64",
                "shape": [len(household_ids)],
                "sha256": _sha256(build_dir / FINAL_WEIGHT_IDS_PATH),
                "ordering_sha256": hashlib.sha256(household_ids.tobytes()).hexdigest(),
            },
            "summary": {
                "n_households": len(final_weights),
                "household_weight_sum": float(final_weights.sum()),
            },
        }
        if weights_metadata_changes is not None:
            weights_metadata_changes(weights_metadata)
        (build_dir / FINAL_WEIGHTS_METADATA_PATH).write_text(
            json.dumps(weights_metadata, indent=2)
        )

    target_rows = targets if targets is not None else default_targets()
    # The arrays the release's _write_npz stores.
    np.savez_compressed(
        build_dir / CALIBRATION_PATH,
        household_weight=final_weights,
        initial_household_weight=initial_weights,
        target_names=np.asarray([row["name"] for row in target_rows], dtype=object),
        target_values=np.asarray([row["target"] for row in target_rows]),
        initial_estimates=np.asarray([row["initial_estimate"] for row in target_rows]),
        final_estimates=np.asarray([row["final_estimate"] for row in target_rows]),
        relative_errors=np.asarray([row["relative_error"] for row in target_rows]),
        registry_version=np.asarray("us-registry-2026.11"),
    )
    diagnostics: dict[str, Any] = {
        "schema_version": 9,
        "generated_at": built_at,
        "target_surface": {
            "sha256": hashlib.sha256(commit.encode()).hexdigest(),
            "names_sha256": "1" * 64,
            "values_sha256": "2" * 64,
            "n_targets": len(target_rows),
        },
        "build": {
            "base_dataset_sha256": sample_sha256,
            "target_compilation": {
                "dropped_target_names": [],
                "target_materialization_cache": {
                    "enabled": True,
                    "cache_dir": str(run / "release-checkpoints" / "cache"),
                    "hits": 0,
                    "misses": 2,
                    "entries": [{"identity_sha256": commit * 2}],
                },
                "target_frame_checkpoint": {
                    "path": str(run / "release-checkpoints" / "frame.h5"),
                    "identity_sha256": commit[::-1] * 2,
                },
                "target_frame_materializer_identity_sha256": commit * 2,
                "congressional_district_vintage_crosswalk": {
                    "path": str(worktree / "packages" / "crosswalk.csv"),
                    "sha256": "c" * 64,
                },
                "materialization_seconds": 12.5,
            },
            "target_loss_cap": 1.0,
        },
        "targets": target_rows,
    }
    if diagnostics_changes is not None:
        diagnostics_changes(diagnostics)
    (build_dir / DIAGNOSTICS_PATH).write_text(json.dumps(diagnostics, indent=1))

    evidence: dict[str, Any] = {
        "passed": True,
        "failures": [],
        "take_up_rate": 0.8125,
        "evaluated_at": {"run_id": f"run-{commit[:8]}", "elapsed_seconds": 3.25},
        "output": str(build_dir / EVIDENCE_PATH),
    }
    if evidence_changes is not None:
        evidence_changes(evidence)
    (build_dir / EVIDENCE_PATH).write_text(json.dumps(evidence, indent=1))

    # The release checks evaluated a second way, as an earlier comparison of
    # the release's verdicts with the shared checks' wrote them: the
    # comparison record holds the report file's digest.
    shadow_report: dict[str, Any] = {
        "schema_version": 1,
        "release_id": release_id,
        "entries": [
            {"id": "us_ssi_take_up", "passed": True},
            {"id": "qrf_tail_concentration", "passed": True},
        ],
        "attestation": {"release_id": release_id},
    }
    if shadow_report_changes is not None:
        shadow_report_changes(shadow_report)
    report_path = build_dir / SHADOW_REPORT_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(shadow_report, indent=1))
    shadow_comparison: dict[str, Any] = {
        "schema_version": 1,
        "release_id": release_id,
        "report_file": report_path.name,
        "report_sha256": _sha256(report_path),
        "verdict_difference": False,
    }
    if shadow_comparison_changes is not None:
        shadow_comparison_changes(shadow_comparison, build_dir)
    (build_dir / SHADOW_COMPARISON_PATH).write_text(
        json.dumps(shadow_comparison, indent=1)
    )

    for relative, text in (extra_files or {}).items():
        (build_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        (build_dir / relative).write_text(text)

    record: dict[str, Any] = {
        "schema_version": 3,
        "kind": "microcosm_us_national_build_record",
        "build": release_id,
        "code": {"repository": "PolicyEngine/microcosm", "git_commit": commit},
        "built_at": built_at,
        "runtime": dict(
            package_versions or {"policyengine-us": "2.145.3", "numpy": "2.4.6"}
        ),
        "layout": {
            "build_dir": "build",
            "artifact_root": "artifacts",
            "dataset_key": "microcosm_us_2024",
            "dataset_filename": DATASET_FILENAME,
            "calibration_key": "microcosm_us_2024_calibration",
            "calibration_filename": CALIBRATION_FILENAME,
        },
        "files": {
            "dataset": {"path": DATASET_PATH, "sha256": _sha256(dataset)},
            "calibration_weights": {
                "path": CALIBRATION_PATH,
                "sha256": _sha256(build_dir / CALIBRATION_PATH),
            },
            "calibration_diagnostics": {
                "path": DIAGNOSTICS_PATH,
                "sha256": _sha256(build_dir / DIAGNOSTICS_PATH),
            },
        },
        "settings": {"maximum_microsim_batch_size": 5000},
        "terminal_gate_failures": [],
        "n_households": len(household_ids),
        "in_sample_fit": [
            [row["name"], row["final_estimate"], row["target"]] for row in target_rows
        ],
        "post_export_scoring_plan": {
            "method": "household_batched_written_h5_v2",
            "maximum_batch_size": 2000,
            "n_households": len(household_ids),
            "n_batches": 1,
            "period_order": "ascending",
            "consumers": {},
        },
        "manifest": {
            "result": {"initial_loss": 2.0, "final_loss": 1.0},
            "target_surface": copy.deepcopy(diagnostics["target_surface"]),
            "calibration_runtime": {
                "torch": "2.9.1",
                "torch_num_threads": threads,
                "omp_num_threads": str(threads),
            },
            "diagnostics_outcome": {
                "status": "available",
                "schema_version": 9,
                "sha256": _sha256(build_dir / DIAGNOSTICS_PATH),
            },
        },
        "sample": {
            "receipt": str(Path(sample_h5).parent / "sample_receipt.json"),
            "sample_sha256": sample_sha256,
        },
        "timing": {"calibration_seconds": 81.0, "release_seconds": 300.0},
        "staging": {"run_id": release_id, "enabled": False},
        "staging_settings": {"enabled": False},
        "record_sha256": hashlib.sha256(release_id.encode()).hexdigest(),
    }
    if build_record_changes is not None:
        build_record_changes(record)
    (build_dir / "build_record.json").write_text(json.dumps(record, indent=1))

    sampled = {
        "state": "sampled",
        "build_commit": commit,
        "sampled_base_h5": "/fixture/base-out/base.h5",
        "sampled_base_sha256": SAMPLED_BASE_SHA256,
        "sample_fraction": 0.05,
        "sample_seed": 0,
        "sample_h5": sample_h5,
        "sample_sha256": sample_sha256,
        "sample_receipt": str(Path(sample_h5).parent / "sample_receipt.json"),
        "sample_receipt_sha256": "6" * 64,
        "release_id": release_id,
        "build_dir": str(build_dir),
        "build_record": str(build_dir / "build_record.json"),
        "release_gates_failed": release_gates_failed,
    }
    (root / SAMPLED_RECORD_FILENAME).write_text(json.dumps(sampled, indent=1))
    if side_record:
        (root / SIDE_RECORD_FILENAME).write_text(
            json.dumps(
                {
                    "kind": "microcosm_us_before_after_side",
                    "schema_version": 1,
                    "commit": commit,
                    "threads": threads,
                    "thread_environment": {"MICROCOSM_THREADS": str(threads)},
                    "host": {
                        "operating_system": operating_system,
                        "architecture": architecture,
                        "cpu_model": cpu_model,
                    },
                    "worktree": str(worktree),
                    "route_a_exit_code": 3 if release_gates_failed else 0,
                },
                indent=1,
            )
        )
    return build_dir
