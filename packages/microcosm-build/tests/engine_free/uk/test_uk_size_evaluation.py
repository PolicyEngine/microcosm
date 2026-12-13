"""Synthetic contract tests for UK dataset-size evaluation helpers."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.size_evaluation import (
    RowwiseRun,
    area_support_tables,
    dense_reference_deltas,
    footprint,
    frozen_vs_recomputed,
    gate_table,
    load_run,
    paired_targets,
    run_acceptance,
    summarize,
    weight_tables,
)

# The evaluation reads and writes PyTables-format H5 through pandas; the wheels
# lane's venv has no pytables, so these tests skip there like the other H5 tests.
pytest.importorskip("tables", exc_type=ModuleNotFoundError)

from microcosm.calibrate.solve import effective_sample_size


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clone_ids(ids, clones) -> np.ndarray:
    """``ids``' geographic clones as the spine's expansion mints them
    (microcosm#931): clone ``k`` of each id at ordinal ``k`` of the copy-id
    table's geographic_support field, one id per entry of ``clones``."""

    from microcosm.build.uk_runtime import copy_id_table

    ids = np.asarray(ids, dtype=np.int64)
    clones = np.asarray(clones, dtype=np.int64)
    minted = ids.copy()
    above = clones > 0
    minted[above] = copy_id_table.mint(ids[above], "geographic_support", clones[above])
    return minted


def _write_run_dir(
    tmp_path: Path,
    label: str,
    *,
    size_run: bool,
    red_rows: tuple[str, ...] = (),
    signed_rows: tuple[str, ...] = (),
) -> Path:
    """Write every documented run artifact as a small deterministic fixture."""

    run = tmp_path / label
    run.mkdir()
    reference = "reference" in label
    rows = [
        (
            "local/council-tax/E1",
            "constituency",
            "E1",
            "council_tax/band_c",
            "council_tax",
            100.0,
            0.40 if reference else 0.30,
        ),
        ("local/income/E1", "constituency", "E1", "income/pay", "income", 100.0, 0.05),
        (
            "local/employment/E2",
            "constituency",
            "E2",
            "employment/count",
            "employment",
            100.0,
            0.05 if reference else 0.10,
        ),
        (
            "local/age/E2",
            "constituency",
            "E2",
            "age/20_30",
            "age",
            100.0,
            0.03 if reference else 0.02,
        ),
        (
            "local/income/LA1",
            "local_authority",
            "LA1",
            "income/pay",
            "income",
            100.0,
            0.20,
        ),
        (
            "local/benefit/LA1",
            "local_authority",
            "LA1",
            "benefit/count",
            "benefit",
            100.0,
            0.02 if reference else 0.01,
        ),
        (
            "external:households/E1",
            "constituency",
            "E1",
            "households",
            "census_households",
            100.0,
            0.04 if reference else 0.05,
        ),
        (
            "external:households/E2",
            "constituency",
            "E2",
            "households",
            "census_households",
            100.0,
            0.10,
        ),
    ]
    national = [
        ("national/a", "national_a", 100.0, 0.10 if reference else 0.05),
        (
            "national/b",
            "national_b",
            100.0 if reference else 101.0,
            0.20 if reference else 0.30,
        ),
    ]
    diagnostics_rows = []
    targets = []
    for index, (
        target_name,
        area_type,
        area_code,
        metric,
        family,
        target,
        error,
    ) in enumerate(rows):
        estimate = target * (1 + error)
        diagnostics_rows.append(
            {
                "target_index": index,
                "area_type": area_type,
                "area_code": area_code,
                "area_index": index,
                "metric": metric,
                "metric_index": index,
                "value": target,
                "target_name": target_name,
                "family": family,
                "source_family": family,
                "source": "fixture",
                "period": 2025,
                "contract_target_id": f"contract-{index}",
                "target": target,
                "initial_estimate": target * 0.5,
                "final_estimate": estimate,
                "relative_error": error,
                "abs_relative_error": abs(error),
            }
        )
        targets.append(
            {
                "name": f"{target_name}@2025",
                "target_name": target_name,
                "period": 2025,
                "target": target,
                "initial_estimate": target * 0.5,
                "final_estimate": estimate,
                "relative_error": error,
                "target_loss_scale": target,
                "target_loss_weight": 1.0,
                "metadata": {
                    "area_type": area_type,
                    "area_code": area_code,
                    "metric": metric,
                    "family": family,
                    "contract_target_id": f"contract-{index}",
                },
            }
        )
    for offset, (name, family, target, error) in enumerate(national, start=len(rows)):
        estimate = target * (1 + error)
        targets.append(
            {
                "name": f"{name}@2025",
                "target_name": name,
                "period": 2025,
                "target": target,
                "initial_estimate": target * 0.5,
                "final_estimate": estimate,
                "relative_error": error,
                "target_loss_scale": target,
                "target_loss_weight": 1.0,
                "metadata": {
                    "family": family,
                    "contract_target_id": f"contract-{offset}",
                    "ledger_source": "fixture",
                },
            }
        )
    diagnostics = pd.DataFrame(diagnostics_rows)
    diagnostics_path = run / "solve_diagnostics.csv"
    diagnostics.to_csv(diagnostics_path, index=False)

    calibration = {
        "schema_version": 6,
        "targets": targets,
        "uk_diagnostics": {
            "weights": {"effective_sample_size": 5.0},
            "rotated_holdout": {
                "mean_holdout_loss": 0.1,
                "worst_holdout_loss": 0.2,
                "fold_losses": [0.1, 0.2],
                "n_folds": 2,
                "report_only": True,
            },
        },
    }
    calibration_path = run / "calibration_diagnostics.json"
    calibration_path.write_text(json.dumps(calibration), encoding="utf-8")

    support = pd.DataFrame(
        {
            "geography_level": ["constituency", "constituency", "local_authority"],
            "area_code": ["E1", "E2", "LA1"],
            "assigned_households": [40, 60, 70],
            "nonzero_households": [40, 60, 70],
            "nonzero_source_households": [40, 60, 40],
            "weight_sum": [100.0, 100.0, 100.0],
            "max_weight": [4.0, 4.0, 4.0],
            "effective_sample_size": [55.0, 45.0, 60.0],
            "support_below_floor": [True, True, True],
        }
    )
    support_path = run / "area_support_summary.csv"
    support.to_csv(support_path, index=False)

    gate_ids = (
        "uk_local_geography_ladder_post_calibration",
        "uk_local_area_support",
        "uk_local_target_fit",
        "uk_local_per_family_fit",
        "uk_local_weight_ratio",
        "uk_local_weight_ess",
    )
    gates = {}
    for gate_id in gate_ids:
        details = {}
        if gate_id == "uk_local_area_support":
            details = {
                "areas_checked": 3,
                "areas_failed": 3,
                "by_geography_level": {},
                "reviewed_exclusions": {"constituency/E1": {"reason": "fixture"}},
            }
        if gate_id == "uk_local_target_fit":
            details = {
                "failing_targets": {row: 0.4 for row in red_rows},
                "max_abs_relative_error": 0.4,
                "targets_checked": 8,
                "reviewed_exclusions": {
                    row: {"relative_error": 0.4, "reason": "fixture"}
                    for row in signed_rows
                },
            }
        gates[gate_id] = {
            "criticality": "diagnostic" if reference else "release_blocking",
            "details": details,
            "failures": ["fixture"] if details.get("failing_targets") else None,
            "gate": gate_id,
            "phase": "post_calibration",
            "reason": None,
            "status": "failed" if details.get("failing_targets") else "passed",
        }
    gate_report = {
        "gates": gates,
        "shippable": False,
        "posture": "diagnostic",
        "release_candidate": False,
        "policy_sha256": "a" * 64,
        "gates_manifest_sha256": "b" * 64,
    }
    gate_path = run / "microcosm_uk_2025_local.local_gates.json"
    gate_path.write_text(json.dumps(gate_report), encoding="utf-8")

    # Clone-first ids: each geographic clone's id holds its clone index at the
    # copy-id table's geographic_support field (microcosm#931).
    if size_run:
        household = pd.DataFrame(
            {
                "household_id": _clone_ids([1, 1, 1, 2, 2, 2], [0, 1, 2, 0, 1, 2]),
                "household_weight": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
                "clone_index": [0, 1, 2, 0, 1, 2],
            }
        )
    else:
        household = pd.DataFrame(
            {
                "household_id": _clone_ids([1, 1, 2], [0, 1, 0]),
                "household_weight": [5.0, 5.0, 5.0],
                "clone_index": [0, 1, 0],
            }
        )
    h5_path = run / "microcosm_uk_2025_local.h5"
    with pd.HDFStore(h5_path, mode="w") as store:
        store.put("household", household, format="table")

    dense_path = run / "dense_reference_diagnostics.csv"
    selection_path = run / "dataset_size_selection.csv"
    if size_run:
        dense_local = diagnostics.copy()
        dense_local.insert(
            0,
            "grain",
            np.where(
                dense_local["target_name"].str.startswith("external:"),
                "ladder",
                dense_local["area_type"],
            ),
        )
        dense_national = pd.DataFrame(
            [
                {
                    "grain": "national",
                    "name": f"{name}@2025",
                    "family": family,
                    "target": target,
                    "initial_estimate": target * 0.5,
                    "final_estimate": target * (1 + error / 2),
                    "relative_error": error / 2,
                    "abs_relative_error": abs(error / 2),
                }
                for name, family, target, error in national
            ]
        )
        pd.concat([dense_local, dense_national], ignore_index=True, sort=False).to_csv(
            dense_path, index=False
        )
        pd.DataFrame(
            {
                "pool_row_index": range(6),
                "household_id": household["household_id"],
                "clone_index": household["clone_index"],
                "design_weight": [1.0] * 6,
                "inclusion_probability": [0.5] * 6,
                "certainty": [True, False, False, True, False, False],
                "ht_baseline_weight": [2.0] * 6,
                "refit_weight": household["household_weight"],
            }
        ).to_csv(selection_path, index=False)

    (run / "run.log").write_text(
        "    11122.00 real     13204.25 user       179.23 sys\n"
        "         11103666176  maximum resident set size\n",
        encoding="utf-8",
    )
    registry_path = run / "scoring_registry_compiled.json"
    registry_path.write_text("{}\n", encoding="utf-8")

    output_paths = [
        diagnostics_path,
        calibration_path,
        support_path,
        gate_path,
        h5_path,
    ]
    if size_run:
        output_paths.extend([dense_path, selection_path])
    outputs = {
        path.stem: {
            "path": f"/old/machine/{path.name}",
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in output_paths
    }
    dense_summary = {
        "initial_loss": 0.03,
        "final_loss": 0.01,
        "n_nonzero": 6,
        "n_households": 6,
        "max_abs_relative_error": 0.20,
        "median_abs_relative_error": 0.04,
        "national_max_abs_relative_error": 0.15,
        "past_cap": {"past_at_final": 0},
        "weights": {"effective_sample_size": 6.0},
        "local_by_family": [],
        "national_by_family": [],
        "diagnostics_file": dense_path.name,
    }
    size_receipt = (
        {
            "method": "sampford_pps_fixed_size",
            "requested_households": 6,
            "realized_households": 6,
            "pool_households": 30,
            "seed": 2025,
            "protected_carriers": 2,
            "selection_receipt": {
                "k": 6,
                "pi_hi": 1.0,
                "seed": 2025,
                "certainty_count": 2,
                "boundary_pool_size": 4,
                "design": "sampford",
            },
            "selection_l0_lambda": 0.1,
            "selection_epochs": 10,
            "refit_epochs": 10,
            "pool_row_indices": list(range(6)),
            "inclusion_probabilities": [0.5] * 6,
            "refit_baseline": "normalized_horvitz_thompson",
            "stretch_reference": "normalized_horvitz_thompson_w_over_q",
            "dense_loss": 0.01,
            "compact_loss": 0.02,
            "max_target_scaled_change": 0.6,
            "certification": None,
            "dense_reference": dense_summary,
        }
        if size_run
        else None
    )
    manifest = {
        "git_commit": "fixture-commit",
        "identity": {"spine": {}, "ledger": {}, "runtime": {}},
        "parameters": {
            "n_clones": 15,
            "doctrine": {"clone_count": 15},
            "seed": 2025,
            "epochs": 10,
            "engine_blocks": 1,
            "sample_fraction": 1.0,
            "dataset_households": 6 if size_run else None,
            "selection_seed": 2025 if size_run else None,
        },
        "solve": {
            "n_targets": 10,
            "n_targets_by_kind": {"local": 6, "ladder": 2, "national": 2},
            "n_households": len(household),
            "pool_households": 30 if size_run else len(household),
            "initial_loss": 0.04,
            "final_loss": 0.02,
            "max_abs_relative_error": 0.30,
            "median_abs_relative_error": 0.08,
            "n_nonzero": len(household),
            "past_cap": {"past_at_final": 2},
            "measure_resolution": {
                "blocks": 1,
                "engine_version": "fixture",
                "mode": "fixture",
            },
            "dataset_size": size_receipt,
        },
        "weights": {
            "declared_stretch_bound": 100.0,
            "realized_max_weight_ratio_vs_design": 3.0 if size_run else 1.0,
            **(
                {"stretch_reference": "normalized_horvitz_thompson_w_over_q"}
                if size_run
                else {}
            ),
            "calibration_mass_change": {"old_total": 12.0, "new_total": 12.0},
        },
        "fit": {
            "local_by_family": [],
            "national_by_family": [],
            "rotated_holdout": calibration["uk_diagnostics"]["rotated_holdout"],
        },
        "releasable": False if size_run else True,
        **(
            {"release_posture": {"size_certification_present": False}}
            if size_run
            else {}
        ),
        "outputs": outputs,
    }
    (run / "rowwise_candidate_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return run


def test_load_run_shapes_and_grains(tmp_path: Path) -> None:
    size_path = _write_run_dir(tmp_path, "candidate", size_run=True)
    dense_path = _write_run_dir(tmp_path, "dense", size_run=False)

    size = load_run(size_path, label="candidate")
    dense = load_run(dense_path, label="dense")

    assert len(size.targets) == 10
    assert size.targets["grain"].value_counts().to_dict() == {
        "constituency": 4,
        "local_authority": 2,
        "ladder": 2,
        "national": 2,
    }
    assert len(size.local_diagnostics) == 8
    assert size.dense_reference_diagnostics is not None
    assert size.selection is not None
    assert dense.dense_reference_diagnostics is None
    assert dense.selection is None


def test_paired_targets_counts_red_mapping_and_changed_target(tmp_path: Path) -> None:
    run = load_run(
        _write_run_dir(tmp_path, "candidate", size_run=True), label="candidate"
    )
    reference = load_run(
        _write_run_dir(
            tmp_path,
            "reference",
            size_run=False,
            red_rows=("council_tax/E1/council_tax/band_c",),
        ),
        label="reference",
    )

    result = paired_targets(run, reference)

    assert result["n_common"] == 10
    assert result["n_only_run"] == result["n_only_reference"] == 0
    assert result["n_target_value_changed"] == 1
    assert (result["wins"], result["ties"], result["losses"]) == (4, 3, 3)
    assert result["reference_red_rows"]["n"] == 1
    assert result["reference_red_rows"]["rows"][0]["name"] == (
        "local/council-tax/E1@2025"
    )
    assert result["reference_red_rows"]["still_red"] == 1
    assert any(row["name"] == "national/b@2025" for row in result["new_red_rows"])


def test_paired_targets_keep_a_signed_cell_on_the_red_ledger(tmp_path: Path) -> None:
    # A reviewed exclusion lifts the fence, not the breach (microcosm#1301):
    # the reference's signed cell is still a red row the run must answer for.
    run = load_run(
        _write_run_dir(tmp_path, "candidate", size_run=True), label="candidate"
    )
    reference = load_run(
        _write_run_dir(
            tmp_path,
            "reference",
            size_run=False,
            signed_rows=("council_tax/E1/council_tax/band_c",),
        ),
        label="reference",
    )

    result = paired_targets(run, reference)

    assert result["reference_red_rows"]["n"] == 1
    assert result["reference_red_rows"]["rows"][0]["name"] == (
        "local/council-tax/E1@2025"
    )


def test_weight_tables_size_and_dense_spine_paths(tmp_path: Path) -> None:
    size = load_run(
        _write_run_dir(tmp_path, "candidate", size_run=True), label="candidate"
    )
    result = weight_tables(size)

    values = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    assert result["summary"]["effective_sample_size"] == pytest.approx(
        effective_sample_size(values)
    )
    assert result["distinct_source_households"] == 2
    assert result["source_household_basis"] == "geographic_support_parent"
    assert "source_id_multiplier" not in result
    assert result["stretch"]["vs_pool_design"]["max"] == pytest.approx(3.0)
    assert result["clones_per_source"]["by_clone_count"] == {"3": 2}
    skipped = load_run(size.path, label="candidate", skip_h5=True)
    assert weight_tables(skipped)["summary"]["effective_sample_size"] == pytest.approx(
        effective_sample_size(values)
    )

    dense = load_run(_write_run_dir(tmp_path, "dense", size_run=False), label="dense")
    # The clone-first spine's own rows and weights: the expansion gave each
    # clone its share, so the design weight is the spine row's, undivided by
    # the manifest's 15 clones (microcosm#931).
    spine = pd.DataFrame(
        {
            "household_id": _clone_ids([1, 1, 2, 3], [0, 1, 0, 0]),
            "household_weight": [5.0, 5.0, 5.0, 5.0],
        }
    )
    dense_result = weight_tables(dense, spine_weights=spine)
    assert dense_result["stretch"]["reference"] == "pool_design"
    assert dense_result["stretch"]["vs_pool_design"]["max"] == pytest.approx(1.0)
    dense.manifest["weights"]["realized_max_weight_ratio_vs_design"] = 2.0
    with pytest.raises(ValueError, match="does not match"):
        weight_tables(dense, spine_weights=spine)


# --- a dense dataset's ids are its clone-first spine's (microcosm#931) ----------
#
# The dense line builds on the clone-first spine as it stands, so a dense
# dataset's rows are spine rows: each geographic clone's id holds its clone
# index at the copy-id table's geographic_support field, and the decode back
# to the spine is the identity. The older dense layout, which offset clone c
# of a spine household by c times a multiplier, has no path here. Every id
# below is synthetic.


def _table_minted_spine_ids() -> np.ndarray:
    """Two FRS households, an SPI copy and a residential arm of a twin."""

    from microcosm.build.uk_runtime import copy_id_table

    twin = copy_id_table.mint([2], "cgt_incidence_clone", 1)
    return np.concatenate(
        [
            np.array([1, 2], dtype=np.int64),
            copy_id_table.mint([1], "spi_support_channel", 1),
            copy_id_table.mint(twin, "cgt_residential_split", 7),
        ]
    )


def _clone_first_spine(clones: int) -> tuple[np.ndarray, np.ndarray]:
    """The table-minted rows at ``clones`` geographic clones, clone by clone,
    with each row's clone index."""

    rows = _table_minted_spine_ids()
    clone_index = np.repeat(np.arange(clones, dtype=np.int64), len(rows))
    return _clone_ids(np.tile(rows, clones), clone_index), clone_index


def _with_households(path: Path, household: pd.DataFrame) -> Path:
    """The run at ``path`` with its local file's household table replaced."""

    with pd.HDFStore(path / "microcosm_uk_2025_local.h5", mode="w") as store:
        store.put("household", household, format="table")
    return path


def _dense_run(tmp_path: Path, household: pd.DataFrame) -> RowwiseRun:
    return load_run(
        _with_households(_write_run_dir(tmp_path, "dense", size_run=False), household),
        label="dense",
    )


def test_a_clone_first_dataset_decodes_by_the_identity_undivided_by_k(
    tmp_path: Path,
) -> None:
    """Each row's spine household is itself, read exactly above 2**62, and its
    design weight the spine row's own weight: the spine's expansion gave each
    clone its share, so nothing is divided by K (microcosm#931). Source
    support folds the geographic clones back to clone 0's id, copies apart."""

    clones = 3
    ids, clone_index = _clone_first_spine(clones)
    assert int(ids.max()) > 2**62
    rows = len(_table_minted_spine_ids())
    spine_weight = np.tile([10.0, 20.0, 30.0, 40.0], clones) / clones
    shipped = spine_weight * np.linspace(0.5, 2.0, len(ids))
    run = _dense_run(
        tmp_path,
        pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": shipped,
                "clone_index": clone_index,
            }
        ),
    )
    assert run.weights["household_id"].tolist() == ids.tolist()
    run.manifest["weights"]["realized_max_weight_ratio_vs_design"] = 2.0
    spine = pd.DataFrame({"household_id": ids, "household_weight": spine_weight})
    # The spine file lists its rows in another order; the lookup is by id.
    result = weight_tables(run, spine_weights=spine.iloc[::-1])
    assert result["source_household_basis"] == "geographic_support_parent"
    assert result["distinct_source_households"] == rows
    stretch = result["stretch"]["vs_pool_design"]
    assert stretch["max"] == pytest.approx(2.0)
    assert stretch["p50"] == pytest.approx(float(np.median(shipped / spine_weight)))
    # Divided by K (the run's 3, or the manifest's 15) the maximum would be
    # 6 or 30, not the recorded 2.
    assert run.manifest["parameters"]["n_clones"] == 15
    # Without the spine weights the same counts hold.
    assert weight_tables(run)["distinct_source_households"] == rows


def test_a_file_that_keeps_its_sources_counts_them_and_decodes_its_stretch(
    tmp_path: Path,
) -> None:
    ids, clone_index = _clone_first_spine(2)
    weights = np.full(len(ids), 7.0)
    run = _dense_run(
        tmp_path,
        pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": weights,
                "clone_index": clone_index,
                "source_household_id": np.tile(
                    np.array([1, 2, 1, 2], dtype=np.int64), 2
                ),
            }
        ),
    )
    spine = pd.DataFrame({"household_id": ids, "household_weight": weights})
    result = weight_tables(run, spine_weights=spine)
    assert result["source_household_basis"] == "source_household_id"
    assert result["distinct_source_households"] == 2
    assert result["stretch"]["vs_pool_design"]["max"] == pytest.approx(1.0)


def _the_layout_refusal(caught) -> None:
    """The fixed layout refusal: no figure at all, so no id, count or clone
    index, beside its issue number."""

    message = str(caught.value)
    assert message.startswith(
        "The dataset's household ids are not in the clone-first layout"
    )
    assert "'geographic_support'" in message
    assert "with the tools of the commit that built it" in message
    assert not any(char.isdigit() for char in message.replace("microcosm#931", ""))


@pytest.mark.parametrize("keeps_sources", [False, True])
def test_a_dataset_in_the_older_dense_layout_is_refused(
    tmp_path: Path, keeps_sources: bool
) -> None:
    """Clone c of a spine household at c times a multiplier holds no clone
    index at the geographic_support field, so the dataset is refused, whether
    or not it keeps its sources and with or without spine weights; the
    refusal points at the tools of the commit that built it (C-29)."""

    spine_ids = np.array([1, 2, 3, 11], dtype=np.int64)
    clone_index = np.repeat(np.arange(3, dtype=np.int64), len(spine_ids))
    dense_ids = np.tile(spine_ids, 3) + clone_index * 100
    household = pd.DataFrame(
        {
            "household_id": dense_ids,
            "household_weight": np.full(len(dense_ids), 5.0),
            "clone_index": clone_index,
        }
    )
    if keeps_sources:
        household["source_household_id"] = np.tile(spine_ids, 3)
    run = _dense_run(tmp_path, household)
    spine = pd.DataFrame({"household_id": spine_ids, "household_weight": [15.0] * 4})
    for kwargs in ({}, {"spine_weights": spine}):
        with pytest.raises(ValueError) as caught:
            weight_tables(run, **kwargs)
        _the_layout_refusal(caught)
    from microcosm.build.uk_runtime import size_evaluation

    assert not hasattr(size_evaluation, "_source_multiplier")
    assert not hasattr(size_evaluation, "id_multiplier_for_values")


@pytest.mark.parametrize(
    ("ids", "clone_index"),
    [
        # A negative clone index, which no copy-id field holds.
        (np.array([1, 2, 535_353], dtype=np.int64), np.array([0, 0, -1])),
        # A negative id.
        (np.array([1, 2, -535_353], dtype=np.int64), np.array([0, 0, 0])),
        # A clone index the row's id does not hold.
        (_clone_ids([1, 2, 535_353], [0, 0, 1]), np.array([0, 0, 2])),
    ],
)
def test_a_row_off_the_layout_is_refused_without_a_figure(
    tmp_path: Path, ids, clone_index
) -> None:
    run = _dense_run(
        tmp_path,
        pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": np.full(3, 5.0),
                "clone_index": clone_index.astype(np.int64),
            }
        ),
    )
    with pytest.raises(ValueError) as caught:
        weight_tables(run)
    _the_layout_refusal(caught)


def test_a_non_integer_id_column_is_refused_not_cast(tmp_path: Path) -> None:
    ids, clone_index = _clone_first_spine(1)
    run = _dense_run(
        tmp_path,
        pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": np.full(len(ids), 5.0),
                "clone_index": clone_index,
            }
        ),
    )
    floated = replace(
        run, weights=run.weights.assign(household_id=lambda t: t.household_id * 1.0)
    )
    with pytest.raises(TypeError, match="household_id must be an integer column"):
        weight_tables(floated)


def test_spine_weights_without_a_rows_household_are_refused_without_a_figure(
    tmp_path: Path,
) -> None:
    import traceback

    ids = _clone_ids([1, 2, 3, 424_242], [0, 0, 0, 1])
    run = _dense_run(
        tmp_path,
        pd.DataFrame(
            {
                "household_id": ids,
                "household_weight": np.full(len(ids), 5.0),
                "clone_index": np.array([0, 0, 0, 1], dtype=np.int64),
            }
        ),
    )
    spine = pd.DataFrame({"household_id": ids[:3], "household_weight": [5.0] * 3})
    with pytest.raises(ValueError) as caught:
        weight_tables(run, spine_weights=spine)
    assert str(caught.value) == (
        "The spine weights do not cover every dataset row's spine household."
    )
    # Checked before the lookup: no pandas KeyError listing the id is chained.
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert "424242" not in "".join(traceback.format_exception(caught.value))
    last = pd.DataFrame({"household_id": ids[3:], "household_weight": [5.0]})
    twice = pd.concat([spine, spine.iloc[:1], last], ignore_index=True)
    with pytest.raises(ValueError, match=r"^The spine weights carry a household id"):
        weight_tables(run, spine_weights=twice)


def test_area_support_and_gate_tables(tmp_path: Path) -> None:
    run = load_run(
        _write_run_dir(tmp_path, "candidate", size_run=True), label="candidate"
    )
    areas = area_support_tables(run)

    assert areas["by_geography_level"]["constituency"]["breaches"] == {
        "rows_lt_50": 1,
        "ess_lt_50": 1,
        "sources_lt_50": 1,
        "any": 2,
        "codes": ["E1", "E2"],
    }
    assert "constituency/E1" in areas["reviewed_exclusions"]
    gates = gate_table(run)
    assert gates[0]["criticality"] == "release_blocking"
    del run.gates["gates"]["uk_local_weight_ess"]
    assert gate_table(run)[-1]["status"] == "absent"


def test_run_acceptance_ignores_staging_evidence_and_sidecars(tmp_path: Path) -> None:
    """The staging lane appends manifest blocks and two sidecars; acceptance is unmoved."""

    path = _write_run_dir(tmp_path, "candidate", size_run=True)
    before = run_acceptance(
        load_run(path, label="candidate"),
        expected_households=6,
        expected_pool=30,
        expected_epochs=10,
    )
    manifest_path = path / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["staging_delivery"] = {
        "contract_version": 2,
        "enabled": True,
        "mode": "local_only",
        "run_id": "uk-local-candidate-f100-s7-20260917T180000Z-0badcafe",
        "configured_repository": None,
        "upload_attempts": 0,
        "upload_successes": 0,
        "read_back": "not_requested",
        "last_error_code": None,
        "opt_out_reason": None,
    }
    manifest["staged_dataset"] = {
        "contract_version": 1,
        "mode": "local_only",
        "repository": None,
        "prefix": "staged/uk-local-candidate-f100-s7-20260917T180000Z-0badcafe",
        "run_id": "uk-local-candidate-f100-s7-20260917T180000Z-0badcafe",
        "revision": None,
        "status": "skipped",
        "error_code": None,
        "opt_out_reason": None,
        "files": {"microcosm_uk_2025_local.h5": {"sha256": "0" * 64, "bytes": 1}},
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (path / "sha256sums.txt").write_text(f"{'0' * 64}  microcosm_uk_2025_local.h5\n")
    (path / "staged_manifest.json").write_text("{}")
    after = run_acceptance(
        load_run(path, label="candidate"),
        expected_households=6,
        expected_pool=30,
        expected_epochs=10,
    )
    assert after["passed"] == before["passed"]
    assert [(row["id"], row["status"]) for row in after["checks"]] == [
        (row["id"], row["status"]) for row in before["checks"]
    ]


def test_run_acceptance_statuses_and_bad_digest(tmp_path: Path) -> None:
    path = _write_run_dir(tmp_path, "candidate", size_run=True)
    run = load_run(path, label="candidate")
    result = run_acceptance(
        run, expected_households=6, expected_pool=30, expected_epochs=10
    )
    assert result["passed"]
    assert {row["status"] for row in result["checks"]} <= {
        "pass",
        "not_applicable",
    }

    # A refit whose baseline was trimmed (--baseline-pi-floor) names its stretch
    # reference with the _floored suffix; the acceptance accepts either name.
    manifest_path = path / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    floored_name = "normalized_horvitz_thompson_w_over_q_floored"
    manifest["weights"]["stretch_reference"] = floored_name
    manifest["solve"]["dataset_size"]["stretch_reference"] = floored_name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    floored = run_acceptance(
        load_run(path, label="candidate"),
        expected_households=6,
        expected_pool=30,
        expected_epochs=10,
    )
    stretch = next(row for row in floored["checks"] if row["id"] == "stretch_reference")
    assert stretch["status"] == "pass"
    assert stretch["observed"] == floored_name

    (path / "solve_diagnostics.csv").write_text("wrong\n", encoding="utf-8")
    bad = run_acceptance(run)
    assert not bad["passed"]
    digest = next(row for row in bad["checks"] if row["id"] == "output_sha256")
    assert digest["status"] == "fail"

    dense_path = _write_run_dir(tmp_path, "dense", size_run=False)
    dense = load_run(dense_path, label="dense")
    dense_result = run_acceptance(dense)
    assert (
        next(
            row for row in dense_result["checks"] if row["id"] == "dataset_households"
        )["status"]
        == "not_applicable"
    )


def test_run_acceptance_holds_the_clones_to_the_runs_own_recipe(
    tmp_path: Path,
) -> None:
    """A run's clone count is held to the doctrine K it recorded, so a run of
    the one-year recipe (15) and one of the pooled recipe (4, microcosm#1765)
    both evaluate; a run whose K is not its recorded doctrine's fails, and a
    caller may assert another K."""
    path = _write_run_dir(tmp_path, "candidate", size_run=True)
    manifest_path = path / "rowwise_candidate_manifest.json"

    def clones_check(n_clones: int, doctrine: int | None, **kwargs) -> dict:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["parameters"]["n_clones"] = n_clones
        manifest["parameters"]["doctrine"] = (
            {} if doctrine is None else {"clone_count": doctrine}
        )
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = run_acceptance(load_run(path, label="candidate"), **kwargs)
        return next(row for row in result["checks"] if row["id"] == "n_clones")

    assert clones_check(15, 15)["status"] == "pass"
    assert clones_check(4, 4)["status"] == "pass"
    assert clones_check(4, 15)["status"] == "fail"
    assert clones_check(4, None)["status"] == "fail"
    assert clones_check(4, 15, expected_clones=4)["status"] == "pass"


def test_footprint_parsing_and_null_fallback(tmp_path: Path) -> None:
    path = _write_run_dir(tmp_path, "candidate", size_run=True)
    run = load_run(path, label="candidate")
    assert footprint(run) == {
        "wall_seconds": 11122.0,
        "peak_rss_bytes": 11103666176,
        "h5_bytes": (path / "microcosm_uk_2025_local.h5").stat().st_size,
    }

    (path / "run.log").unlink()
    no_runtime = load_run(path, label="candidate", skip_h5=True)
    assert footprint(no_runtime)["wall_seconds"] is None
    assert footprint(no_runtime)["peak_rss_bytes"] is None


def test_dense_deltas_and_frozen_surface(tmp_path: Path) -> None:
    run = load_run(
        _write_run_dir(tmp_path, "candidate", size_run=True), label="candidate"
    )
    dense = dense_reference_deltas(run)
    assert dense is not None
    assert dense["n_common"] == 10
    assert dense["dense_loss"] == pytest.approx(0.01)
    assert dense["compact_loss"] == pytest.approx(0.02)

    surface_path = tmp_path / "surface.json"
    surface_path.write_text(
        json.dumps(
            {
                "national_rows": [
                    {"our_name": "national/a@2025", "candidate_estimate": 107.1},
                    {"our_name": "national/b@2025", "candidate_estimate": 131.3},
                ]
            }
        ),
        encoding="utf-8",
    )
    surface = frozen_vs_recomputed(run, surface_path)
    assert surface["n_rows"] == surface["n_matched"] == 2
    assert surface["max_abs_rel_divergence"] == pytest.approx(0.02)
    assert [row["name"] for row in surface["rows_over_1pct"]] == ["national/a@2025"]

    # A rolled-up incumbent row (a region cell measured on the frame for
    # comparison, pointing at our contract id) is not a recomputed row of ours:
    # summing it into the England-pinned target inflated the VOA rows by the
    # Wales rollup in the 2026-09-10 report (microcosm#929).
    surface_path.write_text(
        json.dumps(
            {
                "national_rows": [
                    {"our_name": "national/a@2025", "candidate_estimate": 107.1},
                    {
                        "contract_target_id": "national/a@2025",
                        "status": "rolled_up:council_tax_band_by_region",
                        "candidate_estimate": 50.0,
                    },
                    {"our_name": "national/b@2025", "candidate_estimate": 131.3},
                ]
            }
        ),
        encoding="utf-8",
    )
    surface = frozen_vs_recomputed(run, surface_path)
    assert surface["max_abs_rel_divergence"] == pytest.approx(0.02)

    surface_path.write_text(
        json.dumps(
            {
                "national_rows": [
                    {"our_name": "national/a@2025", "candidate_estimate": 107.1},
                    {"our_name": "national/a@2025", "candidate_estimate": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="appears more than once"):
        frozen_vs_recomputed(run, surface_path)


def test_summarize_outcome_flags(tmp_path: Path) -> None:
    run = load_run(
        _write_run_dir(tmp_path, "candidate", size_run=True), label="candidate"
    )
    result = summarize(
        run,
        references={},
        dense_deltas=dense_reference_deltas(run),
        surface=None,
    )
    outcomes = {row["id"]: row for row in result["pre_registered_outcomes"]}
    assert outcomes["dense_reference_loss"]["flag"] == "ok"
    assert outcomes["max_target_scaled_change"]["flag"] == "red"
    assert outcomes["frozen_vs_recomputed_max"]["flag"] == "not_measured"


@pytest.mark.parametrize(
    "missing",
    [
        "rowwise_candidate_manifest.json",
        "solve_diagnostics.csv",
        "calibration_diagnostics.json",
        "area_support_summary.csv",
        "microcosm_uk_2025_local.local_gates.json",
    ],
)
def test_load_run_refuses_missing_required_file(tmp_path: Path, missing: str) -> None:
    path = _write_run_dir(tmp_path, "candidate", size_run=True)
    (path / missing).unlink()
    expected = (
        r"\*\.local_gates\.json"
        if missing.endswith(".local_gates.json")
        else re.escape(missing)
    )
    with pytest.raises(ValueError, match=expected):
        load_run(path, label="candidate")
