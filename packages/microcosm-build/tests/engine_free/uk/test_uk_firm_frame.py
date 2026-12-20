"""The UK firm solve over a root firm ``Frame`` (microcosm#2090).

Two thinned builds on a test-only rules double. The tests check that the target
registry compiles to the bits of the matrix builder it replaced, that the shared
``calibrate()`` gives the constraint solver's result on that matrix bit for bit,
that the cell columns stay on the solve frame, and that no attribute step may
move a weight.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_generation as firm_generation
from microcosm.build.firms import FIRM_ENTITY
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_diagnostics import (
    UK_FIRM_DIAGNOSTICS_FILE,
    write_uk_firm_calibration_diagnostics,
)
from microcosm.build.uk_runtime.firm_generation import (
    UKFirmGenerationConfig,
    calibrate_firm_weights,
    map_to_hmrc_band_indices,
    uk_firm_target_values,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_table import uk_firm_table_export_contract
from microcosm.build.uk_runtime.firm_targets import (
    uk_firm_solve_frame,
    uk_firm_target_loss_weights,
)
from microcosm.calibrate.solve import (
    CONSERVE_MASS,
    FREE_MASS,
    default_target_loss_scales,
    solve_constraint_system,
)
from microcosm.diagnostics import CalibrationDiagnosticsV9
from test_support.microcosm_build import uk_firm_target_matrix_reference as before
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"


class _StandardRateDouble:
    """Test-only rules double, 0.20 x (turnover - inputs); not UK VAT law."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(dtype=np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(dtype=np.float64)
                - firms["firm_input_costs"].to_numpy(dtype=np.float64)
            ),
            provenance={"rules": "standard-rate test double"},
        )


def _build(output: Path, **options) -> dict:
    rules = _StandardRateDouble()
    return build_uk_firm_dataset(
        processed_dir=FIXTURES / "firm_2024_25",
        attributes_dir=FIXTURES / "firm_attributes_2025",
        output_dir=output,
        rules=rules,
        config=UKFirmGenerationConfig(
            seed=42,
            n_iterations=20,
            sample_window_fraction=0.02,
            sample_tail_fraction=0.005,
            firm_rules=rules,
            **options,
        ).with_vintage("2024-25"),
    )


@pytest.fixture(scope="module", params=[False, True], ids=["default", "sector_vat"])
def solve(request, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One build's solve: its inputs, its result, and the old builder's system.

    Net VAT by sector is a target only with its option on, so both are run.
    """

    seen: dict = {}

    def frame(registry, **arrays):
        seen.update(registry=registry, arrays=arrays)
        seen["frame"] = uk_firm_solve_frame(registry, **arrays)
        return seen["frame"]

    def solved(config, registry, frame):
        seen["config"] = config
        seen["solved"] = calibrate_firm_weights(config, registry, frame)
        return seen["solved"]

    def values(config, data):
        seen["data"] = data
        return uk_firm_target_values(config, data)

    def bands(turnover, threshold):
        seen["turnover"] = turnover
        return map_to_hmrc_band_indices(turnover, threshold)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(firm_generation, "uk_firm_solve_frame", frame)
        patch.setattr(firm_generation, "calibrate_firm_weights", solved)
        patch.setattr(firm_generation, "uk_firm_target_values", values)
        patch.setattr(firm_generation, "map_to_hmrc_band_indices", bands)
        seen["built"] = _build(
            tmp_path_factory.mktemp("build") / "out",
            calibrate_vat_liability_sector=request.param,
        )
    arrays = seen["arrays"]
    matrix, values, layout, names = before.build_firm_target_matrix(
        seen["config"],
        seen["turnover"],
        arrays["sic_codes"],
        arrays["employment_band"],
        seen["data"],
        propensity=arrays["propensity"],
        frame_mask=arrays["frame_mask"],
        vat_liability_if_registered_k=arrays["vat_liability_if_registered_k"],
    )
    seen["before"] = {
        "matrix": matrix,
        "values": values,
        "names": names,
        "loss_weights": before._target_loss_weights(layout, seen["config"]),
        "sector_rows": layout.n_vat_sectors,
    }
    seen["sector_vat"] = request.param
    return seen


def _same_bits(ours, theirs) -> bool:
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    return ours.dtype == theirs.dtype and ours.tobytes() == theirs.tobytes()


def test_the_registry_compiles_to_the_old_builders_bits(solve) -> None:
    old = solve["before"]
    assert (old["sector_rows"] > 0) is solve["sector_vat"]
    assert tuple(spec.name for spec in solve["registry"]) == old["names"]

    problem = solve["solved"].problem
    matrix = problem.matrix
    assert matrix.shape == old["matrix"].shape
    assert _same_bits(matrix.data.astype(np.float32), old["matrix"].data)
    assert _same_bits(matrix.indices.astype(np.int32), old["matrix"].indices)
    assert _same_bits(matrix.indptr.astype(np.int32), old["matrix"].indptr)
    assert _same_bits(problem.target_vector, old["values"])
    assert _same_bits(
        uk_firm_target_loss_weights(solve["registry"], solve["config"]),
        old["loss_weights"],
    )


def test_the_solve_matches_the_constraint_solver_on_the_old_matrix(solve) -> None:
    """``solve_constraint_system`` on the old matrix, as the build once ran it."""

    config, old, solved = solve["config"], solve["before"], solve["solved"]
    weights, trajectory = solve_constraint_system(
        old["matrix"],
        old["values"],
        solve["arrays"]["initial_weights"],
        target_loss_weights=old["loss_weights"],
        target_loss_scales=default_target_loss_scales(old["values"]),
        target_loss_cap=config.target_loss_cap,
        mass=CONSERVE_MASS if config.conserve_mass else FREE_MASS,
        max_weight_ratio=config.max_weight_ratio,
        epochs=config.n_iterations,
        learning_rate=config.learning_rate,
        seed=config.seed,
    )
    assert _same_bits(solved.weights, weights)
    assert _same_bits(solved.loss_trajectory, trajectory)


def test_the_cell_columns_stay_on_the_solve_frame(solve) -> None:
    cells = {spec.filter for spec in solve["registry"] if spec.filter}
    assert solve["frame"].schema.is_root
    assert cells < set(solve["frame"].table(FIRM_ENTITY).columns)
    contract = uk_firm_table_export_contract()
    for columns in (
        solve["built"]["table"].columns,
        solve["built"]["result"].firms.columns,
        contract.required + contract.optional,
    ):
        assert not cells & set(columns)


def test_the_receipt_names_targets_by_their_registry_names(solve) -> None:
    rows = solve["built"]["receipt"]["target_diagnostics"]
    assert [row["target_name"] for row in rows] == [
        spec.name for spec in solve["registry"]
    ]


def test_the_diagnostics_file_holds_every_solve_target(solve) -> None:
    built = solve["built"]
    path = built["diagnostics_path"]
    assert path == built["table_path"].parent / UK_FIRM_DIAGNOSTICS_FILE
    written = CalibrationDiagnosticsV9.model_validate_json(path.read_bytes())
    receipt = built["receipt"]["target_diagnostics"]
    assert [row.target_name for row in written.targets] == [
        row["target_name"] for row in receipt
    ]
    np.testing.assert_allclose(
        [row.final_estimate for row in written.targets],
        [row["estimate"] for row in receipt],
        rtol=1e-5,
    )
    assert written.target_registry.version == solve["registry"].version
    assert written.weight_entity == FIRM_ENTITY

    uk = written.uk_diagnostics
    in_frame = solve["arrays"]["frame_mask"]
    assert {
        row.stratum["in_frame"]: row.rows for row in uk.zero_weight_rows_by_stratum
    } == {True: in_frame.sum(), False: (~in_frame).sum()}
    rates = {
        row.geography_level: row for row in uk.target_pass_rates_by_geography_level
    }
    within = sum(abs(row.relative_error) <= 0.1 for row in written.targets)
    assert rates["country"].n_within_10pct == within
    assert all(row.n_targets == 0 for level, row in rates.items() if level != "country")


def test_the_receipt_does_not_mention_the_diagnostics_file(solve) -> None:
    text = solve["built"]["receipt_path"].read_text(encoding="utf-8")
    assert UK_FIRM_DIAGNOSTICS_FILE not in text
    assert "calibration_diagnostics" not in text


def test_a_diagnostics_file_that_cannot_be_written_is_an_error(solve, tmp_path) -> None:
    payload = solve["built"]["result"].calibration_diagnostics
    blocked = tmp_path / "file"
    blocked.write_text("")
    with pytest.raises(RuntimeError, match="were not written"):
        write_uk_firm_calibration_diagnostics(payload, blocked / "diagnostics.json")
    with pytest.raises(ValueError, match="uk_diagnostics"):
        write_uk_firm_calibration_diagnostics(
            {**payload, "uk_diagnostics": None}, tmp_path / "diagnostics.json"
        )


def test_a_target_that_does_not_compile_stops_the_solve(solve) -> None:
    frame = solve["frame"]
    table = frame.table(FIRM_ENTITY).drop(columns="turnover_band_3")
    with pytest.raises(ValueError, match="could not be compiled: hmrc_vat_population"):
        calibrate_firm_weights(
            solve["config"],
            solve["registry"],
            frame.replace_tables(**{FIRM_ENTITY: table}),
        )


def test_an_attribute_step_that_moves_a_weight_stops_the_build(
    tmp_path, monkeypatch
) -> None:
    assign = firm_build.assign_uk_firm_attributes

    def moved(*args, **kwargs):
        firms = assign(*args, **kwargs)
        return firms.assign(firm_weight=firms["firm_weight"] * 1.01)

    monkeypatch.setattr(firm_build, "assign_uk_firm_attributes", moved)
    with pytest.raises(ValueError, match="changed firm_weight"):
        _build(tmp_path / "out")
    assert not (tmp_path / "out").exists()
