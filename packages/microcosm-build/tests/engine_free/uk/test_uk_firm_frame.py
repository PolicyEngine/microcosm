"""The UK firm solve over a root firm ``Frame`` (microcosm#2090).

One thinned build on a test-only rules double. The tests check that the
solve's targets compile from a ``Frame`` to ``build_firm_target_matrix``'s
bits, that the shared ``calibrate()`` gives ``solve_firm_weights``'s result
bit for bit, that a difference between the two systems stops the build, and that
no attribute step may move a weight.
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
from microcosm.build.uk_runtime.firm_frame import uk_firm_solve_system
from microcosm.build.uk_runtime.firm_generation import (
    UKFirmGenerationConfig,
    calibrate_firm_weights,
    solve_firm_weights,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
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


def _build(output: Path) -> dict:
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
        ).with_vintage("2024-25"),
    )


@pytest.fixture(scope="module")
def solve(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """What one build's solve was given and what it returned."""

    seen: dict = {}

    def spy(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)
        seen["result"] = calibrate_firm_weights(*args, **kwargs)
        return seen["result"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(firm_generation, "calibrate_firm_weights", spy)
        _build(tmp_path_factory.mktemp("build") / "out")
    return seen


def test_the_solve_targets_compile_from_a_frame_to_the_same_bits(solve) -> None:
    _, matrix, values, _, names = solve["args"]
    frame, targets, compiled, compiled_values = uk_firm_solve_system(
        target_names=names, target_values=values, **solve["kwargs"]
    )

    assert tuple(target.name for target in targets) == names
    assert frame.schema.is_root
    assert frame.weights_for(FIRM_ENTITY).values.tobytes() == (
        np.asarray(solve["kwargs"]["initial_weights"], float).tobytes()
    )
    assert compiled.shape == matrix.shape
    for ours, theirs in (
        (compiled.data, matrix.data),
        (compiled.indices, matrix.indices),
        (compiled.indptr, matrix.indptr),
        (compiled_values, values),
    ):
        assert ours.dtype == theirs.dtype
        assert ours.tobytes() == theirs.tobytes()


def test_both_solve_routes_give_the_same_result_bit_for_bit(solve) -> None:
    cfg, matrix, values, layout, _ = solve["args"]
    reference = solve_firm_weights(
        cfg,
        matrix,
        values,
        layout,
        initial_weights=solve["kwargs"]["initial_weights"],
    )
    result = solve["result"]
    assert result.weights.numpy().tobytes() == reference.weights.numpy().tobytes()
    for name in (
        "loss_trajectory",
        "target_loss_weights",
        "target_loss_scales",
        "initial_weights",
    ):
        ours = np.asarray(getattr(result, name))
        theirs = np.asarray(getattr(reference, name))
        assert ours.dtype == theirs.dtype, name
        assert ours.tobytes() == theirs.tobytes(), name
    assert result.initial_loss == reference.initial_loss
    assert result.final_loss == reference.final_loss


@pytest.mark.parametrize("change", ["matrix", "firms"])
def test_a_difference_between_the_two_systems_stops_the_solve(solve, change) -> None:
    cfg, matrix, values, layout, names = solve["args"]
    kwargs = dict(solve["kwargs"])
    if change == "matrix":
        matrix = matrix.copy()
        matrix.data[0] = np.nextafter(matrix.data[0], np.float32(np.inf))
    else:
        kwargs["sic_codes"] = np.roll(kwargs["sic_codes"], 1)
    with pytest.raises(RuntimeError, match="differ from"):
        calibrate_firm_weights(cfg, matrix, values, layout, names, **kwargs)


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
