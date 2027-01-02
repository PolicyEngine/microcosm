"""SNAP households counted by benefit months on the real engine (microcosm#1713)."""

from __future__ import annotations

import numpy as np

from microcosm.calibrate.target_rows import household_values
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
    _real_engine_frame,
    _variable,
)


def _monthly_snap(builder, frame, variable: str) -> np.ndarray:
    """``variable`` for each SPM unit and month of PERIOD, from one engine."""
    from policyengine_us import Microsimulation

    simulation = Microsimulation(
        dataset=builder._dataset_from_frame(
            frame, assert_no_formula_owned_columns=False, through_year=builder.PERIOD
        )
    )
    return np.stack(
        [
            np.asarray(
                simulation.calculate(
                    variable, f"{builder.PERIOD}-{month:02d}", map_to="spm_unit"
                ),
                dtype=np.float64,
            )
            for month in range(1, 13)
        ]
    )


def test_month_mean_snap_household_count_averages_monthly_receipt(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", ())
    frame = _real_engine_frame()
    targets = (
        _variable(
            "snap_units_any_month", base_variable="snap", measure_mode="indicator_sum"
        ),
        _variable(
            "snap_units_average_month",
            base_variable="snap",
            measure_mode="indicator_sum",
            indicator_months="mean",
        ),
    )

    target_frame, rows, _, compilation = builder._materialize_target_frame_and_rows(
        frame, targets
    )
    assert compilation["dropped_target_names"] == []
    household = target_frame.table("household")
    any_month = household_values(rows, "snap_units_any_month", household=household)
    average_month = household_values(
        rows, "snap_units_average_month", household=household
    )

    monthly = _monthly_snap(builder, frame, "snap")
    expected = builder._collapse_group(
        (monthly > 0).mean(axis=0),
        builder.group_to_household_positions(frame, "spm_unit"),
        frame.n("household"),
    )
    np.testing.assert_allclose(average_month, expected)
    assert average_month.any()
    assert (average_month <= any_month + 1e-12).all()


def test_benefit_month_share_matches_the_engine_and_batches() -> None:
    builder = _load_builder_module()
    frame = _real_engine_frame()

    unbatched = builder._snap_spm_unit_eligibility(frame, benefit_month_share=True)
    batched = builder._snap_spm_unit_eligibility(
        frame, benefit_month_share=True, maximum_microsim_batch_size=1
    )

    np.testing.assert_array_equal(unbatched, batched)
    expected = (_monthly_snap(builder, frame, "snap_if_takes_up") > 0).mean(axis=0)
    np.testing.assert_allclose(unbatched, expected)
    assert ((unbatched >= 0) & (unbatched <= 1)).all()
    assert unbatched.any()
