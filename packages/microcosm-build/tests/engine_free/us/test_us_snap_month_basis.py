"""SNAP counting by benefit months in the release tool (microcosm#1713)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_builder_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


builder = _load_builder_module()


class _MonthlySimulation:
    """Answers ``snap_if_takes_up`` month by month from a fixed table."""

    def __init__(self, by_month: dict[str, list[float]]) -> None:
        self.by_month = by_month
        self.requests: list[tuple[str, object, object]] = []

    def calculate(self, variable, period=None, map_to=None):
        self.requests.append((variable, period, map_to))
        return np.asarray(self.by_month[str(period)], dtype=np.float64)


def test_benefit_month_share_counts_months_with_a_positive_benefit() -> None:
    months = [f"{builder.PERIOD}-{month:02d}" for month in range(1, 13)]
    # Unit 0 receives all year, unit 1 only January to June (Idaho's 2024
    # step), unit 2 only from October (the fiscal-year update), unit 3 never.
    by_month = {
        month: [
            50.0,
            23.0 if index < 6 else 0.0,
            0.0 if index < 9 else 40.0,
            0.0,
        ]
        for index, month in enumerate(months)
    }
    simulation = _MonthlySimulation(by_month)

    share = builder._snap_spm_unit_eligibility(
        None, simulation=simulation, benefit_month_share=True
    )

    np.testing.assert_allclose(share, [1.0, 0.5, 0.25, 0.0])
    assert [request[1] for request in simulation.requests] == months
    assert {request[0] for request in simulation.requests} == {"snap_if_takes_up"}
    assert {request[2] for request in simulation.requests} == {"spm_unit"}


def test_december_eligibility_stays_the_default() -> None:
    class _YearSimulation:
        def calculate(self, variable, period=None, map_to=None):
            assert (variable, period, map_to) == (
                "is_snap_eligible",
                builder.PERIOD,
                "spm_unit",
            )
            return np.asarray([True, False])

    eligibility = builder._snap_spm_unit_eligibility(None, simulation=_YearSimulation())
    assert eligibility.dtype == bool
    assert eligibility.tolist() == [True, False]


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"measure_mode": "indicator_sum"}, False),
        ({"measure_mode": "indicator_sum", "indicator_months": "mean"}, True),
        (
            {
                "measure_mode": "less_than_indicator_sum",
                "indicator_less_than": "1.0",
                "indicator_months": "mean",
            },
            True,
        ),
    ],
)
def test_indicator_month_mean_metadata(metadata, expected) -> None:
    assert builder._indicator_month_mean_from_metadata(metadata) is expected


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"measure_mode": "indicator_sum", "indicator_months": "sum"}, "must be"),
        ({"measure_mode": "sum", "indicator_months": "mean"}, "applies only"),
        ({"indicator_months": "mean"}, "applies only"),
    ],
)
def test_indicator_month_mean_refuses_amounts_and_other_values(
    metadata, message
) -> None:
    with pytest.raises(ValueError, match=message):
        builder._indicator_month_mean_from_metadata(metadata)
