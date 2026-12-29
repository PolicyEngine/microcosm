"""The comparison of two runs of tools/benchmark_us_target_compilation_branches.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

TOOL = (
    Path(__file__).resolve().parents[5]
    / "tools"
    / "benchmark_us_target_compilation_branches.py"
)


@pytest.fixture(scope="module")
def benchmark():
    spec = importlib.util.spec_from_file_location(
        "benchmark_us_target_compilation_branches", TOOL
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result(**fields):
    """A run's result as the script writes it, with the fields ``compare``
    reads: two reforms' CPU seconds over two batches, and digests equal
    between runs unless ``fields`` replaces them."""

    result = {
        "households": 16_000,
        "batch_size": 2_000,
        "batches": 8,
        "seed": 20_261_229,
        "target_surface": "national_state",
        "target_specs": 6_458,
        "target_specs_left_out": ["humanitarian"],
        "reform_cpu_seconds": {"jct_first": [3.0, 3.0], "jct_second": [2.0, 2.0]},
        "peak_footprint_bytes": 4_000,
        "target_rows_sha256": "rows",
        "reform_income_tax_sha256": {"jct_first": "first", "jct_second": "second"},
        "maximum_load_average": 10.0,
        "load_average_at_start": [4.0, 4.0, 4.0],
        "highest_load_average": 6.0,
        "load_average_at_end": [5.0, 5.0, 5.0],
    }
    result.update(fields)
    return result


def test_compare_gives_the_ratios_and_the_digests_that_differ(benchmark) -> None:
    compared = benchmark.compare(
        _result(),
        _result(
            reform_cpu_seconds={"jct_first": [1.0, 1.0], "jct_second": [1.5, 1.5]},
            peak_footprint_bytes=5_000,
            reform_income_tax_sha256={"jct_first": "first", "jct_second": "other"},
        ),
    )
    assert compared["reform_cpu_ratio"] == 0.5
    assert compared["target_compilation_share"] == pytest.approx(0.157 + 0.843 * 0.5)
    assert compared["peak_footprint_ratio"] == 1.25
    assert compared["target_rows_equal"] is True
    assert compared["reform_income_tax_unequal"] == ["jct_second"]
    assert compared["work_differs_in"] == []
    assert compared["runs_at_or_above_their_load_limit"] == []
    assert compared["runs_without_load_readings"] == []


def test_compare_names_the_work_two_runs_differ_in(benchmark) -> None:
    """The ratios of two runs measure one change only when the runs measured
    the same work, so ``compare`` names the fields in which they differ: here
    the households, batches and target specs."""

    compared = benchmark.compare(
        _result(),
        _result(households=40, batches=2, target_surface="full", target_specs=34_738),
    )
    assert compared["work_differs_in"] == [
        "batches",
        "households",
        "target_specs",
        "target_surface",
    ]


def test_compare_names_a_run_whose_load_reached_its_limit_while_it_ran(
    benchmark,
) -> None:
    """The one-minute load average is read through the run, not only at its
    end, so a busy period in the middle of a run is named."""

    compared = benchmark.compare(_result(), _result(highest_load_average=12.5))
    assert compared["runs_at_or_above_their_load_limit"] == ["after"]


def test_compare_reads_a_run_written_without_load_readings(benchmark) -> None:
    """A result written before the script recorded its load limit and the
    highest load average through the run still compares; it is named as a
    run whose load is unknown."""

    older = _result()
    for field in ("maximum_load_average", "highest_load_average"):
        del older[field]
    compared = benchmark.compare(older, _result())
    assert compared["reform_cpu_ratio"] == 1.0
    assert compared["runs_at_or_above_their_load_limit"] == []
    assert compared["runs_without_load_readings"] == ["before"]
