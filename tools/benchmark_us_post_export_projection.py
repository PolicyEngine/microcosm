#!/usr/bin/env python3
"""CPU time of post-export scoring's batch datasets and engines, by last year.

Post-export scoring builds one policyengine-us simulation per household batch
and pass. Until tracker task 6.2 · 2 each batch dataset held the release year
alone, and policyengine-us projected it to every year up to its last CPI-U
year (2036 in policyengine-us 2.180.7) while it built the simulation. Now each
pass asks ``_post_export_dataset`` for the release year through the last year
its keys read, so the simulation is built on fewer years.

This script measures what that saves. It builds synthetic households with
``synthetic_target_compilation_frame`` from
``benchmark_us_target_compilation_branches.py``, in this folder, and adds
yearly policyengine-us input variables without a formula, each set to 0, until
the person, tax unit, SPM unit and household tables hold 330, 30, 20 and 30
columns, about as many as a release holds. For each last year it then times
``_post_export_dataset(batch_frame, through_year=...)`` and the engine
construction together (``_construct_post_export_engine`` with
policyengine-us's ``Microsimulation``), five times, in CPU seconds
(``time.process_time()``), and keeps the median.

It reads which simulations the reform-coverage check and reform validation
build for each batch, and the last year each reads, from the release's
engine-free dry run of their consumers (``_dry_run_post_export``, which also
gives the release's count of planned reform passes): one simulation for the
merged current-law pass and one for each reform pass. Reform validation is run
as a certification runs it, with a calibration fit that holds every in-sample
reform, so its in-sample reforms build no simulation. The CPU saved per batch
is the sum, over those simulations, of the time through the last CPI-U year
less the time through the simulation's own last year. It times current-law
constructions only and counts the same saving for each reform pass: a reform
pass builds its dataset the same way, on its own reform's system, so its
saving may differ somewhat from the current-law figure.

Run it from the repository's US environment, with the machine otherwise idle::

    .venv/bin/python tools/benchmark_us_post_export_projection.py

It reads no data file and writes nothing; it takes a few minutes.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import os
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

#: Columns a release's tables hold, about: the benchmark widens the synthetic
#: tables to these counts.
RELEASE_TABLE_WIDTHS = {"person": 330, "tax_unit": 30, "spm_unit": 20, "household": 30}

#: policyengine-us's CPI-U parameter, whose last year in its source file is the
#: last year the engine projects a one-year dataset to.
CPI_U_PARAMETER = "gov.bls.cpi.cpi_u"


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--households",
        type=int,
        default=2_000,
        help="Households in the batch (default 2,000, a release's batch size).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="The synthetic households' seed."
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Timed constructions for each last year; the median is kept.",
    )
    return parser.parse_args(argv)


def widened_to_release_width(frame, system):
    """``frame`` with yearly input variables of policyengine-us added, each 0.

    For each table in :data:`RELEASE_TABLE_WIDTHS`, variables of that entity
    are added in name order until the table holds the given number of
    columns. Only yearly variables without a formula, ``adds`` or
    ``subtracts`` whose values are numbers or true-or-false are added, and
    none whose name ends in ``_id`` or holds ``weight``; a true-or-false
    variable gets ``False``.
    """
    taken = {column for entity in frame.entities for column in frame.table(entity)}
    for entity, width in RELEASE_TABLE_WIDTHS.items():
        present = len(frame.table(entity).columns)
        added = {}
        for name, variable in sorted(system.variables.items()):
            if present + len(added) >= width:
                break
            if (
                variable.entity.key != entity
                or variable.formulas
                or getattr(variable, "adds", None)
                or getattr(variable, "subtracts", None)
                or variable.definition_period != "year"
                or name in taken
                or name.endswith("_id")
                or "weight" in name
                or variable.value_type not in (float, int, bool)
            ):
                continue
            added[name] = False if variable.value_type is bool else 0.0
        frame = frame.with_columns(entity, **added)
        taken.update(added)
    return frame


def _full_in_sample_fit(release):
    """A calibration fit that holds every in-sample reform of reform
    validation, as a release's fit does, so the consumer simulates only the
    out-of-sample reforms."""
    in_sample = [
        spec
        for spec in release.load_default_reform_specs(period=release.PERIOD)
        if spec.in_sample
    ]
    return SimpleNamespace(
        diagnostics=[
            SimpleNamespace(final_estimate=-1_000.0, target=-1_000.0) for _ in in_sample
        ],
        problem=SimpleNamespace(
            targets=[SimpleNamespace(name=spec.id) for spec in in_sample]
        ),
    )


def _last_year(release, keys) -> int:
    return max(release.PERIOD, *(period for _, period, _ in keys))


def simulations_per_batch(release) -> list[tuple[str, str, int]]:
    """``(consumer, pass, last year)`` of each simulation the reform-coverage
    check and reform validation build for one batch, in run order: the merged
    current-law pass first, then each consumer's reform passes."""
    consumers = {
        "reform_coverage_smoke": release._reform_coverage_smoke_consumer,
        "reform_validation": release._reform_validation_consumer(
            result=_full_in_sample_fit(release), release_id="benchmark"
        ),
    }
    baseline_keys = []
    reform_simulations = []
    for name, consumer in consumers.items():
        requests, reform_passes = release._dry_run_post_export(consumer)
        baseline_keys.extend(
            key for simulation, _, key in requests if simulation is None
        )
        reform_simulations.extend(
            (name, "reform", _last_year(release, keys)) for _, keys in reform_passes
        )
    return [
        ("both checks", "merged current law", _last_year(release, baseline_keys)),
        *reform_simulations,
    ]


def construction_seconds(release, batch_frame, through_year: int, repeats: int):
    """CPU seconds of each batch dataset and engine construction through
    ``through_year``, as post-export scoring builds them."""
    from policyengine_us import Microsimulation

    seconds = []
    for _ in range(repeats):
        gc.collect()
        start = time.process_time()
        dataset = release._post_export_dataset(batch_frame, through_year=through_year)
        simulation = release._construct_post_export_engine(
            Microsimulation, dataset, reform_system=None
        )
        seconds.append(time.process_time() - start)
        release.release_engine_simulation(simulation)
        del simulation, dataset
    return seconds


def main(argv: list[str] | None = None) -> int:
    options = _arguments(argv)
    import build_us_fiscal_refresh_release as release
    from benchmark_us_target_compilation_branches import (
        synthetic_target_compilation_frame,
    )
    from policyengine_us import Microsimulation
    from policyengine_us.data.economic_assumptions import get_parameter_last_year

    system = Microsimulation.default_tax_benefit_system_instance
    last_cpi_u_year = get_parameter_last_year(
        system.parameters.get_child(CPI_U_PARAMETER)
    )
    frame = widened_to_release_width(
        synthetic_target_compilation_frame(options.households, seed=options.seed),
        system,
    )
    simulations = simulations_per_batch(release)
    end_years = sorted(
        {release.PERIOD, 2027, last_cpi_u_year, *(year for _, _, year in simulations)}
    )

    print(
        f"policyengine-us {importlib.metadata.version('policyengine-us')}, "
        f"policyengine-core {importlib.metadata.version('policyengine-core')}; "
        f"{platform.platform()}, {os.cpu_count()} CPUs, one-minute load average "
        f"{os.getloadavg()[0]:.2f}"
    )
    print(
        f"{frame.n('household'):,} households; table columns: "
        + ", ".join(
            f"{entity} {len(frame.table(entity).columns)}"
            for entity in RELEASE_TABLE_WIDTHS
        )
    )
    print(f"Last CPI-U year: {last_cpi_u_year}")
    print()
    print(
        "CPU seconds of one batch dataset and engine construction (median of "
        f"{options.repeats}):"
    )
    median = {}
    for end_year in end_years:
        seconds = construction_seconds(release, frame, end_year, options.repeats)
        median[end_year] = statistics.median(seconds)
        print(
            f"  through {end_year}: {median[end_year]:.3f} s "
            f"(each: {', '.join(f'{value:.3f}' for value in seconds)})"
        )
    print()
    print("Simulations each batch builds, by consumer, pass and last year read:")
    counts = Counter(simulations)
    for (consumer, kind, year), count in sorted(counts.items()):
        print(f"  {consumer}, {kind}, through {year}: {count}")
    saved = sum(median[last_cpi_u_year] - median[year] for _, _, year in simulations)
    before = median[last_cpi_u_year] * len(simulations)
    print()
    print(
        f"{len(simulations)} simulations per batch: {before:.1f} CPU seconds "
        f"through {last_cpi_u_year}, {before - saved:.1f} through each pass's "
        f"last year; saved per batch: {saved:.1f} CPU seconds"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
