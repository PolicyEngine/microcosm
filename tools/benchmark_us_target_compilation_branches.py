#!/usr/bin/env python3
"""Measure US target compilation's CPU time and peak memory footprint on synthetic households.

The script builds a frame of synthetic households
(:func:`synthetic_target_compilation_frame`), writes its household batches to
files as ``_compile_targets_in_pool`` does, and runs every unit that the
checkout's ``target_compilation_units`` returns for those batches and the 11
JCT tax-expenditure reforms on one ``_TargetCompilationWorker``, built in a
process of its own, as a pool worker runs its units one after another. It
runs the release tool and the packages of ``--checkout`` (by default the
repository the script is in), so one copy of the script measures two
checkouts:

    .venv/bin/python tools/benchmark_us_target_compilation_branches.py \\
        --checkout /path/to/main-worktree --ledger-facts FEED --output main.json
    .venv/bin/python tools/benchmark_us_target_compilation_branches.py \\
        --ledger-facts FEED --output branch.json
    .venv/bin/python tools/benchmark_us_target_compilation_branches.py \\
        --compare main.json branch.json

``--ledger-facts`` is the Chronicle feed that ``us/chronicle_feed.json``
pins; the script refuses another. The worker gets the target specs the
national release compiles from it with the default target settings, and
keeps for ``--target-surface`` (default ``national_state``, the surface a
build given a sampled base calibrates to, as the release builds on Modal
are), apart from the humanitarian immigration stock specs, which read columns
synthetic households don't have. The report lists those, and the specs whose
household column the synthetic households do not produce. Without
``--ledger-facts`` the worker gets no target spec, and the base pass computes
only the columns it computes for every build (household ``income_tax`` and
``state_income_tax``).

The report gives, for each batch, the CPU time (``time.process_time()``) of
the base pass and of each JCT reform: on a checkout that scores the reforms in
branches of the batch's simulation, the time spent in
``_jct_branch_income_tax``, and on one that builds a simulation per reform and
batch, the time spent in ``_reform_batch_income_tax``. It gives the CPU time
of building tax-benefit systems separately (``_TargetCompilationWorker``'s
constructor, and ``_reform_system_for`` where the checkout has it), the
worker process's peak memory footprint as
``microcosm.build.stage_resource_use`` reads it (``phys_footprint`` on macOS,
read every half second) and its ``ru_maxrss``, and the SHA-256 of the target
rows and of each reform's household income tax. ``--compare`` prints the CPU
time of the second run's reforms over the first's, the share of the US
national target compilation's CPU time that ratio leaves
(0.157 + 0.843 x the ratio, from the 2026-12-16 release's split), the second
run's peak footprint over the first's, and whether every digest is equal.

The script refuses to start while the one-minute load average is at or above
``--maximum-load-average`` (default 10), since other processes then take CPU
time from the worker. While the worker runs, the script reads the one-minute
load average every 10 seconds; ``--compare`` names each run whose readings
reached its limit, and the work fields (households, batches, seed, packages, target
surface and spec counts) in which the two runs differ. It reads and writes nothing but the feed, its batch
files in a new temporary directory, which it removes, and ``--output``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import importlib.util
import json
import multiprocessing
import os
import resource
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[1]
RELEASE_TOOL = Path("tools") / "build_us_fiscal_refresh_release.py"
#: Eight batches of 2,000 households: the batches of one reform unit on
#: ``main`` before the reforms were scored in branches (``REFORM_UNIT_BATCHES``).
DEFAULT_HOUSEHOLDS = 16_000
DEFAULT_BATCH_SIZE = 2_000
DEFAULT_SEED = 20_261_229
DEFAULT_TARGET_SURFACE = "national_state"
#: How often the parent process reads the one-minute load average while the
#: worker runs.
LOAD_READING_SECONDS = 10.0
#: The fields of a result that say what work a run measured, and with which
#: packages. ``compare`` names those in which two runs differ; its ratios
#: measure one change only when it names none.
WORK_FIELDS = (
    "batch_size",
    "batches",
    "households",
    "packages",
    "seed",
    "target_specs",
    "target_specs_left_out",
    "target_surface",
)
DEFAULT_MAXIMUM_LOAD_AVERAGE = 10.0
#: The share of the US national target compilation's CPU time outside the JCT
#: reform passes, and the share in them, in the 2026-12-16 release.
TARGET_COMPILATION_OTHER_SHARE = 0.157
TARGET_COMPILATION_REFORM_SHARE = 0.843

#: Each synthetic household's state, and the number of congressional
#: districts it has from 2023, to give households district codes.
_STATE_DISTRICTS = {
    4: 9,
    6: 52,
    12: 28,
    13: 14,
    17: 17,
    25: 9,
    26: 13,
    34: 12,
    36: 26,
    37: 14,
    39: 15,
    42: 17,
    48: 38,
    51: 11,
    53: 10,
}
_PERSON_FLOAT_INPUTS = (
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "taxable_interest_income",
    "qualified_dividend_income",
    "real_estate_taxes",
    "charitable_cash_donations",
    "home_mortgage_interest",
    "student_loan_interest",
    "other_medical_expenses",
    "health_insurance_premiums",
    "self_employed_pension_contributions_desired",
    "traditional_ira_contributions_desired",
    "roth_ira_contributions_desired",
    "w2_wages_from_qualified_business",
    "unadjusted_basis_qualified_property",
)
_PERSON_BOOLEAN_INPUTS = ("is_disabled", "is_self_employed")


def synthetic_target_compilation_frame(n_households: int, *, seed: int):
    """A US ``Frame`` of ``n_households`` synthetic households.

    Each household has one tax unit, SPM unit and family; one or two adults,
    who share a marital unit; up to three children; and, in about one
    household in twenty, a 72-year-old parent who is the tax unit's dependent,
    with $4,800 of wages and $2,000 of desired traditional IRA contributions.
    Every member of such a household has a tax-unit role
    (``tax_unit_role_input``); the others leave the roles to policyengine-us.
    Each variable an 11-reform JCT compilation sets to zero is nonzero for
    some tax units: property taxes, medical expenses, charitable gifts,
    mortgage interest, self-employment income (qualified business income),
    self-employed health insurance premiums and pension contributions, the
    tax unit's HSA deduction, student loan interest, desired traditional and
    Roth IRA contributions and the SPM unit's childcare expenses. Tax units
    carry the two inputs IRS SOI target rows require, at policyengine-us
    2.180.7's defaults. Every value comes from ``numpy``'s generator seeded
    with ``seed``, so one seed gives the same frame on every checkout.
    """

    import numpy as np
    import pandas as pd

    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    if isinstance(n_households, bool) or not isinstance(n_households, int):
        raise TypeError("n_households must be an integer.")
    if n_households < 1:
        raise ValueError(f"n_households must be at least 1; got {n_households}.")
    generator = np.random.default_rng(seed)
    states = np.asarray(sorted(_STATE_DISTRICTS), dtype=np.int64)
    persons: list[dict[str, Any]] = []
    households: list[dict[str, Any]] = []
    tax_units: list[dict[str, Any]] = []
    spm_units: list[dict[str, Any]] = []

    def chance(probability: float) -> bool:
        return bool(generator.random() < probability)

    def amount(log_mean: float, log_sd: float) -> float:
        return float(round(generator.lognormal(log_mean, log_sd), 2))

    for household_number in range(1, n_households + 1):
        state = int(generator.choice(states))
        district = int(generator.integers(1, _STATE_DISTRICTS[state] + 1))
        n_adults = 1 + int(chance(0.55))
        n_children = int(generator.choice([0, 0, 1, 2, 3]))
        has_dependent_parent = chance(0.05)
        affluent = chance(0.15)
        households.append(
            {
                "household_id": household_number,
                "state_fips": state,
                "congressional_district_geoid": state * 100 + district,
            }
        )
        tax_units.append(
            {
                "tax_unit_id": household_number * 10,
                "health_savings_account_ald": 2_000.0 if chance(0.1) else 0.0,
            }
        )
        spm_units.append(
            {
                "spm_unit_id": household_number * 100,
                "spm_unit_pre_subsidy_childcare_expenses": (
                    6_000.0 if n_children > 0 and chance(0.4) else 0.0
                ),
            }
        )
        members: list[dict[str, Any]] = []
        for _ in range(n_adults):
            wages = (
                amount(10.6 + (1.2 if affluent else 0.0), 0.9) if chance(0.8) else 0.0
            )
            self_employed = chance(0.12)
            self_employment = amount(10.0, 1.0) if self_employed else 0.0
            earnings = wages + self_employment
            members.append(
                {
                    "role": "HEAD" if not members else "SPOUSE",
                    "age": float(generator.integers(22, 85)),
                    "employment_income_before_lsr": wages,
                    "self_employment_income_before_lsr": self_employment,
                    "taxable_interest_income": (
                        amount(6.0, 1.5) if chance(0.4) else 0.0
                    ),
                    "qualified_dividend_income": (
                        amount(7.0, 2.0) if chance(0.2) else 0.0
                    ),
                    "real_estate_taxes": amount(8.0, 0.6) if chance(0.6) else 0.0,
                    "charitable_cash_donations": (
                        amount(7.0, 1.2) if chance(0.4) else 0.0
                    ),
                    "home_mortgage_interest": (
                        amount(9.0, 0.6) if chance(0.35) else 0.0
                    ),
                    "student_loan_interest": (amount(6.5, 0.5) if chance(0.1) else 0.0),
                    "other_medical_expenses": (
                        amount(8.0, 1.0) if chance(0.15) else 0.0
                    ),
                    "health_insurance_premiums": (
                        amount(8.5, 0.5) if self_employed and chance(0.6) else 0.0
                    ),
                    "self_employed_pension_contributions_desired": (
                        min(0.2 * self_employment, 20_000.0)
                        if self_employed and chance(0.3)
                        else 0.0
                    ),
                    "traditional_ira_contributions_desired": (
                        min(amount(8.0, 0.5), 7_000.0)
                        if earnings > 0 and chance(0.12)
                        else 0.0
                    ),
                    "roth_ira_contributions_desired": (
                        min(amount(8.0, 0.5), 7_000.0)
                        if earnings > 0 and chance(0.08)
                        else 0.0
                    ),
                    "w2_wages_from_qualified_business": (
                        amount(10.0, 1.0) if self_employed and affluent else 0.0
                    ),
                    "unadjusted_basis_qualified_property": (
                        amount(11.0, 1.0) if self_employed and affluent else 0.0
                    ),
                    "is_disabled": chance(0.05),
                    "is_self_employed": self_employed,
                }
            )
        for _ in range(n_children):
            members.append(
                {"role": "DEPENDENT", "age": float(generator.integers(0, 17))}
            )
        if has_dependent_parent:
            members.append(
                {
                    "role": "DEPENDENT",
                    "age": 72.0,
                    "employment_income_before_lsr": 4_800.0,
                    "traditional_ira_contributions_desired": 2_000.0,
                }
            )
        for position, member in enumerate(members):
            adult = position < n_adults
            persons.append(
                {
                    "person_id": len(persons) + 1,
                    "person_household_id": household_number,
                    "person_tax_unit_id": household_number * 10,
                    "person_spm_unit_id": household_number * 100,
                    "person_family_id": household_number * 1_000,
                    # The adults share a marital unit; each dependent has one
                    # of its own.
                    "person_marital_unit_id": household_number * 10_000
                    + (0 if adult else position),
                    "age": member["age"],
                    **{
                        column: float(member.get(column, 0.0))
                        for column in _PERSON_FLOAT_INPUTS
                    },
                    **{
                        column: bool(member.get(column, False))
                        for column in _PERSON_BOOLEAN_INPUTS
                    },
                    "tax_unit_role_input": (
                        member["role"] if has_dependent_parent else "UNSPECIFIED"
                    ),
                }
            )
    person = pd.DataFrame(persons)
    household = pd.DataFrame(households).astype("int64")
    tax_unit = pd.DataFrame(tax_units)
    tax_unit["tax_unit_id"] = tax_unit["tax_unit_id"].astype("int64")
    # The tax-unit inputs IRS SOI rows require, at policyengine-us 2.180.7's
    # defaults.
    tax_unit["would_file_taxes_voluntarily"] = False
    tax_unit["takes_up_aca_if_eligible"] = True
    spm_unit = pd.DataFrame(spm_units)
    spm_unit["spm_unit_id"] = spm_unit["spm_unit_id"].astype("int64")
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": tax_unit,
            "spm_unit": spm_unit,
            "family": pd.DataFrame(
                {"family_id": household["household_id"].to_numpy() * 1_000}
            ),
            "marital_unit": pd.DataFrame(
                {
                    "marital_unit_id": np.unique(
                        person["person_marital_unit_id"].to_numpy()
                    )
                }
            ),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.full(n_households, 100.0, dtype=np.float64), WeightKind.DESIGN
            )
        },
    )


def _put_checkout_first(checkout: Path) -> None:
    """Import the packages of ``checkout`` ahead of any installed copy. A
    spawned process gets this process's ``sys.path``, so the worker imports
    them too."""

    sources = sorted(str(path) for path in (checkout / "packages").glob("*/src"))
    if not sources:
        raise SystemExit(f"{checkout} has no packages/*/src directories.")
    sys.path[:0] = [*sources, str(checkout)]


def _load_release_tool(checkout: Path):
    path = checkout / RELEASE_TOOL
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} is not a Python module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _national_target_specs(
    builder, ledger_facts: Path, target_surface: str
) -> tuple[tuple, list[str]]:
    """The target specs the national release compiles from ``ledger_facts``,
    with the release's default target settings, that ``target_surface`` keeps
    and synthetic households can be compiled for, and the measures of those
    they cannot.

    The release adds the humanitarian immigration stock specs to the
    registry's; they read the immigration stage's output columns
    (``immigration_status_str``, ``ssn_card_type``), which synthetic
    households don't have, so they are left out.
    """

    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed
    from microcosm.build.us_runtime.congressional_district_vintage import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )

    artifact = load_ledger_consumer_artifact(
        ledger_facts, expected_facts_sha256=load_us_chronicle_feed().facts_sha256
    )
    registry = builder.compile_us_fiscal_target_registry(
        artifact.facts,
        target_period=builder.PERIOD,
        congressional_district_vintage_crosswalk=(
            load_congressional_district_vintage_crosswalk(
                default_congressional_district_vintage_crosswalk_path()
            )
        ),
        age_targets=True,
    )
    registry, _ = builder.apply_us_medicaid_enrollment_substitutions(registry)
    left_out = sorted(
        spec.measure
        for spec in builder._humanitarian_immigration_stock_specs(
            time_period=builder.PERIOD
        )
    )
    kept, _ = builder._select_target_surface(registry.specs, target_surface)
    return tuple(kept), left_out


def _cpu_seconds_of(
    function: Callable[..., Any], record: Callable[[float, tuple, dict], None]
) -> Callable[..., Any]:
    """``function``, handing ``record`` the CPU seconds of each call with its
    arguments."""

    @functools.wraps(function)
    def timed(*args, **kwargs):
        started = time.process_time()
        try:
            return function(*args, **kwargs)
        finally:
            record(time.process_time() - started, args, kwargs)

    return timed


def _digest_columns(digest, columns: Mapping[str, Any]) -> None:
    import numpy as np

    for name, column in columns.items():
        values = np.ascontiguousarray(column)
        digest.update(f"{name}\0{values.dtype.str}\0{values.shape}\0".encode())
        digest.update(values.tobytes())


def _measure_worker(
    checkout: str,
    batch_files: Sequence[tuple[str, str]],
    target_specs: tuple,
    reforms: tuple[tuple[str, str], ...],
    n_batches: int,
    result_path: str,
) -> None:
    """Build one target compilation worker and run every unit on it."""

    started_wall = time.perf_counter()
    from microcosm.build.stage_resource_use import StageResourceRecorder

    recorder = StageResourceRecorder(run_id="target-compilation-benchmark")
    recorder.start_background_readings()
    recorder.start_stage("target_compilation_worker")

    import numpy as np

    builder = _load_release_tool(Path(checkout))
    pool_module = importlib.import_module(
        "microcosm.build.us_runtime.target_compilation_pool"
    )
    branches = hasattr(builder, "_jct_branch_income_tax")
    reform_measures = tuple(measure for measure, _ in reforms)
    batch_cpu = [0.0] * n_batches
    base_cpu = [0.0] * n_batches
    reform_cpu = {measure: [0.0] * n_batches for measure in reform_measures}
    system_cpu = {"worker": 0.0, "reform_systems": 0.0}

    def add_reform_cpu(measure: str, batch: int, seconds: float) -> None:
        reform_cpu[measure][batch - 1] += seconds

    if branches:
        builder._batch_target_columns = _cpu_seconds_of(
            builder._batch_target_columns,
            lambda seconds, args, kwargs: batch_cpu.__setitem__(
                kwargs["batch"] - 1, batch_cpu[kwargs["batch"] - 1] + seconds
            ),
        )
        builder._jct_branch_income_tax = _cpu_seconds_of(
            builder._jct_branch_income_tax,
            lambda seconds, args, kwargs: add_reform_cpu(
                kwargs["reform_spec"].measure, kwargs["batch"], seconds
            ),
        )
    else:
        builder._base_batch_household_columns = _cpu_seconds_of(
            builder._base_batch_household_columns,
            lambda seconds, args, kwargs: base_cpu.__setitem__(
                kwargs["batch"] - 1, base_cpu[kwargs["batch"] - 1] + seconds
            ),
        )
        builder._reform_batch_income_tax = _cpu_seconds_of(
            builder._reform_batch_income_tax,
            lambda seconds, args, kwargs: add_reform_cpu(
                kwargs["measure"], kwargs["batch"], seconds
            ),
        )
        worker_class = builder._TargetCompilationWorker
        worker_class._reform_system_for = _cpu_seconds_of(
            worker_class._reform_system_for,
            lambda seconds, args, kwargs: system_cpu.__setitem__(
                "reform_systems", system_cpu["reform_systems"] + seconds
            ),
        )

    started = time.process_time()
    worker = builder._TargetCompilationWorker(batch_files, target_specs)
    system_cpu["worker"] = time.process_time() - started
    units = pool_module.target_compilation_units(
        n_batches, reforms, refuse_population_aggregates=True
    )
    target_rows_digest = hashlib.sha256()
    reform_parts: dict[str, list[Any]] = {
        measure: [None] * n_batches for measure in reform_measures
    }
    base_income_tax: list[Any] = [None] * n_batches
    column_names: list[str] | None = None
    units_cpu = 0.0
    for unit in units:
        started = time.process_time()
        result = worker.run(unit)
        units_cpu += time.process_time() - started
        if result.failure is not None:
            raise RuntimeError(
                f"{unit.describe()} failed in the worker:\n{result.failure.traceback}"
            )
        if branches:
            batch_columns, batch_reform_income_tax = result.values
            _digest_columns(target_rows_digest, batch_columns)
            column_names = column_names or list(batch_columns)
            base_income_tax[unit.batch] = np.array(
                batch_columns["income_tax"], copy=True
            )
            for measure, values in batch_reform_income_tax.items():
                reform_parts[measure][unit.batch] = np.array(values, copy=True)
        elif unit.measure is None:
            (batch_columns,) = result.values
            _digest_columns(target_rows_digest, batch_columns)
            column_names = column_names or list(batch_columns)
            base_income_tax[unit.batch_start] = np.array(
                batch_columns["income_tax"], copy=True
            )
        else:
            for batch, values in zip(unit.batches, result.values, strict=True):
                reform_parts[unit.measure][batch] = np.array(values, copy=True)
        del result
    if branches:
        for batch in range(n_batches):
            base_cpu[batch] = batch_cpu[batch] - sum(
                reform_cpu[measure][batch] for measure in reform_measures
            )
    current_law_income_tax = np.concatenate(base_income_tax)
    reform_digests = {}
    households_changed = {}
    for measure, parts in reform_parts.items():
        if any(part is None for part in parts):
            raise RuntimeError(f"JCT reform {measure} did not score every batch.")
        reform_income_tax = np.ascontiguousarray(np.concatenate(parts))
        reform_digests[measure] = hashlib.sha256(
            reform_income_tax.tobytes()
        ).hexdigest()
        households_changed[measure] = int(
            np.count_nonzero(reform_income_tax != current_law_income_tax)
        )
    figures = recorder.end_stage("succeeded") or {}
    recorder.finish()
    recorder.stop()
    result = {
        "checkout": checkout,
        "scoring": (
            "branches of each batch's simulation"
            if branches
            else "a simulation per reform and batch"
        ),
        "units": [unit.describe() for unit in units],
        "base_cpu_seconds": base_cpu,
        "reform_cpu_seconds": reform_cpu,
        "system_build_cpu_seconds": system_cpu,
        "units_cpu_seconds": units_cpu,
        "worker_wall_seconds": time.perf_counter() - started_wall,
        "peak_footprint_bytes": figures.get("main_process_peak_footprint_bytes"),
        "footprint_readings": figures.get("footprint_readings"),
        # Bytes on macOS, kibibytes on Linux.
        "ru_maxrss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "target_row_columns": column_names or [],
        "target_rows_sha256": target_rows_digest.hexdigest(),
        "reform_income_tax_sha256": reform_digests,
        "households_whose_income_tax_the_reform_changes": households_changed,
    }
    Path(result_path).write_text(json.dumps(result, indent=2) + "\n")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Measure ``args.checkout``'s target compilation worker."""

    checkout = args.checkout.resolve()
    load_at_start = os.getloadavg()
    if load_at_start[0] >= args.maximum_load_average:
        raise SystemExit(
            f"The one-minute load average is {load_at_start[0]:.1f}, at or above "
            f"--maximum-load-average {args.maximum_load_average:g}; other "
            "processes would take CPU time from the worker. Try again later."
        )
    _put_checkout_first(checkout)
    builder = _load_release_tool(checkout)
    from microcosm.build.us_runtime.fiscal_targets import (
        US_JCT_TAX_EXPENDITURE_REFORMS,
    )
    from microcosm.build.us_runtime.household_batch_files import (
        new_household_batch_directory,
        remove_household_batch_directory,
    )
    from microcosm.build.us_runtime.household_batches import (
        household_position_batches,
    )

    target_specs, target_specs_left_out = (
        ((), [])
        if args.ledger_facts is None
        else _national_target_specs(builder, args.ledger_facts, args.target_surface)
    )
    reforms = tuple(
        (spec.measure, spec.neutralized_variable)
        for spec in US_JCT_TAX_EXPENDITURE_REFORMS
    )
    frame = synthetic_target_compilation_frame(args.households, seed=args.seed)
    household_ids = frame.table("household")["household_id"].to_numpy()
    batches = tuple(household_position_batches(frame.n("household"), args.batch_size))
    directory, made_parent = new_household_batch_directory(
        None, prefix="microcosm-target-compilation-benchmark-"
    )
    try:
        files = builder.HouseholdBatchFiles(
            directory,
            builder._target_compilation_batch_frames(frame, batches, household_ids),
            label=builder._TARGET_COMPILATION_BATCH_FILE_LABEL,
            writer=builder._TARGET_COMPILATION_BATCH_FILE_WRITER,
        )
        del frame
        with tempfile.TemporaryDirectory(
            prefix="microcosm-target-compilation-benchmark-result-"
        ) as result_directory:
            result_path = Path(result_directory) / "result.json"
            process = multiprocessing.get_context("spawn").Process(
                target=_measure_worker,
                args=(
                    str(checkout),
                    files.files,
                    target_specs,
                    reforms,
                    len(batches),
                    str(result_path),
                ),
            )
            process.start()
            highest_load_average = load_at_start[0]
            while process.is_alive():
                process.join(LOAD_READING_SECONDS)
                highest_load_average = max(highest_load_average, os.getloadavg()[0])
            if process.exitcode != 0:
                raise SystemExit(
                    f"The worker process ended with exit code {process.exitcode}."
                )
            result = json.loads(result_path.read_text())
    finally:
        remove_household_batch_directory(directory, made_parent)
    produced = set(result["target_row_columns"])
    reform_measures = {measure for measure, _ in reforms}
    result.update(
        {
            "households": args.households,
            "batch_size": args.batch_size,
            "batches": len(batches),
            "seed": args.seed,
            "ledger_facts": None
            if args.ledger_facts is None
            else str(args.ledger_facts),
            "target_surface": args.target_surface,
            "target_specs": len(target_specs),
            "target_specs_left_out": target_specs_left_out,
            "target_specs_without_a_column": sorted(
                spec.measure
                for spec in target_specs
                if spec.measure not in produced and spec.measure not in reform_measures
            ),
            "maximum_load_average": args.maximum_load_average,
            "load_average_at_start": list(load_at_start),
            "highest_load_average": highest_load_average,
            "load_average_at_end": list(os.getloadavg()),
            "python": sys.version.split()[0],
            "packages": _package_versions(),
        }
    )
    return result


def _package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in ("policyengine-us", "policyengine-core", "numpy", "pandas"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _print_report(result: Mapping[str, Any]) -> None:
    reform_cpu = result["reform_cpu_seconds"]
    print(f"Checkout: {result['checkout']}")
    print(f"JCT reforms scored in {result['scoring']}.")
    print(
        f"{result['households']:,} synthetic households (seed {result['seed']}) "
        f"in {result['batches']} batches of up to {result['batch_size']:,}; "
        f"{result['target_specs']:,} target specs of the "
        f"{result['target_surface']} surface, "
        f"{len(result['target_specs_without_a_column']):,} of them without a "
        "household column, and "
        f"{len(result['target_specs_left_out']):,} left out; "
        f"{len(result['units'])} pool units."
    )
    for batch, base in enumerate(result["base_cpu_seconds"]):
        reforms = sum(seconds[batch] for seconds in reform_cpu.values())
        print(
            f"Batch {batch + 1}/{result['batches']}: base pass {base:.2f} s CPU, "
            f"JCT reforms {reforms:.2f} s CPU"
        )
        for measure, seconds in reform_cpu.items():
            print(f"  {measure}: {seconds[batch]:.2f} s")
    systems = result["system_build_cpu_seconds"]
    print(
        f"Tax-benefit system builds: worker {systems['worker']:.2f} s CPU, "
        f"reform systems {systems['reform_systems']:.2f} s CPU"
    )
    print(
        f"Totals: base pass {sum(result['base_cpu_seconds']):.2f} s CPU, "
        f"JCT reforms {_reform_total(result):.2f} s CPU, all units "
        f"{result['units_cpu_seconds']:.2f} s CPU, worker "
        f"{result['worker_wall_seconds']:.1f} s elapsed"
    )
    print(
        f"Worker peak footprint: {result['peak_footprint_bytes']:,} bytes "
        f"({result['footprint_readings']:,} readings); ru_maxrss "
        f"{result['ru_maxrss']:,}"
    )
    print(f"Target rows SHA-256: {result['target_rows_sha256']}")
    changed = result["households_whose_income_tax_the_reform_changes"]
    for measure, digest in result["reform_income_tax_sha256"].items():
        print(
            f"  {measure} income tax SHA-256: {digest} "
            f"({changed[measure]:,} households' income tax changed)"
        )
    print(
        "Load average at start and end: "
        + ", ".join(f"{value:.2f}" for value in result["load_average_at_start"])
        + "; "
        + ", ".join(f"{value:.2f}" for value in result["load_average_at_end"])
        + f"; highest one-minute reading {result['highest_load_average']:.2f}"
    )


def _reform_total(result: Mapping[str, Any]) -> float:
    return sum(sum(seconds) for seconds in result["reform_cpu_seconds"].values())


def compare(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """``after``'s reform CPU time and peak footprint over ``before``'s, the
    target compilation share the ratio gives, and whether every digest is
    equal. It also names the work fields (:data:`WORK_FIELDS`) the two runs
    differ in, the runs whose one-minute load average reached their
    ``--maximum-load-average`` at any reading through the run, and the runs
    written before the script recorded those readings."""

    reform_ratio = _reform_total(after) / _reform_total(before)
    runs = (("before", before), ("after", after))
    return {
        "reform_cpu_ratio": reform_ratio,
        "target_compilation_share": TARGET_COMPILATION_OTHER_SHARE
        + TARGET_COMPILATION_REFORM_SHARE * reform_ratio,
        "peak_footprint_ratio": after["peak_footprint_bytes"]
        / before["peak_footprint_bytes"],
        "target_rows_equal": before["target_rows_sha256"]
        == after["target_rows_sha256"],
        "reform_income_tax_unequal": sorted(
            measure
            for measure in set(before["reform_income_tax_sha256"])
            | set(after["reform_income_tax_sha256"])
            if before["reform_income_tax_sha256"].get(measure)
            != after["reform_income_tax_sha256"].get(measure)
        ),
        "work_differs_in": [
            field for field in WORK_FIELDS if before.get(field) != after.get(field)
        ],
        "runs_at_or_above_their_load_limit": [
            name
            for name, run in runs
            if _has_load_readings(run)
            and max(run["highest_load_average"], run["load_average_at_end"][0])
            >= run["maximum_load_average"]
        ],
        "runs_without_load_readings": [
            name for name, run in runs if not _has_load_readings(run)
        ],
    }


def _has_load_readings(result: Mapping[str, Any]) -> bool:
    return "maximum_load_average" in result and "highest_load_average" in result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkout",
        type=Path,
        default=REPOSITORY,
        help="The repository whose release tool and packages to measure "
        "(default: the one this script is in).",
    )
    parser.add_argument(
        "--ledger-facts",
        type=Path,
        default=None,
        help="The Chronicle feed us/chronicle_feed.json pins. Without it the "
        "worker gets no target spec.",
    )
    parser.add_argument("--households", type=int, default=DEFAULT_HOUSEHOLDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--target-surface",
        default=DEFAULT_TARGET_SURFACE,
        help="The release's --target-surface whose specs the worker gets "
        f"(default: {DEFAULT_TARGET_SURFACE}).",
    )
    parser.add_argument(
        "--maximum-load-average",
        type=float,
        default=DEFAULT_MAXIMUM_LOAD_AVERAGE,
        help="Refuse to start at or above this one-minute load average.",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Write the results as JSON here."
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="Compare two --output files instead of measuring.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.compare is not None:
        before, after = (json.loads(path.read_text()) for path in args.compare)
        print(json.dumps(compare(before, after), indent=2))
        return 0
    result = run(args)
    _print_report(result)
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
