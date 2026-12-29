"""List counties whose county SOI AGI row R2 would build empty (pre-check).

The ACS local release (R2, ``tools/build_us_acs_local_release.py``) builds a
county's IRS SOI rows in ``attach_surface`` from the stored entries of the
state SOI rows for the county's households (``split_state_rows``). The state
AGI row stores no zero, so when every household of a county stores
zero filer AGI the county's AGI row is empty. ``attach_surface`` then refuses the
run, after the materialize stage's engine pass (microcosm#1630 review,
finding 1). On a county SOI surface R2's minimum support now also moves
households with an AGI into such a county, and refuses one it cannot fill
before the engine pass (microcosm#1661).

This check runs on the staging H5 (R1's output) and its summary, before R2.
It computes the value R2 stores, with R2's own functions and the engine:

- It loads the staging frame as R2's materialize stage does
  (``_load_staging_frame``), holds back the formula-owned columns
  (``project_input_only``) and fills the reviewed nulls with the engine
  defaults (``fill_reviewed_nulls``, which refuses what R2 refuses).
- It runs simulations of at most ``--batch`` households within each
  ``--hh-chunk`` chunk. The state SOI row sums each household's
  ``adjusted_gross_income`` over units with ``files_return_for_aca_ptc``,
  including returns filed only for a positive premium tax credit (#1644).
  A household with income but no return contributes zero.
- The engine counts only the positive income sources of a tax unit's head
  and spouse (``irs_gross_income``), and only an adult can be a head or a
  spouse. A household whose income is all on dependents, or on a tax unit
  without an adult, has an AGI of 0 unless a deduction makes it negative.
- Use R2's ``--feed`` and ``--seed`` on staging frames with missing take-up
  inputs. The check runs R2's ACS, SSI/Medicaid and ACA assignments in order
  before projection. Filing reads EITC take-up directly through EITC and
  reaches other programs through the refundable child tax credit's liability
  limit. The 2024 dependency graph reaches all stage-filled never-default
  columns, so the check cannot drop any of them to bypass a null.
  ``agi_engine_inputs`` follows both variables' dependencies, including helper
  reads, excluding formulas that read nothing in the year without a reform.
- With ``--puma-ladder`` it applies R2's own minimum-support moves
  (``plan_minimum_support`` with ``--county-min-support``, default R2's 3,
  and the AGI it computed, as R2 passes its own) and takes the county list
  from the ladder, as R2 does.
- A county is **at risk** when it has households but none with a nonzero AGI
  as R2 stores it (float32). A nonzero stored AGI also implies a return.
- R2's ``check_support`` runs after take-up and before the main engine pass.
  It refuses the run when a household names a county outside the ladder
  or a ladder county has no household-universe record after the
  minimum-support moves. With ``--puma-ladder`` the check lists both
  (``counties_outside_ladder``, ``unsupported_counties``) with R2's set
  rules, and, as R2 does, moves no household when a county is outside the
  ladder.

The check needs memory for the full staging frame, as R2's materialize stage
does. With ``--feed``, it runs the take-up passes before AGI and filing.

Exit status 0: no county at risk and none that R2 refuses. Exit status 2: at
least one county at risk after R2's minimum-support moves; the JSON report
(``--out``) lists them. R2 refuses such a county: before its engine pass on a
county SOI surface with minimum support on, else after it, when its AGI row
is empty. Exit status 3: R2 would refuse the run in materialize before its
engine pass (a county outside the ladder, or without a household-universe
record); fix the staging file or the ladder first. Status 3 takes precedence
over 2 and needs ``--puma-ladder``.

Usage::

    python tools/check_us_acs_county_agi_support.py \\
        --h5 <run>/acs_multispine_staging.h5 \\
        --feed <ledger-feed> --seed 0 \\
        --county-column county_fips_2023 \\
        --puma-ladder build/us/us_puma_ladder_2020.npz \\
        --out <run>/county_agi_support.json

``--staging-summary`` defaults to the H5 path with ``.summary.json``, as in
R2.
"""

# No ``from __future__ import annotations``: test loaders run this file
# without registering it in ``sys.modules``.
import argparse
import gc
import importlib.util
import json
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import check_us_acs_local_reviewed_fills as reviewed_fills  # noqa: E402
import us_acs_local_county_surface as county_surface  # noqa: E402

from microcosm.build.us_runtime.household_batch_files import (  # noqa: E402
    remove_leftover_batch_directories,
)
from microcosm.data.us_engine_variables import (  # noqa: E402
    SOI_FILER_VARIABLE,
    require_soi_filer_inputs,
)
from microcosm.frame import Frame  # noqa: E402

TOOL = "tools/check_us_acs_county_agi_support.py"
ISSUE = "microcosm#922"
#: The state SOI AGI row sums this variable across filing units.
AGI_VARIABLE = "adjusted_gross_income"
EXIT_AT_RISK = 2
#: R2's ``check_support`` refuses the run, before its engine pass.
EXIT_R2_REFUSES = 3
#: Households per engine chunk for AGI and the filing decision.
DEFAULT_HH_CHUNK = county_surface.DEFAULT_MATERIALIZE_HH_CHUNK
DEFAULT_BATCH = county_surface.DEFAULT_MATERIALIZE_BATCH
_RELEASE_TOOL = _TOOLS / "build_us_acs_local_release.py"
#: The start of the name of the directory beside the staging H5 that holds
#: the take-up steps' batch files while ``--feed`` replays them (tracker task
#: 3.1 · 7). Its own name, so that removing what a killed pre-check left
#: touches no other run's batch files.
COUNTY_AGI_TAKE_UP_BATCH_DIRECTORY = "county_agi_take_up_batches"


def _release_tool():
    """R2's module, for its loader, projection, fill and constants."""

    spec = importlib.util.spec_from_file_location(
        "build_us_acs_local_release_for_agi_check", _RELEASE_TOOL
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Read(BaseException):
    """A probed formula touched its population.

    A ``BaseException``, so that a formula's own ``except Exception`` cannot
    hide the read.
    """


class _NoReformSimulation:
    """The simulation of an engine pass without a reform, as R2's and this
    check's are: in policyengine-core 3.49.44 it does not compare with current
    law, so ``compares_with_current_law`` is False and ``baseline`` is None.
    Any other attribute is a read.
    """

    baseline = None
    compares_with_current_law = False

    def __init__(self, population: "_ReadRefusingPopulation") -> None:
        self._population = population

    def __getattr__(self, name: str) -> Any:
        self._population.touched = True
        raise _Read


class _ReadRefusingPopulation:
    """A population for probing a formula: anything but its size is a read.

    ``count``, ``empty_array`` and ``filled_array`` give one entity's array
    without reading a variable, and ``simulation`` is that of a pass without
    a reform (:class:`_NoReformSimulation`). Any other call or attribute
    records a read and raises ``_Read``.
    """

    count = 1

    def __init__(self) -> None:
        self.touched = False

    @property
    def simulation(self) -> _NoReformSimulation:
        return _NoReformSimulation(self)

    def empty_array(self) -> np.ndarray:
        return np.zeros(1)

    def filled_array(self, value: Any, dtype: Any = None) -> np.ndarray:
        return np.full(1, value, dtype=dtype)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.touched = True
        raise _Read

    def __getattr__(self, name: str) -> Any:
        self.touched = True
        raise _Read


def _reads_nothing(variable: Any, period: Any, parameters: Any) -> bool:
    """Whether the engine computes ``variable`` in ``period`` without a read.

    It reads nothing when no formula, ``adds`` or ``subtracts`` is in force
    then, or when the formula in force returns before it touches its
    population. The formula runs as the engine runs it, on the engine's
    parameters and in a pass without a reform, so when it reads comes from
    the engine: in policyengine-us 2.145.3, ``charitable_contributions_ald``
    returns 0 in a year whose above-the-line deductions leave it out, and the
    labor supply and capital gains behavioral responses return 0 when the
    simulation does not compare with current law. Anything else, an error included, counts as
    a read.
    """

    formula = variable.get_formula(period)
    if formula is None:
        return not variable.adds and not variable.subtracts
    population = _ReadRefusingPopulation()
    try:
        if formula.__code__.co_argcount == 2:
            formula(population, period)
        else:
            formula(population, period, parameters)
    except _Read:
        return False
    except Exception:  # noqa: BLE001 - an error does not show that nothing is read
        return False
    return not population.touched


def _year_periods(variable: Any, year: int) -> list[Any] | None:
    """The periods in which the engine computes ``variable`` for ``year``.

    None for a variable defined over another period: it is not probed.
    """

    from policyengine_core.periods import MONTH, YEAR
    from policyengine_core.periods import period as engine_period

    if variable.definition_period == YEAR:
        return [engine_period(str(year))]
    if variable.definition_period == MONTH:
        return [engine_period(f"{year}-{month:02d}") for month in range(1, 13)]
    return None


def agi_engine_inputs(
    index: Any, period: int | None = None, *, system: Any = None
) -> frozenset[str]:
    """The engine inputs used to compute AGI and decide who files.

    The year-specific dependency graph is conservative. A formula can
    read an input without changing a given unit's decision.
    """

    return _engine_inputs(
        index, (AGI_VARIABLE, SOI_FILER_VARIABLE), period, system=system
    )


def _engine_inputs(
    index: Any, roots: Sequence[str], period: int | None, *, system: Any = None
) -> frozenset[str]:
    """Return the input leaves reachable from the given outputs.

    ``index`` is a ``PolicyEngineUSVariableMetadataIndex`` (or a stand-in
    with ``variable_dependency_closure``). Without ``period`` this is the
    union of the static closures. With ``period`` (a year), a formula that
    reads nothing in that year (``_reads_nothing``) passes on none of its
    reads but its ``defined_for`` variable, which the engine computes before
    the formula. ``system`` is the engine's tax-benefit system, by default
    policyengine-us's. The check passes an index with ``follow_helpers``, so
    the reads inside the engine's helper functions count too.
    """

    closures = [index.variable_dependency_closure(name) for name in roots]
    inputs = frozenset(name for closure in closures for name in closure.input_leaves)
    if period is None:
        return inputs
    if system is None:
        from policyengine_us import CountryTaxBenefitSystem

        system = CountryTaxBenefitSystem()
    idle: dict[str, str | None] = {}
    for name in {name for closure in closures for name in closure.formula_nodes}:
        variable = system.variables.get(name)
        periods = None if variable is None else _year_periods(variable, int(period))
        if periods and all(
            _reads_nothing(variable, each, system.parameters) for each in periods
        ):
            idle[name] = variable.defined_for
    dependencies: dict[str, set[str]] = defaultdict(set)
    for closure in closures:
        for consumer, target in closure.edges:
            if consumer not in idle or target == idle[consumer]:
                dependencies[consumer].add(target)
    reached: set[str] = set()
    pending = [closure.root for closure in closures]
    while pending:
        node = pending.pop()
        if node not in reached:
            reached.add(node)
            pending.extend(dependencies[node] - reached)
    return inputs.intersection(reached)


def hold_back_null_runtime_columns(
    frame: Frame,
    *,
    never_default_filled: Collection[tuple[str, str]],
    stage_filled: Collection[tuple[str, str]],
    agi_inputs: Collection[str],
) -> tuple[Frame, dict[str, list[str]]]:
    """Drop the null never-default columns that R2's stages fill first.

    R2's stages fill the ``stage_filled`` columns on the ACS rows before its
    fill step, and the fill step refuses any null left in a never-default
    column. So the check holds back a null column only when an R2 stage fills
    it, every null is on an ACS row (the ``<entity>_spine`` tag) and neither
    AGI nor filing reads it. Refuse every other never-default null.
    """

    from microcosm.build.us_runtime.base_pool import spine_column

    agi_inputs = frozenset(agi_inputs)
    stage_filled = frozenset(stage_filled)
    held: dict[str, list[str]] = {}
    tables = {}
    refused = []
    for entity in frame.entities:
        table = frame.table(entity)
        tag = spine_column(entity)
        null = []
        for column in sorted(
            column
            for owner, column in never_default_filled
            if owner == entity
            and column in table.columns
            and table[column].isna().any()
        ):
            name = f"{entity}.{column}"
            missing = table[column].isna()
            if (entity, column) not in stage_filled:
                refused.append(f"{name}: no R2 stage fills it (re-run staging)")
            elif tag not in table.columns:
                refused.append(f"{name}: no {tag} column places its null rows")
            elif off := int((missing & table[tag].ne(county_surface.ACS_SPINE)).sum()):
                refused.append(
                    f"{name}: null on {off} non-ACS row(s); R2's stages fill "
                    "the ACS rows only"
                )
            elif column in agi_inputs:
                refused.append(
                    f"{name}: the SOI AGI or filing decision reads it (use R2's --feed and --seed)"
                )
            else:
                null.append(column)
        if null:
            held[entity] = null
            table = table.drop(columns=null)
        tables[entity] = table
    if refused:
        raise SystemExit(
            f"Cannot check county SOI support with these unresolved nulls: {'; '.join(refused)}."
        )
    if not held:
        return frame, held
    weights = {entity: frame.weights_for(entity) for entity in frame.weighted_entities}
    held_frame = Frame(
        tables, frame.schema, weights, frame.strata, mass_log=frame.mass_log
    )
    return held_frame, held


def household_agi(
    frame: Frame,
    summary_path: Path,
    *,
    release: Any,
    period: int | None = None,
    hh_chunk: int = DEFAULT_HH_CHUNK,
    batch: int = DEFAULT_BATCH,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Each household's AGI as R2's SOI materializer stores it.

    Returns the household sum of filers' ``adjusted_gross_income`` in the order of
    ``frame``'s household table, and a JSON-ready receipt. ``release`` is
    R2's module (``_release_tool()``).
    """

    from policyengine_us import CountryTaxBenefitSystem

    from microcosm.frame.adapters.policyengine_us import (
        PolicyEngineUSVariableMetadataIndex,
    )

    period = release.PERIOD if period is None else int(period)
    system = CountryTaxBenefitSystem()
    require_soi_filer_inputs(system, frame.table("tax_unit"))
    agi_inputs = agi_engine_inputs(
        PolicyEngineUSVariableMetadataIndex(follow_helpers=True),
        period,
        system=system,
    )
    projected, formula_owned = release.project_input_only(frame, period=period)
    projected, held = hold_back_null_runtime_columns(
        projected,
        never_default_filled=release.NEVER_DEFAULT_FILLED,
        stage_filled=reviewed_fills.stage_filled_never_default(release),
        agi_inputs=agi_inputs,
    )
    projected, fills, drift = release.fill_reviewed_nulls(
        projected, summary_path, manifest_path=None, period=period, system=system
    )
    agi = release._chunked_soi_agi(
        projected, period=period, hh_chunk=hh_chunk, batch=batch
    )
    return agi, {
        "variable": AGI_VARIABLE,
        "aggregation": "household sum over filing tax units",
        "period": period,
        "engine_version": release._installed_engine_version(),
        "households_per_chunk": int(hh_chunk),
        "households_per_batch": int(batch),
        "chunks": (len(agi) + hh_chunk - 1) // hh_chunk,
        "formula_owned_columns_held_back": sum(len(c) for c in formula_owned.values()),
        "null_runtime_columns_held_back": held,
        "agi_engine_inputs": len(agi_inputs),
        "reviewed_fill_columns": len(fills),
        "reviewed_fill_count_drift": len(drift),
    }


def county_agi_report(
    households: pd.DataFrame,
    nonzero_agi: np.ndarray,
    *,
    county_column: str,
    county_populations: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Per-county household counts, the counties at risk and R2's refusals.

    ``nonzero_agi`` flags the households (in ``households`` order) whose AGI
    R2 would store as nonzero; the ``households_with_agi_income`` keys count
    them. ``county_populations`` (the ladder's, as R2 uses) sets the county
    list; without it the list is the counties the households name, and
    ``counties_outside_ladder`` and ``unsupported_counties`` are None (not
    checked). With it, they are what R2's ``check_support`` refuses: counties
    the households name that are not in the ladder, and ladder counties
    without a household-universe record (``support_universe``).
    """

    codes = county_surface.county_codes(households, county_column=county_column)
    support = county_surface.support_universe(households)
    totals, supporting, with_income = (defaultdict(int) for _ in range(3))
    for code, supports, earns in zip(
        codes.tolist(), support.tolist(), np.asarray(nonzero_agi).tolist(), strict=True
    ):
        totals[code] += 1
        supporting[code] += int(supports)
        with_income[code] += int(earns)
    if county_populations is None:
        counties = sorted(totals)
        ladder = None
    else:
        counties = sorted(
            int(code) for code, value in county_populations.items() if float(value) > 0
        )
        ladder = {int(code) for code in county_populations}
    at_risk, no_household, thin = [], [], []
    rows = {}
    for code in counties:
        record = {
            "households": totals.get(code, 0),
            "supporting_households": supporting.get(code, 0),
            "households_with_agi_income": with_income.get(code, 0),
        }
        rows[f"{code:05d}"] = record
        if record["households"] == 0:
            no_household.append(f"{code:05d}")
        elif record["households_with_agi_income"] == 0:
            at_risk.append(f"{code:05d}")
        elif (
            record["households_with_agi_income"]
            < county_surface.DEFAULT_COUNTY_MIN_SUPPORT
        ):
            thin.append(f"{code:05d}")
    # R2's check_support compares with every ladder county, whatever its
    # population.
    outside = unsupported = None
    if ladder is not None:
        outside = sorted(set(totals) - ladder)
        unsupported = sorted(ladder - {code for code, n in supporting.items() if n})
    return {
        "county_column": county_column,
        "counties": len(counties),
        "households": int(len(households)),
        "households_with_agi_income": int(np.asarray(nonzero_agi).sum()),
        "at_risk": at_risk,
        "at_risk_detail": {code: rows[code] for code in at_risk},
        "no_household": no_household,
        "fewer_than_min_support_with_agi_income": thin,
        "counties_outside_ladder": (
            None if outside is None else [f"{code:05d}" for code in outside]
        ),
        "unsupported_counties": (
            None if unsupported is None else [f"{code:05d}" for code in unsupported]
        ),
        "by_county": rows,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "List counties whose county SOI AGI row R2 would build empty: "
            "counties with households but none with a nonzero AGI, computed "
            "with R2's own fill and engine path."
        )
    )
    parser.add_argument(
        "--h5", required=True, type=Path, help="Staging H5 (R1 output)."
    )
    parser.add_argument(
        "--staging-summary",
        type=Path,
        help=(
            "R1's staging summary, for the reviewed-null fills (default: the "
            "H5 path with .summary.json, as in R2)."
        ),
    )
    parser.add_argument(
        "--county-column",
        default=county_surface.COUNTY_COLUMN_2023,
        choices=county_surface.COUNTY_FIPS_COLUMNS,
        help="R2's --county-column (default county_fips_2023).",
    )
    parser.add_argument(
        "--puma-ladder",
        type=Path,
        help=(
            "R2's PUMA ladder. With it, the check takes the county list from "
            "the ladder, applies R2's minimum-support moves first and lists "
            "the counties R2 refuses (exit status 3)."
        ),
    )
    parser.add_argument(
        "--county-min-support",
        type=int,
        default=county_surface.DEFAULT_COUNTY_MIN_SUPPORT,
        help=(
            "R2's --county-min-support (default "
            f"{county_surface.DEFAULT_COUNTY_MIN_SUPPORT}); used only with --puma-ladder."
        ),
    )
    parser.add_argument(
        "--hh-chunk",
        type=int,
        default=DEFAULT_HH_CHUNK,
        help=f"Households per engine chunk (default {DEFAULT_HH_CHUNK:,}).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Maximum households per AGI simulation (default {DEFAULT_BATCH:,}).",
    )
    parser.add_argument(
        "--feed",
        type=Path,
        help="R2 ledger feed to fill staging take-up inputs before checking AGI.",
    )
    parser.add_argument(
        "--expect-feed-sha256",
        help=(
            "Require --feed to match the SHA-256 pinned for R2. For a feed "
            "directory, this pins consumer_facts.jsonl. The loader then checks "
            "manifest.json against those facts."
        ),
    )
    parser.add_argument(
        "--seed", type=int, help="R2 build seed for take-up (default 0)."
    )
    parser.add_argument("--out", type=Path, help="JSON report path.")
    args = parser.parse_args(argv)
    if args.expect_feed_sha256 is not None and args.feed is None:
        parser.error("--expect-feed-sha256 requires --feed")
    if args.seed is not None and args.feed is None:
        parser.error("--seed requires --feed")
    if args.seed is None:
        args.seed = 0
    if min(args.batch, args.hh_chunk) <= 0:
        parser.error("--batch and --hh-chunk must be positive")
    return args


def ladder_support(
    households: pd.DataFrame,
    ladder_path: Path,
    *,
    county_column: str,
    county_min_support: int,
    household_agi: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[int, float], dict[str, Any] | None]:
    """R2's ladder county populations and minimum-support moves.

    Returns ``(households, county_populations, support)``: the households
    after the moves, as ``check_support`` rewrites them, and the moves'
    receipt (None when nothing was planned). As in R2, no household moves
    when one names a county outside the ladder; R2 then refuses the run.
    With ``household_agi`` (in ``households`` order) the moves include R2's
    SOI support moves (microcosm#1661).
    """

    from microcosm.build.us_runtime.puma_ladder import load_us_puma_ladder

    ladder = load_us_puma_ladder(ladder_path)
    populations = county_surface.with_county_populations(
        ladder, {}, {"county": True}, county_column=county_column
    )["county"]
    codes = county_surface.county_codes(households, county_column=county_column)
    outside = {int(code) for code in codes.tolist()} - {
        int(code) for code in populations
    }
    needed = county_surface.unsupported_counties(
        households, populations, county_column=county_column
    )
    support = None
    if county_min_support > 0 and not outside and (needed or household_agi is not None):
        overlaps = county_surface.county_puma_overlaps(ladder_path, county_column)
        moves, support = county_surface.plan_minimum_support(
            households,
            populations,
            overlaps,
            county_column=county_column,
            per_county=county_min_support,
            household_agi=household_agi,
        )
        households = county_surface.apply_support_moves(
            households,
            moves,
            county_column=county_column,
            columns=support["rewritten_columns"],
        )
    return households, populations, support


def exit_status(report: Mapping[str, Any]) -> int:
    """3 when R2's ``check_support`` refuses the run, else 2 when one is at risk."""

    if report.get("counties_outside_ladder") or report.get("unsupported_counties"):
        return EXIT_R2_REFUSES
    return EXIT_AT_RISK if report["at_risk"] else 0


def _copy_feed(
    feed: Path, directory: Path, *, release, expected_sha256: str | None
) -> tuple[Path, str, str | None]:
    """Copy the files the Ledger loader reads and return the copy and its hashes."""
    facts = county_surface.feed_path(feed)
    copied_facts = directory / facts.name
    copied_facts.write_bytes(facts.read_bytes())
    facts_sha256 = release._sha256(copied_facts)
    if expected_sha256 is not None and facts_sha256 != expected_sha256:
        raise SystemExit(
            f"feed sha256 mismatch for {feed}. Expected {expected_sha256}, "
            f"got {facts_sha256}."
        )
    if facts == feed:
        return copied_facts, facts_sha256, None

    manifest = directory / "manifest.json"
    try:
        manifest_bytes = (feed / manifest.name).read_bytes()
    except FileNotFoundError:
        # Keep the loader's diagnostic for the original directory.
        raise FileNotFoundError(
            f"Ledger consumer artifact has no manifest.json: {feed}"
        ) from None
    manifest.write_bytes(manifest_bytes)
    return directory, facts_sha256, release._sha256(manifest)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.time()
    summary_path = args.staging_summary or args.h5.with_suffix(".summary.json")
    if not summary_path.exists():
        raise SystemExit(
            f"Staging summary not found at {summary_path}; the reviewed-null "
            "fills need its reviewed_engine_input_nulls register."
        )
    release = _release_tool()
    feed_sha256 = feed_manifest_sha256 = None
    if args.feed is None:
        frame = release._load_staging_frame(args.h5)
    else:
        # As materialize does (tracker task 3.1 · 7): the take-up steps run on
        # the columns they read, and their engine runs read every other
        # column from the staging H5 in household batches, so the file is
        # hashed first and every read refuses other bytes.
        staging_sha256 = release._sha256(args.h5)
        # Staging can replace the feed, even temporarily. Hash and compile
        # the same private copy, including the manifest the loader verifies.
        with tempfile.TemporaryDirectory() as directory:
            feed, feed_sha256, feed_manifest_sha256 = _copy_feed(
                args.feed,
                Path(directory),
                release=release,
                expected_sha256=args.expect_feed_sha256,
            )
            frame = release._load_staging_columns(
                args.h5,
                release._materialize_columns(),
                expected_sha256=staging_sha256,
            )
            # Take-up reads the full registry before selection and needs
            # only the main feed, not county or ladder rows.
            surface = release.state_admin_surface(
                feed, ["medicaid", release.ACA_FAMILY]
            )
            compiled = (surface.compiled_registry, surface.ri_substitutions)
            ssi_medicaid = release.acs_local_ssi_medicaid_take_up_targets(
                feed, compiled=compiled
            )
            aca = release.acs_local_aca_take_up_targets(feed, compiled=compiled)
            del compiled, surface
        # As in R2, assign take-up on every household before the AGI chunks.
        frame, _ = release._with_local_take_up(frame, seed=args.seed)
        # One context for both take-up steps' engine runs, with no request
        # to plan a pool: every run computes its batches in this process
        # (tracker task 3.1 · 5), from batch files in a new directory beside
        # the staging H5, removed when the steps are done (tracker task
        # 3.1 · 7). A killed pre-check leaves its directory behind, a copy
        # of every column of its households that the free-disk check would
        # count as used, so those are removed first.
        for leftover in remove_leftover_batch_directories(
            args.h5.parent, prefix=COUNTY_AGI_TAKE_UP_BATCH_DIRECTORY
        ):
            print(
                f"removed the take-up batch files a killed pre-check left: {leftover}",
                flush=True,
            )
        with (
            tempfile.TemporaryDirectory(
                prefix=COUNTY_AGI_TAKE_UP_BATCH_DIRECTORY, dir=args.h5.parent
            ) as batch_parent,
            release._TakeUpEngineRuns(
                staging_h5=args.h5,
                staging_sha256=staging_sha256,
                summary_path=summary_path,
                hh_chunk=args.hh_chunk,
                batch_parent=Path(batch_parent),
            ) as take_up_engine,
        ):
            frame, _ = release._with_local_ssi_medicaid_take_up(
                frame, seed=args.seed, targets=ssi_medicaid, engine=take_up_engine
            )
            frame, _ = release._with_local_aca_take_up(
                frame, seed=args.seed, targets=aca, engine=take_up_engine
            )
        # The AGI pass reads every stored column of the households.
        with release._open_staging_households(
            args.h5, expected_sha256=staging_sha256
        ) as staging:
            frame = release._with_stored_columns(staging, frame, staging_h5=args.h5)
    households = frame.table("household")
    agi, engine = household_agi(
        frame, summary_path, release=release, hh_chunk=args.hh_chunk, batch=args.batch
    )
    del frame
    gc.collect()
    # R2 stores the household measures as float32 and keeps only nonzeros.
    nonzero = agi.astype(np.float32) != 0
    populations = None
    support = None
    if args.puma_ladder is not None:
        households, populations, support = ladder_support(
            households,
            args.puma_ladder,
            county_column=args.county_column,
            county_min_support=args.county_min_support,
            household_agi=agi,
        )
    report = county_agi_report(
        households,
        nonzero,
        county_column=args.county_column,
        county_populations=populations,
    )
    report.update(
        {
            "tool": TOOL,
            "issue": ISSUE,
            "h5": str(args.h5),
            "staging_summary": str(summary_path),
            "agi_engine": engine,
            "feed": str(args.feed) if args.feed is not None else None,
            "feed_sha256": feed_sha256,
            "feed_manifest_sha256": feed_manifest_sha256,
            "expect_feed_sha256": args.expect_feed_sha256,
            "seed": args.seed if args.feed is not None else None,
            "minimum_support": (
                None
                if support is None
                else {
                    "households_per_county": args.county_min_support,
                    "moves": len(support.get("moves", [])),
                    "moves_sha256": support.get("moves_sha256"),
                    "moved_counties": support.get("moved_counties", []),
                    "soi_support": support.get("soi_support"),
                }
            ),
            "seconds": round(time.time() - started, 1),
        }
    )
    status = exit_status(report)
    report["exit_status"] = status
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    summary = {
        key: report[key]
        for key in (
            "county_column",
            "counties",
            "households",
            "households_with_agi_income",
            "at_risk",
            "at_risk_detail",
            "no_household",
            "fewer_than_min_support_with_agi_income",
            "counties_outside_ladder",
            "unsupported_counties",
            "exit_status",
            "seconds",
        )
    }
    if feed_sha256 is not None:
        summary["feed_sha256"] = feed_sha256
    if feed_manifest_sha256 is not None:
        summary["feed_manifest_sha256"] = feed_manifest_sha256
    print(json.dumps(summary, indent=2, sort_keys=True))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
