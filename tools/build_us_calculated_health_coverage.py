#!/usr/bin/env python3
"""Calculate each person's public coverage, Marketplace coverage and SSI for a US H5.

``tools/build_us_meps_medical_spending.py`` matches people to MEPS respondents on
the coverage PolicyEngine-US gives them, not on what they told the CPS. This tool
runs the engine for it and writes to ``--out``:

- ``calculated_health_coverage.parquet``: one row per person, keyed by
  ``person_id``, with the variables of :data:`VARIABLES` for the H5's own year, and
  ``marketplace_enrolled`` if the H5 says who takes up a full-price Marketplace plan;
- ``calculated_health_coverage_receipt.json``: the H5's SHA-256, the engine that
  ran, and the weighted people each variable counts.

Run it with the policyengine-us version the build was calibrated with, which its
``release_manifest.json`` names under ``built_with_model_package``. The weights were
fitted to that version's enrollment, and a later version can enroll many more or
fewer people. That version can be older than microcosm's own pin, so the tool needs
only ``microcosm.data`` and ``tools/`` beside the engine::

    python tools/build_us_calculated_health_coverage.py \\
        --dataset microcosm_us_2024.h5 --engine-version 2.145.3 --out DIRECTORY

The engine runs in batches of whole households, with the release's SPM selection,
as ``tools/us_household_measures.py`` does. Each batch is saved as it ends, in a folder
in ``--out`` named for everything the values depend on: the H5, both engine packages,
the SPM selection, the batch size and this code. A run that was stopped takes up from
there when it is started again. The folder is removed at the end. Only one run at a time
may use ``--out``.

The engine itself still reads some CPS answers about these programs. Which ones
depends on its version, and this tool does not change them.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import us_household_measures as measures  # noqa: E402 - needs tools/ on sys.path

#: The engine's own flag for a Marketplace plan with the premium tax credit,
#: ``person_receives_aca``, needs a premium charged for the person. Insurers charge for
#: the three oldest children only, so the fourth is enrolled without it. This column,
#: derived here, holds those members of a tax unit that has such a plan.
WITHOUT_PREMIUM = "aca_enrollee_without_premium"
#: Copied from ``microcosm.build.us_runtime.meps_medical_spending`` (a test holds
#: them equal): importing that package needs microcosm's own engine pin.
VARIABLES = (
    "medicaid_enrolled",
    "chip_enrolled",
    "basic_health_program_enrolled",
    "or_healthier_oregon_eligible",
    "medicare_enrolled",
    "person_receives_aca",
    WITHOUT_PREMIUM,
    "co_omnisalud_eligible",
    "ssi",
)
TABLE_NAME = "calculated_health_coverage.parquet"
RECEIPT_NAME = "calculated_health_coverage_receipt.json"
#: Also copied, and written only for a build with this take-up flag. Without it the
#: engine cannot tell who buys a full-price plan, and the match keeps the CPS answer.
MARKETPLACE_COLUMN = "marketplace_enrolled"
FULL_PRICE_FLAG = "takes_up_unsubsidized_aca_marketplace"


def batch_values(
    simulation: Any, person: pd.DataFrame, year: int, *, full_price: bool
) -> dict[str, np.ndarray]:
    """Each variable of a batch engine, in the order of the ``person`` table."""

    person_id = person["person_id"].to_numpy()

    found = pd.Index(np.asarray(simulation.calculate("person_id", year)))
    if not found.is_unique or set(found) != set(person_id):
        raise ValueError("The engine's persons are not the batch's.")
    take = found.get_indexer(person_id)

    def persons(name: str) -> np.ndarray:
        values = simulation.calculate(name, year, map_to="person")
        return np.asarray(values, dtype=np.float64)[take]

    values = {name: persons(name) for name in VARIABLES if name != WITHOUT_PREMIUM}
    can = persons("is_aca_marketplace_enrollee") > 0
    charged = pd.Series(values["person_receives_aca"] > 0)
    unit_has_plan = charged.groupby(person["person_tax_unit_id"].to_numpy())
    values[WITHOUT_PREMIUM] = (
        unit_has_plan.transform("any").to_numpy()
        & can
        & (persons("is_aca_ptc_eligible_before_premium") > 0)
        & ~charged.to_numpy()
    ).astype(np.float64)
    values = {name: values[name] for name in VARIABLES}
    if full_price:
        enrolls = persons("enrolls_in_aca_marketplace") > 0
        values[MARKETPLACE_COLUMN] = (enrolls & can).astype(np.float64)
    return values


def _saved(
    path: Path, person_id: np.ndarray, columns: Sequence[str]
) -> pd.DataFrame | None:
    """The batch an earlier run saved, or None if it got no further."""

    if not path.is_file():
        return None
    rows = pd.read_parquet(path)
    if list(rows.columns) != ["person_id", *columns]:
        raise ValueError(f"{path} holds other variables than this run.")
    if not np.array_equal(rows.person_id, person_id):
        raise ValueError(f"{path} holds other persons than this batch.")
    return rows


def _save(rows: pd.DataFrame, path: Path) -> None:
    """Write beside ``path`` and move it there, so that a half-written batch never
    passes for a whole one."""

    unfinished = path.with_suffix(f".{os.getpid()}.unfinished")
    rows.to_parquet(unfinished, index=False)
    os.replace(unfinished, path)


def run_folder(dataset_sha256: str, batch_households: int) -> str:
    """Name the folder of saved batches after everything their values depend on."""

    basis = {
        "dataset_sha256": dataset_sha256,
        "engine": [
            measures._package_version(name)
            for name in ("policyengine-us", "policyengine-core")
        ],
        "spm_selection": dict(measures.US_RELEASE_SPM_SELECTION),
        "batch_households": batch_households,
        "code": [
            measures.sha256_file(Path(source))
            for source in (__file__, measures.__file__)
        ],
    }
    text = json.dumps(basis, sort_keys=True)
    return f"unfinished-{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def calculated_coverage(
    tables: Mapping[str, pd.DataFrame],
    year: int,
    *,
    saved: Path | None = None,
    engine_factory: Callable[[], tuple[Any, Any, Any]] = measures._installed_engine,
    batch_households: int = measures.DEFAULT_BATCH_HOUSEHOLDS,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Every person's variables, from one engine per batch of whole households.

    ``saved`` is a folder that :func:`run_folder` named. Batches found there are not
    calculated again.
    """

    if saved is not None:
        saved.mkdir(parents=True, exist_ok=True)
    full_price = FULL_PRICE_FLAG in tables["tax_unit"]
    columns = (*VARIABLES, MARKETPLACE_COLUMN) if full_price else VARIABLES
    microsimulation_cls, dataset_cls, system = engine_factory()
    many = len(tables["household"]) > batch_households
    # An older engine lacks the newest of these.
    aggregates = [
        name
        for name in measures.POPULATION_AGGREGATE_VARIABLES
        if name in system.variables
    ]
    parts = []
    for batch in measures.household_batches(tables, batch_households):
        started = time.perf_counter()
        ids = batch["person"]["person_id"].to_numpy()
        path = None if saved is None else saved / f"{len(parts):04d}.parquet"
        if path is not None and (rows := _saved(path, ids, columns)) is not None:
            parts.append(rows)
            log(f"batch {len(parts)}: saved earlier")
            continue
        simulation = microsimulation_cls(
            dataset=dataset_cls(
                **{entity: batch[entity] for entity in measures.US_ENTITIES},
                time_period=year,
            ),
            spm=dict(measures.US_RELEASE_SPM_SELECTION),
        )
        try:
            values = batch_values(
                simulation, batch["person"], year, full_price=full_price
            )
            computed = sorted({n for n, _ in measures._known(simulation, aggregates)})
        finally:
            del simulation
            gc.collect()
        if many and computed:
            raise ValueError(
                f"A batch engine computed {computed}, which add up the whole "
                "population, so its values hold for that batch only."
            )
        parts.append(pd.DataFrame({"person_id": ids} | values))
        if path is not None:
            _save(parts[-1], path)
        log(f"batch {len(parts)}: {time.perf_counter() - started:.0f} s")
    table = pd.concat(parts, ignore_index=True)
    amounts = table.drop(columns="person_id")
    if not np.isfinite(amounts).all(axis=None) or amounts.lt(0).any(axis=None):
        raise ValueError("The engine returned a missing or negative value.")
    flags = [name for name in amounts if name != "ssi"]
    if not amounts[flags].isin((0, 1)).all(axis=None):
        raise ValueError("An enrollment variable is not true or false.")
    table[flags] = amounts[flags].astype(bool)
    return table.set_index("person_id").loc[tables["person"].person_id].reset_index()


def weighted_people(
    table: pd.DataFrame, tables: Mapping[str, pd.DataFrame]
) -> dict[str, float]:
    """Millions of people, weighted, whom each variable counts."""

    household = tables["household"].set_index("household_id").household_weight
    weight = tables["person"].person_household_id.map(household).to_numpy(float)
    return {
        name: round(float(weight[table[name].to_numpy() > 0].sum()) / 1e6, 3)
        for name in table.columns.drop("person_id")
    }


@contextmanager
def only_run_in(out: Path) -> Iterator[None]:
    """Hold ``out`` for this run. The system lets go when the run ends in any way."""

    out.mkdir(parents=True, exist_ok=True)
    folder = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another run is using {out}.") from error
        yield
    finally:
        os.close(folder)


def write_coverage(
    table: pd.DataFrame, receipt: Mapping[str, Any], out: Path
) -> dict[str, Any]:
    """Move the table and its receipt into ``out``, whole.

    The receipt's digest is of the table this run wrote. If another run replaces the
    table meanwhile, the two no longer agree and the stage refuses them.
    """

    with tempfile.TemporaryDirectory(dir=out, prefix=".coverage-") as folder:
        new_table, new_receipt = Path(folder, TABLE_NAME), Path(folder, RECEIPT_NAME)
        table.to_parquet(new_table, index=False)
        done = {**receipt, "file_sha256": measures.sha256_file(new_table)}
        text = json.dumps(done, indent=1) + "\n"
        new_receipt.write_text(text, encoding="utf-8")
        os.replace(new_table, out / TABLE_NAME)
        os.replace(new_receipt, out / RECEIPT_NAME)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--engine-version",
        required=True,
        help="policyengine-us version the build was calibrated with",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--batch-households", type=int, default=measures.DEFAULT_BATCH_HOUSEHOLDS
    )
    args = parser.parse_args()
    installed = measures._package_version("policyengine-us")
    if installed != args.engine_version:
        parser.error(
            f"policyengine-us {installed} is installed, not {args.engine_version}"
        )

    with only_run_in(args.out):
        run(args.dataset, installed, args.out, args.batch_households)


def run(dataset: Path, installed: str, out: Path, batch_households: int) -> None:
    dataset_sha256 = measures.sha256_file(dataset)
    tables, year = measures.read_h5_tables(dataset)
    saved = out / run_folder(dataset_sha256, batch_households)
    table = calculated_coverage(
        tables, year, saved=saved, batch_households=batch_households
    )
    receipt = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_sha256": dataset_sha256,
        "period": year,
        "policyengine_us": installed,
        "policyengine_core": measures._package_version("policyengine-core"),
        "python": platform.python_version(),
        "spm_selection": dict(measures.US_RELEASE_SPM_SELECTION),
        "batch_households": batch_households,
        "persons": len(table),
        "millions_of_people": weighted_people(table, tables),
    }
    written = write_coverage(table, receipt, out)
    shutil.rmtree(saved)
    print(json.dumps(written, indent=1))


if __name__ == "__main__":
    main()
