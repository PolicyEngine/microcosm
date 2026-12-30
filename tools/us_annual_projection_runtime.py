"""Exercise the household measures on bounded, annual inputs from candidate H5s."""

from __future__ import annotations

import sys
import time
from importlib import metadata
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.frame.adapters.policyengine_us import us_dataset_through
from tools import us_household_measures as measures
from tools.us_annual_projection_aggregates import reported_person


def _earlier_inputs(
    path: Path, year: int, tables: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Keep only columns that differ from the current year's H5.

    Read one earlier entity at a time. A copy is essential here, since a view of
    even one changed column could keep a multi-GB pandas block alive.
    """
    changed = {}
    with pd.HDFStore(path, mode="r") as store:
        if measures.read_time_period(store, path) != year:
            raise ValueError(f"{path} does not store lookback year {year}")
        for entity, current in tables.items():
            earlier = store[entity].reset_index(drop=True)
            if entity == "person":
                earlier = reported_person(earlier)
            key = f"{entity}_id"
            if not current.columns.equals(earlier.columns) or not current[key].equals(
                earlier[key]
            ):
                raise ValueError(f"{year} {entity} inputs are not aligned")
            columns = [
                name for name in current if not current[name].equals(earlier[name])
            ]
            if columns:
                changed[entity] = earlier[columns].copy()
            del earlier
    return changed


def _annual_batch(
    batch: dict[str, pd.DataFrame],
    year: int,
    history: dict[int, dict[str, pd.DataFrame]],
    indices: dict[str, pd.Index],
):
    """Restore the exact earlier inputs to the current batch's entity rows."""
    from policyengine_us.data import USMultiYearDataset, USSingleYearDataset

    positions = {
        entity: index.get_indexer(batch[entity][f"{entity}_id"])
        for entity, index in indices.items()
    }
    if any((rows < 0).any() for rows in positions.values()):
        raise ValueError("Batch includes IDs missing from annual inputs")
    datasets = []
    for period, following in pairwise([*history, year, year + 1]):
        inputs = dict(batch)
        for entity, changed in history.get(period, {}).items():
            previous = changed.iloc[positions[entity]].reset_index(drop=True)
            table = batch[entity].copy(deep=False)
            table[previous.columns] = previous
            inputs[entity] = table
        # A local family can omit 2025. Extend 2024 through that gap only,
        # never uprating over a supplied year or beyond the calculation year.
        native = USSingleYearDataset(**inputs, time_period=period)
        bounded = us_dataset_through(native, following - 1)
        datasets.extend(bounded.datasets.values())
    combined = USMultiYearDataset(datasets=datasets)
    if combined.years != list(range(min(history, default=year), year + 1)):
        raise ValueError(f"Unexpected runtime input years {combined.years}")
    return combined


def _compare_measures(
    sidecar: pd.DataFrame, calculated: pd.DataFrame, weights: np.ndarray, records: dict
) -> None:
    """Accumulate annual totals and independent maxima in household order."""
    ids = calculated[measures.HOUSEHOLD_ID]
    shipped = sidecar.reindex(ids)
    if shipped.isna().any().any():
        raise ValueError("Missing household measures in batch")
    for name in (*measures.MEASURES, *measures.COMPONENT_VARIABLES):
        reference = calculated[name].to_numpy()
        with np.errstate(divide="ignore", over="ignore"):
            difference = shipped[name].to_numpy() - reference
            absolute = np.abs(difference)
            # Matching zeros differ by zero. A miss against zero is unbounded.
            relative = np.divide(
                absolute,
                np.abs(reference),
                out=np.zeros_like(absolute),
                where=absolute != 0,
            )
        record = records.setdefault(
            name,
            {
                "households_over_one_dollar": 0,
                "weight_over_one_dollar": 0.0,
                "weighted_difference": 0.0,
                "weighted_absolute_difference": 0.0,
                "weighted_reference_total": 0.0,
            },
        )
        over = absolute > 1
        record["households_over_one_dollar"] += int(over.sum())
        record["weight_over_one_dollar"] += float(weights[over].sum())
        record["weighted_difference"] += float((weights * difference).sum())
        record["weighted_absolute_difference"] += float((weights * absolute).sum())
        record["weighted_reference_total"] += float((weights * reference).sum())
        for field, errors in (
            ("max_absolute_difference", absolute),
            ("max_relative_difference", relative),
        ):
            pos = int(errors.argmax())
            value = float(errors[pos])
            previous = record.get(field)
            if previous is not None and (
                previous["value"] is None or value <= previous["value"]
            ):
                continue
            record[field] = {"value": value if np.isfinite(value) else None}


def check_runtime(
    paths: dict[int, Path],
    year: int,
    versions: dict,
    evidence: dict,
    *,
    sidecar_path: Path | None = None,
    batch_households: int = measures.DEFAULT_BATCH_HOUSEHOLDS,
) -> None:
    """Run a fresh Microsimulation for each whole-household batch."""
    packages = ("policyengine-us", "policyengine-core")
    expected = {name: versions.get(name) for name in packages}
    actual = {name: metadata.version(name) for name in packages}
    evidence.update(
        expected_versions=expected,
        installed_versions={
            **actual,
            "policyengine": measures._package_version("policyengine"),
        },
    )
    if actual != expected:
        raise ValueError(f"installed versions {actual} differ from {expected}")

    from policyengine_us import Microsimulation

    tables, stored = measures.read_h5_tables(paths[year])
    if stored != year:
        raise ValueError(f"expected {year}, H5 states {stored}")
    # Give every period explicit reported inputs. In policyengine-us 2.180.7
    # an explicit source can mask a later fallback under the public name.
    tables["person"] = reported_person(tables["person"])
    history = {
        earlier: _earlier_inputs(paths[earlier], earlier, tables)
        for earlier in sorted(paths)
        if earlier < year
    }
    indices = {
        entity: pd.Index(table[f"{entity}_id"])
        for entity, table in tables.items()
        if any(entity in changed for changed in history.values())
    }

    def dataset(*, time_period, **batch):
        return _annual_batch(batch, time_period, history, indices)

    n = len(tables["household"])
    if not n:
        raise ValueError("No households to simulate")
    calculate = measures.engine_batch_calculator(
        microsimulation_cls=Microsimulation,
        dataset_cls=dataset,
        multi_batch=n > batch_households,
    )
    evidence.update(
        input_years=[*history, year],
        engine_extended_years=sorted(set(range(min(paths), year)) - set(paths)),
    )
    _score_batches(tables, year, calculate, batch_households, sidecar_path, evidence)


def _checked_batches(tables, batch_households):
    # The shared batcher names individual units on linkage errors.
    try:
        yield from measures.household_batches(tables, batch_households)
    except Exception as error:
        raise ValueError(
            f"Cannot form whole-household batches ({type(error).__name__})"
        ) from None


# The shared validator's sentences can hold household IDs and amounts, so a
# refusal names the kinds of fault that it reports, in fixed words.
_MEASURES_FAULTS = {
    "Sidecar columns are": "other columns",
    "has dtype": "other column types",
    "appear more than once": "household IDs that appear more than once",
    "have no row": "missing households",
    "the H5 lacks": "households that the H5 lacks",
    "carry year": "another year",
    "non-finite": "values that aren't finite",
    "have gross_income": "gross income that differs from its parts",
    "have net_income": "net income that differs from its parts",
}


def _score_batches(tables, year, calculate, batch_households, sidecar_path, evidence):
    """Validate coverage once, then compare each batch without retaining scores."""
    comparison = evidence["household_measures"] = {
        "status": "not_run" if sidecar_path is None else "failed",
        "differences_gated": False,
    }
    sidecar = None
    if sidecar_path is not None:
        try:
            sidecar = measures.read_sidecar(sidecar_path)
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Invalid household measures file ({type(error).__name__})"
            ) from None
        ids = tables["household"][measures.HOUSEHOLD_ID].to_numpy()
        try:
            comparison["checks"] = measures.check_household_measures(sidecar, ids, year)
        except measures.HouseholdMeasuresError as error:
            faults = [
                fault for sign, fault in _MEASURES_FAULTS.items() if sign in str(error)
            ]
            raise ValueError(
                "Invalid household measures"
                + (f", with {', '.join(faults)}" if faults else "")
                + f" ({type(error).__name__})"
            ) from None
        sidecar = sidecar.set_index(measures.HOUSEHOLD_ID)
        comparison.update(
            relative_to="absolute multi-year engine value",
            measures={},
        )
    n = len(tables["household"])
    variables = (
        *measures.EARNINGS_VARIABLES,
        *measures.COMPONENT_VARIABLES,
        measures.NET_INCOME_VARIABLE,
    )
    evidence.update(
        batch_households=batch_households,
        households=n,
        batches=0,
        batch_seconds=[],
        finite_households={name: 0 for name in variables},
    )
    total = (n + batch_households - 1) // batch_households
    for batch in _checked_batches(tables, batch_households):
        start = time.perf_counter()
        try:
            values = calculate(batch, year)
        except Exception as error:
            raise ValueError(
                f"Household batch calculation failed ({type(error).__name__})"
            ) from None
        elapsed = time.perf_counter() - start
        evidence["batch_seconds"].append(elapsed)
        for name in variables:
            amounts = values[name]
            if amounts.shape != (len(batch["household"]),):
                raise ValueError(
                    f"unexpected household shape {amounts.shape} for {name}"
                )
            count = int(np.isfinite(amounts).sum())
            evidence["finite_households"][name] += count
            if count != len(amounts):
                raise ValueError(f"{name} has nonfinite values")
        if sidecar is not None:
            calculated = measures.assemble_household_measures(
                batch["household"][measures.HOUSEHOLD_ID].to_numpy(), year, values
            )
            weights = batch["household"]["household_weight"].to_numpy(dtype=float)
            _compare_measures(sidecar, calculated, weights, comparison["measures"])
        evidence["batches"] += 1
        print(
            f"{year} batch {evidence['batches']}/{total} in {elapsed:.1f} s",
            file=sys.stderr,
            flush=True,
        )
    if any(count != n for count in evidence["finite_households"].values()):
        raise ValueError("The engine did not score every household")
    if sidecar is not None:
        total_weight = float(tables["household"]["household_weight"].sum())
        for record in comparison["measures"].values():
            record["weighted_share_over_one_dollar"] = (
                record["weight_over_one_dollar"] / total_weight
            )
            reference = record["weighted_reference_total"]
            for field in ("weighted_difference", "weighted_absolute_difference"):
                record[f"{field}_share"] = (
                    record[field] / reference if reference else None
                )
        comparison["status"] = "recorded"
