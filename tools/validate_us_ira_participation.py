"""Compare two unaged US releases under one installed PolicyEngine-US model.

python tools/validate_us_ira_participation.py --before-h5 before.h5 --after-h5 after.h5 --year 2025 --out comparison.json

Use trusted base-2024 H5 files. The 2022 and 2023 IRS tables provide historical
context only. This diagnostic does not certify a release or reconstruct an
earlier version of the engine.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

TRADITIONAL = "traditional_ira_contributions"
ROTH = "roth_ira_contributions"
ACTIVE = "ira_active_participant"
DEDUCTION = "traditional_ira_deduction"
DEPENDENT = "dependent_traditional_ira_deduction"
FILER = "tax_unit_is_filer"
PERSON = (TRADITIONAL, ROTH, ACTIVE)
TAX_UNIT = (DEDUCTION, DEPENDENT, FILER)


def _benchmarks():
    resource = files("microcosm.build.us_runtime.data").joinpath("ira_benchmarks.json")
    raw = resource.read_bytes()
    return {**json.loads(raw), "resource_sha256": hashlib.sha256(raw).hexdigest()}


def _check_period(path):
    with pd.HDFStore(path, mode="r") as store:
        if "_time_period" not in store:
            raise ValueError(f"{path}: missing _time_period")
        years = np.asarray(store["_time_period"]).ravel()
        if years.size != 1 or str(years[0]) not in ("2024", "2024.0"):
            raise ValueError(f"{path}: expected one unaged _time_period of 2024")


def _check_columns(frame):
    for entity in frame.entities:
        stored = set(PERSON + TAX_UNIT).intersection(frame.table(entity).columns)
        if stored:
            raise ValueError(f"Stored model results in {entity}: {sorted(stored)}")


def _aligned(scores, names):
    weights = np.asarray(scores[names[0]].weights, dtype=float)
    if weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"Invalid weights for {names[0]}")
    arrays = []
    for name in names:
        result = scores[name]
        values = np.asarray(result.values, dtype=float)
        if values.shape != weights.shape or not np.array_equal(result.weights, weights):
            raise ValueError(f"Misaligned values or weights for {name}")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid values for {name}")
        if name in (ACTIVE, FILER) and not np.isin(values, [0, 1]).all():
            raise ValueError(f"Invalid flag for {name}")
        arrays.append(values)
    return weights, *arrays


def _totals(amount, weights):
    positive = amount > 0
    return {
        "records": int(positive.sum()),
        "weighted_count": float(weights[positive].sum()),
        "amount_dollars": float(amount @ weights),
    }


def _metrics(scores):
    people, traditional, roth, active = _aligned(scores, PERSON)
    units, deduction, dependent, filer = _aligned(scores, TAX_UNIT)
    # Mapping the person deduction to tax units includes dependent own returns.
    parent = deduction - dependent
    if (parent < 0).any():
        raise ValueError("Dependent deductions exceed the tax-unit total")
    gross = _totals(traditional, people)
    count = gross["weighted_count"]
    covered = (traditional > 0) & active.astype(bool)
    weighted_active = float(people[covered].sum())
    return {
        TRADITIONAL: gross,
        ROTH: _totals(roth, people),
        "active_traditional_records": int(covered.sum()),
        "weighted_active_traditional_contributors": weighted_active,
        "active_share": weighted_active / count if count else None,
        "all_person_deduction_dollars": float(deduction @ units),
        "dependent_dollars": float(dependent @ units),
        "parent_dollars": float(parent @ units),
        "all_positive_parent_units": _totals(parent, units),
        DEDUCTION: _totals(parent * filer, units),
    }


def _benchmark_comparisons(metrics, benchmarks, year):
    comparisons = []
    for row in benchmarks["observations"]:
        variable = row["variable"]
        observed = metrics[variable]
        dollars = row["amount_thousands"] * 1000
        comparisons.append(
            {
                "measure": variable,
                "benchmark_year": row["year"],
                "same_tax_year": year == row["year"],
                "count_unit": benchmarks["tables"][variable]["count_unit"],
                "benchmark_count": row["count"],
                "benchmark_amount_dollars": dollars,
                "count_ratio": observed["weighted_count"] / row["count"],
                "amount_ratio": observed["amount_dollars"] / dollars,
            }
        )
    return comparisons


def _score_artifact(path, year, batch_size, builder):
    def load(path, *, expected_sha256):
        frame = builder._load_frame(path, expected_sha256=expected_sha256)
        _check_columns(frame)
        return frame

    plan = tuple(
        (name, year, "tax_unit" if name in (DEDUCTION, DEPENDENT) else None)
        for name in PERSON + TAX_UNIT
    )
    scorer = builder._HouseholdBatchedPostExportScorer(
        path, maximum_microsim_batch_size=batch_size, load_frame=load
    )
    try:
        consumer = scorer.open_consumer("ira_participation", plan)
        sim = consumer.simulate(None)
        metrics = _metrics({key[0]: sim.calculate(*key) for key in plan})
        return {
            "sha256": scorer.dataset_sha256,
            "batches": scorer.n_batches,
            "post_export_scoring": scorer.finish_consumer(consumer),
            **metrics,
        }
    finally:
        scorer.close()


def validate_ira_participation(
    *,
    before_h5: Path,
    after_h5: Path,
    year: int,
    maximum_microsim_batch_size: int = 2000,
) -> dict:
    if year < 2024:
        raise ValueError("Cannot backcast base-2024 inputs")
    if maximum_microsim_batch_size < 1:
        raise ValueError("Batch size must be positive")
    for path in (before_h5, after_h5):
        _check_period(path)

    from policyengine_us import Microsimulation

    if __package__:
        from tools import build_us_fiscal_refresh_release as builder
    else:
        import build_us_fiscal_refresh_release as builder

    system = Microsimulation.default_tax_benefit_system_instance
    missing = set(PERSON + TAX_UNIT).difference(system.variables)
    if missing:
        raise RuntimeError(f"Missing PolicyEngine-US variables: {sorted(missing)}")
    benchmarks = _benchmarks()
    report = {
        "year": year,
        "base_year": 2024,
        "packages": {p: version(p) for p in ("policyengine-us", "policyengine-core")},
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "benchmarks": benchmarks,
        "notes": [
            "Ratios use nominal dollars. Different years give historical context only.",
            "Gross counts cover modeled people. IRS counts cover matched taxpayers. "
            "Traditional and Roth contributors can overlap.",
            "Active share covers traditional contributors with engine-derived coverage.",
            "The model comparison to Table 1.4 includes only filing parent units. "
            "Dependent deductions are separate "
            "because their independent filing status and return counts are unavailable.",
        ],
    }
    for label, path in (("before", before_h5), ("after", after_h5)):
        metrics = _score_artifact(path, year, maximum_microsim_batch_size, builder)
        metrics["benchmark_comparisons"] = _benchmark_comparisons(
            metrics, benchmarks, year
        )
        report[label] = metrics
    report["after_minus_before"] = {
        name: report["after"][name]["amount_dollars"]
        - report["before"][name]["amount_dollars"]
        for name in (TRADITIONAL, ROTH, DEDUCTION)
    }
    for field in (
        "all_person_deduction_dollars",
        "dependent_dollars",
        "parent_dollars",
    ):
        report["after_minus_before"][field] = (
            report["after"][field] - report["before"][field]
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-h5", type=Path, required=True)
    parser.add_argument("--after-h5", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--maximum-microsim-batch-size", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    options = vars(parser.parse_args(argv))
    output = options.pop("out")
    if output.exists():
        parser.error("--out must be a new file")
    try:
        report = validate_ira_participation(**options)
        payload = json.dumps(report, indent=2, allow_nan=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            stream.write(payload + "\n")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
