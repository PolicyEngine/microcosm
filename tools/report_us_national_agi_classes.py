"""Compare a finished US H5 at its own weights with IRS Table 1.1."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime import fiscal_targets as fiscal
from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households
from microcosm.build.us_runtime.household_batches import (
    checked_batch_engine,
    household_position_batches,
)
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL

if __package__:
    from . import build_us_fiscal_refresh_release as release
else:
    import build_us_fiscal_refresh_release as release

EDGES = fiscal.NATIONAL_AGI_CLASS_EDGES
BANDS = tuple(pairwise(EDGES))
MEASURES = ("return_count", "adjusted_gross_income")


def _targets(specs):
    national = {}
    states = {}
    for spec in specs:
        meta = spec.metadata
        if meta.get(fiscal._NATIONAL_CLASS_FLAG) == "true":
            area = ""
        elif meta.get(fiscal._SOI_STATE_AGI_BAND_REBASE_FLAG) == "true":
            area = meta["state_fips"]
        else:
            continue
        key = (
            float(meta["agi_lower_bound"]),
            float(meta["agi_upper_bound"]),
            meta["source_measure_id"],
        )
        values = states.setdefault(key, {}) if area else national
        identity = area or key
        if identity in values:
            raise ValueError(f"Duplicate IRS class for {area or 'US'}: {key}")
        values[identity] = float(spec.value)
    expected = {(*band, measure) for band in BANDS for measure in MEASURES}
    if national.keys() != expected:
        raise ValueError(
            f"Unexpected or missing Table 1.1 rows: {national.keys() ^ expected}"
        )
    return national, states


def _estimates(reader, batch_size):
    records = np.zeros(len(BANDS), dtype=np.int64)
    counts = np.zeros(len(BANDS))
    amounts = np.zeros(len(BANDS))
    batches = math.ceil(reader.n_households / batch_size)
    positions = household_position_batches(reader.n_households, batch_size)
    for batch, rows in enumerate(positions, start=1):
        frame = reader.select(rows)
        release._assert_no_formula_owned_columns(frame)
        with checked_batch_engine(
            release._input_batch_engine(frame),
            refuse_population_aggregates=batches > 1,
            batch=batch,
            batches=batches,
            work="National AGI report",
            remedy="so run the report in one batch.",
        ) as simulation:
            if not np.array_equal(
                release._calculate_array(simulation, "tax_unit_id"),
                frame.table("tax_unit")["tax_unit_id"],
            ):
                raise ValueError("Simulation and H5 tax units differ in order.")
            filers = release._soi_population_mask(
                frame, simulation, simulation.tax_benefit_system, "filers"
            )
            agi = release._calculate_array(simulation, "adjusted_gross_income").astype(
                np.float64
            )
            if not np.isfinite(agi[filers]).all():
                raise ValueError("Nonfinite filer AGI.")
            household = release._tax_unit_to_household_positions(frame)
            weights = frame.weights_for("household").values[household]
            # Accumulate in household order even when tax unit IDs interleave.
            order = np.argsort(household, kind="stable")
            keep = filers & (weights > 0) & (agi >= EDGES[0])
            selected = order[keep[order]]
            indices = np.searchsorted(EDGES, agi[selected], side="right") - 1
            np.add.at(records, indices, 1)
            np.add.at(counts, indices, weights[selected])
            np.add.at(amounts, indices, weights[selected] * agi[selected])
    return records, counts, amounts


def _row(lower, upper, measure, target):
    return {
        "lower": lower,
        "upper": None if math.isinf(upper) else upper,
        "measure": measure,
        "target": target,
    }


def report(specs, reader, batch_size):
    """Count positive-weight filing units. Miss is signed relative to target."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    national, states = _targets(specs)
    records, counts, amounts = _estimates(reader, batch_size)
    classes = []
    comparisons = []
    for i, (lower, upper) in enumerate(BANDS):
        for measure, estimates in zip(MEASURES, (counts, amounts), strict=True):
            target = national[lower, upper, measure]
            row = _row(lower, upper, measure, target)
            if records[i] < 100:
                row["records"] = "fewer than 100 records"
            else:
                estimate = float(estimates[i])
                row.update(
                    records=int(records[i]),
                    estimate=estimate,
                    miss_percent=100 * (estimate - target) / target if target else None,
                )
            classes.append(row)

    # Compare public targets only. A pooled estimate could disclose a small cell.
    for lower, upper in pairwise((*EDGES[:4], math.inf)):
        for measure in MEASURES:
            target = math.fsum(
                national[lo, hi, measure]
                for lo, hi in BANDS
                if lower <= lo and hi <= upper
            )
            values = states.get((lower, upper, measure), {})
            comparison = _row(lower, upper, measure, target)
            if values.keys() == US_STATE_FIPS_TO_POSTAL.keys():
                total = math.fsum(values.values())
                comparison.update(
                    state_sum=total,
                    state_to_national=total / target if target else None,
                )
            else:
                comparison["missing_states"] = sorted(
                    US_STATE_FIPS_TO_POSTAL.keys() - values.keys()
                )
            comparisons.append(comparison)
    return {
        "period": release.PERIOD,
        "classes": classes,
        "state_comparisons": comparisons,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--batch-size", type=int, default=release.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE
    )
    args = parser.parse_args(argv)
    registry = release.compile_us_fiscal_target_registry(
        release.load_ledger_consumer_artifact(args.facts).facts,
        target_period=release.PERIOD,
        age_targets=True,
        national_agi_class_targets=True,
        congressional_district_vintage_crosswalk=(
            release.load_congressional_district_vintage_crosswalk(
                release.default_congressional_district_vintage_crosswalk_path()
            )
        ),
    )
    with LegacyCalibratedUSH5Households(args.dataset) as reader:
        if pd.read_hdf(args.dataset, "_time_period").tolist() != [release.PERIOD]:
            raise ValueError(f"Expected a US release for {release.PERIOD}.")
        payload = report(registry.specs, reader, args.batch_size)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
