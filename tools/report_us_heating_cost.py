"""Compare SNAP utility settings at the finished file's fixed weights."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from policyengine_us import Microsimulation

from microcosm.build.us_runtime import heating_cost as cost
from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households
from microcosm.build.us_runtime.household_batches import (
    checked_batch_engine,
    group_to_household_positions,
)
from microcosm.frame.adapters.policyengine_us import (
    PolicyEngineUSEngine,
    us_dataset_through,
)


def simulate(frame, year, values, batch, batches):
    """Annual dollars and average monthly recipient units and members."""
    engine = PolicyEngineUSEngine()
    tables = engine._engine_tables(frame)
    tables["spm_unit"] = tables["spm_unit"].drop(columns=cost.FLAG, errors="ignore")
    dataset = us_dataset_through(engine._build_dataset(tables, year), max(year, 2026))
    simulation = Microsimulation(dataset=dataset, spm={"geography_kind": "county"})
    with checked_batch_engine(
        simulation,
        batch=batch,
        batches=batches,
        refuse_population_aggregates=batches > 1,
        work="SNAP utility comparison",
        remedy="Increase --batch-size",
    ) as sim:
        for period in sorted({year, 2026}):
            if values is not None:
                sim.set_input(cost.FLAG, period, values)
            amounts = np.zeros((len(tables["spm_unit"]), 3))
            for month in range(1, 13):
                date = f"{period}-{month:02}"
                snap = np.asarray(sim.calculate("snap", date))
                size = np.asarray(sim.calculate("snap_unit_size", date))
                amounts[:, 0] += snap
                amounts[:, 1] += (snap > 0) / 12
                amounts[:, 2] += (snap > 0) * size / 12
            yield period, amounts


def report(path, batch_size=10_000):
    if batch_size <= 0:
        raise ValueError("Expected a positive batch size")
    table = cost.reference()
    year = int(pd.read_hdf(path, "_time_period").item())
    if year > 2026:
        raise ValueError("The engine cannot project a later file back to 2026")
    totals = defaultdict(lambda: defaultdict(float))
    with LegacyCalibratedUSH5Households(path) as source:
        batches = (source.n_households + batch_size - 1) // batch_size
        for i in range(batches):
            frame = source.select(
                np.arange(
                    i * batch_size, min((i + 1) * batch_size, source.n_households)
                )
            )
            cost.validate(frame, "heating", finished=False)
            features, _, gq = cost.household_features(frame)
            weights = frame.weights_for("household").values
            positions = group_to_household_positions(frame, "spm_unit")
            states = features.state.to_numpy()
            homes = ~gq.to_numpy()
            recipients = homes & (features.snap.to_numpy() == 1)
            groups = {f"{s:02}": states == s for s in np.unique(states)}
            groups["US"] = np.ones(len(states), bool)
            for name, mask in groups.items():
                totals[name]["homes"] += weights[mask & homes].sum()
                totals[name]["reported_snap_homes"] += weights[mask & recipients].sum()
            for mode in cost.MODES:
                values = None
                if mode != "off":
                    yes = cost.answers(frame, mode, table, audit=False)
                    values = yes[positions]
                    for name, mask in groups.items():
                        totals[name][mode + "_yes"] += weights[mask & yes].sum()
                        totals[name][mode + "_snap_yes"] += weights[
                            mask & yes & recipients
                        ].sum()
                for period, amounts in simulate(frame, year, values, i + 1, batches):
                    for name, mask in groups.items():
                        sums = (weights * mask)[positions] @ amounts
                        for measure, total in zip(
                            ("benefits", "households", "people"), sums, strict=True
                        ):
                            totals[name][f"{mode}_{period}_{measure}"] += total
    for row in totals.values():
        for mode in cost.MODES:
            for suffix, denominator in (
                ("", "homes"),
                ("_snap", "reported_snap_homes"),
            ):
                yes = row.pop(mode + suffix + "_yes", 0)
                row[mode + suffix + "_share"] = (
                    yes / row[denominator] if row[denominator] else None
                )
    return {"file_year": year, "totals": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(report(args.file, args.batch_size), indent=2, allow_nan=False) + "\n"
    )
