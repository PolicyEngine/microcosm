"""Compare IRS retirement lines and account overlap at fixed US file weights."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import build_us_fiscal_refresh_release as release
import numpy as np
import report_us_wage_concept as shared
import us_household_measures as measures

from microcosm.data.us_engine_variables import SOI_FILER_VARIABLE

LINES = release.SOI_SUM_CONCEPTS
TAXABLE = ("taxable_pension_income", "ira_distributions")
SUPPRESSED = "fewer than 100 records"


def engine_batch(batch, year, engine):
    names = {
        "person_id",
        "tax_unit_id",
        "adjusted_gross_income",
        "filing_status",
        "income_tax",
        "taxable_income",
        "tax_unit_itemizes",
        "eitc",
        "eitc_child_count",
        SOI_FILER_VARIABLE,
    }
    for line in LINES:
        names.update(release.soi_sum_columns(engine[2], line))
    sim = shared.simulation_for_batch(batch, year, engine)
    return {name: np.asarray(sim.calculate(name, year)) for name in sorted(names)}


def _mask(spec, units, values):
    meta = spec.metadata
    if release._unsupported_soi_ledger_filters(meta):
        raise ValueError(f"Unsupported IRS filters on {spec.name}.")
    mask = shared.row_mask(spec, units, values)
    if meta.get("itemized_only") == "true":
        mask &= values["tax_unit_itemizes"].astype(bool)
    child_filter = release._soi_eitc_child_count_filter(meta)
    if child_filter is not None:
        mask &= release._eitc_child_count_mask(values["eitc_child_count"], child_filter)
    if release._soi_requires_positive_eitc_filter(meta):
        mask &= values["eitc"] > 0
    return mask


def _add(total, mask, weight, **amounts):
    total["records"] += int(mask.sum())
    for key, amount in amounts.items():
        total[key] += float(weight[mask] @ amount[mask])


def _accumulate(batch, values, specs, rows, overlap):
    people = batch["person"].set_index("person_id").loc[values["person_id"]]
    amounts = {name: values[name] for names in LINES.values() for name in names}
    units = shared.tax_units(batch, values, people, amounts)
    if "copy" not in units:
        raise ValueError("Support roles are required to identify tax records.")
    weight = units["weight"].to_numpy()
    copy = units["copy"].to_numpy()
    groups = {"all": np.ones_like(copy), "survey": ~copy, "tax_file": copy}
    lines = {}
    for line, (base, *accounts) in LINES.items():
        old = units[base].to_numpy()
        extra = units[accounts].sum(axis=1).to_numpy()
        lines[line] = {"old": old, "new": old + extra}
        if line in TAXABLE:
            # Compare whole returns, including amounts on different spouses.
            positive = copy & (extra > 0)
            for group, condition in {
                "zero_line": old == 0,
                "above_line": (old > 0) & (extra > old),
                "covered": extra <= old,
            }.items():
                _add(
                    overlap[line][group],
                    positive & condition,
                    weight,
                    tax_units=np.ones_like(weight),
                    account_dollars=extra,
                    line_dollars=old,
                )
    for spec in specs:
        mask = _mask(spec, units, values)
        line = spec.metadata["source_variable"]
        indicator = spec.metadata["measure_mode"] == "indicator_sum"
        pair = {
            key: release._soi_component_row(amount, line, indicator=indicator)
            for key, amount in lines[line].items()
        }
        for group, members in groups.items():
            _add(rows[spec.name][group], mask & members, weight, **pair)


def _publish(total, target=None):
    if total["records"] < 100:
        return SUPPRESSED
    result = dict(total)
    if target is not None:
        for key in ("old", "new"):
            result[key + "_miss_pct"] = (
                100 * (total[key] - target) / target if target else None
            )
    return result


def report(tables, year, specs, batch_households, calculate):
    if not specs:
        raise ValueError("No national or state retirement rows.")
    rows = defaultdict(lambda: defaultdict(Counter))
    overlap = defaultdict(lambda: defaultdict(Counter))
    for batch in measures.household_batches(tables, batch_households):
        _accumulate(batch, calculate(batch, year), specs, rows, overlap)
    if not rows:
        raise ValueError("No households.")
    return {
        "year": year,
        "rows": {
            s.name: {
                "target": float(s.value),
                "estimates": {
                    group: _publish(total, float(s.value))
                    for group, total in rows[s.name].items()
                },
            }
            for s in specs
        },
        "overlap": {
            line: {group: _publish(total) for group, total in groups.items()}
            for line, groups in overlap.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path)
    parser.add_argument("--facts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-households", type=int, default=5000)
    args = parser.parse_args(argv)
    tables, year = measures.read_h5_tables(args.h5)
    specs = [
        s
        for s in shared.national_state_targets(args.facts, year)
        if s.family == "irs_soi" and s.metadata.get("source_variable") in LINES
    ]
    engine = measures._installed_engine()
    result = report(
        tables,
        year,
        specs,
        args.batch_households,
        lambda batch, year: engine_batch(batch, year, engine),
    )
    with args.out.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
