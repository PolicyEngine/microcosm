"""Compare IRS retirement lines at a finished US file's own weights."""

import argparse
import json
from pathlib import Path

import build_us_fiscal_refresh_release as release
import numpy as np
import pandas as pd
import us_household_measures as measures

from microcosm.build.us_runtime import support_provenance as provenance
from microcosm.data import us_engine_variables as variables

TAXABLE_LINES = ("taxable_pension_income", "ira_distributions")
PERSON_COLUMNS = tuple(
    dict.fromkeys(name for line in release.SOI_SUM_CONCEPTS.values() for name in line)
)


def retirement_targets(path, year):
    registry = release.compile_us_fiscal_target_registry(
        release.load_ledger_consumer_artifact(path).facts,
        target_period=year,
        age_targets=True,
        congressional_district_vintage_crosswalk=(
            release.load_congressional_district_vintage_crosswalk(
                release.default_congressional_district_vintage_crosswalk_path()
            )
        ),
    )
    specs, _ = release._select_target_surface(registry.specs, "national_state")
    return [
        s
        for s in specs
        if s.family == "irs_soi"
        and s.metadata["source_variable"] in release.SOI_SUM_CONCEPTS
    ]


def engine_batch(tables, year, engine):
    simulation, dataset, system = engine
    for name in PERSON_COLUMNS:
        if name not in system.variables:
            raise ValueError(f"The installed US engine does not know {name!r}.")
    variables.require_soi_filer_inputs(system, tables["tax_unit"])
    sim = simulation(
        dataset=dataset(**tables, time_period=year),
        spm=dict(measures.US_RELEASE_SPM_SELECTION),
    )
    names = (
        "person_id",
        "tax_unit_id",
        "adjusted_gross_income",
        "filing_status",
        "income_tax",
        "taxable_income",
        "tax_unit_itemizes",
        "eitc",
        "eitc_child_count",
        variables.SOI_FILER_VARIABLE,
        *PERSON_COLUMNS,
    )
    return {name: np.asarray(sim.calculate(name, year)) for name in names}


def _units(batch, values):
    people = batch["person"].set_index("person_id").loc[values["person_id"]]
    amounts = pd.DataFrame(
        {k: values[k] for k in PERSON_COLUMNS}, index=people.index, dtype=float
    )
    if not np.isfinite(amounts.to_numpy()).all():
        raise ValueError("Non-finite retirement amounts.")
    membership = people["person_tax_unit_id"]
    units = amounts.groupby(membership).sum().loc[values["tax_unit_id"]]
    home_ids = (
        people.groupby(membership)["person_household_id"].first().loc[units.index]
    )
    homes = batch["household"].set_index("household_id")
    roles = provenance.support_role_series(homes, entity="household")
    owners = homes.loc[home_ids]
    units["state"] = owners["state_fips"].to_numpy(dtype=int)
    units["weight"] = owners["household_weight"].to_numpy(dtype=float)
    units["tax_file"] = (
        roles.loc[home_ids].eq(provenance.PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()
    )
    return units


def _row_mask(meta, units, values):
    mask = values[variables.SOI_FILER_VARIABLE].astype(bool)
    if "state_fips" in meta:
        mask &= units["state"].to_numpy() == int(meta["state_fips"])
    agi = values["adjusted_gross_income"]
    mask &= (agi >= release._as_bound(meta["agi_lower_bound"])) & (
        agi < release._as_bound(meta["agi_upper_bound"])
    )
    if meta.get("taxable_only") == "true":
        mask &= (values["income_tax"] > 0) | (values["taxable_income"] > 0)
    if meta.get("itemized_only") == "true":
        mask &= values["tax_unit_itemizes"].astype(bool)
    status = release.FILING_STATUS_MAP[meta["filing_status"]]
    if status is not None:
        names = release._filing_status_names(values["filing_status"])
        mask &= np.isin(names, list(status) if isinstance(status, set) else status)
    children = release._soi_eitc_child_count_filter(meta)
    if children is not None:
        mask &= release._eitc_child_count_mask(values["eitc_child_count"], children)
    if release._soi_requires_positive_eitc_filter(meta):
        mask &= values["eitc"] > 0
    return mask


def _add(groups, key, mask, weights, **amounts):
    group = groups.setdefault(key, {"records": 0})
    group["records"] += int(mask.sum())
    selected = weights[mask]
    for name, amount in amounts.items():
        group[name] = group.get(name, 0.0) + float(selected @ amount[mask])


def _collect(tables, year, specs, batch_households, calculate):
    if not specs:
        raise ValueError("No national or state retirement targets.")
    release._assert_supported_ledger_filter_metadata(specs)
    rows = {s.name: {"target": float(s.value), "estimates": {}} for s in specs}
    overlap = {name: {} for name in TAXABLE_LINES}
    for batch in measures.household_batches(tables, batch_households):
        values = calculate(batch, year)
        units = _units(batch, values)
        weights = units["weight"].to_numpy()
        tax_file = units["tax_file"].to_numpy()
        groups = {
            "all": np.ones(len(units), bool),
            "survey": ~tax_file,
            "tax_file": tax_file,
        }
        lines = {}
        for name, columns in release.SOI_SUM_CONCEPTS.items():
            old = units[release.SOI_VARIABLE_MAP[name]].to_numpy()
            accounts = units[list(columns[1:])].sum(axis=1).to_numpy()
            lines[name] = {"old": old, "new": old + accounts}
            if name in TAXABLE_LINES:
                # Compare spouses' combined withdrawals and line amounts.
                positive = tax_file & (accounts > 0)
                for key, mask in {
                    "zero_line": old == 0,
                    "exceeds_line": (old > 0) & (accounts > old),
                    "covered": accounts <= old,
                }.items():
                    _add(
                        overlap[name],
                        key,
                        positive & mask,
                        weights,
                        tax_units=np.ones(len(units)),
                        account_dollars=accounts,
                        line_dollars=old,
                    )
        for spec in specs:
            meta = spec.metadata
            mask = _row_mask(meta, units, values)
            name = meta["source_variable"]
            amounts = {
                key: release._soi_component_row(
                    value, name, indicator=meta["measure_mode"] == "indicator_sum"
                )
                for key, value in lines[name].items()
            }
            for key, group in groups.items():
                _add(
                    rows[spec.name]["estimates"], key, mask & group, weights, **amounts
                )
    if not any(overlap.values()):
        raise ValueError("No households.")
    return {"year": year, "rows": rows, "overlap": overlap}


def _suppress(groups):
    for key, group in groups.items():
        if group.pop("records") < 100:
            groups[key] = "fewer than 100 records"


def report(tables, year, specs, batch_households, calculate):
    result = _collect(tables, year, specs, batch_households, calculate)
    for row in result["rows"].values():
        target = row["target"]
        for pair in row["estimates"].values():
            for key in ("old", "new"):
                pair[f"{key}_miss_pct"] = (
                    100 * (pair[key] - target) / target if target else None
                )
        _suppress(row["estimates"])
    for groups in result["overlap"].values():
        _suppress(groups)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path)
    parser.add_argument("--facts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-households", type=int, default=5000)
    args = parser.parse_args(argv)
    tables, year = measures.read_h5_tables(args.h5)
    specs = retirement_targets(args.facts, year)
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
