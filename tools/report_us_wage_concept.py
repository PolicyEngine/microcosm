"""Compare US wage targets at the finished H5's weights, without fitting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import build_us_fiscal_refresh_release as release
import numpy as np
import pandas as pd
import us_household_measures as measures

from microcosm.build.us_runtime import support_provenance as provenance
from microcosm.data import us_engine_variables as variables


def national_state_targets(path, year):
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
    return specs


def wage_targets(path, year):
    return [
        s
        for s in national_state_targets(path, year)
        if (
            s.family == "irs_soi"
            and s.metadata.get("source_variable") == "employment_income"
        )
        or s.metadata.get("target_role")
        in {"cbo_wages_and_salaries", "nipa_wages_and_salaries"}
    ]


def simulation_for_batch(tables, year, engine):
    simulation, dataset, system = engine
    variables.require_soi_filer_inputs(system, tables["tax_unit"])
    sim = simulation(
        dataset=dataset(**tables, time_period=year),
        spm=dict(measures.US_RELEASE_SPM_SELECTION),
    )
    return sim


def engine_batch(tables, year, engine):
    sim = simulation_for_batch(tables, year, engine)
    parameters = engine[2].parameters(f"{year}-01-01")
    kinds = parameters.gov.irs.gross_income.pre_tax_contributions
    names = (
        "person_id",
        "tax_unit_id",
        "employment_income",
        "irs_employment_income",
        "employment_income_before_lsr",
        "adjusted_gross_income",
        "filing_status",
        "income_tax",
        "taxable_income",
        variables.SOI_FILER_VARIABLE,
        *kinds,
    )
    return {name: np.asarray(sim.calculate(name, year)) for name in names}, kinds


def _units(batch, values, kinds):
    # Align by engine IDs before grouping. Cap each person's gross pay first.
    people = batch["person"].set_index("person_id").loc[values["person_id"]]
    gross = np.maximum(values["employment_income"].astype(float), 0)
    amounts = {
        "old": gross,
        "new": values["irs_employment_income"],
        "bea": values["employment_income_before_lsr"],
        "payroll_7000": np.minimum(gross, 7_000),
        "payroll_43000": np.minimum(gross, 43_000),
        **{name: values[name] for name in kinds},
    }
    return tax_units(batch, values, people, amounts)


def tax_units(batch, values, people, amounts):
    amounts = pd.DataFrame(amounts, index=people.index, dtype=float)
    if not np.isfinite(amounts.to_numpy()).all():
        raise ValueError("Non-finite wages or contributions.")
    units = amounts.groupby(people["person_tax_unit_id"]).sum()
    units = units.loc[values["tax_unit_id"]]
    homes = people.groupby("person_tax_unit_id")["person_household_id"].first()
    hh = batch["household"].set_index("household_id")
    owners = hh.loc[homes.loc[units.index]]
    units["state"] = owners["state_fips"].to_numpy(dtype=int)
    units["weight"] = owners["household_weight"].to_numpy(dtype=float)
    if provenance.has_support_role_metadata(hh, entity="household"):
        roles = provenance.support_role_series(hh, entity="household")
        units["copy"] = (
            roles.loc[owners.index]
            .eq(provenance.PUF_TAX_DETAIL_SUPPORT_CHANNEL)
            .to_numpy()
        )
    return units


def row_mask(spec, units, values):
    meta = spec.metadata
    mask = np.ones(len(units), dtype=bool)
    if "state_fips" in meta:
        mask &= units["state"].to_numpy() == int(meta["state_fips"])
    if spec.family == "irs_soi":
        mask &= values[variables.SOI_FILER_VARIABLE].astype(bool)
        agi = values["adjusted_gross_income"]
        mask &= (agi >= float(meta["agi_lower_bound"])) & (
            agi < float(meta["agi_upper_bound"])
        )
        if meta.get("taxable_only") == "true":
            mask &= (values["income_tax"] > 0) | (values["taxable_income"] > 0)
        status = release.FILING_STATUS_MAP[meta["filing_status"]]
        if status is not None:
            names = release._filing_status_names(values["filing_status"])
            mask &= np.isin(names, list(status) if isinstance(status, set) else status)
    return mask


def _row_values(spec, units, values):
    meta = spec.metadata
    mask = row_mask(spec, units, values)
    for concept in ("old", "new"):
        amount = units["bea" if spec.family == "bea" else concept].to_numpy()
        if meta["measure_mode"] == "indicator_sum":
            amount = amount > 0
        yield concept, np.where(mask, amount, 0.0)


def report(tables, year, specs, batch_households, calculate):
    if not specs:
        raise ValueError("No national or state wage targets.")
    rows = {s.name: {"target": float(s.value), "estimates": {}} for s in specs}
    totals = defaultdict(lambda: defaultdict(float))
    for batch in measures.household_batches(tables, batch_households):
        values, kinds = calculate(batch, year)
        units = _units(batch, values, kinds)
        weight = units["weight"].to_numpy()
        groups = {"all": weight}
        if "copy" in units:
            copy = units["copy"].to_numpy()
            groups.update(survey=weight * ~copy, tax_file=weight * copy)
        for group, weights in groups.items():
            for key in (*kinds, "payroll_7000", "payroll_43000"):
                totals[group][key] += float(weights @ units[key].to_numpy())
        for spec in specs:
            estimates = rows[spec.name]["estimates"]
            for concept, amounts in _row_values(spec, units, values):
                for group, weights in groups.items():
                    pair = estimates.setdefault(group, {"old": 0.0, "new": 0.0})
                    pair[concept] += float(weights @ amounts)
    if not totals:
        raise ValueError("No households.")
    for row in rows.values():
        target = row["target"]
        for concept in ("old", "new"):
            estimate = row["estimates"]["all"][concept]
            row[f"{concept}_miss_pct"] = (
                100 * (estimate - target) / target if target else None
            )
    return {"year": year, "rows": rows, "totals": totals}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("h5", type=Path)
    parser.add_argument("--facts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-households", type=int, default=5000)
    args = parser.parse_args(argv)
    tables, year = measures.read_h5_tables(args.h5)
    specs = wage_targets(args.facts, year)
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
