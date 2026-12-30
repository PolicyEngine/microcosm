"""Compare a finished US file with national SOI facts. Keep the JSON private."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from score_us_fiscal_targets import release

from microcosm.build.us_runtime import fiscal_targets as fiscal
from microcosm.build.us_runtime.target_aging import TargetProjectionFactors

POPULATION = "Tax units filing (files_return_for_aca_ptc), finished household weights"
GIFTS = "charitable_deduction"
LOSS = "limited_capital_loss"
HEALTH = "self_employed_health_insurance_ald"
AGI = "adjusted_gross_income"
HEAD = "head_of_household"
JUDGED = {GIFTS, LOSS, HEALTH}
COMPONENTS = ("charitable_cash_donations", "charitable_non_cash_donations")
MEASURES = {
    GIFTS: fiscal._CHARITY_MEASURES,
    LOSS: ("net_capital_loss_amount", "net_capital_loss_returns"),
    HEALTH: (HEALTH, HEALTH + "_returns"),
    "self_employed_pension_contribution_ald": (
        "self_employed_pension_contribution_ald",
        "self_employed_pension_contribution_ald_returns",
    ),
    "traditional_ira_deduction": ("ira_deduction_amount", "ira_deduction_returns"),
    "student_loan_interest_ald": (
        "student_loan_interest_ald",
        "student_loan_interest_ald_returns",
    ),
    "health_savings_account_ald": (
        "health_savings_account_ald",
        "health_savings_account_ald_returns",
    ),
    "business_net_losses": ("business_net_loss_amount", "business_net_loss_returns"),
    HEAD: (AGI, "return_count"),
}
BASES = ("dollars", "returns")
OPTIONAL_NAMES = {
    "student_loan_interest_ald": (
        "student_loan_interest_deduction_amount",
        "student_loan_interest_amount",
    ),
    "student_loan_interest_ald_returns": (
        "student_loan_interest_deduction_returns",
        "student_loan_interest_returns",
    ),
    "health_savings_account_ald": (
        "health_savings_account_deduction_amount",
        "hsa_deduction_amount",
    ),
    "health_savings_account_ald_returns": (
        "health_savings_account_deduction_returns",
        "hsa_deduction_returns",
    ),
    "self_employed_pension_contribution_ald_returns": (
        "self_employed_pension_contribution_returns",
    ),
}


def _national_rows(facts):
    # Table 1.4 also carries history for the growth series. Select one vintage
    # for the whole table, never the last available year of each measure.
    tables = defaultdict(list)
    for fact in facts:
        if (
            fiscal._geography_level(fact) != "country"
            or fiscal._source_name(fact) != "irs_soi"
        ):
            continue
        table = fiscal._str_at(fact, "layout", "record_set_id")
        match = re.fullmatch(
            r"irs_soi\.ty(\d{4})\.(table_1_4|table_1_[12](?:\.all_returns)?|"
            r"table_2_1\.itemized_(?:all_returns|charitable_by_agi))",
            table,
        )
        if not match:
            continue
        year, family = match.groups()
        group = fiscal._str_at(fact, "layout", "groupby_value_id")
        status = fiscal._dimensions(fact).get("filing_status", "all")
        if family.endswith("by_agi") and status == "all":
            key = "classes"
        elif family.startswith(("table_1_1", "table_1_2")):
            if status != HEAD and group != HEAD:
                continue
            if fiscal._agi_bounds(fact) != ("-inf", "inf"):
                continue
            key = HEAD
        elif group in ("all", "total") and fiscal._is_all_income_range(fact):
            key = GIFTS if family.startswith("table_2") else "national"
        else:
            continue
        tables[key].append((int(year), fact))

    return latest_rows(tables)


def latest_rows(tables):
    rows = defaultdict(list)
    for key, entries in tables.items():
        latest = max(year for year, _ in entries)
        for year, fact in entries:
            if year != latest:
                continue
            name = fiscal._source_record_id(fact)
            measure = fiscal._measure_id(fact)
            if not name or str(fiscal._period_value(fact)) != str(year):
                raise ValueError(f"{name} {measure} expected year {year}")
            rows[key, measure].append(fact)
    return rows


def _reference(item, basis, measure, members, factors, period):
    if not members:
        if item in JUDGED:
            raise ValueError(f"missing {measure}")
        return {
            "measure": measure,
            "also_checked": OPTIONAL_NAMES.get(measure, ()),
            "status": "no fact",
            "value": None,
        }
    year = int(fiscal._period_value(members[0]))
    factor = 1.0
    # Fixed loss limit per return, as in fiscal_targets. Counts stay at source.
    if basis == "dollars" and item != LOSS:
        projection = factors.for_soi_measure(
            measure, source_period=year, build_period=period
        )
        if projection is None:
            raise ValueError(f"missing growth factor for {measure} {year} to {period}")
        factor = projection.factor
    values = [fiscal._parsed_value_or_none(f) for f in members]
    if any(v is None or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"invalid {measure}")
    return {
        "measure": measure,
        "facts": [fiscal._source_record_id(f) for f in members],
        "year": year,
        "factor": factor,
        "value": math.fsum(values) * factor,
    }


def references(facts, period):
    rows = _national_rows(facts)
    factors = TargetProjectionFactors(facts)
    for item, pair in MEASURES.items():
        key = item if item in (GIFTS, HEAD) else "national"
        total = {}
        bands = defaultdict(dict)
        for basis, measure in zip(BASES, pair, strict=True):
            members = [
                f
                for name in (measure, *OPTIONAL_NAMES.get(measure, ()))
                for f in rows[key, name]
            ]
            if members:
                measure = fiscal._measure_id(members[0])
            if len(members) > 1:
                raise ValueError(
                    f"duplicate {measure} {fiscal._source_record_id(members[0])}"
                )
            total[basis] = _reference(item, basis, measure, members, factors, period)
            if item != GIFTS:
                continue
            classes = rows["classes", measure]
            if any(
                int(fiscal._period_value(f)) != total[basis]["year"] for f in classes
            ):
                raise ValueError(f"mixed years for {measure}")
            groups, reason = fiscal._charity_partition(
                measure, classes, fiscal._numeric_value(members[0])
            )
            if reason:
                raise ValueError(f"{measure} {reason}")
            # The partition validates all 22 classes before any share test.
            merged = defaultdict(list)
            for group in groups:
                lo, hi = map(float, group.bounds)
                bounds = (-math.inf, 100_000) if hi <= 100_000 else (lo, hi)
                merged[bounds].extend(group.facts)
            for bounds, subset in merged.items():
                bands[bounds][basis] = _reference(
                    item, basis, measure, subset, factors, period
                )
        yield item, None, total, True
        for bounds, band in bands.items():
            eligible = (
                band["dollars"]["value"]
                >= fiscal._ITEMIZED_AGI_MIN_SHARE * total["dollars"]["value"]
            )
            yield item, bounds, band, eligible


def _batch(frame, simulation):
    system = simulation.tax_benefit_system
    filers = release._soi_population_mask(frame, simulation, system, "filers")
    positions = release._tax_unit_to_household_positions(frame)
    weights = frame.weights_for("household").values[positions]
    columns = {"weight": weights}
    for item in (*MEASURES, *COMPONENTS):
        variable = AGI if item == HEAD else release.SOI_VARIABLE_MAP.get(item, item)
        values = release._soi_tax_unit_values(
            frame=frame, simulation=simulation, system=system, variable=variable
        )
        if item == HEAD:
            columns[AGI] = values
            status = release._filing_status_names(
                release._calculate_array(simulation, "filing_status")
            )
            columns[HEAD] = status == release.FILING_STATUS_MAP["Head of Household"]
        else:
            columns[item] = release._soi_component_row(values, item, indicator=False)
    columns["itemizes"] = release._calculate_array(
        simulation, "tax_unit_itemizes"
    ).astype(bool)
    result = pd.DataFrame(columns).loc[filers]
    if not np.isfinite(result.to_numpy(dtype=float)).all() or (result.weight < 0).any():
        raise ValueError("invalid model values or weights")
    return result


def simulation_for_year(frame, year, *, check_formula_inputs=True):
    if year == release.PERIOD:
        return release._input_batch_engine(frame)
    from policyengine_us import Microsimulation

    # The release helpers default both dataset and calculate calls to 2024.
    dataset = release._dataset_from_frame(
        frame, assert_no_formula_owned_columns=check_formula_inputs
    )
    dataset.time_period = str(year)
    engine = Microsimulation(dataset=release.us_dataset_through(dataset, year))

    class FileYear:
        tax_benefit_system = engine.tax_benefit_system

        def calculate(self, variable, *, period):
            return engine.calculate(variable, period=year)

    return FileYear()


def _largest(weights, values):
    dollars = weights * values
    total = dollars.sum()
    # Stable ordering keeps file order at a tie, even across batches.
    return [
        {
            "amount": float(values[i]),
            "weight": float(weights[i]),
            "share": float(dollars[i] / total),
        }
        for i in np.argsort(-dollars, kind="stable")[:10]
        if dollars[i] > 0 and total
    ]


def _ratio(a, b):
    return float(a / b) if a is not None and b else None


def compare(units, item, bounds, irs, eligible):
    label = item
    if item == GIFTS:
        units = units.loc[units.itemizes]
        if bounds:
            lo, hi = bounds
            units = units.loc[(units[AGI] >= lo) & (units[AGI] < hi)]
            label += f" [{lo:,.0f}, {hi:,.0f})"
    if item == HEAD:
        units = units.loc[units[HEAD]]
    weights = units.weight.to_numpy(dtype=float)
    values = units[AGI if item == HEAD else item].to_numpy(dtype=float)
    contributions = weights * values
    dollars = float(contributions.sum())
    returns = float(weights.sum() if item == HEAD else weights[values > 0].sum())
    model = {
        "dollars": dollars,
        "returns": returns,
        "per_return": _ratio(dollars, returns),
        "records": int(np.count_nonzero(contributions)),
        "effective": _ratio(dollars**2, np.square(contributions).sum()),
        "top_ten_share": sum(r["share"] for r in _largest(weights, values)),
    }
    if bounds and math.isinf(bounds[1]):
        model["largest"] = {
            k: _largest(weights, units[k].to_numpy()) for k in COMPONENTS
        }
    irs["per_return"] = _ratio(irs["dollars"]["value"], irs["returns"]["value"])
    differences = {}
    verdicts = {}
    for basis in BASES:
        target = irs[basis]["value"]
        diff = 100 * (model[basis] - target) / target if target else None
        differences[basis] = diff
        if item not in JUDGED:
            verdicts[basis] = "shown"
        elif not eligible:
            verdicts[basis] = "below 2%"
        elif diff is None:
            verdicts[basis] = "zero IRS base"
        else:
            verdicts[basis] = "hold" if abs(diff) <= 10 else "miss"
    return {
        "item": label,
        "model": model,
        "irs": irs,
        "difference_pct": differences,
        "verdict": verdicts,
    }


def _display(value):
    return "—" if value is None else f"{value:,.2f}"


def _table(rows):
    counts = Counter(v for row in rows for v in row["verdict"].values())
    reasons = {k: n for k, n in counts.items() if k not in ("shown", "hold", "miss")}
    why = ", ".join(f"{n} {k}" for k, n in reasons.items()) or "none"
    print(
        f"{counts['hold']} hold, {counts['miss']} miss, {sum(reasons.values())} unjudged ({why})"
    )
    print(POPULATION)
    print(
        "Item | basis | model | IRS | delta % | result | records | effective | top 10 % | year x factor and facts"
    )
    for row in rows:
        model, irs = row["model"], row["irs"]
        for basis in BASES:
            ref = irs[basis]
            source = (
                f"{ref['year']} x {ref['factor']:.6g} {', '.join(ref['facts'])}"
                if ref["value"] is not None
                else f"no fact {ref['measure']}"
            )
            print(
                row["item"],
                basis,
                _display(model[basis]),
                _display(ref["value"]),
                _display(row["difference_pct"][basis]),
                row["verdict"][basis],
                model["records"],
                _display(model["effective"]),
                _display(100 * model["top_ten_share"]),
                source,
                sep=" | ",
            )
        print(
            row["item"],
            "$/return",
            _display(model["per_return"]),
            _display(irs["per_return"]),
            sep=" | ",
        )
        for component, records in model.get("largest", {}).items():
            print(f"{component} top ten share {sum(r['share'] for r in records):.2%}")


def report_inputs(args, select, work):
    inputs = [args.h5, args.ledger_facts]
    if args.ledger_facts.is_dir():
        inputs.extend(
            args.ledger_facts / name
            for name in ("manifest.json", "consumer_facts.jsonl")
        )
    if args.out.exists() and any(args.out.samefile(p) for p in inputs):
        raise ValueError("output would overwrite an input")
    h5_sha = release._sha256(args.h5)
    year = int(pd.read_hdf(args.h5, "_time_period").item())
    artifact = release.load_ledger_consumer_artifact(args.ledger_facts)
    refs = select(artifact.facts, year)
    facts_sha = artifact.facts_sha256
    del artifact
    frame = release._load_frame(args.h5, expected_sha256=h5_sha)
    plan = release.household_batch_plan(
        frame, args.maximum_microsim_batch_size or None, work=work
    )
    return year, refs, release._input_run_batch_frames(frame, plan), facts_sha, h5_sha


def stamp(year, facts_sha, h5_sha):
    return {
        "population": POPULATION,
        "year": year,
        "h5_sha256": h5_sha,
        "ledger_facts_sha256": facts_sha,
        "policyengine_us_version": release._package_or_workspace_version(
            "policyengine-us"
        ),
        "commit": release._git_output("rev-parse", "HEAD"),
        "time": datetime.now(UTC).isoformat(),
    }


def _report(args):
    year, refs, batches, facts_sha, h5_sha = report_inputs(
        args, lambda facts, year: list(references(facts, year)), "tax items"
    )
    units = pd.concat(
        [_batch(batch, simulation_for_year(batch, year)) for batch in batches],
        ignore_index=True,
    )
    return {
        **stamp(year, facts_sha, h5_sha),
        "items": [compare(units, *ref) for ref in refs],
    }


def report_args(argv, description):
    parser = argparse.ArgumentParser(description=description)
    for flag in ("--h5", "--ledger-facts", "--out"):
        parser.add_argument(flag, required=True, type=Path)
    parser.add_argument(
        "--maximum-microsim-batch-size",
        "--maximum-microsimulation-batch-size",
        type=int,
        default=release.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE,
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = report_args(argv, __doc__)
    try:
        with redirect_stdout(sys.stderr):
            report = _report(args)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        _table(report["items"])
    except Exception as exc:
        print(f"0 hold, 0 miss, 18 unjudged (report stopped: {exc})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
