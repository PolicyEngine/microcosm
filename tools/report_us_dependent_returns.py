"""Compare finished US weights under three ways of counting dependent returns."""

import json
import math
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from itertools import combinations, product
from typing import NamedTuple

import numpy as np
import pandas as pd
import report_us_tax_items as shared
from report_us_tax_items import AGI, fiscal, release

from microcosm.build.us_runtime import support_provenance as provenance
from microcosm.build.us_runtime.acs_transfer import acs_tax_unit_head_or_spouse
from microcosm.frame import Frame

COUNT = "return_count"
PEOPLE = "tax_filer_individual_count"
WAGES = "wages_salaries_amount"
INTEREST = "taxable_interest_amount"
GAINS = "net_capital_gains_amount"
BUSINESS = "schedule_c_income_amount"
PARTNERSHIP = "partnership_scorp_income_amount"
BANDS = (COUNT, AGI, WAGES, INTEREST, GAINS)
BREAKDOWN = (WAGES, INTEREST, "ordinary_dividends_amount", GAINS, BUSINESS)
WAYS = ("today", "required", "upper_required_plus_wage_earners")
AMOUNTS = (
    AGI,
    PEOPLE,
    WAGES,
    INTEREST,
    "tax_exempt_interest_amount",
    "ordinary_dividends_amount",
    "qualified_dividends_amount",
    "taxable_pension_income_amount",
    "taxable_ira_distributions_amount",
    "unemployment_compensation_amount",
    GAINS,
    "net_capital_loss_amount",
    BUSINESS,
    "business_net_income_amount",
    "business_net_loss_amount",
    PARTNERSHIP,
    "partnership_net_income_amount",
    "partnership_net_loss_amount",
    "s_corporation_net_income_amount",
    "s_corporation_net_loss_amount",
    "rental_royalty_income_amount",
    "ira_deduction_amount",
    "taxable_income_amount",
    "income_tax_before_credits_amount",
    "income_tax_liability_amount",
)
SOURCES = {m: fiscal.SOI_AMOUNT_MEASURE_VARIABLES[m] for m in AMOUNTS}
SOURCES.update(
    {
        m: source
        for m, source in fiscal.SOI_RETURN_MEASURE_VARIABLES.items()
        if m == COUNT
        or (
            m.endswith("_returns") and m.removesuffix("_returns") + "_amount" in AMOUNTS
        )
    }
)
# The existing report also checks the optional count alongside the IRA amount.
ira_amount, ira_count = shared.MEASURES["traditional_ira_deduction"]
SOURCES[ira_count] = SOURCES[ira_amount]


def mapping():
    result = {}
    for measure, source in SOURCES.items():
        negative, _ = release._signed_component([-1, 1], source)
        result[measure] = {
            "source": source,
            "variables": fiscal.SOI_DIFFERENCE_CONCEPTS.get(source, ())
            if source not in release.SOI_VARIABLE_MAP
            else (release.SOI_VARIABLE_MAP[source],),
            "operation": "rounded nonnegative difference"
            if source in fiscal.SOI_DIFFERENCE_CONCEPTS
            else "sum",
            "sign": "signed"
            if negative < 0
            else "loss magnitude"
            if negative
            else "positive",
            "basis": "people"
            if measure == PEOPLE
            else "dollars"
            if measure in AMOUNTS
            else "returns",
        }
    return result


def fact_value(fact):
    value = fiscal._parsed_value_or_none(fact)
    if value is None or not math.isfinite(value):
        raise ValueError(f"invalid {fiscal._measure_id(fact)}")
    return value


def national(fact):
    return fiscal._is_all_income_range(fact) and fiscal._str_at(
        fact, "layout", "groupby_value_id"
    ) in ("all", "total")


def references(facts, year):
    tables = defaultdict(list)
    excluded = "table_4_3.all_returns_excluding_dependents"
    for fact in facts:
        if (
            fiscal._source_name(fact) != "irs_soi"
            or fiscal._geography_level(fact) != "country"
        ):
            continue
        match = re.fullmatch(
            r"irs_soi\.ty(\d{4})\.(table_1_[14]|table_1_2\.all_returns|historic_table_2\.us|table_4_3\.all_returns_excluding_dependents)",
            fiscal._str_at(fact, "layout", "record_set_id"),
        )
        if match and fiscal._dimensions(fact).get("filing_status", "all") == "all":
            vintage, table = match.groups()
            # The comparison needs the matching vintage even if Table 4.3
            # also has a newer year than the corresponding all-return table.
            key = (excluded, int(vintage)) if table == excluded else table
            tables[key].append((int(vintage), fact))

    rows = shared.latest_rows(tables)
    factors = shared.TargetProjectionFactors(facts)
    refs = {}
    controls = {
        pair.lower_measure: pair for pair in fiscal.us_national_soi_nesting().pairs
    }
    historic = "historic_table_2.us"
    for measure, source in SOURCES.items():
        pair = controls.get(measure)
        preferred = pair.control_record_set_family if pair else "table_1_4"
        order = ("table_1_1", "table_1_4", "table_1_2.all_returns", historic)
        for table in sorted(order, key=lambda t: not t.startswith(preferred)):
            seen = set()
            for fact in rows[table, measure]:
                bounds = tuple(map(float, fiscal._agi_bounds(fact)))
                if bounds == (-math.inf, math.inf):
                    if not national(fact):
                        continue
                    bounds = None
                elif measure not in BANDS:
                    continue
                key = measure, bounds
                if key in seen:
                    raise ValueError(f"duplicate {measure} in {table}")
                seen.add(key)
                if key in refs:
                    continue
                vintage = int(fiscal._period_value(fact))
                value = fact_value(fact)
                if table == historic and pair and pair.drops_without_control:
                    control = refs.get((measure, None))
                    if not control or control["year"] < vintage:
                        continue
                factor = 1.0
                if measure in AMOUNTS and measure != PEOPLE and source != shared.LOSS:
                    growth = factors.for_soi_measure(
                        measure, source_period=vintage, build_period=year
                    )
                    if growth is None:
                        raise ValueError(f"missing growth factor for {measure}")
                    factor = growth.factor
                ref = {
                    "table": table,
                    "year": vintage,
                    "factor": factor,
                    "value": value * factor,
                }
                if table == historic and bounds:
                    # Preserve HT2 shares at the national control level.
                    # This also bridges line 7 to taxable gains in Table 1.4.
                    control = refs.get((measure, None))
                    totals = [f for f in rows[table, measure] if national(f)]
                    if control and totals:
                        denominator = fact_value(totals[0])
                        if not denominator:
                            raise ValueError(f"zero historic total for {measure}")
                        ref["factor"] = control["value"] / denominator
                        ref["value"] = value * ref["factor"]
                if bounds is None:
                    other = [
                        f for f in rows[(excluded, vintage), measure] if national(f)
                    ]
                    if len(other) > 1:
                        raise ValueError(f"duplicate {measure} in Table 4.3")
                    if other:
                        ref["dependent_share"] = shared._ratio(
                            value - fact_value(other[0]), value
                        )
                refs[key] = ref
    return refs


def separate(frame, dependent, retained):
    # Only the tax-unit links change. Never inherit a claimant's unit inputs.
    person = frame.person.copy()
    n = frame.n("tax_unit")
    ids = np.arange(1, n + dependent.sum() + 1)
    links = (
        pd.Index(frame.table("tax_unit").tax_unit_id).get_indexer(
            person.person_tax_unit_id
        )
        + 1
    )
    links[dependent] = ids[n:]
    person["person_tax_unit_id"] = links
    person["tax_unit_role_input"] = np.where(
        dependent, "HEAD", person.tax_unit_role_input
    )
    for flag in (
        "claimable_as_dependent_on_another_return",
        "claimed_as_dependent_on_another_return",
    ):
        person[flag] = dependent | person.get(flag, False)
    for name in retained:
        if name in person:
            person[name] = person[name].mask(dependent, 0)
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables.update(person=person, tax_unit=pd.DataFrame({"tax_unit_id": ids}))
    return Frame(tables, frame.schema, {"household": frame.weights_for("household")})


def components(frame, sim, adults=None):
    system = sim.tax_benefit_system

    def values(variable):
        # This mapped unit variable is itself an all-member sum. Restrict
        # its person input too, or the two returns repeat a partner's income.
        if (
            adults is not None
            and variable == release.SOI_VARIABLE_MAP[SOURCES[PARTNERSHIP]]
        ):
            (variable,) = system.variables[variable].adds
        if (
            adults is not None
            and release._variable_entity(system, variable) == "person"
        ):
            raw = release._calculate_array(sim, variable)
            return release._person_variable_to_tax_unit(
                frame=frame, values=np.where(adults, raw, 0)
            )
        return release._soi_tax_unit_values(
            frame=frame, simulation=sim, system=system, variable=variable
        )

    result = {"count": np.ones(frame.n("tax_unit"))}
    for source in dict.fromkeys(SOURCES.values()):
        if source in fiscal.SOI_DIFFERENCE_CONCEPTS:
            result[source] = fiscal.soi_difference_concept_values(
                *(values(v) for v in fiscal.SOI_DIFFERENCE_CONCEPTS[source])
            )
        elif source != "count":
            result[source] = values(release.SOI_VARIABLE_MAP[source])
    return pd.DataFrame(result)


def channels(frame):
    for entity in ("person", "household"):
        table = frame.table(entity)
        if provenance.has_support_role_metadata(table, entity=entity):
            role = provenance.support_role_series(table, entity=entity)
            physical = provenance.support_gate_source_channel_series(
                table, entity=entity
            )
            source = physical.mask(
                role == provenance.PUF_TAX_DETAIL_SUPPORT_CHANNEL,
                provenance.PUF_TAX_DETAIL_SUPPORT_CHANNEL,
            )
            if entity == "household":
                source.index = table.household_id
                source = source.loc[frame.person.person_household_id]
            allowed = (
                provenance.BASE_ASEC_SUPPORT_CHANNEL,
                "acs",
                provenance.PUF_TAX_DETAIL_SUPPORT_CHANNEL,
            )
            return source.where(source.isin(allowed), "unknown").to_numpy()
    return np.full(frame.n("person"), "unknown")


class Batch(NamedTuple):
    today: pd.DataFrame
    claimants: pd.DataFrame
    children: pd.DataFrame
    parents: np.ndarray
    filers: np.ndarray
    weights: np.ndarray


def batch(frame, year):
    person = frame.person
    adults, invalid = acs_tax_unit_head_or_spouse(
        person.tax_unit_role_input, person.person_tax_unit_id
    )
    if invalid.any():
        raise ValueError("invalid tax unit roles")
    # As for release._input_batch_engine, read finished inputs as stored.
    sim = shared.simulation_for_year(frame, year, check_formula_inputs=False)
    system = sim.tax_benefit_system
    filers = release._soi_population_mask(frame, sim, system, "filers")
    weights = frame.weights_for("household").values[
        release._tax_unit_to_household_positions(frame)
    ]
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid household weights")
    today = components(frame, sim)
    claimants = components(frame, sim, adults)
    for name in ("filing_status", "income_tax_non_refundable_credits"):
        today[name] = release._calculate_array(sim, name)
        claimants[name] = today[name]
    dependent = ~adults
    parents = pd.Index(frame.table("tax_unit").tax_unit_id).get_indexer(
        person.person_tax_unit_id[dependent]
    )
    children = today.iloc[:0].copy()
    if dependent.any():
        retained = system.parameters(
            str(year)
        ).gov.irs.ald.filer_amounts_recorded_on_dependents
        singles = separate(frame, dependent, retained)
        own = shared.simulation_for_year(singles, year, check_formula_inputs=False)
        children = components(singles, own).iloc[len(today) :].copy()
        required = release._calculate_array(own, "tax_unit_is_required_to_file")[
            len(today) :
        ].astype(bool)
        children["source"] = channels(frame)[dependent]
        children["required"] = required
        children["claimant_files"] = filers[parents]
        children["weight"] = weights[parents]
    else:
        children = children.assign(
            source="", required=False, claimant_files=False, weight=0.0
        )
    return Batch(today, claimants, children, parents, filers, weights)


def scored(units, measure, bounds):
    source = SOURCES[measure]
    values = release._soi_component_row(
        units[source].to_numpy(), source, indicator=measure not in AMOUNTS
    )
    if bounds:
        lo, hi = bounds
        values = values * ((units[AGI].to_numpy() >= lo) & (units[AGI].to_numpy() < hi))
    return values


def contributions(data, measure, bounds):
    today, claimants, children, parents, filers, weights = data
    baseline = scored(today, measure, bounds) * filers
    base = scored(claimants, measure, bounds) * filers
    own = scored(children, measure, bounds)
    required = children.required.to_numpy(dtype=bool)
    upper = required | (children[SOURCES[WAGES]].to_numpy() > 0)

    # Pair each change with its original tax unit before computing support.
    def added(mask):
        return np.bincount(parents, weights=own * mask, minlength=len(base))

    return (
        np.column_stack((baseline, base + added(required), base + added(upper), base))
        * weights[:, None]
    )


def comparison(parts, ref):
    totals = dict(zip(WAYS, map(float, parts[:, :3].sum(axis=0)), strict=True))
    target = ref.get("value")
    changes = {}
    for i, j in combinations(range(3), 2):
        delta = parts[:, j] - parts[:, i]
        changes[f"{WAYS[j]}_minus_{WAYS[i]}"] = {
            "change": float(delta.sum()),
            "records": int(np.count_nonzero(delta)),
            "effective": shared._ratio(np.abs(delta).sum() ** 2, np.square(delta).sum())
            or 0.0,
        }
    base = parts[:, 3].sum()
    return {
        "irs": ref or "no fact",
        "totals": totals,
        "difference_pct": {
            k: 100 * (v - target) / target if target else None
            for k, v in totals.items()
        },
        "changes": changes,
        "dependent_share": {
            "irs": ref.get("dependent_share", "no fact"),
            **{
                k: shared._ratio(v - base, v) for k, v in totals.items() if k != WAYS[0]
            },
        },
    }


def breakdown(children):
    result = []
    for source in sorted(
        set(children.source)
        | {"asec", "acs", provenance.PUF_TAX_DETAIL_SUPPORT_CHANNEL}
    ):
        for files, required in product((False, True), repeat=2):
            group = children.loc[
                (children.source == source)
                & (children.claimant_files == files)
                & (children.required == required)
            ]
            result.append(
                {
                    "source": source,
                    "claimant_files": files,
                    "required": required,
                    "amounts": {
                        m: float((group[SOURCES[m]] * group.weight).sum())
                        for m in BREAKDOWN
                    },
                }
            )
    return result


def report(args):
    year, refs, batches, facts_sha, h5_sha = shared.report_inputs(
        args, references, "dependent returns"
    )
    data = [batch(frame, year) for frame in batches]

    def row(measure, bounds=None):
        parts = np.concatenate([contributions(d, measure, bounds) for d in data])
        if not np.isfinite(parts).all():
            raise ValueError(f"nonfinite {measure}")
        return comparison(parts, refs.get((measure, bounds), {}))

    bands = sorted({bounds for _, bounds in refs if bounds})
    return {
        **shared.stamp(year, facts_sha, h5_sha),
        "mapping": mapping(),
        "national": {m: row(m) for m in SOURCES},
        "bands": {
            f"[{lo:g}, {hi:g})": {m: row(m, (lo, hi)) for m in BANDS}
            for lo, hi in bands
        },
        "dependent_amounts": breakdown(
            pd.concat([d.children for d in data], ignore_index=True)
        ),
    }


def main(argv=None):
    args = shared.report_args(argv, __doc__)
    try:
        with redirect_stdout(sys.stderr):
            result = report(args)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except Exception as exc:
        print(f"report stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
