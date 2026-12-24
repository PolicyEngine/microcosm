"""Restate amounts by record year and run the package's own model. usage: score.py <part> <output folder>"""

import gc
import json
import resource
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PART, OUT = sys.argv[1], Path(sys.argv[2])
T0 = time.time()
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
TO = 2024
RAW = ["SPM_TENMORTSTATUS", "SPM_NUMPER", "SPM_POOR", "SPM_CAPWKCCXPNS", "SPM_WKXPNS", "SPM_CHILDCAREXPNS", "SPM_SNAPSUB", "SPM_MEDXPNS", "SPM_FEDTAX", "SPM_STTAX", "SPM_FICA", "SPM_POVTHRESHOLD", "SPM_RESOURCES", "SPM_TOTVAL", "WKSWORK"]
UNIT = ["spm_unit_net_income", "spm_unit_spm_threshold", "spm_unit_capped_work_childcare_expenses", "spm_unit_work_expenses", "spm_unit_pre_subsidy_childcare_expenses", "spm_unit_head_spouse_earned_cap", "spm_unit_medical_out_of_pocket_expenses", "spm_unit_payroll_tax", "spm_unit_self_employment_tax", "spm_unit_federal_tax", "spm_unit_state_tax", "spm_unit_market_income", "spm_unit_benefits", "snap_gross_income", "snap_net_income", "snap_fpg"]


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def links_of(person):
    return {g: next(c for c in (f"person_{g}_id", f"{g}_id") if c in person) for g in GROUPS}


def line_up(person, tables):
    """Give each row of each table its record year, record half and weight, from its people."""
    links, out = links_of(person), {}
    for g in GROUPS:
        first = pd.DataFrame({"g": person[links[g]].to_numpy(), "y": person["_y"].to_numpy(), "c": person["_c"].to_numpy()})
        if (first.groupby("g")[["y", "c"]].nunique() > 1).any().any():
            raise ValueError(f"{g} mixes records")
        first = first.drop_duplicates("g").set_index("g").reindex(tables[g][f"{g}_id"])
        if first.isna().any().any():
            raise ValueError(f"{g} without people")
        out[g] = (first["y"].to_numpy(int), first["c"].to_numpy(str))
    out["person"] = (person["_y"].to_numpy(int), person["_c"].to_numpy(str))
    return out


def restate(tables, weights, lines, columns, factor, level, seen):
    """Restate listed amounts by record year."""
    done, log = {k: v.copy(deep=False) for k, v in tables.items()}, {}
    for name, rule in columns.items():
        table = rule["table"]
        y, c = lines[table]
        x = tables[table][name].to_numpy(float)
        by = {int(s): factor(name, int(s)) for s in np.unique(y)}
        f = np.array([by[int(s)] for s in y], dtype=float)
        second = c != "asec"
        if rule["second"] == "none":
            f[second] = 1.0
        elif rule["second"] == "equal":
            p = seen[rule["raw"]] * rule["k"]
            base = ~second & (p != 0) & (x != 0)
            same = (p != 0) & (x != 0) & (np.abs(x - p * np.median(x[base] / p[base])) <= 0.001 * np.abs(x))
            f[second & ~same] = 1.0
        elif rule["second"] != "all":
            raise ValueError(rule)
        w = weights[table]
        z = x * f
        before, after, size = float((x * w).sum()), float((z * w).sum()), float((np.abs(x) * w).sum())
        k, how = 1.0, "none"
        if level and size > 0:
            k, how = (before / after, "total") if after else (float("nan"), "total")
            if not 0.6 < k < 1.6:
                k, how = size / float((np.abs(z) * w).sum()), "size"
            z = z * k
        frame = done[table]
        frame[name] = z.astype(tables[table][name].dtype)
        cells = {}
        for s in np.unique(y):
            for h in np.unique(c):
                m = (y == s) & (c == h)
                cells[f"{h} {s}"] = [float(w[m].sum()), float((x * w)[m].sum()), float((x * f * w)[m].sum()), float((frame[name].to_numpy(float) * w)[m].sum()), float(w[m & (x != 0)].sum())]
        log[name] = {
            "by": by,
            "cells": cells,
            "rows moved": int((f != 1).sum()),
            "rows with amount": int((x != 0).sum()),
            "before": before,
            "after": after,
            "end": float((frame[name].to_numpy(float) * w).sum()),
            "size": size,
            "level": k,
            "how": how,
        }
    return done, log


def people_rates(flags, unit, weight, age, year):
    """Count people by unit flag."""
    out = {}
    known = ~np.isnan(flags)
    for who, mask in (("all", np.ones(len(age), bool)), ("child", age <= 17)):
        m = mask & known
        out[f"rate_{who}"] = float(weight[m & (flags == 1)].sum() / weight[m].sum())
        out[f"count_{who}"] = float(weight[m & (flags == 1)].sum())
        out[f"base_{who}"] = float(weight[m].sum())
        for s in np.unique(year):
            k = m & (year == s)
            out[f"rate_{who}_{s}"] = float(weight[k & (flags == 1)].sum() / max(weight[k].sum(), 1e-9))
    return out


PEOPLE = "calibration.gov.census.populations.total"


def is_total(path):
    """Whether a growth path names a national total, as later engine versions define it."""
    return bool(path) and path.startswith(("calibration.gov.cbo.", "calibration.gov.irs.soi.")) and not any(w in path.rpartition(".")[2] for w in ("per_capita", "per_enrollee"))


def head(year):
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    return float(ea._resolve_parameter(system.parameters, PEOPLE)(f"{year}-01-01"))


def path_of(name):
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    return ea.MICRODATA_UPRATING_OVERRIDES.get(name) or getattr(system.variables.get(name), "uprating", None)


def per_head(tables, year):
    """Divide each amount that grew by a national total by the growth in people since TO."""
    ratio, out, moved = head(TO) / head(year), {}, []
    for entity, t in tables.items():
        t = t.copy(deep=False)
        for name in t.columns:
            if t[name].dtype.kind == "f" and not name.endswith("_weight") and is_total(path_of(name)):
                t[name] = (t[name].to_numpy(float) * ratio).astype(t[name].dtype)
                moved.append(name)
        out[entity] = t
    return out, {"ratio": ratio, "moved": moved}


def put_cost(tables, meta, y, year):
    """Use the record's own expense amount in place of the calculated one, brought to the year by prices."""
    from policyengine_us.system import system

    name = "spm_unit_capped_work_childcare_expenses"
    cpi = system.parameters.gov.bls.cpi.cpi_u
    mean = {s: np.mean([cpi(f"{s}-{m:02d}-01") for m in range(1, 13)]) for s in range(2022, 2026)}
    on = float(cpi(f"{year}-01-01") / cpi(f"{TO}-01-01"))
    person, unit = tables["person"], tables["spm_unit"].copy(deep=False)
    first = pd.DataFrame({"u": person[links_of(person)["spm_unit"]].to_numpy(), "v": meta["SPM_CAPWKCCXPNS"].to_numpy(float)}).drop_duplicates("u").set_index("u")["v"].reindex(unit["spm_unit_id"]).to_numpy()
    if np.isnan(first).any():
        raise ValueError("a unit without the raw amount")
    unit[name] = (first * np.array([mean[TO] / mean[int(s)] for s in y]) * on).astype("float32")
    return tables | {"spm_unit": unit}, {"on": on, "mean": float(unit[name].mean())}


def pick_factor(kind, each=False):
    """Return factor(column, year)."""
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    find = getattr(ea, "_resolve_uprating_parameter", ea._resolve_parameter)
    cpi = system.parameters.gov.bls.cpi.cpi_u
    prices = {y: np.mean([cpi(f"{y}-{m:02d}-01") for m in range(1, 13)]) for y in range(2022, 2026)}
    if kind == "0":
        return lambda name, y: 1.0
    if kind == "2":
        return lambda name, y: float(prices[TO] / prices[y])
    if kind == "3":
        from policyengine.tax_benefit_models.us.spm import resolve_spm_selection
        from policyengine_us.spm import create_spm_provider

        national = create_spm_provider({**resolve_spm_selection(), "geography_kind": "national"})
        need = {y: float(national._amounts(y, 2, 2, "renter", None)[0]) for y in range(2022, 2026)}
        return lambda name, y: need[TO] / need[y]

    def own(name, y):
        path = ea.MICRODATA_UPRATING_OVERRIDES.get(name) or getattr(system.variables[name], "uprating", None)
        p = find(system.parameters, path) if path else None
        if p is None:
            return float(prices[TO] / prices[y])
        dated = {v.instant_str[:4] for v in p.values_list}
        a, b = p(f"{y}-01-01"), p(f"{TO}-01-01")
        if str(y) not in dated or str(TO) not in dated or not a or not b:
            return float(prices[TO] / prices[y])
        g = float(b / a)
        if each and is_total(path):
            g *= head(y) / head(TO)
        return g

    return own


CHANGES = {
    "none": None,
    "r1": {
        "gov.irs.credits.ctc.amount.arpa[0].amount": 3_600,
        "gov.irs.credits.ctc.amount.arpa[1].amount": 3_000,
        "gov.irs.credits.ctc.amount.base[1].threshold": 18,
        "gov.irs.credits.ctc.phase_out.arpa.in_effect": True,
        "gov.irs.credits.ctc.refundable.fully_refundable": True,
    },
    "r2": {
        "gov.contrib.ubi_center.basic_income.amount.person.by_age[0].amount": 1_000,
        "gov.contrib.ubi_center.basic_income.amount.person.by_age[1].amount": 1_000,
    },
}


def change_of(name, year):
    if name != "r3":
        return CHANGES[name]
    from policyengine_us.system import system

    p = system.parameters.gov.irs.credits.eitc
    out = {}
    for i in range(4):
        out[f"gov.irs.credits.eitc.max[{i}].amount"] = 1.5 * p.max.brackets[i].amount(f"{year}-01-01")
        out[f"gov.irs.credits.eitc.phase_in_rate[{i}].amount"] = 1.5 * p.phase_in_rate.brackets[i].amount(f"{year}-01-01")
    return out


def bundle_of(simulation):
    try:
        return {k: str(v) for k, v in simulation.release_bundle.items()}
    except Exception as error:
        return {"error": repr(error)}


def extra_run(pe, year, rows):
    m = pe.us.managed_microsimulation()
    flag = m.calc("spm_unit_is_in_spm_poverty", period=year, map_to="person")
    deep = m.calc("spm_unit_is_in_deep_spm_poverty", period=year, map_to="person")
    age = m.calc("age", period=year)
    child = age < 18
    rows.append({"run": ["managed", "x", year, "none"], "out": {"all": float((flag > 0).mean()), "child": float((flag > 0)[child].mean()), "deep": float((deep > 0).mean()), "deep child": float((deep > 0)[child].mean()), "count": float((flag > 0).sum())}})
    say("managed", year)


def main():
    import policyengine as pe
    from microdf import MicroDataFrame
    from policyengine.core import Simulation
    from policyengine.outputs.poverty import calculate_us_poverty_by_age, calculate_us_poverty_rates
    from policyengine.provenance.dataset_materialization import materialize_dataset
    from policyengine.tax_benefit_models.us.datasets import PolicyEngineUSDataset, USYearData, ensure_datasets

    plan = json.loads((HERE / "plan.json").read_text())[PART]
    spec = json.loads((HERE / "columns.json").read_text())[plan["file"]]
    names = ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator", "microdf-python")
    versions = {p: metadata.version(p) for p in names}
    source = materialize_dataset("us", None, data_dir=Path("data"))
    stamp = {"part": PART, "versions": versions, "file": source.source_uri, "sha256": source.bundle_dataset.sha256}
    if not stamp["sha256"].startswith(plan["sha"]):
        raise ValueError("unexpected file")
    say(stamp)

    with pd.HDFStore(source.path, mode="r") as store:
        whole = store["person"]
    stored = whole[["person_id", "source_year", "person_support_channel", "SS_VAL", *RAW]].set_index("person_id")
    del whole
    years = sorted({r[2] for r in plan["runs"]} | set(plan.get("years", [])))
    cut = {d.year: d for d in ensure_datasets(years=years, data_folder="data").values()}
    gc.collect()
    say("cut", list(cut))

    extra = {
        "person": ["weeks_worked", "is_adult", "spm_work_childcare_earnings"],
        "spm_unit": UNIT,
        "tax_unit": ["basic_income"],
    }
    rows = []

    def base_tables(year):
        d = cut[year].data
        tables = {k: pd.DataFrame(getattr(d, k)) for k in ("person",) + GROUPS}
        if plan.get("share"):
            homes = tables["household"]["household_id"]
            keep = set(homes.sample(frac=plan["share"], random_state=1))
            person = tables["person"]
            person = person[person[links_of(person)["household"]].isin(keep)]
            tables = {"person": person.reset_index(drop=True)} | {
                g: tables[g][tables[g][f"{g}_id"].isin(set(person[links_of(person)[g]]))].reset_index(drop=True) for g in GROUPS
            }
        return tables

    def count(simulation, how, full):
        out = {}
        for r in calculate_us_poverty_rates(simulation).outputs:
            out |= {f"{r.poverty_type} all rate": r.rate, f"{r.poverty_type} all count": r.headcount, f"{r.poverty_type} all base": r.total_population}
        for r in calculate_us_poverty_by_age(simulation).outputs:
            out |= {f"{r.poverty_type} {r.filter_group} rate": r.rate, f"{r.poverty_type} {r.filter_group} count": r.headcount, f"{r.poverty_type} {r.filter_group} base": r.total_population}
        d = simulation.output_dataset.data
        person, unit = pd.DataFrame(d.person), pd.DataFrame(d.spm_unit).set_index("spm_unit_id")
        meta = stored.reindex(person["person_id"])
        w, age, y = person["person_weight"].to_numpy(float), person["age"].to_numpy(float), meta["source_year"].to_numpy(int)
        at = person["spm_unit_id"]
        for kind, name in (("spm", "spm_unit_is_in_spm_poverty"), ("spm_deep", "spm_unit_is_in_deep_spm_poverty")):
            flags = unit[name].reindex(at).to_numpy(float)
            out |= {f"hand {kind} {k}": v for k, v in people_rates(flags, at, w, age, y).items()}
        c = meta["person_support_channel"].to_numpy(str)
        flags = unit["spm_unit_is_in_spm_poverty"].reindex(at).to_numpy(float)
        for half in np.unique(c):
            for s in np.unique(y):
                m = (c == half) & (y == s)
                out[f"half {half} {s}"] = [float(w[m].sum()), float(np.nansum(w[m] * flags[m]) / max(w[m].sum(), 1e-9))]
        money = {"household": ["household_net_income", "household_benefits", "household_tax", "household_market_income"], "tax_unit": ["income_tax", "employee_payroll_tax", "state_income_tax", "eitc", "ctc", "basic_income"], "person": ["employment_income", "ssi", "social_security", "unemployment_compensation"], "spm_unit": ["snap", "tanf", "spm_unit_net_income"]}
        for table, columns in money.items():
            t = pd.DataFrame(getattr(d, table))
            for name in columns:
                if name in t:
                    out[f"sum {name}"] = float((t[name].to_numpy(float) * t[f"{table}_weight"].to_numpy(float)).sum())
        gap = (unit["spm_unit_spm_threshold"] - unit["spm_unit_net_income"]).to_numpy(float)
        out["spm units within 1000"] = int((np.abs(gap) < 1000).sum())
        uw = unit["spm_unit_weight"].to_numpy(float)
        got = unit["snap"].to_numpy(float) > 0
        gross, less = (unit[k].to_numpy(float) / unit["snap_fpg"].to_numpy(float) for k in ("snap_gross_income", "snap_net_income"))
        out["aid"] = {"units": float(uw[got].sum()), "gross over 130": float(uw[got & (gross > 1.3)].sum() / uw[got].sum()), "net over 100": float(uw[got & (less > 1.0)].sum() / uw[got].sum()), "total": float((uw * unit["snap"].to_numpy(float)).sum())}
        sums = pd.DataFrame({"u": at.to_numpy(), "people": w, "kids": w * (age < 18), "n": 1.0, "weeks": person["weeks_worked"].to_numpy(float), "work weeks": person["weeks_worked"].to_numpy(float).clip(0, 52) * (person["is_adult"].to_numpy(float) > 0) * (person["spm_work_childcare_earnings"].to_numpy(float) > 0)}).groupby("u").sum().reindex(unit.index)
        first = meta.assign(u=at.to_numpy()).drop_duplicates("u").set_index("u").reindex(unit.index)
        table = {"id": unit.index.to_numpy(np.int64), "w": uw, "year": first["source_year"].to_numpy(np.int16), "second": (first["person_support_channel"].to_numpy(str) != "asec"), "poor": unit["spm_unit_is_in_spm_poverty"].to_numpy(np.float32), "deep": unit["spm_unit_is_in_deep_spm_poverty"].to_numpy(np.float32), "snap": unit["snap"].to_numpy(np.float64)}
        table |= {k: sums[k].to_numpy(np.float64) for k in ("people", "kids", "n", "weeks", "work weeks")}
        table |= {k: unit[k].to_numpy(np.float32) for k in (UNIT if full else UNIT[:2])}
        if full:
            table |= {k: first[k].to_numpy(np.float32) for k in RAW}
        np.savez_compressed(OUT / f"units-{PART}-{how}.npz", **table)
        return out

    def in_blocks(done, how, year, change):
        """Run the model on blocks of homes and join the outputs into one result."""
        homes = done["household"]["household_id"].to_numpy()
        links = links_of(done["person"])
        parts, last = [], None
        for block in np.array_split(homes, plan.get("blocks", 1)):
            person = done["person"]
            person = person[person[links["household"]].isin(set(block))]
            tables = {"person": person} | {g: done[g][done[g][f"{g}_id"].isin(set(person[links[g]]))] for g in GROUPS}
            data = USYearData(**{k: MicroDataFrame(t.reset_index(drop=True), weights=f"{k}_weight") for k, t in tables.items()})
            dataset = PolicyEngineUSDataset(id=f"{PART}-{how}-{len(parts)}", name=how, description=how, filepath=None, year=year, metadata=dict(cut[year].metadata), data=data)
            last = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model, policy=change_of(change, year), extra_variables=extra)
            last.run()
            parts.append({k: pd.DataFrame(getattr(last.output_dataset.data, k)) for k in ("person",) + GROUPS})
            del data, dataset, tables, person
            gc.collect()
            say("block", len(parts))
        joined = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}
        for k, t in joined.items():
            if len(t) != len(done[k]) or t[f"{k}_id"].duplicated().any():
                raise ValueError(f"{k}: blocks do not add up")
        last.output_dataset = last.output_dataset.model_copy(update={"data": USYearData(**{k: MicroDataFrame(t, weights=f"{k}_weight") for k, t in joined.items()})})
        return last

    if plan.get("own"):
        for year in years:
            whole = cut[year]
            if plan.get("share"):
                whole = PolicyEngineUSDataset(id=f"{PART}-part", name="part", description="part", filepath=None, year=year, metadata=dict(cut[year].metadata), data=USYearData(**{k: MicroDataFrame(t, weights=f"{k}_weight") for k, t in base_tables(year).items()}))
            if "managed" == plan["own"]:
                extra_run(pe, year, rows)
                (OUT / f"rows-{PART}.json").write_text(json.dumps({"stamp": stamp, "rows": rows}, indent=1, default=str))
                continue
            own = Simulation(dataset=whole, tax_benefit_model_version=pe.us.model, extra_variables=extra)
            own.ensure()
            rows.append({"run": ["own", "x", year, "none"], "out": count(own, f"own{year}", False), "bundle": bundle_of(own)})
            (OUT / f"rows-{PART}.json").write_text(json.dumps({"stamp": stamp, "rows": rows}, indent=1, default=str))
            say("own", year)
            del own
            gc.collect()
    made = {}
    for kind, version, year, change, *more in plan["runs"]:
        each, cost = "each" in more, "cost" in more
        how = f"{kind}{version}{year}{change}{''.join(more)}"
        try:
            if made.get("key") != (kind, version, year, more):
                made.clear()
                gc.collect()
                tables = base_tables(year)
                person = tables["person"].copy(deep=False)
                meta = stored.reindex(person["person_id"])
                if meta[["source_year", "person_support_channel"]].isna().any().any():
                    raise ValueError("person without a record")
                person["_y"], person["_c"] = meta["source_year"].to_numpy(int), meta["person_support_channel"].to_numpy(str)
                lines = line_up(person, tables)
                weights = {k: t[f"{k}_weight"].to_numpy(float) for k, t in tables.items()}
                seen = {"SS_VAL": meta["SS_VAL"].fillna(0).to_numpy(float)}
                log = {}
                if each:
                    tables, log["each"] = per_head(tables, year)
                rules = spec
                if "both" in more:
                    rules = {k: v | {"second": "all"} if k in ("employment_income_before_lsr", "self_employment_income_before_lsr") else v for k, v in spec.items()}
                done, moved = restate(tables, weights, lines, rules, pick_factor(kind, each), version == "h", seen)
                log |= moved
                if cost:
                    done, log["cost"] = put_cost(done, meta, lines["spm_unit"][0], year)
                (OUT / f"log-{PART}-{how}.json").write_text(json.dumps(log, indent=1))
                made |= {"key": (kind, version, year, more), "done": done}
            simulation = in_blocks(made["done"], how, year, change)
            rows.append({"run": [kind, version, year, change, *more], "out": count(simulation, how, kind == "0" or cost)})
            say("ran", how)
            del simulation
        except Exception:
            rows.append({"run": [kind, version, year, change, *more], "error": traceback.format_exc()})
            traceback.print_exc()
            say("failed", how)
        gc.collect()
        (OUT / f"rows-{PART}.json").write_text(json.dumps({"stamp": stamp, "rows": rows}, indent=1, default=str))
    if any("error" in r for r in rows):
        sys.exit(3)


if __name__ == "__main__":
    main()
