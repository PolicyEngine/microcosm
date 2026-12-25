"""Run the package's own model on the public file and add its results up by home. usage: homes.py <output folder> <years> <blocks>"""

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

OUT, YEARS, BLOCKS = Path(sys.argv[1]), [int(y) for y in sys.argv[2].split(",")], int(sys.argv[3])
T0 = time.time()
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
EXTRA = {
    "person": ["self_employment_income", "weekly_hours_worked", "immigration_status_str", "medicaid_enrolled", "chip_enrolled", "ssi", "employment_income"],
    "spm_unit": ["housing_assistance", "spm_unit_capped_housing_subsidy", "spm_unit_spm_threshold", "spm_unit_market_income", "spm_unit_benefits", "spm_unit_taxes", "spm_unit_spm_expenses"],
    "tax_unit": ["adjusted_gross_income", "tax_unit_is_filer", "eitc_child_count", "refundable_ctc", "non_refundable_ctc", "foreign_tax_credit", "cdcc", "savers_credit", "non_refundable_american_opportunity_credit", "lifetime_learning_credit", "elderly_disabled_credit", "residential_clean_energy_credit", "energy_efficient_home_improvement_credit", "new_clean_vehicle_credit", "used_clean_vehicle_credit", "income_tax_non_refundable_credits", "income_tax_before_credits"],
}


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def add_up(data, place, stored, full):
    """Sums by home: people, poor people, and children and poor children by what their unit is like."""
    person = pd.DataFrame(data.person)
    home = pd.DataFrame(data.household).set_index("household_id")
    spm = pd.DataFrame(data.spm_unit).set_index("spm_unit_id")
    tax = pd.DataFrame(data.tax_unit).set_index("tax_unit_id")
    who = pd.Series(np.arange(len(home)), index=home.index).reindex(person["household_id"]).to_numpy()
    n = len(home)
    weight = home["household_weight"].to_numpy(float)
    age = person["age"].to_numpy(float)
    kid = age <= 17
    u = person["spm_unit_id"].to_numpy()
    t = person["tax_unit_id"].to_numpy()
    out = {}

    def put(name, values):
        out[name] = np.bincount(who, weights=np.asarray(values, dtype=float), minlength=n).astype("float32")

    def by(column, table=spm, key=u):
        return table[column].reindex(key).to_numpy(float) if column in table else np.zeros(len(person))

    flag, deep = by("spm_unit_is_in_spm_poverty"), by("spm_unit_is_in_deep_spm_poverty")
    known = ~np.isnan(flag)
    poor, deep = np.nan_to_num(flag), np.nan_to_num(deep)
    put("people", known), put("kids", known & kid), put("poor", poor), put("poor kids", poor * kid), put("deep", deep), put("deep kids", deep * kid)
    put("every kid", kid), put("old", age >= 65), put("poor old", poor * (age >= 65))
    if not full:
        return home.index.to_numpy(), weight, out

    k = kid & known
    group = lambda x, how, key=u: pd.Series(np.asarray(x, dtype=float)).groupby(key).transform(how).to_numpy()
    kids = np.clip(group(kid, "sum"), 1, 4).astype(int) - 1
    pair = pd.Series(age).groupby(person["marital_unit_id"].to_numpy()).transform("size").to_numpy() >= 2
    couple = (group(pair & ~kid, "max") > 0).astype(int)
    column = lambda c: person[c].to_numpy(float) if c in person else np.zeros(len(person))
    pay = group(column("employment_income") + column("self_employment_income"), "sum")
    band = np.digitize(pay, [1, 15e3, 30e3, 50e3, 75e3])
    hours = np.digitize(group(np.where(kid, 0, column("weekly_hours_worked")), "max"), [1, 35])
    status = person["immigration_status_str"] if "immigration_status_str" in person else pd.Series(stored["immigration_status_str"].reindex(person["person_id"]).to_numpy()) if "immigration_status_str" in stored else pd.Series(["CITIZEN"] * len(person))
    status = status.astype(str).str.replace("b'", "").str.strip("'")
    citizen = (status == "CITIZEN").to_numpy()
    hidden = (status == "UNDOCUMENTED").to_numpy()
    out["statuses"] = status.value_counts().to_dict()
    origin = np.where(~citizen, 3, np.where(group(hidden & ~kid, "max") > 0, 2, np.where(group(~citizen & ~kid, "max") > 0, 1, 0)))
    income, line = by("spm_unit_net_income"), by("spm_unit_spm_threshold")
    ratio = np.digitize(income / np.maximum(line, 1), [0.5, 0.75, 1, 1.25, 1.5, 2])
    eitc, credit, back, agi, files = by("eitc", tax, t), by("ctc", tax, t), by("refundable_ctc", tax, t), by("adjusted_gross_income", tax, t), by("tax_unit_is_filer", tax, t)
    own = np.maximum(group(kid, "sum", t), 1)
    snap = by("snap") > 0
    health = (column("medicaid_enrolled") > 0) | (column("chip_enrolled") > 0)
    house = home.index.to_numpy()[who]
    channel = place["household_support_channel"].reindex(house).astype(str).to_numpy()
    clone = place["household_support_clone_index"].reindex(house).to_numpy(float)
    out["channels"] = pd.Series(channel).value_counts().to_dict()
    state = place["state_fips"].reindex(house).to_numpy().astype(int)
    kinds = {
        "age": np.digitize(age, [5, 10, 15]), "children": kids, "couple": couple, "pay": band, "hours": hours, "origin": origin, "line": ratio,
        "snap": snap, "health": health, "ssi": group(column("ssi"), "sum") > 0, "tanf": by("tanf") > 0, "housing": (by("housing_assistance") > 0) | (by("spm_unit_capped_housing_subsidy") > 0),
        "eitc": eitc > 0, "credit": np.digitize(credit / own, [1, 1000, 1900]), "files": files > 0, "agi": np.digitize(agi, [1, 1e4, 25e3, 50e3, 1e5]),
        "helped": (snap * 1 + (eitc > 0) * 2 + (health * 4)).astype(int), "source": (channel != "asec").astype(int), "clone": np.clip(np.nan_to_num(clone), 0, 5).astype(int),
        "state": state, "mix": (couple * 4 + kids) * 6 + band, "mix2": (couple * 4 + kids) * 6 + np.digitize(agi, [1, 1e4, 25e3, 50e3, 1e5]),
    }
    for name, level in kinds.items():
        level = np.asarray(level).astype(int)
        for j in np.unique(level[k]) if name == "state" else range(int(max(level.max(), 1)) + 1):
            m = k & (level == j)
            put(f"k|{name}|{j}", m), put(f"p|{name}|{j}", m * poor)
    first = lambda key, index: pd.Series(who).groupby(key).first().reindex(index).to_numpy()
    fs, ft = first(u, spm.index), first(t, tax.index)
    young = pd.Series(kid.astype(float)).groupby(u).sum().reindex(spm.index).to_numpy()
    bad = spm["spm_unit_is_in_spm_poverty"].to_numpy(float) > 0
    for c in ("snap", "tanf", "housing_assistance", "spm_unit_net_income", "spm_unit_spm_threshold", "spm_unit_market_income", "spm_unit_benefits", "spm_unit_taxes", "spm_unit_spm_expenses"):
        if c in spm:
            v = np.nan_to_num(spm[c].to_numpy(float))
            for tail, m in (("", 1), (" kids' units", young > 0), (" poor kids' units", (young > 0) & bad)):
                out[f"usd {c}{tail}"] = np.bincount(fs, weights=v * m, minlength=n).astype("float32")
    out["poor kids' units"] = np.bincount(fs, weights=((young > 0) & bad) * 1.0, minlength=n).astype("float32")
    out["kids' units"] = np.bincount(fs, weights=(young > 0) * 1.0, minlength=n).astype("float32")
    low = np.digitize(np.nan_to_num(tax["adjusted_gross_income"].to_numpy(float)), [1, 1e4, 25e3, 50e3, 75e3, 1e5])
    filed = tax["tax_unit_is_filer"].to_numpy(float) > 0
    for j in range(7):
        out[f"filed {j}"] = np.bincount(ft, weights=(filed & (low == j)) * 1.0, minlength=n).astype("float32")
        out[f"units {j}"] = np.bincount(ft, weights=(low == j) * 1.0, minlength=n).astype("float32")
    for c in ("eitc", "ctc", "refundable_ctc", "non_refundable_ctc", "foreign_tax_credit", "cdcc", "savers_credit", "non_refundable_american_opportunity_credit", "lifetime_learning_credit", "elderly_disabled_credit", "residential_clean_energy_credit", "energy_efficient_home_improvement_credit", "new_clean_vehicle_credit", "used_clean_vehicle_credit", "income_tax_non_refundable_credits", "income_tax_before_credits"):
        if c in tax:
            out[f"usd {c}"] = np.bincount(ft, weights=np.nan_to_num(tax[c].to_numpy(float)), minlength=n).astype("float32")
    count = by("eitc_child_count", tax, t)
    put("kids in units without a child for the EITC", k & (count <= 0)), put("poor kids in units without a child for the EITC", k * poor * (count <= 0))
    return home.index.to_numpy(), weight, out


def main():
    import policyengine as pe
    from microdf import MicroDataFrame
    from policyengine.core import Simulation
    from policyengine.outputs.poverty import calculate_us_poverty_by_age, calculate_us_poverty_rates
    from policyengine.provenance.dataset_materialization import materialize_dataset
    from policyengine.tax_benefit_models.us.datasets import PolicyEngineUSDataset, USYearData, ensure_datasets
    from policyengine_us.system import system

    versions = {p: metadata.version(p) for p in ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator", "microdf-python")}
    source = materialize_dataset("us", None, data_dir=Path("data-package"))
    stamp = {"versions": versions, "file": source.source_uri, "sha256": source.bundle_dataset.sha256}
    say(stamp)
    if not stamp["sha256"].startswith("23f749c8"):
        raise ValueError("unexpected file")
    keep = np.load("keep.npy")
    with pd.HDFStore(source.path, mode="r") as store:
        place = store["household"].set_index("household_id")
        people = store["person"].set_index("person_id")
    say("status columns", [c for c in people.columns if "immig" in c or "citizen" in c.lower() or "PRCITSHP" in c or "ssn_card" in c], "place", [c for c in place.columns if "fips" in c or "support" in c])
    place = place[["state_fips", "household_support_channel", "household_support_clone_index"]]
    people = people[[c for c in people.columns if c == "immigration_status_str"]]
    default = getattr(pe.us.model, "entity_variables", {e: [] for e in EXTRA})
    extra = {e: [v for v in names if v not in default[e] and v in system.variables and system.variables[v].entity.key == e] for e, names in EXTRA.items()}
    say("extra", extra)
    cut = {d.year: d for d in ensure_datasets(years=YEARS, data_folder="data-package").values()}
    say("cut", list(cut))
    joined, totals, ids, notes = {}, {}, None, {}
    for year in YEARS:
        d = cut[year].data
        tables = {k: pd.DataFrame(getattr(d, k)) for k in ("person",) + GROUPS}
        person = tables["person"]
        links = {g: next(c for c in (f"person_{g}_id", f"{g}_id") if c in person) for g in GROUPS}
        every = tables["household"]["household_id"].to_numpy()
        parts, own = [], {}
        for block in np.array_split(every[np.isin(every, keep)], BLOCKS):
            person = tables["person"]
            person = person[person[links["household"]].isin(set(block))]
            some = {"person": person} | {g: tables[g][tables[g][f"{g}_id"].isin(set(person[links[g]]))] for g in GROUPS}
            data = USYearData(**{k: MicroDataFrame(t.reset_index(drop=True), weights=f"{k}_weight") for k, t in some.items()})
            dataset = PolicyEngineUSDataset(id=f"{year}-{len(parts)}", name="part", description="part", filepath=None, year=year, metadata=dict(cut[year].metadata), data=data)
            simulation = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model, extra_variables=extra)
            simulation.run()
            result = simulation.output_dataset.data
            for r in list(calculate_us_poverty_rates(simulation).outputs) + list(calculate_us_poverty_by_age(simulation).outputs):
                key = f"{r.poverty_type} {r.filter_group or 'all'}"
                own[key] = [own.get(key, [0, 0])[0] + r.headcount, own.get(key, [0, 0])[1] + r.total_population]
            parts.append(add_up(result, place, people, year == 2024))
            for q in ("statuses", "channels"):
                for a, b in parts[-1][2].pop(q, {}).items():
                    notes.setdefault(q, {})[a] = notes.get(q, {}).get(a, 0) + int(b)
            del simulation, dataset, data, some, person, result
            gc.collect()
            say(year, "block", len(parts))
        found = np.concatenate([p[0] for p in parts])
        ids = found if ids is None else ids
        if not np.array_equal(ids, found):
            raise ValueError("homes differ between years")
        w = np.concatenate([p[1] for p in parts])
        joined[f"{year} weight"] = w
        for name in sorted(set().union(*[p[2] for p in parts])):
            joined[f"{year} {name}"] = np.concatenate([p[2].get(name, np.zeros(len(p[0]), "float32")) for p in parts])
        hand = {k: float((w * joined[f"{year} {k}"]).sum()) for k in ("people", "kids", "poor", "poor kids", "deep", "deep kids")}
        totals[year] = {"own rate": {k: v[0] / v[1] for k, v in own.items()}, "hand rate": [hand["poor"] / hand["people"], hand["poor kids"] / hand["kids"], hand["deep"] / hand["people"], hand["deep kids"] / hand["kids"]]}
        say(year, totals[year], notes)
        (OUT / "homes.json").write_text(json.dumps({"stamp": stamp, "totals": totals, "notes": notes, "extra": extra}, indent=1, default=str))
    np.savez("homes.npz", household_id=ids, **joined)
    say("written", len(joined))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(3)
