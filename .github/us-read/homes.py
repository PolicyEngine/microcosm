"""Run the package's own model on the public file and add its results up by home. usage: homes.py <output folder>"""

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

OUT = Path(sys.argv[1])
T0 = time.time()
BLOCKS = 12
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
CASH = ["market_income", "social_security", "ssi", "unemployment_compensation", "workers_compensation", "veterans_benefits", "child_support_received", "educational_assistance"]
LESS = ["capital_gains", "non_sch_d_capital_gains", "other_net_gain_person"]
EDGES = [-np.inf, 1, 25e3, 50e3, 75e3, 100e3, 200e3, 500e3, 1e6, np.inf]


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def links_of(person):
    return {g: next(c for c in (f"person_{g}_id", f"{g}_id") if c in person) for g in GROUPS}


def add_up(data, line, raw):
    """Sums by home of people, flags, incomes and units."""
    person = pd.DataFrame(data.person)
    home = pd.DataFrame(data.household).set_index("household_id")
    spm = pd.DataFrame(data.spm_unit).set_index("spm_unit_id")
    tax = pd.DataFrame(data.tax_unit).set_index("tax_unit_id")
    at = pd.Series(np.arange(len(home)), index=home.index)
    who = at.reindex(person["household_id"]).to_numpy()
    n = len(home)
    weight = home["household_weight"].to_numpy(float)
    if not np.allclose(person["person_weight"].to_numpy(float), weight[who], rtol=1e-6):
        raise ValueError("people do not carry the home's weight")
    kid = person["age"].to_numpy(float) <= 17
    out = {}

    def put(name, values):
        out[name] = np.bincount(who, weights=np.asarray(values, dtype=float), minlength=n)

    for name, column in (("poor", "spm_unit_is_in_spm_poverty"), ("deep", "spm_unit_is_in_deep_spm_poverty")):
        flag = spm[column].reindex(person["spm_unit_id"]).to_numpy(float)
        known = ~np.isnan(flag)
        flag = np.where(known, flag, 0)
        if name == "poor":
            put("people", known)
            put("kids", known & kid)
        put(name, flag)
        put(f"{name} kids", flag * kid)
    put("everybody", np.ones(len(person)))
    put("every kid", kid)

    # Family cash income against the HHS guideline: a stand-in, the package has no official measure.
    cash = sum(person[c].to_numpy(float) for c in CASH) - sum(person[c].to_numpy(float) for c in LESS)
    size = person.groupby("spm_unit_id")["age"].transform("size").to_numpy(float)
    cash = cash + spm["tanf"].reindex(person["spm_unit_id"]).to_numpy(float) / size
    kin = person.groupby("family_id")
    members = kin["age"].transform("size").to_numpy(float)
    ways = [("cash", cash, line[0] + line[1] * (members - 1))]
    if raw is not None:
        ways.append(("raw", raw[0], raw[1] + raw[2] * (members - 1)))
    for label, amount, need in ways:
        money = pd.Series(amount).groupby(person["family_id"].to_numpy()).transform("sum").to_numpy()
        for name, share in (("low", 1.0), ("very low", 0.5)):
            put(f"{label} {name}", money < share * need)
            put(f"{label} {name} kids", (money < share * need) & kid)
    for g in ("family_id", "spm_unit_id", "tax_unit_id", "household_id"):
        many = pd.Series(kid.astype(float)).groupby(person[g].to_numpy()).transform("sum").to_numpy() >= 4
        put(f"kids in 4+ {g[:-3]}", kid & many)

    first = pd.Series(who).groupby(person["tax_unit_id"].to_numpy()).first().reindex(tax.index).to_numpy()
    income = tax["adjusted_gross_income"].to_numpy(float)
    kids = pd.Series(kid.astype(float)).groupby(person["tax_unit_id"].to_numpy()).sum().reindex(tax.index).to_numpy()
    persons = person.groupby("tax_unit_id").size().reindex(tax.index).to_numpy(float)
    where = np.digitize(income, EDGES) - 1
    for b in range(len(EDGES) - 1):
        m = where == b
        for name, values in (("units", m), ("income", np.where(m, income, 0)), ("kids", kids * m), ("persons", persons * m)):
            out[f"band {b} {name}"] = np.bincount(first, weights=np.asarray(values, dtype=float), minlength=n)
    for name in ("snap", "spm_unit_net_income"):
        one = pd.Series(who).groupby(person["spm_unit_id"].to_numpy()).first().reindex(spm.index).to_numpy()
        out[f"sum {name}"] = np.bincount(one, weights=spm[name].to_numpy(float), minlength=n)
    for name in ("household_net_income", "household_market_income"):
        out[f"sum {name}"] = home[name].to_numpy(float)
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
    with pd.HDFStore(source.path, mode="r") as store:
        stored = store["person"][["person_id", "PTOTVAL", "source_year"]].set_index("person_id")
    cut = {d.year: d for d in ensure_datasets(years=[2024, 2026], data_folder="data-package").values()}
    say("cut", list(cut))
    extra = {"person": CASH[:1] + CASH[4:] + LESS, "tax_unit": ["adjusted_gross_income"]}
    joined, totals, ids = {}, {}, None
    guides = {y: system.parameters.gov.hhs.fpg(f"{y + 1}-01-01") for y in (2023, 2024, 2025, 2026)}
    first = {y: float(g.first_person.CONTIGUOUS_US) for y, g in guides.items()}
    more = {y: float(g.additional_person.CONTIGUOUS_US) for y, g in guides.items()}
    for year in (2024, 2026):
        line = (first[year], more[year])
        d = cut[year].data
        tables = {k: pd.DataFrame(getattr(d, k)) for k in ("person",) + GROUPS}
        links = links_of(tables["person"])
        parts, own = [], {}
        for block in np.array_split(tables["household"]["household_id"].to_numpy(), BLOCKS):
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
            people = pd.DataFrame(result.person)["person_id"]
            raw = None
            if year == 2024:
                row = stored.reindex(people)
                raw = (row["PTOTVAL"].fillna(0).to_numpy(float), row["source_year"].map(first).to_numpy(float), row["source_year"].map(more).to_numpy(float))
            parts.append(add_up(result, line, raw))
            del simulation, dataset, data, some, person, result
            gc.collect()
            say(year, "block", len(parts))
        found = np.concatenate([p[0] for p in parts])
        ids = found if ids is None else ids
        if not np.array_equal(ids, found):
            raise ValueError("homes differ between years")
        w = np.concatenate([p[1] for p in parts])
        joined[f"{year} weight"] = w
        for name in parts[0][2]:
            joined[f"{year} {name}"] = np.concatenate([p[2][name] for p in parts])
        hand = {k: float((w * joined[f"{year} {k}"]).sum()) for k in ("people", "kids", "poor", "poor kids", "deep", "deep kids")}
        totals[year] = {"line": line, "own": own, "own rate": {k: v[0] / v[1] for k, v in own.items()}, "hand": hand, "hand rate": [hand["poor"] / hand["people"], hand["poor kids"] / hand["kids"], hand["deep"] / hand["people"], hand["deep kids"] / hand["kids"]]}
        say(year, totals[year])
        (OUT / "homes.json").write_text(json.dumps({"stamp": stamp, "totals": totals}, indent=1, default=str))
    ratio = joined["2026 weight"] / joined["2024 weight"]
    totals["weight growth"] = [float(ratio.min()), float(ratio.max())]
    (OUT / "homes.json").write_text(json.dumps({"stamp": stamp, "totals": totals}, indent=1, default=str))
    np.savez_compressed("homes.npz", household_id=ids, **joined)
    small = [f"{y} {k}" for y in (2024, 2026) for k in ("weight", "people", "kids", "poor", "poor kids", "deep", "deep kids", "cash low", "cash low kids", "kids in 4+ family")]
    small += [f"2024 band {b} {k}" for b in range(len(EDGES) - 1) for k in ("units", "income", "kids")]
    np.savez_compressed(OUT / "homes-small.npz", household_id=ids, **{k: joined[k].astype("float32") for k in small})
    say("written")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(3)
