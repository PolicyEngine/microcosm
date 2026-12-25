"""Run the package's own model on one public file under several settings, one process a run. usage: score.py <part> <output folder> [run number]

A setting is five characters, one per switch; plan.json lists the runs of each part and base.json, steps.json and cap.txt hold what the switches use.
"""

import gc
import hashlib
import json
import math
import resource
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata, util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PART, OUT = sys.argv[1], Path(sys.argv[2])
T0 = time.time()
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
TO = 2024
RAW = ["SPM_CAPWKCCXPNS", "SS_VAL"]
UNIT = [
    "spm_unit_net_income",
    "spm_unit_spm_threshold",
    "spm_unit_capped_work_childcare_expenses",
    "spm_unit_work_expenses",
    "spm_unit_pre_subsidy_childcare_expenses",
    "spm_unit_head_spouse_earned_cap",
    "spm_unit_market_income",
]
LIST = "variables/household/income/person/general/market_income.py"
COST = "variables/household/expense/childcare/spm_unit_capped_work_childcare_expenses.py"
CAP = "variables/household/expense/childcare/spm_unit_head_spouse_earned_cap.py"
FIRST = "partnership_s_corp_income"
OTHERS = ("non_sch_d_capital_gains", "other_net_gain_person", "farm_rent_income", "disability_benefits")
PEOPLE = "calibration.gov.census.populations.total"


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def swap(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"{old!r} found {text.count(old)} times")
    return text.replace(old, new)


def set_engine(code):
    """Put the installed model's files in the state that a setting asks for, always starting from the originals."""
    root = Path(util.find_spec("policyengine_us").submodule_search_locations[0])
    kept = Path("originals")
    text = {}
    for name in (LIST, COST, CAP):
        copy = kept / Path(name).name
        if not copy.exists():
            kept.mkdir(exist_ok=True)
            shutil.copy(root / name, copy)
        text[name] = copy.read_text()
    if code != "plain":
        for name in {"1": (), "p": OTHERS, "0": (FIRST, *OTHERS)}[code[1]]:
            text[LIST] = swap(text[LIST], f'            "{name}",\n', "")
        if code[3] == "r":
            old = "return min_(work_expenses + max_(out_of_pocket_expenses, 0), earned_cap)"
            text[COST] = swap(text[COST], old, "return work_expenses + min_(max_(out_of_pocket_expenses, 0), earned_cap)")
            text[CAP] = (HERE / "cap.txt").read_text()
    for name, words in text.items():
        if (root / name).read_text() != words:
            (root / name).write_text(words)
    return {Path(k).stem: hashlib.sha256(v.encode()).hexdigest()[:12] for k, v in text.items()}


def links_of(person):
    return {g: next(c for c in (f"person_{g}_id", f"{g}_id") if c in person) for g in GROUPS}


def line_up(person, tables):
    """Give each row of each table its record year and record half, from its people."""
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


def restate(tables, weights, lines, columns, salt, factor, level, seen):
    """Restate listed amounts by record year."""
    done, log = {k: v.copy(deep=False) for k, v in tables.items()}, {}
    known = {table: {mark(n, salt): n for n in t.columns} for table, t in tables.items()}
    for rule in columns:
        table = rule["table"]
        name = listed = next(known[table][m] for m in rule["marks"] if m in known[table])
        if name in log:
            raise ValueError("a column is listed twice")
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
        done[table][name] = z.astype(tables[table][name].dtype)
        end = float((done[table][name].to_numpy(float) * w).sum())
        log[listed] = {"name": name, "by": by, "rows moved": int((f != 1).sum()), "rows with amount": int((x != 0).sum()), "before": before, "after": after, "end": end, "size": size, "level": k, "how": how}
    return done, log


def find(tree, path):
    for step in path.split("."):
        tree = tree.children[step]
    return tree


def grower(name):
    """The series that moves a stored column from year to year, and the total it was derived from."""
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    p = ea._uprating_parameter(name, system)
    base = (getattr(p, "metadata", None) or {}).get(ea.DERIVED_FROM) if p is not None else None
    return p, find(system.parameters, base) if base else None


def regrow(tables, year):
    """Multiply each amount that moves by a derived series by the growth in people since TO."""
    from policyengine_us.system import system

    people = find(system.parameters, PEOPLE)
    ratio, out, moved = float(people(f"{year}-01-01") / people(f"{TO}-01-01")), {}, []
    for entity, t in tables.items():
        t = t.copy(deep=False)
        for name in list(t.columns):
            if t[name].dtype.kind == "f" and not name.endswith("_weight") and not name.startswith("_") and grower(name)[1] is not None:
                t[name] = (t[name].to_numpy(float) * ratio).astype(t[name].dtype)
                moved.append(name)
        out[entity] = t
    return out, {"ratio": ratio, "moved": moved}


def mark(name, salt):
    return hashlib.sha256(f"{salt}:{name}".encode()).hexdigest()[:20]


def take_steps(tables, lines, weights):
    """Move listed columns on second-half rows by their listed steps."""
    given = json.loads((HERE / "steps.json").read_text())
    total = {}
    for key, x in given["steps"]:
        total[key] = total.get(key, 0.0) + x
    person = tables["person"].copy(deep=False)
    second, w, log, seen = lines["person"][1] != "asec", weights["person"], [], 0
    for name in list(person.columns):
        x = total.get(mark(name, given["salt"]))
        if x is None:
            continue
        seen += 1
        if abs(x) < 1e-6:
            continue
        a = person[name].to_numpy(float)
        b = np.where(second, a * math.exp(-x), a)
        person[name] = b.astype(person[name].dtype)
        log.append([name, math.exp(-x), float((a * w).sum()), float((a * w)[second].sum()), float((b * w).sum()), int(((a != b)).sum())])
    if seen != len(total) or not log:
        raise ValueError(f"steps: {seen} of {len(total)} columns found, {len(log)} moved")
    return tables | {"person": person}, log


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


def pick_factor(kind):
    """Return factor(column, year)."""
    from policyengine_us.system import system

    cpi = system.parameters.gov.bls.cpi.cpi_u
    prices = {y: np.mean([cpi(f"{y}-{m:02d}-01") for m in range(1, 13)]) for y in range(2022, 2026)}
    if kind == "c":
        from policyengine.tax_benefit_models.us.spm import resolve_spm_selection
        from policyengine_us.spm import create_spm_provider

        national = create_spm_provider({**resolve_spm_selection(), "geography_kind": "national"})
        need = {y: float(national._amounts(y, 2, 2, "renter", None)[0]) for y in range(2022, 2026)}
        say("need", need)
        return lambda name, y: need[TO] / need[y]

    def own(name, y):
        p, base = grower(name)
        if p is None:
            return float(prices[TO] / prices[y])
        dated = {v.instant_str[:4] for v in (base or p).values_list}
        a, b = p(f"{y}-01-01"), p(f"{TO}-01-01")
        if str(y) not in dated or str(TO) not in dated or not a or not b:
            return float(prices[TO] / prices[y])
        return float(b / a)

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


def rates(flags, weight, age):
    out = {}
    known = ~np.isnan(flags)
    for who, mask in (("all", age >= 0), ("child", age < 18), ("old", age >= 65)):
        m = mask & known
        hit = m & (flags > 0)
        out |= {f"{who} rate": float(weight[hit].sum() / weight[m].sum()), f"{who} count": float(weight[hit].sum()), f"{who} base": float(weight[m].sum())}
    return out


def download(address, target):
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    for wait in (5, 30, 120, 0):
        try:
            with requests.get(address, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(f"{target}.part", "wb") as f:
                    for piece in r.iter_content(1 << 20):
                        f.write(piece)
            Path(f"{target}.part").replace(target)
            return
        except requests.RequestException as error:
            say("download", type(error).__name__)
            if not wait:
                raise
            time.sleep(wait)


def fetch(plan):
    """Get the public file and check it."""
    from policyengine.provenance.dataset_materialization import materialize_dataset

    if plan.get("uri"):
        here = Path("file") / Path(plan["uri"]).name
        if not here.exists():
            download(plan["uri"], here)
        path, ask = here, {"datasets": [str(here.resolve())], "allow_unmanaged": True}
    else:
        path, ask = Path(materialize_dataset("us", None, data_dir=Path("data")).path), {}
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1 << 24), b""):
            digest.update(piece)
    if not digest.hexdigest().startswith(plan["sha"]):
        raise ValueError("unexpected file")
    return path, ask, digest.hexdigest()


def whole_run(pe, plan, path, code, year, direct):
    """The country package's own constructor on the whole file, no year file in between."""
    if direct:
        from policyengine_us import Microsimulation

        m = Microsimulation(dataset=str(path), dataset_end_year=year)
    else:
        m = pe.us.managed_microsimulation(dataset=str(path), allow_unmanaged=True) if plan.get("uri") else pe.us.managed_microsimulation()
    if code[4:] == "1":
        given = json.loads((HERE / "steps.json").read_text())
        total = {}
        for key, x in given["steps"]:
            total[key] = total.get(key, 0.0) + x
        with pd.HDFStore(path, mode="r") as store:
            half = store["person"][["person_id", "person_support_channel"]].set_index("person_id")["person_support_channel"]
        second = half.reindex(np.asarray(m.calculate("person_id", year).values)).to_numpy(str) != "asec"
        for name in list(m.input_variables):
            x = total.get(mark(name, given["salt"]))
            if x is None or abs(x) < 1e-6:
                continue
            for y in range(TO, year + 1):
                a = np.asarray(m.calculate(name, y).values, float)
                m.set_input(name, y, np.where(second, a * math.exp(-x), a).astype(np.float32))
    w = np.asarray(m.calculate("person_weight", year).values, float)
    age = np.asarray(m.calculate("age", year).values, float)
    out = {}
    for kind, name in (("spm", "spm_unit_is_in_spm_poverty"), ("deep", "spm_unit_is_in_deep_spm_poverty")):
        out |= {f"{kind} {k}": v for k, v in rates(np.asarray(m.calculate(name, year, map_to="person").values, float), w, age).items()}
    for name in ("household_net_income", "household_benefits", "household_tax", "wic", "tanf", "snap", "school_meal_net_subsidy", "child_care_subsidies"):
        if name in m.tax_benefit_system.variables:
            out[f"sum {name}"] = float(m.calculate(name, year).sum())
    return out


def one_run(plan, number):
    code, year, change, *more = plan["runs"][number]
    how = "-".join([code, str(year), change, *more])
    engine = set_engine("plain" if "whole" in more and code[1] == "1" and code[3] == "0" else code)
    import policyengine as pe
    from microdf import MicroDataFrame
    from policyengine.core import Simulation
    from policyengine.outputs.poverty import calculate_us_poverty_by_age, calculate_us_poverty_rates
    from policyengine.tax_benefit_models.us.datasets import PolicyEngineUSDataset, USYearData, ensure_datasets

    names = ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator", "microdf-python", "numpy", "pandas")
    path, ask, sha = fetch(plan)
    stamp = {"part": PART, "versions": {p: metadata.version(p) for p in names}, "file": plan.get("uri") or "package default", "sha256": sha, "engine files": engine, "made": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    say(how, stamp)
    if "whole" in more:
        return stamp, whole_run(pe, plan, path, code, year, "direct" in more), {}

    with pd.HDFStore(path, mode="r") as store:
        whole = store["person"]
    stored = whole[["person_id", "source_year", "person_support_channel", *RAW]].set_index("person_id")
    del whole
    cut = next(iter(ensure_datasets(years=[year], data_folder="data", **ask).values()))
    gc.collect()
    tables = {k: pd.DataFrame(getattr(cut.data, k)) for k in ("person",) + GROUPS}
    if plan.get("share"):
        keep = set(tables["household"]["household_id"].sample(frac=plan["share"], random_state=1))
        person = tables["person"]
        person = person[person[links_of(person)["household"]].isin(keep)]
        tables = {"person": person.reset_index(drop=True)} | {g: tables[g][tables[g][f"{g}_id"].isin(set(person[links_of(person)[g]]))].reset_index(drop=True) for g in GROUPS}
    person = tables["person"].copy(deep=False)
    meta = stored.reindex(person["person_id"])
    if meta[["source_year", "person_support_channel"]].isna().any().any():
        raise ValueError("person without a record")
    person["_y"], person["_c"] = meta["source_year"].to_numpy(int), meta["person_support_channel"].to_numpy(str)
    lines = line_up(person, tables)
    weights = {k: t[f"{k}_weight"].to_numpy(float) for k, t in tables.items()}
    log = {"columns": {k: len(t.columns) for k, t in tables.items()}}
    done = tables
    if code != "plain":
        if code[4] == "1":
            done, log["steps"] = take_steps(done, lines, weights)
        if code[0] != "0":
            spec = json.loads((HERE / "base.json").read_text())
            done, log["restated"] = restate(done, weights, lines, spec[plan["file"]], spec["salt"], pick_factor(code[0]), "free" not in more and code[0] != "f", {"SS_VAL": meta["SS_VAL"].fillna(0).to_numpy(float)})
        if code[2] == "0":
            done, log["regrown"] = regrow(done, year)
        if code[3] == "m":
            done, log["cost"] = put_cost(done, meta, lines["spm_unit"][0], year)
    from policyengine_us.system import system

    extra = {"person": ["market_income"], "spm_unit": [v for v in UNIT if v in system.variables], "tax_unit": ["basic_income"]}
    homes, links, parts, last = done["household"]["household_id"].to_numpy(), links_of(done["person"]), [], None
    for block in np.array_split(homes, plan.get("blocks", 1)):
        person = done["person"]
        person = person[person[links["household"]].isin(set(block))]
        piece = {"person": person} | {g: done[g][done[g][f"{g}_id"].isin(set(person[links[g]]))] for g in GROUPS}
        data = USYearData(**{k: MicroDataFrame(t.reset_index(drop=True), weights=f"{k}_weight") for k, t in piece.items()})
        dataset = PolicyEngineUSDataset(id=f"{PART}-{number}-{len(parts)}", name=how, description=how, filepath=None, year=year, metadata=dict(cut.metadata), data=data)
        last = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model, policy=change_of(change, year), extra_variables=extra)
        last.run()
        parts.append({k: pd.DataFrame(getattr(last.output_dataset.data, k)) for k in ("person",) + GROUPS})
        del data, dataset, piece, person
        gc.collect()
        say("block", len(parts))
    joined = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}
    for k, t in joined.items():
        if len(t) != len(done[k]) or t[f"{k}_id"].duplicated().any():
            raise ValueError(f"{k}: blocks do not add up")
    last.output_dataset = last.output_dataset.model_copy(update={"data": USYearData(**{k: MicroDataFrame(t, weights=f"{k}_weight") for k, t in joined.items()})})

    out = {}
    for r in calculate_us_poverty_rates(last).outputs:
        out |= {f"package {r.poverty_type} all rate": r.rate}
    for r in calculate_us_poverty_by_age(last).outputs:
        out |= {f"package {r.poverty_type} {r.filter_group} rate": r.rate}
    person, unit = joined["person"], joined["spm_unit"].set_index("spm_unit_id").sort_index()
    at, w, age = person["spm_unit_id"], person["person_weight"].to_numpy(float), person["age"].to_numpy(float)
    meta = stored.reindex(person["person_id"])
    for kind, name in (("spm", "spm_unit_is_in_spm_poverty"), ("deep", "spm_unit_is_in_deep_spm_poverty")):
        flags = unit[name].reindex(at).to_numpy(float)
        out |= {f"{kind} {k}": v for k, v in rates(flags, w, age).items()}
        if kind == "spm":
            y, c = meta["source_year"].to_numpy(int), meta["person_support_channel"].to_numpy(str)
            for half in np.unique(c):
                for s in np.unique(y):
                    m = (c == half) & (y == s)
                    out[f"half {half} {s}"] = [float(w[m].sum()), float(np.nansum(w[m] * flags[m]) / max(w[m].sum(), 1e-9))]
    money = {"household": ["household_net_income", "household_benefits", "household_tax", "household_market_income"], "tax_unit": ["income_tax", "employee_payroll_tax", "state_income_tax", "eitc", "ctc", "basic_income"], "person": ["employment_income", "ssi", "social_security", "unemployment_compensation", "market_income"], "spm_unit": ["snap", "tanf", *extra["spm_unit"]]}
    for table, columns in money.items():
        for name in columns:
            if name in joined[table]:
                out[f"sum {name}"] = float((joined[table][name].to_numpy(float) * joined[table][f"{table}_weight"].to_numpy(float)).sum())
    if code != "plain" and change == "none":
        work, care, cap, got = (unit[k].to_numpy(float) for k in ("spm_unit_work_expenses", "spm_unit_pre_subsidy_childcare_expenses", "spm_unit_head_spouse_earned_cap", "spm_unit_capped_work_childcare_expenses"))
        want = {"0": np.minimum(work + np.maximum(care, 0), cap), "r": work + np.minimum(np.maximum(care, 0), cap), "m": got}[code[3]]
        log["worst gap in cost"], log["units with a zero cap and work cost"] = float(np.abs(want - got).max()), int(((cap <= 0) & (work > 0)).sum())
        if log["worst gap in cost"] > 0.1:
            raise ValueError("the cost formula is not the one asked for")
    sums = pd.DataFrame({"u": at.to_numpy(), "people": w, "kids": w * (age < 18), "old": w * (age >= 65), "n": 1.0}).groupby("u").sum().reindex(unit.index)
    first = meta.assign(u=at.to_numpy()).drop_duplicates("u").set_index("u").reindex(unit.index)
    table = {"poor": np.packbits(unit["spm_unit_is_in_spm_poverty"].to_numpy(float) > 0), "deep": np.packbits(unit["spm_unit_is_in_deep_spm_poverty"].to_numpy(float) > 0), "rows": np.array([len(unit)]), "ids": np.frombuffer(hashlib.sha256(unit.index.to_numpy(np.int64).tobytes()).digest(), np.uint8)}
    if number == 0:
        table |= {"id": unit.index.to_numpy(np.int64), "w": unit["spm_unit_weight"].to_numpy(np.float64), "year": first["source_year"].to_numpy(np.int16), "second": first["person_support_channel"].to_numpy(str) != "asec"} | {k: sums[k].to_numpy(np.float64) for k in ("people", "kids", "old", "n")}
    np.savez_compressed(OUT / f"units-{PART}-{number}-{how}.npz", **table)
    return stamp, out, log


def main():
    plan = json.loads((HERE / "plan.json").read_text())[PART]
    if len(sys.argv) > 3:
        number = int(sys.argv[3])
        row = {"run": plan["runs"][number], "part": PART}
        try:
            row["stamp"], row["out"], row["log"] = one_run(plan, number)
        except Exception:
            row["error"] = traceback.format_exc()
            traceback.print_exc()
        row["seconds"], row["peak"] = round(time.time() - T0), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (OUT / f"row-{PART}-{number}.json").write_text(json.dumps(row, indent=1, default=str))
        say("failed" if "error" in row else "ran", *plan["runs"][number])
        sys.exit(3 if "error" in row else 0)
    failed = 0
    for number in range(len(plan["runs"])):
        done = subprocess.run([sys.executable, __file__, PART, str(OUT), str(number)])
        failed += done.returncode != 0
    sys.exit(3 if failed else 0)


if __name__ == "__main__":
    main()
