"""Read a public US file, set its listed columns, run the country model, save totals. usage: score.py <part> <output folder>"""

import gc
import hashlib
import importlib.util
import json
import os
import re
import resource
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
T0 = time.time()
FILES = {
    "S": ("releases/microcosm-us-2024-national/populace-us-2024-spm-20260915/populace_us_2024.h5", "0ff35303e4e5c10bf1cfb2da8f65c83d7dfa9ab3", "6496cc4393d4"),
    "N": ("releases/microcosm-us-2024-national/populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "2155df16b8cae2c30b30000355835a3a2d2c2a19", "23f749c8"),
}
BASE = 2024
TOTALS = ("calibration.gov.cbo.", "calibration.gov.irs.soi.")
PEOPLE = "calibration.gov.census.populations.total"
WORK = ["LEGAL_PERMANENT_RESIDENT", "REFUGEE", "ASYLEE", "DEPORTATION_WITHHELD", "CONDITIONAL_ENTRANT", "COFA_RESIDENT", "TPS"]
FIVE = ["partnership_s_corp_income", "non_sch_d_capital_gains", "other_net_gain_person", "farm_rent_income", "disability_benefits"]


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s {peak:5.1f}G]", *words, flush=True)


# ---------------------------------------------------------------- the model's own files, changed on disk before it is imported
def package():
    return Path(importlib.util.find_spec("policyengine_us").origin).parent


def one_file(name):
    found = [p for p in package().rglob(name) if "tests" not in p.parts]
    if len(found) != 1:
        raise ValueError(f"{name}: {found}")
    return found[0]


def swap(path, old, new, count=1, regex=False):
    text = path.read_text()
    done, n = re.subn(old, new, text) if regex else (text.replace(old, new), text.count(old))
    if n != count:
        raise ValueError(f"{path.name}: {n} places, expected {count}")
    path.write_text(done)


def lists_benefits():
    """The file that holds the benefit list, and the indent of its rows."""
    y = package() / "parameters/gov/household/spm_unit_benefits.yaml"
    return y if y.exists() else one_file("spm_unit_benefits.py")


def add_benefit(name):
    p = lists_benefits()
    if p.suffix == ".yaml":
        swap(p, r"(?m)^    - social_security$", f"    - social_security\n    - {name}", 2, True)
    else:
        swap(p, '            "social_security",\n', f'            "social_security",\n            "{name}",\n')


def edit(marks, new):
    """Apply the listed changes. `new` says whether the engine is the later one."""
    income = one_file("market_income.py")
    if new and "b" not in marks:
        for name in FIVE:
            swap(income, f'            "{name}",\n', "")
    if not new and "b" in marks:
        known = [n for n in FIVE if any(package().rglob(f"{n}.py"))]
        swap(income, '            "pension_income",\n', "".join(f'            "{n}",\n' for n in known) + '            "pension_income",\n')
    if "d" in marks:
        one_file("spm_unit_head_spouse_earned_cap.py").write_text((HERE / "cap.txt").read_text())
        p = one_file("spm_unit_capped_work_childcare_expenses.py")
        swap(p, r"return min_\(work_expenses \+ (.*), earned_cap\)", r"return work_expenses + min_(\1, earned_cap)", 1, True)
    if "u" in marks:
        swap(one_file("heat_and_eat_requires_elderly_disabled.yaml"), "2025-07-04: true", "2025-07-04: false")
    if "v" in marks:
        add_benefit("veterans_benefits")
    if "m" in marks:
        one_file("spm_unit_capped_housing_subsidy.py").write_text((HERE / "home.txt").read_text())
    if "g" in marks:
        swap(income, '            "capital_gains",\n', "")
    if "r" in marks:
        for name in ("head", "spouse"):
            one_file(f"is_tax_unit_{name}.py").write_text((HERE / f"{name}.txt").read_text())
    if "s" in marks:
        old = set((HERE / "names.txt").read_text().split())
        p = lists_benefits()
        rows = [r for r in p.read_text().split("\n") if not (re.match(r"    - [a-z_0-9]+", r) and r.split("#")[0].strip(" -") not in old)]
        p.write_text("\n".join(rows))
    if "i" in marks:
        for name in ("estate_income", "gambling_winnings", "military_retirement_income", "ak_permanent_fund_dividend"):
            swap(income, f'            "{name}",\n', "")
    if "q" in marks:
        for name in ("co_ccap_subsidy", "wa_child_care_subsidies", "wv_child_care_subsidies"):
            swap(lists_benefits(), r"(?m)^    - snap$", f"    - snap\n    - {name}", 2, True)
    if "t" in marks:
        swap(one_file("spm_unit_federal_tax.py"), 'spm_unit.members("dependent_income_tax", period)', '0 * spm_unit.members("dependent_income_tax", period)')


# ---------------------------------------------------------------- the tables
def halves(person):
    return person["person_support_channel"].astype(str).to_numpy() != "asec"


def mark(salt, name):
    return hashlib.sha256(f"{salt}/{name}".encode()).hexdigest()[:24]


def growth(marks, new):
    """Return level(column, year): the engine's own index for a column, and say whether a year is dated in it."""
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    tree = system.parameters

    def node(path):
        p = tree
        for part in path.split("."):
            p = getattr(p, part, None)
            if p is None:
                return None
        return p

    head = node(PEOPLE)
    each = new or "c" in marks

    def path_of(name):
        v = system.variables.get(name)
        path = ea.MICRODATA_UPRATING_OVERRIDES.get(name) or getattr(v, "uprating", None)
        return path.removesuffix("_per_capita") if path and path.startswith(TOTALS) else path

    def level(name, year, per_person=None):
        path = path_of(name)
        p = node(path) if path else None
        if p is None:
            return None, False
        value = p(f"{year}-01-01")
        total = path.startswith(TOTALS) and not any(w in path.rpartition(".")[2] for w in ("per_capita", "per_enrollee"))
        if value and total and (each if per_person is None else per_person):
            value = value / head(f"{year}-01-01")
        return value, str(year) in {v.instant_str[:4] for v in p.values_list}

    return level, path_of, node


def set_growth(marks, new):
    """Switch the ageing step between totals and amounts per person."""
    from policyengine_us.data import economic_assumptions as ea

    plain = ea._resolve_parameter
    ea._get_default_end_year = lambda *a, **k: 2026
    if new and "c" not in marks:
        ea._resolve_uprating_parameter = lambda parameters, path, **k: plain(parameters, path.removesuffix("_per_capita") if path.startswith(TOTALS) else path)
    if not new and "c" in marks:

        def per_person(parameters, path):
            p = plain(parameters, path)
            if p is None or not path.startswith(TOTALS) or any(w in path.rpartition(".")[2] for w in ("per_capita", "per_enrollee")):
                return p
            head = plain(parameters, PEOPLE)
            return lambda period: p(period) / head(period)

        ea._resolve_parameter = per_person


def restate(tables, spec, held, level, node):
    """Bring each listed column from its record's year to BASE."""
    person, unit = tables["person"], tables["spm_unit"]
    home = tables["household"].set_index("household_id")["household_weight"]
    first = person.drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id").reindex(unit["spm_unit_id"])
    where_ = {
        "person": (person["source_year"].to_numpy(int), halves(person), home.reindex(person["person_household_id"]).to_numpy(float)),
        "spm_unit": (first["source_year"].to_numpy(int), halves(first), home.reindex(first["person_household_id"]).to_numpy(float)),
    }
    cpi = node("gov.bls.cpi.cpi_u")
    price = {y: sum(cpi(f"{y}-{m:02d}-01") for m in range(1, 13)) / 12 for y in range(2022, 2026)}
    log, names = {}, {}
    for table in ("person", "spm_unit"):
        for name in tables[table].columns:
            names[mark(spec["salt"], name)] = (table, name)
    for key, rule in spec["columns"].items():
        table, name = names[key]
        year, second, w = where_[table]
        x = tables[table][name].to_numpy(float)
        by = {}
        for y in sorted(set(year)):
            (a, dated), (b, dated_b) = level(name, y, True), level(name, BASE, True)
            by[int(y)] = float(b / a) if a and b and dated and dated_b else float(price[BASE] / price[y])
        f = np.array([by[int(y)] for y in year])
        if rule["second"] == "none":
            f[second] = 1.0
        elif rule["second"] == "equal":
            own = person["SS_VAL"].fillna(0).to_numpy(float) * rule["k"]
            ratio = np.median(x[~second & (own != 0) & (x != 0)] / own[~second & (own != 0) & (x != 0)])
            f[second & ~((own != 0) & (x != 0) & (np.abs(x - own * ratio) <= 0.001 * np.abs(x)))] = 1.0
        z = x * f
        before, after = float((x * w).sum()), float((z * w).sum())
        k = 1.0
        if held and np.any(x != 0):
            k = before / after if after else np.nan
            if not 0.5 < k < 2:
                k = float((np.abs(x) * w).sum() / (np.abs(z) * w).sum())
        z = z * k
        tables[table][name] = z.astype(tables[table][name].dtype)
        log[name] = {"by": by, "before": before, "after": after, "end": float((tables[table][name].to_numpy(float) * w).sum()), "k": k, "moved": int((f != 1).sum())}
    return log


def step(tables, spec):
    """Multiply listed columns on the second half by their steps, one after another."""
    person = tables["person"]
    second = halves(person)
    for name in list(person.columns):
        for f in spec["steps"].get(mark(spec["salt"], name), []):
            x = person[name].to_numpy(float).copy()
            x[second] *= f
            person[name] = x


def pace(tables, marks, year, level, path_of, node):
    """Give some columns another growth rate from BASE to the run's year: x two groups follow prices, y one group follows wages."""
    cola, cpi = node("gov.ssa.uprating"), node("gov.bls.cpi.cpi_u")
    at = lambda p, y: p(f"{y}-01-01")
    each = "c" in marks
    wage = level("employment_income", year, each)[0] / level("employment_income", BASE, each)[0]
    out = {}
    for name in tables["person"].columns:
        last = (path_of(name) or "").rpartition(".")[2]
        if "x" in marks and last == "social_security":
            want = at(cola, year) / at(cola, BASE)
        elif "x" in marks and last in ("taxable_pension_income", "tax_exempt_pension_income"):
            want = at(cpi, year) / at(cpi, BASE)
        elif "y" in marks and last == "self_employment_income" and name.endswith("_before_lsr"):
            want = wage
        else:
            continue
        has = level(name, year, each)[0] / level(name, BASE, each)[0]
        tables["person"][name] = tables["person"][name].to_numpy(float) * want / has
        out[name] = [float(has), float(want)]
    return out


NAMED = ["WSAL_VAL", "SEMP_VAL", "FRSE_VAL", "SS_VAL", "SSI_VAL", "UC_VAL", "VET_VAL", "WC_VAL", "DIS_VAL1", "DIS_VAL2", "PNSN_VAL", "ANN_VAL", "DST_VAL1", "DST_VAL2", "INT_VAL", "DIV_VAL", "RNT_VAL", "CSP_VAL", "PAW_VAL", "OI_VAL"]


def rest(tables):
    """Put what a unit's own total holds beyond its listed items and stored school aid into one input the lists already count."""
    p = tables["person"]
    k = p["person_spm_unit_id"]
    parts = p[NAMED].astype(float).fillna(0).sum(axis=1) + p["educational_assistance"].astype(float)
    left = p.groupby(k)["SPM_TOTVAL"].transform("first").astype(float) - parts.groupby(k).transform("sum")
    x = np.where(~k.duplicated(), np.maximum(left, 0), 0)
    w = tables["household"].set_index("household_id")["household_weight"].reindex(p["person_household_id"]).to_numpy(float)
    if "financial_assistance" in p:
        raise ValueError("column is there already")
    p["financial_assistance"] = x
    return {"sum": float((x * w).sum()), "units": int((x > 0).sum()), "below zero": int((left < -1).sum())}


def card(tables):
    p = tables["person"]
    kind, status = p["ssn_card_type"].astype(str), p["immigration_status_str"].astype(str)
    m = (kind == "OTHER_NON_CITIZEN") & status.isin(WORK)
    w = tables["household"].set_index("household_id")["household_weight"].reindex(p["person_household_id"]).to_numpy(float)
    table = pd.DataFrame({"kind": kind, "status": status, "w": w, "kid": p["age"].to_numpy(float) < 18}).groupby(["kind", "status", "kid"])["w"].agg(["size", "sum"]).reset_index().values.tolist()
    p["ssn_card_type"] = kind.where(~m, "NON_CITIZEN_VALID_EAD")
    return {"moved": int(m.sum()), "table": table}


# ---------------------------------------------------------------- one run
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
UNIT = ["spm_unit_net_income", "spm_unit_spm_threshold", "spm_unit_market_income", "spm_unit_benefits", "spm_unit_taxes", "spm_unit_spm_expenses", "spm_unit_payroll_tax", "spm_unit_self_employment_tax", "spm_unit_federal_tax", "spm_unit_state_tax", "spm_unit_local_tax", "spm_unit_medical_out_of_pocket_expenses", "spm_unit_health_insurance_premiums", "spm_unit_work_expenses", "spm_unit_pre_subsidy_childcare_expenses", "spm_unit_head_spouse_earned_cap", "spm_unit_capped_work_childcare_expenses", "spm_unit_capped_housing_subsidy"]
RAW = ["WSAL_VAL", "SEMP_VAL", "FRSE_VAL", "SS_VAL", "SSI_VAL", "UC_VAL", "VET_VAL", "WC_VAL", "DIS_VAL1", "DIS_VAL2", "PNSN_VAL", "ANN_VAL", "DST_VAL1", "DST_VAL2", "DST_VAL1_YNG", "DST_VAL2_YNG", "INT_VAL", "DIV_VAL", "RNT_VAL", "CSP_VAL", "PAW_VAL", "OI_VAL", "PTOTVAL", "CAP_VAL", "PEMCPREM", "PHIP_VAL", "MOOP", "CHSP_VAL"]


def listed(engine_list):
    """The names a list in the model's own source counts."""
    if engine_list == "income":
        text = one_file("market_income.py").read_text()
    else:
        p = lists_benefits()
        text = p.read_text()
        if p.suffix == ".yaml":
            return re.findall(r"(?m)^    - ([a-z_0-9]+)", text.split("2024-01-01:")[1])
    return re.findall(r'(?m)^            "([a-z_0-9]+)",', text)


def compute(sim, year, full, cut, extra=()):
    """Return per-unit arrays of one block."""
    have = sim.tax_benefit_system.variables

    def get(name):
        return np.asarray(sim.calculate(name, year).values)

    if not np.array_equal(np.asarray(sim.populations["person"].ids), cut["person"]["person_id"].to_numpy()):
        raise ValueError("people in another order")
    pid, uid = cut["person"]["person_spm_unit_id"].to_numpy(), np.asarray(sim.populations["spm_unit"].ids)
    at = pd.Series(np.arange(len(uid)), index=uid).reindex(pid).to_numpy()
    w, age = get("person_weight").astype(float), get("age").astype(float)
    n = len(uid)

    def people(x):
        return np.bincount(at, weights=np.asarray(x, float), minlength=n)

    out = {"id": uid.astype(np.int64), "w": get("spm_unit_weight").astype(float), "people": people(w), "kids": people(w * (age < 18)), "old": people(w * (age >= 65))}
    out["poor"] = get("spm_unit_is_in_spm_poverty") > 0
    out["deep"] = get("spm_unit_is_in_deep_spm_poverty") > 0
    for name in UNIT:
        if name in have:
            out[name] = get(name).astype(np.float32)
    for name in ("child_support_expense", "ssi", "employment_income", "capital_gains"):
        out[name] = people(get(name)).astype(np.float32)
    benefits, incomes = listed("benefits"), listed("income")
    for name in ["snap", "tanf", "wic"] + (benefits if full else []):
        if name in have and name not in out:
            v = have[name]
            x = np.asarray(sim.calculate(name, year, map_to="spm_unit").values if v.entity.key in ("household", "tax_unit") else get(name), float)
            x = people(x) if v.entity.key == "person" else x
            if np.any(x):
                out[name] = x.astype(np.float32)
    if full:
        for name in incomes:
            x = people(get(name))
            if name not in out and np.any(x):
                out["in " + name] = x.astype(np.float32)
        out["vet"] = people(get("veterans_benefits")).astype(np.float32)
    for name in extra:
        if name in have and have[name].entity.key == "spm_unit":
            out["x " + name] = get(name).astype(np.float32)
    units = {"id": np.asarray(sim.populations["tax_unit"].ids).astype(np.int64), "w": get("tax_unit_weight").astype(float)}
    for name in ("eitc", "ctc", "refundable_ctc", "income_tax", "adjusted_gross_income"):
        units[name] = get(name).astype(np.float32)
    kids = pd.DataFrame({"t": cut["person"]["person_tax_unit_id"].to_numpy(), "k": (age < 18).astype(float)}).groupby("t")["k"].sum()
    units["kids"] = kids.reindex(units["id"]).to_numpy(np.float32)
    return out, units


def one(part, number, folder):
    global np, pd
    import numpy as np
    import pandas as pd

    plan = json.loads((HERE / "plan.json").read_text())[part]
    run = plan["runs"][number]
    label = run["n"]
    marks, year, full = set(run["t"]), run["y"], run.get("full", False)
    versions = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "spm-calculator", "numpy", "pandas")}
    new = versions["policyengine-us"] != "2.2.3"
    from huggingface_hub import hf_hub_download

    name, revision, want = FILES[run.get("f", "S")]
    path = hf_hub_download("policyengine/populace-us", name, repo_type="dataset", revision=revision)
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if not sha.startswith(want):
        raise ValueError("unexpected file")
    stamp = {"label": label, "run": run, "versions": versions, "sha256": sha, "source": f"{name}@{revision}", "commit": os.environ.get("GITHUB_SHA"), "github run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    say(stamp)

    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    set_growth(marks, new)
    level, path_of, node = growth(marks, new)
    whole = USSingleYearDataset(file_path=path)
    tables = dict(zip(whole.table_names, whole.tables))
    tables = {k: t.reset_index(drop=True) for k, t in tables.items()}
    if plan.get("share"):
        keep = set(tables["household"]["household_id"].sample(frac=plan["share"], random_state=3))
        tables["household"] = tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)
        person = tables["person"] = tables["person"][tables["person"]["person_household_id"].isin(keep)].reset_index(drop=True)
        for g in GROUPS[1:]:
            tables[g] = tables[g][tables[g][f"{g}_id"].isin(set(person[f"person_{g}_id"]))].reset_index(drop=True)
    person = tables["person"]
    log = {}
    if run.get("raw"):
        k = "person_spm_unit_id"
        first = person.drop_duplicates(k).set_index(k)
        keep = {c: first[c].to_numpy(float) for c in first.columns if c.startswith("SPM_") and first[c].dtype.kind in "if"}
        keep |= {c: person.groupby(k)[c].sum().reindex(first.index).to_numpy(float) for c in RAW if c in person}
        home = tables["household"].set_index("household_id").reindex(first["person_household_id"])
        keep |= {"id": first.index.to_numpy(np.int64), "year": first["source_year"].to_numpy(int), "second": halves(first), "state": home["state_fips"].to_numpy(int), "source": home["household_source_id"].to_numpy(np.int64), "source home": first["source_household_id"].to_numpy(np.int64), "home": first["person_household_id"].to_numpy(np.int64)}
        np.savez_compressed(folder / f"raw-{label}.npz", **{c: (v.astype(np.float32) if v.dtype.kind == "f" else v) for c, v in keep.items()})
        log["index"] = {c: [path_of(c)] + [level(c, y, p)[0] for p in (False, True) for y in (2022, 2023, 2024, 2025, 2026)] for t in ("person", "spm_unit") for c in tables[t].columns if path_of(c)}
    spec = json.loads((HERE / "columns.json").read_text())
    if "e" in marks:
        step(tables, spec["second"])
    if marks & {"h", "f"}:
        log["restate"] = restate(tables, spec["first"][run.get("f", "S")], "h" in marks, level, node)
    if marks & {"x", "y"}:
        log["pace"] = pace(tables, marks, year, level, path_of, node)
    if "o" in marks:
        log["rest"] = rest(tables)
    if "k" in marks:
        log["card"] = card(tables)
    if "z" in marks:
        for c, f in json.loads((HERE / "index.json").read_text()).items():
            t = "person" if c in person else "spm_unit"
            tables[t][c] = tables[t][c].to_numpy(float) * f
    whole_rows = {k: len(t) for k, t in tables.items()}
    parts, sums = [], {}
    for block in np.array_split(tables["household"]["household_id"].to_numpy(), run.get("blocks", 2)):
        keep = set(block)
        p = person[person["person_household_id"].isin(keep)].reset_index(drop=True)
        cut = {"person": p, "household": tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)}
        for g in GROUPS[1:]:
            cut[g] = tables[g][tables[g][f"{g}_id"].isin(set(p[f"person_{g}_id"]))].reset_index(drop=True)
        extra = {}
        if run.get("change"):
            from policyengine_core.reforms import Reform

            extra["reform"] = Reform.from_dict({k: {f"{year}-01-01.{year}-12-31": v} for k, v in run["change"].items()}, country_id="us")
        sim = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=BASE), **extra)
        sims = [sim] + ([sim.baseline] if extra and getattr(sim, "baseline", None) is not None else [])
        for s in sims:
            if "takes_up_wic_if_eligible" not in cut["person"] and "would_claim_wic" in cut["person"] and "would_claim_wic" not in s.tax_benefit_system.variables:
                order = np.asarray(s.calculate("person_id", year).values)
                if not np.array_equal(order, cut["person"]["person_id"].to_numpy()):
                    raise ValueError("rows in another order")
                for m in range(1, 13):
                    s.set_input("takes_up_wic_if_eligible", f"{year}-{m:02d}", cut["person"]["would_claim_wic"].to_numpy(bool))
            if "m" in marks:
                own = cut["person"].drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id")["SPM_CAPHOUSESUB"].astype(float)
                cpi = node("gov.bls.cpi.cpi_u")
                own = own.reindex(np.asarray(s.populations["spm_unit"].ids)).fillna(0).to_numpy() * cpi(f"{year}-01-01") / cpi(f"{BASE}-01-01")
                s.set_input("stored_home_amount", year, own)
            if "w" in marks:
                s.set_input("has_heating_cooling_expense", year, np.ones(len(cut["spm_unit"]), bool))
        parts.append(compute(sim, year, full, cut, run.get("extra", ())))
        for n in ("household_net_income", "household_benefits", "household_tax", "household_market_income", "income_tax", "state_income_tax", "eitc", "ctc", "refundable_ctc", "employment_income", "social_security", "ssi", "snap", "wic", "tanf", "unemployment_compensation", "medicaid_cost", "aca_ptc"):
            if n in sim.tax_benefit_system.variables:
                sums[n] = sums.get(n, 0.0) + float(sim.calculate(n, year).sum())
        del sim, sims, cut
        gc.collect()
        say("block", len(parts))
    keys = set().union(*(p[0].keys() for p in parts))
    unit = {k: np.concatenate([p[0][k] if k in p[0] else np.zeros(len(p[0]["id"]), np.float32) for p in parts]) for k in keys}
    taxes = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
    if len(unit["id"]) != whole_rows["spm_unit"] or len(set(unit["id"])) != len(unit["id"]):
        raise ValueError("blocks do not add up")
    out = {}
    for flag in ("poor", "deep"):
        for who in ("people", "kids", "old"):
            out[f"{flag} {who}"] = [float((unit[who] * unit[flag]).sum() / unit[who].sum()), float((unit[who] * unit[flag]).sum())]
    out["sums"] = sums | {f"unit {k}": float((v.astype(float) * unit["w"]).sum()) for k, v in unit.items() if v.dtype == np.float32}
    slim = {k: v for k, v in unit.items() if full or k.startswith("x ") or k in ("id", "poor", "deep", "people", "kids", "old", "w")}
    if run.get("net") and not full:
        slim["net"] = unit["spm_unit_net_income"]
        slim["snap"] = unit["snap"]
    if not run.get("raw") and not run.get("keep") and not full:
        slim = {k: v for k, v in slim.items() if k not in ("people", "kids", "old", "w")}
    np.savez_compressed(folder / f"units-{label}.npz", **slim)
    if run.get("taxes"):
        np.savez_compressed(folder / f"taxes-{label}.npz", **taxes)
    (folder / f"row-{label}.json").write_text(json.dumps({"stamp": stamp, "out": out, "log": log, "rows": whole_rows}, default=str))
    say("done", label)


def main():
    part, folder = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    clean = {}
    touched = [one_file(n) for n in ("market_income.py", "spm_unit_head_spouse_earned_cap.py", "spm_unit_capped_work_childcare_expenses.py", "is_tax_unit_head.py", "is_tax_unit_spouse.py", "spm_unit_federal_tax.py", "spm_unit_capped_housing_subsidy.py")] + [lists_benefits()]
    touched += [p for p in package().rglob("heat_and_eat_requires_elderly_disabled.yaml")]
    for p in touched:
        clean[p] = p.read_text()
    new = metadata.version("policyengine-us") != "2.2.3"
    bad = 0
    for i, run in enumerate(plan["runs"]):
        for p, text in clean.items():
            p.write_text(text)
        try:
            edit(set(run["t"]), new)
        except Exception:
            traceback.print_exc()
            bad += 1
            continue
        say("start", run["n"])
        code = subprocess.run([sys.executable, __file__, "--one", part, str(i), str(folder)], env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}).returncode
        say("ended", run["n"], code)
        bad += code != 0
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    else:
        main()
