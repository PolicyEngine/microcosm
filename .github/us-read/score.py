"""Run the country model on a public US file under several parameter sets and save each home's taxes. usage: score.py <part> <output folder>"""

import hashlib
import io
import json
import lzma
import os
import re
import resource
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
T0 = time.time()
ROOT = "https://huggingface.co/datasets/policyengine/populace-us/resolve/2155df16b8cae2c30b30000355835a3a2d2c2a19/"
FILE = "releases/microcosm-us-2024-national/populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024.h5"
SHA = "48b9d479fb4fd1c3537f9383ce4697d130b6f618658409d74f6233c43b994c7e"
if not (sys.argv[1:] or [""])[0].startswith("q"):  # the same records with one more column, which the newer version needs for poverty
    FILE = "releases/microcosm-us-2024-national/populace-us-2024-spm-20260915/populace_us_2024.h5"
    SHA = "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84"
TABLE = "https://raw.githubusercontent.com/PolicyEngine/obbba-household-by-household/a7a0a662d2e378846aff7cbcd4e7d4e16a0d9b1b/static/household_tax_income_changes_microcosm_buildp.csv"
UNITS = ("tax_unit", "spm_unit", "family", "marital_unit")
HEALTH = ("medicaid", "chip", "assigned_aca_ptc")
TOTALS = (
    "energy_efficient_home_improvement_credit", "residential_clean_energy_credit", "new_clean_vehicle_credit", "used_clean_vehicle_credit",
    "savers_credit", "american_opportunity_credit", "lifetime_learning_credit", "loss_ald", "wagering_losses_deduction", "misc_deduction",
    "casualty_loss_deduction", "charitable_deduction", "interest_deduction", "salt_deduction", "ctc", "cdcc", "eitc", "alternative_minimum_tax",
)
HOME = (
    "income_tax", "income_tax_before_credits", "regular_tax_before_credits", "alternative_minimum_tax", "taxable_income", "adjusted_gross_income",
    "exemptions", "itemized_taxable_income_deductions", "ctc", "refundable_ctc", "eitc", "cdcc", "net_investment_income_tax", "state_income_tax", "amt_income",
    "salt_deduction", "interest_deduction", "charitable_deduction", "misc_deduction", "standard_deduction", "qualified_business_income_deduction",
)
COLUMNS = re.compile("energy|vehicle|solar|gambl|wager|mortgage|able_contrib|has_tin|ssn|loss|unreimb|tax_prep|charit|education|tuition")
MORE = """adjusted_gross_income taxable_income taxable_income_deductions itemized_taxable_income_deductions itemized_taxable_income_deductions_reduction standard_deduction exemptions
misc_deduction salt_deduction interest_deduction charitable_deduction medical_expense_deduction casualty_loss_deduction qualified_business_income_deduction tip_income_deduction overtime_income_deduction
additional_senior_deduction auto_loan_interest_deduction regular_tax_before_credits capital_gains_tax net_investment_income_tax additional_medicare_tax self_employment_tax amt_income loss_ald ctc refundable_ctc non_refundable_ctc eitc cdcc
american_opportunity_credit lifetime_learning_credit savers_credit foreign_tax_credit premium_tax_credit income_tax_before_credits income_tax_capped_non_refundable_credits income_tax_refundable_credits
household_market_income household_benefits household_net_income employment_income self_employment_income long_term_capital_gains short_term_capital_gains partnership_s_corp_income rental_income farm_income
taxable_interest_income qualified_dividend_income taxable_social_security taxable_pension_income taxable_ira_distributions unemployment_compensation salt_refund_income tax_unit_itemizes
state_and_local_sales_or_income_tax real_estate_taxes fsla_overtime_premium tip_income dependent_income_tax local_income_tax_before_refundable_credits household_state_tax_before_refundable_credits
state_refundable_credits household_tax_before_refundable_credits household_refundable_tax_credits household_health_costs premium_tax_credit_in_force is_tax_unit_dependent is_tax_unit_spouse
partnership_income s_corp_income home_mortgage_interest deductible_mortgage_interest investment_interest_expense casualty_loss alimony_expense estate_income""".split()


def say(*words):
    print(f"[{time.time() - T0:6.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:5.1f}G]", *words, flush=True)


def get(url, to):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-A", "research-check/1.0", "-o", str(to), url], check=True)
    return hashlib.sha256(Path(to).read_bytes()).hexdigest()


def prepare(folder, blocks, out, every=False):
    sha = get(ROOT + FILE, folder / "file.h5")
    if sha != SHA:
        raise ValueError("unexpected file")
    say("table", get(TABLE, folder / "table.csv"))
    with pd.HDFStore(folder / "file.h5", "r") as s:
        t = {k: s[k].reset_index(drop=True) for k in ("person", "household") + UNITS}
    say({k: v.shape for k, v in t.items()})
    try:
        full = lambda x: int((pd.to_numeric(x, errors="coerce").fillna(0) != 0).sum())
        (out / "columns.json").write_text(json.dumps({k: {c: full(v[c]) for c in v if COLUMNS.search(c)} for k, v in t.items()}))
    except Exception:
        traceback.print_exc()
    ids = t["household"]["household_id"].to_numpy()
    for i, ids in enumerate([ids[::blocks]] if every else np.array_split(ids, blocks)):
        p = t["person"][t["person"]["person_household_id"].isin(set(ids))].reset_index(drop=True)
        cut = {"person": p, "household": t["household"][t["household"]["household_id"].isin(set(ids))].reset_index(drop=True)}
        for u in UNITS:
            cut[u] = t[u][t[u][f"{u}_id"].isin(set(p[f"person_{u}_id"]))].reset_index(drop=True)
        pd.to_pickle(cut, folder / f"b{i}.pkl")


def premium(s, year):
    """The overtime premium, by the model's own later formula: half the regular rate for hours over 40, all year."""
    v = lambda n: np.asarray(s.calculate(n, year).values, float)
    hours, pay, wage = v("hours_worked_last_week"), v("employment_income"), v("hourly_wage")
    over, under = np.maximum(hours - 40, 0), np.clip(hours, 0, 40)
    paid = 52 * (under + 1.5 * over)
    rate = np.where((pay > 0) & (paid > 0), pay / np.maximum(paid, 1), np.where((v("is_paid_hourly") > 0) & (wage > 0), wage, 0))
    return np.where(v("is_eligible_for_fsla_overtime") > 0, rate * 0.5 * over * 52, 0.0)


def ready(t, which):
    """The mortgage interest of the tax unit's column at its filers, for a model that reads it at the person only."""
    if "unit interest" not in which:
        return t
    p, u = t["person"].copy(), t["tax_unit"]
    whole = p["person_tax_unit_id"].map(u.set_index("tax_unit_id")["first_home_mortgage_interest"]).fillna(0).to_numpy(float)
    role = p["tax_unit_role_input"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x))
    if set(role) - {"HEAD", "SPOUSE", "DEPENDENT"}:
        raise ValueError("unknown role")
    filer, head = role.isin(["HEAD", "SPOUSE"]).to_numpy(), (role == "HEAD").to_numpy()
    held = np.where(filer, p["home_mortgage_interest"].fillna(0).to_numpy(float), 0.0)
    of_unit = pd.Series(held).groupby(p["person_tax_unit_id"].to_numpy()).transform("sum").to_numpy(float)
    p["home_mortgage_interest"] = np.where(of_unit > 0, whole * held / np.where(of_unit > 0, of_unit, 1), np.where(head, whole, 0.0))
    want = u["first_home_mortgage_interest"].fillna(0).sum()
    if abs(p["home_mortgage_interest"].sum() - want) > 1e-9 * max(want, 1):
        raise ValueError("interest lost")
    t = {**t, "person": p}
    if "site amounts" in which:  # each amount as large in 2026 as the older version makes it
        for c, (k, f) in json.loads((HERE / "plan.json").read_text())["factors"].items():
            t[k] = t[k].assign(**{c: t[k][c].to_numpy(float) * f})
    if "older incomes" in which:  # two kinds of income that the older version leaves out
        t["person"] = t["person"].assign(salt_refund_income=0.0, disability_benefits=0.0)
    return t


def roles(s, year):
    """The older version's couples: the two oldest adults of a tax unit, unless one of its members lives apart."""
    v = lambda n: np.asarray(s.calculate(n, year).values)
    d = pd.DataFrame({"unit": s.populations["tax_unit"].members_entity_id, "age": v("age"), "apart": v("is_separated").astype(bool)})
    adult = d["age"] >= 18
    place = d[adult].sort_values("age", ascending=False, kind="stable").groupby("unit").cumcount().reindex(d.index)
    apart = d.groupby("unit")["apart"].transform("any")
    head, spouse = (place == 0).to_numpy(), ((place == 1) & ~apart).to_numpy()
    for n, x in (("is_tax_unit_head", head), ("is_tax_unit_spouse", spouse), ("is_tax_unit_dependent", ~head & ~spouse)):
        s.set_input(n, year, x)


def values(plan, v):
    """A set is a full list, or the name of another set and the settings that it leaves out."""
    if v == "none":
        return {}
    if isinstance(v, dict):
        return {k: float("inf") if x == "inf" else x for k, x in v.items()}
    base = values(plan, plan["other"] if v[0] == "other" else plan["values"][v[0]])
    if set(v[1:]) - set(base):
        raise ValueError("unknown setting left out")
    return {k: x for k, x in base.items() if k not in v[1:]}


def reform(v, year):
    from policyengine_core.reforms import Reform

    return {"reform": Reform.from_dict({k: {f"{year}-01-01.{year}-12-31": x} for k, x in v.items()}, country_id="us")} if v else {}


def confirm(s, v, year):
    for k, want in v.items():
        node = s.tax_benefit_system.parameters
        for x in k.replace("]", "").replace("[", ".").split("."):
            node = node.brackets[int(x)] if x.isdigit() and hasattr(node, "brackets") else (node.children[x] if hasattr(node, "children") and x in node.children else getattr(node, x))
        have = node(f"{year}-01-01")
        if list(have) != want if isinstance(want, list) else have != want:
            raise ValueError(f"not set: {k}")


def one(name, folder, number):
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    year, plan = 2026, json.loads((HERE / "plan.json").read_text())
    v = values(plan, plan["values"][name])
    say("imported", len(v))
    which = plan["inputs"].get(name, [])
    s = Microsimulation(dataset=USSingleYearDataset(**ready(pd.read_pickle(folder / f"b{number}.pkl"), which), time_period=2024), **reform(v, year))
    confirm(s, v, year)
    repair(s, plan["repairs"].get(name, []))
    if "site couples" in which:
        roles(s, year)
    say("built")
    own = np.asarray(s.calculate("fsla_overtime_premium", year, map_to="household").values, float)
    if "own premium" not in which:
        s.set_input("fsla_overtime_premium", year, premium(s, year))
    h = lambda n: np.asarray(s.calculate(n, year, map_to="household").values, float)
    d = pd.DataFrame({"id": h("household_id"), "w": h("household_weight"), "fed": h("income_tax"), "state": h("state_income_tax"), "amt": h("alternative_minimum_tax")})
    d["net"], d["health"], d["agi"] = h("household_net_income"), sum(h(n) for n in HEALTH), h("adjusted_gross_income")
    d["own_premium"] = own
    for n in MORE:
        try:
            d["x_" + n] = h(n)
        except Exception as e:
            say("not read", n, repr(e)[:150])
    d.to_pickle(folder / f"{name}-{number}.pkl")
    try:
        q = lambda n: np.asarray(s.calculate(n, year, map_to="person").values, float)
        pd.DataFrame({"age": q("age"), "w": q("person_weight"), "poor": q("in_poverty"), "deep": q("in_deep_poverty")}).to_pickle(folder / f"{name}-{number}-people.pkl")
    except Exception:
        traceback.print_exc()
        say("no poverty rates", name, number)
    if name in plan["totals"]:
        t = {}
        for n in TOTALS:
            try:
                x = h(n)
                t[n] = [float((x * d["w"]).sum() / 1e9), float(d["w"][x != 0].sum() / 1e6), int((x != 0).sum())]
            except Exception as e:
                t[n] = repr(e)[:200]
        (folder / f"{name}-{number}.json").write_text(json.dumps(t))
    say(name, number, len(d))


def repair(s, which):
    """Two formulas as later versions of the model have them: "one" leaves the limit on itemized deductions out of the minimum tax's income, "two" counts part steps of the exemptions' limit as whole ones."""
    if not which:
        return
    from policyengine_core.reforms import Reform
    from policyengine_us.model_api import YEAR, TaxUnit, Variable, add, max_, where

    class amt_excluded_deductions(Variable):
        value_type = float
        entity = TaxUnit
        definition_period = YEAR
        label = "AMT taxable income excluded deductions"

        def formula(tax_unit, period, parameters):
            p = parameters(period).gov.irs.income.amt
            back = add(tax_unit, period, p.itemized_deductions_add_back) - tax_unit("itemized_taxable_income_deductions_reduction", period)
            return where(tax_unit("tax_unit_itemizes", period), back, tax_unit("standard_deduction", period))

    class exemptions(Variable):
        value_type = float
        entity = TaxUnit
        definition_period = YEAR
        label = "Exemptions"

        def formula(tax_unit, period, parameters):
            p = parameters(period).gov.irs.income.exemption
            amount = tax_unit("exemptions_count", period) * (0 if p.suspended else p.amount)
            status = tax_unit("filing_status", period)
            over = max_(0, tax_unit("adjusted_gross_income", period) - p.phase_out.start[status])
            return max_(0, amount * (1 - np.ceil(over / p.phase_out.step_size[status]) * p.phase_out.rate))

    class changes(Reform):
        def apply(self):
            if "one" in which:
                self.update_variable(amt_excluded_deductions)
            if "two" in which:
                self.update_variable(exemptions)

    s.apply_reform(changes)


def stamp():
    v = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "spm-calculator", "numpy", "pandas")}
    return {"file": FILE, "sha256": SHA, "table": TABLE, "versions": v, "github run": os.environ.get("GITHUB_RUN_ID"), "commit": os.environ.get("GITHUB_SHA"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def collect(name, folder, out, plan):
    blocks = range(plan["blocks"])
    d = pd.concat([pd.read_pickle(folder / f"{name}-{i}.pkl") for i in blocks], ignore_index=True)
    d["id"] = d["id"].astype(np.int64)
    t = pd.read_csv(folder / "table.csv")
    if not d["id"].is_unique or set(d["id"]) != set(t["Household ID"]):
        raise ValueError("homes not matched")
    d = d.set_index("id").loc[t["Household ID"]]
    b = io.BytesIO()
    np.savez(b, **{k: np.rint(d[k].to_numpy() * 100).astype(np.int64) for k in ("fed", "state", "amt", "net", "health")})
    (out / f"{name}.npz.xz").write_bytes(lzma.compress(b.getvalue(), preset=6))
    b = io.BytesIO()
    wide = [k for k in d if k.startswith("x_") or k == "own_premium"]
    np.savez(b, w=d["w"].to_numpy(), **{k: np.nan_to_num(np.rint(d[k].to_numpy(float))).astype(np.int64) for k in wide})
    (out / f"{name}-more.npz.xz").write_bytes(lzma.compress(b.getvalue(), preset=6))
    c = lambda n: t[n].to_numpy(float)
    far = lambda a, b: {"max": float(np.abs(a - b).max()), "over 1": int((np.abs(a - b) > 1).sum()), "sum bn": float(((a - b) * d["w"].to_numpy()).sum() / 1e9)}
    fed, state = c("Baseline Federal Tax Liability"), c("State Income Tax")
    if name in plan["end"]:
        fed, state = fed + c("Total change in federal tax liability"), state + c("Total change in state tax liability")
    r = {"sums": {k: float((d[k] * d["w"]).sum() / 1e9) for k in ("fed", "state", "amt", "net", "health")}, "stamp": stamp()}
    r["table"] = {"weight": far(d["w"].to_numpy(), c("Household Weight")), "federal": far(d["fed"].to_numpy(), fed), "state": far(d["state"].to_numpy(), state), "agi": far(d["agi"].to_numpy(), c("Adjusted Gross Income"))}
    if name in plan["totals"]:
        q = [json.loads((folder / f"{name}-{i}.json").read_text()) for i in blocks]
        r["totals"] = {n: [sum(z) for z in zip(*(x[n] for x in q))] if all(isinstance(x[n], list) for x in q) else str(q[0][n]) for n in TOTALS}
    r["more"] = {k: [float((d[k] * d["w"]).sum() / 1e9), float(d["w"][d[k].abs() > 0.5].sum() / 1e6)] for k in wide}
    if all((folder / f"{name}-{i}-people.pkl").exists() for i in blocks):
        m = pd.concat([pd.read_pickle(folder / f"{name}-{i}-people.pkl") for i in blocks], ignore_index=True)
        groups = {"all": m["age"] >= 0, "children": m["age"] < 18, "working age": (m["age"] >= 18) & (m["age"] < 65), "seniors": m["age"] >= 65}
        r["rates"] = {g: {"people m": float(m["w"][k].sum() / 1e6)} | {n: float(100 * (m[n] * m["w"])[k].sum() / m["w"][k].sum()) for n in ("poor", "deep")} for g, k in groups.items()}
    (out / f"{name}.json").write_text(json.dumps(r))
    say("done", name)


def trace(folder, out):
    """Every input (a variable without a formula) that the two taxes and the resources read, for one home in 60, and whether the file holds it."""
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    year, plan = 2026, json.loads((HERE / "plan.json").read_text())
    t = pd.read_pickle(folder / "b0.pkl")
    held = {c for v in t.values() for c in v}
    r = {"stamp": stamp()}
    for name in plan["trace"][sys.argv[4]]:
        v = values(plan, plan["values"][name])
        s = Microsimulation(dataset=USSingleYearDataset(**ready(t, plan["inputs"].get(name, [])), time_period=2024), **reform(v, year))
        confirm(s, v, year)
        repair(s, plan["repairs"].get(name, []))
        known = s.tax_benefit_system.variables
        s.set_input("fsla_overtime_premium", year, premium(s, year))
        r["file columns the model does not know"] = sorted(c for c in held if c not in known)
        for goal in ("income_tax", "state_income_tax", "household_net_income"):
            s.trace = True
            s.calculate(goal, year)
            seen, stack = {}, list(s.tracer.trees)
            while stack:
                q = stack.pop()
                seen.setdefault(q.name, set()).add(str(q.period))
                stack.extend(q.children)
            leaf = {}
            for n in seen:
                x = known.get(n)
                if x is None or x.formulas or getattr(x, "adds", None) or getattr(x, "subtracts", None):
                    continue
                leaf[n] = [n in held, str(x.default_value), x.entity.key]
            r[f"{name} {goal}"] = {"variables": len(seen), "inputs": leaf}
            say(name, goal, len(seen), len(leaf))
        del s
    (out / "trace.json").write_text(json.dumps(r, default=str))


def homes(case, out):
    from policyengine_us import Simulation

    plan = json.loads((HERE / "plan.json").read_text())
    year, v = plan["cases"][case]
    v, r = values(plan, v), {n: [] for n in HOME}
    r["filing_status"], r["units"] = [], []
    for batch in (b for b in plan["homes"] if b.startswith(str(year))):
        s = Simulation(situation=plan["homes"][batch], **reform(v, year))
        confirm(s, v, year)
        repair(s, plan["repairs"].get(case, []))
        for n in HOME:
            r[n] += [round(float(x), 4) for x in np.asarray(s.calculate(n, year, map_to="tax_unit"), float)]
        r["filing_status"] += [str(x) for x in s.calculate("filing_status", year, decode_enums=True)]
        r["units"] += list(plan["homes"][batch]["tax_units"])
    r["year"], r["stamp"] = year, stamp()
    (out / f"{case}.json").write_text(json.dumps(r))
    say("done", case)


def deep(job):
    """The old law makes this version ask for one variable inside another more than 60 deep, past Python's usual limit of 1,000 nested calls."""
    sys.setrecursionlimit(20000)
    threading.stack_size(1 << 29)
    failed = []

    def guarded():
        try:
            job()
        except BaseException:
            traceback.print_exc()
            failed.append(True)

    t = threading.Thread(target=guarded)
    t.start()
    t.join()
    if failed:
        raise SystemExit(1)


def main():
    part, out = sys.argv[1], Path(sys.argv[2])
    plan, folder, bad = json.loads((HERE / "plan.json").read_text()), Path.cwd() / "data", 0
    if plan["parts"][part] == ["homes"]:
        for case in plan["cases"]:
            bad += subprocess.run([sys.executable, __file__, "--homes", case, str(out)]).returncode != 0
        sys.exit(3 if bad else 0)
    folder.mkdir()
    if part in plan["trace"]:
        prepare(folder, 60, out, every=True)
        sys.exit(3 if subprocess.run([sys.executable, __file__, "--trace", str(folder), str(out), part]).returncode else 0)
    prepare(folder, plan["blocks"], out)
    for name in plan["parts"][part]:
        with ThreadPoolExecutor(2) as pool:  # two blocks at a time, about 5 GB each
            codes = list(pool.map(lambda i: subprocess.run([sys.executable, __file__, "--one", name, str(folder), str(i)]).returncode, range(plan["blocks"])))
        say("ended", name, codes)
        if not any(codes):
            collect(name, folder, out, plan)
        bad += any(codes)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    import numpy as np
    import pandas as pd

    try:
        if sys.argv[1] == "--one":
            deep(lambda: one(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])))
        elif sys.argv[1] == "--trace":
            trace(Path(sys.argv[2]), Path(sys.argv[3]))
        elif sys.argv[1] == "--homes":
            homes(sys.argv[2], Path(sys.argv[3]))
        else:
            main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
