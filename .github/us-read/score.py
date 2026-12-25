"""Rows of a public target list on a public file, by engine version. usage: score.py <part> <output folder>"""

import json
import multiprocessing as mp
import os
import pickle
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import sparse

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
FILES = {"dense": "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z", "small": "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z"}
WHICH = os.environ.get("WHICH", "dense")
NF = FILES[WHICH]
HERE = Path(__file__).resolve().parent
NEW = "policyengine-us @ git+https://github.com/PolicyEngine/policyengine-us@46b079323b444c64b0d5977ab09909c74e759698"
CORE = "policyengine-core==3.49.44"
# arm: packages, code change, label change
ARMS = {
    "z": (["policyengine-us==2.180.7", "policyengine-core==3.43.0"], None, None),
    "a": (["policyengine-us==2.247.2", CORE], None, None),
    "b": ([NEW, CORE], None, None),
    "c": (["policyengine-us==2.247.2", CORE], "engine.txt", None),
    "d": (["policyengine-us==2.247.2", CORE], None, 1),
    "e": ([NEW, CORE], None, 2),
    "f": (["policyengine-us==2.247.2", CORE], None, 3),
    "g": ([NEW, CORE], None, 3),
    "h": ([NEW, CORE], None, 4),
}
# part: arms, share of homes, refits
PART = {"p0": ("zabc", 1.0, True), "p1": ("de", 1.0, False), "p2": ("zabc", 0.3, True), "p8": ("zabc", 0.02, True), "p9": ("de", 0.02, False), "p3": ("zfgh", 1.0, True), "p4": ("zfg", 0.3, True), "p7": ("zfgh", 0.02, True)}
# part: arms, share of homes, file, refits
LATER = {"p5": ("fg", 1.0, "dense", True), "p6": ("ab", 1.0, "small", False), "pa": ("fg", 0.02, "dense", True), "pb": ("ab", 0.05, "small", False)} | {k: ("fg", 1.0, "dense", False) for k in ("pc", "pd", "pe", "pf")}
YEARS = (2026,)
QUARTER = {"pc": 0, "pd": 1, "pe": 2, "pf": 3}
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
T0 = time.time()
BYSTATUS = ["LEGAL_PERMANENT_RESIDENT", "REFUGEE", "ASYLEE", "DEPORTATION_WITHHELD", "CONDITIONAL_ENTRANT", "COFA_RESIDENT", "TPS"]
OTHERS = ["CUBAN_HAITIAN_ENTRANT", "PAROLED_ONE_YEAR"]
MAP = {
    "business_net_income_less_loss": "total_self_employment_income", "capital_gains_gross": "capital_gains", "estate_losses": "estate_income", "miscellaneous_losses": "miscellaneous_income", "deductible_mortgage_interest": "deductible_mortgage_interest_tax_unit",
    "ira_distributions": "taxable_ira_distributions", "ordinary_dividends": "ordinary_dividend_income", "partnership_and_s_corp_net_income_less_loss": "tax_unit_partnership_s_corp_income", "partnership_losses": "partnership_income", "s_corp_losses": "s_corp_income",
    "partnership_and_s_corp_income": "tax_unit_partnership_s_corp_income", "partnership_and_s_corp_losses": "tax_unit_partnership_s_corp_income", "qualified_dividends": "qualified_dividend_income", "rent_and_royalty_net_income_less_loss": "rental_income", "tax_filer_individual_count": "tax_unit_size", "taxable_social_security": "tax_unit_taxable_social_security",
    "total_pension_income": "pension_income", "total_social_security": "tax_unit_social_security", "exempt_interest": "tax_exempt_interest_income",
    "business_net_profits": "total_self_employment_income", "business_net_losses": "total_self_employment_income", "rent_and_royalty_net_losses": "rent_and_royalty_net_income",
}
NET = {"business_net_income_less_loss", "partnership_and_s_corp_net_income_less_loss", "rent_and_royalty_net_income_less_loss"}
ALSO = """household_net_income household_benefits household_tax spm_unit_net_income spm_unit_is_in_spm_poverty spm_unit_is_in_deep_spm_poverty income_tax state_income_tax household_state_income_tax employee_payroll_tax
snap ssi tanf wic free_school_meals reduced_price_school_meals school_meal_net_subsidy social_security medicaid medicaid_enrolled chip chip_enrolled medicare_enrolled aca_ptc assigned_aca_ptc basic_health_program_enrolled
housing_assistance head_start early_head_start commodity_supplemental_food_program enrolls_in_aca_marketplace person_receives_aca effective_takes_up_aca has_child_coverage_for_medicaid_adult_group part_d_lis_enrolled medicare_part_d_enrolled
ak_permanent_fund_dividend assigned_ca_premium_subsidy assigned_co_premium_assistance assigned_nm_premium_assistance dc_ptc wa_working_families_tax_credit low_income_subsidy unemployment_compensation child_support_received
eitc ctc refundable_ctc non_refundable_ctc cdcc american_opportunity_credit lifetime_learning_credit premium_tax_credit additional_senior_deduction tip_income_deduction overtime_income_deduction qualified_business_income_deduction
adjusted_gross_income taxable_income itemized_taxable_income_deductions standard_deduction alternative_minimum_tax net_investment_income_tax tax_unit_itemizes files_return_for_aca_ptc tax_unit_is_filer spm_unit_capped_work_childcare_expenses
has_ssn_valid_for_work meets_eitc_identification_requirements meets_ctc_identification_requirements meets_ctc_child_identification_requirements filer_meets_eitc_identification_requirements is_snap_immigration_status_eligible is_medicaid_immigration_status_eligible""".split()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def fetch(url, name):
    if not Path(name).exists():
        for go in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "microcosm-study/1.0"})) as r, open(name + ".tmp", "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                os.rename(name + ".tmp", name)
                break
            except Exception as e:
                say("retry", repr(e)[:120])
                time.sleep(20)
    return name


def targets():
    if Path("t.json").exists():
        return json.load(open("t.json"))
    d = json.load(open(fetch(HF + NF + "/calibration_diagnostics.json", "d.json")))
    out = []
    for t in d["targets"]:
        m = t.get("metadata") or {}
        out.append(dict(name=t["target_name"].split("@")[0], target=t["target"], start=t["initial_estimate"], final=t["final_estimate"], share=t["target_loss_weight_share"], scale=t["target_loss_scale"], md={k: v for k, v in m.items() if not k.startswith("ledger_")}))
    json.dump(out, open("t.json", "w"))
    return out


def group_of(n):
    m = n.split(".")
    if m[0] == "usda_snap":
        return "S"
    if m[0] == "irs_soi":
        e = m[-1]
        if e == "return_count":
            return "R"
        if e == "tax_filer_individual_count":
            return "P"
        if "eitc" in n or "earned_income_credit" in n:
            return "E"
        if "ctc" in e:
            return "C"
        return "T"
    if m[0] in ("cbo", "census_stc", "bea_nipa", "jct"):
        return "T"
    return "O"


def split(share, n):
    """Cut the file into parts by home and write each to disk."""
    with pd.HDFStore(fetch(HF + NF + "/microcosm_us_2024.h5", "f.h5"), "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    z = np.load(fetch(HF + NF + "/microcosm_us_2024_calibration.npz", "f.npz"), allow_pickle=True)
    nh = len(t["household"])
    use = np.arange(nh) if share == 1 else np.sort(np.random.default_rng(5).choice(nh, int(nh * share), replace=False))
    hid = t["household"]["household_id"].to_numpy()
    pos = pd.Index(hid).get_indexer(t["person"]["person_household_id"].to_numpy())
    w0, w1 = z["initial_household_weight"].astype(float), z["household_weight"].astype(float)
    for j, q in enumerate(np.array_split(use, n)):
        take = np.zeros(nh, bool)
        take[q] = True
        d = {"household": t["household"][take].copy(), "person": t["person"][take[pos]].copy()}
        for g in GROUPS:
            d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].copy()
        with open(f"c{j}.pkl", "wb") as f:
            pickle.dump((d, w0[take], w1[take]), f)
    np.savez("w.npz", use=use, w0=w0[use], w1=w1[use])
    say("split", len(use), "homes of", nh)


NEED = "PRCITSHP PEINUSYR PENATVTY A_AGE A_MARITL A_SPOUSE A_HSCOL PEMLR MCARE CAID IHSFLG CHAMPVA MIL PEN_SC1 PEN_SC2 RESNSS1 RESNSS2 SS_YN SSI_YN PEIO1COW A_MJOCC PEAFEVER SPM_CAPHOUSESUB source_year source_household_id person_id".split()


def take_out():
    """Write the survey's own columns of its half, and everybody's keys."""
    with pd.HDFStore("f.h5", "r") as s:
        p, h = s["person"], s["household"]
    w0 = np.load("f.npz", allow_pickle=True)["initial_household_weight"].astype(float)
    at = pd.Index(h["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    text = p["source_person_id"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).to_numpy(str)
    key = (p["source_year"].astype(np.int64).astype(str) + ":" + p["source_household_id"].astype(np.int64).astype(str)).to_numpy(str)
    key = np.char.add(np.char.add(key, ":"), text)
    q = (p["person_support_channel"].astype(str) == "asec").to_numpy()
    d = {c: pd.to_numeric(p[c][q], errors="coerce").fillna(0).to_numpy(float) for c in NEED}
    old = {c: p[c].map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).to_numpy(str) for c in ("ssn_card_type", "immigration_status_str")}
    np.savez("own.npz", key=key[q], text=text[q], weight=w0[at][q], **d)
    np.savez("all.npz", key=key, person_id=p["person_id"].to_numpy().astype(np.int64), card=old["ssn_card_type"], status=old["immigration_status_str"], half=q, weight=w0[at])
    say("taken out", int(q.sum()), "of", len(q), "keys", len(np.unique(key[q])))


def labels():
    """Run the repository's own stage on the survey half and give the same label to every copy."""
    from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
    from microcosm.build.us_runtime import immigration as m

    z = np.load("own.npz")
    p = pd.DataFrame({c: z[c] for c in NEED})
    for c in p:
        if c != "SPM_CAPHOUSESUB":
            p[c] = p[c].astype(np.int64)
    p["A_LFSR"] = np.select([p["PEMLR"].isin([1, 2, 3, 4]), p["PEMLR"].isin([5, 6, 7])], [p["PEMLR"], 7], 0)
    p["source_person_id"] = z["text"]
    p["person_household_id"] = 0
    p["person_weight"] = z["weight"] * 325952000.0 / z["weight"].sum()
    out = run_source_stage(m.us_immigration_stage_spec(), tables={"person": p}, operation_handlers={"derive_immigration_status": m.derive_us_immigration_status_from_manifest}, config=SourceRuntimeConfig(seed=0, target_year=Y))
    out = out.set_index("person_id").loc[p["person_id"]]
    card, status = out["ssn_card_type"].astype(str).to_numpy(str), out["immigration_status_str"].astype(str).to_numpy(str)
    t = pd.DataFrame({"card": card, "status": status, "under_19": p["A_AGE"].to_numpy() < 19, "n": 1, "w": p["person_weight"].to_numpy()})
    print(t.groupby(["card", "status"])[["n", "w"]].sum())
    t.groupby(["card", "status", "under_19"]).sum().reset_index().to_csv("labels.csv", index=False)
    a = np.load("all.npz")
    j = pd.Index(z["key"]).get_indexer(a["key"])
    say("copies without a twin", int((j < 0).sum()), "of", len(j))
    new_card = np.where(j >= 0, card[j], a["card"])
    new_status = np.where(j >= 0, status[j], a["status"])
    x = pd.DataFrame({"half": a["half"], "old_card": a["card"], "old": a["status"], "card": new_card, "status": new_status, "n": 1, "w": a["weight"]})
    x.groupby(["half", "old_card", "old", "card", "status"]).sum().reset_index().to_csv("labels-old-new.csv", index=False)
    np.savez("lab.npz", person_id=a["person_id"], card=new_card, status=new_status)


STEP = [60]


def chunk(arm, j):
    """Every row of the list on one part, and the totals of every variable that was worked out."""
    with open(f"c{j}.pkl", "rb") as f:
        d, W0, W1 = pickle.load(f)
    p, hh = d["person"], d["household"]
    card, status = (p[c].map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).to_numpy(str) for c in ("ssn_card_type", "immigration_status_str"))
    change = ARMS[arm][2]
    if change in (3, 4):
        z = np.load("lab.npz")
        q = pd.Index(z["person_id"]).get_indexer(p["person_id"].to_numpy().astype(np.int64))
        assert (q >= 0).all()
        card, status = z["card"][q].astype(str), z["status"][q].astype(str)
        p["ssn_card_type"], p["immigration_status_str"] = card.astype(object), status.astype(object)
        change = 2 if change == 4 else None
    if change:
        q = (card == "OTHER_NON_CITIZEN") & np.isin(status, BYSTATUS if change == 1 else OTHERS)
        p["ssn_card_type"] = np.where(q, "NON_CITIZEN_VALID_EAD", card).astype(object)
        print("labels changed", int(q.sum()))
    import policyengine_us
    from policyengine_us import Microsimulation
    from policyengine_us.data import extend_single_year_dataset
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    ds = extend_single_year_dataset(USSingleYearDataset(**d, time_period=Y), end_year=Y)
    sim = Microsimulation(dataset=ds)
    known = sim.tax_benefit_system.variables
    say("loaded", arm, j, policyengine_us.__file__, len(known), "has_ssn_valid_for_work" in known)
    STEP[0] = 61
    nh = len(hh)
    at = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    memo = {}

    def get(v, per=Y):
        if (v, per) not in memo:
            memo[v, per] = np.asarray(sim.calculate(v, per)).astype(np.float32)
        return memo[v, per].astype(float)

    ids, mem, home = {}, {}, {"person": at, "household": np.arange(nh)}
    for g in GROUPS:
        ids[g] = np.asarray(sim.calculate(f"{g}_id", Y)).astype(np.int64)
        mem[g] = pd.Index(ids[g]).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64))
        home[g] = np.zeros(len(ids[g]), int)
        home[g][mem[g]] = at
    assert (np.asarray(sim.calculate("household_id", Y)).astype(np.int64) == hh["household_id"].to_numpy().astype(np.int64)).all()
    age = p["age"].to_numpy(float)
    state = hh["state_fips"].to_numpy(int)
    th = home["tax_unit"]
    nt = len(th)
    ent = lambda v: known[v].entity.key

    def unit(v):
        """A variable by tax unit."""
        x = get(v)
        e = ent(v)
        if e == "tax_unit":
            return x
        if e == "person":
            return np.bincount(mem["tax_unit"], x, nt)
        raise ValueError(f"{v} is by {e}")

    agi = get("adjusted_gross_income")
    filer = get("files_return_for_aca_ptc" if "files_return_for_aca_ptc" in known else "tax_unit_is_filer") > 0
    ec = get("eitc_child_count")
    items = get("tax_unit_itemizes") > 0
    val = {}

    def soi(v):
        if v not in val:
            if v == "count":
                x = np.ones(nt)
            elif v == "ctc":
                x = np.maximum(np.minimum(unit("ctc"), unit("ctc_limiting_tax_liability")), 0)
            elif v == "income_tax_after_nonrefundable_credits":
                x = np.floor(np.maximum(unit("income_tax_before_credits") - unit("income_tax_non_refundable_credits"), 0) + 0.5)
            else:
                u = MAP.get(v, v)
                x = unit("rental_income") + unit("farm_rent_income") if u == "rent_and_royalty_net_income" else unit(u)
                if v not in NET and v != "adjusted_gross_income":
                    x = np.maximum(-x if v.endswith("_losses") else x, 0)
            val[v] = x
        return val[v]

    inf = lambda s, z: z if s in (None, "") else float(s)
    direct = {}

    def person_of(v, per):
        x = get(v, per)
        e = ent(v)
        return x if e == "person" else x[at] if e == "household" else x[mem[e]]

    def plain(md):
        """A benefit or income row by home, before the state is applied."""
        bv = tuple((md.get("base_variable") or md.get("base_variables")).split(","))
        mode = md.get("measure_mode", "sum")
        lo, hi = md.get("age_lower_bound"), md.get("age_upper_bound")
        key = (bv, mode, md.get("indicator_map_to"), md.get("indicator_filter_variable"), md.get("indicator_less_than"), md.get("indicator_months"), lo, hi)
        if key in direct:
            return direct[key]
        pers = [f"{Y}-{m:02d}" for m in range(1, 13)] if md.get("indicator_months") == "mean" else [Y]
        tot = 0
        for per in pers:
            if "net_worth" in bv:
                x, e = hh["net_worth"].to_numpy(float), "household"
            elif md.get("indicator_map_to") == "person" or lo is not None or hi is not None:
                x, e = np.sum([person_of(v, per) for v in bv], axis=0), "person"
            elif len(bv) > 1 and mode == "indicator_sum":
                e = ent(bv[0])
                x = np.any([get(v, per) > 0 for v in bv], axis=0).astype(float)
            else:
                e = ent(bv[0])
                x = np.sum([get(v, per) for v in bv], axis=0)
            fl = md.get("indicator_filter_variable")
            on = person_of(fl, per) > 0 if fl else np.ones(len(x), bool)
            if mode == "less_than_indicator_sum":
                x = ((x < float(md["indicator_less_than"])) & on).astype(float)
            elif mode == "indicator_sum":
                x = ((x > 0) & on).astype(float)
            else:
                x = np.where(on, x, 0)
            if lo is not None or hi is not None:
                x = x * ((age >= inf(lo, -np.inf)) & (age < inf(hi, np.inf)))
            tot = tot + np.bincount(home[e], x, nh)
        direct[key] = tot / len(pers)
        return direct[key]

    own, par = (pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) if c in p else np.zeros(len(p)) for c in ("federal_student_loan_balance", "federal_parent_plus_loan_balance"))

    def row(t):
        n, md = t["name"], t["md"]
        st = md.get("state_fips")
        kind = md.get("materializer")
        if kind == "irs_soi_slice":
            if md.get("filing_status", "All") != "All" or md.get("taxable_only") == "true":
                return None
            q = filer & (agi >= inf(md.get("agi_lower_bound"), -np.inf)) & (agi < inf(md.get("agi_upper_bound"), np.inf))
            c = re.search(r"(no|one|two|three)(_or_more)?_(qualifying_)?child", n)
            if c:
                k = {"no": 0, "one": 1, "two": 2, "three": 3}[c[1]]
                q &= (ec >= 3) if k == 3 else (ec == k)
            v = md.get("source_variable") or md["variable"]
            if "table_2_5" in n and v != "eitc":
                q &= get("eitc") > 0
            if md.get("itemized_only") == "true":
                q &= items
            x = soi(v)
            if md.get("measure_mode") == "indicator_sum" and v != "count":
                x = (x != 0) if v in NET else (x > 0)
            x = np.bincount(th, np.where(q, x, 0), nh)
        elif kind == "population_age":
            x = np.bincount(at, (age >= inf(md.get("age_lower_bound"), -np.inf)) & (age < inf(md.get("age_upper_bound"), np.inf)), nh).astype(float)
        elif kind == "policyengine_variable":
            x = plain(md)
        elif kind == "fsa_stored_student_loan_balances":
            m = md["fsa_measure"]
            x = par if "parent_plus" in m and "excluding" not in m else own if "excluding" in m else own + par
            x = (x > 0).astype(float) if m == "borrowers" else x
            q = (age >= inf(md.get("age_lower_bound"), -np.inf)) & (age < inf(md.get("age_upper_bound"), np.inf))
            q &= (own + par >= inf(md.get("fsa_balance_lower_bound"), -np.inf)) & (own + par < inf(md.get("fsa_balance_upper_bound"), np.inf))
            x = np.bincount(at, x * q, nh)
        else:
            return None
        return x * (state == int(st)) if st else x

    cols, why = [], {}
    for t in targets():
        try:
            x = row(t)
        except Exception as e:
            x = None
            why.setdefault(repr(e)[:160], []).append(t["name"])
        cols.append(sparse.csr_matrix((1, nh), dtype=np.float32) if x is None else sparse.csr_matrix(np.asarray(x, np.float32)))
    sparse.save_npz(f"A-{arm}-{j}.npz", sparse.vstack(cols).tocsr(), compressed=False)
    print("not built", {k: (len(v), v[:3]) for k, v in why.items()})
    del cols
    say("rows done", arm, j)
    STEP[0] = 62
    # Other results, and homes by kind.
    lost = {}
    for v in ALSO:
        try:
            get(v)
        except Exception as e:
            lost[v] = repr(e)[:80]
    print("not worked out", lost)
    ns = len(ids["spm_unit"])
    kids = np.bincount(mem["spm_unit"], age < 18, ns).astype(int)
    sh = home["spm_unit"]
    pay = sum(p[c].fillna(0).to_numpy(float) for c in ("employment_income_before_lsr", "self_employment_income_before_lsr") if c in p)
    earn = np.bincount(at, np.abs(pay), nh)
    wage = np.bincount(mem["spm_unit"], p["employment_income_before_lsr"].fillna(0).to_numpy(float), ns)
    wb = np.digitize(wage, [30000, 75000.01])
    cell = np.zeros((nh, 3, 6))
    np.add.at(cell, (sh, wb, np.minimum(kids, 5)), kids)
    most = np.zeros(nh, int)
    np.maximum.at(most, sh, kids)
    lead = p["is_household_head"].fillna(False).astype(bool).to_numpy()
    _, ui = np.unique(p["person_marital_unit_id"].to_numpy(), return_inverse=True)
    couple = np.zeros(nh, bool)
    couple[at[lead & (np.bincount(ui)[ui] >= 2)]] = True
    flip = (card == "OTHER_NON_CITIZEN") & np.isin(status, BYSTATUS)
    rest = (card == "OTHER_NON_CITIZEN") & np.isin(status, OTHERS)
    dep = get("is_tax_unit_dependent") > 0
    uflip = np.bincount(mem["tax_unit"], flip, nt) > 0
    urest = np.bincount(mem["tax_unit"], rest, nt) > 0
    k3 = np.minimum(ec, 3).astype(int)
    tk = np.minimum(np.bincount(mem["tax_unit"], age < 17, nt), 3).astype(int)
    eitc, ctc, actc = get("eitc"), soi("ctc"), get("refundable_ctc")
    F = {}  # by home
    F["cell"], F["most"], F["kids_home"] = cell, most, np.bincount(at, age < 18, nh).astype(int)
    F["earn_band"], F["couple"], F["flip"], F["rest"] = np.digitize(earn, [1, 30000, 75000.01]), couple, np.bincount(at, flip, nh) > 0, np.bincount(at, rest, nh) > 0
    F["filers"], F["people"], F["units"] = np.bincount(th, filer, nh), np.bincount(at, minlength=nh), np.bincount(th, minlength=nh)
    for n, x in (("eitc", eitc), ("ctc", ctc), ("actc", actc), ("ctc_full", get("ctc"))):
        for m, u in (("n", (x > 0) & filer), ("d", x * filer)):
            F[f"{n}_{m}"] = np.stack([np.bincount(th, u * (k3 == k), nh) for k in range(4)], 1)
            F[f"{n}_{m}_flip"] = np.stack([np.bincount(th, u * (k3 == k) * uflip, nh) for k in range(4)], 1)
    for n in ("income_tax", "state_income_tax", "household_net_income", "snap"):
        try:
            F["t_" + n] = np.bincount(home[ent(n)], get(n), nh)
        except Exception as e:
            print("no", n, repr(e)[:100])
    try:
        poor = person_of("spm_unit_is_in_spm_poverty", Y) > 0
        F["poor"], F["poor_kids"] = np.bincount(at, poor, nh), np.bincount(at, poor & (age < 18), nh)
    except Exception as e:
        print("no poverty", repr(e)[:200])
    for n in ("snap",):
        on = np.mean([get(n, f"{Y}-{m:02d}") > 0 for m in range(1, 13)], 0)
        F["on_snap"] = np.bincount(home[ent(n)], on, nh)
    np.savez(f"s-{arm}-{j}.npz", **F)
    STEP[0] = 63
    # People by label, and tax units by kind.
    okv = get("has_ssn_valid_for_work" if "has_ssn_valid_for_work" in known else "meets_eitc_identification_requirements") > 0
    okc = get("meets_ctc_child_identification_requirements") > 0
    half = p["person_support_channel"].astype(str).to_numpy() if "person_support_channel" in p else np.full(len(p), "")
    pd.DataFrame({"card": card, "status": status, "half": half, "age": np.digitize(age, [17, 18, 65]), "dep": dep, "number": okv, "child_number": okc, "n": 1, "w0": W0[at], "w1": W1[at]}).groupby(["card", "status", "half", "age", "dep", "number", "child_number"]).sum().reset_index().to_csv(f"people-{arm}-{j}.csv", index=False)
    fs = np.asarray(sim.calculate("filing_status", Y)).astype(str)
    fok = get("filer_meets_eitc_identification_requirements") > 0
    earned = get("eitc_earned_income") if "eitc_earned_income" in known else get("filer_adjusted_earnings")
    pd.DataFrame({"flip": uflip, "rest": urest, "k": k3, "under17": tk, "status": fs, "files": filer, "number": fok, "band": np.digitize(earned, [0.01, 10000, 20000, 30000, 50000, 75000]), "takes": get("takes_up_eitc") > 0, "eitc": eitc > 0, "ctc": ctc > 0, "actc": actc > 0, "n": 1, "w0": W0[th], "w1": W1[th], "e0": eitc * W0[th], "e1": eitc * W1[th], "c0": ctc * W0[th], "c1": ctc * W1[th], "a0": actc * W0[th], "a1": actc * W1[th]}).groupby(["flip", "rest", "k", "under17", "status", "files", "number", "band", "takes", "eitc", "ctc", "actc"]).sum().reset_index().to_csv(f"units-{arm}-{j}.csv", index=False)
    STEP[0] = 64
    # Totals of every variable held.
    out = {}
    for v, var in known.items():
        try:
            h = sim.get_holder(v)
            pers = [x for x in h.get_known_periods() if str(x).startswith(str(Y))]
            if not pers:
                continue
            e = var.entity.key
            year = [x for x in pers if str(x) == str(Y)]
            s = [0.0, 0.0, 0.0, 0.0]
            for x in year or pers:
                y = h.get_array(x)
                if y is None:
                    continue
                y = np.asarray(y)
                if y.dtype.kind not in "biuf":
                    raise ValueError("kind " + y.dtype.kind)
                y = np.nan_to_num(y.astype(float), posinf=0, neginf=0)
                s[0] += float(y @ W0[home[e]]); s[1] += float(y @ W1[home[e]])
                s[2] += float((y != 0) @ W0[home[e]]); s[3] += float((y != 0) @ W1[home[e]])
            out[v] = [e, len(year or pers), type(var.value_type).__name__ if not isinstance(var.value_type, type) else var.value_type.__name__, bool(getattr(var, "formulas", None) or getattr(var, "adds", None) or getattr(var, "subtracts", None))] + s
        except Exception as x:
            out.setdefault("_failed", []).append([v, repr(x)[:60]])
    json.dump(out, open(f"v-{arm}-{j}.json", "w"))
    say("part done", arm, j, len(out), "variables, failed", len(out.get("_failed", [])))


class Fit:
    """The build's own solver steps: Adam on log weights, a cap of five times the start, the homes' total held."""

    def __init__(self, w0, epochs):
        self.w0, self.epochs = w0, epochs

    def __call__(self, A, T, C, S):
        w0 = self.w0
        A = A.astype(np.float32)
        At = A.T.tocsr()
        T, S = T.astype(np.float32), S.astype(np.float32)
        c = (C / C.sum()).astype(np.float32)
        u = np.log(w0).astype(np.float32)
        top = np.log(5.0 * w0).astype(np.float32)
        total = w0.sum()
        m, v = np.zeros_like(u), np.zeros_like(u)
        lam = np.zeros(len(T))
        for i in range(1, self.epochs + 1):
            w = np.exp(u)
            r = (A @ w - T) / S
            s = np.where(np.abs(r) <= 1, np.sign(r), 0).astype(np.float32)
            if i > self.epochs * 2 // 3:
                lam += s / (self.epochs - self.epochs * 2 // 3)
            g = (At @ (s * c / S)) * w
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            u = u - 0.02 * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8)
            u = np.minimum(u, top).astype(np.float32)
            u = np.minimum(u + np.float32(np.log(total / np.exp(u.astype(float)).sum())), top).astype(np.float32)
        w = np.minimum(np.exp(u.astype(float)), 5 * w0)
        for _ in range(50):
            d = total / w.sum()
            w = np.minimum(w * d, 5 * w0)
            if abs(d - 1) < 1e-9:
                break
        r = np.abs(A @ w - T) / S
        return w, np.minimum(r, 1) * c, r, lam, At, c


def engines(arms):
    """One environment for each engine."""
    where = {}
    for a in arms:
        pk, code, _ = ARMS[a]
        key = json.dumps([pk, code])
        if key not in where:
            e = Path(f"env-{a}").resolve()
            subprocess.run(["uv", "venv", "--quiet", "--python", "3.13", str(e)], check=True)
            for go in range(3):
                if subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(e / "bin/python"), *pk, "pandas", "tables", "numpy", "scipy"]).returncode == 0:
                    break
                time.sleep(20)
            else:
                raise RuntimeError("install failed")
            subprocess.run(["uv", "pip", "list", "--python", str(e / "bin/python")])
            if code:
                site = next(e.glob("lib/python*/site-packages"))
                subprocess.run(["patch", "-p1", "--forward", "-d", str(site), "-i", str(HERE / code)], check=True)
            where[key] = str(e / "bin/python")
        yield a, where[key]


def together(arm, n):
    """Sum the small tables of the parts."""
    for t in ("people", "units"):
        x = pd.concat([pd.read_csv(f"{t}-{arm}-{j}.csv", keep_default_na=False) for j in range(n)])
        nums = [c for c in ("n", "w0", "w1", "e0", "e1", "c0", "c1", "a0", "a1") if c in x]
        x.groupby([c for c in x if c not in nums]).sum().reset_index().to_csv(f"{t}-{arm}.csv", index=False)
    tot, failed = {}, set()
    for j in range(n):
        d = json.load(open(f"v-{arm}-{j}.json"))
        failed |= {a for a, _ in d.pop("_failed", [])}
        for v, x in d.items():
            if v in tot:
                tot[v][4:] = [a + b for a, b in zip(tot[v][4:], x[4:])]
            else:
                tot[v] = x
    pd.DataFrame([[v] + x for v, x in tot.items()], columns=["variable", "entity", "periods", "type", "worked_out", "sum0", "sum1", "count0", "count1"]).to_csv(f"totals-{arm}.csv", index=False)
    say("tables", arm, len(tot), "variables, not read", len(failed))


def stage(code):
    """Leave with a plain number that says how far the script came."""

    def wrap(f):
        def g(*a, **k):
            try:
                return f(*a, **k)
            except Exception:
                traceback.print_exc()
                sys.stdout.flush()
                sys.exit(code)

        return g

    return wrap


@stage(10)
def begin(arms, share, n):
    subprocess.run([sys.executable, sys.argv[0], "split", str(share), str(n)], check=True)
    if any(ARMS[a][2] in (3, 4) for a in arms):
        subprocess.run([sys.executable, sys.argv[0], "takeout"], check=True)
    os.remove("f.h5")
    if WHICH == "dense" and NF == FILES["dense"]:
        targets()


@stage(15)
def relabel(out):
    root = HERE.parents[1]
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(Path("env-own").resolve())}
    subprocess.run(["uv", "sync", "--quiet", "--all-packages", "--locked", "--python", "3.13"], cwd=root, env=env, check=True)
    if subprocess.run([str(Path("env-own").resolve() / "bin/python"), sys.argv[0], "labels"]).returncode:
        sys.exit(16)
    for f in ("labels.csv", "labels-old-new.csv"):
        shutil.copy(f, out)


@stage(20)
def ready(arms):
    return dict(engines(arms))


def build(arm, py, n, out):
    waiting, live, bad = list(range(n)), [], 0
    while waiting or live:
        while waiting and len(live) < 2:
            j = waiting.pop(0)
            live.append((j, 0, subprocess.Popen([py, sys.argv[0], "chunk", arm, str(j)])))
        for x in list(live):
            if x[2].poll() is not None:
                live.remove(x)
                if x[2].returncode != 0:
                    say("part", arm, x[0], "stopped with", x[2].returncode)
                    if 60 <= x[2].returncode < 70:
                        for y in live:
                            y[2].kill()
                        sys.exit(x[2].returncode)
                    bad += 1
                    if bad > 3:
                        raise RuntimeError("too many stops")
                    waiting.append(x[0])
        time.sleep(2)
    together(arm, n)
    for t in ("people", "units", "totals"):
        shutil.copy(f"{t}-{arm}.csv", out)
    A = sparse.hstack([sparse.load_npz(f"A-{arm}-{j}.npz") for j in range(n)]).tocsr()
    sparse.save_npz(f"A-{arm}.npz", A, compressed=False)
    z = np.load("w.npz")
    I = pd.DataFrame([{a: t[a] for a in ("name", "target", "start", "final", "share", "scale")} for t in targets()])
    I["group"] = I["name"].map(group_of)
    I["w0"], I["w1"], I["built"] = A @ z["w0"], A @ z["w1"], np.diff(A.indptr) > 0
    I.to_csv(out / f"rows-{arm}.csv.gz", index=False)
    off = np.abs(I["w0"] / I["start"].where(I["start"] != 0) - 1)
    say("arm", arm, "built", int(I["built"].sum()), "of", len(I), "share", float(I.loc[I["built"], "share"].sum()), "within 1% of the record", int((off < 0.01).sum()), float(I.loc[off < 0.01, "share"].sum()))
    s = [np.load(f"s-{arm}-{j}.npz") for j in range(n)]
    np.savez(f"s-{arm}.npz", **{k: np.concatenate([x[k] for x in s]) for k in s[0].files})


KIDS = 73132720.0
UNIT = 1.946773312460909e-07


def refits(arms, share, out):
    z = np.load("w.npz")
    w0, w1 = z["w0"], z["w1"]
    A = {a: sparse.load_npz(f"A-{a}.npz").tocsr() for a in arms}
    s = {a: dict(np.load(f"s-{a}.npz")) for a in arms}
    L = {a: pd.read_csv(out / f"rows-{a}.csv.gz") for a in arms}
    I = L["z"]
    T, C, S, G = (I[c].to_numpy(None if c == "group" else float) for c in ("target", "share", "scale", "group"))
    # The same rows for every arm: built in each, and equal to the record on the engine that made the record.
    near = np.abs(I["w0"] / I["start"].where(I["start"] != 0) - 1) < (0.05 if share == 1 else 9)
    ok = near.to_numpy() & np.all([L[a]["built"].to_numpy() for a in arms], 0)
    rows = np.flatnonzero(ok)
    res = {"homes": len(w0), "rows": len(rows), "share": float(C[rows].sum()), "refits": {}, "fixed": {}}
    f = s[arms[1]]
    hk, eb, couple = f["kids_home"], f["earn_band"], f["couple"].astype(bool)
    nk = np.minimum(hk, 4)
    scale = KIDS / float(w0 @ hk)
    x, t = [], []
    for y in [hk * ((nk == a) & (eb == b)) for a in range(1, 5) for b in range(4)] + [hk * couple, hk * ~couple]:
        x.append(sparse.csr_matrix(y.astype(np.float32))), t.append(float(w0 @ y) * scale)
    H, HT = sparse.vstack(x).tocsr(), np.array(t)
    HC = UNIT * np.sqrt(HT)
    b4, bb = f["cell"][:, :, 4:].sum(2), f["cell"].sum(2)

    def look(w, a):
        q = s[a]
        r = {"children_in_4plus_pct": [float(100 * (w @ b4.sum(1)) / (w @ bb.sum(1)))] + [float(100 * (w @ b4[:, i]) / (w @ bb[:, i])) for i in range(3)]}
        r["homes_by_kids_m"] = [float(w[(hk >= i) & (hk <= j)].sum() / 1e6) for i, j in ((0, 0), (1, 2), (3, 3), (4, 99))]
        r["children_m"] = float(w @ hk / 1e6)
        r["children_no_earnings_pct"] = float(100 * (w @ (hk * (eb == 0))) / (w @ hk))
        r["homes_with_children_couple_other_m"] = [float(w[(hk > 0) & couple].sum() / 1e6), float(w[(hk > 0) & ~couple].sum() / 1e6)]
        for n in ("eitc", "ctc", "actc", "ctc_full"):
            for m in "nd":
                r[f"{n}_{m}"] = [float(v) for v in w @ q[f"{n}_{m}"]]
                r[f"{n}_{m}_flip"] = [float(v) for v in w @ q[f"{n}_{m}_flip"]]
        for n in ("t_income_tax", "t_state_income_tax", "t_household_net_income", "t_snap", "on_snap", "filers", "units", "people"):
            if n in q:
                r[n] = float(w @ q[n])
        if "poor" in q:
            r["poverty_pct"], r["child_poverty_pct"] = float(100 * (w @ q["poor"]) / (w @ q["people"])), float(100 * (w @ q["poor_kids"]) / (w @ hk))
        r["flip_homes_m"], r["rest_homes_m"] = float(w @ f["flip"] / 1e6), float(w @ f["rest"] / 1e6)
        r["effective"] = float(w.sum() ** 2 / (w**2).sum())
        # Weight against the start, by children in the home, earnings and kind.
        r["ratio"] = {f"{i}|{j}|{k}": [float(w0[m].sum() / 1e6), float(w[m].sum() / w0[m].sum())] for i in range(5) for j in range(4) for k in (0, 1) if w0[m := (nk == i) & (eb == j) & (f["flip"] == k)].sum() > 0}
        r["ratio_kids"] = {f"{i}|{k}": float(w[m].sum() / w0[m].sum()) for i in range(5) for k in (0, 1) if w0[m := (nk == i) & (f["flip"] == k)].sum() > 0}
        return r

    for a in arms:
        res["fixed"][a] = {"start": look(w0, a), "published": look(w1, a)}
    half = np.random.default_rng(3).random(len(w0)) < 0.5
    jobs = {}
    for a in arms:
        jobs[a, "list", "all"] = None
        jobs[a, "list and 18", "all"] = None
    for a in arms[1:]:
        jobs[a, "list", "half 0"] = half
        jobs[a, "list", "half 1"] = ~half
    global WORK
    WORK = (A, rows, T, C, S, G, w0, H, HT, HC, 1500 if share > 0.1 else 60, nk, f["flip"])
    ends = {}
    with mp.get_context("fork").Pool(4) as pool:
        for key, w, r in pool.imap_unordered(one_fit, list(jobs.items())):
            a, what, part = key
            if part == "all":
                r |= look(w, a)
                ends[a, what] = w
                r["on_other_arms"] = {b: look(w, b) for b in arms if b != a}
            else:
                r["ratio_kids"] = {f"{i}|{k}": float(w[m].sum() / w0[m].sum()) for i in range(5) for k in (0, 1) if w0[m := (nk == i) & (f["flip"] == k)].sum() > 0}
                q = s[a]
                r["children_in_4plus_pct"] = float(100 * (w @ b4.sum(1)) / (w @ bb.sum(1)))
                r["child_poverty_pct"] = float(100 * (w @ q["poor_kids"]) / (w @ hk)) if "poor" in q else None
            res["refits"][" / ".join(key)] = r
            (out / "refits.json").write_text(json.dumps(res))
            say("refit", len(res["refits"]), "of", len(jobs))
    est = I[["name", "group", "target", "share", "scale"]].copy()
    est["used"] = ok
    for (a, what), w in ends.items():
        for b in arms:
            est[f"{a}{'+' if 'and' in what else ''} on {b}"] = A[b] @ w
    est.to_csv(out / "estimates.csv.gz", index=False)
    d = {}
    for what in ("list", "list and 18"):
        for a, b in [(arms[i], arms[j]) for i in range(len(arms)) for j in range(i + 1, len(arms))]:
            u, v = ends[a, what], ends[b, what]
            d[f"{what}: {a} to {b}"] = {"half_sum_abs_change_share": float(np.abs(u - v).sum() / 2 / u.sum()), "corr_log": float(np.corrcoef(np.log(u / w0 + 1e-6), np.log(v / w0 + 1e-6))[0, 1])}
    res["between"] = d
    (out / "refits.json").write_text(json.dumps(res))


def one_fit(job):
    (a, what, part), take = job
    A, rows, T, C, S, G, w0, H, HT, HC, epochs, nk, flip = WORK
    M, t, c, sc, g = A[a][rows], T[rows], C[rows], S[rows], G[rows]
    if "and" in what:
        M, t, c, sc, g = sparse.vstack([M, H]).tocsr(), np.r_[t, HT], np.r_[c, HC], np.r_[sc, HT], np.r_[g, np.full(len(HT), "H")]
    if take is None:
        w, miss, r, lam, At, cc = Fit(w0, epochs)(M, t, c, sc)
    else:
        i = np.flatnonzero(take)
        ww, miss, r, lam, At, cc = Fit(2 * w0[i], epochs)(M[:, i], t, c, sc)
        w = np.zeros(len(w0))
        w[i] = ww
    q = g != "H"
    x = {"loss": float(miss[q].sum() / cc[q].sum()), "within10": float((r[q] < 0.1).mean()), "miss_by_group": {str(k): float(miss[g == k].sum() / cc[g == k].sum()) for k in np.unique(g)}}
    if take is None:
        # Mean pull by group of rows and kind of home: above zero asks for more weight.
        x["pull"] = {}
        for k in np.unique(g):
            j = np.flatnonzero(g == k)
            y = -(At[:, j] @ (lam[j] * cc[j] / sc[j]).astype(np.float32)) * w0.sum()
            for i in range(5):
                for h in (0, 1):
                    m = (nk == i) & (flip == h)
                    if m.any():
                        x["pull"][f"{k}|{i}|{h}"] = float((y * w0)[m].sum() / w0[m].sum())
    return (a, what, part), w, x


def later(arm, j):
    """Credits, taxes and incomes by home in later years."""
    with open(f"c{j}.pkl", "rb") as f:
        d, W0, W1 = pickle.load(f)
    p, hh = d["person"], d["household"]
    card, status = (p[c].map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).to_numpy(str) for c in ("ssn_card_type", "immigration_status_str"))
    if ARMS[arm][2] == 3:
        z = np.load("lab.npz")
        q = pd.Index(z["person_id"]).get_indexer(p["person_id"].to_numpy().astype(np.int64))
        assert (q >= 0).all()
        card, status = z["card"][q].astype(str), z["status"][q].astype(str)
        p["ssn_card_type"], p["immigration_status_str"] = card.astype(object), status.astype(object)
    from policyengine_us import Microsimulation
    from policyengine_us.data import extend_single_year_dataset
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=extend_single_year_dataset(USSingleYearDataset(**d, time_period=Y), end_year=YEARS[-1]))
    known = sim.tax_benefit_system.variables
    nh = len(hh)
    at = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    mem, home, n = {"person": np.arange(len(p))}, {"person": at, "household": np.arange(nh)}, {"person": len(p), "household": nh}
    for g in GROUPS:
        i = np.asarray(sim.calculate(f"{g}_id", Y)).astype(np.int64)
        mem[g] = pd.Index(i).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64))
        n[g] = len(i)
        home[g] = np.zeros(len(i), int)
        home[g][mem[g]] = at
    flip = (card == "OTHER_NON_CITIZEN") & np.isin(status, BYSTATUS)
    uflip = np.bincount(mem["tax_unit"], flip, n["tax_unit"]) > 0
    age = p["age"].to_numpy(float)
    F = {"kids": np.bincount(at, age < 18, nh), "people": np.bincount(at, minlength=nh), "flip_people": np.bincount(at, flip, nh)}
    th = home["tax_unit"]
    base = np.asarray(sim.calculate("household_weight", Y)).astype(float)
    for y in YEARS:
        get = lambda v: np.asarray(sim.calculate(v, y)).astype(float)
        F[f"grow|{y}"] = get("household_weight") / np.where(base > 0, base, 1)
        k = np.minimum(get("eitc_child_count"), 3).astype(int)
        for v in ("eitc", "ctc", "refundable_ctc"):
            x = get(v)
            for m, u in (("n", (x > 0).astype(float)), ("d", x)):
                F[f"{v}_{m}|{y}"] = np.stack([np.bincount(th, u * (k == i), nh) for i in range(4)], 1)
                F[f"{v}_{m}_flip|{y}"] = np.bincount(th, u * uflip, nh)
        for v in ("income_tax", "state_income_tax", "household_net_income", "snap", "ssi", "medicaid"):
            F[f"{v}|{y}"] = np.bincount(home[known[v].entity.key], get(v), nh)
        poor = get("spm_unit_is_in_spm_poverty")[mem["spm_unit"]] > 0
        F[f"poor|{y}"], F[f"poor_kids|{y}"] = np.bincount(at, poor, nh), np.bincount(at, poor & (age < 18), nh)
    np.savez(f"y-{arm}-{j}.npz", **F)
    say("later done", arm, j)


def many(jobs, tries=3):
    """Run commands two at a time."""
    waiting, live = [(c, 0) for c in jobs], []
    while waiting or live:
        while waiting and len(live) < 2:
            c, t = waiting.pop(0)
            live.append((c, t, subprocess.Popen(c)))
        for x in list(live):
            if x[2].poll() is not None:
                live.remove(x)
                if x[2].returncode:
                    say("stopped", x[0][-3:], x[2].returncode)
                    if x[1] + 1 >= tries:
                        raise RuntimeError("stopped too often")
                    waiting.append((x[0], x[1] + 1))
        time.sleep(1)


def take(part, n):
    """The pieces that this part works on."""
    return [j for j in range(n) if part not in QUARTER or j % 4 == QUARTER[part]]


def main_later(part, out):
    arms, share, which, fit = LATER[part]
    os.environ["WHICH"] = which
    global NF
    NF = FILES[which]
    n = 40 if share == 1 and which == "dense" else 12 if share == 1 else 1
    begin(arms, share, n)
    if Path("own.npz").exists():
        relabel(out)
    py = ready(arms)
    z = np.load("w.npz")
    W = {"start": z["w0"], "published": z["w1"]}
    if fit:
        for i, a in enumerate(arms):
            stage(30 + i)(build)(a, py[a], n, out)
        stage(50)(fits)(arms, share, out, W)
    for i, a in enumerate(arms):
        stage(40 + i)(many)([[py[a], sys.argv[0], "later", a, str(j)] for j in take(part, n)])
    at = np.concatenate([x for j, x in enumerate(np.array_split(np.arange(len(z["w0"])), n)) if j in take(part, n)])
    stage(45)(sums)(arms, take(part, n), {k: w[at] for k, w in W.items()}, out)


def fits(arms, share, out, W):
    A = {a: sparse.load_npz(f"A-{a}.npz").tocsr() for a in arms}
    L = {a: pd.read_csv(out / f"rows-{a}.csv.gz") for a in arms}
    I = L[arms[0]]
    T, C, S, G = (I[c].to_numpy(None if c == "group" else float) for c in ("target", "share", "scale", "group"))
    rows = np.flatnonzero(np.all([L[a]["built"].to_numpy() for a in arms], 0))
    q = np.load(f"s-{arms[0]}.npz")
    zero = sparse.csr_matrix((0, A[arms[0]].shape[1]), dtype=np.float32)
    global WORK
    WORK = (A, rows, T, C, S, G, W["start"], zero, np.zeros(0), np.zeros(0), 1500 if share > 0.1 else 60, np.minimum(q["kids_home"], 4), q["flip"])
    with mp.get_context("fork").Pool(2) as pool:
        for key, w, r in pool.imap_unordered(one_fit, [((a, "list", "all"), None) for a in arms]):
            W["fit " + key[0]] = w
            print("fit", key, len(rows), r["loss"], r["within10"])


def sums(arms, pieces, W, out):
    R = {}
    for a in arms:
        s = [np.load(f"y-{a}-{j}.npz") for j in pieces]
        F = {k: np.concatenate([x[k] for x in s]) for k in s[0].files}
        for name, w in W.items():
            for y in YEARS:
                u = w * F[f"grow|{y}"]
                r = {k.split("|")[0]: (u @ F[k]).tolist() for k in F if k.endswith(f"|{y}") and not k.startswith("grow")}
                r |= {"kids": float(u @ F["kids"]), "people": float(u @ F["people"]), "flip_people": float(u @ F["flip_people"]), "homes": float(u.sum())}
                R[f"{a}|{name}|{y}"] = r
    (out / "later.json").write_text(json.dumps(R))
    say("later sums", len(R))


def main(part, out):
    arms, share, fit = PART[part]
    n = 40 if share == 1 else 12 if share > 0.1 else 1
    begin(arms, share, n)
    if Path("own.npz").exists():
        relabel(out)
    say("begun")
    py = ready(arms)
    say("engines ready")
    for i, a in enumerate(arms):
        stage(30 + i)(build)(a, py[a], n, out)
        for j in range(n):
            for f in (f"A-{a}-{j}.npz", f"s-{a}-{j}.npz"):
                os.remove(f)
    if fit:
        stage(50)(refits)(arms, share, out)


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(float(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "takeout":
        take_out()
    elif sys.argv[1] == "labels":
        labels()
    elif sys.argv[1] == "later":
        later(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] in LATER:
        main_later(sys.argv[1], Path(sys.argv[2]))
        say("end")
    elif sys.argv[1] == "chunk":
        try:
            chunk(sys.argv[2], int(sys.argv[3]))
        except Exception:
            traceback.print_exc()
            sys.exit(STEP[0])
    else:
        main(sys.argv[1], Path(sys.argv[2]))
        say("end")
