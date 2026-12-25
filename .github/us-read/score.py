"""Read a public US file, set a few columns, run the country model, save totals. usage: score.py <part> <output folder>"""

import gc
import hashlib
import json
import os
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
    "N": ("releases/microcosm-us-2024-national/populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "2155df16b8cae2c30b30000355835a3a2d2c2a19", "23f749c812fc"),
    "F": ("releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "5d986da457223e7546cdee72e6d53ebf2aba4167", "e3d0758ca178"),
}
BASE = 2024
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
NAMED = """housing_assistance spm_unit_capped_housing_subsidy snap tanf ssi wic liheap income_tax state_income_tax state_refundable_credits household_refundable_state_tax_credits
household_state_benefits household_local_benefits household_benefits household_tax household_net_income state_property_tax_refunds
az_property_tax_credit ca_renter_credit co_ptc_rebate dc_ptc hi_low_income_household_renters_tax_credit in_renters_deduction ma_senior_circuit_breaker me_property_tax_fairness_credit
mi_homestead_property_tax_credit mn_renters_credit mo_property_tax_credit mt_elderly_homeowner_or_renter_credit nd_renters_refund nj_anchor nj_property_tax_credit nj_property_tax_deduction nj_staynj nm_property_tax_rebate
ny_real_property_tax_credit pa_property_tax_or_rent_rebate ri_property_tax_credit ut_renters_credit vt_renter_credit wi_homestead_credit wi_property_tax_credit co_denver_property_tax_relief ak_hap""".split()


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s {peak:5.1f}G]", *words, flush=True)


def text(s):
    return s.map(lambda v: v.decode() if isinstance(v, bytes) else str(v))


def load(which):
    from huggingface_hub import hf_hub_download

    name, revision, want = FILES[which]
    path = hf_hub_download("policyengine/populace-us", name, repo_type="dataset", revision=revision)
    with open(path, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if not sha.startswith(want):
        raise ValueError("unexpected file")
    return path, sha, f"{name}@{revision}"


# ---------------------------------------------------------------- the columns
def homes(person, household):
    """One row a home: size, cash, first support channel, amount."""
    g = person.groupby("person_household_id")
    t = pd.DataFrame({"size": g.size(), "amount": g["pre_subsidy_rent"].sum()})
    t["cash"] = person.drop_duplicates("person_spm_unit_id").groupby("person_household_id")["SPM_TOTVAL"].sum().astype(float)
    h = household.set_index("household_id")
    t["tenure"] = text(h["tenure_type"]).reindex(t.index)
    t["state"] = h["state_fips"].astype(int).reindex(t.index)
    t["source"] = h["household_source_id"].reindex(t.index)
    t["w"] = h["household_weight"].astype(float).reindex(t.index)
    t["second"] = (person.groupby("person_household_id")["person_support_channel"].first().astype(str) != "asec").reindex(t.index)
    return t


def onto_heads(person, amount):
    head = person["is_household_head"].fillna(False).astype(bool).to_numpy()
    person["pre_subsidy_rent"] = np.where(head, amount.reindex(person["person_household_id"]).to_numpy(float), 0.0)


def matched(tables, donor):
    """Set one column from the donor table."""
    t = homes(tables["person"], tables["household"])
    d = donor.copy()
    for x in (t, d):
        x["cell"] = x["state"] * 10 + x["size"].clip(upper=3)
    need = t[t["tenure"] == "RENTED"]
    u = pd.Series([int(hashlib.sha256(f"r{int(s)}".encode()).hexdigest()[:8], 16) / 2**32 for s in need["source"]], index=need.index)
    out = pd.Series(0.0, index=t.index)
    for cell, rows in need.groupby("cell"):
        pool = d[d["cell"] == cell].sort_values("cash")
        if len(pool) < 15:
            pool = d[d["cell"] % 10 == cell % 10].sort_values("cash")
        own = np.searchsorted(pool["cash"].to_numpy(), rows["cash"].to_numpy())
        half = max(5, len(pool) // 20)
        at = np.clip(own - half + (u[rows.index].to_numpy() * 2 * half).astype(int), 0, len(pool) - 1)
        out[rows.index] = pool["amount"].to_numpy()[at]
    onto_heads(tables["person"], out)
    w = t["w"]
    return {"homes": int(len(need)), "before": float((t["amount"] * w).sum()), "after": float((out * w).sum()), "renters before": float((t["amount"] * w)[t["tenure"] == "RENTED"].sum()), "mean": float((out * w)[need.index].sum() / w[need.index].sum())}


def level(tables, mean):
    """Move the mean of the positive amounts to the given one."""
    t = homes(tables["person"], tables["household"])
    t = t[(t["tenure"] == "RENTED") & (t["amount"] > 0)]
    now = float((t["amount"] * t["w"]).sum() / t["w"].sum())
    tables["person"]["pre_subsidy_rent"] = tables["person"]["pre_subsidy_rent"].astype(float) * (mean / now)
    return {"now": now, "factor": mean / now}


def shared(tables):
    """Divide a home's amount among its units by their size."""
    p = tables["person"]
    total = p.groupby("person_household_id")["pre_subsidy_rent"].transform("sum").astype(float)
    size = p.groupby("person_household_id")["person_id"].transform("size")
    own = p.groupby("person_spm_unit_id")["person_id"].transform("size")
    first = ~p.duplicated("person_spm_unit_id")
    before = float(p["pre_subsidy_rent"].sum())
    p["pre_subsidy_rent"] = np.where(first, total * own / size, 0.0)
    return {"rows": int((first & (total > 0)).sum()), "before": before, "after": float(p["pre_subsidy_rent"].sum())}


def carried(tables):
    """Set two flags on the second half."""
    p, u = tables["person"], tables["spm_unit"]
    first = p.drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id")
    second = (first["person_support_channel"].astype(str) != "asec").reindex(u["spm_unit_id"]).to_numpy()
    own = (first["SPM_CAPHOUSESUB"].astype(float) > 0).reindex(u["spm_unit_id"]).to_numpy()
    for name in ("receives_housing_assistance", "takes_up_housing_assistance_if_eligible"):
        old = u[name].to_numpy()
        u[name] = np.where(second, own, old.astype(bool)).astype(old.dtype)
    return {"second": int(second.sum()), "own": int((second & own).sum())}


def change(tables, marks, donor, k):
    log = {}
    if "p" in marks:
        log["p"] = matched(tables, donor)
    if "l" in marks:
        tables["person"]["pre_subsidy_rent"] = tables["person"]["pre_subsidy_rent"].astype(float) * k
    if "a" in marks:
        log["a"] = level(tables, 764_900_000_000 / 43_910_000)
    if "t" in marks:
        log["t"] = carried(tables)
    if "s" in marks:
        log["s"] = shared(tables)
    if "b" in marks:
        size = tables["person"].groupby("person_household_id").size().reindex(tables["household"]["household_id"]).to_numpy()
        tables["household"]["bedrooms"] = np.maximum(1, np.ceil(size / 2)).astype(int)
    return log


# ---------------------------------------------------------------- one run
def build(cut, year):
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=BASE))
    person = cut["person"]
    if "takes_up_wic_if_eligible" not in person and "would_claim_wic" in person and "would_claim_wic" not in sim.tax_benefit_system.variables:
        for m in range(1, 13):
            sim.set_input("takes_up_wic_if_eligible", f"{year}-{m:02d}", person["would_claim_wic"].to_numpy(bool))
    if not np.array_equal(np.asarray(sim.calculate("person_id", year).values), person["person_id"].to_numpy()):
        raise ValueError("rows in another order")
    return sim


def compute(cut, year, marks, log):
    sim = build(cut, year)
    if "m" in marks:
        # set the column again
        std = np.asarray(sim.calculate("pha_payment_standard", year).values, float) - np.asarray(sim.calculate("hud_utility_allowance", year).values, float)
        std = pd.Series(std, index=np.asarray(sim.populations["household"].ids))
        node = sim.tax_benefit_system.parameters
        for part in "gov.bls.cpi.cpi_u_less_food_and_energy".split("."):
            node = getattr(node, part)
        std = std * node(f"{BASE}-01-01") / node(f"{year}-01-01")
        u = cut["spm_unit"].set_index("spm_unit_id")["receives_housing_assistance"].astype(bool)
        p = cut["person"]
        flagged = set(p["person_household_id"][u.reindex(p["person_spm_unit_id"]).to_numpy(bool)])
        now = p.groupby("person_household_id")["pre_subsidy_rent"].sum().astype(float)
        want = pd.Series(np.where(now.index.isin(flagged), np.maximum(now, std.reindex(now.index)), now), index=now.index)
        onto_heads(p, want)
        log["m"] = log.get("m", 0) + int((want > now).sum())
        sim = build(cut, year)

    def get(name):
        return np.asarray(sim.calculate(name, year).values)

    pid, uid = cut["person"]["person_spm_unit_id"].to_numpy(), np.asarray(sim.populations["spm_unit"].ids)
    at = pd.Series(np.arange(len(uid)), index=uid).reindex(pid).to_numpy()
    w, age, n = get("person_weight").astype(float), get("age").astype(float), len(uid)

    def people(x):
        return np.bincount(at, weights=np.asarray(x, float), minlength=n)

    first = cut["person"].drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id").reindex(uid)
    h = cut["household"].set_index("household_id")
    out = {"id": uid, "w": get("spm_unit_weight").astype(float), "people": people(w), "kids": people(w * (age < 18)), "old": people(w * (age >= 65))}
    out["home"] = h["household_source_id"].reindex(first["person_household_id"]).to_numpy()
    out["state"] = h["state_fips"].astype(int).reindex(first["person_household_id"]).to_numpy()
    out["second"] = first["person_support_channel"].astype(str).to_numpy() != "asec"
    out["own"] = first["SPM_CAPHOUSESUB"].astype(float).to_numpy()
    out["poor"] = get("spm_unit_is_in_spm_poverty") > 0
    out["deep"] = get("spm_unit_is_in_deep_spm_poverty") > 0
    out["gets"] = get("receives_housing_assistance").astype(bool)
    out["renter"] = text(cut["spm_unit"].set_index("spm_unit_id")["spm_unit_tenure_type"]).reindex(uid).to_numpy() == "RENTER"
    out["rent"] = people(get("pre_subsidy_rent"))
    for name in ("housing_assistance", "spm_unit_capped_housing_subsidy", "snap", "hud_ttp", "hud_max_subsidy", "hud_gross_rent"):
        out[name] = get(name).astype(float)
    state = cut["household"]["state_fips"].astype(int).to_numpy()
    if not np.array_equal(np.asarray(sim.populations["household"].ids), cut["household"]["household_id"].to_numpy()):
        raise ValueError("homes in another order")
    hw = get("household_weight").astype(float)
    totals, missing = {}, []
    for name in NAMED:
        if name not in sim.tax_benefit_system.variables:
            missing.append(name)
            continue
        try:
            x = np.asarray(sim.calculate(name, year, map_to="household").values, float)
        except Exception as e:
            missing.append(f"{name}: {type(e).__name__} {str(e)[:120]}")
            continue
        totals[name] = np.bincount(state, weights=x * hw, minlength=60)
    return out, totals, missing


def rates(d):
    out = {}
    for flag in ("poor", "deep"):
        for who in ("people", "kids", "old"):
            out[f"{flag} {who}"] = float((d[who] * d[flag]).sum() / d[who].sum())
    return out


def against(d, b):
    """Change from the first run, with errors by source home."""
    if not np.array_equal(d["id"], b["id"]):
        raise ValueError("units differ")
    out, cluster = {}, pd.factorize(b["home"])[0]
    for flag in ("poor", "deep"):
        for who in ("people", "kids", "old"):
            w = b[who]
            z = d[flag].astype(float) - b[flag].astype(float)
            delta = (w * z).sum() / w.sum()
            s = np.bincount(cluster, weights=w * (z - delta))
            out[f"{flag} {who}"] = [float(delta), float(np.sqrt((s**2).sum()) / w.sum())]
    return out


def aid(d):
    out = {}
    for half, rows in (("first", ~d["second"]), ("second", d["second"])):
        w = d["w"] * rows
        g, a, c = d["gets"], d["housing_assistance"], d["spm_unit_capped_housing_subsidy"]
        s = lambda x: float((w * x).sum())
        out[half] = {
            "units": s(1.0), "renters": s(d["renter"]), "flagged": s(g), "flagged renters": s(g & d["renter"]), "paid": s(a > 0), "paid capped": s(c > 0), "dollars": s(a), "capped": s(c),
            "own units": s(d["own"] > 0), "own dollars": s(np.nan_to_num(d["own"])), "flagged no rent": s(g & (d["rent"] <= 0)), "flagged rent below share": s(g & (d["rent"] > 0) & (d["hud_gross_rent"] <= d["hud_ttp"])),
            "flagged standard below share": s(g & (d["hud_max_subsidy"] <= 0)), "flagged held by standard": s(g & (d["hud_max_subsidy"] > 0) & (d["hud_gross_rent"] - d["hud_ttp"] > d["hud_max_subsidy"])),
            "rent of flagged": s(g * d["rent"]), "share of flagged": s(g * d["hud_ttp"]), "snap units": s(d["snap"] > 0), "snap": s(d["snap"]),
        }
    return out


def one(part, number, folder):
    global np, pd
    import numpy as np
    import pandas as pd

    plan = json.loads((HERE / "plan.json").read_text())[part]
    run = plan["runs"][number]
    versions = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "spm-calculator", "numpy", "pandas")}
    path, sha, source = load(plan["f"])
    stamp = {"part": part, "run": run, "file": source, "sha256": sha, "versions": versions, "commit": os.environ.get("GITHUB_SHA"), "github run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    say(stamp)
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    def tables_of(path):
        whole = USSingleYearDataset(file_path=path)
        return {k: t.reset_index(drop=True) for k, t in zip(whole.table_names, whole.tables)}

    donor = None
    if "p" in run["t"]:
        other = tables_of(load("N")[0])
        donor = homes(other["person"], other["household"])
        donor = donor[(donor["tenure"] == "RENTED") & ~donor["second"]]
        del other
        gc.collect()
    tables = tables_of(path)
    if plan.get("share"):
        keep = set(tables["household"]["household_id"].sample(frac=plan["share"], random_state=3))
        tables["household"] = tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)
        tables["person"] = tables["person"][tables["person"]["person_household_id"].isin(keep)].reset_index(drop=True)
        for g in GROUPS:
            tables[g] = tables[g][tables[g][f"{g}_id"].isin(set(tables["person"][f"person_{g}_id"]))].reset_index(drop=True)
    log = change(tables, set(run["t"]), donor, plan["k"])
    person = tables["person"]
    parts, totals, missing = [], {}, []
    for block in np.array_split(tables["household"]["household_id"].to_numpy(), plan["blocks"]):
        keep = set(block)
        p = person[person["person_household_id"].isin(keep)].reset_index(drop=True)
        cut = {"person": p, "household": tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)}
        for g in GROUPS:
            cut[g] = tables[g][tables[g][f"{g}_id"].isin(set(p[f"person_{g}_id"]))].reset_index(drop=True)
        d, t, missing = compute(cut, plan["y"], set(run["t"]), log)
        parts.append(d)
        for k, v in t.items():
            totals[k] = totals.get(k, 0) + v
        del cut
        gc.collect()
        say("block", len(parts))
    d = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    first = Path("first.pkl")
    log["setting"] = setting().read_text().count("2025-07-04: false")
    row = {"stamp": stamp, "log": log, "rates": rates(d), "aid": aid(d), "missing": missing, "totals": {k: float(v.sum()) for k, v in totals.items()}, "states": {k: [round(float(x)) for x in v] for k, v in totals.items()}}
    if number == 0:
        pd.to_pickle(d, first)
    else:
        row["change"] = against(d, pd.read_pickle(first))
    (folder / f"row-{part}-{number}-{run['t'] or 'none'}.json").write_text(json.dumps(row))
    say("done")


def setting():
    """The one file that holds the setting."""
    import importlib.util

    root = Path(importlib.util.find_spec("policyengine_us").origin).parent
    found = list(root.rglob("heat_and_eat_requires_elderly_disabled.yaml"))
    if len(found) != 1:
        raise ValueError(f"{len(found)} files")
    return found[0]


def main():
    part, folder = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    bad = 0
    where = setting()
    clean = where.read_text()
    if clean.count("2025-07-04: true") != 1:
        raise ValueError("setting reads otherwise")
    for i, run in enumerate(plan["runs"]):
        where.write_text(clean.replace("2025-07-04: true", "2025-07-04: false") if "h" in run["t"] else clean)
        code = subprocess.run([sys.executable, __file__, "--one", part, str(i), str(folder)], env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}).returncode
        say("ended", i, code)
        bad += code != 0
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--one":
            one(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
        else:
            main()
    except Exception:
        traceback.print_exc()
        sys.exit(3)
