"""Weighted totals of a public US file, by group. No simulation, totals only. usage: score.py <part> <output folder>

part s runs the made-up test only; part p0 downloads the file, checks its sha256 and writes results.json.
"""
import hashlib, io, json, os, pickle, resource, sys, tempfile, time, urllib.request
from pathlib import Path
import h5py, numpy as np, pandas as pd

URL = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261218T153440Z/microcosm_us_2024_acs_local.h5"
SHA = "ea24fb002c04b19ae50055e0ed1ddc3b3e4f5635a385aceb4ba3054047b263c5"
STEP, T0 = 20_000, time.time()
HALF = ["census", "survey", "copy", "other_copy"]


def say(*a): print(f"[{time.time() - T0:6.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:5.1f}G]", *a, flush=True)


class Plain(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in ("_reconstruct", "ndarray", "dtype", "_frombuffer") or (module, name) == ("_codecs", "encode"): return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def unpickle(raw): return Plain(io.BytesIO(bytes(raw))).load()
def text(v): return v.decode() if isinstance(v, bytes) else str(v)


class Table:
    """One stored pandas frame in the fixed layout, read by column and row slice."""
    def __init__(self, f, name):
        self.g, self.spot = f[name], {}
        for k in self.g:
            if not k.endswith("_items"): continue
            v = self.g[k]; labels = unpickle(v[0].tobytes()).ravel() if h5py.check_vlen_dtype(v.dtype) is not None else v[()]
            self.spot.update({text(c): (k[:-6] + "_values", i) for i, c in enumerate(labels)})
        self.n = max(self.g[b].shape[0] for b, _ in self.spot.values() if self.g[b].ndim == 2)
        self.id = self.g["axis1"][()]

    def strings(self, c):
        b, i = self.spot[c]; o = np.asarray(unpickle(self.g[b][0].tobytes()), object)
        o = o.ravel() if o.size == self.n else o[:, i] if o.shape[0] == self.n else o[i]
        code, names = pd.factorize(o); return code.astype(np.int32), [text(x) for x in names]

    def numbers(self, want):
        """Columns as float64, read block by block in slices. A missing column is left out and named."""
        want = list(dict.fromkeys(want)); have = [c for c in want if c in self.spot and h5py.check_vlen_dtype(self.g[self.spot[c][0]].dtype) is None]
        out = {c: np.empty(self.n) for c in have}; by = {}
        for c in have: by.setdefault(self.spot[c][0], []).append((c, self.spot[c][1]))
        for b, cs in by.items():
            for a in range(0, self.n, STEP):
                x = self.g[b][a:a + STEP]
                for c, i in cs: out[c][a:a + len(x)] = x[:, i]
        return out, [c for c in want if c not in have]


PERSON = """person_household_id person_tax_unit_id person_spm_unit_id source_year person_support_clone_index age employment_income_before_lsr self_employment_income_before_lsr
farm_rent_income rental_income real_estate_taxes weeks_worked unreimbursed_business_employee_expenses social_security_retirement social_security_disability social_security_dependents social_security_survivors
short_term_capital_gains long_term_capital_gains_before_response qualified_tuition_expenses is_full_time_student is_full_time_college_student is_blind home_mortgage_interest taxable_interest_income partnership_income s_corp_income
estate_income farm_income farm_operations_income taxable_public_pension_income military_retirement_pay mortgage_payments homeowners_insurance homeowners_association_fees is_pursuing_credential_for_american_opportunity_credit is_household_head""".split()


def ess(w): s = float((w * w).sum()); return float(w.sum()) ** 2 / s if s else 0.0


def measure(f):
    H, P, X = Table(f, "household"), Table(f, "person"), Table(f, "tax_unit"); R = {}
    R["columns"] = {t.g.name: sorted(t.spot) for t in (H, P, X, Table(f, "spm_unit"))}
    h, _ = H.numbers(["household_id", "household_weight", "state_fips", "congressional_district_geoid", "household_support_clone_index"])
    hid = H.id if "household_id" not in h else h["household_id"].astype(np.int64); o = np.argsort(hid, kind="stable")
    code, names = H.strings("household_spine"); census = np.array([n.startswith("acs") for n in names])[code]
    chan, chans = H.strings("household_support_channel"); ten, tens = H.strings("tenure_type"); ten = np.where(ten < 0, len(tens), ten); tens = tens + ["missing"]
    W, ST, CL = h["household_weight"], h["state_fips"].astype(int), h["household_support_clone_index"].astype(int)
    hh = np.where(census, 0, np.where(CL == 0, 1, np.where(CL == 1, 2, 3)))
    R["households"] = {"n": len(W), "weight": W.sum(), "ess": ess(W), "by_half": {HALF[k]: [int((hh == k).sum()), W[hh == k].sum()] for k in range(4)},
                       "by_channel": {chans[k]: [int((chan == k).sum()), W[chan == k].sum(), sorted(set(CL[chan == k].tolist()))[:6]] for k in range(len(chans))}, "tenure": {tens[k]: W[ten == k].sum() for k in range(len(tens))}}
    say("households")
    p, gone = P.numbers(PERSON); R["not_in_person_table"] = gone; say("persons", P.n, "missing", gone)
    role, roles = P.strings("tax_unit_role_input"); up = [r.upper() for r in roles]; dep = np.array([r == "DEPENDENT" for r in up])[role]; spouse = np.array([r == "SPOUSE" for r in up])[role]; head = np.array([r == "HEAD" for r in up])[role]
    R["roles"] = roles
    i = np.searchsorted(hid[o], p["person_household_id"].astype(np.int64)); hi = o[np.minimum(i, len(o) - 1)]; assert (hid[hi] == p["person_household_id"]).all()
    w, st, half, age = W[hi], ST[hi], hh[hi], p["age"]; z = lambda c: np.nan_to_num(p[c]) if c in p else np.zeros(P.n)
    states = sorted(set(ST.tolist())); six = {s: k for k, s in enumerate(states)}; sx = np.array([six[s] for s in ST])[hi]; bys = lambda v, m=slice(None): dict(zip(map(str, states), np.bincount(sx[m], (v * w)[m], len(states)).tolist()))
    R["persons"] = {"n": P.n, "weight": w.sum(), "by_half": {HALF[k]: [int((half == k).sum()), w[half == k].sum()] for k in range(4)}}
    sy = p["source_year"]; R["source_year"] = {HALF[k]: {str(int(y)): w[(half == k) & (sy == y)].sum() for y in np.unique(sy[half == k])} for k in range(4) if (half == k).any()}
    kid = age < 18
    R["source_year_state_share"] = {str(int(y)): bys((sy == y) * (half > 0) * 1.0) for y in np.unique(sy)}; R["persons_by_state"] = bys(np.ones(P.n))
    # amounts by half and role
    A = {}
    for c in ("farm_rent_income", "rental_income", "partnership_income", "s_corp_income", "estate_income", "farm_income", "farm_operations_income", "taxable_interest_income", "self_employment_income_before_lsr", "unreimbursed_business_employee_expenses", "qualified_tuition_expenses", "home_mortgage_interest", "taxable_public_pension_income", "military_retirement_pay", "real_estate_taxes", "mortgage_payments", "homeowners_insurance", "homeowners_association_fees", "short_term_capital_gains", "long_term_capital_gains_before_response"):
        if c not in p: continue
        v = z(c); A[c] = {f"{HALF[k]}_{'dep' if d else 'filer'}": [int(((v != 0) & m).sum()), w[(v != 0) & m].sum(), (np.clip(v, 0, None) * w)[m].sum(), (np.clip(v, None, 0) * w)[m].sum(), int((np.isnan(p[c]) & m).sum())] for k in range(4) for d in (0, 1) for m in [(half == k) & (dep == bool(d))] if m.any()}
    R["amounts_records_people_gains_losses_blank"] = A
    for c in ("farm_rent_income", "rental_income", "unreimbursed_business_employee_expenses", "qualified_tuition_expenses", "taxable_interest_income"):
        if c in p: v = z(c); R[c + "_by_state"] = {"gains": bys(np.clip(v, 0, None)), "losses": bys(np.clip(v, None, 0)), "net_census": bys(v, half == 0)}
    # tax units
    tid = p["person_tax_unit_id"].astype(np.int64); u, ti = np.unique(tid, return_inverse=True); nu = len(u); first = np.zeros(nu, np.int64); first[ti[::-1]] = np.arange(P.n)[::-1]
    uw, uh, usx = w[first], half[first], sx[first]; sumu = lambda v: np.bincount(ti, v, nu); filer = ~dep
    fr = sumu(z("farm_rent_income") * filer); R["farm_rent_units"] = {HALF[k]: [int(((fr != 0) & (uh == k)).sum()), uw[(fr != 0) & (uh == k)].sum(), uw[(fr > 0) & (uh == k)].sum(), (np.clip(fr, 0, None) * uw)[uh == k].sum(), (np.clip(fr, None, 0) * uw)[uh == k].sum()] for k in range(4)}
    rr = sumu(z("rental_income") * filer); R["rental_units"] = {HALF[k]: [int(((rr != 0) & (uh == k)).sum()), uw[(rr != 0) & (uh == k)].sum()] for k in range(4)}
    g = sumu((z("short_term_capital_gains") + z("long_term_capital_gains_before_response")) * filer); G = {}
    for name, lo, hi_ in (("any gain", 0, 1e5), ("100k to 1m", 1e5, 1e6), ("1m to 1.686m", 1e6, 1.686e6), ("1.686m to 10m", 1.686e6, 1e7), ("over 10m", 1e7, np.inf), ("all gains", 0, np.inf), ("over 1.686m", 1.686e6, np.inf), ("over 1m", 1e6, np.inf)):
        G[name] = {}
        for k in list(range(4)) + [9]:
            m = (g > lo) & (g <= hi_) & ((uh == k) if k < 9 else True)
            if m.any(): G[name]["all" if k == 9 else HALF[k]] = [int(m.sum()), uw[m].sum(), (g * uw)[m].sum(), ess((g * uw)[m])]
    x = np.sort((np.clip(g, 0, None) * uw))[::-1]; G["top_100_share"], G["top_12_share"], G["effective_records"] = x[:100].sum() / x.sum(), x[:12].sum() / x.sum(), x.sum() ** 2 / (x * x).sum(); G["dependents_net"] = float((z("short_term_capital_gains") + z("long_term_capital_gains_before_response"))[dep] @ w[dep])
    R["net_gains_by_unit_records_units_dollars_effective"] = G
    # owners without property tax
    ret = np.bincount(hi, z("real_estate_taxes"), len(W)); own = np.array(["OWN" in t.upper() for t in tens])[ten]
    old_home = np.bincount(hi, (age >= 65) * 1.0, len(W)) > 0; hsx = np.array([six[s] for s in ST])
    R["owners"] = {HALF[k]: [int((own & (hh == k)).sum()), W[own & (hh == k)].sum(), W[own & (hh == k) & (ret <= 0)].sum(), (ret * W)[own & (hh == k)].sum(), W[own & (hh == k) & old_home].sum(), W[own & (hh == k) & old_home & (ret <= 0)].sum()] for k in range(4)}
    R["owners_by_state_all_and_zero"] = {str(s): [W[own & (hsx == k)].sum(), W[own & (hsx == k) & (ret <= 0)].sum()] for k, s in enumerate(states)}
    # people 65 and over
    joint = np.bincount(ti, spouse * 1.0, nu)[ti] > 0; size = np.bincount(hi, None, len(W))[hi]; o65 = age >= 65; R["age_65_plus"] = {}
    for k in list(range(4)) + [9]:
        m = o65 & ((half == k) if k < 9 else True)
        if m.any(): R["age_65_plus"]["all" if k == 9 else HALF[k]] = [w[m].sum(), w[m & joint & ~dep].sum(), w[m & (size == 1)].sum(), w[m & dep].sum()]
    m = o65; R["age_65_plus_joint_by_state"] = [bys(1.0 * joint, m), bys(np.ones(P.n), m)]
    # children, large families, no wages
    sid = p["person_spm_unit_id"].astype(np.int64); _, si = np.unique(sid, return_inverse=True); ns = si.max() + 1; kids = np.bincount(si, kid * 1.0, ns)[si]; wage = np.bincount(si, z("employment_income_before_lsr"), ns)[si]; earn = wage + np.bincount(si, np.abs(z("self_employment_income_before_lsr")), ns)[si]; tk = np.bincount(ti, kid * 1.0, nu)[ti]; R["children"] = {}
    for k in list(range(4)) + [9]:
        m = kid & ((half == k) if k < 9 else True)
        if m.any(): R["children"]["all" if k == 9 else HALF[k]] = [w[m].sum(), w[m & (kids >= 4)].sum(), w[m & (tk >= 4)].sum(), w[m & (wage <= 0)].sum(), w[m & (earn <= 0)].sum()]
    # weeks worked, Social Security kinds, blindness, students, minors on their own return
    if "weeks_worked" in p:
        e = z("employment_income_before_lsr") > 0; wk = p["weeks_worked"]; R["weeks_worked"] = {HALF[k]: [w[(half == k) & e].sum(), w[(half == k) & e & (np.nan_to_num(wk) <= 0)].sum(), int((np.isnan(wk) & (half == k)).sum())] for k in range(4)}
    kinds = np.column_stack([z(c) > 0 for c in ("social_security_retirement", "social_security_disability", "social_security_dependents", "social_security_survivors")]); nk = kinds.sum(1)
    R["social_security_any_r_d_dep_surv_two_plus_all_four"] = {HALF[k]: [w[m & (nk > 0)].sum()] + [w[m & kinds[:, j]].sum() for j in range(4)] + [w[m & (nk > 1)].sum(), w[m & (nk == 4)].sum(), w[m & o65].sum(), w[m & o65 & (nk > 0)].sum()] for k in range(4) for m in [half == k] if m.any()}
    b = z("is_blind") > 0; R["blind_under_65"] = {HALF[k]: w[b & ~o65 & (half == k)].sum() for k in range(4)}
    big = np.bincount(hi, (age >= 24) * 1.0, len(W))[hi] > 0; R["ages"] = {}
    for name, lo, hi_ in (("15 to 17", 15, 17), ("18", 18, 18), ("19 to 23", 19, 23), ("24 to 64", 24, 64), ("65 and over", 65, 200)):
        for k in range(4):
            m = (age >= lo) & (age <= hi_) & (half == k) & big
            if m.any(): R["ages"][f"{name} {HALF[k]}"] = [w[m].sum(), w[m & dep].sum(), w[m & head & ~joint].sum()] + [w[m & (z(c) > 0)].sum() for c in ("is_full_time_student", "is_full_time_college_student")] + [w[m & dep & (z("is_full_time_college_student") > 0)].sum()]
    say("done"); return R


def clean(v):
    if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    return float(f"{float(v):.8g}") if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, np.integer) else v


def selftest():
    """Three homes worked out by hand."""
    h = pd.DataFrame(dict(household_id=[7, 3, 5], household_weight=[1e6, 2e6, 4e6], state_fips=[6, 16, 6], congressional_district_geoid=[601, 1601, 602], household_support_clone_index=[0, 0, 1], household_spine=["acs_2024_1yr", "asec_puf", "asec_puf"], household_support_channel=["a", "b", "c"], tenure_type=["OWNED_OUTRIGHT", "RENTED", "OWNED_WITH_MORTGAGE"])).astype({"household_weight": float, "state_fips": np.int64})
    p = pd.DataFrame(dict(person_household_id=[7, 7, 3, 5, 5], person_tax_unit_id=[1, 1, 2, 3, 3], person_spm_unit_id=[1, 1, 2, 3, 3], source_year=[2024, 2024, 2023, 2025, 2025], person_support_clone_index=[0, 0, 0, 1, 1], age=[70.0, 10, 40, 66, 66], tax_unit_role_input=["HEAD", "DEPENDENT", "HEAD", "HEAD", "SPOUSE"],
                          employment_income_before_lsr=[0.0, 0, 5e4, 0, 0], self_employment_income_before_lsr=[0.0] * 5, farm_rent_income=[100.0, 50, -30, 0, 10], rental_income=[0.0, 5, 0, 7, 0], real_estate_taxes=[300.0, np.nan, 0, 0, 0], long_term_capital_gains_before_response=[2e6, 0, 0, 3e6, 0], short_term_capital_gains=[0.0, 0, -5, 0, 0], social_security_retirement=[1.0, 0, 0, 1, 0], social_security_survivors=[1.0, 0, 0, 0, 0]))
    x = pd.DataFrame(dict(a=[1.0, 2.0, 3.0])); s = pd.DataFrame(dict(b=[1.0, 2.0, 3.0]))
    with tempfile.TemporaryDirectory() as t:
        with h5py.File(f"{t}/x.h5", "w") as f:
            for name, d in (("household", h), ("person", p), ("tax_unit", x), ("spm_unit", s)):
                q = f.create_group(name); q["axis1"] = np.arange(len(d))
                for j, (kind, sub) in enumerate((k, d.loc[:, [c for c in d if (d[c].dtype.kind if d[c].dtype.kind in "fi" else "s") == k]]) for k in "fis"):
                    if not sub.shape[1]: continue
                    if kind != "s": q[f"block{j}_items"], q[f"block{j}_values"] = np.array(list(sub), "S60"), sub.to_numpy(); continue
                    for n, c in enumerate(sub):
                        v = q.create_dataset(f"block{j}{n}_values", (1,), dtype=h5py.vlen_dtype(np.uint8)); v[0] = np.frombuffer(pickle.dumps(np.array(sub[c].tolist(), object).reshape(1, -1), protocol=2), np.uint8); q[f"block{j}{n}_items"] = np.array([c], "S60")
        with h5py.File(f"{t}/x.h5") as f: r = measure(f)
    fr = r["amounts_records_people_gains_losses_blank"]["farm_rent_income"]; ok = [(fr["census_filer"][2], 1e8), (fr["census_dep"][2], 5e7), (fr["survey_filer"][3], -6e7), (fr["copy_filer"][2], 4e7), (r["farm_rent_income_by_state"]["gains"]["6"], 1.9e8), (r["owners"]["copy"][2], 4e6), (r["owners"]["census"][2], 0), (r["owners"]["census"][3], 3e8),
        (r["age_65_plus"]["all"][0], 9e6), (r["age_65_plus"]["all"][1], 8e6), (r["children"]["all"][3], 1e6), (r["net_gains_by_unit_records_units_dollars_effective"]["over 1.686m"]["all"][2], 1.4e13), (r["net_gains_by_unit_records_units_dollars_effective"]["over 1.686m"]["all"][0], 2), (r["social_security_any_r_d_dep_surv_two_plus_all_four"]["census"][5], 1e6), (r["source_year"]["survey"]["2023"], 2e6), (r["persons"]["weight"], 12e6)]
    for a, b in ok: assert np.isclose(a, b), (a, b)
    print("selftest ok")


if __name__ == "__main__":
    selftest()
    if sys.argv[1] != "s":
        q = urllib.request.Request(URL, headers={"User-Agent": "python-urllib public data reader"}); d = hashlib.sha256()
        with urllib.request.urlopen(q) as a, open("x.h5", "wb") as b:
            while c := a.read(1 << 22): b.write(c)
        with open("x.h5", "rb") as f:
            while b := f.read(1 << 24): d.update(b)
        assert d.hexdigest() == SHA, "checksum"; say("fetched")
        with h5py.File("x.h5") as f: r = clean(measure(f))
        r["stamp"] = dict(url=URL, sha256=SHA, computed=time.strftime("%FT%TZ", time.gmtime()), note="amounts as stored, 2024 dollars, the file's own weights; no simulation")
        Path(sys.argv[2], "results.json").write_text(json.dumps(r, indent=1))
