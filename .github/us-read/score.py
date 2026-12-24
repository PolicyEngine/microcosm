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


PERSON = """person_household_id person_tax_unit_id person_spm_unit_id source_year age employment_income_before_lsr self_employment_income_before_lsr sstb_self_employment_income_before_lsr is_full_time_college_student weeks_unemployed unemployment_compensation""".split()


def measure(f):
    H, P = Table(f, "household"), Table(f, "person"); R = {}
    h, _ = H.numbers(["household_id", "household_weight", "state_fips", "household_support_clone_index"])
    hid = H.id if "household_id" not in h else h["household_id"].astype(np.int64); o = np.argsort(hid, kind="stable")
    code, names = H.strings("household_spine"); census = np.array([n.startswith("acs") for n in names])[code]
    ten, tens = H.strings("tenure_type"); W, ST, CL = h["household_weight"], h["state_fips"].astype(int), h["household_support_clone_index"].astype(int)
    hh = np.where(census, 0, np.where(CL == 0, 1, 2)); quarters = np.array([t.upper() == "NONE" for t in tens])[ten]
    p, gone = P.numbers(PERSON); R["not_in_person_table"] = gone; role, roles = P.strings("tax_unit_role_input"); dep = np.array([r.upper() == "DEPENDENT" for r in roles])[role]
    i = np.searchsorted(hid[o], p["person_household_id"].astype(np.int64)); hi = o[np.minimum(i, len(o) - 1)]; assert (hid[hi] == p["person_household_id"]).all()
    w, st, half, age = W[hi], ST[hi], hh[hi], p["age"]; z = lambda c: np.nan_to_num(p[c]) if c in p else np.zeros(P.n); kid = age < 18
    wage = z("employment_income_before_lsr"); states = sorted(set(ST.tolist()))
    for name, key in (("household", hi), ("spm_unit", np.unique(p["person_spm_unit_id"].astype(np.int64), return_inverse=True)[1]), ("tax_unit", np.unique(p["person_tax_unit_id"].astype(np.int64), return_inverse=True)[1])):
        n = int(key.max()) + 1; k = np.bincount(key, kid * 1.0, n); first = np.zeros(n, np.int64); first[key[::-1]] = np.arange(P.n)[::-1]; uw, uh = w[first], half[first]; band = np.minimum(k, 6).astype(int); inc = np.bincount(key, wage, n)
        R[name] = {["census", "survey", "copy", "all"][j]: {"units": np.bincount(band[m], uw[m], 7), "children": np.bincount(band[m], (uw * k)[m], 7), "records": np.bincount(band[m], None, 7)} for j in range(4) for m in [(uh == j) if j < 3 else np.ones(n, bool)] if m.any()}
        if name == "spm_unit":
            sw = np.searchsorted(states, st[first]); R["spm_children_by_state_all_and_four_plus"] = {str(s): [(uw * k)[sw == j].sum(), (uw * k)[(sw == j) & (k >= 4)].sum()] for j, s in enumerate(states)}
            R["spm_children_by_wage_band_all_and_four_plus"] = {b: [(uw * k)[m].sum(), (uw * k)[m & (k >= 4)].sum()] for b, m in (("zero", inc <= 0), ("under 30k", (inc > 0) & (inc < 3e4)), ("30k to 75k", (inc >= 3e4) & (inc <= 7.5e4)), ("over 75k", inc > 7.5e4))}
    oldest = np.zeros(len(W)); np.maximum.at(oldest, hi, age); s = (age >= 19) & (age <= 23) & (z("is_full_time_college_student") > 0); near = oldest[hi] - age >= 16
    R["students_19_23_all_quarters_withelder_dependents"] = {["census", "survey", "copy"][j]: [w[s & (half == j)].sum(), w[s & (half == j) & quarters[hi]].sum(), w[s & (half == j) & near].sum(), w[s & (half == j) & near & dep].sum()] for j in range(3)}
    a = (age >= 18) & (age <= 64); R["weeks_unemployed_18_64_people_any_without_benefit"] = {["census", "survey", "copy"][j]: [w[a & (half == j)].sum(), w[a & (half == j) & (z("weeks_unemployed") > 0)].sum(), w[a & (half == j) & (z("weeks_unemployed") > 0) & (z("unemployment_compensation") <= 0)].sum(), w[a & (half == j) & (z("unemployment_compensation") > 0)].sum()] for j in range(3)}
    se = z("self_employment_income_before_lsr") + z("sstb_self_employment_income_before_lsr"); R["business_net_gain_loss_top10"] = {str(s): [(np.clip(v, 0, None)).sum(), np.clip(v, None, 0).sum(), np.sort(v)[-10:].sum()] for s in states for v in [(se * w)[(st == s) & ~dep]]}
    R["business_by_half_gain_loss"] = {["census", "survey", "copy"][j]: [np.clip(se * w, 0, None)[(half == j)].sum(), np.clip(se * w, None, 0)[(half == j)].sum()] for j in range(3)}
    say("done"); return R


def clean(v):
    if isinstance(v, np.ndarray): v = v.tolist()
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
    ok = [(r["spm_unit"]["all"]["children"][1], 1e6), (r["household"]["all"]["units"][0], 6e6), (r["tax_unit"]["census"]["units"][1], 1e6), (r["business_by_half_gain_loss"]["census"][0], 0), (r["spm_children_by_wage_band_all_and_four_plus"]["zero"][0], 1e6)]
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
