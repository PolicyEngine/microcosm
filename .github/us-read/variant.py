"""December's prepared state and district targets with some rows left out, changed or added. usage: variant.py <surface> <traits> <out> <variant>"""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
DROP = {"no-eitc": r"eitc", "no-ctc": r"actc_|ctc_", "no-credits": r"eitc|actc_|ctc_", "no-snap": r"^usda_snap", "no-ages": r"^census_(pep|acs)", "no-returns": r"return_count|individual_count"}
LEVEL = {"ctc_amount": 82.8e9, "actc_amount": 34.6e9}                          # the IRS's level for 2024 (2023 finals times its November tables' growth)
GUARD = {"guard": ("kids1", "kids2", "kids3", "kids4", "nocouple", "nowork"), "guard-couple": ("nocouple",), "guard-kids": ("kids1", "kids2", "kids3", "kids4"), "guard-work": ("nowork",)}; GUARD["guard-level"] = GUARD["guard"]
TANF = ("tanf-target", "tanf-draw", "tanf-draw-level"); KEEP = ("ordinary", *DROP, "ctc-level", *GUARD, "held", *TANF)
# Census Bureau, P60-287, spm_opm_state_by_age.xlsx: under 18, SPM, average of 2022 to 2024, percent.
CENSUS = json.loads((Path(__file__).parent / "census_children.json").read_text())
def traits(folder, ids):
    z = [np.load(p) for p in sorted(glob.glob(f"{folder}/**/b*.npz", recursive=True))]; assert len(z) == 64, len(z)
    t = pd.DataFrame({c: np.concatenate([x[c] for x in z]) for c in z[0].files}).set_index("household_id"); assert t.index.is_unique and len(t) == len(ids); return t.loc[ids].reset_index()
HHS = {int(k): v for k, v in json.loads((Path(__file__).parent / "tanf_hhs_2024.json").read_text()).items()}      # HHS, fiscal 2024: basic assistance without foster care, all funds
def cash(folder, h, t, w0, kind):
    """Cash paid per home: as the file has it, or drawn again so that the starting weights pay the official amount where the payable amount allows."""
    z = [np.load(p) for p in sorted(glob.glob(f"{folder}/**/t*.npz", recursive=True))]; assert len(z) == 64, len(z)
    c = pd.DataFrame({k: np.concatenate([x[k] for x in z]) for k in z[0].files}).set_index("household_id"); assert c.index.is_unique; c = c.loc[h.household_id.to_numpy()]; st = h.state_fips.to_numpy(int); assert (c.state.to_numpy() == st).all()
    if kind == "tanf-target": return c.paid.to_numpy(float), c
    could = c.could.to_numpy(float); u = np.random.default_rng(20261227).random(len(h)); x = np.zeros(len(h))
    for s, official in HHS.items():
        k = np.flatnonzero((st == s) & (could > 0)); k = k[np.argsort(u[k])]; paid = np.cumsum(could[k] * w0[k]); take = k[paid <= official] if len(k) else k; x[take] = could[take]
    return x, c
if __name__ == "__main__":
    src, folder, out, kind = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]; assert kind in KEEP; out.mkdir(parents=True, exist_ok=True)
    doc = json.loads((src / "rows.json").read_text()); rows = doc["rows"]; h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_matrix(sparse.load_npz(src / "matrix.npz")); t = traits(folder, h.household_id.to_numpy()); assert (t.state.to_numpy() == h.state_fips.to_numpy(int)).all()
    n, w0, w1, st = len(h), h.w0.to_numpy(float), h.w_end.to_numpy(float), h.state_fips.to_numpy(int); keep = np.array([not (kind in DROP and re.search(DROP[kind], r["name"])) for r in rows]); said = [f"left out {int((~keep).sum())}"]
    if kind in ("ctc-level", "guard-level", "tanf-draw-level"):
        for name, level in LEVEL.items():
            hit = [r for r in rows if re.search(rf"\.state_broad\.\w\w\.all\.{name}$", r["name"])]; assert len(hit) == 51; f = level / sum(r["target"] for r in hit); every = [r for r in rows if re.search(rf"\.{name}(\.|$)", r["name"])]
            for r in every: r["target"] *= f
            said.append(f"{name} {len(every)} rows")
    rate = np.median([r["loss_weight"] / np.sqrt(r["target"]) for r in rows if "average_monthly_households" in r["name"]]); more = []
    def add(name, x, target):
        more.append(sparse.csr_matrix(x.astype(np.float32)[None, :])); rows.append({"name": name, "target": float(target), "start": float(x @ w0), "end": float(x @ w1), "loss_weight": float(rate * np.sqrt(max(target, 1.0))), "entity": "household", "period": 2024, "source": "test", "metadata": {}, "family": "test", "signed": False, "notes": ""})
    acs = h.household_spine.astype(str).to_numpy() == "acs_2024_1yr"; kids = t.children.to_numpy(float); poor = t.poor_children.to_numpy(float)
    for s in np.unique(st):
        k = st == s; grow = (kids * k) @ w1 / ((kids * k * acs) @ w0)
        if kind in GUARD:
            for c in GUARD[kind]: x = t[f"families_{c}"].to_numpy(float) * k; add(f"test.state_families.{s:02d}.{c}", x, grow * ((x * acs) @ w0))
        if kind == "held": add(f"test.state_poor_children.{s:02d}", poor * k, CENSUS[str(s)] / 100 * ((kids * k) @ w1))
    if kind in TANF:
        x, _ = cash(sys.argv[5], h, t, w0, kind); rate = np.median([r["loss_weight"] / np.sqrt(r["target"]) for r in rows if re.search(r"^usda_snap.*total_benefits$", r["name"])])
        none = [s for s in HHS if not (x[st == s] > 0).any()]; said.append(f"no home with cash in {none}")
        for s, official in HHS.items():
            if s not in none: add(f"test.state_tanf.{s:02d}", x * (st == s), official)
    M = sparse.vstack([M[np.flatnonzero(keep)], *more], format="csr") if more or not keep.all() else M; doc["rows"] = [r for r, y in zip(rows, [*keep, *[True] * len(more)]) if y]; assert M.shape == (len(doc["rows"]), n)
    M.sort_indices(); sparse.save_npz(out / "matrix.npz", M); h.to_parquet(out / "homes.parquet"); json.dump(doc, open(out / "rows.json", "w")); print(kind, "; ".join(said), f"added {len(more)}", flush=True)
