"""How much income do dependents hold in a public Microcosm US build, by kind and by record type (microcosm#2105)? Totals only.

    python -B dependents_held.py BUILD.h5|URL OUT.csv      a URL is read by HTTP range, and nothing but OUT.csv is written
    python -B dependents_held.py --selftest

For a local-area build, compare each record type with the CPS survey records of a national build, where dependents hold what
people reported. It can't say which step gave a dependent the income, only how much they hold.
"""
import collections, io, os, pickle, sys, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from routes import FLOORED, SIGNED

STEP = 50_000
WHERE = ["household_spine", "household_support_channel"]


class Remote(io.RawIOBase):
    """A public file read by HTTP range, 1 MB blocks, 200 kept."""
    def __init__(self, url):
        self.url, self.at, self.kept = url, 0, collections.OrderedDict()
        with self.ask(0, 1) as r: self.size = int(r.headers["Content-Range"].split("/")[1])
    def ask(self, a, b): return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=120)
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at
    def seek(self, o, w=0): self.at = (0, self.at, self.size)[w] + o; return self.at
    def get(self, a, b):
        for t in range(5):
            try:
                with self.ask(a, b) as r: d = r.read()
                assert len(d) == b - a; return d
            except Exception:
                if t == 4: raise
    def readinto(self, buf):
        n = min(len(buf), self.size - self.at)
        if n <= 0: return 0
        i, j = self.at >> 20, (self.at + n - 1) >> 20; miss = [k for k in range(i, j + 1) if k not in self.kept]
        if miss:
            a, z = miss[0], miss[-1]; d = self.get(a << 20, min(self.size, (z + 1) << 20))
            for k in range(a, z + 1): self.kept[k] = d[(k - a) << 20:(k - a + 1) << 20]
        d = b"".join(self.kept[k] for k in range(i, j + 1)); o = self.at - (i << 20); buf[:n] = d[o:o + n]; self.at += n
        while len(self.kept) > 200: self.kept.popitem(last=False)
        return n


def slices(f, table, want):
    """Yield frames of the wanted columns, STEP rows at a time. Reads pandas' table and fixed layouts."""
    g = f[table]
    if "table" in g:
        t = g["table"]; have = [c for c in want if c in (t.dtype.names or ())]
        if len(have) < len([c for c in want if c in names(f, table)]): raise SystemExit(f"{table}: some columns are stored in blocks; this reader can't name them")
        for a in range(0, t.shape[0], STEP): x = t[a:a + STEP]; yield pd.DataFrame({c: x[c] for c in have})
        return
    spot = {c.decode(): (k[:-6], i) for k in g if k.endswith("_items") for i, c in enumerate(g[k][()])}; have = [c for c in want if c in spot]; whole = {}
    n = max(g[b + "_values"].shape[0] for b, _ in (spot[c] for c in have) if g[b + "_values"].ndim == 2 and g[b + "_values"].dtype != object)
    for c in have:
        b, i = spot[c]; v = g[b + "_values"]
        if v.dtype == object:
            o = np.asarray(pickle.loads(v[0].tobytes()), object); whole[c] = o.ravel() if o.size == n else o[:, i] if o.shape[0] == n else o[i]
    for a in range(0, n, STEP):
        z, out, got = min(a + STEP, n), {}, {}
        for c in have:
            b, i = spot[c]
            if c in whole: out[c] = whole[c][a:z]; continue
            if b not in got: got[b] = g[b + "_values"][a:z]
            out[c] = got[b][:, i]
        yield pd.DataFrame(out)


def names(f, table):
    g = f[table]
    return list(g["table"].dtype.names) if "table" in g else [c.decode() for k in g if k.endswith("_items") for c in g[k][()]]


def text(s): return s.map(lambda v: v.decode() if isinstance(v, bytes) else str(v))


def tally(f):
    have = names(f, "person"); columns = [c for c in FLOORED + SIGNED if c in have]
    print("not in this file:", [c for c in FLOORED + SIGNED if c not in have]); keys = [c for c in WHERE if c in names(f, "household")]
    assert "tax_unit_role_input" in have, "no tax-unit role in this file"
    h = pd.concat(slices(f, "household", ["household_id", "household_weight", *keys])).set_index("household_id")
    h["kind"] = ["/".join(x) for x in zip(*(text(h[k]) for k in keys))] if keys else "all"
    acc, people = collections.defaultdict(lambda: np.zeros(4)), collections.defaultdict(lambda: np.zeros(6))
    for p in slices(f, "person", ["person_household_id", "tax_unit_role_input", "age", *columns]):
        x = p[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float); m = h.reindex(p.person_household_id); w = m.household_weight.to_numpy(float); assert not np.isnan(w).any()
        dep = text(p.tax_unit_role_input).str.upper().eq("DEPENDENT").to_numpy(); kind = m.kind.to_numpy()
        own = x[:, [not c.startswith("social_security_") for c in columns]].sum(1)
        for k in np.unique(kind.astype(str)):
            a = kind == k; d = a & dep; big = d & (own > 1e5)
            people[k] += [a.sum(), d.sum(), w[d].sum() / 1e6, big.sum(), w[big].sum() / 1e3, (own * w)[big].sum() / 1e9]
            for j, c in enumerate(columns): v = x[:, j] * w / 1e9; acc[k, c] += [v[a].sum(), v[d].sum(), v[big].sum(), (d & (x[:, j] != 0)).sum()]
    who = pd.DataFrame(people, index=["records", "dependent_records", "dependents_m", "dependents_over_100k_records", "dependents_over_100k_k", "their_income_b"]).T
    return who, pd.DataFrame([(k, c, *v) for (k, c), v in acc.items()], columns=["record_type", "column", "everyone_b", "dependents_b", "dependents_over_100k_b", "dependent_records_holding"])


def selftest():
    import h5py, tempfile
    h = pd.DataFrame(dict(household_id=[1, 2], household_weight=[1e6, 2e6], household_support_channel=["asec", "acs"]))
    p = pd.DataFrame(dict(person_household_id=[1, 1, 2, 2], tax_unit_role_input=["HEAD", "DEPENDENT"] * 2, age=[40.0, 16.0, 50.0, 9.0], employment_income_before_lsr=[5e4, 3e3, 0.0, 2e5], rental_income=[0.0, 0.0, -1e3, -5e2]))
    for layout in ("table", "fixed"):
        with tempfile.TemporaryDirectory() as t:
            with pd.HDFStore(t + "/x.h5", "w") as s: s.put("household", h, format=layout, data_columns=True if layout == "table" else None); s.put("person", p, format=layout, data_columns=True if layout == "table" else None)
            with h5py.File(t + "/x.h5", "r") as f: who, tab = tally(f)
        tab = tab.set_index(["record_type", "column"]); assert np.isclose(tab.dependents_b["acs", "employment_income_before_lsr"], 400) and np.isclose(tab.dependents_b["asec", "employment_income_before_lsr"], 3) and np.isclose(tab.everyone_b["acs", "rental_income"], -3), (layout, tab)
        assert who.dependents_over_100k_records["acs"] == 1 and np.isclose(who.their_income_b["acs"], 399)
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: selftest(); sys.exit()
    import h5py
    src = sys.argv[1]; f = h5py.File(Remote(src) if src.startswith("https://") else src, "r"); who, tab = tally(f); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(who.round(3).to_string()); print("\nAll listed columns except Social Security ($B)"); t = tab[~tab.column.str.startswith("social_security_")]
    print(t.groupby("record_type")[["everyone_b", "dependents_b", "dependents_over_100k_b"]].sum().round(2).to_string()); print(tab[tab.dependents_b.abs() > 0.02].round(3).to_string(index=False)); tab.to_csv(sys.argv[2], index=False)
    sys.stdout.flush(); os._exit(0)
