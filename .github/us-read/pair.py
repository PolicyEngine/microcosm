"""policyengine-us with one microdf version inside. Writes a fingerprint of every weighted result; prints no amount.
usage: pair.py run OUT.json names|frame|reform HOMES (0 = the whole file) | pair.py compare OLD.json NEW.json"""
import hashlib, json, sys, threading, warnings
def run(out, part, homes):
    import gc, importlib.metadata as m
    import numpy as np, pandas as pd
    from policyengine_core.reforms import Reform
    from policyengine_us import Microsimulation
    Y = 2026; R = {}; seen = set()
    def new(**k):
        s = Microsimulation(**k)
        if homes: s.subsample(homes)
        gc.collect(); return s
    def text(v):
        if isinstance(v, pd.DataFrame): return "|".join(f"{c}:" + text(v[c]) for c in v.columns) + "#" + text(getattr(v, "weights", None))
        if isinstance(v, pd.Series): return type(v).__name__ + repr(np.array(v).tolist()) + repr(np.array(v.index).tolist()) + "#" + text(getattr(v, "weights", None))
        return "None" if v is None else repr(np.asarray(v).tolist())
    def put(k, g):
        assert k not in R, k
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: v = g(); t = text(v); R[k] = {"hash": hashlib.sha256(t.encode()).hexdigest(), "kind": type(v).__name__}
            except Exception as e: R[k] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        if "hash" in R[k] and np.ndim(v) == 0 and isinstance(v, (int, float, np.number)): R[k]["value"] = float(v)
        seen.update(f"{x.category.__name__}: {str(x.message)[:110]}" for x in w)
    def results(p, sim, names):
        for n in names:
            v = sim.calculate(n, Y)
            put(f"{p}{n} itself", lambda: v)
            if np.asarray(v).dtype.kind not in "fiub": continue
            for r in ("sum", "mean", "median", "count", "std", "gini", "decile_rank", "quintile_rank", "top_10_pct_share", "bottom_50_pct_share"): put(f"{p}{n}.{r}", lambda: getattr(v, r)())
            for q in (.1, .5, .9): put(f"{p}{n}.quantile {q}", lambda: v.quantile(q))
            for u in (np.maximum, np.minimum, np.add, np.subtract, np.greater):
                put(f"{p}{n} {u.__name__} number", lambda: u(v, 100)); put(f"{p}{n} {u.__name__} itself", lambda: u(v, v)); put(f"{p}{n} {u.__name__} out", lambda: u(v, 100, out=np.zeros(len(v))))
            put(f"{p}{n} above 0", lambda: v[v > 0].sum()); put(f"{p}{n} clip", lambda: v.clip(0, 50_000).sum()); put(f"{p}{n} where", lambda: np.where(v > 100, 1, 0))
            for e in ("household", "person"): put(f"{p}{n} to {e}", lambda: sim.calculate(n, Y, map_to=e).sum())
    names = "household_net_income household_tax household_benefits income_tax state_income_tax eitc ctc snap ssi employment_income spm_unit_net_income in_poverty household_income_decile spm_unit_income_decile medicaid_enrolled aca_ptc state_code_str".split()
    if part in ("names", "frame"): sim = new()
    if part == "names":
      results("", sim, names)
      put("snap by month, added", lambda: sim.calculate_add("snap", Y).sum()); put("tax by month, divided", lambda: sim.calculate_divide("income_tax", f"{Y}-01").sum())
    if part == "frame":
      d = sim.calculate_dataframe("household_net_income household_tax household_income_decile state_code_str snap".split(), Y); put("frame", lambda: d); put("frame sum", lambda: d[["household_net_income", "household_tax"]].sum())
      for g in ("household_income_decile", "state_code_str"):
        for r in ("sum", "mean", "count", "median"): put(f"groups {g} {r}", lambda: getattr(d.groupby(g).household_net_income, r)())
      poor, age, w = sim.calculate("in_poverty", Y, map_to="person"), sim.calculate("age", Y), None
      put("poor children", lambda: poor[age < 18].mean()); put("poor by age", lambda: poor.groupby(np.array(age) // 20).mean())
    if part == "reform":
      reform = Reform.from_dict({"gov.irs.credits.ctc.amount.base[0].amount": {"2026-01-01.2030-12-31": 3000}}, country_id="us")
      a, b = new(), new(reform=reform)
      x, y = a.calculate("household_net_income", Y), b.calculate("household_net_income", Y); dec = np.array(a.calculate("household_income_decile", Y))
      put("reform moves something", lambda: bool((np.array(x) != np.array(y)).any())); assert (np.array(x) != np.array(y)).any()
      for k, g in {"gain": lambda: y - x, "gain sum": lambda: (y - x).sum(), "gain by decile": lambda: (y - x).groupby(dec).mean(), "share": lambda: (y - x).sum() / x.sum(), "winners": lambda: ((y - x) > 1).mean(), "larger": lambda: np.maximum(x, y).sum(), "gini": lambda: y.gini() - x.gini()}.items(): put(f"reform {k}", g)
    import microdf.microseries as code
    v = {p: m.version(p) for p in ("microdf-python", "policyengine-us", "policyengine-core", "pandas", "numpy")}
    # The new commit still calls itself 1.5.12: name the source and the file that ran.
    u = json.loads(m.distribution("microdf-python").read_text("direct_url.json") or "{}")
    v["microdf-python"] += " from " + u.get("vcs_info", {}).get("commit_id", "PyPI")[:10] + ", microseries.py " + hashlib.sha256(open(code.__file__, "rb").read()).hexdigest()[:12]
    v["part"] = f"{part}, {homes or 'all'} homes"; assert R
    json.dump({"versions": v, "results": R, "warnings": sorted(seen)}, open(out, "w")); print(v, len(R), "results,", sum("error" in x for x in R.values()), "of them errors")
def compare(old, new):
    A, B = (json.load(open(f)) for f in (old, new)); a, b = A["results"], B["results"]; bad = []
    assert {k: v for k, v in A["versions"].items() if k != "microdf-python"} == {k: v for k, v in B["versions"].items() if k != "microdf-python"}, "the other packages differ"
    assert A["versions"]["microdf-python"] != B["versions"]["microdf-python"], "the same microdf twice"
    print(A["versions"], "against microdf", B["versions"]["microdf-python"])
    for k in sorted(a.keys() | b.keys()):
        if a.get(k) == b.get(k): continue
        x, y = a.get(k) or {}, b.get(k) or {}; r = ""
        if "value" in x and "value" in y: r = "relative %.1e" % (abs(x["value"] - y["value"]) / max(abs(x["value"]), 1e-300))
        bad.append(k); print("DIFFERS", k, "|", x.get("error", x.get("kind", "missing")), "|", y.get("error", y.get("kind", "missing")), "|", r)
    for k in sorted(a): 
        if "error" in a[k] and a[k] == b.get(k): print("same error in both:", k, "|", a[k]["error"])
    for n, s, t in (("only old", A, B), ("only new", B, A)):
        for w in sorted(set(s["warnings"]) - set(t["warnings"])): print("warning,", n, "|", w)
    print(f"{len(a)} results, {len(bad)} differ"); return bool(bad)
if sys.argv[1] == "compare": sys.exit(compare(*sys.argv[2:4]))
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024); fault = []
def main():
    try: run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    except BaseException as e:
        import traceback; traceback.print_exc(); fault.append(e)
t = threading.Thread(target=main); t.start(); t.join(); sys.exit(bool(fault))
