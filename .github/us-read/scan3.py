"""The two pinned source scans of test_us_batched_target_materialization.py on both engines. Parses sources only."""
import ast, hashlib, json, re, sys, time
from pathlib import Path
WT, OLDROOT, NEWROOT = Path.cwd(), Path(sys.argv[2]), Path(sys.argv[3])
src = (WT / "test_support/microcosm_build/us_batched_target_materialization.py").read_text()
tst = (WT / "packages/microcosm-build/tests/engine_workflow/us/test_us_batched_target_materialization.py").read_text()
ns = {"re": re, "frozenset": frozenset}
for n in ast.parse(src).body:
    t = getattr(n, "target", None) or (n.targets[0] if isinstance(n, ast.Assign) else None)
    if getattr(t, "id", "").startswith("_") and (t.id.endswith("FORMULAS") or t.id in ("_POPULATION_AGGREGATE_MARKER", "_WEIGHT_READ", "_FORWARD_PERIOD_READ", "_HOLDER_LOOKUP")):
        exec(compile("from __future__ import annotations\n" + ast.get_source_segment(src, n), "t", "exec"), ns)
CALL = re.compile(r"\b(\w+)\(")
def is_var(n): return isinstance(n, ast.ClassDef) and any(getattr(b, "id", None) == "Variable" for b in n.bases)
def load(root):
    helpers, classes = {}, []
    for p in sorted(root.rglob("*.py")):
        r = p.relative_to(root)
        if "tests" in r.parts or p.name.startswith("test_"): continue
        s = p.read_text(); tree = ast.parse(s); lines = None
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)): helpers.setdefault(n.name, []).append(ast.get_source_segment(s, n))
        for n in ast.walk(tree):
            if is_var(n): classes.append((n.name, ast.get_source_segment(s, n), str(r)))
    return helpers, classes
def reach(helpers, calls, hit):
    reaching = {k for k, bodies in helpers.items() if any(hit(b) for b in bodies)}
    grew = True
    while grew:
        more = {k for k in helpers if k not in reaching and calls[k] & reaching}
        grew = bool(more); reaching |= more
    return reaching
def scans(root):
    helpers, classes = load(root)
    calls = {k: set().union(*(set(CALL.findall(b)) for b in v)) for k, v in helpers.items()}
    sha = lambda parts: hashlib.sha256("\n".join(sorted(parts)).encode()).hexdigest()
    M, Wt, F, H = (ns[k] for k in ("_POPULATION_AGGREGATE_MARKER", "_WEIGHT_READ", "_FORWARD_PERIOD_READ", "_HOLDER_LOOKUP"))
    marks = lambda b: [m.group(0) for p in (F, H) for m in p.finditer(b)]
    ra, rf = reach(helpers, calls, M.search), reach(helpers, calls, marks)
    agg, fwd, where = {}, {}, {}
    for name, body, path in classes:
        called = set(CALL.findall(body)); where[name] = path
        ev = [m.group(0) for m in M.finditer(body)] + [f"{h}()" for h in sorted(called & ra)]
        if not name.endswith("_weight"): ev += Wt.findall(body)
        if ev:
            parts, pending, seen = [body], list(called & ra), set()
            while pending:
                h = pending.pop()
                if h in seen: continue
                seen.add(h); parts.extend(helpers[h]); pending.extend((calls[h] & ra) - seen)
            agg[name] = (sorted(set(ev)), sha(parts), sorted(seen))
        hs = sorted(called & rf); ev = marks(body) + [f"{h}()" for h in hs]
        if ev: fwd[name] = (sorted(set(ev)), sha([body] + [t for h in hs for t in helpers[h]]), hs)
    return agg, fwd, where, helpers
out = {}
roots = {"old": OLDROOT, "new": NEWROOT}
R = {}
for v, w in roots.items():
    t = time.time(); R[v] = scans(w)
    print(v, "aggregate", len(R[v][0]), "forward", len(R[v][1]), f"{time.time() - t:.0f}s", flush=True)
AGGVARS = {"household_income_decile", "medicaid_slcsp_relative_cost_index", "medicaid_slcsp_state_average_cost_index", "medicaid_slcsp_state_denominator", "spm_unit_income_decile"}
dig = lambda table, names: hashlib.sha256("\n".join(f"{n}:{table[n][1]}" for n in sorted(names)).encode()).hexdigest()
o, n = R["old"], R["new"]
print("control: old triaged digest matches", dig(o[0], set(o[0]) - AGGVARS) in tst, "| old forward digest matches", dig(o[1], set(o[1])) in tst)
print("new triaged digest", dig(n[0], set(n[0]) - AGGVARS)); print("new forward digest", dig(n[1], set(n[1])))
for i, label in ((0, "aggregate"), (1, "forward")):
    a, b = o[i], n[i]
    res = {"added": {k: b[k][0] for k in sorted(set(b) - set(a))}, "gone": sorted(set(a) - set(b)), "evidence_changed": {k: [a[k][0], b[k][0]] for k in sorted(set(a) & set(b)) if a[k][0] != b[k][0]}, "source_changed_only": sorted(k for k in set(a) & set(b) if a[k][0] == b[k][0] and a[k][1] != b[k][1])}
    out[label] = {**res, "old": len(a), "new": len(b), "unchanged": sum(a[k] == b[k] for k in set(a) & set(b))}
    print(label, {k: (len(v) if not isinstance(v, int) else v) for k, v in out[label].items()})
out["where"] = {k: n[2].get(k) for lab in ("aggregate", "forward") for g in ("added", "evidence_changed", "source_changed_only") for k in out[lab][g]}
out["reviewed_tables"] = {k: len(v) for k, v in ns.items() if k.endswith("FORMULAS")}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
