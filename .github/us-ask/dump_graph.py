"""Dump the static consumer graph (follow_helpers) of the installed engine.

usage: dump_graph.py <out.json> <engine package> [reviews.py]
Tolerant: a helper whose code changed keeps its old review, an unreviewed one
gets no reads; both are logged with the variable names their code names, so the
offline comparison can bound what a proper review could add. With reviews.py (a
module defining POLICYENGINE_US_HELPER_REVIEWS), those reviews are used instead.
"""
import ast, json, runpy, sys
from dataclasses import replace
from pathlib import Path
from microcosm.frame.adapters import _policyengine_us_source_index as S
from microcosm.frame.adapters import _policyengine_us_helper_reviews as H

out = Path(sys.argv[1])
root = Path(sys.argv[2])
reviews = None
if len(sys.argv) > 3:
    reviews = runpy.run_path(sys.argv[3])["POLICYENGINE_US_HELPER_REVIEWS"]
I = S._ConsumerInterpreter
log = {"changed": {}, "unreviewed": {}, "unresolved": [], "ok": set(), "errors": []}

def names_in(self, identifier):
    """Every string constant in the helper's code closure that names a variable."""
    found, seen, pend = set(), set(), [identifier]
    mods = {**self._modules, **self._helper_modules}
    seen_consts = set()
    while pend:
        cur = pend.pop()
        if cur in seen: continue
        seen.add(cur)
        fn = self._all_functions.get(cur)
        if fn is None: continue
        binds = self._all_bindings.get(cur.module_name, {})
        local = S._local_import_bindings(fn)
        parts = []
        for node in ast.walk(fn.node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                found.add(node.value)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in local:
                    m, n = local[node.id]
                    c = self._all_bindings.get(m, {}).get(n)
                    if c is not None: pend.append(c)
                    else: parts += list(S._module_assignment(mods, m, n, seen_consts))
                    continue
                c = binds.get(node.id)
                if c is not None: pend.append(c)
                else: parts += list(S._module_assignment(mods, cur.module_name, node.id, seen_consts))
        for p in parts:
            found |= {w.strip("'\"") for w in p.replace("(", " ").replace(")", " ").replace(",", " ").replace("=", " ").split()}
    return sorted(found & set(self._definitions))

def review(self, identifier, call, frame):
    q = f"{identifier.module_name}.{identifier.function_name}"
    d = self._helper_digests.get(identifier)
    if d is None:
        d = S._helper_digest(identifier, {**self._modules, **self._helper_modules}, self._all_functions, self._all_bindings)
        self._helper_digests[identifier] = d
    r = self._helper_reviews.get(q)
    self.reviewed_helpers.add(q)
    site = [frame.consumer, frame.module.display_path, call.lineno]
    if r is not None and r.digest == d:
        log["ok"].add(q); return r
    kind = "unreviewed" if r is None else "changed"
    rec = log[kind].setdefault(q, {"digest": d, "names": names_in(self, identifier), "sites": []})
    if site not in rec["sites"]: rec["sites"].append(site)
    if r is None:
        return H.HelperReview(digest=d)
    k = set(self._definitions)
    keep = lambda xs: tuple(x for x in xs if x in k)
    gone = sorted({x for x in r.reads if x not in k} | {x for _, _, xs in r.reads_when_omitted for x in xs if x not in k} | {x for _, _, cs in r.reads_by_argument for _, xs in cs for x in xs if x not in k})
    if gone: rec["old_reads_gone"] = gone
    return replace(r, reads=keep(r.reads),
        reads_when_omitted=tuple((p, kw, keep(xs)) for p, kw, xs in r.reads_when_omitted),
        reads_by_argument=tuple((p, kw, tuple((v, keep(xs)) for v, xs in cs)) for p, kw, cs in r.reads_by_argument))

I._helper_review = review
def unresolved(expression, frame):
    log["unresolved"].append([frame.consumer, frame.module.display_path, expression.lineno, ast.unparse(expression)[:300]])
    raise RuntimeError("unresolved")
I._raise_unresolved = staticmethod(unresolved)
def tolerant(name, default):
    f = getattr(I, name)
    def g(self, *a, **k):
        try: return f(self, *a, **k)
        except RuntimeError as e:
            if "unresolved" != str(e): log["errors"].append([name, str(e)[:500]])
            return default()
    setattr(I, name, g)
tolerant("_record_package_helper", lambda: None)
tolerant("_receipt_strings", list)
tolerant("_record_simulation_read", lambda: None)

_an = I._analyze_function
def analyze(self, **k):
    try:
        return _an(self, **k)
    except (RuntimeError, RecursionError) as e:
        log["errors"].append(["analyze", k["consumer"], k["function"].name, k["module"].display_path, k.get("context") is not None, str(e)[:300]])
        return []
I._analyze_function = analyze
ix = S._index_policyengine_us_sources(root / "variables", parameters_root=root / "parameters", helper_reviews=reviews)
rec = lambda m: {t: sorted({(r.consumer, r.path, r.line, r.kind) for r in rs}) for t, rs in m.items()}
defs = {n: [d.metadata.entity, str(d.metadata.dtype), d.metadata.period, d.always_computed, [list(s) for s in d.formula_starts]] for n, d in ix.definitions.items()}
log["ok"] = sorted(log["ok"])
out.write_text(json.dumps({"engine": str(root), "definitions": defs, "consumers": rec(ix.consumers), "helper_consumers": rec(ix.helper_consumers), "reviewed_helpers": list(ix.reviewed_helpers), "log": log}))
print("engine", str(root), "defs", len(defs), "targets", len(ix.consumers), "changed", len(log["changed"]), "unreviewed", len(log["unreviewed"]), "unresolved", len(log["unresolved"]), "errors", len(log["errors"]))
for k in ("changed", "unreviewed"):
    for q, r in log[k].items(): print(k, q, r["digest"], "names", r["names"], "gone", r.get("old_reads_gone"), "sites", len(r["sites"]))
for u in log["unresolved"]: print("unresolved", u)
for u in log["errors"]: print("error", u)
