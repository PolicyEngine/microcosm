"""Collect the live helper inventory of two policyengine-us source trees with
the repository's own index code. Nothing in WT is written; the review check is
wrapped so it records instead of stopping, and each raised error is recorded."""
import ast, hashlib, json, sys, traceback, time
from pathlib import Path
import microcosm.frame.adapters._policyengine_us_source_index as S
from microcosm.frame.adapters._policyengine_us_helper_reviews import (
    POLICYENGINE_US_HELPER_REVIEWS as REV, HelperReview)

OUT = Path(sys.argv[1])
ENGINES = dict(a.split("=", 1) for a in sys.argv[2:])
print("index module", S.__file__)

def closure(identifier, modules, functions, bindings):
    """Same walk as S._helper_digest, returning its parts and what it skips."""
    parts, funcs, skipped, seen, seen_c = set(), [], set(), set(), set()
    names_read = set()
    pending = [identifier]
    while pending:
        cur = pending.pop()
        if cur in seen: continue
        seen.add(cur)
        fn = functions.get(cur)
        if fn is None:
            skipped.add(f"no-function:{cur.module_name}.{cur.function_name}"); continue
        parts.add(f"{cur.module_name}.{cur.function_name}\n{S._code_dump(fn.node)}")
        funcs.append((cur.module_name, cur.function_name, fn.module.display_path, fn.node.lineno, fn.node.end_lineno, len(fn.node.decorator_list)))
        names = bindings.get(cur.module_name, {})
        loc = S._local_import_bindings(fn)
        local = set(S._bound_parameters(fn.node)) | {n.id for n in ast.walk(fn.node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for node in ast.walk(fn.node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                names_read.add(node.value)
            if isinstance(node, ast.JoinedStr):
                names_read.add("F:" + ast.unparse(node))
            if isinstance(node, ast.Attribute):
                bp = S._attribute_path(node)
                if bp and bp[0] not in local:
                    for b in fn.module.module_imports:
                        if bp[:len(b.bound_path)] == b.bound_path and S._is_helper_module_name(b.source_module):
                            skipped.add("module-attribute:" + ".".join((b.source_module, *bp[len(b.bound_path):])))
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)): continue
            if node.id in loc:
                sm, sn = loc[node.id]
                cal = bindings.get(sm, {}).get(sn)
                if cal is not None: pending.append(cal)
                else:
                    got = S._module_assignment(modules, sm, sn, seen_c)
                    parts.update(got)
                    if not got and S._is_helper_module_name(sm): skipped.add(f"local-import:{sm}.{sn}")
                    if not got and sm.startswith("policyengine_us.variables"): skipped.add(f"local-import:{sm}.{sn}")
                continue
            cal = names.get(node.id)
            if cal is not None: pending.append(cal); continue
            got = S._module_assignment(modules, cur.module_name, node.id, seen_c)
            parts.update(got)
            if not got and node.id not in local:
                k = find_class(modules, cur.module_name, node.id)
                if k: skipped.add("class:" + k)
    for p in parts:
        head, body = p.split("\n", 1)
        for n in ast.walk(ast.parse("0")): pass
    return hashlib.sha256("\n\n".join(sorted(parts)).encode()).hexdigest(), parts, sorted(funcs), sorted(skipped), sorted(names_read)

def find_class(modules, module_name, name, seen=None):
    seen = seen or set()
    if (module_name, name) in seen or module_name not in modules: return None
    seen.add((module_name, name))
    m = modules[module_name]
    for c in m.tree.body:
        if isinstance(c, ast.ClassDef) and c.name == name: return f"{module_name}.{name}"
    for b in m.imports:
        if b.bound_name == name: return find_class(modules, b.source_module, b.source_name, seen)
    for sm in reversed(m.star_imports):
        r = find_class(modules, sm, name, seen)
        if r: return r
    return None

def class_sha(modules, q):
    mod, name = q.rsplit(".", 1)
    for c in modules[mod].tree.body:
        if isinstance(c, ast.ClassDef) and c.name == name:
            return hashlib.sha256(S._code_dump(c).encode()).hexdigest()[:16]

def run(label, root):
    t = time.time()
    root = Path(root)
    calls, errors, live, unknown_reads = {}, [], {}, {}
    holder = {}
    CI = S._ConsumerInterpreter
    o_init, o_review, o_an = CI.__init__, CI._helper_review, CI._analyze_function
    def init(self, *a, **k):
        o_init(self, *a, **k); holder["i"] = self
    def review(self, identifier, call, frame):
        q = f"{identifier.module_name}.{identifier.function_name}"
        if identifier not in self._helper_digests:
            self._helper_digests[identifier] = S._helper_digest(identifier, {**self._modules, **self._helper_modules}, self._all_functions, self._all_bindings)
        live[q] = self._helper_digests[identifier]
        calls.setdefault(q, set()).add((frame.consumer, frame.module.display_path, call.lineno, ast.unparse(call)[:700]))
        r = REV.get(q, HelperReview(digest="new"))
        names = [*r.reads, *(x for *_, n in r.reads_when_omitted for x in n), *(x for *_, ch in r.reads_by_argument for _, n in ch for x in n)]
        bad = sorted({n for n in names if n not in self._definitions})
        if bad: unknown_reads[q] = bad
        self._checked_helpers.add(identifier); self.reviewed_helpers.add(q)
        return r
    depth = [0]
    def analyze(self, **k):
        try:
            return o_an(self, **k)
        except RuntimeError as e:
            errors.append({"consumer": k["consumer"], "module": k["module"].display_path, "function": k["function"].name, "error": str(e)[:900], "context": k.get("context") is not None})
            return []
    CI.__init__, CI._helper_review, CI._analyze_function = init, review, analyze
    top_error = None
    try:
        idx = S._index_policyengine_us_sources(root / "variables")
    except Exception as e:
        top_error = traceback.format_exc()[-3000:]; idx = None
    finally:
        CI.__init__, CI._helper_review, CI._analyze_function = o_init, o_review, o_an
    i = holder.get("i")
    allm = {**i._modules, **i._helper_modules}
    defs = set(i._definitions)
    helpers = {}
    for fid, dig in i._helper_digests.items():
        q = f"{fid.module_name}.{fid.function_name}"
        sha, parts, funcs, skipped, consts = closure(fid, allm, i._all_functions, i._all_bindings)
        helpers[q] = {
            "digest": dig, "closure_sha_ok": sha == dig,
            "parts": {p.split("\n", 1)[0]: hashlib.sha256(p.encode()).hexdigest()[:16] for p in sorted(parts)},
            "part_strings_that_are_variables": sorted({c for p in parts for n in [p] for c in __import__("re").findall(r"Constant\(value='([a-z0-9_]+)'", n) if c in defs}),
            "functions": funcs, "skipped": skipped,
            "skipped_class_sha": {s[6:]: class_sha(allm, s[6:]) for s in skipped if s.startswith("class:")},
            "variable_names_in_code": sorted(c for c in consts if c in defs),
            "fstrings": [c[2:] for c in consts if c.startswith("F:")],
            "calls": sorted(calls.get(q, ())),
        }
    mods = {}
    for n, m in i._helper_modules.items():
        top = [f"{s.lineno}: {ast.unparse(s)[:200]}" for s in m.tree.body
               if not isinstance(s, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
               and any(isinstance(x, ast.Call) for x in ast.walk(s))]
        mods[n] = {"path": m.display_path, "sha": hashlib.sha256(ast.dump(m.tree).encode()).hexdigest()[:16], "top_level_calls": top}
    cons = {}
    if idx: cons = {t: sorted({(r.consumer, r.kind) for r in rs if r.kind.endswith("helper_call")}) for t, rs in idx.consumers.items()}
    out = {"root": str(root), "definitions": len(defs), "helpers": helpers, "errors": errors, "top_error": top_error, "unknown_reads": unknown_reads, "helper_modules": mods,
           "helper_call_targets": {t: c for t, c in cons.items() if c}, "definition_names": sorted(defs)}
    (OUT / f"inventory-{label}.json").write_text(json.dumps(out, indent=1, default=list))
    print(label, "definitions", len(defs), "helpers", len(helpers), "errors", len(errors), "top", bool(top_error), "unknown reads", unknown_reads, "secs", round(time.time() - t, 1), flush=True)
    return out

res = {k: run(k, v) for k, v in ENGINES.items()}
n, o = res["new"]["helpers"], res["old"]["helpers"]
print("review entries", len(REV))
print("old engine: live == reviews and digests equal:", set(o) == set(REV) and all(o[q]["digest"] == REV[q].digest for q in o))
print("NEW ", *sorted(set(n) - set(REV)), sep="\n  ")
print("GONE", *sorted(set(REV) - set(n)), sep="\n  ")
print("CHANGED", *sorted(q for q in n if q in REV and n[q]["digest"] != REV[q].digest), sep="\n  ")
print("UNCHANGED", sum(q in REV and n[q]["digest"] == REV[q].digest for q in n))
print("closure reproduces every digest:", all(h["closure_sha_ok"] for r in res.values() for h in r["helpers"].values()))
for e in res["new"]["errors"]: print("NEW-ENGINE ERROR", json.dumps(e))
for e in res["old"]["errors"]: print("OLD-ENGINE ERROR", json.dumps(e))
