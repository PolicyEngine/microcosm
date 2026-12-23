"""Keep the release's own SALT and property tax rows from its calibration report. usage: diag.py <calibration_diagnostics.json> <out.json>. Prints key names and row counts only."""
import json, sys
d = json.load(open(sys.argv[1])); kept, seen = [], {}
WANT = ("limited_state_local_taxes", "real_estate_taxes", "itemized_deductions")


def walk(x, path=""):
    if isinstance(x, list):
        named = [r for r in x if isinstance(r, dict) and any(w in json.dumps(r) for w in WANT)]
        if named and all(not isinstance(v, (dict, list)) or k in ("metadata", "source") for v, k in ((v, k) for k, v in named[0].items())):
            kept.append({"path": path, "rows": named}); seen[path] = len(named); return
        for i, v in enumerate(x): walk(v, f"{path}[]")
    elif isinstance(x, dict):
        hit = {k: v for k, v in x.items() if any(w in k for w in WANT)}
        if hit: kept.append({"path": path, "rows": hit}); seen[path] = seen.get(path, 0) + len(hit)
        for k, v in x.items():
            if k not in hit: walk(v, f"{path}/{k}")


walk(d); json.dump({"top": list(d)[:60], "kept": kept}, open(sys.argv[2], "w")); print("top keys", list(d)[:60]); print("rows by place", seen)
for part in kept[:3]:
    r = part["rows"]; r = r[0] if isinstance(r, list) else next(iter(r.values())); print(part["path"], list(r) if isinstance(r, dict) else type(r).__name__)
