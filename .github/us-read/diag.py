"""Keep the release's own district rows for SALT and property tax. usage: diag.py <calibration_diagnostics.json> <out.json>. Prints row counts only."""
import json, re, sys

NAME = re.compile(r"^irs_soi\.ty2023\.congressional_district_2023\.all_returns\.current_cd\.(\d{4})\.(limited_state_local_taxes|real_estate_taxes)_(amount|returns|claims)\.[0-9a-f]+@2024$")
rows, seen = [], {}


def walk(x):
    if isinstance(x, dict):
        m = NAME.match(str(x.get("name", "")))
        if m:
            assert x.get("final_estimate") is not None, "a release row has no estimate"; key = f"{m[2]}_{m[3]}"; rows.append({"district": m[1], "measure": key, "target": x["target"], "final_estimate": x["final_estimate"]}); seen[key] = seen.get(key, 0) + 1
        else: [walk(v) for v in x.values()]
    elif isinstance(x, list): [walk(v) for v in x]


walk(json.load(open(sys.argv[1]))); print("release rows", seen)
assert len({(r["district"], r["measure"]) for r in rows}) == len(rows), "a district and measure appears twice"
assert seen.get("limited_state_local_taxes_amount") == 384 and seen.get("real_estate_taxes_amount") == 393, "not the number of dollar rows the release has"
json.dump(rows, open(sys.argv[2], "w")); print("pass")
