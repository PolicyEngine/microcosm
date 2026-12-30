"""Recount what the comparison reported, in another way, and print no amount. usage: recount.py REPORT.json first=FILE second=FILE"""
import json, sys
import numpy as np, pandas as pd
report = json.load(open(sys.argv[1])); bad = checked = 0; hidden = 0
SMALL, NONE, ZERO = "fewer than ten", "no such record", "rounds to zero"
def near(shown, true, scale):
    if shown == ZERO: return true != 0 and abs(true) <= scale / 2 * (1 + 1e-9)
    return not isinstance(shown, str) and shown is not None and abs(shown - true) <= scale / 2 + abs(true) * 1e-9
def shares(shown, n, true):
    return shown == (NONE if n == 0 else SMALL) if n < 10 else near(shown, 100 * true, 0.1)
for arg in sys.argv[2:]:
    label, path = arg.split("=")
    with pd.HDFStore(path, "r") as store:
        household = store["household"]; weight = household.set_index("household_id")["household_weight"].astype(float)
        clone = household.set_index("household_id")["household_support_clone_index"] if "household_support_clone_index" in household else None
        person = store["person"]; link = "person_household_id" if "person_household_id" in person else "household_id"
        for entity in report[label]["tables"]:
            table = household if entity == "household" else person if entity == "person" else store[entity]
            if entity == "household": home = table["household_id"]
            elif entity == "person": home = table[link]
            else:
                first = person.drop_duplicates(f"person_{entity}_id").set_index(f"person_{entity}_id")[link]
                home = table[f"{entity}_id"].map(first)
            w = home.map(weight).to_numpy(); copy = None if clone is None else home.map(clone).to_numpy() > 0
            print(label, entity, len(table), "rows", "households without weight", int(np.isnan(w).sum()), flush=True)
            for name in table.columns:
                groups = report["columns"].get(f"{entity}.{name}")
                blank = table[name].isna().to_numpy(); pair = report["blank shares (%)"].get(f"{entity}.{name}")
                if pair is not None:
                    checked += 1
                    if not shares(pair[label == "second"], int(blank.sum()), w[blank].sum() / w.sum()): bad += 1; print("BAD blank share", label, entity, name)
                if groups is None:
                    if f"{entity}.{name}" not in report[label]["omitted"]: bad += 1; print("BAD neither reported nor named as left out", entity, name)
                    if table[name].dtype.kind in "biuf" and not name.endswith(("_id", "_weight")): bad += 1; print("BAD not reported", entity, name)
                    continue
                v = table[name].to_numpy(dtype=float)
                few = set()
                if copy is not None:
                    for half in (~copy, copy):
                        for side, held in (("positive", v[half] > 0), ("negative", v[half] < 0)):
                            if 0 < held.sum() < 10: few.add(side)
                for group, mask in (("all", slice(None)), ("asec", None if copy is None else ~copy), ("puf_tax_detail", copy)):
                    if mask is None: continue
                    shown = groups[group][label]; x, y = v[mask], w[mask]
                    for side, held in (("positive", x > 0), ("negative", x < 0)):
                        n = int(held.sum()); checked += 1
                        got = shown[f"{side}_total"]
                        if 0 < n < 10:
                            hidden += 1; ok = got == SMALL and shown[f"{side}_records"] == SMALL and shown["net_total"] == SMALL and shown[f"{side}_top1_pct"] == SMALL
                        elif group != "all" and side in few: hidden += 1; ok = got == SMALL and shown[f"{side}_records"] == SMALL
                        elif n == 0: ok = shown[f"{side}_records"] == NONE
                        else: ok = near(got, np.nansum(x[held] * y[held]), 1e6) and near(shown[f"{side}_weighted"], y[held].sum(), 1e3) and near(shown[f"{side}_records"], n, 1e3) and near(shown[f"{side}_share_pct"], 100 * y[held].sum() / y.sum(), 0.1)
                        if not ok: bad += 1; print("BAD", label, entity, name, group, side)
        del person, household
print("sides checked", checked, "hidden for few holders", hidden, "wrong", bad)
look = {i["column"]: i["reasons"] for i in report["to look at"] if i["group"] == "all"}
for name in sorted(look): print("  look:", name, "|", "; ".join(look[name]))
print("columns to look at", len({i["column"] for i in report["to look at"] if i["group"] == "all"}), "of", len(report["columns"]))
lost = sorted({i["column"] for i in report["to look at"] if i["group"] == "all" and any(r.startswith("lost") for r in i["reasons"])}); print("lost a side:", lost)
for label in ("first", "second"): print(label, "only here:", report[label]["only_columns"][:20], "halves", report[label]["halves"], "left out", len(report[label]["omitted"]))
sys.exit(bool(bad))
