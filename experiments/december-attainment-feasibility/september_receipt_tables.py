"""Seven- and five-class state tables from the committed September receipt.

Reads only experiments/receipts/297-cps-educational-attainment-s1501.json, which
measures populace-us-2024-spm-20260915 at its final weights. It does NOT read the
December 16, 2026 national file, and it tests no feasibility.
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parent / "receipts/297-cps-educational-attainment-s1501.json"
MERGE = {
    "less_than_9th_grade": "less_than_high_school",
    "9th_to_12th_grade_no_diploma": "less_than_high_school",
    "some_college_no_degree": "some_college_or_associates",
    "associates_degree": "some_college_or_associates",
}


def tabulate(rows, label):
    groups = {}
    for row in rows:
        groups.setdefault((row["state"], label(row["category"])), []).append(row)
    out = []
    for (state, name), parts in sorted(groups.items()):
        target = sum(p["target"] for p in parts)
        estimate = sum(p["estimate"] for p in parts)
        share = 100 * sum(p["estimate_share"] for p in parts)
        target_share = 100 * sum(p["target_share"] for p in parts)
        out.append(
            {
                "state": state,
                "class": name,
                "s1501_target": round(target),
                "september_final_weighted_total": round(estimate),
                "ratio_to_target": round(estimate / target, 4),
                "records": sum(p["records"] for p in parts),
                # A household can hold members of both merged classes, so a sum
                # of the parts' households is only an upper bound; leave it out.
                "households": parts[0]["households"] if len(parts) == 1 else "",
                "s1501_share_pct": round(target_share, 3),
                "september_share_pct": round(share, 3),
                "share_gap_pp": round(share - target_share, 3),
            }
        )
    return out


def main():
    receipt = json.loads(RECEIPT.read_text())
    rows = receipt["cells"]["rows"]
    for count, label, expected in (
        (7, lambda c: c, 357),
        (5, lambda c: MERGE.get(c, c), 255),
    ):
        table = tabulate(rows, label)
        assert len(table) == expected
        path = HERE / f"september_{count}_class_cells.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        gaps = [abs(r["share_gap_pp"]) for r in table]
        worst = max(table, key=lambda r: abs(r["share_gap_pp"]))
        ratios = [r["ratio_to_target"] for r in table]
        off = [abs(r - 1) for r in ratios]
        thin = min(table, key=lambda r: r["records"])
        print(
            f"{count} classes: mean gap {sum(gaps) / len(gaps):.2f} pp, "
            f"largest {max(gaps):.2f} pp ({worst['state']} {worst['class']}); "
            f"ratio {min(ratios):.3f} to {max(ratios):.3f}; "
            f"over 25% off: {sum(o > 0.25 for o in off)}; "
            f"over 50% off: {sum(o > 0.5 for o in off)}; "
            f"under 30 records: {sum(r['records'] < 30 for r in table)}; "
            f"fewest {thin['records']} ({thin['state']} {thin['class']})"
        )
        for r in sorted(table, key=lambda r: r["ratio_to_target"])[:6]:
            print(
                "  lowest", r["state"], r["class"], r["ratio_to_target"], r["records"]
            )
    by_state = receipt["standalone_calibration"]["by_state"]
    over = {s: round(v["weight_ratio_max"], 1) for s, v in by_state.items()}
    over = {s: v for s, v in over.items() if v > 5}
    print(f"states whose entropy solution passes 5x: {len(over)}", over)


if __name__ == "__main__":
    main()
