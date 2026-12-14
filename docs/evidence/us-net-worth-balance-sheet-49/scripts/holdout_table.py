"""Print design.md's holdout table and bullet figures from three split files (Observed; ratios Arithmetic)."""

import json
import sys
from pathlib import Path

d = [json.load(open(Path(sys.argv[1]) / f"split_{i}.json")) for i in range(3)]
pct = lambda x: f"{100 * x:.1f}%"
pct2 = lambda x: f"{100 * x:.2f}%"
money = lambda x: f"${x / 1e6:.1f}M"
f3 = lambda x: f"{x:.3f}"


def row(label, fn, fmt, truth=True):
    cells = []
    for arm in ("truth", "direct8", "cond9_tenure"):
        if arm == "truth" and not truth:
            cells.append("–")
            continue
        cells.append(" / ".join(fmt(fn(s, arm)) for s in d))
    print(f"| {label} | " + " | ".join(cells) + " |")


print(
    "splits:",
    [
        (
            s["holdout_families"],
            s["holdout_rows"],
            round(s["holdout_weight_millions"], 1),
        )
        for s in d
    ],
)
print("| Measure | SCF truth | Today | This PR |\n|---|---|---|---|")
tot = lambda s, a: (
    s["net_worth"][a]["total_trillions"] / s["net_worth"]["truth"]["total_trillions"]
)
print(
    "| Weighted total, ratio to truth | 1 | "
    + " / ".join(f"{tot(s, 'direct8'):.2f}" for s in d)
    + " | "
    + " / ".join(f"{tot(s, 'cond9_tenure'):.2f}" for s in d)
    + " |"
)
row("Share negative", lambda s, a: s["net_worth"][a]["share_negative"], pct)
row("Share above $10M", lambda s, a: s["net_worth"][a]["share_above_10m"], pct2)
row("p99", lambda s, a: s["net_worth"][a]["quantiles"]["p99"], money)
row("KS against truth", lambda s, a: s["net_worth"][a]["ks_vs_truth"], f3, truth=False)
row(
    "Wasserstein-1 on asinh, against truth",
    lambda s, a: s["net_worth"][a]["w1_asinh_vs_truth"],
    f3,
    truth=False,
)
row(
    "Age × income-quintile cells (30): weighted mean KS",
    lambda s, a: s["conditional_age_by_income_quintile"][a]["weighted_mean_ks"],
    f3,
    truth=False,
)
row(
    "Same cells: mean absolute asinh median error",
    lambda s, a: s["conditional_age_by_income_quintile"][a][
        "weighted_mean_abs_asinh_median_error"
    ],
    f3,
    truth=False,
)
lv = {
    "truth": "truth",
    "direct8": "today_assets9_plus_direct8",
    "cond9_tenure": "cond9_tenure",
}
row(
    "Liquid above net worth",
    lambda s, a: s["liquid_vs_net_worth"][lv[a]]["share_liquid_gt_nw"],
    pct,
)
row(
    "Liquid above net worth and net worth positive (share of all)",
    lambda s, a: s["liquid_vs_net_worth"][lv[a]]["share_liquid_gt_nw_and_nw_positive"],
    pct,
)
print("cells", [s["conditional_age_by_income_quintile"]["direct8"]["cells"] for s in d])
print("tenure before zeros", [s["tenure_gate_disagreement_before_zeros"] for s in d])
print("rank corr owners", [s["bank_home_rank_corr_owners"] for s in d])
print("liquid prefix identical", [s["liquid_prefix_identical_to_assets9"] for s in d])
print("n_estimators", [s["n_estimators"] for s in d], "lean", [s["lean"] for s in d])
