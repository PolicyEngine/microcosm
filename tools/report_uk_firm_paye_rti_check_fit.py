"""Fit report for UK firm tier 2 step 6a: national PAYE RTI check (pre-registered).

Builds cell A (step 1 on the paper targets, 3c's cell A arguments) with
``paybill_anchor_dir`` and ``paye_rti_check`` on thinned builds
(``UKFirmGenerationConfig.fast``) for each seed, checks it against 3c's saved
cell A and step 5's saved figures, and prints every condition and
report-only figure beside its pre-written value or range. The step "runs" if
every class R and P condition holds; there is no class T or S.

Usage::

    uv run python tools/report_uk_firm_paye_rti_check_fit.py --out DIR \\
        --saved-3c fit3c/results.pkl --saved-5 fit5/results.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    UKFirmGenerationConfig,
)
from microcosm.build.uk_runtime.firm_paybill_anchor import read_uk_firm_paybill_anchors
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    CONSUMPTION,
    FIXTURES,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    MixDoubleRules,
    _ashe_paybill,
    _table_15_tvd,
)

ANCHORS = FIXTURES / "firm_paybill_anchor_2024"
PUBLIC_SECTOR = FIXTURES / "firm_public_sector_2025"
BASE_COMMIT = "7d7170377"
UNCHANGED_PATHS = (
    "packages/microcosm-build/tests/fixtures",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
    ".github",
)
ONS_CENTRAL = 4_020_000.0
ONS_LOCAL = 1_977_000.0

# Section 6, class P.
P1_TOL = 1e-6
P2_TOL = 1e-9
P4_TOL = 1e-4
# Section 2 / 7.1: reproductions, (value, half a unit of the last printed digit).
REPRO: dict[str, dict[int, float]] = {
    "weighted_employment": {42: 25_308_038, 43: 25_351_911, 44: 25_396_201},
    "paybill_bn": {42: 1_015.824, 43: 1_020.387, 44: 1_023.029},
    "employees_over_rti": {42: 0.8317, 43: 0.8331, 44: 0.8346},
    "paybill_over_rti": {42: 0.8539, 43: 0.8578, 44: 0.8600},
    "paybill_over_d11": {42: 0.8736, 43: 0.8776, 44: 0.8798},
    "pay_ratio_over_head_ratio": {42: 1.0268, 43: 1.0296, 44: 1.0305},
    "in_frame_1_4_employment_k": {42: 21_761, 43: 21_795, 44: 21_979},
    "in_frame_5_6_employment_k": {42: 570.7, 43: 551.7, 44: 485.5},
    "in_frame_7_employment_k": {42: 1_249.5, 43: 1_261.3, 44: 1_175.4},
    "out_of_frame_employment_k": {42: 1_726.5, 43: 1_744.3, 44: 1_756.2},
    "in_frame_5_6_paybill_bn": {42: 20.13, 43: 19.73, 44: 17.62},
    "in_frame_7_paybill_bn": {42: 42.95, 43: 44.68, 44: 40.83},
    "in_frame_employment_over_rti": {42: 0.7749, 43: 0.7758, 44: 0.7769},
    "statuses_5_6_over_ons_public": {42: 0.095, 43: 0.092, 44: 0.081},
}
REPRO_HALF_UNIT = {
    "weighted_employment": 0.5,
    "paybill_bn": 0.0005,
    "employees_over_rti": 0.00005,
    "paybill_over_rti": 0.00005,
    "paybill_over_d11": 0.00005,
    "pay_ratio_over_head_ratio": 0.00005,
    "in_frame_1_4_employment_k": 0.5,
    "in_frame_5_6_employment_k": 0.05,
    "in_frame_7_employment_k": 0.05,
    "out_of_frame_employment_k": 0.05,
    "in_frame_5_6_paybill_bn": 0.005,
    "in_frame_7_paybill_bn": 0.005,
    "in_frame_employment_over_rti": 0.00005,
    "statuses_5_6_over_ons_public": 0.0005,
}
ASHE_REPRO = {42: 1.009, 43: 1.014, 44: 1.016}
ASHE_TOL = 0.002
# 7.2.
OUT_OF_FRAME_PAYBILL = (69e9, 77e9)
PRIVATE_PAYBILL = (874e9, 897e9)
PROPRIETORS = (0.45e6, 0.95e6)
LESS_PROPRIETORS_OVER_RTI = (0.800, 0.820)
STATUS_5_EMPLOYMENT = (0.33e6, 0.47e6)
STATUS_6_EMPLOYMENT = (0.11e6, 0.20e6)
# 7.3.
ALL_BAND_TOL = 0.005
PRIVATE_TOTAL_REPRO = 1.0150
PRIVATE_250_REPRO = {42: 1.117, 43: 1.120, 44: 1.134}
STATUS_5_7_TOTAL = (0.57, 0.60)
STATUS_5_7_250 = (0.61, 0.70)
# 7.4.
PRIVATE_BAND = {
    "0-4": (1.008, 1.018),
    "5-9": (0.98, 1.03),
    "10-19": (0.99, 1.03),
    "20-49": (1.01, 1.05),
    "50-99": (1.04, 1.09),
    "100-249": (1.06, 1.11),
}
GROUP_5_6_TOTAL = (0.35, 0.65)
GROUP_5_6_250 = (0.28, 0.57)
GROUP_7_TOTAL = (0.56, 0.64)
GROUP_7_250 = (0.77, 1.31)
# 7.5.
PUBLIC_CENTRAL = (0.08, 0.12)
PUBLIC_LOCAL = (0.06, 0.10)
WHAT_IF_EMPLOYEES = (1.010, 1.016)
WHAT_IF_PAYBILL_RTI = (1.005, 1.039)
WHAT_IF_ASHE = (1.19, 1.23)
WHAT_IF_CAVEAT = (
    "It is a net of offsetting errors (public overlap unknown, 0-4 band high, "
    "private 1000+ 6.6m short, out-of-frame rows in), not evidence that the "
    "frame covers the economy."
)


def _build(seed: int, work: Path) -> dict[str, Any]:
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_A",
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        paybill_anchor_dir=ANCHORS,
        paye_rti_check=True,
    )


def _solve_summary(built: dict) -> dict[str, Any]:
    firms = built["result"].firms
    weights = firms["firm_weight"].to_numpy(np.float64)
    fit = uk_firm_sut_input_ratio_fit(
        firms["annual_turnover_k"].to_numpy(np.float64),
        firms["annual_input_k"].to_numpy(np.float64),
        weights,
        uk_firm_sic_sections(firms["sic_code"]),
        read_uk_firm_sut_source(SUT),
    )
    head = fit.loc[~fit["section"].isin(UK_FIRM_SUT_ASSUMED_SECTIONS)]
    return {
        "validation": built["receipt"]["validation"],
        "p99": float(np.percentile(weights / firms["base_weight"], 99)),
        "headline_mae": float(np.average(head["abs_error"], weights=head["turnover"])),
        "table_15_tvd": _table_15_tvd(built["table"]),
    }


def _run_seed(seed: int, work: Path) -> dict[str, Any]:
    started = time.time()
    built = _build(seed, work)
    seconds = round(time.time() - started, 1)
    firms, table, receipt = built["result"].firms, built["table"], built["receipt"]
    weight = table["firm_weight"].to_numpy(np.float64)
    status = table["ons_legal_status"].to_numpy(np.int64)
    in_frame = table["in_frame"].to_numpy(bool)
    employment = table["firm_employees"].to_numpy(np.float64)
    diagnostics = pd.DataFrame(receipt["target_diagnostics"]).set_index("target_name")
    return {
        "seed": seed,
        "seconds": seconds,
        "firm_id": firms["firm_id"].to_numpy(),
        "base_weight": firms["base_weight"].to_numpy(np.float64),
        "weights": firms["firm_weight"].to_numpy(np.float64),
        "record": receipt["uk_firm_paye_rti_check"],
        "anchor": receipt["uk_firm_paybill_anchor"],
        "solve": _solve_summary(built),
        "section_paybill_bn": (
            pd.Series(weight * table["firm_paybill"].to_numpy(np.float64))
            .groupby(table["firm_sic_section"].to_numpy())
            .sum()
            / 1e9
        ).to_dict(),
        "band_targets": {
            band: {
                "estimate": float(
                    diagnostics.at[f"ons_firm_employment/{band}", "estimate"]
                ),
                "target": float(
                    diagnostics.at[f"ons_firm_employment/{band}", "target"]
                ),
            }
            for band in EMPLOYMENT_BANDS
        },
        "population_estimate": float(
            diagnostics.at["ons_firm_population/total", "estimate"]
        ),
        "largest_headcount": {
            str(code): float(employment[in_frame & (status == code)].max())
            if (in_frame & (status == code)).any()
            else 0.0
            for code in (5, 6)
        },
    }


# --- conditions -----------------------------------------------------------------


def _unchanged() -> tuple[bool, str]:
    try:
        diff = subprocess.run(
            ["git", "diff", "--stat", BASE_COMMIT, "--", *UNCHANGED_PATHS],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return False, f"git diff failed: {error}"
    return not diff, diff or f"no change against {BASE_COMMIT}"


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def _in(value: float | None, bounds: tuple[float, float]) -> bool:
    return value is not None and bounds[0] <= value <= bounds[1]


def _load(path: Path | None) -> list | None:
    if path is None or not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - this work's own saved results


def _derived(r: dict) -> dict[str, Any]:
    """Figures read from the new record and the receipt."""

    rec, national = r["record"], r["record"]["national"]
    groups, totals = national["groups"], national["totals"]
    counts = rec["firm_counts"]
    anchors = rec["anchors"]
    g56, g7 = groups["in_frame_statuses_5_6"], groups["in_frame_status_7"]
    s5, s6 = national["statuses_5_and_6"]["5"], national["statuses_5_and_6"]["6"]
    ashe = _ashe_paybill()
    # What-if: statuses 5 and 6 each scaled to their ONS headcount, paybill with them.
    added_heads = (ONS_CENTRAL - s5["weighted_employees"]) + (
        ONS_LOCAL - s6["weighted_employees"]
    )
    added_pay = sum(
        s["weighted_paybill_gbp"] * (target / s["weighted_employees"] - 1.0)
        for s, target in ((s5, ONS_CENTRAL), (s6, ONS_LOCAL))
        if s["weighted_employees"] > 0
    )
    framed_heads = sum(
        groups[g]["weighted_employees"]
        for g in ("in_frame_statuses_1_4", "in_frame_statuses_5_6", "in_frame_status_7")
    )
    return {
        "weighted_employment": totals["weighted_employees"],
        "paybill_bn": totals["weighted_paybill_gbp"] / 1e9,
        "employees_over_rti": totals["employees_over_paye_rti"],
        "paybill_over_rti": totals["paybill_over_paye_rti"],
        "paybill_over_d11": totals["paybill_over_ons_d11"],
        "pay_ratio_over_head_ratio": totals["paybill_over_paye_rti"]
        / totals["employees_over_paye_rti"],
        "in_frame_1_4_employment_k": groups["in_frame_statuses_1_4"][
            "weighted_employees"
        ]
        / 1e3,
        "in_frame_5_6_employment_k": g56["weighted_employees"] / 1e3,
        "in_frame_7_employment_k": g7["weighted_employees"] / 1e3,
        "out_of_frame_employment_k": groups["out_of_frame"]["weighted_employees"] / 1e3,
        "in_frame_5_6_paybill_bn": g56["weighted_paybill_gbp"] / 1e9,
        "in_frame_7_paybill_bn": g7["weighted_paybill_gbp"] / 1e9,
        "in_frame_employment_over_rti": framed_heads
        / anchors["paye_rti_payrolled_employees"],
        "statuses_5_6_over_ons_public": g56["weighted_employees"]
        / (ONS_CENTRAL + ONS_LOCAL),
        "paybill_ratio": totals["weighted_paybill_gbp"] / ashe,
        "private_firms_total": counts["1-4"]["total"]["model_firms"],
        "private_firms_250": counts["1-4"]["250+"]["model_firms"],
        "status_5_7_employment": g56["weighted_employees"] + g7["weighted_employees"],
        "out_of_frame_employment": groups["out_of_frame"]["weighted_employees"],
        "out_of_frame_paybill": groups["out_of_frame"]["weighted_paybill_gbp"],
        "private_paybill": groups["in_frame_statuses_1_4"]["weighted_paybill_gbp"],
        "proprietors": totals["weighted_employees"]
        - totals["weighted_employees_less_proprietors"],
        "less_proprietors_over_rti": totals["weighted_employees_less_proprietors"]
        / anchors["paye_rti_payrolled_employees"],
        "status_5_employment": s5["weighted_employees"],
        "status_6_employment": s6["weighted_employees"],
        "central_ratio": s5["weighted_employees"] / ONS_CENTRAL,
        "local_ratio": s6["weighted_employees"] / ONS_LOCAL,
        "what_if_employees_over_rti": (totals["weighted_employees"] + added_heads)
        / anchors["paye_rti_payrolled_employees"],
        "what_if_paybill_over_rti": (totals["weighted_paybill_gbp"] + added_pay)
        / anchors["paye_rti_aggregate_pay"],
        "what_if_paybill_over_ashe": (totals["weighted_paybill_gbp"] + added_pay)
        / ashe,
    }


def evaluate(results: list, saved_3c: list | None, saved_5: list | None) -> dict:
    unchanged, detail = _unchanged()
    conditions: list[tuple[str, str, int, Any, str, bool]] = []
    reports: list[tuple[str, int, Any, str, bool]] = []
    unexpected: list[str] = []
    for r in results:
        seed, d, rec = r["seed"], _derived(r), r["record"]
        counts = rec["firm_counts"]
        # R4 at fit size.
        groups = rec["national"]["groups"]
        r4 = all(
            _rel(sum(g[k] for g in groups.values()), rec["national"]["totals"][k])
            <= P2_TOL
            for k in ("weighted_employees", "weighted_paybill_gbp")
        ) and all(
            counts["unknown"][b]["model_firms"] == 0.0
            for b in (*EMPLOYMENT_BANDS, "total")
        )
        conditions.append(
            ("R", "R4 groups sum to totals; unknown is 0", seed, r4, "True", r4)
        )
        # P1.
        p1: Any = "saved 3c results not found"
        ok1 = False
        if saved_3c is not None:
            match = [s for s in saved_3c if s["seed"] == seed and s["cell"] == "A"]
            if match and np.array_equal(match[0]["firm_id"], r["firm_id"]):
                p1 = max(
                    float(
                        np.max(
                            np.abs(r[k] - match[0][k])
                            / np.maximum(np.abs(match[0][k]), 1e-12)
                        )
                    )
                    for k in ("base_weight", "weights")
                )
                ok1 = p1 <= P1_TOL
            elif match:
                p1 = "firm ids differ"
        conditions.append(
            ("P", "P1 weights equal saved cell A (≤ 1e-6)", seed, p1, "≤ 1e-6", ok1)
        )
        # P2 and P3.
        old = next((s for s in (saved_5 or []) if s["seed"] == seed), None)
        if old is None:
            conditions.append(
                (
                    "P",
                    "P2/P3 against step 5's saved figures",
                    seed,
                    "not found",
                    "",
                    False,
                )
            )
        else:
            a, h = old["A"], old["record"]["groups"]
            for name in (
                "weighted_employees",
                "paybill_ratio",
                "private_firms_total",
                "private_firms_250",
                "status_5_7_employment",
                "out_of_frame_employment",
            ):
                mine = (
                    d["weighted_employment"]
                    if name == "weighted_employees"
                    else d[name]
                )
                rel = _rel(mine, a[name])
                conditions.append(
                    ("P", f"P2 {name} = step 5's A", seed, rel, "≤ 1e-9", rel <= P2_TOL)
                )
            sections = set(a["section_paybill_bn"]) | set(r["section_paybill_bn"])
            rel = max(
                _rel(
                    r["section_paybill_bn"].get(k, 0.0),
                    a["section_paybill_bn"].get(k, 0.0),
                )
                for k in sections
            )
            conditions.append(
                (
                    "P",
                    "P2 section_paybill_bn = step 5's A",
                    seed,
                    rel,
                    "≤ 1e-9",
                    rel <= P2_TOL,
                )
            )
            for mine_key, h_key in (
                ("in_frame_statuses_5_6", "in_frame_statuses_5_6"),
                ("in_frame_status_7", "in_frame_status_7"),
            ):
                rel = max(
                    _rel(
                        groups[mine_key]["weighted_employees"],
                        h[h_key]["weighted_employees"],
                    ),
                    _rel(
                        groups[mine_key]["weighted_paybill_gbp"],
                        h[h_key]["weighted_paybill_gbp"],
                    ),
                )
                conditions.append(
                    (
                        "P",
                        f"P2 {mine_key} = step 5's H group",
                        seed,
                        rel,
                        "≤ 1e-9",
                        rel <= P2_TOL,
                    )
                )
            s_old, s_new = old["solve"], r["solve"]
            p3 = (
                s_old["validation"] == s_new["validation"]
                and s_old["p99"] == s_new["p99"]
                and s_old["headline_mae"] == s_new["headline_mae"]
                and s_old["table_15_tvd"] == s_new["table_15_tvd"]
            )
            conditions.append(
                ("P", "P3 validation, p99, MAE, Table 15 equal", seed, p3, "True", p3)
            )
        # P4.
        rel = max(
            _rel(counts["all"][b]["model_firms"], r["band_targets"][b]["estimate"])
            for b in EMPLOYMENT_BANDS
        )
        rel = max(
            rel, _rel(counts["all"]["total"]["model_firms"], r["population_estimate"])
        )
        conditions.append(
            (
                "P",
                "P4 'all' counts = solve estimates",
                seed,
                rel,
                "≤ 1e-4",
                rel <= P4_TOL,
            )
        )

        # 7.1.
        for key, values in REPRO.items():
            ok = abs(d[key] - values[seed]) <= REPRO_HALF_UNIT[key] + 1e-12
            reports.append(
                (f"7.1 {key} (reproduction)", seed, d[key], f"{values[seed]}", ok)
            )
            if not ok:
                unexpected.append(
                    f"seed {seed}: 7.1 {key} {d[key]} against {values[seed]}"
                )
        ok = abs(d["paybill_ratio"] - ASHE_REPRO[seed]) <= ASHE_TOL
        reports.append(
            (
                "7.1 paybill ÷ ASHE (reproduction)",
                seed,
                d["paybill_ratio"],
                f"{ASHE_REPRO[seed]} ± 0.002",
                ok,
            )
        )
        # 7.2.
        for name, key, bounds, label, flag in (
            (
                "7.2 out-of-frame paybill (£)",
                "out_of_frame_paybill",
                OUT_OF_FRAME_PAYBILL,
                "£69bn–£77bn",
                True,
            ),
            (
                "7.2 in-frame 1-4 paybill (£)",
                "private_paybill",
                PRIVATE_PAYBILL,
                "£874bn–£897bn",
                False,
            ),
            (
                "7.2 assumed working proprietors",
                "proprietors",
                PROPRIETORS,
                "0.45m–0.95m",
                True,
            ),
            (
                "7.2 employment less proprietors ÷ RTI",
                "less_proprietors_over_rti",
                LESS_PROPRIETORS_OVER_RTI,
                "0.800–0.820",
                False,
            ),
            (
                "7.2 status 5 employment",
                "status_5_employment",
                STATUS_5_EMPLOYMENT,
                "0.33m–0.47m",
                False,
            ),
            (
                "7.2 status 6 employment",
                "status_6_employment",
                STATUS_6_EMPLOYMENT,
                "0.11m–0.20m",
                False,
            ),
        ):
            ok = _in(d[key], bounds)
            reports.append((name, seed, d[key], label, ok))
            if flag and not ok:
                unexpected.append(f"seed {seed}: {name} {d[key]:,.0f} outside {label}")
        # 7.3.
        for band in (*EMPLOYMENT_BANDS,):
            rel = _rel(
                counts["all"][band]["model_firms"], r["band_targets"][band]["target"]
            )
            ok = rel <= ALL_BAND_TOL
            reports.append(
                (
                    f"7.3 'all' {band} vs solve target (rel. gap)",
                    seed,
                    rel,
                    "≤ 0.005",
                    ok,
                )
            )
            if not ok:
                unexpected.append(
                    f"seed {seed}: 'all' {band} {rel:.4f} from the solve target"
                )
        private_total = counts["1-4"]["total"]["ratio"]
        ok = abs(private_total - PRIVATE_TOTAL_REPRO) <= 0.00005
        reports.append(
            ("7.3 1-4 total ÷ ONS (reproduction)", seed, private_total, "1.0150", ok)
        )
        if not ok:
            unexpected.append(
                f"seed {seed}: 1-4 total {private_total:.5f} against 1.0150"
            )
        private_250 = counts["1-4"]["250+"]["ratio"]
        ok = abs(private_250 - PRIVATE_250_REPRO[seed]) <= 0.0005
        reports.append(
            (
                "7.3 1-4 250+ ÷ ONS (reproduction)",
                seed,
                private_250,
                f"{PRIVATE_250_REPRO[seed]}",
                ok,
            )
        )
        if not ok:
            unexpected.append(
                f"seed {seed}: 1-4 250+ {private_250:.4f} against {PRIVATE_250_REPRO[seed]}"
            )
        for label, band, bounds, text in (
            (
                "7.3 statuses 5-7 total ÷ ONS 96,470",
                "total",
                STATUS_5_7_TOTAL,
                "0.57–0.60",
            ),
            ("7.3 statuses 5-7 250+ ÷ ONS 3,045", "250+", STATUS_5_7_250, "0.61–0.70"),
        ):
            model = (
                counts["5-6"][band]["model_firms"] + counts["7"][band]["model_firms"]
            )
            ons = counts["5-6"][band]["ons_firms"] + counts["7"][band]["ons_firms"]
            ratio = model / ons
            ok = _in(ratio, bounds)
            reports.append((label, seed, ratio, text, ok))
            if not ok:
                unexpected.append(f"seed {seed}: {label} {ratio:.3f} outside {text}")
        # 7.4.
        for band, bounds in PRIVATE_BAND.items():
            ratio = counts["1-4"][band]["ratio"]
            reports.append(
                (
                    f"7.4 1-4 {band} ÷ ONS",
                    seed,
                    ratio,
                    f"{bounds[0]}–{bounds[1]}",
                    _in(ratio, bounds),
                )
            )
        for label, group, band, bounds in (
            ("7.4 5-6 total ÷ ONS 12,470", "5-6", "total", GROUP_5_6_TOTAL),
            ("7.4 5-6 250+ ÷ ONS 1,940", "5-6", "250+", GROUP_5_6_250),
            ("7.4 7 total ÷ ONS 84,000", "7", "total", GROUP_7_TOTAL),
            ("7.4 7 250+ ÷ ONS 1,105", "7", "250+", GROUP_7_250),
        ):
            ratio = counts[group][band]["ratio"]
            reports.append(
                (label, seed, ratio, f"{bounds[0]}–{bounds[1]}", _in(ratio, bounds))
            )
        # 7.5.
        for label, key, bounds in (
            (
                "7.5 status 5 ÷ ONS central government 4,020k",
                "central_ratio",
                PUBLIC_CENTRAL,
            ),
            ("7.5 status 6 ÷ ONS local government 1,977k", "local_ratio", PUBLIC_LOCAL),
            (
                "7.5 what-if employees ÷ RTI",
                "what_if_employees_over_rti",
                WHAT_IF_EMPLOYEES,
            ),
            (
                "7.5 what-if paybill ÷ RTI",
                "what_if_paybill_over_rti",
                WHAT_IF_PAYBILL_RTI,
            ),
            ("7.5 what-if paybill ÷ ASHE", "what_if_paybill_over_ashe", WHAT_IF_ASHE),
        ):
            reports.append(
                (label, seed, d[key], f"{bounds[0]}–{bounds[1]}", _in(d[key], bounds))
            )
    r_conditions = {
        "R5 fixtures, paper-parity file and CI config unchanged": unchanged,
        "R5 anchor and Table 12 pins in every receipt": all(
            r["record"]["files_sha256"]
            == {
                "paybill_anchors.csv": "f98bc92ae7babc0ada9473f313debc62b1296a8a1e982c7ff8f5eb5dd96539a7",
                "ons_legal_status_employment.csv": "26b7e18afa1965eb92a5907d4c119da0de9aa2d4d800bdf329842933cbddb816",
            }
            for r in results
        ),
    }
    if not all(r_conditions.values()) or not all(c[5] for c in conditions):
        unexpected.insert(0, "a class R or P condition missed")
    return {
        "r_conditions": r_conditions,
        "unchanged_detail": detail,
        "conditions": conditions,
        "reports": reports,
        "unexpected": unexpected,
    }  # fmt: skip


# --- render ------------------------------------------------------------------------


def _f(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, float, np.floating)):
        if abs(value) >= 1e5:
            return f"{value:,.0f}"
        if abs(value) < 1e-3 and value != 0:
            return f"{value:.2e}"
        return f"{value:.4f}"
    return str(value)


def render(results: list, verdict: dict) -> str:
    seeds = [r["seed"] for r in results]
    out = [
        "# UK firm tier 2 step 6a: national PAYE RTI check (fit report)",
        "",
        "Cell A = step 1 on the paper targets (3c's cell A arguments) with "
        "`--paybill-anchor-dir` and `--paye-rti-check`. Fast thinned builds "
        "(window 0.30, tails 0.05, 1,000 epochs), seeds "
        + ", ".join(map(str, seeds))
        + ". Build seconds: "
        + ", ".join(str(r["seconds"]) for r in results)
        + ".",
        "",
        "Not a held-out test: the national figures were computable from saved "
        "cell A before this step. No ratio is a coverage rate.",
        "",
        "## Class R and P",
        "",
        "| Condition | Result |",
        "|---|---|",
    ]
    for name, ok in verdict["r_conditions"].items():
        extra = f" ({verdict['unchanged_detail']})" if "unchanged" in name else ""
        out.append(f"| {name} | {'held' if ok else '**failed**'}{extra} |")
    out.append(
        "| R1–R4, R6 at test size | test_uk_firm_paye_rti_check.py (default and "
        "anchors-only never enter; errors; nothing else moves; identities; band "
        "column) |"
    )
    out += [
        "",
        "| Class | Condition | Seed | Value | Expected | Result |",
        "|---|---|---|---|---|---|",
    ]
    for cls, name, seed, value, expected, ok in verdict["conditions"]:
        out.append(
            f"| {cls} | {name} | {seed} | {_f(value)} | {expected} | {'held' if ok else '**missed**'} |"
        )
    runs = all(verdict["r_conditions"].values()) and all(
        c[5] for c in verdict["conditions"]
    )
    out += [
        "",
        f"**Step 6a {'runs' if runs else 'does not run yet: a class R or P condition missed'}.**",
        "",
    ]

    # National groups, both readings.
    out += [
        "## National: four groups (weighted; seeds " + " / ".join(map(str, seeds)) + ")",
        "",
        "| Group | Firms | Headcount (k) | Less proprietors (k) | Paybill £bn | Head share of RTI | Pay share of RTI | Pay share of D.11 |",
        "|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    first = results[0]["record"]["national"]["groups"]
    for group in first:
        rows = [r["record"]["national"]["groups"][group] for r in results]
        out.append(
            f"| {group} | "
            + " / ".join(f"{x['weighted_firms']:,.0f}" for x in rows)
            + " | "
            + " / ".join(f"{x['weighted_employees'] / 1e3:,.0f}" for x in rows)
            + " | "
            + " / ".join(
                f"{x['weighted_employees_less_proprietors'] / 1e3:,.0f}" for x in rows
            )
            + " | "
            + " / ".join(f"{x['weighted_paybill_gbp'] / 1e9:,.1f}" for x in rows)
            + " | "
            + " / ".join(f"{x['employees_share_of_paye_rti']:.4f}" for x in rows)
            + " | "
            + " / ".join(f"{x['paybill_share_of_paye_rti']:.4f}" for x in rows)
            + " | "
            + " / ".join(f"{x['paybill_share_of_ons_d11']:.4f}" for x in rows)
            + " |"
        )
    for label, key in (("Whole table", "totals"), ("In-frame only", "in_frame_only")):
        rows = [r["record"]["national"][key] for r in results]
        out.append(
            f"| **{label}** | | | | | "
            + " / ".join(f"{x['employees_over_paye_rti']:.4f}" for x in rows)
            + " | "
            + " / ".join(f"{x['paybill_over_paye_rti']:.4f}" for x in rows)
            + " | "
            + " / ".join(f"{x['paybill_over_ons_d11']:.4f}" for x in rows)
            + " |"
        )
    out += ["", "Mean pay per head by group (£k): "]
    for group in first:
        out[-1] += (
            f"{group} "
            + " / ".join(
                f"{r['record']['national']['groups'][group]['weighted_paybill_gbp'] / max(r['record']['national']['groups'][group]['weighted_employees'], 1.0) / 1e3:.1f}"
                for r in results
            )
            + "; "
        )
    out += [
        "",
        "Statuses 5 and 6 apart (employment k / paybill £bn): "
        + "; ".join(
            f"status {code} "
            + " / ".join(
                f"{r['record']['national']['statuses_5_and_6'][code]['weighted_employees'] / 1e3:,.1f}"
                f" ({r['record']['national']['statuses_5_and_6'][code]['weighted_paybill_gbp'] / 1e9:.2f})"
                for r in results
            )
            for code in ("5", "6")
        )
        + ". Largest single headcount, status 5 / 6: "
        + "; ".join(f"{r['largest_headcount']['5']:,.0f} / {r['largest_headcount']['6']:,.0f}" for r in results)
        + ".",
        "",
        "## Firm counts: in-frame, final weights, ONS employment band × legal status group",
        "",
        "Against ONS UK Business 2025 Table 12 summed over industry groups; 'all' also against the solve's target.",
        "",
        "| Group | " + " | ".join(EMPLOYMENT_BANDS) + " | Total |",
        "|---|" + "---|" * (len(EMPLOYMENT_BANDS) + 1),
    ]  # fmt: skip
    for group in results[0]["record"]["firm_counts"]:
        cells = []
        for band in (*EMPLOYMENT_BANDS, "total"):
            xs = [r["record"]["firm_counts"][group][band] for r in results]
            ons = xs[0]["ons_firms"]
            ratios = " / ".join(
                "–" if x["ratio"] is None else f"{x['ratio']:.3f}" for x in xs
            )
            cells.append(f"{ons:,.0f}: {ratios}")
        out.append(f"| {group} | " + " | ".join(cells) + " |")
    out.append(
        "| solve target | "
        + " | ".join(
            f"{results[0]['band_targets'][b]['target']:,.0f}" for b in EMPLOYMENT_BANDS
        )
        + " | |"
    )
    out += [
        "",
        "Each cell: ONS count: model ÷ ONS for each seed. The solve pins 'all' "
        "in each band; legal status is drawn after the solve, so the 1-4 excess "
        "and the 5-7 shortfall are the same firms (derived, not a finding).",
        "",
        "## Report-only figures (values and ranges written before the build)",
        "",
        "| Figure | Seed | Value | Pre-written | In range |",
        "|---|---|---|---|---|",
    ]
    for name, seed, value, bounds, ok in verdict["reports"]:
        out.append(
            f"| {name} | {seed} | {_f(value)} | {bounds} | {'yes' if ok else '**no**'} |"
        )
    out += ["", f"The what-if (7.5) is arithmetic, not a build. {WHAT_IF_CAVEAT}", ""]
    misses = [x for x in verdict["reports"] if not x[4]]
    out += ["## Surprises (outside their pre-written values or ranges)", ""]
    out += [f"- {n}, seed {s}: {_f(v)} against {b}" for n, s, v, b, _ in misses] or [
        "None."
    ]
    out += ["", "## Unexpected (section 8)", ""]
    out += [f"- {u}" for u in verdict["unexpected"]] or [
        "None of the section 8 triggers fired."
    ]
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--saved-3c", type=Path, default=None)
    parser.add_argument("--saved-5", type=Path, default=None)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    read_uk_firm_paybill_anchors(ANCHORS)  # fail fast on a bad fixture
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - this tool's own output
    else:
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in args.seeds:
                result = _run_seed(seed, Path(tmp))
                print(f"seed {seed}: {result['seconds']} s", file=sys.stderr)
                results.append(result)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump(results, handle)
    verdict = evaluate(results, _load(args.saved_3c), _load(args.saved_5))
    (args.out / "paye_rti_check_fit_report.md").write_text(
        render(results, verdict), encoding="utf-8"
    )
    with (args.out / "paye_rti_check_records.json").open("w") as handle:
        json.dump({r["seed"]: r["record"] for r in results}, handle, indent=1)
    print(f"Wrote {args.out / 'paye_rti_check_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
