"""Fit report for UK firm tier 2 step T2: tax totals record and rule doubles (pre-registered).

Builds the 23 November reference flags plus step 1, thinned
(``UKFirmGenerationConfig.fast``, seeds 42-44, the VAT double at the solve),
twice per seed: ``ref`` and ``step`` (``ref`` plus ``tax_totals_dir``). Both
are kept for the policyengine-uk check. It evaluates every class P condition
that needs no policyengine-uk output and prints every report-only figure
beside its pre-written range. ``--peuk-check`` (after hand-off H2) reads each
``step/check/`` folder and evaluates P5 (layer 3). The step "runs" if every
class R and P condition holds; there is no class T or S.

Usage::

    uv run python tools/report_uk_firm_tax_totals_fit.py \\
        --builds fitT2/builds --out fitT2 --saved-6b-builds fit6b/builds \\
        [--render-only] [--peuk-check] [--thin-b <thin_B dir>]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles
from microcosm.build.uk_runtime.firm_tax_totals import (
    UK_FIRM_TAX_TOTALS_BASES,
    read_uk_firm_tax_total_bases,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    BPE,
    CONSUMPTION,
    FIXTURES,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    MixDoubleRules,
)

TAX_TOTALS = FIXTURES / "firm_tax_totals_2024_25"
REFERENCE_DIRS = {
    "paybill_dir": PAYBILL,
    "public_sector_dir": FIXTURES / "firm_public_sector_2025",
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "pay_distribution_dir": FIXTURES / "firm_pay_distribution_2024",
    "bpe_dir": BPE,
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
    "employment_allowance_takeup_dir": FIXTURES
    / "firm_employment_allowance_takeup_2024_25",
    "consumption_dir": CONSUMPTION,
    "paybill_anchor_dir": FIXTURES / "firm_paybill_anchor_2024",
    "sut_industry_dir": SUT,
}
BASE_COMMIT = "e1a5d6ea3"
UNCHANGED_PATHS = (
    "packages/microcosm-build/tests/fixtures/uk/firm_2024_25",
    "packages/microcosm-build/tests/fixtures/uk/firm_tax_receipts_2024_25.csv",
    "packages/microcosm-build/tests/fixtures/uk/firm_ct_2024",
    "packages/microcosm-build/tests/fixtures/uk/firm_employment_allowance_2024_25",
    "packages/microcosm-build/tests/fixtures/uk/firm_empty_property_2024_25",
    "packages/microcosm-build/tests/fixtures/uk/firm_paybill_anchor_2024",
    "packages/microcosm-build/tests/fixtures/uk/policyengine_uk_firm_inputs.json",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_profit.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_employment_allowance_takeup.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_policyengine_uk_rules.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_rules.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_table.py",
    ".github",
)
NEW_KEYS = ("uk_firm_tax_totals", "inputs.tax_totals")
SEEDS = (42, 43, 44)

# Section 2: cell A, full precision (P2).
CELL_A = {
    42: (2.4108450248714335, 9.379208835184228, 154202.71647499446, 2946025.1513615623),
    43: (2.431013913618428, 9.786668280540722, 151812.97162579096, 2945974.142251104),
    44: (2.446069432479062, 10.212437065664979, 151323.31605225758, 2946078.8698033094),
}
CELL_A_ROWS = {42: 626_283, 43: 625_790, 44: 626_626}

P1_TOL = 1e-6
P2_TOL = 1e-9
R4_TOL = 1e-6
P5_TOL = 1e-4

# Section 8: seed 42 against thin_B (real pe-uk rules). (thin_B value, half-width)
THIN_B_RANGES = {
    "firm_vat": (183.822e9, 0.010),
    "firm_employer_ni": (101.757e9, 0.010),
    "employment_allowance": (5.920e9, 0.010),
    "employment_allowance_claimants": (1_214_768, 0.005),
    "apprenticeship_levy": (2.313e9, 0.020),
    "corporation_tax": (87.277e9, 0.005),
    "firm_business_rates": (31.418e9, 0.010),
    "rates_gross": (36.472e9, 0.003),
    "bank_surcharge": (0.0, 0.0),
    "firm_paybill": (1_003.284e9, 0.010),
}
# Every seed, model / official on the compare basis.
RATIO_RANGES = {
    ("firm_vat", "hmrc_net_liability_all_bands"): (1.02, 1.06),
    ("firm_vat", "hmrc_net_liability_six_target_bands"): (0.985, 1.015),
    ("firm_employer_ni", "cash_nic1_employer_including_class_1a"): (0.84, 0.91),
    ("apprenticeship_levy", "cash"): (0.50, 0.63),
    ("employment_allowance", "hmrc_cost"): (1.74, 1.85),
    ("employment_allowance_claimants", "hmrc_claimants"): (0.985, 1.000),
    ("corporation_tax", "hmrc_liabilities_fy"): (0.98, 1.00),
    ("firm_business_rates", "nndr_net_collectable_england"): (1.14, 1.20),
    ("firm_business_rates", "nndr3_gross_rates_payable"): (1.02, 1.04),
    ("firm_paybill", "paye_rti_aggregate_pay"): (0.82, 0.87),
}
NIC_RATE_RANGE = (0.106, 0.109)


def _config(seed: int, rules: MixDoubleRules) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )


def _build(seed: int, out: Path, with_totals: bool) -> dict[str, Any]:
    rules = MixDoubleRules()
    extra = {"tax_totals_dir": TAX_TOTALS} if with_totals else {}
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=out,
        rules=rules,
        config=_config(seed, rules),
        employment_allowance=True,
        bpe_mid_headcount=True,
        out_of_frame_no_employees=True,
        sut_input_ratio=True,
        **REFERENCE_DIRS,
        **extra,
    )


def _run_seed(seed: int, builds: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"seed": seed}
    for name, with_totals in (("ref", False), ("step", True)):
        directory = builds / f"seed{seed}" / name
        started = time.time()
        try:
            built = _build(seed, directory, with_totals)
        except ValueError as error:  # P6: a refusal is reported, not raised
            out[name] = {"error": str(error)}
            print(f"seed {seed} {name}: refused: {error}", file=sys.stderr)
            continue
        seconds = round(time.time() - started, 1)
        out[name] = {"seconds": seconds, "receipt": built["receipt"]}
        print(f"seed {seed} {name}: {seconds} s", file=sys.stderr)
    return out


# --- conditions -----------------------------------------------------------------


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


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


def _p1(seed: int, builds: Path, saved_6b: Path | None) -> tuple[bool | None, str]:
    if saved_6b is None:
        return None, "fit6b builds not given (fallback: P2 alone)"
    path = saved_6b / f"seed{seed}" / "ref" / "uk_firms.parquet"
    if not path.exists():
        return None, f"{path} is gone (fallback: P2 alone)"
    cell_a = pd.read_parquet(path, columns=["firm_id", "base_weight", "firm_weight"])
    worst = 0.0
    notes = []
    for name in ("ref", "step"):
        table = pd.read_parquet(
            builds / f"seed{seed}" / name / "uk_firms.parquet",
            columns=["firm_id", "base_weight", "firm_weight"],
        )
        if not np.array_equal(
            table["firm_id"].to_numpy(), cell_a["firm_id"].to_numpy()
        ):
            return False, f"{name}: firm_id differs from cell A"
        for column in ("base_weight", "firm_weight"):
            a = table[column].to_numpy(np.float64)
            b = cell_a[column].to_numpy(np.float64)
            rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
            worst = max(worst, rel)
            notes.append(f"{name}.{column} max rel {rel:.3g}")
    return worst <= P1_TOL, "; ".join(notes)


def _p2(seed: int, record: dict) -> tuple[bool, str]:
    p99, mx, kish, total = CELL_A[seed]
    w = record["weights"]
    got = {
        "rows": (w["rows"], CELL_A_ROWS[seed]),
        "p99": (w["p99_final_over_base"], p99),
        "max": (w["max_final_over_base"], mx),
        "kish": (w["kish_effective_sample_size"], kish),
        "sum": (w["sum_of_weights"], total),
    }
    bad = {k: v for k, v in got.items() if _rel(float(v[0]), float(v[1])) > P2_TOL}
    text = ", ".join(f"{k} {v[0]!r} vs {v[1]!r}" for k, v in got.items())
    return not bad, text


def _p3(seed: int, builds: Path, run: dict) -> tuple[bool, str]:
    ref = pd.read_parquet(builds / f"seed{seed}" / "ref" / "uk_firms.parquet")
    step = pd.read_parquet(builds / f"seed{seed}" / "step" / "uk_firms.parquet")
    try:
        pd.testing.assert_frame_equal(ref, step, check_exact=True)
        table_ok, note = True, "parquet equal column by column"
    except AssertionError as error:
        table_ok, note = False, f"parquet differs: {str(error)[:200]}"
    stripped = copy.deepcopy(run["step"]["receipt"])
    stripped.pop("uk_firm_tax_totals", None)
    stripped["inputs"].pop("tax_totals", None)
    receipt_ok = stripped == run["ref"]["receipt"]
    return (
        table_ok and receipt_ok,
        f"{note}; receipts differ only in {NEW_KEYS}: {receipt_ok}",
    )


def _p4(seed: int, builds: Path, record: dict) -> tuple[bool, list[str]]:
    """R4's identities at fit size."""
    table = pd.read_parquet(builds / f"seed{seed}" / "step" / "uk_firms.parquet")
    taxes = uk_firm_tax_doubles(table)
    w = table["firm_weight"].to_numpy(np.float64)
    notes, ok = [], True

    def check(label: str, a: np.ndarray, b: np.ndarray) -> None:
        nonlocal ok
        a = np.asarray(a, np.float64)
        b = np.asarray(b, np.float64)
        diff = np.abs(a - b)
        bad = diff > np.maximum(R4_TOL * np.abs(b), 0.01)
        ok &= not bad.any()
        notes.append(
            f"{label}: {int(bad.sum())} rows outside (max diff {diff.max():.3g})"
        )

    check(
        "NIC = before EA - EA",
        taxes["firm_employer_ni"],
        taxes["firm_employer_ni_before_allowance"] - taxes["employment_allowance"],
    )
    check(
        "rates net = max(gross - reliefs, 0)",
        taxes["firm_business_rates"],
        np.maximum(
            taxes["firm_gross_business_rates"] - taxes["firm_business_rates_reliefs"], 0
        ),
    )
    check(
        "reliefs = SBRR + charitable + RHL",
        taxes["firm_business_rates_reliefs"],
        taxes["firm_small_business_rate_relief"]
        + taxes["firm_charitable_rate_relief"]
        + taxes["firm_retail_hospitality_leisure_rate_relief"],
    )
    check(
        "CT = max(before - credit, 0)",
        taxes["corporation_tax"],
        np.maximum(
            taxes["corporation_tax_before_credits"]
            - taxes["firm_rd_expenditure_credit"],
            0,
        ),
    )
    # Totals equal the doubles summed here; sections sum to the totals.
    for key, entry in record["totals"].items():
        if key in taxes and entry["value"] is not None:
            value = float((np.asarray(taxes[key], np.float64) * w).sum())
            if _rel(entry["value"], value) > R4_TOL and abs(entry["value"] - value) > 1:
                ok = False
                notes.append(f"total {key} {entry['value']} vs {value}")
    for key in (
        "firm_vat",
        "firm_employer_ni",
        "corporation_tax",
        "firm_business_rates",
    ):
        summed = sum(s[key] for s in record["by_section"].values())
        total = record["totals"][key]["value"]
        if total is not None and abs(summed - total) > max(R4_TOL * abs(total), 1):
            ok = False
            notes.append(f"sections of {key} sum to {summed}, total {total}")
    for total, entries in record["against_official"].items():
        for e in entries:
            if (
                e["ratio"] is not None
                and _rel(e["ratio"], e["model"] / e["official"]) > 1e-12
            ):
                ok = False
                notes.append(f"ratio {total}/{e['basis']} is not model / official")
    ratio = w / table["base_weight"].to_numpy(np.float64)
    kish = w.sum() ** 2 / np.square(w).sum()
    if _rel(record["weights"]["kish_effective_sample_size"], kish) > 1e-12:
        ok = False
        notes.append("Kish does not recompute")
    if (
        _rel(record["weights"]["p99_final_over_base"], float(np.percentile(ratio, 99)))
        > 1e-12
    ):
        ok = False
        notes.append("p99 does not recompute")
    return ok, notes


def _compare_value(record: dict, total: str, basis: str) -> dict | None:
    for e in record["against_official"].get(total, []):
        if e["basis"] == basis:
            return e
    return None


def evaluate(results: list, builds: Path, saved_6b: Path | None) -> dict:
    unchanged = _unchanged()
    seeds = []
    for run in results:
        seed = run["seed"]
        entry: dict[str, Any] = {"seed": seed}
        refused = [n for n in ("ref", "step") if "error" in run.get(n, {})]
        entry["P6"] = (
            not refused,
            "; ".join(run[n]["error"] for n in refused) or "no refusal",
        )
        if refused:
            seeds.append(entry)
            continue
        record = run["step"]["receipt"]["uk_firm_tax_totals"]
        entry["P1"] = _p1(seed, builds, saved_6b)
        entry["P2"] = _p2(seed, record)
        entry["P3"] = _p3(seed, builds, run)
        entry["P4"] = _p4(seed, builds, record)
        ratios = {}
        for key, bounds in RATIO_RANGES.items():
            e = _compare_value(record, *key)
            value = None if e is None else e["ratio"]
            ratios["/".join(key)] = (
                value,
                bounds,
                value is not None and bounds[0] <= value <= bounds[1],
            )
        nic = record["components"]["nic"]["implied_rate_on_paybill"]
        ratios["nic_before_ea/paybill"] = (
            nic,
            NIC_RATE_RANGE,
            NIC_RATE_RANGE[0] <= nic <= NIC_RATE_RANGE[1],
        )
        bank = record["totals"]["bank_surcharge"]["value"]
        ratios["bank_surcharge"] = (bank, (0.0, 0.0), bank == 0.0)
        rhl = record["components"]["rates"]["retail_hospitality_leisure_rate_relief"]
        ratios["rhl_relief"] = (rhl, (0.0, 0.0), rhl == 0.0)
        entry["ratios"] = ratios
        if seed == 42:
            figures = {k: v["value"] for k, v in record["totals"].items()}
            figures["rates_gross"] = record["components"]["rates"]["gross"]
            vs = {}
            for key, (centre, half) in THIN_B_RANGES.items():
                value = figures.get(key)
                inside = (
                    value == centre
                    if half == 0
                    else value is not None and abs(value / centre - 1) <= half
                )
                vs[key] = (value, centre, half, inside)
            entry["vs_thin_b"] = vs
        entry["seconds"] = [run["ref"]["seconds"], run["step"]["seconds"]]
        seeds.append(entry)
    conditions_hold = (
        unchanged[0]
        and all(
            s["P6"][0]
            and s.get("P1", (None,))[0] is not False
            and s["P2"][0]
            and s["P3"][0]
            and s["P4"][0]
            for s in seeds
            if "P2" in s
        )
        and all(s["P6"][0] for s in seeds)
    )
    return {
        "unchanged": unchanged,
        "seeds": seeds,
        "conditions_hold_before_p5": conditions_hold,
    }


# --- layer 3 (after hand-off H2) ---------------------------------------------------


def _close(model: float, peuk: float, floor: float) -> tuple[bool, float]:
    diff = abs(model - peuk)
    tol = max(P5_TOL * abs(peuk), floor if peuk == 0 else 0.0)
    return diff <= tol or (peuk == 0 and diff <= floor), (
        diff / abs(peuk) if peuk else diff
    )


def peuk_check(results: list, builds: Path) -> dict:
    out = {}
    for run in results:
        seed = run["seed"]
        check = builds / f"seed{seed}" / "step" / "check"
        if not check.exists():
            out[seed] = {"missing": str(check)}
            continue
        record = run["step"]["receipt"]["uk_firm_tax_totals"]
        baseline = json.loads((check / "results.json").read_text())["baseline"]
        diag = json.loads((check / "diag_taxes.json").read_text())
        sections = pd.read_csv(check / "baseline_by_section.csv").set_index("section")
        rows = []
        for key, entry in record["totals"].items():
            if key not in baseline:  # a pre-registered total the check lacks
                rows.append(("total", key, entry["value"], None, math.inf, False))
                continue
            if entry["value"] is None:
                continue
            floor = (
                0.01
                if key in ("employment_allowance_claimants", "firms_weighted")
                else 1.0
            )
            ok, rel = _close(entry["value"], float(baseline[key]), floor)
            rows.append(("total", key, entry["value"], float(baseline[key]), rel, ok))
        mapping = {
            "w": "firms",
            "ct_w": "corporation_tax",
            "ct_payer_w": "ct_payers",
            "vat_w": "firm_vat",
            "ni_w": "firm_employer_ni",
        }
        for section, srow in sections.iterrows():
            mine = record["by_section"].get(str(section))
            for col, key in mapping.items():
                model = None if mine is None else mine[key]
                if model is None:
                    rows.append(
                        (
                            "section",
                            f"{section}.{key}",
                            None,
                            float(srow[col]),
                            math.inf,
                            False,
                        )
                    )
                    continue
                floor = 0.01 if key in ("firms", "ct_payers") else 1_000.0
                ok, rel = _close(model, float(srow[col]), floor)
                rows.append(
                    ("section", f"{section}.{key}", model, float(srow[col]), rel, ok)
                )
        components = record["components"]
        pairs = {
            ("nic", "earnings_above_st"): ("nic", "earnings_above_st"),
            ("nic", "ni_before_allowance"): ("nic", "ni_before_allowance"),
            ("ea", "cost"): ("ea", "cost"),
            ("ea", "claimants"): ("ea", "claimants"),
            ("ea", "eligible"): ("ea", "eligible"),
            ("ea", "claimants_at_full_5000"): ("ea", "claimants_at_full_5000"),
            ("levy", "total"): ("levy", "total"),
            ("levy", "payers"): ("levy", "payers"),
            ("levy", "public_body_levy"): ("levy", "public_body_levy"),
            # diag_taxes.json names it for the levy threshold (paybill over £3m).
            ("levy", "paybill_of_payers"): ("levy", "paybill_of_firms_over_3m"),
            ("rates", "gross"): ("rates", "gross"),
            ("rates", "small_business_rate_relief"): (
                "rates",
                "small_business_rate_relief",
            ),
            ("rates", "charitable_rate_relief"): ("rates", "charitable_rate_relief"),
            ("rates", "retail_hospitality_leisure_rate_relief"): (
                "rates",
                "retail_hospitality_leisure_rate_relief",
            ),
            ("rates", "reliefs_total"): ("rates", "reliefs_total"),
            ("rates", "net"): ("rates", "net"),
            ("ct", "payers"): ("ct", "payers"),
            ("ct", "taxable_profit"): ("ct", "taxable_profit"),
            ("ct", "ct_before_credits"): ("ct", "ct_before_credits"),
            ("ct", "marginal_relief"): ("ct", "marginal_relief"),
            ("ct", "rd_expenditure_credit"): ("ct", "rd_expenditure_credit"),
            ("ct", "ct"): ("ct", "ct"),
            ("ct", "payers_small_profits_rate"): ("ct", "payers_small_profits_rate"),
            ("ct", "payers_marginal"): ("ct", "payers_marginal"),
            ("ct", "payers_main_rate"): ("ct", "payers_main_rate"),
            ("vat", "registered"): ("vat", "registered"),
            ("vat", "output_vat_registered"): ("vat", "output_vat_registered"),
            ("vat", "recoverable_input_vat_registered"): (
                "vat",
                "recoverable_input_vat_registered",
            ),
        }
        counts = {
            "claimants",
            "eligible",
            "claimants_at_full_5000",
            "payers",
            "registered",
            "payers_small_profits_rate",
            "payers_marginal",
            "payers_main_rate",
        }
        for (g, k), (dg, dk) in pairs.items():
            model, peuk = float(components[g][k]), float(diag[dg][dk])
            ok, rel = _close(model, peuk, 0.01 if k in counts else 1.0)
            rows.append(("component", f"{g}.{k}", model, peuk, rel, ok))
        for band in ("0", "1-9", "10-49", "50-249", "250+"):
            for g, dk in (
                ("claimants_by_employee_band", "claimants_by_employee_band"),
                ("cost_by_employee_band", "cost_by_employee_band"),
            ):
                model = float(components["ea"][g][band])
                peuk = float(diag["ea"][dk][band])
                ok, rel = _close(model, peuk, 0.01 if "claimants" in g else 1.0)
                rows.append(("component", f"ea.{g}.{band}", model, peuk, rel, ok))
        kish_file = check / "weight_diagnostics.json"
        kish = None
        if kish_file.exists():
            kish = json.loads(kish_file.read_text())
        out[seed] = {
            "rows": rows,
            "holds": all(r[5] for r in rows),
            "max_rel": max((r[4] for r in rows if np.isfinite(r[4])), default=0.0),
            "above_1e-6": [
                r[:2] + (r[4],) for r in rows if np.isfinite(r[4]) and r[4] > 1e-6
            ],
            "weight_diagnostics": kish,
        }
    return out


# --- render ---------------------------------------------------------------------------


def _f(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if abs(value) >= 1e6:
            return f"{value:,.0f}"
        return f"{value:.6g}"
    return str(value)


def render(results: list, verdict: dict, peuk: dict | None, builds: Path) -> str:
    lines = ["# Tier 2 step T2 fit report (tax totals record and rule doubles)", ""]
    lines.append(f"Builds kept at `{builds}/seed{{42,43,44}}/{{ref,step}}/`.")
    lines.append("")
    ok, note = verdict["unchanged"]
    lines.append(
        f"- R5 (part, git diff against {BASE_COMMIT}): {'holds' if ok else 'FAILS'}: {note}"
    )
    lines.append("")
    lines.append("| Seed | P1 | P2 | P3 | P4 | P6 | seconds |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in verdict["seeds"]:

        def mark(key: str, s: dict = s) -> str:
            if key not in s:
                return "—"
            v = s[key][0]
            return "n/a" if v is None else ("holds" if v else "FAILS")

        lines.append(
            f"| {s['seed']} | {mark('P1')} | {mark('P2')} | {mark('P3')} | {mark('P4')} "
            f"| {mark('P6')} | {s.get('seconds', '—')} |"
        )
    lines.append("")
    for s in verdict["seeds"]:
        lines.append(f"## Seed {s['seed']}")
        for key in ("P1", "P2", "P3", "P6"):
            if key in s:
                lines.append(f"- {key}: {s[key][1]}")
        if "P4" in s:
            lines.append("- P4: " + "; ".join(s["P4"][1]))
        if "ratios" in s:
            lines.append("")
            lines.append("| Ratio (report only) | Value | Range | In range |")
            lines.append("|---|---|---|---|")
            for key, (value, bounds, inside) in s["ratios"].items():
                lines.append(
                    f"| {key} | {_f(value)} | {bounds[0]}–{bounds[1]} | {_f(inside)} |"
                )
        if "vs_thin_b" in s:
            lines.append("")
            lines.append("| Seed 42 figure | Doubles | thin_B | Range | In range |")
            lines.append("|---|---|---|---|---|")
            for key, (value, centre, half, inside) in s["vs_thin_b"].items():
                rng = "exactly 0" if half == 0 else f"±{half:.1%}"
                lines.append(
                    f"| {key} | {_f(value)} | {_f(centre)} | {rng} | {_f(inside)} |"
                )
        lines.append("")
    if peuk is not None:
        lines.append("## Layer 3 (P5) against the policyengine-uk check")
        for seed, entry in peuk.items():
            if "missing" in entry:
                lines.append(f"- seed {seed}: no check folder ({entry['missing']})")
                continue
            failing = [r for r in entry["rows"] if not r[5]]
            lines.append(
                f"- seed {seed}: {'holds' if entry['holds'] else 'FAILS'}; "
                f"{len(entry['rows'])} figures; max relative residual {entry['max_rel']:.3g}; "
                f"{len(entry['above_1e-6'])} above 1e-6; failing {[(r[0], r[1]) for r in failing][:10]}"
            )
        lines.append("")
    lines.append(
        "Conditions R and P (before P5) "
        + ("hold" if verdict["conditions_hold_before_p5"] else "DO NOT all hold")
        + "."
    )
    if peuk is not None:
        p5 = all(e.get("holds", False) for e in peuk.values())
        lines.append(
            "P5 (layer 3) "
            + ("holds on every seed" if p5 else "DOES NOT hold on every seed")
            + "; T2 "
            + (
                "runs"
                if p5 and verdict["conditions_hold_before_p5"]
                else "does not run"
            )
            + "."
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--saved-6b-builds", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pkl = args.out / "results.pkl"
    read_uk_firm_tax_total_bases(TAX_TOTALS)  # fail fast on the fixture
    assert UK_FIRM_TAX_TOTALS_BASES  # the bases map is importable
    if args.render_only or args.peuk_check:
        with pkl.open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - this tool's own results
    else:
        results = [_run_seed(seed, args.builds) for seed in SEEDS]
        with pkl.open("wb") as handle:
            pickle.dump(results, handle)
    verdict = evaluate(results, args.builds, args.saved_6b_builds)
    peuk = peuk_check(results, args.builds) if args.peuk_check else None
    report = render(results, verdict, peuk, args.builds)
    name = (
        "tax_totals_fit_report_peuk.md"
        if args.peuk_check
        else "tax_totals_fit_report.md"
    )
    (args.out / name).write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
