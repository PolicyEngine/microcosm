"""Fit report for UK firm tier 2 step 4: ABS as a check (pre-registered).

Builds cell A (step 1 on the paper targets, with ``abs_check_dir``) on thinned
builds (``UKFirmGenerationConfig.fast``) for each seed, reads the receipt's
``uk_firm_abs_check``, and prints every figure beside its pre-written value or
range. Most figures are reproductions of arithmetic already seen at design
stage (step 3's and step 1's saved fit reports); the only predictions are
trade by division and pre-solve coverage. There is no stop condition and no
holds/fails verdict: the step "runs" if the class R conditions hold.

Usage::

    uv run python tools/report_uk_firm_abs_check_fit.py --out DIR \\
        --step3-json tier2-step3-fit-report.json \\
        --step1-json tier2-step1-sut-fit-report.json \\
        --saved-3c fit3c/results.pkl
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

from microcosm.build.uk_runtime.firm_abs_check import (
    UK_FIRM_ABS_CHECK_SHA256,
    UK_FIRM_ABS_COMPARABLE_SECTIONS,
    UK_FIRM_ABS_PART_SECTIONS,
    UK_FIRM_ABS_TRADE_DIVISIONS,
    read_uk_firm_abs_check_source,
)
from microcosm.build.uk_runtime.firm_bpe_coverage import (
    read_uk_firm_bpe_coverage_source,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_sut_ratio import read_uk_firm_sut_source

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    BPE,
    CONSUMPTION,
    MIX,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    MixDoubleRules,
)

BASE_COMMIT = "7ec6ff112"
UNCHANGED_PATHS = (
    "packages/microcosm-build/tests/fixtures/uk/firm_vat_composition_2024",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
    "packages/microcosm-build/tests/fixtures/uk/firm_2024_25/paper_reference_2024_25.json",
    ".github",
)
COMPARABLE = UK_FIRM_ABS_COMPARABLE_SECTIONS
SHOWN = tuple(sorted(COMPARABLE + UK_FIRM_ABS_PART_SECTIONS))

# Pre-registration section 4: tolerances on reproductions.
TURNOVER_REL_TOL = 0.005
RATIO_TOL = 0.002
FIXTURE_TOL = 0.005
P1_TOL = 1e-6
# Rounded design-stage values (section 2), for display; the binding
# references are the unrounded JSON values computed below.
DESIGN_COVERAGE = {42: 0.529, 43: 0.526, 44: 0.529}
DESIGN_MAE = {42: 0.050, 43: 0.051, 44: 0.048}
DESIGN_MAE_WITHOUT_STEP_1 = {42: 0.142, 43: 0.136, 44: 0.135}
DESIGN_SUT_MINUS_ABS_MAE = 0.032
# Predictions (unseen).
DIVISION_RATIO_RANGE = (0.86, 0.91)
DIVISION_GAP_RANGE = {"45": (0.00, 0.05), "46": (0.00, 0.05), "47": (0.07, 0.12)}
DIVISION_COVERAGE_RANGE = {"45": (0.25, 0.70), "46": (0.25, 0.55), "47": (0.20, 0.60)}
DIVISION_SHARE_RANGE = {"45": (0.10, 0.25), "46": (0.40, 0.65), "47": (0.18, 0.40)}
PRE_SOLVE_COVERAGE_RANGE = (0.48, 0.51)


def _run(seed: int, work: Path) -> dict[str, Any]:
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    started = time.time()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_A",
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        abs_check_dir=MIX,
    )
    firms = built["result"].firms
    return {
        "seed": seed,
        "seconds": round(time.time() - started, 1),
        "firm_id": firms["firm_id"].to_numpy(),
        "base_weight": firms["base_weight"].to_numpy(np.float64),
        "weights": firms["firm_weight"].to_numpy(np.float64),
        "record": built["receipt"]["uk_firm_abs_check"],
        "inputs": built["receipt"]["inputs"].get("abs_check"),
        "validation": built["receipt"]["validation"],
    }


# --- references ----------------------------------------------------------------


def _abs_table() -> pd.DataFrame:
    return read_uk_firm_abs_check_source(MIX).table


def _label(section: str) -> str:
    return f"{section} (part)" if section in UK_FIRM_ABS_PART_SECTIONS else section


def _abs_ratio(table: pd.DataFrame, label: str) -> float:
    return float(
        table.at[label, "purchases_gbp_million"]
        / table.at[label, "turnover_gbp_million"]
    )


def _mae(ratios: dict[str, float], table: pd.DataFrame) -> float:
    gaps = [abs(ratios[s] - _abs_ratio(table, s)) for s in COMPARABLE]
    weights = [float(table.at[s, "turnover_gbp_million"]) for s in COMPARABLE]
    return float(np.average(gaps, weights=weights))


def _references(step3: list, step1: list) -> dict[int, dict[str, Any]]:
    """Unrounded reproduction references per seed from the saved fit reports."""

    table = _abs_table()
    targets = read_uk_firm_sut_source(SUT).target_input_ratio
    out = {}
    for row in step3:
        if row["cell"] != "A":
            continue
        seed = row["seed"]
        turnover = {s: 1000.0 * row["section_turnover"][s] for s in SHOWN}
        ratio = {s: targets[s] + row["drift"][s] for s in SHOWN}
        abs_14 = sum(float(table.at[s, "turnover_gbp_million"]) for s in COMPARABLE)
        on = next(r for r in step1 if r["seed"] == seed and r["sut"])
        off = next(r for r in step1 if r["seed"] == seed and not r["sut"])
        base_ratio = {f["section"]: f["base_weight_input_ratio"] for f in on["fit"]}
        off_ratio = {f["section"]: f["model_input_ratio"] for f in off["fit"]}
        out[seed] = {
            "turnover": turnover,
            "ratio": ratio,
            "base_ratio": base_ratio,
            "coverage": sum(turnover[s] for s in COMPARABLE) / abs_14,
            "mae": _mae(ratio, table),
            "mae_without_step_1": _mae(off_ratio, table),
            "step1_on_turnover": {
                f["section"]: f["turnover"] / 1000.0 for f in on["fit"]
            },
        }
    return out


def _fixture_arithmetic() -> dict[str, Any]:
    table = _abs_table()
    targets = read_uk_firm_sut_source(SUT).target_input_ratio
    sut_minus_abs = {s: targets[s] - _abs_ratio(table, _label(s)) for s in SHOWN}
    gaps = [abs(sut_minus_abs[s]) for s in COMPARABLE]
    weights = [float(table.at[s, "turnover_gbp_million"]) for s in COMPARABLE]
    bpe = read_uk_firm_bpe_coverage_source(BPE, ATTRIBUTES).blocks
    bpe_to_abs = {}
    for block, row in bpe.iterrows():
        letters = str(row["sections"]).split()
        labels = [_label(s) for s in letters if _label(s) in table.index]
        if len(labels) != len(letters) or not np.isfinite(float(row["target_k"])):
            continue
        abs_m = float(table.loc[labels, "turnover_gbp_million"].sum())
        bpe_to_abs[block] = float(row["target_k"]) / 1000.0 / abs_m
    return {
        "sut_minus_abs": sut_minus_abs,
        "sut_minus_abs_mae": float(np.average(gaps, weights=weights)),
        "bpe_to_abs": bpe_to_abs,
    }


# --- conditions ----------------------------------------------------------------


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


def _p1(results: list, saved_path: Path | None) -> dict[int, str | float]:
    if saved_path is None or not saved_path.exists():
        return {r["seed"]: "saved 3c results not found" for r in results}
    with saved_path.open("rb") as handle:
        saved = pickle.load(handle)  # noqa: S301 - own output
    out: dict[int, str | float] = {}
    for result in results:
        match = [s for s in saved if s["seed"] == result["seed"] and s["cell"] == "A"]
        if not match:
            out[result["seed"]] = "no saved cell A"
            continue
        other = match[0]
        if not np.array_equal(other["firm_id"], result["firm_id"]):
            out[result["seed"]] = "firm ids differ"
            continue
        out[result["seed"]] = max(
            float(
                np.max(
                    np.abs(result[key] - other[key])
                    / np.maximum(np.abs(other[key]), 1e-12)
                )
            )
            for key in ("base_weight", "weights")
        )
    return out


def _r7(record: dict) -> bool:
    rows = record["by_section"]
    totals = record["totals_comparable"]
    parts = set(totals["sections"]) & set(UK_FIRM_ABS_PART_SECTIONS)
    frame = sum(rows[s]["frame_turnover_gbp_million"] for s in COMPARABLE)
    return not parts and abs(
        frame - totals["frame_turnover_gbp_million"]
    ) <= 1e-6 * max(frame, 1.0)


def _in(value: float | None, bounds: tuple[float, float]) -> bool:
    return value is not None and bounds[0] <= value <= bounds[1]


def evaluate(results, references, fixtures, saved_path) -> dict[str, Any]:
    unchanged, unchanged_detail = _unchanged()
    p1 = _p1(results, saved_path)
    rows = []  # (check, seed, value, expected, ok)
    for result in results:
        seed, record = result["seed"], result["record"]
        ref = references.get(seed)
        by = record["by_section"]
        totals = record["totals_comparable"]
        if ref is not None:
            for s in SHOWN:
                value = by[s]["frame_turnover_gbp_million"]
                expected = ref["turnover"][s]
                rows.append(
                    (
                        f"turnover {s}",
                        seed,
                        value,
                        expected,
                        abs(value / expected - 1) <= TURNOVER_REL_TOL,
                    )
                )
                ratio = by[s]["frame_input_ratio"]
                rows.append(
                    (
                        f"input ratio {s}",
                        seed,
                        ratio,
                        ref["ratio"][s],
                        abs(ratio - ref["ratio"][s]) <= RATIO_TOL,
                    )
                )
                base = by[s]["frame_input_ratio_base_weight"]
                rows.append(
                    (
                        f"pre-solve input ratio {s}",
                        seed,
                        base,
                        ref["base_ratio"][s],
                        abs(base - ref["base_ratio"][s]) <= RATIO_TOL,
                    )
                )
            rows.append(
                (
                    "14-section coverage",
                    seed,
                    totals["coverage"],
                    ref["coverage"],
                    abs(totals["coverage"] / ref["coverage"] - 1) <= TURNOVER_REL_TOL,
                )
            )
            mae = totals["input_ratio_mae_abs_weighted"]
            rows.append(
                (
                    "input-ratio MAE (ABS-weighted)",
                    seed,
                    mae,
                    ref["mae"],
                    abs(mae - ref["mae"]) <= RATIO_TOL,
                )
            )
        sut_mae = totals.get("sut_target_minus_abs_mae_abs_weighted")
        rows.append(
            (
                "SUT target − ABS MAE",
                seed,
                sut_mae,
                DESIGN_SUT_MINUS_ABS_MAE,
                sut_mae is not None
                and abs(sut_mae - DESIGN_SUT_MINUS_ABS_MAE) <= FIXTURE_TOL,
            )
        )
    predictions = []  # (check, seed, value, range, ok)
    for result in results:
        seed, record = result["seed"], result["record"]
        trade = record["trade_by_division"]
        for d in UK_FIRM_ABS_TRADE_DIVISIONS:
            entry = trade[d]
            predictions += [
                (
                    f"{d} input ratio",
                    seed,
                    entry["frame_input_ratio"],
                    DIVISION_RATIO_RANGE,
                    _in(entry["frame_input_ratio"], DIVISION_RATIO_RANGE),
                ),
                (
                    f"{d} gap to ABS",
                    seed,
                    entry["gap_to_abs"],
                    DIVISION_GAP_RANGE[d],
                    _in(entry["gap_to_abs"], DIVISION_GAP_RANGE[d]),
                ),
                (
                    f"{d} coverage",
                    seed,
                    entry["coverage"],
                    DIVISION_COVERAGE_RANGE[d],
                    _in(entry["coverage"], DIVISION_COVERAGE_RANGE[d]),
                ),
                (
                    f"{d} share of frame G",
                    seed,
                    entry["share_of_frame_g_turnover"],
                    DIVISION_SHARE_RANGE[d],
                    _in(entry["share_of_frame_g_turnover"], DIVISION_SHARE_RANGE[d]),
                ),
            ]
        pre = record["totals_comparable"]["coverage_base_weight"]
        predictions.append(
            (
                "pre-solve 14-section coverage",
                seed,
                pre,
                PRE_SOLVE_COVERAGE_RANGE,
                _in(pre, PRE_SOLVE_COVERAGE_RANGE),
            )
        )
    r_conditions = {
        "R4 sha256 pin in every receipt": all(
            r["record"]["sha256"] == UK_FIRM_ABS_CHECK_SHA256
            and r["inputs"]
            and set(r["inputs"].values()) == {UK_FIRM_ABS_CHECK_SHA256}
            for r in results
        ),
        "R4/R5 fixture, parity files and CI config unchanged": unchanged,
        "R7 totals equal their rows, no part section; role check, targets none": all(
            _r7(r["record"])
            and r["record"]["role"] == "check"
            and r["record"]["targets"] == "none"
            for r in results
        ),
    }
    p1_ok = all(isinstance(v, float) and v <= P1_TOL for v in p1.values())
    return {
        "r_conditions": r_conditions,
        "unchanged_detail": unchanged_detail,
        "p1": p1,
        "p1_ok": p1_ok,
        "reproductions": rows,
        "predictions": predictions,
        "fixtures": fixtures,
    }


# --- render ----------------------------------------------------------------------


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _signed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def render(results, references, verdict) -> str:
    seeds = [r["seed"] for r in results]
    records = {r["seed"]: r["record"] for r in results}
    out = [
        "# UK firm tier 2 step 4: ABS as a check (fit report)",
        "",
        "Cell A = step 1 on the paper targets, with `abs_check_dir`. Fast thinned "
        "builds (window 0.30, tails 0.05, 1,000 epochs), seeds "
        + ", ".join(map(str, seeds))
        + ". Build seconds: "
        + ", ".join(f"{r['seconds']}" for r in results)
        + ".",
        "",
        "Not a held-out test of step 1: ABS was seen at design stage, and most "
        "figures below reproduce arithmetic already done on step 3's and step 1's "
        "saved reports. The only predictions are trade by division and pre-solve "
        "coverage. No stop condition, no holds/fails verdict.",
        "",
        "## Class R and P",
        "",
        "| Condition | Result |",
        "|---|---|",
    ]
    for name, ok in verdict["r_conditions"].items():
        detail = f" ({verdict['unchanged_detail']})" if name.startswith("R4/R5") else ""
        out.append(f"| {name} | {'held' if ok else '**failed**'}{detail} |")
    out.append(
        "| R1–R3, R6 | test_uk_firm_abs_check.py (default never enters; on/off "
        "weights and table equal; changed file refused; fixture sums) |"
    )
    p1 = ", ".join(
        f"{s}: {v:.1e}" if isinstance(v, float) else f"{s}: {v}"
        for s, v in verdict["p1"].items()
    )
    out.append(
        f"| P1 weights against 3c's saved cell A (≤ 1e-6) | "
        f"{'held' if verdict['p1_ok'] else '**missed**'} ({p1}) |"
    )
    runs = all(verdict["r_conditions"].values()) and verdict["p1_ok"]
    out += ["", f"**The step {'runs' if runs else 'does not run yet'}.**", ""]

    out += [
        "## By section (3 seeds)",
        "",
        "| Section | Set | ABS turnover £bn | ABS purchases ÷ turnover | "
        "ABS 1 − aGVA ÷ turnover | Frame turnover £bn | Coverage | "
        "Pre-solve coverage | Input ratio | Pre-solve input ratio | Gap to ABS "
        "(mean) | SUT target − ABS | Solve drift (mean) |",
        "|" + "---|" * 13,
    ]
    for s in SHOWN:
        rows = [records[seed]["by_section"][s] for seed in seeds]
        first = rows[0]

        def join(key, digits=3, scale=1.0, rows=rows):
            return " / ".join(
                _f(None if r[key] is None else r[key] * scale, digits) for r in rows
            )

        def mean(key, rows=rows):
            values = [r[key] for r in rows if r.get(key) is not None]
            return f"{np.mean(values):+.3f}" if values else "n/a"

        out.append(
            f"| {s} | {first['set']} | {first['abs_turnover_gbp_million'] / 1e3:.1f} | "
            f"{first['abs_purchases_to_turnover']:.3f} | "
            f"{first['abs_one_minus_agva_to_turnover']:.3f} | "
            f"{join('frame_turnover_gbp_million', 1, 1e-3)} | {join('coverage', 2)} | "
            f"{join('coverage_base_weight', 2)} | {join('frame_input_ratio')} | "
            f"{join('frame_input_ratio_base_weight')} | {mean('gap_to_abs')} | "
            f"{_signed(first.get('sut_target_minus_abs'))} | "
            f"{mean('solve_drift_from_target')} |"
        )
    no_row = {
        seed: records[seed]["frame_turnover_no_abs_row_gbp_million"] for seed in seeds
    }
    keys = sorted(set().union(*[set(v) for v in no_row.values()]))
    out += [
        "",
        "No ABS row (frame turnover £bn): "
        + "; ".join(
            f"{k} " + " / ".join(f"{no_row[s].get(k, 0.0) / 1e3:.1f}" for s in seeds)
            for k in keys
        )
        + ".",
        "",
        "## Totals over the 14 comparable sections",
        "",
        "| Figure | " + " | ".join(str(s) for s in seeds) + " |",
        "|---|" + "---|" * len(seeds),
    ]
    for label, key, block in (
        ("Frame turnover £bn", "frame_turnover_gbp_million", "totals_comparable"),
        ("Coverage", "coverage", "totals_comparable"),
        ("Pre-solve coverage", "coverage_base_weight", "totals_comparable"),
        ("Coverage without G", "coverage", "totals_comparable_without_g"),
        ("Input-ratio MAE, ABS-weighted", "input_ratio_mae_abs_weighted", "totals_comparable"),
        ("Input-ratio MAE, frame-weighted", "input_ratio_mae_frame_weighted", "totals_comparable"),
        ("Input-ratio MAE without G, ABS-weighted", "input_ratio_mae_abs_weighted", "totals_comparable_without_g"),
        ("SUT target − ABS MAE (no build)", "sut_target_minus_abs_mae_abs_weighted", "totals_comparable"),
        ("Pooled frame input ratio", "pooled_frame_input_ratio", "totals_comparable"),
        ("Pooled ABS purchases ÷ turnover", "pooled_abs_purchases_to_turnover", "totals_comparable"),
        ("Frame turnover − inputs £bn", "frame_turnover_less_inputs_gbp_million", "totals_comparable"),
        ("… ÷ ABS aGVA", "frame_turnover_less_inputs_to_abs_agva", "totals_comparable"),
    ):  # fmt: skip
        values = []
        for seed in seeds:
            value = records[seed][block].get(key)
            if value is not None and "£bn" in label:
                value = value / 1e3
            values.append(_f(value, 1 if "£bn" in label else 3))
        out.append(f"| {label} | " + " | ".join(values) + " |")
    without = [
        _f(references[s]["mae_without_step_1"]) if s in references else "n/a"
        for s in seeds
    ]
    out += [
        "| MAE without step 1 (step 1's saved JSON, flag off; already seen) | "
        + " | ".join(without)
        + " |",
        "",
        "## Trade by division (predictions)",
        "",
        "| Division | ABS turnover £bn | ABS purchases ÷ turnover | Frame turnover "
        "£bn | Coverage | Share of frame G | Share of ABS G | Input ratio | "
        "Pre-solve input ratio | Gap to ABS |",
        "|" + "---|" * 10,
    ]
    for d in UK_FIRM_ABS_TRADE_DIVISIONS:
        rows = [records[seed]["trade_by_division"][d] for seed in seeds]

        def join(key, digits=3, scale=1.0, rows=rows):
            return " / ".join(
                _f(None if r[key] is None else r[key] * scale, digits) for r in rows
            )

        out.append(
            f"| {d} | {rows[0]['abs_turnover_gbp_million'] / 1e3:.1f} | "
            f"{rows[0]['abs_purchases_to_turnover']:.3f} | "
            f"{join('frame_turnover_gbp_million', 1, 1e-3)} | {join('coverage', 2)} | "
            f"{join('share_of_frame_g_turnover', 2)} | "
            f"{rows[0]['share_of_abs_g_turnover']:.2f} | {join('frame_input_ratio')} | "
            f"{join('frame_input_ratio_base_weight')} | "
            + " / ".join(_signed(r["gap_to_abs"]) for r in rows)
            + " |"
        )
    out += [
        "",
        "| Prediction | Seed | Value | Range | In range |",
        "|---|---|---|---|---|",
    ]
    for name, seed, value, bounds, ok in verdict["predictions"]:
        out.append(
            f"| {name} | {seed} | {_f(value)} | {bounds[0]:.2f}–{bounds[1]:.2f} | "
            f"{'yes' if ok else '**no**'} |"
        )
    misses = [r for r in verdict["reproductions"] if not r[4]]
    out += [
        "",
        "## Reproductions",
        "",
        f"{len(verdict['reproductions']) - len(misses)} of "
        f"{len(verdict['reproductions'])} reproduction checks within tolerance "
        "(turnover and coverage ±0.5% relative; ratios and MAEs ±0.002; SUT − ABS "
        "MAE ±0.005), against the unrounded saved JSON values. Rounded design-stage "
        "values: coverage "
        + " / ".join(f"{DESIGN_COVERAGE[s]:.3f}" for s in seeds if s in DESIGN_COVERAGE)
        + "; MAE "
        + " / ".join(f"{DESIGN_MAE[s]:.3f}" for s in seeds if s in DESIGN_MAE)
        + "; MAE without step 1 "
        + " / ".join(
            f"{DESIGN_MAE_WITHOUT_STEP_1[s]:.3f}"
            for s in seeds
            if s in DESIGN_MAE_WITHOUT_STEP_1
        )
        + ".",
        "",
    ]
    if misses:
        out += ["| Check | Seed | Value | Reference |", "|---|---|---|---|"]
        out += [
            f"| {name} | {seed} | {_f(value, 4)} | {_f(expected, 4)} |"
            for name, seed, value, expected, _ in misses
        ]
        out.append("")
    surprises = [p for p in verdict["predictions"] if not p[4]]
    out += ["## Surprises (outside their pre-written ranges)", ""]
    if surprises or misses:
        out += [
            f"- {name}, seed {seed}: {_f(value)} against {bounds[0]:.2f}–{bounds[1]:.2f}"
            for name, seed, value, bounds, _ in surprises
        ]
        out += [
            f"- reproduction {name}, seed {seed}: {_f(value, 4)} against {_f(expected, 4)}"
            for name, seed, value, expected, _ in misses
        ]
    else:
        out.append("None.")
    fixtures = verdict["fixtures"]
    out += [
        "",
        "## Fixture arithmetic (no build)",
        "",
        "BPE Table 5 registered turnover ÷ ABS turnover by block: "
        + ", ".join(f"{k} {v:.2f}" for k, v in fixtures["bpe_to_abs"].items())
        + f". SUT target − ABS, ABS-weighted MAE over the 14: "
        f"{fixtures['sut_minus_abs_mae']:.3f}.",
        "",
        "## Concepts (assumed, not re-read)",
        "",
        *[f"- {c}" for c in results[0]["record"]["concepts"]],
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--step3-json", type=Path, required=True)
    parser.add_argument("--step1-json", type=Path, required=True)
    parser.add_argument("--saved-3c", type=Path, default=None)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - own output
    else:
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in args.seeds:
                result = _run(seed, Path(tmp))
                print(f"seed {seed}: {result['seconds']}s", file=sys.stderr)
                results.append(result)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump(results, handle)
    references = _references(
        json.loads(args.step3_json.read_text()), json.loads(args.step1_json.read_text())
    )
    verdict = evaluate(results, references, _fixture_arithmetic(), args.saved_3c)
    (args.out / "abs_check_fit_report.md").write_text(
        render(results, references, verdict), encoding="utf-8"
    )
    with (args.out / "abs_check_records.json").open("w") as handle:
        json.dump({r["seed"]: r["record"] for r in results}, handle, indent=1)
    print(f"Wrote {args.out / 'abs_check_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
