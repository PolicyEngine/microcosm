#!/usr/bin/env python3
"""Fit report for UK firm tier 2 step T9a: VAT registration by sector (pre-registered).

Builds, per seed (42, 43, 44), T2's ``ref`` recipe (thinned,
``UKFirmGenerationConfig.fast``, the VAT double at the solve) and ``step``
(the same plus ``vat_registration_by_sector=True``), keeps both, then checks
R8 and P1-P7 and only if all hold prints the class T pass line, every figure
beside its pre-written range, group counts against ONS Table 12, traders,
VAT by band, every tax total against T2's baseline, T2b's gate arithmetic G
on ``step`` and the T9b verdict, and the surprises and unexpected items.

It refuses to build or to open a build unless the working tree has no
uncommitted change under ``packages/`` or ``tools/``. When it builds it
writes ``<builds>/report/provenance.json`` (commit, build times, parquet
sha256); with ``--report-only`` it refuses a build whose sha256 is not there.
``--peuk-check`` (after the policyengine-uk hand-off) evaluates P8 from each
``step/check/`` folder with T2's check.

Exit codes: 0, every R and P condition holds and T9a passes; 2, an R or P
condition fails or a stop trigger fired (no figure printed); 3, the
conditions hold and T9a fails a class T line. The T9b verdict does not change
the exit code.

Usage::

    uv run python tools/report_uk_firm_vat_registration_by_sector_fit.py \\
        --builds <dir> --t2-ref <T2 ref builds> --t2-records <json> \\
        --t2b-results <json> [--seeds 42 43 44] [--out <dir>] \\
        [--report-only] [--peuk-check]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.firms.registration_by_group import solve_capped_scale
from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_industry_group_counts as counts
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    HMRC_BAND_COLUMNS,
    UKFirmGenerationConfig,
    hmrc_sector_targets,
    map_to_hmrc_band_indices,
    read_uk_firm_source_data,
)
from microcosm.build.uk_runtime.firm_registration_by_sector import (
    uk_firm_vat_registration_by_sector_propensity,
)
from microcosm.build.uk_runtime.firm_tax_totals import (
    UK_FIRM_VAT_TARGET_BANDS,
    _weight_baselines,
    read_uk_firm_tax_total_bases,
    uk_firm_tax_totals_record,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_tax_totals_fit import (  # noqa: E402
    ATTRIBUTES,
    PROCESSED,
    REFERENCE_DIRS,
    REPOSITORY_ROOT,
    TAX_TOTALS,
    MixDoubleRules,
    _config,
    peuk_check,
)

KEY = "uk_firm_vat_registration_by_sector"
BASE_COMMIT = "b55ac484a"
SEEDS = (42, 43, 44)
VINTAGE = "2024-25"
TABLE12 = ATTRIBUTES / "ons_legal_status_employment.csv"
ALLOWED_CHANGES = (
    "packages/microcosm-build/src/microcosm/build/firms/registration_by_group.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_registration_by_sector.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_generation.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_build.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_registration_by_sector.py",
    "tools/build_uk_firms.py",
    "tools/report_uk_firm_vat_registration_by_sector_fit.py",
    "changelog.d/1705-uk-firm-vat-registration-by-sector.added.md",
    "docs/firm-support-plan.md",
)
MUST_NOT_CHANGE = (
    "packages/microcosm-build/src/microcosm/build/firms/registration.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_universe.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_industry_group_counts.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_tax_totals.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_tax_doubles.py",
    "tools/report_uk_firm_industry_group_counts.py",
    "tools/report_uk_firm_vat_mix_level.py",
)

# T2's ref parquet sha256 (P1) and cell A (P2), as T2 printed them.
REF_SHA256 = {
    42: "759855bf4a55e53856eec3f6a9cc046efc2d8b4e34a369b98011c5fd9d0633af",
    43: "f7035275d3d37b48ed0e0e195752a55cfa497142b1281879e69d7ef7439c6b12",
    44: "16ba6f4d4c3e0d49ee9bc213635d8019853c0dd7d45fda147a61502de11913a7",
}
CELL_A = {
    42: {
        "rows": 626283,
        "p99_final_over_base": 2.4108450248714335,
        "max_final_over_base": 9.379208835184228,
        "kish_effective_sample_size": 154202.71647499446,
    },
    43: {
        "rows": 625790,
        "p99_final_over_base": 2.431013913618428,
        "max_final_over_base": 9.786668280540722,
        "kish_effective_sample_size": 151812.97162579096,
    },
    44: {
        "rows": 626626,
        "p99_final_over_base": 2.446069432479062,
        "max_final_over_base": 10.212437065664979,
        "kish_effective_sample_size": 151323.31605225758,
    },
}
SET_C = (6, 9, 11, 15, 19, 24, 36, 47)
SET_Z = (5, 7, 12, 97, 98, 99)
SHORT_GROUPS = ("86-88", "64-66", "84", "85")
RETAIL = "47"
TOL = 1e-9
INF = math.inf
VAT_THRESHOLD_K = float(UKFirmGenerationConfig().with_vintage(VINTAGE).vat_threshold)

# Section 8 ranges (step, every seed). (low, high); one-sided ranges carry
# their natural bound so "twice" doubles the half-width about the centre;
# "<= c" reads as (0, c), so twice is <= 2c.
RANGES: dict[str, tuple[float, float]] = {
    "base registered in-frame mass": (1_871_300.0, 1_871_900.0),
    "sweeps": (0.0, 2000.0),
    "M/N 47": (1.00, 1.45),
    "TVD counts": (0.005, 0.060),
    "groups other than 47 inside 0.90-1.10": (12.0, 16.0),
    "largest |company share gap|": (0.0, 0.05),
    "sector rows E/T, divisions with T >= 1000, lowest": (0.98, 1.02),
    "sector rows E/T, divisions with T >= 1000, highest": (0.98, 1.02),
    "sector rows by group E/T, lowest": (0.99, 1.01),
    "sector rows by group E/T, highest": (0.99, 1.01),
    "sector score (not a test)": (0.911, 0.935),
    "trader rows by band E/T, lowest": (0.995, 1.005),
    "trader rows by band E/T, highest": (0.995, 1.005),
    "hmrc_bands score": (0.9990, 1.0000),
    "largest |R - (E - O)| / N": (0.0, 0.02),
    "six bands' sum / HMRC": (0.985, 1.02),
    "all bands / liabilities": (1.01, 1.07),
    "firm_vat in £1 to the threshold (£bn)": (1.5, 5.0),
    "p99 final/base": (1.2, 2.45),
    "max final/base": (3.0, 14.0),
    "Kish": (150_000.0, 215_000.0),
    "ons_population score": (0.9985, 1.0),
    "employment score": (0.9980, 1.0),
    "corporation tax / liabilities": (0.98, 1.00),
    "EA claimants / HMRC": (0.985, 1.000),
    "EA cost / HMRC": (1.70, 1.90),
    "employees step / ref": (1.00, 1.40),
    "paybill / RTI pay": (0.84, 1.18),
    "employer NIC / cash incl. Class 1A": (0.87, 1.25),
    "NIC before EA / paybill": (0.105, 0.110),
    "levy / cash": (0.50, 0.85),
    "NNDR net / collectable": (1.10, 1.22),
    "NNDR gross / NNDR3 gross": (1.027, 1.031),
    "G largest multiplier, groups other than 47": (1.0, 1.6),
    "G p99 after": (1.2, 2.66),
}
VAT_BAND_RANGE = (0.97, 1.03)
SHORT_RANGE = (0.80, 1.25)
OTHER_RANGE = (0.90, 1.06)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300) if b != 0 else abs(a)


def _twice(low: float, high: float) -> tuple[float, float]:
    centre, half = (low + high) / 2, (high - low) / 2
    return centre - 2 * half, centre + 2 * half


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    ).stdout


# --- R8 and the commit ------------------------------------------------------


def r8() -> dict[str, Any]:
    changed = sorted(
        set(git("diff", "--name-only", BASE_COMMIT).split())
        | set(git("diff", "--name-only", "--cached", BASE_COMMIT).split())
    )
    outside = [p for p in changed if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed if p in MUST_NOT_CHANGE]
    fixtures = [p for p in changed if "/fixtures/" in p or p.startswith(".github")]
    return {
        "holds": not outside and not forbidden and not fixtures,
        "changed": changed,
        "outside_allowed": outside,
        "must_not_change_touched": forbidden,
        "fixtures_or_ci": fixtures,
    }


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- builds --------------------------------------------------------------------


def _build(seed: int, out: Path, flag: bool) -> dict[str, Any]:
    rules = MixDoubleRules()
    extra = {"vat_registration_by_sector": True} if flag else {}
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


def make_builds(builds: Path, seeds: list[int], commit: str) -> dict[str, Any]:
    provenance: dict[str, Any] = {"commit": commit, "builds": {}}
    stops: list[str] = []
    for seed in seeds:
        for name, flag in (("ref", False), ("step", True)):
            folder = builds / f"seed{seed}" / name
            started = time.time()
            try:
                _build(seed, folder, flag)
            except ValueError as error:  # S1: the raking raised
                stops.append(f"S1: seed {seed} {name}: {error}")
                print(f"seed {seed} {name}: refused: {error}", file=sys.stderr)
                continue
            ended = time.time()
            provenance["builds"][f"{seed}/{name}"] = {
                "start": started,
                "end": ended,
                "seconds": round(ended - started, 1),
                "sha256": sha256_file(folder / "uk_firms.parquet"),
            }
            print(f"seed {seed} {name}: {ended - started:.1f} s", file=sys.stderr)
    (builds / "report").mkdir(parents=True, exist_ok=True)
    (builds / "report" / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    return {"provenance": provenance, "stops": stops}


def load(builds: Path, seed: int, name: str) -> tuple[pd.DataFrame, dict, str]:
    folder = builds / f"seed{seed}" / name
    sha = sha256_file(folder / "uk_firms.parquet")
    table = pd.read_parquet(folder / "uk_firms.parquet")
    receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    return table, receipt, sha


# --- recomputation from the parquet -------------------------------------------


def _band_idx(table: pd.DataFrame) -> np.ndarray:
    # The generator's own band rule (turnover in thousands, edges inclusive
    # below); P4 ties the recomputation to the build's record.
    import torch

    turnover_k = torch.as_tensor(
        table["firm_turnover"].to_numpy(np.float64) / 1000.0, dtype=torch.float32
    )
    return (
        map_to_hmrc_band_indices(turnover_k, VAT_THRESHOLD_K).numpy().astype(np.int64)
    )


def recompute_propensity(table: pd.DataFrame, data, hmrc_counts) -> tuple:
    return uk_firm_vat_registration_by_sector_propensity(
        _band_idx(table),
        table["in_frame"].to_numpy(bool),
        table["base_weight"].to_numpy(np.float64),
        hmrc_counts,
        table["firm_sic_division"].to_numpy(np.int64),
        hmrc_sector_targets(data, VINTAGE),
    )


def p4(table, receipt, data, hmrc_counts) -> dict[str, Any]:
    record = receipt[KEY]
    notes: list[str] = []
    ok = True
    prop, again = recompute_propensity(table, data, hmrc_counts)
    for code, row in record["divisions"].items():
        mine = again["divisions"][code]
        for field in ("net", "frame_mass", "base_registered_mass"):
            if (
                _rel(mine[field], row[field]) > TOL
                and abs(mine[field] - row[field]) > 1e-6
            ):
                ok = False
                notes.append(f"division {code} {field}: {mine[field]} vs {row[field]}")
        if not (row["capped"] or row["no_frame_row"] or row["negative_net"]):
            if _rel(row["base_registered_mass"], max(row["net"], 0.0)) > TOL:
                ok = False
                notes.append(f"division {code} does not hold its net count")
        if row["capped"] and _rel(row["base_registered_mass"], row["frame_mass"]) > TOL:
            ok = False
            notes.append(f"capped division {code} not at 1")
    for label, row in record["bands"].items():
        if _rel(row["base_registered_mass"], row["target"]) > TOL:
            ok = False
            notes.append(f"band {label} misses c_b")
    uncapped = sum(
        max(r["net"], 0.0)
        for r in record["divisions"].values()
        if not (r["capped"] or r["no_frame_row"])
    )
    capped = sum(r["frame_mass"] for r in record["divisions"].values() if r["capped"])
    bands = sum(r["target"] for r in record["bands"].values())
    if _rel(uncapped + capped, bands) > TOL:
        ok = False
        notes.append("row-and-column identity fails")
    if np.any((prop < 0) | (prop > 1)):
        ok = False
        notes.append("propensity outside [0, 1]")
    # Sector rows' initial estimate against target for uncapped divisions.
    rows = {
        d["target_name"].split("/", 1)[1]: d
        for d in receipt["target_diagnostics"]
        if d["target_name"].startswith("hmrc_vat_population_sector/")
    }
    worst = 0.0
    for code, r in record["divisions"].items():
        if r["capped"] or r["no_frame_row"] or r["negative_net"]:
            continue
        d = rows[code]
        worst = max(worst, _rel(d["initial_estimate"], d["target"]))
    if worst > 1e-5:
        ok = False
    notes.append(f"largest sector-row initial miss, uncapped divisions: {worst:.3g}")
    return {"holds": ok, "notes": notes, "propensity": prop}


def p5(table, receipt, hmrc_counts, prop) -> dict[str, Any]:
    record = receipt[KEY]["draw"]["bands"]
    notes: list[str] = []
    ok = True
    band = _band_idx(table)
    frame = table["in_frame"].to_numpy(bool)
    w = table["firm_weight"].to_numpy(np.float64)
    reg = table["vat_registered"].to_numpy(bool)
    division = table["firm_sic_division"].to_numpy(np.int64)
    for b in range(1, len(HMRC_BAND_COLUMNS)):
        label = HMRC_BAND_COLUMNS[b]
        count = float(hmrc_counts[b])
        mask = frame & (band == b)
        codes = np.unique(division[mask])
        cell_w = np.asarray([w[mask & (division == c)].sum() for c in codes])
        cell_s = np.asarray([(w * prop)[mask & (division == c)].sum() for c in codes])
        heaviest = float(w[mask].max())
        if cell_w.sum() <= count:
            targets = cell_w
        else:
            lam = solve_capped_scale(
                cell_w[None, :],
                np.where(cell_w > 0, cell_s / np.where(cell_w > 0, cell_w, 1), 0),
                np.asarray([count]),
                what=label,
            )[0]
            targets = np.minimum(cell_w, lam * cell_s)
        if cell_w.sum() > count and _rel(targets.sum(), count) > TOL:
            ok = False
            notes.append(f"{label}: cell targets sum to {targets.sum()} not {count}")
        running_t = np.cumsum(targets)
        running_s = np.cumsum([w[mask & reg & (division == c)].sum() for c in codes])
        gap = running_s - running_t
        if gap.min() < -1e-6 or gap.max() >= heaviest:
            ok = False
            notes.append(f"{label}: running total outside [target, target + w)")
        total = float(w[mask & reg].sum())
        in_band = count <= total < count + heaviest or (
            cell_w.sum() <= count and _rel(total, cell_w.sum()) < TOL
        )
        if not in_band:
            ok = False
            notes.append(f"{label}: registered {total} vs count {count}")
        if _rel(record[label]["registered_weight"], total) > 1e-9:
            ok = False
            notes.append(f"{label}: record and parquet disagree")
        notes.append(
            f"{label}: registered {total:.1f} against {count:.1f} "
            f"(heaviest row {heaviest:.1f}; worst boundary gap {gap.max():.2f})"
        )
    return {"holds": ok, "notes": notes}


def tax_record(table: pd.DataFrame) -> dict[str, Any]:
    return uk_firm_tax_totals_record(table, read_uk_firm_tax_total_bases(TAX_TOTALS))


def p6(record: dict, t2: dict) -> dict[str, Any]:
    bad = []
    for key, entry in t2["totals"].items():
        mine = record["totals"][key]["value"]
        if entry["value"] is None:
            if mine is not None:
                bad.append(key)
        elif _rel(mine, entry["value"]) > TOL and abs(mine - entry["value"]) > 1e-6:
            bad.append(key)
    return {"holds": not bad, "mismatched": bad}


def gate(table, receipt, table12, residual=None, seed=None) -> dict[str, Any]:
    sector = counts.receipt_sector_rows(receipt, counts.UK_FIRM_INDUSTRY_GROUPS)
    q = counts.group_quantities(table, table12, sector)
    after, multiplier = counts.gate_weights(table, q, "G", residual=residual)
    figures = counts.gate_figures(table, after, multiplier)
    figures["verdict"] = counts.gate_verdict(
        figures["baselines"], counts.gate_limits(CELL_A[seed])
    )
    return {
        "quantities": q,
        "residual_set": counts.residual_groups(q),
        "residual_used": tuple(residual) if residual else counts.residual_groups(q),
        "G": figures,
        "distances": counts.summary_distances(q),
    }


def p7(ref_gate: dict, t2b: dict, seed: int) -> dict[str, Any]:
    saved = t2b["figures"][str(seed)]
    mine = ref_gate["G"]["baselines"]
    keys = ("p99_final_over_base", "max_final_over_base", "kish_effective_sample_size")
    diffs = {k: _rel(mine[k], saved["variants"]["G"]["baselines"][k]) for k in keys}
    same_set = list(ref_gate["residual_set"]) == list(saved["residual_set"])
    return {
        "holds": all(d <= TOL for d in diffs.values()) and same_set,
        "diffs": diffs,
        "residual_set": ref_gate["residual_set"],
    }


# --- figures -------------------------------------------------------------------


def _ratio(record: dict, total: str, basis: str) -> float | None:
    for e in record["against_official"].get(total, []):
        if e["basis"] == basis:
            return e["ratio"]
    return None


def _vat_bands(record: dict) -> dict[str, dict[str, float]]:
    return {row["band"]: row for row in record["components"]["vat"]["by_turnover_band"]}


def seed_figures(seed, ref, step, tax_ref, tax_step, ref_gate, step_gate) -> dict:
    s_table, s_receipt = step
    r_table, r_receipt = ref
    rec = s_receipt[KEY]
    q_ref, q_step = ref_gate["quantities"], step_gate["quantities"]
    others = [g for g in counts.UK_FIRM_INDUSTRY_GROUPS if g != RETAIL]
    w_ref = _weight_baselines(r_table)
    w_step = _weight_baselines(s_table)
    val = s_receipt["validation"]
    # Traders.
    diag = {d["target_name"]: d for d in s_receipt["target_diagnostics"]}
    big = [
        d["estimate"] / d["target"]
        for name, d in diag.items()
        if name.startswith("hmrc_vat_population_sector/") and d["target"] >= 1000
    ]
    band_rows = [
        d["estimate"] / d["target"]
        for name, d in diag.items()
        if name.startswith("hmrc_vat_population/") and d["target"] > 0
    ]
    group_et = q_step["E_over_T"].dropna()
    vat = _vat_bands(tax_step)
    f: dict[str, Any] = {
        "base registered in-frame mass": rec["base_registered_frame_mass"],
        "sweeps": rec["sweeps"],
        "M/N 47": float(q_step.loc[RETAIL, "M_over_N"]),
        "TVD counts": step_gate["distances"]["tvd_counts"],
        "TVD counts, ref": ref_gate["distances"]["tvd_counts"],
        "groups other than 47 inside 0.90-1.10": float(
            sum(0.90 <= q_step.loc[g, "M_over_N"] <= 1.10 for g in others)
        ),
        "largest |company share gap|": float(q_step["company_share_gap"].abs().max()),
        "sector rows E/T, divisions with T >= 1000, lowest": min(big),
        "sector rows E/T, divisions with T >= 1000, highest": max(big),
        "sector rows by group E/T, lowest": float(group_et.min()),
        "sector rows by group E/T, highest": float(group_et.max()),
        "sector score (not a test)": val["sector"],
        "trader rows by band E/T, lowest": min(band_rows),
        "trader rows by band E/T, highest": max(band_rows),
        "hmrc_bands score": val["hmrc_bands"],
        "largest |R - (E - O)| / N": float(q_step["flag_vs_solve_over_N"].max()),
        "six bands' sum / HMRC": _ratio(
            tax_step, "firm_vat", "hmrc_net_liability_six_target_bands"
        ),
        "all bands / liabilities": _ratio(
            tax_step, "firm_vat", "hmrc_net_liability_all_bands"
        ),
        "firm_vat in £1 to the threshold (£bn)": vat["£1_to_Threshold"]["firm_vat"]
        / 1e9,
        "p99 final/base": w_step["p99_final_over_base"],
        "max final/base": w_step["max_final_over_base"],
        "Kish": w_step["kish_effective_sample_size"],
        "ons_population score": val["ons_population"],
        "employment score": val["employment"],
        "corporation tax / liabilities": _ratio(
            tax_step, "corporation_tax", "hmrc_liabilities_fy"
        ),
        "EA claimants / HMRC": _ratio(
            tax_step, "employment_allowance_claimants", "hmrc_claimants"
        ),
        "EA cost / HMRC": _ratio(tax_step, "employment_allowance", "hmrc_cost"),
        "employees step / ref": tax_step["components"]["nic"]["employees"]
        / tax_ref["components"]["nic"]["employees"],
        "paybill / RTI pay": _ratio(tax_step, "firm_paybill", "paye_rti_aggregate_pay"),
        "employer NIC / cash incl. Class 1A": _ratio(
            tax_step, "firm_employer_ni", "cash_nic1_employer_including_class_1a"
        ),
        "NIC before EA / paybill": tax_step["components"]["nic"]["ni_before_allowance"]
        / tax_step["components"]["nic"]["paybill"],
        "levy / cash": _ratio(tax_step, "apprenticeship_levy", "cash"),
        "NNDR net / collectable": _ratio(
            tax_step, "firm_business_rates", "nndr_net_collectable_england"
        ),
        "NNDR gross / NNDR3 gross": _ratio(
            tax_step, "firm_business_rates", "nndr3_gross_rates_payable"
        ),
        "bank surcharge": tax_step["components"]["ct"]["bank_surcharge"],
        "RHL relief": tax_step["components"]["rates"][
            "retail_hospitality_leisure_rate_relief"
        ],
        "G largest multiplier, groups other than 47": float(
            max(v for g, v in step_gate["G"]["multipliers"].items() if g != RETAIL)
        ),
        "G p99 after": step_gate["G"]["baselines"]["p99_final_over_base"],
        "G residual set": list(step_gate["residual_set"]),
        "set C": rec["capped_divisions"],
        "set Z": rec["no_frame_row_divisions"],
        "set N": rec["negative_net_divisions"],
        "M/N by group, step": q_step["M_over_N"].to_dict(),
        "M/N by group, ref": q_ref["M_over_N"].to_dict(),
        "M by group, step": q_step["M"].to_dict(),
        "M by group, ref": q_ref["M"].to_dict(),
        "O by group, step": q_step["O"].to_dict(),
        "R/M by group, step": q_step["R_over_M"].to_dict(),
        "vat bands": {b: vat[b]["ratio"] for b in UK_FIRM_VAT_TARGET_BANDS},
        "weights ref": w_ref,
        "weights step": w_step,
        "validation step": val,
        "validation ref": r_receipt["validation"],
    }
    return f


def t_lines(seed: int, f: dict) -> dict[str, Any]:
    cell = CELL_A[seed]
    w = f["weights step"]
    out: dict[str, Any] = {}

    def line(name, value, limit, kind):
        margin = limit - value if kind == "max" else value - limit
        out[name] = {
            "value": value,
            "limit": limit,
            "margin": margin,
            "passes": margin >= 0,
        }

    line(
        "T1 p99",
        w["p99_final_over_base"],
        min(3.0, cell["p99_final_over_base"] + 0.25),
        "max",
    )
    line(
        "T2 max ratio", w["max_final_over_base"], 2 * cell["max_final_over_base"], "max"
    )
    line(
        "T3 Kish",
        w["kish_effective_sample_size"],
        0.85 * cell["kish_effective_sample_size"],
        "min",
    )
    val = f["validation step"]
    line("T4 hmrc_bands", val["hmrc_bands"], 0.9990, "min")
    line("T4 ons_population", val["ons_population"], 0.9985, "min")
    line("T4 employment", val["employment"], 0.9980, "min")
    sector_limit = f["validation ref"]["sector"] - 0.005  # ref is cell A (P1)
    out["T4 sector (not a test)"] = {
        "value": val["sector"],
        "limit": sector_limit,
        "margin": val["sector"] - sector_limit,
        "passes": None,
    }
    t5_fail = []
    for g in counts.UK_FIRM_INDUSTRY_GROUPS:
        if g == RETAIL:
            continue
        mn_s, mn_r = f["M/N by group, step"][g], f["M/N by group, ref"][g]
        closer = abs(mn_s - 1) <= abs(mn_r - 1)
        near = abs(f["M by group, step"][g] / f["M by group, ref"][g] - 1) <= 0.10
        if not ((closer or near) and mn_s <= 1.50):
            t5_fail.append(g)
    out["T5 groups"] = {"value": t5_fail, "passes": not t5_fail}
    vat_bad = {b: r for b, r in f["vat bands"].items() if not 0.95 <= r <= 1.05}
    six = f["six bands' sum / HMRC"]
    ct = f["corporation tax / liabilities"]
    ea = f["EA claimants / HMRC"]
    t6_ok = (
        not vat_bad
        and 0.97 <= six <= 1.03
        and 0.98 <= ct <= 1.02
        and 0.98 <= ea <= 1.02
    )
    out["T6 W6"] = {
        "value": {
            "bands outside 0.95-1.05": vat_bad,
            "six sum": six,
            "CT": ct,
            "EA claimants": ea,
        },
        "passes": t6_ok,
    }
    line("T7 TVD", f["TVD counts"], 0.5 * f["TVD counts, ref"], "max")
    out["passes"] = all(v["passes"] for k, v in out.items() if v["passes"] is not None)
    return out


def range_rows(seed: int, f: dict) -> list[dict[str, Any]]:
    rows = []

    def add(label, value, rng):
        low2, high2 = _twice(*rng)
        rows.append(
            {
                "seed": seed,
                "figure": label,
                "value": value,
                "range": rng,
                "in_range": rng[0] <= value <= rng[1],
                "outside_twice": not (low2 <= value <= high2),
            }
        )

    for label, rng in RANGES.items():
        add(label, f[label], rng)
    for g in SHORT_GROUPS:
        add(f"M/N {g}", f["M/N by group, step"][g], SHORT_RANGE)
    for g in counts.UK_FIRM_INDUSTRY_GROUPS:
        if g in SHORT_GROUPS or g == RETAIL:
            continue
        add(f"M/N {g}", f["M/N by group, step"][g], OTHER_RANGE)
    for band, ratio in f["vat bands"].items():
        add(f"firm_vat / HMRC {band}", ratio, VAT_BAND_RANGE)
    return rows


def unexpected_items(seed, f, rec, draw, tax_ref, tax_step, t) -> list[str]:
    items = []
    if tuple(f["set C"]) != SET_C:
        items.append(f"seed {seed}: set C {f['set C']} differs from {SET_C}")
    if tuple(f["set Z"]) != SET_Z:
        items.append(f"seed {seed}: set Z {f['set Z']} differs from {SET_Z}")
    if f["set N"]:
        items.append(f"seed {seed}: set N is not empty: {f['set N']}")
    if f["sweeps"] > 2000:
        items.append(f"seed {seed}: raking took {f['sweeps']} sweeps")
    for name, line in t.items():
        if name != "passes" and line["passes"] is False:
            items.append(f"seed {seed}: {name} fails")
    wr, ws = f["weights ref"], f["weights step"]
    if ws["p99_final_over_base"] > wr["p99_final_over_base"]:
        items.append(f"seed {seed}: p99 on step above ref")
    if ws["max_final_over_base"] > wr["max_final_over_base"]:
        items.append(f"seed {seed}: max ratio on step above ref")
    if f["M/N 47"] > f["M/N by group, ref"][RETAIL]:
        items.append(f"seed {seed}: retail M/N above ref")
    for g, v in f["M/N by group, step"].items():
        if g != RETAIL and not 0.75 <= v <= 1.35:
            items.append(f"seed {seed}: group {g} M/N {v:.3f} outside 0.75-1.35")
    if f["sector rows E/T, divisions with T >= 1000, lowest"] < 0.95 or (
        f["sector rows E/T, divisions with T >= 1000, highest"] > 1.05
    ):
        items.append(f"seed {seed}: a large division's sector row more than 5% off")
    for label, row in draw.items():
        if _rel(row["registered_weight"], row["count"]) > 0.002:
            items.append(f"seed {seed}: band {label} registered weight >0.2% off")
        if (
            label != "£1m_to_£10m"
            and row["cells_at_whole_weight"] > row["cells_with_rows"] / 4
        ):
            items.append(f"seed {seed}: band {label} has >1/4 cells at whole weight")
    for key, label in (
        ("employees", "employees"),
        ("paybill", "paybill"),
        ("ni_after_allowance", "NIC"),
    ):
        if (
            tax_step["components"]["nic"][key]
            < 0.98 * tax_ref["components"]["nic"][key]
        ):
            items.append(f"seed {seed}: {label} more than 2% below ref")
    for total, basis in (
        ("corporation_tax", "hmrc_liabilities_fy"),
        ("employment_allowance_claimants", "hmrc_claimants"),
    ):
        a, b = _ratio(tax_step, total, basis), _ratio(tax_ref, total, basis)
        if abs(a / b - 1) > 0.01:
            items.append(f"seed {seed}: {total} moved more than 1% from ref")
    if f["bank surcharge"] != 0 or f["RHL relief"] != 0:
        items.append(f"seed {seed}: bank surcharge or RHL relief not exactly 0")
    return items


def t9b_verdict(
    figs: dict, gates: dict, table_step: dict, receipts: dict, table12
) -> dict:
    others = [g for g in counts.UK_FIRM_INDUSTRY_GROUPS if g != RETAIL]
    needed = not all(
        all(0.90 <= f["M/N by group, step"][g] <= 1.10 for g in others)
        for f in figs.values()
    )
    sets = {seed: tuple(g["residual_set"]) for seed, g in gates.items()}
    union = None
    if len(set(sets.values())) > 1:
        union = tuple(sorted({x for s in sets.values() for x in s}))
        gates = {
            seed: gate(table_step[seed], receipts[seed], table12, union, seed)
            for seed in gates
        }
    per_seed = {seed: g["G"]["verdict"] for seed, g in gates.items()}
    if not needed:
        overall = "T9b: not run, not needed (T9a builds)"
    elif all(v["open"] for v in per_seed.values()):
        overall = "T9b may be pre-registered, starting from T9a's step builds"
    else:
        overall = "T9b: not run, gate shut (T9a builds)"
    return {
        "overall": overall,
        "needed": needed,
        "residual_sets": sets,
        "union": union,
        "per_seed": per_seed,
    }


# --- output -------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.reset_index().to_dict(orient="records"))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _f(x: Any) -> str:
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        return f"{x:,.4f}" if abs(x) < 1000 else f"{x:,.0f}"
    return str(x)


def render(out: dict) -> str:
    lines: list[str] = []
    say = lines.append
    say("# T9a fit report: VAT registration by sector (tool output)")
    say("")
    say(f"- commit: {out['commit']}; status: {out['status']}")
    say(
        f"- R8: {'holds' if out['R8']['holds'] else 'FAILS'}; changed: {out['R8']['changed']}"
    )
    for seed, p in out["P"].items():
        say(f"- seed {seed}:")
        for name, v in p.items():
            say(
                f"  - {name}: {'holds' if v['holds'] else 'FAILS'}; {v.get('detail', '')}"
            )
            for note in v.get("notes", []):
                say(f"    - {note}")
    for stop in out["stops"]:
        say(f"- STOP {stop}")
    if not out.get("figures"):
        return "\n".join(lines) + "\n"
    say("")
    say("## Pre-solve record")
    for seed, rec in out["records"].items():
        say(
            f"- seed {seed}: set C {rec['capped_divisions']} (excess {_f(rec['capped_excess'])}); "
            f"set Z {rec['no_frame_row_divisions']} ({_f(rec['no_frame_row_traders'])}); "
            f"set N {rec['negative_net_divisions']} (surplus {_f(rec['negative_net_surplus'])}); "
            f"sweeps {rec['sweeps']}; largest misses {rec['largest_division_miss']:.2e} / "
            f"{rec['largest_band_miss']:.2e}"
        )
        for label, b in rec["bands"].items():
            say(
                f"  - {label}: H {_f(b['hmrc_count'])}, c {_f(b['target'])} "
                f"(c/H {b['target'] / b['hmrc_count']:.4f}), a {b['factor']:.6f}"
            )
        ks = [
            r["factor"]
            for r in rec["divisions"].values()
            if r["factor"] not in (None, 0.0)
        ]
        say(
            f"  - k over uncapped divisions with k > 0: {min(ks):.4f} to {max(ks):.4f} (ratio {max(ks) / min(ks):.2f})"
        )
    say("")
    say("## Class T (the pass line)")
    say("| Line | 42 | 43 | 44 |")
    say("|---|---|---|---|")
    names = [n for n in next(iter(out["T"].values())) if n != "passes"]
    for name in names:
        cells = []
        for seed in out["T"]:
            v = out["T"][seed][name]
            mark = (
                "not a test"
                if v["passes"] is None
                else ("passes" if v["passes"] else "FAILS")
            )
            if "margin" in v:
                cells.append(f"{_f(v['value'])} (limit {_f(v['limit'])}; {mark})")
            else:
                cells.append(f"{v['value']} ({mark})")
        say(f"| {name} | " + " | ".join(cells) + " |")
    say(
        "| **T9a** | "
        + " | ".join("passes" if out["T"][s]["passes"] else "FAILS" for s in out["T"])
        + " |"
    )
    say("")
    say("## Figures beside their ranges")
    say("| Seed | Figure | Value | Range | In range | Outside twice |")
    say("|---|---|---|---|---|---|")
    for r in out["ranges"]:
        say(
            f"| {r['seed']} | {r['figure']} | {_f(r['value'])} | {r['range']} | "
            f"{'yes' if r['in_range'] else 'NO'} | {'YES' if r['outside_twice'] else 'no'} |"
        )
    say("")
    say("## Group counts (M / N) against ONS Table 12")
    groups = list(counts.UK_FIRM_INDUSTRY_GROUPS)
    say("| Group | " + " | ".join(f"ref {s} | step {s}" for s in out["figures"]) + " |")
    say("|---|" + "---|---|" * len(out["figures"]))
    for g in groups:
        cells = []
        for f in out["figures"].values():
            cells += [
                f"{f['M/N by group, ref'][g]:.3f}",
                f"{f['M/N by group, step'][g]:.3f}",
            ]
        say(f"| {g} | " + " | ".join(cells) + " |")
    say("")
    say("## Tax totals, step against ref (T2's baseline)")
    say("| Total | " + " | ".join(f"ref {s} | step {s}" for s in out["taxes"]) + " |")
    say("|---|" + "---|---|" * len(out["taxes"]))
    keys = list(next(iter(out["taxes"].values()))["ref"]["totals"])
    for key in keys:
        cells = []
        for t in out["taxes"].values():
            cells += [
                _f(t["ref"]["totals"][key]["value"]),
                _f(t["step"]["totals"][key]["value"]),
            ]
        say(f"| {key} | " + " | ".join(cells) + " |")
    say("")
    say("## Gate arithmetic G on step and the T9b verdict")
    for seed, g in out["gates"].items():
        v = g["G"]["verdict"]
        say(
            f"- seed {seed}: residual {list(g['residual_set'])}; p99 after G "
            f"{v['W1']['value']:.4f} (limit {v['W1']['limit']:.5f}); max {v['W2']['value']:.3f}; "
            f"Kish {v['W3']['value']:,.0f}; {'open' if v['open'] else 'shut: ' + str(v['failing'])}"
        )
    say(f"- **{out['t9b']['overall']}**")
    say("")
    say("## Surprises (outside range)")
    for r in out["ranges"]:
        if not r["in_range"]:
            say(
                f"- seed {r['seed']}: {r['figure']} = {_f(r['value'])} outside {r['range']}"
            )
    say("")
    say("## Unexpected (report at once)")
    for item in out["unexpected"]:
        say(f"- {item}")
    say("")
    say(f"Exit code {out['exit']}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--t2-ref", type=Path, required=True)
    parser.add_argument("--t2-records", type=Path, required=True)
    parser.add_argument("--t2b-results", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--peuk-check", action="store_true")
    args = parser.parse_args(argv)
    out_dir = args.out or args.builds / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean, dirty, commit = clean_tree()
    if not clean:
        print(
            f"refused: uncommitted changes under packages/ or tools/:\n{dirty}",
            file=sys.stderr,
        )
        return 2
    out: dict[str, Any] = {"commit": commit, "R8": r8(), "P": {}, "stops": []}
    print(f"commit {commit}", file=sys.stderr)
    if not out["R8"]["holds"]:
        out["status"] = "R8 fails"
        out["exit"] = 2
        (out_dir / "vat_registration_by_sector_report.md").write_text(render(out))
        return 2

    provenance_path = args.builds / "report" / "provenance.json"
    if args.report_only:
        if not provenance_path.exists():
            print("refused: no provenance.json", file=sys.stderr)
            return 2
        provenance = json.loads(provenance_path.read_text())
    else:
        made = make_builds(args.builds, args.seeds, commit)
        provenance = made["provenance"]
        out["stops"] += made["stops"]
    out["provenance"] = provenance

    data = read_uk_firm_source_data(PROCESSED)
    from microcosm.build.uk_runtime.firm_generation import (
        _hmrc_band_targets_for_vintage,
    )

    bands = _hmrc_band_targets_for_vintage(data.hmrc_population_band, VINTAGE)
    hmrc_counts = np.asarray([bands[b] for b in HMRC_BAND_COLUMNS], dtype=np.float64)
    table12 = pd.read_csv(TABLE12, dtype={"industry_group": str})
    t2 = json.loads(args.t2_records.read_text())
    t2b = json.loads(args.t2b_results.read_text())

    loaded: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        p: dict[str, Any] = {}
        try:
            r_table, r_receipt, r_sha = load(args.builds, seed, "ref")
            s_table, s_receipt, s_sha = load(args.builds, seed, "step")
        except FileNotFoundError as error:
            out["stops"].append(f"seed {seed}: missing build: {error}")
            out["P"][seed] = p
            continue
        for name, sha in (("ref", r_sha), ("step", s_sha)):
            known = provenance["builds"].get(f"{seed}/{name}", {}).get("sha256")
            if known != sha:
                out["stops"].append(
                    f"seed {seed} {name}: sha256 not in provenance.json"
                )
        p["P1"] = {"holds": r_sha == REF_SHA256[seed], "detail": r_sha}
        base = _weight_baselines(r_table)
        p["P2"] = {
            "holds": base["rows"] == CELL_A[seed]["rows"]
            and all(
                _rel(base[k], v) <= TOL for k, v in CELL_A[seed].items() if k != "rows"
            ),
            "detail": {k: base[k] for k in CELL_A[seed]},
        }
        same_cols = all(
            r_table[c].equals(s_table[c])
            for c in (
                "firm_id",
                "base_weight",
                "in_frame",
                "firm_sic_division",
                "firm_turnover",
                "firm_input_costs",
            )
        )
        names_r = [
            (d["target_name"], d["target"]) for d in r_receipt["target_diagnostics"]
        ]
        names_s = [
            (d["target_name"], d["target"]) for d in s_receipt["target_diagnostics"]
        ]
        p["P3"] = {
            "holds": len(r_table) == len(s_table) and same_cols and names_r == names_s,
            "detail": f"rows {len(r_table)} / {len(s_table)}; columns equal {same_cols}; targets equal {names_r == names_s}",
        }
        if KEY not in s_receipt:
            p["P4"] = {"holds": False, "detail": "no record on step"}
            out["P"][seed] = p
            continue
        p4_out = p4(s_table, s_receipt, data, hmrc_counts)
        prop = p4_out.pop("propensity")
        p["P4"] = p4_out
        p["P5"] = p5(s_table, s_receipt, hmrc_counts, prop)
        tax_ref = tax_record(r_table)
        tax_step = tax_record(s_table)
        p["P6"] = {**p6(tax_ref, t2[str(seed)]["uk_firm_tax_totals"]), "detail": ""}
        ref_gate = gate(r_table, r_receipt, table12, None, seed)
        p["P7"] = {**p7(ref_gate, t2b, seed), "detail": ""}
        out["P"][seed] = p
        loaded[seed] = {
            "ref": (r_table, r_receipt),
            "step": (s_table, s_receipt),
            "tax_ref": tax_ref,
            "tax_step": tax_step,
            "ref_gate": ref_gate,
        }

    all_hold = (
        not out["stops"]
        and len(loaded) == len(args.seeds)
        and all(v["holds"] for p in out["P"].values() for v in p.values())
    )
    if not all_hold:
        out["status"] = "not run: an R or P condition fails or a stop fired"
        out["exit"] = 2
        report = render(out)
        (out_dir / "vat_registration_by_sector_report.md").write_text(report)
        (out_dir / "vat_registration_by_sector_results.json").write_text(
            json.dumps(_jsonable({k: v for k, v in out.items()}), indent=2) + "\n"
        )
        print(report)
        return 2

    out["figures"], out["T"], out["ranges"], out["unexpected"] = {}, {}, [], []
    out["records"], out["taxes"], out["gates"] = {}, {}, {}
    for seed, run in loaded.items():
        s_table, s_receipt = run["step"]
        step_gate = gate(s_table, s_receipt, table12, None, seed)
        f = seed_figures(
            seed,
            run["ref"],
            run["step"],
            run["tax_ref"],
            run["tax_step"],
            run["ref_gate"],
            step_gate,
        )
        t = t_lines(seed, f)
        rows = range_rows(seed, f)
        rec = s_receipt[KEY]
        out["figures"][seed] = f
        out["T"][seed] = t
        out["ranges"] += rows
        out["records"][seed] = {k: v for k, v in rec.items() if k != "draw"} | {
            "draw": rec["draw"]
        }
        out["taxes"][seed] = {"ref": run["tax_ref"], "step": run["tax_step"]}
        out["gates"][seed] = step_gate
        out["unexpected"] += unexpected_items(
            seed, f, rec, rec["draw"]["bands"], run["tax_ref"], run["tax_step"], t
        )
        out["unexpected"] += [
            f"seed {seed}: {r['figure']} = {_f(r['value'])} outside twice {r['range']}"
            for r in rows
            if r["outside_twice"]
        ]
        if f["G residual set"] not in (["47"], []):
            out["unexpected"].append(
                f"seed {seed}: G residual set {f['G residual set']}"
            )
    passes = {seed: t["passes"] for seed, t in out["T"].items()}
    if len(set(passes.values())) > 1:
        out["unexpected"].append(f"seeds disagree on the pass line: {passes}")
    out["t9b"] = t9b_verdict(
        out["figures"],
        out["gates"],
        {s: loaded[s]["step"][0] for s in loaded},
        {s: loaded[s]["step"][1] for s in loaded},
        table12,
    )
    verdicts = {s: v["open"] for s, v in out["t9b"]["per_seed"].items()}
    if out["t9b"]["needed"] and len(set(verdicts.values())) > 1:
        out["unexpected"].append(f"seeds disagree on the gate: {verdicts}")
    passed = all(passes.values())
    out["status"] = "T9a passes, P8 pending" if passed else "T9a fails a class T line"
    out["exit"] = 0 if passed else 3

    if args.peuk_check:
        results = [
            {
                "seed": s,
                "step": {"receipt": {"uk_firm_tax_totals": out["taxes"][s]["step"]}},
            }
            for s in loaded
        ]
        out["P8"] = peuk_check(results, args.builds)

    report = render(out)
    (out_dir / "vat_registration_by_sector_report.md").write_text(report)
    slim = {k: v for k, v in out.items() if k not in ("gates",)}
    slim["gates"] = {s: {k: v for k, v in g.items()} for s, g in out["gates"].items()}
    (out_dir / "vat_registration_by_sector_results.json").write_text(
        json.dumps(_jsonable(slim), indent=2) + "\n"
    )
    print(report)
    return out["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
