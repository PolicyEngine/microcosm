#!/usr/bin/env python3
"""Acceptance report for the light UK firm sample (microcosm#1705; pre-registered).

Follows the pre-registration in the notes folder
(``tier2-light-sample-preregistration.md``; Opus, standing in for Fable). It
never builds and never runs policyengine-uk. It reads one saved firm table
(the parent) and a parquet of policyengine-uk's per-firm taxes on it (baseline
and 11 reforms, one row per firm in the table's order), draws one sample per
seed with the build's own step, and compares each sample's weighted totals
with the parent's.

An output's **95% range** is ``|bias| + 1.96 x standard deviation`` over the
draws, as a share of the parent's value. The rule has six lines:

1. seven tax totals within 1%;
2. four reforms asked for within 3%;
3. seven more reforms within 5%, or GBP 5m if larger;
4. payers of each tax within 2%;
5. each tax by employer size within 5%, by industry and by region within 10%:
   cells with at least 2% of the tax, 95% of which must hold;
6. eight reforms with thresholds between the refit's cells within 5%.

It also checks the doubles the step uses against policyengine-uk's columns,
the plain formulas behind line 6 against five policyengine-uk reforms, each
draw, the released file, and policyengine-uk's own run on that file. The
checks made on the thinned builds (the default build unchanged, the adapter's
matrix) are read from ``--build-checks``.

Draws are kept with the hashes of what they came from, and ``--report-only``
refuses draws from anything else. A seed on which ``select_exact_k`` runs out
of tries is recorded and replaced by the next unused seed; a draw the step
refuses is recorded and fails.

Exit codes: 0, the pre-registered run is complete and every check and line
holds; 3, it is complete and a check or line fails; 4, it is not the
pre-registered run or a part is missing, whatever the lines say; 2, an
exception.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime.firm_light_sample import (
    UK_FIRM_LIGHT_MAX_WEIGHT_RATIO,
    UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN,
    UK_FIRM_LIGHT_PROBABILITY_COLUMN,
    UK_FIRM_LIGHT_RECEIPT_FILE,
    UK_FIRM_LIGHT_TABLE_FILE,
    design_uk_firm_light_sample,
    draw_uk_firm_light_sample,
    write_uk_firm_light_sample,
)
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles

TAXES = {
    "VAT": "firm_vat",
    "Employer NIC before EA": "firm_employer_ni_before_allowance",
    "Employer NIC after EA": "firm_employer_ni",
    "Employment Allowance": "employment_allowance",
    "Apprenticeship levy": "apprenticeship_levy",
    "Corporation tax": "corporation_tax",
    "Business rates": "firm_business_rates",
}
ASKED_REFORMS = {
    "VAT threshold 90k to 100k": ("vat_100k", "firm_vat"),
    "Employer NIC 13.8% to 15%": ("nic_15pct", "firm_employer_ni"),
    "EA 5,000 to 10,500": ("ea_10500", "firm_employer_ni"),
    "Levy allowance 15k to 10k": ("levy_allow_10k", "apprenticeship_levy"),
}
EXTRA_REFORMS = {
    "VAT threshold 90k to 85k": ("vat_85k", "firm_vat"),
    "Levy allowance 15k to 20k": ("levy_allow_20k", "apprenticeship_levy"),
    "Secondary threshold 9,100 to 5,000": ("nic_st_5000", "firm_employer_ni"),
    "EA limit removed, claims restored": (
        "ea_limit_removed_claims_restored",
        "firm_employer_ni",
    ),
    "CT main rate 25% to 26%": ("ct_main_26", "corporation_tax"),
    "CT lower limit 50k to 60k": ("ct_lower_limit_60k", "corporation_tax"),
    "Small business rate relief 15k/20k": (
        "sbrr_full_15k_taper_20k",
        "firm_business_rates",
    ),
}
LINES = {
    "1 tax totals": 0.01,
    "2 asked reforms": 0.03,
    "3 extra reforms": 0.05,
    "4 payers": 0.02,
    "6 between-cell reforms": 0.05,
}
MONEY_FLOOR = 5e6
MONEY_FLOOR_LINES = ("3 extra reforms",)
BREAKDOWNS = {"size": 0.05, "industry": 0.10, "region": 0.10}
CELL_SHARE = 0.02
CELLS_MEETING = 0.95
PREREGISTERED = {"rows": 200_000, "first_seed": 4001, "draws": 20}
MAX_SAMPLER_STOPS = 5
SAMPLER_STOP = "Sampford rejection sampling exhausted"
#: Checks an accepted run must have; the first is read, the last needs its file.
REQUIRED_CHECKS = (
    "builds",
    "doubles",
    "formulas",
    "draws",
    "released_file",
    "released_policyengine_uk",
)
BUILD_CHECKS = (
    "C1_default_files_unchanged",
    "C1_build_equals_tool",
    "C2_adapter_matrix_same_bits",
)
#: Without ``:(glob)`` and ``/**`` git matches no file and sees no change.
SOURCES = ":(glob)packages/*/src/**"
REPOSITORY = Path(__file__).resolve().parents[1]
DOUBLES_TOLERANCE = 1e-6
FORMULA_TOLERANCE = 1e-3
RELEASED_TOLERANCE = 1e-6


def between_cell_formulas(parent: pd.DataFrame, taxes: pd.DataFrame):
    """Reform effects from plain formulas, for thresholds policyengine-uk did not run."""

    def base(name: str) -> np.ndarray:
        return taxes[f"base.{name}"].to_numpy(np.float64)

    paybill = parent["firm_paybill"].to_numpy(np.float64)
    profit = np.maximum(parent["firm_taxable_trading_profit"].to_numpy(np.float64), 0)
    supplies = parent["firm_standard_rated_supplies"].to_numpy(np.float64)
    voluntary = parent["firm_vat_voluntarily_registered"].to_numpy(bool)
    credit = base("firm_rd_expenditure_credit")
    nic = base("firm_employer_ni_before_allowance")
    claims = base("employment_allowance") > 0

    def vat(threshold: float) -> np.ndarray:
        leaves = (supplies > 90e3) & (supplies <= threshold) & ~voluntary
        return -base("firm_vat") * leaves

    def levy(allowance: float) -> np.ndarray:
        due = 0.005 * paybill
        return np.maximum(due - allowance, 0) - np.maximum(due - 15e3, 0)

    def ct_due(lower: float, upper: float) -> np.ndarray:
        tax = np.where(
            profit <= lower,
            0.19 * profit,
            np.where(
                profit >= upper, 0.25 * profit, 0.25 * profit - 0.015 * (upper - profit)
            ),
        )
        return np.maximum(tax - credit, 0)

    def ct(lower: float, upper: float) -> np.ndarray:
        return ct_due(lower, upper) - ct_due(50e3, 250e3)

    def allowance(amount: float) -> np.ndarray:
        return np.where(claims, np.minimum(5e3, nic) - np.minimum(amount, nic), 0.0)

    return vat, levy, ct, allowance


def measures(
    parent: pd.DataFrame, taxes: pd.DataFrame
) -> list[tuple[str, str, np.ndarray, np.ndarray | None, list[str]]]:
    """``(line, output, value per firm, cell code or None, cell labels)``."""

    def column(name: str) -> np.ndarray:
        return taxes[name].to_numpy(np.float64)

    def effect(reform: str, tax: str) -> np.ndarray:
        return column(f"{reform}.{tax}") - column(f"base.{tax}")

    out = []
    for name, tax in TAXES.items():
        out.append(("1 tax totals", name, column(f"base.{tax}"), None, []))
        payers = (column(f"base.{tax}") > 0).astype(np.float64)
        out.append(("4 payers", name, payers, None, []))
    for line, reforms in (
        ("2 asked reforms", ASKED_REFORMS),
        ("3 extra reforms", EXTRA_REFORMS),
    ):
        for name, (reform, tax) in reforms.items():
            out.append((line, name, effect(reform, tax), None, []))
    vat, levy, ct, allowance = between_cell_formulas(parent, taxes)
    for name, values in {
        "VAT threshold 90k to 92.5k": vat(92.5e3),
        "VAT threshold 90k to 95k": vat(95e3),
        "VAT threshold 90k to 120k": vat(120e3),
        "Levy allowance 15k to 12.5k": levy(12.5e3),
        "Levy allowance 15k to 17k": levy(17e3),
        "CT lower limit 50k to 55k": ct(55e3, 250e3),
        "CT upper limit 250k to 225k": ct(50e3, 225e3),
        "EA 5,000 to 7,500": allowance(7.5e3),
    }.items():
        out.append(("6 between-cell reforms", name, values, None, []))
    size = np.searchsorted([9, 49, 249], parent["firm_employees"], side="left")
    industry, industries = pd.factorize(
        parent["firm_sic_section"].astype(str), sort=True
    )
    region, regions = pd.factorize(parent["firm_region"].astype(str), sort=True)
    for name, tax in TAXES.items():
        values = column(f"base.{tax}")
        out.append(("size", name, values, size, ["0-9", "10-49", "50-249", "250+"]))
        out.append(("industry", name, values, industry, list(industries)))
        out.append(("region", name, values, region, list(regions)))
    return out


def totals(blocks, weight: np.ndarray, index: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for line, output, values, code, labels in blocks:
        v = values if index is None else values[index]
        if code is None:
            rows.append((line, output, "", float(v @ weight)))
            continue
        c = code if index is None else code[index]
        sums = np.bincount(c, weights=v * weight, minlength=len(labels))
        rows.extend(
            (line, output, label, float(total))
            for label, total in zip(labels, sums, strict=True)
        )
    return pd.DataFrame(rows, columns=["line", "output", "cell", "value"])


def judge(parent: pd.DataFrame, draws: pd.DataFrame) -> dict[str, Any]:
    """The six lines, from the parent's totals and every draw's.

    Every draw must hold every output of the parent once, all of them finite.
    """

    keys = ["line", "output", "cell"]
    outputs = pd.MultiIndex.from_frame(parent[keys])
    if outputs.has_duplicates or not np.isfinite(parent["value"]).all():
        raise ValueError("The parent's totals are repeated or not finite.")
    if not np.isfinite(draws["value"]).all():
        raise ValueError("A draw has a total that is not finite.")
    for seed, rows in draws.groupby("seed"):
        seen = pd.MultiIndex.from_frame(rows[keys])
        if seen.has_duplicates or set(seen) != set(outputs):
            raise ValueError(f"Seed {seed}'s totals are not the parent's outputs.")
    joined = draws.merge(parent, on=keys, suffixes=("", "_parent"), validate="m:1")
    joined["error"] = joined["value"] / joined["value_parent"] - 1
    summary = (
        joined.groupby(keys, sort=False)
        .agg(
            parent=("value_parent", "first"),
            bias=("error", "mean"),
            sd=("error", "std"),
            largest=("error", lambda e: float(e.abs().max())),
        )
        .reset_index()
    )
    # One draw has no spread, and a zero total no error: neither can pass.
    summary["range95"] = (summary["bias"].abs() + 1.96 * summary["sd"]).fillna(np.inf)
    record: dict[str, Any] = {"lines": {}, "outputs": [], "cells": []}
    for line, tolerance in LINES.items():
        rows = summary[summary["line"] == line].copy()
        rows["tolerance"] = tolerance
        if line in MONEY_FLOOR_LINES:
            rows["tolerance"] = np.maximum(tolerance, MONEY_FLOOR / rows.parent.abs())
        rows["holds"] = rows["range95"] <= rows["tolerance"]
        rows["only_by_gbp_5m"] = rows["holds"] & ~(rows["range95"] <= tolerance)
        record["lines"][line] = {
            "outputs": len(rows),
            "failing": rows.loc[~rows["holds"], "output"].tolist(),
            "only_by_gbp_5m": rows.loc[rows["only_by_gbp_5m"], "output"].tolist(),
            "worst": rows.loc[rows["range95"].idxmax(), "output"],
            "worst_range95": float(rows["range95"].max()),
            "holds": bool(rows["holds"].all()),
        }
        record["outputs"] += rows.drop(columns="cell").to_dict("records")
    for kind, tolerance in BREAKDOWNS.items():
        rows = summary[summary["line"] == kind].copy()
        share = rows["parent"].abs() / rows.groupby("output")["parent"].transform(
            lambda p: p.abs().sum()
        )
        rows = rows[share >= CELL_SHARE]
        holds = rows["range95"] <= tolerance
        worst = rows.loc[rows["range95"].idxmax()]
        record["lines"][f"5 by {kind}"] = {
            "cells": len(rows),
            "share_holding": float(holds.mean()),
            "failing": [
                f"{row.output}/{row.cell}" for row in rows[~holds].itertuples()
            ],
            "worst": f"{worst.output}/{worst.cell}",
            "worst_range95": float(worst.range95),
            "holds": bool(holds.mean() >= CELLS_MEETING),
        }
        record["cells"] += rows.assign(tolerance=tolerance, holds=holds).to_dict(
            "records"
        )
    record["holds"] = all(line["holds"] for line in record["lines"].values())
    return record


def check_doubles(parent: pd.DataFrame, taxes: pd.DataFrame) -> dict[str, Any]:
    doubles = uk_firm_tax_doubles(parent)
    weight = parent["firm_weight"].to_numpy(np.float64)
    out: dict[str, Any] = {}
    for name, tax in TAXES.items():
        ours = doubles[tax].astype(np.float64)
        theirs = taxes[f"base.{tax}"].to_numpy(np.float64)
        out[name] = {
            "relative_gap": float(abs(ours @ weight / (theirs @ weight) - 1)),
            "largest_row_gap_gbp": float(np.abs(ours - theirs).max()),
        }
    holds = all(entry["relative_gap"] <= DOUBLES_TOLERANCE for entry in out.values())
    return {"taxes": out, "holds": holds}


def check_formulas(parent: pd.DataFrame, taxes: pd.DataFrame) -> dict[str, Any]:
    vat, levy, ct, allowance = between_cell_formulas(parent, taxes)
    weight = parent["firm_weight"].to_numpy(np.float64)
    out = {}
    for values, (reform, tax) in (
        (vat(100e3), ("vat_100k", "firm_vat")),
        (levy(10e3), ("levy_allow_10k", "apprenticeship_levy")),
        (levy(20e3), ("levy_allow_20k", "apprenticeship_levy")),
        (ct(60e3, 250e3), ("ct_lower_limit_60k", "corporation_tax")),
        (allowance(10.5e3), ("ea_10500", "firm_employer_ni")),
    ):
        theirs = (
            taxes[f"{reform}.{tax}"].to_numpy(np.float64)
            - taxes[f"base.{tax}"].to_numpy(np.float64)
        ) @ weight
        out[reform] = {
            "formula_gbp": float(values @ weight),
            "policyengine_uk_gbp": float(theirs),
            "relative_gap": float(abs(values @ weight / theirs - 1)),
        }
    holds = all(entry["relative_gap"] <= FORMULA_TOLERANCE for entry in out.values())
    return {"reforms": out, "holds": holds}


def check_draw(table: pd.DataFrame, rows: int) -> dict[str, Any]:
    probability = table[UK_FIRM_LIGHT_PROBABILITY_COLUMN].to_numpy()
    parent_weight = table[UK_FIRM_LIGHT_PARENT_WEIGHT_COLUMN].to_numpy()
    weight = table["firm_weight"].to_numpy()
    kept = probability == 1.0
    ratio = weight[~kept] / (parent_weight[~kept] / probability[~kept])
    out = {
        "rows": len(table),
        "always_kept_rows": int(kept.sum()),
        "always_kept_at_parent_weight": bool(
            np.array_equal(weight[kept], parent_weight[kept])
        ),
        "largest_ratio": float(ratio.max()),
        "smallest_ratio": float(ratio.min()),
    }
    out["holds"] = bool(
        out["rows"] == rows
        and table["firm_id"].is_unique
        and out["always_kept_at_parent_weight"]
        and out["largest_ratio"] <= UK_FIRM_LIGHT_MAX_WEIGHT_RATIO * (1 + 1e-6)
        and weight.min() > 0
    )
    return out


def check_released(
    peuk: dict[str, Any], table: pd.DataFrame, parent: pd.DataFrame, taxes: pd.DataFrame
) -> dict[str, Any]:
    """policyengine-uk on the released file against the same rows' stored taxes."""

    index = np.searchsorted(parent["firm_id"], table["firm_id"])
    weight = table["firm_weight"].to_numpy()
    out = {}
    for name in taxes.columns:
        if name.endswith("registered"):
            continue
        stored = float(taxes[name].to_numpy(np.float64)[index] @ weight)
        ran = float(peuk["totals"][name])
        out[name] = {
            "policyengine_uk_gbp": ran,
            "row_sum_gbp": stored,
            "relative_gap": abs(ran / stored - 1) if stored else abs(ran),
        }
    holds = peuk["rows"] == len(table) and all(
        entry["relative_gap"] <= RELEASED_TOLERANCE for entry in out.values()
    )
    return {"totals": out, "holds": bool(holds)}


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=REPOSITORY,
        check=False,
        capture_output=True,
        text=True,
    )


def _commit() -> str:
    status = _git("status", "--porcelain", "--", "packages", "tools")
    if status.returncode or status.stdout.strip():
        raise ValueError("There are uncommitted changes under packages/ or tools/.")
    return _git("rev-parse", "HEAD").stdout.strip()


def _sources_unchanged_since(commit: str) -> bool:
    """Whether every package source is the same at ``commit`` and now."""

    return _git("diff", "--quiet", commit, "HEAD", "--", SOURCES).returncode == 0


def check_builds(path: Path) -> dict[str, Any]:
    """The thinned builds' checks, if the sources have not changed since."""

    saved = json.loads(path.read_text())
    unchanged = _sources_unchanged_since(saved["commit"])
    return {
        **saved,
        "sources_unchanged_since": unchanged,
        "holds": unchanged
        and all(saved["checks"].get(name) is True for name in BUILD_CHECKS),
    }


def _digest(table: pd.DataFrame) -> str:
    """One hash over a sample's firms and their weights."""

    digest = hashlib.sha256(table["firm_id"].to_numpy(np.int64).tobytes())
    digest.update(table["firm_weight"].to_numpy(np.float64).tobytes())
    return digest.hexdigest()


def make_draws(
    parent: pd.DataFrame, blocks, provenance: dict[str, Any], out: Path
) -> None:
    """Draw until ``draws`` seeds are used, saving after each one."""

    design = design_uk_firm_light_sample(parent, rows=provenance["rows"])
    frames: list[pd.DataFrame] = []
    used: list[dict[str, Any]] = []
    stopped: list[int] = []
    seed = provenance["first_seed"]
    while len(used) < provenance["draws"]:
        started = time.time()
        try:
            table, receipt = draw_uk_firm_light_sample(design, seed=seed)
        except RuntimeError as error:
            if SAMPLER_STOP not in str(error) or len(stopped) == MAX_SAMPLER_STOPS:
                raise
            stopped.append(seed)
        except ValueError as error:
            used.append({"seed": seed, "refused": str(error), "holds": False})
        else:
            index = np.searchsorted(parent["firm_id"], table["firm_id"])
            weight = table["firm_weight"].to_numpy()
            frames.append(totals(blocks, weight, index).assign(seed=seed))
            used.append(
                {
                    "seed": seed,
                    **check_draw(table, provenance["rows"]),
                    "digest": _digest(table),
                    "largest_weight": receipt["output"]["largest_weight"],
                    "effective_sample_size": receipt["output"]["effective_sample_size"],
                    "largest_target_miss": receipt["largest_target_miss"],
                    "targets_off_by_over_1pct": {
                        t["name"]: t["miss"]
                        for t in receipt["targets"]
                        if abs(t["miss"]) > 0.01
                    },
                    "targets_not_refitted": [
                        t["name"] for t in receipt["targets"] if not t["refitted"]
                    ],
                    "seconds": round(time.time() - started, 1),
                }
            )
            print(json.dumps(used[-1]), file=sys.stderr, flush=True)
            pd.concat(frames).to_parquet(out / "draws.parquet", index=False)
        saved = {"provenance": provenance, "sampler_stops": stopped, "draws": used}
        (out / "draws.json").write_text(json.dumps(saved, indent=1) + "\n")
        seed += 1


def target_misses(used: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every target off by more than 1% in any draw, worst first."""

    misses: dict[str, list[float]] = {}
    for entry in used:
        for name, miss in entry.get("targets_off_by_over_1pct", {}).items():
            misses.setdefault(name, []).append(miss)
    return sorted(
        (
            {"name": name, "draws": len(found), "largest": max(found, key=abs)}
            for name, found in misses.items()
        ),
        key=lambda entry: -abs(entry["largest"]),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").unlink(missing_ok=True)
    released = args.out / "released"
    commit = _commit()
    parent = pd.read_parquet(args.firms)
    taxes = pd.read_parquet(args.tax_columns)
    if len(parent) != len(taxes):
        raise ValueError(
            f"{args.tax_columns} has {len(taxes)} rows and the parent {len(parent)}."
        )
    settings = {
        "rows": args.rows,
        "first_seed": args.first_seed,
        "draws": args.draws,
    }
    provenance = {
        **settings,
        "parent_sha256": sha256_file(args.firms),
        "tax_columns_sha256": sha256_file(args.tax_columns),
    }
    blocks = measures(parent, taxes)
    if not args.report_only:
        make_draws(parent, blocks, {**provenance, "commit": commit}, args.out)
    saved = json.loads((args.out / "draws.json").read_text())
    differs = [k for k, v in provenance.items() if saved["provenance"].get(k) != v]
    if differs:
        raise ValueError(f"The saved draws differ from what was asked in {differs}.")
    if not _sources_unchanged_since(saved["provenance"]["commit"]):
        raise ValueError("The package sources have changed since the draws.")
    used = saved["draws"]
    completed = [entry for entry in used if "refused" not in entry]
    if len(used) != args.draws or len(completed) < 2:
        raise ValueError(
            f"{len(used)} of {args.draws} draws are saved; {len(completed)} completed."
        )
    if not args.report_only or not (released / UK_FIRM_LIGHT_RECEIPT_FILE).exists():
        # The released file comes from the build's own writer, from the file.
        write_uk_firm_light_sample(
            args.firms, released, rows=args.rows, seed=completed[0]["seed"]
        )
    draws = pd.read_parquet(args.out / "draws.parquet")
    if sorted(draws["seed"].unique()) != [entry["seed"] for entry in completed]:
        raise ValueError("The saved totals are not the saved draws' seeds.")
    table = pd.read_parquet(released / UK_FIRM_LIGHT_TABLE_FILE)
    receipt = json.loads((released / UK_FIRM_LIGHT_RECEIPT_FILE).read_text())

    checks: dict[str, Any] = {
        "doubles": check_doubles(parent, taxes),
        "formulas": check_formulas(parent, taxes),
        "draws": {"holds": all(entry["holds"] for entry in used)},
        "released_file": {
            "holds": bool(
                receipt["parent"]["sha256"] == provenance["parent_sha256"]
                and receipt["seed"] == completed[0]["seed"]
                and receipt["output"]["sha256"]
                == sha256_file(released / UK_FIRM_LIGHT_TABLE_FILE)
                and _digest(table) == completed[0]["digest"]
            )
        },
    }
    if args.build_checks is not None:
        checks["builds"] = check_builds(args.build_checks)
    if args.released_peuk is not None:
        checks["released_policyengine_uk"] = check_released(
            json.loads(args.released_peuk.read_text()), table, parent, taxes
        )
    missing = [name for name in REQUIRED_CHECKS if name not in checks]
    if settings != PREREGISTERED:
        missing.append(f"the pre-registered settings {PREREGISTERED}")
    rule = judge(totals(blocks, parent["firm_weight"].to_numpy(np.float64)), draws)
    holds = rule["holds"] and all(check["holds"] for check in checks.values())
    return {
        "verdict": "INCOMPLETE" if missing else "PASS" if holds else "FAIL",
        "missing": missing,
        "judged_at_commit": commit,
        "parent": {"file": str(args.firms), "rows": len(parent)},
        "draws_saved": saved,
        "released": {
            "seed": receipt["seed"],
            "sha256": receipt["output"]["sha256"],
            "targets": len(receipt["targets"]),
            "dropped_targets": receipt["dropped_targets"],
        },
        "target_misses_over_1pct": target_misses(used),
        "checks": checks,
        "rule": rule,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--firms", type=Path, required=True)
    parser.add_argument("--tax-columns", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=PREREGISTERED["rows"])
    parser.add_argument("--first-seed", type=int, default=PREREGISTERED["first_seed"])
    parser.add_argument("--draws", type=int, default=PREREGISTERED["draws"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-checks", type=Path)
    parser.add_argument("--released-peuk", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        record = run(args)
    except Exception as error:  # noqa: BLE001 - one line, never exit 1
        print(f"stop ({type(error).__name__}): {error}", file=sys.stderr)
        return 2
    (args.out / "report.json").write_text(
        json.dumps(record, indent=1, sort_keys=True, default=float) + "\n"
    )
    for name, check in record["checks"].items():
        print(f"check {name}: {'holds' if check['holds'] else 'FAILS'}")
    for name, line in record["rule"]["lines"].items():
        print(
            f"line {name}: {'holds' if line['holds'] else 'FAILS'}; worst "
            f"{line['worst']} {line['worst_range95']:.2%}; failing {line['failing']}"
            + (
                f"; only by the 5m line {line['only_by_gbp_5m']}"
                if line.get("only_by_gbp_5m")
                else ""
            )
        )
    for entry in record["target_misses_over_1pct"]:
        print(
            f"target {entry['name']}: off by over 1% in {entry['draws']} draws, "
            f"most {entry['largest']:+.1%}"
        )
    for seed in record["draws_saved"]["sampler_stops"]:
        print(f"seed {seed}: the sampler ran out of tries; replaced")
    print(
        f"{record['verdict']}" + (f"; missing {m}" if (m := record["missing"]) else "")
    )
    return {"PASS": 0, "FAIL": 3, "INCOMPLETE": 4}[record["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
