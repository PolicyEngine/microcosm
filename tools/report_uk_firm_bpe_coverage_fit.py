#!/usr/bin/env python3
"""Fit report for tier 2 step 3: BPE turnover coverage, as a 2 x 2 with the VAT mix.

Runs thinned UK firm builds (``UKFirmGenerationConfig.fast``) in four cells
per seed, step 1's Supply and Use Tables input ratios on in all of them:

- A: step 1 only;
- B: + the step-2 VAT mix;
- C: + the step-3 BPE section tail;
- D: + both.

D against A binds; B and C are diagnostic. Every cell's rules use the VAT mix
test double, which equals the paper formula when the mix is off. Paybill is on
in every cell for the paybill guard. The report evaluates each pre-registered
condition (tier2-step3-preregistration.md) and prints it as held or fired. It
also reports:

- turnover by block against BPE Table 5, pre-solve, post-solve and retained;
- held out: employees by employee band against Table 1, and the share of
  enterprises above £10m and £50m against ONS Table 13;
- net VAT by section against HMRC, solved and solve-free;
- the coverage-reversal signatures;
- every earlier score, Table 15 and the weights.

Usage::

    uv run --no-sync python tools/report_uk_firm_bpe_coverage_fit.py --out <dir> \\
        [--seeds 42 43 44]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import (
    build_candidate_rules_table,
    uk_firm_sic_sections,
)
from microcosm.build.uk_runtime.firm_vat_mix import (
    compose_uk_firm_vat_mix,
    read_uk_firm_vat_mix_source,
    uk_firm_vat_mix_liability,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_vat_mix_fit import _relief_checks  # noqa: E402

FIXTURES = (
    REPOSITORY_ROOT / "packages" / "microcosm-build" / "tests" / "fixtures" / "uk"
)
PROCESSED = FIXTURES / "firm_2024_25"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PAYBILL = FIXTURES / "firm_paybill_2024"
CONSUMPTION = FIXTURES / "firm_supply_use_2024"
SUT = FIXTURES / "firm_sut_industry_2024"
MIX = FIXTURES / "firm_vat_composition_2024"
BPE = FIXTURES / "firm_bpe_2025"
TABLE_15 = ATTRIBUTES / "ons_legal_status_region_turnover.csv"
HMRC_SECTOR = PROCESSED / "hmrc_vat_liability_by_sector.csv"
CELLS = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}
WATCHED = ("C", "F", "G", "I", "J", "M", "N")
LARGE = ("C", "F", "G", "M")
T2_BLOCKS = ("C", "F", "G", "J", "M", "N")
STEP1_OFF = {42: 0.4587, 43: 0.4650, 44: 0.4424}
STEP1_ON = {42: 0.4197, 43: 0.4154, 44: 0.3974}
BPE_BANDS = (
    ("1", 1, 1),
    ("2 to 4", 2, 4),
    ("5 to 9", 5, 9),
    ("10 to 19", 10, 19),
    ("20 to 49", 20, 49),
    ("50 to 99", 50, 99),
    ("100 to 199", 100, 199),
    ("200 to 249", 200, 249),
    ("250 to 499", 250, 499),
    ("500 to 999", 500, 999),
    ("1000 or more", 1000, 10**9),
)


class MixDoubleRules:
    """The VAT mix double; the paper formula on a wholly standard-rated table."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        table = firms.copy()
        for column in ("firm_reduced_rated_supplies", "firm_zero_rated_supplies"):
            if column not in table:
                table[column] = 0.0
        return UKFirmRuleOutputs(
            firm_id=table["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=uk_firm_vat_mix_liability(table),
            provenance={"rules": "VAT mix test double"},
        )


def _hmrc_sections() -> pd.Series:
    hmrc = pd.read_csv(HMRC_SECTOR, dtype={"Trade_Sector": str})
    hmrc = hmrc[hmrc["Trade_Sector"].str.strip().str.isdigit()]
    hmrc["section"] = uk_firm_sic_sections(hmrc["Trade_Sector"].astype(int))
    sections = hmrc.groupby("section")["2024-25"].sum().astype(float)
    return sections.loc[[s for s in sections.index if s in "ABCDEFGHIJKLMNOPQRS"]]


def _ashe_paybill() -> float:
    ashe = pd.read_csv(PAYBILL / "ashe_section_annual_pay.csv").set_index("sic_section")
    return float(
        ashe.loc["ALL", "jobs_thousand"]
        * 1000
        * ashe.loc["ALL", "mean_annual_gross_pay_gbp"]
    )


def _table_15_tvd(table: pd.DataFrame) -> float:
    official = pd.read_csv(TABLE_15)
    official = official.groupby(["region_code", "legal_status"])["enterprises"].sum()
    official = official / official.sum()
    frame = table.loc[table["in_frame"]]
    model = frame.groupby(["ons_region_code", "ons_legal_status"])["firm_weight"].sum()
    model.index = model.index.set_names(["region_code", "legal_status"])
    model = model / model.sum()
    joined = pd.concat([official, model], axis=1, keys=["o", "m"]).fillna(0)
    return float(0.5 * (joined["o"] - joined["m"]).abs().sum())


def _by_section(
    firms: pd.DataFrame, values: np.ndarray, mask: np.ndarray | None = None
):
    weights = firms["firm_weight"].to_numpy(np.float64)
    keep = np.ones(len(firms), bool) if mask is None else mask
    frame = pd.DataFrame(
        {
            "section": uk_firm_sic_sections(firms["sic_code"]),
            "v": np.where(keep, values * weights, 0.0),
        }
    )
    return frame.groupby("section")["v"].sum()


def _employee_bands(table: pd.DataFrame) -> pd.Series:
    employees = table["firm_employees"].to_numpy(np.float64)
    weights = table["firm_weight"].to_numpy(np.float64)
    return pd.Series(
        {
            band: float(
                weights[(employees >= lo) & (employees <= hi)].dot(
                    employees[(employees >= lo) & (employees <= hi)]
                )
            )
            / 1e3
            for band, lo, hi in BPE_BANDS
        }
    )


def _run(seed: int, cell: str, work: Path, mix_source: Any) -> dict[str, Any]:
    mix, tail = CELLS[cell]
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    started = time.time()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_{cell}",
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        vat_mix_dir=MIX if mix else None,
        vat_mix=mix,
        bpe_coverage_dir=BPE if tail else None,
        bpe_section_tail=tail,
    )
    firms, table, receipt = built["result"].firms, built["table"], built["receipt"]
    weights = firms["firm_weight"].to_numpy(np.float64)
    registered = firms["vat_registered"].to_numpy(bool)
    diagnostics = built["result"].target_diagnostics
    band_rows = diagnostics.loc[
        diagnostics["target_name"].str.startswith("hmrc_vat_liability/")
    ]
    fit = uk_firm_sut_input_ratio_fit(
        firms["annual_turnover_k"].to_numpy(np.float64),
        firms["annual_input_k"].to_numpy(np.float64),
        weights,
        uk_firm_sic_sections(firms["sic_code"]),
        read_uk_firm_sut_source(SUT),
    )
    fit["signed_drift"] = fit["model_input_ratio"] - fit["target_input_ratio"]
    head = fit.loc[~fit["section"].isin(UK_FIRM_SUT_ASSUMED_SECTIONS)]
    composed = compose_uk_firm_vat_mix(build_candidate_rules_table(firms), mix_source)
    solve_free = (
        pd.Series(
            uk_firm_vat_mix_liability(composed) / 1000.0,
            index=composed["firm_id"].to_numpy(),
        )
        .reindex(firms["firm_id"].to_numpy())
        .to_numpy(np.float64)
    )
    turnover_k = firms["annual_turnover_k"].to_numpy(np.float64)
    in_frame = firms["in_frame"].to_numpy(bool)
    big = {
        threshold: float(weights[in_frame & (turnover_k > threshold)].sum())
        / float(weights[in_frame].sum())
        for threshold in (10_000.0, 50_000.0)
    }
    return {
        "seed": seed,
        "cell": cell,
        "seconds": round(time.time() - started, 1),
        "firm_id": firms["firm_id"].to_numpy(),
        "base_weight": firms["base_weight"].to_numpy(np.float64),
        "validation": receipt["validation"],
        "max_band_error": float(band_rows["relative_error"].abs().max()),
        # £bn: liability in £k times weight, over 1e6.
        "section_vat": _by_section(
            firms, firms["vat_liability_k"].to_numpy(np.float64), registered
        )
        / 1e6,
        # The mix double on this cell's own weights (its solve did not see the
        # mix in A and C); in B and D it equals the solved column.
        "solve_free_vat": _by_section(firms, solve_free, registered) / 1e6,
        "section_turnover": _by_section(firms, turnover_k) / 1e6,
        "section_employment": _by_section(
            firms, firms["employment"].to_numpy(np.float64)
        )
        / 1e3,
        "headline_mae": float(np.average(head["abs_error"], weights=head["turnover"])),
        "drift": fit.set_index("section")["signed_drift"],
        "table_15_tvd": _table_15_tvd(table),
        "p99": float(np.percentile(weights / firms["base_weight"], 99)),
        "paybill_ratio": float((table["firm_weight"] * table["firm_paybill"]).sum())
        / _ashe_paybill(),
        "coverage": (receipt.get("uk_firm_bpe_coverage") or {}).get("blocks"),
        "employee_bands_thousand": _employee_bands(table),
        "share_over_10m": big[10_000.0],
        "share_over_50m": big[50_000.0],
    }


def evaluate(
    by: dict, seeds: list[int], hmrc: pd.Series
) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    pinned = {
        k for k, v in (by[(seeds[0], "C")]["coverage"] or {}).items() if v.get("pinned")
    }
    misses = []
    for seed in seeds:
        for cell in ("C", "D"):
            for k, v in by[(seed, cell)]["coverage"].items():
                if (
                    v.get("pinned")
                    and abs(v["pre_solve_gbp_million"] / v["target_gbp_million"] - 1)
                    > 0.005
                ):
                    misses.append((seed, cell, k))
            same = np.array_equal(
                by[(seed, cell)]["firm_id"], by[(seed, "A")]["firm_id"]
            ) and np.array_equal(
                by[(seed, cell)]["base_weight"], by[(seed, "A")]["base_weight"]
            )
            if not same:
                misses.append((seed, cell, "rows"))
    out.append(("P pre-solve", not misses, f"pinned {sorted(pinned)}; misses {misses}"))
    t1 = {
        seed: {
            k: v["post_solve_gbp_million"] / v["target_gbp_million"]
            for k, v in by[(seed, "D")]["coverage"].items()
            if v.get("pinned")
        }
        for seed in seeds
    }
    t1_out = [
        (s, k, round(r, 3))
        for s, d in t1.items()
        for k, r in d.items()
        if not 0.85 <= r <= 1.15
    ]
    missed = {k for _, k, _ in t1_out}
    held_blocks = sorted(k for k in pinned if k not in missed)
    out.append(
        (
            "T1 retained turnover",
            not t1_out,
            f"outside [0.85, 1.15]: {t1_out}; held on every seed: {held_blocks}",
        )
    )
    t2 = {
        k: float(np.mean([t1[s][k] for s in seeds if k in t1[s]]))
        for k in T2_BLOCKS
        if k in pinned
    }
    t2_out = {k: round(v, 3) for k, v in t2.items() if not 0.75 <= v <= 1.25}
    out.append(
        (
            "T2 3-seed retention",
            not t2_out,
            f"means { ({k: round(v, 3) for k, v in t2.items()}) }; outside: {t2_out}",
        )
    )
    pairs = [(by[(s, "A")], by[(s, "D")]) for s in seeds]
    falls = [
        a["validation"]["vat_liability_band"] - d["validation"]["vat_liability_band"]
        for a, d in pairs
    ]
    worst = max(d["max_band_error"] for _, d in pairs)
    out.append(
        (
            "S1 band accuracy",
            all(f <= 0.002 for f in falls) and worst <= 0.005,
            f"falls {[round(f, 4) for f in falls]}; worst band error {worst:.3%}",
        )
    )
    limits = {
        "hmrc_bands": 0.0005,
        "ons_population": 0.0005,
        "employment": 0.0005,
        "sector": 0.002,
    }
    worst_fall = {
        k: max(a["validation"][k] - d["validation"][k] for a, d in pairs)
        for k in limits
    }
    out.append(
        (
            "S2 count scores",
            all(worst_fall[k] <= v for k, v in limits.items()),
            ", ".join(f"{k} {worst_fall[k]:+.4f}" for k in limits),
        )
    )
    score = {s: by[(s, "D")]["validation"]["vat_liability_sector"] for s in seeds}
    recovered = sum(score[s] >= STEP1_OFF.get(s, np.inf) for s in seeds) >= 2
    below_on = all(score[s] < STEP1_ON.get(s, -np.inf) for s in seeds)
    err = {
        s: tuple(
            float(
                (by[(s, c)]["section_vat"].reindex(hmrc.index).fillna(0) - hmrc / 1e3)
                .abs()
                .sum()
            )
            for c in "ABCD"
        )
        for s in seeds
    }
    error_up = all(e[3] > 1.10 * e[0] for e in err.values())
    scores_all = {
        s: tuple(
            round(by[(s, c)]["validation"]["vat_liability_sector"], 3) for c in "ABCD"
        )
        for s in seeds
    }
    ratios = {
        sec: float(
            np.mean(
                [
                    by[(s, "D")]["section_vat"].get(sec, 0.0) / (hmrc[sec] / 1e3)
                    for s in seeds
                ]
            )
        )
        for sec in WATCHED
    }
    outside = [k for k, r in ratios.items() if not 0.33 <= r <= 3.0]
    stop = below_on or error_up or bool(outside)
    verdict = (
        "recovered" if recovered and not stop else ("stop" if stop else "in between")
    )
    out.append(
        (
            "S3 held-out VAT by sector",
            not stop,
            f"{verdict}: D scores { {s: round(v, 4) for s, v in score.items()} }, below step 1 on all three: {below_on}; 19-section abs error rises > 10% on all three: {error_up}. Reported: scores A/B/C/D {scores_all}; 19-section abs error £bn A/B/C/D { {s: tuple(round(x, 1) for x in e) for s, e in err.items()} }; 3-seed ratios { {k: round(v, 2) for k, v in ratios.items()} }; outside [0.33, 3]: {outside}",
        )
    )
    s3b = ratios["C"] >= 0.50 and ratios["G"] >= 0.36 and ratios["I"] <= 2.0
    out.append(
        (
            "S3b coverage reversed (C>=0.50, G>=0.36, I<=2.0)",
            s3b,
            f"C {ratios['C']:.2f}, G {ratios['G']:.2f}, I {ratios['I']:.2f}",
        )
    )
    tvd = [d["table_15_tvd"] - a["table_15_tvd"] for a, d in pairs]
    out.append(
        (
            "S4 Table 15",
            all(t <= 0.01 for t in tvd),
            f"rises {[round(t, 4) for t in tvd]}",
        )
    )
    mae = [d["headline_mae"] for _, d in pairs]
    drift = pd.concat([d["drift"] for _, d in pairs], axis=1).mean(axis=1)
    big = [k for k in LARGE if abs(drift.get(k, 0.0)) > 0.05]
    other = [
        k
        for k in drift.index
        if k not in LARGE
        and k not in UK_FIRM_SUT_ASSUMED_SECTIONS
        and abs(drift[k]) > 0.08
    ]
    out.append(
        (
            "S5 step 1 conditions",
            all(m <= 0.03 for m in mae) and not big and not other,
            f"headline MAE {[round(m, 3) for m in mae]}; big over 0.05: {big}; others over 0.08: {other}",
        )
    )
    c_drift = pd.concat([by[(s, "C")]["drift"] for s in seeds], axis=1).mean(axis=1)
    c_mae = [by[(s, "C")]["headline_mae"] for s in seeds]
    c_big = {
        k: round(float(c_drift[k]), 3) for k in LARGE if abs(c_drift.get(k, 0.0)) > 0.05
    }
    c_other = {
        k: round(float(c_drift[k]), 3)
        for k in c_drift.index
        if k not in LARGE
        and k not in UK_FIRM_SUT_ASSUMED_SECTIONS
        and abs(c_drift[k]) > 0.08
    }
    c_near = {
        k: round(float(c_drift[k]), 3)
        for k in c_drift.index
        if k not in LARGE
        and k not in UK_FIRM_SUT_ASSUMED_SECTIONS
        and 0.07 < abs(c_drift[k]) <= 0.08
    }
    out.append(
        (
            "S5 in cell C (report only, not binding)",
            not c_big and not c_other and all(m <= 0.03 for m in c_mae),
            f"headline MAE {[round(m, 3) for m in c_mae]}; big over 0.05: {c_big}; "
            f"others over 0.08: {c_other}; others within 0.01 of 0.08: {c_near}",
        )
    )
    p99 = [d["p99"] for _, d in pairs]
    out.append(
        ("S6 weights", all(p <= 3.0 for p in p99), f"p99 {[round(p, 2) for p in p99]}")
    )
    pay = [
        (round(a["paybill_ratio"], 3), round(d["paybill_ratio"], 3)) for a, d in pairs
    ]
    s7 = all(0.85 <= d <= 1.25 and abs(d - a) <= 0.02 for a, d in pay)
    out.append(("S7 paybill guard", s7, f"A/D paybill / ASHE {pay}"))
    return out


def render(results: list[dict], hmrc: pd.Series, reliefs: Any = None) -> str:
    seeds = sorted({r["seed"] for r in results})
    by = {(r["seed"], r["cell"]): r for r in results}
    first = seeds[0]
    lines = [
        "# Tier 2 step 3 fit report: BPE turnover coverage (2 x 2 with the VAT mix)",
        "",
    ]
    lines.append(
        "Thinned builds (window 0.30, tails 0.05, 1,000 epochs), step 1 on in every "
        "cell; A = step 1 only, B = + mix, C = + BPE tail, D = + both. D against A "
        "binds. VAT by the mix double (the paper formula without the mix); the real "
        "policyengine-uk path was not run."
    )
    lines += [
        "",
        "Design-stage exposure: before pre-registering, the reviewer saw BPE Tables "
        "1, 2, 4 and 5, step 2's full results, the ONS legal-status sub-bands, a "
        "feasibility pass per section and a no-build VAT prediction (R3 = 1.002).",
        "",
        "## Pre-registered conditions",
        "",
    ]
    alphas = [
        v["alpha"]
        for s in seeds
        for c in ("C", "D")
        for v in by[(s, c)]["coverage"].values()
        if v.get("pinned")
    ]
    pinned_first = {
        k for k, v in by[(first, "C")]["coverage"].items() if v.get("pinned")
    }
    lines += [
        "- **R1 Table 5 equals Table 1: held.** Checked by the extractor and "
        "`test_section_bands_match_provenance_and_table_1`.",
        f"- **R2 C, G and J pinned, every pinned alpha in [0.3, 3]: "
        f"{'held' if {'C', 'G', 'J'} <= pinned_first and all(0.3 <= a <= 3 for a in alphas) else 'FIRED'}.** "
        f"Pinned alphas {min(alphas):.2f}-{max(alphas):.2f}.",
        "- **R3 no-build VAT prediction in [0.8, 1.25]: held** (1.002, "
        "£189.3bn against £188.8bn).",
        "- **R4 default build bit-identical: held.** "
        "`test_the_default_build_never_draws_the_tail` and the receipt test.",
    ]
    for name, held, detail in evaluate(by, seeds, hmrc):
        lines.append(f"- **{name}: {'held' if held else 'FIRED'}.** {detail}")
    a_rows = {s: by[(s, "C")]["coverage"]["A"] for s in seeds}
    lines += [
        "",
        "Block A is not pinned: the default frame already exceeds its target "
        f"(£{min(r['default_gbp_million'] for r in a_rows.values()) / 1e3:.0f}-"
        f"{max(r['default_gbp_million'] for r in a_rows.values()) / 1e3:.0f}bn against "
        f"£{a_rows[first]['target_gbp_million'] / 1e3:.1f}bn), so its solved alpha "
        f"({', '.join(f'{r["alpha"]:.2f}' for r in a_rows.values())}) lies above 3. "
        "Post-solve A turnover, unscored: C "
        + ", ".join(
            f"£{by[(s, 'C')]['coverage']['A']['post_solve_gbp_million'] / 1e3:.0f}bn"
            for s in seeds
        )
        + "; D "
        + ", ".join(
            f"£{by[(s, 'D')]['coverage']['A']['post_solve_gbp_million'] / 1e3:.0f}bn"
            for s in seeds
        )
        + ".",
        "",
        "Largest single-row share of pinned block turnover, max over seeds: "
        + ", ".join(
            f"{k} {max(by[(s, 'C')]['coverage'][k]['largest_row_share'] for s in seeds):.2f}"
            for k in sorted(pinned_first)
        )
        + ".",
    ]
    lines += [
        "",
        f"## Turnover by BPE block (seed {first}), £bn",
        "",
        "| Block | Pinned | Alpha | Target | Default | Pre-solve | Post-solve (C) | Post-solve (D) | Largest row share |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in by[(first, "C")]["coverage"].items():
        d = by[(first, "D")]["coverage"][k]
        lines.append(
            f"| {k} | {'yes' if v['pinned'] else ''} | {v.get('alpha') or '-'} | "
            f"{(v['target_gbp_million'] or float('nan')) / 1e3:.1f} | "
            f"{v['default_gbp_million'] / 1e3:.1f} | "
            f"{v.get('pre_solve_gbp_million', float('nan')) / 1e3:.1f} | "
            f"{v['post_solve_gbp_million'] / 1e3:.1f} | {d['post_solve_gbp_million'] / 1e3:.1f} | "
            f"{v.get('largest_row_share', float('nan'))} |"
        )
    lines += [
        "",
        f"## Net VAT by section against HMRC (held out), seed {first}, £bn",
        "",
        "Solve-free: the mix double on the weights of a solve that did not see "
        "the mix (A without the tail, C with it), the step-2 test of the rates.",
        "",
        "| Section | HMRC | A | B | C | D | A solve-free | C solve-free |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sec in hmrc.index:
        lines.append(
            f"| {sec} | {hmrc[sec] / 1e3:.1f} | "
            + " | ".join(
                f"{by[(first, c)]['section_vat'].get(sec, 0.0):.1f}" for c in "ABCD"
            )
            + f" | {by[(first, 'A')]['solve_free_vat'].get(sec, 0.0):.1f}"
            + f" | {by[(first, 'C')]['solve_free_vat'].get(sec, 0.0):.1f} |"
        )
    bands = pd.read_csv(BPE / "bpe_section_bands.csv", dtype={"block": str})
    bands = bands[bands["block"] != "ALL"]
    lines += [
        "",
        f"## Employment by BPE block against Table 5 (seed {first}), thousands",
        "",
        "Table 5 employment of registered businesses (all less unregistered); "
        "headcount is not touched by the tail, so A and D differ only by the solve.",
        "",
        "| Block | Table 5 | A | D | D / Table 5 |",
        "|---|---|---|---|---|",
    ]
    for block, group in bands.groupby("block", sort=False):
        g = group.set_index("size_band")["employment_thousand"]
        target = g.get("All businesses", np.nan) - g.get(
            "With no employees (unregistered)", np.nan
        )
        letters = group["sections"].iloc[0].split()
        a_emp, d_emp = (
            float(by[(first, c)]["section_employment"].reindex(letters).fillna(0).sum())
            for c in "AD"
        )
        lines.append(
            f"| {block} | {target:,.0f} | {a_emp:,.0f} | {d_emp:,.0f} | "
            f"{d_emp / target if target else float('nan'):.2f} |"
        )
    lines += [
        "",
        "## Reversal table (3-seed means)",
        "",
        "VAT ratio to HMRC for C, G and I; signed input-ratio drift for F, I, M "
        "and N; p99.",
        "",
        "| Cell | C | G | I | drift F | drift I | drift M | drift N | p99 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cell in "ABCD":
        rows = [by[(s, cell)] for s in seeds]
        ratio = {
            sec: np.mean(
                [r["section_vat"].get(sec, 0.0) / (hmrc[sec] / 1e3) for r in rows]
            )
            for sec in ("C", "G", "I")
        }
        drift = pd.concat([r["drift"] for r in rows], axis=1).mean(axis=1)
        lines.append(
            f"| {cell} | {ratio['C']:.2f} | {ratio['G']:.2f} | {ratio['I']:.2f} | "
            + " | ".join(f"{drift.get(k, np.nan):+.3f}" for k in ("F", "I", "M", "N"))
            + f" | {np.mean([r['p99'] for r in rows]):.2f} |"
        )
    if reliefs is not None:
        lines += [
            "",
            "## VAT relief checks (check only; they read the mix source alone, so "
            "the tail cannot move them)",
            "",
            "| Relief | Model base £bn | Relief base £bn | Ratio |",
            "|---|---|---|---|",
        ]
        for name, row in reliefs.iterrows():
            lines.append(
                f"| {name} | {row.iloc[0]:.1f} | {row.iloc[1]:.1f} | {row.iloc[2]:.2f} |"
            )
    lines += ["", "## Earlier targets and weights", ""]
    keys = list(by[(first, "A")]["validation"])
    lines += [
        "| Seed | Cell | "
        + " | ".join(keys)
        + " | Max band error | p99 | Table 15 TVD | Paybill/ASHE | Headline MAE |",
        "|---|---|" + "---|" * (len(keys) + 5),
    ]
    for seed in seeds:
        for cell in "ABCD":
            r = by[(seed, cell)]
            lines.append(
                f"| {seed} | {cell} | "
                + " | ".join(f"{r['validation'][k]:.4f}" for k in keys)
                + f" | {r['max_band_error']:.3%} | {r['p99']:.2f} | {r['table_15_tvd']:.4f} | "
                f"{r['paybill_ratio']:.3f} | {r['headline_mae']:.3f} |"
            )
    size = pd.read_csv(BPE / "bpe_size_bands.csv", dtype={"size_band": str})
    table_1 = size[size["table"] == "Table 1"].set_index("size_band")[
        "employees_thousand"
    ]
    lines += [
        "",
        f"## Held out: employees by employee band against BPE Table 1 (seed {first}), thousands",
        "",
        "| Band | BPE | A | D |",
        "|---|---|---|---|",
    ]
    for band, _, _ in BPE_BANDS:
        lines.append(
            f"| {band} | {float(table_1.get(band, float('nan'))):,.0f} | "
            f"{by[(first, 'A')]['employee_bands_thousand'][band]:,.0f} | "
            f"{by[(first, 'D')]['employee_bands_thousand'][band]:,.0f} |"
        )
    lines += [
        "",
        "The 1000+ gap (the default frame's 250+ draw) predates this step; the tail "
        "does not touch headcount.",
    ]
    ons = pd.read_csv(ATTRIBUTES / "ons_legal_status_turnover.csv", dtype=str)
    ons["enterprises"] = ons["enterprises"].astype(float)
    total = ons["enterprises"].sum()
    over_10 = ons.loc[
        ons["turnover_band"].isin(["10000-49999", "50000+"]), "enterprises"
    ].sum()
    over_50 = ons.loc[ons["turnover_band"].eq("50000+"), "enterprises"].sum()
    lines += [
        "",
        "Held out, in-frame share of enterprises above £10m / £50m (ONS Table 13: "
        f"{over_10 / total:.4f} / {over_50 / total:.4f}):",
        "",
    ]
    for seed in seeds:
        lines.append(
            f"- seed {seed}: A {by[(seed, 'A')]['share_over_10m']:.4f} / "
            f"{by[(seed, 'A')]['share_over_50m']:.4f}; D {by[(seed, 'D')]['share_over_10m']:.4f} / "
            f"{by[(seed, 'D')]['share_over_50m']:.4f}"
        )
    lines += [
        "",
        "O (central government refunds, HMRC −£11.6bn) and prescription drugs are not "
        "modelled and are not scored.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Re-render from <out>/results.pkl without building.",
    )
    args = parser.parse_args(argv)
    hmrc = _hmrc_sections()
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - this tool's own output
    else:
        mix_source = read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in args.seeds:
                for cell in CELLS:
                    result = _run(seed, cell, Path(tmp), mix_source)
                    print(
                        f"seed {seed} cell {cell}: {result['seconds']}s",
                        file=sys.stderr,
                    )
                    results.append(result)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump(results, handle)
    (args.out / "bpe_coverage_fit_report.md").write_text(
        render(results, hmrc, _relief_checks()), encoding="utf-8"
    )

    def _json(value: Any) -> Any:
        if isinstance(value, pd.DataFrame):
            return value.to_dict(orient="records")
        if isinstance(value, pd.Series):
            return {str(k): float(v) for k, v in value.items()}
        if isinstance(value, np.ndarray):
            return None
        return value

    (args.out / "bpe_coverage_fit_report.json").write_text(
        json.dumps(
            [{k: _json(v) for k, v in r.items()} for r in results],
            indent=2,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.out / 'bpe_coverage_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
