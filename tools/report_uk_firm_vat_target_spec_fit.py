#!/usr/bin/env python3
"""Fit report for tier 2 step 3b: the VAT target specification, as a 2 x 2.

Runs thinned UK firm builds (``UKFirmGenerationConfig.fast``) in four cells
per seed. Step 1's input ratios and step 3b's O-out band targets are on in
every cell:

- A: step 1 + O-out;
- B: + the step-2 VAT mix;
- C: + the step-3 BPE tail + BPE block turnover targets;
- D: + all of them.

D against A binds. It evaluates each pre-registered condition
(tier2-step3b-preregistration.md) and reports the band VAT error and implied
rate by band, ``presolve_band_section`` (liability and registered turnover by HMRC
band and SIC section on base weights; turnover uses the solve's own
registration propensity, and each band's liability is scaled to the
solver's pre-solve total), block turnover, the O sensitivity run (cell D, seed 42, O pro
rata) and step 3's D beside 3b's. It reuses step 3's tool for the rules
double and the earlier scores.

Usage::

    uv run --no-sync python tools/report_uk_firm_vat_target_spec_fit.py --out <dir> \\
        [--seeds 42 43 44] [--o-rule top_band] [--step3-json <path>]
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
import torch

from microcosm.build.uk_runtime.firm_bpe_coverage import (
    read_uk_firm_bpe_coverage_source,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    HMRC_BAND_COLUMNS,
    VAT_LIABILITY_BANDS_CALIBRATED,
    UKFirmGenerationConfig,
    map_to_hmrc_band_indices,
)
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections
from microcosm.build.uk_runtime.firm_universe import registration_propensity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    BPE,
    CONSUMPTION,
    LARGE,
    MIX,
    PAYBILL,
    PROCESSED,
    STEP1_ON,
    SUT,
    WATCHED,
    MixDoubleRules,
    _ashe_paybill,
    _by_section,
    _hmrc_sections,
    _table_15_tvd,
)

CELLS = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}
#: Step 3's cell-A 19-section absolute VAT error, £bn (the S3 ceilings).
STEP3_A_ERROR = {42: 132.1, 43: 133.1, 44: 133.5}
TOP = "Greater_than_£10m"
O_OUT_TOTAL_M = 191_980.0


def _hmrc_counts() -> np.ndarray:
    table = pd.read_csv(PROCESSED / "hmrc_vat_population_by_turnover_band.csv")
    row = table[table["Financial_Year"] == "2024-25"].iloc[0]
    return np.array([float(row[band]) for band in HMRC_BAND_COLUMNS])


def _presolve_band_section(firms: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Liability and turnover by HMRC band x section on base weights (£m)."""

    turnover = firms["annual_turnover_k"].to_numpy(np.float64)
    base = firms["base_weight"].to_numpy(np.float64)
    band_idx = map_to_hmrc_band_indices(
        torch.as_tensor(turnover, dtype=torch.float32), threshold
    ).numpy()
    propensity = registration_propensity(
        band_idx, firms["in_frame"].to_numpy(bool), base, _hmrc_counts()
    )
    frame = pd.DataFrame(
        {
            "band": np.array(HMRC_BAND_COLUMNS, dtype=object)[band_idx],
            "section": uk_firm_sic_sections(firms["sic_code"]),
            # vat_liability_k is already zero for unregistered rows, so the
            # registered draw stands in for liability x propensity; render
            # scales each band to the solver's exact pre-solve total.
            "liability_m": firms["vat_liability_k"].to_numpy(np.float64) * base / 1e3,
            "turnover_m": turnover * propensity * base / 1e3,
        }
    )
    frame = frame[frame["band"].isin(VAT_LIABILITY_BANDS_CALIBRATED)]
    return frame.groupby(["band", "section"])[["liability_m", "turnover_m"]].sum()


def _scaled_presolve(result: dict) -> pd.DataFrame:
    """``presolve_band_section`` with each band's liability scaled to the
    solver's exact pre-solve band total (``band_initial_m``)."""

    table = result["presolve_band_section"].copy()
    totals = table["liability_m"].groupby(level="band").sum()
    for band in totals.index:
        exact = result["band_initial_m"][f"hmrc_vat_liability/{band}"]
        rows = table.index.get_level_values("band") == band
        if totals[band]:
            table.loc[rows, "liability_m"] *= exact / totals[band]
    return table


def _run(
    seed: int,
    cell: str,
    work: Path,
    o_rule: Any,
    coverage_source: Any,
) -> dict[str, Any]:
    mix, tail = CELLS[cell]
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    started = time.time()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work
        / f"seed{seed}_{cell}_{o_rule if isinstance(o_rule, str) else 'published'}",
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
        vat_bands_exclude_o=o_rule,
        bpe_block_turnover_targets=tail,
    )
    result, table, receipt = built["result"], built["table"], built["receipt"]
    firms = result.firms
    weights = firms["firm_weight"].to_numpy(np.float64)
    registered = firms["vat_registered"].to_numpy(bool)
    diagnostics = result.target_diagnostics.set_index("target_name")
    bands = diagnostics.loc[
        [f"hmrc_vat_liability/{b}" for b in VAT_LIABILITY_BANDS_CALIBRATED]
    ]
    block_rows = diagnostics.loc[diagnostics.index.str.startswith("dbt_bpe_turnover/")]
    fit = uk_firm_sut_input_ratio_fit(
        firms["annual_turnover_k"].to_numpy(np.float64),
        firms["annual_input_k"].to_numpy(np.float64),
        weights,
        uk_firm_sic_sections(firms["sic_code"]),
        read_uk_firm_sut_source(SUT),
    )
    fit["signed_drift"] = fit["model_input_ratio"] - fit["target_input_ratio"]
    head = fit.loc[~fit["section"].isin(UK_FIRM_SUT_ASSUMED_SECTIONS)]
    turnover_k = firms["annual_turnover_k"].to_numpy(np.float64)
    blocks = coverage_source.block_of(uk_firm_sic_sections(firms["sic_code"]))
    block_turnover = pd.Series(turnover_k * weights).groupby(blocks).sum() / 1e6
    presolve = _presolve_band_section(firms, float(config.vat_threshold))
    # Implied rate by band, post-solve, on the solve's own matrix rows.
    band_turnover = (
        pd.DataFrame(
            {
                "band": np.array(HMRC_BAND_COLUMNS, dtype=object)[
                    map_to_hmrc_band_indices(
                        torch.as_tensor(turnover_k, dtype=torch.float32),
                        float(config.vat_threshold),
                    ).numpy()
                ],
                "t": np.where(registered, turnover_k * weights, 0.0) / 1e3,
            }
        )
        .groupby("band")["t"]
        .sum()
    )
    return {
        "seed": seed,
        "cell": cell,
        "o_rule": o_rule,
        "seconds": round(time.time() - started, 1),
        "firm_id": firms["firm_id"].to_numpy(),
        "base_weight": firms["base_weight"].to_numpy(np.float64),
        "validation": receipt["validation"],
        "band_target_m": (bands["target"] / 1e3).to_dict(),
        "band_estimate_m": (bands["estimate"] / 1e3).to_dict(),
        "band_initial_m": (bands["initial_estimate"] / 1e3).to_dict(),
        "band_turnover_m": band_turnover.to_dict(),
        "block_target_m": (block_rows["target"] / 1e3).to_dict(),
        "block_initial_m": (block_rows["initial_estimate"] / 1e3).to_dict(),
        "block_estimate_m": (block_rows["estimate"] / 1e3).to_dict(),
        "block_turnover_bn": block_turnover.to_dict(),
        "presolve_band_section": presolve,
        "section_vat": _by_section(
            firms, firms["vat_liability_k"].to_numpy(np.float64), registered
        )
        / 1e6,
        "headline_mae": float(np.average(head["abs_error"], weights=head["turnover"])),
        "drift": fit.set_index("section")["signed_drift"],
        "table_15_tvd": _table_15_tvd(table),
        "p99": float(np.percentile(weights / firms["base_weight"], 99)),
        "paybill_ratio": float((table["firm_weight"] * table["firm_paybill"]).sum())
        / _ashe_paybill(),
        "pinned": sorted(
            k
            for k, v in (
                (receipt.get("uk_firm_bpe_coverage") or {}).get("blocks") or {}
            ).items()
            if v.get("pinned")
        ),
        "spec": receipt.get("uk_firm_vat_target_spec"),
    }


def evaluate(
    by: dict, seeds: list[int], hmrc: pd.Series, step3: Any = None
) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    # Class R, from the receipts (R1 and R3 are tests).
    sums = {s: sum(by[(s, "D")]["band_target_m"].values()) for s in seeds}
    same_blocks = True
    if step3 is not None:
        for s in seeds:
            old = next((r for r in step3 if r["seed"] == s and r["cell"] == "D"), None)
            if old is None:
                same_blocks = False
                continue
            expected = {
                k: v["target_gbp_million"]
                for k, v in old["coverage"].items()
                if v.get("pinned")
            }
            got = {
                k.split("/")[1]: v for k, v in by[(s, "D")]["block_target_m"].items()
            }
            same_blocks &= set(expected) == set(got) and all(
                abs(got[k] - expected[k]) < 0.5 for k in expected
            )
    out.append(
        (
            "R2 targets",
            all(abs(v - O_OUT_TOTAL_M) < 0.5 for v in sums.values())
            and (step3 is None or same_blocks),
            f"six-band O-out totals £m {sums}; block set and targets equal step 3's "
            f"D receipt: {'not checked' if step3 is None else same_blocks}; "
            f"block targets £bn "
            f"{ {k.split('/')[1]: round(v / 1e3, 1) for k, v in by[(seeds[0], 'D')]['block_target_m'].items()} }",
        )
    )
    p1 = [
        (s, c, k, round(by[(s, c)]["block_initial_m"][k] / v - 1, 4))
        for s in seeds
        for c in ("C", "D")
        for k, v in by[(s, c)]["block_target_m"].items()
        if abs(by[(s, c)]["block_initial_m"][k] / v - 1) > 0.005
    ]
    out.append(("P1 pre-solve block turnover within 0.5%", not p1, f"misses {p1}"))
    p2 = [
        (s, c)
        for s in seeds
        for c in "BCD"
        if not (
            np.array_equal(by[(s, c)]["firm_id"], by[(s, "A")]["firm_id"])
            and np.array_equal(by[(s, c)]["base_weight"], by[(s, "A")]["base_weight"])
        )
    ]
    out.append(
        (
            "P2 rows identical across cells",
            not p2,
            f"mismatches {p2}; the one-target O-out change is tested at test size",
        )
    )
    p3 = {s: sum(by[(s, "D")]["band_initial_m"].values()) / sums[s] for s in seeds}
    out.append(
        (
            "P3 pre-solve six-band VAT / O-out total in [0.80, 1.25] (D)",
            all(0.80 <= v <= 1.25 for v in p3.values()),
            f"{ {s: round(v, 3) for s, v in p3.items()} }",
        )
    )
    t1 = [
        (s, k.split("/")[1], round(by[(s, "D")]["block_estimate_m"][k] / v, 3))
        for s in seeds
        for k, v in by[(s, "D")]["block_target_m"].items()
        if not 0.95 <= by[(s, "D")]["block_estimate_m"][k] / v <= 1.05
    ]
    out.append(
        ("T1 post-solve block turnover in [0.95, 1.05]", not t1, f"outside: {t1}")
    )
    t2 = {}
    for s in seeds:
        pinned = set(by[(s, "D")]["pinned"])
        a, d = by[(s, "A")]["block_turnover_bn"], by[(s, "D")]["block_turnover_bn"]
        un_a = sum(v for k, v in a.items() if k not in pinned)
        un_d = sum(v for k, v in d.items() if k not in pinned)
        t2[s] = (un_d / un_a, d.get("A", 0.0) / a.get("A", np.nan))
    out.append(
        (
            "T2 unpinned turnover D/A in [0.75, 1.33]; block A D/A <= 1.5",
            all(0.75 <= u <= 1.33 and b <= 1.5 for u, b in t2.values()),
            f"(unpinned, A) { {s: (round(u, 3), round(b, 3)) for s, (u, b) in t2.items()} }",
        )
    )
    s1 = {}
    for s in seeds:
        r = by[(s, "D")]
        errors = {
            b: r["band_estimate_m"][f"hmrc_vat_liability/{b}"]
            / r["band_target_m"][f"hmrc_vat_liability/{b}"]
            - 1
            for b in VAT_LIABILITY_BANDS_CALIBRATED
        }
        total = (
            sum(r["band_estimate_m"].values()) / sum(r["band_target_m"].values()) - 1
        )
        s1[s] = (total, errors[TOP], max(abs(e) for e in errors.values()))
    out.append(
        (
            "S1 bands: total within 7.5%, top within 10%, none beyond 50%",
            all(
                abs(t) <= 0.075 and abs(top) <= 0.10 and worst <= 0.50
                for t, top, worst in s1.values()
            ),
            f"(total, top, worst) { {s: tuple(round(x, 4) for x in v) for s, v in s1.items()} }",
        )
    )
    pairs = [(by[(s, "A")], by[(s, "D")]) for s in seeds]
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
            ", ".join(f"{k} {worst_fall[k]:+.5f}" for k in limits)
            + " (worst fall, D - A, unrounded)",
        )
    )
    score = {s: by[(s, "D")]["validation"]["vat_liability_sector"] for s in seeds}
    floors = sum(score[s] >= STEP1_ON[s] for s in seeds) >= 2
    err = {
        s: {
            c: float(
                (by[(s, c)]["section_vat"].reindex(hmrc.index).fillna(0) - hmrc / 1e3)
                .abs()
                .sum()
            )
            for c in "ABCD"
        }
        for s in seeds
    }
    ceilings = all(err[s]["D"] <= STEP3_A_ERROR[s] for s in seeds)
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
    bounds = all(0.33 <= r <= 3.0 for r in ratios.values()) and (
        ratios["C"] >= 0.50 and ratios["G"] >= 0.36 and ratios["I"] <= 2.0
    )
    scores_all = {
        s: tuple(
            round(by[(s, c)]["validation"]["vat_liability_sector"], 3) for c in "ABCD"
        )
        for s in seeds
    }
    out.append(
        (
            "S3 held-out VAT by sector",
            floors and ceilings and bounds,
            f"floors on two seeds {floors} (D scores { {s: round(v, 4) for s, v in score.items()} }; "
            f"paired D - A { {s: round(score[s] - by[(s, 'A')]['validation']['vat_liability_sector'], 3) for s in seeds} }); "
            f"error ceilings {ceilings}; ratio bounds {bounds}. Scores A/B/C/D {scores_all}; "
            f"19-section abs error £bn A/B/C/D { {s: tuple(round(e[c], 1) for c in 'ABCD') for s, e in err.items()} }; "
            f"3-seed ratios { {k: round(v, 2) for k, v in ratios.items()} }",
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
    big = {k: round(float(drift[k]), 3) for k in LARGE if abs(drift.get(k, 0.0)) > 0.05}
    other = {
        k: round(float(drift[k]), 3)
        for k in drift.index
        if k not in LARGE
        and k not in UK_FIRM_SUT_ASSUMED_SECTIONS
        and abs(drift[k]) > 0.08
    }
    out.append(
        (
            "S5 step 1 conditions",
            all(m <= 0.03 for m in mae) and not big and not other,
            f"headline MAE {[round(m, 3) for m in mae]}; big over 0.05: {big}; others over 0.08: {other}",
        )
    )
    p99 = [d["p99"] for _, d in pairs]
    out.append(
        (
            "S6 weights",
            all(p <= 3.0 for p in p99),
            f"p99 D {[round(p, 2) for p in p99]}; B (mix only) "
            f"{[round(by[(s, 'B')]['p99'], 2) for s in seeds]}",
        )
    )
    pay = [
        (round(a["paybill_ratio"], 3), round(d["paybill_ratio"], 3)) for a, d in pairs
    ]
    out.append(
        (
            "S7 paybill guard",
            all(0.85 <= d <= 1.25 and abs(d - a) <= 0.02 for a, d in pay),
            f"A/D paybill / ASHE {pay}",
        )
    )
    return out


def render(
    results: list[dict],
    hmrc: pd.Series,
    sensitivity: dict | None,
    step3: Any,
    o_label: str,
) -> str:
    seeds = sorted({r["seed"] for r in results})
    by = {(r["seed"], r["cell"]): r for r in results}
    first = seeds[0]
    lines = [
        "# Tier 2 step 3b fit report: VAT target specification (2 x 2)",
        "",
        "Thinned builds (window 0.30, tails 0.05, 1,000 epochs), step 1 and O-out "
        "in every cell; A = step 1 + O-out, B = + mix, C = + tail + BPE block "
        "turnover targets, D = + all. D against A binds. VAT by the mix double; "
        "the real policyengine-uk path was not run.",
        "",
        f"O rule: {o_label} (assumed: HMRC publishes no sector x band table). "
        "Design-stage exposure: as listed in the pre-registration, plus a test-size "
        "smoke run of this tool used only to check the code.",
        "",
        'Post hoc, labelled: 3b reopens step 3\'s "mix stays as report columns for good"; '
        "S1 was replaced, T1 tightened, T2 added and S3 made binary after step 3's results. "
        "The S3 floors are step 3's cell-A scores, with O netted in; with O out, cell A "
        "itself misses them, so the paired D - A is reported beside them.",
        "",
        "Deviations from the pre-registration: P2's one-target half is checked at "
        "test size, not on the fit frame; T2's unpinned total includes rows in no "
        "block (about £5bn); the S3 floors are applied unrounded (0.4197 / 0.4154 / "
        "0.3974); S7 compares rounded values.",
        "",
        "## Pre-registered conditions",
        "",
        "- **R1 default build bit-identical: held.** By construction (both flags off "
        "skip every 3b path; `test_the_default_build_never_touches_the_targets`), "
        "plus the existing paper-parity and build tests.",
        "- **R3 block targets need the tail: held.** `test_block_targets_need_the_tail`.",
    ]
    held_all = True
    for name, held, detail in evaluate(by, seeds, hmrc, step3):
        held_all &= held
        lines.append(f"- **{name}: {'held' if held else 'FIRED'}.** {detail}")
    lines += ["", f"**Verdict: {'3b holds' if held_all else '3b fails'}.**", ""]
    lines += [
        "## Band VAT against the O-out targets, by cell (3-seed means)",
        "",
        "Error = estimate / target - 1. Post-solve rate = the band's solved net VAT / its "
        "solved registered turnover: it is what the solve forced, not the rule's rate "
        "(for that, see the rate-structure table). Cell A's top band carries £144bn on "
        "about £1.4tn of registered turnover.",
        "",
        "| Band | Target £bn | "
        + " | ".join(f"{c} error" for c in "ABCD")
        + " | "
        + " | ".join(f"{c} rate" for c in "ABCD")
        + " |",
        "|---|---|" + "---|" * 8,
    ]
    for band in VAT_LIABILITY_BANDS_CALIBRATED:
        key = f"hmrc_vat_liability/{band}"
        target = by[(first, "D")]["band_target_m"][key] / 1e3
        errors = [
            np.mean(
                [
                    by[(s, c)]["band_estimate_m"][key]
                    / by[(s, c)]["band_target_m"][key]
                    - 1
                    for s in seeds
                ]
            )
            for c in "ABCD"
        ]
        rates = [
            np.mean(
                [
                    by[(s, c)]["band_estimate_m"][key]
                    / by[(s, c)]["band_turnover_m"].get(band, np.nan)
                    for s in seeds
                ]
            )
            for c in "ABCD"
        ]
        lines.append(
            f"| {band} | {target:.1f} | "
            + " | ".join(f"{e:+.3f}" for e in errors)
            + " | "
            + " | ".join(f"{r:.2%}" for r in rates)
            + " |"
        )
    lines += [
        "",
        f"## Rate structure (seed {first}, pre-solve, base weights, registered rows)",
        "",
        "Net VAT / registered turnover by band: what the O-out targets need on the "
        "BPE-anchored frame (target / D's pre-solve registered turnover), the mix (D) "
        "and the paper rule (C). Band net VAT is the solver's exact pre-solve "
        "estimate; registered turnover is base weight x registration propensity. "
        "Post hoc: these tables were added after the results.",
        "",
        "| Band | Targets need | Mix (D) | Paper rule (C) |",
        "|---|---|---|---|",
    ]
    d_pre = _scaled_presolve(by[(first, "D")]).groupby(level="band").sum()
    c_pre = _scaled_presolve(by[(first, "C")]).groupby(level="band").sum()
    for band in VAT_LIABILITY_BANDS_CALIBRATED:
        need = by[(first, "D")]["band_target_m"][f"hmrc_vat_liability/{band}"]
        lines.append(
            f"| {band} | {need / d_pre.loc[band, 'turnover_m']:.1%} | "
            f"{d_pre.loc[band, 'liability_m'] / d_pre.loc[band, 'turnover_m']:.1%} | "
            f"{c_pre.loc[band, 'liability_m'] / c_pre.loc[band, 'turnover_m']:.1%} |"
        )
    hmrc_m = hmrc
    d_sec = _scaled_presolve(by[(first, "D")]).groupby(level="section").sum()
    c_sec = _scaled_presolve(by[(first, "C")]).groupby(level="section").sum()
    lines += [
        "",
        "By section (single-section blocks): HMRC sector liability (held out) / BPE "
        "block target turnover (all registered turnover), against the rules' "
        "pre-solve rates over the six calibrated bands only. The split within each "
        "band is the registered draw's, scaled to the solver's exact band total, so "
        "the section rates are approximate.",
        "",
        "| Section | HMRC / BPE | Mix (D) | Paper rule (C) |",
        "|---|---|---|---|",
    ]
    for key, target in by[(first, "D")]["block_target_m"].items():
        sec = key.split("/")[1]
        if len(sec) != 1 or sec not in d_sec.index:
            continue
        lines.append(
            f"| {sec} | {hmrc_m.get(sec, float('nan')) / target:.1%} | "
            f"{d_sec.loc[sec, 'liability_m'] / d_sec.loc[sec, 'turnover_m']:.1%} | "
            f"{c_sec.loc[sec, 'liability_m'] / c_sec.loc[sec, 'turnover_m']:.1%} |"
        )
    lines += [
        "",
        "Registered turnover by band and cell, post-solve, 3-seed means, £tn:",
        "",
        "| Band | A | B | C | D |",
        "|---|---|---|---|---|",
    ]
    for band in VAT_LIABILITY_BANDS_CALIBRATED:
        lines.append(
            f"| {band} | "
            + " | ".join(
                f"{np.mean([by[(s, c)]['band_turnover_m'].get(band, 0.0) for s in seeds]) / 1e6:.2f}"
                for c in "ABCD"
            )
            + " |"
        )
    lines += [
        "",
        f"## Block turnover (seed {first}), £bn",
        "",
        "| Block | Target | C pre | C post | D pre | D post | A (no targets) |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, target in by[(first, "D")]["block_target_m"].items():
        block = key.split("/")[1]
        lines.append(
            f"| {block} | {target / 1e3:.1f} | {by[(first, 'C')]['block_initial_m'][key] / 1e3:.1f} | "
            f"{by[(first, 'C')]['block_estimate_m'][key] / 1e3:.1f} | "
            f"{by[(first, 'D')]['block_initial_m'][key] / 1e3:.1f} | "
            f"{by[(first, 'D')]['block_estimate_m'][key] / 1e3:.1f} | "
            f"{by[(first, 'A')]['block_turnover_bn'].get(block, 0.0):.1f} |"
        )
    pinned = set(by[(first, "D")]["pinned"])
    lines += [
        "",
        f"Unpinned blocks (seed {first}, £bn, A / B / C / D): "
        + "; ".join(
            f"{k} "
            + " / ".join(
                f"{by[(first, c)]['block_turnover_bn'].get(k, 0.0):.0f}" for c in "ABCD"
            )
            for k in sorted(set(by[(first, "A")]["block_turnover_bn"]) - pinned)
            if k
        )
        + ".",
        "",
        f"## presolve_band_section (seed {first}): base-weighted net VAT by band x section, £bn (report only; each band scaled to the solver's pre-solve total)",
        "",
        "The check line compares the unscaled table with the solver's pre-solve band "
        "totals. Results saved before the fix applied registration propensity twice "
        "to net VAT, so their ratios sit at or below 1. Band totals and band rates "
        "are unaffected; on results saved before the fix, the section split within "
        "a band is exact only where propensity is constant within the band.",
        "",
    ]
    for cell in "AD":
        table = (
            _scaled_presolve(by[(first, cell)])["liability_m"]
            .unstack("band")
            .reindex(columns=list(VAT_LIABILITY_BANDS_CALIBRATED))
            .fillna(0.0)
            / 1e3
        )
        rates = _scaled_presolve(by[(first, cell)]).groupby(level="band").sum()
        raw = (
            by[(first, cell)]["presolve_band_section"]["liability_m"]
            .groupby(level="band")
            .sum()
        )
        lines += [
            f"Cell {cell}; check, unscaled band sum / solver pre-solve band total: "
            + ", ".join(
                f"{b} {raw[b] / by[(first, cell)]['band_initial_m'][f'hmrc_vat_liability/{b}']:.3f}"
                for b in VAT_LIABILITY_BANDS_CALIBRATED
                if b in raw.index
            )
            + ".",
            "",
            f"Cell {cell}; implied pre-solve rate by band: "
            + ", ".join(
                f"{b} {rates.loc[b, 'liability_m'] / rates.loc[b, 'turnover_m']:.2%}"
                for b in VAT_LIABILITY_BANDS_CALIBRATED
                if b in rates.index
            ),
            "",
            "| Section | " + " | ".join(VAT_LIABILITY_BANDS_CALIBRATED) + " |",
            "|---|" + "---|" * len(VAT_LIABILITY_BANDS_CALIBRATED),
        ]
        for sec, row in table.iterrows():
            lines.append(f"| {sec} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
        lines.append("")
    lines += ["## Earlier targets and weights", ""]
    keys = list(by[(first, "A")]["validation"])
    lines += [
        "| Seed | Cell | "
        + " | ".join(keys)
        + " | p99 | Table 15 TVD | Paybill/ASHE | Headline MAE |",
        "|---|---|" + "---|" * (len(keys) + 4),
    ]
    for seed in seeds:
        for cell in "ABCD":
            r = by[(seed, cell)]
            lines.append(
                f"| {seed} | {cell} | "
                + " | ".join(f"{r['validation'][k]:.4f}" for k in keys)
                + f" | {r['p99']:.2f} | {r['table_15_tvd']:.4f} | {r['paybill_ratio']:.3f} | {r['headline_mae']:.3f} |"
            )
    if sensitivity is not None:
        d = by[(sensitivity["seed"], "D")]
        lines += [
            "",
            f"## O sensitivity (cell D, seed {sensitivity['seed']}, O {sensitivity['o_rule']}; report only)",
            "",
            f"- sector score {sensitivity['validation']['vat_liability_sector']:.4f} "
            f"(primary {d['validation']['vat_liability_sector']:.4f}); p99 {sensitivity['p99']:.2f} "
            f"(primary {d['p99']:.2f})",
            "- block post-solve / target: "
            + ", ".join(
                f"{k.split('/')[1]} {sensitivity['block_estimate_m'][k] / v:.3f}"
                for k, v in sensitivity["block_target_m"].items()
            ),
        ]
    if step3 is not None:
        lines += ["", "## Step 3's D beside 3b's D", ""]
        lines.append(
            "| Seed | Step 3 D sector score | 3b D sector score | Step 3 D p99 | 3b D p99 |"
        )
        lines.append("|---|---|---|---|---|")
        for seed in seeds:
            old = next(
                (r for r in step3 if r["seed"] == seed and r["cell"] == "D"), None
            )
            if old is None:
                continue
            lines.append(
                f"| {seed} | {old['validation']['vat_liability_sector']:.4f} | "
                f"{by[(seed, 'D')]['validation']['vat_liability_sector']:.4f} | "
                f"{old['p99']:.2f} | {by[(seed, 'D')]['p99']:.2f} |"
            )
    lines += [
        "",
        "Held out: HMRC VAT by sector, ABS, Table 15, the ONS Table 13 shares and "
        "the BPE employee bands. O and prescription drugs are not modelled.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--o-rule",
        default="top_band",
        help="top_band, pro_rata, or a JSON mapping of band to O's liability in £m",
    )
    parser.add_argument("--step3-json", type=Path, default=None)
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    o_rule: Any = args.o_rule
    if o_rule.startswith("{"):
        o_rule = json.loads(o_rule)
    o_label = o_rule if isinstance(o_rule, str) else f"published {o_rule}"
    hmrc = _hmrc_sections()
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results, sensitivity = pickle.load(handle)  # noqa: S301 - own output
    else:
        coverage_source = read_uk_firm_bpe_coverage_source(BPE, ATTRIBUTES)
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in args.seeds:
                for cell in CELLS:
                    result = _run(seed, cell, Path(tmp), o_rule, coverage_source)
                    print(
                        f"seed {seed} cell {cell}: {result['seconds']}s",
                        file=sys.stderr,
                    )
                    results.append(result)
            sensitivity = None
            if not args.no_sensitivity:
                sensitivity = _run(
                    args.seeds[0], "D", Path(tmp), "pro_rata", coverage_source
                )
                print(f"sensitivity: {sensitivity['seconds']}s", file=sys.stderr)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump((results, sensitivity), handle)
    step3 = None
    if args.step3_json is not None and args.step3_json.exists():
        step3 = json.loads(args.step3_json.read_text())
    (args.out / "vat_target_spec_fit_report.md").write_text(
        render(results, hmrc, sensitivity, step3, o_label), encoding="utf-8"
    )
    print(f"Wrote {args.out / 'vat_target_spec_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
