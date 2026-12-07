#!/usr/bin/env python3
"""Fit report for tier 2 step 2: the VAT purchase and sales mix.

Runs thinned UK firm builds (``UKFirmGenerationConfig.fast``) with step 1's
Supply and Use Tables input ratios on in both arms, and the step-2 VAT mix
off ("before") and on ("after"), for each seed. Both arms' rules use
``firm_vat_mix.uk_firm_vat_mix_liability`` as a test double: on the default
candidate table (wholly standard-rated, input VAT at 20% of inputs) it equals
the paper's 0.20 x (turnover - inputs), and on the mixed table it mirrors
policyengine-uk's VAT with partial exemption. policyengine-uk's firm entity is
not released, so it is not run.

It writes a markdown report and its JSON with: net VAT by section against
HMRC sector liability (held out), the 88-division held-out score, net VAT by
band and the build's validation scores, the no-re-solve VAT total (the mix
double on the "before" weights), the VAT relief checks (check only), the
held-out Table 15 distance, step 1's section ratios and the weight spread.
Each pre-registered stop condition (tier2-step2-preregistration.md) is
evaluated and printed as held or fired.

Usage::

    uv run --no-sync python tools/report_uk_firm_vat_mix_fit.py --out <dir> \\
        [--seeds 42 43 44]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime import firm_vat_composition as vc
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_consumption import read_uk_firm_supply_use_source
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
FIXTURES = (
    REPOSITORY_ROOT / "packages" / "microcosm-build" / "tests" / "fixtures" / "uk"
)
PROCESSED = FIXTURES / "firm_2024_25"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
MIX = FIXTURES / "firm_vat_composition_2024"
CONSUMPTION = FIXTURES / "firm_supply_use_2024"
SUT = FIXTURES / "firm_sut_industry_2024"
TABLE_15 = ATTRIBUTES / "ons_legal_status_region_turnover.csv"
HMRC_SECTOR = PROCESSED / "hmrc_vat_liability_by_sector.csv"
WATCHED = ("C", "F", "G", "I", "J", "M", "N")
LARGE = ("C", "F", "G", "M")
#: Step 1's held-out VAT-by-sector scores, off and on (seeds 42, 43, 44).
STEP1_OFF = {42: 0.4587, 43: 0.4650, 44: 0.4424}
STEP1_ON = {42: 0.4197, 43: 0.4154, 44: 0.3974}


class MixDoubleRules:
    """The mix double; on a wholly standard-rated table it is the paper formula."""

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


def _hmrc_sections() -> tuple[pd.Series, list[str]]:
    hmrc = pd.read_csv(HMRC_SECTOR, dtype={"Trade_Sector": str})
    hmrc = hmrc[hmrc["Trade_Sector"].str.strip().str.isdigit()]
    hmrc["section"] = uk_firm_sic_sections(hmrc["Trade_Sector"].astype(int))
    negative = hmrc.loc[hmrc["2024-25"] < 0, "Trade_Sector"].tolist()
    sections = hmrc.groupby("section")["2024-25"].sum().astype(float)
    # The 19 SIC sections A-S, as pre-registered.
    keep = [s for s in sections.index if s in "ABCDEFGHIJKLMNOPQRS"]
    return sections.loc[keep], negative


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


def _section_vat(firms: pd.DataFrame, liability_k: np.ndarray) -> pd.Series:
    registered = firms["vat_registered"].to_numpy(bool)
    weights = firms["firm_weight"].to_numpy(np.float64)
    frame = pd.DataFrame(
        {
            "section": uk_firm_sic_sections(firms["sic_code"]),
            "vat": np.where(registered, liability_k * weights, 0.0) / 1e3,
        }
    )
    return frame.groupby("section")["vat"].sum()


def _mix_liability_k(firms: pd.DataFrame, source: Any) -> np.ndarray:
    composed = compose_uk_firm_vat_mix(build_candidate_rules_table(firms), source)
    liability = pd.Series(
        uk_firm_vat_mix_liability(composed) / 1000.0,
        index=composed["firm_id"].to_numpy(),
    )
    return liability.reindex(firms["firm_id"].to_numpy()).to_numpy(np.float64)


def _relief_checks() -> pd.DataFrame | None:
    try:
        source = vc.UKFirmVATCompositionSource(
            treatment=pd.read_csv(MIX / vc.UK_FIRM_VAT_TREATMENT_FILE, dtype=str),
            intermediate=pd.read_csv(MIX / vc.UK_FIRM_VAT_INT_CON_FILE),
            dwellings_gfcf_gbp_million=float(
                pd.read_csv(MIX / vc.UK_FIRM_VAT_DWELLINGS_FILE)[
                    "dwellings_gfcf_gbp_million"
                ].iloc[0]
            ),
            abs_turnover=pd.DataFrame(),
            relief_costs=pd.read_csv(MIX / vc.UK_FIRM_VAT_RELIEF_FILE),
            supply_use=read_uk_firm_supply_use_source(CONSUMPTION),
            sha256={},
        )
        return vc.uk_firm_vat_relief_checks(source)
    except Exception as error:  # noqa: BLE001 - a check, reported if it cannot run
        print(f"relief checks not run: {error}", file=sys.stderr)
        return None


def _run(seed: int, *, mix: bool, work: Path, source: Any) -> dict[str, Any]:
    rules = MixDoubleRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    started = time.time()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_{'after' if mix else 'before'}",
        rules=rules,
        config=config,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        vat_mix_dir=MIX if mix else None,
        vat_mix=mix,
    )
    firms, table = built["result"].firms, built["table"]
    weights = firms["firm_weight"].to_numpy(np.float64)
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
    liability_k = firms["vat_liability_k"].to_numpy(np.float64)
    no_resolve = None
    no_resolve_sections = pd.Series(dtype=float)
    if not mix:
        no_resolve_sections = _section_vat(firms, _mix_liability_k(firms, source))
        no_resolve = float(no_resolve_sections.sum())
    turnover = (
        pd.DataFrame(
            {
                "section": uk_firm_sic_sections(firms["sic_code"]),
                "t": firms["annual_turnover_k"].to_numpy(np.float64) * weights / 1e3,
            }
        )
        .groupby("section")["t"]
        .sum()
    )
    return {
        "seed": seed,
        "mix": mix,
        "seconds": round(time.time() - started, 1),
        "validation": built["receipt"]["validation"],
        "band": band_rows[["target_name", "estimate", "target", "relative_error"]],
        "max_band_error": float(band_rows["relative_error"].abs().max()),
        "section_vat": _section_vat(firms, liability_k),
        "net_vat_gbp_million": float(_section_vat(firms, liability_k).sum()),
        "no_resolve_mix_vat_gbp_million": no_resolve,
        "no_resolve_section_vat": no_resolve_sections,
        "section_turnover": turnover,
        "headline_mae": float(np.average(head["abs_error"], weights=head["turnover"])),
        "drift": fit.set_index("section")["signed_drift"],
        "table_15_tvd": _table_15_tvd(table),
        "p99": float(np.percentile(weights / firms["base_weight"], 99)),
        "below_threshold": (built["receipt"].get("uk_firm_vat_mix") or {}).get(
            "registered_at_or_below_threshold_on_taxable_turnover"
        ),
    }


def evaluate_conditions(by: dict, seeds: list[int], hmrc: pd.Series) -> list[tuple]:
    """Each pre-registered S condition: (name, held, detail)."""

    out = []
    pairs = [(by[(s, False)], by[(s, True)]) for s in seeds]
    falls = [
        b["validation"]["vat_liability_band"] - a["validation"]["vat_liability_band"]
        for b, a in pairs
    ]
    worst_band = max(a["max_band_error"] for _, a in pairs)
    out.append(
        (
            "S1 band accuracy",
            all(f <= 0.002 for f in falls) and worst_band <= 0.005,
            f"falls {[round(f, 4) for f in falls]}; worst band error {worst_band:.4%}",
        )
    )
    counts = {
        "hmrc_bands": 0.0005,
        "ons_population": 0.0005,
        "employment": 0.0005,
        "sector": 0.002,
    }
    worst = {
        k: max(b["validation"][k] - a["validation"][k] for b, a in pairs)
        for k in counts
    }
    out.append(
        (
            "S2 count scores",
            all(worst[k] <= v for k, v in counts.items()),
            ", ".join(f"{k} worst fall {worst[k]:+.4f}" for k in counts),
        )
    )
    score = {s: by[(s, True)]["validation"]["vat_liability_sector"] for s in seeds}
    recovered = sum(score[s] >= STEP1_OFF.get(s, np.inf) for s in seeds) >= 2
    below_on = all(score[s] < STEP1_ON.get(s, -np.inf) for s in seeds)
    err = {
        s: (
            float(
                (by[(s, False)]["section_vat"].reindex(hmrc.index).fillna(0) - hmrc)
                .abs()
                .sum()
            ),
            float(
                (by[(s, True)]["section_vat"].reindex(hmrc.index).fillna(0) - hmrc)
                .abs()
                .sum()
            ),
        )
        for s in seeds
    }
    error_up = all(e[1] > 1.10 * e[0] for e in err.values())
    ratios = {
        sec: float(
            np.mean(
                [by[(s, True)]["section_vat"].get(sec, 0.0) / hmrc[sec] for s in seeds]
            )
        )
        for sec in WATCHED
    }
    out_of_band = [sec for sec, r in ratios.items() if not 0.33 <= r <= 3.0]
    stop = below_on or error_up or bool(out_of_band)
    verdict = (
        "recovered" if recovered and not stop else ("stop" if stop else "in between")
    )
    out.append(
        (
            "S3 held-out VAT by sector",
            not stop,
            f"{verdict}: scores {score}; 19-section abs error £bn before/after "
            f"{ {s: (round(e[0] / 1e3, 1), round(e[1] / 1e3, 1)) for s, e in err.items()} }; "
            f"3-seed mean ratio to HMRC {ratios}; outside [0.33, 3]: {out_of_band}",
        )
    )
    tvd = [a["table_15_tvd"] - b["table_15_tvd"] for b, a in pairs]
    out.append(
        (
            "S4 Table 15",
            all(t <= 0.01 for t in tvd),
            f"rises {[round(t, 4) for t in tvd]}",
        )
    )
    mae = [a["headline_mae"] for _, a in pairs]
    drift = pd.concat([a["drift"] for _, a in pairs], axis=1).mean(axis=1)
    big = [s for s in LARGE if abs(drift.get(s, 0.0)) > 0.05]
    other = [
        s
        for s in drift.index
        if s not in LARGE
        and s not in UK_FIRM_SUT_ASSUMED_SECTIONS
        and abs(drift[s]) > 0.08
    ]
    out.append(
        (
            "S5 step 1 conditions",
            all(m <= 0.03 for m in mae) and not big and not other,
            f"headline MAE {[round(m, 3) for m in mae]}; big sections over 0.05: {big}; "
            f"others over 0.08: {other}",
        )
    )
    p99 = [a["p99"] for _, a in pairs]
    out.append(
        ("S6 weights", all(p <= 3.0 for p in p99), f"p99 {[round(p, 2) for p in p99]}")
    )
    return out


def render(results: list[dict], hmrc: pd.Series, negative: list[str], reliefs) -> str:
    seeds = sorted({r["seed"] for r in results})
    by = {(r["seed"], r["mix"]): r for r in results}
    lines = ["# Tier 2 step 2 fit report: VAT purchase and sales mix", ""]
    lines.append(
        "Thinned builds (window 0.30, tails 0.05, 1,000 epochs). Step 1 on in both "
        "arms; before = mix off, after = `--vat-mix`. VAT scored by the mix double "
        "(the paper formula when the mix is off), which omits de minimis and the "
        "flat rate scheme as policyengine-uk's defaults do; the real "
        "policyengine-uk path was not run."
    )
    lines += [
        "",
        "Design-stage exposure: when the design and stop conditions were "
        "pre-registered, the reviewer had seen HMRC VAT liability by sector (held "
        "out here) and ABS 2024 turnover (not used) beside the composition rates. "
        'Neither is fitted to. S5\'s "others" excludes the assumed sections K, O, '
        "P and Q.",
    ]
    lines += ["", "## Pre-registered stop conditions", ""]
    for name, held, detail in evaluate_conditions(by, seeds, hmrc):
        lines.append(f"- **{name}: {'held' if held else 'FIRED'}.** {detail}")
    first = seeds[0]
    b, a = by[(first, False)], by[(first, True)]
    lines += [
        "",
        f"## Net VAT by section against HMRC (held out), seed {first}, £bn",
        "",
        "| Section | HMRC | Before | After | Ratio after |",
        "|---|---|---|---|---|",
    ]
    for sec in hmrc.index:
        h = hmrc[sec]
        lines.append(
            f"| {sec} | {h / 1e3:.1f} | {b['section_vat'].get(sec, 0.0) / 1e3:.1f} | "
            f"{a['section_vat'].get(sec, 0.0) / 1e3:.1f} | "
            f"{(a['section_vat'].get(sec, 0.0) / h) if h else float('nan'):.2f} |"
        )
    lines += [
        "",
        f"HMRC divisions with negative net VAT (scored 0 under the paper formula): {', '.join(negative)}.",
        "",
        "## Earlier targets",
        "",
    ]
    keys = list(b["validation"])
    lines += [
        "| Seed | Run | "
        + " | ".join(keys)
        + " | Net VAT £bn | Max band error | p99 | Table 15 TVD |",
        "|---|---|" + "---|" * (len(keys) + 4),
    ]
    for seed in seeds:
        for mix in (False, True):
            r = by[(seed, mix)]
            lines.append(
                f"| {seed} | {'after' if mix else 'before'} | "
                + " | ".join(f"{r['validation'][k]:.4f}" for k in keys)
                + f" | {r['net_vat_gbp_million'] / 1e3:.1f} | {r['max_band_error']:.3%} | "
                f"{r['p99']:.2f} | {r['table_15_tvd']:.4f} |"
            )
    lines += [
        "",
        f"No-re-solve VAT by section (the mix double on the before weights, seed "
        f"{first}), with weighted turnover, £bn; the only solve-free test of the rates:",
        "",
        "| Section | HMRC | Mix, before weights | Weighted turnover |",
        "|---|---|---|---|",
    ]
    for sec in hmrc.index:
        lines.append(
            f"| {sec} | {hmrc[sec] / 1e3:.1f} | "
            f"{b['no_resolve_section_vat'].get(sec, 0.0) / 1e3:.1f} | "
            f"{b['section_turnover'].get(sec, 0.0) / 1e3:.1f} |"
        )
    lines += ["", "No-re-solve VAT (the mix double on the before weights), £bn:", ""]
    for seed in seeds:
        r = by[(seed, False)]
        lines.append(
            f"- seed {seed}: {r['no_resolve_mix_vat_gbp_million'] / 1e3:.1f} against "
            f"{r['net_vat_gbp_million'] / 1e3:.1f} scored by the paper formula "
            f"({r['no_resolve_mix_vat_gbp_million'] / r['net_vat_gbp_million']:.2f}x)."
        )
    lines += [
        "",
        f"Step 1 section ratios after (seed {first}): headline MAE {a['headline_mae']:.3f}.",
    ]
    if a["below_threshold"]:
        lines.append(
            f"Registered rows at or below the threshold on taxable turnover (after, seed {first}): "
            f"{a['below_threshold']['rows']:,} rows, {a['below_threshold']['weighted']:,.0f} weighted."
        )
    if reliefs is not None:
        lines += [
            "",
            "## VAT relief checks (check only)",
            "",
            "| Relief | Model base £bn | Relief base £bn | Ratio |",
            "|---|---|---|---|",
        ]
        for name, row in reliefs.iterrows():
            lines.append(
                f"| {name} | {row.iloc[0]:.1f} | {row.iloc[1]:.1f} | {row.iloc[2]:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)
    source = read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)
    hmrc, negative = _hmrc_sections()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in args.seeds:
            for mix in (False, True):
                result = _run(seed, mix=mix, work=Path(tmp), source=source)
                print(
                    f"seed {seed} {'after' if mix else 'before'}: {result['seconds']}s",
                    file=sys.stderr,
                )
                results.append(result)
    reliefs = _relief_checks()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vat_mix_fit_report.md").write_text(
        render(results, hmrc, negative, reliefs), encoding="utf-8"
    )

    def _json(value: Any) -> Any:
        if isinstance(value, pd.DataFrame):
            return value.to_dict(orient="records")
        if isinstance(value, pd.Series):
            return {str(k): float(v) for k, v in value.items()}
        return value

    (args.out / "vat_mix_fit_report.json").write_text(
        json.dumps(
            [{k: _json(v) for k, v in r.items()} for r in results],
            indent=2,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.out / 'vat_mix_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
