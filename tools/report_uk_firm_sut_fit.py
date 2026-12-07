#!/usr/bin/env python3
"""Fit report for tier 2 step 1: UK firm input ratios centred on the SUT.

Runs thinned UK firm builds (``UKFirmGenerationConfig.fast``: window 0.30,
tails 0.05, 1,000 epochs) with the Supply and Use Tables input ratio off
("before") and on ("after"), for each seed, and writes a markdown report and
its JSON next to it:

- the step's targets: each SIC section's weighted input ratio against its SUT
  target, before and after the solve, with the per-section shift and clamp
  share and the headline turnover-weighted mean absolute error over the
  market sections (A-J, L-N, R, S; K, O, P and Q are listed apart);
- report-only checks: compensation and derived surplus shares against SUT,
  and trade's input ratio against the ABS purchases/turnover ratio (a held-out
  check from a later step's source, never an input);
- every earlier target: the build's ``validation`` scores, net VAT by band,
  total net VAT, the target diagnostics' relative errors by block, and the
  weights' spread against the base weights;
- held out: the in-frame region x legal-status distribution against ONS UK
  Business Table 15, as total variation distance.

VAT is scored with the paper's standard-rate approximation,
0.20 x (turnover - inputs), as the parity test does: policyengine-uk's firm
entity is not released. Paybill is on in both runs (it feeds the compensation
check only). This is a local diagnostic; it never runs a full build.

Usage::

    uv run --no-sync python tools/report_uk_firm_sut_fit.py --out <dir> \\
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

from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_sut_ratio import (
    UK_FIRM_SUT_ASSUMED_SECTIONS,
    read_uk_firm_sut_source,
    uk_firm_sut_cost_checks,
    uk_firm_sut_input_ratio_fit,
)
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = (
    REPOSITORY_ROOT / "packages" / "microcosm-build" / "tests" / "fixtures" / "uk"
)
PROCESSED = FIXTURES / "firm_2024_25"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PAYBILL = FIXTURES / "firm_paybill_2024"
SUT = FIXTURES / "firm_sut_industry_2024"
ANCHORS = FIXTURES / "firm_paybill_anchor_2024" / "paybill_anchors.csv"
ABS = FIXTURES / "firm_vat_composition_2024" / "abs_section_turnover.csv"
TABLE_15 = ATTRIBUTES / "ons_legal_status_region_turnover.csv"
HEADLINE_EXCLUDED = UK_FIRM_SUT_ASSUMED_SECTIONS


class PaperFormulaRules:
    """The paper's 0.20 x (turnover - inputs), in pounds; not UK VAT law."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "paper standard-rate formula"},
        )


def _wages_to_compensation(source: Any) -> float:
    anchors = pd.read_csv(ANCHORS).set_index("anchor")
    d11 = float(anchors.loc["ons_d11_wages_and_salaries", "value"]) / 1e6
    return d11 / float(source.sections["coe"].sum())


def _table_15_tvd(table: pd.DataFrame) -> float:
    official = pd.read_csv(TABLE_15)
    official = official.groupby(["region_code", "legal_status"])["enterprises"].sum()
    official = official / official.sum()
    frame = table.loc[table["in_frame"]]
    model = frame.groupby(["ons_region_code", "ons_legal_status"])["firm_weight"].sum()
    model.index = model.index.set_names(["region_code", "legal_status"])
    model = model / model.sum()
    joined = pd.concat([official, model], axis=1, keys=["official", "model"]).fillna(0)
    return float(0.5 * (joined["official"] - joined["model"]).abs().sum())


def _headline_mae(fit: pd.DataFrame) -> float:
    rows = fit.loc[~fit["section"].isin(HEADLINE_EXCLUDED)]
    return float(np.average(rows["abs_error"], weights=rows["turnover"]))


def _run(seed: int, *, sut: bool, work: Path) -> dict[str, Any]:
    rules = PaperFormulaRules()
    config = UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )
    started = time.time()
    built = build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=work / f"seed{seed}_{'after' if sut else 'before'}",
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        sut_industry_dir=SUT if sut else None,
        sut_input_ratio=sut,
    )
    source = read_uk_firm_sut_source(SUT)
    firms, table = built["result"].firms, built["table"]
    weights = firms["firm_weight"].to_numpy(np.float64)
    sections = uk_firm_sic_sections(firms["sic_code"])
    fit = uk_firm_sut_input_ratio_fit(
        firms["annual_turnover_k"].to_numpy(np.float64),
        firms["annual_input_k"].to_numpy(np.float64),
        weights,
        sections,
        source,
    )
    base_fit = uk_firm_sut_input_ratio_fit(
        firms["annual_turnover_k"].to_numpy(np.float64),
        firms["annual_input_k"].to_numpy(np.float64),
        firms["base_weight"].to_numpy(np.float64),
        sections,
        source,
    ).set_index("section")["model_input_ratio"]
    fit["base_weight_input_ratio"] = fit["section"].map(base_fit)
    fit["signed_drift"] = fit["model_input_ratio"] - fit["target_input_ratio"]
    checks = uk_firm_sut_cost_checks(
        table["firm_turnover"].to_numpy(np.float64),
        table["firm_input_costs"].to_numpy(np.float64),
        table["firm_paybill"].to_numpy(np.float64),
        table["firm_weight"].to_numpy(np.float64),
        table["firm_sic_section"].to_numpy(),
        source,
        wages_to_compensation=_wages_to_compensation(source),
    )
    diagnostics = built["result"].target_diagnostics.copy()
    diagnostics["block"] = diagnostics["target_name"].str.split("/").str[0]
    blocks = (
        diagnostics.assign(abs_rel=diagnostics["relative_error"].abs())
        .groupby("block")["abs_rel"]
        .agg(["max", "mean", "count"])
        .reset_index()
    )
    vat_rows = diagnostics.loc[diagnostics["block"].str.contains("liability")]
    ratio = weights / firms["base_weight"].to_numpy(np.float64)
    registered = firms["vat_registered"].to_numpy(bool)
    receipt = built["receipt"]
    return {
        "seed": seed,
        "sut": sut,
        "seconds": round(time.time() - started, 1),
        "rows": len(firms),
        "validation": receipt["validation"],
        "fit": fit,
        "checks": checks,
        "blocks": blocks,
        "vat_rows": vat_rows[["target_name", "estimate", "target", "relative_error"]],
        "net_vat_gbp_million": float(
            (firms["vat_liability_k"].to_numpy(np.float64) * weights)[registered].sum()
            / 1e3
        ),
        "weight_ratio": {
            p: float(np.percentile(ratio, q))
            for p, q in (("p1", 1), ("p50", 50), ("p99", 99))
        },
        "table_15_tvd": _table_15_tvd(table),
        "trade_input_ratio": float(
            fit.set_index("section").loc["G", "model_input_ratio"]
        ),
        "sut_record": receipt.get("uk_firm_sut_input_ratio"),
    }


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def render(results: list[dict[str, Any]], abs_g: float) -> str:
    lines = ["# Tier 2 step 1 fit report: input ratios centred on the SUT", ""]
    lines.append(
        "Thinned builds (window 0.30, tails 0.05, 1,000 epochs), VAT by the "
        "paper's 0.20 x (turnover - inputs). Before = flag off; after = "
        "`--sut-input-ratio`. Paybill on in both."
    )
    seeds = sorted({r["seed"] for r in results})
    by = {(r["seed"], r["sut"]): r for r in results}
    lines += ["", "## Step targets: weighted input ratio by section", ""]
    for seed in seeds:
        before, after = by[(seed, False)], by[(seed, True)]
        lines.append(
            f"Seed {seed}: headline turnover-weighted MAE (A-J, L-N, R, S) "
            f"{_fmt(_headline_mae(before['fit']))} before, "
            f"{_fmt(_headline_mae(after['fit']))} after."
        )
    first = seeds[0]
    before, after = by[(first, False)], by[(first, True)]
    record = after["sut_record"]["sections"]
    lines += [
        "",
        f"Seed {first}, by section. Full frame = every drawn row at unit weight "
        "(where the shift is set); kept rows = the thinned frame at base "
        "weights, before the solve; solved = after the solve.",
        "",
        "| Section | Target | Before (solved) | After: full frame | After: kept rows | "
        "After: solved | Signed drift | Shift | Clamped | Assumed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    b = before["fit"].set_index("section")
    for _, row in after["fit"].iterrows():
        s = row["section"]
        rec = record.get(s, {})
        lines.append(
            f"| {s} | {_fmt(row['target_input_ratio'])} | "
            f"{_fmt(b.loc[s, 'model_input_ratio']) if s in b.index else '-'} | "
            f"{_fmt(rec.get('achieved_input_ratio', float('nan')))} | "
            f"{_fmt(row['base_weight_input_ratio'])} | "
            f"{_fmt(row['model_input_ratio'])} | {row['signed_drift']:+.3f} | "
            f"{_fmt(rec.get('delta', float('nan')))} | "
            f"{_fmt(rec.get('clamped_share', float('nan')))} | "
            f"{'yes' if row['assumed'] else ''} |"
        )
    drift = pd.concat(
        [
            by[(seed, True)]["fit"].set_index("section")["signed_drift"].rename(seed)
            for seed in seeds
        ],
        axis=1,
    )
    kept = pd.concat(
        [
            (
                by[(seed, True)]["fit"].set_index("section")["base_weight_input_ratio"]
                - by[(seed, True)]["fit"].set_index("section")["target_input_ratio"]
            ).rename(seed)
            for seed in seeds
        ],
        axis=1,
    )
    share = after["fit"].set_index("section")["turnover"]
    share = share / share.sum()
    lines += [
        "",
        "Signed drift of the solved ratio from target, every seed, with the "
        "kept-rows (thinning only) drift beside it:",
        "",
        "| Section | Turnover share | "
        + " | ".join(f"Seed {seed} solved" for seed in seeds)
        + " | Mean solved | Mean kept rows |",
        "|---|---|" + "---|" * (len(seeds) + 2),
    ]
    for section in drift.index:
        lines.append(
            f"| {section} | {share.get(section, float('nan')):.3f} | "
            + " | ".join(f"{drift.loc[section, seed]:+.3f}" for seed in seeds)
            + f" | {drift.loc[section].mean():+.3f} | {kept.loc[section].mean():+.3f} |"
        )
    phi = after["sut_record"]["phi"].get("G")
    lines += [
        "",
        f"Trade scale phi_G = {phi}. Trade's solved input ratio after: "
        f"{_fmt(after['trade_input_ratio'])}; ABS 2024 G purchases/turnover "
        f"(held out, step 3's source): {_fmt(abs_g)}.",
        "",
        f"## Report-only checks (seed {first}, before and after)",
        "",
        "Paybill is headcount x ASHE section mean pay, and headcount is drawn "
        "independently of turnover (#1782, #1785), so compensation and surplus "
        "do not line up with firm size in either run; the level is inherited.",
        "",
        "| Section | Comp. share before | after | SUT | Surplus share before | "
        "after | SUT (incl. mixed income) | Negative-surplus firms before | after |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    bc = before["checks"].set_index("section")
    for _, row in after["checks"].iterrows():
        sec = row["section"]
        lines.append(
            f"| {sec} | {_fmt(bc.loc[sec, 'model_compensation_share'])} | "
            f"{_fmt(row['model_compensation_share'])} | "
            f"{_fmt(row['sut_compensation_share'])} | "
            f"{_fmt(bc.loc[sec, 'model_surplus_share'])} | "
            f"{_fmt(row['model_surplus_share'])} | {_fmt(row['sut_surplus_share'])} | "
            f"{_fmt(bc.loc[sec, 'negative_surplus_share'])} | "
            f"{_fmt(row['negative_surplus_share'])} |"
        )
    lines += ["", "## Earlier targets", ""]
    keys = list(before["validation"])
    lines += [
        "| Seed | Run | "
        + " | ".join(keys)
        + " | Net VAT £m | w/base p1 | p50 | p99 |",
        "|---|---|" + "---|" * (len(keys) + 4),
    ]
    for seed in seeds:
        for sut in (False, True):
            r = by[(seed, sut)]
            lines.append(
                f"| {seed} | {'after' if sut else 'before'} | "
                + " | ".join(_fmt(r["validation"][k], 4) for k in keys)
                + f" | {r['net_vat_gbp_million']:,.0f} | "
                + " | ".join(
                    _fmt(r["weight_ratio"][p], 2) for p in ("p1", "p50", "p99")
                )
                + " |"
            )
    lines += [
        "",
        f"Target diagnostics, seed {first} (absolute relative error by block):",
        "",
        "| Block | Before max | Before mean | After max | After mean | Rows |",
        "|---|---|---|---|---|---|",
    ]
    bb = before["blocks"].set_index("block")
    for _, row in after["blocks"].iterrows():
        k = row["block"]
        lines.append(
            f"| {k} | {_fmt(bb.loc[k, 'max'], 4)} | {_fmt(bb.loc[k, 'mean'], 4)} | "
            f"{_fmt(row['max'], 4)} | {_fmt(row['mean'], 4)} | {int(row['count'])} |"
        )
    lines += [
        "",
        f"Net VAT by band, seed {first} (£m; estimate after vs target):",
        "",
        "| Target | Target £m | Before £m | After £m |",
        "|---|---|---|---|",
    ]
    bv = before["vat_rows"].set_index("target_name")
    for _, row in after["vat_rows"].iterrows():
        lines.append(
            f"| {row['target_name']} | {row['target'] / 1e3:,.0f} | "
            f"{bv.loc[row['target_name'], 'estimate'] / 1e3:,.0f} | "
            f"{row['estimate'] / 1e3:,.0f} |"
        )
    lines += [
        "",
        "## Held out: ONS Table 15 (region x legal status), total variation distance",
        "",
        "| Seed | Before | After |",
        "|---|---|---|",
    ]
    for seed in seeds:
        lines.append(
            f"| {seed} | {_fmt(by[(seed, False)]['table_15_tvd'], 4)} | "
            f"{_fmt(by[(seed, True)]['table_15_tvd'], 4)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)
    abs_table = pd.read_csv(ABS).set_index("sic_section")
    abs_g = float(
        abs_table.loc["G", "purchases_gbp_million"]
        / abs_table.loc["G", "turnover_gbp_million"]
    )
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in args.seeds:
            for sut in (False, True):
                result = _run(seed, sut=sut, work=Path(tmp))
                print(
                    f"seed {seed} {'after' if sut else 'before'}: "
                    f"{result['rows']} rows, {result['seconds']}s",
                    file=sys.stderr,
                )
                results.append(result)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sut_fit_report.md").write_text(
        render(results, abs_g), encoding="utf-8"
    )

    def _json(value: Any) -> Any:
        if isinstance(value, pd.DataFrame):
            return value.to_dict(orient="records")
        return value

    (args.out / "sut_fit_report.json").write_text(
        json.dumps(
            [{k: _json(v) for k, v in r.items()} for r in results],
            indent=2,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.out / 'sut_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
