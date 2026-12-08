"""Report for UK firm tier 2 step T2b: firm counts by ONS industry group (pre-registered).

A check on kept builds: it reads T2's ``ref`` builds (thinned, seeds 42-44),
evaluates every class P condition and R5 (the git diff), and only if all hold
prints Q1-Q8, the gate arithmetic G with memos E and U, the gate verdict per
seed and overall, every figure beside its pre-written range, and the
surprises and unexpected items. It writes nothing into a build folder; with
``--out`` it writes ``industry_group_counts_report.md`` and
``industry_group_counts_results.json`` there. T2b "runs" if every class R
and P condition holds; the gate verdict is a recorded outcome.

Usage::

    uv run python tools/report_uk_firm_industry_group_counts.py \\
        --builds <dir with seed{N}/> [--fallback <dir with seed{N}/ref/>] \\
        [--seeds 42 43 44] [--out <dir>]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_industry_group_counts as counts
from microcosm.build.uk_runtime.firm_tax_totals import _weight_baselines

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPOSITORY_ROOT / "packages/microcosm-build/tests/fixtures/uk"
TABLE12 = FIXTURES / "firm_attributes_2025" / "ons_legal_status_employment.csv"
BASE_COMMIT = "270256265"
ALLOWED_CHANGES = (
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_industry_group_counts.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_industry_group_counts.py",
    "tools/report_uk_firm_industry_group_counts.py",
    "changelog.d/1705-uk-firm-industry-group-counts.added.md",
    "docs/firm-support-plan.md",
)
COLUMNS = list(counts.UK_FIRM_INDUSTRY_GROUP_COLUMNS)

# Cell A on the T2 ref builds (T2's printed values; P2).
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
EXPECTED_SECTOR_TOTAL = 2_171_200.0
A5_GROSS = {"47": 1.47, "64-66": 0.38, "86-88": 0.12, "85": 0.45, "77-82": 0.61}
E_MULTIPLIERS = {"86-88": 22.5, "64-66": 6.3, "84": 5.4, "85": 4.3}
M_OVER_N = {
    "47": ((1.96, 2.08), (1.90, 2.15)),
    "64-66": ((0.435, 0.461), (0.42, 0.48)),
    "86-88": ((0.144, 0.154), (0.135, 0.165)),
    "85": ((0.528, 0.560), (0.51, 0.58)),
    "77-82": ((0.747, 0.793), (0.73, 0.81)),
}
INF = math.inf


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


def _sig(x: float) -> str:
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return f"{x:,}"
    if x == 0 or not math.isfinite(x):
        return f"{x}"
    if abs(x) >= 1e5:
        return f"{x:,.0f}"
    return f"{x:.4g}"


def _twice(low: float, high: float) -> tuple[float, float]:
    """The range with each half-width doubled about its centre.

    A one-sided range (one end infinite) doubles its finite end's distance
    from 0 on the open side: ``<= c`` becomes ``<= 2c``.
    """

    if math.isinf(low) and not math.isinf(high):
        return low, 2 * high
    if math.isinf(high) and not math.isinf(low):
        return low / 2, high
    centre, half = (low + high) / 2, (high - low) / 2
    return centre - 2 * half, centre + 2 * half


def _r5() -> dict[str, Any]:
    def git(*args: str) -> list[str]:
        out = subprocess.run(
            ["git", *args],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return [line for line in out.splitlines() if line.strip()]

    changed = set(git("diff", "--name-only", BASE_COMMIT))
    changed |= {line[3:] for line in git("status", "--porcelain") if line[:2] == "??"}
    outside = sorted(path for path in changed if path not in ALLOWED_CHANGES)
    return {
        "holds": not outside,
        "changed": sorted(changed),
        "outside": outside,
        "docs_stat": git(
            "diff", "--stat", BASE_COMMIT, "--", "docs/firm-support-plan.md"
        ),
    }


def _load(folder: Path) -> tuple[pd.DataFrame | None, dict | None, dict[str, Any]]:
    parquet, receipt_path = (
        folder / "uk_firms.parquet",
        folder / "uk_firms.receipt.json",
    )
    if not parquet.exists() or not receipt_path.exists():
        return None, None, {"holds": False, "detail": f"missing files in {folder}"}
    receipt = json.loads(receipt_path.read_text())
    sha = sha256_file(parquet)
    holds = sha == receipt["output"]["sha256"] and "uk_firm_tax_totals" not in receipt
    table = pd.read_parquet(parquet, columns=COLUMNS)
    return table, receipt, {"holds": holds, "sha_before": sha, "folder": str(folder)}


def _p_checks(seed: int, table: pd.DataFrame, receipt: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    baselines = _weight_baselines(table)
    cell = CELL_A[seed]
    p2 = {
        key: (baselines[key], cell[key], _rel(baselines[key], cell[key]))
        for key in cell
    }
    out["P2"] = {
        "holds": baselines["rows"] == cell["rows"]
        and all(rel <= 1e-9 for _, _, rel in p2.values()),
        "detail": p2,
    }
    population = counts.receipt_population_row(receipt)
    in_frame_total = float(table.loc[table["in_frame"], "firm_weight"].sum())
    out["P3"] = {
        "holds": _rel(in_frame_total, population["estimate"]) <= 1e-5,
        "detail": (
            in_frame_total,
            population["estimate"],
            _rel(in_frame_total, population["estimate"]),
        ),
    }
    try:
        counts.table_groups(table, counts.UK_FIRM_INDUSTRY_GROUPS)
        sector = counts.receipt_sector_rows(receipt, counts.UK_FIRM_INDUSTRY_GROUPS)
        out["P4"] = {"holds": True, "detail": f"{len(sector)} sector rows mapped"}
    except ValueError as error:
        out["P4"] = {"holds": False, "detail": str(error)}
        sector = None
    out["sector"] = sector
    band_rows, band_total = counts.receipt_band_target_total(receipt)
    out["band"] = (band_rows, band_total)
    return out


def _range_row(
    seed: int,
    label: str,
    value: float,
    seed42: tuple[float, float] | None,
    every: tuple[float, float] | None,
) -> dict[str, Any]:
    applicable = [r for r in ((seed42 if seed == 42 else None), every) if r is not None]
    in_range = all(low <= value <= high for low, high in applicable)
    narrowest = min(applicable, key=lambda r: r[1] - r[0])
    low2, high2 = _twice(*narrowest)
    return {
        "seed": seed,
        "figure": label,
        "value": value,
        "range_42": seed42,
        "range_every": every,
        "in_range": in_range,
        "outside_twice": not (low2 <= value <= high2),
    }


def _seed_figures(
    seed: int,
    table: pd.DataFrame,
    receipt: dict,
    sector: pd.DataFrame,
    table12: pd.DataFrame,
    residual: tuple[str, ...] | None,
) -> dict[str, Any]:
    q = counts.group_quantities(table, table12, sector)
    distances = counts.summary_distances(q)
    limits = counts.gate_limits(CELL_A[seed])
    variants: dict[str, Any] = {}
    for variant in counts.GATE_VARIANTS:
        after, multiplier = counts.gate_weights(table, q, variant, residual=residual)
        figures = counts.gate_figures(table, after, multiplier)
        figures["verdict"] = counts.gate_verdict(figures["baselines"], limits)
        variants[variant] = figures
    return {
        "quantities": q,
        "distances": distances,
        "residual_set": counts.residual_groups(q),
        "residual_used": tuple(residual)
        if residual is not None
        else counts.residual_groups(q),
        "limits": limits,
        "variants": variants,
        "population_target": counts.receipt_population_row(receipt)["target"],
    }


def _ranges(seed: int, f: dict[str, Any]) -> list[dict[str, Any]]:
    q, v = f["quantities"], f["variants"]
    rows = []
    for group, (r42, every) in M_OVER_N.items():
        rows.append(
            _range_row(seed, f"M/N {group}", q.loc[group, "M_over_N"], r42, every)
        )
    rows.append(
        _range_row(
            seed,
            "TVD counts",
            f["distances"]["tvd_counts"],
            (0.116, 0.128),
            (0.110, 0.135),
        )
    )
    rows.append(
        _range_row(
            seed,
            "company share gap, largest |gap|",
            float(q["company_share_gap"].abs().max()),
            None,
            (-INF, 0.05),
        )
    )
    rows.append(
        _range_row(
            seed,
            "base/N, lowest group",
            float(q["base_over_N"].min()),
            None,
            (0.995, 1.005),
        )
    )
    rows.append(
        _range_row(
            seed,
            "base/N, highest group",
            float(q["base_over_N"].max()),
            None,
            (0.995, 1.005),
        )
    )
    for group, centre in A5_GROSS.items():
        rows.append(
            _range_row(
                seed,
                f"gross T/N {group}",
                q.loc[group, "T_gross_over_N"],
                None,
                (centre - 0.015, centre + 0.015),
            )
        )
    rows.append(
        _range_row(seed, "R/N 47", q.loc["47", "R_over_N"], (1.36, 1.44), (1.33, 1.48))
    )
    for group, centre in E_MULTIPLIERS.items():
        rows.append(
            _range_row(
                seed,
                f"E multiplier {group}",
                v["E"]["multipliers"][group],
                (centre * 0.95, centre * 1.05),
                (centre * 0.88, centre * 1.12),
            )
        )
    e_base = v["E"]["baselines"]
    rows.append(
        _range_row(
            seed, "E p99", e_base["p99_final_over_base"], (3.05, 3.19), (2.95, 3.35)
        )
    )
    rows.append(
        _range_row(
            seed,
            "E max ratio",
            e_base["max_final_over_base"],
            (14.5, 16.5),
            (13.0, 19.0),
        )
    )
    rows.append(
        _range_row(
            seed,
            "E Kish after/before",
            e_base["kish_effective_sample_size"]
            / CELL_A[seed]["kish_effective_sample_size"],
            (0.95, 0.97),
            (0.93, 0.98),
        )
    )
    rows.append(
        _range_row(
            seed,
            "G p99",
            v["G"]["baselines"]["p99_final_over_base"],
            (3.05, 3.35),
            (2.95, 3.50),
        )
    )
    for variant in counts.GATE_VARIANTS:
        figures = v[variant]
        rows.append(
            _range_row(
                seed,
                f"{variant} employees after/before",
                figures["employees_after"] / figures["employees_before"],
                None,
                (1.15, 1.45),
            )
        )
        rows.append(
            _range_row(
                seed,
                f"{variant} paybill after (GBP bn)",
                figures["paybill_after"] / 1e9,
                None,
                (1150.0, 1450.0),
            )
        )
    return rows


def _fmt_range(r: tuple[float, float] | None) -> str:
    if r is None:
        return "—"
    low, high = r
    if math.isinf(low):
        return f"≤ {_sig(high)}"
    return f"{_sig(low)}–{_sig(high)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--fallback", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.out is not None:
        out = args.out.resolve()
        for root in (args.builds, args.fallback):
            if root is not None and out.is_relative_to(root.resolve()):
                parser.error("--out must not be inside a build folder")

    lines: list[str] = [
        "# Tier 2 step T2b report (firm counts by ONS industry group)",
        "",
    ]
    say = lines.append
    r5 = _r5()
    say(
        f"- R5 (git diff against {BASE_COMMIT}): {'holds' if r5['holds'] else 'FAILS'}; changed: {r5['changed']}"
    )
    if r5["outside"]:
        say(f"  - outside the allowed files: {r5['outside']}")
    say(f"  - docs diff: {r5['docs_stat']}")

    table12 = pd.read_csv(TABLE12, dtype={"industry_group": str})
    loaded: dict[int, tuple[pd.DataFrame, dict, dict[str, Any]]] = {}
    p_rows: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        folder = args.builds / f"seed{seed}"
        table, receipt, p1 = _load(folder)
        if not p1["holds"] and args.fallback is not None:
            say(f"- seed {seed}: P1 fails on {folder}; trying the fallback")
            table, receipt, p1 = _load(args.fallback / f"seed{seed}" / "ref")
        p_rows[seed] = {"P1": p1}
        if table is None or receipt is None or not p1["holds"]:
            continue
        loaded[seed] = (table, receipt, p1)
        p_rows[seed].update(_p_checks(seed, table, receipt))

    sectors = {
        seed: tuple(
            map(
                tuple,
                p_rows[seed]["sector"][["division", "target"]].to_numpy().tolist(),
            )
        )
        for seed in loaded
        if p_rows[seed].get("sector") is not None
    }
    identical = len(set(sectors.values())) == 1 and len(sectors) == len(args.seeds)
    p5: dict[int, dict[str, Any]] = {}
    for seed in loaded:
        sector = p_rows[seed].get("sector")
        band_rows, band_total = p_rows[seed]["band"]
        total = float(sector["target"].sum()) if sector is not None else float("nan")
        p5[seed] = {
            "holds": identical and band_rows == 8 and _rel(total, band_total) <= 1e-9,
            "detail": (total, band_total, band_rows, EXPECTED_SECTOR_TOTAL),
        }

    say("")
    say("| Seed | P1 | P2 | P3 | P4 | P5 |")
    say("|---|---|---|---|---|---|")
    all_hold = r5["holds"] and len(loaded) == len(args.seeds)
    for seed in args.seeds:
        row = p_rows[seed]
        cells = []
        for key in ("P1", "P2", "P3", "P4"):
            holds = row.get(key, {}).get("holds", False)
            all_hold &= holds
            cells.append("holds" if holds else "FAILS")
        holds = p5.get(seed, {}).get("holds", False)
        all_hold &= holds
        cells.append("holds" if holds else "FAILS")
        say(f"| {seed} | " + " | ".join(cells) + " |")
    say("")
    for seed in args.seeds:
        row = p_rows[seed]
        say(f"- seed {seed} P1: {row['P1']}")
        if seed in loaded:
            say(
                f"- seed {seed} P2: "
                + "; ".join(
                    f"{k} {a!r} vs {b!r} (rel {r:.2e})"
                    for k, (a, b, r) in row["P2"]["detail"].items()
                )
            )
            a, b, r = row["P3"]["detail"]
            say(
                f"- seed {seed} P3: in-frame total {a!r} vs receipt estimate {b!r} (rel {r:.2e})"
            )
            say(f"- seed {seed} P4: {row['P4']['detail']}")
            total, band_total, band_rows, expected = p5[seed]["detail"]
            say(
                f"- seed {seed} P5: sector targets {total!r}; {band_rows} band targets sum {band_total!r}; "
                f"expected {expected:,.0f}; identical across seeds: {identical}"
            )

    if not all_hold:
        say("")
        say("**A class R or P condition fails: no figure is read (stop and report).**")
        _write(args.out, lines, {"runs": False, "p": _jsonable(p_rows)})
        print("\n".join(lines))
        return 2

    figures: dict[int, dict[str, Any]] = {}
    for seed, (table, receipt, _) in loaded.items():
        figures[seed] = _seed_figures(
            seed, table, receipt, p_rows[seed]["sector"], table12, None
        )
    residual_sets = {seed: f["residual_set"] for seed, f in figures.items()}
    union_rerun = len(set(residual_sets.values())) > 1
    if union_rerun:
        union = tuple(
            g
            for g in counts.UK_FIRM_INDUSTRY_GROUPS
            if any(g in s for s in residual_sets.values())
        )
        for seed, (table, receipt, _) in loaded.items():
            figures[seed] = _seed_figures(
                seed, table, receipt, p_rows[seed]["sector"], table12, union
            )

    # P1 after: the parquet files are unchanged by the tool.
    for _seed, (_, receipt, p1) in loaded.items():
        after = sha256_file(Path(p1["folder"]) / "uk_firms.parquet")
        p1["sha_after"] = after
        p1["holds_after"] = after == p1["sha_before"] == receipt["output"]["sha256"]
    if not all(p1["holds_after"] for _, _, p1 in loaded.values()):
        say("")
        say(
            "P1 after the run: "
            + ", ".join(
                f"seed {s} " + ("holds" if loaded[s][2]["holds_after"] else "FAILS")
                for s in loaded
            )
        )
        say("**A class R or P condition fails: no figure is read (stop and report).**")
        _write(args.out, lines, {"runs": False, "p": _jsonable(p_rows)})
        print("\n".join(lines))
        return 2

    surprises: list[str] = []
    unexpected: list[str] = []
    if union_rerun:
        unexpected.append(
            f"residual sets differ across seeds: {residual_sets}; G re-run with the union"
        )
    range_rows: list[dict[str, Any]] = []
    for seed, f in figures.items():
        q = f["quantities"]
        rows = _ranges(seed, f)
        range_rows.extend(rows)
        for row in rows:
            if not row["in_range"]:
                surprises.append(
                    f"seed {seed}: {row['figure']} = {_sig(row['value'])} outside its range"
                )
            if row["outside_twice"]:
                unexpected.append(
                    f"seed {seed}: {row['figure']} = {_sig(row['value'])} outside twice its range"
                )
        if f["residual_set"] != ("47",):
            surprises.append(
                f"seed {seed}: residual set {f['residual_set']} (range {{47}})"
            )
            unexpected.append(
                f"seed {seed}: residual set {f['residual_set']} is not {{47}}"
            )
        g, e = f["variants"]["G"]["verdict"], f["variants"]["E"]["verdict"]
        if g["open"]:
            unexpected.append(f"seed {seed}: the gate is OPEN under G")
        if not (not g["open"] and "W1" in g["failing"]):
            surprises.append(
                f"seed {seed}: G gate {g['failing'] or 'open'} (range: shut on W1)"
            )
        for limit in ("W1", "W2", "W3"):
            if g[limit]["passes"] != e[limit]["passes"]:
                unexpected.append(f"seed {seed}: G and E disagree on {limit}")
        out = q.index[(q["base_over_N"] < 0.995) | (q["base_over_N"] > 1.005)].tolist()
        if out:
            unexpected.append(f"seed {seed}: base/N outside 0.995–1.005 in {out}")
        gap = q.index[q["company_share_gap"].abs() > 0.05].tolist()
        if gap:
            unexpected.append(f"seed {seed}: company share gap above 0.05 in {gap}")
        for group, centre in A5_GROSS.items():
            if abs(q.loc[group, "T_gross_over_N"] - centre) > 0.015:
                unexpected.append(
                    f"seed {seed}: gross T/N {group} {_sig(q.loc[group, 'T_gross_over_N'])} off A5's {centre}"
                )
        fit = q.index[(q["E_over_T"] < 0.90) | (q["E_over_T"] > 1.10)].tolist()
        if fit:
            unexpected.append(f"seed {seed}: solve fit E/T outside 0.90–1.10 in {fit}")
        flag = q.index[q["flag_vs_solve_over_N"] > 0.10].tolist()
        if flag:
            unexpected.append(f"seed {seed}: |R − (E − O)|/N above 0.10 in {flag}")
    verdicts = {seed: f["variants"]["G"]["verdict"] for seed, f in figures.items()}
    if (
        len({v["open"] for v in verdicts.values()}) > 1
        or len({tuple(v["failing"]) for v in verdicts.values()}) > 1
    ):
        unexpected.append(
            "seeds disagree on the gate verdict or on which limit fails: "
            + str({s: v["failing"] for s, v in verdicts.items()})
        )
    gate_open = all(v["open"] for v in verdicts.values())

    say("")
    say(
        f"P1 after the run: {', '.join(f'seed {s} ' + ('holds' if loaded[s][2]['holds_after'] else 'FAILS') for s in loaded)}"
    )
    say("")
    say(
        f"**T2b runs** (every class P condition and R5 hold; R1–R4 are the test file). "
        f"**Gate: {'OPEN' if gate_open else 'shut'}.**"
    )
    for seed, f in figures.items():
        _seed_section(say, seed, f)
    say("")
    say("## Gate (G), per seed")
    say("")
    say(
        "| Seed | W1 p99 (limit, margin) | W2 max (limit, margin) | W3 Kish (limit, margin) | Verdict |"
    )
    say("|---|---|---|---|---|")
    for seed, v in verdicts.items():
        cells = [
            f"{_sig(v[k]['value'])} ({_sig(v[k]['limit'])}, {v[k]['margin']:+.4g})"
            for k in ("W1", "W2", "W3")
        ]
        say(
            f"| {seed} | "
            + " | ".join(cells)
            + f" | {'open' if v['open'] else 'shut on ' + ', '.join(v['failing'])} |"
        )
    if not gate_open:
        say("")
        say('Recorded: "T9b: not run, gate shut (T2b, T2 ref builds)".')
    say("")
    say("## Figures beside their ranges")
    say("")
    say(
        "| Seed | Figure | Value | Range, seed 42 | Range, every seed | In range | Outside twice |"
    )
    say("|---|---|---|---|---|---|---|")
    for row in range_rows:
        say(
            f"| {row['seed']} | {row['figure']} | {_sig(row['value'])} | {_fmt_range(row['range_42'])} | "
            f"{_fmt_range(row['range_every'])} | {'yes' if row['in_range'] else 'no'} | "
            f"{'YES' if row['outside_twice'] else 'no'} |"
        )
    say("")
    say("## Surprises (report-only)")
    say("")
    lines.extend(f"- {s}" for s in surprises) if surprises else say("- none")
    say("")
    say("## Unexpected (report to the parent at once)")
    say("")
    lines.extend(f"- {u}" for u in unexpected) if unexpected else say("- none")

    results = {
        "runs": True,
        "gate_open": gate_open,
        "union_rerun": union_rerun,
        "r5": r5,
        "p": _jsonable(p_rows),
        "p5": _jsonable(p5),
        "figures": {
            seed: {
                **{k: _jsonable(v) for k, v in f.items() if k != "quantities"},
                "quantities": f["quantities"].to_dict(orient="index"),
            }
            for seed, f in figures.items()
        },
        "ranges": range_rows,
        "surprises": surprises,
        "unexpected": unexpected,
    }
    _write(args.out, lines, results)
    print("\n".join(lines))
    return 0


def _seed_section(say, seed: int, f: dict[str, Any]) -> None:
    q, v = f["quantities"], f["variants"]
    say("")
    say(f"## Seed {seed}")
    say("")
    say(
        f"- TVD counts {_sig(f['distances']['tvd_counts'])}; TVD companies {_sig(f['distances']['tvd_companies'])}"
    )
    say(f"- residual set {f['residual_set']}; used in G and E {f['residual_used']}")
    say("")
    say(
        "| Group | M | N | M/N | comp. ratio | share model | share ONS | gap | form share (memo) | base/N "
        "| R/M | R/N | T gross/N | T net/N | E/T | mean prop. | \\|R−(E−O)\\|/N | m (G) |"
    )
    say("|" + "---|" * 18)
    for group, r in q.iterrows():
        m = v["G"]["multipliers"][group]
        say(
            f"| {group} | {_sig(r['M'])} | {_sig(r['N'])} | {_sig(r['M_over_N'])} | {_sig(r['companies_ratio'])} | "
            f"{_sig(r['company_share_model'])} | {_sig(r['company_share_ons'])} | {r['company_share_gap']:+.4f} | "
            f"{_sig(r['legal_form_company_share'])} | {r['base_over_N']:.5f} | {_sig(r['R_over_M'])} | "
            f"{_sig(r['R_over_N'])} | {_sig(r['T_gross_over_N'])} | {_sig(r['T_net_over_N'])} | "
            f"{_sig(r['E_over_T'])} | {_sig(r['mean_propensity'])} | {_sig(r['flag_vs_solve_over_N'])} | {_sig(m)} |"
        )
    say("")
    say(
        "| Variant | p99 | max ratio | Kish | Kish ÷ cell A | in-frame total (target) | rows ×>3 (share) "
        "| largest m | employees after ÷ before | paybill before → after (£bn) | K companies | Q companies |"
    )
    say("|" + "---|" * 12)
    for name, x in v.items():
        b = x["baselines"]
        k, qq = x["companies_by_section"]["K"], x["companies_by_section"]["Q"]
        say(
            f"| {name} | {_sig(b['p99_final_over_base'])} | {_sig(b['max_final_over_base'])} | "
            f"{_sig(b['kish_effective_sample_size'])} | "
            f"{_sig(b['kish_effective_sample_size'] / CELL_A[seed]['kish_effective_sample_size'])} | "
            f"{_sig(x['in_frame_total'])} ({_sig(f['population_target'])}) | {x['rows_multiplied_over_3']:,} "
            f"({x['share_rows_multiplied_over_3']:.4f}) | {_sig(x['largest_multiplier'])} | "
            f"{_sig(x['employees_after'] / x['employees_before'])} | "
            f"{x['paybill_before'] / 1e9:,.1f} → {x['paybill_after'] / 1e9:,.1f} | "
            f"{_sig(k['before'])} → {_sig(k['after'])} | {_sig(qq['before'])} → {_sig(qq['after'])} |"
        )


def _jsonable(x: Any) -> Any:
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient="records")
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def _write(out: Path | None, lines: list[str], results: dict[str, Any]) -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "industry_group_counts_report.md").write_text("\n".join(lines) + "\n")
    (out / "industry_group_counts_results.json").write_text(
        json.dumps(_jsonable(results), indent=2, default=str) + "\n"
    )


if __name__ == "__main__":
    sys.exit(main())
