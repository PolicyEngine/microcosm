"""Report for UK firm tier 2 step T4: public sector coverage (pre-registered check).

A check on kept builds, following the T4 pre-registration (notes folder,
``tier2-T4-public-sector-preregistration.md``; Opus, standing in for Fable).
It reads T3's ``ref`` and ``step`` builds (thinned, seeds 42-44) and never
builds: it has no ``--build`` option. Order of work (section 12):

1. R7 and the clean-tree check;
2. P1 at the start (every pinned sha256, the receipts' ``output.sha256``, each
   build folder's listing);
3. P2-P7, per seed (P3-P6 read the figures computed in memory);
4. only if all hold: sections 4, 5 and 9, the triggers, surprises and
   unexpected items, held in memory;
5. P1 again at the end. Only if it holds is anything printed or written.

A stop prints only the condition, the file or item and its residual, writes
nothing, and exits 2. With ``--out`` (never inside ``--builds``) it writes
``public_sector_coverage_report.md``, ``public_sector_coverage_results.json``
and ``provenance.json``; without it, it writes nothing.

Readings of the pre-registration chosen here (also in the fit report):

- Section 9.2's twice-range rule applies to section 9.2 figures only. Section
  5.4's non-dagger misses are surprises; dagger misses are unexpected (item 2
  below 0.50 only, as section 14 says). S4 off by more than 1% is unexpected
  directly. "<= c" is the range (-inf, c]; twice it is (-inf, 2c].
- S1e-S3e ranges are the S1-S3 edges divided by 6b's pay-per-head ratios.
- The triggers are evaluated on ``step``.
- F1's notes copies are under ``<the --t3-results file's folder>/t3-check``.
  F2 (both copies of a check file gone) records P5 as not evaluable and
  exits 0 with that status: section 13 names it a fallback, not a stop.

Exit codes: 0, T4 runs (unexpected items do not change it); 2, an R or P
condition failed or a stop fired.

Usage::

    uv run python tools/report_uk_firm_public_sector_coverage.py \\
        --builds /Users/vahid/firm-engine-plan/work/builds/T3 \\
        --t3-results "<notes>/tier2-T3-tool-results-peuk.json" \\
        [--seeds 42 43 44] [--out /Users/vahid/firm-engine-plan/work/builds/T4/report]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_public_sector_coverage as coverage
from microcosm.build.uk_runtime.firm_rti_section_check import read_uk_firm_rti_section

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPOSITORY_ROOT / "packages/microcosm-build/tests/fixtures/uk"
TABLE12 = FIXTURES / "firm_attributes_2025" / "ons_legal_status_employment.csv"
RTI_DIR = FIXTURES / "firm_rti_section_2024_25"
RTI_FILE = "paye_rti_section.csv"
PUBLIC = FIXTURES / "firm_public_sector_2025" / "ons_public_sector_employment.csv"

BASE_COMMIT = "d8cc4ea83"
SEEDS = (42, 43, 44)
BUILDS = ("ref", "step")
TOL = 1e-9
P5_TOL = 1e-4
P5_UNEXPECTED = 1e-6

# Section 6: the allowed-change list, and what may not change.
SRC = "packages/microcosm-build/src/microcosm/build"
ALLOWED_CHANGES = (
    f"{SRC}/uk_runtime/firm_public_sector_coverage.py",
    "tools/report_uk_firm_public_sector_coverage.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_public_sector_coverage.py",
    "changelog.d/1705-uk-firm-public-sector-coverage.added.md",
    "docs/firm-support-plan.md",
)
MUST_NOT_CHANGE = (
    f"{SRC}/uk_runtime/firm_build.py",
    f"{SRC}/uk_runtime/firm_public_sector.py",
    f"{SRC}/uk_runtime/firm_legal_status_counts.py",
    f"{SRC}/uk_runtime/firm_tax_doubles.py",
    f"{SRC}/uk_runtime/firm_rti_section_check.py",
    f"{SRC}/uk_runtime/firm_paye_rti_check.py",
    f"{SRC}/uk_runtime/__init__.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
)

# Section 7: pins.
PARQUET_SHA256 = {
    42: {
        "ref": "759855bf4a55e53856eec3f6a9cc046efc2d8b4e34a369b98011c5fd9d0633af",
        "step": "044ad87dcbdfef8ab2dbee916348e1ef526bf0a279717e79edc1ad6ab9789d8d",
    },
    43: {
        "ref": "f7035275d3d37b48ed0e0e195752a55cfa497142b1281879e69d7ef7439c6b12",
        "step": "80405835a49ff16ba5b322bc701f23c588d22c9f7afad72163596d8b0ecbd0d8",
    },
    44: {
        "ref": "16ba6f4d4c3e0d49ee9bc213635d8019853c0dd7d45fda147a61502de11913a7",
        "step": "5b7114112c661016c4f49c60d80c0df0c7245809bff7041db67f84dc3e560ecf",
    },
}
CHECK_FILES = ("public_split.json", "baseline_by_section.csv")
CHECK_SHA256 = {
    42: {
        "ref": (
            "d6e97f71bdde7ac779fadf58a9a1cac68ec70fbf6c1111337b4a9a4937aafe8d",
            "9c717a4a6c3695b3413bcbfb9436d0fdb808e6140ee6bfcce69a833dc2389002",
        ),
        "step": (
            "1d133c7ce41d28a88395a6ffe00d0866296e37d9e20f43d30e66e9d02192dc44",
            "f376260e1e9584a34e6a577c0672d0a6dd9d5f4a7a29590ca6d7bd762d3914dc",
        ),
    },
    43: {
        "ref": (
            "dda601e4581342f7160c8141ed469b8588c9cbe9fa715ad17525040575211138",
            "c28c2ac460a7d43931390657d322a61b2cc49dca9ca1b09d0f0095cb0e293fc9",
        ),
        "step": (
            "b335cee5cbd7e6e6ddd4dcc05415b02393ca1dd84fb326e45a10d55c819068c9",
            "c4fc80bb379d462ca866c9b2a1b19d5e345426062abc651bdd306e0e22a2756a",
        ),
    },
    44: {
        "ref": (
            "1aa1667a377bff3beef7648adcb1ab76b2488514631cfea8645b5641bc58b989",
            "f4371ce25d2b06aac4017cc5b63bc78170bc8ef4a5ca8d6f324808b5828a0c67",
        ),
        "step": (
            "99dcdf6cf3d44cdd67828f26b93ba6d0be4b4e9a15953ab602f2781cecc4669f",
            "ba673a1ba338ea2524374e0be7bac330383b9c96837ed02f059c224d9028ed20",
        ),
    },
}
FIXTURE_SHA256 = {
    "Table 12": "26b7e18afa1965eb92a5907d4c119da0de9aa2d4d800bdf329842933cbddb816",
    "RTI by section": "bf7d432d5f1cfa6bfe27b385ca646ffb2e529b81746570c29312adc9503ee8f7",
    "ONS Table 1": "e8fafbefc8132178731728854db83fab2dc490d389a3504a0c75a490f3868e15",
}
T3_RESULTS_SHA256 = "8b1acd82212516479268a135f1fe06a543eeb2c79a9802acc27ea37986a6cdee"

# Constants of section 12.
ONS_PUBLIC = {5: 4_020_000.0, 6: 1_977_000.0}
TABLE12_TOP = {5: 1_490.0, 6: 450.0, 7: 1_105.0}
S4_6B = {"O": 1.0046, "P": 1.0257, "Q": 0.9919}
INF = math.inf

# Section 9.2 ranges: (row, figure, build, (low, high)). "<= c" is (-inf, c).
S_RANGES = (
    ("S1", "O", {"ref": (0.85, 1.30), "step": (0.50, 0.85)}),
    ("S2", "P", {"ref": (1.30, 1.80), "step": (1.30, 1.90)}),
    ("S3", "Q", {"ref": (0.05, 0.13), "step": (0.05, 0.14)}),
    ("S3b", "O+P+Q", {"ref": (0.60, 0.90), "step": (0.55, 0.85)}),
)
L_RANGES = (
    ("L1", "O", {"ref": (0.22, 0.45), "step": (0.12, 0.30)}),
    ("L2", "P", {"ref": (0.40, 0.72), "step": (0.45, 0.78)}),
    ("L3", "Q", {"ref": (-INF, 0.10), "step": (-INF, 0.10)}),
    ("L4", "other", {"ref": (0.03, 0.30), "step": (0.05, 0.30)}),
)
F_RANGES = {
    "F1 public (in-frame 5-6) paybill": (195e9, 214e9),
    "F2 public employees": (5.95e6, 6.00e6),
    "F3 out-of-frame paybill": (-INF, 0.2e9),
    "F4 in-frame status 4 paybill": (0.3e9, 10e9),
}
B_RANGES = {
    "B1 statuses 5-6 employees at 250+ / 5.997m": (0.85, 1.00),
    "B2 statuses 5-6 employees at 1000+ / 5.997m": (0.55, 0.92),
    "B3 status 7 employees at 250+": (0.30e6, 0.70e6),
}
D_RANGES = {
    "D1 O+P+Q private and non-profit / frame employees": (0.08, 0.40),
    "D2 P private and non-profit / RTI P employees": (0.15, 0.45),
}


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


def _twice(low: float, high: float) -> tuple[float, float]:
    """Half-width doubled about the centre; "<= c" (low -inf) becomes "<= 2c"."""

    if math.isinf(low) and not math.isinf(high):
        return low, 2 * high
    centre, half = (low + high) / 2, (high - low) / 2
    return centre - 2 * half, centre + 2 * half


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    ).stdout


# --- R7 and the clean tree --------------------------------------------------------


def r7() -> dict[str, Any]:
    changed = set(git("diff", "--name-only", BASE_COMMIT).split())
    changed |= set(git("diff", "--name-only", "--cached", BASE_COMMIT).split())
    changed |= {
        line[3:]
        for line in git("status", "--porcelain").splitlines()
        if line[:2] == "??"
    }
    changed_sorted = sorted(changed)
    outside = [p for p in changed_sorted if p not in ALLOWED_CHANGES]
    forbidden = [p for p in changed_sorted if p in MUST_NOT_CHANGE]
    fixtures = [
        p for p in changed_sorted if "/fixtures/" in p or p.startswith(".github")
    ]
    return {
        "holds": not outside and not forbidden and not fixtures,
        "changed": changed_sorted,
        "outside_allowed": outside,
        "must_not_change_touched": forbidden,
        "fixtures_or_ci": fixtures,
    }


def clean_tree() -> tuple[bool, str, str]:
    dirty = git("status", "--porcelain", "--", "packages", "tools").strip()
    commit = git("rev-parse", "HEAD").strip()
    return not dirty, dirty, commit


# --- P1: pins and listings ------------------------------------------------------------


def _check_path(
    builds: Path, notes: Path, seed: int, build: str, name: str
) -> Path | None:
    """The build folder's check file, else F1's notes copy, else None (F2)."""

    primary = builds / f"seed{seed}" / build / "check" / name
    if primary.exists():
        return primary
    copy = notes / "t3-check" / f"seed{seed}" / f"{build}_check" / name
    return copy if copy.exists() else None


def _listing(folder: Path) -> list[tuple[str, int, int]]:
    if not folder.exists():
        return []
    return sorted(
        (str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in folder.rglob("*")
    )


def snapshot(builds: Path, notes: Path, t3_results: Path, seeds: list[int]) -> dict:
    """Every file P1 pins or watches, as read now."""

    snap: dict[str, Any] = {"files": {}, "receipt_output": {}, "listings": {}}
    files = snap["files"]
    for seed in seeds:
        for build in BUILDS:
            folder = builds / f"seed{seed}" / build
            parquet = folder / "uk_firms.parquet"
            receipt = folder / "uk_firms.receipt.json"
            files[str(parquet)] = sha256_file(parquet) if parquet.exists() else None
            files[str(receipt)] = sha256_file(receipt) if receipt.exists() else None
            if receipt.exists():
                snap["receipt_output"][str(receipt)] = json.loads(receipt.read_text())[
                    "output"
                ]["sha256"]
            for name in CHECK_FILES:
                path = _check_path(builds, notes, seed, build, name)
                key = f"check {seed} {build} {name}"
                files[key] = None if path is None else (str(path), sha256_file(path))
            snap["listings"][str(folder)] = _listing(folder)
    for name, path in (
        ("Table 12", TABLE12),
        ("RTI by section", RTI_DIR / RTI_FILE),
        ("ONS Table 1", PUBLIC),
    ):
        files[f"fixture {name}"] = sha256_file(path) if path.exists() else None
    files["T3 results"] = sha256_file(t3_results) if t3_results.exists() else None
    return snap


def p1_failures(snap: dict, builds: Path, seeds: list[int]) -> list[str]:
    """Each pin that does not hold, naming the file."""

    bad: list[str] = []
    files = snap["files"]
    for seed in seeds:
        for build in BUILDS:
            folder = builds / f"seed{seed}" / build
            parquet = str(folder / "uk_firms.parquet")
            receipt = str(folder / "uk_firms.receipt.json")
            pin = PARQUET_SHA256.get(seed, {}).get(build)
            if files.get(parquet) is None:
                bad.append(f"{parquet}: missing")
            elif files[parquet] != pin:
                bad.append(f"{parquet}: sha256 is not the pin")
            if files.get(receipt) is None:
                bad.append(f"{receipt}: missing")
            elif snap["receipt_output"].get(receipt) != files.get(parquet):
                bad.append(f"{receipt}: output.sha256 is not its parquet's")
            for i, name in enumerate(CHECK_FILES):
                entry = files.get(f"check {seed} {build} {name}")
                if entry is None:
                    continue  # F2: recorded at P5
                path, sha = entry
                if sha != CHECK_SHA256.get(seed, {}).get(build, (None, None))[i]:
                    bad.append(f"{path}: sha256 is not the pin")
    for name, pin in FIXTURE_SHA256.items():
        if files.get(f"fixture {name}") != pin:
            bad.append(f"fixture {name}: sha256 is not the pin")
    if files.get("T3 results") != T3_RESULTS_SHA256:
        bad.append("T3 results: sha256 is not the pin")
    return bad


def p1_changed(start: dict, end: dict) -> list[str]:
    """Each file or folder listing that differs between start and end."""

    changed = [
        k
        for k in sorted(set(start["files"]) | set(end["files"]))
        if start["files"].get(k) != end["files"].get(k)
    ]
    changed += [
        f"{k}: output.sha256"
        for k in sorted(set(start["receipt_output"]) | set(end["receipt_output"]))
        if start["receipt_output"].get(k) != end["receipt_output"].get(k)
    ]
    changed += [
        f"{k}: folder listing"
        for k in sorted(set(start["listings"]) | set(end["listings"]))
        if start["listings"].get(k) != end["listings"].get(k)
    ]
    return changed


# --- P3 and P5 ----------------------------------------------------------------------------


def _compare(mine: Any, theirs: Any, path: str, out: list[tuple[str, float]]) -> None:
    if isinstance(mine, dict):
        if not isinstance(theirs, dict):
            out.append((path, math.inf))
            return
        for key, value in mine.items():
            if str(key) not in theirs:
                out.append((f"{path}/{key} (missing)", math.inf))
                continue
            _compare(value, theirs[str(key)], f"{path}/{key}", out)
        return
    if theirs is None or mine is None:
        out.append((path, 0.0 if theirs is mine else math.inf))
        return
    out.append((path, _rel(float(mine), float(theirs))))


def p3(result: dict, t3_figures: dict, table12: pd.DataFrame) -> dict[str, Any]:
    residuals: list[tuple[str, float]] = []
    ties = result["t3_ties"]
    _compare(ties, t3_figures, "", residuals)
    for build in BUILDS:
        theirs = set(t3_figures.get("taxes by section", {}).get(build, {}))
        if theirs != set(ties["taxes by section"][build]):
            residuals.append((f"/taxes by section/{build} (section set)", math.inf))
    top = list(dict.fromkeys(table12["employment_band"].astype(str).str.strip()))[-1]
    band = table12["employment_band"].astype(str).str.strip()
    for code, value in TABLE12_TOP.items():
        got = float(
            table12[(table12["legal_status"] == code) & (band == top)][
                "enterprises"
            ].sum()
        )
        residuals.append((f"/Table 12 status {code} at {top}", _rel(got, value)))
    failing = [(p, r) for p, r in residuals if not r <= TOL]
    return {
        "holds": not failing,
        "largest": max((r for _, r in residuals), default=0.0),
        "failing": failing,
        "residuals": residuals,
    }


def p4(result: dict, pins: dict) -> dict[str, Any]:
    failing = []
    for b in BUILDS:
        detail = result["pins"][b]["detail"]
        for s in ("5", "6"):
            if not detail[s]["holds"]:
                failing.append(f"{b}: status {s} is not at its pin and receipt")
        rows = detail["status 4-7 rows with firm_employees != ons_employment"]
        if rows:
            failing.append(
                f"{b}: {rows} status 4-7 rows with firm_employees != ons_employment"
            )
    for s, value in ONS_PUBLIC.items():
        if pins.get(s) != value:
            failing.append(f"ONS Table 1 status {s} is not {value:,.0f}")
    return {"holds": not failing, "failing": failing}


def p5(result: dict, builds: Path, notes: Path, seed: int) -> dict[str, Any]:
    """P5 per check file (amendment A5, pre-run).

    Every check file present (build folder or F1's notes copy) is tied, and a
    miss above 1e-4 on any of them fails P5 (stop S4). F2 applies only to a
    file gone in both places: if nothing failed and a file is gone, P5 is
    recorded as not evaluable on that build (``holds`` None).
    """

    residuals: list[tuple[str, float]] = []
    missing = []
    for build in BUILDS:
        split_path = _check_path(builds, notes, seed, build, "public_split.json")
        section_path = _check_path(
            builds, notes, seed, build, "baseline_by_section.csv"
        )
        if split_path is None:
            missing.append(f"{build}/public_split.json")
        else:
            theirs = json.loads(split_path.read_text())
            _compare(
                result["public_split"][build],
                theirs,
                f"{build}/public_split",
                residuals,
            )
        if section_path is None:
            missing.append(f"{build}/baseline_by_section.csv")
            continue
        table = pd.read_csv(section_path, dtype={"section": str})
        ni = dict(
            zip(table["section"].str.strip(), table["ni_w"].astype(float), strict=True)
        )
        mine = {
            s: e["firm_employer_ni"]
            for s, e in result["t3_ties"]["taxes by section"][build].items()
        }
        if set(ni) != set(mine):
            residuals.append((f"{build}/baseline_by_section (section set)", math.inf))
        for s in sorted(set(ni) & set(mine)):
            residuals.append(
                (f"{build}/baseline_by_section/{s}/ni_w", _rel(mine[s], ni[s]))
            )
    failing = [(p, r) for p, r in residuals if not r <= P5_TOL]
    out: dict[str, Any] = {
        "holds": not failing,
        "largest": max((r for _, r in residuals), default=None),
        "failing": failing,
        "residuals": residuals,
        "missing": missing,
    }
    if missing and not failing:
        out["holds"] = None
        out["F2"] = (
            f"check files gone on {missing}: judged on the doubles there; "
            "not tied to policyengine-uk on those files"
        )
    return out


def p6(result: dict) -> dict[str, Any]:
    failing = [(k, r) for k, r in result["identities"].items() if not r <= TOL]
    return {
        "holds": not failing,
        "largest": max(result["identities"].values(), default=0.0),
        "failing": failing,
    }


# --- section 9.2 rows, surprises, unexpected ----------------------------------------


def _row(seed, row, figure, build, value, rng, rule="twice") -> dict[str, Any]:
    low2, high2 = _twice(*rng)
    known = value is not None and math.isfinite(value)
    in_range = known and rng[0] <= value <= rng[1]
    return {
        "seed": seed,
        "row": row,
        "figure": figure,
        "build": build,
        "value": value,
        "range": rng,
        "rule": rule,
        "in_range": in_range,
        "unexpected": (not in_range)
        if rule == "direct"
        else not (known and low2 <= value <= high2),
    }


def range_rows(seed: int, result: dict) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for build in BUILDS:
        focus = result["sections"][build]["focus"]
        for row, name, rng in S_RANGES:
            rows.append(
                _row(
                    seed,
                    row,
                    f"{name} paybill / RTI pay",
                    build,
                    focus[name]["paybill_over_rti"],
                    rng[build],
                )
            )
            if name in S4_6B:
                c = S4_6B[name]
                lo, hi = rng[build]
                rows.append(
                    _row(
                        seed,
                        f"{row}e",
                        f"{name} employees / RTI employees",
                        build,
                        focus[name]["employees_over_rti"],
                        (lo / c, hi / c),
                    )
                )
        for name, c in S4_6B.items():
            rows.append(
                _row(
                    seed,
                    "S4",
                    f"{name} frame pay per head / RTI pay per employee",
                    build,
                    focus[name]["pay_per_head_over_rti"],
                    (0.99 * c, 1.01 * c),
                    rule="direct",
                )
            )
        place = result["placement"][build]
        for row, name, rng in L_RANGES:
            rows.append(
                _row(
                    seed,
                    row,
                    f"{name}: share of public employees",
                    build,
                    place[name],
                    rng[build],
                )
            )
    fig = result["split"]["step"]["figures"]
    values = {
        "F1 public (in-frame 5-6) paybill": fig["public"]["paybill"],
        "F2 public employees": fig["public"]["employees"],
        "F3 out-of-frame paybill": fig["out_of_frame"]["paybill"],
        "F4 in-frame status 4 paybill": fig["in_frame_4"]["paybill"],
    }
    top = result["top_band"]["step"]
    values.update(
        {
            "B1 statuses 5-6 employees at 250+ / 5.997m": top[
                "B1 statuses 5-6 employees at 250+ / pins"
            ],
            "B2 statuses 5-6 employees at 1000+ / 5.997m": top[
                "B2 statuses 5-6 employees at 1000+ / pins"
            ],
            "B3 status 7 employees at 250+": top["B3 status 7 employees at 250+"],
        }
    )
    focus = result["sections"]["step"]["focus"]
    values.update(
        {
            "D1 O+P+Q private and non-profit / frame employees": focus["O+P+Q"][
                "private_non_profit_over_frame"
            ],
            "D2 P private and non-profit / RTI P employees": focus["P"][
                "private_non_profit_over_rti"
            ],
        }
    )
    for table in (F_RANGES, B_RANGES, D_RANGES):
        for label, rng in table.items():
            rows.append(_row(seed, label.split()[0], label, "step", values[label], rng))
    return rows


def seed_items(
    seed: int, result: dict, rows: list[dict], p5_out: dict
) -> tuple[list, list]:
    surprises: list[str] = []
    unexpected: list[str] = []
    for r in rows:
        if not r["in_range"]:
            surprises.append(
                f"seed {seed} {r['build']}: {r['row']} {r['figure']} = {_f(r['value'])} (range {_fr(r['range'])})"
            )
        if r["unexpected"]:
            reason = (
                "off by more than 1%"
                if r["rule"] == "direct"
                else "outside twice its range"
            )
            unexpected.append(
                f"seed {seed} {r['build']}: {r['row']} {r['figure']} = {_f(r['value'])} {reason} {_fr(r['range'])}"
            )
    for item, p in result["predictions"].items():
        if p.get("unexpected"):
            unexpected.append(
                f"seed {seed}: section 5.4 item {item} (dagger) missed: {p['value']}"
            )
        elif not p["holds"]:
            surprises.append(
                f"seed {seed}: section 5.4 item {item} missed: {p['value']}"
            )
    if p5_out.get("largest") is not None and p5_out["largest"] > P5_UNEXPECTED:
        unexpected.append(
            f"seed {seed}: P5's largest residual {p5_out['largest']:.3e} is above 1e-6"
        )
    for build in BUILDS:
        for name, count in result["section14"][build].items():
            if count:
                unexpected.append(f"seed {seed} {build}: {count} {name}")
    if not result["evidence"]["O"]["further"]:
        unexpected.append(f"seed {seed}: section 5.5 evidence reads 'no' for O")
    return surprises, unexpected


# --- output ------------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _f(x: Any) -> str:
    if isinstance(x, bool) or x is None:
        return str(x)
    if isinstance(x, float | np.floating):
        x = float(x)
        if not math.isfinite(x):
            return str(x)
        if x == 0:
            return "0"
        if abs(x) < 0.01:
            return f"{x:.3e}"
        return f"{x:,.4f}" if abs(x) < 1000 else f"{x:,.0f}"
    if isinstance(x, int | np.integer):
        return f"{int(x):,}"
    return str(x)


def _fr(rng: tuple[float, float]) -> str:
    low, high = rng
    return f"<= {_f(high)}" if math.isinf(low) else f"{_f(low)}-{_f(high)}"


def render(out: dict) -> str:
    lines = ["# UK firm tier 2 step T4: public sector coverage (check)", ""]
    say = lines.append
    say(f"- commit: {out['commit']}")
    say(f"- status: **{out['status']}**")
    say(
        f"- R7: {out['R7']['holds']}; changed against {BASE_COMMIT}: {out['R7']['changed']}"
    )
    say("")
    say("## Conditions")
    say("")
    say(
        "| seed | P1 start | P2 | P3 (largest) | P4 | P5 (largest) | P6 (largest) | P7 | P1 end |"
    )
    say("|---|---|---|---|---|---|---|---|---|")
    for seed, p in out["P"].items():
        p5_text = (
            p["P5"].get("F2")
            if p["P5"]["holds"] is None
            else f"{p['P5']['holds']} ({_f(p['P5']['largest'])})"
        )
        say(
            f"| {seed} | {p['P1 start']} | {p['P2']['holds']} | {p['P3']['holds']} ({_f(p['P3']['largest'])}) | "
            f"{p['P4']['holds']} | {p5_text} | {p['P6']['holds']} ({_f(p['P6']['largest'])}) | "
            f"{p['P7']} | {out['P1 end']} |"
        )
    for seed, f in out["figures"].items():
        say("")
        say(f"## Seed {seed}")
        split = {b: f["split"][b] for b in BUILDS}
        say("")
        say("### Section 9.1 ties and the public-bodies split (M2, M4, M5)")
        say("")
        say("| figure | ref | step |")
        say("|---|---|---|")
        for part in ("all", "public_bodies", "excluding_public_bodies"):
            for k in (
                "nic",
                "nic_before_allowance",
                "employment_allowance",
                "levy",
                "paybill",
                "employees",
            ):
                say(
                    f"| {part} {k} | {_f(split['ref']['figures'][part][k])} | {_f(split['step']['figures'][part][k])} |"
                )
        for k in split["step"]["mean_pay"]:
            say(
                f"| mean pay {k} | {_f(split['ref']['mean_pay'][k])} | {_f(split['step']['mean_pay'][k])} |"
            )
        for k in split["step"]["shares"]:
            say(
                f"| share {k} | {_f(split['ref']['shares'][k])} | {_f(split['step']['shares'][k])} |"
            )
        for k in split["step"]["against_official"]:
            say(
                f"| {k} | {_f(split['ref']['against_official'][k])} | {_f(split['step']['against_official'][k])} |"
            )
        for s in (5, 6):
            say(
                f"| factor status {s} (rho {_f(f['factors']['rho'][s])}) | "
                f"{_f(f['factors']['ref'][s]['scale_factor'])} | {_f(f['factors']['step'][s]['scale_factor'])} |"
            )
        say("")
        say("### Ties with residuals (P3: T3's results; P5: policyengine-uk)")
        say("")
        say("| condition | tie group | ties | largest relative residual |")
        say("|---|---|---|---|")
        p_seed = out["P"][seed]
        for name in ("P3", "P5"):
            groups: dict[str, list[float]] = {}
            for path, r in p_seed[name].get("residuals", []):
                key = "/".join(path.strip("/").split("/")[:2])
                groups.setdefault(key, []).append(r)
            for key, rs in groups.items():
                say(f"| {name} | {key} | {len(rs)} | {_f(max(rs))} |")
        say("")
        say("### The pin (P4, M1) and the receipts' public records (M8)")
        say("")
        say(
            "| build | status | weighted ons_employment | pin | miss | half largest row weight | receipt after | rows | weight | largest before -> after |"
        )
        say("|---|---|---|---|---|---|---|---|---|---|")
        for b in BUILDS:
            for st in (5, 6):
                d = f["pins"][b]["detail"][str(st)]
                m8 = f["factors"][b][st]
                say(
                    f"| {b} | {st} | {_f(d['weighted ons_employment'])} | {_f(d['pin'])} | "
                    f"{_f(d['weighted ons_employment'] - d['pin'])} | {_f(d['half largest row weight'])} | "
                    f"{_f(d['receipt weighted_employment_after'])} | {_f(m8['rows'])} | {_f(m8['weight'])} | "
                    f"{_f(m8['largest_headcount_before'])} -> {_f(m8['largest_headcount_after'])} |"
                )
        for b in BUILDS:
            for st in (5, 6):
                split_m1 = f["pins"][b]["detail"][str(st)]["by section (M1)"]
                say(
                    f"- {b} status {st} weighted ons_employment by section (M1): {json.dumps(_jsonable(split_m1))}"
                )
        say("")
        say("### Four-way split (M3)")
        say("")
        say(
            "| build | part | firms | rows | employees | ons_employment | paybill | NIC | levy |"
        )
        say("|---|---|---|---|---|---|---|---|---|")
        for b in BUILDS:
            for part, x in split[b]["figures"].items():
                say(
                    f"| {b} | {part} | {_f(x['firms'])} | {_f(x['rows'])} | {_f(x['employees'])} | "
                    f"{_f(x['ons_employment'])} | {_f(x['paybill'])} | {_f(x['nic'])} | {_f(x['levy'])} |"
                )
        say("")
        say("### Section 5: class decomposition (M11)")
        say("")
        say(
            "| scope | class | frame | employees ref | employees step | paybill change | NIC change | levy change |"
        )
        say("|---|---|---|---|---|---|---|---|")
        for scope, entry in f["classes"].items():
            for cls, per in entry["classes"].items():
                for part in ("in_frame", "out_of_frame"):
                    x = per[part]
                    say(
                        f"| {scope} | {cls} | {part} | {_f(x['ref']['employees'])} | {_f(x['step']['employees'])} | "
                        f"{_f(x['change']['paybill'])} | {_f(x['change']['nic'])} | {_f(x['change']['levy'])} |"
                    )
            say(
                f"| {scope} | all | all | {_f(entry['ref']['employees'])} | {_f(entry['step']['employees'])} | "
                f"{_f(entry['change']['paybill'])} | {_f(entry['change']['nic'])} | {_f(entry['change']['levy'])} |"
            )
        say("")
        for s, t in f["factor_test"].items():
            say(
                f"- factor test status {s}: in-frame C1a step / ref {_f(t['ratio'])}, rho {_f(t['rho'])}, "
                f"bounds {_fr(t['bounds'])}: {'yes' if t['holds'] else 'no'}"
            )
        for item, p in f["predictions"].items():
            mark = " (dagger)" if p.get("dagger") else ""
            say(
                f"- section 5.4 item {item}{mark}: {'yes' if p['holds'] else 'no'}; {json.dumps(_jsonable(p['value']), default=str)}"
            )
        ev = f["evidence"]
        say("")
        say("### Section 5.5 evidence (paybill / RTI)")
        say("")
        for name in ("O", "P", "Q", "O+P+Q"):
            say(
                f"- {name}: ref {_f(ev[name]['ref'])}, step {_f(ev[name]['step'])}, further on step: {ev[name]['further']}"
            )
        say("")
        say("### Sections (M6, M9), every section, by group")
        say("")
        say(
            "| build | section | group | firms | rows | employees | paybill | NIC | levy |"
        )
        say("|---|---|---|---|---|---|---|---|---|")
        for b in BUILDS:
            for sec, entry in f["sections"][b]["by_section"].items():
                for part in (
                    "all",
                    *coverage.UK_FIRM_PUBLIC_SECTOR_COVERAGE_GROUPS,
                    "public_bodies",
                ):
                    x = entry[part]
                    say(
                        f"| {b} | {sec} | {part} | {_f(x['firms'])} | {_f(x['rows'])} | {_f(x['employees'])} | "
                        f"{_f(x['paybill'])} | {_f(x['nic'])} | {_f(x['levy'])} |"
                    )
        say("")
        say(
            "| build | scope | frame employees | frame paybill | paybill / RTI | employees / RTI | pay per head / RTI | priv.+np. / frame | priv.+np. / RTI | public / RTI |"
        )
        say("|---|---|---|---|---|---|---|---|---|---|")
        for b in BUILDS:
            for name, x in f["sections"][b]["focus"].items():
                say(
                    f"| {b} | {name} | {_f(x['frame_employees'])} | {_f(x['frame_paybill'])} | {_f(x['paybill_over_rti'])} | "
                    f"{_f(x['employees_over_rti'])} | {_f(x['pay_per_head_over_rti'])} | "
                    f"{_f(x['private_non_profit_over_frame'])} | {_f(x['private_non_profit_over_rti'])} | {_f(x['public_over_rti'])} |"
                )
        say("")
        say("### Placement of the pinned headcount (M10)")
        say("")
        for b in BUILDS:
            pl = f["placement"][b]
            say(
                f"- {b}: O {_f(pl['O'])}, P {_f(pl['P'])}, Q {_f(pl['Q'])}, other {_f(pl['other'])}; by section {json.dumps(_jsonable(pl['share_by_section']))}"
            )
        say("")
        say("### 250+ (M7; the OS45 items for T6), in-frame rows, final bands")
        say("")
        say(
            "| build | status | band | firms | rows | employees | paybill | NIC | levy |"
        )
        say("|---|---|---|---|---|---|---|---|---|")
        for b in BUILDS:
            for status, bands in f["top_band"][b]["cells"].items():
                for band, x in bands.items():
                    say(
                        f"| {b} | {status} | {band} | {_f(x['firms'])} | {_f(x['rows'])} | {_f(x['employees'])} | "
                        f"{_f(x['paybill'])} | {_f(x['nic'])} | {_f(x['levy'])} |"
                    )
        top = f["top_band"]["step"]
        say("")
        say(
            f"- step, count at 250+ / Table 12 (final): {json.dumps(_jsonable(top['final_count_over_table12']))}"
        )
        say(
            f"- step, draw-time firms at 250+: {json.dumps(_jsonable(top['draw_time_firms']))}; / Table 12: {json.dumps(_jsonable(top['draw_time_count_over_table12']))}"
        )
        say("")
        say("### Triggers (step)")
        say("")
        for name, t in f["triggers"].items():
            say(
                f"- {name}: fires {t['fires']}; {json.dumps(_jsonable({k: v for k, v in t.items() if k != 'fires'}))}"
            )
    say("")
    say("## Section 9.2 figures beside their ranges")
    say("")
    say("| seed | build | row | figure | value | range | in range | unexpected |")
    say("|---|---|---|---|---|---|---|---|")
    for r in out["ranges"]:
        say(
            f"| {r['seed']} | {r['build']} | {r['row']} | {r['figure']} | {_f(r['value'])} | {_fr(r['range'])} | "
            f"{'yes' if r['in_range'] else 'no'} | {'YES' if r['unexpected'] else 'no'} |"
        )
    say("")
    say("## Across seeds")
    say("")
    for k, v in out["across seeds"].items():
        say(f"- {k}: {v}")
    if out["proposal"]:
        say("")
        say("## T4 proposes T4a: public headcount by industry (inputs)")
        say("")
        for seed, f in out["figures"].items():
            say(f"- seed {seed}: {json.dumps(_jsonable(f['t4a_inputs']), default=str)}")
    say("")
    say("## Surprises (outside range; change nothing)")
    say("")
    lines.extend(f"- {s}" for s in out["surprises"]) if out["surprises"] else say(
        "- none"
    )
    say("")
    say("## Unexpected (report to the parent at once)")
    say("")
    lines.extend(f"- {u}" for u in out["unexpected"]) if out["unexpected"] else say(
        "- none"
    )
    return "\n".join(lines) + "\n"


# --- main ----------------------------------------------------------------------------------


def _stop(messages: list[str]) -> int:
    for message in messages:
        print(message)
    return 2


def _load(folder: Path) -> tuple[pd.DataFrame, dict]:
    table = pd.read_parquet(folder / "uk_firms.parquet")
    receipt = json.loads((folder / "uk_firms.receipt.json").read_text())
    return table, receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--t3-results", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    # OS47: exit 0 or 2 only. Any exception other than the stops below prints
    # one line naming its type and the step, writes nothing, and exits 2.
    where = ["arguments"]
    try:
        return _run(args, where)
    except Exception as error:  # noqa: BLE001
        print(f"stop (error): {type(error).__name__} at {where[0]}")
        return 2


def _run(args: argparse.Namespace, where: list[str]) -> int:
    builds = args.builds.resolve()
    notes = args.t3_results.resolve().parent
    started = time.time()

    where[0] = "P7"
    # P7: never write inside the builds. Tested against --builds (the T3
    # builds folder in the real run), resolved.
    if args.out is not None and args.out.resolve().is_relative_to(builds):
        return _stop([f"stop P7: --out {args.out} is inside --builds {builds}"])

    # 1. R7 and the clean tree.
    where[0] = "R7"
    clean, dirty, commit = clean_tree()
    if not clean:
        return _stop(
            [f"stop R7: uncommitted changes under packages/ or tools/:\n{dirty}"]
        )
    r7_out = r7()
    if not r7_out["holds"]:
        return _stop([f"stop R7: {json.dumps(r7_out)}"])

    # 2. P1 at the start.
    where[0] = "P1 (start)"
    start = snapshot(builds, notes, args.t3_results, args.seeds)
    bad = p1_failures(start, builds, args.seeds)
    if bad:
        return _stop([f"stop S1 (P1, start): {b}" for b in bad])

    # 3. P2-P7 per seed, on figures held in memory.
    where[0] = "reading the T3 results and fixtures"
    t3 = json.loads(args.t3_results.read_text())
    table12 = pd.read_csv(
        TABLE12, dtype={"industry_group": str, "employment_band": str}
    )
    rti = read_uk_firm_rti_section(RTI_DIR)
    pins = dict(coverage.read_uk_firm_public_sector_source(PUBLIC).headcount)
    conditions: dict[int, dict[str, Any]] = {}
    figures: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        where[0] = f"seed {seed}: loading the builds"
        r_table, r_receipt = _load(builds / f"seed{seed}" / "ref")
        s_table, s_receipt = _load(builds / f"seed{seed}" / "step")
        p: dict[str, Any] = {"P1 start": True, "P7": True}
        where[0] = f"seed {seed}: P2"
        p["P2"] = coverage.pair_conditions(r_table, s_table)
        if not p["P2"]["holds"]:
            return _stop([f"stop S2 (P2): seed {seed}: {p['P2']['detail']}"])
        where[0] = f"seed {seed}: computing the figures"
        try:
            result = coverage.uk_firm_public_sector_coverage(
                r_table, s_table, r_receipt, s_receipt, rti, table12, pins
            )
        except ValueError as error:
            return _stop([f"stop S2 (P2/R4): seed {seed}: {error}"])
        del r_table, s_table
        t3_figures = t3.get("figures", {}).get(str(seed))
        if t3_figures is None:
            return _stop([f"stop S3 (P3): seed {seed}: no figures in the T3 results"])
        where[0] = f"seed {seed}: P3"
        p["P3"] = p3(result, t3_figures, table12)
        if not p["P3"]["holds"]:
            return _stop(
                [
                    f"stop S3 (P3): seed {seed}: {path} relative residual {r:.3e}"
                    for path, r in p["P3"]["failing"]
                ]
            )
        where[0] = f"seed {seed}: P4"
        p["P4"] = p4(result, pins)
        if not p["P4"]["holds"]:
            return _stop(
                [f"stop S3 (P4): seed {seed}: {x}" for x in p["P4"]["failing"]]
            )
        where[0] = f"seed {seed}: P5"
        p["P5"] = p5(result, builds, notes, seed)
        if p["P5"]["holds"] is False:
            return _stop(
                [
                    f"stop S4 (P5): seed {seed}: {path} relative residual {r:.3e}"
                    for path, r in p["P5"]["failing"]
                ]
            )
        where[0] = f"seed {seed}: P6"
        p["P6"] = p6(result)
        if not p["P6"]["holds"]:
            return _stop(
                [
                    f"stop (P6): seed {seed}: {name} relative residual {r:.3e}"
                    for name, r in p["P6"]["failing"]
                ]
            )
        conditions[seed] = p
        figures[seed] = result

    # 4. Figures, ranges, surprises, unexpected (in memory).
    where[0] = "ranges and items"
    ranges: list[dict[str, Any]] = []
    surprises: list[str] = []
    unexpected: list[str] = []
    for seed, result in figures.items():
        rows = range_rows(seed, result)
        ranges += rows
        s, u = seed_items(seed, result, rows, conditions[seed]["P5"])
        surprises += s
        unexpected += u
    across = {
        "T3 moved O and P further from RTI (section 5.5)": coverage.seeds_outcome(
            {s: r["evidence"]["O and P further"] for s, r in figures.items()}
        ),
        "through the rescale (section 5.4 items 1-3 hold)": coverage.seeds_outcome(
            {
                s: all(r["predictions"][i]["holds"] for i in ("1", "2", "3"))
                for s, r in figures.items()
            }
        ),
        "PR1": coverage.seeds_outcome(
            {s: r["triggers"]["PR1"]["fires"] for s, r in figures.items()}
        ),
        "PR2": coverage.seeds_outcome(
            {s: r["triggers"]["PR2"]["fires"] for s, r in figures.items()}
        ),
    }
    for name in ("PR1", "PR2"):
        if across[name] == "mixed":
            unexpected.append(f"{name} is mixed across seeds (no proposal from it)")
    proposal = across["PR1"] == "yes" or across["PR2"] == "yes"
    across["T4 proposes T4a"] = proposal

    # 5. P1 at the end; only then print or write.
    where[0] = "P1 (end)"
    end = snapshot(builds, notes, args.t3_results, args.seeds)
    changed = p1_changed(start, end) + p1_failures(end, builds, args.seeds)
    if changed:
        return _stop([f"stop S1 (P1, end): {c}" for c in changed])
    ended = time.time()

    where[0] = "rendering"
    f2 = any(p["P5"]["holds"] is None for p in conditions.values())
    status = "runs, unexpected" if unexpected else "runs"
    if f2:
        status += (
            " (F2: judged on the doubles; not tied to policyengine-uk on these builds)"
        )
    if sorted(args.seeds) != sorted(SEEDS):
        status += f" (not the pre-registered seed set: seeds {sorted(args.seeds)})"
    out = {
        "commit": commit,
        "status": status,
        "R7": r7_out,
        "P": conditions,
        "P1 end": True,
        "figures": figures,
        "ranges": ranges,
        "across seeds": across,
        "proposal": proposal,
        "surprises": surprises,
        "unexpected": unexpected,
    }
    # Everything is rendered and serialised before the first write, so an
    # error leaves nothing behind.
    report = render(out)
    results = json.dumps(_jsonable(out), indent=2, default=str) + "\n"
    provenance = {
        "commit": commit,
        "base_commit": BASE_COMMIT,
        "start": started,
        "end": ended,
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ended)),
        "sha256_at_start": start["files"],
        "sha256_at_end": end["files"],
    }
    provenance_text = json.dumps(_jsonable(provenance), indent=2) + "\n"
    where[0] = "writing"
    print(report)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "public_sector_coverage_report.md").write_text(report)
        (args.out / "public_sector_coverage_results.json").write_text(results)
        (args.out / "provenance.json").write_text(provenance_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
