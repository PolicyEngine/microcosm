"""Fit report for UK firm tier 2 step 6b: PAYE RTI check by SIC section (pre-registered).

Builds cell A (step 1 on the paper targets, 3c's cell A arguments, with
``paybill_anchor_dir`` and ``paye_rti_check``) twice per seed on thinned
builds (``UKFirmGenerationConfig.fast``): ``ref`` as step 6a built it, and
``step`` with ``rti_section_dir`` as well. Both are kept on disk for the
policyengine-uk check. It checks them against step 6a's and step 5's saved
results and prints every condition and figure beside its pre-written value
or range. The step "runs" if every class R and P condition holds; there is
no class T or S.

Usage::

    uv run python tools/report_uk_firm_rti_section_check_fit.py \\
        --builds fit6b/builds --out fit6b \\
        --saved-6a fit6a/results.pkl --saved-5 fit5/results.pkl
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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
from microcosm.build.uk_runtime.firm_generation import (
    EMPLOYMENT_BANDS,
    UKFirmGenerationConfig,
)
from microcosm.build.uk_runtime.firm_paybill import read_uk_firm_paybill_source
from microcosm.build.uk_runtime.firm_rti_section_check import (
    UK_FIRM_RTI_FRAME_SECTIONS,
    read_uk_firm_rti_section,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_uk_firm_bpe_coverage_fit import (  # noqa: E402
    ATTRIBUTES,
    CONSUMPTION,
    FIXTURES,
    PAYBILL,
    PROCESSED,
    REPOSITORY_ROOT,
    SUT,
    MixDoubleRules,
)
from report_uk_firm_paye_rti_check_fit import _solve_summary  # noqa: E402

ANCHORS = FIXTURES / "firm_paybill_anchor_2024"
RTI_SECTION = FIXTURES / "firm_rti_section_2024_25"
BASE_COMMIT = "263c86327"
UNCHANGED_PATHS = (
    "packages/microcosm-build/tests/fixtures/uk/firm_paybill_anchor_2024",
    "packages/microcosm-build/tests/fixtures/uk/firm_paybill_2024",
    "packages/microcosm-build/tests/fixtures/uk/firm_attributes_2025",
    "packages/microcosm-build/tests/fixtures/uk/firm_2024_25",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_paper_parity.py",
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_paye_rti_check.py",
    ".github",
)
NEW_KEYS = ("uk_firm_paye_rti_check.by_section", "inputs.rti_section_check")

# Section 9, class P.
P1_TOL = 1e-6
P2_TOL = 1e-9
P4_TOL = 1e-9
P5_TOL = 1e-6

# 7.1: RTI employees (thousands) and pay (£bn) by section, and the frame
# ratio ranges (employees, paybill) on every seed. T is compared with T-U.
RANGES_71: dict[str, tuple[tuple[float, float], ...]] = {
    "A": ((80, 340), (2.4, 9.8), (2.24, 9.51), (2.32, 9.84)),
    "B": ((20, 90), (1.3, 5.3), (0.73, 4.07), (0.75, 4.21)),
    "C": ((1_920, 3_560), (81, 151), (0.72, 1.47), (0.75, 1.52)),
    "D": ((60, 250), (3.6, 14.4), (0.31, 1.53), (0.32, 1.58)),
    "E": ((120, 480), (5.0, 19.9), (0.38, 2.06), (0.40, 2.13)),
    "F": ((810, 1_500), (35, 66), (1.44, 2.79), (1.50, 2.88)),
    "G": ((2_790, 5_190), (86, 159), (0.95, 1.78), (0.98, 1.84)),
    "H": ((920, 1_700), (39, 73), (0.55, 1.14), (0.57, 1.18)),
    "I": ((1_160, 2_570), (24, 54), (0.84, 1.99), (0.86, 2.06)),
    "J": ((900, 1_670), (54, 101), (1.01, 1.93), (1.04, 2.00)),
    "K": ((830, 1_550), (68, 126), (0.19, 0.42), (0.19, 0.43)),
    "L": ((230, 930), (8.9, 35.7), (0.81, 3.59), (0.84, 3.72)),
    "M": ((1_700, 3_150), (91, 168), (0.86, 1.71), (0.89, 1.77)),
    "N": ((1_300, 2_890), (46, 103), (0.75, 1.87), (0.78, 1.93)),
    "O": ((1_430, 2_660), (55, 102), (0.05, 0.12), (0.06, 0.12)),
    "P": ((2_850, 5_290), (93, 173), (0.27, 0.51), (0.28, 0.53)),
    "Q": ((3_660, 6_790), (122, 226), (0.05, 0.11), (0.05, 0.11)),
    "R": ((290, 1_170), (8.5, 33.9), (0.62, 3.04), (0.65, 3.15)),
    "S": ((270, 1_080), (8.2, 33.0), (0.35, 1.43), (0.36, 1.48)),
    "T-U": ((40, 170), (0.7, 2.7)),
}
# 7.2.
OQ_MAX = 0.15
P_RANGE = (0.25, 0.60)
OPQ_RTI_EMPLOYEES = (8.8e6, 11.5e6)
OPQ_RTI_PAY = (310e9, 400e9)
OPQ_RATIO = (0.17, 0.23)
K_MAX = 0.45
A_MIN = 2.0
F_MIN = 1.4
OTHER_RTI_EMPLOYEES = (17.0e6, 21.0e6)
OTHER_RATIO = (1.09, 1.36)
OTHER_LESS_PROPRIETORS_MIN = 1.0
NATIONAL_GAP = (167e9, 174e9)
OPQ_GAP = (240e9, 333e9)
K_GAP = (39e9, 102e9)
OTHER_GAP = (-270e9, -105e9)
PAY_PER_HEAD = (0.85, 1.25)
PAY_PER_HEAD_I_N = (1.00, 1.60)
PAY_PER_HEAD_MIN_RTI = 500_000
NATIONAL_PAY_PER_HEAD = 1.035  # ASHE all-employees mean ÷ RTI pay per employee
T_U_EMPLOYEES_MAX = 0.01
T_U_PAY_MAX = 0.005
E3_PRACTICE = 0.0005
STATUS_5_6_TOTAL = (485e3, 571e3)
OPQ_FRAME_HEADCOUNT = (1.93e6, 2.03e6)
STATUS_5_6_SHARE_MAX = 0.30

EXPOSURE = (
    "Step 6a's national ratios and four groups (in-sample here).",
    "The frame side by section on every seed (section 2 of the pre-registration).",
    "ASHE jobs and mean pay by section (a held fixture): the section pattern was visible before.",
    "The reviewer's unverified recall of earlier RTI releases by industry (widened I and N).",
    "Post hoc, recorded after the pre-registration (11:32 UTC) and before this report: the "
    "design-note amendment (11:34-11:38 UTC) found the frame's firm counts by ONS industry "
    "group far from ONS (health 0.15x, finance 0.45x, retail 1.9-2.0x), because the solve "
    "chases HMRC VAT traders by sector. That is exposure for reading the section ratios.",
)


def _config(seed: int, rules: MixDoubleRules) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig.fast(seed=seed, firm_rules=rules).with_vintage(
        "2024-25"
    )


def _build(seed: int, out: Path, with_sections: bool) -> dict[str, Any]:
    rules = MixDoubleRules()
    extra = {"rti_section_dir": RTI_SECTION} if with_sections else {}
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=out,
        rules=rules,
        config=_config(seed, rules),
        paybill_dir=PAYBILL,
        consumption_dir=CONSUMPTION,
        sut_industry_dir=SUT,
        sut_input_ratio=True,
        paybill_anchor_dir=ANCHORS,
        paye_rti_check=True,
        **extra,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(built: dict, seconds: float) -> dict[str, Any]:
    firms, table, receipt = built["result"].firms, built["table"], built["receipt"]
    weight = table["firm_weight"].to_numpy(np.float64)
    diagnostics = pd.DataFrame(receipt["target_diagnostics"]).set_index("target_name")
    return {
        "seconds": seconds,
        "firm_id": firms["firm_id"].to_numpy(),
        "base_weight": firms["base_weight"].to_numpy(np.float64),
        "weights": firms["firm_weight"].to_numpy(np.float64),
        "receipt": receipt,
        "record": receipt["uk_firm_paye_rti_check"],
        "anchor": receipt["uk_firm_paybill_anchor"],
        "solve": _solve_summary(built),
        "section_paybill_bn": (
            pd.Series(weight * table["firm_paybill"].to_numpy(np.float64))
            .groupby(table["firm_sic_section"].to_numpy())
            .sum()
            / 1e9
        ).to_dict(),
        "band_targets": {
            band: {
                "estimate": float(
                    diagnostics.at[f"ons_firm_employment/{band}", "estimate"]
                ),
                "target": float(
                    diagnostics.at[f"ons_firm_employment/{band}", "target"]
                ),
            }
            for band in EMPLOYMENT_BANDS
        },
        "parquet_sha256": _sha256(Path(built["table_path"])),
    }


def _run_seed(seed: int, builds: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"seed": seed}
    for name, with_sections in (("ref", False), ("step", True)):
        directory = builds / f"seed{seed}" / name
        started = time.time()
        built = _build(seed, directory, with_sections)
        out[name] = _summary(built, round(time.time() - started, 1))
        print(f"seed {seed} {name}: {out[name]['seconds']} s", file=sys.stderr)
    ref_table = pd.read_parquet(builds / f"seed{seed}" / "ref" / "uk_firms.parquet")
    step_table = pd.read_parquet(builds / f"seed{seed}" / "step" / "uk_firms.parquet")
    try:
        pd.testing.assert_frame_equal(ref_table, step_table)
        out["p3_table_equal"] = True
    except AssertionError as error:
        out["p3_table_equal"] = f"differ: {error}"
    stripped = copy.deepcopy(out["step"]["receipt"])
    stripped["uk_firm_paye_rti_check"].pop("by_section", None)
    stripped["inputs"].pop("rti_section_check", None)
    out["p3_receipt_equal"] = stripped == out["ref"]["receipt"]
    return out


# --- conditions -----------------------------------------------------------------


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


def _extractor_check() -> tuple[bool, str]:
    provenance = json.loads((RTI_SECTION / "provenance.json").read_text())
    checks = provenance["extraction_checks"]
    ok = all(checks[k]["passed"] for k in ("E1", "E2", "E3", "E4"))
    return ok, (
        "E1-E4 passed in provenance; the implementer runs --check against the "
        "workbook copy (not this tool)"
    )


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def _max_rel(a: Any, b: Any) -> float:
    """Largest relative difference between two nested records (inf on a shape change)."""

    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return math.inf
        return max((_max_rel(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return math.inf
        return max((_max_rel(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return 0.0 if a == b else math.inf
    if isinstance(a, (int, float, np.floating)) and isinstance(
        b, (int, float, np.floating)
    ):
        return 0.0 if a == b else _rel(float(a), float(b))
    return 0.0 if a == b else math.inf


def _in(value: float | None, bounds: tuple[float, float]) -> bool:
    return value is not None and bounds[0] <= value <= bounds[1]


def _load(path: Path | None) -> list | None:
    if path is None or not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - this work's own saved results


def _r4(record: dict) -> bool:
    by = record["by_section"]
    sections, national = by["sections"], record["national"]
    groups = national["groups"]
    ok = True
    for key in (
        "weighted_employees",
        "weighted_employees_less_proprietors",
        "weighted_paybill_gbp",
    ):
        total = national["totals"][key]
        ok &= (
            _rel(sum(s["frame"]["whole_table"][key] for s in sections.values()), total)
            <= P2_TOL
        )
        ok &= (
            _rel(
                sum(g["frame"]["whole_table"][key] for g in by["groups"].values()),
                total,
            )
            <= P2_TOL
        )
        framed = sum(
            groups[g][key]
            for g in (
                "in_frame_statuses_1_4",
                "in_frame_statuses_5_6",
                "in_frame_status_7",
            )
        )
        ok &= (
            _rel(
                sum(s["frame"]["in_frame_only"][key] for s in sections.values()), framed
            )
            <= P2_TOL
        )
        for reading in ("in_frame_statuses_5_6", "in_frame_status_7"):
            ok &= (
                _rel(
                    sum(s["frame"][reading][key] for s in sections.values()),
                    groups[reading][key],
                )
                <= P2_TOL
            )
    ok &= by["totals"]["frame"]["outside_sections_a_to_s"]["weighted_firms"] == 0.0
    return bool(ok)  # fmt: skip


def evaluate(results: list, saved_6a: list | None, saved_5: list | None) -> dict:
    unchanged, detail = _unchanged()
    extractor_ok, extractor_detail = _extractor_check()
    ashe = read_uk_firm_paybill_source(PAYBILL)
    source = read_uk_firm_rti_section(RTI_SECTION)
    conditions: list[tuple[str, str, int | str, Any, str, bool]] = [
        ("R", "R5 no change to listed paths", "-", detail, "no diff", unchanged),
        ("R", "R5/R6 extraction checks", "-", extractor_detail, "passed", extractor_ok),
        (
            "R",
            "R5 CSV sha256",
            "-",
            source.sha256,
            "bf7d432d…",
            source.sha256.startswith("bf7d432d5f1cfa6b"),
        ),
    ]
    reports: list[tuple[str, int | str, Any, str, bool]] = []
    unexpected: list[str] = []
    for r in results:
        seed = r["seed"]
        ref, step = r["ref"], r["step"]
        record = step["record"]
        by = record["by_section"]
        conditions.append(
            ("R", "R4 identities at fit size", seed, _r4(record), "True", _r4(record))
        )
        conditions.append(
            ("R", "R1 ref has no by_section / input", seed,
             "by_section" not in ref["record"] and "rti_section_check" not in ref["receipt"]["inputs"],
             "True",
             "by_section" not in ref["record"] and "rti_section_check" not in ref["receipt"]["inputs"])
        )  # fmt: skip
        # P1 and P2 against 6a's saved cell A.
        old = next((s for s in (saved_6a or []) if s["seed"] == seed), None)
        for name, build in (("ref", ref), ("step", step)):
            if old is None:
                conditions.append(
                    ("P", f"P1/P2 {name} vs saved 6a", seed, "not found", "", False)
                )
                continue
            if not np.array_equal(old["firm_id"], build["firm_id"]):
                conditions.append(
                    ("P", f"P1 {name} firm ids", seed, "differ", "equal", False)
                )
                continue
            p1 = max(
                float(
                    np.max(
                        np.abs(build[k] - old[k]) / np.maximum(np.abs(old[k]), 1e-12)
                    )
                )
                for k in ("base_weight", "weights")
            )
            conditions.append(
                (
                    "P",
                    f"P1 {name} weights = 6a (≤ 1e-6)",
                    seed,
                    p1,
                    "≤ 1e-6",
                    p1 <= P1_TOL,
                )
            )
            for label, mine, theirs in (
                ("national", build["record"]["national"], old["record"]["national"]),
                (
                    "firm_counts",
                    build["record"]["firm_counts"],
                    old["record"]["firm_counts"],
                ),
                ("anchor record", build["anchor"], old["anchor"]),
                ("solve scores", build["solve"], old["solve"]),
                ("band_targets", build["band_targets"], old["band_targets"]),
                (
                    "section_paybill_bn",
                    build["section_paybill_bn"],
                    old["section_paybill_bn"],
                ),
            ):
                rel = _max_rel(mine, theirs)
                conditions.append(
                    ("P", f"P2 {name} {label} = 6a", seed, rel, "≤ 1e-9", rel <= P2_TOL)
                )
        # P3.
        conditions.append(
            (
                "P",
                "P3 ref/step parquet equal",
                seed,
                r["p3_table_equal"],
                "True",
                r["p3_table_equal"] is True,
            )
        )
        conditions.append(
            (
                "P",
                "P3 receipts differ only in the two keys",
                seed,
                r["p3_receipt_equal"],
                "True",
                bool(r["p3_receipt_equal"]),
            )
        )
        # P4.
        old5 = next((s for s in (saved_5 or []) if s["seed"] == seed), None)
        sections = by["sections"]
        if old5 is None or old is None:
            conditions.append(
                ("P", "P4 against step 5 / 6a saved", seed, "not found", "", False)
            )
        else:
            heads = old5["A"]["section_employees_thousand"]
            pay = old["section_paybill_bn"]
            rel = max(
                max(
                    _rel(
                        sections[s]["frame"]["whole_table"]["weighted_employees"] / 1e3,
                        heads.get(s, 0.0),
                    ),
                    _rel(
                        sections[s]["frame"]["whole_table"]["weighted_paybill_gbp"]
                        / 1e9,
                        pay.get(s, 0.0),
                    ),
                )
                for s in UK_FIRM_RTI_FRAME_SECTIONS
            )
            extra = set(heads) - set(UK_FIRM_RTI_FRAME_SECTIONS)
            conditions.append(
                (
                    "P",
                    "P4 section employees and paybill = saved",
                    seed,
                    rel,
                    "≤ 1e-9",
                    rel <= P4_TOL and not extra,
                )
            )
        # P5.
        rel = max(
            _rel(
                sections[s]["frame"]["whole_table"]["weighted_paybill_gbp"]
                / sections[s]["frame"]["whole_table"]["weighted_employees"],
                ashe.section_mean[s],
            )
            for s in UK_FIRM_RTI_FRAME_SECTIONS
        )
        conditions.append(("P", "P5 paybill ÷ employees = ASHE mean", seed, rel, "≤ 1e-6", rel <= P5_TOL))  # fmt: skip

        # 7.1 ratio ranges (RTI ranges are seed-free, checked once below).
        for s in UK_FIRM_RTI_FRAME_SECTIONS:
            ratios = sections[s]["ratios"]["whole_table"]
            for label, value, bounds in (
                ("employees", ratios["employees_over_rti"], RANGES_71[s][2]),
                ("paybill", ratios["paybill_over_rti"], RANGES_71[s][3]),
            ):
                reports.append(
                    (
                        f"7.1 {s} frame {label} ÷ RTI",
                        seed,
                        value,
                        f"{bounds[0]}–{bounds[1]}",
                        _in(value, bounds),
                    )
                )

        # 7.2.
        g = by["groups"]
        add = []
        for s in ("O", "Q"):
            for label, key in (
                ("employees", "employees_over_rti"),
                ("paybill", "paybill_over_rti"),
            ):
                v = sections[s]["ratios"]["whole_table"][key]
                add.append((f"7.2.1 {s} {label} ÷ RTI", v, f"< {OQ_MAX}", v < OQ_MAX))
        for label, key in (
            ("employees", "employees_over_rti"),
            ("paybill", "paybill_over_rti"),
        ):
            v = sections["P"]["ratios"]["whole_table"][key]
            add.append(
                (
                    f"7.2.2 P {label} ÷ RTI",
                    v,
                    f"{P_RANGE[0]}–{P_RANGE[1]}",
                    _in(v, P_RANGE),
                )
            )
        opq = g["O_P_Q"]
        add += [
            ("7.2.3 O+P+Q RTI employees", opq["rti"]["payrolled_employees"], "8.8m–11.5m", _in(opq["rti"]["payrolled_employees"], OPQ_RTI_EMPLOYEES)),
            ("7.2.3 O+P+Q RTI pay", opq["rti"]["aggregate_pay_gbp"], "£310bn–£400bn", _in(opq["rti"]["aggregate_pay_gbp"], OPQ_RTI_PAY)),
            ("7.2.3 O+P+Q employees ÷ RTI", opq["ratios"]["whole_table"]["employees_over_rti"], "0.17–0.23", _in(opq["ratios"]["whole_table"]["employees_over_rti"], OPQ_RATIO)),
            ("7.2.3 O+P+Q paybill ÷ RTI", opq["ratios"]["whole_table"]["paybill_over_rti"], "0.17–0.23", _in(opq["ratios"]["whole_table"]["paybill_over_rti"], OPQ_RATIO)),
        ]  # fmt: skip
        for label, key in (
            ("employees", "employees_over_rti"),
            ("paybill", "paybill_over_rti"),
        ):
            v = sections["K"]["ratios"]["whole_table"][key]
            add.append((f"7.2.4 K {label} ÷ RTI", v, f"< {K_MAX}", v < K_MAX))
            v = sections["A"]["ratios"]["whole_table"][key]
            add.append((f"7.2.5 A {label} ÷ RTI", v, f"> {A_MIN}", v > A_MIN))
            v = sections["F"]["ratios"]["whole_table"][key]
            add.append((f"7.2.5 F {label} ÷ RTI", v, f"> {F_MIN}", v > F_MIN))
        other = g["other"]
        add += [
            ("7.2.6 other RTI employees", other["rti"]["payrolled_employees"], "17.0m–21.0m", _in(other["rti"]["payrolled_employees"], OTHER_RTI_EMPLOYEES)),
            ("7.2.6 other employees ÷ RTI", other["ratios"]["whole_table"]["employees_over_rti"], "1.09–1.36", _in(other["ratios"]["whole_table"]["employees_over_rti"], OTHER_RATIO)),
            ("7.2.6 other less proprietors ÷ RTI", other["ratios"]["whole_table"]["employees_less_proprietors_over_rti"], "> 1.0", other["ratios"]["whole_table"]["employees_less_proprietors_over_rti"] > OTHER_LESS_PROPRIETORS_MIN),
        ]  # fmt: skip
        anchors = record["anchors"]
        national_gap = (
            anchors["paye_rti_aggregate_pay"]
            - record["national"]["totals"]["weighted_paybill_gbp"]
        )
        gaps = {
            name: g[name]["rti"]["aggregate_pay_gbp"]
            - g[name]["frame"]["whole_table"]["weighted_paybill_gbp"]
            for name in g
        }
        add += [
            ("7.2.7 national pay gap", national_gap, "£167bn–£174bn", _in(national_gap, NATIONAL_GAP)),
            ("7.2.7 O+P+Q pay gap", gaps["O_P_Q"], "£240bn–£333bn", _in(gaps["O_P_Q"], OPQ_GAP)),
            ("7.2.7 K pay gap", gaps["K"], "£39bn–£102bn", _in(gaps["K"], K_GAP)),
            ("7.2.7 other pay gap", gaps["other"], "−£270bn to −£105bn", _in(gaps["other"], OTHER_GAP)),
        ]  # fmt: skip
        for s in UK_FIRM_RTI_FRAME_SECTIONS:
            if sections[s]["rti"]["payrolled_employees"] <= PAY_PER_HEAD_MIN_RTI:
                continue
            bounds = PAY_PER_HEAD_I_N if s in ("I", "N") else PAY_PER_HEAD
            v = sections[s]["ratios"]["whole_table"]["pay_per_head_over_rti"]
            add.append(
                (
                    f"7.2.8 {s} pay per head ÷ RTI",
                    v,
                    f"{bounds[0]}–{bounds[1]}",
                    _in(v, bounds),
                )
            )
        five_six = sum(
            sections[s]["frame"]["in_frame_statuses_5_6"]["weighted_employees"]
            for s in sections
        )
        opq_frame = opq["frame"]["whole_table"]["weighted_employees"]
        add += [
            ("7.2.11 statuses 5-6 headcount, all sections", five_six, "485k–571k", _in(five_six, STATUS_5_6_TOTAL)),
            ("7.2.11 frame O+P+Q headcount", opq_frame, "1.93m–2.03m", _in(opq_frame, OPQ_FRAME_HEADCOUNT)),
            ("7.2.11 statuses 5-6 ÷ frame O+P+Q (bound)", five_six / opq_frame, f"≤ {STATUS_5_6_SHARE_MAX}", five_six / opq_frame <= STATUS_5_6_SHARE_MAX),
        ]  # fmt: skip
        for name, value, bounds, ok in add:
            reports.append((name, seed, value, bounds, ok))
            if not ok and name.split()[0] in {f"7.2.{i}" for i in range(1, 7)}:
                unexpected.append(
                    f"7.2 prediction missed (items 1-6): {name}, seed {seed}: {value:.4g} against {bounds}"
                )

    # Seed-free figures (the fixture).
    rows = source.rows.set_index("sic_section")
    for s, ranges in RANGES_71.items():
        employees_k = float(rows.at[s, "payrolled_employees"]) / 1e3
        pay_bn = float(rows.at[s, "aggregate_pay_gbp"]) / 1e9
        for label, value, bounds in (
            ("RTI employees k", employees_k, ranges[0]),
            ("RTI pay £bn", pay_bn, ranges[1]),
        ):
            ok = _in(value, bounds)
            reports.append(
                (f"7.1 {s} {label}", "-", value, f"{bounds[0]}–{bounds[1]}", ok)
            )
            if value > 2 * bounds[1] or value < bounds[0] / 2:
                unexpected.append(
                    f"7.1 {s} {label} {value:.4g} outside {bounds} by more than a factor of 2"
                )
    anchors = results[0]["step"]["record"]["anchors"]
    rti_per_head = (
        anchors["paye_rti_aggregate_pay"] / anchors["paye_rti_payrolled_employees"]
    )
    national_pph = ashe.all_employees_mean / rti_per_head
    reports.append(
        (
            "7.2.8 national: ASHE all-employees mean ÷ RTI pay per employee",
            "-",
            national_pph,
            f"{NATIONAL_PAY_PER_HEAD} (to 3 places)",
            round(national_pph, 3) == NATIONAL_PAY_PER_HEAD,
        )
    )
    t_u = results[0]["step"]["record"]["by_section"]["rti_only"]["T-U"]
    reports.append(
        (
            "7.2.9 T-U share of RTI employees",
            "-",
            t_u["employees_share_of_national"],
            f"< {T_U_EMPLOYEES_MAX}",
            t_u["employees_share_of_national"] < T_U_EMPLOYEES_MAX,
        )
    )
    reports.append(
        (
            "7.2.9 T-U share of RTI pay",
            "-",
            t_u["pay_share_of_national"],
            f"< {T_U_PAY_MAX}",
            t_u["pay_share_of_national"] < T_U_PAY_MAX,
        )
    )
    fixture = results[0]["step"]["record"]["by_section"]["totals"]["fixture"]
    for key in ("employees_residual_to_anchor", "pay_residual_to_anchor"):
        v = abs(fixture[key])
        reports.append(
            (f"7.2.10 E3 {key}", "-", v, f"< {E3_PRACTICE}", v < E3_PRACTICE)
        )
        if v > E3_PRACTICE:
            unexpected.append(f"E3 residual {key} {v:.3g} above 0.05%")  # fmt: skip
    for c in conditions:
        if not c[5]:
            unexpected.append(
                f"class {c[0]} condition failed: {c[1]}, seed {c[2]}: {c[3]}"
            )
    runs = all(c[5] for c in conditions)
    return {
        "conditions": conditions,
        "reports": reports,
        "unexpected": unexpected,
        "runs": runs,
    }


def _f(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        return str(value)
    v = float(value)
    if v == 0:
        return "0"
    if abs(v) >= 1e9:
        return f"£{v / 1e9:,.1f}bn" if abs(v) >= 1e10 else f"{v:,.0f}"
    if abs(v) >= 1e4:
        return f"{v:,.0f}"
    if abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4f}"


def render(results: list, verdict: dict, builds: Path) -> str:
    seeds = [r["seed"] for r in results]
    out = [
        "# Tier 2 step 6b fit report: PAYE RTI check by SIC section",
        "",
        f"Seeds {seeds}. Verdict: **{'runs' if verdict['runs'] else 'does not run (a class R or P condition failed)'}**.",
        "",
        "Build times (s), ref / step: "
        + "; ".join(f"{r['seed']}: {r['ref']['seconds']} / {r['step']['seconds']}" for r in results),
        "",
        "Kept builds: " + ", ".join(f"`{builds}/seed{s}/{{ref,step}}`" for s in seeds),
        "",
        "Parquet sha256, ref / step: "
        + "; ".join(f"{r['seed']}: {r['ref']['parquet_sha256'][:12]} / {r['step']['parquet_sha256'][:12]}" for r in results),
        "",
        "## Conditions (class R and P)",
        "",
        "| Class | Condition | Seed | Value | Required | Holds |",
        "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for cls, name, seed, value, req, ok in verdict["conditions"]:
        out.append(
            f"| {cls} | {name} | {seed} | {_f(value)} | {req} | {'yes' if ok else '**no**'} |"
        )
    out += [
        "",
        "## Sections (whole table; seeds " + " / ".join(map(str, seeds)) + ")",
        "",
        "| Section | RTI employees k | RTI pay £bn | Frame employees ÷ RTI | Less proprietors ÷ RTI | Paybill ÷ RTI | Pay per head ÷ RTI | In-frame employees ÷ RTI | Gap share, employees | Gap share, pay | Statuses 5-6 share of frame | Status 7 share of frame | Out-of-frame share of frame |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip

    def _row(key: str, entries: list[dict]) -> str:
        rti = entries[0]["rti"]
        fmt = lambda xs: " / ".join(f"{x:.3f}" for x in xs)  # noqa: E731
        w = [e["ratios"]["whole_table"] for e in entries]
        share = lambda reading: fmt(  # noqa: E731
            [
                e["frame"][reading]["weighted_employees"]
                / max(e["frame"]["whole_table"]["weighted_employees"], 1.0)
                for e in entries
            ]
        )
        return (
            f"| {key} | {rti['payrolled_employees'] / 1e3:,.1f} | {rti['aggregate_pay_gbp'] / 1e9:.2f} | "
            f"{fmt([x['employees_over_rti'] for x in w])} | {fmt([x['employees_less_proprietors_over_rti'] for x in w])} | "
            f"{fmt([x['paybill_over_rti'] for x in w])} | {fmt([x['pay_per_head_over_rti'] for x in w])} | "
            f"{fmt([e['ratios']['in_frame_only']['employees_over_rti'] for e in entries])} | "
            f"{fmt([e['gap_share_of_national']['employees'] for e in entries])} | {fmt([e['gap_share_of_national']['pay'] for e in entries])} | "
            f"{share('in_frame_statuses_5_6')} | {share('in_frame_status_7')} | "
            f"{fmt([1.0 - e['frame']['in_frame_only']['weighted_employees'] / max(e['frame']['whole_table']['weighted_employees'], 1.0) for e in entries])} |"
        )  # fmt: skip

    for s in UK_FIRM_RTI_FRAME_SECTIONS:
        out.append(
            _row(s, [r["step"]["record"]["by_section"]["sections"][s] for r in results])
        )
    for name in results[0]["step"]["record"]["by_section"]["groups"]:
        out.append(
            _row(
                f"group {name}",
                [r["step"]["record"]["by_section"]["groups"][name] for r in results],
            )
        )
    for key, row in results[0]["step"]["record"]["by_section"]["rti_only"].items():
        out.append(
            f"| {key} (RTI only) | {row['payrolled_employees'] / 1e3:,.1f} | {row['aggregate_pay_gbp'] / 1e9:.2f} | – | – | – | – | – | "
            f"{row['employees_share_of_national']:.3f} | {row['pay_share_of_national']:.3f} | – | – | – |"
        )  # fmt: skip
    ranks = [
        sorted(
            r["step"]["record"]["by_section"]["sections"],
            key=lambda s, r=r: (
                -r["step"]["record"]["by_section"]["sections"][s][
                    "gap_share_of_national"
                ]["pay"]
            ),
        )
        for r in results
    ]
    out += [
        "",
        "Gap share = (RTI − frame) ÷ the national RTI anchor; over all rows the shares sum to 1 − the national ratio (less E3's residual). "
        "No ratio is a coverage rate.",
        "",
        "Rank of sections by pay gap (largest RTI excess first): " + "; ".join(f"{r['seed']}: {' '.join(k)}" for r, k in zip(results, ranks, strict=True)),
        "",
        "## Figures against their pre-written values or ranges",
        "",
        "| Figure | Seed | Value | Pre-written | In range |",
        "|---|---|---|---|---|",
    ]  # fmt: skip
    for name, seed, value, bounds, ok in verdict["reports"]:
        out.append(
            f"| {name} | {seed} | {_f(value)} | {bounds} | {'yes' if ok else '**no**'} |"
        )
    misses = [x for x in verdict["reports"] if not x[4]]
    out += ["", "## Surprises (outside their pre-written values or ranges)", ""]
    out += [f"- {n}, seed {s}: {_f(v)} against {b}" for n, s, v, b, _ in misses] or [
        "None."
    ]
    out += ["", "## Unexpected (section 10)", ""]
    out += [f"- {u}" for u in verdict["unexpected"]] or [
        "None of the section 10 triggers fired."
    ]
    out += ["", "## Exposure", ""] + [f"- {e}" for e in EXPOSURE]
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--saved-6a", type=Path, default=None)
    parser.add_argument("--saved-5", type=Path, default=None)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args(argv)
    read_uk_firm_rti_section(RTI_SECTION)  # fail fast on a bad fixture
    if args.render_only:
        with (args.out / "results.pkl").open("rb") as handle:
            results = pickle.load(handle)  # noqa: S301 - this tool's own output
    else:
        results = [_run_seed(seed, args.builds) for seed in args.seeds]
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "results.pkl").open("wb") as handle:
            pickle.dump(results, handle)
    verdict = evaluate(results, _load(args.saved_6a), _load(args.saved_5))
    (args.out / "rti_section_check_fit_report.md").write_text(
        render(results, verdict, args.builds), encoding="utf-8"
    )
    with (args.out / "rti_section_check_records.json").open("w") as handle:
        json.dump(
            {r["seed"]: r["step"]["record"]["by_section"] for r in results},
            handle,
            indent=1,
        )
    print(f"Wrote {args.out / 'rti_section_check_fit_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
