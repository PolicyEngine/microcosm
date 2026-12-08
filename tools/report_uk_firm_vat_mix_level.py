"""Report for UK firm tier 2 step T9: the VAT mix level check (pre-registered).

A check that moves nothing. It reads T2's ``ref`` builds (F-ref: thinned,
seeds 42-44), step 3c's saved results (F-Tm: ``fit3c/results.pkl``, pinned by
sha256 and checked before it is loaded) and the fixtures (F-fix), evaluates
R7 and every class P condition (P1-P7, with amendment 1's P6 and P6a), and
only if all hold prints Q1-Q9: the level, the gross flows against HMRC Table
9, the account H = M + a1 + a2 + a3 + a4 + a6 + u, the bar's clauses B1-B4,
the bands, the sections, the mix on the ``ref`` rows, the tilt (a8) and
registration by group (a10), with every figure beside its pre-written range,
the surprises, the unexpected items and outcomes O1-O6 per seed and overall.

It writes nothing into a build folder and refuses an ``--out`` inside one.
With ``--out`` it writes ``vat_mix_level_report.md`` and
``vat_mix_level_results.json`` there. It exits 2, printing no figure, if R7
or any P condition fails.

Usage::

    uv run python tools/report_uk_firm_vat_mix_level.py \\
        --builds <dir with seed{N}/> --fit3c-results <results.pkl> \\
        --t2b-results <tier2-T2b-tool-results.json> --out <dir> \\
        [--ods <Annual_UK_VAT_Statistics_2024-25.ods>] [--fallback <dir>] \\
        [--seeds 42 43 44] [--fallback-f3]

``--fallback-f3`` (post hoc, the reviewer's P6 ruling of 2026-12-08 15:06
UTC): if R7, P1-P5, P6a and P7 hold on every seed and P6 is the only miss,
the tool goes on under fallback F3: Q2's gross flows come from fixtures
(F-fix), amendment 1's gross flows are a memo, and diagnostic D6 is printed.
The status is then "runs under fallback F3; P6 fails" and the exit code 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from microcosm.build.trace import sha256_file
from microcosm.build.uk_runtime import firm_vat_mix_level as level
from microcosm.build.uk_runtime.firm_abs_check import UK_FIRM_ABS_COMPARABLE_SECTIONS
from microcosm.build.uk_runtime.firm_bpe_coverage import (
    read_uk_firm_bpe_coverage_source,
)
from microcosm.build.uk_runtime.firm_sut_ratio import read_uk_firm_sut_source
from microcosm.build.uk_runtime.firm_table import uk_firm_sic_sections
from microcosm.build.uk_runtime.firm_tax_doubles import uk_firm_tax_doubles
from microcosm.build.uk_runtime.firm_tax_totals import (
    UK_FIRM_VAT_TURNOVER_BANDS,
    _weight_baselines,
    uk_firm_vat_turnover_band,
)
from microcosm.build.uk_runtime.firm_vat_mix import (
    UK_FIRM_VAT_TREATMENT_SHA256,
    compose_uk_firm_vat_mix,
    read_uk_firm_vat_mix_source,
    uk_firm_vat_mix_liability,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))
from report_uk_firm_industry_group_counts import CELL_A, _twice  # noqa: E402

FIXTURES = REPOSITORY_ROOT / "packages/microcosm-build/tests/fixtures/uk"
PROCESSED = FIXTURES / "firm_2024_25"
BAND_CSV = PROCESSED / "hmrc_vat_liability_by_turnover_band.csv"
SECTOR_CSV = PROCESSED / "hmrc_vat_liability_by_sector.csv"
MIX = FIXTURES / "firm_vat_composition_2024"
CONSUMPTION = FIXTURES / "firm_supply_use_2024"
SUT = FIXTURES / "firm_sut_industry_2024"
ABS = MIX / "abs_section_turnover.csv"
# Post hoc (P6 ruling 5.3): BPE Table 5 blocks for F3's F-fix gross flows.
BPE = FIXTURES / "firm_bpe_2025"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
F3_STATUS = "runs under fallback F3; P6 fails"
P6_RULING = "2026-12-08 15:06 UTC"
Q2_RANGE_LABELS = (
    "mix output tax / 903,800",
    "mix input tax / 726,700",
    "(O + a1 + a2) / 903,800, central",
    "(I + |a3|) / 726,700, central",
)
PROVENANCE_LINE = (
    "rests on the rates being those 3c scored: shown by provenance "
    "(P6 ruling, section 4), not by P6"
)
CASH_M = 170_994.0
BASE_COMMIT = "b0aca4fe1"
ALLOWED_CHANGES = (
    "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_vat_mix_level.py",
    "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_vat_mix_level.py",
    "tools/report_uk_firm_vat_mix_level.py",
    "changelog.d/1705-uk-firm-vat-mix-level-check.added.md",
    "docs/firm-support-plan.md",
)
# P1: the receipts' output sha256, first and last four bytes (section 7).
P1_SHA = {42: ("759855bf", "33af"), 43: ("f7035275", "6b12"), 44: ("16ba6f4d", "13a7")}
# P3: T2's doubles on the ref builds.
P3_ALL = {42: 1.03865, 43: 1.05291, 44: 1.0334}
P3_SIX = {42: 1.00288, 43: 1.01689, 44: 0.997639}
P3_REL = 1e-5
# P5: step 3c's Tm six bands / 191,980.
P5_PRE = {42: 1.151, 43: 1.135, 44: 1.135}
P5_POST = {42: 1.130, 43: 1.113, 44: 1.121}
P5_TOL = 0.0005
NO_FRAME_DIVISIONS = (5, 7, 12, 97, 98, 99)
SECTIONS_A_S = tuple("ABCDEFGHIJKLMNOPQRS")
INF = math.inf
EXCLUDED_SAVED_KEYS = ("weights", "firm_id", "base_weight")


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if b != 0 else abs(a - b)


def _sig(x: Any) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return f"{x}"
    if abs(x) >= 1e5:
        return f"{x:,.0f}"
    return f"{x:.4g}"


# --- R7 ---------------------------------------------------------------------


def _git(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", *args], cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def _r7() -> dict[str, Any]:
    changed = set(_git("diff", "--name-only", BASE_COMMIT))
    changed |= {line[3:] for line in _git("status", "--porcelain") if line[:2] == "??"}
    outside = sorted(path for path in changed if path not in ALLOWED_CHANGES)
    return {
        "holds": not outside,
        "changed": sorted(changed),
        "outside": outside,
        "docs_stat": _git(
            "diff", "--stat", BASE_COMMIT, "--", "docs/firm-support-plan.md"
        ),
    }


# --- P7: the ODS, Tables 1a and 9 only ---------------------------------------

_NS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}


def _q(prefix: str, name: str) -> str:
    return f"{{{_NS[prefix]}}}{name}"


def _ods_year_rows(path: Path, sheet: str, years: tuple[str, ...]) -> dict:
    """Rows of one named sheet whose first cell is one of ``years``: the
    numeric cells in order. Only that sheet is read."""

    # Called only after the file's sha256 equals the pinned HMRC ODS (P7), so
    # the XML parsed here is that published file and no other.
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("content.xml"))  # noqa: S314
    tables = [
        t
        for t in root.iter(_q("table", "table"))
        if t.get(_q("table", "name")) == sheet
    ]
    if len(tables) != 1:
        raise ValueError(f"no single sheet {sheet!r} in {path}")
    found: dict[str, list[list[float]]] = {}
    for row in tables[0].iter(_q("table", "table-row")):
        cells = row.findall(_q("table", "table-cell"))
        if not cells:
            continue
        first = "".join(cells[0].itertext()).strip()
        first = re.sub(r"\s*\[.*?\]$", "", first)
        if first not in years:
            continue
        values = []
        for cell in cells[1:]:
            if cell.get(_q("office", "value-type")) == "float":
                repeat = int(cell.get(_q("table", "number-columns-repeated"), "1"))
                values.extend(
                    [float(cell.get(_q("office", "value")))] * min(repeat, 50)
                )
        found.setdefault(first, []).append(values)
    return found


def _p7(ods: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        source = read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)
        out["mix"] = {
            "holds": source.sha256["vat_product_treatment.csv"]
            == UK_FIRM_VAT_TREATMENT_SHA256,
            "detail": "mix source read with the pinned treatment table",
        }
    except ValueError as error:
        source = None
        out["mix"] = {"holds": False, "detail": str(error)}
    if ods is None or not ods.exists():
        out["ods"] = {"holds": True, "detail": "not re-read (F4): constants stand"}
        return {"holds": out["mix"]["holds"], "parts": out, "source": source}
    digest = hashlib.sha256(ods.read_bytes()).hexdigest()
    ok = digest == level.HMRC_VAT_ODS_SHA256
    detail = [f"sha256 {digest[:8]}…{digest[-4:]} ({'pinned' if ok else 'NOT pinned'})"]
    years = tuple(level.HMRC_VAT_TABLE_1A)
    if ok:
        t1 = _ods_year_rows(ods, "T1_VAT_receipts", years)
        t9 = _ods_year_rows(ods, "T9_Input_and_output_tax", years)
        for year in years:
            want1 = list(level.HMRC_VAT_TABLE_1A[year].values())
            want9 = [
                level.HMRC_VAT_TABLE_9[year][k]
                for k in ("input_tax", "output_tax", "net")
            ]
            rows1 = [r[:5] for r in t1.get(year, [])]
            rows9 = [r[:3] for r in t9.get(year, [])]
            match1 = bool(rows1) and all(
                len(r) == 5
                and all(abs(a - b) <= 0.5 for a, b in zip(r, want1, strict=True))
                for r in rows1
            )
            match9 = bool(rows9) and all(
                len(r) == 3
                and all(abs(a - b) <= 0.5 for a, b in zip(r, want9, strict=True))
                for r in rows9
            )
            ok &= match1 and match9
            detail.append(
                f"{year}: T1 {'equals' if match1 else 'DIFFERS'} ({len(rows1)} row(s)); "
                f"T9 {'equals' if match9 else 'DIFFERS'} ({len(rows9)} row(s))"
            )
    out["ods"] = {"holds": ok, "detail": "; ".join(detail)}
    return {"holds": out["mix"]["holds"] and ok, "parts": out, "source": source}


# --- builds (F-ref) ----------------------------------------------------------


def _load_build(folder: Path) -> tuple[pd.DataFrame | None, dict | None, dict]:
    parquet, receipt_path = (
        folder / "uk_firms.parquet",
        folder / "uk_firms.receipt.json",
    )
    if not parquet.exists() or not receipt_path.exists():
        return None, None, {"holds": False, "detail": f"missing files in {folder}"}
    receipt = json.loads(receipt_path.read_text())
    sha = sha256_file(parquet)
    table = pd.read_parquet(parquet)
    provenance = receipt.get("rules_provenance")
    rules = (
        [p.get("rules") for p in provenance]
        if isinstance(provenance, list)
        else [provenance]
    )
    checks = {
        "sha_equals_receipt": sha == receipt["output"]["sha256"],
        "rules_provenance": rules == ["VAT mix test double"],
        "no_mix_key": not any("mix" in k for k in receipt),
        "no_tax_totals_key": "uk_firm_tax_totals" not in receipt,
        "no_reduced_or_zero_column": not {
            "firm_reduced_rated_supplies",
            "firm_zero_rated_supplies",
        }
        & set(table.columns),
    }
    return (
        table,
        receipt,
        {
            "holds": all(checks.values()),
            "checks": checks,
            "sha_before": sha,
            "folder": str(folder),
        },
    )


def _ref_checks(seed: int, table: pd.DataFrame, receipt: dict, p1: dict) -> dict:
    out: dict[str, Any] = {}
    head, tail = P1_SHA[seed]
    sha = p1["sha_before"]
    p1["checks"]["sha_is_t2s"] = sha.startswith(head) and sha.endswith(tail)
    p1["holds"] = all(p1["checks"].values())
    baselines = _weight_baselines(table)
    cell = CELL_A[seed]
    p2 = {k: (baselines[k], cell[k], _rel(baselines[k], cell[k])) for k in cell}
    out["P2"] = {
        "holds": baselines["rows"] == cell["rows"]
        and all(r <= 1e-9 for _, _, r in p2.values()),
        "detail": p2,
    }
    taxes = uk_firm_tax_doubles(table)
    w = table["firm_weight"].to_numpy(np.float64)
    vat = np.asarray(taxes["firm_vat"], np.float64) * w
    band = uk_firm_vat_turnover_band(table["firm_turnover"].to_numpy(np.float64))
    six_mask = band >= 2
    all_ratio = float(vat.sum()) / 177_170e6
    six_ratio = float(vat[six_mask].sum()) / 180_380e6
    out["P3"] = {
        "holds": _rel(all_ratio, P3_ALL[seed]) <= P3_REL
        and _rel(six_ratio, P3_SIX[seed]) <= P3_REL,
        "detail": {
            "all_bands": (all_ratio, P3_ALL[seed]),
            "six_bands": (six_ratio, P3_SIX[seed]),
        },
    }
    out["paper_vat"] = np.asarray(taxes["firm_vat"], np.float64)
    out["band"] = band
    return out


# --- the pickle (F-Tm) -------------------------------------------------------


def _pickle_checks(results: list, seed: int, table: pd.DataFrame | None) -> dict:
    out: dict[str, Any] = {}
    try:
        cells = {c: level.select_cell(results, seed, c) for c in level.FIT3C_CELLS}
    except ValueError as error:
        return {"P4": {"holds": False, "detail": str(error)}}
    a, t, tm = cells["A"], cells["T"], cells["Tm"]
    weights_equal = np.array_equal(np.asarray(t["weights"]), np.asarray(tm["weights"]))
    tables = {}
    for stage in ("pre", "post"):
        x = t[f"band_section_{stage}"]["turnover_m"]
        y = tm[f"band_section_{stage}"]["turnover_m"]
        same_index = x.index.equals(y.index)
        diff = (
            float((x - y).abs().max() / max(y.abs().max(), 1e-300))
            if same_index
            else INF
        )
        tables[stage] = same_index and diff <= 1e-12
    if table is not None:
        ref = table.set_index("firm_id")["firm_weight"]
        saved = pd.Series(
            np.asarray(a["weights"], np.float64), index=np.asarray(a["firm_id"])
        )
        joined = pd.concat([saved, ref], axis=1, keys=["saved", "ref"], join="outer")
        complete = not joined.isna().any().any()
        worst = (
            float(((joined["saved"] - joined["ref"]).abs() / joined["ref"].abs()).max())
            if complete
            else INF
        )
        a_ok = complete and worst <= 1e-6
    else:
        worst, a_ok = INF, False
    out["P4"] = {
        "holds": weights_equal and all(tables.values()) and a_ok,
        "detail": {
            "T_Tm_weights_equal": weights_equal,
            "T_Tm_turnover_tables_equal": tables,
            "A_weights_vs_ref_max_rel": worst,
        },
    }
    pre = level.mix_level(tm, "pre")["M6"] / 191_980.0
    post = level.mix_level(tm, "post")["M6"] / 191_980.0
    out["P5"] = {
        "holds": abs(pre - P5_PRE[seed]) <= P5_TOL
        and abs(post - P5_POST[seed]) <= P5_TOL,
        "detail": {"pre": (pre, P5_PRE[seed]), "post": (post, P5_POST[seed])},
    }
    draw_t = pd.Series(t["band_turnover_m"], dtype=float)
    draw_tm = pd.Series(tm["band_turnover_m"], dtype=float)
    same = draw_t.index.equals(draw_tm.index) or set(draw_t.index) == set(draw_tm.index)
    worst6a = (
        float(((draw_t - draw_tm.reindex(draw_t.index)).abs() / draw_tm.abs()).max())
        if same
        else INF
    )
    out["P6a"] = {"holds": same and worst6a <= 1e-9, "detail": worst6a}
    out["cells"] = cells
    return out


# --- figures -----------------------------------------------------------------


def _abs_table() -> pd.DataFrame:
    table = pd.read_csv(ABS, dtype={"sic_section": str}).set_index("sic_section")
    return table


def _hmrc_sections() -> tuple[pd.Series, pd.Series]:
    divisions = level.hmrc_sector_liability(SECTOR_CSV)
    sections = pd.Series(
        uk_firm_sic_sections(divisions.index.to_numpy()), index=divisions.index
    )
    by_section = divisions.groupby(sections).sum()
    return by_section.reindex(
        [s for s in SECTIONS_A_S if s in by_section.index]
    ), divisions


def _seed_figures(
    seed: int,
    tm: dict,
    table: pd.DataFrame,
    ref: dict,
    fix: dict,
    net_target_share: dict[str, float],
) -> dict[str, Any]:
    bases, rates, sut, components = (
        fix["bases"],
        fix["rates"],
        fix["sut"],
        fix["components"],
    )
    basis_h = level.basis_value(bases, "H")
    post, pre = level.mix_level(tm, "post"), level.mix_level(tm, "pre")
    q1 = {
        "H": basis_h,
        "M": post["M"],
        "M_over_H": post["M"] / basis_h,
        "M_by_band": post["by_band"],
        "M6_post": post["M6"],
        "M6_pre": pre["M6"],
        "M_pre": pre["M"],
        "memo": {
            stage: {
                key: m6 / level.basis_value(bases, key)
                for key in ("six_o_out", "six_o_in", "all_bands_o_in", "cash")
            }
            for stage, m6 in (("pre", pre["M6"]), ("post", post["M6"]))
        },
        "M_over_bases_post": {
            key: post["M"] / level.basis_value(bases, key)
            for key in ("H", "all_bands_o_in", "cash")
        },
        "unscaled_over_solver": {
            "pre": pre["unscaled_over_solver"],
            "post": post["unscaled_over_solver"],
        },
    }

    flows = level.gross_flows(tm, rates)
    turnover_by_section = level.registered_turnover_by_section(tm, "post")
    abs_table = fix["abs"]
    abs_ratio = {
        s: float(
            abs_table.loc[s, "purchases_gbp_million"]
            / abs_table.loc[s, "turnover_gbp_million"]
        )
        for s in UK_FIRM_ABS_COMPARABLE_SECTIONS
    }
    a4 = level.input_ratio_sensitivity(
        turnover_by_section, rates, dict(sut.target_input_ratio), abs_ratio
    )
    terms = level.account_terms(
        import_low=fix["import_low"],
        import_high=fix["import_high"],
        services_high=fix["services"]["total"],
        capital_high=fix["capital"]["total"],
        input_ratio_sensitivity=a4["total"],
        basis=basis_h,
    )
    residual = level.account_residual(basis_h, post["M"], terms)
    bar = level.bar_clauses(
        basis_h, residual, terms, post["by_band"], bases["six_o_out_by_band"]
    )
    t9 = level.HMRC_VAT_TABLE_9["2024-25"]
    q2 = {
        "output_tax": flows["output_tax"],
        "input_tax": flows["input_tax"],
        "liability": flows["liability"],
        "output_over_t9": flows["output_tax"] / t9["output_tax"],
        "input_over_t9": flows["input_tax"] / t9["input_tax"],
        "output_plus_a1_a2_over_t9": (
            flows["output_tax"] + terms["a1"].central + terms["a2"].central
        )
        / t9["output_tax"],
        "input_plus_a3_over_t9": (flows["input_tax"] + abs(terms["a3"].central))
        / t9["input_tax"],
        "by_band": flows["by_band"],
        "rho_by_band": flows["rho_by_band"],
        "by_section": flows["by_section"],
    }

    # Q5: bands on both O bases; the uncalibrated bands by section (drawn).
    o_out = dict(bases["six_o_out_by_band"]) | {
        b: bases["bands_o_in"][b] for b in level.UNCALIBRATED_BANDS
    }
    q5 = {
        b: {
            "mix": post["by_band"][b],
            "hmrc_o_in": bases["bands_o_in"][b],
            "hmrc_o_out": o_out[b],
            "ratio_o_in": post["by_band"][b] / bases["bands_o_in"][b],
            "ratio_o_out": post["by_band"][b] / o_out[b],
        }
        for b in level.BANDS
    }
    table_post = tm["band_section_post"]
    uncal = {
        b: table_post.xs(b, level="band")["liability_m"].to_dict()
        if b in table_post.index.get_level_values("band")
        else {}
        for b in level.UNCALIBRATED_BANDS
    }

    # Q6: sections, scaled as 3c, against HMRC; with allowance (a).
    factors = level.scale_factors(table_post, tm["band_estimate_m"])
    band_of = table_post.index.get_level_values("band")
    scaled = table_post["liability_m"] * np.array(
        [factors.get(b, 1.0) for b in band_of]
    )
    mix_section = scaled.groupby(level="section").sum()
    hmrc_section = fix["hmrc_sections"]
    alloc = fix["allocation_a"]
    q6 = {
        s: {
            "mix": float(mix_section.get(s, 0.0)),
            "hmrc": float(hmrc_section[s]),
            "ratio": float(mix_section.get(s, 0.0)) / float(hmrc_section[s]),
            "ratio_with_allowance_a": (
                float(mix_section.get(s, 0.0)) + alloc.get(s, 0.0)
            )
            / float(hmrc_section[s]),
            "same_sign": bool(
                np.sign(mix_section.get(s, 0.0)) == np.sign(hmrc_section[s])
            ),
        }
        for s in hmrc_section.index
    }
    repayment_sections = [s for s in hmrc_section.index if hmrc_section[s] < 0]

    # Q7: the mix on the ref rows.
    flag = table["in_frame"].to_numpy(bool) & table["vat_registered"].to_numpy(bool)
    w = table["firm_weight"].to_numpy(np.float64)
    composed = compose_uk_firm_vat_mix(table, fix["source"])
    mix_k = uk_firm_vat_mix_liability(composed)
    band_labels = np.array(UK_FIRM_VAT_TURNOVER_BANDS, dtype=object)[ref["band"]]
    frame = pd.DataFrame(
        {
            "band": band_labels,
            "section": table["firm_sic_section"].astype(str).to_numpy(),
            "paper_m": ref["paper_vat"] * w / 1e6,
            "mix_m": np.where(flag, mix_k * w, 0.0) / 1e6,
            "registered_w": np.where(flag, w, 0.0),
            "negative_w": np.where(flag & (mix_k < 0), w, 0.0),
        }
    )
    by_band_ref = frame.groupby("band")[
        ["paper_m", "mix_m", "registered_w", "negative_w"]
    ].sum()
    by_band_ref["negative_share"] = (
        by_band_ref["negative_w"] / by_band_ref["registered_w"]
    )
    six_ref = float(
        by_band_ref.loc[
            [b for b in level.CALIBRATED_BANDS if b in by_band_ref.index], "mix_m"
        ].sum()
    )
    q7 = {
        "by_band": by_band_ref,
        "by_band_section": frame.groupby(["band", "section"])[
            ["paper_m", "mix_m"]
        ].sum(),
        "six_over_o_in": six_ref / bases["six_o_in"],
        "below_threshold_bn": float(
            by_band_ref["mix_m"].get(level.UNCALIBRATED_BANDS[1], 0.0)
        )
        / 1e3,
        "nil_mix_m": float(by_band_ref["mix_m"].get(level.UNCALIBRATED_BANDS[0], 0.0)),
        "mix_total_m": float(frame["mix_m"].sum()),
        "paper_total_m": float(frame["paper_m"].sum()),
    }

    # Q8: the tilt.
    in_frame = table["in_frame"].to_numpy(bool)
    division = table["firm_sic_division"].to_numpy()
    turnover = table["firm_turnover"].to_numpy(np.float64)
    frame_w = {
        str(d): float((turnover * w)[in_frame & (division == d)].sum())
        for d in (45, 46, 47)
    }
    abs_w = {
        d: float(abs_table.loc[d, "turnover_gbp_million"]) for d in ("45", "46", "47")
    }
    g_turnover = float(turnover_by_section.get("G", 0.0))
    tilt = level.tilt(
        components, float(sut.target_input_ratio["G"]), frame_w, abs_w, g_turnover
    )
    total_fw = sum(frame_w.values())
    total_aw = sum(abs_w.values())
    tilt["weights"]["frame"] = {k: v / total_fw for k, v in frame_w.items()}
    tilt["weights"]["abs"] = {k: v / total_aw for k, v in abs_w.items()}
    tilt["g_turnover_m"] = g_turnover
    tilt["drives"] = abs(tilt["delta"]) >= level.TILT_DRIVES_SHARE * basis_h

    # Q9: registration by group.
    permit = level.registration_permit(fix["taxable"], net_target_share)
    return {
        "Q1": q1,
        "Q2_memo": q2,
        "a4": a4,
        "terms": terms,
        "residual": residual,
        "bar": bar,
        "Q5": q5,
        "Q5_uncalibrated_by_section": uncal,
        "Q6": q6,
        "repayment_sections": repayment_sections,
        "Q7": q7,
        "Q8": tilt,
        "Q9": permit,
    }


# --- ranges ------------------------------------------------------------------

RANGES: dict[str, tuple[float, float]] = {
    "H (GBP m)": (188_670.0, 188_870.0),
    "M / H": (1.11, 1.19),
    "mix, below-threshold band, F-Tm post (GBP bn)": (-1.0, 5.0),
    "mix, nil band, F-Tm post (GBP m)": (0.0, 0.0),
    "mix, nil band, F-ref (GBP m)": (0.0, 0.0),
    "mix output tax / 903,800": (0.60, 0.90),
    "mix input tax / 726,700": (0.50, 0.85),
    "(O + a1 + a2) / 903,800, central": (0.66, 0.97),
    "(I + |a3|) / 726,700, central": (0.52, 0.91),
    "a2 high end (GBP bn)": (15.0, 25.0),
    "a3 high end (GBP bn)": (30.0, 75.0),
    "a4 computed sensitivity (GBP bn)": (-10.0, 10.0),
    "Delta_tilt (GBP bn)": (-3.0, 10.0),
    "mix six bands / 180,380, F-ref": (0.50, 0.95),
    "mix, below-threshold band, F-ref (GBP bn)": (0.5, 3.1),
    "rho (a10)": (0.4, 0.9),
    "|liability in divisions with no frame row| (GBP m)": (0.0, 500.0),
    "u, central (GBP bn)": (-80.0, -20.0),
    "interval width of u (GBP bn)": (90.0, 135.0),
}


def _range_rows(seed: int, f: dict, no_frame_m: float) -> list[dict[str, Any]]:
    q1, q2, q7 = f["Q1"], f["Q2"], f["Q7"]
    values = {
        "H (GBP m)": q1["H"],
        "M / H": q1["M_over_H"],
        "mix, below-threshold band, F-Tm post (GBP bn)": q1["M_by_band"][
            level.UNCALIBRATED_BANDS[1]
        ]
        / 1e3,
        "mix, nil band, F-Tm post (GBP m)": q1["M_by_band"][
            level.UNCALIBRATED_BANDS[0]
        ],
        "mix, nil band, F-ref (GBP m)": q7["nil_mix_m"],
        "mix output tax / 903,800": q2["output_over_t9"],
        "mix input tax / 726,700": q2["input_over_t9"],
        "(O + a1 + a2) / 903,800, central": q2["output_plus_a1_a2_over_t9"],
        "(I + |a3|) / 726,700, central": q2["input_plus_a3_over_t9"],
        "a2 high end (GBP bn)": f["terms"]["a2"].high / 1e3,
        "a3 high end (GBP bn)": -f["terms"]["a3"].low / 1e3,
        "a4 computed sensitivity (GBP bn)": f["a4"]["total"] / 1e3,
        "Delta_tilt (GBP bn)": f["Q8"]["delta"] / 1e3,
        "mix six bands / 180,380, F-ref": q7["six_over_o_in"],
        "mix, below-threshold band, F-ref (GBP bn)": q7["below_threshold_bn"],
        "rho (a10)": f["Q9"]["rho"],
        "|liability in divisions with no frame row| (GBP m)": abs(no_frame_m),
        "u, central (GBP bn)": f["residual"]["central"] / 1e3,
        "interval width of u (GBP bn)": f["residual"]["width"] / 1e3,
    }
    rows = []
    for label, value in values.items():
        low, high = RANGES[label]
        low2, high2 = _twice(low, high)
        rows.append(
            {
                "seed": seed,
                "figure": label,
                "note": "range written for the F-Tm figure"
                if f["Q2"]["source"].startswith("F-fix") and label in Q2_RANGE_LABELS
                else "",
                "value": float(value),
                "range": (low, high),
                "in_range": low <= value <= high,
                "outside_twice": not (low2 <= value <= high2),
            }
        )
    return rows


# --- main --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--fit3c-results", type=Path, required=True)
    parser.add_argument("--t2b-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ods", type=Path, default=None)
    parser.add_argument("--fallback", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--fallback-f3", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    for root in (args.builds, args.fallback):
        if root is not None and out.is_relative_to(root.resolve()):
            parser.error("--out must not be inside a build folder")

    lines: list[str] = ["# Tier 2 step T9 report (VAT mix level check)", ""]
    say = lines.append
    r7 = _r7()
    say(
        f"- R7 (git diff against {BASE_COMMIT}): {'holds' if r7['holds'] else 'FAILS'}; changed: {r7['changed']}"
    )
    if r7["outside"]:
        say(f"  - outside the allowed files: {r7['outside']}")
    say(f"  - docs diff: {r7['docs_stat']}")
    p7 = _p7(args.ods)
    say(
        f"- P7: {'holds' if p7['holds'] else 'FAILS'}; mix: {p7['parts']['mix']['detail']}; ODS: {p7['parts']['ods']['detail']}"
    )

    # S2: the pickle's sha256 before it is loaded.
    try:
        level.require_sha256(args.fit3c_results, level.FIT3C_RESULTS_SHA256)
        with args.fit3c_results.open("rb") as handle:
            # Step 3c's own output, loaded only after its sha256 equals the
            # pinned digest (S2), so it is that file and no other.
            results = pickle.load(handle)  # noqa: S301
        p_pickle = {"holds": True, "detail": "sha256 pinned"}
    except (OSError, ValueError) as error:
        results, p_pickle = [], {"holds": False, "detail": str(error)}
    say(
        f"- P4 (pickle sha256): {'holds' if p_pickle['holds'] else 'FAILS'}: {p_pickle['detail']}"
    )

    loaded: dict[int, dict[str, Any]] = {}
    p_rows: dict[int, dict[str, Any]] = {}
    for seed in args.seeds:
        folder = args.builds / f"seed{seed}"
        table, receipt, p1 = _load_build(folder)
        if not p1["holds"] and args.fallback is not None:
            say(f"- seed {seed}: P1 fails on {folder}; trying the fallback")
            table, receipt, p1 = _load_build(args.fallback / f"seed{seed}" / "ref")
        row: dict[str, Any] = {"P1": p1}
        ref = None
        if table is not None and receipt is not None:
            ref = _ref_checks(seed, table, receipt, p1)
            row.update({k: ref[k] for k in ("P2", "P3")})
        if p_pickle["holds"]:
            pk = _pickle_checks(results, seed, table)
            row.update({k: v for k, v in pk.items() if k != "cells"})
        else:
            pk = {}
        p_rows[seed] = row
        if ref is not None and "cells" in pk:
            loaded[seed] = {
                "table": table,
                "receipt": receipt,
                "ref": ref,
                "cells": pk["cells"],
            }

    fix: dict[str, Any] = {}
    p6: dict[int, dict[str, Any]] = {}
    if p7["source"] is not None:
        source = p7["source"]
        rates = level.section_rates(source.shares)
        for seed, item in loaded.items():
            p6[seed] = level.p6_draw_check(
                item["cells"]["T"], item["cells"]["Tm"], rates
            )
            p_rows[seed]["P6"] = {"holds": p6[seed]["holds"], "detail": p6[seed]}
        fix["rates"], fix["source"] = rates, source

    keys = ("P1", "P2", "P3", "P4", "P5", "P6a", "P6")
    all_hold = (
        r7["holds"]
        and p7["holds"]
        and p_pickle["holds"]
        and len(loaded) == len(args.seeds)
    )
    say("")
    say("| Seed | " + " | ".join(keys) + " |")
    say("|---|" + "---|" * len(keys))
    others_hold = all_hold
    p6_misses = []
    for seed in args.seeds:
        cells = []
        for key in keys:
            holds = bool(p_rows[seed].get(key, {}).get("holds", False))
            all_hold &= holds
            if key == "P6":
                if not holds:
                    p6_misses.append(seed)
            else:
                others_hold &= holds
            cells.append("holds" if holds else "FAILS")
        say(f"| {seed} | " + " | ".join(cells) + " |")
    f3 = bool(args.fallback_f3 and others_hold and p6_misses and not all_hold)
    if args.fallback_f3 and all_hold:
        say("")
        say("F3 not needed: every class P condition holds.")
    if f3:
        say("")
        say(
            "**P6 fails on "
            + (
                "every seed"
                if len(p6_misses) == len(args.seeds)
                else f"seeds {p6_misses}"
            )
            + " (not evaluable: no band could be checked). Stop S5 fired. Fallback F3 "
            f"applies by the reviewer's ruling of {P6_RULING}. Q2 is on F-fix, post hoc.**"
        )
    say("")
    for seed in args.seeds:
        row = p_rows[seed]
        say(
            f"- seed {seed} P1: { {k: v for k, v in row['P1'].items() if k != 'folder'} }"
        )
        for key in ("P2", "P3", "P4", "P5", "P6a"):
            if key in row:
                say(f"- seed {seed} {key}: {row[key]['detail']}")
        if seed in p6:
            d = p6[seed]
            say(f"- seed {seed} P6: excluded sections {d['excluded_sections']}")
            for band, b in d["bands"].items():
                say(
                    f"  - {band}: draw {b['draw_turnover']!r}; rebuilt {b['rebuilt_low']!r}–{b['rebuilt_high']!r}; "
                    f"excluded share {b['excluded_share']:.4f}; "
                    f"{'checked, ' + ('passes' if b['passes'] else 'FAILS') if b['checked'] else 'not checked'}"
                )

    if not all_hold and not f3:
        say("")
        say("**R7 or a class P condition fails: no figure is read (stop and report).**")
        _write(
            out,
            lines,
            {"runs": False, "r7": r7, "p": _jsonable(p_rows), "p7": p7["parts"]},
        )
        print("\n".join(lines))
        return 2

    # Fixtures (F-fix).
    sut_inputs = level.read_sut_inputs(FIXTURES)
    allocation = level.import_vat_allocation(sut_inputs)
    t1 = level.HMRC_VAT_TABLE_1A
    sut = read_uk_firm_sut_source(SUT)
    components = level.trade_components(MIX, CONSUMPTION, sut)
    hmrc_sections, divisions = _hmrc_sections()
    fix.update(
        {
            "bases": level.hmrc_bases(BAND_CSV, SECTOR_CSV, cash_m=CASH_M),
            "sut": sut,
            "components": components,
            "abs": _abs_table(),
            "allocation": allocation,
            "allocation_a": allocation["allocation"],
            "import_low": t1["2019-20"]["import_vat"] - t1["2024-25"]["import_vat"],
            "import_high": allocation["total"] - t1["2024-25"]["import_vat"],
            "import_memo_no_export_exclusion": allocation["total"]
            + allocation["export_share_vat"]
            - t1["2024-25"]["import_vat"],
            "services": level.services_reverse_charge(sut_inputs),
            "capital": level.capital_vat(sut_inputs),
            "hmrc_sections": hmrc_sections,
        }
    )
    taxable, left_out = level.group_taxable_shares(
        fix["source"].shares, dict(sut.sections["output"]), components
    )
    fix["taxable"], fix["left_out"] = taxable, left_out
    no_frame_m = float(divisions.reindex(list(NO_FRAME_DIVISIONS)).fillna(0.0).sum())
    no_frame_by = divisions.reindex(list(NO_FRAME_DIVISIONS)).to_dict()

    t2b = json.loads(args.t2b_results.read_text())
    figures: dict[int, dict[str, Any]] = {}
    for seed, item in loaded.items():
        q = t2b["figures"][str(seed)]["quantities"]
        net = {g: float(v["T_net_over_N"]) for g, v in q.items()}
        figures[seed] = _seed_figures(
            seed,
            item["cells"]["Tm"],
            item["table"],
            item["ref"],
            fix,
            net,
        )

    # Q2: F-fix under F3 (post hoc, P6 ruling 5.3); else amendment 1's flows.
    t9 = level.HMRC_VAT_TABLE_9["2024-25"]
    f_fix = None
    if f3:
        bpe = read_uk_firm_bpe_coverage_source(BPE, ATTRIBUTES)
        f_fix = level.f_fix_gross_flows(
            fix["rates"],
            bpe.blocks,
            dict(sut.target_input_ratio),
            dict(sut.sections["output"]),
        )
        covered = {
            letter
            for block in f_fix["by_block"].index
            for letter in str(bpe.blocks.loc[block, "sections"]).split()
        }
        f_fix["not_covered"] = [
            s for s in fix["source"].shares.index if s not in covered
        ] + [s for s in ("U",) if s not in fix["source"].shares.index]
    checked_band_failed = any(
        b["checked"] and b["passes"] is False
        for d in p6.values()
        for b in d["bands"].values()
    )
    for seed, item in loaded.items():
        f = figures[seed]
        terms = f["terms"]
        if f3:
            f["Q2"] = {
                "source": "F-fix (F3, post hoc)",
                "output_tax": f_fix["output_tax"],
                "input_tax": f_fix["input_tax"],
                "net": f_fix["net"],
                "M": f["Q1"]["M"],
                "output_over_t9": f_fix["output_tax"] / t9["output_tax"],
                "input_over_t9": f_fix["input_tax"] / t9["input_tax"],
                "output_plus_a1_a2_over_t9": (
                    f_fix["output_tax"] + terms["a1"].central + terms["a2"].central
                )
                / t9["output_tax"],
                "input_plus_a3_over_t9": (f_fix["input_tax"] + abs(terms["a3"].central))
                / t9["input_tax"],
            }
        else:
            f["Q2"] = dict(f["Q2_memo"]) | {"source": "F-Tm (amendment 1)"}
        f["D6"] = (
            level.d6_forward_liability(
                item["cells"]["T"], item["cells"]["Tm"], fix["rates"]
            )
            if f3
            else None
        )

    # P1 after: the parquet files are unchanged by the tool.
    for seed, item in loaded.items():
        p1 = p_rows[seed]["P1"]
        after = sha256_file(Path(p1["folder"]) / "uk_firms.parquet")
        p1["sha_after"] = after
        p1["holds_after"] = (
            after == p1["sha_before"] == item["receipt"]["output"]["sha256"]
        )
    after_ok = all(p_rows[s]["P1"]["holds_after"] for s in loaded)
    say("")
    say(
        "P1 after the run: "
        + ", ".join(
            f"seed {s} " + ("holds" if p_rows[s]["P1"]["holds_after"] else "FAILS")
            for s in loaded
        )
    )
    if not after_ok:
        say("**A class P condition fails after the run: stop and report.**")
        _write(out, lines, {"runs": False, "r7": r7, "p": _jsonable(p_rows)})
        print("\n".join(lines))
        return 2

    # Outcomes, surprises, unexpected.
    surprises: list[str] = []
    unexpected: list[str] = []
    range_rows: list[dict[str, Any]] = []
    outcomes: dict[int, dict[str, Any]] = {}
    for seed, f in figures.items():
        rows = _range_rows(seed, f, no_frame_m)
        range_rows.extend(rows)
        for row in rows:
            if not row["in_range"]:
                surprises.append(
                    f"seed {seed}: {row['figure']} = {_sig(row['value'])} outside {row['range']}"
                )
            if row["outside_twice"]:
                unexpected.append(
                    f"seed {seed}: {row['figure']} = {_sig(row['value'])} outside twice its range"
                )
        bar, terms = f["bar"], f["terms"]
        first = max(("a1", "a2", "a3", "a6"), key=lambda k: terms[k].half_range)
        outcomes[seed] = {
            "O1_bar_met": bar["met"],
            "O2_first_to_pin": first,
            "O3_tilt_drives": f["Q8"]["drives"],
            "O4_permitted": f["Q9"]["permitted"],
        }
        if bar["met"]:
            unexpected.append(f"seed {seed}: the bar is MET")
        if bar["B1"]["holds"]:
            unexpected.append(f"seed {seed}: B1 holds")
        for clause in ("B2", "B3", "B4"):
            if bar[clause]["holds"]:
                surprises.append(f"seed {seed}: {clause} holds (expected to fail)")
        if f["residual"]["central"] > 0:
            unexpected.append(f"seed {seed}: u positive at central values")
        if f["Q2"]["output_tax"] > 903_800:
            unexpected.append(f"seed {seed}: mix output tax alone above 903,800")
        if f["Q2"]["input_tax"] > 726_700:
            unexpected.append(f"seed {seed}: mix input tax alone above 726,700")
        if f["Q8"]["drives"]:
            unexpected.append(f"seed {seed}: the tilt drives the level")
        if f["Q9"]["rho"] < level.RHO_PERMITS:
            unexpected.append(f"seed {seed}: rho {_sig(f['Q9']['rho'])} below 0.5")
        if not f["Q9"]["permitted"]:
            unexpected.append(f"seed {seed}: O4 refused")
        if f["Q1"]["M_by_band"][level.UNCALIBRATED_BANDS[1]] < 0:
            unexpected.append(f"seed {seed}: mix below-threshold band negative on F-Tm")
        if f["Q7"]["below_threshold_bn"] < 0:
            unexpected.append(
                f"seed {seed}: mix below-threshold band negative on F-ref"
            )
        if f["Q1"]["M_by_band"][level.UNCALIBRATED_BANDS[0]] != 0:
            unexpected.append(
                f"seed {seed}: non-zero mix liability in the nil band, F-Tm"
            )
        if f["Q7"]["nil_mix_m"] != 0:
            unexpected.append(
                f"seed {seed}: non-zero mix liability in the nil band, F-ref"
            )
        if not 1.11 <= f["Q1"]["M_over_H"] <= 1.19:
            unexpected.append(f"seed {seed}: M / H outside 1.11–1.19")
        for stage, ratios in f["Q1"]["unscaled_over_solver"].items():
            for band, r in ratios.items():
                if not 0.5 <= r <= 1.5:
                    unexpected.append(
                        f"seed {seed}: unscaled / solver {stage} {band} = {_sig(r)}"
                    )
        if not f3:
            for band, b in p6[seed]["bands"].items():
                if not b["checked"]:
                    unexpected.append(f"seed {seed}: P6 band {band} not checked")
        for band in level.CALIBRATED_BANDS[-2:]:
            rho_b = float(f["Q2_memo"]["rho_by_band"].get(band, float("nan")))
            if not 0.90 <= rho_b <= 1.10:
                unexpected.append(
                    f"seed {seed}: rho_b {band} = {_sig(rho_b)} outside 0.90–1.10"
                    + (" (in-sample since the P6 output)" if f3 else "")
                )
    if f3:
        unchecked = sum(
            not b["checked"] for d in p6.values() for b in d["bands"].values()
        )
        total_checks = sum(len(d["bands"]) for d in p6.values())
        unexpected.insert(
            0,
            "S5 fired: P6 fails on "
            + (
                "every seed"
                if len(p6_misses) == len(args.seeds)
                else f"seeds {p6_misses}"
            ),
        )
        unexpected.insert(
            1,
            f"all {total_checks} band × seed checks recorded 'not checked'"
            if unchecked == total_checks
            else f"{unchecked} of {total_checks} band × seed checks recorded 'not checked'",
        )
        unexpected.insert(2, "F3 in use")
    for key in ("O1_bar_met", "O2_first_to_pin", "O3_tilt_drives", "O4_permitted"):
        if len({o[key] for o in outcomes.values()}) > 1:
            unexpected.append(
                f"seeds disagree on {key}: {{{', '.join(f'{s}: {o[key]}' for s, o in outcomes.items())}}}"
            )
    overall = {
        "O1_bar_met": all(o["O1_bar_met"] for o in outcomes.values()),
        "O3_tilt_drives": all(o["O3_tilt_drives"] for o in outcomes.values()),
        "O4_permitted": all(o["O4_permitted"] for o in outcomes.values()),
        "O2_first_to_pin": sorted({o["O2_first_to_pin"] for o in outcomes.values()}),
    }

    _render(
        say,
        figures,
        fix,
        outcomes,
        overall,
        no_frame_m,
        no_frame_by,
        range_rows,
        surprises,
        unexpected,
        f_fix=f_fix,
        memo=not checked_band_failed,
    )
    results_json = {
        "runs": not f3,
        "status": F3_STATUS if f3 else "runs",
        "fallback": "F3" if f3 else None,
        "f_fix_gross_flows": f_fix,
        "r7": r7,
        "p7": p7["parts"],
        "p": _jsonable({s: {k: v for k, v in r.items()} for s, r in p_rows.items()}),
        "fixtures": {
            "import_low": fix["import_low"],
            "import_high": fix["import_high"],
            "import_memo_no_export_exclusion": fix["import_memo_no_export_exclusion"],
            "allocation_total": allocation["total"],
            "allocation_export_share": allocation["export_share_vat"],
            "allocation_a": allocation["allocation"],
            "services": {k: v for k, v in fix["services"].items()},
            "capital": fix["capital"],
            "bases": fix["bases"],
            "taxable_share_by_group": taxable.to_dict(),
            "left_out": left_out,
            "no_frame_divisions_m": no_frame_by,
        },
        "figures": {s: _jsonable(_figures_json(f)) for s, f in figures.items()},
        "outcomes": outcomes,
        "overall": overall,
        "ranges": range_rows,
        "surprises": surprises,
        "unexpected": unexpected,
    }
    _write(out, lines, results_json)
    print("\n".join(lines))
    return 3 if f3 else 0


def _figures_json(f: dict) -> dict:
    out = dict(f)
    out["terms"] = {k: vars(t) for k, t in f["terms"].items()}
    out["Q2"] = {k: v for k, v in f["Q2"].items()}
    out["Q2_memo"] = {k: v for k, v in f["Q2_memo"].items()}
    out["Q7"] = {k: v for k, v in f["Q7"].items() if k != "by_band_section"}
    out["Q7_by_band_section"] = f["Q7"]["by_band_section"].reset_index()
    return out


def _render(
    say,
    figures: dict,
    fix: dict,
    outcomes: dict,
    overall: dict,
    no_frame_m: float,
    no_frame_by: dict,
    range_rows: list,
    surprises: list,
    unexpected: list,
    *,
    f_fix: dict | None = None,
    memo: bool = True,
) -> None:
    bases = fix["bases"]
    say("")
    if f_fix is not None:
        say(
            f"**T9 {F3_STATUS}** (R7, P1–P5, P6a and P7 hold; P6 fails; R1–R9 are the "
            "test file; R8 and R9 are post hoc)."
        )
    else:
        say(
            "**T9 runs** (R7 and every class P condition hold; R1–R9 are the test file)."
        )
    say("")
    say("## Bases and fixture terms (F-fix)")
    say("")
    say(
        f"- H (all bands, O out) {_sig(bases['H'])}; memo: six bands O-out {_sig(bases['six_o_out'])}, "
        f"O-in {_sig(bases['six_o_in'])}, all bands O-in {_sig(bases['all_bands_o_in'])}, cash {_sig(bases['cash'])}; "
        f"O {_sig(bases['o_liability'])}"
    )
    alloc = fix["allocation"]
    say(
        f"- a1: low (T1 floor) {_sig(fix['import_low'])}; high (allocation {_sig(alloc['total'])} − 9,250) "
        f"{_sig(fix['import_high'])}; memo without the export exclusion {_sig(fix['import_memo_no_export_exclusion'])}; "
        f"export share {_sig(alloc['export_share_vat'])}; skipped {alloc['skipped']}"
    )
    s = fix["services"]
    say(
        f"- a2 high end (IC + GFCF): {_sig(s['total'])}; GFCF part {_sig(s['allocation'].get('GFCF', 0.0))}; "
        f"memo, imported services to final users (not reverse charge) {_sig(s['memo_final_consumption'])}; "
        f"export share {_sig(s['export_share_vat'])}; skipped {s['skipped']}"
    )
    c = fix["capital"]
    say(
        f"- a3 high end (VAT on non-dwelling GFCF): {_sig(c['total'])}; construction part "
        f"{_sig(c['by_product'].get(level.CONSTRUCTION_PRODUCT, 0.0))}; skipped {c['skipped']}"
    )
    say(
        f"- HMRC liability in divisions with no frame row {list(NO_FRAME_DIVISIONS)}: {_sig(no_frame_m)} ({no_frame_by})"
    )
    say(
        f"- Taxable share by group: { {g: round(v, 4) for g, v in fix['taxable'].items()} }; left out: {fix['left_out']}"
    )

    if f_fix is not None:
        say("")
        say(
            "## Q2, gross flows: F-fix fallback (F3), post hoc. Not on the registered draw."
        )
        say("")
        t9 = level.HMRC_VAT_TABLE_9["2024-25"]
        q2 = next(iter(figures.values()))["Q2"]
        say(
            f"- Output: O_fix {_sig(f_fix['output_tax'])}; ÷ 903,800 = {_sig(q2['output_over_t9'])}; "
            f"(O_fix + a1 + a2, central) ÷ {t9['output_tax']:,.0f} = {_sig(q2['output_plus_a1_a2_over_t9'])}"
        )
        say(
            f"- Input: I_fix {_sig(f_fix['input_tax'])}; ÷ 726,700 = {_sig(q2['input_over_t9'])}; "
            f"(I_fix + |a3|, central) ÷ {t9['input_tax']:,.0f} = {_sig(q2['input_plus_a3_over_t9'])}"
        )
        say(
            f"- Net_fix {_sig(f_fix['net'])} (beside M per seed below; not an identity under F3)."
        )
        say("- By band: not available under F3.")
        say(
            f"- Not covered: {f_fix['not_covered']} (K: BPE publishes no figure); unpublished blocks "
            f"{f_fix['unpublished']}; sections left out of a block {f_fix['left_out']}; dropped blocks {f_fix['dropped']}"
        )
        say("")
        say(
            "| Block (indicative) | turnover | output rate | input rate | output tax | input tax |"
        )
        say("|---|---|---|---|---|---|")
        for block, r in f_fix["by_block"].iterrows():
            say(
                f"| {block} | {_sig(r['turnover_m'])} | {_sig(r['output_rate'])} | {_sig(r['input_rate'])} | "
                f"{_sig(r['output_tax'])} | {_sig(r['input_tax'])} |"
            )

    for seed, f in figures.items():
        q1, terms, u, bar = f["Q1"], f["terms"], f["residual"], f["bar"]
        q2 = f["Q2"]
        say("")
        say(f"## Seed {seed}")
        say("")
        say("**Q1, level (F-Tm).**")
        say(
            f"- M (all bands, post) {_sig(q1['M'])}; M / H {_sig(q1['M_over_H'])}; M / all bands O-in {_sig(q1['M_over_bases_post']['all_bands_o_in'])}; M / cash {_sig(q1['M_over_bases_post']['cash'])}"
        )
        for stage in ("pre", "post"):
            m = q1["memo"][stage]
            say(
                f"- M6 {stage}: {_sig(q1['M6_' + stage])}; ÷ 191,980 {_sig(m['six_o_out'])}; ÷ 180,380 {_sig(m['six_o_in'])}; ÷ 177,170 {_sig(m['all_bands_o_in'])}; ÷ cash {_sig(m['cash'])}"
            )
        say(
            f"- unscaled ÷ solver, post: { {b: round(v, 4) for b, v in q1['unscaled_over_solver']['post'].items()} }"
        )
        say(
            f"- unscaled ÷ solver, pre: { {b: round(v, 4) for b, v in q1['unscaled_over_solver']['pre'].items()} }"
        )
        say("")
        if f_fix is not None:
            say(
                f"**Q2 under F3 (F-fix, one figure for every seed):** net {_sig(q2['net'])} beside M "
                f"{_sig(q2['M'])}: not an identity under F3: F-fix has no size distribution, no "
                "registration propensity and no draw."
            )
            say("")
        if memo:
            m2 = f["Q2_memo"]
            if f_fix is not None:
                say(
                    "**Memo, not the Q2 figure: amendment 1's gross flows on F-Tm. Post hoc status: "
                    "unverified, P6 fails. Read by no range, trigger, clause or outcome** (except the "
                    "ρ_b trigger, in-sample since the P6 output)."
                )
            else:
                say(
                    "**Q2, gross flows (post, draw basis; exact in total and by band).**"
                )
            say(
                f"- output {_sig(m2['output_tax'])} (÷ 903,800 = {_sig(m2['output_over_t9'])}); input {_sig(m2['input_tax'])} (÷ 726,700 = {_sig(m2['input_over_t9'])}); output − input {_sig(m2['liability'])}"
            )
            say(
                f"- (O + a1 + a2) ÷ 903,800 = {_sig(m2['output_plus_a1_a2_over_t9'])}; (I + |a3|) ÷ 726,700 = {_sig(m2['input_plus_a3_over_t9'])} (central)"
            )
            say("")
            say("| Band | output | input | net | ρ_b |")
            say("|---|---|---|---|---|")
            for band in level.BANDS:
                if band in m2["by_band"].index:
                    r = m2["by_band"].loc[band]
                    say(
                        f"| {band} | {_sig(r['output_tax'])} | {_sig(r['input_tax'])} | {_sig(r['liability'])} | {_sig(m2['rho_by_band'].get(band))} |"
                    )
            say("")
            say(
                "By section (indicative): "
                + "; ".join(
                    f"{sec} {_sig(r['output_tax'])}/{_sig(r['input_tax'])}"
                    for sec, r in m2["by_section"].iterrows()
                )
            )
            say("")
        else:
            say(
                "Memo (amendment 1's gross flows) not printed: a checked P6 band failed."
            )
            say("")
        if f.get("D6") is not None:
            d6 = f["D6"]
            say(
                "**D6 (post hoc diagnostic, no threshold, no verdict; read by nothing).** Saved and "
                "predicted mix liability, unscaled, post-solve."
            )
            say("")
            say(
                "| Band | saved | predicted (coarse) | gap | predicted (fine) | gap | ρ_b |"
            )
            say("|---|---|---|---|---|---|---|")
            for band, b in d6["bands"].items():
                say(
                    f"| {band} | {_sig(b['saved'])} | {_sig(b['predicted_coarse'])} | {b['gap_coarse']:+.4%} | "
                    f"{_sig(b['predicted_fine'])} | {b['gap_fine']:+.4%} | {_sig(b['rho'])} |"
                )
            t = d6["total"]
            say(
                f"| seven bands | {_sig(t['saved'])} | {_sig(t['predicted_coarse'])} | {t['gap_coarse']:+.4%} | "
                f"{_sig(t['predicted_fine'])} | {t['gap_fine']:+.4%} | — |"
            )
            say(f"- sections with no rate: {d6['no_rate_sections']}")
            say("")
        say("**Q3, the account (F-Tm post).** H = M + Σ a + u.")
        say("")
        say("| Term | central | low | high | half-range | pinned | note |")
        say("|---|---|---|---|---|---|---|")
        for key, t in terms.items():
            say(
                f"| {key} | {_sig(t.central)} | {_sig(t.low)} | {_sig(t.high)} | {_sig(t.half_range)} | {_sig(t.pinned)} | {t.note} |"
            )
        say("| a5, a7 | 0 | — | — | — | — | not sized / named only |")
        say("")
        say(
            f"- u central {_sig(u['central'])}; interval {_sig(u['low'])} to {_sig(u['high'])} (width {_sig(u['width'])})"
        )
        say(
            f"- a4 by section: { {k: round(v, 1) for k, v in f['a4']['by_section'].items()} }"
        )
        if f_fix is not None:
            say(f"- a4 {PROVENANCE_LINE}.")
        say("")
        say("**Q4, the bar.**")
        say(
            f"- B1 |u| {_sig(bar['B1']['value'])} vs {_sig(bar['B1']['limit'])}: {'holds' if bar['B1']['holds'] else 'fails'} (margin {_sig(bar['B1']['margin'])})"
        )
        say(
            f"- B2 width {_sig(bar['B2']['value'])} vs {_sig(bar['B2']['limit'])}: {'holds' if bar['B2']['holds'] else 'fails'} (margin {_sig(bar['B2']['margin'])})"
        )
        say(
            f"- B3 unpinned terms over {_sig(bar['B3']['limit'])}: {bar['B3']['unpinned']}: {'holds' if bar['B3']['holds'] else 'fails'}"
        )
        say(
            f"- B4: {'holds' if bar['B4']['holds'] else 'fails'} (worst margin {_sig(bar['B4']['margin'])})"
        )
        say("")
        say("| Band | mix | O-out target | error | allowed | margin |")
        say("|---|---|---|---|---|---|")
        for band, b in bar["B4"]["bands"].items():
            say(
                f"| {band} | {_sig(b['mix'])} | {_sig(b['target'])} | {_sig(b['error'])} | {_sig(b['allowed'])} | {_sig(b['margin'])} |"
            )
        say(f"- **Bar: {'MET' if bar['met'] else 'not met'}.**")
        say("")
        say("**Q5, bands (F-Tm post).**")
        say("")
        say("| Band | mix | HMRC O-in | ratio | HMRC O-out | ratio |")
        say("|---|---|---|---|---|---|")
        for band, b in f["Q5"].items():
            say(
                f"| {band} | {_sig(b['mix'])} | {_sig(b['hmrc_o_in'])} | {_sig(b['ratio_o_in'])} | {_sig(b['hmrc_o_out'])} | {_sig(b['ratio_o_out'])} |"
            )
        for band, by in f["Q5_uncalibrated_by_section"].items():
            say(
                f"- {band} by section (drawn): { {k: round(v, 1) for k, v in by.items()} }"
            )
        say("")
        say("**Q6, sections (F-Tm post, scaled as 3c).**")
        if f_fix is not None:
            say(f"Q6 {PROVENANCE_LINE}.")
        say("")
        say("| Section | mix | HMRC | ratio | with allowance (a) | same sign |")
        say("|---|---|---|---|---|---|")
        for sec, r in f["Q6"].items():
            say(
                f"| {sec} | {_sig(r['mix'])} | {_sig(r['hmrc'])} | {_sig(r['ratio'])} | {_sig(r['ratio_with_allowance_a'])} | {_sig(r['same_sign'])} |"
            )
        say(
            f"- HMRC repayment sections: {f['repayment_sections']}; mix sign agrees: { {s: f['Q6'][s]['same_sign'] for s in f['repayment_sections']} }"
        )
        q7 = f["Q7"]
        say("")
        say(
            "**Q7, the mix on the `ref` rows (F-ref; registered = in_frame & vat_registered; paper = the doubles).**"
        )
        say(
            f"- mix six bands ÷ 180,380 {_sig(q7['six_over_o_in'])}; below-threshold band {_sig(q7['below_threshold_bn'])} bn; nil band {_sig(q7['nil_mix_m'])} m; mix total {_sig(q7['mix_total_m'])}; paper total {_sig(q7['paper_total_m'])}"
        )
        say("")
        say("| Band | paper | mix | share of registered weight with negative mix |")
        say("|---|---|---|---|")
        for band in UK_FIRM_VAT_TURNOVER_BANDS:
            if band in q7["by_band"].index:
                r = q7["by_band"].loc[band]
                say(
                    f"| {band} | {_sig(r['paper_m'])} | {_sig(r['mix_m'])} | {_sig(r['negative_share'])} |"
                )
        tilt = f["Q8"]
        say("")
        say("**Q8, the tilt (a8).**")
        if f_fix is not None:
            say(f"- a8's pound figure {PROVENANCE_LINE}.")
        for key in ("sut", "frame", "abs"):
            say(
                f"- {key}: weights { {k: round(v, 4) for k, v in tilt['weights'][key].items()} }; G net rate {_sig(tilt['rates'][key])}"
            )
        say(
            f"- G registered turnover (Tm post) {_sig(tilt['g_turnover_m'])}; Δ_tilt {_sig(tilt['delta'])}; limit {_sig(level.TILT_DRIVES_SHARE * q1['H'])}: {'DRIVES' if tilt['drives'] else 'does not drive'}"
        )
        q9 = f["Q9"]
        say("")
        say("**Q9, registration by group (a10).**")
        say(
            f"- ρ {_sig(q9['rho'])}; lower half {q9['lower_half']}; short groups all in it: {q9['short_groups_in_lower_half']}; O4 {'permitted' if q9['permitted'] else 'refused'}"
        )
    say("")
    say("## Outcomes")
    say("")
    say("| Seed | O1 bar | O2 first to pin | O3 tilt | O4 registration |")
    say("|---|---|---|---|---|")
    for seed, o in outcomes.items():
        say(
            f"| {seed} | {'met' if o['O1_bar_met'] else 'not met'} | {o['O2_first_to_pin']} | {'drives' if o['O3_tilt_drives'] else 'does not drive'} | {'permitted' if o['O4_permitted'] else 'refused'} |"
        )
    say(
        f"| overall | {'met' if overall['O1_bar_met'] else 'not met'} | {overall['O2_first_to_pin']} | {'drives' if overall['O3_tilt_drives'] else 'does not drive'} | {'permitted' if overall['O4_permitted'] else 'refused'} |"
    )
    say("")
    say(
        '- O5: see Q5 and Q7 (naming only). O6: T9 cannot conclude it. T9b stays "not run, gate shut".'
    )
    say("")
    say("## Figures beside their ranges")
    say("")
    say("| Seed | Figure | Value | Range | In range | Outside twice | Note |")
    say("|---|---|---|---|---|---|---|")
    for row in range_rows:
        low, high = row["range"]
        say(
            f"| {row['seed']} | {row['figure']} | {_sig(row['value'])} | {_sig(low)}–{_sig(high)} | {'yes' if row['in_range'] else 'no'} | {'YES' if row['outside_twice'] else 'no'} | {row['note']} |"
        )
    say("")
    say("## Surprises (report-only)")
    say("")
    for item in surprises or ["none"]:
        say(f"- {item}")
    say("")
    say("## Unexpected (report to the parent at once)")
    say("")
    for item in unexpected or ["none"]:
        say(f"- {item}")


def _jsonable(x: Any) -> Any:
    if isinstance(x, pd.DataFrame):
        return (
            x.reset_index().to_dict(orient="records")
            if not isinstance(x.index, pd.RangeIndex)
            else x.to_dict(orient="records")
        )
    if isinstance(x, pd.Series):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return None if x.size > 1000 else x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def _write(out: Path, lines: list[str], results: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "vat_mix_level_report.md").write_text("\n".join(lines) + "\n")
    (out / "vat_mix_level_results.json").write_text(
        json.dumps(_jsonable(results), indent=2, default=str) + "\n"
    )


if __name__ == "__main__":
    sys.exit(main())
