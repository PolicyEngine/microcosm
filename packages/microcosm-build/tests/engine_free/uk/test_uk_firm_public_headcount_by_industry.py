"""Public headcount by industry (tier 2 step T4a).

Conditions R1-R6 and R8 of the T4a pre-registration (notes folder,
``tier2-T4a-public-headcount-preregistration.md``; Opus, standing in for
Fable). R7 is checked by the report tool. No test reads the committed Table 2
fixture or the workbook: every source here is synthetic.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import io
import json
import math
import sys
import zipfile
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_public_headcount_by_industry import (
    UK_FIRM_PUBLIC_INDUSTRY_FILE,
    UK_FIRM_PUBLIC_INDUSTRY_SERIES,
    UKFirmPublicIndustrySource,
    _round_status,
    read_uk_firm_public_industry_source,
    rescale_uk_firm_public_headcount_by_industry,
    uk_firm_public_headcount_by_industry_headcounts,
    uk_firm_public_industry_class_targets,
)
from microcosm.build.uk_runtime.firm_public_sector import (
    UKFirmPublicSectorSource,
    read_uk_firm_public_sector_source,
    scale_uk_firm_public_sector_employment,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
TABLE_1 = FIXTURES / "firm_public_sector_2025"
TOOL = PATHS.repository / "tools" / "extract_uk_firm_public_sector_table.py"
KEY = "uk_firm_public_headcount_by_industry"
CLASSES = ("O", "P", "Q", "other")
SIC = {"O": 84, "P": 85, "Q": 86, "other": 10}


def _public(t5: float, t6: float) -> UKFirmPublicSectorSource:
    return UKFirmPublicSectorSource(
        headcount=MappingProxyType({5: float(t5), 6: float(t6)}),
        series=MappingProxyType({5: "G6NQ", 6: "G6NT"}),
        period="Mar 2025",
        file="table_1.csv",
        sha256="0" * 64,
    )


def _industry(o: float, p: float, q: float, other: float = 0.0):
    """A source whose class levels are ``o``, ``p``, ``q`` (thousands)."""

    table_2 = {
        "construction": 0.0,
        "hm_forces": float(o),
        "police": 0.0,
        "public_administration": 0.0,
        "education": float(p),
        "nhs": float(q),
        "other_health_and_social_work": 0.0,
        "other_public_sector": float(other),
        "total_public_sector": float(o + p + q + other),
    }
    return UKFirmPublicIndustrySource(
        table_2=MappingProxyType(table_2),
        table_1=MappingProxyType({}),
        checks=MappingProxyType({}),
        period="Mar 2025",
        file="industry.csv",
        sha256="1" * 64,
    )


def _frame(spec) -> pd.DataFrame:
    """``spec``: (source_firm_id, class, status, employment, weight)."""

    frame = pd.DataFrame(
        spec,
        columns=["source_firm_id", "cls", "ons_legal_status", "employment", "w"],
    )
    frame["sic_code"] = frame["cls"].map(SIC).astype(np.int64)
    frame["firm_weight"] = frame.pop("w").astype(np.float64)
    frame["employment"] = frame["employment"].astype(np.int64)
    frame["source_firm_id"] = frame["source_firm_id"].astype(np.int64)
    frame["firm_id"] = frame["source_firm_id"] + 1000
    return frame.drop(columns="cls")


# --- R2: the hand table ------------------------------------------------------
#
# Units of 1,000 people; every row has weight 1,000 (one unit) unless stated.
# Pre-rescale headcount e by status x class (scalable rows only):
#             O    P    Q   other
#   status 5  20   40   10   16      held: id 43, out of frame, e 0, weight 2
#   status 6  10   20    0    8      held: id 81, in frame Q, e 0, weight 1
# Q x 6 has no scalable row: a zero cell. Outside Q, row 6 is half of row 5,
# so the fit has the independence form there and Q's net target goes wholly
# to status 5. Margins (units): T5 130.75, T6 43.5; C_O 67.5, C_P 30,
# C_Q 44.75, C_other 32 (= 174.25 - 67.5 - 30 - 44.75). Net of the held rows:
# R5 128.75, R6 42.5; K_O 67.5, K_P 30, K_Q 43.75, K_other 30. So by hand
#   m(5,Q) = 43.75; m(.,O) = 45, 22.5; m(.,P) = 20, 10; m(.,other) = 20, 10;
#   g_O 2.25, g_P 0.5, g_Q 4.375, g_other 1.25 (both statuses).
# x = e g, status 5: 15.75, 29.25, 0.5 (id 21, binds the floor of one), 19.5,
# 43.75, 6.25, 13.75; floors (at least 1) 15, 29, 1, 19, 43, 6, 13 sum 126;
# gap +2.75 units: the three rows with fraction 0.75 (ids 11, 31, 42) go up.
# Status 6: 6.75, 15.75, nine rows of 0.5 (all at 1), 5.5, 3.75, 6.25; floors
# 6, 15, 9 x 1, 5, 3, 6 sum 44; gap -1.5 units: the nearest prefix is a tie
# between one and two rows, so one row goes down: the smallest fraction
# among rows of at least 2, id 72 (0.25), 6 -> 5. Status 6 lands at 43, half
# a row's weight above its net margin.
U = 1000.0
HAND = [
    (11, "O", 5, 7, U),
    (12, "O", 5, 13, U),
    (21, "P", 5, 1, U),
    (22, "P", 5, 39, U),
    (31, "Q", 5, 10, U),
    (41, "other", 5, 5, U),
    (42, "other", 5, 11, U),
    (43, "other", 5, 0, 2 * U),
    (51, "O", 6, 3, U),
    (52, "O", 6, 7, U),
    *[(61 + k, "P", 6, 1, U) for k in range(9)],
    (60, "P", 6, 11, U),
    (71, "other", 6, 3, U),
    (72, "other", 6, 5, U),
    (81, "Q", 6, 0, U),
    (1, "Q", 1, 100, U),
    (2, "P", 4, 7, U),
]
HAND_PUBLIC = _public(130_750, 43_500)
HAND_INDUSTRY = _industry(67.5, 30, 44.75, 32)
HAND_EXPECTED = {
    11: 16, 12: 29, 21: 1, 22: 19, 31: 44, 41: 6, 42: 14, 43: 1,
    51: 6, 52: 15, **{61 + k: 1 for k in range(9)}, 60: 5, 71: 3, 72: 5, 81: 1,
    1: 100, 2: 7,
}  # fmt: skip
HAND_M = {
    "5/O": 45, "5/P": 20, "5/Q": 43.75, "5/other": 20,
    "6/O": 22.5, "6/P": 10, "6/Q": 0, "6/other": 10,
}  # fmt: skip
HAND_G = {"O": 2.25, "P": 0.5, "Q": 4.375, "other": 1.25}


def _hand():
    return uk_firm_public_headcount_by_industry_headcounts(
        _frame(HAND), HAND_PUBLIC, HAND_INDUSTRY
    )


def test_r2_hand_table_fitted_cells() -> None:
    _, record = _hand()
    for key, value in HAND_M.items():
        assert math.isclose(record["cells"][key]["m"], value * U, rel_tol=1e-9), key
        s, c = key.split("/")
        expected_g = 0.0 if key == "6/Q" else HAND_G[c]
        assert math.isclose(record["cells"][key]["g"], expected_g, abs_tol=1e-9), key
    assert record["cells"]["6/Q"]["rows"] == 0
    assert record["cells"]["6/Q"]["held_rows"] == 1
    assert record["cells"]["5/other"]["held_weight"] == 2 * U
    assert record["class_targets"] == {
        "O": 67_500.0,
        "P": 30_000.0,
        "Q": 44_750.0,
        "other": 32_000.0,
    }


def test_r2_hand_table_headcounts_and_rounding() -> None:
    after, record = _hand()
    ids = _frame(HAND)["source_firm_id"].to_numpy()
    assert (
        dict(zip(ids.tolist(), after.astype(int).tolist(), strict=True))
        == HAND_EXPECTED
    )
    s5, s6 = record["statuses_detail"]["5"], record["statuses_detail"]["6"]
    assert math.isclose(s5["gap"], 2.75 * U) and s5["rows_rounded_up"] == 3
    assert math.isclose(s6["gap"], -1.5 * U) and s6["rows_rounded_down"] == 1
    assert s5["floor_of_one_rows"] == 1 and s6["floor_of_one_rows"] == 9
    assert math.isclose(s5["pin_residual"], 0.25 * U)
    assert math.isclose(s6["pin_residual"], 0.5 * U)
    assert s6["pin_residual"] <= s6["half_largest_row_weight"]
    residuals = {c: record["classes"][c]["residual"] for c in CLASSES}
    assert residuals == pytest.approx(
        {"O": -1.5 * U, "P": 4 * U, "Q": 0.25 * U, "other": -2 * U}
    )


def test_r2_independence_table_solves_in_one_iteration() -> None:
    # Row 6 is half of row 5 in every class: one row and column step solves it.
    spec = [
        (1, "O", 5, 20, U),
        (2, "P", 5, 40, U),
        (3, "Q", 5, 8, U),
        (4, "other", 5, 16, U),
        (5, "O", 6, 10, U),
        (6, "P", 6, 20, U),
        (7, "Q", 6, 4, U),
        (8, "other", 6, 8, U),
    ]
    # g = 2, 0.5, 4, 1.25: C = 60, 30, 48, 30 units; T5 = 112, T6 = 56.
    _, record = uk_firm_public_headcount_by_industry_headcounts(
        _frame(spec), _public(112_000, 56_000), _industry(60, 30, 48)
    )
    assert record["iterations"] == 1
    for c, g in {"O": 2.0, "P": 0.5, "Q": 4.0, "other": 1.25}.items():
        for s in (5, 6):
            assert math.isclose(record["cells"][f"{s}/{c}"]["g"], g, rel_tol=1e-9)


@pytest.mark.parametrize(
    ("x", "w", "ids", "target", "expected"),
    [
        # Round up; three equal fractions: ids break the tie (ids 1, 2 go up).
        ([1.5, 2.5, 3.5], [1, 1, 1], [3, 1, 2], 8.0, [1, 3, 4]),
        # Round down; fractions equal: the lowest id among rows of at least 2.
        ([0.2, 0.2, 2.0, 3.0], [1, 1, 1, 1], [1, 2, 4, 3], 6.0, [1, 1, 2, 2]),
        # Round down by the smallest fraction first.
        ([2.75, 3.25, 0.5, 0.5], [1, 1, 1, 1], [1, 2, 3, 4], 6.0, [2, 2, 1, 1]),
        # Nearest prefix: a tie between 0 and 1 rows takes the shorter (none).
        ([1.5, 1.5], [2, 2], [1, 2], 5.0, [1, 1]),
        # Zero-weight rows are never moved.
        ([1.9, 1.9], [0, 1], [1, 2], 2.0, [1, 2]),
    ],
)
def test_r2_rounding_cases(x, w, ids, target, expected) -> None:
    out, _ = _round_status(
        np.asarray(x, float), np.asarray(w, float), np.asarray(ids), target
    )
    assert out.tolist() == expected


def test_r2_rounding_with_too_few_candidates_raises() -> None:
    with pytest.raises(ValueError, match="below the gap"):
        _round_status(np.array([0.5, 0.5]), np.array([1.0, 1.0]), np.array([1, 2]), 0.0)


# --- R3: identities ------------------------------------------------------------


def _random_case(seed: int):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for s in (5, 6):
        for c in CLASSES:
            for _ in range(int(rng.integers(3, 12))):
                sid += 1
                e = 0 if rng.random() < 0.15 else int(rng.integers(1, 400))
                rows.append((sid, c, s, e, float(rng.uniform(0.5, 30.0))))
    for _ in range(20):
        sid += 1
        rows.append(
            (
                sid,
                str(rng.choice(CLASSES)),
                int(rng.choice([1, 2, 3, 4, 7])),
                int(rng.integers(0, 50)),
                float(rng.uniform(0.5, 30)),
            )
        )
    order = rng.permutation(len(rows))
    frame = _frame([rows[i] for i in order])
    base = float((frame["firm_weight"] * frame["employment"]).sum())
    t5, t6 = base * rng.uniform(2, 6), base * rng.uniform(1, 3)
    shares = rng.dirichlet([2, 2, 2, 2]) * 0.9 * (t5 + t6) / 1000.0
    return frame, _public(t5, t6), _industry(shares[0], shares[1], shares[2])


@pytest.mark.parametrize("seed", range(25))
def test_r3_identities_on_random_frames(seed) -> None:
    frame, public, industry = _random_case(seed)
    after, record = uk_firm_public_headcount_by_industry_headcounts(
        frame, public, industry
    )
    w = frame["firm_weight"].to_numpy()
    e = frame["employment"].to_numpy()
    status = frame["ons_legal_status"].to_numpy()
    cls = np.where(
        np.isin(frame["sic_code"], (84, 85, 86)),
        frame["sic_code"].map({84: "O", 85: "P", 86: "Q"}),
        "other",
    )
    public_rows = np.isin(status, (5, 6))
    assert record["margin_residual"] <= 1e-12
    for s in (5, 6):
        rows = status == s
        total = math.fsum(w[rows] * after[rows])
        assert abs(total - public.headcount[s]) <= 0.5 * w[rows].max() + 1e-6
    targets = uk_firm_public_industry_class_targets(industry, public)["targets"]
    for c in CLASSES:
        rows = public_rows & (cls == c)
        total = math.fsum(w[rows] * after[rows])
        bound = 2.0 * math.fsum(w[rows & (e >= 1)])
        assert abs(total - targets[c]) <= bound + 1e-6
    # Held rows end at 1; others at least 1; non-public rows untouched.
    assert np.all(after[public_rows & (e == 0)] == 1)
    assert np.all(after[public_rows] >= 1)
    np.testing.assert_array_equal(after[~public_rows], e[~public_rows])
    # Cross-product ratios of E are kept by m.
    cells = record["cells"]
    for a in CLASSES:
        for b in CLASSES:
            if a == b:
                continue
            e_ = [cells[k]["E"] for k in (f"5/{a}", f"6/{b}", f"5/{b}", f"6/{a}")]
            m_ = [cells[k]["m"] for k in (f"5/{a}", f"6/{b}", f"5/{b}", f"6/{a}")]
            if min(e_) > 0:
                assert math.isclose(
                    m_[0] * m_[1] / (m_[2] * m_[3]),
                    e_[0] * e_[1] / (e_[2] * e_[3]),
                    rel_tol=1e-9,
                )


def test_r3_rescale_changes_only_public_employment() -> None:
    frame, public, industry = _random_case(3)
    firms = scale_uk_firm_public_sector_employment(frame, public)
    out, record = rescale_uk_firm_public_headcount_by_industry(
        frame, firms, public, industry
    )
    for column in frame.columns:
        if column != "employment":
            pd.testing.assert_series_equal(out[column], firms[column])
    public_rows = np.isin(frame["ons_legal_status"], (5, 6))
    np.testing.assert_array_equal(
        out["employment"].to_numpy()[~public_rows],
        firms["employment"].to_numpy()[~public_rows],
    )
    assert out["employment"].dtype == firms["employment"].dtype
    assert record["weights"] == "unchanged" and record["statuses"] == "unchanged"
    # The record's one-factor class totals come from firms.
    assert record["classes"]["O"]["one_factor_weighted_headcount"] > 0


@pytest.mark.parametrize("change", ["weight", "status", "private_employment", "rows"])
def test_r3_before_and_firms_differing_elsewhere_raises(change) -> None:
    frame, public, industry = _random_case(4)
    firms = scale_uk_firm_public_sector_employment(frame, public)
    if change == "weight":
        firms.loc[0, "firm_weight"] += 1.0
    elif change == "status":
        firms.loc[firms.index[0], "ons_legal_status"] = 7
    elif change == "private_employment":
        k = firms.index[~np.isin(firms["ons_legal_status"], (5, 6))][0]
        firms.loc[k, "employment"] += 1
    else:
        firms = firms.iloc[1:]
    with pytest.raises(ValueError):
        rescale_uk_firm_public_headcount_by_industry(frame, firms, public, industry)


# --- R4: errors ------------------------------------------------------------------


def test_r4_a_class_with_no_scalable_row_raises() -> None:
    spec = [row for row in HAND if not (row[1] == "Q" and row[3] > 0)]
    with pytest.raises(ValueError, match="class Q has no scalable row"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(spec), HAND_PUBLIC, HAND_INDUSTRY
        )


def test_r4_a_status_with_no_scalable_row_raises() -> None:
    spec = [row for row in HAND if not (row[2] == 6 and row[3] > 0)]
    with pytest.raises(ValueError, match="status 6 has no scalable row"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(spec), HAND_PUBLIC, HAND_INDUSTRY
        )


def test_r4_net_margins_not_positive_raise() -> None:
    # Q's target equal to its held weight (1 unit) leaves K_Q = 0.
    with pytest.raises(ValueError, match="class Q margin"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(HAND), HAND_PUBLIC, _industry(67.5, 30, 1.0, 0)
        )
    # Status 6's pin equal to its held weight leaves R6 = 0.
    with pytest.raises(ValueError, match="status 6 margin"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(HAND), _public(130_750, 1_000), _industry(40, 20, 30)
        )


def test_r4_residual_other_not_positive_raises() -> None:
    with pytest.raises(ValueError, match="residual 'other'"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(HAND), HAND_PUBLIC, _industry(100, 50, 30)
        )


def test_r4_non_convergence_raises() -> None:
    with pytest.raises(ValueError, match="did not converge"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(HAND), HAND_PUBLIC, HAND_INDUSTRY, max_iterations=1
        )


@pytest.mark.parametrize("column", ["employment", "firm_weight", "ons_legal_status"])
def test_r4_missing_columns_raise(column) -> None:
    with pytest.raises(ValueError, match="needs"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(HAND).drop(columns=column), HAND_PUBLIC, HAND_INDUSTRY
        )


def test_r4_missing_or_bad_ids_and_sections_raise() -> None:
    frame = _frame(HAND)
    with pytest.raises(ValueError, match="source_firm_id"):
        uk_firm_public_headcount_by_industry_headcounts(
            frame.drop(columns="source_firm_id"), HAND_PUBLIC, HAND_INDUSTRY
        )
    repeated = frame.assign(source_firm_id=1)
    with pytest.raises(ValueError, match="repeats"):
        uk_firm_public_headcount_by_industry_headcounts(
            repeated, HAND_PUBLIC, HAND_INDUSTRY
        )
    with pytest.raises(ValueError, match="firm_sic_section or sic_code"):
        uk_firm_public_headcount_by_industry_headcounts(
            frame.drop(columns="sic_code"), HAND_PUBLIC, HAND_INDUSTRY
        )


def test_r4_no_public_rows_raises() -> None:
    spec = [row for row in HAND if row[2] not in (5, 6)]
    with pytest.raises(ValueError, match="no status 5 or 6 rows"):
        uk_firm_public_headcount_by_industry_headcounts(
            _frame(spec), HAND_PUBLIC, HAND_INDUSTRY
        )


# Synthetic fixture values (thousands): never the workbook's.
SYNTHETIC_TABLE_2 = {
    "construction": 30,
    "hm_forces": 150,
    "police": 250,
    "public_administration": 1100,
    "education": 2500,
    "nhs": 1400,
    "other_health_and_social_work": 100,
    "other_public_sector": 900,
    "total_public_sector": 6430,
}
SYNTHETIC_TABLE_1 = {
    "central_government": 4020,
    "local_government": 1977,
    "general_government": 5997,
    "public_corporations": 433,
    "total_public_sector": 6430,
}


def _write_source(
    directory: Path, table_2=None, table_1=None, rows=None, header=None
) -> Path:
    table_2 = {**SYNTHETIC_TABLE_2, **(table_2 or {})}
    table_1 = {**SYNTHETIC_TABLE_1, **(table_1 or {})}
    if rows is None:
        rows = [
            (t, c, s, "Mar 2025", (table_2 if t == "table_2" else table_1)[c])
            for (t, c), s in UK_FIRM_PUBLIC_INDUSTRY_SERIES.items()
        ]
    directory.mkdir(parents=True, exist_ok=True)
    lines = [header or "table,column,series_id,period,headcount_thousand"]
    lines += [",".join(str(v) for v in row) for row in rows]
    (directory / UK_FIRM_PUBLIC_INDUSTRY_FILE).write_text("\n".join(lines) + "\n")
    return directory


def test_r4_reader_accepts_the_synthetic_source(tmp_path) -> None:
    source = read_uk_firm_public_industry_source(
        _write_source(tmp_path / "ok"), read_uk_firm_public_sector_source(TABLE_1)
    )
    assert source.table_2["education"] == 2500.0
    assert source.table_1["public_corporations"] == 433.0
    assert source.checks["E6"]["holds"] and not source.checks["E7"]["difference"] > 60
    targets = uk_firm_public_industry_class_targets(
        source, read_uk_firm_public_sector_source(TABLE_1)
    )
    assert targets["targets"] == pytest.approx(
        {"O": 1_500_000, "P": 2_500_000, "Q": 1_500_000, "other": 497_000}
    )
    assert math.fsum(targets["memo"].values()) == pytest.approx(5_997_000)


def _rows_with(**change):
    rows = [
        [t, c, s, "Mar 2025", {**SYNTHETIC_TABLE_2, **SYNTHETIC_TABLE_1}[c]]
        for (t, c), s in UK_FIRM_PUBLIC_INDUSTRY_SERIES.items()
    ]
    rows[-1][4] = SYNTHETIC_TABLE_1["total_public_sector"]
    for index, field, value in change.get("edits", []):
        rows[index][field] = value
    return [tuple(r) for r in rows]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rows": _rows_with()[:-1]}, "14 expected"),
        ({"header": "table,column,series,period,headcount_thousand"}, "columns"),
        ({"rows": list(reversed(_rows_with()))}, "14 expected"),
        ({"rows": _rows_with(edits=[(0, 2, "G7XX")])}, "series"),
        ({"rows": _rows_with(edits=[(4, 3, "Dec 2024")])}, "period"),
        ({"rows": _rows_with(edits=[(4, 4, "[x]")])}, "not a number"),
        ({"rows": _rows_with(edits=[(4, 4, "-1")])}, "non-negative"),
        ({"rows": _rows_with(edits=[(9, 4, "0")])}, "positive"),
        ({"table_1": {"total_public_sector": 6431}}, "E2"),
        ({"table_2": {"other_public_sector": 1600}}, "E3"),
        ({"table_1": {"public_corporations": 600}}, "E4"),
        (
            {
                "table_2": {
                    "education": 3500,
                    "other_public_sector": 0,
                    "construction": 0,
                    "total_public_sector": 6500,
                },
                "table_1": {"public_corporations": 503, "total_public_sector": 6500},
            },
            "E5",
        ),
        (
            {
                "table_2": {"construction": 0, "other_public_sector": 200},
                "table_1": {"public_corporations": 433},
            },
            "E3|E6",
        ),
    ],
)
def test_r4_reader_errors(tmp_path, kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        read_uk_firm_public_industry_source(_write_source(tmp_path / "bad", **kwargs))


def test_r4_reader_e6_alone(tmp_path) -> None:
    # Given E3 and E4, E6 binds only in a narrow window: components 60 below
    # the total (E3 allows 64.3), so O + P + Q = 5,980 < 5,997 (E5 holds),
    # while Construction + Other public sector (390) is below public
    # corporations (433) less the slack (32.15).
    table_2 = {"construction": 30, "other_public_sector": 360, "education": 2980}
    with pytest.raises(ValueError, match="E6"):
        read_uk_firm_public_industry_source(
            _write_source(tmp_path / "e6", table_2=table_2)
        )


def test_r4_reader_table_1_mismatch_raises(tmp_path) -> None:
    directory = _write_source(
        tmp_path / "t1",
        table_1={
            "central_government": 4021,
            "general_government": 5998,
            "total_public_sector": 6431,
        },
        table_2={"other_public_sector": 901, "total_public_sector": 6431},
    )
    with pytest.raises(ValueError, match="differs from the Table 1 source"):
        read_uk_firm_public_industry_source(
            directory, read_uk_firm_public_sector_source(TABLE_1)
        )


# --- R5: determinism -------------------------------------------------------------


def test_r5_determinism_and_order_independence() -> None:
    frame, public, industry = _random_case(11)
    a, ra = uk_firm_public_headcount_by_industry_headcounts(frame, public, industry)
    b, rb = uk_firm_public_headcount_by_industry_headcounts(frame, public, industry)
    np.testing.assert_array_equal(a, b)
    assert ra == rb
    shuffled = frame.sample(frac=1.0, random_state=5)
    c, rc = uk_firm_public_headcount_by_industry_headcounts(shuffled, public, industry)
    by_id = dict(zip(frame["source_firm_id"], a, strict=True))
    assert dict(zip(shuffled["source_firm_id"], c, strict=True)) == by_id
    for key in ("E", "m", "g"):
        for cell in ra["cells"]:
            assert math.isclose(
                ra["cells"][cell][key], rc["cells"][cell][key], rel_tol=1e-12
            )


def test_r5_firm_id_is_not_the_tie_order() -> None:
    frame = _frame(HAND)
    flipped = frame.assign(firm_id=frame["firm_id"].to_numpy()[::-1])
    a, _ = _hand()
    b, _ = uk_firm_public_headcount_by_industry_headcounts(
        flipped, HAND_PUBLIC, HAND_INDUSTRY
    )
    np.testing.assert_array_equal(a, b)


# --- R1 and R6: through the real build at test size ------------------------------


class _Paper:
    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "paper formula test double"},
        )


def _config(rules) -> UKFirmGenerationConfig:
    return UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")


# T3's step recipe (section 8), at test size.
RECIPE = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "employment_allowance": True,
    "public_sector_dir": TABLE_1,
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "pay_distribution_dir": FIXTURES / "firm_pay_distribution_2024",
    "bpe_dir": FIXTURES / "firm_bpe_2025",
    "bpe_mid_headcount": True,
    "out_of_frame_no_employees": True,
    "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
    "employment_allowance_takeup_dir": FIXTURES
    / "firm_employment_allowance_takeup_2024_25",
    "consumption_dir": FIXTURES / "firm_supply_use_2024",
    "paybill_anchor_dir": FIXTURES / "firm_paybill_anchor_2024",
    "sut_industry_dir": FIXTURES / "firm_sut_industry_2024",
    "sut_input_ratio": True,
    "legal_status_counts": True,
}


def _build(tmp_path, name, config=None, **kwargs):
    rules = _Paper()
    recipe = {**RECIPE, **kwargs}
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=_config(rules) if config is None else config(rules),
        **recipe,
    )


def test_r1_the_default_never_enters_the_new_code(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    parameter = inspect.signature(build_uk_firm_dataset).parameters[
        "public_headcount_by_industry_dir"
    ]
    assert parameter.default is None
    monkeypatch.setattr(
        firm_build, "rescale_uk_firm_public_headcount_by_industry", refuse
    )
    monkeypatch.setattr(firm_build, "read_uk_firm_public_industry_source", refuse)
    plain = _build(tmp_path, "plain")
    off = _build(tmp_path, "off", public_headcount_by_industry_dir=None)
    for receipt in (plain["receipt"], off["receipt"]):
        assert KEY not in receipt
        assert "public_headcount_by_industry" not in receipt["config"]
        assert "public_sector_by_industry" not in receipt["inputs"]
    pd.testing.assert_frame_equal(plain["table"], off["table"])
    strip = ("output",)
    assert {k: v for k, v in plain["receipt"].items() if k not in strip} == {
        k: v for k, v in off["receipt"].items() if k not in strip
    }


def test_r1_the_flag_needs_public_sector_dir(tmp_path) -> None:
    with pytest.raises(ValueError, match="needs public_sector_dir"):
        _build(
            tmp_path,
            "x",
            public_sector_dir=None,
            public_headcount_by_industry_dir=_write_source(tmp_path / "src"),
        )


def test_r1_another_vintage_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="public_headcount_by_industry_dir"):
        build_uk_firm_dataset(
            processed_dir=PROCESSED,
            attributes_dir=ATTRIBUTES,
            output_dir=tmp_path / "v",
            rules=_Paper(),
            config=_config(None).with_vintage("2023-24"),
            public_headcount_by_industry_dir=_write_source(tmp_path / "src"),
        )


def test_r1_a_bad_source_fails_before_the_generator(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    bad = _write_source(tmp_path / "bad", table_1={"total_public_sector": 6431})
    with pytest.raises(ValueError, match="E2"):
        _build(tmp_path, "b", public_headcount_by_industry_dir=bad)


IDENTICAL = (
    # Before the solve (11).
    "firm_id",
    "firm_weight",
    "base_weight",
    "in_frame",
    "firm_turnover",
    "firm_input_costs",
    "firm_sic_section",
    "firm_sic_division",
    "data_vintage",
    "source_firm_id",
    "source_firm_key",
    # Status-independent post-solve (12).
    "vat_scope",
    "vat_registered",
    "firm_standard_rated_supplies",
    "firm_exempt_supplies",
    "firm_vat_voluntarily_registered",
    "firm_input_vat",
    "ons_region_code",
    "firm_region",
    "firm_in_england",
    "firm_household_sales",
    "firm_intermediate_sales",
    "firm_other_final_sales",
    # Status and status-derived (5).
    "ons_legal_status",
    "firm_legal_form",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_public_sector",
    # Read from code (5).
    "firm_claims_employment_allowance",
    "firm_employment_allowance_rule_claims",
    "firm_is_single_director_company",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
)
LISTED = (
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_paybill",
    "firm_mean_pay",
    "firm_employees_below_secondary_threshold",
    "firm_paybill_below_secondary_threshold",
    "firm_is_sme",
    "firm_rateable_value",
)
#: Receipt keys that may differ (section 9); the new keys are on step only.
RECEIPT_MAY_DIFFER = {
    "output",
    "uk_firm_paybill_fallback_counts",
    "uk_firm_paybill_in_frame",
    "uk_firm_pay_distribution",
    "uk_firm_headcount",
    "uk_firm_paybill_anchor",
    "uk_firm_rateable_value",
    # Pre-build amendment, proposed to the reviewer: rule claimants include
    # public bodies and the take-up reasons overlap, so one overlap count moves.
    "uk_firm_employment_allowance_takeup",
}
HEADCOUNT_MAY_DIFFER = {
    "paybill_vs_bpe_employees_x_ashe_mean",
    "weighted_employees",
    "weighted_ons_employment",
    "bpe_reconciliation",
}


def _max_rel(a, b) -> float:
    if isinstance(a, dict):
        assert set(a) == set(b)
        return max((_max_rel(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((_max_rel(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(b - a) / abs(a) if a else abs(b)
    assert a == b
    return 0.0


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    return ~((a == b).to_numpy() | (a.isna() & b.isna()).to_numpy())


@pytest.fixture(scope="module")
def flag_builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t4a")
    source = _write_source(root / "synthetic_industry")
    return (
        _build(root, "off"),
        _build(root, "on", public_headcount_by_industry_dir=source),
    )


def test_r6_the_receipt_carries_the_record(flag_builds) -> None:
    off, on = flag_builds
    receipt = on["receipt"]
    record = receipt[KEY]
    assert receipt["config"]["public_headcount_by_industry"] is True
    assert list(receipt["inputs"]["public_sector_by_industry"]) == [
        UK_FIRM_PUBLIC_INDUSTRY_FILE
    ]
    assert record["rule"] == "table_2_levels_opq"
    assert record["hook"].startswith("after scale_uk_firm_public_sector_employment")
    assert record["margin_residual"] <= 1e-12
    for c in CLASSES:
        assert abs(record["classes"][c]["residual"]) <= record["classes"][c]["bound"]
    for s in ("5", "6"):
        detail = record["statuses_detail"][s]
        assert abs(detail["pin_residual"]) <= detail["half_largest_row_weight"]
    # The one-factor record is computed on the identical pre-rescale frame.
    assert receipt["uk_firm_public_sector"] == off["receipt"]["uk_firm_public_sector"]


def test_r6_receipt_keys(flag_builds) -> None:
    off, on = flag_builds
    a, b = off["receipt"], on["receipt"]
    new = {KEY}
    assert set(b) - set(a) == new and not set(a) - set(b)
    for key in a:
        if key in RECEIPT_MAY_DIFFER:
            continue
        if key == "config":
            assert {
                k: v for k, v in b[key].items() if k != "public_headcount_by_industry"
            } == a[key]
        elif key == "inputs":
            assert {
                k: v for k, v in b[key].items() if k != "public_sector_by_industry"
            } == a[key]
        else:
            assert a[key] == b[key], key
    for sub in a["uk_firm_headcount"]:
        if sub not in HEADCOUNT_MAY_DIFFER:
            assert a["uk_firm_headcount"][sub] == b["uk_firm_headcount"][sub], sub
    ea_a = copy.deepcopy(a["uk_firm_employment_allowance_takeup"])
    ea_b = copy.deepcopy(b["uk_firm_employment_allowance_takeup"])
    for ea in (ea_a, ea_b):
        ea["rule_claimants_ineligible_weighted"].pop("proxy_nic_over_limit")
    assert ea_a == ea_b
    rv = (a["uk_firm_rateable_value"], b["uk_firm_rateable_value"])
    assert _max_rel(*rv) <= 1e-6
    out_a = {
        k: v
        for k, v in a["output"].items()
        if k not in ("sha256", "weighted_paybill_gbp")
    }
    out_b = {
        k: v
        for k, v in b["output"].items()
        if k not in ("sha256", "weighted_paybill_gbp")
    }
    assert out_a == out_b


def test_r6_the_identical_columns_and_the_column_set(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    assert list(ref.columns) == list(step.columns)
    assert ref.dtypes.equals(step.dtypes)
    assert set(ref.columns) == set(IDENTICAL) | set(LISTED)
    assert len(IDENTICAL) == 33 and len(LISTED) == 9 and len(ref.columns) == 42
    for column in IDENTICAL:
        pd.testing.assert_series_equal(ref[column], step[column], check_exact=True)


def test_r6_the_loci(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    status = ref["ons_legal_status"].to_numpy()
    public_rows = np.isin(status, (5, 6))
    d = {c: _differs(ref, step, c) for c in LISTED}
    moved = d["ons_employment"]
    assert moved.any()
    assert not (moved & ~(public_rows & (ref["ons_employment"].to_numpy() > 1))).any()
    np.testing.assert_array_equal(d["firm_employees"], moved)
    np.testing.assert_array_equal(d["firm_paybill"], moved)
    for column in (
        "firm_employee_size_band",
        "firm_mean_pay",
        "firm_employees_below_secondary_threshold",
        "firm_paybill_below_secondary_threshold",
    ):
        assert not (d[column] & ~moved).any(), column
    for table in (ref, step):
        np.testing.assert_array_equal(
            table["firm_employees"].to_numpy()[public_rows],
            table["ons_employment"].to_numpy()[public_rows],
        )
    held = public_rows & (ref["ons_employment"].to_numpy() == 1)
    assert np.all(step["ons_employment"].to_numpy()[held] == 1)
    crossed = (ref["firm_employees"].to_numpy() < 500) != (
        step["firm_employees"].to_numpy() < 500
    )
    np.testing.assert_array_equal(d["firm_is_sme"], moved & crossed)
    mean_a = ref["firm_mean_pay"].to_numpy(np.float64)
    mean_b = step["firm_mean_pay"].to_numpy(np.float64)
    assert np.all(np.abs(mean_b - mean_a) <= 1e-9 * np.abs(mean_a))
    assert not (d["firm_rateable_value"] & ~ref["firm_in_england"].to_numpy(bool)).any()
    # Rows outside status 5 and 6 differ only in rateable value.
    for column in LISTED:
        if column != "firm_rateable_value":
            assert not (d[column] & ~public_rows).any(), column


def test_r6_both_pins_and_every_class(flag_builds) -> None:
    _, on = flag_builds
    table, record = on["table"], on["receipt"][KEY]
    w = table["firm_weight"].to_numpy(np.float64)
    e = table["ons_employment"].to_numpy(np.float64)
    status = table["ons_legal_status"].to_numpy()
    section = table["firm_sic_section"].astype(str).to_numpy()
    cls = np.where(np.isin(section, ("O", "P", "Q")), section, "other")
    for code, target in ((5, 4_020_000.0), (6, 1_977_000.0)):
        rows = status == code
        total = math.fsum(w[rows] * e[rows])
        assert abs(total - target) <= 0.5 * w[rows].max(), code
        assert total == pytest.approx(
            record["statuses_detail"][str(code)]["weighted_headcount"], rel=1e-12
        )
    targets = {"O": 1_500_000, "P": 2_500_000, "Q": 1_500_000, "other": 497_000}
    for c, target in targets.items():
        rows = np.isin(status, (5, 6)) & (cls == c)
        total = math.fsum(w[rows] * e[rows])
        assert abs(total - target) <= record["classes"][c]["bound"], c
        assert total == pytest.approx(
            record["classes"][c]["weighted_headcount"], rel=1e-12
        )


# --- R8: the extraction tool's standard-library reader ---------------------------


@cache
def _tool():
    name = "extract_uk_firm_public_sector_table"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _col(k: int) -> str:
    out = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        out = chr(65 + r) + out
    return out


def _write_xlsx(path: Path, sheets: dict[str, list[list]], doctype: bool = False):
    """A minimal xlsx: shared strings for text, numbers inline."""

    strings: list[str] = []

    def cell(r: int, k: int, value) -> str:
        ref = f"{_col(k)}{r + 1}"
        if value is None:
            return ""
        if isinstance(value, bool):
            return f'<c r="{ref}" t="b"><v>{int(value)}</v></c>'
        if isinstance(value, (int, float)):
            return f'<c r="{ref}"><v>{value!r}</v></c>'
        strings.append(str(value))
        return f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>'

    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rns = (
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    )
    head = '<?xml version="1.0"?>' + ("<!DOCTYPE x>" if doctype else "")
    sheet_xml = {}
    for n, rows in enumerate(sheets.values(), start=1):
        body = "".join(
            f'<row r="{r + 1}">'
            + "".join(cell(r, k, v) for k, v in enumerate(row))
            + "</row>"
            for r, row in enumerate(rows)
        )
        sheet_xml[f"xl/worksheets/sheet{n}.xml"] = (
            f"{head}<worksheet {ns}><sheetData>{body}</sheetData></worksheet>"
        )
    workbook = (
        f"{head}<workbook {ns} {rns}><sheets>"
        + "".join(
            f'<sheet name="{name}" sheetId="{n}" r:id="rId{n}"/>'
            for n, name in enumerate(sheets, start=1)
        )
        + "</sheets></workbook>"
    )
    rels = (
        '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/'
        'package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{n}" Type="worksheet" Target="worksheets/sheet{n}.xml"/>'
            for n in range(1, len(sheets) + 1)
        )
        + "</Relationships>"
    )
    sst = (
        f"{head}<sst {ns}>"
        + "".join(f"<si><t>{s}</t></si>" for s in strings)
        + "</sst>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as book:
        book.writestr("xl/workbook.xml", workbook)
        book.writestr("xl/_rels/workbook.xml.rels", rels)
        book.writestr("xl/sharedStrings.xml", sst)
        for name, xml in sheet_xml.items():
            book.writestr(name, xml)
    path.write_bytes(buffer.getvalue())
    return path


T2_LABELS = [
    "Construction",
    "HM Forces 3",
    "Police (including civilians) 4",
    "Public administration",
    "Education",
    "National Health Service 5",
    "Other health and social work",
    "Other public sector 6",
    "Total public sector 7",
]
T2_SERIES = ["G7ER", "G7EU", "G7EX", "G7F2", "G7F5", "G7FG", "G7FJ", "G7FM", "G7AU"]
T2_VALUES = [30, 150, 250, 1100, 2500, 1400, 100.5, 899.5, 6430]


def _table_2(labels=T2_LABELS, series=T2_SERIES, values=T2_VALUES, periods=None):
    periods = periods or ["Dec 2024 [r]", "Mar 2025"]
    rows = [
        ["Table 2: Public sector employment by industry; Headcount 1 2"],
        [],
        [None, None, " United Kingdom (thousands), seasonally adjusted"],
        [None, "Public administration, defence, compulsory social security"],
        [None, None, None, None, None, None, "Health and social work"],
        [None, *labels],
        [],
        [None, *series],
    ]
    for p in periods:
        rows.append([p, *values])
    rows += [[], ["Change on quarter", *([1] * 9)], ["Change %", *([0.1] * 9)]]
    rows += [["3. HM Forces excludes locally engaged staff."], ["7. Totals note."]]
    return rows


def _table_1(values=(4020, 1977, 5997, 433, 6430, 500)):
    return [
        ["Table 1: Public sector employment by sector classification; Headcount 1 2 3"],
        [],
        [
            None,
            None,
            None,
            None,
            None,
            None,
            " United Kingdom (thousands), seasonally adjusted",
        ],
        [],
        [None, "General government"],
        [
            None,
            "Central \ngovernment 4",
            "Local\ngovernment 4 ",
            "Total general government",
            "Total public corporations 5",
            "Total \npublic sector",
            "Of which:\nCivil Service 6",
        ],
        [],
        [None, "G6NQ", "G6NT", "G6NW", "G7AR", "G7AU", "G7D6"],
        ["Mar 2025", *values],
        ["Change on quarter", *([1] * 6)],
    ]


def test_r8_the_reader_on_a_small_synthetic_workbook(tmp_path) -> None:
    tool = _tool()
    path = _write_xlsx(
        tmp_path / "w.xlsx",
        {"Index": [["Public sector employment, UK: March 2025"], ["Released"]],
         "Table 2": _table_2(), "Table 1": _table_1()},
    )  # fmt: skip
    sheets = tool.read_xlsx_sheets(path, ("Index", "Table 2", "Table 1"))
    assert sheets["Index"][0][0] == "Public sector employment, UK: March 2025"
    t2 = tool.extract_table_2(sheets["Table 2"])
    assert t2["education"] == 2500 and isinstance(t2["education"], int)
    assert t2["other_health_and_social_work"] == 100.5
    t1 = tool.extract_table_1(sheets["Table 1"])
    assert t1 == {
        "central_government": 4020,
        "local_government": 1977,
        "general_government": 5997,
        "public_corporations": 433,
        "total_public_sector": 6430,
    }
    checks = tool.industry_checks(t2, t1)
    assert all(checks[k]["holds"] for k in ("E1", "E2", "E3", "E4", "E5", "E6"))
    rows = tool.industry_rows(t2, t1)
    payload = tool.industry_csv_bytes(rows)
    text = payload.decode()
    assert "table_2,other_health_and_social_work,G7FJ,Mar 2025,100.5" in text
    assert "table_2,education,G7F5,Mar 2025,2500\n" in text
    # The module's reader accepts what the tool writes.
    (tmp_path / "fx").mkdir()
    (tmp_path / "fx" / UK_FIRM_PUBLIC_INDUSTRY_FILE).write_bytes(payload)
    source = read_uk_firm_public_industry_source(tmp_path / "fx")
    assert source.table_2["other_health_and_social_work"] == 100.5


def test_r8_reader_refuses_a_doctype(tmp_path) -> None:
    path = _write_xlsx(tmp_path / "d.xlsx", {"Index": [["x"]]}, doctype=True)
    with pytest.raises(ValueError, match="DOCTYPE"):
        _tool().read_xlsx_sheets(path, ("Index",))


def test_r8_reader_refuses_traversal_names_and_large_members(tmp_path) -> None:
    tool = _tool()
    path = _write_xlsx(tmp_path / "t.xlsx", {"Index": [["x"]]})
    with zipfile.ZipFile(path, "a") as book:
        book.writestr("../evil.xml", "<x/>")
    with pytest.raises(ValueError, match="member name"):
        tool.read_xlsx_sheets(path, ("Index",))
    big = _write_xlsx(tmp_path / "b.xlsx", {"Index": [["x"]]})
    with zipfile.ZipFile(big, "a", compression=zipfile.ZIP_DEFLATED) as book:
        book.writestr("xl/media/pad.bin", b"0" * (tool.MAX_MEMBER_BYTES + 1))
    with pytest.raises(ValueError, match="uncompressed in all"):
        tool.read_xlsx_sheets(big, ("Index",))


def test_r8_the_workbook_pin(tmp_path) -> None:
    path = _write_xlsx(tmp_path / "p.xlsx", {"Index": [["x"]]})
    with pytest.raises(ValueError, match="pinned workbook"):
        _tool().check_workbook(path)


def test_r8_label_markers() -> None:
    label = _tool()._label
    assert label("HM Forces 3") == "HM Forces"
    assert label("Total \npublic sector 7") == "Total public sector"
    assert label("Police [note 4]") == "Police"
    assert label("Construction") == "Construction"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "series": [*T2_SERIES, "G7ER"],
                "labels": [*T2_LABELS, "Construction"],
                "values": [*T2_VALUES, 1],
            },
            "found 2x",
        ),
        ({"labels": ["Building", *T2_LABELS[1:]]}, "sits under"),
        ({"labels": [*T2_LABELS[:4], "Total education", *T2_LABELS[5:]]}, "sits under"),
        ({"periods": ["Mar 2025", "Mar 2025 [r]"]}, "found 2x"),
        ({"periods": ["Dec 2024"]}, "found 0x"),
        ({"values": [*T2_VALUES[:4], "[x]", *T2_VALUES[5:]]}, "expected a number"),
        ({"values": [*T2_VALUES[:4], True, *T2_VALUES[5:]]}, "expected a number"),
        ({"values": [*T2_VALUES[:4], -1, *T2_VALUES[5:]]}, "non-negative"),
    ],
)
def test_r8_table_2_stops(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        _tool().extract_table_2(_table_2(**kwargs))


def test_r8_the_period_must_precede_the_change_rows() -> None:
    rows = _table_2(periods=["Dec 2024"])
    rows.append(["Mar 2025", *T2_VALUES])  # below "Change on quarter"
    with pytest.raises(ValueError, match="below the first change row"):
        _tool().extract_table_2(rows)


@pytest.mark.parametrize(
    ("t2", "t1", "failed"),
    [
        ({}, {"central_government": 4021}, "E1"),
        ({}, {"total_public_sector": 6431}, "E2"),
        ({"other_public_sector": 1600}, {}, "E3"),
        ({}, {"public_corporations": 600}, "E4"),
        ({"education": 4000}, {}, "E5"),
        ({"construction": 0, "other_public_sector": 300, "education": 3130}, {}, "E6"),
    ],
)
def test_r8_checks(t2, t1, failed) -> None:
    tool = _tool()
    table_2 = (
        dict(zip([c for c, _, _ in tool.TABLE_2_SERIES], T2_VALUES, strict=True)) | t2
    )
    table_1 = {**SYNTHETIC_TABLE_1, **t1}
    checks = tool.industry_checks(table_2, table_1)
    assert not checks[failed]["holds"]


def test_r8_the_industry_path_imports_only_the_standard_library() -> None:
    import ast

    tree = ast.parse(TOOL.read_text())
    start = next(
        n.lineno
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(target, "id", "") == "INDUSTRY_OUT" for target in n.targets)
    )
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.lineno >= start:
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
            )
            modules.update(n.split(".")[0] for n in names)
    assert modules <= set(sys.stdlib_module_names), modules
    top = {
        (a.name if isinstance(n, ast.Import) else n.module).split(".")[0]
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    }
    assert top <= set(sys.stdlib_module_names) | {"__future__"}, top


# --- Pre-build review fixes (Opus, standing in for Fable, 9 Dec) -------------------

REPORT_TOOL = (
    PATHS.repository / "tools" / "report_uk_firm_public_headcount_by_industry.py"
)


@cache
def _report():
    name = "report_uk_firm_public_headcount_by_industry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPORT_TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_workbook(path: Path, extra_note: str | None = None) -> Path:
    t2 = _table_2()
    if extra_note:
        t2.append([extra_note])
    return _write_xlsx(
        path,
        {
            "Index": [["Public sector employment, UK: March 2025"], ["Released"]],
            "Reclassification notes": [["Major reclassifications"], ["FE colleges"]],
            "Table 1": _table_1(),
            "Table 2": t2,
        },
    )


def test_fix1_extraction_exits_2_on_any_error(tmp_path, monkeypatch, capsys) -> None:
    tool = _tool()
    bad = tmp_path / "not_a_zip.xlsx"
    bad.write_bytes(b"not a zip")
    monkeypatch.setattr(tool, "check_workbook", lambda xlsx: xlsx.read_bytes())
    out = tmp_path / "out"
    code = tool.industry_main(
        [
            "--industry",
            "--xlsx",
            str(bad),
            "--out",
            str(out),
            "--access-date",
            "2026-12-08",
        ]
    )
    assert code == 2
    assert "STOP S2" in capsys.readouterr().err
    assert not out.exists() or not any(out.iterdir())


def test_fix3_notes_filter_is_exact(tmp_path, monkeypatch) -> None:
    tool = _tool()
    path = _synthetic_workbook(tmp_path / "w.xlsx", extra_note="34. not a note")
    monkeypatch.setattr(tool, "check_workbook", lambda xlsx: xlsx.read_bytes())
    extracted = tool.extract_industry(path)
    assert set(extracted["table_2_notes"]) == {"3", "7"}
    assert "34" not in extracted["table_2_notes"]


def test_fix3_end_to_end_on_a_synthetic_workbook(tmp_path, monkeypatch) -> None:
    tool = _tool()
    path = _synthetic_workbook(tmp_path / "w.xlsx")
    monkeypatch.setattr(tool, "check_workbook", lambda xlsx: xlsx.read_bytes())
    out = tmp_path / "fx"
    code = tool.industry_main(
        [
            "--industry",
            "--xlsx",
            str(path),
            "--out",
            str(out),
            "--access-date",
            "2026-12-08",
        ]
    )
    assert code == 0
    source = read_uk_firm_public_industry_source(out)
    assert source.table_2["education"] == 2500.0
    provenance = json.loads(
        (out / (UK_FIRM_PUBLIC_INDUSTRY_FILE + ".provenance.json")).read_text()
    )
    assert provenance["files"][UK_FIRM_PUBLIC_INDUSTRY_FILE]["rows"] == 14
    assert (
        provenance["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("mode", ["builds", "expect"])
def test_fix2_report_tool_exits_2_on_any_error(
    tmp_path, monkeypatch, capsys, mode
) -> None:
    report = _report()

    def boom(args):
        raise KeyError("x")

    monkeypatch.setattr(report, f"run_{mode}", boom)
    if mode == "builds":
        argv = ["--builds", str(tmp_path), "--t3-results", str(tmp_path / "r.json")]
    else:
        argv = ["--expect", "--out", str(tmp_path / "out")]
    assert report.main(argv) == 2
    err = capsys.readouterr().err
    assert f"stop (error): KeyError at {mode}" in err
    assert not (tmp_path / "out" / "expected.json").exists()


def test_fix4a_the_rti_pin_is_checked(tmp_path, monkeypatch) -> None:
    report = _report()
    rti = tmp_path / "rti"
    rti.mkdir()
    for f in report.RTI_DIR.iterdir():
        (rti / f.name).write_bytes(f.read_bytes())
    target = rti / "paye_rti_section.csv"
    data = bytearray(target.read_bytes())
    data[-2] = ord("9") if data[-2] != ord("9") else ord("8")
    target.write_bytes(bytes(data))
    monkeypatch.setattr(report, "RTI_DIR", rti)
    with pytest.raises(ValueError, match="S5: RTI fixture differs"):
        report.read_sources(_write_source(tmp_path / "src"))


def test_fix4b_a_missing_t_line_input_is_a_stop() -> None:
    report = _report()
    f = {
        "NNDR gross / NNDR3 gross": None,
        "NNDR gross / NNDR3 gross, ref": 1.029,
        "focus": {
            b: {"P": {"employees_over_rti": 1.2}, "Q": {"public_employees": 1e5}}
            for b in ("ref", "step")
        },
    }
    assert report.t_line_inputs_missing(f) == ["NNDR gross / NNDR3 gross"]
    f["NNDR gross / NNDR3 gross"] = 1.029
    assert report.t_line_inputs_missing(f) == []
    f["focus"]["step"]["Q"]["public_employees"] = float("nan")
    assert report.t_line_inputs_missing(f) == ["step Q public_employees"]


def test_fix5_a_p_failure_prints_no_figures() -> None:
    report = _report()
    out = {
        "commit": "c",
        "status": "not run",
        "R7": {"holds": True},
        "stops": [],
        "P": {42: {"P7": {"holds": False, "detail": ["uk_firm_paybill_anchor"]}}},
        "T": {42: {"passes": True}},
        "figures": {42: {"x": 1}},
        "ranges": [{"in_range": True}],
        "records": {42: {}},
        "taxes": {42: {}},
        "unexpected": ["a figure-based item"],
        "p5_unexpected": ["seed 42: NIC gap"],
    }
    report.strip_figures(out, {"unexpected": ["stage 0 item"]})
    text = report.render(out)
    for heading in ("## Class T", "## Ranges", "## Figures", "## The record"):
        assert heading not in text
    assert "uk_firm_paybill_anchor" in text
    assert "stage 0 item" in text and "seed 42: NIC gap" in text
    assert "a figure-based item" not in text


def test_recommendation_a_p10_reads_keys_and_ties_class_targets(tmp_path) -> None:
    report = _report()
    directory = _write_source(tmp_path / "p10")
    csv = directory / UK_FIRM_PUBLIC_INDUSTRY_FILE
    targets = {"O": 1.0, "P": 2.0, "Q": 3.0, "other": 4.0}
    provenance = {
        "source": {
            "sha256": report.WORKBOOK_SHA256,
            "size_bytes": report.WORKBOOK_BYTES,
        },
        "files": {
            UK_FIRM_PUBLIC_INDUSTRY_FILE: {
                "sha256": hashlib.sha256(csv.read_bytes()).hexdigest()
            }
        },
        "class_targets": targets,
    }
    path = directory / (UK_FIRM_PUBLIC_INDUSTRY_FILE + ".provenance.json")
    path.write_text(json.dumps(provenance))
    assert report.p10(directory, {"class_targets": targets})["holds"]
    assert not report.p10(directory, {"class_targets": {**targets, "O": 1.5}})["holds"]
    # A sha named only as text elsewhere does not count.
    provenance["source"] = {"note": report.WORKBOOK_SHA256, "size_bytes": 1}
    path.write_text(json.dumps(provenance))
    assert not report.p10(directory)["holds"]
