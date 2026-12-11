"""Public sector coverage of the UK firm frame (tier 2 step T4): a read-only check.

Conditions R1-R6 of the T4 pre-registration (notes folder,
``tier2-T4-public-sector-preregistration.md``; Opus, standing in for Fable).
R7 is checked by the tool. No build of any size is made or read: the tool is
run only on synthetic files written into ``tmp_path``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import firm_public_sector_coverage as coverage
from tools import report_uk_firm_public_sector_coverage as tool

SRC = Path(coverage.__file__).resolve().parent
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "uk"
BANDS = ("0-4", "5-9", "10-19", "20-49", "50-99", "100-249", "250+")
PAY = 30_000.0  # pay per head of every hand row but 9 and 11
PAY_ROW = {9: 40_000.0, 11: 40_000.0}  # so a paybill/employees swap shows
NIC_PER_HEAD = 0.138 * (PAY - 9_100)  # 2,884.2: no row is below the threshold
NIC_PER_HEAD_40K = 0.138 * (40_000.0 - 9_100)  # 4,264.2 (rows 9 and 11)

# --- R2: the hand table ------------------------------------------------------------
#
# id: (section, in_frame, weight, status ref, status step, ons_employment ref,
#      ons_employment step, firm_employees ref, firm_employees step, claims EA)
# Paybill = pay x firm_employees (pay 30,000, but 40,000 on rows 9 and 11);
# public body = status 4-6; statuses 1-3
# carry one assumed proprietor (firm_employees = ons_employment - 1).
#   C1a in frame: 1 (5), 2 (6), 10 (5); C1a out of frame: 8 (5, one employee);
#   C1b: 3 (5 -> 6); C2: 4 (1 -> 5), 13 (7 -> 5); C3: 5 (6 -> 7);
#   C4: 6, 7 (in-frame status 4), 9 (status 7 at 250+), 11, 12 (out of frame), 14.
#   Final bands on step: 3 (280) and 9 (400) 250-499; 4 (600) 500-999;
#   7 (1,200) 1000-4999; 10 (6,000) 5000+.
HAND = {
    1: ("O", True, 2.0, 5, 5, 100, 60, 100, 60, False),
    2: ("O", True, 1.0, 6, 6, 200, 150, 200, 150, False),
    3: ("P", True, 1.0, 5, 6, 300, 280, 300, 280, False),
    4: ("P", True, 3.0, 1, 5, 40, 600, 39, 600, False),
    5: ("Q", True, 1.0, 6, 7, 50, 50, 50, 50, False),
    6: ("G", True, 4.0, 2, 2, 10, 10, 9, 9, False),
    7: ("G", True, 1.0, 4, 4, 1200, 1200, 1200, 1200, False),
    8: ("O", False, 2.0, 5, 5, 1, 1, 1, 1, False),
    9: ("P", True, 1.0, 7, 7, 400, 400, 400, 400, False),
    10: ("P", True, 1.0, 5, 5, 3000, 6000, 3000, 6000, False),
    11: ("P", True, 2.0, 3, 3, 20, 20, 19, 19, False),
    12: ("O", False, 1.0, 1, 1, 0, 0, 0, 0, False),
    13: ("Q", True, 1.0, 7, 5, 30, 100, 30, 100, False),
    14: ("G", True, 2.0, 1, 1, 5, 5, 4, 4, True),
}
FACTORS = {"ref": {5: 10.0, 6: 8.0}, "step": {5: 5.0, 6: 6.0}}  # rho 0.5, 0.75
HAND_PINS = {5: 8_000.0, 6: 500.0}
# RTI stub: one row per section of the hand table (R4 makes a frame section
# without an RTI row an error, so the stub covers O, P, Q and G).
RTI = {
    "O": (1_000.0, 40e6),
    "P": (2_000.0, 50e6),
    "Q": (20_000.0, 600e6),
    "G": (500.0, 15e6),
}
RTI_QUIET = {**RTI, "P": (100_000.0, 3e9)}  # the triggers do not fire


def _w(i):
    return HAND[i][2]


def _fe(build, i):
    return HAND[i][7] if build == "ref" else HAND[i][8]


def _pay(i):
    return PAY_ROW.get(i, PAY)


def _sum(build, ids):
    """Hand sum of weight x firm_employees over ``ids``."""

    return sum(_w(i) * _fe(build, i) for i in ids)


def _paybill(build, ids):
    """Hand sum of weight x firm_employees x the row's pay over ``ids``."""

    return sum(_w(i) * _fe(build, i) * _pay(i) for i in ids)


def _nic(build, i):
    before = 0.138 * (_pay(i) - 9_100) * _fe(build, i)
    return before - (min(5_000.0, before) if HAND[i][9] else 0.0)


def _levy(build, i):
    return max(0.005 * _pay(i) * _fe(build, i) - 15_000.0, 0.0)


def _hand_tables(overrides=None, statuses=None):
    """The hand pair. ``overrides`` maps (build, id) to (ons_employment,
    firm_employees); ``statuses`` maps (build, id) to a status."""

    overrides = overrides or {}
    statuses = statuses or {}
    out = {}
    for build in ("ref", "step"):
        rows = []
        for i, spec in HAND.items():
            section, frame, w, sr, ss, oer, oes, fer, fes, ea = spec
            status, oe, fe = (sr, oer, fer) if build == "ref" else (ss, oes, fes)
            oe, fe = overrides.get((build, i), (oe, fe))
            status = statuses.get((build, i), status)
            rows.append(
                {
                    "firm_id": 1000 + i,
                    "firm_weight": w,
                    "in_frame": frame,
                    "ons_legal_status": status,
                    "firm_sic_section": section,
                    "firm_employees": fe,
                    "ons_employment": oe,
                    "firm_paybill": _pay(i) * fe,
                    "firm_is_public_body": status in (4, 5, 6),
                    "firm_claims_employment_allowance": ea,
                }
            )
        table = pd.DataFrame(rows)
        table["firm_id"] = table["firm_id"].astype(np.int64)
        table["ons_legal_status"] = table["ons_legal_status"].astype(np.int64)
        table["firm_employees"] = table["firm_employees"].astype(np.int64)
        table["ons_employment"] = table["ons_employment"].astype(np.int64)
        out[build] = table
    return out["ref"], out["step"]


def _table12():
    rows = []
    for s in range(1, 8):
        for band in BANDS:
            n = {4: 5, 5: 2, 6: 1, 7: 4}.get(s, 10) if band == "250+" else 10
            rows.append(
                {
                    "industry_group": "01-99",
                    "legal_status": s,
                    "employment_band": band,
                    "enterprises": float(n),
                }
            )
    return pd.DataFrame(rows)


def _record(top=None, mid=None):
    top = top or {1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 3.0, 6: 0.5, 7: 1.0}
    mid = mid or {k: 1.0 for k in range(1, 8)}
    return {
        "cells": [
            {
                "employment_band": "250+",
                "statuses": {str(k): {"after": v} for k, v in top.items()},
            },
            {
                "employment_band": "50-99",
                "statuses": {str(k): {"after": v} for k, v in mid.items()},
            },
        ]
    }


def _receipt(table, factors, record=None):
    w = table["firm_weight"].to_numpy(float)
    oe = table["ons_employment"].to_numpy(float)
    s = table["ons_legal_status"].to_numpy()
    sectors = {}
    for name, code in (("central_government", 5), ("local_government", 6)):
        rows = s == code
        sectors[name] = {
            "ons_legal_status": code,
            "scale_factor": factors[code],
            "rows": int(rows.sum()),
            "weight": float(w[rows].sum()),
            "weighted_employment_before": float((w * oe)[rows].sum()) / factors[code],
            "weighted_employment_after": float((w * oe)[rows].sum()),
            "largest_headcount_before": int(oe[rows].max() // factors[code]),
            "largest_headcount_after": int(oe[rows].max()),
        }
    receipt = {"uk_firm_public_sector": {"sectors": sectors}}
    if record is not None:
        receipt["uk_firm_legal_status_counts"] = record
    return receipt


def _rti(stub):
    return pd.DataFrame(
        [
            {"sic_section": k, "payrolled_employees": e, "aggregate_pay_gbp": p}
            for k, (e, p) in stub.items()
        ]
    )


def _hand_result(stub=RTI, overrides=None, statuses=None):
    """The module on the hand pair, or on a variant of it (receipts are built
    from the variant's own tables)."""

    ref, step = _hand_tables(overrides, statuses)
    return coverage.uk_firm_public_sector_coverage(
        ref,
        step,
        _receipt(ref, FACTORS["ref"]),
        _receipt(step, FACTORS["step"], _record()),
        _rti(stub),
        _table12(),
        HAND_PINS,
    )


def close(a, b, rel=1e-6):
    return a == pytest.approx(b, rel=rel, abs=1e-6)


# Group memberships by hand.
STEP_GROUPS = {
    "private": (6, 7, 11, 14),
    "public": (1, 2, 3, 4, 10, 13),
    "non_profit": (5, 9),
    "out_of_frame": (8, 12),
}
REF_GROUPS = {
    "private": (4, 6, 7, 11, 14),
    "public": (1, 2, 3, 5, 10),
    "non_profit": (9, 13),
    "out_of_frame": (8, 12),
}
STEP_PUBLIC_BODIES = (1, 2, 3, 4, 7, 8, 10, 13)
REF_PUBLIC_BODIES = (1, 2, 3, 5, 7, 8, 10)


def test_r2_four_way_split_and_public_bodies() -> None:
    result = _hand_result()
    for build, groups, bodies in (
        ("step", STEP_GROUPS, STEP_PUBLIC_BODIES),
        ("ref", REF_GROUPS, REF_PUBLIC_BODIES),
    ):
        fig = result["split"][build]["figures"]
        for group, ids in groups.items():
            assert fig[group]["employees"] == _sum(build, ids)
            assert fig[group]["paybill"] == _paybill(build, ids)
            assert fig[group]["firms"] == sum(_w(i) for i in ids)
            assert fig[group]["rows"] == len(ids)
            assert close(fig[group]["nic"], sum(_w(i) * _nic(build, i) for i in ids))
            assert close(fig[group]["levy"], sum(_w(i) * _levy(build, i) for i in ids))
        assert fig["public_bodies"]["employees"] == _sum(build, bodies)
        assert fig["in_frame_4"]["employees"] == _sum(build, (7,))
        assert fig["out_of_frame_4_6"]["employees"] == _sum(build, (8,))
        assert fig["out_of_frame_5_6"]["employees"] == 2.0
        assert fig["public_bodies"]["employment_allowance"] == 0.0
        assert close(fig["all"]["employment_allowance"], 2 * 5_000.0)
        for k in fig["all"]:
            assert close(fig["public_bodies_by_status"][k], fig["public_bodies"][k])
    step = result["split"]["step"]["figures"]
    assert step["public"]["employees"] == 8_450.0  # 120+150+280+1,800+6,000+100
    assert step["public_5"]["employees"] == 120 + 1_800 + 6_000 + 100
    assert step["public_6"]["employees"] == 150 + 280
    assert step["all"]["employees"] == 10_184.0
    mean = result["split"]["step"]["mean_pay"]
    for name in ("public", "public_5", "public_6", "in_frame_4", "public_bodies"):
        assert close(mean[name], PAY)
    assert close(mean["non_profit"], (50 * PAY + 400 * 40_000) / 450)
    assert close(
        mean["private"],
        _paybill("step", STEP_GROUPS["private"]) / _sum("step", STEP_GROUPS["private"]),
    )
    assert close(mean["excluding_public_bodies"], (94 * PAY + 438 * 40_000) / 532)
    assert close(mean["all"], _paybill("step", HAND) / 10_184)
    shares = result["split"]["step"]["shares"]
    nic_bodies = sum(_w(i) * _nic("step", i) for i in STEP_PUBLIC_BODIES)
    nic_all = sum(_w(i) * _nic("step", i) for i in HAND)
    assert close(shares["public_bodies_nic"], nic_bodies / nic_all)
    official = result["split"]["step"]["against_official"]
    assert close(official["public_bodies nic / official"], nic_bodies / 116.07e9)


def test_r2_section_table_and_ratios() -> None:
    result = _hand_result()
    by = result["sections"]["step"]["by_section"]
    assert sorted(by) == ["G", "O", "P", "Q"]
    assert by["P"]["public"]["employees"] == 280 + 1_800 + 6_000
    assert by["P"]["non_profit"]["employees"] == 400
    assert by["P"]["private"]["employees"] == 38
    assert by["O"]["out_of_frame"]["employees"] == 2
    assert close(by["P"]["private_non_profit_over_rti"], 438 / 2_000)
    focus = result["sections"]["step"]["focus"]
    # P on step: 280 + 1,800 + 400 + 6,000 + 38 = 8,518 employees.
    assert focus["P"]["frame_employees"] == 8_518
    p_paybill = 8_080 * PAY + 438 * 40_000  # rows 9 and 11 at 40,000
    assert close(focus["P"]["frame_paybill"], p_paybill)
    assert close(focus["P"]["paybill_over_rti"], p_paybill / 50e6)
    assert close(focus["P"]["employees_over_rti"], 8_518 / 2_000)
    assert close(focus["P"]["pay_per_head_over_rti"], p_paybill / 8_518 / 25_000)
    assert close(focus["Q"]["paybill_over_rti"], 150 * PAY / 600e6)
    assert close(focus["O"]["paybill_over_rti"], 272 * PAY / 40e6)
    assert focus["O+P+Q"]["frame_employees"] == 272 + 8_518 + 150
    assert focus["O+P+Q"]["rti_employees"] == 23_000
    ref_focus = result["sections"]["ref"]["focus"]
    assert close(ref_focus["O"]["paybill_over_rti"], 402 * PAY / 40e6)
    assert close(
        ref_focus["P"]["paybill_over_rti"], (3_417 * PAY + 438 * 40_000) / 50e6
    )


def test_r2_double_count_and_placement() -> None:
    result = _hand_result()
    focus = result["sections"]["step"]["focus"]
    # O+P+Q private and non-profit on step: 11 (38), 5 (50), 9 (400).
    assert close(focus["O+P+Q"]["private_non_profit_over_frame"], 488 / 8_940)
    assert close(focus["P"]["private_non_profit_over_rti"], 438 / 2_000)
    assert close(focus["Q"]["public_over_rti"], 100 / 20_000)
    assert close(focus["O"]["private_non_profit_over_frame"], 0.0)
    step, ref = result["placement"]["step"], result["placement"]["ref"]
    assert step["public_employees"] == 8_450
    assert close(step["O"], 270 / 8_450)
    assert close(step["P"], 8_080 / 8_450)
    assert close(step["Q"], 100 / 8_450)
    assert step["other"] == 0.0
    assert ref["public_employees"] == 3_750
    assert close(ref["O"], 400 / 3_750)
    assert close(ref["P"], 3_300 / 3_750)
    assert close(result["placement"]["change"]["O"], 270 / 8_450 - 400 / 3_750)


def test_r2_top_band_final_and_draw_time() -> None:
    result = _hand_result()
    top = result["top_band"]["step"]
    cells = top["cells"]
    assert cells["5"]["250+"]["firms"] == 4.0  # rows 4 (w3) and 10 (w1)
    assert cells["5"]["500-999"]["employees"] == 1_800
    assert cells["5"]["1000+"]["employees"] == 6_000
    assert cells["5"]["5000+"]["rows"] == 1
    assert cells["5"]["1000-4999"]["rows"] == 0
    assert cells["6"]["250-499"]["employees"] == 280
    assert cells["7"]["250-499"]["employees"] == 400
    assert cells["4"]["1000-4999"]["employees"] == 1_200
    assert cells["4"]["5000+"]["rows"] == 0
    assert cells["5-6"]["250+"]["employees"] == 8_080
    assert close(cells["5"]["250+"]["paybill"], 7_800 * PAY)
    assert close(cells["5"]["250+"]["levy"], 3 * 75_000 + 885_000)
    assert top["final_count_over_table12"] == {"4": 0.2, "5": 2.0, "6": 1.0, "7": 0.25}
    assert top["draw_time_firms"] == {"4": 1.0, "5": 3.0, "6": 0.5, "7": 1.0}
    assert top["draw_time_count_over_table12"]["5"] == 1.5
    assert close(top["B1 statuses 5-6 employees at 250+ / pins"], 8_080 / 8_500)
    assert close(top["B2 statuses 5-6 employees at 1000+ / pins"], 6_000 / 8_500)
    assert top["B3 status 7 employees at 250+"] == 400
    assert "draw_time_firms" not in result["top_band"]["ref"]
    assert result["top_band"]["ref"]["cells"]["5"]["250+"]["firms"] == 2.0  # 3, 10


def test_r2_status_band_tie_as_t3() -> None:
    ties = _hand_result()["t3_ties"]
    assert [ties[f"status {s} in frame"] for s in range(1, 8)] == [
        2.0,
        4.0,
        2.0,
        1.0,
        7.0,
        2.0,
        2.0,
    ]
    sb = ties["status x band / Table 12"]
    step = sb["step"]
    assert step["1-4"]["10-19"] == 4 / 40
    assert step["1-4"]["250+"] == 1 / 35
    assert step["1-4"]["5-9"] == 2 / 40
    assert step["5"]["50-99"] == 2 / 10
    assert step["5"]["100-249"] == 1 / 10
    assert step["5"]["250+"] == 4 / 2
    assert step["6"]["250+"] == 1 / 1
    assert step["7"]["250+"] == 1 / 4
    assert step["7"]["0-4"] == 0.0
    draw = sb["step, draw-time (record)"]
    assert draw["1-4"]["250+"] == 1 / 35
    assert draw["1-4"]["50-99"] == 4 / 40
    assert draw["5"]["250+"] == 3 / 2
    assert sb["ref"]["5"]["250+"] == 2 / 2  # rows 3 (300) and 10 (3,000)
    assert ties["public factors, ref"] == {"5": 10.0, "6": 8.0}
    assert ties["central government factor"] == 5.0
    assert close(
        ties["taxes by section"]["step"]["P"]["firm_employer_ni"],
        NIC_PER_HEAD * 8_080 + NIC_PER_HEAD_40K * 438,
    )
    payers = ties["levy payers"]["step"]
    assert payers["payers"] == 1 + 1 + 3 + 1 + 1 + 1  # rows 2, 3, 4, 7, 9, 10
    assert (
        payers["paybill_of_payers"]
        == PAY * (150 + 280 + 1_800 + 1_200 + 6_000) + 40_000 * 400
    )


def test_r2_class_decomposition() -> None:
    result = _hand_result()
    dec = result["classes"]
    ref, step = _hand_tables()
    labels = coverage.row_classes(
        ref["ons_legal_status"].to_numpy(), step["ons_legal_status"].to_numpy()
    )
    assert list(labels) == [
        "C1a",
        "C1a",
        "C1b",
        "C2",
        "C3",
        "C4",
        "C4",
        "C1a",
        "C4",
        "C1a",
        "C4",
        "C4",
        "C2",
        "C4",
    ]
    nat = dec["national"]
    assert nat["classes"]["C2"]["both"]["step"]["employees"] == 1_900
    assert nat["classes"]["C2"]["both"]["ref"]["employees"] == 147
    assert nat["classes"]["C2"]["out_of_frame"]["step"]["rows"] == 0
    assert nat["classes"]["C1a"]["out_of_frame"]["step"]["employees"] == 2
    assert nat["classes"]["C1a"]["in_frame"]["change"]["employees"] == (
        120 + 150 + 6_000 - 200 - 200 - 3_000
    )
    assert nat["classes"]["C3"]["both"]["step"]["employees"] == 50
    assert nat["classes"]["C4"]["both"]["change"]["employees"] == 0
    assert nat["change"]["employees"] == 10_184 - 5_581
    o = dec["O"]
    assert o["classes"]["C1a"]["both"]["change"]["employees"] == 120 + 150 - 200 - 200
    assert close(o["change"]["nic"], NIC_PER_HEAD * (272 - 402))
    p = dec["P"]
    assert p["classes"]["C1b"]["both"]["change"]["employees"] == -20
    assert p["classes"]["C2"]["both"]["step"]["employees"] == 1_800
    assert dec["Q"]["classes"]["C3"]["in_frame"]["ref"]["employees"] == 50


def test_r2_factor_test_and_predictions() -> None:
    result = _hand_result()
    ft = result["factor_test"]
    # Status 5, in-frame C1a rows 1 and 10: (120 + 6,000) / (200 + 3,000).
    assert ft[5]["ratio"] == 6_120 / 3_200
    assert ft[5]["bounds"] == (0.97 * 0.5, 1.03 * 0.5)
    assert ft[5]["holds"] is False
    assert ft[6]["ratio"] == 0.75 and ft[6]["holds"] is True
    pred = result["predictions"]
    assert pred["1"]["holds"] is False and pred["1"]["unexpected"] is True
    # O's NIC change sits wholly on rows 1 and 2 (C1a).
    assert close(pred["2"]["value"], 1.0)
    assert pred["2"]["holds"] is True and pred["2"]["unexpected"] is False
    assert pred["3"]["value"] == {"ref": 400, "step": 270}
    assert pred["3"]["holds"] is True
    assert close(pred["4"]["value"]["P share of C2 step employees"], 1_800 / 1_900)
    assert pred["4"]["value"]["rise by section"] == {
        "G": 0.0,
        "O": -130.0,
        "P": 4_780.0,
        "Q": 50.0,
    }
    assert pred["4"]["holds"] is True
    five = pred["5"]["value"]
    assert five["C2 step employees"] == 1_900 and five["C2 ref employees"] == 147
    assert five["delta C4"] == 0
    assert five["pin residuals step - ref"] == 8_452 - 3_752
    assert five["-C2(ref) + C3(step) + delta C4 + residuals"] == 4_603
    assert five["identity residual"] == 0
    assert pred["5"]["holds"] is False  # hand sizes are far below 2.2m
    six = pred["6"]["value"]
    c2_ref_nic = NIC_PER_HEAD * (3 * 39 + 30)
    assert close(six["C2 ref NIC"], c2_ref_nic)
    fall = NIC_PER_HEAD * (3 * 39 + 30 - 50)
    assert close(six["NIC fall outside public bodies (ref - step)"], fall)
    # Rows 4 and 13 were not public bodies on ref: the numerator is all of C2.
    assert close(six["C2 ref NIC outside public bodies on ref"], c2_ref_nic)
    assert close(six["C2 ref NIC outside public bodies / fall"], c2_ref_nic / fall)
    assert close(six["memo: all C2 ref NIC / fall"], c2_ref_nic / fall)
    assert pred["6"]["holds"] is False
    assert pred["7"]["holds"] is True
    assert pred["O share falls"]["holds"] is True
    assert pred["P share rises"]["holds"] is True


def test_r2_item_6_numerator_leaves_out_public_bodies_on_ref() -> None:
    # Variant (amendment A4): row 4 is status 4 (a public body) on ref with 40
    # employees, so it is C2 but its ref NIC is not part of the fall outside
    # public bodies; row 5 has 10 employees on step so the fall is positive.
    result = _hand_result(
        overrides={("ref", 4): (40, 40), ("step", 5): (10, 10)},
        statuses={("ref", 4): 4},
    )
    six = result["predictions"]["6"]["value"]
    assert close(six["C2 ref NIC"], NIC_PER_HEAD * (3 * 40 + 30))
    # Outside public bodies on ref, C2 is row 13 alone.
    assert close(six["C2 ref NIC outside public bodies on ref"], NIC_PER_HEAD * 30)
    fall = NIC_PER_HEAD * (30 - 10)
    assert close(six["NIC fall outside public bodies (ref - step)"], fall)
    assert close(six["C2 ref NIC outside public bodies / fall"], 1.5)
    assert close(six["memo: all C2 ref NIC / fall"], 7.5)
    assert result["predictions"]["6"]["holds"] is False  # GBP range: hand sizes


def test_r2_items_2_3_7_and_o_share_can_fail() -> None:
    # Item 2 below 0.50: out-of-frame row 12 (O, C4) gains 1,000 employees on
    # step, so C1's share of O's NIC change is -130 / 870.
    two = _hand_result(overrides={("step", 12): (1_000, 1_000)})["predictions"]["2"]
    assert close(two["value"], -130 / 870)
    assert two["holds"] is False and two["unexpected"] is True
    # Item 3 and O's share: row 1 (O, status 5) grows to 2,000 on step.
    pred = _hand_result(overrides={("step", 1): (2_000, 2_000)})["predictions"]
    assert pred["3"]["value"] == {"ref": 400, "step": 4_150}
    assert pred["3"]["holds"] is False and pred["3"]["unexpected"] is True
    assert close(pred["O share falls"]["value"][0], 400 / 3_750)
    assert close(pred["O share falls"]["value"][1], 4_150 / 12_330)
    assert pred["O share falls"]["holds"] is False
    assert pred["O share falls"]["unexpected"] is True
    # Item 7: C3 (row 5) has 40,000 employees on step, above 30,000.
    seven = _hand_result(overrides={("step", 5): (40_000, 40_000)})["predictions"]
    assert seven["7"]["value"]["C3 step employees"] == 40_000
    assert seven["7"]["holds"] is False


def test_r2_evidence_and_triggers() -> None:
    result = _hand_result()
    ev = result["evidence"]
    assert close(ev["O"]["ref"], 0.3015) and close(ev["O"]["step"], 0.204)
    assert ev["O"]["further"] is True and ev["P"]["further"] is True
    assert ev["O and P further"] is True
    fire = result["triggers"]
    assert fire["PR1"]["fires"] is True
    assert fire["PR2"]["fires"] is True
    quiet = _hand_result(RTI_QUIET)["triggers"]
    assert close(quiet["PR1"]["P paybill / RTI"], (8_080 * PAY + 438 * 40_000) / 3e9)
    assert quiet["PR1"]["fires"] is False
    assert quiet["PR2"]["fires"] is False
    assert coverage.seeds_outcome({42: True, 43: True}) == "yes"
    assert coverage.seeds_outcome({42: False, 43: False}) == "no"
    assert coverage.seeds_outcome({42: True, 43: False}) == "mixed"


def test_r2_t4a_inputs_pins_and_section14() -> None:
    result = _hand_result()
    t4a = result["t4a_inputs"]
    p5 = t4a["by_section_and_status"]["P"]["5"]
    assert p5["rows"] == 2  # rows 4 and 10
    assert p5["pre_rescale_employees"] == 3 * 120 + 1_200  # 600 / 5, 6,000 / 5
    assert p5["post_rescale_employees"] == 3 * 600 + 6_000
    assert p5["largest_headcount"] == 6_000
    assert t4a["Q public rows"] == 1 and t4a["Q public weight"] == 1.0
    pins = result["pins"]["step"]
    # Status 5 on step: 120 + 1,800 + 2 + 6,000 + 100 = 8,022 against 8,000.
    assert pins["detail"]["5"]["weighted ons_employment"] == 8_022
    assert pins["detail"]["5"]["holds"] is False
    assert pins["detail"]["status 4-7 rows with firm_employees != ons_employment"] == 0
    assert result["section14"]["step"] == {
        "out-of-frame rows outside 5-6 with paybill or employees": 0,
        "out-of-frame 5-6 rows with firm_employees != 1": 0,
        "public-body rows with EA above 0": 0,
    }
    split = result["public_split"]["step"]
    assert split["firm_employees"]["public_bodies"] == _sum("step", STEP_PUBLIC_BODIES)
    assert split["public_body_weight"] == sum(_w(i) for i in STEP_PUBLIC_BODIES)


# --- R3: identities ------------------------------------------------------------------


def _assert_identities(result) -> None:
    assert max(result["identities"].values()) <= 1e-9
    for build in ("ref", "step"):
        fig = result["split"][build]["figures"]
        for k in ("firms", "employees", "paybill", "nic", "levy"):
            total = fig["all"][k]
            groups = sum(
                fig[g][k] for g in coverage.UK_FIRM_PUBLIC_SECTOR_COVERAGE_GROUPS
            )
            assert groups == pytest.approx(total, rel=1e-12, abs=1e-9)
            assert fig["public_bodies"][k] + fig["excluding_public_bodies"][
                k
            ] == pytest.approx(total, rel=1e-12, abs=1e-9)
            assert fig["in_frame_4"][k] + fig["public"][k] + fig["out_of_frame_4_6"][
                k
            ] == pytest.approx(fig["public_bodies"][k], rel=1e-12, abs=1e-9)
            by = result["sections"][build]["by_section"]
            assert sum(e["all"][k] for e in by.values()) == pytest.approx(
                total, rel=1e-12, abs=1e-9
            )
        place = result["placement"][build]
        if place["public_employees"] > 0:
            assert sum(place["share_by_section"].values()) == pytest.approx(
                1.0, abs=1e-12
            )
    for entry in result["classes"].values():
        for k in ("employees", "paybill", "nic", "levy"):
            pieces = sum(
                entry["classes"][c][part]["change"][k]
                for c in coverage.UK_FIRM_PUBLIC_SECTOR_COVERAGE_CLASSES
                for part in ("in_frame", "out_of_frame")
            )
            assert pieces == pytest.approx(entry["change"][k], rel=1e-9, abs=1e-6)


def test_r3_identities_on_the_hand_table() -> None:
    result = _hand_result()
    _assert_identities(result)
    # Item 5's identity is one of P6's identities (section 5.4, at 1e-9).
    key = "item 5: national change = -C2(ref) + C3(step) + delta C4 + residuals"
    assert result["identities"][key] == 0.0


def _random_pair(seed: int):
    rng = np.random.default_rng(seed)
    n = 60
    sections = rng.choice(["G", "K", "O", "P", "Q"], n)
    frame = rng.random(n) < 0.8
    weight = rng.uniform(0.5, 5.0, n)
    s_ref = rng.integers(1, 8, n)
    s_ref[:2] = (5, 6)
    s_step = s_ref.copy()
    move = frame & (rng.random(n) < 0.3)
    s_step[move] = rng.integers(1, 8, move.sum())
    s_step[2:4] = (5, 6)
    claims = rng.random(n) < 0.5
    pay = rng.uniform(20_000, 50_000, n)
    tables = []
    for status in (s_ref, s_step):
        oe = rng.integers(0, 3_000, n)
        fe = np.where(np.isin(status, (1, 2, 3)) & (oe > 0), oe - 1, oe)
        tables.append(
            pd.DataFrame(
                {
                    "firm_id": np.arange(n, dtype=np.int64),
                    "firm_weight": weight,
                    "in_frame": frame,
                    "ons_legal_status": status.astype(np.int64),
                    "firm_sic_section": sections,
                    "firm_employees": fe.astype(np.int64),
                    "ons_employment": oe.astype(np.int64),
                    "firm_paybill": fe * pay,
                    "firm_is_public_body": np.isin(status, (4, 5, 6)),
                    "firm_claims_employment_allowance": claims,
                }
            )
        )
    stub = {s: (rng.uniform(1e3, 1e5), rng.uniform(1e7, 1e9)) for s in "GKOPQ"}
    factors = {"ref": {5: 9.0, 6: 11.0}, "step": {5: 4.0, 6: 8.0}}
    return tables, stub, factors


def _run(tables, stub, factors):
    ref, step = tables
    return coverage.uk_firm_public_sector_coverage(
        ref,
        step,
        _receipt(ref, factors["ref"]),
        _receipt(step, factors["step"], _record()),
        _rti(stub),
        _table12(),
        HAND_PINS,
    )


@pytest.mark.parametrize("case", range(25))
def test_r3_identities_on_random_pairs(case) -> None:
    _assert_identities(_run(*_random_pair(case)))


# --- R4: errors --------------------------------------------------------------------


def _expect_error(match, ref=None, step=None, stub=RTI, r_receipt=None, s_receipt=None):
    base_ref, base_step = _hand_tables()
    ref = base_ref if ref is None else ref
    step = base_step if step is None else step
    with pytest.raises(ValueError, match=match):
        coverage.uk_firm_public_sector_coverage(
            ref,
            step,
            _receipt(base_ref, FACTORS["ref"]) if r_receipt is None else r_receipt,
            _receipt(base_step, FACTORS["step"], _record())
            if s_receipt is None
            else s_receipt,
            _rti(stub),
            _table12(),
            HAND_PINS,
        )


def test_r4_a_missing_column_raises() -> None:
    ref, step = _hand_tables()
    _expect_error("lacks columns", step=step.drop(columns="firm_paybill"))


@pytest.mark.parametrize(
    "change",
    ["ids", "order", "firm_weight", "firm_sic_section", "in_frame"],
)
def test_r4_ref_and_step_must_share_rows(change) -> None:
    ref, step = _hand_tables()
    if change == "ids":
        step.loc[0, "firm_id"] = 99
    elif change == "order":
        step = step.iloc[::-1].reset_index(drop=True)
    elif change == "firm_weight":
        step.loc[0, "firm_weight"] = 2.5
    elif change == "firm_sic_section":
        step.loc[0, "firm_sic_section"] = "P"
    else:
        step.loc[0, "in_frame"] = False
    _expect_error("differ", step=step)
    assert coverage.pair_conditions(ref, step)["holds"] is False


def test_r4_a_frame_section_with_no_rti_row_raises() -> None:
    stub = {k: v for k, v in RTI.items() if k != "G"}
    _expect_error("no RTI row", stub=stub)


def test_r4_a_non_positive_rti_value_raises() -> None:
    _expect_error("non-positive", stub={**RTI, "Q": (0.0, 600e6)})
    _expect_error("non-positive", stub={**RTI, "K": (100.0, -1.0)})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_r4_bad_weights_raise(bad) -> None:
    ref, step = _hand_tables()
    ref.loc[0, "firm_weight"] = bad
    step.loc[0, "firm_weight"] = bad
    _expect_error("firm_weight", ref=ref, step=step)


@pytest.mark.parametrize("bad", [0, 8])
def test_r4_a_status_outside_one_to_seven_raises(bad) -> None:
    ref, step = _hand_tables()
    step.loc[5, "ons_legal_status"] = bad
    _expect_error("1-7", step=step)


def test_r4_receipts_without_their_records_raise() -> None:
    ref, step = _hand_tables()
    _expect_error("uk_firm_public_sector", r_receipt={})
    _expect_error(
        "uk_firm_legal_status_counts", s_receipt=_receipt(step, FACTORS["step"])
    )


def test_p2_out_of_frame_status_must_not_change() -> None:
    ref, step = _hand_tables()
    step.loc[11, "ons_legal_status"] = 2  # row 12, out of frame
    out = coverage.pair_conditions(ref, step)
    assert out["holds"] is False
    assert out["detail"] == {"out-of-frame rows whose status differs": 1}
    assert coverage.pair_conditions(*_hand_tables())["holds"] is True


# --- R5: determinism ----------------------------------------------------------------


def _leaves(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(value, list | tuple):
        for i, v in enumerate(value):
            yield from _leaves(v, f"{path}/{i}")
    else:
        yield path, value


def test_r5_determinism_and_row_shuffle() -> None:
    first = json.dumps(tool._jsonable(_hand_result()), sort_keys=True)
    second = json.dumps(tool._jsonable(_hand_result()), sort_keys=True)
    assert first == second
    tables, stub, factors = _random_pair(7)
    base = dict(_leaves(_run(tables, stub, factors)))
    # The same permutation on both tables: ref and step in different orders is
    # an R4 error, so "joined by firm id" means both shuffled alike.
    order = np.random.default_rng(3).permutation(len(tables[0]))
    shuffled = [t.iloc[order].reset_index(drop=True) for t in tables]
    moved = dict(_leaves(_run(shuffled, stub, factors)))
    assert set(base) == set(moved)
    # Rounding residuals (the identities, item 5's identity residual) are
    # summation noise near 0 and are not figures: they are left out.
    for key, value in base.items():
        if key.startswith("/identities") or key.endswith("identity residual"):
            continue
        if isinstance(value, float):
            assert moved[key] == pytest.approx(value, rel=1e-12, abs=0.0), key
        else:
            assert moved[key] == value, key


# --- R1: nothing in the build reaches it -----------------------------------------------


def test_r1_the_build_does_not_import_or_name_the_module() -> None:
    for name in ("firm_build.py", "__init__.py"):
        text = (SRC / name).read_text()
        assert "firm_public_sector_coverage" not in text


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_r1_the_module_import_graph_has_no_torch_and_no_engine() -> None:
    # The static graph: the module's own imports and, transitively, those of
    # every microcosm module file it imports. Package ``__init__`` files are not
    # followed: ``uk_runtime/__init__.py`` itself imports torch-backed modules,
    # so importing any ``uk_runtime`` submodule loads torch at run time whatever
    # the submodule imports.
    seen: set[str] = set()
    todo = [Path(coverage.__file__)]
    names: set[str] = set()
    while todo:
        path = todo.pop()
        if str(path) in seen:
            continue
        seen.add(str(path))
        for name in _imports(path):
            names.add(name)
            if name.startswith("microcosm."):
                spec = importlib.util.find_spec(name)
                origin = Path(spec.origin)
                if origin.name != "__init__.py":
                    todo.append(origin)
    assert not any(n == "torch" or n.startswith("torch.") for n in names)
    assert not any("engine" in n for n in names), sorted(
        n for n in names if "engine" in n
    )
    assert "microcosm.build.uk_runtime.firm_build" not in names


# --- R6: the tool on synthetic files --------------------------------------------------

# Status 5 and 6 headcounts raised so the synthetic pair meets the real ONS Table
# 1 pins (4,020,000 and 1,977,000) on both builds, as P4 asks.
PIN_OVERRIDES = {
    ("ref", 10): (4_019_498, 4_019_498),  # 2 x 100 + 300 + 2 x 1 + this
    ("step", 10): (4_017_978, 4_017_978),  # 120 + 1,800 + 2 + 100 + this
    ("ref", 2): (1_976_950, 1_976_950),  # + row 5 (50)
    ("step", 2): (1_976_720, 1_976_720),  # + row 3 (280)
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_builds(
    tmp_path: Path, monkeypatch, corrupt_t3: bool = False, step_record=None
):
    ref, step = _hand_tables(PIN_OVERRIDES)
    builds = tmp_path / "builds"
    receipts = {
        "ref": _receipt(ref, FACTORS["ref"]),
        "step": _receipt(step, FACTORS["step"], _record()),
    }
    if step_record is not None:
        receipts["step"]["uk_firm_legal_status_counts"] = step_record
    pins: dict = {42: {}}
    checks: dict = {42: {}}
    for name, table in (("ref", ref), ("step", step)):
        folder = builds / "seed42" / name
        (folder / "check").mkdir(parents=True)
        table.to_parquet(folder / "uk_firms.parquet", index=False)
        sha = _sha(folder / "uk_firms.parquet")
        receipt = {**receipts[name], "output": {"sha256": sha}}
        (folder / "uk_firms.receipt.json").write_text(json.dumps(receipt))
        values = coverage.coverage_values(table)
        (folder / "check" / "public_split.json").write_text(
            json.dumps(coverage.public_split(values))
        )
        by = coverage._taxes_by_section(values)
        pd.DataFrame(
            {
                "section": list(by),
                "w": 0.0,
                "ct_w": 0.0,
                "ct_payer_w": 0.0,
                "vat_w": 0.0,
                "ni_w": [e["firm_employer_ni"] for e in by.values()],
            }
        ).to_csv(folder / "check" / "baseline_by_section.csv", index=False)
        pins[42][name] = sha
        checks[42][name] = tuple(_sha(folder / "check" / f) for f in tool.CHECK_FILES)
    # The synthetic T3 results: the module's own tie figures in the T3 layout,
    # so P3 holds by construction here (the hand test checks the figures).
    table12 = pd.read_csv(
        tool.TABLE12, dtype={"industry_group": str, "employment_band": str}
    )
    good = {**receipts["step"], "uk_firm_legal_status_counts": _record()}
    ties = coverage.t3_ties(
        coverage.coverage_values(ref),
        coverage.coverage_values(step),
        receipts["ref"],
        good,
        table12,
    )
    if corrupt_t3:
        ties["status 1 in frame"] += 1.0
    notes = tmp_path / "notes"
    notes.mkdir()
    t3_path = notes / "t3_results.json"
    t3_path.write_text(json.dumps(tool._jsonable({"figures": {"42": ties}})))
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "synthetic"))
    monkeypatch.setattr(tool, "r7", lambda: {"holds": True, "changed": []})
    return builds, t3_path, pins, checks


def _swap_pins(monkeypatch, t3_path, pins, checks) -> None:
    monkeypatch.setattr(tool, "PARQUET_SHA256", pins)
    monkeypatch.setattr(tool, "CHECK_SHA256", checks)
    monkeypatch.setattr(tool, "T3_RESULTS_SHA256", _sha(t3_path))


def _argv(builds, t3_path, out):
    return [
        "--builds",
        str(builds),
        "--t3-results",
        str(t3_path),
        "--seeds",
        "42",
        "--out",
        str(out),
    ]


def test_r6_the_tool_refuses_an_unpinned_parquet(tmp_path, monkeypatch, capsys) -> None:
    builds, t3_path, _, _ = _write_builds(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 2
    printed = capsys.readouterr().out
    assert "stop S1 (P1, start)" in printed
    assert "seed42/ref/uk_firms.parquet: sha256 is not the pin" in printed
    assert all(line.startswith("stop") for line in printed.strip().splitlines())
    assert not out.exists()


def test_r6_the_tool_refuses_an_out_inside_the_builds(
    tmp_path, monkeypatch, capsys
) -> None:
    builds, t3_path, pins, checks = _write_builds(tmp_path, monkeypatch)
    _swap_pins(monkeypatch, t3_path, pins, checks)
    out = builds / "report"
    assert tool.main(_argv(builds, t3_path, out)) == 2
    assert capsys.readouterr().out.startswith("stop P7")
    assert not out.exists()


def test_r6_a_forced_p_stop_prints_only_the_condition(
    tmp_path, monkeypatch, capsys
) -> None:
    builds, t3_path, pins, checks = _write_builds(
        tmp_path, monkeypatch, corrupt_t3=True
    )
    _swap_pins(monkeypatch, t3_path, pins, checks)
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 2
    printed = capsys.readouterr().out.strip().splitlines()
    assert printed == [
        "stop S3 (P3): seed 42: /status 1 in frame relative residual "
        + f"{1 / (2.0 + 1.0):.3e}"
    ]
    assert not out.exists()


def test_r6_with_its_own_pins_the_tool_runs(tmp_path, monkeypatch, capsys) -> None:
    builds, t3_path, pins, checks = _write_builds(tmp_path, monkeypatch)
    _swap_pins(monkeypatch, t3_path, pins, checks)
    before = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in builds.rglob("*")
    }
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 0
    printed = capsys.readouterr().out
    assert "- status: **runs" in printed
    assert "(not the pre-registered seed set: seeds [42])" in printed
    assert {p.name for p in out.iterdir()} == {
        "public_sector_coverage_report.md",
        "public_sector_coverage_results.json",
        "provenance.json",
    }
    results = json.loads((out / "public_sector_coverage_results.json").read_text())
    assert results["P"]["42"]["P5"]["holds"] is True
    assert results["P"]["42"]["P3"]["holds"] is True
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["sha256_at_start"] == provenance["sha256_at_end"]
    after = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in builds.rglob("*")
    }
    assert before == after


def test_r6_a_section_9_2_range_row_and_twice() -> None:
    row = tool._row(42, "L3", "Q", "step", 0.15, (-math.inf, 0.10))
    assert row["in_range"] is False and row["unexpected"] is False
    row = tool._row(42, "L3", "Q", "step", 0.25, (-math.inf, 0.10))
    assert row["unexpected"] is True
    row = tool._row(42, "S1", "O", "step", 0.95, (0.50, 0.85))
    assert row["in_range"] is False and row["unexpected"] is False  # twice: 0.325-1.025
    row = tool._row(42, "S4", "O", "step", 1.03, (0.99, 1.01), rule="direct")
    assert row["unexpected"] is True


def _scale_numbers(value, factor):
    if isinstance(value, dict):
        return {k: _scale_numbers(v, factor) for k, v in value.items()}
    if isinstance(value, list):
        return [_scale_numbers(v, factor) for v in value]
    if isinstance(value, float) and not isinstance(value, bool):
        return value * factor
    return value


def test_r6_p5_fails_on_one_build_when_the_other_is_gone(
    tmp_path, monkeypatch, capsys
) -> None:
    # Amendment A5: ref's public_split.json is gone (no notes copy in tmp), and
    # step's is off by 0.1%: the step file is still tied, so P5 stops (S4).
    builds, t3_path, pins, checks = _write_builds(tmp_path, monkeypatch)
    check = builds / "seed42"
    (check / "ref" / "check" / "public_split.json").unlink()
    split = check / "step" / "check" / "public_split.json"
    split.write_text(json.dumps(_scale_numbers(json.loads(split.read_text()), 1.001)))
    checks[42]["step"] = tuple(
        _sha(check / "step" / "check" / f) for f in tool.CHECK_FILES
    )
    _swap_pins(monkeypatch, t3_path, pins, checks)
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 2
    printed = capsys.readouterr().out.strip().splitlines()
    assert printed
    assert all(
        line.startswith("stop S4 (P5): seed 42: step/public_split") for line in printed
    )
    assert not out.exists()


def test_r6_p5_f2_only_when_nothing_present_fails(
    tmp_path, monkeypatch, capsys
) -> None:
    builds, t3_path, pins, checks = _write_builds(tmp_path, monkeypatch)
    (builds / "seed42" / "ref" / "check" / "public_split.json").unlink()
    _swap_pins(monkeypatch, t3_path, pins, checks)
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 0
    assert "(F2: judged on the doubles" in capsys.readouterr().out
    results = json.loads((out / "public_sector_coverage_results.json").read_text())
    p5 = results["P"]["42"]["P5"]
    assert p5["holds"] is None
    assert p5["missing"] == ["ref/public_split.json"]
    assert p5["failing"] == []


def test_r6_p5_f2_with_every_check_file_gone(tmp_path, monkeypatch, capsys) -> None:
    builds, t3_path, pins, checks = _write_builds(tmp_path, monkeypatch)
    for build in ("ref", "step"):
        for name in tool.CHECK_FILES:
            (builds / "seed42" / build / "check" / name).unlink()
    _swap_pins(monkeypatch, t3_path, pins, checks)
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 0
    assert "(F2: judged on the doubles" in capsys.readouterr().out
    results = json.loads((out / "public_sector_coverage_results.json").read_text())
    p5 = results["P"]["42"]["P5"]
    assert p5["holds"] is None and p5["largest"] is None
    assert len(p5["missing"]) == 4


def test_r6_any_other_error_exits_2_with_one_stop_line(
    tmp_path, monkeypatch, capsys
) -> None:
    builds, t3_path, pins, checks = _write_builds(
        tmp_path, monkeypatch, step_record={"cells_missing": True}
    )
    _swap_pins(monkeypatch, t3_path, pins, checks)
    out = tmp_path / "out"
    assert tool.main(_argv(builds, t3_path, out)) == 2
    printed = capsys.readouterr().out.strip().splitlines()
    assert len(printed) == 1
    assert printed[0].startswith("stop (error): KeyError at ")
    assert not out.exists()
