"""UK firm counts by ONS industry group (tier 2, step T2b): a check on kept builds."""

from __future__ import annotations

from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import firm_industry_group_counts as counts
from microcosm.build.uk_runtime.firm_attributes import industry_group_divisions
from microcosm.build.uk_runtime.firm_tax_totals import _weight_baselines

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "uk"
TABLE12 = FIXTURES / "firm_attributes_2025" / "ons_legal_status_employment.csv"
HMRC_SECTORS = FIXTURES / "firm_2024_25" / "hmrc_vat_population_by_sector.csv"

GROUPS = ("01-02", "03", "04")

# Group 01-02 is residual (rr 8 > nn 6), 03 grows (m 19/6), 04 shrinks (m 1/2).
# Row 6 has legal status 4 (a public corporation); rows 7 and 10 are out of frame,
# and row 7 is unregistered, so G and E must not move it.
ROWS = [
    # division, in_frame, registered, weight, base, status, form, employees, paybill, section
    (1, True, True, 5.0, 2.5, 1, "COMPANY", 2, 40.0, "A"),
    (2, True, True, 3.0, 3.0, 2, "SOLE_TRADER", 1, 20.0, "A"),
    (2, True, False, 2.0, 2.0, 1, "COMPANY", 0, 0.0, "A"),
    (3, True, True, 4.0, 4.0, 1, "COMPANY", 3, 60.0, "K"),
    (3, True, False, 2.0, 1.0, 3, "PARTNERSHIP", 1, 10.0, "K"),
    (3, True, False, 4.0, 4.0, 4, "COMPANY", 2, 30.0, "K"),
    (3, False, False, 3.0, 3.0, 1, "COMPANY", 0, 0.0, "K"),
    (4, True, True, 1.0, 1.0, 1, "COMPANY", 1, 5.0, "Q"),
    (4, True, False, 8.0, 4.0, 1, "COMPANY", 2, 8.0, "Q"),
    (1, False, True, 2.0, 2.0, 1, "COMPANY", 0, 0.0, "A"),
]


def _table() -> pd.DataFrame:
    columns = [
        "firm_sic_division",
        "in_frame",
        "vat_registered",
        "firm_weight",
        "base_weight",
        "ons_legal_status",
        "firm_legal_form",
        "firm_employees",
        "firm_paybill",
        "firm_sic_section",
    ]
    return pd.DataFrame(ROWS, columns=columns)


def _table12() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("01-02", 1, "0-4", 4),
            ("01-02", 2, "0-4", 2),
            ("03", 1, "0-4", 12),
            ("03", 3, "5-9", 11),
            ("04", 1, "0-4", 3),
            ("04", 5, "0-4", 2),
        ],
        columns=list(counts.UK_FIRM_TABLE12_COLUMNS),
    )


def _receipt() -> dict:
    rows = [
        ("hmrc_vat_population_sector/1", 7.0, 6.0),
        ("hmrc_vat_population_sector/2", 3.5, 3.0),
        ("hmrc_vat_population_sector/3", 8.0, 9.0),
        ("hmrc_vat_population_sector/4", 2.2, 2.0),
        ("hmrc_vat_population/0_to_1", 12.0, 12.0),
        ("ons_firm_population/total", 29.0, 29.0),
    ]
    return {
        "target_diagnostics": [
            {"target_name": name, "estimate": estimate, "target": target}
            for name, estimate, target in rows
        ]
    }


def _quantities() -> pd.DataFrame:
    sector = counts.receipt_sector_rows(_receipt(), GROUPS)
    return counts.group_quantities(_table(), _table12(), sector, GROUPS)


def _close(actual, expected) -> None:
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray([float(x) for x in np.ravel(expected)], dtype=np.float64),
        rtol=1e-12,
        atol=0,
    )


def _tvd(a, b) -> Fr:
    return sum(abs(x / sum(a) - y / sum(b)) for x, y in zip(a, b, strict=True)) / 2


# R1: every quantity and G, ee and U against hand answers.


def test_r1_counts_companies_base_frame():
    q = _quantities()
    mm, nn = [Fr(10), Fr(10), Fr(9)], [Fr(6), Fr(23), Fr(5)]
    _close(q["M"], mm)
    _close(q["N"], nn)
    _close(q["M_over_N"], [m / n for m, n in zip(mm, nn, strict=True)])
    companies, ons_companies = [Fr(7), Fr(4), Fr(9)], [Fr(4), Fr(12), Fr(3)]
    _close(q["companies_model"], companies)
    _close(q["companies_ons"], ons_companies)
    _close(
        q["companies_ratio"],
        [c / o for c, o in zip(companies, ons_companies, strict=True)],
    )
    _close(
        q["company_share_model"], [c / m for c, m in zip(companies, mm, strict=True)]
    )
    _close(
        q["company_share_ons"], [o / n for o, n in zip(ons_companies, nn, strict=True)]
    )
    _close(
        q["company_share_gap"],
        [
            c / m - o / n
            for c, m, o, n in zip(companies, mm, ons_companies, nn, strict=True)
        ],
    )
    # Memo: the legal-form company count also holds the status 4 row.
    _close(q["legal_form_companies"], [Fr(7), Fr(8), Fr(9)])
    _close(q["base_over_N"], [Fr(15, 2) / 6, Fr(9) / 23, Fr(5) / 5])
    distances = counts.summary_distances(q)
    _close([distances["tvd_counts"]], [_tvd(mm, nn)])
    _close([distances["tvd_companies"]], [_tvd(companies, ons_companies)])


def test_r1_registered_targets_solve_measure():
    q = _quantities()
    mm, nn = [Fr(10), Fr(10), Fr(9)], [Fr(6), Fr(23), Fr(5)]
    rr, oo = [Fr(8), Fr(4), Fr(1)], [Fr(2), Fr(3), Fr(0)]
    tt, ee = [Fr(9), Fr(9), Fr(2)], [Fr(21, 2), Fr(8), Fr(11, 5)]
    _close(q["R"], rr)
    _close(q["U"], [Fr(2), Fr(6), Fr(8)])
    _close(q["O"], oo)
    _close(q["T"], tt)
    _close(q["E"], ee)
    _close(q["R_over_M"], [r / m for r, m in zip(rr, mm, strict=True)])
    _close(q["R_over_N"], [r / n for r, n in zip(rr, nn, strict=True)])
    _close(q["T_gross_over_N"], [t / n for t, n in zip(tt, nn, strict=True)])
    _close(q["T_net_over_N"], [(t - o) / n for t, o, n in zip(tt, oo, nn, strict=True)])
    _close(q["E_over_T"], [e / t for e, t in zip(ee, tt, strict=True)])
    _close(
        q["mean_propensity"], [(e - o) / m for e, o, m in zip(ee, oo, mm, strict=True)]
    )
    _close(
        q["flag_vs_solve_over_N"],
        [abs(r - (e - o)) / n for r, e, o, n in zip(rr, ee, oo, nn, strict=True)],
    )


def _hand_after(variant: str) -> list[Fr]:
    before = [Fr(row[3]) for row in ROWS]
    after = list(before)
    if variant in ("G", "E"):
        after[4] = before[4] * Fr(19, 6)
        after[5] = before[5] * Fr(19, 6)
        after[8] = before[8] * Fr(1, 2)
        after[2] = before[2] if variant == "G" else Fr(0)
    else:
        scale = {1: Fr(6, 10), 2: Fr(6, 10), 3: Fr(23, 10), 4: Fr(5, 9)}
        after = [
            w * scale[row[0]] if row[1] else w
            for w, row in zip(before, ROWS, strict=True)
        ]
    return after


@pytest.mark.parametrize("variant", counts.GATE_VARIANTS)
def test_r1_gate_variants(variant):
    table, q = _table(), _quantities()
    after, multiplier = counts.gate_weights(table, q, variant, groups=GROUPS)
    hand = _hand_after(variant)
    _close(after, hand)
    expected_m = {
        "G": [Fr(1), Fr(19, 6), Fr(1, 2)],
        "E": [Fr(0), Fr(19, 6), Fr(1, 2)],
        "U": [Fr(6, 10), Fr(23, 10), Fr(5, 9)],
    }[variant]
    _close(multiplier.reindex(list(GROUPS)), expected_m)

    figures = counts.gate_figures(table, after, multiplier, GROUPS)
    hand_table = pd.DataFrame(
        {"firm_weight": [float(x) for x in hand], "base_weight": table["base_weight"]}
    )
    expected = _weight_baselines(hand_table)
    for key, value in expected.items():
        _close([figures["baselines"][key]], [value])
    in_frame = [row[1] for row in ROWS]
    _close(
        [figures["in_frame_total"]],
        [sum(w for w, f in zip(hand, in_frame, strict=True) if f)],
    )
    over_3 = {"G": 2, "E": 2, "U": 0}[variant]
    assert figures["rows_multiplied_over_3"] == over_3
    _close([figures["share_rows_multiplied_over_3"]], [Fr(over_3, len(ROWS))])
    _close([figures["largest_multiplier"]], [max(expected_m)])
    employees = [Fr(row[7]) for row in ROWS]
    paybill = [Fr(row[8]) for row in ROWS]
    before = [Fr(row[3]) for row in ROWS]
    _close(
        [figures["employees_before"]],
        [sum(e * w for e, w in zip(employees, before, strict=True))],
    )
    _close(
        [figures["employees_after"]],
        [sum(e * w for e, w in zip(employees, hand, strict=True))],
    )
    _close(
        [figures["paybill_before"]],
        [sum(p * w for p, w in zip(paybill, before, strict=True))],
    )
    _close(
        [figures["paybill_after"]],
        [sum(p * w for p, w in zip(paybill, hand, strict=True))],
    )
    # Companies (status 1, in frame) in section K: row 4 only; in Q: rows 8 and 9.
    _close([figures["companies_by_section"]["K"]["after"]], [hand[3]])
    _close([figures["companies_by_section"]["Q"]["after"]], [hand[7] + hand[8]])


def test_r1_residual_set_and_override():
    q = _quantities()
    assert counts.residual_groups(q) == ("01-02",)
    # The union rule: a stated residual group keeps its weights even if m_g >= 0.
    after, multiplier = counts.gate_weights(
        _table(), q, "G", residual=("01-02", "04"), groups=GROUPS
    )
    assert multiplier["04"] == 1.0
    assert after[8] == ROWS[8][3]


def test_r1_gate_verdict_and_limits():
    cell_a = {
        "p99_final_over_base": 2.5,
        "max_final_over_base": 9.0,
        "kish_effective_sample_size": 1000.0,
    }
    limits = counts.gate_limits(cell_a)
    assert limits["W1"]["limit"] == 2.75
    assert (
        counts.gate_limits({**cell_a, "p99_final_over_base": 2.9})["W1"]["limit"] == 3.0
    )
    assert limits["W2"]["limit"] == 18.0
    assert limits["W3"]["limit"] == 850.0
    shut = counts.gate_verdict(
        {
            "p99_final_over_base": 3.0,
            "max_final_over_base": 18.0,
            "kish_effective_sample_size": 849.0,
        },
        limits,
    )
    assert shut["failing"] == ["W1", "W3"] and not shut["open"]
    assert shut["W1"]["margin"] == -0.25 and shut["W2"]["margin"] == 0.0
    assert shut["W3"]["margin"] == -1.0
    opened = counts.gate_verdict(
        {
            "p99_final_over_base": 2.75,
            "max_final_over_base": 1.0,
            "kish_effective_sample_size": 850.0,
        },
        limits,
    )
    assert opened["open"] and opened["failing"] == []


# R2: errors.


def test_r2_division_with_no_group():
    table = _table()
    table.loc[0, "firm_sic_division"] = 9
    with pytest.raises(ValueError, match="map to no industry group"):
        counts.group_quantities(
            table, _table12(), counts.receipt_sector_rows(_receipt(), GROUPS), GROUPS
        )
    receipt = _receipt()
    receipt["target_diagnostics"][0]["target_name"] = "hmrc_vat_population_sector/9"
    with pytest.raises(ValueError, match="map to no group"):
        counts.receipt_sector_rows(receipt, GROUPS)


def test_r2_group_with_no_ons_row():
    table12 = _table12()
    with pytest.raises(ValueError, match="have no Table 12 row"):
        counts.ons_group_counts(table12[table12["industry_group"] != "04"], GROUPS)
    with pytest.raises(ValueError, match="not stated"):
        counts.ons_group_counts(table12, GROUPS[:2])


def test_r2_zero_unregistered_weight_where_a_change_is_needed():
    table = _table()
    # Group 04 with every row registered: U = 0 and rr = 9 > nn = 5, a residual,
    # so it needs no change and G runs.
    table.loc[8, "vat_registered"] = True
    q = counts.group_quantities(
        table, _table12(), counts.receipt_sector_rows(_receipt(), GROUPS), GROUPS
    )
    assert "04" in counts.residual_groups(q)
    counts.gate_weights(table, q, "G", groups=GROUPS)
    # Now rr = 2 < nn = 5 with U = 0: it needs a change that G cannot make.
    table.loc[8, "firm_weight"] = 1.0
    q = counts.group_quantities(
        table, _table12(), counts.receipt_sector_rows(_receipt(), GROUPS), GROUPS
    )
    with pytest.raises(ValueError, match="no unregistered in-frame weight"):
        counts.gate_weights(table, q, "G", groups=GROUPS)


@pytest.mark.parametrize("column", counts.UK_FIRM_INDUSTRY_GROUP_COLUMNS)
def test_r2_missing_column(column):
    with pytest.raises(ValueError, match="lacks column"):
        counts.group_quantities(
            _table().drop(columns=[column]),
            _table12(),
            counts.receipt_sector_rows(_receipt(), GROUPS),
            GROUPS,
        )


def test_r2_receipt_without_sector_rows():
    receipt = _receipt()
    receipt["target_diagnostics"] = [
        row
        for row in receipt["target_diagnostics"]
        if not row["target_name"].startswith(counts.SECTOR_ROW_PREFIX)
    ]
    with pytest.raises(ValueError, match="no hmrc_vat_population_sector rows"):
        counts.receipt_sector_rows(receipt, GROUPS)
    with pytest.raises(ValueError, match="no target_diagnostics"):
        counts.receipt_sector_rows({}, GROUPS)


# R3: under G every non-residual group equals N_g; nothing else moves.


def test_r3_gate_holds_registered_out_of_frame_and_base():
    table, q = _table(), _quantities()
    after, _ = counts.gate_weights(table, q, "G", groups=GROUPS)
    moved = table.assign(firm_weight=after)
    q_after = counts.group_quantities(
        moved, _table12(), counts.receipt_sector_rows(_receipt(), GROUPS), GROUPS
    )
    residual = counts.residual_groups(q)
    for group in GROUPS:
        if group in residual:
            assert q_after.loc[group, "M"] == q.loc[group, "M"]
        else:
            np.testing.assert_allclose(
                q_after.loc[group, "M"], q.loc[group, "N"], rtol=1e-12
            )
    held = ~table["in_frame"] | table["vat_registered"]
    np.testing.assert_array_equal(after[held], table.loc[held, "firm_weight"])
    np.testing.assert_array_equal(moved["base_weight"], table["base_weight"])
    np.testing.assert_array_equal(q_after["R"], q["R"])
    np.testing.assert_array_equal(q_after["O"], q["O"])


# R4: the held fixtures.


def test_r4_table12_groups_and_hmrc_sectors():
    table12 = pd.read_csv(TABLE12, dtype={"industry_group": str})
    assert (
        tuple(dict.fromkeys(table12["industry_group"]))
        == counts.UK_FIRM_INDUSTRY_GROUPS
    )
    ons = counts.ons_group_counts(table12)
    assert list(ons.index) == list(counts.UK_FIRM_INDUSTRY_GROUPS)
    assert (ons["enterprises"] > 0).all()
    division_group = industry_group_divisions(counts.UK_FIRM_INDUSTRY_GROUPS)
    sectors = pd.read_csv(HMRC_SECTORS, dtype={"Trade_Sector": str})
    divisions = [int(code) for code in sectors["Trade_Sector"] if code != "Total"]
    assert len(divisions) == 88
    assert all(division in division_group for division in divisions)
