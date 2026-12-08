"""The VAT mix level against HMRC, term by term (tier 2 step T9, check only).

Class R of the pre-registration: hand answers on synthetic tables (R1),
errors (R2), fixture arithmetic (R3), the paper identity of the mix rule (R4),
the section rule's indifference to G's division mix (R5) and Spearman with
ties (R6). This file reads no pickle, no ODS and no build.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import firm_vat_mix_level as level
from microcosm.build.uk_runtime.firm_sut_ratio import read_uk_firm_sut_source
from microcosm.build.uk_runtime.firm_vat_mix import (
    compose_uk_firm_vat_mix,
    read_uk_firm_vat_mix_source,
    uk_firm_vat_mix_liability,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "uk"
BAND_CSV = FIXTURES / "firm_2024_25" / "hmrc_vat_liability_by_turnover_band.csv"
SECTOR_CSV = FIXTURES / "firm_2024_25" / "hmrc_vat_liability_by_sector.csv"
MIX = FIXTURES / "firm_vat_composition_2024"
CONSUMPTION = FIXTURES / "firm_supply_use_2024"
SUT = FIXTURES / "firm_sut_industry_2024"

BIG = "Greater_than_£10m"
SMALL = "£Threshold_to_£150k"
BELOW = "£1_to_Threshold"
NIL = "Negative_or_Zero"
REL = 1e-12

# Step 3c's allocation (a), section 4.6 of its pre-registration (£m, rounded).
ALLOCATION_A = {
    "G": 40_083.0,
    "C": 18_394.0,
    "F": 4_175.0,
    "Q": 3_346.0,
    "O": 2_147.0,
    "D": 1_902.0,
    "H": 1_527.0,
    "J": 1_218.0,
    "M": 1_136.0,
    "N": 1_049.0,
    "I": 938.0,
    "P": 566.0,
    "A": 487.0,
    "B": 470.0,
    "E": 384.0,
    "S": 326.0,
    "L": 312.0,
    "K": 294.0,
    "R": 240.0,
}


def close(a: float, b: float, rel: float = REL) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


# --- synthetic shares: X standard-heavy, Y half exempt, Z zero-rated (negative),
# W at a = c (excluded from P6).
def _shares() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "standard": [0.8, 0.5, 0.0, 1.0],
            "reduced": [0.2, 0.0, 0.0, 0.0],
            "zero": [0.0, 0.0, 1.0, 0.0],
            "exempt": [0.0, 0.5, 0.0, 0.0],
            "input_vat_rate": [0.1, 0.1, 0.2, 0.2],
        },
        index=pd.Index(["X", "Y", "Z", "W"], name="sic_section"),
    )


def _totals(values: dict[str, float]) -> dict[str, float]:
    return {
        f"{level.BAND_PREFIX}{b}": float(values.get(b, 0.0))
        for b in level.CALIBRATED_BANDS
    }


def _tm_cell() -> dict:
    index = pd.MultiIndex.from_tuples(
        [(BIG, "X"), (BIG, "Z"), (SMALL, "Y"), (BELOW, "X")],
        names=["band", "section"],
    )
    table = pd.DataFrame(
        {"liability_m": [30.0, -10.0, 2.0, 1.0], "turnover_m": [400.0, 100.0, 50, 10]},
        index=index,
    )
    return {
        "band_section_post": table,
        "band_section_pre": table,
        "band_turnover_m": {BIG: 450.0, SMALL: 60.0, BELOW: 10.0},
        "band_estimate_m": _totals({BIG: 40.0, SMALL: 4.0}),
        "band_initial_m": _totals({BIG: 20.0, SMALL: 2.0}),
    }


# --- R1: hand answers ------------------------------------------------------------


def test_section_rates_hand():
    rates = level.section_rates(_shares())
    assert close(rates.output_rate["X"], 0.2 * 0.8 + 0.05 * 0.2)
    assert close(rates.output_rate["Y"], 0.1)
    assert rates.output_rate["Z"] == 0.0
    assert list(rates.recovery_raw) == [1.0, 0.5, 1.0, 1.0]
    assert list(rates.recovery_coarse) == [1.0, 0.5, 1.0, 1.0]


def test_recovery_regimes_differ_when_share_is_not_whole_percent():
    shares = pd.DataFrame(
        {
            "standard": [0.3333],
            "reduced": [0.0],
            "zero": [0.0],
            "exempt": [0.6667],
            "input_vat_rate": [0.2],
        },
        index=["Y"],
    )
    rates = level.section_rates(shares)
    assert close(rates.recovery_coarse["Y"], 0.34)
    assert close(rates.recovery_fine["Y"], 0.3333)
    assert close(rates.recovery_raw["Y"], 0.3333)


def test_mix_level_hand():
    out = level.mix_level(_tm_cell(), "post")
    assert out["by_band"][BIG] == 40.0 and out["by_band"][SMALL] == 4.0
    assert out["by_band"][BELOW] == 1.0 and out["by_band"][NIL] == 0.0
    assert out["M"] == 45.0 and out["M6"] == 44.0 and out["M6_unscaled"] == 22.0
    assert out["unscaled_over_solver"][BIG] == 0.5
    pre = level.mix_level(_tm_cell(), "pre")
    assert pre["M6"] == 22.0 and pre["M"] == 23.0


def test_gross_flows_hand():
    flows = level.gross_flows(_tm_cell(), level.section_rates(_shares()))
    a_x = 0.2 * 0.8 + 0.05 * 0.2
    # big: rho 0.9, factor 2; small: rho 1.2, factor 2; below: rho 1, factor 1.
    output = a_x * 400 * 0.9 * 2 + 0.0 + 0.1 * 50 * 1.2 * 2 + a_x * 10
    input_tax = (
        (a_x * 400 * 0.9 - 30) * 2 + 10 * 2 + (0.1 * 50 * 1.2 - 2) * 2 + (a_x * 10 - 1)
    )
    assert close(flows["output_tax"], output)
    assert close(flows["input_tax"], input_tax)
    assert close(flows["liability"], 45.0)
    assert close(flows["output_tax"] - flows["input_tax"], 45.0)
    assert close(flows["rho_by_band"][BIG], 0.9)
    assert close(flows["rho_by_band"][SMALL], 1.2)
    # The negative section: no output tax, input tax equal to minus its liability.
    assert close(flows["by_section"].loc["Z", "input_tax"], 20.0)
    assert flows["by_section"].loc["Z", "output_tax"] == 0.0


def _terms() -> dict[str, level.Term]:
    return level.account_terms(
        import_low=10.0,
        import_high=30.0,
        services_high=8.0,
        capital_high=20.0,
        input_ratio_sensitivity=-4.0,
        basis=100.0,
    )


def test_account_terms_hand():
    t = _terms()
    assert (t["a1"].low, t["a1"].central, t["a1"].high) == (10.0, 20.0, 30.0)
    assert (t["a2"].low, t["a2"].central, t["a2"].high) == (4.0, 6.0, 8.0)
    assert (t["a3"].low, t["a3"].central, t["a3"].high) == (-20.0, -12.0, -8.0)
    assert (t["a4"].low, t["a4"].central, t["a4"].high) == (-4.0, 0.0, 0.0)
    assert (t["a6"].low, t["a6"].central, t["a6"].high) == (-10.0, -5.0, 0.0)
    assert t["a4"].pinned and not any(t[k].pinned for k in ("a1", "a2", "a3", "a6"))
    assert t["a1"].half_range == 10.0


def test_account_residual_hand():
    u = level.account_residual(100.0, 45.0, _terms())
    assert u == {"central": 46.0, "low": 25.0, "high": 75.0, "width": 50.0}


def test_bar_clauses_hand():
    terms = _terms()
    u = level.account_residual(100.0, 45.0, terms)
    # B4: one band outside its 15% (above the floor), one inside the 1.0bn floor.
    mix = {b: 0.0 for b in level.CALIBRATED_BANDS} | {BIG: 20_000.0, SMALL: 2_500.0}
    target = {b: 0.0 for b in level.CALIBRATED_BANDS} | {BIG: 16_000.0, SMALL: 3_000}
    bar = level.bar_clauses(100.0, u, terms, mix, target)
    assert bar["B1"] == {"value": 46.0, "limit": 5.0, "margin": -41.0, "holds": False}
    assert bar["B2"] == {"value": 50.0, "limit": 10.0, "margin": -40.0, "holds": False}
    assert bar["B3"]["unpinned"] == ["a1", "a2", "a3", "a6"]
    assert bar["B3"]["holds"] is False
    big, small = bar["B4"]["bands"][BIG], bar["B4"]["bands"][SMALL]
    assert big["allowed"] == 2_400.0 and big["margin"] == -1_600.0
    assert small["allowed"] == 1_000.0 and small["margin"] == 500.0
    assert bar["B4"]["margin"] == -1_600.0 and bar["B4"]["holds"] is False
    assert bar["met"] is False


def test_bar_met_when_every_clause_holds():
    terms = {"a4": level.Term("a4", 0.0, -1.0, 0.0, pinned=True)}
    u = level.account_residual(100.0, 98.0, terms)
    bands = {b: 1.0 for b in level.CALIBRATED_BANDS}
    bar = level.bar_clauses(100.0, u, terms, bands, bands)
    assert u["central"] == 2.0 and u["width"] == 1.0
    assert bar["met"] is True


def _p6_cells(perturb: float = 1.0, w_turnover: float = 1.0):
    """T and Tm cells built from known draw turnover T and input costs IC."""
    rates = level.section_rates(_shares())
    cells = {
        (BIG, "X"): (500.0, 300.0),
        (BIG, "Z"): (100.0, 60.0),
        (BIG, "W"): (w_turnover, 0.5),
        (SMALL, "Y"): (40.0, 10.0),
        (BELOW, "X"): (8.0, 5.0),
        ("£1m_to_£10m", "X"): (90.0, 50.0),
    }
    index = pd.MultiIndex.from_tuples(list(cells), names=["band", "section"])
    paper, mix, saved = [], [], []
    for (_, section), (t, ic) in cells.items():
        a = rates.output_rate[section]
        c = rates.input_rate[section] * rates.recovery_coarse[section]
        paper.append(0.2 * (t - ic))
        mix.append(a * t - c * ic)
        saved.append(t * 0.95)
    draw: dict[str, float] = {}
    for (band, _), (t, _) in cells.items():
        draw[band] = draw.get(band, 0.0) + t
    draw = {b: v * perturb for b, v in draw.items()}
    t_cell = {
        "band_section_post": pd.DataFrame(
            {"liability_m": paper, "turnover_m": saved}, index=index
        )
    }
    tm_cell = {
        "band_section_post": pd.DataFrame(
            {"liability_m": mix, "turnover_m": saved}, index=index
        ),
        "band_turnover_m": draw,
    }
    return t_cell, tm_cell, rates


def test_p6_draw_check_recovers_turnover():
    t_cell, tm_cell, rates = _p6_cells()
    out = level.p6_draw_check(t_cell, tm_cell, rates)
    assert out["excluded_sections"] == ["W"]
    assert out["holds"] is True
    small = out["bands"][SMALL]
    assert close(small["rebuilt_low"], 40.0) and close(small["rebuilt_high"], 40.0)
    big = out["bands"][BIG]
    # W's saved (propensity) turnover replaces its rebuilt one: 0.95 x 1.
    assert close(big["rebuilt_low"], 500.0 + 100.0 + 0.95)
    assert big["checked"] is True
    assert NIL not in out["bands"]


def test_p6_fails_off_the_draw():
    t_cell, tm_cell, rates = _p6_cells(perturb=1.05)
    assert level.p6_draw_check(t_cell, tm_cell, rates)["holds"] is False


def test_p6_band_not_checked_when_excluded_sections_are_large():
    t_cell, tm_cell, rates = _p6_cells(w_turnover=200.0)
    out = level.p6_draw_check(t_cell, tm_cell, rates)
    assert out["bands"][BIG]["checked"] is False
    assert out["bands"][BIG]["passes"] is None
    # The largest band is not checked, so P6 does not hold.
    assert out["holds"] is False


def test_input_ratio_sensitivity_hand():
    rates = level.section_rates(_shares())
    out = level.input_ratio_sensitivity(
        pd.Series({"X": 1_000.0, "Y": 200.0}),
        rates,
        {"X": 0.6, "Y": 0.5},
        {"X": 0.65, "Y": 0.4},
    )
    assert close(out["by_section"]["X"], -0.1 * 1.0 * 0.05 * 1_000.0)
    assert close(out["by_section"]["Y"], -0.1 * 0.5 * -0.1 * 200.0)
    assert close(out["total"], -5.0 + 1.0)


def _components() -> level.TradeComponents:
    return level.TradeComponents(
        mixes={
            "CPA_G45": np.array([1.0, 0.0, 0.0, 0.0]),
            "CPA_G46": np.array([0.5, 0.0, 0.5, 0.0]),
            "CPA_G47": np.array([0.4, 0.2, 0.2, 0.2]),
        },
        sut_weights={"CPA_G45": 0.2, "CPA_G46": 0.5, "CPA_G47": 0.3},
        own_rate=0.1,
        goods_resold=300.0,
        trade_ic=100.0,
    )


def test_trade_row_and_tilt_hand():
    c = _components()
    row = level.trade_row(c, {"CPA_G45": 1.0, "CPA_G46": 0.0, "CPA_G47": 1.0})
    assert close(row["standard"], 0.7) and close(row["exempt"], 0.1)
    sale = 0.2 * 0.7 + 0.05 * 0.1
    assert close(row["sale_rate"], sale)
    assert close(row["input_vat_rate"], (300 * sale + 100 * 0.1) / 400)
    net = level.trade_net_rate(row, 0.5)
    assert close(net, sale - row["input_vat_rate"] * 0.9 * 0.5)
    out = level.tilt(
        c,
        0.5,
        {"45": 1.0, "46": 0.0, "47": 1.0},
        {"45": 0.0, "46": 1.0, "47": 0.0},
        1e3,
    )
    abs_row = level.trade_row(c, {"CPA_G45": 0, "CPA_G46": 1, "CPA_G47": 0})
    expected = (level.trade_net_rate(abs_row, 0.5) - net) * 1e3
    assert close(out["delta"], expected)
    assert out["weights"]["sut"] == {"45": 0.2, "46": 0.5, "47": 0.3}


def test_group_taxable_shares_and_permit_hand():
    sections = list("ABCDEFHIJKLMNOPQRS")
    shares = pd.DataFrame(
        {"exempt": np.linspace(0.0, 0.85, len(sections))}, index=sections
    )
    shares.loc["Q", "exempt"] = 0.95
    shares.loc["K", "exempt"] = 0.9
    shares.loc["O", "exempt"] = 0.92
    shares.loc["P", "exempt"] = 0.93
    output = {s: 1.0 for s in sections} | {"C": 3.0}
    taxable, left_out = level.group_taxable_shares(shares, output, _components())
    assert left_out == {"90-99": ["T", "U"]}
    exempt_bcde = shares.loc[["B", "C", "D", "E"], "exempt"].to_numpy()
    assert close(
        taxable["05-39"], 1 - float(np.average(exempt_bcde, weights=[1, 3, 1, 1]))
    )
    assert taxable["47"] == 0.8 and taxable["45"] == 1.0
    net = {g: float(v) for g, v in taxable.items()}
    permit = level.registration_permit(taxable, net)
    assert close(permit["rho"], 1.0)
    assert permit["short_groups_in_lower_half"] is True
    assert permit["permitted"] is True
    assert len(permit["lower_half"]) == 8 and "47" not in permit["lower_half"]
    reversed_net = {g: -v for g, v in net.items()}
    assert level.registration_permit(taxable, reversed_net)["permitted"] is False


# --- R2: errors ----------------------------------------------------------------


def test_term_errors():
    with pytest.raises(ValueError, match="low end above high end"):
        level.Term("a1", 0.0, 1.0, -1.0, pinned=False)
    with pytest.raises(ValueError, match="central value outside"):
        level.Term("a1", 5.0, 0.0, 1.0, pinned=False)


def test_pickle_sha256_error(tmp_path):
    path = tmp_path / "results.pkl"
    path.write_bytes(b"not the pinned results")
    with pytest.raises(ValueError, match="is not the pinned"):
        level.require_sha256(path, level.FIT3C_RESULTS_SHA256)


def test_missing_cell_or_seed():
    results = [{"seed": 42, "cell": "A"}, {"seed": 42, "cell": "Tm"}]
    assert level.select_cell(results, 42, "Tm")["cell"] == "Tm"
    with pytest.raises(ValueError, match="0 saved results for seed 43"):
        level.select_cell(results, 43, "Tm")
    with pytest.raises(ValueError, match="cell T$"):
        level.select_cell(results, 42, "T")


def test_unknown_basis():
    bases = {"H": 1.0, "six_o_out": 2.0}
    assert level.basis_value(bases, "H") == 1.0
    with pytest.raises(ValueError, match="unknown basis"):
        level.basis_value(bases, "receipts")
    with pytest.raises(ValueError, match="unknown basis"):
        level.basis_value(bases, "cash")


def test_band_table_without_all_bands(tmp_path):
    bands = pd.read_csv(BAND_CSV).drop(columns=[BELOW])
    path = tmp_path / "bands.csv"
    bands.to_csv(path, index=False)
    with pytest.raises(ValueError, match="lacks band"):
        level.hmrc_bases(path, SECTOR_CSV)
    cell = _tm_cell()
    cell["band_estimate_m"] = {
        k: v for k, v in cell["band_estimate_m"].items() if not k.endswith(SMALL)
    }
    with pytest.raises(ValueError, match="solver totals lack"):
        level.mix_level(cell, "post")


def test_section_with_no_mix():
    source = read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)
    candidates = pd.DataFrame(
        {"firm_sic_section": ["Z"], "firm_turnover": [1.0], "firm_input_costs": [0.5]}
    )
    with pytest.raises(ValueError, match="No VAT mix"):
        compose_uk_firm_vat_mix(candidates, source)
    shares = pd.DataFrame({"exempt": [0.1]}, index=["A"])
    with pytest.raises(ValueError, match="has no section"):
        level.group_taxable_shares(shares, {"A": 1.0}, _components())


def test_spearman_errors():
    with pytest.raises(ValueError):
        level.spearman([1, 2], [1, 2])
    with pytest.raises(ValueError):
        level.spearman([1, 2, 3], [1, 2])


# --- R3: fixture arithmetic ------------------------------------------------------


def test_goods_allocation_reproduces_step_3c():
    out = level.import_vat_allocation(level.read_sut_inputs(FIXTURES))
    assert round(out["total"]) == 78_993
    assert set(out["allocation"]) == set(ALLOCATION_A)
    for section, value in ALLOCATION_A.items():
        assert round(out["allocation"][section]) == value, section


def test_hmrc_bases_reproduce_the_fixture():
    bases = level.hmrc_bases(BAND_CSV, SECTOR_CSV, cash_m=170_994.0)
    assert bases["all_bands_o_in"] == 177_170.0
    assert bases["six_o_in"] == 180_380.0
    assert bases["six_o_out"] == 191_980.0
    assert bases["o_liability"] == -11_600.0
    assert bases["H"] == 188_770.0
    assert bases["sum_of_bands"] == 177_170.0
    assert level.basis_value(bases, "cash") == 170_994.0


def test_capital_and_services_follow_amendment_2():
    sut = level.read_sut_inputs(FIXTURES)
    capital = level.capital_vat(sut)
    assert close(
        capital["by_product"][level.CONSTRUCTION_PRODUCT], (249_592 - 107_010) * 0.2
    )
    markers = sut.treatment.set_index("product_code")
    for product in capital["skipped"]:
        rows = markers.loc[[product]]
        assert (
            not rows["standard"].str.replace(".", "", regex=False).str.isdigit().all()
        )
    services = level.services_reverse_charge(sut)
    assert set(services["allocation"]) <= set("ABCDEFGHIJKLMNOPQRSTU") | {"GFCF"}
    assert services["memo_final_consumption"] >= 0.0
    goods = set(level.GOODS_SECTIONS)
    assert not any(sut.sections.get(p) in goods for p in level.services_products(sut))


# --- R4: the mix rule at the paper's inputs ----------------------------------------


def test_mix_rule_is_the_paper_formula_with_the_mix_off():
    rng = np.random.default_rng(7)
    turnover = rng.uniform(1e4, 1e8, 50)
    costs = turnover * rng.uniform(0.1, 1.2, 50)
    table = pd.DataFrame(
        {
            "firm_standard_rated_supplies": turnover,
            "firm_reduced_rated_supplies": 0.0,
            "firm_zero_rated_supplies": 0.0,
            "firm_exempt_supplies": 0.0,
            "firm_input_vat": 0.2 * costs,
        }
    )
    np.testing.assert_allclose(
        uk_firm_vat_mix_liability(table), 0.2 * (turnover - costs), rtol=REL
    )


# --- R5: G's division mix does not enter mix VAT ----------------------------------


def test_division_shares_inside_g_do_not_move_mix_vat():
    source = read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)
    candidates = pd.DataFrame(
        {
            "firm_sic_section": ["G"] * 6,
            "firm_sic_division": [45, 46, 47, 47, 47, 46],
            "firm_turnover": [1e6, 2e6, 3e6, 4e5, 5e7, 6e6],
            "firm_input_costs": [5e5, 1e6, 2e6, 1e5, 3e7, 4e6],
        }
    )
    before = uk_firm_vat_mix_liability(compose_uk_firm_vat_mix(candidates, source))
    moved = candidates.assign(firm_sic_division=[47, 47, 45, 46, 46, 45])
    after = uk_firm_vat_mix_liability(compose_uk_firm_vat_mix(moved, source))
    np.testing.assert_array_equal(before, after)


def test_tilt_at_sut_weights_returns_the_mix_source_g_row():
    source = read_uk_firm_vat_mix_source(MIX, CONSUMPTION, SUT)
    sut = read_uk_firm_sut_source(SUT)
    components = level.trade_components(MIX, CONSUMPTION, sut)
    row = level.trade_row(components, components.sut_weights)
    g = source.shares.loc["G"]
    for key in ("standard", "reduced", "zero", "exempt", "input_vat_rate"):
        assert close(row[key], float(g[key]), 1e-12), key
    for product, weight in components.sut_weights.items():
        assert close(weight, source.trade[f"weight_{product}"]), product
    sut_rate = level.tilt(
        components, 0.6, {"45": 1, "46": 1, "47": 1}, {"45": 1, "46": 1, "47": 1}, 1.0
    )["rates"]["sut"]
    taxable = float(g["standard"] + g["reduced"] + g["zero"])
    sale = 0.2 * float(g["standard"]) + 0.05 * float(g["reduced"])
    expected = (
        sale - float(g["input_vat_rate"]) * taxable / (taxable + g["exempt"]) * 0.6
    )
    assert close(sut_rate, expected, 1e-12)


# --- R6: Spearman with ties --------------------------------------------------------


def test_spearman_with_ties_hand():
    # Ranks x = (1, 2.5, 2.5, 4), y = (1, 3, 2, 4): rho = 4.5 / sqrt(4.5 x 5).
    assert close(level.spearman([1, 2, 2, 3], [1, 3, 2, 4]), math.sqrt(0.9))
    assert close(level.spearman([3, 2, 1], [1, 2, 3]), -1.0)


# --- R8 and R9: post hoc (P6 ruling, 2026-12-08 15:06 UTC) -------------------------


def test_f_fix_gross_flows_hand():
    # Blocks: X alone; Z alone; "Y W V" (V has no mix row); K unpublished.
    rates = level.section_rates(_shares())
    blocks = pd.DataFrame(
        {
            "sections": ["X", "Z", "Y W V", "K"],
            "target_k": [1_000_000.0, 500_000.0, 2_000_000.0, float("nan")],
            "published": [True, True, True, False],
        },
        index=pd.Index(["X", "Z", "YWV", "K"], name="block"),
    )
    ratio = {"X": 0.6, "Z": 0.5, "Y": 0.4, "W": 0.7, "V": 0.3}
    weight = {"X": 1.0, "Z": 1.0, "Y": 1.0, "W": 3.0, "V": 5.0}
    out = level.f_fix_gross_flows(rates, blocks, ratio, weight)
    a_x = 0.2 * 0.8 + 0.05 * 0.2
    # Block YWV: a = (0.1 x 1 + 0.2 x 3) / 4; i = (0.1 x 0.5 x 0.4 + 0.2 x 1 x 0.7 x 3) / 4.
    a_ywv = (0.1 * 1 + 0.2 * 3) / 4
    i_ywv = (0.1 * 0.5 * 0.4 * 1 + 0.2 * 1.0 * 0.7 * 3) / 4
    output = a_x * 1_000 + 0.0 * 500 + a_ywv * 2_000
    input_tax = 0.1 * 1.0 * 0.6 * 1_000 + 0.2 * 1.0 * 0.5 * 500 + i_ywv * 2_000
    assert close(out["output_tax"], output)
    assert close(out["input_tax"], input_tax)
    assert close(out["net"], output - input_tax)
    assert out["left_out"] == {"YWV": ["V"]}
    assert out["unpublished"] == ["K"]
    assert out["dropped"] == []
    assert close(out["by_block"].loc["YWV", "turnover_m"], 2_000.0)


def test_f_fix_drops_a_block_with_no_section():
    rates = level.section_rates(_shares())
    blocks = pd.DataFrame(
        {"sections": ["X", "V"], "target_k": [1e6, 1e6], "published": [True, True]},
        index=["X", "V"],
    )
    out = level.f_fix_gross_flows(rates, blocks, {"X": 0.5}, {"X": 1.0})
    assert out["dropped"] == ["V"] and out["left_out"] == {"V": ["V"]}
    assert close(out["output_tax"], (0.2 * 0.8 + 0.05 * 0.2) * 1_000)


def test_d6_forward_liability_equals_saved_when_draw_is_the_propensity_split():
    rates = level.section_rates(_shares())
    cells = {
        (BIG, "X"): (500.0, 300.0),
        (BIG, "Z"): (100.0, 60.0),
        (SMALL, "Y"): (40.0, 10.0),
        (BELOW, "X"): (8.0, 5.0),
    }
    index = pd.MultiIndex.from_tuples(list(cells), names=["band", "section"])
    paper, mix, turnover = [], [], []
    for (_, section), (t, ic) in cells.items():
        c = rates.input_rate[section] * rates.recovery_coarse[section]
        paper.append(0.2 * (t - ic))
        mix.append(rates.output_rate[section] * t - c * ic)
        turnover.append(t)
    draw: dict[str, float] = {}
    for (band, _), (t, _) in cells.items():
        draw[band] = draw.get(band, 0.0) + t
    t_cell = {
        "band_section_post": pd.DataFrame(
            {"liability_m": paper, "turnover_m": turnover}, index=index
        )
    }
    tm_cell = {
        "band_section_post": pd.DataFrame(
            {"liability_m": mix, "turnover_m": turnover}, index=index
        ),
        "band_turnover_m": draw,
    }
    out = level.d6_forward_liability(t_cell, tm_cell, rates)
    for band in (BIG, SMALL, BELOW):
        b = out["bands"][band]
        assert close(b["predicted_coarse"], b["saved"])
        assert close(b["predicted_fine"], b["saved"])
        assert abs(b["gap_coarse"]) <= 1e-12
    assert close(out["total"]["predicted_coarse"], sum(mix))
    assert out["no_rate_sections"] == []
