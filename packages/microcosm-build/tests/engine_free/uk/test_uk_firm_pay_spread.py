"""Tier 2 step T5b: pay spread in micro employers and the single-director draw.

R1-R6 of the pre-registration (``tier2-T5b-pay-spread-preregistration.md``):
the default path, a hand table, the identities, errors, determinism and
keying, and the real build at test size, flag on; amendment A-S10's export
check; and the report tool's R7 and R8, exit codes and no-figure rule. T5b's base includes a post
hoc step (T5-ph, after S3).
"""

from __future__ import annotations

import difflib
import importlib.util
import inspect
import json
import math
import sys
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_pay_spread as spread
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount import uk_firm_employee_size_bands
from microcosm.build.uk_runtime.firm_pay_by_size import uk_firm_pay_by_size_groups
from microcosm.build.uk_runtime.firm_pay_distribution import (
    UKFirmPayDistributionSource,
    read_uk_firm_pay_distribution_source,
)
from microcosm.build.uk_runtime.firm_pay_spread import (
    UK_FIRM_T5B_SINGLE_DIRECTOR_SALT,
    UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE,
    UK_FIRM_T5B_SPREAD_SALT,
    apply_uk_firm_pay_spread,
    draw_uk_firm_single_director,
    single_director_draw_for_export,
    uk_firm_pay_spread_curve_keys,
    uk_firm_pay_spread_curves,
    uk_firm_pay_spread_factors,
    uk_firm_pay_spread_micro_mask,
    uk_firm_pay_spread_q,
    uk_firm_single_director_draw,
    uk_firm_single_director_switched_off_sha256,
)
from microcosm.build.uk_runtime.firm_paybill import UKFirmPaybillSource
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from microcosm.build.uk_runtime.firm_table import validate_uk_firm_table
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
KEY = "uk_firm_pay_spread"
CURVE_DIR = FIXTURES / "firm_pay_distribution_2024"

PAYBILL = UKFirmPaybillSource(
    section_mean=MappingProxyType({"C": 30_000.0, "G": 25_000.0, "A": 20_000.0}),
    all_employees_mean=28_000.0,
    unpublished=MappingProxyType({"F": "x"}),
    file="invented.csv",
    sha256="0" * 64,
)

# Curves: C and G fully published, A with no p10 and its top at p80, F none
# (so F takes ALL), ALL fully published.
_FULL = (10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90)


def _curve(scale: float, drop=()) -> MappingProxyType:
    return MappingProxyType(
        {p: scale * (10_000.0 + 400.0 * p) for p in _FULL if p not in drop}
    )


CURVES_SOURCE = UKFirmPayDistributionSource(
    section_percentiles=MappingProxyType(
        {
            "A": _curve(0.7, drop=(10, 90)),
            "C": _curve(1.1),
            "F": MappingProxyType({}),
            "G": _curve(0.9),
            "ALL": _curve(1.0),
        }
    ),
    file="invented.csv",
    sha256="1" * 64,
)
CURVES = uk_firm_pay_spread_curves(CURVES_SOURCE)

# (id, section, status, employees, ons employment, weight, paybill). Paybill is
# employees x a pay level per head that varies across groups.
HAND = [
    (1, "C", 1, 1, 1, 10.0, 30_000.0),
    (2, "C", 1, 3, 3, 5.0, 90_000.0),
    (3, "C", 2, 9, 9, 2.0, 270_000.0),
    (4, "C", 1, 12, 12, 1.0, 360_000.0),  # 10+: untouched
    (5, "C", 5, 4, 4, 3.0, 120_000.0),  # U: untouched
    (6, "G", 7, 2, 2, 4.0, 50_000.0),  # status 7: spread
    (7, "G", 4, 5, 5, 1.0, 125_000.0),  # status 4: spread
    (8, "G", 1, 1, 1, 8.0, 25_000.0),
    (9, "F", 3, 6, 6, 2.0, 168_000.0),  # fallback group, ALL curve
    (10, "F", 1, 1, 1, 6.0, 28_000.0),
    (11, "A", 1, 2, 2, 3.0, 40_000.0),  # A: no p10, top at p80
    (12, "A", 6, 1, 1, 2.0, 20_000.0),  # U
    (13, "C", 1, 0, 0, 5.0, 0.0),  # band 0: untouched
    (14, "C", 1, 1, 2, 4.0, 30_000.0),  # status 1, employment 2: not a candidate
]


def _frame(rows=HAND) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows,
        columns=[
            "firm_id",
            "firm_sic_section",
            "ons_legal_status",
            "firm_employees",
            "ons_employment",
            "firm_weight",
            "firm_paybill",
        ],
    )
    frame["firm_is_single_director_company"] = (frame["ons_legal_status"] == 1) & (
        frame["ons_employment"] == 1
    )
    return frame


def _factors(frame, lam, seed=42):
    return uk_firm_pay_spread_factors(frame, frame, PAYBILL, CURVES, lam=lam, seed=seed)


# --- R2: the hand table and the curve -----------------------------------------


def test_r2_curve_knots_and_mean() -> None:
    a = CURVES["A"]
    assert a.u[0] == 0.0 and a.pay[0] == 0.0
    assert a.percentiles == (20, 25, 30, 40, 50, 60, 70, 75, 80)
    assert a.u[-1] == 1.0 and a.pay[-1] == a.pay[-2]  # flat above p80
    assert "F" not in CURVES  # no published percentile: takes ALL
    keys = uk_firm_pay_spread_curve_keys(
        np.array(["A", "F", "C"], dtype=object), CURVES
    )
    assert list(keys) == ["A", "ALL", "C"]


@pytest.mark.parametrize("key", ["A", "C", "G", "ALL"])
def test_r2_q_has_mean_one(key) -> None:
    curve = CURVES[key]
    grid = (np.arange(2_000_000) + 0.5) / 2_000_000
    assert math.isclose(
        float(uk_firm_pay_spread_q(curve, grid).mean()), 1.0, rel_tol=1e-9
    )
    assert math.isclose(curve.q_max, curve.pay[-1] / curve.mu)


def test_r2_the_real_fixture_curves() -> None:
    curves = uk_firm_pay_spread_curves(read_uk_firm_pay_distribution_source(CURVE_DIR))
    assert "ALL" in curves
    for curve in curves.values():
        assert curve.u[0] == 0.0 and curve.u[-1] == 1.0
        assert curve.mu > 0 and 1.0 < curve.q_max < 3.0


def test_r2_lambda_zero_and_share_one_return_the_inputs_unchanged() -> None:
    frame = _frame()
    new, record = _factors(frame, 0.0)
    assert new is not None
    np.testing.assert_array_equal(new, frame["firm_paybill"].to_numpy())
    assert record["lambda"] == 0.0 and record["spread"] == "none"
    out, _ = apply_uk_firm_pay_spread(frame, frame, PAYBILL, CURVES, lam=0.0, seed=42)
    assert out is frame
    flag, record = uk_firm_single_director_draw(frame, share=1.0, seed=42)
    np.testing.assert_array_equal(flag, frame["firm_is_single_director_company"])
    assert record["switched_off_rows"] == 0
    out, _ = draw_uk_firm_single_director(frame, share=1.0, seed=42)
    assert out is frame


def test_r2_hand_table_spread() -> None:
    frame = _frame()
    new, record = _factors(frame, 0.6)
    status = frame["ons_legal_status"].to_numpy()
    n = frame["firm_employees"].to_numpy()
    micro = uk_firm_pay_spread_micro_mask(status, n)
    assert list(frame["firm_id"][micro]) == [1, 2, 3, 6, 7, 8, 9, 10, 11, 14]
    old = frame["firm_paybill"].to_numpy()
    np.testing.assert_array_equal(new[~micro], old[~micro])
    # row 11 is its group's (A's) only micro row: c_g returns it unchanged
    lone = frame["firm_id"].to_numpy() == 11
    np.testing.assert_allclose(new[lone], old[lone], rtol=1e-15)
    assert (new[micro & ~lone] != old[micro & ~lone]).all()
    # by hand: m = 1 + lam (q(u) - 1), c_g holds the group's weighted paybill
    ids = frame["firm_id"].to_numpy()[micro]
    u = spread.stable_identity_uniforms(ids, seed=42, salt=UK_FIRM_T5B_SPREAD_SALT)
    keys = uk_firm_pay_spread_curve_keys(
        frame["firm_sic_section"].to_numpy(object), CURVES
    )
    groups = uk_firm_pay_by_size_groups(frame, PAYBILL)
    q = np.array(
        [
            uk_firm_pay_spread_q(CURVES[k], np.array([x]))[0]
            for k, x in zip(keys[micro], u, strict=True)
        ]
    )
    m = 1 + 0.6 * (q - 1)
    w = frame["firm_weight"].to_numpy()[micro]
    p = old[micro]
    expected = np.empty_like(p)
    for g in set(groups[micro]):
        at = groups[micro] == g
        c = math.fsum(w[at] * p[at]) / math.fsum(w[at] * p[at] * m[at])
        expected[at] = p[at] * m[at] * c
        assert math.isclose(record["groups"][g]["c"], c, rel_tol=1e-15)
    np.testing.assert_allclose(new[micro], expected, rtol=1e-15)
    assert set(record["groups"]) == {"C", "G", "A", "all_employees"}
    assert record["groups"]["all_employees"]["m_rows"] == 2
    assert record["m_rows"] == int(micro.sum())
    assert record["u_rows"] == 2
    assert record["changed_rows"] == int((new[micro] != old[micro]).sum())
    assert record["changed_rows"] >= int(micro.sum()) - 1
    assert set(record["curves"]) == {"A", "C", "G", "ALL"}


def test_r2_hand_table_draw() -> None:
    frame = _frame()
    flag, record = uk_firm_single_director_draw(frame, share=0.5, seed=7)
    candidates = frame["firm_is_single_director_company"].to_numpy()
    assert list(frame["firm_id"][candidates]) == [1, 8, 10]
    v = spread.stable_identity_uniforms(
        frame["firm_id"].to_numpy()[candidates],
        seed=7,
        salt=UK_FIRM_T5B_SINGLE_DIRECTOR_SALT,
    )
    np.testing.assert_array_equal(flag[candidates], v < 0.5)
    assert not flag[~candidates].any()
    assert record["candidate_rows"] == 3
    assert record["drawn_rows"] + record["switched_off_rows"] == 3
    assert math.isclose(
        record["drawn_weight"] + record["switched_off_weight"],
        record["candidate_weight"],
    )
    assert record["share"] == 0.5


def test_r2_the_constants() -> None:
    assert UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE == 0.9
    assert spread.UK_FIRM_T5B_MICRO_MAX_EMPLOYEES == 9
    assert UK_FIRM_T5B_SPREAD_SALT != UK_FIRM_T5B_SINGLE_DIRECTOR_SALT
    assert "post hoc" in spread.UK_FIRM_PAY_SPREAD_BASE
    assert "in-sample" in spread.UK_FIRM_PAY_SPREAD_EA_COST


# --- R3: identities on random frames ------------------------------------------


def _random(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 400
    sections = rng.choice(["A", "C", "F", "G"], n)
    employees = rng.integers(0, 25, n)
    level = {"A": 20_000.0, "C": 30_000.0, "F": 28_000.0, "G": 25_000.0}
    frame = pd.DataFrame(
        {
            "firm_id": rng.permutation(np.arange(1, 10 * n, 10))[:n],
            "firm_sic_section": sections,
            "ons_legal_status": rng.choice([1, 2, 3, 4, 5, 6, 7], n),
            "firm_employees": employees,
            "ons_employment": employees + rng.integers(0, 2, n),
            "firm_weight": rng.uniform(0.5, 20.0, n),
        }
    )
    frame["firm_paybill"] = frame["firm_employees"] * frame["firm_sic_section"].map(
        level
    )
    frame["firm_is_single_director_company"] = (frame["ons_legal_status"] == 1) & (
        frame["ons_employment"] == 1
    )
    return frame


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("lam", [0.25, 1.0])
def test_r3_identities_on_random_frames(seed, lam) -> None:
    frame = _random(seed)
    new, record = _factors(frame, lam, seed=seed)
    old = frame["firm_paybill"].to_numpy()
    w = frame["firm_weight"].to_numpy()
    status = frame["ons_legal_status"].to_numpy()
    micro = uk_firm_pay_spread_micro_mask(status, frame["firm_employees"].to_numpy())
    np.testing.assert_array_equal(new[~micro], old[~micro])
    assert (new >= 0).all()
    groups = uk_firm_pay_by_size_groups(frame, PAYBILL)
    for g in set(groups):
        at = groups == g
        assert math.isclose(
            math.fsum(w[at] * new[at]), math.fsum(w[at] * old[at]), rel_tol=1e-12
        )
    for g, entry in record["groups"].items():
        assert abs(entry["residual"]) <= 1e-12
        assert entry["m_rows"] == int((micro & (groups == g)).sum())
    assert math.isclose(math.fsum(w * new), math.fsum(w * old), rel_tol=1e-12)
    u = np.isin(status, (5, 6))
    np.testing.assert_array_equal(new[u], old[u])
    flag, _ = uk_firm_single_director_draw(frame, share=0.9, seed=seed)
    rule = frame["firm_is_single_director_company"].to_numpy()
    assert not (flag & ~rule).any()  # only true -> false, only on candidates


def test_r3_nic_convexity_bound() -> None:
    # NIC before EA = 0.138 max(0, P - K0) is convex in P; with every M row
    # above its kink, holding each group's weighted P cannot lower the total.
    frame = _random(3)
    frame["firm_paybill"] = frame["firm_paybill"] + 50_000.0 * (
        frame["firm_employees"] > 0
    )
    new, _ = _factors(frame, 1.0, seed=3)
    old = frame["firm_paybill"].to_numpy()
    w = frame["firm_weight"].to_numpy()
    kink = 9_100.0 * frame["firm_employees"].to_numpy()
    before = math.fsum(w * 0.138 * np.maximum(0.0, old - kink))
    after = math.fsum(w * 0.138 * np.maximum(0.0, new - kink))
    assert after >= before * (1 - 1e-12)


# --- R4: errors ---------------------------------------------------------------


@pytest.mark.parametrize("lam", [-0.01, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_r4_bad_lambda_raises(lam) -> None:
    with pytest.raises(ValueError, match="S4"):
        _factors(_frame(), lam)


@pytest.mark.parametrize("share", [-0.1, 1.1, float("nan"), True])
def test_r4_bad_share_raises(share) -> None:
    with pytest.raises(ValueError, match="share"):
        uk_firm_single_director_draw(_frame(), share=share, seed=1)


@pytest.mark.parametrize(
    "column", ["firm_id", "firm_weight", "ons_legal_status", "firm_paybill"]
)
def test_r4_missing_columns_raise(column) -> None:
    frame = _frame().drop(columns=column)
    with pytest.raises(ValueError, match="needs"):
        uk_firm_pay_spread_factors(frame, _frame(), PAYBILL, CURVES, lam=0.5, seed=1)


def test_r4_ids_must_be_integers_named_once() -> None:
    frame = _frame()
    frame.loc[1, "firm_id"] = 1
    with pytest.raises(ValueError, match="once"):
        _factors(frame, 0.5)
    with pytest.raises(TypeError, match="integer"):
        _factors(_frame().astype({"firm_id": float}), 0.5)


def test_r4_zero_denominator_raises() -> None:
    frame = _frame()
    frame.loc[frame["firm_sic_section"] == "G", "firm_paybill"] = 0.0
    with pytest.raises(ValueError, match="S4: .*group G"):
        _factors(frame, 0.5)


def test_r4_a_falling_or_missing_all_curve_raises() -> None:
    bad = UKFirmPayDistributionSource(
        section_percentiles=MappingProxyType({"C": _curve(1.0)}),
        file="x",
        sha256="2" * 64,
    )
    with pytest.raises(ValueError, match="S4: .*ALL"):
        uk_firm_pay_spread_curves(bad)


def test_r4_pay_rows_must_match() -> None:
    with pytest.raises(ValueError, match="row for row"):
        uk_firm_pay_spread_factors(
            _frame(), _frame().iloc[:3], PAYBILL, CURVES, lam=0.5, seed=1
        )


# --- R5: determinism and keying -----------------------------------------------


def test_r5_determinism_order_subsets_and_no_random_numbers(monkeypatch) -> None:
    frame = _random(5)
    a, _ = _factors(frame, 0.7, seed=11)
    b, _ = _factors(frame, 0.7, seed=11)
    np.testing.assert_array_equal(a, b)
    shuffled = frame.sample(frac=1.0, random_state=1).reset_index(drop=True)
    c, _ = _factors(shuffled, 0.7, seed=11)
    by_id = pd.Series(a, index=frame["firm_id"])
    np.testing.assert_allclose(c, by_id[shuffled["firm_id"]].to_numpy(), rtol=1e-12)
    # B1: the record, extreme-row ids included, does not depend on row order
    _, rec_a = _factors(frame, 0.7, seed=11)
    _, rec_c = _factors(shuffled, 0.7, seed=11)
    for field in (
        "m_min_firm_id",
        "m_max_firm_id",
        "factor_min_firm_id",
        "factor_max_firm_id",
    ):
        assert rec_a[field] == rec_c[field], field
    bad: list[str] = []
    _tool()._compare_records(
        _tool()._jsonable(rec_a), _tool()._jsonable(rec_c), "record", bad
    )
    assert not bad, bad
    # the uniforms are keyed: adding rows changes c_g but not q
    micro = uk_firm_pay_spread_micro_mask(
        frame["ons_legal_status"], frame["firm_employees"]
    )
    ids = frame["firm_id"].to_numpy()[micro]
    u_all = spread.stable_identity_uniforms(ids, seed=11, salt=UK_FIRM_T5B_SPREAD_SALT)
    u_half = spread.stable_identity_uniforms(
        ids[::2], seed=11, salt=UK_FIRM_T5B_SPREAD_SALT
    )
    np.testing.assert_array_equal(u_all[::2], u_half)
    f1, _ = uk_firm_single_director_draw(frame, share=0.9, seed=11)
    f2, _ = uk_firm_single_director_draw(shuffled, share=0.9, seed=11)
    flags = pd.Series(f1, index=frame["firm_id"])
    np.testing.assert_array_equal(f2, flags[shuffled["firm_id"]].to_numpy())

    def refuse(*args, **kwargs):
        raise AssertionError("numpy.random used")

    monkeypatch.setattr(np.random, "default_rng", refuse)
    monkeypatch.setattr(np.random, "random", refuse)
    _factors(frame, 0.7, seed=11)
    uk_firm_single_director_draw(frame, share=0.9, seed=11)


def test_r5_seed_and_salt_matter() -> None:
    frame = _random(6)
    a, _ = _factors(frame, 0.7, seed=1)
    b, _ = _factors(frame, 0.7, seed=2)
    assert not np.array_equal(a, b)


# --- R1 and R6: the real build at test size -------------------------------------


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


# T5-ph's step recipe (section 8), at test size.
RECIPE = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "employment_allowance": True,
    "public_sector_dir": FIXTURES / "firm_public_sector_2025",
    "public_headcount_by_industry_dir": FIXTURES / "firm_public_sector_industry_2025",
    "profit_dir": FIXTURES / "firm_ct_2024",
    "rateable_value_dir": FIXTURES / "firm_rateable_value_2024",
    "pay_distribution_dir": CURVE_DIR,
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
    "pay_by_size_dir": FIXTURES / "firm_pay_by_size_2015",
    "pay_by_size_post_hoc": True,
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

    parameter = inspect.signature(build_uk_firm_dataset).parameters["pay_spread_lambda"]
    assert parameter.default is None
    for name in (
        "apply_uk_firm_pay_spread",
        "draw_uk_firm_single_director",
        "uk_firm_pay_spread_curves",
    ):
        monkeypatch.setattr(firm_build, name, refuse)
    plain = _build(tmp_path, "plain")
    off = _build(tmp_path, "off", pay_spread_lambda=None)
    for receipt in (plain["receipt"], off["receipt"]):
        assert KEY not in receipt
        assert "pay_spread_lambda" not in receipt["config"]
    pd.testing.assert_frame_equal(plain["table"], off["table"])
    strip = ("output",)
    assert {k: v for k, v in plain["receipt"].items() if k not in strip} == {
        k: v for k, v in off["receipt"].items() if k not in strip
    }


@pytest.mark.parametrize(
    ("drop", "match"),
    [
        ({"pay_by_size_dir": None, "pay_by_size_post_hoc": False}, "pay_by_size_dir"),
        ({"pay_distribution_dir": None}, "pay_distribution_dir"),
        ({"employment_allowance_takeup_dir": None}, "employment_allowance_takeup_dir"),
    ],
)
def test_r1_each_dependency_is_needed(tmp_path, drop, match) -> None:
    with pytest.raises(ValueError, match=f"pay_spread_lambda needs {match}"):
        _build(tmp_path, "x", pay_spread_lambda=0.5, **drop)


def test_r1_the_ea_flags_are_needed(tmp_path) -> None:
    with pytest.raises(ValueError, match="needs"):
        _build(
            tmp_path,
            "x",
            pay_spread_lambda=0.5,
            employment_allowance=False,
            employment_allowance_takeup_dir=None,
        )


@pytest.mark.parametrize("lam", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_r1_bad_lambda_is_refused(tmp_path, lam) -> None:
    with pytest.raises(ValueError, match="finite and in"):
        _build(tmp_path, "x", pay_spread_lambda=lam)


def test_r1_another_vintage_is_refused(tmp_path) -> None:
    def other(rules):
        return dataclass_replace_vintage(_config(rules))

    with pytest.raises(ValueError, match="2024-25"):
        _build(tmp_path, "x", config=other, pay_spread_lambda=0.5)


def dataclass_replace_vintage(config: UKFirmGenerationConfig) -> UKFirmGenerationConfig:
    import dataclasses

    return dataclasses.replace(config, data_vintage="2023-24")


IDENTICAL = (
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
    "ons_legal_status",
    "firm_legal_form",
    "firm_is_public_body",
    "firm_is_charity",
    "firm_is_public_sector",
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_is_sme",
    "firm_employees_below_secondary_threshold",
    "firm_employment_allowance_rule_claims",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
    "firm_rateable_value",
)
LISTED = (
    "firm_paybill",
    "firm_mean_pay",
    "firm_paybill_below_secondary_threshold",
    "firm_is_single_director_company",
    "firm_claims_employment_allowance",
)
LAMBDA = 0.6


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    return ~((a == b).to_numpy() | (a.isna() & b.isna()).to_numpy())


@pytest.fixture(scope="module")
def flag_builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t5b")
    return _build(root, "off"), _build(root, "on", pay_spread_lambda=LAMBDA)


def test_r6_the_receipt_carries_the_record(flag_builds) -> None:
    off, on = flag_builds
    record = on["receipt"][KEY]
    assert on["receipt"]["config"]["pay_spread_lambda"] == LAMBDA
    assert record["lambda"] == LAMBDA and record["spread"] == "applied"
    assert record["base"] == spread.UK_FIRM_PAY_SPREAD_BASE
    assert record["single_director"]["share"] == UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE
    assert record["seed"] == 42 and record["single_director"]["seed"] == 42
    assert KEY not in off["receipt"]
    assert off["receipt"]["config"]["pay_by_size_post_hoc"] is True


def test_r6_the_identical_columns_and_the_column_set(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    assert list(ref.columns) == list(step.columns)
    assert set(ref.columns) == set(IDENTICAL) | set(LISTED)
    for column in IDENTICAL:
        assert not _differs(ref, step, column).any(), column


def test_r6_the_loci(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    status = ref["ons_legal_status"].to_numpy()
    n = ref["firm_employees"].to_numpy()
    u = np.isin(status, (5, 6))
    micro = uk_firm_pay_spread_micro_mask(status, n)
    for column in ref.columns:
        assert not (_differs(ref, step, column) & (u | (n >= 10))).any(), column
    pay = _differs(ref, step, "firm_paybill")
    assert pay.any() and not (pay & ~micro).any()
    np.testing.assert_array_equal(_differs(ref, step, "firm_mean_pay"), pay)
    assert not (
        _differs(ref, step, "firm_paybill_below_secondary_threshold") & ~micro
    ).any()
    flag = _differs(ref, step, "firm_is_single_director_company")
    candidates = ref["firm_is_single_director_company"].to_numpy(bool)
    assert flag.any() and not (flag & ~candidates).any()
    assert not step["firm_is_single_director_company"].to_numpy(bool)[flag].any()
    claims = _differs(ref, step, "firm_claims_employment_allowance")
    locus = (
        ref["firm_employment_allowance_rule_claims"].to_numpy(bool)
        & (n >= 1)
        & (n <= 9)
        & ~ref["firm_is_public_body"].to_numpy(bool)
        & ~step["firm_is_single_director_company"].to_numpy(bool)
    )
    assert not (claims & ~locus).any()


def test_r6_groups_are_held(flag_builds) -> None:
    off, on = flag_builds
    ref, step = off["table"], on["table"]
    record = on["receipt"][KEY]
    paybill = firm_build.read_uk_firm_paybill_source(RECIPE["paybill_dir"])
    groups = uk_firm_pay_by_size_groups(ref, paybill)
    micro = uk_firm_pay_spread_micro_mask(
        ref["ons_legal_status"], ref["firm_employees"]
    )
    w = ref["firm_weight"].to_numpy()
    for g, entry in record["groups"].items():
        at = micro & (groups == g)
        a = math.fsum(w[at] * ref["firm_paybill"].to_numpy()[at])
        b = math.fsum(w[at] * step["firm_paybill"].to_numpy()[at])
        assert math.isclose(a, b, rel_tol=1e-12)
        assert math.isclose(entry["paybill_before"], a, rel_tol=1e-12)
        assert entry["m_rows"] == int(at.sum())
    assert math.isclose(
        math.fsum(w * ref["firm_paybill"]),
        math.fsum(w * step["firm_paybill"]),
        rel_tol=1e-12,
    )


# --- Amendment A-S10: the export check ties the flag to the draw -----------------

SD = "firm_is_single_director_company"


def _draw(on) -> dict:
    return on["receipt"][KEY]["single_director"]


def _rule(table: pd.DataFrame) -> np.ndarray:
    return (table["ons_legal_status"].to_numpy() == 1) & (
        table["ons_employment"].to_numpy() == 1
    )


def test_s10_the_record_carries_the_tie(flag_builds) -> None:
    _, on = flag_builds
    draw = _draw(on)
    table = on["table"]
    off = _rule(table) & ~table[SD].to_numpy(bool)
    assert draw["draw"] == "applied"
    assert draw["switched_off_rows"] == int(off.sum()) > 0
    assert draw["switched_off_ids_sha256"] == (
        uk_firm_single_director_switched_off_sha256(table["firm_id"].to_numpy()[off])
    )
    assert single_director_draw_for_export(on["receipt"][KEY]) is draw


def test_s10_the_build_and_its_parquet_validate_with_the_record(flag_builds) -> None:
    _, on = flag_builds
    validate_uk_firm_table(on["table"], single_director_draw=_draw(on))
    # N4: the path the tool and any later caller take, the receipt on disk
    receipt = json.loads(Path(on["receipt_path"]).read_text())
    from_disk = single_director_draw_for_export(receipt[KEY])
    assert from_disk == _draw(on)
    written = pd.read_parquet(on["table_path"])
    validate_uk_firm_table(written, single_director_draw=from_disk)


def test_s10_the_default_path_still_demands_equality(flag_builds) -> None:
    off, on = flag_builds
    validate_uk_firm_table(off["table"])  # the rule, no record
    with pytest.raises(ValueError, match="does not follow"):
        validate_uk_firm_table(on["table"])  # flag a strict subset, no record
    with pytest.raises(ValueError, match="does not follow"):
        validate_uk_firm_table(pd.read_parquet(on["table_path"]))
    # the flag-off table with the flag-on record: nothing was switched off
    with pytest.raises(ValueError, match="draw's record"):
        validate_uk_firm_table(off["table"], single_director_draw=_draw(on))


def test_s10_a_hash_that_does_not_match_the_frame_raises(flag_builds) -> None:
    _, on = flag_builds
    table = on["table"].copy()
    flag = table[SD].to_numpy(bool).copy()
    rule = _rule(table)
    # swap one id: switch one dropped row back on and one kept row off
    flag[np.flatnonzero(rule & ~flag)[0]] = True
    flag[np.flatnonzero(flag)[-1]] = False
    table[SD] = flag
    assert int((rule & ~flag).sum()) == _draw(on)["switched_off_rows"]
    with pytest.raises(ValueError, match="draw's record"):
        validate_uk_firm_table(table, single_director_draw=_draw(on))
    bad = {**_draw(on), "switched_off_ids_sha256": "0" * 64}
    with pytest.raises(ValueError, match="draw's record"):
        validate_uk_firm_table(on["table"], single_director_draw=bad)


def test_s10_a_wrong_count_raises(flag_builds) -> None:
    _, on = flag_builds
    bad = {**_draw(on), "switched_off_rows": _draw(on)["switched_off_rows"] + 1}
    with pytest.raises(ValueError, match="draw's record"):
        validate_uk_firm_table(on["table"], single_director_draw=bad)


@pytest.mark.parametrize("draw", ["none", "Applied", None, "yes"])
def test_s10_a_record_not_applied_raises(flag_builds, draw) -> None:
    _, on = flag_builds
    bad = {**_draw(on), "draw": draw}
    with pytest.raises(ValueError, match="draw 'applied'"):
        validate_uk_firm_table(on["table"], single_director_draw=bad)
    with pytest.raises(ValueError, match="draw 'applied'"):
        validate_uk_firm_table(on["table"], single_director_draw=["applied"])


def test_s10_a_flag_outside_the_rule_raises_even_with_a_matching_tie(
    flag_builds,
) -> None:
    _, on = flag_builds
    table = on["table"].copy()
    flag = table[SD].to_numpy(bool).copy()
    rule = _rule(table)
    flag[np.flatnonzero(~rule)[0]] = True
    table[SD] = flag
    off = rule & ~flag
    tie = {
        **_draw(on),
        "switched_off_rows": int(off.sum()),
        "switched_off_ids_sha256": uk_firm_single_director_switched_off_sha256(
            table["firm_id"].to_numpy()[off]
        ),
    }
    with pytest.raises(ValueError, match="outside the rule"):
        validate_uk_firm_table(table, single_director_draw=tie)


def test_s10_share_one_exports_with_no_record() -> None:
    frame = _frame()
    _, record = uk_firm_single_director_draw(frame, share=1.0, seed=3)
    assert record["draw"] == "none" and record["switched_off_rows"] == 0
    assert single_director_draw_for_export({"single_director": record}) is None
    assert single_director_draw_for_export(None) is None
    _, applied = uk_firm_single_director_draw(frame, share=0.5, seed=3)
    assert applied["draw"] == "applied"
    assert single_director_draw_for_export({"single_director": applied}) is applied


def test_r6_the_10_49_and_50_plus_takeup_bands_are_identical(flag_builds) -> None:
    off, on = flag_builds
    a = off["receipt"]["uk_firm_employment_allowance_takeup"]
    b = on["receipt"]["uk_firm_employment_allowance_takeup"]
    bands_a = {row["band"]: row for row in a["bands"]}
    bands_b = {row["band"]: row for row in b["bands"]}
    assert set(bands_a) == set(bands_b) and "1-9" in bands_a
    for band in bands_a:
        if band != "1-9":
            assert bands_a[band] == bands_b[band], band


@cache
def _t5_tool():
    path = PATHS.repository / "tools" / "report_uk_firm_pay_by_size.py"
    spec = importlib.util.spec_from_file_location("_t5_tool_for_t5b", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_r6_stage0_on_the_flag_off_table_equals_the_build(flag_builds) -> None:
    off, on = flag_builds
    t5 = _t5_tool()
    ref, step = off["table"], on["table"]
    paybill = firm_build.read_uk_firm_paybill_source(RECIPE["paybill_dir"])
    curve_source = read_uk_firm_pay_distribution_source(CURVE_DIR)
    new, _ = uk_firm_pay_spread_factors(
        ref, ref, paybill, uk_firm_pay_spread_curves(curve_source), lam=LAMBDA, seed=42
    )
    sources = t5.read_sources(t5.PAY_BY_SIZE_DIR, post_hoc=True)
    out = ref.copy()
    out["firm_paybill"] = new
    out["firm_mean_pay"] = t5._mean_pay(new, ref["firm_employees"].to_numpy())
    out["firm_paybill_below_secondary_threshold"] = np.minimum(
        t5._below_uncapped(ref, sources["pay_distribution"]), new
    )
    flag, _ = uk_firm_single_director_draw(
        ref, share=UK_FIRM_T5B_SINGLE_DIRECTOR_SHARE, seed=42
    )
    out["firm_is_single_director_company"] = flag
    claims, _ = t5.takeup_draw(out, sources, 42)
    out["firm_claims_employment_allowance"] = claims
    for column in LISTED:
        if column in (
            "firm_paybill",
            "firm_mean_pay",
            "firm_paybill_below_secondary_threshold",
        ):
            np.testing.assert_allclose(
                out[column].to_numpy(np.float64),
                step[column].to_numpy(np.float64),
                rtol=1e-12,
                err_msg=column,
            )
        else:
            np.testing.assert_array_equal(
                out[column].to_numpy(bool), step[column].to_numpy(bool), err_msg=column
            )


def test_r6_stage0_record_takeup_taxes_and_keys_equal_the_build(flag_builds) -> None:
    """B2: P5's and P7's premise on a real flag-on build at test size, by the
    tool's own path: the record (ints exact, floats 1e-12), the take-up record
    and the tax totals (1e-9), and section 9's receipt key lists."""

    off, on = flag_builds
    tool = _tool()
    t5 = _t5_tool()
    sources = tool.read_sources()
    ctx = tool.make_context(42, off["table"], off["receipt"], sources)
    ev = tool.evaluate(ctx, sources, LAMBDA, tool.SHARE, full=True)
    bad: list[str] = []
    tool._compare_records(
        tool._jsonable(on["receipt"][KEY]), tool._jsonable(ev["record"]), KEY, bad
    )
    assert not bad, bad
    bad = []
    tool._compare_records(
        tool._jsonable(on["receipt"][tool.TAKEUP]),
        tool._jsonable(ev["take"]),
        tool.TAKEUP,
        bad,
        tol=1e-9,
    )
    assert not bad, bad
    assert not t5._tax_tie(t5._taxes(on["table"]), ev["taxes"], 1e-9)
    p7 = tool.p7(off["receipt"], on["receipt"], on["table"], LAMBDA)
    assert p7["holds"], p7


# --- The report tool (R7, R8, exit codes, the no-figure rule, key lists) --------
# No test here reads a build: every table and diff is synthetic.

REPOSITORY = PATHS.repository
TOOL_NAME = "report_uk_firm_pay_spread"


def _tool():
    if TOOL_NAME in sys.modules:
        return sys.modules[TOOL_NAME]
    spec = importlib.util.spec_from_file_location(
        TOOL_NAME, REPOSITORY / "tools" / f"{TOOL_NAME}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _floats(value) -> list:
    if isinstance(value, dict):
        return [f for v in value.values() for f in _floats(v)]
    if isinstance(value, list | tuple):
        return [f for v in value for f in _floats(v)]
    return [value] if isinstance(value, float) else []


def _safe_argv(tmp_path: Path, *extra: str) -> list[str]:
    """Temporary paths for every path argument (never the real builds)."""

    for name in ("t5ph", "builds", "out", "notes"):
        (tmp_path / name).mkdir(exist_ok=True)
    return [
        "--t5ph-builds",
        str(tmp_path / "t5ph"),
        "--out",
        str(tmp_path / "out"),
        "--notes",
        str(tmp_path / "notes"),
        "--expected",
        str(tmp_path / "out" / "expected.json"),
        "--t5ph-results",
        str(tmp_path / "t5ph-results.json"),
        *extra,
    ]


# --- R8: the root-find on a synthetic f ------------------------------------------------

TARGET = 3.3e9


def _counting(f):
    calls: list[Fraction] = []

    def wrapped(lam):
        calls.append(lam)
        return f(lam)

    return wrapped, calls


def test_r8_decreasing_f_brackets_bisects_and_rounds() -> None:
    tool = _tool()
    root = 0.4321
    f, calls = _counting(lambda lam: TARGET + 1e9 * (root - float(lam)))
    rf = tool.root_find(f, TARGET)
    assert rf["bracket"] == [0.4, 0.45]
    assert rf["label"] == "closed"
    lo, hi = rf["final interval"]
    assert hi - lo <= 0.001
    exact = [Fraction(x) for x in rf["final interval exact"]]
    assert exact[1] - exact[0] <= Fraction(1, 1000)
    assert rf["lambda*"] == float(tool.round_half_even((exact[0] + exact[1]) / 2))
    assert abs(rf["lambda*"] - root) <= 0.001
    assert rf["lambda*"] == round(rf["lambda*"], 3)
    assert len(rf["path"]) == 6 and len(calls) == 27  # 21 grid + 6 bisections
    assert [Fraction(i, 20) for i in range(21)] == calls[:21]
    assert rf["monotone on the grid"] and rf["unexpected"] == []


def test_r8_bisection_keeps_the_bracketing_condition() -> None:
    tool = _tool()
    f = lambda lam: TARGET + 1e9 * (0.7777 - float(lam))  # noqa: E731
    rf = tool.root_find(f, TARGET)
    lo, hi = (Fraction(x) for x in rf["final interval exact"])
    assert f(lo) > TARGET >= f(hi)
    assert rf["bracket"] == [0.75, 0.8]


def test_r8_grid_point_exactly_at_the_target_closes_the_interval() -> None:
    tool = _tool()
    values = {Fraction(i, 20): 5e9 - i * 1e8 for i in range(21)}
    values[Fraction(6, 20)] = TARGET  # f(0.30) == target: crossing (0.25, 0.30]
    rf = tool.root_find(lambda lam: values.get(lam, TARGET), TARGET)
    assert rf["bracket"] == [0.25, 0.3]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Fraction(4375, 10000), Fraction(438, 1000)),  # tie, 7 odd -> up
        (Fraction(4385, 10000), Fraction(438, 1000)),  # tie, 8 even -> stays
        (Fraction(1, 16), Fraction(62, 1000)),  # 0.0625 -> 0.062
        (Fraction(25, 10000), Fraction(2, 1000)),  # 0.0025 -> 0.002
        (Fraction(35, 10000), Fraction(4, 1000)),  # 0.0035 -> 0.004
        (Fraction(43251, 100000), Fraction(433, 1000)),
        (Fraction(43249, 100000), Fraction(432, 1000)),
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(1)),
    ],
)
def test_r8_rounding_is_half_to_even_on_the_exact_value(value, expected) -> None:
    assert _tool().round_half_even(value) == expected


def test_r8_f1_above_target_gives_lambda_one_labelled() -> None:
    tool = _tool()
    rf = tool.root_find(lambda lam: TARGET + 1e9 * (1.5 - float(lam)), TARGET)
    assert rf["lambda*"] == 1.0
    assert rf["label"] == "at the end of its range"
    assert rf["path"] == [] and rf["bracket"] is None
    assert any("lambda* = 1" in u for u in rf["unexpected"])


def test_r8_f0_at_or_below_target_is_s6() -> None:
    tool = _tool()
    for start in (TARGET, TARGET - 1.0):
        with pytest.raises(tool.StopError) as info:
            tool.root_find(lambda lam, s=start: s - float(lam), TARGET)
        assert info.value.code == "S6"


def test_r8_non_monotone_f_takes_the_smallest_crossing_and_is_unexpected() -> None:
    tool = _tool()
    # Falls through the target at 0.30, rises above it at 0.50, crosses again
    # at about 0.80, and ends above it.
    knots = [(0.0, 5e9), (0.3, 3.2e9), (0.5, 4e9), (0.8, 3.0e9), (1.0, 3.6e9)]

    def f(lam):
        x = float(lam)
        return float(np.interp(x, [k[0] for k in knots], [k[1] for k in knots]))

    rf = tool.root_find(f, TARGET)
    assert not rf["monotone on the grid"]
    assert rf["bracket"][1] <= 0.3
    assert rf["lambda*"] < 0.3
    assert any("not non-increasing" in u for u in rf["unexpected"])
    assert any("f(1) is above the target" in u for u in rf["unexpected"])


def test_r8_an_evaluation_error_is_s6_and_s4_stays_s4() -> None:
    tool = _tool()

    def boom(lam):
        raise RuntimeError("no")

    def s4(lam):
        raise ValueError("S4: UK firm pay spread lambda must be finite")

    with pytest.raises(tool.StopError) as info:
        tool.root_find(boom, TARGET)
    assert info.value.code == "S6"
    with pytest.raises(tool.StopError) as info:
        tool.root_find(s4, TARGET)
    assert info.value.code == "S4"
    with pytest.raises(tool.StopError) as info:
        tool.root_find(lambda lam: math.nan, TARGET)
    assert info.value.code == "S6"


def test_m5_m6_interpolation() -> None:
    tool = _tool()
    pairs = [(i / 20, 5e9 - i * 1e8) for i in range(21)]  # 3.3e9 at 0.85
    got = tool.interpolate_crossing(pairs, TARGET)
    assert got["label"] == "interpolated"
    assert got["lambda*(s)"] == pytest.approx(0.85, abs=1e-12)
    above = tool.interpolate_crossing([(i / 20, 4e9) for i in range(21)], TARGET)
    assert above == {"lambda*(s)": 1.0, "label": "at the end of its range"}
    below = tool.interpolate_crossing([(i / 20, 3e9) for i in range(21)], TARGET)
    assert below["lambda*(s)"] is None


def test_root_find_constants_are_the_pre_registered_ones() -> None:
    tool = _tool()
    assert tool.GRID == tuple(Fraction(i, 20) for i in range(21))
    assert tool.BISECTION_TOL == Fraction(1, 1000)
    assert tool.LAMBDA_DP == 3
    assert tool.HMRC_COST == 3_300_000_000.0 == tool.TARGET
    assert tool.T1_RANGE == (2_805_000_000.0, 3_795_000_000.0)
    assert tool.SHARE == 0.9
    assert tool.MEMO_SHARES == {"M5": 0.5, "M6": 1.0}


# --- exit codes: 0, 2 and 3 only --------------------------------------------------------


def test_exit_bad_arguments_is_2(tmp_path) -> None:
    assert _tool().main(["--no-such-flag"]) == 2


def test_exit_build_mode_needs_builds(tmp_path) -> None:
    assert _tool().main(_safe_argv(tmp_path)) == 2


@pytest.mark.parametrize("mode", ["expect", "builds"])
@pytest.mark.parametrize(
    "error", [RuntimeError, KeyError, ValueError, ZeroDivisionError]
)
def test_exit_any_exception_is_2_never_1(tmp_path, monkeypatch, mode, error) -> None:
    tool = _tool()

    def raise_(args):
        raise error("synthetic")

    monkeypatch.setattr(tool, "run_expect", raise_)
    monkeypatch.setattr(tool, "run_builds", raise_)
    extra = ["--expect"] if mode == "expect" else ["--builds", str(tmp_path / "builds")]
    assert tool.main(_safe_argv(tmp_path, *extra)) == 2


@pytest.mark.parametrize("code", [0, 2, 3])
def test_exit_codes_pass_through(tmp_path, monkeypatch, code) -> None:
    tool = _tool()
    monkeypatch.setattr(tool, "run_expect", lambda args: code)
    assert tool.main(_safe_argv(tmp_path, "--expect")) == code


def test_expect_refuses_a_dirty_tree(tmp_path, monkeypatch) -> None:
    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (False, " M x", "abc"))
    monkeypatch.setattr(tool, "r7", lambda: pytest.fail("R7 ran on a dirty tree"))
    assert tool.main(_safe_argv(tmp_path, "--expect")) == 2
    assert list((tmp_path / "out").iterdir()) == []


def test_expect_stop_writes_nothing(tmp_path, monkeypatch, capsys) -> None:
    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "abc"))
    monkeypatch.setattr(tool, "r7", lambda: {"holds": True})

    def stop():
        raise tool.StopError("S5", "synthetic")

    monkeypatch.setattr(tool, "read_sources", stop)
    assert tool.main(_safe_argv(tmp_path, "--expect")) == 2
    assert "stop S5" in capsys.readouterr().out
    assert list((tmp_path / "out").iterdir()) == []
    assert list((tmp_path / "notes").iterdir()) == []


def test_expect_reproduction_stop_writes_nothing(tmp_path, monkeypatch) -> None:
    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "abc"))
    monkeypatch.setattr(tool, "r7", lambda: {"holds": True})
    monkeypatch.setattr(tool, "read_sources", lambda: {"sha256": {}})
    (tmp_path / "t5ph-results.json").write_text("{}")

    def pinned(seed, folder):
        raise tool.StopError("S5", f"seed {seed}: T5-ph step pins differ")

    monkeypatch.setattr(tool, "load_pinned", pinned)
    # The results file differs from its pin first: S5 either way, exit 2.
    assert tool.main(_safe_argv(tmp_path, "--expect")) == 2
    assert list((tmp_path / "out").iterdir()) == []


def test_build_mode_refuses_arm_d_when_stage_0_does_not_permit_it(
    tmp_path, monkeypatch
) -> None:
    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "abc"))
    monkeypatch.setattr(tool, "r7", lambda: {"holds": True})
    monkeypatch.setattr(tool, "make_builds", lambda *a, **k: pytest.fail("arm D built"))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "expected.json").write_text(
        json.dumps(
            {
                "outcome": "passes",
                "arm D (M1) T2 and T3 hold on every seed": True,
                "lambda*": {"value": 0.5},
                "written": "2026-01-01T00:00:00Z",
            }
        )
    )
    argv = _safe_argv(tmp_path, "--builds", str(tmp_path / "builds"), "--arm-d")
    assert tool.main(argv) == 2


def test_arm_d_permission_rule() -> None:
    tool = _tool()
    ok = {"arm D (M1) T2 and T3 hold on every seed": True}
    assert tool.arm_d_permitted({**ok, "outcome": "fails (T1 only)"})
    assert tool.arm_d_permitted({**ok, "outcome": "fails"})
    assert not tool.arm_d_permitted({**ok, "outcome": "passes"})
    assert not tool.arm_d_permitted(
        {"outcome": "fails", "arm D (M1) T2 and T3 hold on every seed": False}
    )


# --- T lines and the outcome --------------------------------------------------------------


def _tax(cost, claimants, band19, band1049, nic):
    return {
        "components": {
            "ea": {
                "cost": cost,
                "claimants": claimants,
                "claimants_by_employee_band": {"1-9": band19, "10-49": band1049},
            },
            "nic": {"ni_before_allowance": nic},
        }
    }


def test_t_lines_read_the_doubles_bands_and_classify_the_outcome() -> None:
    tool = _tool()
    ref = _tax(5.77e9, 1_214_000, 1_048_000, 165_000, 106.0e9)
    good = _tax(3.3e9, 1_214_000, 1_048_000, 165_000, 106.5e9)
    t = tool.t_lines(ref, good)
    assert set(t) == {"T1", "T2(a)", "T2(b) 1-9", "T2(b) 10-49", "T3", "passes"}
    assert t["passes"]
    t1_only = tool.t_lines(ref, _tax(4.0e9, 1_214_000, 1_048_000, 165_000, 106.5e9))
    assert not t1_only["T1"]["passes"] and t1_only["T2(a)"]["passes"]
    # N1: section 12's row needs lambda* = 1 and every T1 miss above the band
    assert tool.outcome({42: t, 43: t1_only}, 1.0) == "fails (T1 only)"
    assert tool.t1_unexpected({42: t, 43: t1_only}, 1.0) == []
    assert tool.outcome({42: t, 43: t1_only}, 0.8) == "fails"
    assert tool.t1_unexpected({42: t, 43: t1_only}, 0.8)
    assert tool.outcome({42: t, 43: t1_only}) == "fails"
    low = tool.t_lines(ref, _tax(2.5e9, 1_214_000, 1_048_000, 165_000, 106.5e9))
    assert not low["T1"]["passes"]
    assert tool.outcome({42: low}, 1.0) == "fails"
    assert tool.t1_unexpected({42: low}, 1.0)
    # Zero-liability drawn claimants: the doubles' 1-9 band falls by 3%.
    t2 = tool.t_lines(ref, _tax(3.3e9, 1_190_000, 1_016_000, 165_000, 106.5e9))
    assert not t2["T2(b) 1-9"]["passes"]
    assert tool.outcome({42: t, 43: t2}) == "fails"
    t3 = tool.t_lines(ref, _tax(3.3e9, 1_214_000, 1_048_000, 165_000, 108.0e9))
    assert not t3["T3"]["passes"]
    assert tool.outcome({42: t}) == "passes"
    arm = tool.t_lines(
        ref, _tax(5.6e9, 1_214_000, 1_048_000, 165_000, 106.0e9), arm_d=True
    )
    assert "T1" not in arm and arm["passes"]


def test_status_carries_the_labels() -> None:
    tool = _tool()
    text = tool.status_text("passes", arm_d=False, lam=1.0)
    assert "at the end of its range" in text
    assert "base includes a post hoc step (T5-ph, after S3)" in text
    assert "in-sample" in text
    assert tool.status_text("fails", arm_d=True, lam=0.4).startswith("T5b arm D fails")


# --- no figure after a failed P condition -------------------------------------------------


def test_a_failed_p_condition_prints_no_figure() -> None:
    tool = _tool()
    out = {
        "R7": {"holds": True},
        "stage 0 unexpected": ["stage 0: a sealed item"],
        "unexpected": ["seed 42: figure = 1.234 outside twice"],
        "P": {
            42: {
                "P6": {
                    "holds": False,
                    "detail": {"group C": {"ref": 1.5, "step": 1.6, "holds": False}},
                },
                "P8": {
                    "holds": True,
                    "u_holds": True,
                    "levy_holds": True,
                    "detail": {"x identical": True, "rows": 3, "gap": 3.25e-9},
                },
            }
        },
        "provenance": {
            "lambda*": 0.437,
            "builds": {"42/step": {"seconds": 81.5, "sha256": "ab"}},
        },
        "lambda*": {"value": 0.437, "exact": "437/1000"},
        "root-find": {"grid": [[0.0, 5.77e9]], "path": [[0.4125, 3.31e9]]},
        "curve table": {"ALL": {"mu": 31234.5}},
        "decomposition": {42: {"(c)": {"ea.cost": 3.29e9}}},
        "memos": {42: {"M2": 3.6e9}},
        "figures": {42: {"a": 1.0}},
        "T": {42: {}},
        "ranges": [{"value": 1.0}],
        "taxes": {42: {}},
        "records": {42: {}},
        "public Q artefacts": {42: {}},
        "coverage": {42: {"x": 2.0}},
        "directions": {42: {"x": -1.5}},
    }
    tool.strip_figures(out)
    for key in tool.FIGURE_BLOCKS:
        assert key not in out
    assert out["unexpected"] == ["stage 0: a sealed item"]
    assert _floats(out) == []
    assert out["P"][42]["P8"]["detail"]["rows"] == 3
    out["status"] = "T5b not run"
    text = tool.render(out)
    for value in ("0.437", "1.234", "1.5", "3.25e-09", "5770000000", "31234", "81.5"):
        assert value not in text


def test_figures_follow_every_p_condition() -> None:
    """Phase 1 (every P, every seed) precedes phase 2 (figures)."""

    text = inspect.getsource(_tool().run_builds)
    phase1, phase2 = text.index("Phase 1"), text.index("Phase 2")
    assert phase1 < text.index("all_hold = all(") < phase2
    for figure in (
        "figures(\n",
        "coverage.coverage_values(",
        "unexpected_items(",
        'out["lambda*"] = ',
        'out["decomposition"]',
    ):
        assert text.index(figure) > phase2
    assert text.index("p3(ref, step)") < text.index("p5(")
    assert text.index("locus_violations(") < text.index("Phase 1")


# --- R7 and amendment A-S10 -----------------------------------------------------------------

BASE_TABLE = '''"""firm_table stand-in."""

import numpy as np

CONSTANT = 1


def other(df):
    return df


def _validate_employment_allowance_columns(df):
    for column in df:
        check(column)


def to_policyengine_uk_firm_table(firms, *, threshold_k):
    table = firms
    validate_uk_firm_table(table)
    return table


def validate_uk_firm_table(df):
    for group in groups:
        group.validate(df)
'''


def _udiff(a: str, b: str) -> str:
    return "".join(
        difflib.unified_diff(
            a.splitlines(keepends=True), b.splitlines(keepends=True), "a", "b", n=0
        )
    )


def test_r7_firm_table_hunks_inside_the_three_functions_hold() -> None:
    tool = _tool()
    work = (
        BASE_TABLE.replace(
            "def _validate_employment_allowance_columns(df):",
            "def _validate_employment_allowance_columns(\n"
            "    df, *, single_director_draw=None\n):\n"
            '    """New docstring."""\n',
        )
        .replace(
            "    validate_uk_firm_table(table)\n",
            "    validate_uk_firm_table(table, single_director_draw=single_director_draw)\n",
        )
        .replace(
            "def validate_uk_firm_table(df):",
            "def validate_uk_firm_table(df, *, single_director_draw=None):",
        )
        .replace(
            "        check(column)\n",
            "        check(column)\n        if single_director_draw is not None:\n"
            "            continue\n",
        )
    )
    got = tool.firm_table_hunks(BASE_TABLE, work, _udiff(BASE_TABLE, work))
    assert got["holds"], got


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("CONSTANT = 1\n", "CONSTANT = 2\n"),
        ("import numpy as np\n", "import numpy as np\nimport hashlib\n"),
        ("    return df\n", "    return df.copy()\n"),
        ("def other(df):\n", "def other(df, *, extra=None):\n"),
    ],
)
def test_r7_firm_table_hunks_outside_the_three_functions_fail(old, new) -> None:
    tool = _tool()
    work = BASE_TABLE.replace(old, new)
    got = tool.firm_table_hunks(BASE_TABLE, work, _udiff(BASE_TABLE, work))
    assert not got["holds"]
    assert got["hunks outside the three functions"]


def test_r7_firm_table_new_function_fails() -> None:
    tool = _tool()
    work = BASE_TABLE + "\n\ndef added():\n    return 1\n"
    assert not tool.firm_table_hunks(BASE_TABLE, work, _udiff(BASE_TABLE, work))[
        "holds"
    ]


BASE_BUILD = """def build_uk_firm_dataset():
    x = 1
    if takeup_dir is not None:
        rule_table = to_policyengine_uk_firm_table(
            firms, threshold_k=float(result.config.vat_threshold)
        )
    table = to_policyengine_uk_firm_table(
        firms, threshold_k=float(result.config.vat_threshold)
    )
    validate_uk_firm_table(table)
    written = read(path)
    validate_uk_firm_table(written)
    return table
"""
WRITTEN = (
    "    validate_uk_firm_table(written, single_director_draw=single_director_draw)\n"
)
GOOD_BUILD = (
    """def build_uk_firm_dataset():
    x = 1
    single_director_draw = single_director_draw_for_export(pay_spread_record)
    if takeup_dir is not None:
        rule_table = to_policyengine_uk_firm_table(
            firms,
            threshold_k=float(result.config.vat_threshold),
            single_director_draw=single_director_draw,
        )
    table = to_policyengine_uk_firm_table(
        firms,
        threshold_k=float(result.config.vat_threshold),
        single_director_draw=single_director_draw,
    )
    validate_uk_firm_table(table, single_director_draw=single_director_draw)
    written = read(path)
"""
    + WRITTEN
    + """    if pay_spread_record is not None:
        receipt["uk_firm_pay_spread"] = pay_spread_record
    return table
"""
)


def test_r7_firm_build_exactly_the_four_call_sites_change() -> None:
    tool = _tool()
    got = tool.firm_build_hunks(_udiff(BASE_BUILD, GOOD_BUILD))
    assert got["holds"], got
    assert len(got["call sites changed"]) == 4
    assert {
        form: got["call sites changed"].count(form)
        for form in tool.FIRM_BUILD_CALL_SITES
    } == tool.FIRM_BUILD_CALL_SITE_COUNTS


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("    x = 1\n", "    x = 2\n"),  # another removed line
        (WRITTEN, "    validate_uk_firm_table(written, strict=True)\n"),
        (WRITTEN, "    validate_uk_firm_table(table, single_director_draw=d)\n"),
        (WRITTEN, "    validate_uk_firm_table(written)\n"),  # a site left as it was
        (WRITTEN, ""),  # a call site removed
        ("    return table\n", "    return written\n"),
    ],
)
def test_r7_firm_build_other_changes_fail(old, new) -> None:
    tool = _tool()
    assert GOOD_BUILD.count(old) == 1
    work = GOOD_BUILD.replace(old, new)
    assert not tool.firm_build_hunks(_udiff(BASE_BUILD, work))["holds"]


def test_r7_firm_build_the_take_up_site_left_unchanged_fails() -> None:
    tool = _tool()
    work = GOOD_BUILD.replace(
        """        rule_table = to_policyengine_uk_firm_table(
            firms,
            threshold_k=float(result.config.vat_threshold),
            single_director_draw=single_director_draw,
        )
""",
        """        rule_table = to_policyengine_uk_firm_table(
            firms, threshold_k=float(result.config.vat_threshold)
        )
""",
    )
    got = tool.firm_build_hunks(_udiff(BASE_BUILD, work))
    assert not got["holds"]
    assert any("expected exactly" in line for line in got["detail"])


def test_r7_firm_build_a_merged_insertion_after_a_call_site_holds() -> None:
    tool = _tool()
    work = GOOD_BUILD.replace(WRITTEN, WRITTEN + "    y = 1\n")
    assert tool.firm_build_hunks(_udiff(BASE_BUILD, work))["holds"]


def test_r7_firm_build_pure_insertions_hold() -> None:
    tool = _tool()
    work = GOOD_BUILD.replace("    x = 1\n", "    x = 1\n    y = 2\n    z = 3\n")
    assert tool.firm_build_hunks(_udiff(BASE_BUILD, work))["holds"]


def test_drop_keyword() -> None:
    tool = _tool()
    assert tool.drop_keyword("f(a,single_director_draw=g(x,y))") == "f(a)"
    assert tool.drop_keyword("a,b=1,single_director_draw=s,") == "a,b=1"
    assert tool.drop_keyword("f(single_director_draw=s,a)") == "f(a)"
    assert tool.drop_keyword("f(a)") == "f(a)"


class _FakeGit:
    def __init__(self, changed, untracked=(), table=None, build=None):
        self.changed, self.untracked = list(changed), list(untracked)
        self.table, self.build = (
            table or (BASE_TABLE, BASE_TABLE),
            build
            or (
                BASE_BUILD,
                BASE_BUILD,
            ),
        )

    def __call__(self, *args):
        tool = _tool()
        if args[:2] == ("diff", "--name-only"):
            return "\n".join(self.changed)
        if args[0] == "ls-files":
            return "\n".join(self.untracked)
        if args[0] == "show":
            return self.table[0]
        if args[:2] == ("diff", "-U0"):
            path = args[-1]
            if path == tool.FIRM_TABLE:
                return _udiff(*self.table)
            return _udiff(*self.build)
        raise AssertionError(args)

    def read(self, path):
        return self.table[1]


def test_r7_allowed_list_holds_with_good_hunks() -> None:
    tool = _tool()
    work_table = BASE_TABLE.replace(
        "def validate_uk_firm_table(df):",
        "def validate_uk_firm_table(df, *, single_director_draw=None):",
    )
    fake = _FakeGit(
        tool.ALLOWED_CHANGES,
        table=(BASE_TABLE, work_table),
        build=(BASE_BUILD, GOOD_BUILD),
    )
    got = tool.r7(fake, fake.read)
    assert got["holds"], got
    assert got["firm_table.py (A-S10)"]["holds"]
    assert got["firm_build.py (A-S10)"]["holds"]


@pytest.mark.parametrize(
    "path",
    [
        "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_tax_doubles.py",
        "packages/microcosm-build/src/microcosm/build/uk_runtime/firm_pay_by_size.py",
        "packages/microcosm-build/src/microcosm/build/stochastic_assignment.py",
        "tools/report_uk_firm_pay_by_size.py",
        "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_build.py",
        "packages/microcosm-build/tests/fixtures/uk/firm_pay_distribution_2024/x.csv",
        ".github/workflows/ci.yml",
        "README.md",
    ],
)
def test_r7_a_file_off_the_list_fails(path) -> None:
    tool = _tool()
    fake = _FakeGit([*tool.ALLOWED_CHANGES[:4], path])
    assert not tool.r7(fake, fake.read)["holds"]


def test_r7_an_untracked_file_counts() -> None:
    tool = _tool()
    fake = _FakeGit([], untracked=["tools/scratch.py"])
    got = tool.r7(fake, fake.read)
    assert not got["holds"] and got["outside_allowed"] == ["tools/scratch.py"]


def test_r7_a_bad_firm_table_hunk_fails_r7() -> None:
    tool = _tool()
    work = BASE_TABLE.replace("CONSTANT = 1\n", "CONSTANT = 2\n")
    fake = _FakeGit([tool.FIRM_TABLE], table=(BASE_TABLE, work))
    assert not tool.r7(fake, fake.read)["holds"]


def test_r7_lists_are_section_6s() -> None:
    tool = _tool()
    src = "packages/microcosm-build/src/microcosm/build/uk_runtime"
    assert set(tool.ALLOWED_CHANGES) == {
        f"{src}/firm_pay_spread.py",
        "packages/microcosm-build/tests/engine_free/uk/test_uk_firm_pay_spread.py",
        "tools/report_uk_firm_pay_spread.py",
        "changelog.d/1705-uk-firm-pay-spread.added.md",
        f"{src}/firm_build.py",
        f"{src}/firm_table.py",
        "tools/build_uk_firms.py",
        "docs/firm-support-plan.md",
    }
    assert tool.BASE_COMMIT == "59a9c4668"
    assert not set(tool.ALLOWED_CHANGES) & set(tool.MUST_NOT_CHANGE)
    for name in (
        "firm_pay_by_size",
        "firm_employment_allowance_takeup",
        "firm_tax_doubles",
    ):
        assert f"{src}/{name}.py" in tool.MUST_NOT_CHANGE
    assert tool.FIRM_TABLE_FUNCTIONS == (
        "to_policyengine_uk_firm_table",
        "validate_uk_firm_table",
        "_validate_employment_allowance_columns",
    )


# --- section 9's columns and receipt key lists ------------------------------------------


def test_section_9_column_lists() -> None:
    tool = _tool()
    assert len(tool.IDENTICAL_COLUMNS) == 37 == len(set(tool.IDENTICAL_COLUMNS))
    assert tool.LISTED_COLUMNS == (
        "firm_paybill",
        "firm_mean_pay",
        "firm_paybill_below_secondary_threshold",
        "firm_is_single_director_company",
        "firm_claims_employment_allowance",
    )
    assert not set(tool.IDENTICAL_COLUMNS) & set(tool.LISTED_COLUMNS)
    assert set(tool.LOCI) == set(tool.LISTED_COLUMNS)
    assert "apprenticeship_levy" not in tool.DOUBLES_MAY_DIFFER
    assert "inputs" not in tool.RECEIPT_MAY_DIFFER
    assert "uk_firm_pay_by_size" not in tool.RECEIPT_MAY_DIFFER


def test_p3_catch_all_stops_on_an_unlisted_column() -> None:
    tool = _tool()
    ref = pd.DataFrame(
        {c: np.arange(3) for c in (*tool.IDENTICAL_COLUMNS, *tool.LISTED_COLUMNS)}
    )
    step = ref.copy()
    step["firm_paybill"] = [9, 9, 9]
    assert tool.p3(ref, step)["holds"]
    step["firm_rateable_value"] = [0, 1, 7]
    got = tool.p3(ref, step)
    assert not got["holds"]
    assert (
        got["detail"]["unlisted columns differing"]["firm_rateable_value"]["rows"] == 1
    )


def _receipts():
    band = lambda label, v: {  # noqa: E731
        "band": label,
        "weighted_eligible": v,
        "eligible_rows": 3,
        "propensity": 0.8,
        "weighted_claimants": v * 0.8,
        "capped": False,
        "cap_shortfall": 0.0,
        "hmrc_claimants": 1.0,
    }
    ref = {
        "seed": 42,
        "config": {"seed": 42, "pay_by_size": True},
        "inputs": {"pay_distribution": {"a.csv": "sha"}},
        "output": {"sha256": "r", "weighted_paybill_gbp": 100.0, "rows": 3},
        "uk_firm_headcount": {"paybill_vs_bpe_employees_x_ashe_mean": 1.0, "x": 2},
        "uk_firm_paybill_in_frame": [{"paybill": 100.0}],
        "uk_firm_paybill_anchor": {"ratio": 1.0},
        "uk_firm_pay_distribution": {
            "weighted_employees_below": 5.0,
            "weighted_paybill_below_gbp": 10.0,
        },
        "uk_firm_employment_allowance": {
            "status": "s",
            "weighted_firms_where_true": {
                "firm_claims_employment_allowance": 1.0,
                "firm_is_single_director_company": 1.0,
            },
        },
        "uk_firm_employment_allowance_takeup": {
            "bands": [band("1-9", 10.0), band("10-49", 5.0), band("50+", 0.0)],
            "weighted_eligible": 15.0,
            "weighted_claimants": 12.0,
            "weighted_rule_claimants": 20.0,
            "rule_claimants_ineligible_weighted": {
                "single_director_company": 1.0,
                "proxy_nic_over_limit": 0.0,
                "public_body": 2.0,
            },
            "rule_claimants_ineligible_weighted_total": 3.0,
            "held_out": {"sector": {"rows": []}},
        },
        "uk_firm_pay_by_size": {"k": 1.0},
        "calibration": {"a": 1},
    }
    return ref


def _step_receipt(ref, lam=0.5):
    step = json.loads(json.dumps(ref))
    step["config"]["pay_spread_lambda"] = lam
    step["uk_firm_pay_spread"] = {"lambda": lam}
    step["output"]["sha256"] = "s"
    step["uk_firm_pay_distribution"]["weighted_paybill_below_gbp"] = 9.5
    ea = step["uk_firm_employment_allowance"]["weighted_firms_where_true"]
    ea["firm_claims_employment_allowance"] = 2.0
    ea["firm_is_single_director_company"] = 0.0
    take = step["uk_firm_employment_allowance_takeup"]
    take["bands"][0]["weighted_eligible"] = 11.0
    take["bands"][0]["propensity"] = 0.7
    take["weighted_eligible"] = 16.0
    take["rule_claimants_ineligible_weighted"]["single_director_company"] = 0.0
    take["rule_claimants_ineligible_weighted_total"] = 2.0
    take["held_out"] = {"sector": {"rows": [1]}}
    return step


def _step_table():
    return pd.DataFrame(
        {
            "firm_weight": [1.0, 1.0, 1.0],
            "firm_claims_employment_allowance": [True, True, False],
            "firm_is_single_director_company": [False, False, False],
        }
    )


def test_p7_receipt_key_lists_hold_for_the_allowed_differences() -> None:
    tool = _tool()
    ref = _receipts()
    got = tool.p7(ref, _step_receipt(ref), _step_table(), 0.5)
    assert got["holds"], got


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s["inputs"].update(pay_spread={"x": "y"}),
        lambda s: s["uk_firm_pay_by_size"].update(k=1.1),
        lambda s: s["calibration"].update(a=2),
        lambda s: s["config"].update(pay_spread_lambda=0.4),
        lambda s: s["config"].update(seed=43),
        lambda s: s["uk_firm_employment_allowance_takeup"]["bands"][1].update(
            weighted_claimants=1.0
        ),
        lambda s: s["uk_firm_employment_allowance_takeup"]["bands"][2].update(
            propensity=0.1
        ),
        lambda s: s["uk_firm_employment_allowance_takeup"]["bands"][0].update(
            hmrc_claimants=2.0
        ),
        lambda s: s["uk_firm_employment_allowance_takeup"].update(
            weighted_rule_claimants=21.0
        ),
        lambda s: s["uk_firm_employment_allowance_takeup"][
            "rule_claimants_ineligible_weighted"
        ].update(public_body=3.0),
        lambda s: s["uk_firm_pay_distribution"].update(weighted_employees_below=6.0),
        lambda s: s["uk_firm_employment_allowance"].update(status="t"),
        lambda s: s["uk_firm_employment_allowance"]["weighted_firms_where_true"].update(
            firm_claims_employment_allowance=3.0
        ),
        lambda s: s["output"].update(rows=4),
        lambda s: s["output"].update(weighted_paybill_gbp=100.0001),
        lambda s: s["uk_firm_headcount"].update(x=3),
        lambda s: s.pop("uk_firm_pay_spread"),
    ],
)
def test_p7_any_other_difference_fails(mutate) -> None:
    tool = _tool()
    ref = _receipts()
    step = _step_receipt(ref)
    mutate(step)
    assert not tool.p7(ref, step, _step_table(), 0.5)["holds"]


def test_p7_arm_d_lambda_zero() -> None:
    tool = _tool()
    ref = _receipts()
    step = _step_receipt(ref, lam=0.0)
    step["uk_firm_pay_distribution"]["weighted_paybill_below_gbp"] = 10.0
    assert tool.p7(ref, step, _step_table(), 0.0)["holds"]
    assert not tool.p7(ref, step, _step_table(), 0.5)["holds"]


# --- the decomposition block on a tiny synthetic table ------------------------------------


def _synthetic_table() -> pd.DataFrame:
    rows = []
    fid = 100
    spec = [
        # (status, ons_employment, employees, section, count)
        (1, 1, 1, "G", 12),  # one-employee companies (candidates)
        (1, 3, 3, "C", 6),
        (1, 8, 8, "F", 5),
        (2, 4, 3, "G", 4),  # sole proprietors with employees
        (3, 6, 5, "N", 3),
        (7, 1, 1, "S", 3),
        (4, 4, 4, "Q", 2),  # status 4 in M
        (5, 3, 3, "O", 3),  # U in M's size range: untouched
        (1, 25, 25, "C", 3),  # 10+ untouched
        (1, 0, 0, "M", 2),  # band 0
    ]
    for status, employment, employees, section, count in spec:
        for i in range(count):
            fid += 7
            pay = employees * (26_000.0 + 1_000.0 * (i % 3))
            rows.append(
                {
                    "firm_id": fid,
                    "firm_weight": 50.0 + i,
                    "base_weight": 40.0,
                    "ons_legal_status": status,
                    "ons_employment": employment,
                    "firm_employees": employees,
                    "firm_sic_section": section,
                    "firm_paybill": pay,
                    "firm_mean_pay": pay / employees if employees else 0.0,
                    "firm_employees_below_secondary_threshold": 1
                    if employees > 2
                    else 0,
                    "firm_paybill_below_secondary_threshold": 0.0,
                    "firm_is_single_director_company": status == 1 and employment == 1,
                    "firm_employment_allowance_rule_claims": not (
                        status == 2 and employment <= 1
                    ),
                    "firm_claims_employment_allowance": True,
                    "firm_is_public_body": status in (4, 5, 6),
                    "firm_is_charity": False,
                    "firm_region": "LONDON",
                    "firm_turnover": 1e5,
                }
            )
    table = pd.DataFrame(rows)
    table["firm_employee_size_band"] = uk_firm_employee_size_bands(
        table["firm_employees"].to_numpy()
    )
    return table


@pytest.fixture(scope="module")
def synthetic_stage0():
    tool = _tool()
    sources = tool.read_sources()  # committed fixtures only
    table = _synthetic_table()
    table["firm_paybill_below_secondary_threshold"] = np.minimum(
        tool.t5._below_uncapped(table, sources["pay_distribution"]),
        table["firm_paybill"].to_numpy(),
    )
    claims, take = tool.t5.takeup_draw(table, sources, 42)
    table["firm_claims_employment_allowance"] = claims
    w = table["firm_weight"].to_numpy()
    paybill = float((w * table["firm_paybill"].to_numpy()).sum())
    receipt = {
        "seed": 42,
        "output": {"weighted_paybill_gbp": paybill},
        "uk_firm_headcount": {"paybill_vs_bpe_employees_x_ashe_mean": 0.95},
        tool.TAKEUP: take,
    }
    ctx = tool.make_context(42, table, receipt, sources)
    f0 = tool.evaluate(ctx, sources, 0.0, tool.SHARE)["summary"]["ea.cost"]
    f1 = tool.evaluate(ctx, sources, 1.0, tool.SHARE)["summary"]["ea.cost"]
    mp = pytest.MonkeyPatch()
    if not f1 < f0:
        pytest.skip("the synthetic f does not fall; no crossing to test")
    mp.setattr(tool, "TARGET", (f0 + f1) / 2)
    try:
        out = tool.stage0({42: ctx}, sources, None)
    finally:
        mp.undo()
    return tool, ctx, out


def test_decomposition_block_shape(synthetic_stage0) -> None:
    tool, ctx, out = synthetic_stage0
    seed = out["seeds"]["42"]
    d = seed["decomposition"]
    assert set(d) == {
        "(a) draw alone: lambda 0, s 0.9",
        "(b) spread alone: lambda*, s 1",
        "(c) both: lambda*, s 0.9",
        "ref (T5-ph step)",
        "label",
    }
    keys = {
        "ea.cost",
        "ea.claimants",
        "ea.claimants 1-9",
        "ea.claimants 10-49",
        "nic.ni_before_allowance",
        "levy.total",
    }
    for name, line in d.items():
        if name != "label":
            assert set(line) == keys
    assert d["(c) both: lambda*, s 0.9"] == tool.decomposition_line(
        seed["sealed"]["tax totals"]
    )
    assert d["(a) draw alone: lambda 0, s 0.9"] == tool.decomposition_line(
        seed["M1 (arm D)"]["tax totals"]
    )
    assert seed["M1 (arm D)"]["lambda"] == 0.0 and seed["M1 (arm D)"]["share"] == 0.9
    assert seed["sealed"]["share"] == 0.9
    assert seed["M2 (spread only)"]["record"]["single_director"]["draw"] == "none"
    assert seed["sealed"]["record"]["single_director"]["draw"] == "applied"
    assert "T1" not in seed["M1 (arm D)"]["T"] and "T1" in seed["sealed"]["T"]
    # Arm D: columns 1-3 identical to ref.
    frame = out["_frames"]["M1 (arm D)"][42]
    for c in (
        "firm_paybill",
        "firm_mean_pay",
        "firm_paybill_below_secondary_threshold",
    ):
        np.testing.assert_allclose(
            frame[c].to_numpy(np.float64), ctx.table[c].to_numpy(np.float64), rtol=1e-12
        )
    assert list(frame.columns) == ["firm_id", *tool.LISTED_COLUMNS]


def test_stage0_seals_the_root_find_and_memos(synthetic_stage0) -> None:
    tool, ctx, out = synthetic_stage0
    star = out["lambda*"]
    assert 0 < star["value"] <= 1
    assert star["value"] == round(star["value"], 3)
    assert len(out["M3 grid (s 0.9)"]) == 21
    assert len(out["M5 grid (s 0.5)"]) == 21 and len(out["M6 grid (s 1.0)"]) == 21
    assert set(out["M5 / M6 (lambda*(s) by interpolation)"]) == {"M5", "M6"}
    assert set(out["M7 curve table"]) >= {"ALL"}
    seed = out["seeds"]["42"]
    for key in (
        "M4 (published-mean shape)",
        "M8 (HMRC's implied 1-9 mean)",
        "NIC kink on ref",
        "levy bound",
    ):
        assert key in seed
    rec = seed["sealed"]["record"]
    assert rec["lambda"] == star["value"]
    # U and 10+ rows untouched; the flag only true to false on candidates.
    exp = seed["sealed"]["_expected"]
    keep = ~ctx.micro
    np.testing.assert_array_equal(
        exp["firm_paybill"].to_numpy()[keep], ctx.table["firm_paybill"].to_numpy()[keep]
    )
    rule = tool.rule_flag(ctx.table)
    assert not np.any(exp["firm_is_single_director_company"].to_numpy() & ~rule)
    assert {d for d, _ in tool.DIRECTIONS} == set(seed["sealed"]["directions"])
    names = {r["figure"] for r in seed["sealed"]["ranges"]}
    assert names == set(tool.FIGURE_RANGES)
    arm_names = {r["figure"] for r in seed["M1 (arm D)"]["ranges"]}
    assert arm_names == set(tool.FIGURE_RANGES) - set(tool.ARM_D_SKIP)
    json.dumps(
        tool._jsonable({k: v for k, v in out.items() if k != "_frames"}), default=str
    )
    assert isinstance(out["unexpected"], list)


def test_reproduction_on_the_synthetic_table(synthetic_stage0) -> None:
    """(b), (c), (d) and (f) hold on a table the pipeline wrote itself."""

    tool, ctx, _ = synthetic_stage0
    sources = tool.read_sources()
    ident = tool.evaluate(ctx, sources, 0.0, 1.0, full=True)
    np.testing.assert_array_equal(
        ident["expected"]["firm_paybill"].to_numpy(),
        ctx.table["firm_paybill"].to_numpy(),
    )
    np.testing.assert_array_equal(
        ident["expected"]["firm_claims_employment_allowance"].to_numpy(),
        ctx.table["firm_claims_employment_allowance"].to_numpy(),
    )
    assert ident["record"]["spread"] == "none"
    assert ident["record"]["single_director"]["draw"] == "none"


def test_run_expect_writes_after_everything_and_seals_hashes(
    tmp_path, monkeypatch, synthetic_stage0
) -> None:
    """Stage 0's write path on the synthetic table (no build is read)."""

    import argparse

    tool, ctx, out = synthetic_stage0
    target = out["target"]
    monkeypatch.setattr(tool, "TARGET", target)
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "abc"))
    monkeypatch.setattr(tool, "r7", lambda: {"holds": True})
    monkeypatch.setattr(tool, "p10", lambda receipt=None: {"holds": True})
    monkeypatch.setattr(
        tool, "load_pinned", lambda seed, folder: (ctx.table, dict(ctx.receipt))
    )
    monkeypatch.setattr(
        tool, "reproduce", lambda c, s, curves=None: {"holds": True, "synthetic": 1}
    )
    (tmp_path / "notes").mkdir()
    results = tmp_path / "t5ph-results.json"
    results.write_text("{}")
    monkeypatch.setattr(tool, "T5PH_RESULTS_SHA256", tool.sha256_file(results))
    real_stage0 = tool.stage0
    # The synthetic table has no T5-ph tax record to tie P9 to.
    monkeypatch.setattr(tool, "stage0", lambda c, s, t5ph: real_stage0(c, s, None))
    args = argparse.Namespace(
        out=tmp_path / "out",
        notes=tmp_path / "notes",
        seeds=[42],
        t5ph_builds=tmp_path / "none",
        t5ph_results=results,
    )
    code = tool.run_expect(args)
    assert code in (0, 3)
    written = json.loads((tmp_path / "out" / "expected.json").read_text())
    assert written["lambda*"]["value"] == out["lambda*"]["value"]
    assert written["started"] < written["written"]
    for block in ("sealed", "M1 (arm D)"):
        entry = written["per-row files"][block]["42"]
        path = tmp_path / "out" / entry["file"]
        assert tool.sha256_file(path) == entry["sha256"]
        assert list(pd.read_parquet(path).columns) == ["firm_id", *tool.LISTED_COLUMNS]
    assert "decomposition" in written["seeds"]["42"]
    assert "_expected" not in written["seeds"]["42"]["sealed"]
    notes = sorted(p.name for p in (tmp_path / "notes").iterdir())
    assert notes == sorted(
        [
            "tier2-T5b-expected.json",
            "tier2-T5b-expected_rows_seed42.parquet",
            "tier2-T5b-expected_rows_armD_seed42.parquet",
            "tier2-T5b-stage0.md",
        ]
    )
    assert code == (0 if written["T1-T3 hold on every seed"] else 3)


def test_expect_without_the_t5ph_results_is_s5(tmp_path, monkeypatch, capsys) -> None:
    import argparse

    tool = _tool()
    monkeypatch.setattr(tool, "clean_tree", lambda: (True, "", "abc"))
    monkeypatch.setattr(tool, "r7", lambda: {"holds": True})
    monkeypatch.setattr(tool, "read_sources", lambda: {"sha256": {}})
    for results in (None, tmp_path / "missing.json"):
        args = argparse.Namespace(
            out=tmp_path / "out",
            notes=tmp_path / "notes",
            seeds=[42],
            t5ph_builds=tmp_path / "none",
            t5ph_results=results,
        )
        assert tool.run_expect(args) == 2
        assert "stop S5" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
