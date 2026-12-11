"""Pay level by employer size band (tier 2 step T5).

Conditions R1-R6 and R8 of the T5 pre-registration (notes folder,
``tier2-T5-pay-by-size-preregistration.md``; Opus, standing in for Fable).
R7 is checked by the report tool. No test reads the committed T5 fixture or
the ONS workbook: every source and workbook here is synthetic, with invented
values.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import json
import math
import struct
import sys
from functools import cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_pay_by_size as pay_by_size
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount import uk_firm_employee_size_bands
from microcosm.build.uk_runtime.firm_pay_by_size import (
    UK_FIRM_PAY_BY_SIZE_ASHE_BANDS,
    UK_FIRM_PAY_BY_SIZE_FILE,
    UK_FIRM_PAY_BY_SIZE_PERIODS,
    UK_FIRM_PAY_BY_SIZE_ROWS,
    UK_FIRM_PAY_BY_SIZE_WINDOW,
    UKFirmPayBySizeSource,
    apply_uk_firm_pay_by_size,
    read_uk_firm_pay_by_size_source,
    uk_firm_pay_by_size_checks,
    uk_firm_pay_by_size_factors,
)
from microcosm.build.uk_runtime.firm_paybill import UKFirmPaybillSource
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
TOOL = PATHS.repository / "tools" / "extract_uk_firm_ashe_size_table.py"
KEY = "uk_firm_pay_by_size"
BANDS = UK_FIRM_PAY_BY_SIZE_ASHE_BANDS

# --- invented relativities and sources ----------------------------------------

#: Invented relativities for the hand table (not ASHE's).
RHO = dict(zip(BANDS, (0.8, 0.9, 1.0, 1.1, 1.2, 1.25, 1.5), strict=True))


def _source(rho=RHO) -> UKFirmPayBySizeSource:
    return UKFirmPayBySizeSource(
        rho=MappingProxyType(dict(rho)),
        ratios=MappingProxyType(
            {
                b: MappingProxyType({y: rho[b] for y in UK_FIRM_PAY_BY_SIZE_PERIODS})
                for b in BANDS
            }
        ),
        means=MappingProxyType({}),
        medians=MappingProxyType({}),
        shares=MappingProxyType({b: 100 / 7 for b in BANDS}),
        all_share=None,
        checks=MappingProxyType({}),
        file="invented.csv",
        sha256="0" * 64,
    )


PAYBILL = UKFirmPaybillSource(
    section_mean=MappingProxyType({"C": 30_000.0, "G": 25_000.0}),
    all_employees_mean=28_000.0,
    unpublished=MappingProxyType({"F": "x"}),
    file="invented.csv",
    sha256="0" * 64,
)

# --- R2: the hand table --------------------------------------------------------

# (id, section, status, employees, weight, paybill). Paybill is employees x the
# group's mean (C 30,000, G 25,000, fallback 28,000), as at the hook; the U
# row in C is off that rule on purpose (U is never read).
HAND = [
    # Group C: K rows in four ASHE bands (statuses 1, 3, 4, 7).
    (1, "C", 1, 5, 2.0, 150_000.0),  # below_20
    (2, "C", 3, 30, 1.0, 900_000.0),  # 20_49
    (3, "C", 1, 150, 1.0, 4_500_000.0),  # 100_249
    (4, "C", 4, 1200, 0.5, 36_000_000.0),  # 1000_plus, a public corporation
    (5, "C", 7, 10, 1.0, 300_000.0),  # below_20, a non-profit
    (6, "C", 5, 2000, 1.0, 61_234_567.0),  # U, in frame
    (7, "C", 1, 0, 3.0, 0.0),  # band 0
    # Group G: every K row in 20_49.
    (8, "G", 1, 20, 1.0, 500_000.0),
    (9, "G", 2, 40, 3.0, 1_000_000.0),
    (10, "G", 6, 50, 1.0, 1_250_000.0),  # U, out of frame
    # The fallback group: an unpublished section and UNKNOWN.
    (11, "F", 1, 60, 1.0, 1_680_000.0),  # 50_99
    (12, "UNKNOWN", 1, 300, 2.0, 8_400_000.0),  # 250_499
    (13, "F", 5, 0, 1.0, 0.0),  # U with no employees
]
# By hand: group C, sum w n = 10 + 30 + 150 + 600 + 10 = 800 and
# sum w n rho = 8 + 27 + 165 + 900 + 8 = 1108, so k = 800 / 1108 = 200 / 277.
# Group G: one band, so phi = 1. Fallback: sum w n = 60 + 600 = 660 and
# sum w n rho = 60 + 720 = 780, so k = 11 / 13.
K_C, K_F = 200 / 277, 11 / 13
HAND_PHI = {
    1: K_C * 0.8,
    2: K_C * 0.9,
    3: K_C * 1.1,
    4: K_C * 1.5,
    5: K_C * 0.8,
    6: 1.0,
    7: 1.0,
    8: 1.0,
    9: 1.0,
    10: 1.0,
    11: K_F * 1.0,
    12: K_F * 1.2,
    13: 1.0,
}


def _frame(rows=HAND) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows,
        columns=[
            "source_firm_id",
            "firm_sic_section",
            "ons_legal_status",
            "firm_employees",
            "firm_weight",
            "firm_paybill",
        ],
    )
    frame["firm_id"] = frame["source_firm_id"] * 10
    return frame


def _hand():
    frame = _frame()
    phi, record = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    return frame, phi, record


def test_r2_hand_table_factors() -> None:
    frame, phi, _ = _hand()
    for i, value in zip(frame["source_firm_id"], phi, strict=True):
        assert math.isclose(value, HAND_PHI[i], rel_tol=1e-12, abs_tol=0), i
    # Exactly 1 off K and in the one-band group (bit for bit).
    for i in (6, 7, 8, 9, 10, 13):
        assert phi[frame.index[frame["source_firm_id"] == i][0]] == 1.0


def test_r2_hand_table_record() -> None:
    _, _, record = _hand()
    assert set(record["groups"]) == {"C", "G", "all_employees"}
    assert math.isclose(record["groups"]["C"]["k"], K_C, rel_tol=1e-12)
    assert math.isclose(record["groups"]["all_employees"]["k"], K_F, rel_tol=1e-12)
    assert math.isclose(record["groups"]["G"]["k"], 1 / 0.9, rel_tol=1e-12)
    assert record["groups"]["C"]["k_rows"] == 5
    assert record["groups"]["G"]["k_rows"] == 2
    assert record["groups"]["all_employees"]["k_rows"] == 2
    assert record["groups"]["C"]["k_employees"] == 800.0
    assert record["k_rows"] == 9
    assert record["changed_rows"] == 7
    assert record["u_rows"] == 3
    assert record["bands"]["below_20"]["k_rows"] == 2
    assert record["bands"]["50_99"]["k_rows"] == 1
    assert record["bands"]["500_999"]["k_rows"] == 0
    assert record["bands"]["500_999"]["phi_min"] is None
    assert record["phi_max_source_firm_id"] == 4
    assert record["phi_min_source_firm_id"] in (1, 5)
    assert record["draws"] == "none"
    assert record["weights"] == "unchanged"


def test_r2_apply_sets_only_the_paybill() -> None:
    frame, phi, _ = _hand()
    out, _ = apply_uk_firm_pay_by_size(frame, frame, PAYBILL, _source())
    expected = frame["firm_paybill"].to_numpy() * phi
    np.testing.assert_allclose(out["firm_paybill"], expected, rtol=1e-15)
    pd.testing.assert_frame_equal(
        out.drop(columns="firm_paybill"), frame.drop(columns="firm_paybill")
    )


# --- R3: the identities --------------------------------------------------------


def _random(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 400
    sections = rng.choice(["C", "G", "F", "UNKNOWN", "M"], n)
    employees = rng.choice([0, 1, 3, 7, 15, 30, 70, 150, 220, 400, 800, 1500, 6000], n)
    status = rng.choice([1, 2, 3, 4, 5, 6, 7], n)
    weight = rng.uniform(0.1, 50.0, n)
    # As at the hook: employees x the group's mean (U rows are off it).
    mean = np.array(
        [PAYBILL.section_mean.get(s, PAYBILL.all_employees_mean) for s in sections]
    )
    pay = employees * mean
    public = np.isin(status, (5, 6))
    pay[public] *= rng.uniform(0.5, 2.0, int(public.sum()))
    return _frame(
        list(
            zip(
                range(1, n + 1),
                sections,
                status,
                employees,
                weight,
                pay,
                strict=True,
            )
        )
    )


def _groups(frame: pd.DataFrame) -> np.ndarray:
    return pay_by_size.uk_firm_pay_by_size_groups(frame, PAYBILL)


@pytest.mark.parametrize("seed", range(12))
def test_r3_identities_on_random_frames(seed) -> None:
    frame = _random(seed)
    out, record = apply_uk_firm_pay_by_size(frame, frame, PAYBILL, _source())
    phi = out["firm_paybill"].to_numpy() / np.where(
        frame["firm_paybill"] > 0, frame["firm_paybill"], 1
    )
    w = frame["firm_weight"].to_numpy()
    u = frame["ons_legal_status"].isin([5, 6]).to_numpy()
    k = (~u) & (frame["firm_employees"].to_numpy() >= 1)
    groups = _groups(frame)
    for g in set(groups[k]):
        m = k & (groups == g)
        before = math.fsum(w[m] * frame["firm_paybill"].to_numpy()[m])
        after = math.fsum(w[m] * out["firm_paybill"].to_numpy()[m])
        assert abs(after - before) <= 1e-12 * before
        assert math.isclose(record["groups"][g]["paybill_after"], after, rel_tol=1e-12)
    # Total paybill held.
    assert math.isclose(
        math.fsum(w * out["firm_paybill"]),
        math.fsum(w * frame["firm_paybill"]),
        rel_tol=1e-12,
    )
    # U and rows with no employees are bit-identical.
    np.testing.assert_array_equal(
        out["firm_paybill"].to_numpy()[~k], frame["firm_paybill"].to_numpy()[~k]
    )
    # Relativities within a group follow rho.
    bands = uk_firm_employee_size_bands(frame["firm_employees"].to_numpy())
    ashe = np.array(
        [pay_by_size.UK_FIRM_PAY_BY_SIZE_BAND_MAP.get(b, "") for b in bands]
    )
    phi_k, _ = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    for g in set(groups[k]):
        rows = np.flatnonzero(k & (groups == g))
        a = rows[0]
        for b in rows[1:]:
            assert math.isclose(
                phi_k[a] / phi_k[b], RHO[ashe[a]] / RHO[ashe[b]], rel_tol=1e-12
            )
    # Nothing but the paybill changes.
    pd.testing.assert_frame_equal(
        out.drop(columns="firm_paybill"), frame.drop(columns="firm_paybill")
    )
    del phi


def test_r3_the_hold_rests_on_pay_per_head_constant_within_a_group() -> None:
    """k_g = sum(w n) / sum(w n rho) holds a group's paybill because, at the
    hook, paybill is employees x the group's mean. Off that precondition the
    factors are unchanged but the group's paybill moves (stated, not a stop)."""

    frame = _frame()
    varied = frame.assign(
        firm_paybill=frame["firm_paybill"] * np.linspace(0.8, 1.2, len(frame))
    )
    a, _ = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    b, record = uk_firm_pay_by_size_factors(varied, varied, PAYBILL, _source())
    np.testing.assert_array_equal(a, b)
    assert abs(record["groups"]["C"]["residual"]) > 1e-6


def test_r3_band_read_equals_the_export_helper() -> None:
    frame = _random(3)
    _, record = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    bands = uk_firm_employee_size_bands(frame["firm_employees"].to_numpy())
    k = (~frame["ons_legal_status"].isin([5, 6])) & (frame["firm_employees"] >= 1)
    for b in BANDS:
        expected = sum(
            1
            for band, keyed in zip(bands, k, strict=True)
            if keyed and pay_by_size.UK_FIRM_PAY_BY_SIZE_BAND_MAP.get(band) == b
        )
        assert record["bands"][b]["k_rows"] == expected


def test_r3_generator_rows_give_the_same_factors() -> None:
    """pay_rows as the build passes them (employment, sic_code) agree."""

    frame = _frame()
    codes = {"C": 10, "G": 47, "F": 41, "UNKNOWN": 0}
    rows = pd.DataFrame(
        {
            "employment": frame["firm_employees"],
            "sic_code": frame["firm_sic_section"].map(codes),
        }
    )
    a, _ = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    b, _ = uk_firm_pay_by_size_factors(frame, rows, PAYBILL, _source())
    np.testing.assert_array_equal(a, b)


# --- R4: errors ------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_r4_bad_rho_raises(value) -> None:
    frame = _frame()
    rho = {**RHO, "50_99": value}
    with pytest.raises(ValueError, match="S4"):
        uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source(rho))


def test_r4_unmapped_band_raises(monkeypatch) -> None:
    frame = _frame()
    mapping = dict(pay_by_size.UK_FIRM_PAY_BY_SIZE_BAND_MAP)
    del mapping["1000+"]
    monkeypatch.setattr(pay_by_size, "UK_FIRM_PAY_BY_SIZE_BAND_MAP", mapping)
    with pytest.raises(ValueError, match="S4.*unmapped"):
        uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())


def test_r4_zero_denominator_raises() -> None:
    rows = [(1, "C", 1, 5, 0.0, 100.0), (2, "C", 1, 30, 0.0, 900.0)]
    frame = _frame(rows)
    with pytest.raises(ValueError, match="S4.*denominator"):
        uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())


@pytest.mark.parametrize(
    "column", ["firm_weight", "ons_legal_status", "firm_paybill", "source_firm_id"]
)
def test_r4_missing_columns_raise(column) -> None:
    frame = _frame()
    with pytest.raises(ValueError, match=column):
        uk_firm_pay_by_size_factors(
            frame.drop(columns=column), frame, PAYBILL, _source()
        )


def test_r4_pay_rows_without_employees_raise() -> None:
    frame = _frame()
    with pytest.raises(ValueError, match="needs firm_employees"):
        uk_firm_pay_by_size_factors(
            frame, frame.drop(columns="firm_employees"), PAYBILL, _source()
        )


# Invented fixture values: the all-employees mean per period and a band factor.
ALL_MEAN = {y: 400.0 + 7.0 * i for i, y in enumerate(UK_FIRM_PAY_BY_SIZE_PERIODS)}
FACTOR = dict(zip(BANDS, (0.75, 0.88, 0.95, 1.0, 1.06, 1.12, 1.25), strict=True))
SHARE = dict(zip(BANDS, (30.0, 12.0, 8.0, 10.0, 7.0, 7.0, 26.0), strict=True))


def _wiggle(band: str, period: str) -> float:
    return 0.002 * ((UK_FIRM_PAY_BY_SIZE_PERIODS.index(period) + BANDS.index(band)) % 5)


def _fixture_rows(
    factor=FACTOR, share=SHARE, wiggle=_wiggle, all_share="100.0"
) -> list[list[str]]:
    rows = []
    for key in UK_FIRM_PAY_BY_SIZE_ROWS:
        for y in UK_FIRM_PAY_BY_SIZE_PERIODS:
            value = ALL_MEAN[y] * (
                1.0 if key == "all" else factor[key] + wiggle(key, y)
            )
            rows.append(["mean_weekly_gbp", key, y, repr(value), ""])
    for key in UK_FIRM_PAY_BY_SIZE_ROWS:
        value = 380.0 * (1.0 if key == "all" else factor[key])
        rows.append(["median_weekly_gbp", key, "2015p", repr(value), ""])
    for key in UK_FIRM_PAY_BY_SIZE_ROWS:
        value = all_share if key == "all" else repr(share[key])
        rows.append(["jobs_share_percent", key, "2015", value, ""])
    return rows


def _write_fixture(folder: Path, rows=None, columns=None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rows = _fixture_rows() if rows is None else rows
    columns = columns or ["statistic", "band", "period", "value", "marker"]
    lines = [",".join(columns)] + [
        ",".join(f'"{c}"' if "," in c else c for c in r) for r in rows
    ]
    (folder / UK_FIRM_PAY_BY_SIZE_FILE).write_text("\n".join(lines) + "\n")
    return folder


def test_r4_reader_accepts_the_synthetic_fixture(tmp_path) -> None:
    source = read_uk_firm_pay_by_size_source(_write_fixture(tmp_path / "f"))
    assert set(source.rho) == set(BANDS)
    for b in BANDS:
        expected = (
            math.fsum(FACTOR[b] + _wiggle(b, y) for y in UK_FIRM_PAY_BY_SIZE_WINDOW) / 5
        )
        assert math.isclose(source.rho[b], expected, rel_tol=1e-12)
    assert source.all_share == 100.0
    assert all(source.checks[e]["holds"] for e in ("E1", "E2", "E3", "E4"))
    assert source.file == UK_FIRM_PAY_BY_SIZE_FILE


def _edit(rows, stat, band, period, value=None, marker=None):
    out = [list(r) for r in rows]
    for r in out:
        if r[:3] == [stat, band, period]:
            if value is not None:
                r[3] = value
            if marker is not None:
                r[4] = marker
    return out


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda r: r[:-1], "S2.*rows"),
        (lambda r: r[1:] + r[:1], "S2.*rows"),
        (lambda r: _edit(r, "mean_weekly_gbp", "20_49", "2013", "", "x"), "S2.*window"),
        (lambda r: _edit(r, "mean_weekly_gbp", "20_49", "2013", "abc"), "S2.*number"),
        (
            lambda r: _edit(r, "mean_weekly_gbp", "20_49", "2013", "-5.0"),
            "S2.*positive",
        ),
        (
            lambda r: _edit(r, "mean_weekly_gbp", "20_49", "2005", None, "x"),
            "S2.*marker",
        ),
        (lambda r: _edit(r, "jobs_share_percent", "50_99", "2015", "120.0"), "S2"),
        (lambda r: _edit(r, "jobs_share_percent", "50_99", "2015", ""), "S2.*missing"),
        (lambda r: _edit(r, "median_weekly_gbp", "all", "2015p", "zz"), "S2.*number"),
    ],
)
def test_r4_reader_errors(tmp_path, change, match) -> None:
    folder = _write_fixture(tmp_path / "f", rows=change(_fixture_rows()))
    with pytest.raises(ValueError, match=match):
        read_uk_firm_pay_by_size_source(folder)


def test_r4_reader_wrong_columns(tmp_path) -> None:
    folder = _write_fixture(
        tmp_path / "f", columns=["statistic", "band", "period", "marker", "value"]
    )
    with pytest.raises(ValueError, match="S2.*columns"):
        read_uk_firm_pay_by_size_source(folder)


def test_r4_reader_path_marker_is_missing_not_a_stop(tmp_path) -> None:
    rows = _edit(_fixture_rows(), "mean_weekly_gbp", "20_49", "2005", "", "x")
    source = read_uk_firm_pay_by_size_source(_write_fixture(tmp_path / "f", rows=rows))
    assert "2005" not in source.ratios["20_49"]
    assert "2005" in source.ratios["50_99"]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"share": {**SHARE, "1000_plus": 90.0}}, "S2.*E1"),
        ({"share": {b: 0.8 * v for b, v in SHARE.items()}}, "S2.*E2"),
        ({"all_share": "97.0"}, "S2.*E2"),
        ({"factor": {**FACTOR, "1000_plus": 3.5}}, "S2.*E[13]"),
        ({"wiggle": lambda b, y: 0.05 * (y == "2014")}, "S3.*E4"),
    ],
)
def test_r4_reader_consistency_stops(tmp_path, kwargs, match) -> None:
    folder = _write_fixture(tmp_path / "f", rows=_fixture_rows(**kwargs))
    with pytest.raises(ValueError, match=match):
        read_uk_firm_pay_by_size_source(folder)


def test_r4_e3_alone(tmp_path) -> None:
    means = {
        k: {y: ALL_MEAN[y] * (1 if k == "all" else FACTOR[k]) for y in ALL_MEAN}
        for k in UK_FIRM_PAY_BY_SIZE_ROWS
    }
    means["1000_plus"] = {y: ALL_MEAN[y] * 3.5 for y in ALL_MEAN}
    checks = uk_firm_pay_by_size_checks(means, SHARE, None)
    assert not checks["E3"]["holds"]
    assert checks["E4"]["holds"]


# --- R5: determinism --------------------------------------------------------------


def test_r5_determinism_order_and_no_random_numbers(monkeypatch) -> None:
    frame = _random(7)

    def refuse(*args, **kwargs):
        raise AssertionError("random numbers read")

    monkeypatch.setattr(np.random, "default_rng", refuse)
    monkeypatch.setattr(np.random, "random", refuse)
    a, ra = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    b, rb = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, _source())
    np.testing.assert_array_equal(a, b)
    assert ra == rb
    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)
    c, rc = uk_firm_pay_by_size_factors(shuffled, shuffled, PAYBILL, _source())
    by_id = pd.Series(c, index=shuffled["firm_id"]).reindex(frame["firm_id"])
    np.testing.assert_allclose(by_id.to_numpy(), a, rtol=1e-14)
    for g in ra["groups"]:
        assert math.isclose(ra["groups"][g]["k"], rc["groups"][g]["k"], rel_tol=1e-15)
    assert ra["phi_max_source_firm_id"] == rc["phi_max_source_firm_id"]


# --- R1 and R6: through the real build at test size ---------------------------------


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


# T4a's step recipe (section 8), at test size.
RECIPE = {
    "paybill_dir": FIXTURES / "firm_paybill_2024",
    "employment_allowance": True,
    "public_sector_dir": FIXTURES / "firm_public_sector_2025",
    "public_headcount_by_industry_dir": FIXTURES / "firm_public_sector_industry_2025",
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

    parameter = inspect.signature(build_uk_firm_dataset).parameters["pay_by_size_dir"]
    assert parameter.default is None
    monkeypatch.setattr(firm_build, "apply_uk_firm_pay_by_size", refuse)
    monkeypatch.setattr(firm_build, "read_uk_firm_pay_by_size_source", refuse)
    plain = _build(tmp_path, "plain")
    off = _build(tmp_path, "off", pay_by_size_dir=None)
    for receipt in (plain["receipt"], off["receipt"]):
        assert KEY not in receipt
        assert "pay_by_size" not in receipt["config"]
        assert "pay_by_size" not in receipt["inputs"]
    pd.testing.assert_frame_equal(plain["table"], off["table"])
    strip = ("output",)
    assert {k: v for k, v in plain["receipt"].items() if k not in strip} == {
        k: v for k, v in off["receipt"].items() if k not in strip
    }


def test_r1_the_flag_needs_paybill_dir(tmp_path) -> None:
    with pytest.raises(ValueError, match="pay_by_size_dir needs paybill_dir"):
        _build(
            tmp_path,
            "x",
            paybill_dir=None,
            pay_distribution_dir=None,
            pay_by_size_dir=_write_fixture(tmp_path / "src"),
        )


def test_r1_another_vintage_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="pay_by_size_dir"):
        build_uk_firm_dataset(
            processed_dir=PROCESSED,
            attributes_dir=ATTRIBUTES,
            output_dir=tmp_path / "v",
            rules=_Paper(),
            config=_config(None).with_vintage("2023-24"),
            pay_by_size_dir=_write_fixture(tmp_path / "src"),
        )


def test_r1_a_bad_source_fails_before_the_generator(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    bad = _write_fixture(
        tmp_path / "bad",
        rows=_fixture_rows(share={b: 0.8 * v for b, v in SHARE.items()}),
    )
    with pytest.raises(ValueError, match="E2"):
        _build(tmp_path, "b", pay_by_size_dir=bad)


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
    "firm_is_single_director_company",
    "firm_taxable_trading_profit",
    "firm_qualifying_rd_expenditure",
    "firm_rateable_value",
)
LISTED = (
    "firm_paybill",
    "firm_mean_pay",
    "firm_paybill_below_secondary_threshold",
    "firm_claims_employment_allowance",
)


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    return ~((a == b).to_numpy() | (a.isna() & b.isna()).to_numpy())


@pytest.fixture(scope="module")
def flag_builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t5")
    source = _write_fixture(root / "synthetic_pay_by_size")
    return (
        _build(root, "off"),
        _build(root, "on", pay_by_size_dir=source),
        read_uk_firm_pay_by_size_source(source),
    )


def test_r6_the_receipt_carries_the_record(flag_builds) -> None:
    off, on, source = flag_builds
    receipt = on["receipt"]
    assert receipt["config"]["pay_by_size"] is True
    assert receipt["inputs"]["pay_by_size"] == {source.file: source.sha256}
    record = receipt[KEY]
    assert record["status"] == "assumed"
    assert record["window"] == list(UK_FIRM_PAY_BY_SIZE_WINDOW)
    assert record["rho"] == pytest.approx(dict(source.rho), rel=1e-15)
    assert KEY not in off["receipt"]
    json.dumps(record)


def test_r6_receipt_keys(flag_builds) -> None:
    off, on, _ = flag_builds
    may_differ = {
        "output",
        "uk_firm_paybill_in_frame",
        "uk_firm_pay_distribution",
        "uk_firm_headcount",
        "uk_firm_paybill_anchor",
        "uk_firm_employment_allowance_takeup",
        "uk_firm_employment_allowance",  # PA4, pending the pre-build review
        "config",
        "inputs",
        KEY,
    }
    for key in set(off["receipt"]) | set(on["receipt"]):
        if key not in may_differ:
            assert off["receipt"].get(key) == on["receipt"].get(key), key
    assert on["receipt"]["uk_firm_paybill"] == off["receipt"]["uk_firm_paybill"]
    assert (
        on["receipt"]["uk_firm_paybill_fallback_counts"]
        == off["receipt"]["uk_firm_paybill_fallback_counts"]
    )
    ea_off = off["receipt"]["uk_firm_employment_allowance"]
    ea_on = on["receipt"]["uk_firm_employment_allowance"]
    assert {k: v for k, v in ea_off.items() if k != "weighted_firms_where_true"} == {
        k: v for k, v in ea_on.items() if k != "weighted_firms_where_true"
    }
    summed = "firm_claims_employment_allowance"
    wt_off, wt_on = (
        ea_off["weighted_firms_where_true"],
        ea_on["weighted_firms_where_true"],
    )
    assert {k: v for k, v in wt_off.items() if k != summed} == {
        k: v for k, v in wt_on.items() if k != summed
    }
    table = on["table"]
    claims = table[summed].to_numpy(bool)
    assert wt_on[summed] == float(
        table["firm_weight"].to_numpy(np.float64)[claims].sum()
    )
    hr, hs = off["receipt"]["uk_firm_headcount"], on["receipt"]["uk_firm_headcount"]
    for sub in set(hr) | set(hs):
        if sub != "paybill_vs_bpe_employees_x_ashe_mean":
            assert hr.get(sub) == hs.get(sub), sub
    assert math.isclose(
        hr["paybill_vs_bpe_employees_x_ashe_mean"],
        hs["paybill_vs_bpe_employees_x_ashe_mean"],
        rel_tol=1e-12,
    )


def test_r6_the_identical_columns_and_the_column_set(flag_builds) -> None:
    off, on, _ = flag_builds
    ref, step = off["table"], on["table"]
    assert list(ref.columns) == list(step.columns)
    assert set(ref.columns) == set(IDENTICAL) | set(LISTED)
    for column in IDENTICAL:
        assert not _differs(ref, step, column).any(), column


def test_r6_the_loci(flag_builds) -> None:
    off, on, _ = flag_builds
    ref, step = off["table"], on["table"]
    u = ref["ons_legal_status"].isin([5, 6]).to_numpy()
    k = (~u) & (ref["firm_employees"].to_numpy() >= 1)
    for column in ref.columns:
        assert not (_differs(ref, step, column) & u).any(), column
    pay = _differs(ref, step, "firm_paybill")
    assert pay.any()
    assert not (pay & ~k).any()
    np.testing.assert_array_equal(_differs(ref, step, "firm_mean_pay"), pay)
    claims = _differs(ref, step, "firm_claims_employment_allowance")
    locus = (
        ref["firm_employment_allowance_rule_claims"].to_numpy(bool)
        & (ref["firm_employees"].to_numpy() >= 1)
        & ~ref["firm_is_public_body"].to_numpy(bool)
        & ~ref["firm_is_single_director_company"].to_numpy(bool)
    )
    assert not (claims & ~locus).any()
    below = _differs(ref, step, "firm_paybill_below_secondary_threshold")
    assert not (below & ~k).any()
    employees = step["firm_employees"].to_numpy()
    has = employees > 0
    np.testing.assert_array_equal(
        step["firm_mean_pay"].to_numpy()[has],
        step["firm_paybill"].to_numpy()[has] / employees[has],
    )


def test_r6_groups_are_held(flag_builds) -> None:
    off, on, _ = flag_builds
    ref, step = off["table"], on["table"]
    record = on["receipt"][KEY]
    u = ref["ons_legal_status"].isin([5, 6]).to_numpy()
    k = (~u) & (ref["firm_employees"].to_numpy() >= 1)
    paybill = firm_build.read_uk_firm_paybill_source(RECIPE["paybill_dir"])
    groups = pay_by_size.uk_firm_pay_by_size_groups(ref, paybill)
    w = ref["firm_weight"].to_numpy()
    for g, entry in record["groups"].items():
        m = k & (groups == g)
        a = math.fsum(w[m] * ref["firm_paybill"].to_numpy()[m])
        b = math.fsum(w[m] * step["firm_paybill"].to_numpy()[m])
        assert math.isclose(a, b, rel_tol=1e-12)
        assert math.isclose(entry["paybill_before"], a, rel_tol=1e-12)
        assert entry["k_rows"] == int(m.sum())
    assert math.isclose(
        math.fsum(w * ref["firm_paybill"]),
        math.fsum(w * step["firm_paybill"]),
        rel_tol=1e-12,
    )
    assert record["u_rows"] == int(u.sum())


# --- R8: the extraction tool on synthetic BIFF8 workbooks ------------------------------


@cache
def _tool():
    name = "extract_uk_firm_ashe_size_table"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rec(rtype: int, body: bytes) -> bytes:
    return struct.pack("<HH", rtype, len(body)) + body


def _bof(kind: int) -> bytes:
    return _rec(0x0809, struct.pack("<HHHHII", 0x0600, kind, 0, 0, 0, 0))


def _sst_parts(strings: list[str], limit: int | None) -> list[bytes]:
    """The SST record body, split into CONTINUE bodies of at most ``limit``
    bytes. A string split inside its characters resumes with a flag byte,
    alternating compressed (latin-1) and UTF-16 so both are exercised."""

    head = struct.pack("<II", len(strings), len(strings))
    if limit is None:
        body = head
        for s in strings:
            body += struct.pack("<HB", len(s), 1) + s.encode("utf-16-le")
        return [body]
    parts = [bytearray(head)]
    for s in strings:
        high = 0 if all(ord(ch) < 256 for ch in s) else 1
        if len(parts[-1]) + 3 > limit:
            parts.append(bytearray())
        parts[-1] += struct.pack("<HB", len(s), high)
        rest = s
        while rest:
            width = 2 if high else 1
            take = min(len(rest), (limit - len(parts[-1])) // width)
            if take == 0:
                high = 1 if high == 0 or not all(ord(c) < 256 for c in rest) else 0
                parts.append(bytearray([high]))
                continue
            chunk, rest = rest[:take], rest[take:]
            parts[-1] += chunk.encode("utf-16-le" if high else "latin-1")
    return [bytes(p) for p in parts]


def _rk_encode(value: float) -> int:
    """An RK value that decodes to ``value`` exactly (asserted)."""

    if value == int(value) and abs(value) < 2**29:
        return (int(value) << 2) | 0x02
    hundred = round(value * 100)
    if hundred / 100 == value and abs(hundred) < 2**29:
        return (hundred << 2) | 0x03
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    assert bits & ((1 << 34) - 1) == 0, value
    return (bits >> 32) & 0xFFFFFFFC


def _rk_round(value: float) -> float:
    """``value`` with its low 34 bits dropped (representable as a float RK)."""

    if value == int(value) and abs(value) < 2**29:
        return value
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return struct.unpack("<d", struct.pack("<Q", bits & ~((1 << 34) - 1)))[0]


def _numeric_records(row_cells: list[tuple[int, int, float]], numbers: str) -> bytes:
    out = b""
    if numbers == "mulrk":
        k = 0
        while k < len(row_cells):
            run = [row_cells[k]]
            while k + len(run) < len(row_cells) and (
                row_cells[k + len(run)][1] == run[-1][1] + 1
            ):
                run.append(row_cells[k + len(run)])
            if len(run) == 1:
                r, c, v = run[0]
                out += _rec(0x027E, struct.pack("<HHHI", r, c, 0, _rk_encode(v)))
            else:
                body = struct.pack("<HH", run[0][0], run[0][1])
                for _, _, v in run:
                    body += struct.pack("<HI", 0, _rk_encode(v))
                out += _rec(0x00BD, body + struct.pack("<H", run[-1][1]))
            k += len(run)
        return out
    for r, c, v in row_cells:
        if numbers == "number":
            out += _rec(0x0203, struct.pack("<HHHd", r, c, 0, float(v)))
        elif numbers == "rk":
            out += _rec(0x027E, struct.pack("<HHHI", r, c, 0, _rk_encode(v)))
        elif numbers == "formula":
            body = struct.pack("<HHHd", r, c, 0, float(v)) + struct.pack(
                "<HIH", 0, 0, 0
            )
            out += _rec(0x0006, body)
        else:
            raise AssertionError(numbers)
    return out


def _text_records(r: int, c: int, v: str, texts: str, index: dict[str, int]) -> bytes:
    if texts in ("sst", "sst_continue"):
        return _rec(0x00FD, struct.pack("<HHHI", r, c, 0, index[v]))
    if texts == "label":
        raw = v.encode("utf-16-le")
        return _rec(0x0204, struct.pack("<HHHHB", r, c, 0, len(v), 1) + raw)
    if texts == "formula":
        result = b"\0" * 6 + b"\xff\xff"  # a string result: STRING follows
        body = struct.pack("<HHH", r, c, 0) + result + struct.pack("<HIH", 0, 0, 0)
        raw = v.encode("utf-16-le")
        return _rec(0x0006, body) + _rec(0x0207, struct.pack("<HB", len(v), 1) + raw)
    raise AssertionError(texts)


def _biff(
    sheets: dict[str, dict[tuple[int, int], str | float]],
    extra=b"",
    numbers: str = "number",
    texts: str = "sst",
    sheet_extra: bytes = b"",
) -> bytes:
    """A BIFF8 Workbook stream: globals (BOUNDSHEETs, SST) then each sheet.

    ``numbers``: NUMBER, RK, MULRK or FORMULA (numeric result) records;
    ``texts``: LABELSST, LABELSST with the SST split across CONTINUE records,
    LABEL, or FORMULA with a STRING record.
    """

    strings: list[str] = []
    index: dict[str, int] = {}
    for cells in sheets.values():
        for v in cells.values():
            if isinstance(v, str) and v not in index:
                index[v] = len(strings)
                strings.append(v)
    parts = _sst_parts(strings, 37 if texts == "sst_continue" else None)
    sst = _rec(0x00FC, parts[0]) + b"".join(_rec(0x003C, p) for p in parts[1:])
    pad = _rec(0x1234, b"\0" * 4200)  # keeps the stream out of the mini stream

    def boundsheets(offsets: list[int]) -> bytes:
        out = b""
        for name, off in zip(sheets, offsets, strict=True):
            raw = name.encode("utf-16-le")
            out += _rec(0x0085, struct.pack("<IBBBB", off, 0, 0, len(name), 1) + raw)
        return out

    head_len = len(_bof(5)) + len(boundsheets([0] * len(sheets)))
    globals_tail = extra + sst + pad + _rec(0x000A, b"")
    bodies = []
    for cells in sheets.values():
        body = _bof(0x10) + sheet_extra
        for r in sorted({r for r, _ in cells}):
            row = sorted((c, v) for (rr, c), v in cells.items() if rr == r)
            pending: list[tuple[int, int, float]] = []
            for c, v in row:
                if isinstance(v, str):
                    body += _numeric_records(pending, numbers)
                    pending = []
                    body += _text_records(r, c, v, texts, index)
                else:
                    pending.append((r, c, float(v)))
            body += _numeric_records(pending, numbers)
        bodies.append(body + _rec(0x000A, b""))
    offsets, pos = [], head_len + len(globals_tail)
    for body in bodies:
        offsets.append(pos)
        pos += len(body)
    return _bof(5) + boundsheets(offsets) + globals_tail + b"".join(bodies)


def _ole(stream: bytes, fat_hook=None) -> bytes:
    """A version 3 compound file: one FAT sector, the stream, one directory."""

    size = 512
    n = -(-len(stream) // size)
    assert n + 2 <= 128
    data_sectors = [
        stream[i * size : (i + 1) * size].ljust(size, b"\0") for i in range(n)
    ]
    dir_sid = n + 1
    fat = [0xFFFFFFFF] * 128
    fat[0] = 0xFFFFFFFD
    for i in range(1, n):
        fat[i] = i + 1
    fat[n] = 0xFFFFFFFE
    fat[dir_sid] = 0xFFFFFFFE
    if fat_hook is not None:
        fat_hook(fat, n)

    def entry(name: str, kind: int, start: int, length: int, child: int) -> bytes:
        raw = name.encode("utf-16-le") + b"\0\0"
        e = raw.ljust(64, b"\0") + struct.pack("<HBB", len(raw), kind, 1)
        e += struct.pack("<III", 0xFFFFFFFF, 0xFFFFFFFF, child) + b"\0" * 36
        e += struct.pack("<III", start, length, 0)
        return e

    directory = (
        entry("Root Entry", 5, 0xFFFFFFFE, 0, 1)
        + entry("Workbook", 2, 1, len(stream), 0xFFFFFFFF)
        + b"\0" * 256
    )
    header = bytearray(512)
    header[0:8] = bytes.fromhex("d0cf11e0a1b11ae1")
    struct.pack_into("<HHHHH", header, 24, 0x003E, 3, 0xFFFE, 9, 6)
    struct.pack_into("<IIII", header, 40, 0, 1, dir_sid, 0)
    struct.pack_into("<IIIII", header, 56, 4096, 0xFFFFFFFE, 0, 0xFFFFFFFE, 0)
    difat = [0] + [0xFFFFFFFF] * 108
    struct.pack_into("<109I", header, 76, *difat)
    return (
        bytes(header) + struct.pack("<128I", *fat) + b"".join(data_sectors) + directory
    )


SHEETS = ("Notes", "Table A - Full-time", "Table B - All")
# Columns: the 16 periods at 1..16 with a gap, the share at 19.
PERIOD_COLUMNS = {
    y: i + 1 + (i >= 8) for i, y in enumerate(UK_FIRM_PAY_BY_SIZE_PERIODS)
}
SHARE_COLUMN = 19
ROW_LABELS = (
    "All",
    "Below 20",
    "20-49",
    "50-99",
    "100-249",
    "250-499",
    "500-999",
    "1,000 and above",
)


def _table_b(
    factor=FACTOR,
    share=SHARE,
    wiggle=_wiggle,
    labels=ROW_LABELS,
    header_extra=None,
    drop_period=None,
    window_text=None,
    path_text=None,
    repeat_header=None,
    repeat_label_at=0,
    title="Alla employees' pay by employer size bandb, United Kingdom, April 2003 - 2015",
) -> dict[tuple[int, int], str | float]:
    cells: dict[tuple[int, int], str | float] = {(0, 0): "Table B", (0, 1): title}

    def header(r: int, columns=PERIOD_COLUMNS, label_at=0) -> None:
        if label_at is not None:
            cells[(r, label_at)] = "Employer size band"
        for y, c in columns.items():
            if y == drop_period:
                continue
            cells[(r, c)] = float(y) if y.isdigit() else y
        cells[(r, SHARE_COLUMN)] = "% of all jobsc (2015)"

    header(2)
    for (r, c), v in (header_extra or {}).items():
        cells[(r, c)] = v
    keys = ("all", *BANDS)
    for block, top, base in (("median", 4, 380.0), ("mean", 23, None)):
        cells[(top, 3)] = (
            "Median gross weekly earnings (£)"
            if block == "median"
            else "Mean gross weekly earnings (£)"
        )
        for i, (key, label) in enumerate(zip(keys, labels, strict=True)):
            r = top + 2 + 2 * i
            cells[(r, 0)] = label
            cells[(r + 1, 0)] = "            % annual change"
            for y, c in PERIOD_COLUMNS.items():
                f = 1.0 if key == "all" else factor[key] + wiggle(key, y)
                cells[(r, c)] = (base or ALL_MEAN[y]) * f
                cells[(r + 1, c)] = 1.5
            if key != "all":
                cells[(r, SHARE_COLUMN)] = share[key]
    if window_text is not None:
        key, y, text = window_text
        cells[(25 + 2 * keys.index(key), PERIOD_COLUMNS[y])] = text
    if path_text is not None:
        key, y, text = path_text
        cells[(25 + 2 * keys.index(key), PERIOD_COLUMNS[y])] = text
    if repeat_header is not None:
        header(22, repeat_header, repeat_label_at)
    cells[(42, 19)] = "Source: Annual Survey of Hours and Earnings, ONS"
    cells[(43, 0)] = "a All employees on adult rates."
    return cells


def _sheets(table_b=None, names=SHEETS, **encoding) -> list:
    tool = _tool()
    cells = {
        names[0]: {(0, 0): "Guide to time series", (3, 0): "Coverage text"},
        names[1]: {
            (0, 1): "Full-timea,b employees' pay by employer size bandc, United Kingdom"
        },
        names[2]: _table_b() if table_b is None else table_b,
    }
    data = _ole(_biff(dict(zip(names, cells.values(), strict=True)), **encoding))
    return tool.read_xls(data)


def test_r8_reader_reads_the_synthetic_workbook() -> None:
    sheets = _sheets()
    assert [s.name for s in sheets] == list(SHEETS)
    b = sheets[2]
    assert b.cells[(2, PERIOD_COLUMNS["2015p"])] == "2015p"
    assert b.cells[(2, PERIOD_COLUMNS["2003"])] == 2003.0
    assert b.cells[(25, PERIOD_COLUMNS["2012"])] == ALL_MEAN["2012"]


def test_r8_extract_finds_the_layout_and_values() -> None:
    tool = _tool()
    result = tool.extract(_sheets())
    layout = result["layout"]
    assert layout.header_row == 2
    assert layout.label_column == 0
    assert layout.columns == PERIOD_COLUMNS
    assert layout.share_column == SHARE_COLUMN
    assert layout.mean_rows["all"] == 25
    assert layout.median_rows["1000_plus"] == 20
    values = result["values"]
    assert values["share_blocks"] == ["median", "mean"]
    assert values["shares"] == SHARE
    assert values["all_share"] is None
    for b in BANDS:
        expected = (
            math.fsum(FACTOR[b] + _wiggle(b, y) for y in UK_FIRM_PAY_BY_SIZE_WINDOW) / 5
        )
        assert math.isclose(result["checks"]["E3"]["rho"][b], expected, rel_tol=1e-12)
    assert set(result["memos"]) == {"E5", "E6", "E7"}
    assert result["notes"][0]["text"] == "Guide to time series"


def test_r8_fixture_round_trip_through_the_module(tmp_path) -> None:
    tool = _tool()
    result = tool.extract(_sheets())
    record = tool.write_fixture(tmp_path / "fx", result, "2026-12-09", "cmd")
    source = read_uk_firm_pay_by_size_source(tmp_path / "fx")
    assert record["files"][UK_FIRM_PAY_BY_SIZE_FILE]["rows"] == 144
    assert record["files"][UK_FIRM_PAY_BY_SIZE_FILE]["sha256"] == source.sha256
    for name in ("E1", "E2", "E3", "E4"):
        for key, value in source.checks[name].items():
            other = record["checks"][name][key]
            if isinstance(value, dict):
                for k2, v2 in value.items():
                    assert math.isclose(v2, other[k2], rel_tol=1e-15)
            elif isinstance(value, float):
                assert math.isclose(value, other, rel_tol=1e-15)
            else:
                assert value == other
    assert record["source"]["sha256"] == tool.WORKBOOK_SHA256
    with pytest.raises(tool.StopError, match="written once"):
        tool.write_fixture(tmp_path / "fx", result, "2026-12-09", "cmd")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"drop_period": "2006*"}, "X4.*2006\\*"),
        ({"header_extra": {(2, 30): "2016"}}, "X4.*year-like"),
        ({"header_extra": {(2, 30): 2016.0}}, "X4.*year-like"),
        ({"header_extra": {(2, 30): "2012"}}, "X4.*'2012' appears 2"),
        ({"repeat_header": {**PERIOD_COLUMNS, "2014": 17}}, "X4"),
        (
            {"labels": ("All", "Below 20", "50-99", "20-49", *ROW_LABELS[4:])},
            "X5.*expected '20-49'",
        ),
        ({"window_text": ("50_99", "2013", "x")}, "X6.*window"),
        ({"window_text": ("50_99", "2013", "512.5")}, "X6.*number-like"),
        ({"title": "Table of something else"}, "X3"),
        ({"share": {**SHARE, "1000_plus": 90.0}}, "E1"),
        ({"wiggle": lambda b, y: 0.05 * (y == "2014")}, "E4"),
    ],
)
def test_r8_extract_stops(kwargs, match) -> None:
    tool = _tool()
    with pytest.raises(tool.StopError, match=match) as info:
        tool.extract(_sheets(_table_b(**kwargs)))
    code = "S3" if "E4" in match else "S2"
    assert info.value.code == code
    assert "512.5" not in str(info.value)


def test_r8_dash_and_case_normalisation() -> None:
    tool = _tool()
    labels = ("ALL", "below 20", "20–49", "50—99", *ROW_LABELS[4:])
    result = tool.extract(_sheets(_table_b(labels=labels)))
    assert result["layout"].mean_rows["20_49"] == 29


def test_r8_repeated_identical_header_is_allowed() -> None:
    tool = _tool()
    result = tool.extract(_sheets(_table_b(repeat_header=PERIOD_COLUMNS)))
    assert result["layout"].header_row == 2


def test_r8_path_marker_is_recorded_missing(tmp_path) -> None:
    tool = _tool()
    result = tool.extract(_sheets(_table_b(path_text=("20_49", "2004 exc.", ".."))))
    assert result["values"]["markers"]["20_49"] == {"2004 exc.": ".."}
    rows = tool.fixture_rows(result)
    row = [r for r in rows if r[:3] == ("mean_weekly_gbp", "20_49", "2004 exc.")]
    assert row == [("mean_weekly_gbp", "20_49", "2004 exc.", "", "..")]
    tool.write_fixture(tmp_path / "fx", result, "2026-12-09", "cmd")
    read_uk_firm_pay_by_size_source(tmp_path / "fx")


def test_r8_wrong_sheets_stop() -> None:
    tool = _tool()
    names = ("Notes", "Table B - All", "Table A - Full-time")
    with pytest.raises(tool.StopError, match="X2"):
        tool.extract(_sheets(names=names))


def _workbook(tmp_path: Path, table_b=None, monkeypatch=None) -> Path:
    tool = _tool()
    cells = {
        SHEETS[0]: {(0, 0): "Guide"},
        SHEETS[1]: {(0, 1): "Full-time employees' pay by employer size band"},
        SHEETS[2]: _table_b() if table_b is None else table_b,
    }
    data = _ole(_biff(cells))
    path = tmp_path / "book.xls"
    path.write_bytes(data)
    if monkeypatch is not None:
        import hashlib

        monkeypatch.setattr(tool, "WORKBOOK_BYTES", len(data))
        monkeypatch.setattr(tool, "WORKBOOK_SHA256", hashlib.sha256(data).hexdigest())
    return path


def test_r8_exit_codes(tmp_path, monkeypatch, capsys) -> None:
    tool = _tool()
    book = _workbook(tmp_path, monkeypatch=monkeypatch)
    out = tmp_path / "fixture"
    args = ["--extract", "--xls", str(book), "--access-date", "2026-12-09"]
    assert tool.main([*args, "--out", str(out)]) == 0
    assert (out / UK_FIRM_PAY_BY_SIZE_FILE).is_file()
    prov = json.loads((out / f"{UK_FIRM_PAY_BY_SIZE_FILE}.provenance.json").read_text())
    assert str(book) not in prov["command"]
    # A second run stops (the fixture is written once): exit 2, never 1.
    assert tool.main([*args, "--out", str(out)]) == 2
    # A stop writes nothing.
    stopped = _workbook(
        tmp_path, _table_b(window_text=("50_99", "2013", "x")), monkeypatch
    )
    empty = tmp_path / "empty"
    capsys.readouterr()
    assert (
        tool.main(
            [
                "--extract",
                "--xls",
                str(stopped),
                "--access-date",
                "d",
                "--out",
                str(empty),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert err.startswith("STOP S2 X6")
    assert not empty.exists()
    # An exception (missing file, bad arguments, missing --out) gives 2.
    assert (
        tool.main(
            [
                "--extract",
                "--xls",
                str(tmp_path / "no.xls"),
                "--access-date",
                "d",
                "--out",
                str(empty),
            ]
        )
        == 2
    )
    assert tool.main(["--extract", "--xls", str(book)]) == 2
    assert tool.main(["--bogus"]) == 2


def test_r8_s3_exit_and_no_value_printed(tmp_path, monkeypatch, capsys) -> None:
    tool = _tool()
    book = _workbook(
        tmp_path, _table_b(wiggle=lambda b, y: 0.05 * (y == "2014")), monkeypatch
    )
    capsys.readouterr()
    assert (
        tool.main(
            [
                "--extract",
                "--xls",
                str(book),
                "--access-date",
                "d",
                "--out",
                str(tmp_path / "o"),
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert err.startswith("STOP S3 E4")
    assert "." not in err.split("bands")[0].replace("STOP S3 E4 fails for ", "")


def test_r8_headers_prints_no_numeric_value(tmp_path, monkeypatch, capsys) -> None:
    tool = _tool()
    book = _workbook(tmp_path, monkeypatch=monkeypatch)
    capsys.readouterr()
    assert tool.main(["--headers", "--xls", str(book)]) == 0
    printed = capsys.readouterr().out
    assert "Mean gross weekly earnings" in printed
    assert repr(ALL_MEAN["2012"]) not in printed
    assert "2003.0" not in printed


def test_r8_the_size_and_sha256_pins(tmp_path, capsys) -> None:
    tool = _tool()
    book = _workbook(tmp_path)  # pins not patched: the real workbook's
    assert tool.main(["--headers", "--xls", str(book)]) == 2
    assert "expected 78336" in capsys.readouterr().err


@pytest.mark.parametrize(
    "hook",
    [
        lambda fat, n: fat.__setitem__(n, 1),  # a loop
        lambda fat, n: fat.__setitem__(1, 90),  # outside the file
    ],
)
def test_r8_reader_refuses_bad_chains(hook) -> None:
    tool = _tool()
    stream = _biff({SHEETS[0]: {}, SHEETS[1]: {}, SHEETS[2]: {}})
    with pytest.raises(tool.ReaderError):
        tool.read_xls(_ole(stream, fat_hook=hook))


def test_r8_reader_refuses_the_mini_stream_and_encryption() -> None:
    tool = _tool()
    small = _bof(5) + _rec(0x000A, b"")
    with pytest.raises(tool.ReaderError, match="mini stream"):
        tool.read_xls(_ole(small))
    encrypted = _biff({SHEETS[0]: {}}, extra=_rec(0x002F, b"\0" * 6))
    with pytest.raises(tool.ReaderError, match="encrypted"):
        tool.read_xls(_ole(encrypted))
    with pytest.raises(tool.ReaderError, match="not an OLE2"):
        tool.read_xls(b"PK\x03\x04" + b"\0" * 600)


def test_r8_tool_consistency_equals_the_module() -> None:
    """The tool (standard library only) and the module compute E1-E4 alike."""

    tool = _tool()
    result = tool.extract(_sheets())
    values = result["values"]
    mine = uk_firm_pay_by_size_checks(
        values["means"], values["shares"], values["all_share"]
    )
    for name in ("E1", "E2", "E3", "E4"):
        assert mine[name]["holds"] == result["checks"][name]["holds"]
    for b in BANDS:
        assert mine["E3"]["rho"][b] == result["checks"]["E3"]["rho"][b]


def test_r8_the_tool_imports_only_the_standard_library() -> None:
    text = TOOL.read_text()
    imports = [
        line.split()[1].split(".")[0]
        for line in text.splitlines()
        if line.startswith(("import ", "from "))
    ]
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    assert set(imports) <= stdlib, set(imports) - stdlib


def test_dataclass_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        _source().rho = {}  # type: ignore[misc]


# --- pre-build review fixes (B1, B2, B3, B4, B8; Opus, standing in for Fable) ---


@pytest.mark.parametrize("value", ["100.4", "99.2"])
def test_b1_the_all_share_reads_inside_e2(tmp_path, value) -> None:
    rows = _fixture_rows(all_share=value)
    source = read_uk_firm_pay_by_size_source(_write_fixture(tmp_path / "f", rows=rows))
    assert source.all_share == float(value)
    assert source.checks["E2"]["holds"]


def test_b1_the_all_share_outside_e2_stops(tmp_path) -> None:
    rows = _fixture_rows(all_share="101.5")
    with pytest.raises(ValueError, match="S2.*E2"):
        read_uk_firm_pay_by_size_source(_write_fixture(tmp_path / "f", rows=rows))


def test_b1_a_band_share_outside_0_100_stops(tmp_path) -> None:
    rows = _edit(_fixture_rows(), "jobs_share_percent", "20_49", "2015", "100.5")
    with pytest.raises(ValueError, match=r"S2.*\[0, 100\]"):
        read_uk_firm_pay_by_size_source(_write_fixture(tmp_path / "f", rows=rows))


def _rk_cells(cells: dict) -> dict:
    return {k: _rk_round(v) if not isinstance(v, str) else v for k, v in cells.items()}


#: A share and annual-change values that RK stores as integer x 100.
RK_SHARE = {**SHARE, "20_49": 12.25, "50_99": 7.75}


def _encoded(numbers="number", texts="sst", extra_cells=None) -> list:
    tool = _tool()
    table = _rk_cells(_table_b(share=RK_SHARE))
    table.update(extra_cells or {})
    cells = {
        SHEETS[0]: {(0, 0): "Guide to time series", (3, 0): "Coverage text \u00a3"},
        SHEETS[1]: {
            (0, 1): "Full-timea,b employees' pay by employer size bandc, United Kingdom"
        },
        SHEETS[2]: table,
    }
    return tool.read_xls(_ole(_biff(cells, numbers=numbers, texts=texts)))


def _comparable(result: dict) -> dict:
    return {
        "layout": dataclasses.asdict(result["layout"]),
        "values": result["values"],
        "checks": result["checks"],
        "memos": result["memos"],
    }


@pytest.mark.parametrize(
    ("numbers", "texts"),
    [
        ("rk", "sst"),
        ("mulrk", "sst"),
        ("formula", "sst"),
        ("number", "label"),
        ("number", "formula"),
        ("number", "sst_continue"),
        ("mulrk", "sst_continue"),
    ],
)
def test_b2_every_decoder_gives_the_number_only_result(numbers, texts) -> None:
    tool = _tool()
    plain = _encoded()
    other = _encoded(numbers, texts)
    for a, b in zip(plain, other, strict=True):
        assert a.name == b.name
        assert a.cells == b.cells
    assert _comparable(tool.extract(other)) == _comparable(tool.extract(plain))


def test_b2_the_sst_really_spans_continue_records() -> None:
    strings = [c for c in _table_b().values() if isinstance(c, str)]
    parts = _sst_parts(list(dict.fromkeys(strings)), 37)
    assert len(parts) > 5
    # At least one string resumes in each width after a split.
    assert {p[0] for p in parts[1:] if p} >= {0, 1}


def test_b2_rk_flavours_decode() -> None:
    tool = _tool()
    assert tool._rk(_rk_encode(2003.0)) == 2003.0
    assert tool._rk(_rk_encode(12.25)) == 12.25
    assert tool._rk(_rk_encode(-7.0)) == -7.0
    v = _rk_round(512.3456)
    assert tool._rk(_rk_encode(v)) == v
    assert tool._rk((1225 << 2) | 0x03) == 12.25  # integer x 100
    assert tool._rk(((-1225) & 0x3FFFFFFF) << 2 | 0x03) == -12.25


def test_b2_formula_bool_and_error_results_leave_no_cell() -> None:
    tool = _tool()

    def formula(r, c, kind, value):
        result = bytes([kind, 0, value, 0, 0, 0, 0xFF, 0xFF])
        body = struct.pack("<HHH", r, c, 0) + result + struct.pack("<HIH", 0, 0, 0)
        return _rec(0x0006, body)

    extra = formula(60, 1, 1, 1) + formula(60, 2, 2, 0x07)
    cells = {SHEETS[0]: {(0, 0): "Guide"}, SHEETS[1]: {}, SHEETS[2]: {(0, 0): "x"}}
    sheets = tool.read_xls(_ole(_biff(cells, sheet_extra=extra)))
    assert (60, 1) not in sheets[2].cells and (60, 2) not in sheets[2].cells


def _report_tool():
    name = "report_uk_firm_pay_by_size"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, PATHS.repository / "tools" / f"{name}.py"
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


def test_b3_a_failed_p_condition_prints_no_figure() -> None:
    report = _report_tool()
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
                    "detail": {"x identical": True, "rows": 3},
                    "delta NIC before EA / total": 3e-9,
                },
            }
        },
        "figures": {42: {"a": 1.0}},
        "T": {42: {}},
        "ranges": [{"value": 1.0}],
        "taxes": {42: {}},
        "records": {42: {}},
        "public Q artefacts": {42: {}},
        "coverage": {42: {"x": 2.0}},
        "source": {"rho": {"below_20": 0.8}},
    }
    report.strip_figures(out)
    for key in ("figures", "T", "ranges", "taxes", "records", "coverage", "source"):
        assert key not in out
    assert out["unexpected"] == ["stage 0: a sealed item"]
    assert _floats(out) == []
    assert out["P"][42]["P8"]["detail"] == {"x identical": True, "rows": 3}
    text = report.render(out)
    assert "1.5" not in text and "1.234" not in text and "3e-09" not in text


def test_b3_record_comparison_names_paths_only() -> None:
    report = _report_tool()
    bad: list[str] = []
    report._compare_records({"a": 1.25}, {"a": 1.5}, "rec", bad)
    assert bad == ["rec/a: differs"]


def test_b3_figures_follow_every_p_condition() -> None:
    """Phase 1 (every P, every seed) precedes phase 2 (figures)."""

    text = inspect.getsource(_report_tool().run_builds)
    phase1, phase2 = text.index("Phase 1"), text.index("Phase 2")
    assert phase1 < text.index("all_hold = all(") < phase2
    for figure in ("seed_figures(", "coverage.coverage_values(", "unexpected_items("):
        assert text.index(figure) > phase2


def test_b4_stage_0_on_the_ref_table_equals_the_flag_on_build(flag_builds) -> None:
    """P5's premise (B4): the rule applied to the written ``ref`` table, as
    stage 0 applies it, gives the flag-on build row for row."""

    report = _report_tool()
    off, on, source = flag_builds
    ref, step = off["table"], on["table"]
    sources = {
        "pay_by_size": source,
        "paybill": firm_build.read_uk_firm_paybill_source(RECIPE["paybill_dir"]),
        "pay_distribution": firm_build.read_uk_firm_pay_distribution_source(
            RECIPE["pay_distribution_dir"]
        ),
        "takeup": firm_build.read_uk_firm_employment_allowance_takeup(
            RECIPE["employment_allowance_takeup_dir"]
        ),
    }
    repro = report.reproduce(ref, off["receipt"], sources)
    assert repro["holds"], repro
    phi, record = uk_firm_pay_by_size_factors(ref, ref, sources["paybill"], source)
    pay = ref["firm_paybill"].to_numpy(np.float64)
    np.testing.assert_array_equal(
        np.where(phi == 1.0, pay, pay * phi), step["firm_paybill"].to_numpy()
    )
    bad: list[str] = []
    report._compare_records(
        report._jsonable(record), report._jsonable(on["receipt"][KEY]), KEY, bad
    )
    assert bad == []
    expected, take = report.apply_rule(ref, phi, sources, int(off["receipt"]["seed"]))
    for column in (
        "firm_paybill",
        "firm_mean_pay",
        "firm_paybill_below_secondary_threshold",
    ):
        np.testing.assert_allclose(
            expected[column].to_numpy(np.float64),
            step[column].to_numpy(np.float64),
            rtol=1e-12,
            atol=0,
        )
    np.testing.assert_array_equal(
        expected["firm_claims_employment_allowance"].to_numpy(bool),
        step["firm_claims_employment_allowance"].to_numpy(bool),
    )
    bad = []
    report._compare_records(
        report._jsonable(take),
        report._jsonable(on["receipt"]["uk_firm_employment_allowance_takeup"]),
        "take-up",
        bad,
    )
    assert bad == []


@pytest.mark.parametrize("seed", range(4))
def test_b8_groups_equal_the_paybill_mean_pay_levels(seed) -> None:
    from microcosm.build.uk_runtime.firm_paybill import uk_firm_paybill_mean_pay

    frame = _random(seed)
    groups = _groups(frame)
    mean = uk_firm_paybill_mean_pay(frame, PAYBILL)
    level = {**PAYBILL.section_mean, "all_employees": PAYBILL.all_employees_mean}
    np.testing.assert_array_equal(np.array([level[g] for g in groups]), mean)
    sections = frame["firm_sic_section"].to_numpy()
    published = np.isin(sections, list(PAYBILL.section_mean))
    np.testing.assert_array_equal(groups[published], sections[published])
    assert set(groups[~published]) <= {"all_employees"}


def test_b8_a_non_member_section_is_refused_like_firm_paybill() -> None:
    from microcosm.build.uk_runtime.firm_paybill import uk_firm_paybill_mean_pay

    frame = _frame().assign(firm_sic_section="Z")
    with pytest.raises(ValueError, match="SICSection member names"):
        uk_firm_paybill_mean_pay(frame, PAYBILL)
    with pytest.raises(ValueError, match="SICSection member names"):
        _groups(frame)


# --- T5-ph (post hoc, after S3): E4 a report, condition V, N6, N12 ---

UNSTABLE = {"wiggle": lambda b, y: 0.05 * (y == "2014" and b == "20_49")}


def test_t5ph_module_e4_stops_by_default_and_reports_with_the_keyword(tmp_path):
    folder = _write_fixture(tmp_path / "f", rows=_fixture_rows(**UNSTABLE))
    with pytest.raises(ValueError, match=r"S3.*E4.*\['20_49'\]"):
        read_uk_firm_pay_by_size_source(folder)
    source = read_uk_firm_pay_by_size_source(folder, post_hoc_t5ph=True)
    assert source.post_hoc == "T5-ph (post hoc, after S3)"
    assert source.window_unstable == ("20_49",)
    assert not source.checks["E4"]["holds"]
    frame = _frame()
    _, record = uk_firm_pay_by_size_factors(frame, frame, PAYBILL, source)
    assert record["post_hoc"] == source.post_hoc
    assert record["window_unstable"] == ["20_49"]
    assert record["phi_snap"] == 1e-12
    stable = read_uk_firm_pay_by_size_source(
        _write_fixture(tmp_path / "s"), post_hoc_t5ph=True
    )
    assert stable.window_unstable == ()


def test_t5ph_default_record_has_no_post_hoc_keys() -> None:
    _, _, record = _hand()
    assert "post_hoc" not in record and "window_unstable" not in record
    assert record["phi_snap"] == 1e-12


def test_t5ph_module_e_check_messages_print_no_value(tmp_path) -> None:
    rows = _fixture_rows(share={b: 0.8 * v for b, v in SHARE.items()})
    with pytest.raises(ValueError) as info:
        read_uk_firm_pay_by_size_source(_write_fixture(tmp_path / "f", rows=rows))
    assert str(info.value) == "S2: UK firm pay by size check E2 fails."


def test_t5ph_tool_e4_is_a_report_on_the_post_hoc_path(tmp_path) -> None:
    tool = _tool()
    sheets = _sheets(_table_b(**UNSTABLE))
    with pytest.raises(tool.StopError, match=r"E4 fails for bands \['20_49'\]") as info:
        tool.extract(sheets)
    assert info.value.code == "S3"
    result = tool.extract(sheets, post_hoc=True)
    assert result["variant"] == "T5-ph (post hoc, after S3)"
    assert result["window_unstable"] == ["20_49"]
    record = tool.write_fixture(tmp_path / "fx", result, "2026-12-09", "cmd")
    assert record["variant"] == result["variant"]
    assert record["window_unstable"] == ["20_49"]
    assert record["checks"]["E4"]["holds"] is False
    assert "WINDOW-UNSTABLE" in tool.summary(result)
    source = read_uk_firm_pay_by_size_source(tmp_path / "fx", post_hoc_t5ph=True)
    assert source.window_unstable == ("20_49",)


def test_t5ph_tool_cli(tmp_path, monkeypatch, capsys) -> None:
    tool = _tool()
    book = _workbook(tmp_path, _table_b(**UNSTABLE), monkeypatch)
    base = ["--extract", "--xls", str(book), "--access-date", "2026-12-09"]
    capsys.readouterr()
    assert tool.main([*base, "--out", str(tmp_path / "a")]) == 2
    assert capsys.readouterr().err.startswith("STOP S3 E4")
    assert not (tmp_path / "a").exists()
    assert tool.main([*base, "--out", str(tmp_path / "b"), "--post-hoc-t5ph"]) == 0
    prov = json.loads(
        (tmp_path / "b" / f"{UK_FIRM_PAY_BY_SIZE_FILE}.provenance.json").read_text()
    )
    assert prov["variant"] == "T5-ph (post hoc, after S3)"
    assert "--post-hoc-t5ph" in prov["command"]


def test_n6_a_repeated_header_need_not_carry_the_label() -> None:
    tool = _tool()
    result = tool.extract(
        _sheets(_table_b(repeat_header=PERIOD_COLUMNS, repeat_label_at=None))
    )
    assert result["layout"].label_column == 0


def test_n6_a_repeated_header_may_not_move_the_label() -> None:
    tool = _tool()
    with pytest.raises(tool.StopError, match="X5.*moves"):
        tool.extract(
            _sheets(_table_b(repeat_header=PERIOD_COLUMNS, repeat_label_at=18))
        )


def test_n12_a_failed_json_write_leaves_no_file(tmp_path, monkeypatch) -> None:
    import types

    tool = _tool()
    book = _workbook(tmp_path, monkeypatch=monkeypatch)

    def refuse(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tool, "json", types.SimpleNamespace(dumps=refuse))
    out = tmp_path / "fixture"
    args = ["--extract", "--xls", str(book), "--access-date", "d", "--out", str(out)]
    assert tool.main(args) == 2
    assert list(out.iterdir()) == []


def test_t5ph_the_build_argument_needs_the_dir(tmp_path) -> None:
    with pytest.raises(ValueError, match="pay_by_size_post_hoc needs pay_by_size_dir"):
        _build(tmp_path, "x", pay_by_size_post_hoc=True)
    parameter = inspect.signature(build_uk_firm_dataset).parameters[
        "pay_by_size_post_hoc"
    ]
    assert parameter.default is False


def test_t5ph_an_unstable_fixture_stops_the_build_without_the_argument(
    tmp_path, monkeypatch
) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    bad = _write_fixture(tmp_path / "u", rows=_fixture_rows(**UNSTABLE))
    with pytest.raises(ValueError, match="S3"):
        _build(tmp_path, "b", pay_by_size_dir=bad)


@pytest.fixture(scope="module")
def post_hoc_build(tmp_path_factory):
    root = tmp_path_factory.mktemp("t5ph")
    source = _write_fixture(root / "unstable", rows=_fixture_rows(**UNSTABLE))
    return _build(root, "ph", pay_by_size_dir=source, pay_by_size_post_hoc=True)


def test_t5ph_the_build_records_the_variant(post_hoc_build, flag_builds) -> None:
    receipt = post_hoc_build["receipt"]
    assert receipt["config"]["pay_by_size_post_hoc"] is True
    assert receipt[KEY]["post_hoc"] == "T5-ph (post hoc, after S3)"
    assert receipt[KEY]["window_unstable"] == ["20_49"]
    _, on, _ = flag_builds
    assert "pay_by_size_post_hoc" not in on["receipt"]["config"]
    assert "post_hoc" not in on["receipt"][KEY]


def test_t5ph_p7_accepts_the_post_hoc_key_only_on_the_post_hoc_path(
    post_hoc_build, flag_builds
) -> None:
    report = _report_tool()
    off, on, _ = flag_builds
    ph = post_hoc_build
    assert (
        "config" not in report.p7(off["receipt"], on["receipt"], on["table"])["detail"]
    )
    assert "config" in report.p7(off["receipt"], ph["receipt"], ph["table"])["detail"]
    detail = report.p7(off["receipt"], ph["receipt"], ph["table"], True)["detail"]
    assert "config" not in detail
    assert (
        "config"
        in report.p7(off["receipt"], on["receipt"], on["table"], True)["detail"]
    )


def _v_inputs(flag_builds, unstable_dir):
    report = _report_tool()
    off, _, _ = flag_builds
    sources = {
        "pay_by_size": read_uk_firm_pay_by_size_source(
            unstable_dir, post_hoc_t5ph=True
        ),
        "paybill": firm_build.read_uk_firm_paybill_source(RECIPE["paybill_dir"]),
        "pay_distribution": firm_build.read_uk_firm_pay_distribution_source(
            RECIPE["pay_distribution_dir"]
        ),
        "takeup": firm_build.read_uk_firm_employment_allowance_takeup(
            RECIPE["employment_allowance_takeup_dir"]
        ),
    }
    table = off["table"]
    return (
        report,
        table,
        sources,
        int(off["receipt"]["seed"]),
        off["receipt"]["uk_firm_employment_allowance_takeup"],
        report._taxes(table),
    )


def test_t5ph_condition_v_runs_each_single_year_vector(flag_builds, tmp_path) -> None:
    unstable = _write_fixture(tmp_path / "u", rows=_fixture_rows(**UNSTABLE))
    report, table, sources, seed, take_ref, tax_ref = _v_inputs(flag_builds, unstable)
    v = report.condition_v(table, sources, seed, take_ref, tax_ref)
    assert v["label"] == "T5-ph (post hoc, after S3)"
    assert list(v["vectors"]) == list(UK_FIRM_PAY_BY_SIZE_WINDOW)
    source = sources["pay_by_size"]
    for y, run in v["vectors"].items():
        assert run["rho"] == {b: source.ratios[b][y] for b in BANDS}
        assert set(run["T"]) >= {"T1 D on cut A", "T2 ea.mean_per_claimant", "passes"}
    assert v["holds"] == all(r["T"]["passes"] for r in v["vectors"].values())


def test_t5ph_condition_v_fails_if_any_vector_fails(
    flag_builds, tmp_path, monkeypatch
) -> None:
    unstable = _write_fixture(tmp_path / "u", rows=_fixture_rows(**UNSTABLE))
    report, table, sources, seed, take_ref, tax_ref = _v_inputs(flag_builds, unstable)
    calls = {"n": 0}

    def lines(*args, **kwargs):
        calls["n"] += 1
        ok = calls["n"] != 3
        return {"T1 D on cut A": {"passes": ok}, "passes": ok}

    monkeypatch.setattr(report, "t_lines", lines)
    v = report.condition_v(table, sources, seed, take_ref, tax_ref)
    assert calls["n"] == 5
    assert v["holds"] is False
    monkeypatch.setattr(
        report,
        "t_lines",
        lambda *a, **k: {"T1 D on cut A": {"passes": True}, "passes": True},
    )
    assert report.condition_v(table, sources, seed, take_ref, tax_ref)["holds"] is True


def test_n1_construction_checks_hold_on_the_rule(flag_builds) -> None:
    report = _report_tool()
    off, on, _ = flag_builds
    out = report.construction_checks(
        off["table"],
        on["table"],
        on["receipt"][KEY],
        float(
            on["receipt"]["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
        ),
        float(
            off["receipt"]["uk_firm_headcount"]["paybill_vs_bpe_employees_x_ashe_mean"]
        ),
    )
    assert out["holds"], out


def test_n2_n7_p6_has_the_guard_and_p9_ties_by_key(flag_builds) -> None:
    report = _report_tool()
    off, on, source = flag_builds
    paybill = firm_build.read_uk_firm_paybill_source(RECIPE["paybill_dir"])
    p6 = report.p6(
        off["table"],
        on["table"],
        on["receipt"][KEY],
        paybill,
        off["receipt"],
        on["receipt"],
    )
    assert p6["holds"] and p6["detail"]["guard"]["holds"]
    taxes = report._taxes(off["table"])
    assert report.p9(taxes, json.loads(json.dumps(taxes, default=float)))["holds"]
    moved = json.loads(json.dumps(taxes, default=float))
    key = next(iter(moved["components"]["levy"]))
    moved["components"]["levy"][key] = moved["components"]["levy"][key] * (1 + 1e-6)
    assert report.p9(taxes, moved)["detail"] == [f"components.levy.{key}"]


# --- T5-ph review fixes B10 and PH-N4 (Opus, standing in for Fable, OS117-) ---


def test_b10a_t1_under_each_vector_is_measured_against_that_vector(
    flag_builds, tmp_path
) -> None:
    unstable = _write_fixture(tmp_path / "u", rows=_fixture_rows(**UNSTABLE))
    report, table, sources, seed, take_ref, tax_ref = _v_inputs(flag_builds, unstable)
    source = sources["pay_by_size"]
    v = report.condition_v(table, sources, seed, take_ref, tax_ref)
    window_d = report.cut_ratios(table, source, "A")["D"]
    differs = False
    for run in v["vectors"].values():
        alt = dataclasses.replace(source, rho=run["rho"])
        assert (
            run["T"]["T1 D on cut A"]["ref"] == report.cut_ratios(table, alt, "A")["D"]
        )
        differs |= run["T"]["T1 D on cut A"]["ref"] != window_d
    assert differs


def test_b10b_a_refused_vector_is_s4_not_evaluable(
    flag_builds, tmp_path, monkeypatch
) -> None:
    unstable = _write_fixture(tmp_path / "u", rows=_fixture_rows(**UNSTABLE))
    report, table, sources, seed, take_ref, tax_ref = _v_inputs(flag_builds, unstable)
    real = report.uk_firm_pay_by_size_factors
    calls = {"n": 0}

    def factors(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("S4: UK firm pay by size rho is not positive.")
        return real(*args, **kwargs)

    monkeypatch.setattr(report, "uk_firm_pay_by_size_factors", factors)
    with pytest.raises(ValueError, match="^S4: condition V not evaluable at 2012"):
        report.condition_v(table, sources, seed, take_ref, tax_ref)


def test_b10c_a_missing_t_input_is_s5_not_evaluable(
    flag_builds, tmp_path, monkeypatch
) -> None:
    unstable = _write_fixture(tmp_path / "u", rows=_fixture_rows(**UNSTABLE))
    report, table, sources, seed, take_ref, tax_ref = _v_inputs(flag_builds, unstable)
    monkeypatch.setattr(report, "t_inputs_missing", lambda *a: ["band 1-9"])
    with pytest.raises(
        ValueError, match="^S5: condition V not evaluable at 2011 soc10"
    ):
        report.condition_v(table, sources, seed, take_ref, tax_ref)


def _seeds(t: list[bool], v: list[bool] | None):
    out = {}
    for i, passes in enumerate(t):
        out[str(42 + i)] = {"T": {"passes": passes}}
        if v is not None:
            out[str(42 + i)]["V"] = {"holds": v[i]}
    return out


@pytest.mark.parametrize(
    ("t", "v", "post_hoc", "expected"),
    [
        ([True, True, True], None, False, (True, None)),
        ([True, False, True], None, False, (False, None)),
        ([True, True, True], [True, True, True], True, (True, True)),
        ([True, True, True], [True, False, True], True, (False, False)),
        ([True, False, True], [True, True, True], True, (False, True)),
    ],
)
def test_ph_n4_stage0_outcome(t, v, post_hoc, expected) -> None:
    assert _report_tool().stage0_outcome(_seeds(t, v), post_hoc) == expected


@pytest.mark.parametrize(
    ("post_hoc", "t_passed", "v_holds", "passed", "status"),
    [
        (False, True, None, True, "T5 passes, P11 pending"),
        (False, False, None, False, "T5 fails a class T line"),
        (True, True, True, True, "T5-ph passes (post hoc), P11 pending"),
        (True, True, False, False, "T5-ph fails (post hoc)"),
        (True, True, None, False, "T5-ph fails (post hoc)"),
        (True, False, True, False, "T5-ph fails (post hoc)"),
    ],
)
def test_ph_n4_builds_outcome(post_hoc, t_passed, v_holds, passed, status) -> None:
    got_passed, got_status = _report_tool().builds_outcome(post_hoc, t_passed, v_holds)
    assert got_passed is passed
    assert got_status.startswith(status)


def test_ph_n1_not_run_status_is_labelled() -> None:
    report = _report_tool()
    assert report.not_run_status(True).startswith("T5-ph not run (post hoc): ")
    assert report.not_run_status(False).startswith("not run: ")
