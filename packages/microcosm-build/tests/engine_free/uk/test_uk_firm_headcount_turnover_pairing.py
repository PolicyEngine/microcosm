"""Tier 2 step T10p: headcount matched to turnover.

The rule is tested on synthetic frames only; no test reads a T10p value from
data. The flag is tested through the real build at test size. The profit
repair has its own file (``test_uk_firm_profit_net_of_rd_credit.py``).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_headcount_turnover_pairing as t10p
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount_turnover_pairing import (
    UKFirmHeadcountTurnoverPairingStopError,
    apply_uk_firm_headcount_turnover_pairing,
    uk_firm_headcount_turnover_pairing_assignment,
    uk_firm_pairing_edges,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

PATHS = paths_for("microcosm-build")
FIXTURES = PATHS.tests / "fixtures" / "uk"
KEY = "uk_firm_headcount_turnover_pairing"
FLAG = "headcount_turnover_pairing"
GROUPS = ["01-03", "10-33", "45", "62-63"]
DIVISIONS = [1, 2, 3, 10, 20, 33, 45, 62, 63]


def _random(seed: int, n: int = 6_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(10, 10 + n))
    return pd.DataFrame(
        {
            "firm_id": ids,
            "sic_code": rng.choice(DIVISIONS, n),
            "ons_legal_status": rng.choice(
                [1, 2, 3, 4, 5, 6, 7], n, p=[0.6, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]
            ),
            "annual_turnover_k": np.exp(rng.normal(5, 1.6, n)).round(),
            "employment": np.minimum(np.exp(rng.normal(1.5, 1.5, n)), 2_000).astype(
                np.int64
            ),
            "firm_weight": np.exp(rng.normal(1, 1, n)).clip(0.3, 60),
            "in_frame": rng.random(n) < 0.95,
        }
    )


def _pounds(frame):
    return frame.assign(firm_turnover=frame["annual_turnover_k"] * 1000.0)


def _assign(frame, seed=42, **kwargs):
    return uk_firm_headcount_turnover_pairing_assignment(
        _pounds(frame), industry_groups=GROUPS, seed=seed, **kwargs
    )


def _p(frame) -> np.ndarray:
    return (frame["ons_legal_status"].isin([1, 2, 3, 4]) & frame["in_frame"]).to_numpy()


def test_edges_are_ons_edges_and_bpe_edges_plus_proprietors() -> None:
    assert uk_firm_pairing_edges(1).tolist() == [
        0, 1, 4, 9, 19, 49, 99, 199, 249, 499, 999,
    ]  # fmt: skip
    assert uk_firm_pairing_edges(4).tolist() == uk_firm_pairing_edges(1).tolist()
    assert uk_firm_pairing_edges(2).tolist() == [
        1, 2, 4, 5, 9, 10, 19, 20, 49, 50, 99, 100, 200, 249, 250, 500, 1000,
    ]  # fmt: skip
    assert uk_firm_pairing_edges(3)[:3].tolist() == [2, 3, 4]


@pytest.mark.parametrize("seed", range(6))
def test_band_counts_hold_and_nothing_outside_p_moves(seed) -> None:
    frame = _random(seed)
    untouched = frame.copy()
    new, record = _assign(frame)
    pd.testing.assert_frame_equal(frame, untouched)
    p = _p(frame)
    old = frame["employment"].to_numpy()
    w = frame["firm_weight"].to_numpy()
    np.testing.assert_array_equal(new[~p], old[~p])
    assert record["rows"] == int(p.sum())
    for status in (1, 2, 3, 4):
        mine = p & (frame["ons_legal_status"] == status).to_numpy()
        for edge in uk_firm_pairing_edges(status):
            change = w[mine & (new <= edge)].sum() - w[mine & (old <= edge)].sum()
            assert abs(change) <= 2 * record["largest_row_weight"]
    assert record["largest_national_band_miss"] <= 2 * record["largest_row_weight"]
    json.dumps(record)


def test_unit_weights_reproduce_each_cell_exactly() -> None:
    """With equal weights every cut is exact, so each cell keeps its own
    headcounts, only in another order."""

    frame = _random(1).assign(firm_weight=1.0)
    new, record = _assign(frame)
    p = _p(frame)
    for _, cell in frame[p].groupby(["sic_code", "ons_legal_status"]):
        np.testing.assert_array_equal(
            np.sort(new[cell.index]), np.sort(cell["employment"].to_numpy())
        )
    assert record["emptied_bands"] == 0
    assert record["largest_national_band_miss"] == pytest.approx(0.0, abs=1e-6)
    assert record["employees_after"] == pytest.approx(record["employees_before"])


def test_strength_one_orders_headcount_by_turnover_in_every_cell() -> None:
    frame = _random(2)
    new, _ = _assign(frame, strength=1.0)
    for _, cell in frame[_p(frame)].groupby(["sic_code", "ons_legal_status"]):
        got = pd.DataFrame({"t": cell["annual_turnover_k"], "e": new[cell.index]})
        by = got.groupby("t")["e"]
        low, high = by.min().to_numpy(), by.max().to_numpy()
        # Rounding by a running miss may put a neighbour one below.
        assert np.all(low[1:] >= high[:-1] - 1)


def test_the_default_strength_orders_headcount_strongly_not_fully() -> None:
    frame = _random(3).assign(firm_weight=1.0)
    new, record = _assign(frame)
    assert record["strength"] == 0.955
    cell = frame[
        _p(frame) & (frame["ons_legal_status"] == 1) & (frame["sic_code"] == 10)
    ]
    rank = pd.Series(new[cell.index]).corr(
        cell["annual_turnover_k"].reset_index(drop=True), method="spearman"
    )
    assert 0.85 < rank < 0.99


def test_the_rule_does_not_depend_on_row_order() -> None:
    frame = _random(4)
    a, ra = _assign(frame)
    order = np.random.default_rng(9).permutation(len(frame))
    b, rb = _assign(frame.iloc[order].reset_index(drop=True))
    np.testing.assert_array_equal(b, a[order])
    assert ra["emptied_bands"] == rb["emptied_bands"]


def test_the_seed_changes_the_draw() -> None:
    frame = _random(5)
    assert np.any(_assign(frame, seed=42)[0] != _assign(frame, seed=43)[0])


def test_the_two_uniforms_have_their_own_salts(monkeypatch) -> None:
    salts = []
    real = t10p.stable_identity_uniforms
    monkeypatch.setattr(
        t10p,
        "stable_identity_uniforms",
        lambda keys, *, seed, salt: (
            salts.append(salt) or real(keys, seed=seed, salt=salt)
        ),
    )
    _assign(_random(0))
    assert salts == ["uk_firm_t10p_ties", "uk_firm_t10p_pairing"]


def test_cuts_take_the_boundary_that_brings_the_running_miss_nearest_zero() -> None:
    cumulative = np.array([0.0, 3.0, 6.0, 9.0])
    miss = np.zeros(1)
    # Target 4: 3 (miss -1) beats 6 (miss +2).
    assert t10p._cuts(cumulative, np.array([4.0]), miss).tolist() == [1]
    assert miss.tolist() == [-1.0]
    # Target 4 again: 3 gives -2, 6 gives +1.
    assert t10p._cuts(cumulative, np.array([4.0]), miss).tolist() == [2]
    assert miss.tolist() == [1.0]
    # A tie takes the lower boundary.
    miss = np.zeros(1)
    assert t10p._cuts(cumulative, np.array([4.5]), miss).tolist() == [1]


def test_cuts_never_cross_and_an_empty_band_stays_empty() -> None:
    cumulative = np.array([0.0, 10.0, 20.0])
    # The second edge alone would take 0 rows; the first has taken 1.
    miss = np.array([0.0, 8.0])
    cuts = t10p._cuts(cumulative, np.array([6.0, 7.0]), miss)
    assert cuts.tolist() == [1, 1]
    assert miss.tolist() == [4.0, 11.0]  # the raise is counted
    # No firms between the two edges: the same cut.
    miss = np.array([0.0, 50.0])
    assert t10p._cuts(cumulative, np.array([6.0, 6.0]), miss).tolist() == [1, 1]
    # Edges at 0 and at the whole cell.
    miss = np.zeros(2)
    assert t10p._cuts(cumulative, np.array([0.0, 20.0]), miss).tolist() == [0, 2]


def test_slice_means_are_the_donors_weighted_quantile_slices() -> None:
    got = t10p._slice_means(
        np.array([10.0, 20.0]), np.array([1.0, 1.0]), np.array([1.0, 2.0, 1.0])
    )
    # Scaled to the donors' total of 2: slices of 0.5, 1 and 0.5.
    np.testing.assert_allclose(got, [10.0, 15.0, 20.0])


def test_rounding_keeps_the_running_miss_near_zero() -> None:
    out, miss = t10p._round_running(np.array([1.5, 1.5, 2.0, 1.25]), np.ones(4), 0.0)
    assert out.tolist() == [1, 2, 2, 1]  # a tie rounds down
    assert miss == pytest.approx(-0.25)


def _two_divisions(weight, employment) -> pd.DataFrame:
    """The same companies in divisions 10 and 20, turnover rising down the rows."""

    n = len(weight)
    return pd.DataFrame(
        {
            "firm_id": np.arange(1, 2 * n + 1),
            "sic_code": [10] * n + [20] * n,
            "ons_legal_status": 1,
            "annual_turnover_k": [*range(1, n + 1)] * 2,
            "employment": employment * 2,
            "firm_weight": weight * 2,
            "in_frame": True,
        }
    )


def test_the_count_miss_is_carried_to_the_next_division_in_ascending_order() -> None:
    """Edge 4: target 4, boundaries 3 and 6. Division 10 takes 3 (miss -1);
    division 20 then takes 6 (miss +1), not 3 again (miss -2)."""

    frame = _two_divisions([3.0, 3.0, 4.0], [10, 10, 2])
    new, record = _assign(frame, strength=1.0)
    assert new.tolist() == [2, 10, 10, 2, 2, 10]
    assert record["national_band_miss"]["1"]["<=4"] == pytest.approx(1.0)


def test_the_rounding_miss_is_carried_to_the_next_division() -> None:
    """The first firm's slice mean is 5.5 in both divisions: down, then up."""

    new, _ = _assign(_two_divisions([2.0, 1.0], [6, 5]), strength=1.0)
    assert new.tolist() == [5, 6, 6, 6]


def test_the_order_is_the_pre_registered_score() -> None:
    from statistics import NormalDist

    from microcosm.build.stochastic_assignment import stable_identity_uniforms

    frame = _random(7).assign(firm_weight=1.0)
    new, _ = _assign(frame)
    mine = _p(frame) & ((frame["ons_legal_status"] == 1) & (frame["sic_code"] == 10))
    cell = frame[mine]
    tie, u = (
        stable_identity_uniforms(cell["firm_id"].to_numpy(), seed=42, salt=salt)
        for salt in ("uk_firm_t10p_ties", "uk_firm_t10p_pairing")
    )
    rank = np.empty(len(cell))
    rank[np.lexsort((tie, cell["annual_turnover_k"]))] = np.arange(len(cell))
    phi = np.vectorize(NormalDist().inv_cdf)
    z = 0.955 * phi((rank + 0.5) / len(cell)) + (1 - 0.955**2) ** 0.5 * phi(u)
    assert new[cell.index][np.argsort(z)].tolist() == sorted(cell["employment"])


def test_a_light_row_inside_one_headcount_takes_that_headcount() -> None:
    """Definition 9, however small the row is beside its band."""

    donors = np.array([1.0e6 + 0.1, 1.0e6 + 0.3, 1.0e6])
    receivers = np.array([1.2e6, *[1e-5] * 50, donors.sum() - 1.2e6])
    got = t10p._slice_means(np.array([10.0, 21.0, 30.0]), donors, receivers)
    assert np.all(got[1:-1] == 21.0)


def test_a_group_with_scattered_divisions_stops() -> None:
    with pytest.raises(UKFirmHeadcountTurnoverPairingStopError, match="no Table 12"):
        uk_firm_headcount_turnover_pairing_assignment(
            _pounds(_random(0)), industry_groups=GROUPS[:-1], seed=42
        )


def test_non_consecutive_groups_stop(monkeypatch) -> None:
    monkeypatch.setattr(
        t10p,
        "industry_group_divisions",
        lambda keys: {d: "a" if d in (1, 10) else "b" for d in DIVISIONS},
    )
    with pytest.raises(UKFirmHeadcountTurnoverPairingStopError, match="consecutive"):
        _assign(_random(0))


def test_a_national_miss_above_two_row_weights_stops(monkeypatch) -> None:
    monkeypatch.setattr(
        t10p, "_cuts", lambda cumulative, targets, miss: np.zeros(len(targets), int)
    )
    with pytest.raises(UKFirmHeadcountTurnoverPairingStopError):
        _assign(_random(0).assign(employment=5))


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("employment", -1, "whole numbers"),
        ("firm_weight", 0.0, "positive"),
        ("annual_turnover_k", np.nan, "finite"),
    ],
)
def test_bad_inputs_are_refused(column, value, match) -> None:
    frame = _random(0)
    frame[column] = frame[column].astype(np.float64)
    frame.loc[np.flatnonzero(_p(frame))[0], column] = value
    with pytest.raises(ValueError, match=match):
        _assign(frame)


def test_apply_changes_employment_only() -> None:
    frame = _random(6)
    out, record = apply_uk_firm_headcount_turnover_pairing(
        frame, industry_groups=GROUPS, seed=42
    )
    pd.testing.assert_frame_equal(
        out.drop(columns="employment"), frame.drop(columns="employment")
    )
    assert out["employment"].dtype == frame["employment"].dtype
    assert record["moved_rows"] == int((out["employment"] != frame["employment"]).sum())
    np.testing.assert_array_equal(out["employment"], _assign(frame)[0])


# --- the flags through the real build at test size ---------------------------------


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


# T5-ph's step recipe at test size.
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
    "pay_by_size_dir": FIXTURES / "firm_pay_by_size_2015",
    "pay_by_size_post_hoc": True,
}


def _build(root: Path, name: str, **kwargs):
    rules = _Paper()
    return build_uk_firm_dataset(
        processed_dir=FIXTURES / "firm_2024_25",
        attributes_dir=FIXTURES / "firm_attributes_2025",
        output_dir=root / name,
        rules=rules,
        config=UKFirmGenerationConfig(
            seed=42,
            n_iterations=20,
            sample_window_fraction=0.02,
            sample_tail_fraction=0.005,
            firm_rules=rules,
        ).with_vintage("2024-25"),
        **{**RECIPE, **kwargs},
    )


P_COLUMNS = {
    "ons_employment",
    "firm_employees",
    "firm_employee_size_band",
    "firm_is_single_director_company",
    "firm_employment_allowance_rule_claims",
    "firm_employees_below_secondary_threshold",
    "firm_qualifying_rd_expenditure",
    "firm_is_sme",
}
P_AND_7_COLUMNS = {
    "firm_paybill",
    "firm_mean_pay",
    "firm_paybill_below_secondary_threshold",
    "firm_claims_employment_allowance",
}


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    return ~((a == b).to_numpy() | (a.isna() & b.isna()).to_numpy())


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t10p")
    return {
        "off": _build(root, "off"),
        "pairing": _build(root, "pairing", **{FLAG: True}),
    }


def test_the_default_never_enters_the_new_code(tmp_path, monkeypatch, builds) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    parameters = inspect.signature(build_uk_firm_dataset).parameters
    assert parameters[FLAG].default is False
    monkeypatch.setattr(firm_build, f"apply_uk_firm_{FLAG}", refuse)
    plain = _build(tmp_path, "plain")
    pd.testing.assert_frame_equal(plain["table"], builds["off"]["table"])
    assert KEY not in plain["receipt"]
    assert FLAG not in plain["receipt"]["config"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"bpe_mid_headcount": False}, "needs bpe_dir, bpe_mid_headcount"),
        ({"legal_status_counts": False}, "needs bpe_dir, bpe_mid_headcount"),
        ({"bpe_large_headcount": True}, "cannot be combined"),
        ({"headcount_coverage": True}, "cannot be combined"),
        ({"bpe_turnover": True}, "cannot be combined"),
    ],
)
def test_flag_dependencies(tmp_path, monkeypatch, change, match) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    with pytest.raises(ValueError, match=match):
        _build(tmp_path, "x", **{FLAG: True, **change})


def test_the_pairing_moves_only_the_listed_columns_on_their_rows(builds) -> None:
    ref, step = builds["off"]["table"], builds["pairing"]["table"]
    assert list(ref.columns) == list(step.columns)
    changed = {c for c in ref.columns if _differs(ref, step, c).any()}
    assert "ons_employment" in changed
    assert changed <= P_COLUMNS | P_AND_7_COLUMNS | {"firm_rateable_value"}
    status = ref["ons_legal_status"].to_numpy()
    p = np.isin(status, [1, 2, 3, 4]) & ref["in_frame"].to_numpy(bool)
    for column in P_COLUMNS & changed:
        assert not np.any(_differs(ref, step, column) & ~p), column
    for column in P_AND_7_COLUMNS & changed:
        assert not np.any(_differs(ref, step, column) & ~(p | (status == 7))), column


def test_the_receipt_carries_the_pairing_record(builds) -> None:
    receipt = builds["pairing"]["receipt"]
    assert receipt["config"][FLAG] is True
    record = receipt[KEY]
    assert record["status"] == "assumed"
    assert "does not fix the 1,000+ firms" in record["labels"]
    assert KEY not in builds["off"]["receipt"]


def test_the_build_equals_the_rule_on_the_exported_table(builds) -> None:
    """Stage 0 rests on this: the pure function on the flag-off table gives the
    flag-on build's employment."""

    ref, step = builds["off"]["table"], builds["pairing"]["table"]
    groups = pd.read_csv(
        FIXTURES / "firm_attributes_2025" / "ons_legal_status_employment.csv",
        dtype=str,
    )["industry_group"]
    new, _ = uk_firm_headcount_turnover_pairing_assignment(
        ref,
        industry_groups=groups,
        seed=builds["off"]["receipt"]["seed"],
        employment_column="ons_employment",
        division_column="firm_sic_division",
    )
    np.testing.assert_array_equal(new, step["ons_employment"].to_numpy())
