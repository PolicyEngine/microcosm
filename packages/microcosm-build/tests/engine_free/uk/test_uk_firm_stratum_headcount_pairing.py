"""Step RBP: T10p-3's headcount-to-turnover matching on the large-firm stratum.

The rule tests are T10p-3's (``firm_headcount_turnover_pairing.py`` is an
unchanged copy) and run on synthetic frames only; no test reads a value from
data. The option is tested through the real build at test size, with RB2's
large-firm stratum on, on made-up build inputs.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_build as firm_build
import microcosm.build.uk_runtime.firm_headcount_turnover_pairing as t10p
from microcosm.build.uk_runtime.firm_build import (
    UK_FIRM_STRATUM_PAIRING_LABEL_REPLACED,
    UK_FIRM_STRATUM_PAIRING_LABEL_REPLACEMENT,
    UK_FIRM_STRATUM_PAIRING_LABELS,
    build_uk_firm_dataset,
)
from microcosm.build.uk_runtime.firm_generation import UKFirmGenerationConfig
from microcosm.build.uk_runtime.firm_headcount_turnover_pairing import (
    UKFirmHeadcountTurnoverPairingStopError,
    apply_uk_firm_headcount_turnover_pairing,
    uk_firm_headcount_turnover_pairing_assignment,
    uk_firm_pairing_edges,
)
from microcosm.build.uk_runtime.firm_large_firm_stratum import (
    UK_FIRM_LARGE_FIRM_STRATUM_ID_START,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.microcosm_build.uk_firm_stratum_tables import (
    write_made_up_build_inputs,
)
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


def test_t10p_a_national_miss_above_two_row_weights_stops(monkeypatch) -> None:
    monkeypatch.setattr(
        t10p,
        "_cuts",
        lambda cumulative, targets, miss, *flags: np.zeros(len(targets), int),
    )
    with pytest.raises(UKFirmHeadcountTurnoverPairingStopError):
        _assign(
            _random(0).assign(employment=5),
            count_carry_reset_per_group=False,
            national_preference=False,
        )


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


# --- T10p-2: the count carry reset per industry group (section 4a) -----------------

ONS_EDGES = (4, 9, 19, 49, 99, 249)
BPE_EDGES = (0, 1, 4, 9, 19, 49, 99, 199, 249, 499, 999)
OWNERS = {1: 0, 2: 1, 3: 2, 4: 0}


def _groups_by_hand() -> dict[int, str]:
    out = {}
    for key in GROUPS:
        low, _, high = key.partition("-")
        for division in range(int(low), int(high or low) + 1):
            out[division] = key
    return out


def _independent_carry(
    frame: pd.DataFrame, seed: int, strength: float, prefer: bool = False
) -> dict:
    """F and M per status, group and edge, from the pre-registration's words
    (section 4, definitions 1-7; with ``prefer``, T10p-3's definitions 11-12),
    written without the module's code. With ``prefer``, also N and the counts
    per status and edge, under the key ``"national"``."""

    from scipy.special import ndtri

    from microcosm.build.stochastic_assignment import (
        integer_record_keys,
        stable_identity_uniforms,
    )

    f = _pounds(frame)[_p(frame)].reset_index(drop=True)
    keys = integer_record_keys(f["firm_id"].to_numpy(), label="firm_id")
    tie = stable_identity_uniforms(keys, seed=seed, salt="uk_firm_t10p_ties")
    u = stable_identity_uniforms(keys, seed=seed, salt="uk_firm_t10p_pairing")
    u = np.maximum(u, np.finfo(np.float64).tiny)
    group_of = _groups_by_hand()
    out: dict[str, dict[str, dict]] = {}
    for status in (1, 2, 3, 4):
        edges = sorted({*ONS_EDGES, *(e + OWNERS[status] for e in BPE_EDGES)})
        mine = f["ons_legal_status"].to_numpy() == status
        if not mine.any():
            continue
        out[str(status)] = {}
        group = None
        n = np.zeros(len(edges))
        counts = {
            key: np.zeros(len(edges), dtype=np.int64)
            for key in ("both", "one", "differs", "up_forced", "up_free")
        }
        divisions = f["sic_code"].astype(int).to_numpy()
        for division in sorted(set(divisions[mine])):
            rows = np.flatnonzero(mine & (divisions == division))
            if group_of[division] != group:
                group = group_of[division]
                m = np.zeros(len(edges))
                forced = np.zeros(len(edges), dtype=np.int64)
                in_group = mine & np.array([group_of[d] == group for d in divisions])
                big_w = f["firm_weight"].to_numpy(np.float64)[in_group].max()
            w = f["firm_weight"].to_numpy(np.float64)[rows]
            emp = f["employment"].to_numpy()[rows]
            turnover = f["firm_turnover"].to_numpy(np.float64)[rows]
            by_turnover = np.lexsort((tie[rows], turnover))
            mid = np.empty(len(rows))
            upper = np.cumsum(w[by_turnover])
            mid[by_turnover] = (upper - 0.5 * w[by_turnover]) / upper[-1]
            z = strength * ndtri(mid) + np.sqrt(1 - strength**2) * ndtri(u[rows])
            new = np.lexsort((tie[rows], z))
            bounds = np.concatenate([[0.0], np.cumsum(w[new])])
            by_emp = np.lexsort((tie[rows], emp))
            old = np.concatenate([[0.0], np.cumsum(w[by_emp])])
            total, tol = bounds[-1], 1e-9 * max(bounds[-1], 1.0)
            last_cut, last_target = 0, 0.0
            for k, edge in enumerate(edges):
                target = old[int(np.sum(emp <= edge))]
                was_moved = False
                if target - last_target <= tol:
                    cut, was_moved = last_cut, True
                elif total - target <= tol:
                    cut = len(bounds) - 1
                elif not prefer:
                    j = int(np.flatnonzero(bounds <= target + tol)[-1])
                    if abs(bounds[j] - target) <= tol:
                        choice = j
                    else:
                        lo_miss = abs(m[k] + bounds[j] - target)
                        hi_miss = abs(m[k] + bounds[j + 1] - target)
                        choice = j + 1 if hi_miss < lo_miss else j
                    was_moved = choice < last_cut
                    cut = max(choice, last_cut)
                else:
                    # Definition 12, in its own words.
                    low = int(np.flatnonzero(bounds <= target + tol)[-1])
                    if abs(bounds[low] - target) <= tol:  # (i) exact: only one
                        cut, was_moved = max(low, last_cut), low < last_cut
                    else:
                        high = low + 1
                        assert high >= last_cut
                        d_lo, d_hi = bounds[low] - target, bounds[high] - target
                        room = max(abs(m[k]), big_w / 2) + tol
                        if low < last_cut:  # (i) the cut is high
                            cut = high
                            was_moved = abs(m[k] + d_hi) > room
                            counts["up_forced" if was_moved else "up_free"][k] += 1
                        else:  # (ii), (iii)
                            t10p2 = high if abs(m[k] + d_hi) < abs(m[k] + d_lo) else low
                            other_d = d_lo if t10p2 == high else d_hi
                            if abs(m[k] + other_d) <= room:
                                counts["both"][k] += 1
                                cut = (
                                    high if abs(n[k] + d_hi) < abs(n[k] + d_lo) else low
                                )
                                counts["differs"][k] += int(cut != t10p2)
                            else:
                                counts["one"][k] += 1
                                cut = t10p2
                change = bounds[cut] - target
                m[k] += change
                n[k] += change
                forced[k] += int(was_moved and change != 0.0)
                last_cut, last_target = cut, target
            out[str(status)][group] = {
                str(e): {"forced": int(a), "miss": float(b)}
                for e, a, b in zip(edges, forced, m, strict=True)
            }
        out[str(status)]["national"] = {
            str(e): {"national_miss": float(n[j])}
            | {key: int(value[j]) for key, value in counts.items()}
            for j, e in enumerate(edges)
        }
    return out


def _lumpy(seed: int, n: int = 3_000) -> pd.DataFrame:
    """Few headcounts, so many bands are empty, and heavy beside light rows."""

    rng = np.random.default_rng(seed)
    frame = _random(seed, n)
    frame["employment"] = rng.choice([1, 2, 3, 6, 25, 300, 1_200], n)
    frame["firm_weight"] = np.where(rng.random(n) < 0.2, 80.0, 1.0) * rng.uniform(
        0.5, 1.5, n
    )
    return frame


def _end_of_group_miss(frame, new) -> dict:
    """M at the end of each group, from the old and new tables alone."""

    p = _p(frame)
    group = frame["sic_code"].map(_groups_by_hand()).to_numpy()
    w = frame["firm_weight"].to_numpy(np.float64)
    old = frame["employment"].to_numpy()
    out = {}
    for status in (1, 2, 3, 4):
        edges = sorted({*ONS_EDGES, *(e + OWNERS[status] for e in BPE_EDGES)})
        for g in GROUPS:
            m = p & (frame["ons_legal_status"].to_numpy() == status) & (group == g)
            if m.any():
                out[(str(status), g)] = {
                    str(e): math.fsum(w[m & (new <= e)]) - math.fsum(w[m & (old <= e)])
                    for e in edges
                }
    return out


def test_t10p3_is_the_default_and_labels_say_so() -> None:
    _, record = _assign(_random(3))
    assert record["count_carry_reset_per_group"] is True
    assert record["national_preference"] is True
    assert record["labels"] == list(t10p.UK_FIRM_T10P3_LABELS)
    assert record["labels"][-3:] == [
        "post hoc: the failing L3 cells of T10p were seen before this rule was written",
        "one attempt",
        "third design; written after T10p failed L3 and T10p-2 failed L2; "
        "both failures were seen",
    ]
    _, two = _assign(_random(3), national_preference=False)
    assert two["labels"] == list(t10p.UK_FIRM_T10P2_LABELS)
    assert "national_carry" not in two and "group_carry" in two
    _, old = _assign(
        _random(3), count_carry_reset_per_group=False, national_preference=False
    )
    assert old["labels"] == list(t10p.UK_FIRM_HEADCOUNT_TURNOVER_PAIRING_LABELS)
    assert "group_carry" not in old
    with pytest.raises(ValueError, match="national_preference needs"):
        _assign(_random(3), count_carry_reset_per_group=False)


@pytest.mark.parametrize("prefer", [False, True])
@pytest.mark.parametrize("make", [_random, _lumpy])
@pytest.mark.parametrize(("seed", "strength"), [(1, 0.955), (2, 1.0), (3, 0.5)])
def test_an_independent_count_of_f_and_m_agrees(make, seed, strength, prefer) -> None:
    frame = make(seed)
    new, record = _assign(
        frame, seed=seed, strength=strength, national_preference=prefer
    )
    mine = _independent_carry(frame, seed, strength, prefer)
    national = {status: groups.pop("national") for status, groups in mine.items()}
    theirs = record["group_carry"]
    assert set(mine) == set(theirs)
    if prefer:
        names = {
            "both": "both_allowed",
            "one": "one_allowed",
            "differs": "national_choice_differs",
            "up_forced": "moved_up_forced",
            "up_free": "moved_up_not_forced",
        }
        for status, edges in national.items():
            got = record["national_carry"][status]
            for edge, v in edges.items():
                assert got[edge]["national_miss"] == pytest.approx(
                    v["national_miss"], abs=1e-9
                )
                for short, long in names.items():
                    assert got[edge][long] == v[short], (status, edge, long)
    for status, groups in mine.items():
        assert set(groups) == set(theirs[status])
        for group, edges in groups.items():
            got = theirs[status][group]["edges"]
            assert {e: v["forced"] for e, v in edges.items()} == {
                e: v["forced"] for e, v in got.items()
            }
            for edge, v in edges.items():
                assert got[edge]["miss"] == pytest.approx(v["miss"], abs=1e-9)
    # M at the end of each group, again, from the tables alone.
    for (status, group), edges in _end_of_group_miss(frame, new).items():
        got = theirs[status][group]["edges"]
        for edge, value in edges.items():
            assert got[edge]["miss"] == pytest.approx(value, abs=1e-9)


def test_the_lumpy_tables_force_some_cuts() -> None:
    _, record = _assign(_lumpy(1))
    forced = [
        v["forced"]
        for groups in record["group_carry"].values()
        for g in groups.values()
        for v in g["edges"].values()
    ]
    assert sum(forced) > 0


def test_the_bound_holds_on_many_made_up_tables() -> None:
    """B1 at the end of every group, and B2 for every ONS band."""

    for seed, prefer in ((s, p) for s in range(12) for p in (False, True)):
        for make in (_random, _lumpy):
            frame = make(seed)
            new, record = _assign(frame, seed=seed, national_preference=prefer)
            for groups in record["group_carry"].values():
                for g in groups.values():
                    w = g["largest_row_weight"]
                    for v in g["edges"].values():
                        assert abs(v["miss"]) <= w * (0.5 + v["forced"]) + 1e-6
                    for low, high in zip(
                        (None, *ONS_EDGES), (*ONS_EDGES, None), strict=True
                    ):
                        upper = g["edges"][str(high)] if high else None
                        lower = g["edges"][str(low)] if low else None
                        band = (upper["miss"] if upper else 0.0) - (
                            lower["miss"] if lower else 0.0
                        )
                        f = (upper["forced"] if upper else 0) + (
                            lower["forced"] if lower else 0
                        )
                        half = 0.5 * ((upper is not None) + (lower is not None))
                        assert abs(band) <= w * (half + f) + 1e-6


def _from_z_order(cells: list[tuple[int, list[tuple[int, float]]]], status: int):
    """Rows (headcount, weight) listed in the new order; at strength 1 the new
    order is the turnover order."""

    rows = []
    for division, cell in cells:
        for rank, (emp, w) in enumerate(cell):
            rows.append((division, emp, w, rank + 1))
    n = len(rows)
    return pd.DataFrame(
        {
            "firm_id": np.arange(1, n + 1),
            "sic_code": [r[0] for r in rows],
            "ons_legal_status": status,
            "annual_turnover_k": [float(r[3]) for r in rows],
            "employment": [r[1] for r in rows],
            "firm_weight": [r[2] for r in rows],
            "in_frame": True,
        }
    )


def _ons_band_miss(frame, new, low, high) -> float:
    w = frame["firm_weight"].to_numpy(np.float64)
    old = frame["employment"].to_numpy()
    return math.fsum(w[(new >= low) & (new <= high)]) - math.fsum(
        w[(old >= low) & (old <= high)]
    )


def test_two_divisions_can_miss_l3_by_more_than_two_rows_without_a_stop() -> None:
    """The second reader's example: status 2, W 0.8, band 10-19 misses by 1.85."""

    frame = _from_z_order(
        [
            (10, [(30, 0.4), (8, 0.8), (15, 0.05)]),
            (20, [(20, 0.75), (5, 0.15), (5, 0.2), (10, 0.8)]),
        ],
        status=2,
    )
    new, record = _assign(frame, strength=1.0, national_preference=False)
    g = record["group_carry"]["2"]["10-33"]
    assert g["largest_row_weight"] == 0.8
    band = _ons_band_miss(frame, new, 10, 19)
    assert band == pytest.approx(1.85)
    assert band / 0.8 > 2.0
    assert band == pytest.approx(g["edges"]["19"]["miss"] - g["edges"]["9"]["miss"])
    assert g["edges"]["9"]["forced"] + g["edges"]["19"]["forced"] >= 2


def test_the_miss_can_grow_with_the_divisions_of_a_group_without_a_stop() -> None:
    """The second reader's chain: band 10-19 gains 0.9 W per two divisions."""

    b0 = [(15, 1.0), (3, 0.45)]
    a = [(30, 1.0), (3, 0.10)]
    b = [(15, 1.0), (3, 0.90)]
    for cells, expected in ((5, 2.25), (7, 3.15)):
        order = [b0, *([a, b] * ((cells - 1) // 2))]
        frame = _from_z_order(
            list(zip(range(10, 10 + cells), order, strict=True)), status=1
        )
        new, record = _assign(frame, strength=1.0, national_preference=False)
        assert _ons_band_miss(frame, new, 10, 19) == pytest.approx(expected)


def test_the_reset_is_per_status_even_without_rows_in_a_groups_first_division() -> None:
    """Status 2 has a heavy division in group 01-03 and its next cell in
    division 20 (group 10-33), whose first division 10 holds only status 1."""

    heavy = _from_z_order([(3, [(30, 9.0), (2, 1.0), (8, 7.0)])], status=2)
    light = _from_z_order([(20, [(5, 0.3), (2, 0.2), (8, 0.25)])], status=2)
    other = _from_z_order([(10, [(3, 1.0), (7, 1.0)])], status=1)
    frame = pd.concat([heavy, light, other], ignore_index=True)
    frame["firm_id"] = np.arange(1, len(frame) + 1)
    new, record = _assign(frame, strength=1.0)
    ends = _end_of_group_miss(frame, new)
    got = record["group_carry"]["2"]["10-33"]["edges"]
    for edge, value in ends[("2", "10-33")].items():
        assert got[edge]["miss"] == pytest.approx(value, abs=1e-12)
    # Without the reset, division 20 starts from division 3's miss.
    _, before = _assign(
        frame,
        strength=1.0,
        count_carry_reset_per_group=False,
        national_preference=False,
    )
    assert "group_carry" not in before


@pytest.mark.parametrize("make", [_random, _lumpy])
def test_w_is_the_largest_row_of_the_status_in_the_group(make) -> None:
    frame = make(5)
    _, record = _assign(frame)
    group = frame["sic_code"].map(_groups_by_hand())
    p = _p(frame)
    for status, groups in record["group_carry"].items():
        for g, entry in groups.items():
            m = p & (frame["ons_legal_status"] == int(status)) & (group == g)
            assert entry["largest_row_weight"] == frame.loc[m, "firm_weight"].max()
            for v in entry["edges"].values():
                assert 0 <= v["forced_beyond_tolerance"] <= v["forced"]


def _heavy_then_light(seed: int) -> pd.DataFrame:
    """Section 4a's table: a heavy division (rows of about 100 firms) in one
    group, then a group of three light divisions (rows of about 4), as
    education (85) then health and social care (86-88)."""

    rng = np.random.default_rng(seed)
    parts = []
    for division, n, low, high in (
        (85, 60, 60.0, 115.0),
        (86, 400, 1.0, 4.0),
        (87, 400, 1.0, 4.0),
        (88, 400, 1.0, 4.0),
    ):
        parts.append(
            pd.DataFrame(
                {
                    "sic_code": division,
                    "ons_legal_status": rng.choice([2, 3], n),
                    "annual_turnover_k": np.exp(rng.normal(5, 1.6, n)).round(),
                    "employment": rng.choice([1, 3, 6, 12, 25, 40], n),
                    "firm_weight": rng.uniform(low, high, n),
                    "in_frame": True,
                }
            )
        )
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "firm_id", rng.permutation(np.arange(100, 100 + len(frame))))
    return frame


@pytest.mark.parametrize("seed", [43, 44, 45, 46])
def test_a_heavy_division_does_not_reach_the_next_group(seed) -> None:
    groups = ["80-85", "86-88"]
    frame = _heavy_then_light(seed)
    new, record = uk_firm_headcount_turnover_pairing_assignment(
        _pounds(frame), industry_groups=groups, seed=seed
    )
    w = frame["firm_weight"].to_numpy()
    old = frame["employment"].to_numpy()
    light = frame["sic_code"].to_numpy() >= 86
    for status in ("2", "3"):
        entry = record["group_carry"][status]["86-88"]
        mine = light & (frame["ons_legal_status"].to_numpy() == int(status))
        assert entry["largest_row_weight"] == w[mine].max() <= 4.0
        for low, high in zip((0, *ONS_EDGES), (*ONS_EDGES, None), strict=True):
            top = np.inf if high is None else high
            miss = math.fsum(w[mine & (new > low) & (new <= top)]) - math.fsum(
                w[mine & (old > low) & (old <= top)]
            )
            upper = entry["edges"][str(high)]["forced"] if high else 0
            lower = entry["edges"][str(low)]["forced"] if low else 0
            half = 0.5 * ((high is not None) + (low != 0))
            assert (
                abs(miss) <= entry["largest_row_weight"] * (half + upper + lower) + 1e-9
            )


def test_a_miss_above_the_bound_stops(monkeypatch) -> None:
    def broken(cumulative, targets, miss, *flags):
        miss -= targets  # every cut at 0 rows, and not marked as forced
        return np.zeros(len(targets), int)

    monkeypatch.setattr(t10p, "_cuts", broken)
    monkeypatch.setattr(t10p, "_cuts_preferring_national", broken)
    for prefer in (False, True):
        with pytest.raises(UKFirmHeadcountTurnoverPairingStopError, match="its bound"):
            _assign(_random(0), national_preference=prefer)


def test_the_rounding_miss_still_runs_across_groups() -> None:
    """Q1: the headcount rounding carry is not reset. Division 3 (group 01-03)
    rounds 5.5 down; division 10 (group 10-33) then rounds it up."""

    frame = _two_divisions([2.0, 1.0], [6, 5]).assign(sic_code=[3, 3, 10, 10])
    new, _ = _assign(frame, strength=1.0)
    assert new.tolist() == [5, 6, 6, 6]


# T10p-3: definition 12 on hand-made cells (sealed pre-registration, section 4a).


def _counts(edges: int) -> dict[str, np.ndarray]:
    return {name: np.zeros(edges, dtype=np.int64) for name in t10p._NATIONAL_COUNTS}


def _play(groups, prefer=True, national=None, edges=1):
    """Cells through the cut rule, group by group. A group is (W, cells); a
    cell is (row weights in z order, targets). Returns N, and per cell
    (cuts, M, N, F, counts)."""

    n = np.zeros(edges) if national is None else np.array(national, float)
    trace = []
    for big_w, cells in groups:
        m = np.zeros(edges)
        f = np.zeros(edges, dtype=np.int64)
        for weights, targets in cells:
            cumulative = np.concatenate([[0.0], np.cumsum(weights)])
            forced = np.zeros(edges, dtype=bool)
            wide = np.zeros(edges, dtype=bool)
            counts = _counts(edges)
            if prefer:
                cuts = t10p._cuts_preferring_national(
                    cumulative,
                    np.array(targets, float),
                    m,
                    n,
                    0.5 * big_w,
                    forced,
                    wide,
                    counts,
                )
            else:
                before = m.copy()
                cuts = t10p._cuts(cumulative, np.array(targets, float), m, forced, wide)
                n += m - before
            f += forced
            trace.append((cuts.tolist(), m.copy(), n.copy(), f.copy(), counts))
    return n, trace


_A = [
    (1.0, [([1.0, 1.0], [0.6])]),
    (1.0, [([0.75, 1.0], [0.45]), ([1.0, 1.0], [0.6])]),
]


def test_example_a_t10p3_can_end_worse_than_t10p2() -> None:
    assert _play(_A, prefer=False)[0][0] == pytest.approx(0.10)
    assert _play(_A)[0][0] == pytest.approx(0.35)


def test_example_b_t10p3_can_end_better() -> None:
    b = [_A[0], (1.0, [_A[1][1][0]])]
    assert _play(b, prefer=False)[0][0] == pytest.approx(0.70)
    assert _play(b)[0][0] == pytest.approx(-0.05)


def test_example_c_n_grows_with_the_groups_under_both_rules() -> None:
    c = [(1.0, [([1.0, 1.0], [0.6])])] * 20
    assert _play(c, prefer=False)[0][0] == pytest.approx(8.0)
    assert _play(c)[0][0] == pytest.approx(8.0)


def test_example_g_the_gap_can_grow_with_the_groups() -> None:
    x = (1.0, [([0.5, 1.0], [0.3]), ([1.0, 1.0], [0.55])])
    y = (1.0, [([0.5, 1.0], [0.2]), ([1.0, 1.0], [0.45])])
    for pairs in (1, 2, 5, 10):
        assert _play([x, y] * pairs, prefer=False)[0][0] == pytest.approx(0.0)
        assert _play([x, y] * pairs)[0][0] == pytest.approx(-0.5 * pairs)


def test_example_d_a_float_level_exact_match_is_taken_without_a_stop() -> None:
    d = [
        (
            1.0,
            [
                ([1.0, 1.0], [0.5]),
                ([0.1, 0.2, 1.0], [0.30000000000000004 + 1e-12]),
            ],
        )
    ]
    _, trace = _play(d)
    assert trace[1][0] == [2]
    assert trace[1][3][0] == 0
    assert abs(trace[1][1][0]) <= 1.0 * 0.5 + 1e-9


def test_example_e_a_cut_at_the_previous_cut_is_not_forced_if_it_passes() -> None:
    e = [(1.0, [([1.0, 0.6, 1.0], [1.35, 1.45])])]
    n, trace = _play(e, national=[0.0, 0.4], edges=2)
    cuts, m, n_after, f, counts = trace[0]
    assert cuts == [2, 2]
    assert m == pytest.approx([0.25, 0.15])
    assert n_after == pytest.approx([0.25, 0.55])
    assert f.tolist() == [0, 0]
    assert counts["moved_up_not_forced"].tolist() == [0, 1]


def test_example_f_both_ends_just_beyond_half_w_keep_a_choice() -> None:
    rng = np.random.default_rng(1)
    seen = 0
    for _ in range(20_000):
        a, w = rng.uniform(0, 10), rng.uniform(0.1, 3)
        cumulative = np.array([0.0, a, a + w])
        t = (cumulative[1] + cumulative[2]) / 2
        if abs(cumulative[1] - t) > w / 2 and abs(cumulative[2] - t) > w / 2:
            seen += 1
            _, trace = _play([(w, [([a, w], [t])])])
            assert trace[0][0] in ([1], [2])
            assert abs(trace[0][1][0]) <= w / 2 + 1e-9 * (a + w)
    assert seen > 0


def test_fables_example_forces_the_second_cut_without_a_stop() -> None:
    """Rows 1 and 1; targets 0.05 and 0.10; M -0.5 and +0.4 on entry."""

    cumulative = np.array([0.0, 1.0, 2.0])
    m = np.array([-0.5, 0.4])
    n = m.copy()
    forced = np.zeros(2, dtype=bool)
    wide = np.zeros(2, dtype=bool)
    counts = _counts(2)
    cuts = t10p._cuts_preferring_national(
        cumulative, np.array([0.05, 0.10]), m, n, 0.5, forced, wide, counts
    )
    assert cuts.tolist() == [1, 1]
    assert forced.tolist() == [False, True]
    assert m == pytest.approx([0.45, 1.3])
    assert abs(m[1]) <= 1.0 * (0.5 + 1)
    assert counts["moved_up_forced"].tolist() == [0, 1]


def _one_group(frame: pd.DataFrame) -> pd.DataFrame:
    keep = frame["sic_code"].astype(int).between(10, 33)
    return frame[keep].reset_index(drop=True)


@pytest.mark.parametrize("seed", range(4))
def test_a_status_first_group_gives_t10p2_cuts(seed) -> None:
    """In each status's first group N equals M, so the choice is T10p-2's."""

    frame = _one_group(_random(seed))
    new3, _ = _assign(frame, seed=seed)
    new2, _ = _assign(frame, seed=seed, national_preference=False)
    assert np.array_equal(new3, new2)


def test_near_equal_weights_leave_the_preference_mostly_idle() -> None:
    frame = _random(7)
    rng = np.random.default_rng(7)
    frame["firm_weight"] = 10.0 * rng.uniform(0.99, 1.01, len(frame))
    _, record = _assign(frame, seed=7)
    both = one = 0
    for edges in record["national_carry"].values():
        for v in edges.values():
            both += v["both_allowed"]
            one += v["one_allowed"]
    assert both + one > 0
    assert both / (both + one) < 0.05


@pytest.mark.parametrize("make", [_random, _lumpy])
def test_n_is_the_national_band_count_miss_and_the_sum_of_group_ends(make) -> None:
    frame = make(11)
    new, record = _assign(frame, seed=11)
    for status, edges in record["national_carry"].items():
        bands = list(record["national_band_miss"][status].values())
        groups = record["group_carry"][status]
        weight = frame.loc[
            _p(frame) & (frame["ons_legal_status"] == int(status)), "firm_weight"
        ].sum()
        for j, (edge, v) in enumerate(edges.items()):
            assert v["national_miss"] == pytest.approx(
                math.fsum(bands[: j + 1]), abs=1e-9 * weight
            )
            ends = math.fsum(g["edges"][edge]["miss"] for g in groups.values())
            assert v["national_miss"] == pytest.approx(ends, abs=1e-9 * weight)


def test_on_varied_weights_t10p3_cancels_more_of_the_national_miss_here() -> None:
    """Shown on these made-up tables, not claimed in general (examples A, G)."""

    total = {False: 0.0, True: 0.0}
    for seed in range(6):
        frame = _random(seed)
        for prefer in (False, True):
            new, record = _assign(frame, seed=seed, national_preference=prefer)
            old = frame["employment"].to_numpy()
            w = frame["firm_weight"].to_numpy()
            p = _p(frame)
            for edge in ONS_EDGES:
                total[prefer] += abs(
                    math.fsum(w[p & (new <= edge)]) - math.fsum(w[p & (old <= edge)])
                )
    assert total[True] < total[False]


#: sha256 of the rows T10p-2's module (commit 4d6b20100) gives on these
#: made-up tables (int64, little endian), worked out with that module itself.
_T10P2_ROWS = {
    ("random", 0): "aee0be291f26130c522cf261bbe08cf5118e3efe77300ba7dae6dd78a5ad63f3",
    ("random", 1): "508c216b9cd1695eccf89e81b08cfcdc78e842efd6e3107d0cdfef5173d629ec",
    ("random", 2): "5733bb29ce3dc57563b3ba56fa9df4c5e39e35d5313cb1b903f853db0d320e55",
    ("lumpy", 0): "439a0280c890820741a1d00dd53cd76660f12786a8c38e11802af71bdf60bf9b",
    ("lumpy", 1): "bd437ffc565bf5328b26301ab6db4ae75ceb348e05cfec6afc5bfe21e45b18c3",
    ("heavy", 43): "e4262ad638137bc3a3801c38068b72be621a6bf96266da70a16f744936977251",
}


@pytest.mark.parametrize(("kind", "seed"), list(_T10P2_ROWS))
def test_the_preference_off_gives_t10p2s_rows(kind, seed) -> None:
    make = {"random": _random, "lumpy": _lumpy, "heavy": _heavy_then_light}[kind]
    groups = ["80-85", "86-88"] if kind == "heavy" else GROUPS
    new, _ = uk_firm_headcount_turnover_pairing_assignment(
        _pounds(make(seed)),
        industry_groups=groups,
        seed=seed,
        national_preference=False,
    )
    digest = hashlib.sha256(np.ascontiguousarray(new, dtype="<i8").tobytes())
    assert digest.hexdigest() == _T10P2_ROWS[(kind, seed)]


# --- the option through the real build at test size, stratum on ---------------------

#: A made-up spread, as in ``test_uk_firm_large_firm_stratum.py``.
SPREAD = 0.85
#: Columns that may change, by row scope (rbp-seal.md section 4).
P_COLUMNS = {"ons_employment", "firm_employees", "firm_employee_size_band"}
PRIVATE_COLUMNS = {
    "firm_paybill",
    "firm_mean_pay",
    "firm_paybill_below_secondary_threshold",
    "firm_employees_below_secondary_threshold",
    "firm_claims_employment_allowance",
}
#: Set from a row's own status and staff: change only where staff changes.
OWN_STAFF_COLUMNS = {
    "firm_is_single_director_company",
    "firm_employment_allowance_rule_claims",
}
ENGLAND_COLUMNS = {"firm_rateable_value"}
RD_COLUMNS = {
    "firm_qualifying_rd_expenditure",
    "firm_is_sme",
    "firm_taxable_trading_profit",
}


class _StandardRateDouble:
    """Test-only rules double, 0.20 x (turnover - inputs); not UK VAT law."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=0.20
            * (
                firms["firm_turnover"].to_numpy(np.float64)
                - firms["firm_input_costs"].to_numpy(np.float64)
            ),
            provenance={"rules": "standard-rate test double"},
        )


def _build(paths: dict[str, Path], output: Path, **options):
    rules = _StandardRateDouble()
    config = UKFirmGenerationConfig.fast(
        seed=42, n_iterations=20, firm_rules=rules
    ).with_vintage("2024-25")
    recipe = {
        "paybill_dir": paths["paybill"],
        "employment_allowance": True,
        "public_sector_dir": paths["public_sector"],
        "profit_dir": paths["profit"],
        "bpe_dir": paths["bpe"],
        "sut_industry_dir": paths["sut"],
        "sut_input_ratio": True,
        "legal_status_counts": True,
        "public_headcount_by_industry_dir": paths["public_industry"],
        "bpe_mid_headcount": True,
        "out_of_frame_no_employees": True,
        "rd_tax_credits_dir": FIXTURES / "firm_rd_tax_credits_2024_25",
        "large_firm_stratum": True,
        "large_firm_stratum_dir": paths["stratum"],
        "large_firm_stratum_spread": SPREAD,
    }
    with contextlib.redirect_stderr(io.StringIO()):
        return build_uk_firm_dataset(
            processed_dir=paths["processed"],
            attributes_dir=paths["attributes"],
            output_dir=output,
            rules=rules,
            config=config,
            **{**recipe, **options},
        )


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return write_made_up_build_inputs(tmp_path_factory.mktemp("tables") / "repo")


@pytest.fixture(scope="module")
def builds(paths, tmp_path_factory):
    return {
        "off": _build(paths, tmp_path_factory.mktemp("off") / "out"),
        "pairing": _build(paths, tmp_path_factory.mktemp("on") / "out", **{FLAG: True}),
    }


def _differs(ref: pd.DataFrame, step: pd.DataFrame, column: str) -> np.ndarray:
    a, b = ref[column], step[column]
    return ~((a == b).to_numpy() | (a.isna() & b.isna()).to_numpy())


def _stratum(table: pd.DataFrame) -> np.ndarray:
    return table["firm_id"].to_numpy(np.int64) >= UK_FIRM_LARGE_FIRM_STRATUM_ID_START


def test_the_default_never_enters_the_new_code(
    paths, tmp_path, monkeypatch, builds
) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    parameters = inspect.signature(build_uk_firm_dataset).parameters
    assert parameters[FLAG].default is False
    monkeypatch.setattr(firm_build, f"apply_uk_firm_{FLAG}", refuse)
    plain = _build(paths, tmp_path / "plain")
    pd.testing.assert_frame_equal(plain["table"], builds["off"]["table"])
    assert KEY not in plain["receipt"]
    assert FLAG not in plain["receipt"]["config"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            {
                "large_firm_stratum": False,
                "large_firm_stratum_dir": None,
                "large_firm_stratum_spread": None,
            },
            "needs large_firm_stratum",
        ),
        ({"bpe_mid_headcount": False}, "needs bpe_dir, bpe_mid_headcount"),
        ({"legal_status_counts": False}, "needs bpe_dir, bpe_mid_headcount"),
        ({"bpe_large_headcount": True}, "refused with bpe_large_headcount"),
        ({"bpe_turnover": True}, "refused with bpe_turnover"),
    ],
)
def test_option_dependencies(paths, tmp_path, monkeypatch, change, match) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("the generator ran")

    monkeypatch.setattr(firm_build, "generate_uk_firm_population", refuse)
    with pytest.raises(ValueError, match=match):
        _build(paths, tmp_path / "x", **{FLAG: True, **change})


def test_the_option_moves_only_the_listed_columns_on_their_rows(builds) -> None:
    ref, step = builds["off"]["table"], builds["pairing"]["table"]
    assert list(ref.columns) == list(step.columns)
    np.testing.assert_array_equal(ref["firm_id"], step["firm_id"])
    changed = {c for c in ref.columns if _differs(ref, step, c).any()}
    assert "ons_employment" in changed
    assert changed <= (
        P_COLUMNS | OWN_STAFF_COLUMNS | PRIVATE_COLUMNS | ENGLAND_COLUMNS | RD_COLUMNS
    )
    status = ref["ons_legal_status"].to_numpy()
    in_frame = ref["in_frame"].to_numpy(bool)
    stratum = _stratum(ref)
    p = np.isin(status, [1, 2, 3, 4]) & in_frame & ~stratum
    private = ~np.isin(status, [5, 6]) & in_frame
    england = ref["firm_in_england"].to_numpy(bool)
    staff = _differs(ref, step, "ons_employment")
    for column, rows in (
        *((c, p) for c in P_COLUMNS),
        *((c, staff) for c in OWN_STAFF_COLUMNS),
        *((c, private) for c in PRIVATE_COLUMNS),
        *((c, england) for c in ENGLAND_COLUMNS),
    ):
        if column in changed:
            assert not np.any(_differs(ref, step, column) & ~rows), column
    rd = _differs(ref, step, "firm_qualifying_rd_expenditure")
    profit = _differs(ref, step, "firm_taxable_trading_profit")
    assert not np.any(profit & ~rd)
    # Sections where a row outside the stratum is a large R&D claimant on the
    # option-off table (rbp-seal.md section 4).
    large = (
        ~stratum
        & (ref["firm_qualifying_rd_expenditure"].to_numpy(np.float64) > 0)
        & ~ref["firm_is_sme"].to_numpy(bool)
    )
    sections = set(ref["firm_sic_section"].to_numpy()[large])
    assert not np.any(
        (_differs(ref, step, "firm_is_sme") | rd | profit)
        & ~ref["firm_sic_section"].isin(sections).to_numpy()
    )


def test_stratum_bodies_keep_their_staff_and_turnover(builds) -> None:
    ref, step = builds["off"]["table"], builds["pairing"]["table"]
    stratum = _stratum(ref)
    assert stratum.any()
    for column in (
        "firm_id",
        "firm_weight",
        "ons_legal_status",
        "ons_employment",
        "firm_employees",
        "firm_turnover",
    ):
        np.testing.assert_array_equal(
            ref[column].to_numpy()[stratum], step[column].to_numpy()[stratum]
        )
    assert not np.any(step["ons_employment"].to_numpy()[~stratum] >= 250)


def test_the_receipt_carries_the_pairing_record(builds) -> None:
    receipt = builds["pairing"]["receipt"]
    assert receipt["config"][FLAG] is True
    record = receipt[KEY]
    assert record["status"] == "assumed"
    assert record["strength"] == 0.955
    assert UK_FIRM_STRATUM_PAIRING_LABEL_REPLACED not in record["labels"]
    assert UK_FIRM_STRATUM_PAIRING_LABEL_REPLACEMENT in record["labels"]
    assert record["labels"][-3:] == list(UK_FIRM_STRATUM_PAIRING_LABELS)
    assert len(record["labels"]) == 9
    assert record["scope"] == "in-frame private rows outside the large-firm stratum"
    assert record["stratum_rows_left_out"] == int(
        _stratum(builds["pairing"]["table"]).sum()
    )
    assert "profit_net_of_rd_credit" not in receipt["config"]
    assert KEY not in builds["off"]["receipt"]
    json.dumps(record)


def test_the_stratum_hold_is_unchanged(builds) -> None:
    off = builds["off"]["receipt"]
    on = builds["pairing"]["receipt"]
    stratum = "uk_firm_large_firm_stratum"
    assert "jobs_moved" in off[stratum]["hold"]
    assert json.dumps(off[stratum]["hold"], sort_keys=True, default=str) == (
        json.dumps(on[stratum]["hold"], sort_keys=True, default=str)
    )


def test_the_build_equals_the_rule_on_the_exported_table(builds, paths) -> None:
    """Stage 0 rests on this: the pure function on the flag-off table's rows
    outside the stratum gives the flag-on build's employment."""

    ref, step = builds["off"]["table"], builds["pairing"]["table"]
    stratum = _stratum(ref)
    groups = pd.read_csv(
        paths["attributes"] / "ons_legal_status_employment.csv", dtype=str
    )["industry_group"]
    new, _ = uk_firm_headcount_turnover_pairing_assignment(
        ref.loc[~stratum].reset_index(drop=True),
        industry_groups=groups,
        seed=builds["off"]["receipt"]["seed"],
        employment_column="ons_employment",
        division_column="firm_sic_division",
    )
    np.testing.assert_array_equal(new, step["ons_employment"].to_numpy()[~stratum])


def test_the_module_is_t10p3s_unchanged() -> None:
    digest = hashlib.sha256(Path(t10p.__file__).read_bytes()).hexdigest()
    assert digest == (
        "cccc54318f00839f3fbc9e404f1fa334d25756a1f96c09e4b12d69d33763ee4a"
    )
    assert not hasattr(firm_build, "apply_uk_firm_profit_net_of_rd_credit")
