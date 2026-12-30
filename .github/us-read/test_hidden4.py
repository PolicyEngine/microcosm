"""The second run's own parts, on invented homes. hidden3's tests hold for everything it reuses."""
import numpy as np
import pandas as pd
import pytest

import hidden3 as h3
import hidden4 as h4
from test_hidden3 import invented


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("surveys")
    invented(folder)
    data = h3.prepare(folder, folder)
    return data, h4.levels(data.homes, h4.owners(folder))


@pytest.fixture(scope="module")
def two(world):
    return [h4.one_split(*world, split) for split in (5, 6)]


def test_splits_are_fresh_and_forty():
    assert len(h4.SPLITS) == 40 and not set(h4.SPLITS) & set(h3.SPLITS)
    assert h4.CASES[:6] == h3.CASES and len(h4.CASES) == 7


def test_same_numbers_as_the_first_program(world):
    """The six old cases, the old repair and the old broken match come out the same, sum by sum."""
    data, bent = world
    old, new = h3.one_split(data, 1), h4.one_split(data, bent, 1)
    for case in h3.CASES:
        assert new["now"][case] == old["present"][case]
        assert new["A"][case] == old["repair"][case]
    assert new["no ranks"][h3.TOGETHER] == old["faults"]["no ranks"]


def test_at_place_by_hand():
    # Weights 1 1 2 of 4: middles at 1/8, 3/8 and 3/4 of the other survey's weight 8.
    got = h4.at_place(np.array([30, 10, 20]), np.array([2, 1, 1]), np.array([7, 5, 9]), np.array([2, 3, 3]))
    assert got.tolist() == [9, 5, 5]
    # Middle exactly on a step's end belongs to that step.
    got = h4.at_place(np.array([1]), np.array([2]), np.array([3, 4]), np.array([1, 1]))
    assert got.tolist() == [3]


def test_same_survey_gives_its_own_answers():
    x, w = np.array([5, 3, 9, 3, -2]), np.array([2, 1, 4, 3, 5])
    assert h4.at_place(x, w, x, w).tolist() == x.tolist()


def test_levels_take_the_state_from_fifty_homes():
    def homes(n, state, value, w=1):
        return pd.DataFrame(dict(mobile=0, loan=1, state=state, w=w, value=value + np.arange(n), income=value))
    acs = pd.concat([homes(60, 1, 1000), homes(60, 2, 5000), homes(49, 3, 9000)], ignore_index=True)
    cps = pd.concat([homes(50, 1, 100), homes(49, 2, 200), homes(60, 3, 300)], ignore_index=True)
    got = h4.levels(acs, cps)["value"]
    assert set(got[:60] // 100) == {1}          # state 1: 50 homes and more on both sides
    assert got[60:120].min() < 200 + 49 and set(got[120:]) <= set(range(300, 360))
    order = np.argsort(acs.value.to_numpy(), kind="stable")
    wide = h4.at_place(acs.value.to_numpy(), acs.w.to_numpy(), cps.value.to_numpy(), cps.w.to_numpy())
    assert (got[60:] == wide[60:]).all() and (np.diff(wide[order]) >= 0).all()


def test_only_the_named_homes_move(world, monkeypatch):
    data, bent = world
    seen = []
    real = h3.measure
    monkeypatch.setattr(h3, "measure", lambda h, c, got, *rest: seen.append((c, got.copy())) or real(h, c, got, *rest))
    h4.one_split(data, bent, 7)
    for i in range(0, len(seen), 4):
        (c, now), (_, a), (_, b), _ = seen[i:i + 4]
        mobile, out = c.mobile.to_numpy() == 1, h3.mobile_outright(c)
        assert (a[~out] == now[~out]).all() and (b[~mobile] == now[~mobile]).all()


def test_ranks_show_in_the_seventh_case(two, world):
    result = h4.combine(two, world[0].survey, minimum=100)
    assert result["no_ranks_seen"] and result["taken"] == "now"
    assert result["misses"]["no ranks"][1] > result["misses"]["now"][1]


def test_seventh_case_answers(world):
    """Both amounts at the CPS's level, and the loans of the case "all together"."""
    data, _ = world
    n = len(data.homes)
    bent = dict(value=np.arange(n) + 7_000_000, income=np.arange(n) + 9_000_000)
    table = dict(data.survey, cells=[dict(c, hide_loan="1/2") for c in data.survey["cells"]])
    half = h3.Experiment(data.homes, data.drawn, data.monthly, data.caps, data.median, table)
    h = data.homes.iloc[100:900].reset_index(drop=True)
    said = h4.reports(h, half, bent, 9)
    last, together = said[h4.LEVELS], said[h3.TOGETHER]
    assert last.value.tolist() == (h.seq + 7_000_000).tolist()
    assert last.income.tolist() == (h.seq + 9_000_000).tolist()
    assert last.loan.tolist() == together.loan.tolist() and last.loan.sum() < h.loan.sum()
    for name in ("seq", "w", "state", "mobile", "snap", "old", "size"):
        assert last[name].tolist() == h[name].tolist()


def test_whom_each_match_ranks_nationally(world, monkeypatch):
    data, bent = world
    seen = []
    real = h3.ranks

    def ranks(c, pool, split, country=False):
        if country:
            seen.append((c, pool))
        return real(c, pool, split, country)
    monkeypatch.setattr(h3, "ranks", ranks)
    h4.one_split(data, bent, 8)
    assert len(seen) == 2 * len(h4.CASES)
    for (ca, pa), (cb, pb) in zip(seen[::2], seen[1::2]):
        for x in (ca, pa):
            assert set(x.mobile) == {1} and set(x.loan) == {0}
        for x in (cb, pb):
            assert set(x.mobile) == {1} and set(x.loan) == {0, 1}


@pytest.mark.parametrize("misses,taken", [
    (((3, 0), (1, 0), (0, 0), (0, 0)), "B"),
    (((3, 0), (1, 1), (2, 0), (0, 0)), "B"),    # A is worse in the seventh case
    (((1, 4), (2, 0), (1, 4), (0, 0)), "now"),  # A is worse in the old cases, B is equal
    (((2, 1), (1, 1), (2, 0), (0, 0)), "A"),    # equal sums: the first in the list
])
def test_choice_of_the_rule(world, two, monkeypatch, misses, taken):
    """Every old case repeats the same missed pairs, and they count once."""
    turn = iter([(arm, case) for arm in range(4) for case in h4.CASES])

    def rows(parts, case, minimum):
        arm, now = next(turn)
        assert now == case
        n = misses[arm][case == h4.LEVELS]
        return [dict(level="kind", group=f"g{i}", cost="fees", holds=i >= n,
                     splits=[dict(true=1, drawn=1)] * 2) for i in range(9)]
    monkeypatch.setattr(h3, "comparisons", rows)
    result = h4.combine(two, {})
    assert result["misses"] == dict(zip(h4.ARMS, misses)) and result["taken"] == taken


def test_report_runs(two, world, capsys):
    result = h4.combine(two, world[0].survey, minimum=100)
    h4.report(result)
    text = capsys.readouterr().out
    assert text.startswith("TAKEN: ") and "se " in text
    result["no_ranks_seen"] = []
    h4.report(result)
    assert "THIS TEST SHOWS NO USE OF RANKS" in capsys.readouterr().out
