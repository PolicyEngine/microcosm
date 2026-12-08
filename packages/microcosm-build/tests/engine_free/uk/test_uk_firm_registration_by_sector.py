"""VAT registration propensity by band and SIC division (tier 2 step T9a).

Conditions R1-R7 of the T9a pre-registration (notes folder,
``tier2-T9a-registration-by-sector-preregistration.md``). R8 is checked by
the fit tool.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import microcosm.build.uk_runtime.firm_generation as firm_generation
from microcosm.build.firms.registration import (
    RegistrationSpec,
    assign_scope_and_registration,
    registration_propensity,
)
from microcosm.build.firms.registration_by_group import (
    assign_scope_and_registration_by_group,
    registration_propensity_by_group,
    solve_capped_scale,
)
from microcosm.build.uk_runtime.firm_build import build_uk_firm_dataset
from microcosm.build.uk_runtime.firm_generation import (
    UKFirmGenerationConfig,
    hmrc_sector_targets,
    read_uk_firm_source_data,
)
from microcosm.build.uk_runtime.firm_rules import UKFirmRuleOutputs
from test_support.paths import paths_for

FIXTURES = paths_for("microcosm-build").tests / "fixtures" / "uk"
ATTRIBUTES = FIXTURES / "firm_attributes_2025"
PROCESSED = FIXTURES / "firm_2024_25"
PAYBILL = FIXTURES / "firm_paybill_2024"
KEY = "uk_firm_vat_registration_by_sector"

SPEC = RegistrationSpec(
    band_labels=("nil", "low", "high"),
    band_roles=("excluded", "registrable", "selected"),
)


def _close(a, b, tol=1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return bool(np.all(np.abs(a - b) <= tol * np.maximum(np.abs(b), 1.0)))


# --- R2: the hand table -------------------------------------------------------
#
# Groups: 0 uncapped (one cell ends at the cap), 1 capped, 2 no frame row,
# 3 net count 0, 4 net count -2 (set N, pre-code amendment 1). One frame row
# per cell, its weight the cell's mass:
#   group 0: low 10, high 10        group 1: low 4, high 6 (frame mass 10)
#   group 3: low 5,  high 5         group 4: low 2
# Rows outside the frame (band "nil", weight = count): group 0 2, group 1 1,
# group 3 3, group 4 3, so the nil count is 9.
# Group counts T: 0 -> 2 + 14; 1 -> 1 + 13 (net 13 > 10: capped, excess 3);
# 2 -> 2 (z = 2); 3 -> 3 (net 0); 4 -> 1 (net -2, surplus s = 2).
# Band counts: the uncapped targets are chosen as low 10 (group 0's cell at
# the cap) and high 4 (p = 0.4). Then c = (14, 10), sum 24 = 14 + 10. With
# S = H_low + H_high, sum c = S - 3 - z + s = S - 3, so S = 27; and
# c_low = H_low - 1.2 - 2 H_low/27 + 2 H_low/27 = 14 gives H_low = 15.2.
H_LOW = 15.2
H_HIGH = 11.8


def _hand_table():
    band = np.array([1, 2, 1, 2, 1, 2, 1, 0, 0, 0, 0])
    group = np.array([0, 0, 1, 1, 3, 3, 4, 0, 1, 3, 4])
    frame = np.array([True] * 7 + [False] * 4)
    weight = np.array([10.0, 10.0, 4.0, 6.0, 5.0, 5.0, 2.0, 2.0, 1.0, 3.0, 3.0])
    counts = np.array([9.0, H_LOW, H_HIGH])
    totals = np.array([16.0, 14.0, 2.0, 3.0, 1.0])
    return band, group, frame, weight, counts, totals


def test_r2_hand_table() -> None:
    band, group, frame, weight, counts, totals = _hand_table()
    p, record = registration_propensity_by_group(
        SPEC, band, group, frame, weight, counts, totals
    )
    # By hand: start a = H / F with F = (21, 21); one sweep converges.
    a_low0, a_high0 = H_LOW / 21.0, H_HIGH / 21.0
    k0 = 14.0 / (10.0 * a_low0 + 10.0 * a_high0)  # both group-0 cells uncapped
    assert 10.0 * a_low0 * k0 < 10.0  # check the interval used
    assert _close(record["group_factor"][0], k0)
    assert record["group_factor"][3] == 0.0
    assert record["group_factor"][4] == 0.0
    assert record["group_factor"][1] is None  # capped
    assert record["group_factor"][2] is None  # no frame row
    assert _close(record["band_factor"], [1.0 / k0, 0.4 / k0])
    assert _close(p, [1.0, 0.4, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert record["group_capped"] == [False, True, False, False, False]
    assert record["group_no_frame"] == [False, False, True, False, False]
    assert record["group_negative_net"] == [False, False, False, False, True]
    assert _close(record["negative_net_surplus"], 2.0)
    assert _close(record["band_negative_net_term"], [2.0 * 15.2 / 27, 2.0 * 11.8 / 27])
    assert _close(record["band_target"], [14.0, 10.0])
    assert _close(record["band_shortfall"], [H_LOW - 14.0, H_HIGH - 10.0])
    assert _close(record["group_net"], [14.0, 13.0, 2.0, 0.0, -2.0])
    assert _close(record["capped_excess"], 3.0)
    assert _close(record["no_frame_count"], 2.0)
    assert record["sweeps"] == 1


def test_r3_identities_on_the_hand_table() -> None:
    band, group, frame, weight, counts, totals = _hand_table()
    p, record = registration_propensity_by_group(
        SPEC, band, group, frame, weight, counts, totals
    )
    live = frame & (band > 0)
    reg = weight * p
    # Uncapped group 0 holds its net count; capped group 1 is at 1 everywhere.
    assert _close(reg[live & (group == 0)].sum(), 14.0)
    assert np.all(p[frame & (group == 1)] == 1.0)
    # So group 0's sector row (frame + outside) equals its count.
    assert _close(reg[group == 0].sum(), totals[0])
    # Band totals equal the reduced targets.
    for b, target in ((1, 14.0), (2, 10.0)):
        assert _close(reg[live & (band == b)].sum(), target)
    assert np.all((p >= 0) & (p <= 1))
    assert np.all(p[~frame] == 1.0)


def test_r3_band_zero_frame_rows_get_zero() -> None:
    band, group, frame, weight, counts, totals = _hand_table()
    band = np.append(band, 0)
    group = np.append(group, 0)
    frame = np.append(frame, True)
    weight = np.append(weight, 7.0)
    p, _ = registration_propensity_by_group(
        SPEC, band, group, frame, weight, counts, totals
    )
    assert p[-1] == 0.0


# --- R4: errors ---------------------------------------------------------------


def test_r4_no_convergence_raises() -> None:
    rng = np.random.default_rng(0)
    n = 60
    band = rng.integers(1, 3, n)
    group = rng.integers(0, 4, n)
    frame = np.ones(n, dtype=bool)
    weight = rng.uniform(0.5, 2.0, n)
    mass = np.zeros((4, 2))
    np.add.at(mass, (group, band - 1), weight)
    # Targets with unequal group profiles need more than one sweep.
    totals = mass.sum(axis=1) * np.array([0.2, 0.5, 0.7, 0.4])
    share = np.array([0.3, 0.7])
    counts = np.array([0.0, *(totals.sum() * share)])
    with pytest.raises(ValueError, match="did not converge in 1 sweeps"):
        registration_propensity_by_group(
            SPEC, band, group, frame, weight, counts, totals, max_sweeps=1
        )
    _, record = registration_propensity_by_group(
        SPEC, band, group, frame, weight, counts, totals
    )
    assert record["sweeps"] > 1


def test_r4_identity_failure_raises() -> None:
    band, group, frame, weight, counts, totals = _hand_table()
    counts = counts.copy()
    counts[1] += 1.0
    with pytest.raises(ValueError, match="do not share a total"):
        registration_propensity_by_group(
            SPEC, band, group, frame, weight, counts, totals
        )


def test_r4_band_target_out_of_reach_raises() -> None:
    # One group, frame mass 10 in each band; the high band needs 12.
    band = np.array([1, 2])
    group = np.array([0, 0])
    frame = np.array([True, True])
    weight = np.array([10.0, 10.0])
    with pytest.raises(ValueError, match="above their frame mass"):
        registration_propensity_by_group(
            SPEC,
            band,
            group,
            frame,
            weight,
            np.array([0.0, 6.0, 12.0]),
            np.array([18.0]),
        )
    # A capped group whose frame mass in the high band exceeds that band's
    # target leaves the uncapped groups a negative target there.
    with pytest.raises(ValueError, match="negative or above"):
        registration_propensity_by_group(
            SPEC,
            np.array([1, 2, 1, 2]),
            np.array([0, 0, 1, 1]),
            np.ones(4, dtype=bool),
            np.array([1.0, 9.0, 10.0, 10.0]),
            np.array([0.0, 15.0, 2.0]),
            np.array([12.0, 5.0]),
        )


def test_r4_row_out_of_reach_raises() -> None:
    with pytest.raises(ValueError, match="cannot reach its target"):
        solve_capped_scale(
            np.array([[1.0, 2.0]]), np.array([1.0, 0.5]), np.array([3.5]), what="x"
        )
    with pytest.raises(ValueError, match="every factor at zero"):
        solve_capped_scale(
            np.array([[1.0]]), np.array([0.0]), np.array([1.0]), what="x"
        )


def test_r4_input_errors() -> None:
    band, group, frame, weight, counts, totals = _hand_table()
    args = (SPEC, band, group, frame, weight, counts, totals)
    with pytest.raises(ValueError):
        registration_propensity_by_group(SPEC, band[:-1], *args[2:])
    with pytest.raises(ValueError, match="registered_counts"):
        registration_propensity_by_group(*args[:5], np.array([9.0, -1.0, 30.0]), totals)
    with pytest.raises(ValueError, match="group_counts"):
        registration_propensity_by_group(
            *args[:6], np.array([16.0, np.nan, 2.0, 3.0, 1.0])
        )
    with pytest.raises(ValueError, match="group_idx"):
        registration_propensity_by_group(
            SPEC, band, np.where(group == 3, 5, group), *args[3:]
        )
    with pytest.raises(TypeError, match="group_idx"):
        registration_propensity_by_group(SPEC, band, group.astype(float), *args[3:])
    with pytest.raises(ValueError, match="base_weights"):
        registration_propensity_by_group(
            SPEC, band, group, frame, np.where(weight == 2.0, np.inf, weight), *args[5:]
        )
    out_of_place = band.copy()
    out_of_place[-1] = 2  # an outside row in a band that is not excluded
    with pytest.raises(ValueError, match="rows outside the frame"):
        registration_propensity_by_group(SPEC, out_of_place, *args[2:])


def test_solve_capped_scale_by_hand() -> None:
    # 1*min(1, 2s) + 2*min(1, s) + 4*min(1, 0.5s): breakpoints 0.5, 1, 2.
    mass = np.array([[1.0, 2.0, 4.0]] * 4)
    factors = np.array([2.0, 1.0, 0.5])
    targets = np.array([0.0, 3.0, 5.0, 7.0])
    # 3 = 2s + 2s + 2s for s <= 0.5 (s=0.5 gives 3); 5 = 1 + 2s + 2s -> s=1;
    # 7 is the maximum -> the last breakpoint, 2.
    assert _close(solve_capped_scale(mass, factors, targets, what="x"), [0, 0.5, 1, 2])
    assert _close(
        solve_capped_scale(mass[:1], factors, np.array([4.0]), what="x"), [0.75]
    )


# --- R5: it reduces to the paper's rule ---------------------------------------


def test_r5_equal_net_shares_reduce_to_the_band_rule() -> None:
    rng = np.random.default_rng(5)
    n = 200
    band = rng.integers(1, 3, n)
    group = rng.integers(0, 5, n)
    frame = np.ones(n, dtype=bool)
    weight = rng.uniform(0.5, 3.0, n)
    band_frame = np.bincount(band, weights=weight, minlength=3)
    counts = np.array([0.0, 0.6 * band_frame[1], 0.35 * band_frame[2]])
    mass = np.zeros((5, 3))
    np.add.at(mass, (group, band), weight)
    # n_d = sum_b F_db * H_b / F_b: every group has the band rule's share.
    totals = (mass[:, 1:] * (counts[1:] / band_frame[1:])).sum(axis=1)
    p, record = registration_propensity_by_group(
        SPEC, band, group, frame, weight, counts, totals
    )
    expected = registration_propensity(SPEC, band, frame, weight, counts)
    assert _close(p, expected)
    assert record["sweeps"] == 1


# --- R6: the draw -------------------------------------------------------------


def _draw_table():
    # Band "high": groups 0, 1, 2 with frame weight 10 each; propensities 1,
    # 0.5, 0.25 so S = (10, 5, 2.5); count 21. Band "low": weight 5, count 8.
    w0 = [4.0, 3.0, 3.0]
    w1 = [2.0] * 5
    w2 = [1.0] * 10
    high_w = w0 + w1 + w2
    high_g = [0] * 3 + [1] * 5 + [2] * 10
    high_p = [1.0] * 3 + [0.5] * 5 + [0.25] * 10
    low_w = [2.0, 3.0]
    low_g = [0, 1]
    band = np.array([2] * len(high_w) + [1] * 2 + [0, 0])
    group = np.array(high_g + low_g + [0, 2])
    frame = np.array([True] * (len(high_w) + 2) + [False, False])
    weight = np.array(high_w + low_w + [1.0, 1.0])
    prop = np.array(high_p + [0.5, 0.5] + [1.0, 1.0])
    counts = np.array([2.0, 8.0, 21.0])
    return band, group, frame, weight, counts, prop


def test_r6_cell_targets_and_running_total() -> None:
    band, group, frame, weight, counts, prop = _draw_table()
    scope, registered, record = assign_scope_and_registration_by_group(
        SPEC, band, group, frame, weight, counts, prop, seed=7
    )
    high = record["bands"]["high"]
    # 10 (cap) + 5 lam + 2.5 lam = 21 -> lam = 11 / 7.5 > 1.
    assert _close(high["lambda"], 11.0 / 7.5)
    assert _close(high["cell_target_sum"], 21.0)
    assert high["cells_at_whole_weight"] == 1
    in_high = frame & (band == 2)
    total = weight[in_high & registered].sum()
    assert 21.0 <= total < 21.0 + 4.0
    assert high["largest_undershoot_at_boundary"] >= 0.0
    assert high["largest_overshoot_at_boundary"] < high["heaviest_row_weight"]
    # Running total by hand: targets (10, 7.333.., 3.666..).
    targets = np.cumsum([10.0, 5.0 * 11.0 / 7.5, 2.5 * 11.0 / 7.5])
    selected = 0.0
    for g, target in zip((0, 1, 2), targets, strict=True):
        selected += weight[in_high & registered & (group == g)].sum()
        assert target <= selected < target + 4.0
    # Selected band: chosen rows are in scope; the rest are not.
    assert np.array_equal(scope[in_high], registered[in_high])
    # Low band: weight 5 below its count 8, so every row; registrable scope.
    in_low = frame & (band == 1)
    assert registered[in_low].all() and scope[in_low].all()
    assert record["bands"]["low"]["lambda"] == np.inf
    assert registered[~frame].all() and scope[~frame].all()


def test_r6_seeds() -> None:
    band, group, frame, weight, counts, prop = _draw_table()
    a = assign_scope_and_registration_by_group(
        SPEC, band, group, frame, weight, counts, prop, seed=7
    )
    b = assign_scope_and_registration_by_group(
        SPEC, band, group, frame, weight, counts, prop, seed=7
    )
    c = assign_scope_and_registration_by_group(
        SPEC, band, group, frame, weight, counts, prop, seed=8
    )
    assert np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], c[1])


def test_r6_a_cell_with_no_gap_draws_nothing() -> None:
    band, group, frame, weight, counts, prop = _draw_table()
    prop = prop.copy()
    prop[(band == 2) & (group == 2)] = 0.0  # S = 0: target 0
    counts = counts.copy()
    counts[2] = 15.0  # reachable by groups 0 and 1
    _, registered, _ = assign_scope_and_registration_by_group(
        SPEC, band, group, frame, weight, counts, prop, seed=7
    )
    assert not registered[(band == 2) & (group == 2)].any()


def test_r6_count_out_of_reach_of_the_propensity_raises() -> None:
    band, group, frame, weight, counts, prop = _draw_table()
    prop = prop.copy()
    prop[(band == 2) & (group > 0)] = 0.0  # only 10 reachable, count 21 < 30
    with pytest.raises(ValueError, match="cannot reach its target"):
        assign_scope_and_registration_by_group(
            SPEC, band, group, frame, weight, counts, prop, seed=7
        )


def test_r6_propensity_out_of_range_raises() -> None:
    band, group, frame, weight, counts, prop = _draw_table()
    with pytest.raises(ValueError, match="propensity"):
        assign_scope_and_registration_by_group(
            SPEC, band, group, frame, weight, counts, prop * 2, seed=7
        )


def test_r6_one_group_matches_the_band_draw_totals() -> None:
    band, _, frame, weight, counts, prop = _draw_table()
    one = np.zeros(len(band), dtype=np.int64)
    _, registered, _ = assign_scope_and_registration_by_group(
        SPEC, band, one, frame, weight, counts, np.ones(len(band)), seed=3
    )
    _, paper = assign_scope_and_registration(SPEC, band, frame, weight, counts, seed=3)
    for b in (1, 2):
        mask = frame & (band == b)
        assert weight[mask & registered].sum() >= counts[b] or registered[mask].all()
        assert weight[mask & paper].sum() >= counts[b] or paper[mask].all()


# --- R1 and R7: through the real build, test size ----------------------------


class _Paper:
    """Test rules: the paper formula."""

    def evaluate(self, firms: pd.DataFrame, *, period: int) -> UKFirmRuleOutputs:
        del period
        liability = 0.20 * (
            firms["firm_turnover"].to_numpy(np.float64)
            - firms["firm_input_costs"].to_numpy(np.float64)
        )
        return UKFirmRuleOutputs(
            firm_id=firms["firm_id"].to_numpy(np.int64),
            vat_liability_if_registered=liability,
            provenance={"rules": "paper test double"},
        )


def _build(tmp_path, name, **kwargs):
    rules = _Paper()
    config = UKFirmGenerationConfig(
        seed=42,
        n_iterations=20,
        sample_window_fraction=0.02,
        sample_tail_fraction=0.005,
        firm_rules=rules,
    ).with_vintage("2024-25")
    return build_uk_firm_dataset(
        processed_dir=PROCESSED,
        attributes_dir=ATTRIBUTES,
        output_dir=tmp_path / name,
        rules=rules,
        config=config,
        paybill_dir=PAYBILL,
        **kwargs,
    )


def test_r1_the_default_never_enters_the_new_code(tmp_path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("called on the default path")

    plain = _build(tmp_path, "plain")
    monkeypatch.setattr(
        firm_generation, "uk_firm_vat_registration_by_sector_propensity", refuse
    )
    monkeypatch.setattr(
        firm_generation, "uk_firm_vat_scope_and_registration_by_sector", refuse
    )
    off = _build(tmp_path, "off", vat_registration_by_sector=False)
    assert KEY not in off["receipt"]
    assert "vat_registration_by_sector" not in off["receipt"]["config"]
    assert UKFirmGenerationConfig().vat_registration_by_sector is False
    pd.testing.assert_frame_equal(plain["table"], off["table"])
    strip = ("output",)
    assert {k: v for k, v in plain["receipt"].items() if k not in strip} == {
        k: v for k, v in off["receipt"].items() if k not in strip
    }


@pytest.fixture(scope="module")
def flag_builds(tmp_path_factory):
    root = tmp_path_factory.mktemp("t9a")
    return _build(root, "off"), _build(root, "on", vat_registration_by_sector=True)


def test_r3_identities_on_a_test_size_build(flag_builds) -> None:
    _, on = flag_builds
    record = on["receipt"][KEY]
    divisions = record["divisions"]
    for code, row in divisions.items():
        if row["no_frame_row"]:
            assert row["frame_mass"] == 0.0, code
        elif row["capped"]:
            assert row["net"] > row["frame_mass"]
            assert _close(row["base_registered_mass"], row["frame_mass"], 1e-9)
        elif row["negative_net"]:
            assert row["net"] < 0 and row["base_registered_mass"] == 0.0
        else:
            assert _close(row["base_registered_mass"], max(row["net"], 0.0), 1e-9)
    for label, row in record["bands"].items():
        assert _close(row["base_registered_mass"], row["target"], 1e-9), label
    # Row-and-column identity.
    uncapped = sum(
        max(r["net"], 0.0)
        for r in divisions.values()
        if not (r["capped"] or r["no_frame_row"])
    )
    capped = sum(r["frame_mass"] for r in divisions.values() if r["capped"])
    bands = sum(r["target"] for r in record["bands"].values())
    assert _close(uncapped + capped, bands, 1e-9)
    assert record["largest_division_miss"] <= 1e-9
    assert record["largest_band_miss"] <= 1e-9
    assert record["capped_divisions"] == [
        int(c) for c, r in divisions.items() if r["net"] > r["frame_mass"] > 0
    ]
    assert record["status"] == "assumed" and record["targets"] == "none added"


def test_r3_the_draw_on_a_test_size_build(flag_builds) -> None:
    _, on = flag_builds
    table = on["table"]
    draw = on["receipt"][KEY]["draw"]["bands"]
    for label, row in draw.items():
        assert _close(row["cell_target_sum"], row["count"], 1e-9), label
        assert row["largest_undershoot_at_boundary"] >= -1e-6
        assert row["largest_overshoot_at_boundary"] < row["heaviest_row_weight"]
        assert (
            row["count"]
            <= row["registered_weight"]
            < (row["count"] + row["heaviest_row_weight"])
        )
    outside = ~table["in_frame"].to_numpy(bool)
    assert table.loc[outside, "vat_registered"].all()
    assert table.loc[outside, "vat_scope"].all()


def test_r7_through_the_real_matrix(flag_builds) -> None:
    off, on = flag_builds
    record = on["receipt"][KEY]
    assert on["receipt"]["config"]["vat_registration_by_sector"] is True
    uncapped = {
        code
        for code, r in record["divisions"].items()
        if not (r["capped"] or r["no_frame_row"] or r["negative_net"])
    }
    rows = {
        d["target_name"].split("/", 1)[1]: d
        for d in on["receipt"]["target_diagnostics"]
        if d["target_name"].startswith("hmrc_vat_population_sector/")
    }
    assert uncapped <= set(rows)
    for code in uncapped:
        row = rows[code]
        assert _close(row["initial_estimate"], row["target"], 1e-5), code
    for column in ("firm_id", "base_weight", "in_frame", "firm_turnover"):
        pd.testing.assert_series_equal(off["table"][column], on["table"][column])
    names_off = [d["target_name"] for d in off["receipt"]["target_diagnostics"]]
    names_on = [d["target_name"] for d in on["receipt"]["target_diagnostics"]]
    assert names_off == names_on
    assert [d["target"] for d in off["receipt"]["target_diagnostics"]] == [
        d["target"] for d in on["receipt"]["target_diagnostics"]
    ]


def test_r7_a_frame_division_with_no_hmrc_count_raises() -> None:
    from microcosm.build.uk_runtime.firm_registration_by_sector import (
        uk_firm_vat_registration_by_sector_propensity,
    )

    data = read_uk_firm_source_data(PROCESSED)
    targets = hmrc_sector_targets(data, "2024-25")
    with pytest.raises(ValueError, match="no HMRC sector count"):
        uk_firm_vat_registration_by_sector_propensity(
            np.array([1]),
            np.array([True]),
            np.array([1.0]),
            np.zeros(8),
            np.array([4]),  # division 4 has no HMRC row
            targets,
        )
