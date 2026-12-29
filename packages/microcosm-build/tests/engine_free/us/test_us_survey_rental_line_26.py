"""National rental assignment on invented survey and tax returns."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.spec_engine.seeds import LEGACY_V1_1_PROTOCOL
from microcosm.build.stochastic_assignment import keyed_tie_uniforms
from microcosm.build.us_runtime import puf_qrf_chain
from microcosm.build.us_runtime import puf_support as puf
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_SOURCE = puf.support_source_id_column("tax_unit")
_CLONE = puf.support_clone_index_column("tax_unit")
_FARM_FLAG = "farm_rent_income_would_be_qualified"


def _frame(head, taxable, *, spouse=0, weights=1, income=0):
    """One tax unit per household. A dependent reports rent in every unit."""
    n = len(head)
    ids = np.arange(1, n + 1)
    members = np.repeat(ids, 3)
    reports = np.column_stack((head, np.broadcast_to(spouse, n), 100 + ids)).ravel()
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 3 * n + 1),
            **{
                f"person_{entity}_id": members
                for entity in (
                    "household",
                    "tax_unit",
                    "spm_unit",
                    "family",
                    "marital_unit",
                )
            },
            "tax_unit_role_input": np.tile(["HEAD", "SPOUSE", "DEPENDENT"], n),
            "RNT_VAL": reports,
            "rental_income": reports.astype(float),
            "rental_income_would_be_qualified": reports > 0,
            "employment_income_before_lsr": np.where(
                np.arange(3 * n) % 3 == 0, np.repeat(np.broadcast_to(income, n), 3), 0
            ),
            "taxable_interest_income": 0.0,
            "short_term_capital_gains": 0.0,
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": ids, "state_fips": 6}),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": ids, "filing_status_input": "JOINT"}
            ),
            **{
                entity: pd.DataFrame({f"{entity}_id": ids})
                for entity in ("spm_unit", "marital_unit", "family")
            },
        },
        US_SCHEMA,
        {"household": Weights(np.broadcast_to(weights, n) * 2.0, WeightKind.DESIGN)},
    )
    expanded = puf.clone_us_frame_for_puf_support(frame)
    copy = np.column_stack((taxable, np.zeros(n), 100 + ids)).ravel()
    return expanded.with_columns("person", rental_income=np.r_[reports, copy])


def _people(frame):
    return (
        frame.person.sort_values("person_id")["rental_income"]
        .to_numpy()
        .reshape(2, -1, 3)
    )


def _map(frame):
    return puf.with_us_survey_rental_on_line_26(frame, diagnostics={})


def _shuffle(frame, seed):
    # Group IDs must stay sorted. Renumber the shuffled units and update
    # membership, leaving the source keys alone.
    units = (
        frame.table("tax_unit").sample(frac=1, random_state=seed).reset_index(drop=True)
    )
    people = frame.person.sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    positions = pd.Index(units["tax_unit_id"]).get_indexer(people["person_tax_unit_id"])
    units["tax_unit_id"] = np.arange(1, len(units) + 1)
    people["person_tax_unit_id"] = positions + 1
    return frame.replace_tables(person=people, tax_unit=units)


_records = st.lists(
    st.tuples(
        st.integers(-5, 5), st.integers(-5, 5), st.integers(-10, 10), st.integers(1, 5)
    ),
    min_size=1,
    max_size=15,
)


@settings(max_examples=30, deadline=None)
@given(_records, st.integers(1, 1000))
def test_survey_carriers_split_levels_and_invariance(records, scale):
    # The end slices have enough weight to represent both signs.
    head, spouse, y, w = np.array([(-12, 0, 100, 10), *records, (12, 0, -100, 10)]).T
    x = head + spouse
    frame = _frame(head, y, spouse=spouse, weights=w)
    before = frame.person.copy()
    mapped = _map(frame)
    survey, copies = _people(mapped)
    amounts = survey[:, :2].sum(axis=1)
    np.testing.assert_array_equal(amounts != 0, x != 0)
    for sign in (1, -1):
        arm = sign * amounts > 0
        donor = sign * y > 0
        assert np.average(amounts[arm], weights=w[arm]) == pytest.approx(
            np.average(y[donor], weights=w[donor])
        )
    basis = np.abs(np.column_stack((head, spouse)))
    np.testing.assert_allclose(
        survey[:, :2],
        amounts[:, None] * basis / np.maximum(1, basis.sum(axis=1)[:, None]),
    )
    assert (survey[:, :2][basis == 0] == 0).all()
    np.testing.assert_array_equal(survey[:, 2], _people(frame)[0, :, 2])
    np.testing.assert_array_equal(copies, _people(frame)[1])
    pd.testing.assert_frame_equal(frame.person, before)
    pd.testing.assert_frame_equal(
        mapped.person.drop(columns="rental_income"),
        before.drop(columns="rental_income"),
    )
    for entity in frame.entities:
        if entity != "person":
            pd.testing.assert_frame_equal(mapped.table(entity), frame.table(entity))
    np.testing.assert_array_equal(mapped.weights_for("household").values, np.tile(w, 2))
    np.testing.assert_allclose(_people(_map(_shuffle(frame, scale))), _people(mapped))
    scaled = _frame(head, y, spouse=spouse, weights=w * scale)
    np.testing.assert_allclose(_people(_map(scaled)), _people(mapped))


@settings(max_examples=25, deadline=None)
@given(_records)
def test_matching_halves_preserve_unit_totals(records):
    head, spouse, _, weights = np.array([*records, (4, 1, 0, 1)]).T
    x = head + spouse
    matched = _map(_frame(head, x, spouse=spouse, weights=weights))
    np.testing.assert_allclose(_people(matched)[0, :, :2].sum(axis=1), x)


@settings(max_examples=100, deadline=None)
@given(_records)
def test_slice_means_increase_with_report_before_pinning(records):
    _, _, amounts, weights = np.array([*records, (0, 0, -6, 1), (0, 0, 5, 1)]).T
    donors = np.argsort(amounts)
    donors = donors[amounts[donors] != 0]
    mapped = puf._rental_slice_means(weights, amounts[donors], weights[donors])
    assert np.all(np.diff(mapped) >= -1e-10)
    assert np.all(mapped != 0)


@pytest.mark.parametrize("output", ["rental_income", "farm_rent_income"])
@settings(max_examples=100, deadline=None)
@given(records=_records)
def test_thinning_respects_each_weighted_rate(output, records):
    values, donor, _, weights = np.array(records).T
    ids = np.arange(len(values))
    donor_weights = weights[::-1]

    def kept(rows, scale):
        return ~puf._thin_puf_rental_carriers(
            values[rows],
            weights[rows] * scale,
            ids[rows],
            donor,
            donor_weights * scale,
            output=output,
            diagnostics={},
        )

    retain = kept(ids, 1)
    np.testing.assert_array_equal(kept(ids[::-1], 7)[::-1], retain)
    for sign in (1, -1):
        carriers = sign * values > 0
        before = weights[carriers].sum()
        after = weights[carriers & retain].sum()
        target = donor_weights[sign * donor > 0].sum()
        assert min(target, before) <= after <= before
        if before > target:
            assert after > 0
            assert after - target <= weights[carriers].max()


def test_tied_reports_do_not_sort_states_or_use_the_paired_amount():
    n = 2000
    y = np.arange(1, n + 1)
    amounts = _people(_map(_frame(np.ones(n), y)))[0, :, 0]
    low, high = np.split(amounts, 2)
    assert abs(low.mean() - high.mean()) < 4 * y.std() * np.sqrt(4 / n)
    reversed_copies = _people(_map(_frame(np.ones(n), y[::-1])))[0, :, 0]
    np.testing.assert_array_equal(reversed_copies, amounts)


def test_positive_survey_picks_up_the_tax_files_third_of_losses():
    amounts = _people(_map(_frame(np.arange(1, 301), [-4, 5, 7] * 100)))[0, :, 0]
    assert (amounts < 0).sum() == 100
    assert (amounts > 0).sum() == 200
    assert np.all(np.diff(amounts) >= 0)


def test_break_even_reports_receive_distinct_amounts_in_keyed_order():
    frame = _frame([1] * 10, np.arange(10, 0, -1))
    identity = puf.us_survey_rental_map_identity()
    assert identity["schema_version"] == 2
    assert identity["farm_rent_carrier_salt"] == "puf_farm_rent_carriers"
    for salt in (
        "survey_rental_line_26",
        "puf_rental_carriers",
        "puf_farm_rent_carriers",
    ):
        site = LEGACY_V1_1_PROTOCOL.site(salt)
        assert site.default == identity["seed"]
        assert site.seed_material[1:] == (f"literal_salt={salt}", _SOURCE)
    draws = keyed_tie_uniforms(
        np.arange(1, 11), seed=identity["seed"], salt="survey_rental_line_26"
    )
    amounts = _people(_map(frame))[0, :, 0]
    np.testing.assert_array_equal(amounts[np.argsort(draws)], np.arange(1, 11))


def test_opposite_reports_split_by_size_and_exact_cancellation_clears_both():
    frame = _frame([10_000, 10], [-19_999, 0], spouse=[-9_999, -10])
    np.testing.assert_allclose(
        _people(_map(frame))[0, :, :2], [[-10_000, -9_999], [0, 0]]
    )


def test_slice_takes_the_weighted_mean_of_fractional_returns():
    # The survey slices expand from 1, 2, 1 to 2, 4, 2 donor units. The middle
    # one holds one unit at -4, two at 2 and one at 10.
    np.testing.assert_allclose(
        puf._rental_slice_means(
            np.array([1, 2, 1]), np.array([-4, 2, 10]), np.array([3, 2, 3])
        ),
        [-4, 2.5, 10],
    )


@pytest.mark.parametrize(
    "slices,values,donor_weights,expected",
    [
        (3, [-2, 2], [1, 1], [-2, -2, 2]),
        # The last slice follows a loss, so it takes the gain.
        (2, [-5, -2, 2], [2, 1, 1], [-5, 2]),
        # In floating point, -0.3 + 0.1 + 0.2 isn't exactly zero.
        (1, [-0.3, 0.1, 0.2], [1, 1, 1], [-0.3]),
    ],
)
def test_cancelled_slice_takes_the_documented_edge(
    slices, values, donor_weights, expected
):
    np.testing.assert_array_equal(
        puf._rental_slice_means(
            np.ones(slices), np.array(values), np.array(donor_weights)
        ),
        expected,
    )


def test_a_large_earlier_slice_does_not_hide_a_cancellation():
    # The second slice holds -3, 1 and 2 at equal weight. It is the last one and
    # follows a loss, so it takes the gain. The $10 million before it leaves
    # roundoff in a running total.
    mapped = puf._rental_slice_means(
        np.array([1000, 0.3]),
        np.array([-10_000, -3, 1, 2]),
        np.array([1000, 0.1, 0.1, 0.1]),
    )
    np.testing.assert_allclose(mapped, [-10_000, 2], rtol=1e-12)


@settings(max_examples=100, deadline=None)
@given(
    st.integers(1, 60),
    st.lists(st.integers(1, 9), min_size=1, max_size=6),
    st.integers(0, 60),
    st.sampled_from([0.1, 0.3, 1.87, 1000.0]),
)
def test_a_cancelled_slice_is_found_after_any_earlier_slice(size, gains, later, scale):
    # One loss offsets all the gains in the second slice, so its mean is zero
    # whatever the first slice holds. It takes that loss, or the top gain when
    # no slice follows.
    gains = sorted(gains)
    loss, top = -float(sum(gains)), 10.0**6
    values = np.array([-(10.0**6), loss, *gains, top])
    donor_weights = np.r_[
        size * scale, np.full(len(gains) + 1, scale / 7), later * scale
    ]
    weights = np.array([donor_weights[0], donor_weights[1:-1].sum(), later * scale])
    kept = slice(None) if later else slice(-1)
    mapped = puf._rental_slice_means(weights[kept], values[kept], donor_weights[kept])
    expected = [-(10.0**6), loss, top] if later else [-(10.0**6), gains[-1]]
    np.testing.assert_allclose(mapped, expected, rtol=1e-12)


def _count_slices(weights, values, donor_weights):
    """The same map by counting equal cells. Whole weights put every boundary
    between two cells, so nothing here is rounded."""

    cells = np.repeat(values, donor_weights * weights.sum())
    ends = np.cumsum(weights * donor_weights.sum())
    parts = np.split(cells, ends[:-1])
    means = [
        part.sum() / len(part)
        or part[-1 if len(parts) > 1 and place == len(parts) - 1 else 0]
        for place, part in enumerate(parts)
    ]
    return np.array(means)


@settings(max_examples=300, deadline=None)
@given(
    st.lists(st.integers(1, 9), max_size=5),
    st.lists(
        st.tuples(st.sampled_from([-9, -3, -2, -1, 1, 2, 3, 9]), st.integers(1, 9)),
        min_size=1,
        max_size=6,
    ),
    st.integers(1, 200),
    st.integers(1, 200),
    st.sampled_from([0.05, 0.1, 0.3, 1.0, 1.87, 1000.0]),
    st.sampled_from([0.05, 0.1, 0.3, 1.0, 1.87, 1000.0]),
)
def test_slices_match_a_count_of_equal_cells(
    weights, donors, size, donor_size, scale, donor_scale
):
    # A large loss leads, so roundoff in the running totals is large beside the
    # small slices after it.
    weights = np.array([size, *weights])
    values, donor_weights = np.array([(-(10**5), donor_size), *sorted(donors)]).T
    np.testing.assert_allclose(
        puf._rental_slice_means(weights * scale, values, donor_weights * donor_scale),
        _count_slices(weights, values, donor_weights),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("scale", [1, 10])
def test_a_small_share_of_a_large_return_still_counts(scale):
    # The first slice ends 1e-7 into the $100,000 return, enough for a gain.
    mapped = puf._rental_slice_means(
        np.array([500.01, 500.02]) * scale,
        np.array([-100, 100, 100_000]),
        np.array([250, 250, 500.01]) * scale,
    )
    np.testing.assert_allclose(mapped, [1.99994e-5, 100_000], rtol=1e-4)


@pytest.mark.parametrize("scale", [1, 10])
def test_a_long_file_does_not_hide_a_share_near_its_start(scale):
    # Every weight is exact. The first slice ends 1/128159992 into the first
    # $5,000 return: far less than the rounding of the two million returns
    # after it, but not of the hundred returns up to that boundary.
    mapped = puf._rental_slice_means(
        np.r_[100.125, np.full(2002, 1000.0), 399.75] * scale,
        np.r_[-100.0, 100.0, np.full(2005, 5000.0)],
        np.r_[50.125, 50.125, 899.625, np.full(2004, 1000.0)] * scale,
    )
    np.testing.assert_allclose(mapped[0], 5000 / 128159992 / 100.25, rtol=1e-6)
    np.testing.assert_allclose(mapped[1:], 5000.0, rtol=1e-12)


@pytest.mark.parametrize("scale", [1, 10])
def test_a_share_just_over_the_rounding_still_counts(scale):
    # Every weight is exact. The middle slice reaches 1/480000136 into the $100
    # loss before it and twice that into the $50 gain after it, so it cancels.
    # The rounding of these weights could move its lower edge by 1.55e-9 only.
    survey, donor = 2499999.875, 2624999.875
    mapped = puf._rental_slice_means(
        np.array([survey, 2.5, 2 * survey]) * scale,
        np.array([-100.0, -100.0, 50.0, 50.0]),
        np.array([donor, 0.875, 1.75, 2 * donor]) * scale,
    )
    np.testing.assert_allclose(mapped, [-100.0, -100.0, 50.0], rtol=1e-9)


@pytest.mark.parametrize("scale", [1, 10])
def test_a_cancelled_slice_never_takes_the_return_before_it(scale):
    # The middle slice holds -1 and 1. Rounding once put its lower edge in the
    # $100,000 loss before it.
    mapped = puf._rental_slice_means(
        np.array([1000, 0.1, 1]) * scale,
        np.array([-100_000, -1, 1, 1000]),
        np.array([1000, 0.05, 0.05, 1]) * scale,
    )
    np.testing.assert_allclose(mapped, [-100_000, -1, 1000], rtol=1e-9)


@settings(max_examples=100, deadline=None)
@given(_records, st.lists(st.integers(0, 3), min_size=1, max_size=15).filter(any))
def test_zero_weight_slices_move_nobody(records, weights):
    _, _, amounts, donor_weights = np.array([*records, (0, 0, -6, 1), (0, 0, 5, 1)]).T
    donors = np.argsort(amounts)
    donors = donors[amounts[donors] != 0]
    weights = np.array(weights)
    donor = amounts[donors], donor_weights[donors]
    mapped = puf._rental_slice_means(weights, *donor)
    np.testing.assert_array_equal(
        mapped[weights > 0], puf._rental_slice_means(weights[weights > 0], *donor)
    )
    assert np.all(mapped != 0)
    assert np.all(np.diff(mapped) >= -1e-10)


def test_zero_weight_carriers_stand_for_nobody():
    head, taxable = np.array([1, 2, 3, 4]), np.array([-4, 900, 6, 8])
    weights = np.array([1, 0, 2, 1])
    rows = weights > 0
    survey, copies = _people(_map(_frame(head, taxable, weights=weights)))
    alone = _people(_map(_frame(head[rows], taxable[rows], weights=weights[rows])))
    np.testing.assert_allclose(survey[rows, :2], alone[0, :, :2])
    assert np.isfinite(survey).all() and survey[1, 0] != 0
    np.testing.assert_array_equal(copies[:, 0], taxable)
    with pytest.raises(ValueError, match="RNT_VAL"):
        _map(_frame([1, 0], [1, 1], weights=[0, 1]))


@pytest.mark.parametrize("place", [0, 50, 101])
def test_a_zero_weight_unit_moves_nobodys_income_rank(place):
    # The middle unit's rank is exactly one half, the edge of a decile, and 1.87
    # has no exact binary form. Another term in the running total could move the
    # unit across the edge.
    reports, taxable = np.arange(1, 102), np.repeat([1_000, 1], [50, 51])
    income, weights = 1_000 * np.arange(101, 0, -1), np.full(101, 1.87)
    alone = _map(_frame(reports, taxable, income=income, weights=weights))
    joined = _map(
        _frame(
            np.insert(reports, place, 7),
            np.insert(taxable, place, 3),
            income=np.insert(income, place, 200_000 - 2_000 * place),
            weights=np.insert(weights, place, 0.0),
        )
    )
    np.testing.assert_array_equal(
        np.delete(_people(joined)[0, :, 0], place), _people(alone)[0, :, 0]
    )


def test_groups_need_fifty_carriers_on_each_half():
    cells = np.repeat(np.arange(10), 25)
    every = np.ones(250)
    sparse = np.tile([1, 0, 1, 0, 0], 50)
    assert puf._rental_groups(cells, every, every) == [
        range(start, start + 2) for start in range(0, 10, 2)
    ]
    halves = [range(0, 5), range(5, 10)]
    assert puf._rental_groups(cells, every, sparse) == halves
    assert puf._rental_groups(cells, sparse, every) == halves


def test_deciles_are_weighted():
    # The top 100 units hold four fifths of the weight, so eight deciles.
    frame = _frame(
        np.ones(200),
        np.ones(200),
        income=-np.arange(200),
        weights=np.repeat([4, 1], 100),
    )
    record = {}
    puf.with_us_survey_rental_on_line_26(frame, diagnostics=record)
    assert [group["cells"] for group in record["groups"]] == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8],
        [9],
    ]


def test_deciles_use_survey_filers_and_merge_the_remainder():
    ids = np.arange(240)
    # Each decile has 24 carriers. Three deciles close a group.
    frame = _frame(np.ones(240), np.repeat([2, 4, 6], [72, 72, 96]), income=-ids)
    wages = frame.person["employment_income_before_lsr"].to_numpy(copy=True)
    wages[2::3] = np.tile(10 * ids, 2)
    wages[720:] = 0
    frame = frame.with_columns("person", employment_income_before_lsr=wages)
    record = {}
    mapped = puf.with_us_survey_rental_on_line_26(
        _shuffle(frame, 2), diagnostics=record
    )
    assert [group["cells"] for group in record["groups"]] == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8, 9],
    ]
    np.testing.assert_array_equal(_people(mapped)[0, :, 0], _people(frame)[1, :, 0])


def _finalize(frame, values, donor, record):
    units = frame.table("tax_unit")
    copies = units.loc[units[_CLONE] == 1]
    predictions = pd.DataFrame(
        {"rental_income": np.asarray(values)[copies[_SOURCE].to_numpy() - 1]},
        index=copies.index,
    )
    return puf.finalize_us_puf_tax_detail_predictions(
        frame,
        pd.DataFrame({"rental_income": donor, "weight": 1.0}),
        predictions,
        person_outputs=("rental_income",),
        tax_unit_outputs=(),
        tail_bound_diagnostics=[],
        survey_rental_map=record,
        recipient_share_bound_outputs=(),
    )


@settings(max_examples=15, deadline=None)
@given(st.integers(0, 1000))
def test_both_parts_keep_dependents_and_pin_after_thinning(seed):
    frame = _frame(np.ones(60), np.ones(60))
    record = {}
    pinned = _finalize(_shuffle(frame, seed), [4, -6] * 30, [9, -7, 0, 0] * 15, record)
    result = puf.with_us_survey_rental_on_line_26(pinned, diagnostics=record)
    np.testing.assert_array_equal(_people(result)[:, :, 2], _people(frame)[:, :, 2])
    copies = _people(result)[1, :, :2].sum(axis=1)
    assert sorted(copies) == pytest.approx([-7] * 15 + [0] * 30 + [9] * 15)
    assert record["puf_carriers_before"] == {"positive": 30, "negative": 30}
    assert record["puf_carriers_after"] == {"positive": 15, "negative": 15}
    assert record["donor_rates"] == {"positive": 0.25, "negative": 0.25}
    assert record["survey_carriers_before"] == {"positive": 60, "negative": 0}
    assert record["survey_carriers_after"] == {"positive": 30, "negative": 30}
    assert all(leg["factor"] == pytest.approx(1) for leg in record["legs"].values())
    assert json.loads(json.dumps(record)) == record


def test_the_pin_follows_the_thinning():
    # Mixed sizes, so a pin before the thinning would leave the wrong levels.
    frame = _frame(np.ones(60), np.ones(60))
    pinned = _finalize(frame, [2, -3, 6, -9] * 15, [9, -7, 0, 0] * 15, {})
    copies = _people(pinned)[1, :, :2].sum(axis=1)
    assert ((copies > 0).sum(), (copies < 0).sum()) == (15, 15)
    assert copies[copies > 0].mean() == pytest.approx(9)
    assert copies[copies < 0].mean() == pytest.approx(-7)


def test_thinning_keeps_the_lowest_declared_draws():
    ids = np.arange(1, 13)
    removed = puf._thin_puf_rental_carriers(
        np.ones(12),
        np.ones(12),
        ids,
        np.array([1.0, 0.0]),
        np.ones(2),
        output="rental_income",
        diagnostics={},
    )
    draws = keyed_tie_uniforms(ids, seed=26, salt="puf_rental_carriers")
    np.testing.assert_array_equal(
        np.sort(ids[~removed]), np.sort(ids[np.argsort(draws)[:6]])
    )


def test_thinning_samples_small_and_large_amounts_in_proportion():
    values = np.tile([1, -1, 1000, -1000], 1000)
    frame = _frame(np.ones(len(values)), np.ones(len(values)))
    result = _finalize(frame, values, [1, -1, 0, 0], {})
    kept = _people(result)[1, :, 0] != 0
    for amount in np.unique(values):
        assert kept[values == amount].mean() == pytest.approx(0.5, abs=0.06)


def _finalize_rents(frame, rent, farm, donor, record, *, flags=1, pins=None):
    """Finalize both rents and the farm rent flag on the same returns.

    A donor return is its rent, its farm rent and its weight.
    """
    units = frame.table("tax_unit")
    copies = units.loc[units[_CLONE] == 1]
    drawn = pd.DataFrame(
        {"rental_income": rent, "farm_rent_income": farm, _FARM_FLAG: flags},
        index=np.arange(1, len(copies) + 1),
        dtype=float,
    )
    donors = pd.DataFrame(
        donor, columns=["rental_income", "farm_rent_income", "weight"], dtype=float
    )
    donors[_FARM_FLAG] = np.arange(len(donors)) % 2
    return puf.finalize_us_puf_tax_detail_predictions(
        frame,
        donors,
        drawn.loc[copies[_SOURCE]].set_axis(copies.index),
        person_outputs=tuple(drawn),
        tax_unit_outputs=(),
        tail_bound_diagnostics=[] if pins is None else pins,
        survey_rental_map=record,
        recipient_share_bound_outputs=(),
    )


def _filers(frame, column, *, half=1):
    """What each return's head and spouse hold on one half, in source order."""
    people = frame.person.sort_values("person_id")[column].to_numpy(dtype=float)
    return people.reshape(2, -1, 3)[half, :, :2].sum(axis=1)


@pytest.mark.parametrize(
    "drawn,donor,holders",
    [
        pytest.param([4, 4, -6, 0], [9, -7, 0, 0], (15, 15), id="too many gains"),
        pytest.param([4, -6, -6, 0], [9, -7, 0, 0], (15, 15), id="too many losses"),
        pytest.param([4, 4, -6, -6], [9, -7, 0, 0], (15, 15), id="too many of both"),
        pytest.param([4, -6, 0, 0], [9, -7, 0, 0], (15, 15), id="as many"),
        pytest.param([4, -6, 0, 0], [9, 9, -7, -7], (15, 15), id="fewer"),
        pytest.param([4, 4, -6, -6], [9, 0, 0, 0], (15, 0), id="donor has no loss"),
        pytest.param([4, 4, -6, -6], [-7, 0, 0, 0], (0, 15), id="donor has no gain"),
    ],
)
def test_farm_rent_holders_fall_to_the_donors_share(drawn, donor, holders):
    farm = np.tile(drawn, 15)
    result = _finalize_rents(
        _frame(np.ones(60), np.ones(60)), 1, farm, [(1, y, 1) for y in donor], {}
    )
    held = _filers(result, "farm_rent_income")
    for sign, count in zip((1, -1), holders, strict=True):
        kept = sign * held > 0
        assert kept.sum() == count
        assert (sign * farm[kept] > 0).all()
        # The pin follows, so the holders left have the donor's average.
        np.testing.assert_allclose(held[kept], 9 if sign > 0 else -7)
    assert not _filers(result, "farm_rent_income", half=0).any()


def test_farm_rent_counts_weight_and_not_returns():
    # The last 20 returns stand for nobody, and so does the donor's one loss.
    farm = np.r_[np.tile([4, 4, -6, 0], 15), np.tile([5, -5], 10)]
    weights = np.repeat([2, 0], [60, 20])
    donor = [(1, 9, 1), (1, 0, 3), (1, -7, 0)]

    def finalize(rows):
        n = len(farm[rows])
        frame = _frame(np.ones(n), np.ones(n), weights=weights[rows])
        return _filers(
            _finalize_rents(frame, 1, farm[rows], donor, {}), "farm_rent_income"
        )

    joined, alone = finalize(slice(None)), finalize(slice(60))
    np.testing.assert_array_equal(joined[:60], alone)
    assert ((alone > 0).sum(), (alone < 0).sum()) == (15, 0)


def test_thinning_needs_donor_weight_and_leaves_a_half_without_weight():
    amounts, ids = np.array([4.0, -6.0]), np.arange(2)

    def thin(weights, donor_weights):
        return puf._thin_puf_rental_carriers(
            amounts,
            weights,
            ids,
            amounts,
            donor_weights,
            output="farm_rent_income",
            diagnostics={},
        )

    assert not thin(np.zeros(2), np.ones(2)).any()
    with pytest.raises(ValueError, match="farm_rent_income needs positive"):
        thin(np.ones(2), np.zeros(2))


def test_farm_rent_holders_do_not_depend_on_the_amount():
    signs = np.tile([1, -1], 1000)
    sizes = np.tile([1, 1, 1000, 1000], 500)
    frame = _frame(np.ones(2000), np.ones(2000))
    donor = [(1, 9, 1), (1, -7, 1), (1, 0, 1), (1, 0, 1)]
    kept, reversed_sizes, equal_sizes = (
        _filers(_finalize_rents(frame, 1, signs * size, donor, {}), "farm_rent_income")
        != 0
        for size in (sizes, sizes[::-1], 1)
    )
    np.testing.assert_array_equal(reversed_sizes, kept)
    np.testing.assert_array_equal(equal_sizes, kept)
    for size in (1, 1000):
        assert kept[sizes == size].mean() == pytest.approx(0.5, abs=0.06)


def test_each_rent_keeps_the_lowest_draws_under_its_own_key():
    ids = np.arange(1, 61)
    result = _finalize_rents(
        _frame(np.ones(60), np.ones(60)), 1, 1, [(1, 1, 1), (0, 0, 1)], {}
    )
    kept = {}
    for column, salt in (
        ("rental_income", "puf_rental_carriers"),
        ("farm_rent_income", "puf_farm_rent_carriers"),
    ):
        kept[column] = _filers(result, column) != 0
        draws = keyed_tie_uniforms(ids, seed=26, salt=salt)
        np.testing.assert_array_equal(
            ids[kept[column]], np.sort(ids[np.argsort(draws)[:30]])
        )
    assert (kept["rental_income"] != kept["farm_rent_income"]).any()


@settings(max_examples=25, deadline=None)
@given(_records)
def test_farm_rent_leaves_rental_income_as_it_was(records):
    rent, donor_rent, farm, weights = np.array(
        [(-12, 9, 5, 10), *records, (12, -9, -5, 10)]
    ).T
    frame = _frame(rent, rent, weights=weights)
    alone, joint = {}, {}
    expected = _finalize(frame, rent, donor_rent, alone)
    actual = _finalize_rents(
        frame,
        rent,
        farm,
        [(y, z, 1) for y, z in zip(donor_rent, farm[::-1], strict=True)],
        joint,
    )
    np.testing.assert_array_equal(_people(actual), _people(expected))
    mapped = puf.with_us_survey_rental_on_line_26(actual, diagnostics=joint)
    np.testing.assert_array_equal(
        _people(mapped),
        _people(puf.with_us_survey_rental_on_line_26(expected, diagnostics=alone)),
    )
    np.testing.assert_array_equal(
        mapped.person["farm_rent_income"], actual.person["farm_rent_income"]
    )
    farm_record = joint.pop("farm_rent_income")
    assert joint == alone
    assert set(farm_record) == {
        "donor_rates",
        "puf_carriers_before",
        "puf_carriers_after",
    }


def test_farm_rent_record_and_pin_receipt_follow_the_thinning():
    frame = _frame(np.ones(60), np.ones(60))
    record, pins = {}, []
    donor = [(1, y, 1) for y in [9, -7, 0, 0] * 15]
    result = _finalize_rents(frame, 1, [4, -6] * 30, donor, record, pins=pins)
    puf.with_us_survey_rental_on_line_26(result, diagnostics=record)
    assert record["farm_rent_income"] == {
        "donor_rates": {"positive": 0.25, "negative": 0.25},
        "puf_carriers_before": {"positive": 30, "negative": 30},
        "puf_carriers_after": {"positive": 15, "negative": 15},
    }
    assert record["puf_carriers_after"] == {"positive": 60, "negative": 0}
    assert json.loads(json.dumps(record)) == record
    (pin,) = [entry for entry in pins if entry["output"] == "farm_rent_income"]
    for leg, level in (("positive", 4 / 9), ("negative", 6 / 7)):
        assert pin["legs"][leg]["arm_carrier_rate"] == pytest.approx(0.25)
        assert pin["legs"][leg]["arm_over_donor_level_before"] == pytest.approx(level)


def test_farm_rent_flags_stay_where_they_were_drawn():
    frame = _frame(np.ones(60), np.ones(60))
    drawn = np.array([4, -6] * 30), [(1, y, 1) for y in (9, -7, 0, 0)]
    flags = np.repeat([1, 0], 30)
    # Without the national base's record nobody is taken off.
    every = _finalize_rents(frame, 1, *drawn, None, flags=flags)
    thinned = _finalize_rents(frame, 1, *drawn, {}, flags=flags)
    assert (_filers(every, "farm_rent_income") != 0).all()
    pd.testing.assert_series_equal(thinned.person[_FARM_FLAG], every.person[_FARM_FLAG])
    np.testing.assert_array_equal(_filers(thinned, _FARM_FLAG), flags)
    rents = thinned.person["farm_rent_income"].to_numpy()
    assert (rents != 0).sum() == 30
    np.testing.assert_array_equal(
        rents[rents != 0], every.person["farm_rent_income"].to_numpy()[rents != 0]
    )


def test_missing_report_column_names_it():
    frame = _frame([1], [1])
    with pytest.raises(ValueError, match="RNT_VAL"):
        _map(frame.replace_tables(person=frame.person.drop(columns="RNT_VAL")))


def test_orphan_copy_names_the_key():
    with pytest.raises(ValueError, match=_SOURCE):
        _map(_frame([1], [1]).with_columns("tax_unit", **{_SOURCE: [1, 2]}))


@pytest.mark.parametrize("x,y,column", [(0, 1, "RNT_VAL"), (1, 0, "rental_income")])
def test_no_filer_carriers_names_the_column(x, y, column):
    with pytest.raises(ValueError, match=column):
        _map(_frame([x], [y]))


def test_both_fits_hand_the_record_to_the_thinning(monkeypatch, tmp_path):
    from tools import build_us_puf_support_base as builder

    frame = _frame(np.ones(20), np.ones(20))
    donor = pd.DataFrame(
        {
            "filing_status_code": np.tile([1.0, 2.0], 20),
            "tax_unit_person_count": np.tile([1.0, 2.0, 3.0, 4.0], 10),
            "rental_income": np.tile([5.0, -5.0, 0.0, 0.0], 10),
            "weight": 1.0,
        }
    )
    options = {
        "predictors": (
            "puf_predictor_filing_status_code",
            "puf_predictor_tax_unit_person_count",
        ),
        "person_outputs": ("rental_income",),
        "tax_unit_outputs": (),
        "n_estimators": 2,
        "seed": 0,
    }
    monkeypatch.setattr(
        builder,
        "_base_check",
        lambda *args, **kwargs: SimpleNamespace(passed=True, details={}, failures=[]),
    )
    whole, staged = {}, {}
    builder.impute_and_audit_us_puf_support(
        frame, donor, tail_bound_diagnostics=[], survey_rental_map=whole, **options
    )
    puf_qrf_chain.initialize_primary_puf_qrf_chain(
        frame, donor, tmp_path / "chain", **options
    )
    puf_qrf_chain.run_primary_puf_qrf_target(tmp_path / "chain", 0)
    puf_qrf_chain.finalize_primary_puf_qrf_chain(
        frame, tmp_path / "chain", tail_bound_diagnostics=[], survey_rental_map=staged
    )
    for record in (whole, staged):
        assert record["donor_rates"] == {"positive": 0.25, "negative": 0.25}


def test_builder_paths_map_rent_before_the_tail(monkeypatch, tmp_path, capsys):
    from tools import build_us_puf_support_base as builder

    frame = _frame([1, 2, 3], [1, 2, 3])
    args = SimpleNamespace(
        out=tmp_path,
        checkpoint_dir=tmp_path,
        asec_2023_weeks_unemployed_source=tmp_path,
        puf_h5=None,
        ledger_facts=None,
        target_year=2024,
        n_estimators=1,
        seed=0,
    )

    education = {
        "drawn_aotc_credit": 8.0,
        "unplaced_aotc_credit": 6.0,
        "drawn_llc_tuition": 0.0,
        "unplaced_llc_tuition": 0.0,
    }

    def finalize(frame, donor, *, survey_rental_map, education_receipt, **kwargs):
        education_receipt.update(education)
        return _finalize(frame, [-4, 6, 8], [-4, 6, 8], survey_rental_map), "design"

    def check_education_receipt():
        path = tmp_path / builder.EDUCATION_PLACEMENT_FILENAME
        assert json.loads(path.read_text()) == education
        path.unlink()
        printed = capsys.readouterr().out
        assert '{"aotc_credit": 0.25, "llc_tuition": null}' in printed

    def pass_gate(*args, **kwargs):
        return SimpleNamespace(passed=True, details={}, failures=[])

    monkeypatch.setattr(builder, "_base_check", pass_gate)
    monkeypatch.setattr(builder, "finalize_primary_puf_qrf_chain", finalize)
    monkeypatch.setattr(
        builder,
        "primary_qrf_target_order",
        lambda path: builder.NATIONAL_QRF_TARGET_ORDER,
    )
    staged, metadata = builder._qrf_finalization_stage(args, frame)
    check_education_receipt()
    assert "drawn_aotc_credit" not in json.dumps(metadata)
    assert metadata["survey_rental_map"]["donor_rates"]["negative"] == pytest.approx(
        1 / 3
    )

    # Stop the one-process build where the tail starts. Supply the same
    # invented returns in place of model fitting and source reads.
    monkeypatch.setattr(builder, "_load_base_frame_from_args", lambda args: (frame, {}))
    monkeypatch.setattr(builder, "impute_and_audit_us_puf_support", finalize)
    monkeypatch.setattr(
        builder, "_with_drawn_housing_inputs", lambda args, frame: (frame, None)
    )
    for name in (
        "_asec_education_source_paths",
        "_pooled_income_years",
        "load_asec_2023_weeks_unemployed_source",
        "load_asec_education_assistance_sources",
        "load_asec_public_assistance_type_sources",
        "load_asec_pension_sources",
        "_puf_e01000_reconciliation_basis",
    ):
        monkeypatch.setattr(builder, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(builder, "_checked_puf_donor", lambda args: (None, {}))
    monkeypatch.setattr(
        builder, "_with_drawn_housing_inputs", lambda args, base: (base, None)
    )
    for name in (
        "derive_us_cps_carried_inputs",
        "with_us_prior_year_income_inputs",
        "with_us_relationship_inputs",
        "with_us_spm_independence_role",
        "with_us_medicare_take_up_input",
        "with_us_eligibility_inputs",
        "with_us_pregnancy_inputs",
        "with_us_wic_claim_input",
        "with_us_child_support_inputs",
        "with_us_disability_benefits",
        "with_us_workers_compensation",
        "with_us_weeks_unemployed",
        "with_us_childcare_inputs",
        "with_us_energy_subsidy_input",
        "with_us_retirement_contribution_inputs",
        "with_us_retirement_distribution_inputs",
        "with_us_esi_premium_inputs",
        "_with_us_immigration_inputs_from_asec_source",
        "clone_us_frame_for_puf_support",
    ):
        monkeypatch.setattr(builder, name, lambda frame, *args, **kwargs: frame)

    class ObservedError(Exception):
        pass

    def tail(args, actual, *, donor=None):
        np.testing.assert_allclose(_people(actual), _people(staged))
        np.testing.assert_allclose(_people(actual)[0, :, 0], [-4, 6, 8])
        raise ObservedError

    monkeypatch.setattr(builder, "_capital_gains_tail_transfer_stage", tail)
    for observer in (None, SimpleNamespace(observe_frame=lambda *args: None)):
        with pytest.raises(ObservedError):
            builder._run_all_steps(args, boundary_observer=observer)
        check_education_receipt()
