"""The largest capital gains count once, on invented returns and households.

The world goes through the real finalization and the real tail transfer. Its
tax file has gains above and below the ceiling, its survey only below.
"""

from __future__ import annotations

import copy
import functools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.spec_engine.seeds import LEGACY_V1_1_PROTOCOL
from microcosm.build.stochastic_assignment import keyed_tie_uniforms
from microcosm.build.us_runtime import puf_capital_gains_tail as tail
from microcosm.build.us_runtime import puf_support as puf
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

SHORT, LONG, COLLECTIBLES, DIRECT = tail._GAIN_PERSON_COLUMNS
(SECTION_1250,) = tail.PUF_CAPITAL_GAINS_TAIL_TAX_UNIT_COLUMNS
GAINS = (SHORT, LONG, COLLECTIBLES, DIRECT, SECTION_1250)
CASH, NON_CASH = tail.PUF_CAPITAL_GAINS_TAIL_GIFT_COLUMNS
WAGES, INTEREST = "employment_income_before_lsr", "taxable_interest_income"
BALANCE = "first_home_mortgage_balance"
AGI = puf.PUF_DONOR_SOURCE_ADJUSTED_GROSS_INCOME_COLUMN
CLONE = puf.support_clone_index_column("tax_unit")
SOURCE = puf.support_source_id_column("tax_unit")
ON, OFF = tail.PUF_GAINS_LEVEL_REST_OF_TAX_FILE, tail.PUF_GAINS_LEVEL_WHOLE_TAX_FILE
STATUSES = {1: "SINGLE", 2: "JOINT", 3: "SEPARATE", 4: "HEAD_OF_HOUSEHOLD"}

#: How the ordinary copies' draws go wrong before the averaging step.
CASES = {
    "right draws": {},
    "too many holders": {"holders": 1.6, "level": 0.5},
    "small draws halved": {"small": 0.5},
    "the average raises the draws": {"small": 0.05},
}


def _positive(values, weights) -> float:
    return float(np.dot(np.maximum(values, 0.0), weights))


@functools.cache
def _donor(separate: float = 0.0) -> pd.DataFrame:
    """Invented returns: a body, returns without gains and a top.

    ``separate`` is the share of the top that files separately, a status that
    few households have.
    """

    r = np.random.default_rng(1)
    body, mixed, none, top = 1800, 60, 4000, 320
    size = np.minimum(r.lognormal(8.7, 2.0, body), 1.7e6)
    long = np.where(r.random(body) < 0.82, size, -r.lognormal(8.0, 1.2, body))
    short = np.where(r.random(body) < 0.25, r.lognormal(7.0, 1.6, body), 0.0)
    short *= np.where(r.random(body) < 0.35, 1, -1)
    most = 2.1e6 * r.random(top) ** (-1 / 2.2)
    swing = np.where(r.random(top) < 0.3, most * 0.1 * r.normal(0, 1, top), 0.0)
    # A gain above the ceiling beside a loss that brings the return below it.
    much = r.uniform(2.2e6, 3e6, mixed)
    offset = 1e6 - much
    first = np.arange(mixed) % 2 == 0
    long = np.r_[long, np.where(first, much, offset), np.zeros(none), most]
    short = np.r_[
        np.clip(short, -4e5, 2e5),
        np.where(first, offset, much),
        np.zeros(none),
        swing,
    ]
    n = len(long)
    gain = np.maximum(long, 0.0)
    status = r.choice([1, 2, 4], n, p=[0.5, 0.4, 0.1])
    if separate:
        status[n - top :][: int(separate * top)] = 3
    wages = r.lognormal(10.6, 0.9, n)
    return pd.DataFrame(
        {
            "tax_unit_id": np.arange(1, n + 1),
            "weight": np.r_[
                r.gamma(4, 25, body),
                r.gamma(4, 20, mixed),
                r.gamma(4, 80, none),
                r.gamma(3, 1.6, top),
            ],
            "filing_status_code": status.astype(float),
            AGI: wages + long + short,
            WAGES: wages,
            INTEREST: np.where(r.random(n) < 0.3, r.lognormal(6, 1, n), 0.0),
            SHORT: short,
            LONG: long,
            COLLECTIBLES: np.where(r.random(n) < 0.12, gain * 0.1, 0.0),
            DIRECT: np.where(r.random(n) < 0.03, 400.0, 0.0),
            SECTION_1250: np.where(r.random(n) < 0.2, gain * 0.15, 0.0),
            BALANCE: np.where(r.random(n) < 0.3, 1e5, 0.0),
            CASH: np.arange(n, dtype=float),
            NON_CASH: gain * 0.01,
        }
    )


@functools.cache
def _households(few_separate: bool = False) -> Frame:
    """Invented survey households with one to three tax units, twice."""

    r = np.random.default_rng(2)
    donor = _donor()
    n = 1500
    weight = r.gamma(3, 1, n)
    weight *= 0.87 * donor["weight"].sum() / weight.sum()
    units = np.repeat(np.arange(1, n + 1), r.choice([1, 2, 3], n, p=[0.8, 0.15, 0.05]))
    count = len(units)
    ids = np.arange(1, count + 1)
    status = r.choice([1, 2, 4], count, p=[0.45, 0.42, 0.13])
    if few_separate:
        status[r.random(count) < 0.01] = 3
    spouse, child = status == 2, r.random(count) < 0.3
    people = pd.DataFrame(
        {
            "unit": np.r_[ids, ids[spouse], ids[child]],
            "tax_unit_role_input": np.repeat(
                ["HEAD", "SPOUSE", "DEPENDENT"], [count, spouse.sum(), child.sum()]
            ),
        }
    ).sort_values("unit", kind="stable", ignore_index=True)
    head = people["tax_unit_role_input"].eq("HEAD").to_numpy()
    dependent = people["tax_unit_role_input"].eq("DEPENDENT").to_numpy()
    # A couple's gains are all the head's, all the spouse's, or shared.
    of_spouse = np.where(spouse, np.array([0.0, 0.4, 1.0])[ids % 3], 0.0)
    of_spouse = of_spouse[people["unit"] - 1]
    share = np.where(head, 1.0 - of_spouse, np.where(dependent, 0.0, of_spouse))
    # The survey holds the net gains of the tax file's returns below the ceiling
    # and none above, on people without a gain above it beside a loss.
    net = donor[SHORT] + donor[LONG]
    level = _positive(net.where(net <= 1.7e6, 0.0), donor["weight"])
    below = np.flatnonzero(donor[[SHORT, LONG]].max(axis=1) <= 1.7e6)
    p = donor["weight"].to_numpy()[below]
    drawn = donor.iloc[r.choice(below, count, p=p / p.sum())]
    level /= _positive(drawn[LONG], weight[units - 1])
    drawn = drawn.assign(**{LONG: np.minimum(drawn[LONG] * level, 1.9e6)})
    household = units[people["unit"] - 1]
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(people) + 1),
            "person_household_id": household,
            "person_tax_unit_id": people["unit"],
            **{
                f"person_{group}_id": household
                for group in ("spm_unit", "family", "marital_unit")
            },
            "tax_unit_role_input": people["tax_unit_role_input"],
            "age": np.where(dependent, 17.0, 48.0),
            WAGES: np.where(dependent, 0.0, r.lognormal(10.5, 0.8, len(people))),
            INTEREST: 20.0,
            SHORT: drawn[SHORT].to_numpy()[people["unit"] - 1] * share,
            LONG: drawn[LONG].to_numpy()[people["unit"] - 1] * share
            + np.where(dependent & (r.random(len(people)) < 0.1), 300.0, 0.0),
            COLLECTIBLES: 0.0,
            DIRECT: 0.0,
            CASH: np.where(head, 10.0, 0.0),
            NON_CASH: np.where(head, 20.0, 0.0),
            "rent": r.random(len(people)),
        }
    )
    groups = np.arange(1, n + 1)
    return puf.clone_us_frame_for_puf_support(
        Frame(
            {
                "person": person,
                "household": pd.DataFrame({"household_id": groups, "state_fips": 6}),
                "tax_unit": pd.DataFrame(
                    {
                        "tax_unit_id": ids,
                        "filing_status_input": [STATUSES[code] for code in status],
                        SECTION_1250: 0.0,
                        BALANCE: 0.0,
                        "note": r.random(count),
                    }
                ),
                **{
                    group: pd.DataFrame({f"{group}_id": groups})
                    for group in ("spm_unit", "family", "marital_unit")
                },
            },
            US_SCHEMA,
            {"household": Weights(weight, WeightKind.DESIGN)},
        )
    )


@functools.cache
def _finalized(case: str, separate: float = 0.0) -> Frame:
    """The households after the real bounds, placement and averaging step."""

    wrong = CASES[case]
    donor, frame = _donor(separate), _households(bool(separate))
    units = frame.table("tax_unit")
    copies = units.index[units[CLONE] == 1]
    r = np.random.default_rng(3)
    total = (donor[SHORT] + donor[LONG]).to_numpy()
    p = donor["weight"].to_numpy() * np.where(total > 0, wrong.get("holders", 1.0), 1.0)
    rows = r.choice(len(donor), len(copies), p=p / p.sum())
    draws = donor.iloc[rows].set_index(copies)
    small = draws[SHORT] + draws[LONG] < 1.7e6
    draws[LONG] *= wrong.get("level", 1.0)
    draws[LONG] *= np.where(small, wrong.get("small", 1.0), 1.0)
    person_outputs = (WAGES, INTEREST, SHORT, LONG, COLLECTIBLES, DIRECT)
    unit_outputs = (SECTION_1250, BALANCE)
    return puf.finalize_us_puf_tax_detail_predictions(
        frame,
        donor,
        draws.loc[:, [*person_outputs, *unit_outputs]].copy(),
        person_outputs=person_outputs,
        tax_unit_outputs=unit_outputs,
        tail_bound_diagnostics=[],
    )


@functools.cache
def _transferred(case: str, level: str, separate: float = 0.0):
    return tail.transfer_puf_capital_gains_tail(
        _finalized(case, separate), _donor(separate), seed=3, gains_level=level
    )


def _leveled(case: str, donor: pd.DataFrame):
    """The step alone, on the copies of ``case`` beside another tax file."""

    frame, manifest = _transferred(case, OFF)
    return tail._level_ordinary_copies(
        frame,
        donor,
        copied_ids=np.array([r["donor_source_id"] for r in manifest["records"]]),
        ceiling=manifest["boundary"]["realized_boundary"],
    )


def _returns(frame: Frame) -> pd.DataFrame:
    """Each tax unit's half, weight and what its head and spouse hold."""

    person, units = frame.table("person"), frame.table("tax_unit")
    filers = person.loc[person["tax_unit_role_input"].ne("DEPENDENT")]
    held = filers.groupby("person_tax_unit_id")[list(GAINS[:4])].sum()
    return held.loc[units["tax_unit_id"]].assign(
        **{SECTION_1250: units[SECTION_1250].to_numpy()},
        half=units[CLONE].to_numpy(),
        source=units[SOURCE].to_numpy(),
        weight=frame.resolve_weights("tax_unit").values,
        both=lambda table: table[SHORT] + table[LONG],
    )


def _rest(manifest, separate: float = 0.0) -> pd.DataFrame:
    """The tax file without the returns that the manifest says were copied."""

    copied = [record["donor_source_id"] for record in manifest["records"]]
    donor = _donor(separate)
    return donor.loc[~donor["tax_unit_id"].isin(copied)]


def _whole_file(case: str, level: str) -> float:
    """All gains of the file over all gains of the tax file."""

    returns, donor = _returns(_transferred(case, level)[0]), _donor()
    return _positive(returns["both"], returns["weight"]) / _positive(
        donor[SHORT] + donor[LONG], donor["weight"]
    )


@pytest.mark.parametrize("case", CASES)
def test_the_file_holds_the_tax_files_gains_once(case):
    assert _whole_file(case, ON) == pytest.approx(1.0, abs=0.1)
    # The fault that the step takes out, in the same world.
    assert _whole_file(case, OFF) > 1.15


@pytest.mark.parametrize("case", CASES)
def test_the_copies_hold_the_net_gains_of_the_rest_of_the_file(case):
    frame, manifest = _transferred(case, ON)
    returns, rest = _returns(frame), _rest(manifest)
    copies = returns.loc[returns["half"].eq(1)]
    held = _positive(copies["both"], copies["weight"]) / copies["weight"].sum()
    source = _positive(rest[SHORT] + rest[LONG], rest["weight"]) / rest["weight"].sum()
    # Thinning takes each sign's extra holders by itself, which leaves some
    # returns with a gain and without the loss that stood beside it.
    margin = 0.3 if case == "too many holders" else 0.02
    assert held == pytest.approx(source, rel=margin)


@pytest.mark.parametrize(
    "case, gain, loss, least",
    [("right draws", SHORT, LONG, 5), ("too many holders", LONG, SHORT, 1)],
)
def test_a_loss_gives_the_gain_beside_it_more_room(case, gain, loss, least):
    # The tax file has returns with 2.2 to 3 million of one gain and a loss of
    # the other kind that leaves them 1 million.
    frame, manifest = _transferred(case, ON)
    ceiling = manifest["boundary"]["realized_boundary"]
    returns = _returns(frame)
    held = returns.loc[returns["half"].eq(1) & returns[gain].gt(1.05 * ceiling)]
    assert len(held) >= least
    assert (held[loss] < 0).all()
    assert (held["both"] <= ceiling).all()


def test_the_room_beside_a_loss_is_what_the_loss_is_after_its_level():
    # Beside a tax file with a tenth of the long-term losses, the copies' losses
    # shrink, and so does the room that they give.
    ceiling = _transferred("right draws", OFF)[1]["boundary"]["realized_boundary"]
    donor = _donor()
    small = donor[LONG].where(donor[LONG] > 0, 0.1 * donor[LONG])
    frame, _ = _leveled("right draws", donor.assign(**{LONG: small}))
    returns = _returns(frame)
    copies = returns.loc[returns["half"].eq(1)]
    held = copies.loc[copies[SHORT].gt(1.05 * ceiling)]
    assert len(held) >= 3 and (held[LONG] < 0).all()
    assert (copies["both"] <= ceiling).all()


def test_synthetic_returns_do_not_count_toward_the_receipts_floor():
    donor = _donor().copy()
    copied = [
        r["donor_source_id"] for r in _transferred("right draws", OFF)[1]["records"]
    ]
    holders = donor.index[donor[DIRECT].gt(0) & ~donor["tax_unit_id"].isin(copied)]
    frame, section = _leveled("right draws", donor)
    receipt = section["receipts"][DIRECT]["legs"]["positive"]
    assert receipt["status"] == "pinned" and not receipt["withheld"]

    # Nine regular holders are one too few. The amounts still use every return.
    donor.loc[holders[9:], "tax_unit_id"] += 1_000_000
    few_frame, few = _leveled("right draws", donor)
    receipt = few["receipts"][DIRECT]["legs"]["positive"]
    assert receipt["status"] == "pinned" and receipt["withheld"]
    assert receipt["factor"] is None
    assert few["receipts"][DIRECT]["donor_rates"]["positive"] is None
    for entity in ("person", "tax_unit"):
        pd.testing.assert_frame_equal(
            few_frame.table(entity), frame.table(entity), check_exact=True
        )


@pytest.mark.parametrize("case", CASES)
def test_no_ordinary_copy_stays_above_the_ceiling(case):
    after, manifest = _transferred(case, ON)
    before, _ = _transferred(case, OFF)
    ceiling = manifest["boundary"]["realized_boundary"]
    above = {}
    for name, frame in (("before", before), ("after", after)):
        returns = _returns(frame)
        above[name] = returns.loc[returns["half"].eq(1), "both"] > ceiling
    assert above["before"].any()
    assert not above["after"].any()


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("column", GAINS)
@pytest.mark.parametrize("sign", [1, -1])
def test_each_sign_has_the_average_and_the_holders_of_the_rest(case, column, sign):
    frame, manifest = _transferred(case, ON)
    returns, rest = _returns(frame), _rest(manifest)
    copies = returns.loc[returns["half"].eq(1)]
    held = copies[sign * copies[column] > 0]
    source = rest[sign * rest[column] > 0]
    leg = "positive" if sign > 0 else "negative"
    record = manifest["ordinary_copies"]["receipts"][column]
    receipt = record["legs"][leg]
    share = source["weight"].sum() / rest["weight"].sum()
    assert record["donor_rates"][leg] == pytest.approx(share, rel=1e-12)
    if not len(held):
        # Both Schedule D terms have losses in the donor and the draws.
        assert not (sign < 0 and column in (SHORT, LONG))
        assert receipt["status"] in {"absent", "left_arm_lacks_leg"}
        return
    # The step keeps the total, so a cap moves dollars and takes none away.
    assert np.average(held[column], weights=held["weight"]) == pytest.approx(
        np.average(source[column], weights=source["weight"]), rel=1e-9
    )
    assert receipt["missing_share"] == 0.0
    most = share * copies["weight"].sum() + copies["weight"].max()
    assert held["weight"].sum() <= most


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("column", GAINS)
def test_finalizations_bounds_hold_on_the_rest(case, column):
    frame, manifest = _transferred(case, ON)
    returns, rest = _returns(frame), _rest(manifest)
    copies = returns.loc[returns["half"].eq(1)]
    floor, cap = puf._recipient_share_slice_bounds(
        rest[column], rest["weight"], copies["weight"]
    )
    quantile = puf.puf_tax_detail_tail_bound_quantiles_identity().get(column)
    if quantile is not None:
        cap = np.minimum(
            cap,
            puf._weighted_positive_donor_quantile(
                rest[column], rest["weight"], quantile
            ),
        )
    held = copies[column].to_numpy()
    assert (held <= cap * (1 + 1e-12)).all()
    assert (held >= floor * (1 + 1e-12)).all()


def test_finalizations_quantile_bound_is_read_on_the_rest(monkeypatch):
    # In this small world a copy's own slice binds before the 99.9% point does,
    # so the quantile is lowered until it is the one that binds.
    monkeypatch.setattr(
        tail, "puf_tax_detail_tail_bound_quantiles_identity", lambda: {LONG: 0.98}
    )
    frame, manifest = tail.transfer_puf_capital_gains_tail(
        _finalized("right draws"), _donor(), seed=3, gains_level=ON
    )
    rest = _rest(manifest)
    bound = puf._weighted_positive_donor_quantile(rest[LONG], rest["weight"], 0.98)
    returns = _returns(frame)
    held = returns.loc[returns["half"].eq(1), LONG]
    assert held.max() == pytest.approx(bound)
    leg = manifest["ordinary_copies"]["receipts"][LONG]["legs"]["positive"]
    assert leg["holders_at_cap"] > 1 and leg["missing_share"] == 0.0


def test_the_record_says_what_is_missing_where_every_holder_is_at_a_bound(monkeypatch):
    # A bound far under the average leaves nobody to take what it cuts off.
    monkeypatch.setattr(
        tail, "puf_tax_detail_tail_bound_quantiles_identity", lambda: {LONG: 0.3}
    )
    frame, section = _leveled("right draws", _donor())
    returns, rest = _returns(frame), _rest(_transferred("right draws", OFF)[1])
    held = returns.loc[returns["half"].eq(1) & returns[LONG].gt(0)]
    source = rest.loc[rest[LONG] > 0]
    reached = np.average(held[LONG], weights=held["weight"]) / np.average(
        source[LONG], weights=source["weight"]
    )
    leg = section["receipts"][LONG]["legs"]["positive"]
    assert leg["holders_at_cap"] == len(held)
    assert 0 < reached < 0.5
    assert leg["missing_share"] == pytest.approx(1 - reached)


def test_a_cap_binds_where_the_average_raises_the_draws():
    _, manifest = _transferred("the average raises the draws", ON)
    leg = manifest["ordinary_copies"]["receipts"][LONG]["legs"]["positive"]
    assert leg["holders_at_cap"] > 0


@pytest.mark.parametrize("case", CASES)
def test_only_the_ordinary_copies_gains_move(case):
    after, manifest = _transferred(case, ON)
    before, before_manifest = _transferred(case, OFF)
    # The same households take the same tail copies.
    assert manifest["records"] == before_manifest["records"]
    assert (
        manifest["gift_assignment_sha256"] == before_manifest["gift_assignment_sha256"]
    )
    heads = tail.assert_tail_gifts_preserved(after, manifest)
    gifts = _donor().set_index("tax_unit_id").loc[heads.index, [CASH, NON_CASH]]
    np.testing.assert_array_equal(heads.to_numpy(), gifts.to_numpy())
    np.testing.assert_array_equal(
        after.weights_for("household").values, before.weights_for("household").values
    )
    pd.testing.assert_series_equal(after.strata, before.strata)
    for entity in after.entities:
        new, old = after.table(entity), before.table(entity)
        assert list(new) == list(old)
        moving = [column for column in GAINS if column in new]
        pd.testing.assert_frame_equal(
            new.drop(columns=moving), old.drop(columns=moving), check_exact=True
        )
        if not moving:
            continue
        ordinary = new[puf.support_clone_index_column(entity)].eq(1)
        if entity == "person":
            ordinary &= new["tax_unit_role_input"].ne("DEPENDENT")
        pd.testing.assert_frame_equal(
            new.loc[~ordinary, moving], old.loc[~ordinary, moving], check_exact=True
        )
        assert (new.loc[ordinary, moving] != old.loc[ordinary, moving]).any().any()


def test_a_couple_keeps_the_split_of_its_gains():
    before, after = (
        _transferred("right draws", level)[0].table("person") for level in (OFF, ON)
    )
    role = before["tax_unit_role_input"]
    copies = before[puf.support_clone_index_column("person")].eq(1)
    copies &= role.ne("DEPENDENT")
    unit = before.loc[copies, "person_tax_unit_id"]
    for column in (SHORT, LONG):
        old, new = before.loc[copies, column], after.loc[copies, column]
        whole = new.groupby(unit).transform("sum")
        np.testing.assert_allclose(
            new * old.groupby(unit).transform("sum"), old * whole, rtol=1e-9
        )
    # Some spouses hold all of a couple's long-term gain and some a part of it.
    spouses = role[copies].eq("SPOUSE") & new.ne(0)
    assert (spouses & new.eq(whole)).any() and (spouses & new.ne(whole)).any()
    assert (new[spouses] != old[spouses]).all()


def test_off_is_the_transfer_without_the_step(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the step ran")

    monkeypatch.setattr(tail, "_level_ordinary_copies", refuse)
    frame, donor = _finalized("right draws"), _donor()
    off, manifest = tail.transfer_puf_capital_gains_tail(
        frame, donor, seed=3, gains_level=OFF
    )
    default, default_manifest = tail.transfer_puf_capital_gains_tail(
        frame, donor, seed=3
    )
    # What the transfer always did: choose, assign, copy.
    selected, _ = tail.select_puf_capital_gains_tail_donors(donor)
    weights = selected["weight"].to_numpy() * (
        frame.weights_for("household").total / float(donor["weight"].sum())
    )
    copied, _ = tail._clone_and_transfer(
        frame,
        tail._assign_tail_donors(
            selected,
            assigned_weights=weights,
            candidates=tail._recipient_candidates(
                frame, maximum_transfer_weight=float(weights.max()), seed=3
            ),
        ),
    )
    for entity in copied.entities:
        for other in (off, default):
            pd.testing.assert_frame_equal(
                other.table(entity), copied.table(entity), check_exact=True
            )
    assert manifest == default_manifest
    assert manifest["schema_version"] == 4
    assert manifest["gains_level"] == OFF
    tail.validate_puf_capital_gains_tail_manifest(manifest)
    assert "ordinary_copies" not in manifest

    # The first v4 whole-file sidecars predate the level field.
    legacy = dict(manifest)
    del legacy["gains_level"]
    del legacy["manifest_sha256"]
    legacy["manifest_sha256"] = tail._canonical_sha256(legacy)
    tail.validate_puf_capital_gains_tail_manifest(legacy)
    with pytest.raises(AssertionError, match="the step ran"):
        tail.transfer_puf_capital_gains_tail(frame, donor, seed=3, gains_level=ON)


def test_an_unknown_level_is_refused():
    with pytest.raises(ValueError, match="gains_level"):
        tail.transfer_puf_capital_gains_tail(
            _finalized("right draws"), _donor(), seed=3, gains_level="half"
        )


def test_the_reference_leaves_out_the_returns_that_were_copied(monkeypatch):
    seen = {}
    real = tail._level_ordinary_copies

    def spy(frame, donor, *, copied_ids, ceiling):
        seen["copied"] = sorted(copied_ids)
        seen["held"] = _returns(frame).loc[lambda table: table["half"].eq(2)]
        return real(frame, donor, copied_ids=copied_ids, ceiling=ceiling)

    monkeypatch.setattr(tail, "_level_ordinary_copies", spy)
    _, manifest = tail.transfer_puf_capital_gains_tail(
        _finalized("right draws"), _donor(), seed=3, gains_level=ON
    )
    records = manifest["records"]
    assert seen["copied"] == [record["donor_source_id"] for record in records]
    assert len(seen["held"]) == len(records)
    np.testing.assert_allclose(
        np.sort(seen["held"][LONG]),
        np.sort(_donor().set_index("tax_unit_id").loc[seen["copied"], LONG]),
    )
    section = manifest["ordinary_copies"]
    assert section["returns_left_out"] == len(records) == manifest["record_count"]
    assert section["returns_read"] == len(_donor()) - len(records)


def test_a_return_the_tail_skips_stays_in_the_reference():
    separate = 0.3
    frame, manifest = _transferred("right draws", ON, separate)
    assert manifest["recipient_support"]["insufficient_support_strata"] == ["SEPARATE"]
    skipped = manifest["recipient_support"]["skipped_donor_count"]
    assert skipped > 0
    rest = _rest(manifest, separate)
    ceiling = manifest["boundary"]["realized_boundary"]
    assert (rest[SHORT] + rest[LONG] > ceiling).sum() == skipped
    returns = _returns(frame)
    held = returns.loc[returns["half"].eq(1) & returns[LONG].gt(0)]
    source = rest.loc[rest[LONG] > 0]
    assert np.average(held[LONG], weights=held["weight"]) == pytest.approx(
        np.average(source[LONG], weights=source["weight"])
    )
    assert held["both"].max() < ceiling


def _kept(case: str, column: str) -> pd.DataFrame:
    """The ordinary copies that held a gain, and whether they still do."""

    before, after = (_returns(_transferred(case, level)[0]) for level in (OFF, ON))
    copies = before["half"].eq(1) & before[column].gt(0)
    return before.loc[copies].assign(kept=after.loc[copies, column] > 0)


def test_short_term_holders_keep_the_lowest_draws_whatever_the_amount():
    held = _kept("too many holders", SHORT)
    assert 0 < held["kept"].sum() < len(held)
    draws = keyed_tie_uniforms(
        held["source"].to_numpy(), seed=26, salt="puf_ordinary_gains_carriers"
    )
    assert draws[held["kept"]].max() < draws[~held["kept"]].min()


@pytest.mark.parametrize("one_part_in", [1, 4])
def test_long_term_holders_with_a_part_of_it_come_first(one_part_in):
    # Where few returns in the tax file hold a part, the step takes most parts
    # off, and a holder that lost its part takes its turn with the others.
    donor, parts = _donor(), [COLLECTIBLES, SECTION_1250]
    keeps = np.arange(len(donor)) % one_part_in == 0
    donor = donor.assign(**{name: donor[name].where(keeps, 0.0) for name in parts})
    before = _returns(_transferred("too many holders", OFF)[0])
    held = before.loc[before["half"].eq(1) & before[LONG].gt(0)]
    after = _returns(_leveled("too many holders", donor)[0]).loc[held.index]
    held = held.assign(kept=after[LONG] > 0)
    part = after[parts].gt(0).any(axis=1)
    assert part.any() and held.loc[part, "kept"].all()
    others = held.loc[~part]
    if one_part_in > 1:
        lost = others.loc[others[parts].gt(0).any(axis=1), "kept"]
        assert lost.any() and not lost.all()
    assert 0 < others["kept"].sum() < len(others)
    draws = keyed_tie_uniforms(
        others["source"].to_numpy(), seed=26, salt="puf_ordinary_gains_carriers"
    )
    assert draws[others["kept"]].max() < draws[~others["kept"]].min()


def test_a_sign_with_few_returns_gives_no_share_and_no_level():
    donor = _donor()
    few = donor[DIRECT].gt(0).cumsum().le(5)
    frame, section = _leveled(
        "right draws", donor.assign(**{DIRECT: donor[DIRECT].where(few, 0.0)})
    )
    record = section["receipts"][DIRECT]
    leg = record["legs"]["positive"]
    assert leg["status"] == "pinned" and leg["withheld"]
    assert record["donor_rates"]["positive"] is None
    assert leg["factor"] is leg["arm_over_donor_level_before"] is None
    returns = _returns(frame)
    assert returns.loc[returns["half"].eq(1), DIRECT].gt(0).any()


_amounts = st.lists(
    st.tuples(
        st.floats(1.0, 1e6),
        st.one_of(st.just(0.0), st.floats(0.01, 1e3)),
        st.floats(1.0, 1e6),
    ),
    min_size=1,
    max_size=30,
)


@settings(max_examples=300, deadline=None)
@given(_amounts, st.floats(0.01, 100.0))
def test_scaling_within_caps_keeps_the_total(records, factor):
    amounts, weights, caps = np.array(records).T
    result = tail._scaled_within_caps(amounts, weights, factor=factor, caps=caps)
    assert (result <= caps).all() and (result >= 0).all()
    wanted, room = factor * np.dot(amounts, weights), np.dot(caps, weights)
    assert np.dot(result, weights) == pytest.approx(min(wanted, room), rel=1e-9)
    # One factor for everybody below their cap, and never a smaller one.
    free = (result < caps) & (weights > 0)
    if free.any():
        common = result[free] / amounts[free]
        assert common == pytest.approx(common[0], rel=1e-9)
        assert common[0] >= factor * (1 - 1e-9)


def test_scaling_within_caps_by_hand():
    # 1 and 2 double to 6 in all. The 2 stops at 3, so the 1 goes to 3 as well.
    np.testing.assert_allclose(
        tail._scaled_within_caps(
            np.array([1.0, 2.0]), np.ones(2), factor=2.0, caps=np.array([9.0, 3.0])
        ),
        [3.0, 3.0],
    )


def test_manifest_versions_match_their_section():
    _, manifest = _transferred("right draws", ON)
    assert manifest["schema_version"] == 4
    assert manifest["gains_level"] == ON
    tail.validate_puf_capital_gains_tail_manifest(manifest)
    assert json.loads(json.dumps(manifest)) == manifest
    terminal = tail.puf_capital_gains_tail_terminal_support_receipt(manifest)
    assert terminal["tail_manifest_schema_version"] == 4
    tail.validate_puf_capital_gains_tail_terminal_support_receipt(terminal)

    def resealed(change):
        payload = copy.deepcopy(manifest)
        change(payload)
        payload.pop("manifest_sha256")
        payload["manifest_sha256"] = tail._canonical_sha256(payload)
        return payload

    for version in (2, 3):
        with pytest.raises(ValueError, match="schema"):
            tail.validate_puf_capital_gains_tail_manifest(
                resealed(lambda payload, v=version: payload.update(schema_version=v))
            )
    for change in (
        lambda payload: payload.pop("ordinary_copies"),
        lambda payload: payload.pop("gains_level"),
        lambda payload: payload.update(gains_level=OFF),
        lambda payload: payload["ordinary_copies"].update(rule="whole_tax_file"),
        lambda payload: payload["ordinary_copies"].update(returns_left_out=1),
    ):
        with pytest.raises(ValueError, match="ordinary copies"):
            tail.validate_puf_capital_gains_tail_manifest(resealed(change))


def test_the_seed_registry_names_the_order():
    site_ids = {site.id for site in LEGACY_V1_1_PROTOCOL.sites}
    assert len(site_ids) == len(LEGACY_V1_1_PROTOCOL.sites) == 87
    assert {
        "puf_farm_rent_carriers",
        "puf_ordinary_gains_carriers",
        "puf_se_health_deduction",
        "retirement_contributions_cps_joint_draw",
    } <= site_ids
    identity = tail.puf_ordinary_gains_identity()
    assert identity["columns"] == list(GAINS)
    (site,) = [
        site
        for site in LEGACY_V1_1_PROTOCOL.sites
        if site.id == identity["carrier_salt"]
    ]
    assert site.default == identity["seed"] == 26


@pytest.mark.parametrize("level", [ON, OFF])
def test_the_summary_by_half_adds_up(level):
    frame, manifest = _transferred("right draws", level)
    ceiling = manifest["boundary"]["realized_boundary"]
    summary = tail.puf_capital_gains_by_half(frame, ceiling=ceiling)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["ceiling"] == ceiling
    halves = summary["halves"]
    returns = _returns(frame)
    for name, half in (("survey", 0), ("ordinary_copies", 1), ("tail_copies", 2)):
        group = returns.loc[returns["half"].eq(half)]
        above = group.loc[group["both"] > ceiling]
        dollars = np.sort((above["both"] * above["weight"]).to_numpy())[::-1]
        record = halves[name]["above_ceiling"]
        assert record["records"] == len(above)
        assert record["returns"] == pytest.approx(above["weight"].sum())
        assert record["gains"] == pytest.approx(dollars.sum())
        most = record["records_holding_half"]
        if len(above):
            assert dollars[:most].sum() >= 0.5 * dollars.sum()
            assert dollars[: most - 1].sum() < 0.5 * dollars.sum()
        else:
            assert most == 0
    for column, whole in halves["whole_file"]["columns"].items():
        for field, value in whole.items():
            assert value == pytest.approx(
                sum(
                    halves[name]["columns"][column][field]
                    for name in ("survey", "ordinary_copies", "tail_copies")
                )
            )
    # The totals add up everybody, the dependents' own gains included.
    people = frame.table("person")
    assert halves["whole_file"]["columns"][LONG]["gains"] + halves["whole_file"][
        "columns"
    ][LONG]["losses"] == pytest.approx(
        np.dot(people[LONG], frame.resolve_weights("person").values)
    )
    assert (halves["ordinary_copies"]["above_ceiling"]["records"] == 0) is (level == ON)


_BASE_ARGUMENTS = ("--base-h5", "base.h5", "--puf-h5", "puf.h5", "--out", "out")


def test_the_builder_counts_the_largest_gains_once_by_default(monkeypatch):
    from tools import build_us_puf_support_base as builder

    monkeypatch.setattr(builder, "_builder_code_identity", dict)
    argv = [*_BASE_ARGUMENTS, "--without-block-ladder"]
    configs = {}
    for level, extra in ((ON, []), (OFF, ["--puf-gains-level", OFF])):
        args = builder._parse_args([*argv, *extra])
        assert args.puf_gains_level == level
        configs[level] = builder._stage_run_config(args)
        assert configs[level]["puf_gains_level"] == level
        # A step process reads the same setting, and by default no new flag.
        command = builder._stage_cli_args(
            builder._parse_args([*argv, *extra, "--checkpoint-dir", "steps"]),
            "capital_gains_tail_transfer",
        )
        assert ("--puf-gains-level" in command) is (level == OFF)
        assert builder._parse_args(command).puf_gains_level == level
    configs[ON].pop("puf_gains_level")
    configs[OFF].pop("puf_gains_level")
    assert configs[ON] == configs[OFF]


@pytest.mark.parametrize("level", [ON, OFF])
def test_the_builder_records_the_level_and_the_comparison(monkeypatch, tmp_path, level):
    from tools import build_us_puf_support_base as builder

    # The stage also stops a file whose gains are far under the national
    # total, which these invented households are.
    frame, manifest = _transferred("right draws", level)
    manifest = copy.deepcopy(manifest)
    manifest["tail_distribution_receipts"]["frame_after_stage"][
        "positive_mass_five_x_target_exceeded"
    ] = True
    manifest.pop("manifest_sha256")
    manifest["manifest_sha256"] = tail._canonical_sha256(manifest)
    asked = {}

    def transfer(actual, donor, *, seed, gains_level):
        asked.update(seed=seed, gains_level=gains_level)
        return frame, manifest

    monkeypatch.setattr(builder, "transfer_puf_capital_gains_tail", transfer)
    after, metadata = builder._capital_gains_tail_transfer_stage(
        SimpleNamespace(
            out=tmp_path,
            checkpoint_dir=None,
            target_year=2024,
            seed=3,
            puf_gains_level=level,
        ),
        frame,
        donor=_donor(),
    )
    assert after is frame
    assert asked == {"seed": 3, "gains_level": level}
    assert metadata["gains_level"] == level
    assert metadata["ordinary_copies"] == manifest.get("ordinary_copies")
    assert metadata["gains_by_half"] == tail.puf_capital_gains_by_half(
        frame, ceiling=manifest["boundary"]["realized_boundary"]
    )


def _shared_ceiling(short_target, ceiling):
    frame = _households()
    head = frame.table("person")["tax_unit_role_input"].eq("HEAD").to_numpy()
    frame = frame.with_columns("person", **{k: head * 90_000.0 for k in (SHORT, LONG)})
    donor = (
        _donor().iloc[:1000].assign(weight=1.0, **{SHORT: short_target, LONG: 9010.0})
    )
    result, section = tail._level_ordinary_copies(
        frame, donor, copied_ids=np.array([]), ceiling=ceiling
    )
    returns = _returns(result)
    leg = section["receipts"][SHORT]["legs"]["positive"]
    return returns.loc[returns["half"].eq(1)], leg


def test_short_gains_use_room_left_by_long_gains():
    copies, leg = _shared_ceiling(90_000.0, 100_000.0)
    np.testing.assert_allclose(copies[SHORT], 90_000.0)
    np.testing.assert_allclose(copies[LONG], 9010.0)
    assert leg["missing_share"] == 0

    copies, leg = _shared_ceiling(95_000.0, 100_000.0)
    np.testing.assert_allclose(copies["both"], 99_999.99, atol=1e-8, rtol=0)
    assert leg["missing_reasons"] == ["ceiling"]
    assert leg["missing_amount"] == pytest.approx(4010.01 * copies["weight"].sum())


def test_unused_initial_room_preserves_every_amount():
    copies, _ = _shared_ceiling(40_000.0, 100_000.0)
    unrestricted, _ = _shared_ceiling(40_000.0, 1_000_000.0)
    pd.testing.assert_frame_equal(copies, unrestricted, check_exact=True)


def test_column_limit_and_absent_holders_explain_shortfalls():
    _, legs = tail._level_to_donor(
        np.ones(20),
        np.ones(20),
        np.repeat([4.0, -1.0], 10),
        np.ones(20),
        floor=-np.ones(20),
        cap=np.full(20, 3.0),
        disclosure_records=np.ones(20, dtype=bool),
    )
    assert legs["positive"]["missing_reasons"] == ["column_limit"]
    assert legs["positive"]["missing_amount"] == 20
    assert legs["negative"]["missing_reasons"] == ["no_holders"]
    assert legs["negative"]["missing_share"] == 1


def test_holder_share_includes_the_crossing_return():
    rule = tail.puf_ordinary_gains_identity()
    assert (
        rule["holders"]
        == "keep_through_the_return_reaching_the_reference_share_by_sign"
    )
    ids = np.arange(1, 4)
    draws = keyed_tie_uniforms(ids, seed=rule["seed"], salt=rule["carrier_salt"])
    ids = ids[np.argsort(draws)]
    weights = np.array([2.0, 3.0, 1.0])
    for order in (np.arange(3), np.array([2, 0, 1])):
        bound, record = {}, {}
        removed = puf._thin_puf_rental_carriers(
            np.ones(3),
            weights[order],
            ids[order],
            np.array([1.0, 0.0]),
            np.ones(2),
            output=SHORT,
            diagnostics=record,
            salt=rule["carrier_salt"],
            excess_share_bound=bound,
        )
        np.testing.assert_array_equal(ids[order][removed], ids[2:])
        assert record["puf_carriers_after"]["positive"] == 5
        assert bound == {"positive": 3 / 6, "negative": 0.0}

    frame, manifest = _transferred("too many holders", ON)
    record = manifest["ordinary_copies"]["receipts"][SHORT]
    returns = _returns(frame)
    copies = returns.loc[returns["half"].eq(1)]
    share = copies.loc[copies[SHORT].gt(0), "weight"].sum() / copies["weight"].sum()
    excess = share - record["donor_rates"]["positive"]
    assert 0 < excess <= record["excess_share_bound"]["positive"]
