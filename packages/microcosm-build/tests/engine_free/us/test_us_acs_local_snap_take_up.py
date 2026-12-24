"""The ACS rows' SNAP take-up with the national state stage (microcosm#1712 part B)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime import acs_local_snap_take_up as snap_stage
from microcosm.build.us_runtime.acs_local_snap_take_up import (
    ACS_LOCAL_SNAP_DRAW_KEY,
    ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME,
    ACS_LOCAL_SNAP_TAKE_UP_ISSUE,
    ACS_LOCAL_SNAP_TAKE_UP_METHOD,
    _acs_draw_keys,
    acs_local_snap_take_up_assignment,
    with_acs_local_snap_take_up,
    with_recorded_acs_local_snap_take_up,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
)
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SNAP_FILL_ASSET_BAND_LABELS,
    SNAP_FILL_ASSET_ONLY_SHAPE,
    SNAP_FILL_INCOME_BAND_LABELS,
    SNAP_FILL_INCOME_COLUMNS,
    SNAP_FILL_JOINT_SHAPE,
    SnapFillAssetOnlyPropensity,
    SnapFillAssetPropensity,
    snap_fill_asset_propensity_from_record,
    us_snap_unit_fill_propensity,
)
from microcosm.build.us_runtime.take_up_engine_view import take_up_engine_view
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_local_gate_thresholds import (
    with_declared_thresholds,
)

#: The gate at the threshold its entry of us/checks.json declares, its only
#: source.
acs_local_snap_take_up_signal_gate = with_declared_thresholds(
    snap_stage.acs_local_snap_take_up_signal_gate, "us_local_snap_take_up_materialize"
)

SNAP = "takes_up_snap_if_eligible"
#: The stub engine's month shares ride the frame, so every view carries them.
SHARE = "stub_snap_month_share"
UNIT_TAG = spine_column("spm_unit")
STATES = (6, 36, 48)
ASSETS = ("bank_account_assets", "stock_assets", "bond_assets")
SOURCE = {"name": "us_snap_state_take_up.json", "sha256": "0" * 64}


def _frame(
    *, n_donor: int = 300, n_acs_households: int = 2400, seed: int = 3, offset: int = 0
) -> Frame:
    """Donor households of one person and one SPM unit; ACS housing units of
    two persons, about a third of them split into two SPM units.

    ``offset`` shifts every ACS id, as pool assembly's remap does when the
    donor changes; nothing else moves.
    """

    rng = np.random.default_rng(seed)
    donor_households = np.arange(1, n_donor + 1)
    acs_households = np.arange(n_donor + 1, n_donor + n_acs_households + 1) + offset
    split = rng.random(n_acs_households) < 0.35
    first_unit = (
        n_donor
        + 1
        + np.concatenate([[0], np.cumsum(np.where(split, 2, 1))[:-1]])
        + offset
    )
    unit_of_person = np.concatenate(
        [donor_households, np.column_stack([first_unit, first_unit + split]).ravel()]
    )
    person_household = np.concatenate([donor_households, np.repeat(acs_households, 2)])
    n = len(person_household)
    acs_person = np.arange(n) >= n_donor
    person_ids = np.arange(1, n + 1) + np.where(acs_person, offset, 0)
    person = pd.DataFrame(
        {
            "person_id": person_ids,
            "person_household_id": person_household,
            "person_spm_unit_id": unit_of_person,
            spine_column("person"): np.where(
                acs_person, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            "SPORDER": np.concatenate(
                [np.full(n_donor, np.nan), np.tile([1.0, 2.0], n_acs_households)]
            ),
        }
    )
    for column in ASSETS:
        person[column] = rng.choice([0.0, 100.0, 600.0, 2_000.0, 8_000.0, 4e4], n)
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity in ("person", "household", "spm_unit"):
            continue
        person[f"person_{entity}_id"] = person_ids
        tables[entity] = pd.DataFrame({f"{entity}_id": person_ids})
    units = pd.unique(unit_of_person)
    acs_unit = np.arange(len(units)) >= n_donor
    share = np.where(
        rng.random(len(units)) < 0.45, rng.integers(1, 13, len(units)) / 12.0, 0.0
    )
    reported = acs_unit & (rng.random(len(units)) < np.where(share > 0, 0.15, 0.03))
    tables["spm_unit"] = pd.DataFrame(
        {
            "spm_unit_id": units,
            UNIT_TAG: np.where(acs_unit, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE),
            # Donor rows carry the national's flags, ACS rows the engine-free
            # stage's first value.
            SNAP: np.where(
                acs_unit, rng.random(len(units)) < 0.8, rng.random(len(units)) < 0.6
            ),
            "receives_snap": reported,
            SHARE: share,
        }
    )
    households = np.concatenate([donor_households, acs_households])
    household_acs = np.arange(len(households)) >= n_donor
    tables["household"] = pd.DataFrame(
        {
            "household_id": households,
            spine_column("household"): np.where(
                household_acs, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            # Keyed on the housing unit's position, so an offset leaves it.
            "SERIALNO": pd.Series(
                [f"2024HU{i:07d}" for i in range(len(households))], dtype=object
            ).where(household_acs, np.nan),
            "state_fips": rng.choice(STATES, len(households)),
        }
    )
    weights = rng.uniform(0.5, 2.0, len(households))
    return Frame(
        tables, US_SCHEMA, {"household": Weights(weights, WeightKind.CALIBRATED)}
    )


def _with_tables(frame: Frame, **tables: pd.DataFrame) -> Frame:
    return Frame(
        {entity: tables.get(entity, frame.table(entity)) for entity in frame.entities},
        frame.schema,
        {"household": frame.weights_for("household")},
    )


def _unit_frame(frame: Frame) -> pd.DataFrame:
    """Each SPM unit's origin, state, month weight, anchor and flag."""

    unit = frame.table("spm_unit")
    person = frame.table("person")
    state = person["person_household_id"].map(
        frame.table("household").set_index("household_id")["state_fips"]
    )
    by_unit = state.groupby(person["person_spm_unit_id"].to_numpy()).first()
    share = unit[SHARE].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "state": [
                f"{int(code):02d}" for code in by_unit.reindex(unit["spm_unit_id"])
            ],
            "acs": unit[UNIT_TAG].eq(ACS_2024_1YR_SPINE).to_numpy(),
            "share": share,
            "month_weight": np.asarray(frame.resolve_weights("spm_unit").values)
            * share,
            "reported": unit["receives_snap"].astype(bool).to_numpy(),
            "flag": unit[SNAP].astype(bool).to_numpy(),
        }
    )


def _parts(frame: Frame) -> pd.DataFrame:
    """By state: the donor rows' take-up and domain, the ACS domain and its
    anchors."""

    units = _unit_frame(frame)
    domain = units["acs"] & (units["share"] > 0)
    return (
        pd.DataFrame(
            {
                "state": units["state"],
                "donor": units["month_weight"].where(
                    ~units["acs"] & units["flag"], 0.0
                ),
                "donor_domain": units["month_weight"].where(~units["acs"], 0.0),
                "domain": units["month_weight"].where(domain, 0.0),
                "anchored": units["month_weight"].where(
                    domain & units["reported"], 0.0
                ),
            }
        )
        .groupby("state")
        .sum()
    )


def _targets(frame: Frame, fill: float = 0.5, **counts: float) -> pd.DataFrame:
    """FNS counts at the donor part plus ACS anchors plus ``fill`` of the
    rest of the ACS domain, unless ``counts`` gives a state's (``s06=...``)."""

    parts = _parts(frame)
    target = (
        parts["donor"]
        + parts["anchored"]
        + fill * (parts["domain"] - parts["anchored"])
    )
    for key, value in counts.items():
        target[key.removeprefix("s")] = value
    return pd.DataFrame({"state_fips": target.index, "target": target.to_numpy()})


def _propensity() -> SnapFillAssetOnlyPropensity:
    """Asset-only factors, as a donor built before the joint table records."""
    n = len(SNAP_FILL_ASSET_BAND_LABELS)
    return SnapFillAssetOnlyPropensity(
        factors=tuple(float(value) for value in np.linspace(1.6, 0.4, n)),
        donor_households=(120,) * n,
        observed_receipt=(0.3,) * n,
        expected_receipt=(0.3,) * n,
        state_fips=(4, 8),
    )


def _by_unit_id(unit: pd.DataFrame, values) -> pd.Series:
    """``values`` of ``unit``'s rows by SPM-unit ID, in the reverse of their
    order: the step must place them by ID."""

    return pd.Series(
        np.asarray(values, dtype=float), index=unit["spm_unit_id"].to_numpy()
    ).iloc[::-1]


def _stub(frame: Frame, calls: list | None = None):
    """The step's engine callable over ``frame``: it builds the view of the
    persons it is handed, as the release tool does, and returns the view's
    stub month shares by SPM-unit ID. ``calls`` collects the views."""

    def share(mask: np.ndarray, columns) -> pd.Series:
        view = take_up_engine_view(frame, mask, columns, entity="spm_unit")
        if calls is not None:
            calls.append(view)
        unit = view.table("spm_unit")
        return _by_unit_id(unit, unit[SHARE])

    return share


def _joint_propensity() -> SnapFillAssetPropensity:
    """A joint income-by-asset table, read from the record a donor built with
    it stores. Each cell below 200% has its own receipt rate and factor, so a
    unit's income band moves it; the 200%+ band takes each asset band's lowest
    lower-income factor. The factors and the reference rate are the
    measurement's arithmetic on the cells, as the reader requires. Each income
    band's small-household receipt sums its cells, as the measurement's does;
    the reader checks only its household count."""

    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    # Income bands step by more than the asset bands span, so no two lower
    # cells share a rate. 100-130% is the lowest, so the top band, which takes
    # each asset band's lowest lower-income factor, matches that band.
    base = (0.41, 0.17, 0.29, 0.55)
    cells = tuple(
        fill._Receipt(100, 1_000.0, base[i] + 0.011 * a)
        for i in range(len(SNAP_FILL_INCOME_BAND_LABELS))
        for a in range(len(SNAP_FILL_ASSET_BAND_LABELS))
    )
    factors, rate = fill._factors_and_rate(cells, 30)
    assets = len(SNAP_FILL_ASSET_BAND_LABELS)
    small = tuple(
        fill._Receipt(
            600,
            6_000.0,
            sum(
                cell.weight * cell.rate for cell in cells[i * assets : (i + 1) * assets]
            )
            / 6_000.0,
        )
        for i in range(len(SNAP_FILL_INCOME_BAND_LABELS))
    )
    table = SnapFillAssetPropensity(
        factors=factors,
        cells=cells,
        small=small,
        large=(fill._Receipt(600, 6_000.0, 0.3),) * len(SNAP_FILL_INCOME_BAND_LABELS),
        state_fips=(4, 8),
        min_households=30,
        reference_rate=rate,
    )
    record = json.loads(json.dumps(table.record(), allow_nan=False))
    # The measurement's descriptions, which the reader keeps as the donor wrote
    # them.
    record.update(
        basis="invented joint factors for the ACS stage's tests",
        income="invented",
        weight="invented",
        receipt="invented",
    )
    return snap_fill_asset_propensity_from_record(record)


def _with_income(frame: Frame, *, seed: int = 11) -> Frame:
    """Every income input the joint table reads, on donor and ACS rows: adults
    of 40 with wages from none to $40,000, the first member the head."""

    rng = np.random.default_rng(seed)
    person = frame.table("person").copy()
    for column in (*SNAP_FILL_INCOME_COLUMNS, *SOCIAL_SECURITY_COMPONENTS):
        person[column] = 0.0
    person["employment_income_before_lsr"] = rng.choice(
        [0.0, 8_000.0, 15_000.0, 25_000.0, 40_000.0], len(person)
    )
    person["age"] = 40
    person["is_household_head"] = ~person["person_household_id"].duplicated()
    return _with_tables(frame, person=person)


def _assign(
    frame: Frame,
    *,
    seed: int = 5,
    targets=None,
    calls=None,
    share=None,
    propensity=None,
):
    return with_acs_local_snap_take_up(
        frame,
        seed=seed,
        state_targets=_targets(frame) if targets is None else targets,
        benefit_month_share=_stub(frame, calls) if share is None else share,
        fill_propensity=_propensity() if propensity is None else propensity,
        fill_propensity_source=SOURCE,
    )


def _fill_draws(frame: Frame, *, seed: int = 5, propensity=None) -> np.ndarray:
    """Each ACS unit's fill draw as the stage holds it against a rate: the
    stable draw on its key over its fill propensity, clipped to [0, 1]."""

    acs = frame.table("spm_unit")[UNIT_TAG].eq(ACS_2024_1YR_SPINE).to_numpy()
    draws = stable_identity_uniforms(
        pd.Series(_acs_draw_keys(frame, acs)).astype(str), seed=seed, salt=SNAP
    )
    factors = us_snap_unit_fill_propensity(
        frame, _propensity() if propensity is None else propensity
    )[acs]
    return np.clip(draws / factors, 0.0, 1.0)


def _full_rates(frame: Frame, targets: pd.DataFrame) -> pd.Series:
    """By state: the FNS count over the donor and ACS domain households,
    capped at 1."""

    parts = _parts(frame)
    counts = targets.set_index("state_fips")["target"]
    return (counts / (parts["donor_domain"] + parts["domain"])).clip(upper=1.0)


def _off_domain(
    frame: Frame, result: Frame, receipt: dict, *, seed: int = 5, propensity=None
):
    """The ACS non-reporters outside the domain: their flags, the flags their
    draws give at their state's full rate in the receipt, and their
    states."""

    after = _unit_frame(result)
    acs_units = after[after["acs"]].reset_index(drop=True)
    off = ((acs_units["share"] == 0) & ~acs_units["reported"]).to_numpy()
    rates = acs_units["state"].map(
        {row["state_fips"]: row["full_state_rate"] for row in receipt["states"]}
    )
    drawn = _fill_draws(frame, seed=seed, propensity=propensity) < rates.to_numpy(
        dtype=float
    )
    return (
        acs_units["flag"].to_numpy()[off],
        drawn[off],
        acs_units["state"].to_numpy()[off],
    )


def _state(receipt: dict, code: str) -> dict:
    (row,) = [row for row in receipt["states"] if row["state_fips"] == code]
    return row


@pytest.fixture(scope="module")
def assigned():
    frame = _frame()
    targets = _targets(frame)
    result, receipt = _assign(frame, targets=targets)
    return frame, targets, result, receipt


def test_acs_units_meet_their_state_residuals_and_donor_rows_are_kept(
    assigned,
) -> None:
    frame, targets, result, receipt = assigned
    before, after = _unit_frame(frame), _unit_frame(result)
    donor = ~before["acs"].to_numpy()
    assert np.array_equal(after["flag"][donor], before["flag"][donor])
    pd.testing.assert_frame_equal(
        result.table("spm_unit").drop(columns=SNAP),
        frame.table("spm_unit").drop(columns=SNAP),
    )
    for entity in ("person", "household", "tax_unit"):
        pd.testing.assert_frame_equal(result.table(entity), frame.table(entity))

    parts = _parts(frame)
    counts = targets.set_index("state_fips")["target"]
    domain = after["acs"] & (after["share"] > 0)
    for code in parts.index:
        row = _state(receipt, code)
        here = after["state"].eq(code)
        assigned_households = after["month_weight"][here & domain & after["flag"]].sum()
        residual = counts[code] - parts.loc[code, "donor"]
        assert row["fns_households"] == pytest.approx(counts[code])
        assert row["donor_take_up_households"] == pytest.approx(
            parts.loc[code, "donor"]
        )
        assert row["residual_target"] == pytest.approx(residual)
        assert row["assigned_households"] == pytest.approx(assigned_households)
        assert row["domain_households"] == pytest.approx(parts.loc[code, "domain"])
        assert row["residual_floored"] is False and row["saturated"] is False
        # Greedy calibration lands within one unit of the residual.
        largest = after["month_weight"][here & domain].max()
        assert abs(assigned_households - residual) <= largest
        assert row["filled_units"] == int(
            (here & domain & after["flag"] & ~after["reported"]).sum()
        )
    assert receipt["issue"] == ACS_LOCAL_SNAP_TAKE_UP_ISSUE
    assert receipt["method"] == ACS_LOCAL_SNAP_TAKE_UP_METHOD
    assert receipt["draw_key"] == ACS_LOCAL_SNAP_DRAW_KEY
    assert receipt["residual_floored_states"] == []
    assert receipt["fill_propensity"] == {
        "source": SOURCE,
        "shape": SNAP_FILL_ASSET_ONLY_SHAPE,
        "acs_income_nulls_read_as_engine_default": None,
        "record": _propensity().record(),
    }
    assert receipt["diagnostics"]["fill_propensity"] == _propensity().record()


def test_every_reporter_takes_up_inside_and_outside_the_domain(assigned) -> None:
    frame, _targets_, result, receipt = assigned
    after = _unit_frame(result)
    reporters = after["acs"] & after["reported"]
    assert reporters.any() and (reporters & (after["share"] == 0)).any()
    assert after["flag"][reporters].all()
    assert receipt["anchor"]["anchored_units"] == int(reporters.sum())


def test_the_receipt_records_the_move_from_the_engine_free_draw(assigned) -> None:
    frame, _targets_, result, receipt = assigned
    before, after = _unit_frame(frame), _unit_frame(result)
    acs = before["acs"].to_numpy()
    moved = receipt["engine_free_draw"]
    assert moved["acs_units_changed"] == int(
        (before["flag"] != after["flag"])[acs].sum()
    )
    assert moved["acs_units_changed"] > 0
    weights = np.asarray(frame.resolve_weights("spm_unit").values)[acs]
    assert moved["weighted_take_up_share_after"] == pytest.approx(
        weights[after["flag"][acs].to_numpy()].sum() / weights.sum()
    )
    # Finalize reports the share without a band (microcosm#1712 review).
    assert set(moved) == {
        "acs_units_changed",
        "weighted_take_up_share_before",
        "weighted_take_up_share_after",
    }


def test_units_outside_the_domain_draw_at_their_state_full_rate(assigned) -> None:
    """A unit outside the domain draws at its state's FNS count over the donor
    and ACS rows' domain households, as the national stage's off-domain units
    draw at their state's count over its eligibles; the residual sets the
    count among the units in the domain."""

    frame, targets, result, receipt = assigned
    parts = _parts(frame)
    expected = _full_rates(frame, targets)
    after = _unit_frame(result)
    for code in expected.index:
        row = _state(receipt, code)
        assert row["full_state_rate"] == pytest.approx(expected[code])
        assert 0 < row["full_state_rate"] < 1
        assert row["donor_domain_households"] == pytest.approx(
            parts.loc[code, "donor_domain"]
        )
        assert row["off_domain_units"] == int(
            (after["state"].eq(code) & after["acs"] & (after["share"] == 0)).sum()
        )
    assert receipt["national"]["donor_domain_households"] == pytest.approx(
        parts["donor_domain"].sum()
    )
    assert "full rate" in receipt["off_domain_rate_basis"]
    flags, drawn, _states = _off_domain(frame, result, receipt)
    assert 0 < flags.sum() < len(flags)
    assert np.array_equal(flags, drawn)
    # The receipt records the share those draws give the non-reporters
    # outside the domain, which their liquid-asset propensities move off
    # the full rate.
    weights = np.asarray(frame.resolve_weights("spm_unit").values)
    off = (after["acs"] & (after["share"] == 0) & ~after["reported"]).to_numpy()
    taking = after["flag"].to_numpy()
    for code in expected.index:
        here = off & after["state"].eq(code).to_numpy()
        assert _state(receipt, code)["off_domain_take_up_share"] == pytest.approx(
            weights[here & taking].sum() / weights[here].sum()
        )
    assert receipt["national"]["off_domain_take_up_share"] == pytest.approx(
        weights[off & taking].sum() / weights[off].sum()
    )
    assert "propensity" in receipt["off_domain_take_up_share_basis"]


def test_a_joint_donor_orders_acs_units_by_their_income_and_assets() -> None:
    """A donor built with the joint table orders each ACS unit by its own
    income ratio and its household's liquid assets. A frame without the
    income inputs is refused, not read as zero income."""

    frame = _with_income(_frame())
    joint = _joint_propensity()
    targets = _targets(frame)
    result, receipt = _assign(frame, targets=targets, propensity=joint)
    assert receipt["fill_propensity"] == {
        "source": SOURCE,
        "shape": SNAP_FILL_JOINT_SHAPE,
        "acs_income_nulls_read_as_engine_default": {},
        "record": joint.record(),
    }
    assert receipt["diagnostics"]["fill_propensity"] == joint.record()

    # Units of one asset band take different factors by income.
    acs = frame.table("spm_unit")[UNIT_TAG].eq(ACS_2024_1YR_SPINE).to_numpy()
    by_assets = pd.DataFrame(
        {
            "asset_factor": us_snap_unit_fill_propensity(frame, _propensity())[acs],
            "joint_factor": us_snap_unit_fill_propensity(frame, joint)[acs],
        }
    )
    assert (by_assets.groupby("asset_factor")["joint_factor"].nunique() > 1).all()

    flags, drawn, _states = _off_domain(frame, result, receipt, propensity=joint)
    assert 0 < flags.sum() < len(flags)
    assert np.array_equal(flags, drawn)

    with pytest.raises(ValueError, match="person inputs"):
        _assign(_frame(), propensity=joint)


def test_a_joint_donor_refuses_complex_acs_income_before_either_engine_pass() -> None:
    """A complex income value would lose its imaginary part as a float and
    read as a finite amount. It is refused with the income check, before
    either engine pass."""

    frame = _with_income(_frame())
    person = frame.table("person").copy()
    acs_person = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    rental = person["rental_income"].astype(np.complex128)
    rental.loc[acs_person[acs_person].index[0]] = complex(0.0, np.inf)
    person["rental_income"] = rental
    calls: list = []
    with pytest.raises(
        ValueError, match=r"\['rental_income'\] hold dates, durations, or"
    ):
        _assign(
            _with_tables(frame, person=person),
            propensity=_joint_propensity(),
            calls=calls,
        )
    assert calls == []


def test_a_joint_donor_reads_only_reviewed_acs_income_nulls_as_zero() -> None:
    """An ACS person's null income input reads as zero only where the build's
    reviewed-null register gives that column the engine default of zero, as
    the released file holds it. Any other null is refused. Nulls on donor rows
    don't count."""

    frame = _with_income(_frame())
    person = frame.table("person").copy()
    acs_person = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    earner = acs_person & person["employment_income_before_lsr"].gt(0)
    holes = earner[earner].index[:3]
    person.loc[holes, "employment_income_before_lsr"] = np.nan
    person.loc[acs_person[acs_person].index[:2], "s_corp_income"] = np.nan
    person.loc[acs_person[~acs_person].index[:4], "rental_income"] = np.nan
    with_nulls = _with_tables(frame, person=person)
    joint = _joint_propensity()

    unreviewed = (
        r"False for is_household_head\): "
        r"\{'employment_income_before_lsr': 3, 's_corp_income': 2\}"
    )
    calls: list = []
    with pytest.raises(ValueError, match=unreviewed):
        _assign(with_nulls, propensity=joint, calls=calls)
    # Refused before either engine pass: neither the donor's nor the ACS rows'.
    assert calls == []

    reviewed = ["employment_income_before_lsr", "s_corp_income"]
    targets = _targets(frame)
    result, receipt = with_acs_local_snap_take_up(
        with_nulls,
        seed=5,
        state_targets=targets,
        benefit_month_share=_stub(frame),
        fill_propensity=joint,
        fill_propensity_source=SOURCE,
        reviewed_income_nulls=reviewed,
    )
    assert receipt["fill_propensity"]["acs_income_nulls_read_as_engine_default"] == {
        "employment_income_before_lsr": 3,
        "s_corp_income": 2,
    }
    # Read as zero: the same assignment as the frame with zeros there.
    zeroed = person.copy()
    zeroed.loc[holes, "employment_income_before_lsr"] = 0.0
    zeroed.loc[acs_person[acs_person].index[:2], "s_corp_income"] = 0.0
    expected, _ = with_acs_local_snap_take_up(
        _with_tables(frame, person=zeroed),
        seed=5,
        state_targets=targets,
        benefit_month_share=_stub(_with_tables(frame, person=zeroed)),
        fill_propensity=joint,
        fill_propensity_source=SOURCE,
        reviewed_income_nulls=reviewed,
    )
    assert np.array_equal(
        result.table("spm_unit")[SNAP].to_numpy(),
        expected.table("spm_unit")[SNAP].to_numpy(),
    )

    # The head flag picks the reference person: a null one is read as False
    # and needs the register's False default behind it too.
    headless = person.copy()
    headless["is_household_head"] = headless["is_household_head"].astype(object)
    headless.loc[acs_person[acs_person].index[0], "is_household_head"] = None
    with pytest.raises(
        ValueError, match=r"False for is_household_head\): \{'is_household_head': 1"
    ):
        with_acs_local_snap_take_up(
            _with_tables(frame, person=headless),
            seed=5,
            state_targets=targets,
            benefit_month_share=_stub(_with_tables(frame, person=headless)),
            fill_propensity=joint,
            fill_propensity_source=SOURCE,
            reviewed_income_nulls=reviewed,
        )

    # An asset-only donor reads no income, so it records nothing and refuses
    # nothing.
    _result, asset_only = _assign(with_nulls)
    assert (
        asset_only["fill_propensity"]["acs_income_nulls_read_as_engine_default"] is None
    )


def test_a_joint_donors_reviewed_nulls_read_as_the_default_in_the_factors() -> None:
    """Checked on the factors, where a wrong reading would cross a band edge:
    a null wage in a unit just under 130% of poverty, and a null head flag in
    a unit whose reference person sets its threshold."""

    from microcosm.build.us_runtime import snap_fill_asset_propensity as fill

    frame = _with_income(_frame())
    person = frame.table("person").copy()
    person["is_household_head"] = person["is_household_head"].astype(object)
    acs = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    groups = person.loc[acs].groupby("person_spm_unit_id").groups
    (unit_1, (a, b)), (unit_2, (c, d)) = [
        (unit, list(index)) for unit, index in groups.items() if len(index) == 2
    ][:2]
    young = fill._POVERTY_THRESHOLDS_2024[1, 0]
    older = fill._POVERTY_THRESHOLDS_2024[10, 0]
    assert older < young
    # Unit 1: adults of 40, just under 130% with b's wage at zero.
    person.loc[[a, b], "employment_income_before_lsr"] = [1.3 * young - 0.5, np.nan]
    # Unit 2: c (40) comes first and d (70) holds the head flag. With d as the
    # reference person the older threshold puts the unit over 100%; with no
    # head, c is the reference person and the unit is under 100%.
    person.loc[[c, d], "age"] = [40, 70]
    person.loc[[c, d], "employment_income_before_lsr"] = [(young + older) / 2, 0.0]
    person.loc[c, "is_household_head"] = False
    person.loc[d, "is_household_head"] = None

    def factors(cells: dict | None = None) -> np.ndarray:
        edited = person.copy()
        for (row, column), value in (cells or {}).items():
            edited.loc[row, column] = value
        return fill.us_snap_unit_fill_propensity(
            _with_tables(frame, person=edited), joint
        )

    joint = _joint_propensity()
    units = frame.table("spm_unit")["spm_unit_id"].tolist()
    i_1, i_2 = units.index(unit_1), units.index(unit_2)
    as_nulls = factors()
    as_default = factors(
        {(b, "employment_income_before_lsr"): 0.0, (d, "is_household_head"): False}
    )
    assert np.array_equal(as_nulls, as_default)
    # A dollar for the null wage, or a head for the null flag, moves the factor.
    a_dollar = factors(
        {(b, "employment_income_before_lsr"): 1.0, (d, "is_household_head"): False}
    )
    a_head = factors(
        {(b, "employment_income_before_lsr"): 0.0, (d, "is_household_head"): True}
    )
    assert a_dollar[i_1] != as_default[i_1]
    assert a_head[i_2] != as_default[i_2]

    # The stage reads them so and records them, by column.
    targets = _targets(frame)
    reviewed = ["employment_income_before_lsr", "is_household_head"]
    result, receipt = with_acs_local_snap_take_up(
        _with_tables(frame, person=person),
        seed=5,
        state_targets=targets,
        benefit_month_share=_stub(_with_tables(frame, person=person)),
        fill_propensity=joint,
        fill_propensity_source=SOURCE,
        reviewed_income_nulls=reviewed,
    )
    assert receipt["fill_propensity"]["acs_income_nulls_read_as_engine_default"] == {
        "employment_income_before_lsr": 1,
        "is_household_head": 1,
    }
    defaulted = person.copy()
    defaulted.loc[b, "employment_income_before_lsr"] = 0.0
    defaulted.loc[d, "is_household_head"] = False
    expected, _ = with_acs_local_snap_take_up(
        _with_tables(frame, person=defaulted),
        seed=5,
        state_targets=targets,
        benefit_month_share=_stub(_with_tables(frame, person=defaulted)),
        fill_propensity=joint,
        fill_propensity_source=SOURCE,
        reviewed_income_nulls=reviewed,
    )
    assert np.array_equal(
        result.table("spm_unit")[SNAP].to_numpy(),
        expected.table("spm_unit")[SNAP].to_numpy(),
    )


def test_a_joint_donor_reads_a_null_head_flag_in_a_nullable_integer_column() -> None:
    """ACS head flags held as nullable integers, with a reviewed null: the
    stage reads the null as False, as with plain Booleans, rather than
    failing on a fill with False."""

    frame = _with_income(_frame())
    person = frame.table("person").copy()
    acs = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    row = acs[acs].index[0]
    flags = person["is_household_head"].astype(bool)
    flags.loc[row] = False
    as_integers = flags.astype("Int64")
    as_integers.loc[row] = pd.NA
    targets = _targets(frame)

    def assigned(heads: pd.Series) -> tuple[np.ndarray, dict]:
        result, receipt = with_acs_local_snap_take_up(
            _with_tables(frame, person=person.assign(is_household_head=heads)),
            seed=5,
            state_targets=targets,
            benefit_month_share=_stub(
                _with_tables(frame, person=person.assign(is_household_head=heads))
            ),
            fill_propensity=_joint_propensity(),
            fill_propensity_source=SOURCE,
            reviewed_income_nulls=["is_household_head"],
        )
        return result.table("spm_unit")[SNAP].to_numpy(), receipt

    draws, receipt = assigned(as_integers)
    assert receipt["fill_propensity"]["acs_income_nulls_read_as_engine_default"] == {
        "is_household_head": 1
    }
    assert np.array_equal(draws, assigned(flags)[0])


def test_anchors_above_the_residual_still_take_up_and_nothing_else_does() -> None:
    frame = _frame()
    parts = _parts(frame)
    count = parts.loc["06", "donor"] + 0.5 * parts.loc["06", "anchored"]
    result, receipt = _assign(frame, targets=_targets(frame, s06=count))
    after = _unit_frame(result)
    here = after["state"].eq("06") & after["acs"] & (after["share"] > 0)
    assert after["flag"][here & after["reported"]].all()
    assert not after["flag"][here & ~after["reported"]].any()
    row = _state(receipt, "06")
    assert row["residual_target"] < row["anchored_domain_households"]
    assert row["assigned_households"] == pytest.approx(
        row["anchored_domain_households"]
    )
    assert acs_local_snap_take_up_signal_gate(result, receipt=receipt).passed


def test_a_state_the_donor_rows_already_meet_gets_a_residual_of_zero() -> None:
    frame = _frame()
    parts = _parts(frame)
    result, receipt = _assign(
        frame, targets=_targets(frame, s36=0.8 * parts.loc["36", "donor"])
    )
    row = _state(receipt, "36")
    assert row["residual_target"] == 0.0 and row["residual_floored"] is True
    assert receipt["residual_floored_states"] == ["36"]
    after = _unit_frame(result)
    here = after["state"].eq("36") & after["acs"] & (after["share"] > 0)
    assert not after["flag"][here & ~after["reported"]].any()
    # Outside the domain the units draw at the state's full rate, not at the
    # residual's 0, so a reform that widens eligibility finds takers here.
    assert row["full_state_rate"] > 0
    flags, drawn, states = _off_domain(frame, result, receipt)
    in_36 = states == "36"
    assert flags[in_36].any()
    assert np.array_equal(flags[in_36], drawn[in_36])
    assert acs_local_snap_take_up_signal_gate(result, receipt=receipt).passed


def test_a_count_above_the_acs_domain_saturates_the_state() -> None:
    frame = _frame()
    parts = _parts(frame)
    count = parts.loc["48", "donor"] + 2.0 * parts.loc["48", "domain"]
    result, receipt = _assign(frame, targets=_targets(frame, s48=count))
    after = _unit_frame(result)
    here = after["state"].eq("48") & after["acs"] & (after["share"] > 0)
    assert after["flag"][here].all()
    assert _state(receipt, "48")["saturated"] is True
    assert "48" in receipt["saturated_states"]
    assert acs_local_snap_take_up_signal_gate(result, receipt=receipt).passed


def test_a_saturated_state_draws_off_domain_units_at_its_full_rate() -> None:
    """The residual exceeds the ACS domain, so every unit in it takes up;
    the count is below the donor and ACS domains together, so the units
    outside the domain draw at that full rate, not at the residual's 1."""

    frame = _frame(n_donor=3000, n_acs_households=600)
    parts = _parts(frame)
    count = parts.loc["48", "donor"] + 1.5 * parts.loc["48", "domain"]
    result, receipt = _assign(frame, targets=_targets(frame, s48=count))
    row = _state(receipt, "48")
    assert row["saturated"] is True
    assert 0 < row["full_state_rate"] < 1
    after = _unit_frame(result)
    here = after["state"].eq("48") & after["acs"] & (after["share"] > 0)
    assert after["flag"][here].all()
    flags, drawn, states = _off_domain(frame, result, receipt)
    in_48 = states == "48"
    assert flags[in_48].any() and not flags[in_48].all()
    assert np.array_equal(flags[in_48], drawn[in_48])
    assert acs_local_snap_take_up_signal_gate(result, receipt=receipt).passed


@pytest.mark.parametrize("count", [0.0, 500.0])
def test_a_state_with_no_units_in_the_domain_gets_a_full_rate_of_zero(count) -> None:
    """With no donor or ACS unit of a state in the domain, its full rate is
    0, set without dividing, whatever its count, and the gate's
    recomputation agrees: its non-reporters outside the domain stay out. A
    positive count then fails the run through the state stage alone."""

    frame = _frame(n_donor=60, n_acs_households=400)
    unit = frame.table("spm_unit").copy()
    unit.loc[_unit_frame(frame)["state"].eq("06").to_numpy(), SHARE] = 0.0
    frame = _with_tables(frame, spm_unit=unit)
    result, receipt = _assign(frame, targets=_targets(frame, s06=count))
    row = _state(receipt, "06")
    assert row["domain_units"] == 0
    assert row["domain_households"] == 0.0 == row["donor_domain_households"]
    assert row["full_state_rate"] == 0.0
    assert row["off_domain_take_up_share"] == 0.0
    flags, _drawn, states = _off_domain(frame, result, receipt)
    assert (states == "06").any() and not flags[states == "06"].any()
    gate = acs_local_snap_take_up_signal_gate(result, receipt=receipt)
    assert not any("full_state_rate" in line for line in gate.failures)
    assert gate.passed is (count == 0.0)
    if count:
        assert all(line.startswith("state stage: ") for line in gate.failures)


def test_engine_prepass_reads_donor_then_acs_households() -> None:
    frame = _frame(n_donor=40, n_acs_households=200)
    calls: list[Frame] = []
    _assign(frame, calls=calls)
    donor_view, acs_view = calls
    for view, spine in (
        (donor_view, ASEC_PUF_DONOR_SPINE),
        (acs_view, ACS_2024_1YR_SPINE),
    ):
        person = view.table("person")
        assert person[spine_column("person")].eq(spine).all()
        assert view.table("spm_unit")[UNIT_TAG].eq(spine).all()
        whole = frame.table("person")["person_household_id"].isin(
            person["person_household_id"]
        )
        assert int(whole.sum()) == len(person)
    acs_units = frame.table("spm_unit")[UNIT_TAG].eq(ACS_2024_1YR_SPINE)
    assert np.array_equal(
        acs_view.table("spm_unit")["spm_unit_id"].to_numpy(),
        frame.table("spm_unit").loc[acs_units, "spm_unit_id"].to_numpy(),
    )


def test_the_step_hands_its_engine_callable_a_mask_and_builds_no_view_first(
    monkeypatch,
) -> None:
    """Tracker task 3.1 · 5: the step hands its engine callable a boolean
    mask over the frame's persons, the donor households' and then the ACS
    households', and no column to set, not a frame. It selects the ACS rows
    for the state assignment only once the ACS run has returned, so it holds
    no copy of any rows while either run computes."""

    frame = _frame(n_donor=40, n_acs_households=200)
    person, unit = frame.table("person"), frame.table("spm_unit")
    events: list = []
    own_select = Frame.select

    def recorded_select(self, *args, **options):
        events.append("select")
        return own_select(self, *args, **options)

    def share(mask: np.ndarray, columns) -> pd.Series:
        events.append((mask.copy(), dict(columns)))
        units = unit[unit["spm_unit_id"].isin(person.loc[mask, "person_spm_unit_id"])]
        return _by_unit_id(units, units[SHARE])

    monkeypatch.setattr(Frame, "select", recorded_select)
    result, receipt = _assign(frame, share=share)
    monkeypatch.undo()

    (donor_mask, donor_columns), (acs_mask, acs_columns), *after = events
    acs = person[spine_column("person")].eq(ACS_2024_1YR_SPINE).to_numpy()
    assert donor_mask.dtype == acs_mask.dtype == np.bool_
    np.testing.assert_array_equal(donor_mask, ~acs)
    np.testing.assert_array_equal(acs_mask, acs)
    assert donor_columns == acs_columns == {}
    assert after == ["select"]
    expected, expected_receipt = _assign(frame)
    assert receipt == expected_receipt
    pd.testing.assert_frame_equal(result.table("spm_unit"), expected.table("spm_unit"))


def test_two_spm_units_in_one_housing_unit_draw_and_count_apart() -> None:
    """microcosm#1061: each SPM unit of a housing unit keys its own draw on
    the housing unit and its lowest SPORDER, and takes the household's
    liquid-asset band."""

    frame = _frame(n_donor=20, n_acs_households=60)
    person = frame.table("person")
    household = frame.table("household").set_index("household_id")
    acs = frame.table("spm_unit")[UNIT_TAG].eq(ACS_2024_1YR_SPINE).to_numpy()
    keys = pd.Series(
        _acs_draw_keys(frame, acs),
        index=frame.table("spm_unit").loc[acs, "spm_unit_id"].to_numpy(),
    )
    units_per_household = person.groupby("person_household_id")[
        "person_spm_unit_id"
    ].nunique()
    split = units_per_household[units_per_household == 2].index
    assert len(split) > 0
    factors = pd.Series(
        us_snap_unit_fill_propensity(frame, _propensity()),
        index=frame.table("spm_unit")["spm_unit_id"].to_numpy(),
    )
    liquid = (
        person[list(ASSETS)].sum(axis=1).groupby(person["person_household_id"]).sum()
    )
    for household_id in split:
        members = person[person["person_household_id"] == household_id]
        serial = household.loc[household_id, "SERIALNO"]
        first, second = members["person_spm_unit_id"].to_numpy()
        assert keys[first] == f"{ACS_2024_1YR_SPINE}:{serial}:1"
        assert keys[second] == f"{ACS_2024_1YR_SPINE}:{serial}:2"
        expected = _propensity().factor_for(np.asarray([liquid[household_id]]))[0]
        assert factors[first] == factors[second] == expected
    assert keys.is_unique

    # Splitting a unit's month share between the two units of a housing unit
    # moves the domain households by exactly their month weights.
    result, receipt = _assign(frame)
    after = _unit_frame(result)
    domain = after["acs"] & (after["share"] > 0)
    for row in receipt["states"]:
        here = after["state"].eq(row["state_fips"])
        assert row["domain_units"] == int((here & domain).sum())
        assert row["domain_households"] == pytest.approx(
            after["month_weight"][here & domain].sum()
        )


def test_draws_do_not_move_with_the_pool_ids() -> None:
    """Pool assembly offsets ACS ids by the donor's; the draw keys do not
    read ids, so the assignment stays on the same housing units."""

    base, shifted = _frame(), _frame(offset=10_000)
    first, _receipt = _assign(base, targets=_targets(base))
    second, _receipt = _assign(shifted, targets=_targets(base))
    assert not np.array_equal(
        base.table("spm_unit")["spm_unit_id"], shifted.table("spm_unit")["spm_unit_id"]
    )
    assert np.array_equal(
        _unit_frame(first)["flag"].to_numpy(), _unit_frame(second)["flag"].to_numpy()
    )


def test_assignment_is_deterministic_in_the_seed() -> None:
    frame = _frame()
    targets = _targets(frame)
    one, receipt = _assign(frame, seed=5, targets=targets)
    again, receipt_again = _assign(frame, seed=5, targets=targets)
    other, receipt_other = _assign(frame, seed=6, targets=targets)
    assert receipt["assigned_sha256"] == receipt_again["assigned_sha256"]
    assert receipt["assigned_sha256"] != receipt_other["assigned_sha256"]
    assert not np.array_equal(
        _unit_frame(one)["flag"].to_numpy(), _unit_frame(other)["flag"].to_numpy()
    )


@pytest.mark.parametrize(
    ("targets", "match"),
    [
        (pd.DataFrame({"state_fips": [], "target": []}), "empty table"),
        (pd.DataFrame({"state": ["06"], "target": [1.0]}), "missing"),
        (pd.DataFrame({"state_fips": ["06", "6"], "target": [1.0, 2.0]}), "repeat"),
        (pd.DataFrame({"state_fips": ["06"], "target": [-1.0]}), "finite and >= 0"),
    ],
)
def test_refuses_malformed_targets(targets, match) -> None:
    with pytest.raises(ValueError, match=match):
        _assign(_frame(n_donor=10, n_acs_households=40), targets=targets)


def test_refuses_a_state_without_a_count_through_the_state_gate() -> None:
    frame = _frame(n_donor=20, n_acs_households=200)
    targets = _targets(frame)
    result, receipt = _assign(frame, targets=targets[targets["state_fips"] != "48"])
    gate = acs_local_snap_take_up_signal_gate(result, receipt=receipt)
    assert not gate.passed
    assert any(
        "without FNS household caseload targets" in line for line in gate.failures
    )


def test_refuses_missing_flags_and_mixed_or_unkeyed_acs_rows() -> None:
    frame = _frame(n_donor=10, n_acs_households=40)
    unit = frame.table("spm_unit").copy()
    unit[SNAP] = pd.Series(unit[SNAP], dtype=object).where(unit.index != 0, None)
    with pytest.raises(ValueError, match="missing"):
        _assign(_with_tables(frame, spm_unit=unit))

    person = frame.table("person").copy()
    acs_person = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    person.loc[acs_person.idxmax(), spine_column("person")] = ASEC_PUF_DONOR_SPINE
    with pytest.raises(ValueError, match="whole ACS SPM units and households"):
        _assign(_with_tables(frame, person=person))

    person = frame.table("person").copy()
    person.loc[acs_person.idxmax(), "SPORDER"] = np.nan
    with pytest.raises(ValueError, match="SPORDER"):
        _assign(_with_tables(frame, person=person))


@pytest.mark.parametrize(
    ("values", "match"),
    [
        (lambda ids: pd.Series(0.0, index=ids[1:]), r"month shares: \d+ value\(s\)"),
        (lambda ids: pd.Series(0.0, index=ids + 10**9), "month shares: .* missing"),
        (lambda ids: np.zeros(len(ids)), "month shares: a pandas Series indexed by ID"),
        (lambda ids: pd.Series(1.5, index=ids), r"outside \[0, 1\]"),
        (lambda ids: pd.Series(np.nan, index=ids), r"outside \[0, 1\]"),
    ],
)
def test_refuses_misaligned_or_impossible_month_shares(values, match) -> None:
    frame = _frame(n_donor=10, n_acs_households=40)

    person = frame.table("person")

    def share(mask: np.ndarray, _columns) -> pd.Series:
        return values(person.loc[mask, "person_spm_unit_id"].unique())

    with pytest.raises(ValueError, match=match):
        _assign(frame, share=share)


def test_recorded_assignment_reapplies_over_the_engine_free_draw(assigned) -> None:
    frame, _targets_, result, receipt = assigned
    recorded = acs_local_snap_take_up_assignment(result)
    acs = frame.table("spm_unit")[UNIT_TAG].eq(ACS_2024_1YR_SPINE).to_numpy()
    assert np.array_equal(
        recorded["spm_unit_id"], frame.table("spm_unit").loc[acs, "spm_unit_id"]
    )
    applied = with_recorded_acs_local_snap_take_up(
        frame, recorded, assigned_sha256=receipt["assigned_sha256"]
    )
    assert np.array_equal(_unit_frame(applied)["flag"], _unit_frame(result)["flag"])

    changed = recorded.copy()
    changed.loc[0, SNAP] = not bool(changed.loc[0, SNAP])
    with pytest.raises(ValueError, match="digest"):
        with_recorded_acs_local_snap_take_up(
            frame, changed, assigned_sha256=receipt["assigned_sha256"]
        )
    with pytest.raises(ValueError, match="in order"):
        with_recorded_acs_local_snap_take_up(
            frame, recorded.iloc[1:], assigned_sha256=receipt["assigned_sha256"]
        )


def test_gate_passes_on_the_assigned_frame(assigned) -> None:
    _frame_, _targets_, result, receipt = assigned
    gate = acs_local_snap_take_up_signal_gate(result, receipt=receipt)
    assert gate.name == ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME
    assert gate.passed, gate.failures
    assert gate.details["state_gate"]["passed"] is True
    assert gate.details["reporters_not_taking_up"] == 0


def test_gate_fails_on_the_engine_free_draw_or_a_dropped_reporter(assigned) -> None:
    frame, _targets_, result, receipt = assigned
    assert not acs_local_snap_take_up_signal_gate(frame, receipt=receipt).passed

    unit = result.table("spm_unit").copy()
    reporter = (unit[UNIT_TAG].eq(ACS_2024_1YR_SPINE) & unit["receives_snap"]).idxmax()
    unit.loc[reporter, SNAP] = False
    gate = acs_local_snap_take_up_signal_gate(
        _with_tables(result, spm_unit=unit), receipt=receipt
    )
    assert not gate.passed
    assert any("report SNAP receipt" in line for line in gate.failures)


@pytest.mark.parametrize(
    "edit", ["absent", "method", "residual", "floored", "full_rate", "count"]
)
def test_gate_fails_without_a_current_receipt(assigned, edit) -> None:
    _frame_, _targets_, result, receipt = assigned
    changed = copy.deepcopy(receipt)
    if edit == "absent":
        changed = None
    elif edit == "method":
        changed["method"] = "engine_free_national_rate"
    elif edit == "residual":
        changed["states"][0]["residual_target"] += 10.0
    elif edit == "floored":
        changed["states"][0]["residual_floored"] = True
    elif edit == "full_rate":
        changed["states"][0]["full_state_rate"] *= 0.5
    else:
        changed["diagnostics"]["states"][0]["caseload_weight"] += 1e6
    assert not acs_local_snap_take_up_signal_gate(result, receipt=changed).passed
