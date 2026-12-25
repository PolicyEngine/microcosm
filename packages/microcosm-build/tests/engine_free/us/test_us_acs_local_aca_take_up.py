"""ACS-row ACA take-up and plan ratio for the retained ACS local lane
(microcosm#1720), with stubbed engine pre-pass values.

The step hands its engine callable a person mask and the tax-unit columns to
set, and places the table it returns by tax-unit ID (tracker task 3.1 · 4).
The stub builds its view from the frame, the mask and the columns as the
release tool does, and returns its rows in reverse tax-unit order.
"""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime as us_runtime
from microcosm.build.source_runtime import run_source_stage
from microcosm.build.us_runtime import acs_local_aca_take_up as aca_stage
from microcosm.build.us_runtime.aca_take_up import (
    classify_aca_fpl_band,
    load_cms_aca_oep_2024_unsubsidized_state_targets,
    us_aca_full_price_stayers,
)
from microcosm.build.us_runtime.acs_local_aca_take_up import (
    ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS,
    ACS_LOCAL_ACA_STAGE,
    ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
    ACS_LOCAL_ACA_TAKE_UP_GATE_NAME,
    ACS_LOCAL_ACA_TAKE_UP_ISSUE,
    acs_local_aca_take_up_assignment,
    acs_local_aca_take_up_reads,
    with_acs_local_aca_take_up,
    with_recorded_acs_local_aca_take_up,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.take_up_engine_view import take_up_engine_view
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.frame_contents import (
    frame_columns_in_other_memory,
    frame_contents_sha256,
    with_platform_independent_floats,
    with_receipts,
)
from test_support.microcosm_build.us_local_gate_thresholds import (
    with_declared_thresholds,
)

#: The gate at the tolerances the ACA take-up entry of us/checks.json
#: declares, their only source.
acs_local_aca_take_up_signal_gate = with_declared_thresholds(
    aca_stage.acs_local_aca_take_up_signal_gate, "us_local_aca_take_up_materialize"
)

TAKE_UP = "takes_up_aca_if_eligible"
RATIO = "selected_marketplace_plan_benchmark_ratio"
CMS = "cms_aca_aptc_recipients_by_state"
BRONZE = "cms_aca_bronze_aptc_consumers_by_state"
COVERAGE = "has_marketplace_health_coverage_at_interview"
#: The manifest stage's anchor column; staging writes none today.
ANCHOR = "reported_has_subsidized_marketplace_health_coverage_at_interview"
#: From policyengine-us 2.180.7 (microcosm#1985) the stage also assigns
#: unsubsidized Marketplace take-up, on its own anchor and count, and derives
#: the Option E1 price-response inputs.
UNSUBSIDIZED = "takes_up_unsubsidized_aca_marketplace"
UNSUBSIDIZED_ANCHOR = (
    "reported_has_unsubsidized_marketplace_health_coverage_at_interview"
)
UNSUBSIDIZED_TABLE = "cms_aca_unsubsidized_consumers_by_state"
DRAW, P_REF, S_REF, F_REF = ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS
#: The engine defaults: no draw, so the stored flag stands.
STATIC = {DRAW: -1.0, P_REF: 1.0, S_REF: 0.0, F_REF: 0.0}
STATES = (6, 36, 48)
#: Stub engine values ride the tax-unit table, so the pre-pass view carries
#: them: eligibility, the credit before the filing gate, the SLCSP, the
#: reported premium, the ACA MAGI as a fraction of the poverty line and
#: whether the unit has Marketplace enrollees.
STUB = (
    "stub_eligible",
    "stub_credit",
    "stub_slcsp",
    "stub_premium",
    "stub_magi",
    "stub_enrollee",
)


def _frame(*, n_donor: int = 300, n_acs: int = 1500, seed: int = 3) -> Frame:
    """Donor persons alone in their units; ACS households of two persons.

    Even ACS households file one return for both persons and odd ones two,
    so a unit's draw key is its lowest ``SPORDER``. Donor units store the
    seven ACA inputs, as a national release on policyengine-us 2.180.7 does
    (take-up True for every unsubsidized buyer); ACS units carry them
    missing.
    """

    rng = np.random.default_rng(seed)
    donor_households = np.arange(1, n_donor + 1)
    acs_households = np.arange(n_donor + 1, n_donor + n_acs + 1)
    households = np.concatenate([donor_households, acs_households])
    person_household = np.concatenate([donor_households, np.repeat(acs_households, 2)])
    n = len(person_household)
    acs = np.arange(n) >= n_donor
    unit_of = np.empty(n, dtype=np.int64)
    unit_of[:n_donor] = np.arange(1, n_donor + 1)
    sporder = np.full(n, np.nan)
    next_id = n_donor + 1
    for k, household in enumerate(acs_households):
        first, second = n_donor + 2 * k, n_donor + 2 * k + 1
        sporder[first], sporder[second] = 1.0, 2.0
        unit_of[first] = next_id
        unit_of[second] = next_id if household % 2 == 0 else next_id + 1
        next_id += 1 if household % 2 == 0 else 2
    ids = np.arange(1, n + 1)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": person_household,
            "person_tax_unit_id": unit_of,
            spine_column("person"): np.where(
                acs, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            "SPORDER": sporder,
            COVERAGE: rng.random(n) < 0.05,
        }
    )
    tables = {"person": person}
    for entity in ("spm_unit", "family", "marital_unit"):
        person[f"person_{entity}_id"] = ids
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    unit_ids = np.arange(1, next_id)
    units = len(unit_ids)
    donor_unit = unit_ids <= n_donor
    eligible = rng.random(units) < 0.4
    stored = eligible & (rng.random(units) < 0.5)
    tables["tax_unit"] = pd.DataFrame(
        {
            "tax_unit_id": unit_ids,
            spine_column("tax_unit"): np.where(
                donor_unit, ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE
            ),
            "stub_eligible": eligible,
            "stub_credit": np.where(eligible, rng.uniform(500, 8_000, units), 0.0),
            "stub_slcsp": rng.uniform(5_000, 12_000, units),
            "stub_premium": rng.uniform(0, 6_000, units),
            "stub_magi": rng.uniform(0.8, 6.0, units),
            TAKE_UP: pd.Series(stored, dtype=object).where(donor_unit, np.nan),
            RATIO: pd.Series(np.where(stored, rng.uniform(0.6, 1.3, units), 1.0)).where(
                donor_unit, np.nan
            ),
        }
    )
    household_acs = households > n_donor
    tables["household"] = pd.DataFrame(
        {
            "household_id": households,
            spine_column("household"): np.where(
                household_acs, ACS_2024_1YR_SPINE, ASEC_PUF_DONOR_SPINE
            ),
            "SERIALNO": pd.Series(
                [f"2024HU{i:07d}" for i in households], dtype=object
            ).where(household_acs, np.nan),
            "state_fips": rng.choice(STATES, len(households)),
        }
    )
    weights = rng.uniform(0.5, 2.0, len(households))
    # Drawn last, so every earlier value is the same as before them.
    units_table = tables["tax_unit"]
    enrollee = rng.random(units) < 0.5
    bought = ~eligible & enrollee & (rng.random(units) < 0.4)
    units_table["stub_enrollee"] = enrollee
    units_table[UNSUBSIDIZED] = pd.Series(bought, dtype=object).where(
        donor_unit, np.nan
    )
    units_table[TAKE_UP] = pd.Series(stored | bought, dtype=object).where(
        donor_unit, np.nan
    )
    for column, values in (
        (DRAW, rng.uniform(0.0, 1.0, units)),
        (P_REF, rng.uniform(0.0, 1.0, units)),
        (S_REF, rng.uniform(0.0, 0.2, units)),
        (F_REF, rng.uniform(0.0, 1.0, units)),
    ):
        units_table[column] = pd.Series(values).where(donor_unit, np.nan)
    return Frame(
        tables, US_SCHEMA, {"household": Weights(weights, WeightKind.CALIBRATED)}
    )


def _with_tax_unit(frame: Frame, tax_unit: pd.DataFrame) -> Frame:
    return Frame(
        {
            entity: tax_unit if entity == "tax_unit" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )


def _unit_values(frame: Frame, *, person_counts: bool = True):
    """The fiscal lane's tax-unit table, computed from the stub columns.

    The credit is the credit before the filing gate, as the fiscal lane
    reads it (microcosm#1905), so the take-up flag does not change it. The
    unsubsidized pool is the units with Marketplace enrollees and no credit.
    """

    units = frame.table("tax_unit")
    person = frame.table("person")
    household = frame.table("household").set_index("household_id")
    weight = pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=np.float64),
        index=household.index,
    )
    members = person.groupby("person_tax_unit_id")
    home = members["person_household_id"].first().reindex(units["tax_unit_id"])
    size = members.size().reindex(units["tax_unit_id"]).to_numpy()
    household_weight = weight.reindex(home.to_numpy()).to_numpy()
    eligible = units["stub_eligible"].to_numpy(dtype=bool)
    credit = np.where(eligible, units["stub_credit"].to_numpy(), 0.0)
    people = np.where(eligible, household_weight * size, 0.0)
    unit_weight = people if person_counts else household_weight
    enrollee = units["stub_enrollee"].to_numpy(dtype=bool)
    unsubsidized_weight = (
        np.where(enrollee, household_weight * size, 0.0)
        if person_counts
        else household_weight
    )
    fpg = 15_060.0 + 5_380.0 * (size - 1)
    magi = units["stub_magi"].to_numpy(dtype=np.float64)
    return pd.DataFrame(
        {
            "tax_unit_id": units["tax_unit_id"].to_numpy(),
            "state_fips": household["state_fips"]
            .reindex(home.to_numpy())
            .astype(str)
            .str.zfill(2)
            .to_numpy(),
            "tax_unit_weight": unit_weight,
            "household_weight": household_weight,
            "is_aca_ptc_eligible": (unit_weight > 0) & (credit > 0),
            "aca_unsubsidized_person_weight": unsubsidized_weight,
            "is_aca_unsubsidized_eligible": (
                enrollee & (unsubsidized_weight > 0) & ~(credit > 0)
            ),
            "health_insurance_premiums_without_medicare_part_b": units[
                "stub_premium"
            ].to_numpy(),
            "assigned_aca_ptc": credit,
            "weighted_assigned_aca_ptc": credit * household_weight,
            "slcsp": units["stub_slcsp"].to_numpy(),
            "aca_ptc_slcsp": units["stub_slcsp"].to_numpy(),
            "aca_magi": magi * fpg,
            "aca_fpg": fpg,
            "aca_magi_fraction": magi,
        }
    )


def _stub(frame: Frame, calls: list | None = None):
    """The pre-pass callable over ``frame``: the stub table plus the fiscal
    lane's rates, over the view of the persons it is handed, built as the
    release tool builds it. Its rows come in reverse tax-unit order."""

    def table(mask: np.ndarray, columns, tables) -> pd.DataFrame:
        view = take_up_engine_view(frame, mask, columns, entity="tax_unit")
        if calls is not None:
            calls.append(
                {
                    "mask": np.array(mask, copy=True),
                    "columns": {
                        name: values.copy() for name, values in columns.items()
                    },
                    "units": view.table("tax_unit").copy(),
                    "tables": {name: value.copy() for name, value in tables.items()},
                }
            )
        values = _unit_values(view, person_counts=CMS in tables)
        cms = tables.get(CMS)
        rate = pd.Series(0.0, index=values.index)
        if cms is not None:
            eligible = values.loc[values["is_aca_ptc_eligible"]]
            weighted = eligible.groupby("state_fips")["tax_unit_weight"].sum()
            rates = (cms.set_index("state_fips")["target"] / weighted).fillna(0.0)
            rate = values["state_fips"].map(rates).fillna(0.0).clip(0.0, 1.0)
        values["aca_take_up_rate"] = rate
        unsubsidized = tables.get(UNSUBSIDIZED_TABLE)
        rate = pd.Series(0.0, index=values.index)
        if unsubsidized is not None:
            pool = values.loc[values["is_aca_unsubsidized_eligible"]]
            weighted = pool.groupby("state_fips")[
                "aca_unsubsidized_person_weight"
            ].sum()
            rates = (
                (unsubsidized.set_index("state_fips")["target"] / weighted)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
            )
            rate = values["state_fips"].map(rates).fillna(0.0).clip(0.0, 1.0)
        values["aca_unsubsidized_take_up_rate"] = rate
        return values.iloc[::-1].reset_index(drop=True)

    return table


def _sums(frame: Frame, *, acs: bool, flag: str = TAKE_UP) -> dict[str, float]:
    """Per state, the people one set of rows delivers (ACS: at most).

    ``flag`` is the take-up flag: CMS recipients are eligible people, the
    unsubsidized counts Marketplace enrollee people without a credit.
    """

    units = frame.table("tax_unit")
    rows = units[spine_column("tax_unit")].eq(ACS_2024_1YR_SPINE).to_numpy()
    if not acs:
        rows = ~rows
    flags = (
        np.ones(len(units), dtype=bool)
        if acs
        else units[flag]
        .where(pd.Series(rows, index=units.index), False)
        .astype(bool)
        .to_numpy()
    )
    values = _unit_values(frame)
    domain, weight = (
        ("is_aca_ptc_eligible", "tax_unit_weight")
        if flag == TAKE_UP
        else ("is_aca_unsubsidized_eligible", "aca_unsubsidized_person_weight")
    )
    chosen = rows & flags & values[domain].to_numpy()
    summed = (
        pd.Series(np.where(chosen, values[weight], 0.0))
        .groupby(values["state_fips"].to_numpy())
        .sum()
    )
    return {str(state): float(value) for state, value in summed.items()}


def _targets(
    frame: Frame,
    *,
    fraction: float = 0.4,
    excess_state: str | None = None,
    unsubsidized: float | None = None,
) -> dict[str, pd.DataFrame]:
    """The CMS count whose donor residual is ``fraction`` of the ACS capacity.

    In ``excess_state`` the count sits below the donor contribution. With
    ``unsubsidized``, also the unsubsidized count whose donor residual is
    that fraction of the ACS capacity; without it, the stage reads the
    pinned CMS asset.
    """

    def table(flag: str, share: float, excess: str | None) -> pd.DataFrame:
        donor = _sums(frame, acs=False, flag=flag)
        capacity = _sums(frame, acs=True, flag=flag)
        rows = []
        for state in (f"{code:02d}" for code in STATES):
            base = donor.get(state, 0.0)
            target = (
                0.5 * base
                if state == excess
                else base + share * capacity.get(state, 0.0)
            )
            rows.append({"state_fips": state, "target": target})
        return pd.DataFrame(rows)

    tables = {CMS: table(TAKE_UP, fraction, excess_state)}
    if unsubsidized is not None:
        tables[UNSUBSIDIZED_TABLE] = table(UNSUBSIDIZED, unsubsidized, None)
    return tables


def _assign(frame: Frame, tables=None, *, seed: int = 7, calls=None, **kwargs):
    return with_acs_local_aca_take_up(
        frame,
        seed=seed,
        target_tables=_targets(frame, **kwargs) if tables is None else tables,
        aca_tax_units=_stub(frame, calls),
    )


@pytest.fixture(scope="module")
def frame() -> Frame:
    return _frame()


@pytest.fixture(scope="module")
def assigned(frame):
    return _assign(frame, excess_state="48")


def _acs_units(frame: Frame) -> np.ndarray:
    return (
        frame.table("tax_unit")[spine_column("tax_unit")]
        .eq(ACS_2024_1YR_SPINE)
        .to_numpy()
    )


def _full_price_buyers(result: Frame) -> np.ndarray:
    """Which ACS units buy without a credit, in the order of the ACS rows.

    Every other full-price yes on the ACS rows must be a credit taker's: a
    unit that would stay without the credit (microcosm#2373).
    """

    acs = _acs_units(result)
    units = result.table("tax_unit").loc[acs]
    values = _unit_values(result).loc[acs]
    yes = units[UNSUBSIDIZED].astype(bool).to_numpy()
    without_a_credit = values["is_aca_unsubsidized_eligible"].to_numpy()
    takes_a_credit = (
        units[TAKE_UP].astype(bool).to_numpy()
        & values["is_aca_ptc_eligible"].to_numpy()
    )
    stayers = yes & ~without_a_credit
    assert stayers.any() and takes_a_credit[stayers].all()
    return yes & without_a_credit


def test_each_residual_is_its_count_minus_the_donor_rows_floored_at_zero(
    frame, assigned
) -> None:
    _, receipt = assigned
    donor = _sums(frame, acs=False)
    tables = _targets(frame, excess_state="48")
    assert receipt["issue"] == ACS_LOCAL_ACA_TAKE_UP_ISSUE
    rows = {row["state_fips"]: row for row in receipt["tables"][CMS]["states"]}
    for state, target in zip(
        tables[CMS]["state_fips"], tables[CMS]["target"], strict=True
    ):
        row = rows[state]
        assert row["target"] == pytest.approx(target)
        assert row["donor"] == pytest.approx(donor[state])
        assert row["residual"] == pytest.approx(max(target - donor[state], 0.0))
    # The donor rows alone exceed Texas's count: no ACS unit takes up.
    assert rows["48"]["residual"] == 0.0
    assert rows["48"]["donor_excess"] > 0
    assert rows["48"]["acs_delivered"] == 0.0


def test_the_cms_recipient_residual_binds_and_the_people_per_taker_are_reported(
    assigned,
) -> None:
    """microcosm#1905: the CMS 2024 APTC recipient count binds; the SOI joint
    step is gone from the donor's stage, and so from this one."""

    _, receipt = assigned
    assert receipt["binding_table"] == CMS
    assert receipt["tables"][CMS]["binds"] is True
    assert receipt["unsubsidized_binding_table"] == UNSUBSIDIZED_TABLE
    assert receipt["tables"][UNSUBSIDIZED_TABLE]["binds"] is True
    assert receipt["operations"] == [
        "aggregate_person_to_tax_unit",
        "prepare_aca_fpl_fill_draws",
        "assign_binary_from_rate",
        "calibrate_binary_assignment",
        "assign_binary_from_rate",
        "calibrate_binary_assignment",
        "derive_aca_price_response_inputs",
        "compute_ratio",
        "support_clip",
        "calibrate_binary_assignment",
    ]
    assert (receipt["base_draw"], receipt["fill_draw"]) == (
        "stable_tax_unit_draw",
        "aca_fill_draw",
    )
    for row in receipt["tables"][CMS]["states"]:
        if row["residual"] <= 0:
            continue
        # The greedy calibration adds or removes drawn units until it
        # crosses the residual, so it lands within one unit's weight.
        assert row["acs_capacity"] > row["residual"]
        assert abs(row["acs_delivered"] - row["residual"]) < row["acs_max_unit_weight"]
    # Donor units hold one person each; ACS units one or two.
    composition = receipt["composition"]
    assert composition["donor"] == pytest.approx(1.0)
    assert 1.0 < composition["acs"] < 2.0
    assert composition["donor"] < composition["pooled"] < composition["acs"]
    # The ACS takers' FPL-band mix, in the fiscal lane's diagnostics form.
    bands = receipt["fpl_diagnostics"]["fpl_bands"]
    assert receipt["fpl_diagnostics"]["rows"] == "acs_tax_units"
    delivered = sum(row["acs_delivered"] for row in receipt["tables"][CMS]["states"])
    assert sum(
        bands[band]["taker_people"] for band in bands if band != "above_400_fpl"
    ) == pytest.approx(delivered)
    assert receipt["stop_after"] == "support_clip"


def test_only_missing_acs_cells_are_filled_and_donor_cells_are_kept(
    frame, assigned
) -> None:
    result, receipt = assigned
    acs = _acs_units(frame)
    before = frame.table("tax_unit")
    after = result.table("tax_unit")
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert after.loc[~acs, column].tolist() == before.loc[~acs, column].tolist()
        assert after.loc[acs, column].notna().all()
    flags = after.loc[acs, TAKE_UP].astype(bool)
    assert flags.any() and not flags.all()
    for key in ("take_up", "unsubsidized_take_up"):
        assert receipt[key]["filled_rows"] == int(acs.sum())
        assert receipt[key]["unfilled_acs_rows"] == 0
    assert receipt["plan_ratio"]["unfilled_acs_rows"] == 0
    assert receipt["price_response"]["unfilled_acs_rows"] == 0
    # Units with a positive credit take up the credit; every other taker is
    # an unsubsidized buyer, which the derivation sets taking up.
    values = _unit_values(result).loc[acs]
    eligible = values["is_aca_ptc_eligible"].to_numpy()
    buyers = _full_price_buyers(result)
    assert buyers.any()
    assert np.array_equal(flags.to_numpy() & ~eligible, buyers)


def test_takers_get_the_clipped_premium_ratio_and_others_the_benchmark(
    frame, assigned
) -> None:
    result, _ = assigned
    acs = _acs_units(frame)
    units = result.table("tax_unit").loc[acs]
    values = _unit_values(result)
    values = values.loc[acs]
    # Credit takers; an unsubsidized buyer has no credit and the benchmark.
    takers = (
        units[TAKE_UP].astype(bool).to_numpy()
        & values["is_aca_ptc_eligible"].to_numpy()
    )
    assert (units[TAKE_UP].astype(bool).to_numpy() & ~takers).any()
    expected = np.clip(
        (
            values["health_insurance_premiums_without_medicare_part_b"]
            + values["assigned_aca_ptc"]
        )
        / values["slcsp"],
        0.5,
        1.5,
    ).to_numpy()
    ratio = units[RATIO].to_numpy(dtype=float)
    np.testing.assert_allclose(ratio[takers], expected[takers])
    assert (ratio[~takers] == 1.0).all()


def test_the_prepass_reads_stored_donor_flags_then_acs_defaults(frame) -> None:
    calls: list = []
    tables = _targets(frame)
    _assign(frame, tables, calls=calls)
    donor_call, acs_call = calls
    # The step hands a person mask and the tax-unit columns to set, by
    # tax-unit ID: none for the donor households, its seven inputs for the
    # ACS households.
    acs_persons = (
        frame.table("person")[spine_column("person")].eq(ACS_2024_1YR_SPINE).to_numpy()
    )
    assert donor_call["mask"].dtype == np.bool_
    assert np.array_equal(donor_call["mask"], ~acs_persons)
    assert np.array_equal(acs_call["mask"], acs_persons)
    assert donor_call["columns"] == {}
    assert tuple(acs_call["columns"]) == ACS_LOCAL_ACA_TAKE_UP_COLUMNS
    acs_unit_ids = frame.table("tax_unit")["tax_unit_id"].to_numpy()[_acs_units(frame)]
    for values in acs_call["columns"].values():
        assert np.array_equal(values.index.to_numpy(), acs_unit_ids)
    donor_units = donor_call["units"]
    assert donor_units[spine_column("tax_unit")].eq(ASEC_PUF_DONOR_SPINE).all()
    stored = frame.table("tax_unit").set_index("tax_unit_id")[TAKE_UP]
    assert (
        donor_units[TAKE_UP].tolist()
        == stored.reindex(donor_units["tax_unit_id"]).tolist()
    )
    pd.testing.assert_frame_equal(donor_call["tables"][CMS], tables[CMS])
    acs_units = acs_call["units"]
    assert acs_units[spine_column("tax_unit")].eq(ACS_2024_1YR_SPINE).all()
    # A missing cell reads the engine default, as the reviewed fill gave it
    # (the credit before the filing gate does not read it).
    assert acs_units[TAKE_UP].eq(True).all()
    assert acs_units[UNSUBSIDIZED].eq(True).all()
    assert acs_units[RATIO].eq(1.0).all()
    for column, value in STATIC.items():
        assert acs_units[column].eq(value).all(), column
    # And the ACS pass is given the residuals, which its rates read.
    for name in (CMS, UNSUBSIDIZED_TABLE):
        assert (
            acs_call["tables"][name]["target"].sum()
            < donor_call["tables"][name]["target"].sum()
        ), name


def test_a_saturated_state_takes_up_every_eligible_unit(frame) -> None:
    tables = _targets(frame, fraction=3.0)
    result, receipt = _assign(frame, tables)
    for row in receipt["tables"][CMS]["states"]:
        assert row["capacity_shortfall"] > 0
        assert row["acs_delivered"] == pytest.approx(row["acs_capacity"])
    acs = _acs_units(frame)
    values = _unit_values(result)
    eligible = values["is_aca_ptc_eligible"].to_numpy()[acs]
    assert result.table("tax_unit").loc[acs, TAKE_UP].astype(bool)[eligible].all()
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.passed, gate.failures
    assert {row["status"] for row in gate.details["binding_states"]} == {"saturated"}


def test_stored_acs_cells_are_kept_true_as_an_anchor_false_out_of_the_stage(
    frame,
) -> None:
    """A stored take-up True is an anchor and a stored False stays out of the
    stage; a stored unsubsidized True is an anchor of that assignment and a
    stored False keeps the unit out of it. Either stored flag keeps the
    static price-response inputs, so the stored flag stands."""

    acs = _acs_units(frame)
    units = frame.table("tax_unit").copy()
    values = _unit_values(frame)
    eligible = values["is_aca_ptc_eligible"].to_numpy()
    pool = values["is_aca_unsubsidized_eligible"].to_numpy()
    acs_eligible = np.flatnonzero(acs & eligible)
    acs_pool = np.flatnonzero(acs & pool)
    anchor, excluded = acs_eligible[:5], acs_eligible[5:10]
    buyer, non_buyer = acs_pool[:4], acs_pool[4:8]
    flags = units[TAKE_UP].astype(object)
    flags.iloc[anchor] = True
    flags.iloc[excluded] = False
    units[TAKE_UP] = flags
    bought = units[UNSUBSIDIZED].astype(object)
    bought.iloc[buyer] = True
    bought.iloc[non_buyer] = False
    units[UNSUBSIDIZED] = bought
    ratio = units[RATIO].astype(float)
    ratio.iloc[excluded] = 0.9
    units[RATIO] = ratio
    stored = _with_tax_unit(frame, units)

    result, receipt = _assign(stored, _targets(frame, fraction=0.0, unsubsidized=0.0))

    after = result.table("tax_unit")
    assert after[TAKE_UP].iloc[anchor].astype(bool).all()
    assert not after[TAKE_UP].iloc[excluded].astype(bool).any()
    assert not after[UNSUBSIDIZED].iloc[excluded].astype(bool).any()
    assert after[RATIO].iloc[excluded].tolist() == [0.9] * 5
    assert after[UNSUBSIDIZED].iloc[buyer].astype(bool).all()
    assert not after[UNSUBSIDIZED].iloc[non_buyer].astype(bool).any()
    # The stage takes up every kept unsubsidized anchor.
    assert after[TAKE_UP].iloc[buyer].astype(bool).all()
    assert receipt["anchor"]["stored_true_tax_units"] == 5
    assert receipt["unsubsidized_anchor"]["stored_true_tax_units"] == 4
    assert receipt["take_up"]["preserved_acs_rows"] == 10
    assert receipt["take_up"]["stored_false_rows_kept"] == 5
    assert receipt["unsubsidized_take_up"]["preserved_acs_rows"] == 8
    assert receipt["unsubsidized_take_up"]["stored_false_rows_kept"] == 4
    # Every residual is 0, so only the anchors take up.
    assert int(after.loc[acs, TAKE_UP].astype(bool).sum()) == 5 + 4
    static = np.concatenate([anchor, excluded, buyer, non_buyer])
    for column, value in STATIC.items():
        assert after[column].iloc[static].eq(value).all(), column
    derived = np.setdiff1d(np.flatnonzero(acs), static)
    assert receipt["price_response"]["static_rows"] == len(static)
    assert receipt["price_response"]["derived_rows"] == len(derived)
    draw = after[DRAW].to_numpy(dtype=np.float32)[derived]
    assert (draw >= 0.0).all()


def test_draws_key_on_the_acs_record_not_on_the_tax_unit_id(frame) -> None:
    tables = _targets(frame)
    result, _ = _assign(frame, tables)
    acs = _acs_units(frame)
    shift = 10_000
    units = frame.table("tax_unit").copy()
    units.loc[acs, "tax_unit_id"] += shift
    person = frame.table("person").copy()
    moved = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    person.loc[moved, "person_tax_unit_id"] += shift
    renumbered = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "tax_unit": units,
            "person": person,
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    again, _ = _assign(renumbered, tables)
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert (
            again.table("tax_unit").loc[acs, column].tolist()
            == result.table("tax_unit").loc[acs, column].tolist()
        )
    # Another seed draws other takers.
    other, _ = _assign(frame, tables, seed=8)
    assert (
        other.table("tax_unit").loc[acs, TAKE_UP].tolist()
        != result.table("tax_unit").loc[acs, TAKE_UP].tolist()
    )


def test_a_recorded_assignment_reproduces_its_digest_or_is_refused(
    frame, assigned
) -> None:
    result, receipt = assigned
    recorded = acs_local_aca_take_up_assignment(result)
    assert recorded.columns.tolist() == ["tax_unit_id", *ACS_LOCAL_ACA_TAKE_UP_COLUMNS]
    applied = with_recorded_acs_local_aca_take_up(
        frame, recorded, assigned_sha256=receipt["assigned_sha256"]
    )
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert (
            applied.table("tax_unit")[column].tolist()
            == result.table("tax_unit")[column].tolist()
        )
    with pytest.raises(ValueError, match="digest"):
        with_recorded_acs_local_aca_take_up(frame, recorded, assigned_sha256="0" * 64)
    changed = recorded.copy()
    changed.loc[changed.index[0], RATIO] = changed[RATIO].iloc[0] + 0.01
    with pytest.raises(ValueError, match="digest"):
        with_recorded_acs_local_aca_take_up(
            frame, changed, assigned_sha256=receipt["assigned_sha256"]
        )
    with pytest.raises(ValueError, match="in order"):
        with_recorded_acs_local_aca_take_up(
            frame,
            recorded.iloc[::-1].reset_index(drop=True),
            assigned_sha256=receipt["assigned_sha256"],
        )
    flipped = result.table("tax_unit").copy()
    acs = _acs_units(result)
    first = np.flatnonzero(acs)[0]
    flipped.loc[first, TAKE_UP] = not bool(flipped.loc[first, TAKE_UP])
    with pytest.raises(ValueError, match="disagree"):
        with_recorded_acs_local_aca_take_up(
            _with_tax_unit(result, flipped),
            recorded,
            assigned_sha256=receipt["assigned_sha256"],
        )
    with pytest.raises(ValueError, match="not complete"):
        acs_local_aca_take_up_assignment(frame)


def test_the_gate_passes_the_materialize_assignment_and_reports_its_states(
    assigned,
) -> None:
    result, receipt = assigned
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.name == ACS_LOCAL_ACA_TAKE_UP_GATE_NAME
    assert gate.passed, gate.failures
    statuses = {
        row["state_fips"]: row["status"] for row in gate.details["binding_states"]
    }
    assert statuses["48"] == "donor_meets_count"
    assert {statuses["06"], statuses["36"]} == {"within_tolerance"}


def test_the_gate_fails_a_tampered_receipt_and_incomplete_cells(
    frame, assigned
) -> None:
    result, receipt = assigned
    tampered = copy.deepcopy(receipt)
    tampered["tables"][CMS]["states"][0]["residual"] += 1_000.0
    gate = acs_local_aca_take_up_signal_gate(result, receipt=tampered)
    assert not gate.passed
    assert any("not the donor residual" in line for line in gate.failures)

    missed = copy.deepcopy(receipt)
    row = next(row for row in missed["tables"][CMS]["states"] if row["residual"] > 0)
    row["acs_delivered"] = 0.5 * row["residual"]
    gate = acs_local_aca_take_up_signal_gate(result, receipt=missed)
    assert any("misses the donor residual" in line for line in gate.failures)

    gate = acs_local_aca_take_up_signal_gate(frame, receipt=receipt)
    assert not gate.passed
    assert any("missing take up rows" in line for line in gate.failures)

    gate = acs_local_aca_take_up_signal_gate(result, receipt=None)
    assert any("No acs_local_aca_take_up receipt" in line for line in gate.failures)


def test_an_assignment_saved_before_the_full_price_stay_rule_is_refused(
    assigned,
) -> None:
    """microcosm#2373: a receipt under the method's earlier name describes
    rows on which no credit taker holds the full-price yes."""

    result, receipt = assigned
    assert acs_local_aca_take_up_signal_gate(result, receipt=receipt).passed
    earlier = "donor_aca_marketplace_stage_on_acs_tax_units_at_donor_residual_targets"
    saved = {**receipt, "method": earlier}
    gate = acs_local_aca_take_up_signal_gate(result, receipt=saved)
    assert not gate.passed
    assert any("No acs_local_aca_take_up receipt" in line for line in gate.failures)
    assert "microcosm#2373" in receipt["price_response"]["rule"]


def test_the_fill_draw_favours_the_fpl_bands_cms_weights_most(frame) -> None:
    """The stage divides each unit's draw by the propensity of its state and
    CMS FPL band (microcosm#1905): a band CMS weights far above its share of
    the eligible units (100-150% FPL) takes up at a higher rate than one CMS
    weights far below it (above 500% FPL)."""

    result, receipt = _assign(frame, _targets(frame, fraction=0.3))

    bands = receipt["fpl_diagnostics"]["fpl_bands"]
    assert bands["100_150"]["take_up_rate"] > 2 * bands["gt_500"]["take_up_rate"]
    # The rate the receipt reports is the frame's own.
    acs = _acs_units(frame)
    values = _unit_values(result).loc[acs]
    low = classify_aca_fpl_band(values["aca_magi_fraction"]) == "100_150"
    eligible = values["is_aca_ptc_eligible"].to_numpy()
    takers = result.table("tax_unit").loc[acs, TAKE_UP].astype(bool).to_numpy()
    people = values["tax_unit_weight"].to_numpy()
    assert bands["100_150"]["take_up_rate"] == pytest.approx(
        people[takers & eligible & low].sum() / people[eligible & low].sum()
    )


def test_a_bronze_table_calibrates_the_plan_ratio_after_the_clip(frame) -> None:
    """With the CMS bronze table the stage runs its last step, on the donor
    stage's conjunction domain (takers with a positive credit, microcosm#1905).
    Take-up is the same as without it; the step moves only the ratio."""

    cms = _targets(frame)
    first, without = _assign(frame, cms)
    units = frame.table("tax_unit")
    values = _unit_values(frame)
    donor = ~_acs_units(frame)
    stored = units[TAKE_UP].where(pd.Series(donor, index=units.index), False)
    below = pd.to_numeric(units[RATIO], errors="coerce").fillna(1.0) < 1.0
    counted = (
        donor
        & stored.astype(bool).to_numpy()
        & below.to_numpy()
        & (values["assigned_aca_ptc"].to_numpy() > 0)
    )
    donor_bronze = (
        pd.Series(np.where(counted, values["tax_unit_weight"], 0.0))
        .groupby(values["state_fips"].to_numpy())
        .sum()
    )
    takers = {
        row["state_fips"]: row["acs_delivered"]
        for row in without["tables"][CMS]["states"]
    }
    bronze = pd.DataFrame(
        {
            "state_fips": list(takers),
            "target": [
                donor_bronze.get(state, 0.0) + 0.3 * people
                for state, people in takers.items()
            ],
        }
    )

    result, receipt = _assign(frame, {**cms, BRONZE: bronze})

    assert receipt["stop_after"] is None
    assert receipt["binding_table"] == CMS
    assert receipt["tables"][BRONZE]["binds"] is False
    # microcosm#1985's donor stage leads the domain with is_aca_ptc_eligible.
    assert receipt["tables"][BRONZE]["domain"] == (
        "is_aca_ptc_eligible and takes_up_aca_if_eligible and assigned_aca_ptc > 0"
    )
    acs = _acs_units(frame)
    assert (
        result.table("tax_unit").loc[acs, TAKE_UP].tolist()
        == first.table("tax_unit").loc[acs, TAKE_UP].tolist()
    )
    for row in receipt["tables"][BRONZE]["states"]:
        assert row["donor"] == pytest.approx(donor_bronze.get(row["state_fips"], 0.0))
        assert row["acs_capacity"] == pytest.approx(takers[row["state_fips"]])
        assert row["residual"] > 0
        assert abs(row["acs_delivered"] - row["residual"]) < row["acs_max_unit_weight"]
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.passed, gate.failures


def test_a_changed_donor_stage_is_refused(frame, monkeypatch) -> None:
    """A change to the donor's stage stops here until this stage follows it:
    an operation this stage does not run (the retired SOI joint step), a fill
    draw on another FPL column, a draw from another column, an output added
    or gone, both take-up flags on one anchor, a derivation that reads
    another flag, or another pinned asset."""

    stage = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    ops = stage.operations
    kinds = [operation.kind for operation in ops]
    prepare = kinds.index("prepare_aca_fpl_fill_draws")
    assign = kinds.index("assign_binary_from_rate")
    unsubsidized = kinds.index("assign_binary_from_rate", assign + 1)
    derive = kinds.index("derive_aca_price_response_inputs")
    (asset,) = [
        index
        for index, operation in enumerate(ops)
        if operation.parameters.get("targets_asset") is not None
    ]

    def replaced(index: int, **parameters) -> tuple:
        operation = dataclasses.replace(
            ops[index], parameters={**ops[index].parameters, **parameters}
        )
        return (*ops[:index], operation, *ops[index + 1 :])

    joint = dataclasses.replace(
        ops[-1], kind="calibrate_binary_assignment_joint_targets"
    )
    changes = [
        dataclasses.replace(stage, operations=tuple(operations))
        for operations in (
            (*ops, joint),
            replaced(prepare, fpl_column="fpl_fraction"),
            replaced(assign, draw="another_draw"),
            replaced(unsubsidized, reported_true_anchor=ANCHOR),
            replaced(derive, takes_up_unsubsidized="another_flag"),
            replaced(asset, targets_asset="microcosm.build.us_runtime.data/x.json"),
        )
    ]
    changes += [
        dataclasses.replace(stage, outputs=outputs)
        for outputs in (
            (*stage.outputs, "aca_take_up_other"),
            tuple(name for name in stage.outputs if name != DRAW),
        )
    ]
    for changed in changes:
        monkeypatch.setattr(
            us_runtime,
            "US_SOURCE_MANIFEST",
            SimpleNamespace(stage_map=lambda changed=changed: {stage.stage: changed}),
        )
        with pytest.raises(ValueError, match="review this stage"):
            _assign(frame)


def test_the_donor_stage_runs_whole_on_the_acs_rows(frame, monkeypatch) -> None:
    """microcosm#1985: the ACS units run the manifest stage itself, every
    step, with both anchors and observed coverage on the stage's persons, so
    each of its seven outputs is assigned as on the donor."""

    seen = []

    def spy(stage, *, tables, **kwargs):
        seen.append((stage, tables))
        return run_source_stage(stage, tables=tables, **kwargs)

    monkeypatch.setattr(
        "microcosm.build.us_runtime.acs_local_aca_take_up.run_source_stage", spy
    )
    result, receipt = _assign(frame)
    ((stage, tables),) = seen
    manifest = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    assert stage is manifest
    assert tuple(stage.outputs) == ACS_LOCAL_ACA_TAKE_UP_COLUMNS
    assert receipt["operations"] == [operation.kind for operation in stage.operations]
    assert receipt["columns"] == list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS)
    assert receipt["draw_stream"] == f"aca:{TAKE_UP}"
    assert {ANCHOR, UNSUBSIDIZED_ANCHOR, COVERAGE} <= set(tables["cps_person"])
    # Every table the stage reads is a residual, so the handler never falls
    # back on the national counts.
    assert {CMS, UNSUBSIDIZED_TABLE} <= set(tables)
    for name, entry in receipt["tables"].items():
        residual = {row["state_fips"]: row["residual"] for row in entry["states"]}
        given = tables[name].set_index("state_fips")["target"].to_dict()
        assert given == pytest.approx(residual), name
    acs = _acs_units(frame)
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert result.table("tax_unit").loc[acs, column].notna().all(), column


def test_unsubsidized_buyers_meet_their_residual_and_take_up(frame) -> None:
    """Unsubsidized take-up binds to its residual count among the units with
    Marketplace enrollees and no credit; the derivation sets every buyer
    taking up, so full-price enrollment reaches the engine."""

    tables = _targets(frame, unsubsidized=0.4)
    result, receipt = _assign(frame, tables)
    assert receipt["target_sources"][UNSUBSIDIZED_TABLE] == "given"
    assert receipt["tables"][UNSUBSIDIZED_TABLE]["weight"] == (
        "aca_unsubsidized_person_weight"
    )
    for row in receipt["tables"][UNSUBSIDIZED_TABLE]["states"]:
        assert 0 < row["residual"] < row["acs_capacity"]
        assert abs(row["acs_delivered"] - row["residual"]) < row["acs_max_unit_weight"]
    units = result.table("tax_unit").loc[_acs_units(frame)]
    buyers = _full_price_buyers(result)
    assert buyers.any()
    assert units[TAKE_UP].astype(bool).to_numpy()[buyers].all()
    assert (units[RATIO].to_numpy(dtype=float)[buyers] == 1.0).all()
    # The receipt counts these buyers, not the credit takers' yes.
    entry = receipt["unsubsidized_take_up"]
    assert entry["buyer_tax_units"] == int(buyers.sum())
    assert entry["buyers_without_take_up"] == 0
    assert receipt["take_up"]["set_by_unsubsidized_buyers"] == int(buyers.sum())
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.passed, gate.failures
    assert gate.details["unsubsidized_binding_table"] == UNSUBSIDIZED_TABLE
    assert {row["status"] for row in gate.details["unsubsidized_binding_states"]} == {
        "within_tolerance"
    }


def test_without_the_unsubsidized_table_its_pinned_counts_residual_is_passed(
    frame,
) -> None:
    """The compiled registry holds no unsubsidized count, so the stage reads
    the manifest step's pinned CMS asset, as the handler would, and passes
    the stage what the donor rows leave of it: the handler alone would apply
    the national counts to the ACS rows."""

    calls: list = []
    tables = _targets(frame)
    assert UNSUBSIDIZED_TABLE not in tables
    _, receipt = _assign(frame, tables, calls=calls)
    assert receipt["target_sources"] == {
        CMS: "given",
        UNSUBSIDIZED_TABLE: (
            "pinned_asset:microcosm.build.us_runtime.data/cms_aca_oep_2024_fpl_bands.json"
        ),
    }
    pinned = load_cms_aca_oep_2024_unsubsidized_state_targets()
    donor_call, acs_call = calls
    pd.testing.assert_frame_equal(
        donor_call["tables"][UNSUBSIDIZED_TABLE].reset_index(drop=True),
        pinned.reset_index(drop=True),
        check_dtype=False,
    )
    donor = _sums(frame, acs=False, flag=UNSUBSIDIZED)
    residual = acs_call["tables"][UNSUBSIDIZED_TABLE].set_index("state_fips")["target"]
    for state, target in zip(pinned["state_fips"], pinned["target"], strict=True):
        assert residual[state] == pytest.approx(
            max(target - donor.get(state, 0.0), 0.0)
        )
    rows = receipt["tables"][UNSUBSIDIZED_TABLE]["states"]
    assert {row["state_fips"] for row in rows} == set(pinned["state_fips"])
    assert receipt["tables"][UNSUBSIDIZED_TABLE]["source"].startswith("pinned_asset:")


def test_the_price_response_draws_reproduce_the_flags_at_the_acs_rate(
    frame, assigned
) -> None:
    """On every derived ACS unit the draw lies below the reference take-up
    probability exactly for takers, in float32 as the engine compares them.
    The reference probability is the staged ACS units' weighted take-up rate
    in the unit's state and CMS FPL band (the band's rate over all states in
    a cell of fewer than 10 rows), and the fixed base rate where there is no
    credit."""

    result, receipt = assigned
    acs = _acs_units(frame)
    units = result.table("tax_unit").loc[acs]
    values = _unit_values(result).loc[acs].reset_index(drop=True)
    take_up = units[TAKE_UP].astype(bool).to_numpy()
    draw = units[DRAW].to_numpy(dtype=np.float32)
    p_ref = units[P_REF].to_numpy(dtype=np.float32)
    assert np.array_equal(draw < p_ref, take_up)
    assert ((draw >= 0) & (draw < 1)).all()
    for column in (P_REF, S_REF, F_REF):
        cells = units[column].to_numpy(dtype=float)
        assert ((cells >= 0) & (cells <= 1)).all(), column
    entry = receipt["price_response"]
    assert entry["derived_rows"] == entry["checked_rows"] == int(acs.sum())
    assert entry["draws_not_reproducing_take_up"] == 0

    on = values["is_aca_ptc_eligible"].to_numpy()
    band = classify_aca_fpl_band(values["aca_magi_fraction"])
    weight = values["tax_unit_weight"].to_numpy()
    cells = pd.DataFrame(
        {
            "state": values["state_fips"].to_numpy(),
            "band": band,
            "weight": weight,
            "taking": weight * take_up,
        }
    ).loc[on]
    by_cell = cells.groupby(["state", "band"]).agg(
        rows=("weight", "size"), weight=("weight", "sum"), taking=("taking", "sum")
    )
    by_band = cells.groupby("band")[["weight", "taking"]].sum()
    expected = np.where(band == "lt_100", 0.02, 0.06)
    for index in np.flatnonzero(on):
        cell = by_cell.loc[(values["state_fips"].iloc[index], band[index])]
        source = cell if cell["rows"] >= 10 else by_band.loc[band[index]]
        expected[index] = source["taking"] / source["weight"]
    expected = np.where(
        take_up, np.maximum(expected, 1e-4), np.minimum(expected, 1 - 1e-4)
    )
    np.testing.assert_allclose(p_ref, expected.astype(np.float32), rtol=1e-6)


def test_malformed_inputs_are_refused(frame) -> None:
    tables = _targets(frame)
    with pytest.raises(ValueError, match="reads target table"):
        _assign(frame, {**tables, "cms_aca_other": tables[CMS]})
    repeated = pd.concat([tables[CMS], tables[CMS]], ignore_index=True)
    with pytest.raises(ValueError, match="repeats state"):
        _assign(frame, {**tables, CMS: repeated})
    household = frame.table("household").copy()
    household.loc[household["SERIALNO"].notna().idxmax(), "SERIALNO"] = np.nan
    unkeyed = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "household": household,
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    with pytest.raises(ValueError, match="SERIALNO"):
        _assign(unkeyed, tables)
    for column in (TAKE_UP, UNSUBSIDIZED, DRAW):
        units = frame.table("tax_unit").drop(columns=[column])
        with pytest.raises(ValueError, match="universal take-up"):
            _assign(_with_tax_unit(frame, units), tables)
    # A stored ACS price-response cell outside its range.
    units = frame.table("tax_unit").copy()
    first = np.flatnonzero(_acs_units(frame))[0]
    units.loc[units.index[first], P_REF] = 1.5
    with pytest.raises(ValueError, match="invalid cells"):
        _assign(_with_tax_unit(frame, units), tables)


def test_a_prepass_table_that_does_not_hold_the_views_tax_units_is_refused(
    frame,
) -> None:
    """The step places the callable's table by tax-unit ID, so a table that
    lacks a tax unit, holds one the view does not, or repeats one is
    refused."""

    tables = _targets(frame)
    stub = _stub(frame)

    def without_one(mask, columns, given):
        return stub(mask, columns, given).iloc[1:]

    def unknown_one(mask, columns, given):
        table = stub(mask, columns, given)
        table.loc[0, "tax_unit_id"] = -1
        return table

    def repeated_one(mask, columns, given):
        table = stub(mask, columns, given)
        table.loc[0, "tax_unit_id"] = table.loc[1, "tax_unit_id"]
        return table

    for misaligned in (without_one, unknown_one, repeated_one):
        with pytest.raises(ValueError, match="ACA engine pre-pass"):
            with_acs_local_aca_take_up(
                frame, seed=7, target_tables=tables, aca_tax_units=misaligned
            )


def test_the_step_reads_only_the_columns_it_names(frame) -> None:
    """A frame of only the columns the module names, besides each table's
    ID, the person memberships and the person and tax-unit origin tags,
    gives the same assignment and receipt: the step reads nothing else of
    the frame. The stub reads the whole frame, as the release tool's
    callable builds its views from the frame it holds."""

    tables = _targets(frame)
    reads = acs_local_aca_take_up_reads()
    memberships = {
        US_SCHEMA.membership_column(group) for group in US_SCHEMA.group_entities
    }
    tags = {entity: spine_column(entity) for entity in ("person", "tax_unit")}

    def read(entity: str, column: str) -> bool:
        if column == f"{entity}_id" or column == tags.get(entity):
            return True
        if entity == "person" and column in memberships:
            return True
        return column in reads.get(entity, ())

    narrow = Frame(
        {
            entity: frame.table(entity)[
                [
                    column
                    for column in frame.table(entity).columns
                    if read(entity, column)
                ]
            ]
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    # The frame holds more than the step reads, so the check removes columns.
    assert any(
        len(narrow.table(entity).columns) < len(frame.table(entity).columns)
        for entity in frame.entities
    )
    whole, whole_receipt = with_acs_local_aca_take_up(
        frame, seed=7, target_tables=tables, aca_tax_units=_stub(frame)
    )
    reduced, reduced_receipt = with_acs_local_aca_take_up(
        narrow, seed=7, target_tables=tables, aca_tax_units=_stub(frame)
    )
    pd.testing.assert_frame_equal(
        acs_local_aca_take_up_assignment(reduced),
        acs_local_aca_take_up_assignment(whole),
    )
    assert reduced_receipt == whole_receipt


def _with_reported_anchor(frame: Frame, units: set, column: str = ANCHOR) -> Frame:
    """The frame with an anchor column True for every member of ``units``."""

    person = frame.table("person").copy()
    person[column] = person["person_tax_unit_id"].isin(units).to_numpy()
    return Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )


def _eligible_acs_units(frame: Frame) -> np.ndarray:
    acs = _acs_units(frame)
    values = _unit_values(frame)
    eligible = values["is_aca_ptc_eligible"].to_numpy()
    return frame.table("tax_unit")["tax_unit_id"].to_numpy()[acs & eligible]


def _takers(result: Frame, column: str = TAKE_UP) -> set:
    """The ACS units taking up the credit (or, for unsubsidized take-up,
    buying without it). An unsubsidized buyer also takes up, which the
    credit's takers leave out, and a credit taker can hold the full-price yes
    (microcosm#2373), which the buyers leave out."""

    units = result.table("tax_unit")
    acs = _acs_units(result)
    if column == TAKE_UP:
        flags = units.loc[acs, column].astype(bool).to_numpy()
        flags = flags & _unit_values(result)["is_aca_ptc_eligible"].to_numpy()[acs]
    else:
        flags = _full_price_buyers(result)
    return set(units.loc[acs, "tax_unit_id"].to_numpy()[flags])


def _thinning(receipt: dict) -> dict:
    return receipt["anchor"]["thinning"]


def _as_tables(receipt: dict, scale: float, *, key: str = "acs_anchored") -> dict:
    """Counts of donor + ``scale`` x each state's ``key`` in ``receipt``."""

    return {
        name: pd.DataFrame(
            {
                "state_fips": [row["state_fips"] for row in entry["states"]],
                "target": [row["donor"] + scale * row[key] for row in entry["states"]],
            }
        )
        for name, entry in receipt["tables"].items()
    }


def test_the_manifest_anchor_column_anchors_acs_units(frame) -> None:
    """The stage reads the manifest's own anchor column on ACS persons (as the
    fiscal lane does), so the staged subsidy item needs no rule of its own.
    Below every residual no anchor is thinned. A unit stored False stays
    out."""

    candidates = _eligible_acs_units(frame)
    anchored = set(candidates[::3])
    excluded = candidates[1]
    units = frame.table("tax_unit").copy()
    flags = units[TAKE_UP].astype(object)
    flags[units["tax_unit_id"].eq(excluded).to_numpy()] = False
    units[TAKE_UP] = flags
    staged = _with_reported_anchor(_with_tax_unit(frame, units), anchored | {excluded})

    # Each residual is 0.6 of the ACS capacity, above a third of it.
    result, receipt = _assign(staged, _targets(frame, fraction=0.6))

    takers = _takers(result)
    assert anchored <= takers
    assert excluded not in takers
    assert receipt["anchor"]["column"] == ANCHOR
    assert receipt["anchor"]["column_on_acs_persons"] is True
    assert receipt["anchor"]["reported_tax_units"] == len(anchored) + 1
    assert receipt["anchor"]["anchored_tax_units"] == len(anchored)
    thinning = _thinning(receipt)
    assert thinning["table"] == CMS
    assert thinning["anchor_tax_units"] == len(anchored)
    assert thinning["thinned_tax_units"] == 0
    assert thinning["thinned_states"] == []
    for row in thinning["states"]:
        assert row["keep_probability"] == 1.0
        assert 0 < row["anchor_mass"] < row["residual"]
    shares = receipt["take_up"]
    assert shares["anchored_taker_tax_units"] == len(anchored)
    assert shares["anchor_share_of_takers"] == pytest.approx(
        len(anchored) / shares["taker_tax_units"]
    )
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.passed, gate.failures
    assert gate.details["thinned_states"] == []
    assert "anchors_thinned" not in {
        row["status"] for row in gate.details["binding_states"]
    }


def test_anchors_above_a_residual_are_thinned_to_it(frame) -> None:
    """Where a state's anchors weigh more than its residual recipient count,
    each is kept with probability residual / anchored mass on its own keyed
    draw; a unit not kept is an ordinary non-anchor that the calibration can
    still fill with. The grade reports such a state and does not fail it."""

    every = set(_eligible_acs_units(frame))
    staged = _with_reported_anchor(frame, every)
    _measured, first = _assign(staged, _targets(frame, fraction=0.0))

    result, receipt = _assign(staged, _as_tables(first, 0.5, key="acs_capacity"))

    thinning = _thinning(receipt)
    assert thinning["stream"] == "acs_local_aca_subsidized_anchor_keep"
    assert thinning["thinned_states"] == ["06", "36", "48"]
    counts = {row["state_fips"]: row for row in receipt["tables"][CMS]["states"]}
    for row in thinning["states"]:
        assert row["anchor_mass"] == pytest.approx(
            counts[row["state_fips"]]["acs_capacity"]
        )
        assert row["keep_probability"] == pytest.approx(
            row["residual"] / row["anchor_mass"]
        )
        assert 0 < row["thinned_rows"] < row["anchor_rows"]
    kept = receipt["anchor"]["anchored_tax_units"]
    assert kept + thinning["thinned_tax_units"] == len(every)
    # Kept anchors take up. The calibration fills a kept mass below the
    # residual with non-anchors, here only thinned units, or removes drawn
    # non-anchors above it; the kept anchors' excess stays.
    takers = _takers(result)
    assert takers <= every
    assert len(takers) == kept + thinning["thinned_tax_units_taking_up"]
    for row in counts.values():
        assert row["acs_delivered"] > row["residual"] - row["acs_max_unit_weight"]
        assert row["acs_delivered"] >= (1 - 1e-9) * row["acs_anchored"]
        assert row["acs_delivered"] <= (1 + 1e-9) * max(
            row["acs_anchored"], row["residual"] + row["acs_max_unit_weight"]
        )
    shares = receipt["take_up"]
    assert shares["taker_tax_units"] == len(takers)
    assert shares["anchor_share_of_takers"] == pytest.approx(kept / len(takers))
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.passed, gate.failures
    assert {row["status"] for row in gate.details["binding_states"]} == {
        "anchors_thinned"
    }
    assert gate.details["thinned_states"] == ["06", "36", "48"]
    assert gate.details["unsubsidized_thinned_states"] == []
    # Each table's kept-anchor excess is reported, not failed.
    assert set(gate.details["anchor_excess_states"]) == {CMS, UNSUBSIDIZED_TABLE}


def test_unsubsidized_anchors_above_their_residual_are_thinned_on_their_own_stream(
    frame,
) -> None:
    """The unsubsidized anchors are thinned to the unsubsidized residual, on
    their own keep stream, and leave the subsidized anchors alone; kept ones
    buy and take up (ruled 10 Dec 2026)."""

    values = _unit_values(frame)
    pool = _acs_units(frame) & values["is_aca_unsubsidized_eligible"].to_numpy()
    every = set(frame.table("tax_unit")["tax_unit_id"].to_numpy()[pool])
    staged = _with_reported_anchor(frame, every, UNSUBSIDIZED_ANCHOR)
    _measured, first = _assign(staged, _targets(frame, fraction=0.0, unsubsidized=0.0))

    result, receipt = _assign(staged, _as_tables(first, 0.5, key="acs_capacity"))

    thinning = receipt["unsubsidized_anchor"]["thinning"]
    assert thinning["stream"] == "acs_local_aca_unsubsidized_anchor_keep"
    assert thinning["table"] == UNSUBSIDIZED_TABLE
    assert thinning["weight"] == "aca_unsubsidized_person_weight"
    assert thinning["thinned_states"] == ["06", "36", "48"]
    for row in thinning["states"]:
        assert row["keep_probability"] == pytest.approx(
            row["residual"] / row["anchor_mass"]
        )
        assert 0 < row["thinned_rows"] < row["anchor_rows"]
    assert receipt["anchor"]["reported_tax_units"] == 0
    assert _thinning(receipt)["thinned_states"] == []
    kept = receipt["unsubsidized_anchor"]["anchored_tax_units"]
    assert kept + thinning["thinned_tax_units"] == len(every)
    buyers = _takers(result, UNSUBSIDIZED)
    assert buyers <= every
    assert len(buyers) == kept + thinning["thinned_tax_units_taking_up"]
    entry = receipt["unsubsidized_take_up"]
    assert entry["anchored_buyer_tax_units"] == kept
    assert entry["buyers_without_take_up"] == 0
    gate = acs_local_aca_take_up_signal_gate(result, receipt=receipt)
    assert gate.passed, gate.failures
    assert gate.details["unsubsidized_thinned_states"] == ["06", "36", "48"]
    assert {row["status"] for row in gate.details["unsubsidized_binding_states"]} == {
        "anchors_thinned"
    }
    assert {row["status"] for row in gate.details["binding_states"]} == {
        "within_tolerance"
    }


def test_a_thinned_state_delivers_its_residual_within_the_tolerance() -> None:
    """With enough anchors the keep draw's noise is small: each thinned state
    delivers its residual recipient count within the grade's tolerance."""

    large = _frame(n_acs=12_000, seed=4)
    staged = _with_reported_anchor(large, set(_eligible_acs_units(large)))
    _measured, first = _assign(staged, _targets(large, fraction=0.0))

    result, receipt = _assign(staged, _as_tables(first, 0.9, key="acs_capacity"))

    assert _thinning(receipt)["thinned_states"] == ["06", "36", "48"]
    for row in receipt["tables"][CMS]["states"]:
        assert row["residual"] > 0
        assert abs(row["acs_delivered"] - row["residual"]) <= 0.02 * row["residual"]


def test_the_anchor_keep_draw_is_keyed_on_the_record(frame) -> None:
    """Renumbered tax units keep the same anchors; another seed keeps others.
    (A frame's tax units are sorted by id, so the row order of the keep draw
    itself is tested on the shared helper.)"""

    every = set(_eligible_acs_units(frame))
    staged = _with_reported_anchor(frame, every)
    _measured, first = _assign(staged, _targets(frame, fraction=0.0))
    tables = _as_tables(first, 0.5, key="acs_capacity")
    result, receipt = _assign(staged, tables)
    acs = _acs_units(frame)

    shift = 10_000
    units = staged.table("tax_unit").copy()
    units.loc[acs, "tax_unit_id"] += shift
    person = staged.table("person").copy()
    moved = person[spine_column("person")].eq(ACS_2024_1YR_SPINE)
    person.loc[moved, "person_tax_unit_id"] += shift
    renumbered = Frame(
        {
            **{entity: staged.table(entity) for entity in staged.entities},
            "tax_unit": units,
            "person": person,
        },
        staged.schema,
        {"household": staged.weights_for("household")},
    )
    again, again_receipt = _assign(renumbered, tables)
    assert (
        again.table("tax_unit").loc[acs, TAKE_UP].tolist()
        == result.table("tax_unit").loc[acs, TAKE_UP].tolist()
    )
    assert _thinning(again_receipt)["states"] == _thinning(receipt)["states"]

    other, other_receipt = _assign(staged, tables, seed=8)
    assert _takers(other) != _takers(result)
    assert [row["keep_probability"] for row in _thinning(other_receipt)["states"]] == (
        pytest.approx([row["keep_probability"] for row in _thinning(receipt)["states"]])
    )


def test_thinning_leaves_donor_rows_and_stored_acs_true_alone(frame) -> None:
    """Donor cells keep their stored values, a donor person's anchor cell is
    not read, and a stored ACS take-up True stands even where every reported
    anchor is released."""

    candidates = _eligible_acs_units(frame)
    stored, reported = candidates[:6], set(candidates[6:])
    units = frame.table("tax_unit").copy()
    flags = units[TAKE_UP].astype(object)
    flags[units["tax_unit_id"].isin(stored).to_numpy()] = True
    units[TAKE_UP] = flags
    staged = _with_reported_anchor(_with_tax_unit(frame, units), reported)
    person = staged.table("person").copy()
    donor_persons = person[spine_column("person")].eq(ASEC_PUF_DONOR_SPINE)
    person.loc[donor_persons, ANCHOR] = True
    staged = Frame(
        {
            entity: person if entity == "person" else staged.table(entity)
            for entity in staged.entities
        },
        staged.schema,
        {"household": staged.weights_for("household")},
    )

    # Every residual is 0: the reported anchors are all released.
    result, receipt = _assign(staged, _targets(frame, fraction=0.0))

    after = result.table("tax_unit")
    donor = ~_acs_units(frame)
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert after.loc[donor, column].tolist() == units.loc[donor, column].tolist()
    assert _takers(result) == set(stored)
    thinning = _thinning(receipt)
    assert thinning["thinned_tax_units"] == len(reported)
    assert thinning["anchor_tax_units"] == len(reported)
    assert {row["keep_probability"] for row in thinning["states"]} == {0.0}
    assert sum(row["stored_true_mass"] for row in thinning["states"]) > 0
    assert receipt["anchor"]["stored_true_tax_units"] == len(stored)
    assert receipt["anchor"]["anchored_tax_units"] == len(stored)


# ---------------------------------------------------------------------------
# Results are built without copying the input frame's tables (2.2 · 5).

#: ``frame_contents_sha256`` of the fixture's assigned and recorded results,
#: measured before the stage stopped copying every table. The fixture's
#: floats are rounded so the digests are the same on every platform.
#: microcosm#2019 changes the stage's outputs, which moves both digests;
#: main's code, which copies every table, gives the same values.
#: microcosm#2373 moves both again, by the full-price stayers' yes alone.
_ACA_TAKE_UP_ASSIGNED_SHA256 = (
    "e69a18fa314569cdf4a9ea5a78c70e92e49939f2f68e2025148609955cd238e2"
)
_ACA_TAKE_UP_RECORDED_SHA256 = (
    "e69a18fa314569cdf4a9ea5a78c70e92e49939f2f68e2025148609955cd238e2"
)
#: Both digests before microcosm#2373.
_ACA_TAKE_UP_WITHOUT_STAYERS_SHA256 = (
    "a55d9d2b0843c7ac10566b3f6094defea095ec7eb60e1cc7926b7662d615e1ad"
)


def _aca_take_up_input() -> Frame:
    return with_receipts(with_platform_independent_floats(_frame()))


def _aca_take_up_input_and_results() -> tuple[Frame, Frame, Frame]:
    """The input frame, the assigned result and the recorded result."""

    frame = _aca_take_up_input()
    assigned, receipt = _assign(frame, excess_state="48")
    recorded = with_recorded_acs_local_aca_take_up(
        frame,
        acs_local_aca_take_up_assignment(assigned),
        assigned_sha256=receipt["assigned_sha256"],
    )
    return frame, assigned, recorded


def test_aca_take_up_results_share_the_inputs_unchanged_columns() -> None:
    frame, assigned, recorded = _aca_take_up_input_and_results()

    for result in (assigned, recorded):
        assert frame_columns_in_other_memory(result, frame) == {}
        assert result.mass_log == frame.mass_log
        assert result.metadata == frame.metadata
    # The steps leave their input as a fresh build of the same fixture.
    assert frame_contents_sha256(frame) == frame_contents_sha256(_aca_take_up_input())


def test_aca_take_up_result_contents_are_unchanged() -> None:
    _, assigned, recorded = _aca_take_up_input_and_results()

    assert frame_contents_sha256(assigned) == _ACA_TAKE_UP_ASSIGNED_SHA256
    assert frame_contents_sha256(recorded) == _ACA_TAKE_UP_RECORDED_SHA256


def test_only_the_full_price_stayers_yes_differs_from_before_the_stay_rule() -> None:
    """With the yes set to no on the ACS stayers, both results are what the
    stage gave before microcosm#2373, to the last bit: no draw, reference
    column, take-up flag, plan ratio or buyer without a credit moved."""

    _, assigned, recorded = _aca_take_up_input_and_results()

    for result in (assigned, recorded):
        units = result.table("tax_unit")
        stayers = us_aca_full_price_stayers(units) & _acs_units(result)
        assert stayers.any()
        yes = units[UNSUBSIDIZED].to_numpy(copy=True)
        yes[stayers] = False
        without = result.with_columns("tax_unit", **{UNSUBSIDIZED: yes})
        assert frame_contents_sha256(without) == _ACA_TAKE_UP_WITHOUT_STAYERS_SHA256
