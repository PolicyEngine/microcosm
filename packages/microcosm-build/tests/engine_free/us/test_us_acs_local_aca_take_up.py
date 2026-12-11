"""ACS-row ACA take-up and plan ratio for the retained ACS local lane
(microcosm#1720), with stubbed engine pre-pass values."""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime as us_runtime
from microcosm.build.source_runtime import run_source_stage
from microcosm.build.us_runtime.aca_take_up import classify_aca_fpl_band
from microcosm.build.us_runtime.acs_local_aca_take_up import (
    ACS_LOCAL_ACA_STAGE,
    ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
    ACS_LOCAL_ACA_TAKE_UP_GATE_NAME,
    ACS_LOCAL_ACA_TAKE_UP_ISSUE,
    acs_local_aca_take_up_assignment,
    acs_local_aca_take_up_signal_gate,
    with_acs_local_aca_take_up,
    with_recorded_acs_local_aca_take_up,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.frame_contents import (
    frame_columns_in_other_memory,
    frame_contents_sha256,
    with_platform_independent_floats,
    with_receipts,
)

TAKE_UP = "takes_up_aca_if_eligible"
RATIO = "selected_marketplace_plan_benchmark_ratio"
CMS = "cms_aca_aptc_recipients_by_state"
BRONZE = "cms_aca_bronze_aptc_consumers_by_state"
COVERAGE = "has_marketplace_health_coverage_at_interview"
#: The manifest stage's anchor column; staging writes none today.
ANCHOR = "reported_has_subsidized_marketplace_health_coverage_at_interview"
#: The donor stage's outputs that stay on the donor (microcosm#1985):
#: unsubsidized take-up, on its own anchor, and the Option E1 inputs.
UNSUBSIDIZED = "takes_up_unsubsidized_aca_marketplace"
UNSUBSIDIZED_ANCHOR = (
    "reported_has_unsubsidized_marketplace_health_coverage_at_interview"
)
DONOR_ONLY_OUTPUTS = (
    UNSUBSIDIZED,
    "aca_take_up_draw",
    "aca_take_up_reference_probability",
    "aca_take_up_reference_net_premium_share",
    "aca_take_up_reference_coshare",
)
STATES = (6, 36, 48)
#: Stub engine values ride the tax-unit table, so the pre-pass view carries
#: them: eligibility, the credit before the filing gate, the SLCSP, the
#: reported premium and the ACA MAGI as a fraction of the poverty line.
STUB = ("stub_eligible", "stub_credit", "stub_slcsp", "stub_premium", "stub_magi")


def _frame(*, n_donor: int = 300, n_acs: int = 1500, seed: int = 3) -> Frame:
    """Donor persons alone in their units; ACS households of two persons.

    Even ACS households file one return for both persons and odd ones two,
    so a unit's draw key is its lowest ``SPORDER``. Donor units store both
    ACA inputs; ACS units carry them missing.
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
    reads it (microcosm#1905), so the take-up flag does not change it.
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
            "health_insurance_premiums_without_medicare_part_b": units[
                "stub_premium"
            ].to_numpy(),
            "assigned_aca_ptc": credit,
            "weighted_assigned_aca_ptc": credit * household_weight,
            "slcsp": units["stub_slcsp"].to_numpy(),
            "aca_magi_fraction": units["stub_magi"].to_numpy(dtype=np.float64),
        }
    )


def _stub(calls: list | None = None):
    """The pre-pass callable: the stub table plus the fiscal lane's rate."""

    def table(view: Frame, tables) -> pd.DataFrame:
        if calls is not None:
            calls.append(
                {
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
        return values

    return table


def _sums(frame: Frame, *, acs: bool) -> dict[str, float]:
    """Per state, the CMS people one set of rows delivers (ACS: at most)."""

    units = frame.table("tax_unit")
    rows = units[spine_column("tax_unit")].eq(ACS_2024_1YR_SPINE).to_numpy()
    if not acs:
        rows = ~rows
    flags = (
        np.ones(len(units), dtype=bool)
        if acs
        else units[TAKE_UP]
        .where(pd.Series(rows, index=units.index), False)
        .astype(bool)
        .to_numpy()
    )
    values = _unit_values(frame)
    chosen = rows & flags & values["is_aca_ptc_eligible"].to_numpy()
    summed = (
        pd.Series(np.where(chosen, values["tax_unit_weight"], 0.0))
        .groupby(values["state_fips"].to_numpy())
        .sum()
    )
    return {str(state): float(value) for state, value in summed.items()}


def _targets(
    frame: Frame, *, fraction: float = 0.4, excess_state: str | None = None
) -> dict[str, pd.DataFrame]:
    """The CMS count whose donor residual is ``fraction`` of the ACS capacity.

    In ``excess_state`` the count sits below the donor contribution.
    """

    donor, capacity = _sums(frame, acs=False), _sums(frame, acs=True)
    rows = []
    for state in (f"{code:02d}" for code in STATES):
        base = donor.get(state, 0.0)
        target = (
            0.5 * base
            if state == excess_state
            else base + fraction * capacity.get(state, 0.0)
        )
        rows.append({"state_fips": state, "target": target})
    return {CMS: pd.DataFrame(rows)}


def _assign(frame: Frame, tables=None, *, seed: int = 7, calls=None, **kwargs):
    return with_acs_local_aca_take_up(
        frame,
        seed=seed,
        target_tables=_targets(frame, **kwargs) if tables is None else tables,
        aca_tax_units=_stub(calls),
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
    assert receipt["operations"] == [
        "aggregate_person_to_tax_unit",
        "prepare_aca_fpl_fill_draws",
        "assign_binary_from_rate",
        "calibrate_binary_assignment",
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
    assert receipt["take_up"]["filled_rows"] == int(acs.sum())
    assert receipt["take_up"]["unfilled_acs_rows"] == 0
    assert receipt["plan_ratio"]["unfilled_acs_rows"] == 0
    # Only units eligible with a positive credit take up.
    values = _unit_values(result)
    eligible = values["is_aca_ptc_eligible"].to_numpy()
    assert not (flags.to_numpy() & ~eligible[acs]).any()


def test_takers_get_the_clipped_premium_ratio_and_others_the_benchmark(
    frame, assigned
) -> None:
    result, _ = assigned
    acs = _acs_units(frame)
    units = result.table("tax_unit").loc[acs]
    values = _unit_values(result)
    values = values.loc[acs]
    takers = units[TAKE_UP].astype(bool).to_numpy()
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
    assert acs_units[RATIO].eq(1.0).all()
    # And the ACS pass is given the residuals, which its rate reads.
    assert acs_call["tables"][CMS]["target"].sum() < tables[CMS]["target"].sum()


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
    acs = _acs_units(frame)
    units = frame.table("tax_unit").copy()
    values = _unit_values(frame)
    eligible = values["is_aca_ptc_eligible"].to_numpy()
    acs_eligible = np.flatnonzero(acs & eligible)
    anchor, excluded = acs_eligible[:5], acs_eligible[5:10]
    flags = units[TAKE_UP].astype(object)
    flags.iloc[anchor] = True
    flags.iloc[excluded] = False
    units[TAKE_UP] = flags
    ratio = units[RATIO].astype(float)
    ratio.iloc[excluded] = 0.9
    units[RATIO] = ratio
    stored = _with_tax_unit(frame, units)

    result, receipt = _assign(stored, _targets(frame, fraction=0.0))

    after = result.table("tax_unit")
    assert after[TAKE_UP].iloc[anchor].astype(bool).all()
    assert not after[TAKE_UP].iloc[excluded].astype(bool).any()
    assert after[RATIO].iloc[excluded].tolist() == [0.9] * 5
    assert receipt["anchor"]["stored_true_tax_units"] == 5
    assert receipt["take_up"]["preserved_acs_rows"] == 10
    assert receipt["take_up"]["stored_false_rows_kept"] == 5
    # Every residual is 0, so only the anchors take up.
    assert int(after.loc[acs, TAKE_UP].astype(bool).sum()) == 5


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
    draw on another FPL column, or a draw from another column."""

    stage = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    ops = stage.operations
    kinds = [operation.kind for operation in ops]
    prepare = kinds.index("prepare_aca_fpl_fill_draws")
    assign = kinds.index("assign_binary_from_rate")

    def replaced(index: int, **parameters) -> tuple:
        operation = dataclasses.replace(
            ops[index], parameters={**ops[index].parameters, **parameters}
        )
        return (*ops[:index], operation, *ops[index + 1 :])

    joint = dataclasses.replace(
        ops[-1], kind="calibrate_binary_assignment_joint_targets"
    )
    for operations in (
        (*ops, joint),
        replaced(prepare, fpl_column="fpl_fraction"),
        replaced(assign, draw="another_draw"),
    ):
        changed = dataclasses.replace(stage, operations=tuple(operations))
        monkeypatch.setattr(
            us_runtime,
            "US_SOURCE_MANIFEST",
            SimpleNamespace(stage_map=lambda changed=changed: {stage.stage: changed}),
        )
        with pytest.raises(ValueError, match="review this stage"):
            _assign(frame)


def test_the_donor_only_steps_are_skipped_on_acs_rows(frame, assigned) -> None:
    """microcosm#1985: the donor stage's unsubsidized take-up and Option E1
    steps run on the donor only. The stage skips exactly those three steps,
    keeps the subsidized anchor and the take-up flag's draw stream, and
    leaves the donor-only columns to the registered fills."""

    result, receipt = assigned
    rows = receipt["donor_only_operations"]
    assert [(row["kind"], row["output"]) for row in rows] == [
        ("assign_binary_from_rate", UNSUBSIDIZED),
        ("calibrate_binary_assignment", UNSUBSIDIZED),
        ("derive_aca_price_response_inputs", ""),
    ]
    stage = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    kinds = [operation.kind for operation in stage.operations]
    assert all(kinds[row["index"]] == row["kind"] for row in rows)
    assert len(receipt["operations"]) == len(kinds) - len(rows) == 7
    assert receipt["draw_stream"] == f"aca:{TAKE_UP}"
    assert receipt["anchor"]["column"] == ANCHOR
    units = frame.table("tax_unit")
    out = result.table("tax_unit")
    for column in DONOR_ONLY_OUTPUTS:
        if column in units:
            pd.testing.assert_series_equal(
                out[column].reset_index(drop=True),
                units[column].reset_index(drop=True),
            )
        else:
            assert column not in out, column


def test_a_changed_donor_only_output_is_refused(frame, monkeypatch) -> None:
    """The donor-only set is closed: a new donor output, or a donor-only one
    gone, stops here until this stage is reviewed (microcosm#1985)."""

    stage = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    for outputs in (
        (*stage.outputs, "aca_take_up_other"),
        tuple(name for name in stage.outputs if name != "aca_take_up_draw"),
    ):
        changed = dataclasses.replace(stage, outputs=outputs)
        monkeypatch.setattr(
            us_runtime,
            "US_SOURCE_MANIFEST",
            SimpleNamespace(stage_map=lambda changed=changed: {stage.stage: changed}),
        )
        with pytest.raises(ValueError, match="review this stage"):
            _assign(frame)


def test_a_changed_donor_only_step_is_refused(frame, monkeypatch) -> None:
    """The skipped steps are closed too, with the outputs and the kept steps
    unchanged: the E1 derivation gone or doubled, the unsubsidized steps
    reordered, the three moved together to another place among the kept steps,
    or a skipped step naming another draw, anchor or take-up flag stops at the
    donor-only check until this stage is reviewed (microcosm#1985)."""

    stage = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    ops = stage.operations
    unsubsidized = [
        index
        for index, operation in enumerate(ops)
        if UNSUBSIDIZED
        in (
            operation.parameters.get("output"),
            operation.parameters.get("variable"),
        )
    ]
    assign, calibrate = unsubsidized
    (derive,) = [
        index
        for index, operation in enumerate(ops)
        if operation.kind == "derive_aca_price_response_inputs"
    ]

    def replaced(index: int, **parameters) -> tuple:
        operation = dataclasses.replace(
            ops[index], parameters={**ops[index].parameters, **parameters}
        )
        return (*ops[:index], operation, *ops[index + 1 :])

    swapped = list(ops)
    swapped[assign], swapped[calibrate] = ops[calibrate], ops[assign]
    skipped = (ops[assign], ops[calibrate], ops[derive])
    kept = [
        ops[index]
        for index in range(len(ops))
        if index not in {assign, calibrate, derive}
    ]
    (prepare,) = [
        position
        for position, operation in enumerate(kept)
        if operation.kind == "prepare_aca_fpl_fill_draws"
    ]
    for operations in (
        (*ops[:derive], *ops[derive + 1 :]),
        (*ops, ops[derive]),
        tuple(swapped),
        (*kept[: prepare + 1], *skipped, *kept[prepare + 1 :]),
        (*kept, *skipped),
        replaced(assign, draw="another_draw"),
        replaced(calibrate, preserve_true_anchor="another_anchor"),
        replaced(derive, base_draw="aca_fill_draw"),
        replaced(derive, fill_draw="stable_tax_unit_draw"),
        replaced(derive, subsidized_anchor="another_anchor"),
        replaced(derive, unsubsidized_anchor="another_anchor"),
        replaced(derive, takes_up_subsidized="another_flag"),
    ):
        changed = dataclasses.replace(stage, operations=tuple(operations))
        assert changed.outputs == stage.outputs
        monkeypatch.setattr(
            us_runtime,
            "US_SOURCE_MANIFEST",
            SimpleNamespace(stage_map=lambda changed=changed: {stage.stage: changed}),
        )
        with pytest.raises(ValueError, match="donor-only steps are"):
            _assign(frame)


def test_the_acs_person_table_never_reads_the_unsubsidized_anchor(
    frame, monkeypatch
) -> None:
    """The skipped steps' anchor leaves the stage's person aggregation too
    (microcosm#1985), so the ACS person table never fills it from the
    deprecated coverage alias; the manifest stage itself is unchanged."""

    seen = []

    def spy(stage, *, tables, **kwargs):
        seen.append((stage, tables["cps_person"].columns.tolist()))
        return run_source_stage(stage, tables=tables, **kwargs)

    monkeypatch.setattr(
        "microcosm.build.us_runtime.acs_local_aca_take_up.run_source_stage", spy
    )
    _assign(frame)
    ((stage, person_columns),) = seen
    assert UNSUBSIDIZED_ANCHOR not in person_columns
    (aggregation,) = [
        operation
        for operation in stage.operations
        if operation.kind == "aggregate_person_to_tax_unit"
    ]
    assert UNSUBSIDIZED_ANCHOR not in aggregation.parameters["aggregates"]
    assert ANCHOR in aggregation.parameters["aggregates"]
    kinds = [operation.kind for operation in stage.operations]
    assert "derive_aca_price_response_inputs" not in kinds
    assert stage.outputs == ACS_LOCAL_ACA_TAKE_UP_COLUMNS
    manifest = us_runtime.US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    assert UNSUBSIDIZED_ANCHOR in manifest.operations[0].parameters["aggregates"]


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
    units = frame.table("tax_unit").drop(columns=[TAKE_UP])
    with pytest.raises(ValueError, match="universal take-up"):
        _assign(_with_tax_unit(frame, units), tables)


def _with_reported_anchor(frame: Frame, units: set) -> Frame:
    """The frame with the anchor column True for every member of ``units``."""

    person = frame.table("person").copy()
    person[ANCHOR] = person["person_tax_unit_id"].isin(units).to_numpy()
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


def _takers(result: Frame) -> set:
    units = result.table("tax_unit")
    acs = _acs_units(result)
    flags = units.loc[acs, TAKE_UP].astype(bool).to_numpy()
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
    assert set(gate.details["anchor_excess_states"]) == {CMS}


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
_ACA_TAKE_UP_ASSIGNED_SHA256 = (
    "03e8c80e8185c703ea42cde5ecbdc333edbacbd188ec08d5e55bd04e70d614b5"
)
_ACA_TAKE_UP_RECORDED_SHA256 = (
    "03e8c80e8185c703ea42cde5ecbdc333edbacbd188ec08d5e55bd04e70d614b5"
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
