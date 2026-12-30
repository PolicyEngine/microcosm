"""Synthetic local TANF assignment, count gate and export replay."""

import numpy as np
import pandas as pd
import pytest

from microcosm.build.stochastic_assignment import stable_identity_uniform
from microcosm.build.us_runtime.acs_local_tanf_take_up import (
    ACS_LOCAL_TANF_TAKE_UP_COLUMN,
    acs_local_tanf_take_up_assignment,
    acs_local_tanf_take_up_signal_gate,
    with_acs_local_tanf_take_up,
    with_recorded_acs_local_tanf_take_up,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_local_gate_thresholds import (
    with_declared_thresholds,
)

FLAG = ACS_LOCAL_TANF_TAKE_UP_COLUMN
WAGES = "employment_income_before_lsr"
GATE = with_declared_thresholds(
    acs_local_tanf_take_up_signal_gate, "us_local_snap_take_up_materialize"
)


def _pool():
    """Donors first. Housing unit 3 holds units 3 and 4, PAP on a second member."""
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 11),
            "person_household_id": [1, 2, 3, 3, 3, 4, 5, 6, 7, 8],
            "person_spm_unit_id": [1, 2, 3, 3, 4, 5, 6, 7, 8, 9],
            "SPORDER": [1, 1, 3, 1, 2, 1, 1, 1, 1, 1],
            "AGEP": 29,
            "PAP": [0, 0, 0, 50, 30, 0, 0, 10, 0, 0],
            WAGES: [0, 0, 900, 0, 20, 0, 10, 0, 0, 0],
            "self_employment_income_before_lsr": [0, 0, 0, 0, 0, 20, 0, 0, 0, 0],
        }
    )
    units = pd.DataFrame(
        {
            "spm_unit_id": np.arange(1, 10),
            FLAG: [True, True, False, False, False, False, True, False, False],
            "receives_tanf": False,
        }
    )
    households = pd.DataFrame(
        {
            "household_id": np.arange(1, 9),
            "SERIALNO": list("abcdefgh"),
            "state_fips": [6, 36, 6, 6, 6, 36, 48, 6],
        }
    )
    tables = {"person": person, "spm_unit": units, "household": households}
    for entity, table in tables.items():
        table[spine_column(entity)] = np.where(
            table.index < 2, ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE
        )
    for entity in US_SCHEMA.entities:
        if entity not in tables:
            person[f"person_{entity}_id"] = person.person_id
            tables[entity] = pd.DataFrame({f"{entity}_id": person.person_id})
    weights = Weights(np.array([4, 3, 2, 1, 1, 1, 2, 1], float), WeightKind.CALIBRATED)
    return Frame(tables, US_SCHEMA, {"household": weights})


def _assign(frame, ca=4.5, reviewed=(), seed=13):
    calls = []

    def shares(mask, overrides):
        assert not overrides
        ids = frame.table("person").loc[mask, "person_spm_unit_id"].unique()
        calls.append(ids.tolist())
        return pd.Series({i: {1: 0.25, 4: 0.25, 9: 0}.get(i, 1.0) for i in ids})

    result = with_acs_local_tanf_take_up(
        frame,
        state_targets=pd.DataFrame({"state_fips": [6, 36, 48], "target": [ca, 3, 5]}),
        seed=seed,
        benefit_month_share=shares,
        reviewed_income_nulls=reviewed,
    )
    assert calls == [[1, 2], list(range(3, 10))]
    return result


def test_donors_month_shares_rank_shortfall_and_off_domain():
    pool = _pool()
    result, receipt = _assign(pool)
    ca, ny, tx = receipt["states"]
    assert ca["donor_families"] == 1
    assert ca["domain_families"] == 4.5
    assert ca["assigned_families"] == ca["residual_target"] == 3.5
    assert ca["assigned_pap"] == 2
    assert ca["assigned_no_pap"] == 1
    assert ca["full_state_rate"] == 4.5 / 5.5
    assert ny["assigned_units"] == ny["residual_target"] == 0
    assert ny["changed_units"] == 1
    assert tx["short"] and tx["shortfall_families"] == 3
    assert tx["assigned_families"] == 2
    outside = stable_identity_uniform(f"{ACS_2024_1YR_SPINE}:h:1", seed=13, salt=FLAG)
    units = result.table("spm_unit")
    assert units[FLAG].tolist() == [
        True,
        True,
        True,
        True,
        False,
        True,
        False,
        True,
        outside < 4.5 / 5.5,
    ]
    assert ca["changed_units"] == 3 + int(outside < 4.5 / 5.5)
    assert not units.receives_tanf.any()
    assert not pool.table("spm_unit")[FLAG].iloc[2]
    assert GATE(result, receipt=receipt).passed
    tx["shortfall_families"] = 0
    assert not GATE(result, receipt=receipt).passed


@pytest.mark.parametrize(
    ("ca", "large_first", "small_first"),
    [
        (2.0, [False, False], [False, True]),
        (2.1, [True, False], [False, True]),
        (3.25, [True, False], [True, True]),
    ],
)
def test_pap_is_priority_only_and_the_draw_breaks_ties(ca, large_first, small_first):
    """Units 3 (2 families) and 4 (0.5) report PAP. Their draws decide who is
    first, never their serial numbers, which sort group quarters before homes."""
    orders = set()
    for seed in range(12):
        result, _ = _assign(_pool(), ca, seed=seed)
        large, small = (
            stable_identity_uniform(
                f"{ACS_2024_1YR_SPINE}:c:{order}", seed=seed, salt=FLAG
            )
            for order in (1, 2)
        )
        expected = large_first if large < small else small_first
        flags = result.table("spm_unit")[FLAG].tolist()
        assert flags[2:6] == expected + [False, False]
        orders.add(large < small)
    assert orders == {True, False}


def test_per_member_income_and_reviewed_blanks():
    pool = _pool()
    people = pool.table("person").copy()
    people.loc[2, WAGES] = 15
    people.loc[3, WAGES] = np.nan
    people.loc[3, "PAP"] = 0
    frame = pool.replace_tables(person=people)
    with pytest.raises(ValueError, match="Unreviewed"):
        _assign(frame)
    result, _ = _assign(frame, ca=3.5, reviewed=(WAGES,))
    # 15 / 2 comes before 10 / 1.
    assert result.table("spm_unit")[FLAG].tolist()[2:6] == [True, True, False, False]


def test_recorded_tanf_requires_matching_units_and_digest():
    pool = _pool()
    result, receipt = _assign(pool)
    recorded = acs_local_tanf_take_up_assignment(result)
    digest = receipt["assigned_sha256"]
    replay = with_recorded_acs_local_tanf_take_up(
        pool, recorded, assigned_sha256=digest
    )
    pd.testing.assert_frame_equal(result.table("spm_unit"), replay.table("spm_unit"))
    with pytest.raises(ValueError, match="units"):
        with_recorded_acs_local_tanf_take_up(
            pool, recorded.iloc[::-1], assigned_sha256=digest
        )
    recorded.loc[0, FLAG] = False
    with pytest.raises(ValueError, match="digest"):
        with_recorded_acs_local_tanf_take_up(pool, recorded, assigned_sha256=digest)
