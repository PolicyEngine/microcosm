"""Synthetic NZ Jobseeker Support bookings after rates and receipt assignment."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from microcosm.build.transport.compose import load_transport_spec
from microcosm.build.transport.money_kernels import (
    MONEY_ANNUAL_TRANSFERS,
    MONEY_MINOR_UNITS,
)
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.adapters.axiom import NZ_SCHEMA
from microcosm.frame.rules_kernels import SimulateSolveZeroKernel
from test_support.microcosm_build.nz_msd_gross_up import (
    ScheduleFixtureEngine,
    _node,
    exact_inverse,
    exact_tax,
    schedule_fixture,
)
from test_support.microcosm_frame.kernels import _context


def _partner_frame(weekly_cents, recipients):
    ids = list(weekly_cents)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "partner_person_id": ids[::-1],
            "person_family_id": 31,
            "person_household_id": 72,
            "jobseeker_support_net_weekly_payment": [
                weekly_cents[i] / 100 for i in ids
            ],
            "receives_jobseeker_support": [i in recipients for i in ids],
            "sole_parent_support_net_weekly_payment": 0.0,
            "supported_living_payment_net_weekly_payment": 0.0,
            "sole_parent_support_annual_gross": 0.0,
            "supported_living_payment_annual_gross": 0.0,
            "nz_super_weekly_amount_before_tax_cents": 0,
            "receives_sole_parent_support": False,
            "receives_supported_living_payment": False,
            "receives_nz_super": False,
        }
    )
    return Frame(
        {
            "person": person,
            "family": pd.DataFrame({"family_id": [31]}),
            "household": pd.DataFrame({"household_id": [72]}),
        },
        NZ_SCHEMA,
        {"household": Weights(np.ones(1), WeightKind.DESIGN)},
    )


@pytest.mark.parametrize(
    "recipients", [(903, 217), (903,), (217,)], ids=["both", "903", "217"]
)
def test_jobseeker_gross_up_books_each_receiving_partner_once(recipients):
    """Keep both nets positive even when only one partner receives a transfer."""
    weekly_cents = {903: 21_543, 217: 41_827}
    frame = _partner_frame(weekly_cents, recipients)
    spec = load_transport_spec("nz")
    rows = {row["id"]: row for row in spec["resources"]["benefit_gross_up"]["nodes"]}
    engine = ScheduleFixtureEngine()
    engine_ref = "msd-schedule-fixture"
    solver = SimulateSolveZeroKernel({engine_ref: engine})
    ids = frame.table("person")["person_id"]
    for node_id, kernel in (
        ("nz.benefits.net_cents", MONEY_MINOR_UNITS),
        ("nz.gross_up.jobseeker_support", solver),
        ("nz.gross_up.annual_cents", MONEY_MINOR_UNITS),
        ("nz.benefits.annual_transfers", MONEY_ANNUAL_TRANSFERS),
    ):
        node = _node(rows[node_id], spec, engine_ref)
        assert node.kernel == kernel.ref
        result = kernel.run(_context(frame, node, weighted_entities=("household",)))
        columns = {}
        for (entity, column), values in result.columns.items():
            assert entity == "person"
            columns[column] = ids.map(values)
        frame = frame.with_columns("person", **columns)
    assert engine.calls > 0

    brackets = schedule_fixture()
    by_id = frame.table("person").set_index("person_id")
    expected_total = 0
    for person_id, net in weekly_cents.items():
        assert by_id.at[person_id, "jobseeker_support_net_weekly_payment_cents"] == net
        expected_gross = round(100 * exact_inverse(Fraction(52 * net, 100), brackets))
        gross_cents = by_id.at[person_id, "jobseeker_support_annual_gross_cents"]
        assert gross_cents == expected_gross
        gross = Fraction(int(gross_cents), 100)
        assert round(100 * (gross - exact_tax(gross, brackets))) == 52 * net

        expected_transfer = expected_gross if person_id in recipients else 0
        transfer = by_id.at[person_id, "jobseeker_support_annual_gross_transfer_cents"]
        assert transfer == expected_transfer
        expected_total += expected_transfer

    transfers = by_id.filter(regex="_annual_gross_transfer_cents$")
    assert transfers.to_numpy().sum() == expected_total
