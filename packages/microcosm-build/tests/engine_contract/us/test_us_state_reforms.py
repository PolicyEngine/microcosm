"""The state bills in ``us/state_reforms.json`` against the installed engine."""

from __future__ import annotations

from microcosm.build.us_runtime.reform_validation import state_reform_specs

_KS_BASE_AMOUNT = "gov.states.ks.tax.income.deductions.standard.base_amount"


def test_ks_hb2629_sets_every_filing_status_the_engine_has() -> None:
    """The bill's reform changes each status's base standard deduction, and it
    keeps the engine's rule that a surviving spouse gets the
    head-of-household amount (policyengine-us 2.239.23). A bump that adds a
    status or separates the two amounts fails here, so the bill is read again.
    """
    from policyengine_us import CountryTaxBenefitSystem

    (spec,) = (
        spec for spec in state_reform_specs(period=2026) if spec.id == "state.ks.hb2629"
    )
    enacted = CountryTaxBenefitSystem().parameters.get_child(_KS_BASE_AMOUNT)
    base = {status: node("2026-01-01") for status, node in enacted.children.items()}
    reform = {
        path.removeprefix(f"{_KS_BASE_AMOUNT}."): amount
        for path, change in spec.parameter_changes.items()
        for amount in change.values()
    }
    assert set(reform) == set(base)
    assert base["SURVIVING_SPOUSE"] == base["HEAD_OF_HOUSEHOLD"] == 6_180
    assert reform["SURVIVING_SPOUSE"] == reform["HEAD_OF_HOUSEHOLD"] == 6_480
    assert all(reform[status] > base[status] for status in base)
