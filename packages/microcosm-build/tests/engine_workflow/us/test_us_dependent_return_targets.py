"""Independent return-by-return checks of the IRS target materializer."""

from functools import cache
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.stochastic_assignment import stable_identity_uniform
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    ACA_INPUTS,
    _soi,
)

AGI = "adjusted_gross_income"
WAGES = "employment_income"
TAX = "income_tax_after_nonrefundable_credits"
NET = {
    "business_net_income_less_loss",
    "partnership_and_s_corp_net_income_less_loss",
    "rent_and_royalty_net_income_less_loss",
}
SOURCES = (
    "count",
    AGI,
    WAGES,
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "ordinary_dividends",
    "qualified_dividends",
    "ira_distributions",
    "taxable_pension_income",
    "unemployment_compensation",
    "capital_gains_gross",
    "capital_gains_distributions",
    "capital_gains_losses",
    "exempt_interest",
    "non_sch_d_capital_gains",
    "limited_capital_loss",
    "business_net_profits",
    "business_net_losses",
    "partnership_income",
    "partnership_losses",
    "partnership_and_s_corp_income",
    "partnership_and_s_corp_losses",
    "partnership_and_s_corp_income",
    "partnership_and_s_corp_losses",
    "s_corp_income",
    "s_corp_losses",
    "rent_and_royalty_net_income",
    "rent_and_royalty_net_losses",
    "estate_income",
    "estate_losses",
    "traditional_ira_deduction",
    "taxable_income",
    "income_tax_before_credits",
    TAX,
    *sorted(NET),
)
FILTERS = {
    "all": {},
    "low": {"agi_upper_bound": "50000"},
    "high": {"agi_lower_bound": "50000"},
    "tx": {"state_fips": "48"},
    "single": {"filing_status": "Single"},
    "joint": {"filing_status": "Married Filing Jointly/Surviving Spouse"},
}


@pytest.fixture(scope="module")
def shared():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[5] / "tools"))
        import report_us_tax_items

        yield report_us_tax_items


def _frame(rows, states):
    person = pd.DataFrame(rows).fillna(0)
    tables = {"person": person}
    for entity in ("household", "tax_unit", "family", "marital_unit", "spm_unit"):
        key = entity + "_id"
        tables[entity] = pd.DataFrame({key: person["person_" + key].unique()})
    tables["household"]["state_fips"] = states
    tables["tax_unit"] = tables["tax_unit"].assign(
        **ACA_INPUTS, would_file_taxes_voluntarily=False
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(len(states)), WeightKind.DESIGN)},
    )


def homes(n=200):
    """The first ten homes exercise the individual edge cases in order."""
    rng = np.random.default_rng(2444)
    rows = []
    states = []
    for i in range(1, n + 1):
        case = i if i <= 10 else int(rng.integers(1, 14))
        states.append(48 if i <= 10 else int(rng.choice([48, 12])))
        for j in range(4 if case == 7 else 3):
            child = j >= 2
            wage = {1: 5000, 3: 0, 9: 0}.get(case, 18000)
            row = dict(
                person_id=10 * i + j,
                person_household_id=i,
                person_tax_unit_id=i,
                person_family_id=i,
                person_spm_unit_id=i,
                person_marital_unit_id=10 * i + max(0, j - 1),
                tax_unit_role_input=("HEAD", "SPOUSE", "DEPENDENT", "DEPENDENT")[j],
                age={9: 70, 10: 22}.get(case, 17) if child else 44 + j,
                is_full_time_college_student=child and case == 10,
                employment_income_before_lsr=(
                    wage if child else 0 if case == 8 else (100000, 60000)[j]
                ),
                taxable_interest_income=2000 if child and case == 3 else 0,
                taxable_private_pension_income=8000 if child and case == 9 else 0,
            )
            if j != 1:
                if case in (4, 5):
                    row["long_term_capital_gains_before_response"] = (
                        -7000 if child else 6000 if case == 4 else -8000
                    )
                if case == 6:
                    row["self_employment_income_before_lsr"] = -500 if child else 2000
                if case == 11:
                    row.update(
                        tax_exempt_interest_income=250,
                        qualified_dividend_income=120,
                        non_qualified_dividend_income=50,
                        non_sch_d_capital_gains=300,
                        taxable_ira_distributions=350,
                        traditional_ira_contributions_desired=200,
                        unemployment_compensation=125,
                    )
                if case >= 12:
                    sign = 1 if (case == 12) == child else -1
                    row.update(
                        partnership_income=sign * 1600,
                        s_corp_income=-sign * 400,
                        estate_income=sign * 800,
                        rental_income=-sign * 500,
                        farm_rent_income=sign * 120,
                    )
            rows.append(row)
    return _frame(rows, states)


def specs(release):
    return tuple(
        _soi(
            f"{source}_{group}_{mode}",
            source,
            **filters,
            measure_mode=mode,
        )
        for source in SOURCES
        for group, filters in FILTERS.items()
        for mode in ("sum", "indicator_sum")
    ) + tuple(
        _soi(source, source)
        for source in release.SOI_VARIABLE_MAP
        if source not in SOURCES
    )


def columns(release, frame, targets, share=None, simulate=None):
    kwargs = {}
    if share is not None:
        kwargs["dependent_voluntary_filing_share"] = share
        if simulate is not None:
            kwargs.update(simulate_dependents=simulate, dependent_year=2023)
    engine = (simulate or release._input_batch_engine)(frame)
    return release._base_simulation_household_columns(
        frame,
        targets,
        simulation=engine,
        system=engine.tax_benefit_system,
        **kwargs,
    )


def test_couples_and_separate_limits(shared):
    frame = homes(10)
    targets = tuple(_soi(s, s) for s in SOURCES) + (
        _soi("low", "count", agi_upper_bound="50000"),
    )

    def simulate(batch):
        return shared.simulation_for_year(batch, 2023, check_formula_inputs=False)

    old, required, upper = (
        columns(shared.release, frame, targets, share, simulate)
        for share in (None, 0, 1)
    )
    assert old["count"][:3].tolist() == [1, 1, 1]
    assert old[AGI][:3].tolist() == [160000] * 3
    assert old[WAGES][:3].tolist() == [165000, 178000, 160000]
    assert required["count"].tolist() == [1, 2, 2, 2, 2, 2, 3, 1, 2, 2]
    assert required[AGI][:3].tolist() == [160000, 178000, 162000]
    assert required[WAGES][:3].tolist() == [160000, 178000, 160000]
    assert required["low"][:3].tolist() == [0, 1, 1]
    assert required[TAX][:3].tolist() == [19221, 19636, 19296]
    assert upper["count"][:3].tolist() == [2, 2, 2]
    assert upper[AGI][:3].tolist() == [165000, 178000, 162000]
    assert upper[WAGES][:3].tolist() == [165000, 178000, 160000]
    assert required["capital_gains_gross"][3] == 6000
    assert required["limited_capital_loss"][3:5].tolist() == [3000, 6000]
    assert required["business_net_profits"][5] == 2000
    assert required["business_net_losses"][5] == 500
    assert required[WAGES][6:8].tolist() == [196000, 18000]
    assert required["taxable_pension_income"][8] == 8000
    assert required[WAGES][9] == 178000


def _one_return(release, state, facts, dependent):
    """Run one return alone. Parents keep their dependents for credits."""
    people = []
    for j, record in enumerate(facts):
        person = dict(record)
        person.update(
            person_id=j + 1,
            person_household_id=1,
            person_tax_unit_id=1,
            person_family_id=1,
            person_spm_unit_id=1,
            person_marital_unit_id=max(1, j),
        )
        if dependent:
            person.update(
                tax_unit_role_input="HEAD",
                claimable_as_dependent_on_another_return=True,
                claimed_as_dependent_on_another_return=True,
            )
        people.append(person)
    sim = release._input_batch_engine(_frame(people, [state]))

    def amount(name):
        # One tax unit. For a person variable read at most its first two
        # members, the couple, or just one for a dependent filing alone.
        return sum(float(v) for v in np.asarray(sim.calculate(name, 2024))[:2])

    values = {}
    for s in SOURCES:
        if s == "count":
            value = 1
        elif s == TAX:
            difference = amount("income_tax_before_credits") - amount(
                "income_tax_non_refundable_credits"
            )
            value = floor(max(0, difference) + 0.5)
        elif s.startswith("partnership_and_s_corp_"):
            value = amount("partnership_income") + amount("s_corp_income")
        elif s in ("rent_and_royalty_net_income", "rent_and_royalty_net_losses"):
            value = amount("rental_income") + amount("farm_rent_income")
        else:
            value = amount(release.SOI_VARIABLE_MAP[s])
        # The engine already expresses capital_losses as a positive amount.
        if s.endswith("_losses") and s != "capital_gains_losses":
            value = max(0, -value)
        elif s != AGI and s not in NET:
            value = max(0, value)
        values[s] = value
    files = amount(
        "tax_unit_is_required_to_file" if dependent else "files_return_for_aca_ptc"
    )
    status = np.asarray(sim.calculate("filing_status", 2024))[0]
    return files, getattr(status, "name", str(status)), values


def _by_hand(release, frame, share):
    # Cache only identical tax facts, never the filing draw or person id.
    @cache
    def simulate(state, facts, dependent):
        return _one_return(release, state, facts, dependent)

    expected = {
        f"{s}_{group}_{mode}": np.zeros(frame.n("household"))
        for s in SOURCES
        for group in FILTERS
        for mode in ("sum", "indicator_sum")
    }
    households = frame.person.groupby("person_household_id", sort=False)
    for i, (_, family) in enumerate(households):
        state = frame.table("household").state_fips.iloc[i]
        facts = tuple(
            tuple((k, v) for k, v in row.items() if not k.startswith("person_"))
            for row in family.to_dict("records")
        )
        for j in [0, *range(2, len(facts))]:
            files, status, values = simulate(
                state, (facts[j],) if j else facts, bool(j)
            )
            if j and values[WAGES] > 0:
                draw = stable_identity_uniform(
                    family.person_id.iloc[j], seed=0, salt="dependent-voluntary-filing"
                )
                files = files or draw < share
            if not files:
                continue
            groups = ["all", "low" if values[AGI] < 50000 else "high"]
            if state == 48:
                groups.append("tx")
            if status in ("SINGLE", "JOINT"):
                groups.append(status.lower())
            for group in groups:
                for s, amount in values.items():
                    expected[f"{s}_{group}_sum"][i] += amount
                    present = amount != 0 if s in NET else amount > 0
                    expected[f"{s}_{group}_indicator_sum"][i] += present
    return expected


@pytest.fixture(scope="module")
def sample(shared):
    release = shared.release
    frame = homes()
    targets = specs(release)
    return frame, targets, columns(release, frame, targets, 0.37)


def test_independent_returns_and_unchanged_rows(shared, sample):
    frame, targets, actual = sample
    expected = _by_hand(shared.release, frame, 0.37)
    old = columns(shared.release, frame, targets)
    assert old.keys() == actual.keys()
    for key in actual.keys() - expected.keys():
        np.testing.assert_array_equal(actual[key], old[key], err_msg=key)
    for key, values in expected.items():
        np.testing.assert_array_equal(actual[key], values, err_msg=key)


@pytest.mark.parametrize("size", [1, 7])
def test_identity_draw_and_all_columns_by_batch(shared, sample, size):
    frame, targets, unbatched = sample
    release = shared.release
    for start in range(0, 200, size):
        positions = np.arange(start, min(start + size, 200))
        batch = release.select_households_by_position(frame, positions)
        actual = columns(release, batch, targets, 0.37)
        assert actual.keys() == unbatched.keys()
        for key, values in actual.items():
            np.testing.assert_array_equal(
                values, unbatched[key][positions], err_msg=f"{key} at {start}"
            )


def test_no_income_needs_no_second_simulation(shared):
    frame = homes(1).with_columns(
        "person", employment_income_before_lsr=np.array([100000, 60000, 0])
    )
    sim = shared.release._input_batch_engine(frame)

    def unexpected(batch):
        pytest.fail("No dependent has income")

    result = shared.release._base_simulation_household_columns(
        frame,
        (_soi("count", "count"),),
        simulation=sim,
        system=sim.tax_benefit_system,
        dependent_voluntary_filing_share=1,
        simulate_dependents=unexpected,
    )
    assert result["count"].tolist() == [1]


def test_dependent_gifts_stay_on_original_return(shared):
    release = shared.release
    frame = homes(2).with_columns(
        "person", charitable_cash_donations=np.array([0, 0, 0, 0, 0, 60000])
    )
    targets = (
        _soi("gifts", "charitable_cash_donations"),
        _soi("itemizers", "count", itemized_only="true"),
        _soi("own_taxable", "taxable_income", agi_upper_bound="50000"),
    )
    old = columns(release, frame, targets)
    separate = columns(release, frame, targets, 0)
    np.testing.assert_array_equal(separate["gifts"], old["gifts"])
    np.testing.assert_array_equal(separate["itemizers"], old["itemizers"])
    # Giving away the cash must not give this filer a second deduction.
    plain = columns(release, homes(2), targets, 0)
    assert separate["own_taxable"][1] == plain["own_taxable"][1] > 0


def test_medicaid_claims_keep_original_units():
    from microcosm.build.us_runtime import dependent_returns

    people = homes(2).person.copy()
    original = np.array([17, 17, 17, 90, 90, 90])
    people["person_tax_unit_id"] = original
    people["medicaid_claiming_tax_unit_id"] = original
    frame = _frame(people, [48, 48])
    split = dependent_returns.separate(
        frame, ~dependent_returns.head_or_spouse(frame), ()
    )
    assert split.table("tax_unit").tax_unit_id.tolist() == [17, 90, 91, 92]
    assert split.person.person_tax_unit_id.tolist() == [17, 17, 91, 90, 90, 92]
    np.testing.assert_array_equal(split.person.medicaid_claiming_tax_unit_id, original)
    np.testing.assert_array_equal(frame.person.person_tax_unit_id, original)


def test_missing_tax_unit_role_names_column():
    from microcosm.build.us_runtime import dependent_returns

    frame = _frame(homes(1).person.drop(columns="tax_unit_role_input"), [48])
    with pytest.raises(ValueError, match="tax_unit_role_input"):
        dependent_returns.head_or_spouse(frame)
