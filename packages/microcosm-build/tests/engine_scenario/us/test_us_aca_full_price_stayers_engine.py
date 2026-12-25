"""Full-price stayers in policyengine-us: 2024 stays, 2026 follows the yes (#2373).

Each household is one made-up single adult with no offer of insurance at work,
who takes a 2024 premium tax credit. The file's yes
(``takes_up_unsubsidized_aca_marketplace``) comes from
``us_aca_full_price_stay_rate`` on the adult's 2024 shares, at a place in the
queue of credit takers that the test chooses. ``slcsp`` is supplied for both
years, so no rating area is needed. Both take-up inputs and the four
price-response inputs are set in both years: the engine's default for the
full-price one is True, and the defaults of the four mean "no draw".

The last tests run the release tool's other-health-insurance stage and its
2024 comparison on the engine (``engine_free/us/test_us_aca_2024_comparison.py``
has stand-ins there) and check the constants the module copies from
policyengine-us.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from policyengine_us import Simulation
from policyengine_us.system import system

from microcosm.build.us_runtime import aca_take_up, other_health_insurance
from microcosm.build.us_runtime.aca_take_up import (
    US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    classify_aca_fpl_band,
    derive_us_aca_price_response_inputs,
    us_aca_full_price_stay_rate,
    us_aca_full_price_stayers,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_batched_target_materialization import (
    _load_builder_module,
)

YES = "takes_up_unsubsidized_aca_marketplace"
DRAW, P_REF, S_REF, F_REF = US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS
#: The reference year and the year without the larger credits.
BEFORE, AFTER = 2024, 2026
#: The share of eligible units that take the credit, in every test.
REFERENCE_PROBABILITY = 0.8


@dataclass(frozen=True)
class _Adult:
    """A single adult, with an income and a benchmark premium for each year."""

    state: str
    age: int
    income: tuple[float, float]
    benchmark: tuple[float, float]


@dataclass(frozen=True)
class _Reference:
    """What the ACA stage knows of the adult from 2024."""

    band: str
    credit: float
    net_premium_share: float
    coshare: float
    stay_rate: float


def _simulation(
    adult: _Adult, tax_unit_inputs: list[dict[str, float | bool]]
) -> Simulation:
    """The adult once for each set of tax-unit inputs, in households of their own."""

    def both(value) -> dict[int, object]:
        return {BEFORE: value, AFTER: value}

    names = [f"adult_{index}" for index in range(len(tax_unit_inputs))]
    situation: dict[str, dict] = {
        "people": {
            name: {
                "age": both(adult.age),
                "employment_income": dict(
                    zip((BEFORE, AFTER), adult.income, strict=True)
                ),
                "is_tax_unit_head": both(True),
                "has_esi": both(False),
            }
            for name in names
        },
        "tax_units": {
            f"tax_unit_{name}": {
                "members": [name],
                "slcsp": dict(zip((BEFORE, AFTER), adult.benchmark, strict=True)),
                "takes_up_aca_if_eligible": both(True),
                "selected_marketplace_plan_benchmark_ratio": both(1.0),
                **{column: both(value) for column, value in inputs.items()},
            }
            for name, inputs in zip(names, tax_unit_inputs, strict=True)
        },
        "households": {
            f"household_{name}": {"members": [name], "state_code": both(adult.state)}
            for name in names
        },
    }
    for group in ("families", "spm_units", "marital_units"):
        situation[group] = {f"{group}_{name}": {"members": [name]} for name in names}
    return Simulation(situation=situation)


def _reference(adult: _Adult) -> _Reference:
    """Run 2024 with no draw, and put it through the stage's derivation."""

    no_draw = {YES: False, DRAW: -1.0, P_REF: 1.0, S_REF: 0.0, F_REF: 0.0}
    simulation = _simulation(adult, [no_draw])

    def value(variable: str) -> float:
        return float(simulation.calculate(variable, BEFORE)[0])

    credit = value("aca_ptc_before_filing_gate")
    band = classify_aca_fpl_band([value("aca_magi_fraction")])
    unit = pd.DataFrame(
        {
            "state_fips": ["12"],
            "aca_fpl_band": band,
            "is_aca_ptc_eligible": [credit > 0.0],
            "takes_up_aca_if_eligible": [True],
            YES: [False],
            "tax_unit_weight": [1.0],
            "stable_tax_unit_draw": [0.5],
            "aca_fill_draw": [0.5],
            "aca_ptc_slcsp": [value("aca_ptc_slcsp")],
            "assigned_aca_ptc": [credit],
            "aca_magi": [value("aca_magi")],
            "aca_fpg": [value("aca_fpg")],
        }
    )
    derived = derive_us_aca_price_response_inputs(unit)
    floor = np.maximum(unit["aca_magi"], unit["aca_fpg"])
    (stay_rate,) = us_aca_full_price_stay_rate(
        band,
        np.clip(unit["aca_ptc_slcsp"] / floor, 0.0, 1.0),
        derived[S_REF],
        derived[F_REF],
    )
    return _Reference(
        band=band[0],
        credit=credit,
        net_premium_share=float(derived[S_REF].iloc[0]),
        coshare=float(derived[F_REF].iloc[0]),
        stay_rate=float(stay_rate),
    )


def _at(reference: _Reference, place: float, *, yes: bool) -> dict[str, float | bool]:
    """The tax unit's inputs at a place in the queue, with or without a yes."""

    return {
        YES: yes,
        DRAW: REFERENCE_PROBABILITY * place,
        P_REF: REFERENCE_PROBABILITY,
        S_REF: reference.net_premium_share,
        F_REF: reference.coshare,
    }


def _values(simulation: Simulation, variable: str, year: int) -> list:
    return simulation.calculate(variable, year).tolist()


@pytest.mark.parametrize(
    ("adult", "band", "credit", "stay_rate", "stays_at", "leaves_at"),
    [
        # 14. Over 400% in both years. The fault in the issue: without the yes
        # this adult leaves the Marketplace wherever it is in the queue.
        pytest.param(
            _Adult("FL", 60, (65_610.0, 71_650.0), (11_835.0, 17_242.0)),
            "400_500",
            6_258.0,
            0.52,
            0.30,
            0.55,
            id="florida-60-over-400-percent",
        ),
        # 15. A young adult's credit can end below 400%. A flat 0.52 would
        # send this one out.
        pytest.param(
            _Adult("NH", 40, (49_000.0, 53_508.0), (4_029.0, 5_272.0)),
            "300_400",
            648.0,
            0.750,
            0.60,
            0.80,
            id="new-hampshire-40-under-400-percent",
        ),
        # 16. Under 300% in 2024: the engine's own price response.
        pytest.param(
            _Adult("NH", 27, (43_000.0, 46_956.0), (3_304.0, 4_323.0)),
            "250_300",
            827.0,
            0.642,
            0.10,
            0.70,
            id="new-hampshire-27-under-300-percent",
        ),
    ],
)
def test_the_yes_keeps_the_front_of_the_queue_and_leaves_2024_alone(
    adult: _Adult,
    band: str,
    credit: float,
    stay_rate: float,
    stays_at: float,
    leaves_at: float,
) -> None:
    reference = _reference(adult)
    assert reference.credit == pytest.approx(credit, abs=1.0)
    assert reference.band == band
    assert reference.stay_rate == pytest.approx(stay_rate, abs=5e-4)

    # Each place with the yes the rule gives it, then with the other one.
    given = [place < reference.stay_rate for place in (stays_at, leaves_at)]
    assert given == [True, False]
    simulation = _simulation(
        adult,
        [
            _at(reference, stays_at, yes=True),
            _at(reference, leaves_at, yes=False),
            _at(reference, stays_at, yes=False),
            _at(reference, leaves_at, yes=True),
        ],
    )

    # The credit is there in 2024 and gone in 2026.
    assert min(_values(simulation, "aca_ptc_before_filing_gate", BEFORE)) > 0.0
    assert _values(simulation, "aca_ptc_before_filing_gate", AFTER) == [0.0] * 4
    # In 2024 everybody is in, with the same credit, yes or no.
    assert _values(simulation, "enrolls_in_aca_marketplace", BEFORE) == [True] * 4
    assert _values(simulation, "person_receives_aca", BEFORE) == [True] * 4
    paid = _values(simulation, "assigned_aca_ptc", BEFORE)
    assert set(paid) == {paid[0]}
    assert paid[0] == pytest.approx(reference.credit)
    # In 2026 the yes decides.
    assert _values(simulation, "enrolls_in_aca_marketplace", AFTER) == [
        True,
        False,
        False,
        True,
    ]


def test_the_yes_does_not_override_the_price_response() -> None:
    """17. While some credit is left, the engine's price response decides."""

    adult = _Adult("FL", 60, (51_030.0, 54_775.0), (12_000.0, 12_000.0))
    reference = _reference(adult)
    assert reference.credit == pytest.approx(8_300.0, abs=1.0)
    assert reference.band == "300_400"
    simulation = _simulation(
        adult, [_at(reference, place, yes=True) for place in (0.50, 0.72, 0.74, 0.98)]
    )

    credits = _values(simulation, "aca_ptc_before_filing_gate", AFTER)
    assert 0.0 < min(credits) and max(credits) < reference.credit
    # The engine keeps the places under 0.73, and everybody has a yes.
    assert _values(simulation, "enrolls_in_aca_marketplace", AFTER) == [
        True,
        True,
        False,
        False,
    ]
    assert _values(simulation, "enrolls_in_aca_marketplace", BEFORE) == [True] * 4


@pytest.mark.parametrize(
    ("adult", "medicaid"),
    [
        # Under the poverty line in a State that did not expand Medicaid.
        pytest.param(
            _Adult("FL", 60, (65_610.0, 12_000.0), (11_835.0, 17_242.0)),
            False,
            id="florida-coverage-gap",
        ),
        pytest.param(
            _Adult("CA", 40, (65_610.0, 15_000.0), (11_835.0, 17_242.0)),
            True,
            id="california-medicaid",
        ),
    ],
)
def test_the_yes_opens_no_door_that_eligibility_closes(
    adult: _Adult, medicaid: bool
) -> None:
    """18. An adult whose income falls is out of the Marketplace, yes or no."""

    reference = _reference(adult)
    assert reference.credit > 0.0
    simulation = _simulation(
        adult, [_at(reference, 0.10, yes=True), _at(reference, 0.10, yes=False)]
    )

    assert _values(simulation, "aca_ptc_before_filing_gate", AFTER) == [0.0] * 2
    assert _values(simulation, "is_medicaid_eligible", AFTER) == [medicaid] * 2
    assert _values(simulation, "enrolls_in_aca_marketplace", AFTER) == [False] * 2
    assert _values(simulation, "enrolls_in_aca_marketplace", BEFORE) == [True] * 2


# ---------------------------------------------------------------------------
# The release tool's 2024 comparison, on the engine
# ---------------------------------------------------------------------------


def _release_frame(
    *,
    person_tax_unit: list[int],
    age: list[float],
    income: list[float],
    yes: list[bool],
    person_household: list[int] | None = None,
    weight_ratio: float = 2.0,
) -> Frame:
    """People in Florida, each tax unit a household of its own unless
    ``person_household`` says otherwise, whose units all took a credit in the
    ACA stage. ``yes`` has one value per tax unit, and each household's weight
    is ``weight_ratio`` times the one before."""

    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(age) + 1),
            "age": age,
            "employment_income_before_lsr": income,
        }
    )
    tables = {"person": person}
    for entity in ("household", "tax_unit", "spm_unit", "family", "marital_unit"):
        ids = person_tax_unit
        if entity == "household" and person_household is not None:
            ids = person_household
        person[f"person_{entity}_id"] = ids
        tables[entity] = pd.DataFrame({f"{entity}_id": np.unique(ids)})
    tables["household"]["state_fips"] = 12
    tables["tax_unit"] = tables["tax_unit"].assign(
        **{
            "takes_up_aca_if_eligible": True,
            "selected_marketplace_plan_benchmark_ratio": 1.0,
            YES: yes,
            # At the front of the queue, so the price response keeps every unit.
            DRAW: np.float32(0.01),
            P_REF: np.float32(REFERENCE_PROBABILITY),
            S_REF: np.float32(0.05),
            F_REF: np.float32(0.3),
        }
    )
    households = len(tables["household"])
    weights = Weights(weight_ratio ** np.arange(households), WeightKind.DESIGN)
    return Frame(tables, US_SCHEMA, {"household": weights})


def test_the_release_comparison_sets_back_a_stayer_without_a_2024_credit() -> None:
    """Units 10, 20 and 40 hold a yes. Since the ACA stage, a later stage has
    left unit 20 with an income far above any credit. Unit 40 is the adult of
    60 in Florida at 450% of the poverty line, with a credit in 2024 and none
    in 2026: it would lose its yes if the comparison read 2026."""

    builder = _load_builder_module()
    frame = _release_frame(
        person_tax_unit=[10, 20, 30, 40],
        age=[60.0, 60.0, 40.0, 60.0],
        income=[40_000.0, 400_000.0, 30_000.0, 65_610.0],
        yes=[True, True, False, True],
    )
    stayers = us_aca_full_price_stayers(frame.table("tax_unit"))
    assert stayers.tolist() == [True, True, False, True]

    changes = builder._aca_2024_changes(frame, maximum_microsim_batch_size=1)

    # Units 10 and 40 have a credit, so their yes moves nothing. Unit 20 would be in
    # the Marketplace with the yes and out without it.
    assert changes.index.tolist() == [20]
    row = changes.loc[20]
    assert row["aca_ptc_before_filing_gate"] == 0.0
    assert bool(row["enrolls_in_aca_marketplace"])
    assert not bool(row["enrolls_in_aca_marketplace_without"])
    assert row["assigned_aca_ptc"] == row["assigned_aca_ptc_without"] == 0.0

    # The tool stops unless a second comparison, on what is left, is clean.
    result, record = builder._with_aca_2024_unchanged(
        frame, maximum_microsim_batch_size=None
    )

    assert result.table("tax_unit")[YES].tolist() == [True, False, False, True]
    assert record == {
        "tax_units_given_a_yes": 3,
        "weighted_tax_units_given_a_yes": 1.0 + 2.0 + 8.0,
        "tax_units_set_back_to_no": 1,
        "weighted_tax_units_set_back_to_no": 2.0,
    }


def test_the_comparison_counts_the_covered_people_of_each_tax_unit() -> None:
    """A couple on one return, and a single adult."""

    builder = _load_builder_module()
    frame = _release_frame(
        person_tax_unit=[10, 10, 20],
        age=[45.0, 44.0, 40.0],
        income=[45_000.0, 25_000.0, 30_000.0],
        yes=[True, True],
    )

    values = builder._aca_2024_batch(
        frame, batch=1, batches=1, refuse_population_aggregates=True
    ).set_index("tax_unit_id")

    assert values["person_receives_aca"].to_dict() == {10: 2.0, 20: 1.0}
    assert values["enrolls_in_aca_marketplace"].astype(bool).all()
    assert (values["assigned_aca_ptc"] > 0.0).all()
    assert (values["aca_ptc_before_filing_gate"] == values["assigned_aca_ptc"]).all()


# ---------------------------------------------------------------------------
# Other families' premiums, on the engine
# ---------------------------------------------------------------------------


def _premium_stage_frame(*, stayers_yes: bool) -> Frame:
    """24 single adults, each a tax unit: 12 survey records, then a tax-file
    copy of each. The first two survey records are the stayers. The first has a
    2024 credit. The second has an income far above any credit, as if a later
    stage had put it there. The third shares the second one's household."""

    records = 12
    stayer = np.arange(2 * records) < 2
    income = [40_000.0, 400_000.0] + [30_000.0 + 3_000.0 * i for i in range(10)]
    frame = _release_frame(
        person_tax_unit=list(range(1, 2 * records + 1)),
        age=[60.0, 60.0, *np.linspace(30.0, 57.0, 10)] * 2,
        income=income * 2,
        yes=(stayer & stayers_yes).tolist(),
        person_household=[1, 2, 2, *range(4, 2 * records + 1)],
        weight_ratio=1.0,
    )
    zeros = np.zeros(2 * records)
    frame = frame.with_columns(
        "person",
        person_support_channel=["asec"] * records + ["puf_tax_detail"] * records,
        health_insurance_premiums_without_medicare_part_b=[6_000.0, 20_000.0]
        + [3_000.0 + 1_500.0 * i for i in range(10)]
        + [0.0] * records,
        is_female=np.arange(2 * records) % 2 == 0,
        has_esi=False,
        tax_unit_role_input="HEAD",
        self_employment_income_before_lsr=zeros,
        sstb_self_employment_income_before_lsr=zeros,
        social_security_retirement=zeros,
        social_security_disability=zeros,
        social_security_dependents=zeros,
        social_security_survivors=zeros,
    )
    return frame.with_columns("tax_unit", filing_status_input="SINGLE")


def test_the_yes_moves_no_other_familys_2024_premium() -> None:
    """The other-health-insurance stage takes each unit's 2024 Marketplace
    premium off what its people report, and fits one forest on the rest. With
    the stayers' yes on or off, everybody else must keep the premium the stage
    writes and the one policyengine-us computes."""

    builder = _load_builder_module()
    column = "other_health_insurance_premiums"

    def run(stage, *, stayers_yes: bool) -> Frame:
        frame = _premium_stage_frame(stayers_yes=stayers_yes)
        return stage(frame, seed=0, time_period=BEFORE)

    def premiums(result: Frame) -> pd.DataFrame:
        """One row per person, who is also one tax unit."""

        computed = other_health_insurance._materialize_modeled_premiums(
            result, time_period=BEFORE, maximum_microsim_batch_size=None
        )
        return pd.DataFrame(
            {
                column: result.table("person")[column].to_numpy(),
                "marketplace_net_premium": computed["marketplace_net_premium"],
            }
        )

    release_stage = builder._with_other_health_insurance_without_stayers
    with_yes = premiums(run(release_stage, stayers_yes=True))
    without_yes = premiums(run(release_stage, stayers_yes=False))
    pd.testing.assert_frame_equal(with_yes[2:], without_yes[2:], check_exact=True)
    assert (with_yes[2:] > 0.0).any().all()

    # The yes is back when the engine computes: the stayer without a credit
    # pays the full premium with it and none without it.
    assert with_yes["marketplace_net_premium"][1] > 1_000.0
    assert without_yes["marketplace_net_premium"][1] == 0.0
    # If the stage saw that yes, tax-file copies in other households would move.
    seen = run(builder.with_us_other_health_insurance_inputs, stayers_yes=True)
    copies = slice(12, None)
    assert (
        seen.table("person")[column].to_numpy()[copies]
        != without_yes[column].to_numpy()[copies]
    ).any()


# ---------------------------------------------------------------------------
# The constants copied from policyengine-us
# ---------------------------------------------------------------------------


def test_the_price_response_is_the_engines() -> None:
    """The stay rate under 300% is the engine's price response, so its three
    values must be the engine's in both years, and the response must be on."""

    from policyengine_us.variables.gov.aca import effective_takes_up_aca

    for year in (BEFORE, AFTER):
        engine = system.parameters(
            f"{year}-01-01"
        ).gov.simulation.aca_take_up_price_response
        assert engine.enabled
        assert (
            engine.net_premium_share_semi_elasticity
            == aca_take_up.PRICE_RESPONSE_NET_PREMIUM_SHARE
        )
        assert engine.coshare_semi_elasticity == aca_take_up.PRICE_RESPONSE_COSHARE
        assert (
            engine.zero_premium_retention_bonus
            == aca_take_up.PRICE_RESPONSE_ZERO_PREMIUM
        )
    assert (
        effective_takes_up_aca.POSITIVE_NET_PREMIUM_SHARE_THRESHOLD
        == aca_take_up._ZERO_PREMIUM_SHARE
    )
