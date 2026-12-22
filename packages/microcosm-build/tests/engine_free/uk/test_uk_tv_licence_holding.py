"""The TV licence holders, levelled to the BBC after Pension Credit take-up.

lcfs_consumption stores the LCFS licence gate's probability; the
tv_licence_holding stage draws the licence inputs from it, right after
pension_credit_take_up (María's ruling of 2026-12-15, microcosm#2040).
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from microcosm.build.country_spec import load_country_spec
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.tv_licence_holding import (
    LEVEL_TV_LICENCE_HOLDING_KIND,
    TV_LICENCE_HOLDING_MASS_CHANGE_REASON,
    TV_LICENCE_HOLDING_STAGE_NAME,
    UK_TV_LICENCE_ENGINE_VARIABLES,
    UK_TV_LICENCE_INPUT_COLUMNS,
    UKTVLicenceHoldingStageTransform,
    assign_tv_licence_holding,
    holder_share_by_income_decile,
    level_tv_licence,
)
from microcosm.frame import WeightKind

#: The level, as the stage declares it (microcosm#2040).
_LICENCE_LEVEL = {
    "rule": "bbc_licence_holding",
    "free_licence": "tv_licence_free_licence_share",
    "required_rate_key": "tv_licence_required_rate",
    "evasion_rate_key": "tv_licence_evasion_rate",
    "owns_tv": "household_owns_tv",
    "evades": "would_evade_tv_licence_fee",
}


class _LicenceRates:
    """A take-up contract that holds the two licence rates alone."""

    def __init__(self, required: float = 0.8996, evasion: float = 0.1229) -> None:
        self._rates = {
            "tv_licence_required_rate": required,
            "tv_licence_evasion_rate": evasion,
        }

    def rate(self, key: str, build_year: int | None = None) -> float:
        return self._rates[key]


def _licence_recipient(free: np.ndarray, income: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tv_licence_free_licence_share": np.asarray(free, dtype=float),
            "hbai_household_net_income": np.asarray(income, dtype=float),
            "household_equivalisation_bhc": 1.0,
        }
    )


def test_tv_licence_level_meets_the_bbc_shares() -> None:
    """The licence on the build year's contract rates, as a fixed example.

    The BBC's 2024-25 reach of licensable content and evasion rate give the
    holding share; the paid licences are it less the free ones, and the
    households without a licence split into those that need none and those
    that evade at the BBC's shares, within sampling error.
    """

    from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract

    rng = np.random.default_rng(11)
    n = 40_000
    free = rng.random(n) < 0.03
    weights = rng.uniform(500.0, 1500.0, n)
    # A gate above the paid share on average, as the diary's is.
    probability = rng.beta(9.0, 2.0, n)
    level = level_tv_licence(
        probability,
        level=_LICENCE_LEVEL,
        recipient=_licence_recipient(free, rng.uniform(5e3, 9e4, n)),
        ids=np.arange(1, n + 1),
        weights=weights,
        seed=0,
        salt="lcfs_tv_licence",
        contract=load_uk_take_up_contract(),
    )
    required, evasion = 0.8996, 0.1229
    holding = required * (1.0 - evasion)
    receipt = level.receipt
    assert (receipt["required_rate"], receipt["evasion_rate"]) == (required, evasion)
    assert receipt["holding_share"] == pytest.approx(holding)
    free_share = weights[free].sum() / weights.sum()
    assert receipt["paid_target_share"] == pytest.approx(holding - free_share)
    assert receipt["levelled_paid_share"] == pytest.approx(holding - free_share)
    assert receipt["gate_paid_share"] > receipt["paid_target_share"]
    assert receipt["logit_shift"] < 0.0

    def share(mask: np.ndarray) -> float:
        return float(weights[mask].sum() / weights.sum())

    owns = level.columns["household_owns_tv"]
    evades = level.columns["would_evade_tv_licence_fee"]
    assert level.holds[free].all()
    assert share(level.holds) == pytest.approx(holding, abs=0.01)
    assert share(~owns) == pytest.approx(1.0 - required, abs=0.01)
    assert share(evades) == pytest.approx(required * evasion, abs=0.01)
    assert receipt["holder_share"] == pytest.approx(share(level.holds))
    assert receipt["no_licence_share"] == pytest.approx(share(~owns))
    assert receipt["evasion_share"] == pytest.approx(share(evades))
    assert set(receipt["holder_share_by_income_decile"]) == {
        str(decile) for decile in range(1, 11)
    }


@st.composite
def _licence_levels(draw):
    """Gate probabilities, weights, free licences and a pair of BBC rates."""

    rows = draw(st.integers(min_value=1, max_value=30))

    def column(strategy):
        return np.asarray(draw(st.lists(strategy, min_size=rows, max_size=rows)))

    probability = column(st.floats(min_value=0.01, max_value=0.99))
    weights = column(st.floats(min_value=1.0, max_value=1e3))
    free = column(st.booleans())
    required = draw(st.floats(min_value=0.5, max_value=1.0))
    evasion = draw(st.floats(min_value=0.0, max_value=0.3))
    order = np.asarray(draw(st.permutations(range(rows))))
    return probability, weights, free, required, evasion, order


@given(case=_licence_levels())
def test_tv_licence_level_rule(case) -> None:
    """For any gate, weights, free licences and rates: free households hold;
    the levelled paid share is the holding share less the free share, or the
    level refuses a target no shift reaches; holders own a TV and do not
    evade, households that need none neither own one nor evade, and the rest
    evade; each household's inputs follow it in any row order; and a
    free-licence cell of one or two households is withheld with the paid
    target that would give it back (microcosm#2040)."""

    probability, weights, free, required, evasion, order = case
    holding = required * (1.0 - evasion)
    assume(holding < 1.0)
    ids = np.arange(101, 101 + len(probability))
    total = float(weights.sum())
    target = holding * total - float(weights[free].sum())
    movable = float(weights[~free].sum())

    def level(rows):
        return level_tv_licence(
            probability[rows],
            level=_LICENCE_LEVEL,
            recipient=_licence_recipient(free[rows], ids[rows].astype(float)),
            ids=ids[rows],
            weights=weights[rows],
            seed=0,
            salt="lcfs_tv_licence",
            contract=_LicenceRates(required, evasion),
        )

    if target <= 0.0 or target >= movable:
        with pytest.raises(ValueError, match="cannot be levelled"):
            level(np.arange(len(probability)))
        return
    assume(1e-6 * total < target < movable - 1e-6 * total)
    result = level(np.arange(len(probability)))
    owns = result.columns["household_owns_tv"]
    evades = result.columns["would_evade_tv_licence_fee"]
    holds = result.holds
    assert holds[free].all()
    assert (owns[holds] & ~evades[holds]).all()
    assert not (evades & ~owns).any()
    assert (holds | ~owns | evades).all()
    reordered = level(order)
    assert (reordered.holds == holds[order]).all()
    for column, values in result.columns.items():
        assert (reordered.columns[column] == values[order]).all()
    receipt = result.receipt
    if 0 < int(free.sum()) < 3:
        assert receipt["free_licence_share"] == "<3"
        assert receipt["paid_target_share"] == "<3"
        assert receipt["levelled_paid_share"] == "<3"
    else:
        assert receipt["paid_target_share"] == pytest.approx(target / total)
        assert receipt["levelled_paid_share"] == pytest.approx(
            target / total, rel=1e-9, abs=1e-12
        )
    for share in receipt["holder_share_by_income_decile"].values():
        assert share is None or share == "<3" or 0.0 <= share <= 1.0


@pytest.mark.parametrize(
    ("changes", "rates", "message"),
    [
        ({"rule": "bbc"}, {}, "unsupported TV licence level rule"),
        ({"free_licence": ""}, {}, "needs declared"),
        ({"evades": "household_owns_tv"}, {}, "two different inputs"),
        ({"free_licence": "free_tv"}, {}, "does not materialize"),
        ({}, {"required": 0.0}, "must be shares"),
        ({}, {"evasion": 1.0}, "must be shares"),
        ({}, {"required": 1.0, "evasion": 0.0}, "no household without"),
    ],
)
def test_tv_licence_level_refuses_a_malformed_declaration(
    changes, rates, message
) -> None:
    with pytest.raises(ValueError, match=message):
        level_tv_licence(
            np.full(4, 0.8),
            level={**_LICENCE_LEVEL, **changes},
            recipient=_licence_recipient(np.zeros(4, dtype=bool), np.arange(4.0)),
            ids=np.arange(4),
            weights=np.ones(4),
            seed=0,
            salt="lcfs_tv_licence",
            contract=_LicenceRates(**rates),
        )


def test_tv_licence_level_refuses_a_free_share_outside_the_year() -> None:
    recipient = _licence_recipient(np.zeros(4, dtype=bool), np.arange(4.0))
    recipient.loc[0, "tv_licence_free_licence_share"] = 1.5
    with pytest.raises(ValueError, match="share of the year"):
        level_tv_licence(
            np.full(4, 0.8),
            level=_LICENCE_LEVEL,
            recipient=recipient,
            ids=np.arange(4),
            weights=np.ones(4),
            seed=0,
            salt="lcfs_tv_licence",
            contract=_LicenceRates(),
        )


def test_holder_deciles_withhold_cells_of_one_or_two_source_households() -> None:
    """A decile is withheld where its households, its holders or its other
    households are copies of one or two source households."""

    n = 100
    rows = np.arange(n)
    recipient = _licence_recipient(np.zeros(n, dtype=bool), rows * 1000.0)
    weights = np.ones(n)
    # Seven holders and three other households in each decile of ten.
    holds = rows % 10 < 7
    shares = holder_share_by_income_decile(
        holds, recipient, weights=weights, carriers=rows
    )
    assert shares == {str(decile): pytest.approx(0.7) for decile in range(1, 11)}
    # Each decile's three other households are copies of two source households.
    carriers = np.where(holds, rows, 1000 + 2 * (rows // 10) + (rows % 10 == 9))
    shares = holder_share_by_income_decile(
        holds, recipient, weights=weights, carriers=carriers
    )
    assert shares == {str(decile): "<3" for decile in range(1, 11)}


def test_holder_deciles_rank_on_the_engine_s_equivalised_income() -> None:
    """The deciles rank HBAI net income over the engine's HBAI equivalence
    scale, not over the income alone: a large household with a high income
    can sit in a low decile."""

    n = 100
    rows = np.arange(n)
    recipient = _licence_recipient(np.zeros(n, dtype=bool), 1000.0 + rows)
    # The three top incomes, in households whose scale is 100, equivalise
    # lowest: they are three of the bottom decile's ten households.
    top = rows >= n - 3
    recipient.loc[top, "household_equivalisation_bhc"] = 100.0
    shares = holder_share_by_income_decile(
        top, recipient, weights=np.ones(n), carriers=rows
    )
    assert shares["1"] == pytest.approx(0.3)
    assert shares["10"] == 0.0
    with pytest.raises(ValueError, match="household_equivalisation_bhc"):
        holder_share_by_income_decile(
            top,
            recipient.drop(columns="household_equivalisation_bhc"),
            weights=np.ones(n),
            carriers=rows,
        )


#: Twenty households, in their own benefit units: the gate's probability, the
#: engine's free licence share and its HBAI net income.
_HOUSEHOLDS = 20


def _frame(*, carrier: bool = True, probability=None) -> object:
    ids = np.arange(1, _HOUSEHOLDS + 1)
    household = pd.DataFrame(
        {
            "household_id": ids,
            "region": ["WALES"] * _HOUSEHOLDS,
            "household_source_id": ids,
            "source_household_id": ids,
        }
    )
    if carrier:
        household["tv_licence_holding_probability"] = (
            np.linspace(0.5, 0.95, _HOUSEHOLDS) if probability is None else probability
        )
    return uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": ids * 10,
                "person_benunit_id": ids,
                "person_household_id": ids,
                "age": np.where(ids % 4 == 0, 80.0, 40.0),
            }
        ),
        benunit=pd.DataFrame({"benunit_id": ids}),
        household=household,
        household_weights=np.full(_HOUSEHOLDS, 1000.0),
        weight_kind=WeightKind.IMPORTANCE,
        time_period="2024",
    )


def _answers() -> dict[str, np.ndarray]:
    ids = np.arange(1, _HOUSEHOLDS + 1)
    return {
        # Every fourth household is aged 80 on Pension Credit.
        "tv_licence_free_licence_share": np.where(ids % 4 == 0, 1.0, 0.0),
        "hbai_household_net_income_before_reset_to_zero": 10_000.0 + 1_000.0 * ids,
        "household_equivalisation_bhc": np.full(_HOUSEHOLDS, 1.0),
    }


class _Engine:
    country = "uk"

    def __init__(self, answers: dict[str, np.ndarray]) -> None:
        self.answers = answers
        self.calls: list[tuple[tuple[str, ...], object, object]] = []

    def materialize(self, frame, variables, period, *, dataset_period=None):
        self.calls.append((tuple(variables), period, dataset_period))
        return {name: self.answers[name] for name in variables}

    def variable_metadata(self, variable):
        return SimpleNamespace(entity="household")


def _stage():
    return load_country_spec("uk").sources.stage_map()[TV_LICENCE_HOLDING_STAGE_NAME]


def _recipient() -> pd.DataFrame:
    answers = _answers()
    return pd.DataFrame(
        {
            "tv_licence_free_licence_share": answers["tv_licence_free_licence_share"],
            "hbai_household_net_income": answers[
                "hbai_household_net_income_before_reset_to_zero"
            ],
            "household_equivalisation_bhc": answers["household_equivalisation_bhc"],
        }
    )


def test_the_transform_draws_the_inputs_from_the_stored_gate() -> None:
    """The stage reads the free licences and the HBAI income at the frame's
    period, draws the two inputs from the stored gate probability on the
    LCFS step's streams, and conserves household mass."""

    engine = _Engine(_answers())
    transform = UKTVLicenceHoldingStageTransform(
        stage=_stage(), engine=engine, contract=_LicenceRates()
    )
    frame = _frame()

    out = transform(frame)

    assert engine.calls == [(UK_TV_LICENCE_ENGINE_VARIABLES, "2024", None)]
    assert transform.output_columns() == UK_TV_LICENCE_INPUT_COLUMNS
    household = out.table("household")
    expected = level_tv_licence(
        frame.table("household")["tv_licence_holding_probability"].to_numpy(),
        level=_LICENCE_LEVEL,
        recipient=_recipient(),
        ids=frame.table("household")["household_id"].to_numpy(),
        weights=np.full(_HOUSEHOLDS, 1000.0),
        seed=0,
        salt="lcfs_tv_licence",
        contract=_LicenceRates(),
    )
    for column in UK_TV_LICENCE_INPUT_COLUMNS:
        assert household[column].dtype == bool
        assert household[column].tolist() == expected.columns[column].tolist()
    free = _answers()["tv_licence_free_licence_share"] > 0
    assert household["household_owns_tv"][free].all()
    assert not household["would_evade_tv_licence_fee"][free].any()
    mass = out.mass_log[-1]
    assert mass.reason == TV_LICENCE_HOLDING_MASS_CHANGE_REASON
    assert mass.old_total == mass.new_total == pytest.approx(1000.0 * _HOUSEHOLDS)
    evidence = transform.checkpoint_metadata()["evidence"]
    assert evidence["stage"] == TV_LICENCE_HOLDING_STAGE_NAME
    assert evidence["operation"] == LEVEL_TV_LICENCE_HOLDING_KIND
    assert (evidence["seed"], evidence["salt"]) == (0, "lcfs_tv_licence")
    assert evidence["level"]["holder_share"] == pytest.approx(
        expected.receipt["holder_share"]
    )


def test_the_stage_refuses_what_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="tv_licence_holding_probability"):
        assign_tv_licence_holding(
            _frame(carrier=False), recipient=_recipient(), contract=_LicenceRates()
        )
    stored = assign_tv_licence_holding(
        _frame(), recipient=_recipient(), contract=_LicenceRates()
    ).frame
    with pytest.raises(ValueError, match="only writer"):
        assign_tv_licence_holding(
            stored, recipient=_recipient(), contract=_LicenceRates()
        )
    with pytest.raises(ValueError, match="one engine answer per household"):
        assign_tv_licence_holding(
            _frame(), recipient=_recipient().iloc[:-1], contract=_LicenceRates()
        )
    for odd in (1.5, -0.1, np.nan):
        probability = np.full(_HOUSEHOLDS, 0.8)
        probability[3] = odd
        with pytest.raises(ValueError, match="must be a probability"):
            assign_tv_licence_holding(
                _frame(probability=probability),
                recipient=_recipient(),
                contract=_LicenceRates(),
            )


def test_the_committed_stage_binds_its_operations_closed_world() -> None:
    stage = _stage()
    operations = list(stage.operations)
    assert [operation.kind for operation in operations] == [
        "materialize_rules_engine_predictors",
        LEVEL_TV_LICENCE_HOLDING_KIND,
        "record_mass_conservation_receipt",
    ]
    assert tuple(stage.outputs) == UK_TV_LICENCE_INPUT_COLUMNS
    level = dict(operations[1].parameters)
    assert {key: level[key] for key in _LICENCE_LEVEL} == _LICENCE_LEVEL
    # The streams the LCFS licence step drew on before the draw moved here.
    assert (level["seed"], level["salt"]) == (0, "lcfs_tv_licence")
    drifted = replace(operations[1], parameters={**level, "salt": "tv_licence"})
    with pytest.raises(ValueError, match="parameters drifted"):
        UKTVLicenceHoldingStageTransform(
            stage=replace(stage, operations=(operations[0], drifted, operations[2])),
            engine=_Engine(_answers()),
        )
    # Right after Pension Credit take-up, whose claims set the free licences,
    # and before the CGT clones.
    names = [entry.stage for entry in load_country_spec("uk").sources.stages]
    position = names.index(TV_LICENCE_HOLDING_STAGE_NAME)
    assert names[position - 1] == "pension_credit_take_up"
    assert position < names.index("cgt_incidence_clone")
