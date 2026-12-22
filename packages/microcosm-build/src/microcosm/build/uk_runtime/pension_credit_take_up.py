"""Pension Credit take-up by component on post-SPI incomes (microcosm#1069 R9).

``frs_take_up`` draws ``would_claim_pc`` early, on FRS incomes, so the engine
simulations of the intermediate stages see a value. This stage redraws it once
the SPI income chain has set the incomes the engine assesses. One temporary
engine materialization, at the release's calibration year as uk-data reads it,
gives each benefit unit's pre-take-up Pension Credit entitlement; the entitled
units fall into two component bands, as DWP reports take-up: Guarantee Credit
(with or without Savings Credit) and Savings Credit only. Within a band a
reporter always claims and the other entitled units claim at the residual rate

    r = (t * E - R) / (E - R),

with t the band's DWP caseload take-up rate, E the band's entitled units and R
the reporters among them, both weighted at the stage's household weights and
both over Great Britain, which DWP's rates cover. Reporters plus drawn claimants
make up t of the band in Great Britain (or more, where reporters alone exceed
it; the receipt says so), and Northern Ireland's entitled units claim at the
same r (uk-data#510). A unit with no entitlement claims if it reports, and
otherwise at DWP's Savings Credit-only take-up, the rate at which a unit claims
once a reform or a later year entitles it (uk-data#510). The uniform draw is the
``would_claim_pc`` identity stream ``frs_take_up`` uses.

The receipt counts benefit units in distinct source households among
geographic clone 0's units (``counted_among``), so a count does not grow with
the clone count and is the count a one-clone spine gives. A weighted figure
that one or two source households carry reads "<3" (``ReceiptCells``;
microcosm#931, microcosm#1815).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.frs_release import resolve_uk_year_rule
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_COUNTED_AMONG_CLONE_ZERO,
    UK_DISCLOSURE_FLOOR,
    UK_WITHHELD,
    ReceiptCells,
)
from microcosm.build.uk_runtime.spi_support import support_channel_column
from microcosm.build.uk_runtime.take_up_contract import (
    UKTakeUpContract,
    load_uk_take_up_contract,
)
from microcosm.build.uk_runtime.uc_capital_coherence import (
    _benunit_households,
    _household_to_benunit_weights,
)
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.adapters.policyengine_uk import ProjectingRulesEngine
from microcosm.frame.rules import assert_rules_engine_country

PENSION_CREDIT_TAKE_UP_STAGE_NAME = "pension_credit_take_up"
PENSION_CREDIT_TAKE_UP_OUTPUT = "would_claim_pc"
PENSION_CREDIT_TAKE_UP_SEED = 0
PENSION_CREDIT_ENTITLEMENT_VARIABLES = (
    "guarantee_credit",
    "savings_credit",
    "is_pension_credit_eligible",
)
#: Read beside the entitlement for the receipt only: the capital the engine
#: assesses and the income it deems from it (microcosm#1095).
PENSION_CREDIT_CAPITAL_RECEIPT_VARIABLES = (
    "pension_credit_assessable_capital",
    "pension_credit_deemed_income",
)
#: The saving is stored at the survey year; entitlement is read at the
#: release's calibration year on the frame the engine projects there, as
#: uk-data reads it (uk-data#510).
PENSION_CREDIT_SAVING_YEAR_RULE = "survey_year"
PENSION_CREDIT_ENTITLEMENT_YEAR_RULE = "calibration_year"
PENSION_CREDIT_ENTITLEMENT_DATASET_YEAR_RULE = "survey_year"
#: DWP's take-up rates cover Great Britain, so each band's residual is solved
#: there and applied to Northern Ireland's entitled units as well.
PENSION_CREDIT_SOLVE_SCOPE = "great_britain"
PENSION_CREDIT_OUTSIDE_SOLVE_REGION = "NORTHERN_IRELAND"
#: The take-up of a unit with no entitlement once a reform or a later year
#: entitles it (uk-data#510).
PENSION_CREDIT_NEWLY_ENTITLED_RATE_KEY = "pension_credit_newly_entitled"
#: The SI 2019/37 saving for a mixed-age couple (pe-uk#1940), stored at the
#: survey year so later model years do not re-derive it from a birth year
#: that moves with the model year (uk-data#519).
PENSION_CREDIT_MIXED_AGE_SAVING = "has_mixed_age_couple_pension_credit_saving"
PENSION_CREDIT_REPORTED_ANCHOR = "pension_credit_reported_anchor"
PENSION_CREDIT_AGGREGATES = {PENSION_CREDIT_REPORTED_ANCHOR: "pension_credit_reported"}
#: The component bands, in the order DWP reports take-up, with their rules and
#: the take-up contract keys of their rates.
PENSION_CREDIT_TAKE_UP_BANDS = (
    {
        "name": "guarantee_credit",
        "rule": "is_pension_credit_eligible AND guarantee_credit > 0",
        "rate_key": "pension_credit_guarantee_credit",
    },
    {
        "name": "savings_credit_only",
        "rule": (
            "is_pension_credit_eligible AND guarantee_credit <= 0 "
            "AND savings_credit > 0"
        ),
        "rate_key": "pension_credit_savings_credit_only",
    },
)
PENSION_CREDIT_RESIDUAL_RATE = (
    "(rate * entitled - reporters) / (entitled - reporters), weighted, over "
    "Great Britain, clipped to [0, 1]; drawn for every entitled non-reporter"
)


@dataclass(frozen=True)
class UKPensionCreditTakeUpResult:
    """Output frame and executed-effect receipt for the Pension Credit redraw."""

    frame: Frame
    bands: tuple[Mapping[str, object], ...]
    reporters_without_entitlement: Mapping[str, object]
    changed_units: int | str
    newly_entitled: Mapping[str, object] = field(default_factory=dict)
    entitlement_year: int | None = None
    capital: Mapping[str, object] = field(default_factory=dict)

    def evidence(self) -> dict[str, object]:
        return {
            "stage": PENSION_CREDIT_TAKE_UP_STAGE_NAME,
            "seed": PENSION_CREDIT_TAKE_UP_SEED,
            "residual_rate": PENSION_CREDIT_RESIDUAL_RATE,
            "solve_scope": PENSION_CREDIT_SOLVE_SCOPE,
            "entitlement_year": self.entitlement_year,
            "counted_among": UK_COUNTED_AMONG_CLONE_ZERO,
            "bands": [dict(band) for band in self.bands],
            "newly_entitled": dict(self.newly_entitled),
            "reporters_without_entitlement": dict(self.reporters_without_entitlement),
            "changed_units": self.changed_units,
            "capital": dict(self.capital),
        }


@dataclass(frozen=True)
class UKPensionCreditTakeUpStageTransform:
    """Whole-stage callable for the post-SPI Pension Credit take-up redraw."""

    stage: SourceStageSpec
    engine: object
    contract: UKTakeUpContract | None = None
    last_result: UKPensionCreditTakeUpResult | None = field(default=None, init=False)

    def __call__(self, frame: Frame) -> Frame:
        _assert_stage_parameters(self.stage)
        result = redraw_pension_credit_take_up(
            frame,
            engine=self.engine,
            contract=self.contract or load_uk_take_up_contract(),
        )
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return (PENSION_CREDIT_MIXED_AGE_SAVING,)

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}


def redraw_pension_credit_take_up(
    frame: Frame,
    *,
    engine: ProjectingRulesEngine,
    contract: UKTakeUpContract,
) -> UKPensionCreditTakeUpResult:
    """Redraw ``would_claim_pc`` by component band from engine entitlement."""

    validate_uk_national_frame(frame)
    assert_rules_engine_country(engine, "uk")
    person = frame.table("person")
    benunit = copy_for_pandas_writes(frame.table("benunit"))
    household = frame.table("household")
    for table, columns, label in (
        (
            person,
            ("person_benunit_id", "person_household_id", "pension_credit_reported"),
            "person",
        ),
        (
            benunit,
            (
                "benunit_id",
                PENSION_CREDIT_TAKE_UP_OUTPUT,
                support_channel_column("benunit"),
            ),
            "benunit",
        ),
        (household, ("household_id", "region"), "household"),
    ):
        missing = sorted(set(columns) - set(table.columns))
        if missing:
            raise ValueError(
                f"Pension Credit take-up {label} columns missing: {missing}."
            )
    period = uk_time_period(frame)
    entitlement_year = resolve_uk_year_rule(PENSION_CREDIT_ENTITLEMENT_YEAR_RULE)
    # The declared rules name the year the frame's values belong to. The stage
    # reads the frame's own period for it, so a frame from another year is
    # refused rather than projected from the wrong one.
    for rule in (
        PENSION_CREDIT_SAVING_YEAR_RULE,
        PENSION_CREDIT_ENTITLEMENT_DATASET_YEAR_RULE,
    ):
        declared_year = resolve_uk_year_rule(rule)
        if int(period) != declared_year:
            raise ValueError(
                f"Pension Credit take-up reads the frame as {rule} "
                f"{declared_year} values, but the frame's period is {period}."
            )
    # The engine's own default for the mixed-age saving, evaluated once at the
    # frame's survey-year period on the post-SPI receipts and stored, so the
    # entitlement below and every later model year read the same answer: a
    # mixed-age couple whose older member was born by 5 February 1954 and who
    # report Pension Credit, or pension-age Housing Benefit without an
    # income-related legacy benefit, and no Universal Credit (uk-data#519).
    count = len(benunit)
    saving = engine.materialize(frame, [PENSION_CREDIT_MIXED_AGE_SAVING], period)
    if PENSION_CREDIT_MIXED_AGE_SAVING not in saving:
        raise ValueError(
            "Pension Credit take-up engine outputs missing: "
            f"{[PENSION_CREDIT_MIXED_AGE_SAVING]}."
        )
    benunit[PENSION_CREDIT_MIXED_AGE_SAVING] = _aligned(
        saving[PENSION_CREDIT_MIXED_AGE_SAVING],
        count,
        PENSION_CREDIT_MIXED_AGE_SAVING,
    ).astype(bool)
    with_saving = uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=period,
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    requested = [
        *PENSION_CREDIT_ENTITLEMENT_VARIABLES,
        *PENSION_CREDIT_CAPITAL_RECEIPT_VARIABLES,
    ]
    # The frame holds survey-year values. Stamped with its own period, the
    # engine projects them to the entitlement year as it does the released
    # file, so the entitled set is the one a calibration-year run finds
    # (uk-data#510 reads it the same way). Read as entitlement-year inputs
    # instead, a survey-year State Pension would sit against the next year's
    # guarantee.
    materialized = engine.materialize(
        with_saving, requested, entitlement_year, dataset_period=period
    )
    missing = sorted(set(requested) - set(materialized))
    if missing:
        raise ValueError(f"Pension Credit take-up engine outputs missing: {missing}.")
    guarantee = _aligned(materialized["guarantee_credit"], count, "guarantee_credit")
    savings = _aligned(materialized["savings_credit"], count, "savings_credit")
    eligible = _aligned(
        materialized["is_pension_credit_eligible"], count, "is_pension_credit_eligible"
    ).astype(bool)
    reporter_ids = person.loc[
        pd.to_numeric(person["pension_credit_reported"], errors="coerce").fillna(0.0)
        > 0,
        "person_benunit_id",
    ]
    reporter = benunit["benunit_id"].isin(reporter_ids).to_numpy(dtype=bool)
    weights = _household_to_benunit_weights(
        benunit,
        person=person,
        household=household,
        household_weights=frame.weights_for("household").values,
    )
    great_britain = _benunit_in_great_britain(
        benunit, person=person, household=household
    )
    draws = stable_identity_uniforms(
        benunit["benunit_id"].to_numpy(),
        seed=PENSION_CREDIT_TAKE_UP_SEED,
        salt=PENSION_CREDIT_TAKE_UP_OUTPUT,
    )
    cells = ReceiptCells.of(
        {"person": person, "benunit": benunit, "household": household},
        "benunit",
        weights,
        stage=PENSION_CREDIT_TAKE_UP_STAGE_NAME,
    )
    would_claim, bands, newly_entitled = assign_component_take_up(
        guarantee=guarantee,
        savings=savings,
        eligible=eligible,
        reporter=reporter,
        weights=weights,
        draws=draws,
        rates={
            band["rate_key"]: contract.rate(band["rate_key"])
            for band in PENSION_CREDIT_TAKE_UP_BANDS
        },
        great_britain=great_britain,
        newly_entitled_rate=contract.rate(PENSION_CREDIT_NEWLY_ENTITLED_RATE_KEY),
        cells=cells,
    )
    entitled = eligible & ((guarantee > 0.0) | (savings > 0.0))
    outside = reporter & ~entitled
    previous = benunit[PENSION_CREDIT_TAKE_UP_OUTPUT].fillna(False).to_numpy(dtype=bool)
    benunit[PENSION_CREDIT_TAKE_UP_OUTPUT] = would_claim
    channel = benunit[support_channel_column("benunit")].astype(str).to_numpy()
    capital_receipt = {
        name: {
            str(value): cells.weighted(
                float(np.sum((weights * amounts)[channel == value])),
                (channel == value) & (amounts != 0.0),
            )
            for value in sorted(set(channel))
        }
        for name, amounts in (
            ("guarantee_credit", guarantee),
            ("savings_credit", savings),
            *(
                (
                    variable,
                    _aligned(materialized[variable], count, variable).astype(float),
                )
                for variable in PENSION_CREDIT_CAPITAL_RECEIPT_VARIABLES
            ),
        )
    }
    result = uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=period,
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(result)
    return UKPensionCreditTakeUpResult(
        frame=result,
        bands=bands,
        reporters_without_entitlement={
            "units": cells.count(outside),
            "weighted_units": cells.weighted(float(weights[outside].sum()), outside),
        },
        changed_units=cells.count(previous != would_claim),
        newly_entitled=newly_entitled,
        entitlement_year=entitlement_year,
        capital=capital_receipt,
    )


def _benunit_in_great_britain(
    benunit: pd.DataFrame, *, person: pd.DataFrame, household: pd.DataFrame
) -> np.ndarray:
    region = household.set_index("household_id")["region"].astype(str)
    regions = pd.Series(_benunit_households(benunit, person=person)).map(region)
    if regions.isna().any():
        raise ValueError("Every benefit unit's household must carry a region.")
    return regions.ne(PENSION_CREDIT_OUTSIDE_SOLVE_REGION).to_numpy(dtype=bool)


def assign_component_take_up(
    *,
    guarantee: np.ndarray,
    savings: np.ndarray,
    eligible: np.ndarray,
    reporter: np.ndarray,
    weights: np.ndarray,
    draws: np.ndarray,
    rates: Mapping[str, float],
    great_britain: np.ndarray,
    newly_entitled_rate: float,
    cells: ReceiptCells,
) -> tuple[np.ndarray, tuple[dict[str, object], ...], dict[str, object]]:
    """Reporters claim; entitled non-reporters claim at their band's residual rate.

    Each band's residual is solved over its Great Britain units and drawn for
    every entitled non-reporter, Northern Ireland's included. A non-reporter
    with no entitlement claims at ``newly_entitled_rate`` on the same draw.

    ``cells`` prints the receipts: every count of units is of distinct source
    households among geographic clone 0's units, and a weighted figure that
    one or two source households carry reads "<3" (``ReceiptCells``). The
    draw reads neither.
    """

    guarantee = np.asarray(guarantee, dtype=np.float64)
    savings = np.asarray(savings, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool)
    reporter = np.asarray(reporter, dtype=bool)
    weights = np.asarray(weights, dtype=np.float64)
    draws = np.asarray(draws, dtype=np.float64)
    great_britain = np.asarray(great_britain, dtype=bool)
    masks = {
        "guarantee_credit": eligible & (guarantee > 0.0),
        "savings_credit_only": eligible & (guarantee <= 0.0) & (savings > 0.0),
    }
    would_claim = reporter.copy()
    receipts = []
    for band in PENSION_CREDIT_TAKE_UP_BANDS:
        mask = masks[band["name"]]
        rate = _rate(band["rate_key"], rates[band["rate_key"]])
        solve = mask & great_britain
        entitled = float(weights[solve].sum())
        reporting = float(weights[solve & reporter].sum())
        residual = 0.0
        if entitled > reporting:
            residual = float(
                np.clip(
                    (rate * entitled - reporting) / (entitled - reporting), 0.0, 1.0
                )
            )
        drawn = mask & ~reporter & (draws < residual)
        would_claim |= drawn
        # A rate over one or two source households' weight is withheld.
        thin = 0 < cells.support(solve) < UK_DISCLOSURE_FLOOR
        realized = (
            cells.weighted(float(weights[solve & would_claim].sum()) / entitled, solve)
            if entitled > 0.0
            else None
        )
        receipts.append(
            {
                "band": band["name"],
                "rule": band["rule"],
                "rate_key": band["rate_key"],
                "rate": rate,
                "scope": PENSION_CREDIT_SOLVE_SCOPE,
                "entitled_units": cells.count(solve),
                "entitled_weighted": cells.weighted(entitled, solve),
                "reporter_units": cells.count(solve & reporter),
                "reporter_weighted": cells.weighted(reporting, solve & reporter),
                "residual_rate": UK_WITHHELD if thin else residual,
                "drawn_units": cells.count(drawn & great_britain),
                "realized_take_up": realized,
                "reporters_exceed_rate": bool(
                    entitled > 0.0 and reporting > rate * entitled
                ),
                "outside_scope_entitled_units": cells.count(mask & ~great_britain),
                "outside_scope_drawn_units": cells.count(drawn & ~great_britain),
            }
        )
    rate = _rate(PENSION_CREDIT_NEWLY_ENTITLED_RATE_KEY, newly_entitled_rate)
    not_entitled = ~(masks["guarantee_credit"] | masks["savings_credit_only"])
    newly = not_entitled & ~reporter & (draws < rate)
    would_claim |= newly
    not_entitled_weighted = float(weights[not_entitled].sum())
    newly_entitled = {
        "rate_key": PENSION_CREDIT_NEWLY_ENTITLED_RATE_KEY,
        "rate": rate,
        "units": cells.count(not_entitled),
        "weighted": cells.weighted(not_entitled_weighted, not_entitled),
        "drawn_units": cells.count(newly),
        "flagged_share": (
            cells.weighted(
                float(weights[not_entitled & would_claim].sum())
                / not_entitled_weighted,
                not_entitled,
            )
            if not_entitled_weighted > 0.0
            else None
        ),
    }
    return would_claim, tuple(receipts), newly_entitled


def _rate(key: str, value: float) -> float:
    rate = float(value)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"{key} must be a rate in [0, 1], got {rate}.")
    return rate


def _aligned(values: object, expected: int, label: str) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != (expected,):
        raise ValueError(f"{label} must align to the benefit-unit table.")
    if array.dtype != bool and not np.isfinite(array.astype(np.float64)).all():
        raise ValueError(f"{label} must be finite.")
    return array


def _assert_stage_parameters(stage: SourceStageSpec) -> None:
    if stage.stage != PENSION_CREDIT_TAKE_UP_STAGE_NAME:
        raise ValueError(
            f"Pension Credit take-up received stage {stage.stage!r}, expected "
            f"{PENSION_CREDIT_TAKE_UP_STAGE_NAME!r}."
        )
    kinds = [operation.kind for operation in stage.operations]
    expected_kinds = [
        "materialize_rules_engine_predictors",
        "materialize_rules_engine_predictors",
        "aggregate_person_to_benunit",
        "assign_component_take_up_residual",
    ]
    if kinds != expected_kinds:
        raise ValueError(
            f"{PENSION_CREDIT_TAKE_UP_STAGE_NAME} operation order drifted: "
            f"expected {expected_kinds}, got {kinds}."
        )
    saving, materialize, aggregate, assign = stage.operations
    expected = {
        "saving": {
            "predictors": [PENSION_CREDIT_MIXED_AGE_SAVING],
            "year_rule": PENSION_CREDIT_SAVING_YEAR_RULE,
        },
        "materialize": {
            "predictors": [
                *PENSION_CREDIT_ENTITLEMENT_VARIABLES,
                *PENSION_CREDIT_CAPITAL_RECEIPT_VARIABLES,
            ],
            "consumed_only": True,
            "year_rule": PENSION_CREDIT_ENTITLEMENT_YEAR_RULE,
            "dataset_year_rule": PENSION_CREDIT_ENTITLEMENT_DATASET_YEAR_RULE,
        },
        "aggregate": {
            "method": "any_positive",
            "consumed_only": True,
            "aggregates": PENSION_CREDIT_AGGREGATES,
        },
        "assign": {
            "output": PENSION_CREDIT_TAKE_UP_OUTPUT,
            "draw": PENSION_CREDIT_TAKE_UP_OUTPUT,
            "seed": PENSION_CREDIT_TAKE_UP_SEED,
            "anchor": PENSION_CREDIT_REPORTED_ANCHOR,
            "bands": [dict(band) for band in PENSION_CREDIT_TAKE_UP_BANDS],
            "weight_mapping": "household_to_benunit",
            "residual_rate": PENSION_CREDIT_RESIDUAL_RATE,
            "solve_scope": PENSION_CREDIT_SOLVE_SCOPE,
            "newly_entitled_rate_key": PENSION_CREDIT_NEWLY_ENTITLED_RATE_KEY,
        },
    }
    actual = {
        "saving": dict(saving.parameters),
        "materialize": dict(materialize.parameters),
        "aggregate": dict(aggregate.parameters),
        "assign": dict(assign.parameters),
    }
    if actual != expected:
        raise ValueError(
            f"{PENSION_CREDIT_TAKE_UP_STAGE_NAME} parameters drifted: expected "
            f"{expected}, got {actual}."
        )
    if stage.outputs != (PENSION_CREDIT_MIXED_AGE_SAVING,) or stage.rewrites != (
        PENSION_CREDIT_TAKE_UP_OUTPUT,
    ):
        raise ValueError(
            f"{PENSION_CREDIT_TAKE_UP_STAGE_NAME} must declare exactly the "
            f"{PENSION_CREDIT_MIXED_AGE_SAVING} output and the would_claim_pc rewrite."
        )


__all__ = [
    "PENSION_CREDIT_CAPITAL_RECEIPT_VARIABLES",
    "PENSION_CREDIT_ENTITLEMENT_VARIABLES",
    "PENSION_CREDIT_NEWLY_ENTITLED_RATE_KEY",
    "PENSION_CREDIT_MIXED_AGE_SAVING",
    "PENSION_CREDIT_TAKE_UP_BANDS",
    "PENSION_CREDIT_TAKE_UP_STAGE_NAME",
    "UKPensionCreditTakeUpResult",
    "UKPensionCreditTakeUpStageTransform",
    "assign_component_take_up",
    "redraw_pension_credit_take_up",
]
