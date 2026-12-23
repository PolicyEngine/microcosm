"""Late UK Universal Credit capital and take-up coherence stage.

Ordering and determinism contract (adversarial-review finding 4): this stage
runs after the last ``universal_credit_reported`` writer and BEFORE
``cgt_incidence_clone``, so the redraw sees only pre-clone benunit ids and
un-split design/prior-mass weights; clone twins then copy the already-drawn
values byte-for-byte, which is why clone re-keying cannot desynchronize them.
The redraw is deterministic in the twin-build sense used across the spine:
identical frame plus the declared seed reproduces identical draws (uniforms
are identity-keyed by ``benunit_id``; the donor CDF sorts by (capital,
benunit_id) with a stable sort). A different vintage or upstream frame
legitimately produces different draws, as with every seeded stage.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.uk_runtime.clone_strata import clone_zero_training_fold
from microcosm.build.uk_runtime.frs_spine import UC_CAPITAL_UNAVAILABLE
from microcosm.build.uk_runtime.household_lineage import (
    GEOGRAPHIC_FOLD_EVIDENCE,
    geographic_fold_receipt,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import (
    distinct_count,
    record_clone_zero_rows,
    record_source_households,
    rounded_count,
)
from microcosm.build.uk_runtime.spi_support import (
    BASE_FRS_SUPPORT_CHANNEL,
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    support_channel_column,
)
from microcosm.build.uk_runtime.uc_relationships import (
    UC_FINANCIAL_INVESTMENT_INCOME_COLUMNS,
    benunit_financial_investment_income,
    frs_uc_couple_mask,
)
from microcosm.frame import Frame, copy_for_pandas_writes

UC_CAPITAL_COHERENCE_STAGE_NAME = "uc_capital_coherence"
UC_CAPITAL_REDRAW_OUTPUT = "frs_benunit_capital"
UC_CAPITAL_REDRAW_SEED = 0
UC_CAPITAL_REDRAW_SALT = UC_CAPITAL_REDRAW_OUTPUT
UC_CAPITAL_COHERENCE_OUTPUT_COLUMNS = (
    "uc_reported_capital",
    "pension_credit_reported_capital",
)
#: Every SPI benefit unit is redrawn: the channel's incomes are SPI draws,
#: so a copied FRS capital answer no longer belongs to the unit (uk-data#495,
#: microcosm#1095). Donors are the base units with an available answer.
UC_CAPITAL_REDRAW_ROWS = "spi_channel"
UC_CAPITAL_REDRAW_DONOR_ROWS = "base_frs_with_available_capital"
UC_CAPITAL_REPORTER_STATUS = "universal_credit_reported_anchor"
UC_CAPITAL_INVESTMENT_INCOME = (
    " + ".join(UC_FINANCIAL_INVESTMENT_INCOME_COLUMNS)
    + ", summed over benefit-unit members"
)
#: Upper edges of the investment-income bands: none, then up to the income
#: GBP 6,000, 16,000, 50,000 and 200,000 of capital yield at 4%, then above.
UC_CAPITAL_INCOME_BAND_EDGES = (0.0, 240.0, 640.0, 2_000.0, 8_000.0)
UC_CAPITAL_IMPLIED_YIELD = 0.04
#: The donors a cell needs before it stops widening, counted in survey
#: records (María's ruling of 2026-11-10, microcosm#931): a benefit unit's
#: geographic clones count once, and every other copy, a high-value support
#: copy say, counts as a record of its own. Geographic clone 0's units
#: donate alone (microcosm#1815), so the count is clone 0's donor rows of
#: the cell: on a frame without geographic clones, the cell's donor rows, as
#: before.
#: It is a donor threshold, not a disclosure floor.
UC_CAPITAL_MINIMUM_CELL_DONORS = 20
#: The declared order in which a cell short of donors widens; reporter status
#: is never coarsened.
UC_CAPITAL_COARSENING = (
    "merge dependent-children bands",
    "drop couple status",
    "merge adjacent investment-income bands",
    "reporter status only",
)
_UC_CAPITAL_LEVELS = ("exact_cell", *UC_CAPITAL_COARSENING)
#: The UC capital limits the receipt measures the redraw against.
_UC_CAPITAL_RECEIPT_LIMITS = (6_000.0, 16_000.0)
#: policyengine-uk 2.180.0 counts these household property values as Universal
#: Credit capital (``property_sources`` under
#: ``gov.dwp.universal_credit.means_test.capital``, at 90% of value less any
#: secured debt since 2.136.1) and as Pension Credit capital (the ``sources``
#: list under ``gov.dwp.pension_credit.income.capital``, beside ``savings`` and
#: ``share_like_capital``, which is ``corporate_wealth``: the WAS stage writes
#: its share components to sum to it). From 2.173.3 Council Tax Reduction
#: counts them too, with owned land, at the same value
#: (``gov.local_authorities.council_tax_reduction.capital``), but takes the
#: Universal Credit assessment for a working-age applicant with Universal
#: Credit, and so the recorded figure. A recorded figure of 0 or more is a unit's
#: complete capital: it replaces every source, property included, and the engine takes
#: it as already countable, but TOTCAPB4 counts accounts and assets and no
#: property. So the recorded figures add the household's property for the unit
#: that holds it (uk-data#495, microcosm#1095).
#:
#: Both recorded figures project to later years as financial capital does, by
#: GDP per head (the engine's ``data/uprating_indices.yaml``), while from
#: 2.139.1 the engine projects other residential property by house prices;
#: non-residential property and owned land stay on GDP per head. So the other
#: residential property in a recorded figure grows faster than the engine's
#: own projection of it: by the OBR indices the engine carries, 1.5% faster by
#: 2025 and 2.0% by 2026 from a 2024 base.
UC_PROPERTY_CAPITAL_SOURCES = (
    "other_residential_property_value",
    "non_residential_property_value",
)
PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES = ("owned_land", *UC_PROPERTY_CAPITAL_SOURCES)
#: Who holds a household's property. WAS records it for the household, and
#: each means test counts the claimant's and partner's own capital (UC Regs
#: 2013 reg 18; SPCA 2002 s.5). The household reference person, in whose name
#: the home is owned or rented, is the best single reading of the owner, so
#: that person's benefit unit holds all of it and no other unit records a
#: share (María's ruling of 2026-10-12, microcosm#1095). policyengine-uk shares
#: household property over every claimant or partner instead, which puts a
#: parent's property on an adult child's claim; a recorded figure consumes its
#: own unit's share, so the engine's shares reach only a unit on the
#: unavailable sentinel. Since 2.136.1 such a unit takes its share of the
#: property at 90%, whatever the other units record, and the Pension Credit
#: proxy, which subtracts nothing, takes a share of the gross value: beside the
#: reference person's recording unit, both count property that unit already
#: records. The receipt counts any unit left there
#: (``sentinel_units_beside_recorded_property``).
#:
#: A consequence of the ruling: where the reference person is of working age,
#: the property of a pension-age unit in the household is recorded on the
#: reference person's unit. policyengine-uk reads Pension Credit capital only
#: for a unit with a member at the qualifying age, so no Pension Credit
#: assessment counts that property.
PROPERTY_CAPITAL_OWNERS = "household_reference_person_unit"
PROPERTY_CAPITAL_OWNER_COLUMN = "is_household_head"
#: Capital counts at its market value less 10% for the costs of sale (UC Regs
#: 2013 reg 49(1)(a); SPC Regs 2002 reg 19(a)).
PROPERTY_CAPITAL_VALUATION = 0.9
#: Then less the debt secured on it (UC Regs 2013 reg 49(1)(b); SPC Regs 2002
#: reg 19(b)), floored at zero class by class, as policyengine-uk values
#: ``uc_other_residential_property_capital`` and
#: ``uc_non_residential_property_capital`` from 2.136.1. The was_wealth stage
#: draws both debts (microcosm#1095); owned land carries none, as the engine
#: has no input for the debt secured on it (pe-uk#1969).
PROPERTY_CAPITAL_SECURED_DEBT: Mapping[str, str] = MappingProxyType(
    {
        "other_residential_property_value": "other_residential_property_secured_debt",
        "non_residential_property_value": "non_residential_property_secured_debt",
    }
)
UC_PROPERTY_CAPITAL_SHARE = "uc_property_capital_share"
PENSION_CREDIT_PROPERTY_CAPITAL_SHARE = "pension_credit_property_capital_share"


def _property_share_definition(sources: tuple[str, ...]) -> str:
    terms = " + ".join(
        f"max(0, {PROPERTY_CAPITAL_VALUATION:g} x {source} - "
        f"{PROPERTY_CAPITAL_SECURED_DEBT[source]})"
        if source in PROPERTY_CAPITAL_SECURED_DEBT
        else f"{PROPERTY_CAPITAL_VALUATION:g} x {source}"
        for source in sources
    )
    return (
        f"({terms}) of the household where the unit holds the household "
        f"reference person ({PROPERTY_CAPITAL_OWNER_COLUMN}), else 0"
    )


def _recorded_capital_definition(share: str) -> str:
    return (
        f"{UC_CAPITAL_REDRAW_OUTPUT} + {share} where {UC_CAPITAL_REDRAW_OUTPUT} "
        f">= 0, else {UC_CAPITAL_REDRAW_OUTPUT}"
    )


UC_PROPERTY_CAPITAL_SHARE_DEFINITION = _property_share_definition(
    UC_PROPERTY_CAPITAL_SOURCES
)
#: The carrier plus the unit's property share: what a unit records when it
#: reports no Universal Credit, and what the reporter redraw screens on.
UC_CAPITAL_WITH_PROPERTY_DEFINITION = _recorded_capital_definition(
    UC_PROPERTY_CAPITAL_SHARE
)
#: A unit that reports Universal Credit keeps its receipt: DWP assessed its
#: capital to pay it, and the property is imputed without that receipt (the
#: WAS file has no Universal Credit column). So such a unit records the
#: carrier alone, the take-up stages' rule that a reported receipt is a fact
#: (microcosm#1095).
UC_PROPERTY_CAPITAL_REPORTER_RULE = "no_share"
UC_REPORTED_CAPITAL_DEFINITION = (
    f"{UC_CAPITAL_REDRAW_OUTPUT} + {UC_PROPERTY_CAPITAL_SHARE} where "
    f"{UC_CAPITAL_REDRAW_OUTPUT} >= 0 and NOT {UC_CAPITAL_REPORTER_STATUS}, "
    f"else {UC_CAPITAL_REDRAW_OUTPUT}"
)
#: The stage's declared derivations; ``_assert_stage_parameters`` refuses a
#: manifest that says otherwise.
UC_CAPITAL_COHERENCE_DERIVED = {
    UC_PROPERTY_CAPITAL_SHARE: UC_PROPERTY_CAPITAL_SHARE_DEFINITION,
    PENSION_CREDIT_PROPERTY_CAPITAL_SHARE: _property_share_definition(
        PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES
    ),
    "uc_reported_capital": UC_REPORTED_CAPITAL_DEFINITION,
    "pension_credit_reported_capital": _recorded_capital_definition(
        PENSION_CREDIT_PROPERTY_CAPITAL_SHARE
    ),
    "would_claim_uc": "would_claim_uc OR universal_credit_reported_anchor",
}


@dataclass(frozen=True)
class UKUCCapitalCoherenceResult:
    """Output frame and receipt counts for the late coherence transform."""

    frame: Frame
    post_fill_reporter_count: int
    redrawn_spi_reporter_count: int
    refreshed_would_claim_count: int
    redrawn_spi_benefit_units: int = 0
    coarsening_levels: Mapping[str, int] = field(default_factory=dict)
    capital_against_investment_income: Mapping[str, object] = field(
        default_factory=dict
    )
    property_shares: Mapping[str, object] = field(default_factory=dict)
    #: How the capital redraw's donor fold met its survey records, on a frame
    #: of more than one geographic clone only (microcosm#931).
    geographic_fold: Mapping[str, object] | None = None

    def evidence(self) -> dict[str, object]:
        """Return JSON-safe stage evidence."""

        evidence: dict[str, object] = {
            "stage": UC_CAPITAL_COHERENCE_STAGE_NAME,
            "post_fill_reporter_count": self.post_fill_reporter_count,
            "redrawn_spi_reporter_count": self.redrawn_spi_reporter_count,
            "redrawn_spi_benefit_units": self.redrawn_spi_benefit_units,
            "refreshed_would_claim_count": self.refreshed_would_claim_count,
            "redraw_seed": UC_CAPITAL_REDRAW_SEED,
            "redraw_salt": UC_CAPITAL_REDRAW_SALT,
            "minimum_cell_donors": UC_CAPITAL_MINIMUM_CELL_DONORS,
            "coarsening_levels": dict(self.coarsening_levels),
            "capital_against_investment_income": dict(
                self.capital_against_investment_income
            ),
            "property_shares": dict(self.property_shares),
        }
        if self.geographic_fold is not None:
            evidence[GEOGRAPHIC_FOLD_EVIDENCE] = dict(self.geographic_fold)
        return evidence


@dataclass(frozen=True)
class UKUCCapitalCoherenceStageTransform:
    """Redraw SPI reporter capital and refresh UC take-up after SPI income."""

    stage: SourceStageSpec
    #: Synthetic fixtures too small for the declared donor floor pass a lower
    #: one; every build runs the declared ``UC_CAPITAL_MINIMUM_CELL_DONORS``.
    minimum_cell_donors: int = UC_CAPITAL_MINIMUM_CELL_DONORS
    last_result: UKUCCapitalCoherenceResult | None = field(default=None, init=False)

    def __call__(self, frame: Frame) -> Frame:
        _assert_stage_parameters(self.stage)
        result = cohere_uc_capital(frame, minimum_cell_donors=self.minimum_cell_donors)
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return UC_CAPITAL_COHERENCE_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        """Return the completed stage's redraw and refresh receipt."""

        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}


def cohere_uc_capital(
    frame: Frame,
    *,
    minimum_cell_donors: int = UC_CAPITAL_MINIMUM_CELL_DONORS,
) -> UKUCCapitalCoherenceResult:
    """Make late SPI UC receipt, FRS capital, and take-up flags coherent."""

    validate_uk_national_frame(frame)
    person = frame.table("person")
    benunit = copy_for_pandas_writes(frame.table("benunit"))
    household = frame.table("household")
    _require_columns(
        person,
        (
            "person_benunit_id",
            "person_household_id",
            "universal_credit_reported",
            PROPERTY_CAPITAL_OWNER_COLUMN,
            *UC_FINANCIAL_INVESTMENT_INCOME_COLUMNS,
        ),
        label="person",
    )
    _require_columns(
        benunit,
        (
            "benunit_id",
            support_channel_column("benunit"),
            "frs_benunit_capital",
            "dependent_children",
            "would_claim_uc",
        ),
        label="benunit",
    )
    _require_columns(
        household,
        (
            "household_id",
            *PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES,
            *PROPERTY_CAPITAL_SECURED_DEBT.values(),
        ),
        label="household",
    )

    reporter = _post_fill_reporter_anchor(person, benunit)
    capital = pd.to_numeric(
        benunit[UC_CAPITAL_REDRAW_OUTPUT], errors="coerce"
    ).to_numpy(dtype=float, na_value=np.nan, copy=True)
    # Sentinel equality is exact (#833): -1.0 is a fixed literal every
    # producer writes verbatim, and an isclose band would reclassify a
    # corrupted near-sentinel value as a declared absence.
    valid_domain = np.isfinite(capital) & (
        (capital == UC_CAPITAL_UNAVAILABLE) | (capital >= 0.0)
    )
    if not valid_domain.all():
        raise ValueError(
            "frs_benunit_capital values must be exactly the named unavailable "
            "sentinel or nonnegative; the open interval between them has no "
            "meaning under the -1 contract."
        )

    channel = benunit[support_channel_column("benunit")].astype(str)
    base = channel.eq(BASE_FRS_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    spi = channel.eq(SPI_SYNTHETIC_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    if np.any(~(base | spi)):
        raise ValueError("UC capital coherence requires only FRS and SPI channels.")
    investment = benunit_financial_investment_income(person, benunit)
    weights = _household_to_benunit_weights(
        benunit,
        person=person,
        household=household,
        household_weights=frame.weights_for("household").values,
    )
    receipt_before = _capital_against_investment_income(
        capital, investment, weights, base=base, spi=spi, reporter=reporter
    )
    redraw = spi
    levels: dict[str, int] = dict.fromkeys(_UC_CAPITAL_LEVELS, 0)
    geographic_fold: dict[str, object] | None = None
    if redraw.any():
        levels, geographic_fold = _redraw_spi_capital(
            benunit,
            person=person,
            household=household,
            weights=weights,
            reporter=reporter,
            base=base,
            redraw=redraw,
            capital=capital,
            investment=investment,
            minimum_cell_donors=minimum_cell_donors,
        )
    receipt_after = _capital_against_investment_income(
        capital, investment, weights, base=base, spi=spi, reporter=reporter
    )

    previous_would_claim = _boolean_values(benunit["would_claim_uc"])
    refreshed_would_claim = previous_would_claim | reporter
    benunit[UC_CAPITAL_REDRAW_OUTPUT] = capital
    # Both programmes read a recorded capital (pe-uk#2018 and #2070,
    # uk-data#513): 0 or more replaces every capital source in the assessable
    # capital, so the household reference person's unit adds the household's
    # property to its financial carrier. The unavailable sentinel -1 is the
    # engine's own default, so the engine's own shares apply there and the
    # sentinel passes through unchanged. A unit that reports Universal Credit
    # keeps its receipt and records no UC share.
    uc_unreported_share = uc_property_capital_share(person, benunit, household)
    uc_share = uc_recorded_property_share(person, benunit, household)
    pension_credit_share = pension_credit_property_capital_share(
        person, benunit, household
    )
    uc_capital = recorded_capital_with_property(capital, uc_share)
    pension_credit_capital = recorded_capital_with_property(
        capital, pension_credit_share
    )
    benunit["uc_reported_capital"] = uc_capital
    benunit["pension_credit_reported_capital"] = pension_credit_capital
    benunit["would_claim_uc"] = refreshed_would_claim
    property_receipt = _property_share_receipt(
        weights=weights,
        base=base,
        spi=spi,
        reporter=reporter,
        carrier=capital,
        shares={
            "universal_credit": (uc_share, uc_capital),
            "pension_credit": (pension_credit_share, pension_credit_capital),
        },
        uc_unreported_share=uc_unreported_share,
    )
    # From policyengine-uk 2.136.1 a unit on the sentinel takes its own share
    # of its household's property, which a recording unit beside it already
    # holds, so the property counts twice there.
    benunit_household = (
        person.drop_duplicates("person_benunit_id")
        .set_index("person_benunit_id")["person_household_id"]
        .reindex(benunit["benunit_id"])
        .to_numpy()
    )
    # Either scheme: a unit that reports Universal Credit records no UC share
    # but may still record the household's Pension Credit property.
    recording = (np.asarray(capital) >= 0.0) & (
        (uc_share > 0.0) | (pension_credit_share > 0.0)
    )
    sentinel_beside = (np.asarray(capital) == UC_CAPITAL_UNAVAILABLE) & np.isin(
        benunit_household, benunit_household[recording]
    )
    # In distinct source households among geographic clone 0's units, a
    # household's copies once: each clone draws its own reporters' capital
    # (microcosm#931).
    tables = {"person": person, "benunit": benunit, "household": household}
    property_receipt["sentinel_units_beside_recorded_property"] = rounded_count(
        distinct_count(
            record_source_households(
                tables,
                "benunit",
                stage=UC_CAPITAL_COHERENCE_STAGE_NAME,
                before_copies=True,
            ),
            sentinel_beside & record_clone_zero_rows(tables, "benunit"),
        )
    )

    result_frame = uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(result_frame)
    return UKUCCapitalCoherenceResult(
        frame=result_frame,
        post_fill_reporter_count=int(reporter.sum()),
        redrawn_spi_reporter_count=int((redraw & reporter).sum()),
        refreshed_would_claim_count=int((~previous_would_claim & reporter).sum()),
        redrawn_spi_benefit_units=int(redraw.sum()),
        coarsening_levels=levels,
        capital_against_investment_income={
            "before": receipt_before,
            "after": receipt_after,
        },
        property_shares=property_receipt,
        geographic_fold=geographic_fold,
    )


def uc_property_capital_share(
    person: pd.DataFrame, benunit: pd.DataFrame, household: pd.DataFrame
) -> np.ndarray:
    """The household property each unit holds for Universal Credit.

    The household's ``UC_PROPERTY_CAPITAL_SOURCES`` at
    ``PROPERTY_CAPITAL_VALUATION`` less the debt secured on each
    (``PROPERTY_CAPITAL_SECURED_DEBT``, floored at zero per class) for the
    household reference person's unit, and nothing for any other unit. In
    benefit-unit row order.
    """

    return _reference_person_unit_property(
        person, benunit, household, sources=UC_PROPERTY_CAPITAL_SOURCES
    )


def uc_recorded_property_share(
    person: pd.DataFrame, benunit: pd.DataFrame, household: pd.DataFrame
) -> np.ndarray:
    """The UC property share a unit's recorded capital carries.

    :func:`uc_property_capital_share`, and none for a unit that reports
    Universal Credit (``UC_PROPERTY_CAPITAL_REPORTER_RULE``): its receipt is a
    fact, and the imputed property would end it. No other unit takes the
    share it does not record. A unit on the unavailable sentinel takes the
    engine's household residual, which subtracts recorded figures only. In
    benefit-unit row order.
    """

    share = uc_property_capital_share(person, benunit, household)
    return np.where(_post_fill_reporter_anchor(person, benunit), 0.0, share)


def pension_credit_property_capital_share(
    person: pd.DataFrame, benunit: pd.DataFrame, household: pd.DataFrame
) -> np.ndarray:
    """The household property each unit holds for Pension Credit.

    The household's ``PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES`` at
    ``PROPERTY_CAPITAL_VALUATION`` less the debt secured on each
    (``PROPERTY_CAPITAL_SECURED_DEBT``, floored at zero per class; owned land
    carries none) for the household reference person's unit, and nothing for
    any other unit. In benefit-unit row order.
    """

    return _reference_person_unit_property(
        person, benunit, household, sources=PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES
    )


def recorded_capital_with_property(
    carrier: np.ndarray, share: np.ndarray
) -> np.ndarray:
    """The carrier plus the property share; the -1 sentinel passes through."""

    carrier = np.asarray(carrier, dtype=float)
    return np.where(carrier >= 0.0, carrier + np.asarray(share, dtype=float), carrier)


def _reference_person_unit_property(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    *,
    sources: tuple[str, ...],
) -> np.ndarray:
    debts = [
        PROPERTY_CAPITAL_SECURED_DEBT[source]
        for source in sources
        if source in PROPERTY_CAPITAL_SECURED_DEBT
    ]
    values = household[[*sources, *debts]].apply(pd.to_numeric, errors="coerce")
    raw = values.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(raw).all() or (raw < 0.0).any():
        raise ValueError(
            f"household {[*sources, *debts]} must be finite and nonnegative."
        )
    property_value = np.zeros(len(household), dtype=float)
    for source in sources:
        net = PROPERTY_CAPITAL_VALUATION * values[source].to_numpy(dtype=float)
        if source in PROPERTY_CAPITAL_SECURED_DEBT:
            debt = values[PROPERTY_CAPITAL_SECURED_DEBT[source]].to_numpy(dtype=float)
            net = np.maximum(net - debt, 0.0)
        property_value += net
    reference_person = person[PROPERTY_CAPITAL_OWNER_COLUMN]
    if not pd.api.types.is_bool_dtype(reference_person.dtype):
        raise ValueError(f"{PROPERTY_CAPITAL_OWNER_COLUMN} must be a boolean column.")
    reference_person = reference_person.to_numpy(dtype=bool)
    per_household = (
        pd.Series(reference_person.astype(int))
        .groupby(person["person_household_id"].to_numpy(), sort=False)
        .sum()
        .reindex(household["household_id"].to_numpy(), fill_value=0)
    )
    if (per_household != 1).any():
        raise ValueError(
            f"{int((per_household != 1).sum())} household(s) do not have exactly "
            "one household reference person to hold their property."
        )
    benunit_household = _benunit_households(benunit, person=person)
    household_value = (
        pd.Series(property_value, index=household["household_id"].to_numpy())
        .reindex(benunit_household)
        .to_numpy(dtype=float)
    )
    if np.isnan(household_value).any():
        raise ValueError("Household property does not cover every benefit unit.")
    holds = (
        benunit["benunit_id"]
        .isin(person.loc[reference_person, "person_benunit_id"])
        .to_numpy(dtype=bool)
    )
    return np.where(holds, household_value, 0.0)


def _property_share_receipt(
    *,
    weights: np.ndarray,
    base: np.ndarray,
    spi: np.ndarray,
    reporter: np.ndarray,
    carrier: np.ndarray,
    shares: Mapping[str, tuple[np.ndarray, np.ndarray]],
    uc_unreported_share: np.ndarray,
) -> dict[str, object]:
    """Aggregate receipt of the property the recorded capitals now carry."""

    available = carrier >= 0.0
    limit = _UC_CAPITAL_RECEIPT_LIMITS[-1]
    receipt: dict[str, object] = {
        "owners": PROPERTY_CAPITAL_OWNERS,
        "valuation": PROPERTY_CAPITAL_VALUATION,
        "secured_debt": dict(PROPERTY_CAPITAL_SECURED_DEBT),
    }
    for programme, (share, recorded) in shares.items():
        with_share = available & (share > 0.0)
        receipt[programme] = {
            name: {
                "benefit_units_with_share": int((rows & with_share).sum()),
                "weighted_share_total": float(
                    (weights * share)[rows & available].sum()
                ),
                "units_moved_above_16000": int(
                    (rows & available & (carrier <= limit) & (recorded > limit)).sum()
                ),
            }
            for name, rows in (("frs", base), ("spi", spi))
        }
    uc_recorded = shares["universal_credit"][1]
    receipt["uc_reporters_recorded_capital_above_16000"] = {
        name: int((rows & reporter & (uc_recorded > limit)).sum())
        for name, rows in (("frs", base), ("spi", spi))
    }
    # The units the reporter rule leaves without the share they would hold,
    # and that share.
    withheld = available & reporter & (uc_unreported_share > 0.0)
    receipt["uc_reporters_keeping_receipt"] = {
        name: {
            "benefit_units": int((rows & withheld).sum()),
            "weighted_share_withheld": float(
                (weights * uc_unreported_share)[rows & withheld].sum()
            ),
            "units_kept_at_or_below_16000": int(
                (
                    rows
                    & withheld
                    & (carrier <= limit)
                    & (carrier + uc_unreported_share > limit)
                ).sum()
            ),
        }
        for name, rows in (("frs", base), ("spi", spi))
    }
    return receipt


def _post_fill_reporter_anchor(
    person: pd.DataFrame, benunit: pd.DataFrame
) -> np.ndarray:
    amounts = pd.to_numeric(
        person["universal_credit_reported"], errors="coerce"
    ).fillna(0.0)
    reporter_ids = person.loc[amounts > 0.0, "person_benunit_id"]
    return benunit["benunit_id"].isin(reporter_ids).to_numpy(dtype=bool)


def _redraw_spi_capital(
    benunit: pd.DataFrame,
    *,
    person: pd.DataFrame,
    household: pd.DataFrame,
    weights: np.ndarray,
    reporter: np.ndarray,
    base: np.ndarray,
    redraw: np.ndarray,
    capital: np.ndarray,
    investment: np.ndarray,
    minimum_cell_donors: int = UC_CAPITAL_MINIMUM_CELL_DONORS,
) -> tuple[dict[str, int], dict[str, object] | None]:
    """Redraw ``redraw`` units' capital from base donors in their cell.

    A cell is reporter status x investment-income band x couple x
    dependent-children band. A cell with fewer than ``minimum_cell_donors``
    donors widens in the declared ``UC_CAPITAL_COARSENING`` order; reporter
    status is never coarsened, and an empty reporter-status pool refuses.
    Each survey benefit unit donates once: geographic clone 0's units
    donate alone, each at the clone count times its weight, which are the
    donors and weights of a one-clone spine, so the draw is that spine's
    whatever the other clones hold
    (``clone_strata.clone_zero_training_fold``, microcosm#1815). A cell's
    donors are counted in survey records, the distinct replica keys among
    its rows, while every other copy counts as a record of its own. Returns
    the number of redrawn units drawn at each level, and on a frame of more
    than one geographic clone the receipt of how many units' clones differ
    on the cell and capital, which the donors leave out
    (``household_lineage.geographic_fold_receipt``; None on one clone).
    """

    if not isinstance(minimum_cell_donors, int) or minimum_cell_donors <= 0:
        raise ValueError("minimum_cell_donors must be a positive integer.")
    child_band = _dependent_children_band(benunit["dependent_children"])
    couple = frs_uc_couple_mask(person, benunit)
    income_band = _investment_income_band(investment)
    last_band = len(UC_CAPITAL_INCOME_BAND_EDGES)
    # Domain-validated upstream: every non-sentinel value is >= 0. Geographic
    # clone 0's units donate alone, each at the clone count times its weight,
    # as a one-clone spine's donors do (microcosm#1815). Every clone of a
    # donor shares its key group.
    fold = clone_zero_training_fold(
        {"person": person, "benunit": benunit, "household": household},
        "benunit",
        base & (capital >= 0.0) & (weights > 0.0),
        weights,
        inputs=pd.DataFrame(
            {
                "reporter": np.asarray(reporter),
                "income_band": np.asarray(income_band),
                "couple": np.asarray(couple),
                "child_band": np.asarray(child_band),
                "capital": np.asarray(capital),
            }
        ),
    )
    geographic_fold = geographic_fold_receipt(
        {"person": person, "benunit": benunit, "household": household},
        "benunit",
        fold,
        stage=UC_CAPITAL_COHERENCE_STAGE_NAME,
    )
    donor, donor_weight = fold.kept, fold.weights
    target_ids = benunit["benunit_id"].to_numpy()
    draws = stable_identity_uniforms(
        target_ids,
        seed=UC_CAPITAL_REDRAW_SEED,
        salt=UC_CAPITAL_REDRAW_SALT,
    )
    source_capital = capital.copy()
    levels = dict.fromkeys(_UC_CAPITAL_LEVELS, 0)
    cells = sorted(
        set(
            zip(
                reporter[redraw],
                income_band[redraw],
                couple[redraw],
                child_band[redraw],
                strict=True,
            )
        )
    )
    for is_reporter, band, is_couple, children in cells:
        target_cell = (
            redraw
            & (reporter == is_reporter)
            & (income_band == band)
            & (couple == is_couple)
            & (child_band == children)
        )
        same_status = donor & (reporter == is_reporter)
        candidates = [
            (
                "exact_cell",
                same_status
                & (income_band == band)
                & (couple == is_couple)
                & (child_band == children),
            ),
            (
                UC_CAPITAL_COARSENING[0],
                same_status & (income_band == band) & (couple == is_couple),
            ),
            (UC_CAPITAL_COARSENING[1], same_status & (income_band == band)),
            *(
                (
                    UC_CAPITAL_COARSENING[2],
                    same_status & (np.abs(income_band - band) <= width),
                )
                for width in range(1, last_band + 1)
            ),
            (UC_CAPITAL_COARSENING[3], same_status),
        ]
        level, donor_cell = next(
            (
                (name, pool)
                for name, pool in candidates
                if _survey_records(fold.key_group, pool) >= minimum_cell_donors
            ),
            candidates[-1],
        )
        if not donor_cell.any():
            raise ValueError(
                "UC capital redraw has no positive-weight base-FRS donors with "
                f"available capital for UC reporter status {bool(is_reporter)}."
            )
        donor_rows = pd.DataFrame(
            {
                "benunit_id": target_ids[donor_cell],
                "capital": source_capital[donor_cell],
                "weight": donor_weight[donor_cell],
            }
        ).sort_values(["capital", "benunit_id"], kind="mergesort")
        donor_values = donor_rows["capital"].to_numpy(dtype=float)
        donor_weights = donor_rows["weight"].to_numpy(dtype=float)
        cdf = np.cumsum(donor_weights) / float(donor_weights.sum())
        selected = np.searchsorted(cdf, draws[target_cell], side="right")
        capital[target_cell] = donor_values[np.minimum(selected, len(cdf) - 1)]
        levels[level] += int(target_cell.sum())
    return levels, geographic_fold


def _survey_records(key_group: np.ndarray, pool: np.ndarray) -> int:
    """The survey records among a donor pool's rows: its distinct key groups.

    ``key_group`` is the code of each row's replica key, which a record's
    geographic clones share, so a record counts once; a frame without
    geographic clones holds one record per row.
    """

    return int(np.unique(key_group[pool]).size)


def _investment_income_band(investment: np.ndarray) -> np.ndarray:
    """Band 0 for no investment income, then one band per declared edge."""

    values = np.asarray(investment, dtype=float)
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("investment income must be finite and nonnegative.")
    return np.searchsorted(
        np.asarray(UC_CAPITAL_INCOME_BAND_EDGES), values, side="left"
    ).astype(np.int8)


def _capital_against_investment_income(
    capital: np.ndarray,
    investment: np.ndarray,
    weights: np.ndarray,
    *,
    base: np.ndarray,
    spi: np.ndarray,
    reporter: np.ndarray,
) -> dict[str, object]:
    """Units whose investment income implies capital above a UC limit they lack."""

    implied = np.asarray(investment, dtype=float) / UC_CAPITAL_IMPLIED_YIELD
    receipt: dict[str, object] = {}
    for limit in _UC_CAPITAL_RECEIPT_LIMITS:
        incoherent = (implied > limit) & (capital <= limit)
        receipt[f"implied_above_{int(limit)}_capital_at_or_below"] = {
            name: {
                "benefit_units": int((rows & incoherent).sum()),
                "weighted_benefit_units": float(weights[rows & incoherent].sum()),
            }
            for name, rows in (("frs", base), ("spi", spi))
        }
    upper = _UC_CAPITAL_RECEIPT_LIMITS[-1]
    receipt[f"spi_reporters_capital_above_{int(upper)}"] = int(
        (spi & reporter & (capital > upper)).sum()
    )
    return receipt


def _household_to_benunit_weights(
    benunit: pd.DataFrame,
    *,
    person: pd.DataFrame,
    household: pd.DataFrame,
    household_weights: np.ndarray,
) -> np.ndarray:
    weight_by_household = pd.Series(
        np.asarray(household_weights, dtype=float),
        index=household["household_id"],
    )
    weights = pd.Series(_benunit_households(benunit, person=person)).map(
        weight_by_household
    )
    if weights.isna().any():
        raise ValueError("Household weights do not cover every benefit unit.")
    values = weights.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("Mapped benefit-unit weights must be finite and nonnegative.")
    return values


def _benunit_households(benunit: pd.DataFrame, *, person: pd.DataFrame) -> np.ndarray:
    """Each benefit unit's household id, in benefit-unit row order."""

    placements = person[["person_benunit_id", "person_household_id"]].drop_duplicates()
    if placements["person_benunit_id"].duplicated().any():
        raise ValueError("Every benefit unit must map to exactly one household.")
    return (
        benunit["benunit_id"]
        .map(placements.set_index("person_benunit_id")["person_household_id"])
        .to_numpy()
    )


def _dependent_children_band(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    if (
        not np.isfinite(numeric).all()
        or (numeric < 0.0).any()
        or not np.equal(numeric, np.floor(numeric)).all()
    ):
        raise ValueError("dependent_children must contain nonnegative integers.")
    return np.minimum(numeric, 3.0).astype(np.int8)


def _boolean_values(values: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not numeric.isin((0, 1)).all():
        raise ValueError(f"{values.name} must contain only boolean/0/1 values.")
    return numeric.to_numpy(dtype=bool)


def _assert_stage_parameters(stage: SourceStageSpec) -> None:
    derived = [
        operation.parameters.get("derived")
        for operation in stage.operations
        if operation.kind == "derive"
    ]
    if derived != [UC_CAPITAL_COHERENCE_DERIVED]:
        raise ValueError(
            "uc_capital_coherence must declare one derive operation with the "
            f"code's derivations {UC_CAPITAL_COHERENCE_DERIVED}, got {derived}."
        )
    redraw = [
        operation
        for operation in stage.operations
        if operation.kind == "redraw_spi_reporter_capital"
    ]
    if len(redraw) != 1:
        raise ValueError(
            "uc_capital_coherence must declare one redraw_spi_reporter_capital "
            "operation."
        )
    parameters = redraw[0].parameters
    expected = {
        "output": UC_CAPITAL_REDRAW_OUTPUT,
        "rows": UC_CAPITAL_REDRAW_ROWS,
        "donor_rows": UC_CAPITAL_REDRAW_DONOR_ROWS,
        "reporter_status": UC_CAPITAL_REPORTER_STATUS,
        "investment_income": UC_CAPITAL_INVESTMENT_INCOME,
        "investment_income_band_edges": list(UC_CAPITAL_INCOME_BAND_EDGES),
        "minimum_cell_donors": UC_CAPITAL_MINIMUM_CELL_DONORS,
        "coarsening": list(UC_CAPITAL_COARSENING),
        "seed": UC_CAPITAL_REDRAW_SEED,
        "salt": UC_CAPITAL_REDRAW_SALT,
        "couple_status": "is_uc_couple",
    }
    actual = {key: parameters.get(key) for key in expected}
    if actual != expected:
        drifted = sorted(key for key in expected if actual[key] != expected[key])
        raise ValueError(
            "uc_capital_coherence redraw parameters drifted on "
            f"{drifted}: expected {expected}, got {actual}."
        )


def _require_columns(
    frame: pd.DataFrame, columns: tuple[str, ...], *, label: str
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"UC capital coherence {label} columns missing: {missing}.")
