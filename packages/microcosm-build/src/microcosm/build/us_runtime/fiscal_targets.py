"""US fiscal target-profile requirements and declared target facts.

JCT tax-expenditure rows must be computed from simple neutralization reforms:
run baseline income tax, neutralize one provision, run income tax again, and
use ``reform_income_tax - baseline_income_tax`` as the per-household
calibration row. This avoids treating tax expenditures as ordinary aggregate
columns.
"""

from __future__ import annotations

import enum
import itertools
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from importlib.resources import files
from typing import Any, Literal, NamedTuple, assert_never

from microcosm.build.cross_grain import cross_grain_metadata
from microcosm.build.gates import TargetCoverageRequirement
from microcosm.build.ledger_cells import (
    LedgerRowConflictError,
    one_row_per_cell,
    one_target_per_ledger_cell,
    restricting,
    values_agree,
)
from microcosm.build.ledger_targets import (
    LedgerTargetParityReport,
    LedgerTargetReference,
    _normalize_period_value,
    _period_key_from_value,
    apply_ledger_target_profile,
    compile_ledger_target_references,
    constraint_bound_shadowing_dimensions,
    hierarchy_seed_from_catalog,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CongressionalDistrictPlans,
    congressional_district_plans,
    congressional_district_vintage_sources,
    prepare_congressional_district_vintage_crosswalk,
    translate_congressional_district_facts_to_current_vintage,
)
from microcosm.build.us_runtime.cross_grain_declarations import (
    NationalSoiNesting,
    NationalSoiPair,
    us_national_hold_outs,
    us_national_soi_nesting,
)
from microcosm.build.us_runtime.educational_attainment import (
    S1501_BINDING_UNIVERSE,
    US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN,
    US_EDUCATIONAL_ATTAINMENT_CLASSES,
    US_EDUCATIONAL_ATTAINMENT_CLASSES_METADATA_KEY,
    US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY,
    US_EDUCATIONAL_ATTAINMENT_TARGET_MATERIALIZER,
)
from microcosm.build.us_runtime.fiscal_target_registers import (
    us_fiscal_target_register,
)
from microcosm.build.us_runtime.fsa_student_loan_targets import (
    FSA_SOURCE_NAME,
    apply_fsa_student_loan_plan,
    plan_fsa_student_loan_targets,
)
from microcosm.build.us_runtime.source_vintage import (
    RestampShadowsNewerVintageError,
    SourceVintageCorrection,
    apply_source_vintage_corrections,
    check_restamps_stay_out_of_aging_indexes,
    source_vintage_corrections,
)
from microcosm.build.us_runtime.target_aging import (
    age_us_dollar_targets,
    enforce_period_contract,
)
from microcosm.build.us_runtime.target_sets import (
    require_declared_us_target_levels,
)
from microcosm.calibrate import (
    CalibrationHierarchy,
    CalibrationHierarchySeed,
    HierarchyCategory,
    HierarchyGeography,
    HierarchyNode,
    TargetRegistry,
    TargetSpec,
    calibration_provider_label,
    calibration_variable_label,
)
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_POSTAL

__all__ = [
    "AmbiguousSoiCapitalGainsControlError",
    "US_FISCAL_MACRO_REALISM_BANDS",
    "US_FISCAL_TARGET_REGISTRY",
    "US_FISCAL_TARGET_SPECS",
    "US_FISCAL_TARGET_COVERAGE_REQUIREMENTS",
    "US_FISCAL_TARGET_LEDGER_REFERENCES",
    "US_FISCAL_TARGET_REFERENCES",
    "US_FISCAL_TARGET_SUPPORT_EXCLUSIONS",
    "US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS",
    "US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES",
    "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS",
    "US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES",
    "US_FISCAL_LEDGER_PARITY_REGISTRY",
    "US_FISCAL_LEDGER_PARITY_REPORT",
    "US_JCT_TAX_EXPENDITURE_REFORMS",
    "US_JCT_TAX_EXPENDITURE_TARGET_SPECS",
    "US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES",
    "SOI_VARIABLE_MAP",
    "US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND",
    "US_SOI_FISCAL_TARGET_SPECS",
    "US_SOI_FISCAL_TARGET_REFERENCES",
    "US_STATE_INCOME_TAX_TARGET_SPECS",
    "US_STATE_INCOME_TAX_TARGET_REFERENCES",
    "US_STATE_AGE_BAND_RECORD_SET_SPEC_ID",
    "SimpleTaxExpenditureReform",
    "compile_us_fiscal_target_registry",
    "is_us_state_age_band_fact",
    "require_complete_us_s1501_attainment_cells",
    "us_fiscal_target_exclusion_receipt",
    "us_state_age_band_population_totals",
    "us_target_is_held_out_known_gap",
]

TaxExpenditureReformKind = Literal["neutralize_variable"]
TaxExpenditureMatrixRow = Literal["reform_minus_baseline_income_tax"]


def _us_hierarchy_seed(
    provider_id: str,
    category_id: str,
    *,
    category_label: str = "",
) -> CalibrationHierarchySeed:
    """Build the explicit provider/category declaration for a selected US row."""

    provider_label = calibration_provider_label("us", provider_id)
    if provider_label is None:
        raise ValueError(
            f"US calibration provider {provider_id!r} has no declared label."
        )
    resolved_category_label = category_label or calibration_variable_label(
        "us", provider_id, category_id
    )
    if not resolved_category_label:
        raise ValueError(
            f"US calibration category {provider_id!r}/{category_id!r} has no "
            "declared label."
        )
    return CalibrationHierarchySeed(
        provider=HierarchyNode(provider_id, provider_label),
        category=HierarchyCategory(
            f"{provider_id}.{category_id}",
            resolved_category_label,
            provider_id,
        ),
        # Programmatic US references use the category's reviewed display label
        # when target compilation changes the period or combines facts. Direct,
        # unchanged references still take their target label from Chronicle.
        target_label=resolved_category_label,
    )


#: Declared in ``us/fiscal_target_registers.json`` (``soi_amount_measure_variables``), with the notes on its entries.
SOI_AMOUNT_MEASURE_VARIABLES: dict[str, str] = us_fiscal_target_register(
    "soi_amount_measure_variables"
)


#: Declared in ``us/fiscal_target_registers.json`` (``soi_return_measure_variables``), with the notes on its entries.
SOI_RETURN_MEASURE_VARIABLES: dict[str, str] = us_fiscal_target_register(
    "soi_return_measure_variables"
)


#: Declared in ``us/fiscal_target_registers.json`` (``soi_variables``), with the notes on its entries.
SOI_VARIABLE_MAP: dict[str, str] = us_fiscal_target_register("soi_variables")

#: Declared in ``us/fiscal_target_registers.json`` (``soi_base_variable_overrides``).
_SOI_BASE_VARIABLE_OVERRIDES: dict[str, tuple[str, ...]] = us_fiscal_target_register(
    "soi_base_variable_overrides"
)

_SOI_EITC_CHILD_COUNT_LAYOUT_DIMENSIONS = frozenset(
    {
        "us.tax.earned_income_credit_qualifying_children",
        "us.tax.eitc_qualifying_children",
    }
)
_SOI_EITC_DECOMPOSITION_AMOUNT_MEASURES = frozenset({"eitc_total"})
_SOI_EITC_DECOMPOSITION_RETURN_MEASURES = frozenset({"eitc_returns"})
_SOI_EITC_TOTAL_AMOUNT_MEASURES = frozenset(
    {"eitc_amount", "total_earned_income_credit_amount"}
)
_SOI_EITC_TOTAL_RETURN_MEASURES = frozenset(
    {"eitc_claims", "total_earned_income_credit_returns"}
)
_SOI_TOTAL_UPRATED_AMOUNT_MEASURES = frozenset({"taxable_interest_amount"})
_SOI_TOTAL_UPRATED_RETURN_MEASURES = frozenset({"taxable_interest_returns"})
_SOI_TOTAL_UPRATED_DECOMPOSITION_MEASURES = (
    _SOI_TOTAL_UPRATED_AMOUNT_MEASURES | _SOI_TOTAL_UPRATED_RETURN_MEASURES
)
#: Lowest AGI edge a state Historic Table 2 band may have to bind
#: (microcosm#940). The SOI slice materializer counts every tax unit in the
#: band, filer or not, so a return count is the same concept as a tax-unit
#: count only where filing is near universal; the national size-of-AGI
#: classes use the same floor for the same reason (microcosm#958).
US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND = 100_000.0
_SOI_STATE_AGI_BAND_MEASURES = frozenset({"return_count", "adjusted_gross_income"})
#: Period-stripped record-set prefixes: a state's AGI bands, and the state
#: all-returns totals the bands are rebased onto.
_SOI_STATE_AGI_BAND_RECORD_SET_PREFIX = "irs_soi.historic_table_2.state_agi."
_SOI_STATE_AGI_BAND_CONTROL_RECORD_SET_PREFIX = "irs_soi.historic_table_2.state_broad."
_SOI_STATE_AGI_BAND_REBASE_FLAG = "requires_state_agi_band_rebase"
_SOI_FORM_W2_ITEM_LAYOUT_DIMENSION = "irs_soi.form_w2_item"
_SOI_FORM_W2_SOCIAL_SECURITY_TIP_ITEMS = frozenset(
    {
        "box_7_social_security_tips",
    }
)
_SOI_ITEMIZED_ONLY_VARIABLES = frozenset(
    {
        "charitable_deduction",
        "deductible_mortgage_interest",
        "interest_deduction",
        "itemized_taxable_income_deductions",
        "medical_expense_deduction",
        "real_estate_taxes",
        "salt_deduction",
    }
)


#: Declared in ``us/fiscal_target_registers.json`` (``direct_targets``), with the notes on its entries.
DIRECT_LEDGER_TARGETS: dict[
    tuple[str, str, str | None], tuple[str, str, dict[str, str]]
] = us_fiscal_target_register("direct_targets")


IndicatorBaseVariables = str | tuple[str, ...]
IndicatorLedgerTarget = tuple[IndicatorBaseVariables, str, dict[str, str]]


#: Declared in ``us/fiscal_target_registers.json`` (``indicator_targets``), with the notes on its entries.
INDICATOR_LEDGER_TARGETS: dict[tuple[str, str], IndicatorLedgerTarget] = (
    us_fiscal_target_register("indicator_targets")
)


#: Declared in ``us/fiscal_target_registers.json`` (``support_exclusions``), each entry with its reason.
US_FISCAL_TARGET_SUPPORT_EXCLUSIONS: dict[str, str] = us_fiscal_target_register(
    "support_exclusions"
)

#: Declared in ``us/fiscal_target_registers.json`` (``all_vintage_support_exclusions``); its description says how a fact matches an entry at every vintage.
US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS: frozenset[str] = (
    us_fiscal_target_register("all_vintage_support_exclusions")
)

#: Declared in ``us/fiscal_target_registers.json`` (``exclusion_vintage_bypasses``); adding an entry needs review.
US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES: dict[str, str] = us_fiscal_target_register(
    "exclusion_vintage_bypasses"
)

#: Declared in ``us/fiscal_target_registers.json`` (``source_column_exclusions``); its description gives the IRS column definitions (microcosm#1038).
US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS: dict[tuple[str, str], str] = (
    us_fiscal_target_register("source_column_exclusions")
)

#: Declared in ``us/fiscal_target_registers.json`` (``deferred_district_measures``): the measures of an IRS SOI congressional-district file whose district facts compile to no target yet, each with its reason (microcosm#1760, microcosm#1731).
US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES: dict[str, str] = us_fiscal_target_register(
    "deferred_district_measures"
)


@dataclass(frozen=True)
class SimpleTaxExpenditureReform:
    """A JCT target row backed by one simple neutralization reform.

    The builder implementation should construct a PolicyEngine reform that
    calls ``neutralize_variable(neutralized_variable)``, calculate
    ``income_tax`` under both baseline and reform, and calibrate to the
    household-level delta ``reform - baseline``.
    """

    target_name: str
    neutralized_variable: str
    measure: str
    period: int | str
    source: str = ""
    kind: TaxExpenditureReformKind = "neutralize_variable"
    output_variable: str = "income_tax"
    matrix_row: TaxExpenditureMatrixRow = "reform_minus_baseline_income_tax"

    @classmethod
    def from_target_reference(
        cls, reference: LedgerTargetReference
    ) -> SimpleTaxExpenditureReform:
        """Build the reform contract from a declared JCT target row."""
        return cls(
            target_name=reference.name,
            neutralized_variable=reference.metadata.get("neutralized_variable", ""),
            source=reference.source or "",
            measure=reference.measure or "",
            period=reference.period or 0,
            kind=reference.metadata.get("kind", ""),
            output_variable=reference.metadata.get("output_variable", ""),
            matrix_row=reference.metadata.get("matrix_row", ""),
        )

    def __post_init__(self) -> None:
        if not self.target_name:
            raise ValueError("target_name is required.")
        if not self.neutralized_variable:
            raise ValueError(f"{self.target_name}: neutralized_variable is required.")
        if self.measure != self.target_name:
            raise ValueError(
                f"{self.target_name}: JCT targets must use a precomputed "
                "measure column named after the target row, not an ordinary "
                "income_tax column."
            )
        if self.kind != "neutralize_variable":
            raise ValueError(
                f"{self.target_name}: JCT targets must use a simple "
                "neutralize_variable reform."
            )
        if self.output_variable != "income_tax":
            raise ValueError(
                f"{self.target_name}: JCT targets must fit the income_tax delta."
            )
        if self.matrix_row != "reform_minus_baseline_income_tax":
            raise ValueError(
                f"{self.target_name}: JCT matrix row must be reform income_tax "
                "minus baseline income_tax."
            )

    def coverage_requirement(self) -> TargetCoverageRequirement:
        """The target-profile requirement satisfied by this JCT row."""
        return TargetCoverageRequirement(
            requirement_id=f"jct_tax_expenditure:{self.neutralized_variable}",
            label=f"JCT tax expenditure for {self.neutralized_variable}",
            accepted_names=(self.target_name,),
            required_measures=(self.target_name,),
            required_metadata=(
                ("kind", self.kind),
                ("output_variable", self.output_variable),
                ("matrix_row", self.matrix_row),
                ("neutralized_variable", self.neutralized_variable),
            ),
            notes=(
                "Must be computed as a simple neutralize_variable reform and "
                "calibrated to income_tax(reform) - income_tax(baseline)."
            ),
        )


def _load_us_fiscal_target_references() -> tuple[LedgerTargetReference, ...]:
    payload = _load_us_fiscal_target_manifest()
    if payload.get("country") != "us":
        raise ValueError("US fiscal target manifest must declare country='us'.")
    allowed_operations = set(payload.get("allowed_value_operations") or ())
    if allowed_operations != {"identity"}:
        raise ValueError(
            "US fiscal target references currently permit only identity value "
            f"resolution from Ledger facts; got {sorted(allowed_operations)!r}."
        )
    hierarchy = payload.get("hierarchy")
    if not isinstance(hierarchy, dict):
        raise ValueError("US fiscal target manifest requires a hierarchy catalog.")
    references = []
    for raw in payload["target_references"]:
        normalized = dict(raw)
        category_id = str(normalized.pop("category_id", ""))
        normalized["hierarchy"] = hierarchy_seed_from_catalog(
            hierarchy,
            category_id,
            target_id=str(normalized.get("name") or ""),
        )
        references.append(LedgerTargetReference(**normalized))
    return tuple(references)


def _load_us_fiscal_target_profile() -> dict[str, Any]:
    payload = _load_us_fiscal_target_manifest()
    profile = payload.get("target_profile") or {}
    if not isinstance(profile, dict):
        raise ValueError("US fiscal target manifest target_profile must be an object.")
    return profile


def _load_us_fiscal_target_manifest() -> dict[str, Any]:
    payload = json.loads(
        files("microcosm.build.us")
        .joinpath("fiscal_target_references.json")
        .read_text()
    )
    if not isinstance(payload, dict):
        raise ValueError("US fiscal target manifest must be a JSON object.")
    return payload


#: Census Vintage 2025 state resident population by age group
#: (PolicyEngine/chronicle#417): single years 0 to 5, then 6 to 11, 12 to 17,
#: 18 to 24, ten-year groups to 64, 65 to 74, and 75 and over, for every state
#: and DC at July 1, 2024. The ACS local-area release calibrates each state's
#: age mix to them (microcosm#1528). The default compile keeps the Vintage 2024
#: five-year state groups, so these bind only with ``state_age_band_targets``.
US_STATE_AGE_BAND_RECORD_SET_SPEC_ID = (
    "census_pep.v2025.state_resident_population_age_bands.v1"
)


def is_us_state_age_band_fact(fact: object) -> bool:
    """Whether ``fact`` is a Census Vintage 2025 state age-group count."""

    return (
        _str_at(fact, "layout", "record_set_spec_id")
        == US_STATE_AGE_BAND_RECORD_SET_SPEC_ID
    )


def us_state_age_band_population_totals(
    facts: Iterable[object], *, period: int | str
) -> dict[str, float]:
    """Each state's all-ages total from the Vintage 2025 age-group package.

    Beside its fifteen age groups, the package gives every state and DC its
    resident population at all ages (``groupby_value_id`` ``all``). The
    compile turns no such row into a target, because it carries no age
    bound; the ACS local-area release reads the totals here to replace its
    PUMA ladder's 2020 state populations (microcosm#1528). Keys are two-digit
    state FIPS codes. Raises ``ValueError`` on a total that names no state,
    is not a positive finite number, or repeats a state.
    """

    totals: dict[str, float] = {}
    for fact in facts:
        if not is_us_state_age_band_fact(fact):
            continue
        if _str_at(fact, "layout", "groupby_value_id") != "all":
            continue
        if str(_period_value(fact)) != str(period):
            continue
        source_record_id = _source_record_id(fact)
        state_fips = _state_fips(fact)
        if _geography_level(fact) != "state" or state_fips is None:
            raise ValueError(f"{source_record_id} names no US state.")
        try:
            value = float(_at(fact, "value"))
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{source_record_id} is not a positive population: "
                f"{_at(fact, 'value')!r}."
            )
        if state_fips in totals:
            raise ValueError(
                f"State {state_fips} has two Vintage 2025 all-ages totals for {period}."
            )
        totals[state_fips] = value
    return totals


def compile_us_fiscal_target_registry(
    facts: object,
    *,
    target_period: int | str = 2024,
    congressional_district_vintage_crosswalk: object | None = None,
    age_targets: bool = False,
    allow_unaged_dollar_targets: bool = False,
    state_age_band_targets: bool = False,
    student_loan_targets: bool = False,
    attainment_targets: bool = False,
    supersede_stale_soi_ptc_with_cms_aca: bool = True,
) -> TargetRegistry:
    """Resolve US fiscal targets from an external Ledger fact feed.

    Args:
        facts: The Ledger consumer facts feed.
        target_period: The build period targets are compiled for.
        congressional_district_vintage_crosswalk: Optional CD vintage crosswalk.
        age_targets: Opt into compile-time period aging of dollar-amount
            targets whose source period differs from ``target_period``
            (PolicyEngine/microcosm#116, #212). When enabled, dollar amounts
            are scaled by CBO revenue-projection growth ratios drawn from the
            facts feed under the named ``cbo_growth_factor_aging`` model;
            counts stay raw. See
            :mod:`microcosm.build.us_runtime.target_aging`.
        allow_unaged_dollar_targets: The period contract is always enforced
            (PolicyEngine/ledger#71): compiling an ageable observation dollar
            level at a period other than its fact period raises
            :class:`~microcosm.build.us_runtime.target_aging.PeriodContractError`
            unless aging transformed it. Set this to record an explicit,
            auditable waiver instead of raising; every waived target carries
            ``period_contract_waiver`` metadata in diagnostics.
        state_age_band_targets: Compile the Census Vintage 2025 state age-group
            counts (``US_STATE_AGE_BAND_RECORD_SET_SPEC_ID``) as
            ``census_population`` targets. The ACS local-area release sets it
            (microcosm#1528); without it the compile drops those facts before
            it selects references, so the default surface stays the same.
        student_loan_targets: Bind Federal Student Aid's portfolio facts
            (``ed_fsa``) to the SCF education-debt stage's person balances
            (microcosm#1074; see
            :mod:`microcosm.build.us_runtime.fsa_student_loan_targets`). Only
            a build that carries those columns can materialize the targets,
            so the release tool sets this with ``--scf-education-debt``;
            otherwise the facts are inert.
        attainment_targets: Bind the ACS S1501 state attainment cells to the
            auxiliary ``cps_educational_attainment`` person column
            (microcosm#297). Only a build that carries the column can
            materialize them, so the release tool sets this with
            ``--cps-educational-attainment``; otherwise the facts are inert.
            The release tool then holds the compiled cells to the reviewed
            set (:func:`require_complete_us_s1501_attainment_cells`).
    """
    materialized_facts = _without_source_column_concept_exclusions(tuple(facts))
    # The districts of both plans, when the compile puts the district facts on
    # the current plan: a sum of a district file's rows must hold each of them.
    district_plans: CongressionalDistrictPlans | None = None
    if congressional_district_vintage_crosswalk is not None:
        # One read: the crosswalk may be a one-shot iterable of rows.
        crosswalk = prepare_congressional_district_vintage_crosswalk(
            congressional_district_vintage_crosswalk
        )
        materialized_facts = translate_congressional_district_facts_to_current_vintage(
            materialized_facts,
            crosswalk,
        )
        district_plans = congressional_district_plans(crosswalk)
    reference_facts = (
        materialized_facts
        if state_age_band_targets
        else tuple(
            fact for fact in materialized_facts if not is_us_state_age_band_fact(fact)
        )
    )
    student_loan_plan = (
        plan_fsa_student_loan_targets(materialized_facts, target_period=target_period)
        if student_loan_targets
        else None
    )
    # Restamped Chronicle facts (a pinned artifact labelled with a later
    # build year, PolicyEngine/chronicle#117). Refuses a restamp that is not
    # in the reviewed register, or one an aging index would read at its stamp.
    restamps = source_vintage_corrections(materialized_facts)
    if age_targets:
        check_restamps_stay_out_of_aging_indexes(materialized_facts, restamps)
    references = (
        # The S1501 cells bind the attainment stage's column, so only a build
        # that runs the stage compiles them, and a build without it never
        # reads, let alone validates, an S1501 fact (microcosm#297).
        *_dynamic_us_fiscal_target_references(
            reference_facts,
            target_period=target_period,
            restamps=restamps,
            attainment_targets=attainment_targets,
        ),
        *_references_for_target_period(
            US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES,
            target_period=target_period,
        ),
        *(student_loan_plan.references if student_loan_plan is not None else ()),
    )
    registry = compile_ledger_target_references(
        materialized_facts,
        references,
        country="us",
    )
    if student_loan_plan is not None:
        # FSA references resolve at their own reference quarter; the plan
        # moves them to the build period at their reconciled values
        # (microcosm#1074), before any pass that reads periods or ages.
        registry = apply_fsa_student_loan_plan(
            registry, student_loan_plan, target_period=target_period
        )
    registry = _uprate_cross_period_eitc_decompositions(registry)
    registry = _with_derived_chip_enrollment_targets(registry)
    registry = _without_m_chip_state_chip_enrollment_targets(registry)
    registry = _with_derived_cms_aca_aptc_targets(
        registry,
        materialized_facts,
        target_period=target_period,
    )
    if supersede_stale_soi_ptc_with_cms_aca:
        registry = _without_stale_soi_ptc_targets_superseded_by_cms_aca(registry)
    registry = _rebase_stale_soi_taxable_interest_distributions(
        registry,
        materialized_facts,
        target_period=target_period,
    )
    registry = _rebase_stale_soi_capital_gains_distributions(
        registry,
        materialized_facts,
        target_period=target_period,
        district_plans=district_plans,
    )
    # After rows 2 and 1, which own taxable interest and capital gains, and
    # before the state AGI bands, which are shares of the state total that
    # binds: a band follows its state total onto the newer national level.
    registry = _nest_soi_state_rows_in_newer_national_controls(registry)
    registry = _rebase_soi_state_agi_bands(registry, materialized_facts)
    registry = apply_ledger_target_profile(
        registry,
        _load_us_fiscal_target_profile(),
        context={
            "country": "us",
            "target_period": target_period,
        },
    )
    # From here on restamped facts are read at their data year: aging starts
    # from it and the period contract checks it. Selection and the rebase
    # controls above still saw the stamp.
    registry = apply_source_vintage_corrections(registry, restamps)
    if age_targets:
        # Final nominal transform: age dollar amounts from their source period
        # to the build period on the fully within-surface-aligned registry
        # (PolicyEngine/microcosm#116, #212; fact/computed boundary in
        # PolicyEngine/ledger#71).
        registry = age_us_dollar_targets(
            registry,
            materialized_facts,
            target_period=target_period,
        )
    registry = enforce_period_contract(
        registry,
        target_period=target_period,
        allow_unaged_dollar_targets=allow_unaged_dollar_targets,
    )
    # The level contract: every compiled target has a level that the US level
    # rule declares (us/spec/target_sets.yaml). It runs here, where the targets
    # are compiled, so a new level in a feed stops a build before the build
    # loads a frame or runs the engine (microcosm#1728).
    require_declared_us_target_levels(registry.specs)
    # One target for each calibration cell, on the targets that the
    # calibration reads: two sources that give one quantity at one geography
    # two values, at any level and from any pass, refuse the compile, and
    # targets of one cell with one value are one target (reviews of
    # microcosm#1791).
    return TargetRegistry(
        one_target_per_ledger_cell(registry.specs, prefer=_dropped_by_solve_filters),
        country=registry.country,
    )


def _dropped_by_solve_filters(spec: TargetSpec) -> tuple[bool, bool]:
    """Which solve filters of the declared US target sets drop a target.

    ``national_state`` (``spec/target_sets.yaml``) drops a congressional-
    district target, a row of the district file whatever its level
    (``is_congressional_district_target``), and a row that a known gap holds
    out (:func:`us_target_is_held_out_known_gap`). Where targets of one cell
    give one value, the compile keeps one that these filters keep, so a
    surface that drops the other sources still has the cell (review of
    microcosm#1791).
    """

    from microcosm.data.us_critical_targets import is_congressional_district_target

    return (
        is_congressional_district_target(spec.name, spec.metadata),
        us_target_is_held_out_known_gap(spec),
    )


def require_complete_us_s1501_attainment_cells(
    specs: Iterable[object], facts: Iterable[object] = ()
) -> None:
    """Refuse a compile that binds some, but not all, reviewed S1501 cells.

    The reviewed set is the seven 25-and-over classes in each of the 50 states
    and DC: 357 cells (microcosm#297). The target-parity family id cannot
    check it: ``us_target_family_id`` files every S1501 fact under
    ``census_acs.acs1_<year>`` with any other ACS table of that year, and a
    family counts as present on one compiled row. A feed without S1501 facts
    compiles none, which passes; but zero cells from ``facts`` that carry a
    reviewed state's 25-and-over S1501 record set mean the binder dropped
    every row, which raises. The release tool runs this on every
    ``--cps-educational-attainment`` compile, with the compile's facts.
    """

    cells: dict[tuple[str, str], int] = {}
    for spec in specs:
        if getattr(spec, "family", None) != US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY:
            continue
        metadata = spec.metadata
        cell = (
            str(metadata.get("state_fips", "")),
            str(metadata.get("educational_attainment_category", "")),
        )
        cells[cell] = cells.get(cell, 0) + 1
    if not cells:
        carried = sorted(
            {
                match.group(0)
                for match in map(_s1501_state_attainment_record_set, facts)
                if match is not None
                and match["universe"] == S1501_BINDING_UNIVERSE
                and match["fips"] in US_STATE_FIPS_TO_POSTAL
            }
        )
        if carried:
            raise ValueError(
                "The facts carry ACS S1501 25-and-over state record sets "
                f"({len(carried)}, e.g. {carried[:3]}) but the compile bound no "
                "attainment cell."
            )
        return
    reviewed = {
        (state_fips, label)
        for state_fips in US_STATE_FIPS_TO_POSTAL
        for label in US_EDUCATIONAL_ATTAINMENT_CLASSES
    }
    missing = sorted(reviewed - set(cells))
    unreviewed = sorted(set(cells) - reviewed)
    repeated = sorted(cell for cell, count in cells.items() if count > 1)
    if missing or unreviewed or repeated:
        raise ValueError(
            "The compiled ACS S1501 attainment cells are not the reviewed "
            f"{len(reviewed)} (the seven 25-and-over classes in each of the 50 "
            f"states and DC): {len(missing)} missing, e.g. {missing[:5]}; "
            f"{len(unreviewed)} unreviewed, e.g. {unreviewed[:5]}; "
            f"{len(repeated)} bound more than once, e.g. {repeated[:5]}."
        )


def us_fiscal_target_exclusion_receipt(
    facts: object,
    *,
    target_period: int | str = 2024,
    congressional_district_vintage_crosswalk: object | None = None,
    attainment_targets: bool = False,
) -> dict[str, object]:
    """List the concrete feed facts each exclusion rule drops or allows.

    ``US_FISCAL_TARGET_SUPPORT_EXCLUSIONS``'s keys alone do not say what a
    compile excluded: a key can be absent from the feed, and before
    microcosm#956 a release would have listed the ty2023 other-income ids as
    excluded while calibrating their ty2022 siblings. Each rule records the
    source_record_ids it acts on in ``facts``:

    - ``reviewed_exclusion``: facts whose id is an exact register key, other
      than all-vintage entries (dropped).
    - ``all_vintage_reviewed_exclusion``: every vintage of an
      ``US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS`` entry, the entry's own
      vintage included (dropped).
    - ``m_chip_state_chip_enrollment``: CMS CHIP enrollment facts for an
      ``_M_CHIP_STATE_FIPS`` state, at every period (dropped).
    - ``source_column_concept_exclusion``: SOI facts read from an IRS column
      that ``US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS`` lists for their
      measure id, at every vintage, as the feed carries them, before the
      congressional-district crosswalk (dropped).
    - ``allowlisted_vintage_bypass``: facts latest-vintage selection activates
      at ``target_period`` that are another vintage of an excluded cell and
      carry a reviewed ``US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES`` entry
      (allowed).

    It replays the compiler's fact filter and latest-vintage selection, so pass
    the same ``target_period``, crosswalk and ``attainment_targets`` as the
    compile. Like the compile, it raises on a vintage bypass nobody reviewed.
    """

    raw_facts = tuple(facts)
    source_column = {
        _source_record_id(fact)
        for fact in raw_facts
        if _is_source_column_concept_exclusion(fact) and _source_record_id(fact)
    }
    materialized_facts = _without_source_column_concept_exclusions(raw_facts)
    if congressional_district_vintage_crosswalk is not None:
        materialized_facts = translate_congressional_district_facts_to_current_vintage(
            materialized_facts,
            congressional_district_vintage_crosswalk,
        )
    reviewed: set[str] = set()
    all_vintage: set[str] = set()
    m_chip: set[str] = set()
    deferred: set[str] = set()
    for fact in materialized_facts:
        source_record_id = _source_record_id(fact)
        if not source_record_id:
            continue
        if _is_all_vintage_support_exclusion(source_record_id):
            all_vintage.add(source_record_id)
        elif source_record_id in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS:
            reviewed.add(source_record_id)
        elif (
            _source_name(fact) == "irs_soi"
            and _measure_id(fact) in US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES
            and _is_soi_congressional_district_record_set(fact)
        ):
            deferred.add(source_record_id)
        elif _source_name(fact) == "cms_medicaid":
            reference = _reference_from_ledger_fact(fact, target_period=target_period)
            if reference is not None and _is_m_chip_state_chip_enrollment(
                reference.family, reference.metadata
            ):
                m_chip.add(source_record_id)
    selected_ids = [
        source_record_id
        for source_record_id, _ in _latest_dynamic_target_references(
            materialized_facts,
            target_period=target_period,
            attainment_targets=attainment_targets,
        )
    ]
    allowed = _check_exclusion_vintage_scope(selected_ids)
    return {
        "target_period": str(target_period),
        "rules": {
            "reviewed_exclusion": {
                "action": "dropped",
                "scope": "exact source_record_id",
                "source_record_ids": sorted(reviewed),
            },
            "all_vintage_reviewed_exclusion": {
                "action": "dropped",
                "scope": "every vintage of each entry",
                "entries": sorted(US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS),
                "source_record_ids": sorted(all_vintage),
            },
            "source_column_concept_exclusion": {
                "action": "dropped",
                "scope": "SOI facts read from a listed column under a listed "
                "measure id, every vintage",
                "entries": [
                    {
                        "measure_id": measure_id,
                        "source_column_id": source_column_id,
                        "reason": reason,
                    }
                    for (measure_id, source_column_id), reason in sorted(
                        US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS.items()
                    )
                ],
                "source_record_ids": sorted(source_column),
            },
            "deferred_district_measure": {
                "action": "dropped",
                "scope": "district-file facts of a listed measure, every vintage",
                "entries": dict(
                    sorted(US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES.items())
                ),
                "source_record_ids": sorted(deferred),
            },
            "m_chip_state_chip_enrollment": {
                "action": "dropped",
                "scope": "CMS CHIP enrollment rows for these states, every period",
                "state_fips": sorted(_M_CHIP_STATE_FIPS),
                "source_record_ids": sorted(m_chip),
            },
            "allowlisted_vintage_bypass": {
                "action": "allowed",
                "scope": "selected at target_period in place of an excluded vintage",
                "bypasses": [
                    {
                        "source_record_id": source_record_id,
                        "bypassed_exclusions": list(keys),
                        "reason": US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES[
                            source_record_id
                        ],
                    }
                    for source_record_id, keys in sorted(allowed.items())
                ],
                "source_record_ids": sorted(allowed),
            },
        },
    }


#: Declared in ``us/fiscal_target_registers.json`` (``m_chip_state_fips``); its description gives the M-CHIP reasons (microcosm#321).
_M_CHIP_STATE_FIPS: frozenset[str] = us_fiscal_target_register("m_chip_state_fips")


def _with_derived_chip_enrollment_targets(registry: TargetRegistry) -> TargetRegistry:
    """Add direct CHIP rows from CMS Medicaid+CHIP and Medicaid controls.

    CMS monthly enrollment facts currently expose Medicaid enrollment and
    Medicaid+CHIP enrollment. The release still needs a first-class
    ``chip_enrolled`` target so calibration diagnostics can report the split
    directly instead of asking reviewers to subtract two fitted rows.
    """

    specs = list(registry.specs)
    medicaid = _cms_medicaid_specs_by_key(specs, "medicaid_enrollment")
    combined = _cms_medicaid_specs_by_key(specs, "medicaid_chip_enrollment")
    existing_chip = _cms_medicaid_specs_by_key(specs, "chip_enrollment")
    for key, combined_spec in sorted(combined.items()):
        if key in existing_chip or key not in medicaid:
            continue
        if key[1] in _M_CHIP_STATE_FIPS:
            continue
        medicaid_spec = medicaid[key]
        chip_value = combined_spec.value - medicaid_spec.value
        if chip_value < 0:
            raise ValueError(
                "Cannot derive CHIP enrollment target from CMS controls: "
                f"{combined_spec.name!r} is less than {medicaid_spec.name!r}."
            )
        specs.append(
            TargetSpec(
                name=_derived_chip_enrollment_name(combined_spec),
                entity=combined_spec.entity,
                measure=_derived_chip_enrollment_name(combined_spec),
                value=chip_value,
                period=combined_spec.period,
                source=(
                    "Derived from CMS Medicaid+CHIP enrollment minus CMS "
                    "Medicaid enrollment"
                ),
                family="cms_medicaid",
                metadata=_derived_chip_enrollment_metadata(
                    combined_spec,
                    medicaid_spec,
                ),
                hierarchy=_derived_chip_enrollment_hierarchy(combined_spec),
            )
        )
    return TargetRegistry(specs, country=registry.country)


def _without_m_chip_state_chip_enrollment_targets(
    registry: TargetRegistry,
) -> TargetRegistry:
    """Drop every CMS CHIP enrollment row for an M-CHIP state.

    The derivation skip above guards only the combined-minus-Medicaid path, and
    only while no direct row exists for the key. A direct CMS
    ``total_chip_enrollment`` fact compiles to the same ``chip_enrolled`` role,
    so the 2026-09-18 feed re-pin, which added direct rows for exactly the
    ``_M_CHIP_STATE_FIPS`` states, reopened the #321 fence (microcosm#956).
    This rule runs on the compiled registry, after latest-vintage selection,
    so it holds whichever CMS month supplied the row.
    """

    specs = tuple(
        spec
        for spec in registry.specs
        if not _is_m_chip_state_chip_enrollment(spec.family, spec.metadata)
    )
    if len(specs) == len(registry.specs):
        return registry
    return TargetRegistry(specs, country=registry.country)


def _is_m_chip_state_chip_enrollment(family: str, metadata: Mapping[str, str]) -> bool:
    return (
        family == "cms_medicaid"
        and metadata.get("target_role") == "chip_enrollment"
        and metadata.get("state_fips") in _M_CHIP_STATE_FIPS
    )


def _derived_chip_enrollment_hierarchy(
    combined_spec: TargetSpec,
) -> CalibrationHierarchy:
    hierarchy = combined_spec.hierarchy
    if hierarchy is None:
        raise ValueError(
            f"CMS source target {combined_spec.name!r} has no hierarchy for "
            "the derived CHIP enrollment target."
        )
    name = _derived_chip_enrollment_name(combined_spec)
    return CalibrationHierarchy(
        provider=hierarchy.provider,
        category=HierarchyCategory(
            f"{hierarchy.provider.id}.total_chip_enrollment",
            "Total CHIP enrollment",
            hierarchy.provider.id,
        ),
        geography=hierarchy.geography,
        dimensions=hierarchy.dimensions,
        target=HierarchyNode(name, "Total CHIP enrollment"),
    )


def _cms_medicaid_specs_by_key(
    specs: Iterable[TargetSpec],
    target_role: str,
) -> dict[tuple[str | int, str], TargetSpec]:
    return {
        (spec.period, spec.metadata.get("state_fips", "")): spec
        for spec in specs
        if spec.family == "cms_medicaid"
        and spec.metadata.get("target_role") == target_role
    }


def _derived_chip_enrollment_name(combined_spec: TargetSpec) -> str:
    source_record_id = combined_spec.metadata.get(
        "ledger_source_record_id", combined_spec.name
    )
    if "total_medicaid_chip_enrollment" in source_record_id:
        return source_record_id.replace(
            "total_medicaid_chip_enrollment",
            "total_chip_enrollment",
        )
    return f"{source_record_id}.derived_chip_enrollment"


def _derived_chip_enrollment_metadata(
    combined_spec: TargetSpec,
    medicaid_spec: TargetSpec,
) -> dict[str, str]:
    metadata = {
        "materializer": "policyengine_variable",
        "measure_mode": "indicator_sum",
        "source_measure_id": "derived_total_chip_enrollment",
        "source_period": combined_spec.metadata.get("source_period", ""),
        "target_period": combined_spec.metadata.get(
            "target_period", str(combined_spec.period)
        ),
        "target_role": "chip_enrollment",
        "base_variable": "chip_enrolled",
        "derived_operation": ("medicaid_chip_enrollment_minus_medicaid_enrollment"),
        "derived_source_record_ids": ",".join(
            (
                combined_spec.metadata.get(
                    "ledger_source_record_id", combined_spec.name
                ),
                medicaid_spec.metadata.get(
                    "ledger_source_record_id", medicaid_spec.name
                ),
            )
        ),
    }
    state_fips = combined_spec.metadata.get("state_fips")
    if state_fips:
        metadata["state_fips"] = state_fips
    # The derived row is at the level of the two rows it is derived from. The
    # compile's level contract needs a level on every compiled target
    # (require_declared_us_target_levels); before it, this row had none and
    # read as "unspecified".
    level = combined_spec.metadata.get("ledger_geography_level")
    if level:
        metadata["ledger_geography_level"] = level
    return metadata


_CMS_ACA_AVERAGE_MONTHLY_APTC_MEASURE = "average_monthly_aptc"
_SOI_PTC_MEASURE_IDS = frozenset(
    {"premium_tax_credit_amount", "premium_tax_credit_returns"}
)
_US_51_STATE_FIPS = frozenset(US_STATE_FIPS_TO_POSTAL)


def _cms_aca_record_set_id(source_record_id: str, layout_record_set_id: str) -> str:
    if layout_record_set_id:
        return layout_record_set_id
    parts = source_record_id.rsplit(".", 2)
    return parts[0] if len(parts) == 3 else source_record_id


def _parse_source_period_year(value: object) -> int | None:
    is_parsed, encoded, _ = _period_key_from_value(value)
    if not is_parsed:
        return None
    year = encoded // 100
    return year if 1000 <= year <= 9999 else None


_CMS_ACA_NATIONAL_GEOGRAPHY_DIMENSIONS = frozenset(
    {
        "state",
        "state_abrvtn",
        "geography",
        "jurisdiction",
        "area",
        "country",
        "nation",
    }
)
_CMS_ACA_NATIONAL_TOTAL_GROUPBY_VALUES = frozenset(
    {"us", "all", "total", "national", "united_states"}
)


def _is_national_geography_groupby(dim_id: str, value_id: str) -> bool:
    leaf = dim_id.strip().lower().rsplit(".", 1)[-1]
    return (
        leaf in _CMS_ACA_NATIONAL_GEOGRAPHY_DIMENSIONS
        and value_id.strip().lower() in _CMS_ACA_NATIONAL_TOTAL_GROUPBY_VALUES
    )


def _direct_country_cms_aca_slice_filters(
    spec: TargetSpec,
) -> tuple[tuple[str, str], ...]:
    """Return any non-geographic dimension/constraint/layout slices on a direct
    country CMS ACA spec.

    A genuine national total row carries no ``ledger_filter_*`` keys, no
    universe constraints, and either no layout group-by dimension or only a
    geography/state total sentinel (e.g. ``cms_aca.state_abrvtn == "us"``).
    """
    filters: list[tuple[str, str]] = [
        (k, str(v))
        for k, v in spec.metadata.items()
        if k.startswith("ledger_filter_") or k == "ledger_universe_constraint_count"
    ]
    groupby_dim = spec.metadata.get("ledger_layout_groupby_dimension", "").strip()
    groupby_val = spec.metadata.get("ledger_layout_groupby_value_id", "").strip()
    if groupby_dim and not _is_national_geography_groupby(groupby_dim, groupby_val):
        filters.append((f"layout_groupby:{groupby_dim}", groupby_val))
    if spec.hierarchy is not None:
        for dim in spec.hierarchy.dimensions:
            if not _is_national_geography_groupby(dim.id, dim.value_id):
                filters.append((f"hierarchy_dimension:{dim.id}", dim.value_id))
    return tuple(sorted(set(filters)))


def _canonical_cms_period_key(
    value: object,
    *,
    declared_type: str = "",
) -> tuple[int, int, str]:
    """Normalize equivalent CMS period spellings to one comparable/hashable key.

    Passes ``declared_type`` (``period.type`` / ``ledger_period_type``) into
    Ledger's type-aware ``_normalize_period_value`` so typed spellings such as
    ``month`` + ``"2024-25"`` (invalid month 25) or ``month`` + ``"2011-12"``
    vs ``calendar_year`` + ``"2011-12"`` are never conflated. Equivalent scalar
    spellings (e.g. ``2024``, ``"2024"``, ``"cy2024"``,
    ``"calendar_year_2024"``) collapse to ``(1, encoded, "")`` while annual
    ranges (e.g. ``"2024-25"``) retain their explicit end year so a range does
    not collide with a scalar year. Unparseable or malformed typed labels keep
    ``(0, 0, raw_tag)`` so distinct opaque/malformed labels do not collide.
    """
    normalized_type = declared_type.strip().lower()
    (is_parsed, encoded, label), type_hint, range_end, malformed = (
        _normalize_period_value(value, declared_type=normalized_type)
    )
    if is_parsed and normalized_type and type_hint and type_hint != normalized_type:
        is_parsed = False
        malformed = True
    if is_parsed and not malformed:
        return (1, encoded, f"range:{range_end}" if range_end is not None else "")
    raw_tag = f"{normalized_type}:{label}" if normalized_type else label
    return (0, 0, raw_tag)


def _cms_period_key(fact: object) -> tuple[int, int, str]:
    value = _period_value(fact)
    label = "" if value is None else str(value)
    is_parsed, encoded, _ = _canonical_cms_period_key(
        value,
        declared_type=_str_at(fact, "period", "type"),
    )
    return (1, encoded, label) if is_parsed else (0, 0, label)


def _canonical_cms_period_key_token(
    value: object,
    *,
    declared_type: str = "",
) -> str:
    """String token for ``_canonical_cms_period_key`` inside ``tuple[str, ...]`` keys."""
    is_parsed, encoded, suffix = _canonical_cms_period_key(
        value,
        declared_type=declared_type,
    )
    if is_parsed:
        return f"parsed:{encoded}:{suffix}" if suffix else f"parsed:{encoded}"
    return f"raw:{suffix}"


def _year_from_canonical_cms_period_key(
    period_key: tuple[int, int, str],
) -> int | None:
    is_parsed, encoded, suffix = period_key
    if not is_parsed or suffix:
        return None
    year = encoded // 100
    return year if 1000 <= year <= 9999 else None


def _derived_cms_aca_hierarchy(
    template_spec: TargetSpec,
    *,
    category_suffix: str | None,
    category_label: str | None,
    target_name: str,
    target_label: str,
    national: bool,
) -> CalibrationHierarchy:
    hierarchy = template_spec.hierarchy
    if hierarchy is None:
        raise ValueError(
            f"CMS ACA source target {template_spec.name!r} has no hierarchy for "
            f"derived target {target_name!r}."
        )
    geography = (
        HierarchyGeography("0100000US", "United States", "country")
        if national
        else hierarchy.geography
    )
    category = (
        hierarchy.category
        if category_suffix is None
        else HierarchyCategory(
            f"{hierarchy.provider.id}.{category_suffix}",
            category_label or category_suffix,
            hierarchy.provider.id,
        )
    )
    return CalibrationHierarchy(
        provider=hierarchy.provider,
        category=category,
        geography=geography,
        dimensions=() if national else hierarchy.dimensions,
        target=HierarchyNode(target_name, target_label),
    )


def _cms_aca_average_monthly_aptc_by_key(
    facts: Iterable[object],
    *,
    target_period_key: tuple[int, int, str],
) -> dict[tuple[str, tuple[int, int, str], str], tuple[float, str]]:
    """Parse observed monthly USD ``average_monthly_aptc`` state facts strictly.

    Missing (``None``) observations are skipped as incomplete pairs rather than
    coerced to zero; non-null malformed, boolean, non-finite, negative,
    non-USD, or non-mean operands fail loudly. Genuine ``0.0`` values remain
    valid.
    """
    avg_monthly_by_key: dict[
        tuple[str, tuple[int, int, str], str], tuple[float, str]
    ] = {}
    for fact in facts:
        if (
            _source_name(fact) != "cms_aca"
            or _measure_id(fact) != _CMS_ACA_AVERAGE_MONTHLY_APTC_MEASURE
            or _geography_level(fact) != "state"
        ):
            continue
        canonical_period = _canonical_cms_period_key(
            _period_value(fact),
            declared_type=_str_at(fact, "period", "type"),
        )
        if not canonical_period[0] or not _not_after_target_period(
            (canonical_period[0], canonical_period[1], ""),
            target_period_key,
        ):
            continue
        state_fips = _state_fips(fact)
        source_record_id = _source_record_id(fact)
        if not state_fips or not source_record_id:
            continue
        assertion = _str_at(fact, "assertion").strip().lower()
        if assertion and assertion != "observation":
            continue
        raw_value = _at(fact, "value")
        if raw_value is None:
            continue
        unit = _str_at(fact, "observed_measure", "unit").strip().lower()
        if unit != "usd":
            raise ValueError(
                f"CMS ACA average_monthly_aptc fact {source_record_id!r} must have "
                f"USD unit, got {unit!r}."
            )
        aggregation_method = _str_at(fact, "aggregation", "method").strip().lower()
        if aggregation_method not in {"mean", "average"}:
            raise ValueError(
                f"CMS ACA average_monthly_aptc fact {source_record_id!r} must have "
                f"mean/average aggregation method, got {aggregation_method!r}."
            )
        if isinstance(raw_value, bool):
            raise ValueError(
                f"CMS ACA average_monthly_aptc fact {source_record_id!r} must be "
                f"a numeric USD amount, got boolean {raw_value!r}."
            )
        avg_value = _parsed_value_or_none(fact)
        if avg_value is None or not math.isfinite(avg_value) or avg_value < 0.0:
            raise ValueError(
                f"CMS ACA average_monthly_aptc fact {source_record_id!r} must be "
                f"finite and non-negative, got {raw_value!r}."
            )
        record_set_id = _cms_aca_record_set_id(
            source_record_id,
            _str_at(fact, "layout", "record_set_id"),
        )
        key = (
            record_set_id,
            canonical_period,
            state_fips,
        )
        if key in avg_monthly_by_key and not math.isclose(
            avg_monthly_by_key[key][0], avg_value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(
                f"Conflicting CMS ACA average_monthly_aptc facts for {key!r}: "
                f"{avg_monthly_by_key[key][1]!r} vs {source_record_id!r}."
            )
        avg_monthly_by_key[key] = (float(avg_value), source_record_id)
    return avg_monthly_by_key


def _is_canonical_cms_state_marketplace_record_set(
    record_set_id: str,
    period: str | tuple[int, int, str],
) -> bool:
    year = (
        _year_from_canonical_cms_period_key(period)
        if isinstance(period, tuple)
        else _parse_source_period_year(period)
    )
    return year is not None and record_set_id == f"cms_aca.oep{year}.state_marketplace"


def _with_one_cms_aca_aptc_cohort(
    selected: tuple[tuple[str, LedgerTargetReference], ...],
    facts: tuple[object, ...],
    *,
    target_period: int | str,
) -> tuple[tuple[str, LedgerTargetReference], ...]:
    """Keep one coherent CMS ACA vintage across all ``cms_aca`` rows and one
    ``(record_set_id, canonical_period)`` cohort for state ``aptc_recipients``.

    Filtering all ``cms_aca`` rows (APTC recipients, Bronze, marketplace
    enrollment) to the latest eligible CMS ACA period prevents an older
    vintage (e.g. ``cms_aca.oep2023`` Bronze rows) from surviving beside a
    partial newer vintage and tripping release target parity. Within that
    vintage, state ``aptc_recipients`` select one cohort preferring complete
    51-state paired cohorts, most paired states, and the canonical
    ``cms_aca.oep{year}.state_marketplace`` record set.
    """
    fact_by_srid = {srid: fact for fact in facts if (srid := _source_record_id(fact))}

    def _ref_canonical_period(
        source_record_id: str, reference: LedgerTargetReference
    ) -> tuple[int, int, str]:
        fact = fact_by_srid.get(source_record_id)
        declared_type = _str_at(fact, "period", "type") if fact is not None else ""
        return _canonical_cms_period_key(
            reference.metadata.get("source_period"),
            declared_type=declared_type,
        )

    cms_period_keys = [
        _ref_canonical_period(source_record_id, reference)[:2]
        for source_record_id, reference in selected
        if reference.family == "cms_aca" and reference.metadata.get("source_period")
    ]
    if not cms_period_keys:
        return selected

    winning_cms_period = max(cms_period_keys)

    def _keep_in_vintage(
        source_record_id: str, reference: LedgerTargetReference
    ) -> bool:
        if reference.family != "cms_aca" or not reference.metadata.get("source_period"):
            return True
        period_key = _ref_canonical_period(source_record_id, reference)
        if period_key[:2] == winning_cms_period:
            return True
        # Preserve direct country aptc_recipients rows whose period is
        # unparseable (e.g. "oep-unknown") so downstream reconciliation fails
        # loudly rather than silently dropping a malformed country control.
        fact = fact_by_srid.get(source_record_id)
        if (
            not period_key[0]
            and reference.metadata.get("target_role") == "aca_ptc_recipients"
            and fact is not None
            and _geography_level(fact) == "country"
        ):
            return True
        return False

    vintage_filtered = tuple(
        (source_record_id, reference)
        for source_record_id, reference in selected
        if _keep_in_vintage(source_record_id, reference)
    )

    cohorts: dict[
        tuple[str, tuple[int, int, str]],
        dict[str, list[tuple[str, LedgerTargetReference]]],
    ] = {}
    for source_record_id, reference in vintage_filtered:
        if (
            reference.family != "cms_aca"
            or reference.metadata.get("target_role") != "aca_ptc_recipients"
        ):
            continue
        state_fips = reference.metadata.get("state_fips", "")
        source_period = reference.metadata.get("source_period", "")
        if not state_fips or not source_period:
            continue
        fact = fact_by_srid.get(source_record_id)
        record_set_id = _cms_aca_record_set_id(
            source_record_id,
            _str_at(fact, "layout", "record_set_id") if fact is not None else "",
        )
        canonical_period = _ref_canonical_period(source_record_id, reference)
        cohorts.setdefault((record_set_id, canonical_period), {}).setdefault(
            state_fips, []
        ).append((source_record_id, reference))

    if len(cohorts) <= 1:
        return vintage_filtered

    target_period_key = _period_key_from_value(target_period)
    avg_monthly_by_key = _cms_aca_average_monthly_aptc_by_key(
        facts,
        target_period_key=target_period_key,
    )

    def _cohort_rank(
        item: tuple[tuple[str, tuple[int, int, str]], dict[str, list]],
    ) -> tuple:
        (record_set_id, canonical_period), states = item
        state_set = set(states)
        paired_states = {
            fips
            for fips in state_set
            if (record_set_id, canonical_period, fips) in avg_monthly_by_key
        }
        return (
            canonical_period[:2],
            paired_states == _US_51_STATE_FIPS,
            len(paired_states),
            state_set == _US_51_STATE_FIPS,
            len(state_set),
            _is_canonical_cms_state_marketplace_record_set(
                record_set_id, canonical_period
            ),
            record_set_id,
        )

    winning_cohort = max(cohorts.items(), key=_cohort_rank)[0]
    kept: list[tuple[str, LedgerTargetReference]] = []
    for source_record_id, reference in vintage_filtered:
        if (
            reference.family == "cms_aca"
            and reference.metadata.get("target_role") == "aca_ptc_recipients"
            and reference.metadata.get("state_fips")
            and reference.metadata.get("source_period")
        ):
            fact = fact_by_srid.get(source_record_id)
            record_set_id = _cms_aca_record_set_id(
                source_record_id,
                _str_at(fact, "layout", "record_set_id") if fact is not None else "",
            )
            if (
                record_set_id,
                _ref_canonical_period(source_record_id, reference),
            ) != winning_cohort:
                continue
        kept.append((source_record_id, reference))
    return tuple(kept)


def _with_derived_cms_aca_aptc_targets(
    registry: TargetRegistry,
    facts: tuple[object, ...],
    *,
    target_period: int | str,
) -> TargetRegistry:
    """Derive CMS OEP annualized APTC outlays and national rollups (d3800).

    The pinned CMS Marketplace OEP state-level feed carries both
    ``aptc_recipients`` (``APTC_Cnsmr``) and ``average_monthly_aptc``
    (``APTC_Cnsmr_Avg_APTC``) for all 50 states plus DC. Multiplying
    ``aptc_recipients * average_monthly_aptc * 12`` gives state and national
    annualized APTC outlays on the exact same CMS OEP period and population as
    the state APTC recipient targets, replacing stale TY2022 IRS SOI PTC levels
    (which predate the 2023-2024 +62.5% enrollment expansion; microcosm#168/#232).

    If a feed also carries direct country-level ``cms_aca`` ``aptc_recipients``
    facts, they are validated unconditionally (``count`` unit, finite
    non-negative value, US country geography) and reconciled against any
    complete 51-state cohort: conflicting values or mismatched periods fail
    loudly, while matching direct country facts reconcile cleanly into one
    canonical national target without duplicate counts (microcosm#1906).
    """
    specs = list(registry.specs)
    # Validate count unit and finite non-negative value on EVERY compiled CMS ACA
    # aptc_recipients target before derivation (including direct country facts
    # and unpaired state rows without average_monthly_aptc) so malformed or
    # mislabeled USD facts can never compile into people-count targets.
    for spec in specs:
        if (
            spec.family == "cms_aca"
            and spec.metadata.get("target_role") == "aca_ptc_recipients"
        ):
            aptc_unit = (
                str(spec.metadata.get("ledger_measure_unit", "")).strip().lower()
            )
            if aptc_unit != "count":
                raise ValueError(
                    f"CMS ACA aptc_recipients target {spec.name!r} must have "
                    f"'count' unit, got {aptc_unit!r}."
                )
            recipients_value = float(spec.value)
            if not math.isfinite(recipients_value) or recipients_value < 0.0:
                raise ValueError(
                    f"CMS ACA aptc_recipients target {spec.name!r} must be "
                    f"finite and non-negative, got {recipients_value!r}."
                )

    direct_country_recipients_specs = [
        spec
        for spec in specs
        if spec.family == "cms_aca"
        and spec.metadata.get("target_role") == "aca_ptc_recipients"
        and spec.metadata.get("ledger_geography_level") == "country"
    ]
    if len(direct_country_recipients_specs) > 1:
        first_spec = direct_country_recipients_specs[0]
        first_period = _canonical_cms_period_key(
            first_spec.metadata.get("source_period", ""),
            declared_type=first_spec.metadata.get("ledger_period_type", ""),
        )
        first_geo_id = first_spec.metadata.get("ledger_geography_id", "")
        first_filters = _direct_country_cms_aca_slice_filters(first_spec)
        first_value = float(first_spec.value)
        for other_spec in direct_country_recipients_specs[1:]:
            other_period = _canonical_cms_period_key(
                other_spec.metadata.get("source_period", ""),
                declared_type=other_spec.metadata.get("ledger_period_type", ""),
            )
            other_geo_id = other_spec.metadata.get("ledger_geography_id", "")
            other_filters = _direct_country_cms_aca_slice_filters(other_spec)
            other_value = float(other_spec.value)
            if (
                other_period != first_period
                or other_geo_id != first_geo_id
                or other_filters != first_filters
                or not math.isclose(
                    other_value, first_value, rel_tol=1e-12, abs_tol=1e-12
                )
            ):
                raise ValueError(
                    "Conflicting direct country CMS ACA aptc_recipients targets: "
                    f"{first_spec.name!r} (value={first_value!r}, "
                    f"period={first_spec.metadata.get('source_period', '')!r}) vs "
                    f"{other_spec.name!r} (value={other_value!r}, "
                    f"period={other_spec.metadata.get('source_period', '')!r})."
                )

    target_period_key = _period_key_from_value(target_period)
    target_canonical_period = _canonical_cms_period_key(target_period)
    avg_monthly_by_key = _cms_aca_average_monthly_aptc_by_key(
        facts,
        target_period_key=target_period_key,
    )

    aptc_specs_by_group: dict[
        tuple[str, tuple[int, int, str]], dict[str, TargetSpec]
    ] = {}
    for spec in specs:
        if (
            spec.family != "cms_aca"
            or spec.metadata.get("target_role") != "aca_ptc_recipients"
            or spec.metadata.get("ledger_geography_level") != "state"
        ):
            continue
        state_fips = spec.metadata.get("state_fips", "")
        source_period = spec.metadata.get("source_period", "")
        if not state_fips or not source_period:
            continue
        source_record_id = spec.metadata.get("ledger_source_record_id", spec.name)
        record_set_id = _cms_aca_record_set_id(
            source_record_id,
            spec.metadata.get("ledger_layout_record_set_id", ""),
        )
        canonical_period = _canonical_cms_period_key(
            source_period,
            declared_type=spec.metadata.get("ledger_period_type", ""),
        )
        aptc_specs_by_group.setdefault((record_set_id, canonical_period), {})[
            state_fips
        ] = spec

    # Reconcile any direct country aptc_recipients facts against complete
    # 51-state cohorts even when average_monthly_aptc is absent or partial.
    if direct_country_recipients_specs:
        for (record_set_id, canonical_period), state_specs in sorted(
            aptc_specs_by_group.items()
        ):
            if set(state_specs) != _US_51_STATE_FIPS:
                continue
            state_sum_recipients = float(
                sum(float(s.value) for s in state_specs.values())
            )
            for direct_spec in direct_country_recipients_specs:
                direct_period_raw = direct_spec.metadata.get("source_period", "")
                direct_canonical_period = _canonical_cms_period_key(
                    direct_period_raw,
                    declared_type=direct_spec.metadata.get("ledger_period_type", ""),
                )
                if direct_canonical_period != canonical_period:
                    raise ValueError(
                        f"Direct country CMS ACA aptc_recipients target "
                        f"{direct_spec.name!r} (period={direct_period_raw!r}) "
                        f"has a different period from the 51-state cohort for "
                        f"{record_set_id!r}."
                    )
                direct_geo_id = direct_spec.metadata.get("ledger_geography_id", "")
                if direct_geo_id and direct_geo_id != "0100000US":
                    raise ValueError(
                        f"Direct country CMS ACA aptc_recipients target "
                        f"{direct_spec.name!r} must target US geography "
                        f"'0100000US', got {direct_geo_id!r}."
                    )
                if _direct_country_cms_aca_slice_filters(direct_spec):
                    raise ValueError(
                        f"Direct country CMS ACA aptc_recipients target "
                        f"{direct_spec.name!r} carries dimension/universe "
                        f"filters and cannot reconcile with the unfiltered "
                        f"51-state rollup for {record_set_id!r}."
                    )
                direct_value = float(direct_spec.value)
                if not math.isclose(
                    direct_value,
                    state_sum_recipients,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    raise ValueError(
                        f"Conflicting direct country CMS ACA aptc_recipients "
                        f"target {direct_spec.name!r} (value={direct_value!r}, "
                        f"period={direct_period_raw!r}) disagrees with the "
                        f"51-state sum {state_sum_recipients!r} for "
                        f"{record_set_id!r}."
                    )

    specs_by_name = {spec.name: spec for spec in specs}
    existing_names = set(specs_by_name)
    retired_direct_country_names: set[str] = set()
    reconciled_direct_audit_by_kept_name: dict[str, str] = {}
    reconciled_canonical_national_rollup = False
    added = False

    for (record_set_id, canonical_period), state_specs in sorted(
        aptc_specs_by_group.items()
    ):
        state_outlays: dict[str, float] = {}
        state_recipients: dict[str, float] = {}
        template_spec: TargetSpec | None = None

        if avg_monthly_by_key:
            for state_fips, aptc_spec in sorted(state_specs.items()):
                avg_entry = avg_monthly_by_key.get(
                    (record_set_id, canonical_period, state_fips)
                )
                if avg_entry is None:
                    continue
                avg_monthly_value, avg_srid = avg_entry
                recipients_value = float(aptc_spec.value)
                annualized_value = recipients_value * avg_monthly_value * 12.0
                aptc_srid = aptc_spec.metadata.get(
                    "ledger_source_record_id", aptc_spec.name
                )
                state_source_period = aptc_spec.metadata.get("source_period", "")
                state_outlays_name = (
                    aptc_srid[: -len(".aptc_recipients")] + ".annualized_aptc_outlays"
                    if aptc_srid.endswith(".aptc_recipients")
                    else f"{aptc_srid}.annualized_aptc_outlays"
                )
                state_outlays[state_fips] = annualized_value
                state_recipients[state_fips] = recipients_value
                if template_spec is None:
                    template_spec = aptc_spec

                if state_outlays_name in existing_names:
                    existing_state_outlays = specs_by_name.get(state_outlays_name)
                    if existing_state_outlays is not None and not math.isclose(
                        float(existing_state_outlays.value),
                        annualized_value,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"Existing target {state_outlays_name!r} "
                            f"(value={existing_state_outlays.value!r}) conflicts "
                            f"with derived state annualized APTC outlays "
                            f"{annualized_value!r}."
                        )
                    continue
                existing_names.add(state_outlays_name)
                added = True
                state_outlays_spec = TargetSpec(
                    name=state_outlays_name,
                    entity=aptc_spec.entity,
                    measure=state_outlays_name,
                    value=annualized_value,
                    period=aptc_spec.period,
                    source=(
                        "Derived from CMS Marketplace OEP APTC recipients times "
                        "average monthly APTC times 12"
                    ),
                    family="cms_aca",
                    metadata={
                        "materializer": "policyengine_variable",
                        "measure_mode": "sum",
                        "source_measure_id": "derived_annualized_aptc_outlays",
                        "source_period": state_source_period,
                        "target_period": str(target_period),
                        "target_role": "aca_spending",
                        "base_variable": "assigned_aca_ptc",
                        "state_fips": state_fips,
                        "ledger_source_record_id": state_outlays_name,
                        "ledger_geography_level": "state",
                        "ledger_geography_id": aptc_spec.metadata.get(
                            "ledger_geography_id", f"0400000US{state_fips}"
                        ),
                        "ledger_measure_unit": "usd",
                        "derived_operation": (
                            "aptc_recipients_times_average_monthly_aptc_times_12"
                        ),
                        "derived_source_record_ids": f"{aptc_srid},{avg_srid}",
                    },
                    hierarchy=_derived_cms_aca_hierarchy(
                        aptc_spec,
                        category_suffix="annualized_aptc_outlays",
                        category_label="Annualized APTC outlays",
                        target_name=state_outlays_name,
                        target_label="Annualized APTC outlays",
                        national=False,
                    ),
                )
                specs.append(state_outlays_spec)
                specs_by_name[state_outlays_name] = state_outlays_spec

        is_canonical_target_51_state_cohort = (
            set(state_specs) == _US_51_STATE_FIPS
            and canonical_period == target_canonical_period
            and _is_canonical_cms_state_marketplace_record_set(
                record_set_id, canonical_period
            )
        )
        is_complete_paired_canonical_cohort = (
            is_canonical_target_51_state_cohort
            and template_spec is not None
            and set(state_outlays) == _US_51_STATE_FIPS
            and set(state_recipients) == _US_51_STATE_FIPS
        )
        should_canonicalize_direct_country = (
            is_canonical_target_51_state_cohort
            and bool(direct_country_recipients_specs)
        )

        # Only emit national rollups (which supersede national TY2022 SOI PTC
        # critical targets) when the complete 51-state paired cohort is the
        # canonical ``cms_aca.oep{year}.state_marketplace`` record set matching
        # ``target_period``; non-canonical or prior-year cohorts keep state
        # controls coherent without creating conflicting national spending
        # targets or dropping the TY2022 SOI critical targets required by
        # ``us_critical_targets.py``. When direct country aptc_recipients facts
        # already accompany a canonical 51-state target-period cohort (even
        # without complete monthly spending averages), canonicalize them onto
        # the canonical national name so critical-target matching stays intact.
        if is_complete_paired_canonical_cohort or should_canonicalize_direct_country:
            rollup_template = template_spec or state_specs[min(state_specs)]
            unique_state_periods = {
                spec.metadata.get("source_period", "")
                for spec in state_specs.values()
                if spec.metadata.get("source_period")
            }
            if len(unique_state_periods) == 1:
                rollup_source_period = next(iter(unique_state_periods))
            elif (
                canonical_period[0]
                and not canonical_period[2]
                and canonical_period[1] % 100 == 99
            ):
                rollup_source_period = str(canonical_period[1] // 100)
            else:
                rollup_source_period = rollup_template.metadata.get("source_period", "")

            if is_complete_paired_canonical_cohort:
                nat_outlays_name = f"{record_set_id}.us.annualized_aptc_outlays"
                rollup_outlays = float(sum(state_outlays.values()))
                if nat_outlays_name in existing_names:
                    existing_nat_outlays = specs_by_name.get(nat_outlays_name)
                    if existing_nat_outlays is not None and not math.isclose(
                        float(existing_nat_outlays.value),
                        rollup_outlays,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(
                            f"Existing target {nat_outlays_name!r} "
                            f"(value={existing_nat_outlays.value!r}) conflicts "
                            f"with derived national annualized APTC outlays "
                            f"{rollup_outlays!r}."
                        )
                else:
                    existing_names.add(nat_outlays_name)
                    added = True
                    nat_outlays_spec = TargetSpec(
                        name=nat_outlays_name,
                        entity=rollup_template.entity,
                        measure=nat_outlays_name,
                        value=rollup_outlays,
                        period=rollup_template.period,
                        source=(
                            "Derived from 51-jurisdiction sum of CMS Marketplace "
                            "OEP APTC recipients times average monthly APTC times 12"
                        ),
                        family="cms_aca",
                        metadata={
                            "materializer": "policyengine_variable",
                            "measure_mode": "sum",
                            "source_measure_id": "derived_annualized_aptc_outlays",
                            "source_period": rollup_source_period,
                            "target_period": str(target_period),
                            "target_role": "aca_spending",
                            "base_variable": "assigned_aca_ptc",
                            "geography_scope": "national",
                            "ledger_source_record_id": nat_outlays_name,
                            "ledger_geography_level": "country",
                            "ledger_geography_id": "0100000US",
                            "ledger_measure_unit": "usd",
                            "derived_operation": (
                                "sum_51_states_aptc_recipients_times_"
                                "average_monthly_aptc_times_12"
                            ),
                            "derived_state_count": "51",
                        },
                        hierarchy=_derived_cms_aca_hierarchy(
                            rollup_template,
                            category_suffix="annualized_aptc_outlays",
                            category_label="Annualized APTC outlays",
                            target_name=nat_outlays_name,
                            target_label="Annualized APTC outlays",
                            national=True,
                        ),
                    )
                    specs.append(nat_outlays_spec)
                    specs_by_name[nat_outlays_name] = nat_outlays_spec

            nat_recipients_name = f"{record_set_id}.us.aptc_recipients"
            rollup_recipients = float(sum(float(s.value) for s in state_specs.values()))
            direct_country_names = {
                spec.name for spec in direct_country_recipients_specs
            }
            if (
                nat_recipients_name in existing_names
                and nat_recipients_name not in direct_country_names
            ):
                raise ValueError(
                    f"Existing target {nat_recipients_name!r} collides with "
                    f"derived CMS ACA national aptc_recipients rollup for "
                    f"{record_set_id!r}."
                )
            non_canonical_direct_names = sorted(
                spec.name
                for spec in direct_country_recipients_specs
                if spec.name != nat_recipients_name
            )
            retired_direct_country_names.update(non_canonical_direct_names)
            reconciled_canonical_national_rollup = True
            if nat_recipients_name in existing_names:
                if non_canonical_direct_names:
                    reconciled_direct_audit_by_kept_name[nat_recipients_name] = (
                        ",".join(non_canonical_direct_names)
                    )
            else:
                existing_names.add(nat_recipients_name)
                added = True
                nat_recipients_metadata = {
                    "materializer": "policyengine_variable",
                    "measure_mode": "indicator_sum",
                    "indicator_map_to": "person",
                    "indicator_filter_variable": "is_aca_ptc_eligible",
                    "source_measure_id": "derived_aptc_recipients",
                    "source_period": rollup_source_period,
                    "target_period": str(target_period),
                    "target_role": "aca_ptc_recipients",
                    "base_variable": "assigned_aca_ptc",
                    "geography_scope": "national",
                    "ledger_source_record_id": nat_recipients_name,
                    "ledger_geography_level": "country",
                    "ledger_geography_id": "0100000US",
                    "ledger_measure_unit": "count",
                    "derived_operation": "sum_51_states_aptc_recipients",
                    "derived_state_count": "51",
                }
                if non_canonical_direct_names:
                    nat_recipients_metadata["reconciled_direct_source_record_ids"] = (
                        ",".join(non_canonical_direct_names)
                    )
                nat_recipients_spec = TargetSpec(
                    name=nat_recipients_name,
                    entity=rollup_template.entity,
                    measure=nat_recipients_name,
                    value=rollup_recipients,
                    period=rollup_template.period,
                    source=(
                        "Derived from 51-jurisdiction sum of CMS Marketplace "
                        "OEP APTC recipients"
                    ),
                    family="cms_aca",
                    metadata=nat_recipients_metadata,
                    hierarchy=_derived_cms_aca_hierarchy(
                        rollup_template,
                        category_suffix=None,
                        category_label=None,
                        target_name=nat_recipients_name,
                        target_label="APTC recipients",
                        national=True,
                    ),
                )
                specs.append(nat_recipients_spec)
                specs_by_name[nat_recipients_name] = nat_recipients_spec

    if (
        not reconciled_canonical_national_rollup
        and len(direct_country_recipients_specs) > 1
    ):
        # Multiple agreeing direct country aptc_recipients facts with no
        # canonical 51-state rollup: retain one deterministically (preferring
        # the canonical state_marketplace national name if present).
        def _direct_country_rank(spec: TargetSpec) -> tuple[bool, str]:
            year = _parse_source_period_year(spec.metadata.get("source_period"))
            is_canonical_name = (
                year is not None
                and spec.name
                == f"cms_aca.oep{year}.state_marketplace.us.aptc_recipients"
            )
            return (not is_canonical_name, spec.name)

        kept_direct = min(direct_country_recipients_specs, key=_direct_country_rank)
        retired_names = sorted(
            spec.name
            for spec in direct_country_recipients_specs
            if spec.name != kept_direct.name
        )
        retired_direct_country_names.update(retired_names)
        if retired_names:
            reconciled_direct_audit_by_kept_name[kept_direct.name] = ",".join(
                retired_names
            )

    if retired_direct_country_names or reconciled_direct_audit_by_kept_name:
        updated_specs: list[TargetSpec] = []
        for spec in specs:
            if spec.name in retired_direct_country_names:
                continue
            audit_ids = reconciled_direct_audit_by_kept_name.get(spec.name)
            if audit_ids:
                spec = replace(
                    spec,
                    metadata={
                        **dict(spec.metadata),
                        "reconciled_direct_source_record_ids": audit_ids,
                    },
                )
            updated_specs.append(spec)
        specs = updated_specs
        added = True

    if not added:
        return registry
    return TargetRegistry(specs, country=registry.country)


def _without_stale_soi_ptc_targets_superseded_by_cms_aca(
    registry: TargetRegistry,
) -> TargetRegistry:
    """Drop stale prior-year IRS SOI PTC targets only where newer CMS ACA
    targets supply a replacement at the same geography (decision d3800).

    - State SOI ``premium_tax_credit_amount`` is dropped for state ``s`` only
      when a strictly newer CMS ACA ``aca_spending`` target exists for ``s``.
    - State SOI ``premium_tax_credit_returns`` is dropped for state ``s`` only
      when strictly newer CMS ACA ``aca_spending`` and ``aca_ptc_recipients``
      targets both exist for ``s``.
    - National SOI PTC amount/returns are dropped only when BOTH national CMS
      ACA ``aca_spending`` and ``aca_ptc_recipients`` rollups exist at a
      strictly newer period (i.e. a complete 51-jurisdiction CMS cohort).
    """
    cms_state_spending_year: dict[str, int] = {}
    cms_state_recipients_year: dict[str, int] = {}
    cms_national_spending_year: int | None = None
    cms_national_recipients_year: int | None = None

    for spec in registry.specs:
        if spec.family != "cms_aca":
            continue
        year = _parse_source_period_year(spec.metadata.get("source_period"))
        if year is None:
            continue
        role = spec.metadata.get("target_role")
        level = spec.metadata.get("ledger_geography_level")
        state_fips = spec.metadata.get("state_fips", "")
        if role == "aca_spending":
            if level == "state" and state_fips:
                prev = cms_state_spending_year.get(state_fips)
                if prev is None or year > prev:
                    cms_state_spending_year[state_fips] = year
            elif (
                level == "country"
                and spec.name
                == f"cms_aca.oep{year}.state_marketplace.us.annualized_aptc_outlays"
            ):
                if (
                    cms_national_spending_year is None
                    or year > cms_national_spending_year
                ):
                    cms_national_spending_year = year
        elif role == "aca_ptc_recipients":
            if level == "state" and state_fips:
                prev = cms_state_recipients_year.get(state_fips)
                if prev is None or year > prev:
                    cms_state_recipients_year[state_fips] = year
            elif (
                level == "country"
                and spec.name
                == f"cms_aca.oep{year}.state_marketplace.us.aptc_recipients"
            ):
                if (
                    cms_national_recipients_year is None
                    or year > cms_national_recipients_year
                ):
                    cms_national_recipients_year = year

    if not cms_state_spending_year and cms_national_spending_year is None:
        return registry

    national_cms_year = (
        min(cms_national_spending_year, cms_national_recipients_year)
        if cms_national_spending_year is not None
        and cms_national_recipients_year is not None
        else None
    )

    def _is_superseded_soi_ptc(spec: TargetSpec) -> bool:
        if spec.family != "irs_soi":
            return False
        measure_id = spec.metadata.get("source_measure_id")
        if measure_id not in _SOI_PTC_MEASURE_IDS:
            return False
        soi_year = _parse_source_period_year(spec.metadata.get("source_period"))
        if soi_year is None:
            return False
        level = spec.metadata.get("ledger_geography_level")
        if level == "country":
            return national_cms_year is not None and soi_year < national_cms_year
        if level == "state":
            state_fips = spec.metadata.get("state_fips", "")
            spend_year = cms_state_spending_year.get(state_fips)
            if spend_year is None:
                return False
            if measure_id == "premium_tax_credit_amount":
                return soi_year < spend_year
            recip_year = cms_state_recipients_year.get(state_fips)
            return recip_year is not None and soi_year < min(spend_year, recip_year)
        return False

    kept = tuple(spec for spec in registry.specs if not _is_superseded_soi_ptc(spec))
    if len(kept) == len(registry.specs):
        return registry
    return TargetRegistry(kept, country=registry.country)


def _uprate_cross_period_eitc_decompositions(
    registry: TargetRegistry,
) -> TargetRegistry:
    """Scale stale EITC AGI/child decompositions to active EITC controls.

    SOI Table 2.5 releases AGI-by-qualifying-child EITC distributions later
    than all-return totals. When Microcosm uses a prior-year decomposition for a
    target-year build, it must not treat old nominal bins as hard target-year
    levels. Prefer active AGI-bucket EITC facts when Ledger has them: each row
    first takes its AGI group's active / source EITC, and each split's all-AGI
    total row the all-AGI ratio, so the totals keep the latest all-AGI child
    split. Fall back to all-return EITC totals when only totals are available.
    :func:`_rake_eitc_child_splits` then reconciles each split's bins with its
    total row.
    """

    target_totals = _eitc_active_totals(registry)
    target_agi_totals = _eitc_active_agi_totals(registry)
    source_totals = _eitc_source_decomposition_totals(registry)
    source_totals = {
        **_eitc_source_total_fallbacks(registry),
        **source_totals,
    }
    specs: list[TargetSpec] = []
    for spec in registry.specs:
        if spec.metadata.get("requires_total_eitc_uprating") != "true":
            specs.append(spec)
            continue
        kind = _eitc_total_kind(spec)
        source_period = spec.metadata.get("source_period", "")
        agi_uprating_group = _eitc_agi_uprating_group(
            spec,
            target_agi_totals.get(kind or "", ()),
        )
        if agi_uprating_group is not None:
            source_total = _eitc_source_decomposition_total_for_bounds(
                registry,
                kind=kind,
                source_period=source_period,
                lower=agi_uprating_group.lower,
                upper=agi_uprating_group.upper,
            )
            if source_total not in (None, 0):
                factor = agi_uprating_group.value / source_total
                specs.append(
                    replace(
                        spec,
                        value=spec.value * factor,
                        metadata=_eitc_agi_uprating_metadata(
                            spec, kind=kind, group=agi_uprating_group, factor=factor
                        ),
                    )
                )
                continue

        target_total = target_totals.get(kind or "")
        source_total = source_totals.get((kind, source_period))
        if target_total is None or source_total in (None, 0):
            continue
        factor = target_total.value / source_total
        specs.append(
            replace(
                spec,
                value=spec.value * factor,
                metadata={
                    **dict(spec.metadata),
                    "uprating_index": _eitc_uprating_index(kind),
                    "uprating_from_period": source_period,
                    # Value lands at the CONTROL's period; aging owns the rest.
                    "uprating_to_period": target_total.source_period,
                    "uprating_index_source_period": target_total.source_period,
                    "uprating_index_source_record_id": target_total.source_record_id,
                    "uprating_factor": _format_float(factor),
                },
            )
        )
    return TargetRegistry(
        _rake_eitc_child_splits(
            specs,
            sources={(spec.name, str(spec.period)): spec for spec in registry.specs},
            target_agi_totals=target_agi_totals,
        ),
        country=registry.country,
    )


@dataclass(frozen=True)
class _SoiTotalControl:
    value: float
    source_period: str
    source_record_id: str
    period_key: tuple[int, int, str]


#: What an SOI record-set family's ``net_capital_gains_*`` columns count, read
#: from the published IRS workbooks and documentation guides, TY2020-TY2023
#: (microcosm#1035):
#:
#: - Table 1.4 cols 37/38, "Sales of capital assets reported on Form 1040,
#:   Schedule D: Taxable net gain", cover Schedule D returns that net to a
#:   gain. Returns reporting only capital gain distributions on Form 1040
#:   (col 35) and Schedule D loss returns (col 39) are outside them: Table 1.3
#:   row 18 "Sales of capital assets net gain" equals col 35 + col 37 exactly.
#: - Historic Table 2 and the congressional-district file carry N01000/A01000,
#:   which both documentation guides define as "Number of returns with net
#:   capital gain (less loss)" / "Net capital gain (less loss) amount" at Form
#:   1040 line 7: a Schedule D gain, a loss-limited Schedule D loss, or
#:   distributions only. HT2 US N01000 equals Table 1.4 col 35 + col 37 +
#:   col 39 within 0.25% in each of TY2020-TY2023, and is 2.36x col 37 in
#:   TY2022. Its amount, net of losses, is 1.4% below col 38 in TY2022.
#:
#: A family absent from this register has no reviewed concept and is never a
#: capital-gains control. A registered family whose concept is not the
#: model's supplies shares only (``_soi_capital_gains_share_family``).
_SOI_SCHEDULE_D_TAXABLE_NET_GAIN = "schedule_d_taxable_net_gain"
_SOI_FORM_1040_LINE_7_NET_GAIN_OR_LOSS = "form_1040_line_7_net_gain_or_loss"
_SOI_CAPITAL_GAINS_FAMILY_CONCEPTS: dict[str, str] = {
    "table_1_4": _SOI_SCHEDULE_D_TAXABLE_NET_GAIN,
    "historic_table_2": _SOI_FORM_1040_LINE_7_NET_GAIN_OR_LOSS,
    "congressional_district": _SOI_FORM_1040_LINE_7_NET_GAIN_OR_LOSS,
}
#: The concept ``capital_gains_gross`` measures. It is the positive part of
#: PE-US ``capital_gains`` (short-term plus long-term, i.e. Schedule D, before
#: the loss limit); distributions reported without Schedule D are the separate
#: ``non_sch_d_capital_gains``. Its indicator therefore counts Table 1.4 col 37
#: returns and its sum is col 38; a line-7 count, which also counts losses and
#: distributions-only returns, is a different population. (PE-US allows
#: negative gains, but the Build P release data carries no tax unit with a
#: net loss, so it could not reach a line-7 count at any level.)
_SOI_CAPITAL_GAINS_MODEL_CONCEPT = _SOI_SCHEDULE_D_TAXABLE_NET_GAIN


class AmbiguousSoiCapitalGainsControlError(ValueError):
    """Two different concept-matched records tie for one capital-gains control."""


def _rebase_stale_soi_capital_gains_distributions(
    registry: TargetRegistry,
    facts: tuple[object, ...],
    *,
    target_period: int | str,
    district_plans: CongressionalDistrictPlans | None = None,
) -> TargetRegistry:
    """Use line-7 capital-gains rows as shares of a Table 1.4 level.

    Historic Table 2 and congressional-district rows count Form 1040 line 7
    (gain or loss), a population ``capital_gains_gross`` cannot measure, so
    they never ship as levels. Each one ships as its share of its own national
    total at its own period (an HT2 row of the HT2 US row, a
    congressional-district state or district row of its own file's US row,
    or, for a district file with no US row, of the sum of its own file's
    district rows), scaled to the concept-matched control of
    ``_soi_capital_gains_active_totals`` at or after that period, and declares
    the bridge in ``soi_source_concept`` / ``soi_control_concept``. Without
    such a control or a nonzero denominator of its own the row is dropped,
    never shipped as a line-7 level. Each family's national all-AGI row
    retires because the control's own row owns the national concept.
    ``district_plans`` names the districts of both plans when the compile put
    the district facts on the current plan: a sum of a district file's rows
    must hold each of them (:func:`_soi_capital_gains_share_denominators`).

    One factor per family, quantity and period scales a family's state and
    district rows alike, so the district-to-state hierarchy reconciliation that
    runs next sees the same proportions. The congressional-district file's
    states sum exactly to its US row, so on the full surface its states and
    its districts each sum to the control. Before this, they shipped as
    line-7 levels, 2.41x the Table 1.4 return count (microcosm#1038).
    """

    controls = _soi_capital_gains_active_totals(
        facts,
        target_period=target_period,
    )
    denominators = _soi_capital_gains_share_denominators(
        facts, district_plans=district_plans
    )
    specs: list[TargetSpec] = []
    for spec in registry.specs:
        kind = _soi_capital_gains_kind(spec)
        family = _soi_capital_gains_share_family_from_spec(spec) if kind else None
        if kind is None or family is None:
            specs.append(spec)
            continue

        key = _soi_capital_gains_control_key_from_spec(spec)
        control = controls.get(key)
        source_total = denominators.total_for(spec)
        if control is None or not _period_not_before(
            control.period_key, _period_key_from_value(spec.metadata["source_period"])
        ):
            continue
        if source_total is None or source_total.value == 0:
            # Unanchored: a share needs a national total of its own scope.
            # Never divided by another scope's total, never shipped as a level.
            continue

        if _is_national_all_agi_spec(spec):
            continue

        factor = control.value / source_total.value
        specs.append(
            replace(
                spec,
                value=spec.value * factor,
                metadata={
                    **dict(spec.metadata),
                    "uprating_index": _soi_capital_gains_uprating_index(kind),
                    "uprating_from_period": spec.metadata["source_period"],
                    # The rebase lands the value at the CONTROL's period —
                    # NOT the build period; target aging completes the
                    # remaining links from there.
                    "uprating_to_period": control.source_period,
                    "uprating_index_source_period": control.source_period,
                    "uprating_index_source_record_id": control.source_record_id,
                    "uprating_factor": _format_float(factor),
                    "stale_distribution_rebased_to_active_total": "true",
                    "soi_source_concept": _SOI_CAPITAL_GAINS_FAMILY_CONCEPTS[family],
                    "soi_control_concept": _SOI_CAPITAL_GAINS_MODEL_CONCEPT,
                    # The share's denominator: the national row of the row's
                    # own scope (the HT2 US row, or the US row of the row's
                    # own district file), or the sum of its own district file.
                    "soi_share_total_source_record_id": source_total.source_record_id,
                },
            )
        )
    return TargetRegistry(specs, country=registry.country)


def _soi_capital_gains_active_totals(
    facts: tuple[object, ...],
    *,
    target_period: int | str,
) -> dict[tuple[str, str, str], _SoiTotalControl]:
    """The capital-gains control per (measure, filing status, universe).

    Only a national full-AGI fact whose family counts what
    ``capital_gains_gross`` measures qualifies, so HT2 and
    congressional-district rows never do, whatever their period stamp. The
    latest qualifying period not after the build period wins, and the choice
    depends on the fact set alone: two different candidates at the winning
    period (different records, or one record with different values or period
    labels) refuse the compile. Feed order used to break that tie, and the
    September re-pin, which re-sorted the feed by content hash, handed the
    returns control to the congressional-district US row (microcosm#1035).
    """
    controls: dict[tuple[str, str, str], _SoiTotalControl] = {}
    tied: dict[tuple[str, str, str], set[tuple[str, float, str]]] = {}
    target_period_key = _period_key_from_value(target_period)
    for fact in facts:
        key = _soi_capital_gains_control_key_from_fact(fact)
        if key is None:
            continue
        if _soi_capital_gains_concept(fact) != _SOI_CAPITAL_GAINS_MODEL_CONCEPT:
            continue
        period_key = _period_key(fact)
        if not _not_after_target_period(period_key, target_period_key):
            continue
        source_record_id = _source_record_id(fact)
        if not source_record_id:
            continue
        candidate = _SoiTotalControl(
            value=_numeric_value(fact),
            source_period=str(_period_value(fact)),
            source_record_id=source_record_id,
            period_key=period_key,
        )
        identity = (source_record_id, candidate.value, candidate.source_period)
        current = controls.get(key)
        if current is not None and period_key[:2] == current.period_key[:2]:
            tied[key].add(identity)
            continue
        if current is None or period_key[:2] > current.period_key[:2]:
            controls[key] = candidate
            tied[key] = {identity}
    ambiguous = {
        key: sorted(candidates)
        for key, candidates in tied.items()
        if len(candidates) > 1
    }
    if ambiguous:
        raise AmbiguousSoiCapitalGainsControlError(
            "SOI capital-gains control is ambiguous: different candidates tie at "
            f"the latest period for {ambiguous}. Deduplicate them upstream; "
            "feed order must not pick a rebase control (microcosm#1035)."
        )
    return controls


def _soi_capital_gains_concept(fact: object) -> str | None:
    """The reviewed IRS concept of a capital-gains fact's family, if any."""
    return _SOI_CAPITAL_GAINS_FAMILY_CONCEPTS.get(
        _soi_record_set_family(_str_at(fact, "layout", "record_set_id"))
    )


def _soi_capital_gains_share_family(record_set_id: str) -> str | None:
    """The family of a capital-gains row that may ship only as a share.

    A registered family whose columns count something other than what
    ``capital_gains_gross`` measures (Historic Table 2 and the
    congressional-district file, both Form 1040 line 7) supplies shares, never
    levels. The model's own family and unregistered families return ``None``.
    """
    family = _soi_record_set_family(record_set_id)
    concept = _SOI_CAPITAL_GAINS_FAMILY_CONCEPTS.get(family)
    if concept is None or concept == _SOI_CAPITAL_GAINS_MODEL_CONCEPT:
        return None
    return family


def _soi_capital_gains_share_family_from_spec(spec: TargetSpec) -> str | None:
    if spec.family != "irs_soi":
        return None
    return _soi_capital_gains_share_family(
        spec.metadata.get("ledger_layout_record_set_id", "")
    )


class AmbiguousSoiCapitalGainsShareTotalError(ValueError):
    """One share scope carries two different national totals for one period."""


class IncompleteSoiDistrictFileError(ValueError):
    """A district file's rows of a quantity do not hold each district of the plan."""


def _soi_capital_gains_share_scope(record_set_id: str) -> str | None:
    """Where a capital-gains share row finds its denominator, or ``None``.

    A Historic Table 2 row divides by the HT2 US row of its period. HT2 puts
    each state and the US in a record set of its own, so the scope is the
    family. A congressional-district row divides within its own file, the
    record set id without the period: by the file's US row, or by the sum of
    the file's district rows when the file has no US row. Two district files
    are two scopes, so one file's total is never the denominator of another
    file's rows. Where two files give one district two values, the compile
    refuses them after the passes, by the shared rule of one target for each
    cell (:mod:`microcosm.build.ledger_cells`).
    """

    family = _soi_capital_gains_share_family(record_set_id)
    if family == "congressional_district":
        return _normalized_record_set_id(record_set_id)
    return family


@dataclass(frozen=True)
class _SoiShareTotal:
    """A share denominator that the publisher gives as one national row."""

    value: float
    source_record_id: str


@dataclass(frozen=True)
class _SoiSumOfDistrictRows:
    """A share denominator that is the sum of one district file's rows.

    A district file with no US row of its own (PolicyEngine/chronicle#451
    removed it, microcosm#1760) takes the sum of its district rows of the same
    quantity and tax year. The sum belongs to one file, ``record_set`` (its
    record set id without the period), and holds each district one time, so
    two files of one tax year, such as two boundary vintages, never add into
    one sum.
    """

    record_set: str
    measure_id: str
    members: tuple[str, ...]
    value: float

    @property
    def source_record_id(self) -> str:
        """The name that a share row gives its denominator.

        No source row is the denominator, so the name says what it is: the
        number of district rows and the file that they come from.
        """

        return (
            f"sum_of_{len(self.members)}_district_rows:"
            f"{self.record_set}.{self.measure_id}"
        )


@dataclass(frozen=True)
class _SoiShareDenominators:
    """The denominator of every share row of the capital-gains pass.

    Both maps are keyed by ``(scope, measure, filing status, universe,
    period)``, with the scope of :func:`_soi_capital_gains_share_scope`.
    ``published`` holds the national rows. ``district_sums`` holds the sum of
    a district file's rows, for each quantity where the file has no national
    row of its own.
    """

    published: Mapping[tuple[str, str, str, str, str], _SoiShareTotal]
    district_sums: Mapping[tuple[str, str, str, str, str], _SoiSumOfDistrictRows]

    def total_for(
        self, spec: TargetSpec
    ) -> _SoiShareTotal | _SoiSumOfDistrictRows | None:
        """The one denominator of a share row, or ``None``.

        The national row of the row's own scope comes first. Without one, a
        row of a district file divides by the sum of its own file's district
        rows. A row never divides by the total of another scope.
        """

        key = (
            _soi_capital_gains_share_scope(
                spec.metadata.get("ledger_layout_record_set_id", "")
            ),
            *_soi_capital_gains_control_key_from_spec(spec),
            spec.metadata["source_period"],
        )
        published = self.published.get(key)
        if published is not None:
            return published
        return self.district_sums.get(key)


@dataclass(frozen=True)
class _SoiDistrictRow:
    """One district row of a district file's capital-gains quantity.

    ``sources`` holds the source districts that the crosswalk added into the
    row, one entry for each source row
    (:func:`congressional_district_vintage_sources`). It is empty when the
    row did not come through the crosswalk. Copies of a row are one row
    (:func:`_soi_capital_gains_district_rows`).
    """

    district: str
    value: float
    sources: tuple[str, ...]


@dataclass(frozen=True)
class _SoiDistrictRowRead:
    """A district row as the feed gives it: the row and the id of its fact."""

    record_id: str
    row: _SoiDistrictRow


def _soi_capital_gains_share_denominators(
    facts: tuple[object, ...],
    *,
    district_plans: CongressionalDistrictPlans | None = None,
) -> _SoiShareDenominators:
    """The share denominators of the capital-gains pass: published, then summed.

    A district file's sum is built only for a quantity where the file has no
    national row of its own, and only from that file's rows. The rows hold
    each district one time (:func:`_soi_capital_gains_district_rows`), and
    the sum must hold each district of the plan, or the compile refuses: a
    missing district would give every share of the file a wrong denominator
    (:func:`_require_soi_district_file_roster`).
    """

    published = _soi_capital_gains_share_national_totals(facts)
    district_sums: dict[tuple[str, str, str, str, str], _SoiSumOfDistrictRows] = {}
    for key, rows in _soi_capital_gains_district_rows(facts).items():
        if key in published:
            continue
        record_set, *quantity = key
        _require_soi_district_file_roster(
            record_set, tuple(quantity), rows, district_plans
        )
        district_sums[key] = _SoiSumOfDistrictRows(
            record_set=record_set,
            measure_id=quantity[0],
            members=tuple(sorted(row.district for row in rows)),
            value=math.fsum(row.value for row in rows),
        )
    return _SoiShareDenominators(published=published, district_sums=district_sums)


def _require_soi_district_file_roster(
    record_set: str,
    quantity: tuple[str, ...],
    rows: Sequence[_SoiDistrictRow],
    district_plans: CongressionalDistrictPlans | None,
) -> None:
    """Refuse district rows that do not hold each district of the plan.

    The rows hold each district one time, and each translated row names each
    of its source districts one time: the crosswalk and
    :func:`_soi_capital_gains_district_rows` read the copies of a row as one
    row and refuse two values of one. So the check is of the districts that
    are there. With ``district_plans`` (when the compile put the district
    facts on the current plan), it runs on both plans. First the source
    rows, as the lineage of the translated rows records them, the
    state-total proxies included: each source district of the crosswalk. The
    crosswalk adds every source row of one district into one translated row,
    so a missing source row whose current districts take other source
    districts too cannot be seen after it. Then the translated rows: each
    district of the current plan. Without the plans there is no roster to
    hold the rows to.
    """

    if district_plans is None:
        return
    translated = [row for row in rows if row.sources]
    if translated:
        _require_soi_district_plan(
            record_set,
            quantity,
            {source for row in translated for source in row.sources},
            district_plans.source,
            plan_name="source districts of the crosswalk",
        )
    _require_soi_district_plan(
        record_set,
        quantity,
        {row.district for row in rows},
        district_plans.current,
        plan_name="districts of the current plan",
    )


def _require_soi_district_plan(
    record_set: str,
    quantity: tuple[str, ...],
    members: set[str],
    plan: frozenset[str],
    *,
    plan_name: str,
) -> None:
    """Refuse a district file's rows that do not hold each district of a plan."""

    if members == plan:
        return
    missing = sorted(plan - members)
    extra = sorted(members - plan)
    raise IncompleteSoiDistrictFileError(
        f"District file {record_set} gives {len(members)} districts of "
        f"{quantity}, and there are {len(plan)} {plan_name} (missing "
        f"{missing[:5]}, not in the plan {extra[:5]}). A share of the file "
        "divides by the sum of its district rows, so the sum must hold each "
        "district of the plan."
    )


def _soi_capital_gains_share_national_totals(
    facts: tuple[object, ...],
) -> dict[tuple[str, str, str, str, str], _SoiShareTotal]:
    """Each share scope's national all-AGI total, the denominator of its shares.

    Keyed by (scope, measure, filing status, universe, period), with the
    scope of :func:`_soi_capital_gains_share_scope`: an HT2 row divides by the
    HT2 US row and a congressional-district row by its own file's US row,
    never by the total of another family or another file. Two different
    values under one key refuse the compile instead of letting feed order
    pick the denominator. The one duplicate that is expected is one total
    under two record ids of one scope: it keeps the smaller id, so the named
    denominator does not depend on feed order either. Two district files of
    one tax year (two boundary vintages, say) are two scopes, so their US rows
    are not duplicates: each file divides by its own.
    """
    totals: dict[tuple[str, str, str, str, str], _SoiShareTotal] = {}
    for fact in facts:
        key = _soi_capital_gains_control_key_from_fact(fact)
        if key is None:
            continue
        scope = _soi_capital_gains_share_scope(_str_at(fact, "layout", "record_set_id"))
        if scope is None:
            continue
        source_record_id = _source_record_id(fact)
        if not source_record_id:
            continue
        total_key = (scope, *key, str(_period_value(fact)))
        candidate = _SoiShareTotal(_numeric_value(fact), source_record_id)
        current = totals.get(total_key)
        if current is not None and current.value != candidate.value:
            raise AmbiguousSoiCapitalGainsShareTotalError(
                "SOI capital-gains share scope has two national totals for "
                f"{total_key}: {current.value!r} ({current.source_record_id}) "
                f"and {candidate.value!r} ({candidate.source_record_id}). "
                "Deduplicate them upstream."
            )
        if current is None or candidate.source_record_id < current.source_record_id:
            totals[total_key] = candidate
    return totals


def _soi_capital_gains_district_rows(
    facts: tuple[object, ...],
) -> dict[tuple[str, str, str, str, str], list[_SoiDistrictRow]]:
    """Each district file's capital-gains district rows, by file and quantity.

    Keyed by ``(file, measure, filing status, universe, period)``, where the
    file is the record set id without its period (the file's share scope).
    Only full-AGI-range rows of the ``congressional_district`` share family
    count.

    Each district is there one time, as at the crosswalk
    (:func:`microcosm.build.ledger_cells.one_row_per_cell`): the rows of one
    district that give one value are copies and are one row, with the source
    districts of each of them, and rows that give different values refuse
    the compile. A sum of the rows then counts no district two times.

    Raises:
        LedgerRowConflictError: If the rows of a file's quantity at one
            district give different values.
    """

    read: dict[tuple[str, str, str, str, str], list[_SoiDistrictRowRead]] = {}
    for fact in facts:
        if _source_name(fact) != "irs_soi" or _geography_level(fact) != (
            "congressional_district"
        ):
            continue
        record_set_id = _str_at(fact, "layout", "record_set_id")
        family = _soi_capital_gains_share_family(record_set_id)
        if family != "congressional_district":
            continue
        measure_id = _measure_id(fact)
        if _soi_capital_gains_kind_from_measure(measure_id) is None:
            continue
        if not _is_all_agi_range_fact(fact):
            continue
        status = _filing_status_label(_dimensions(fact).get("filing_status"))
        if status is None:
            continue
        key = (
            _normalized_record_set_id(record_set_id),
            measure_id,
            status,
            _soi_return_universe_from_fact(fact),
            str(_period_value(fact)),
        )
        read.setdefault(key, []).append(
            _SoiDistrictRowRead(
                record_id=_source_record_id(fact),
                row=_SoiDistrictRow(
                    district=_str_at(fact, "geography", "id"),
                    value=_numeric_value(fact),
                    sources=congressional_district_vintage_sources(fact),
                ),
            )
        )
    rows: dict[tuple[str, str, str, str, str], list[_SoiDistrictRow]] = {}
    for key, entries in read.items():
        rows[key] = [
            replace(
                kept.row,
                sources=tuple(
                    sorted(
                        {
                            *kept.row.sources,
                            *(s for copy in copies for s in copy.row.sources),
                        }
                    )
                ),
            )
            if copies
            else kept.row
            for kept, copies in one_row_per_cell(
                entries,
                cell=lambda entry: entry.row.district,
                row_id=lambda entry: entry.record_id,
                value=lambda entry: entry.row.value,
                step=f"the district rows of {key[0]} ({', '.join(key[1:])})",
            )
        ]
    return rows


def _soi_capital_gains_kind(spec: TargetSpec) -> str | None:
    return _soi_capital_gains_kind_from_measure(
        spec.metadata.get("source_measure_id", "")
    )


def _soi_capital_gains_kind_from_measure(measure_id: str) -> str | None:
    if measure_id == "net_capital_gains_amount":
        return "amount"
    if measure_id == "net_capital_gains_returns":
        return "returns"
    return None


def _soi_capital_gains_control_key_from_fact(
    fact: object,
) -> tuple[str, str, str] | None:
    if _source_name(fact) != "irs_soi":
        return None
    measure_id = _measure_id(fact)
    if _soi_capital_gains_kind_from_measure(measure_id) is None:
        return None
    if _geography_level(fact) != "country":
        return None
    if not _is_all_agi_range_fact(fact):
        return None
    status = _filing_status_label(_dimensions(fact).get("filing_status"))
    if status is None:
        return None
    return (
        measure_id,
        status,
        _soi_return_universe_from_fact(fact),
    )


def _soi_capital_gains_control_key_from_spec(
    spec: TargetSpec,
) -> tuple[str, str, str]:
    return (
        spec.metadata.get("source_measure_id", ""),
        spec.metadata.get("filing_status", ""),
        spec.metadata.get("soi_return_universe", "all_returns"),
    )


def _is_national_all_agi_spec(spec: TargetSpec) -> bool:
    if spec.metadata.get("state_fips"):
        return False
    lower, upper = _bounds_from_metadata(spec)
    return lower == -float("inf") and upper == float("inf")


def _soi_capital_gains_uprating_index(kind: str) -> str:
    if kind == "returns":
        return "total_net_capital_gains_returns"
    return "total_net_capital_gains_amount"


#: Control universes admitted for the stale-interest rebase. A stale spec's
#: own universe always outranks the bridge, and the ONE admitted bridge is
#: all_returns -> returns_excluding_dependents: the Pub 1304 excluding-
#: dependents total (Table 4.3 — the sole Pub 1304 interest total in the
#: v9.2 feed) may stand in for the all-returns concept. The dependent
#: sliver it omits is 0.22% of amount / 2.0% of returns at TY2023 (Table
#: 1.4 23in14ar.xls $313.813B / 55.260M vs Table 4.3 23in43ts.xls
#: $313.120B / 54.167M), so the bridged control conservatively understates
#: the all-returns truth and retires automatically when a Table 1.4
#: interest fact reaches the feed. The reverse bridge is never admitted,
#: and the itemized-only universe (Table 2.1) is a genuinely different
#: population — never a stand-in in either direction.
_SOI_TAXABLE_INTEREST_CONTROL_UNIVERSES: tuple[str, ...] = (
    "all_returns",
    "returns_excluding_dependents",
)
_SOI_TAXABLE_INTEREST_UNIVERSE_BRIDGES: dict[str, tuple[str, ...]] = {
    "all_returns": ("returns_excluding_dependents",),
}


def _soi_taxable_interest_control_universe_preference(
    spec_universe: str,
) -> tuple[str, ...]:
    """Candidate control universes for a stale spec, most preferred first."""
    return (
        spec_universe,
        *_SOI_TAXABLE_INTEREST_UNIVERSE_BRIDGES.get(spec_universe, ()),
    )


def _rebase_stale_soi_taxable_interest_distributions(
    registry: TargetRegistry,
    facts: tuple[object, ...],
    *,
    target_period: int | str,
) -> TargetRegistry:
    """Use stale HT2 taxable-interest rows as shares, not hard old-year totals.

    The microcosm#489 adjudication, with every value from the official IRS
    workbooks: HT2 is a correct photo of its own tax year (TY2022 US A00300
    $133.122B vs Pub 1304 Table 1.4 TY2022 $133.597B, -0.36%; TY2021 the
    identity holds at -0.13%), but taxable interest grew x2.349 from TY2022
    to TY2023 ($133.597B -> $313.813B, 22in14ar.xls -> 23in14ar.xls) while
    interest dollar targets age on the CBO AGI default (x1.1203 over
    2022->2024) — the aging model has no interest series of its own. The
    compiled surface therefore carried the same unfiltered model sum at two
    live values 2.28x apart (HT2-all $149.1B vs Table 4.3 $340.4B) plus an
    itemized-only sub-target ($180.0B) EXCEEDING the smaller national total
    — a logical impossibility no solve can satisfy; certified Build N wrote
    off ~470 HT2/CD-lineage rows past the loss cap (+128% on the national
    all-row) while sitting exactly on the Table 4.3 truth.

    Remedy (the net-capital-gains doctrine, x0.7719 precedent): every stale
    HT2 interest row rebases by ONE national realized factor onto the
    latest Pub 1304-class national actual, preserving TY2022 cross-sectional
    shares; the stale national all-AGI rows retire because the active
    control's own compiled row owns the national concept. Congressional-
    district aggregates are never controls: the CD table is a processing-
    window subset of the filing universe (US A00300 $123.791B = 92.7% of
    the same-year Table 1.4 actual) and the feed's ty2023 stamp on
    22incd.csv is a vintage error — IRS's latest congressional-district
    publication is tax year 2022. The rebase lands values at the CONTROL's
    period; target aging owns the remaining links (microcosm#488).
    """

    controls = _soi_taxable_interest_active_totals(
        facts,
        target_period=target_period,
    )
    stale_national_totals = _soi_taxable_interest_stale_national_totals(facts)
    # The all-returns concept has exactly one live national owner: when an
    # exact all-returns control exists for a (measure, status), any compiled
    # excluding-dependents national surrogate of the same pair retires — the
    # bridge target must not ALSO bind, or the surface re-creates a (0.22%-
    # class) copy of the very dual-scale defect this pass removes.
    retired_bridge_owners = {
        (measure_id, status)
        for (measure_id, status, universe) in controls
        if universe == "all_returns"
    }
    specs: list[TargetSpec] = []
    for spec in registry.specs:
        kind = _soi_taxable_interest_kind(spec)
        if kind is None:
            specs.append(spec)
            continue
        if not _is_stale_soi_historic_taxable_interest_spec(spec):
            if _is_retired_soi_interest_bridge_surrogate_spec(
                spec, retired_bridge_owners
            ):
                continue
            specs.append(spec)
            continue

        measure_id = spec.metadata.get("source_measure_id", "")
        status = spec.metadata.get("filing_status", "")
        spec_universe = spec.metadata.get("soi_return_universe", "all_returns")
        source_period = spec.metadata.get("source_period", "")
        source_total = (
            stale_national_totals.get(
                (measure_id, status, spec_universe, source_period)
            )
            if source_period
            else None
        )
        if source_total in (None, 0):
            # A stale AGI slice whose own family carries no national total
            # is unverifiable — dropped, never shipped unanchored. The
            # full-range rows ARE levels of their own and stay.
            if _bounds_from_metadata(spec) != (-float("inf"), float("inf")):
                continue
            specs.append(spec)
            continue
        # Eligibility is part of SELECTION: an unusably old control in a
        # preferred universe must not shadow an eligible one behind it.
        source_period_key = _period_key_from_value(source_period)
        control: _SoiTotalControl | None = None
        control_universe = ""
        for universe in _soi_taxable_interest_control_universe_preference(
            spec_universe
        ):
            candidate = controls.get((measure_id, status, universe))
            if candidate is None:
                continue
            if not _period_not_before(candidate.period_key, source_period_key):
                continue
            control = candidate
            control_universe = universe
            break
        if control is None:
            specs.append(spec)
            continue

        if _is_national_all_agi_spec(spec):
            continue

        factor = control.value / source_total
        metadata = {
            **dict(spec.metadata),
            "uprating_index": _soi_total_uprating_index(measure_id),
            "uprating_from_period": source_period,
            # The rebase lands the value at the CONTROL's period — NOT the
            # build period; target aging completes the remaining links from
            # there (microcosm#488 chain-completion law).
            "uprating_to_period": control.source_period,
            "uprating_index_source_period": control.source_period,
            "uprating_index_source_record_id": control.source_record_id,
            "uprating_factor": _format_float(factor),
            "stale_distribution_rebased_to_active_total": "true",
        }
        if control_universe != spec_universe:
            # A bridged control is declared, never silent: the manifest must
            # show which universe supplied the national level.
            metadata["soi_return_universe_bridge"] = control_universe
        specs.append(replace(spec, value=spec.value * factor, metadata=metadata))
    return TargetRegistry(specs, country=registry.country)


def _is_retired_soi_interest_bridge_surrogate_spec(
    spec: TargetSpec,
    retired_bridge_owners: set[tuple[str, str]],
) -> bool:
    """Whether this national excluding-dependents row lost concept ownership.

    True only for a non-HT2, national, full-AGI-range interest spec in the
    bridge universe whose (measure, status) has an exact all-returns control
    compiled — the all-returns row owns the concept and the surrogate must
    not also bind.
    """
    if spec.family != "irs_soi":
        return False
    if (
        spec.metadata.get("soi_return_universe", "all_returns")
        != "returns_excluding_dependents"
    ):
        return False
    if not _is_national_all_agi_spec(spec):
        return False
    key = (
        spec.metadata.get("source_measure_id", ""),
        spec.metadata.get("filing_status", ""),
    )
    return key in retired_bridge_owners


def _soi_taxable_interest_active_totals(
    facts: tuple[object, ...],
    *,
    target_period: int | str,
) -> dict[tuple[str, str, str], _SoiTotalControl]:
    controls: dict[tuple[str, str, str], _SoiTotalControl] = {}
    target_period_key = _period_key_from_value(target_period)
    for fact in facts:
        key = _soi_taxable_interest_control_key_from_fact(fact)
        if key is None:
            continue
        if _is_stale_soi_historic_taxable_interest_fact(fact):
            continue
        period_key = _period_key(fact)
        if not _not_after_target_period(period_key, target_period_key):
            continue
        source_record_id = _source_record_id(fact)
        if not source_record_id:
            continue
        candidate = _SoiTotalControl(
            value=_numeric_value(fact),
            source_period=str(_period_value(fact)),
            source_record_id=source_record_id,
            period_key=period_key,
        )
        current = controls.get(key)
        if current is None or _prefer_candidate(
            candidate.period_key,
            current.period_key,
            target_period_key=target_period_key,
        ):
            controls[key] = candidate
    return controls


def _soi_taxable_interest_stale_national_totals(
    facts: tuple[object, ...],
) -> dict[tuple[str, str, str, str], float]:
    totals: dict[tuple[str, str, str, str], float] = {}
    for fact in facts:
        if not _is_stale_soi_historic_taxable_interest_fact(fact):
            continue
        if _geography_level(fact) != "country":
            continue
        # Full AGI range only — filing-status slices keep their own totals
        # (keyed by status below), matching the capital-gains template.
        if not _is_all_agi_range_fact(fact):
            continue
        status = _filing_status_label(_dimensions(fact).get("filing_status"))
        if status is None:
            continue
        totals[
            (
                _measure_id(fact),
                status,
                _soi_return_universe_from_fact(fact),
                str(_period_value(fact)),
            )
        ] = _numeric_value(fact)
    return totals


def _is_unanchored_stale_interest_slice(
    fact: object,
    stale_national_totals: Mapping[tuple[str, str, str, str], float],
) -> bool:
    """Whether the stale-interest rebase would drop this fact's target.

    The test that :func:`_rebase_stale_soi_taxable_interest_distributions`
    makes on a compiled spec, made on the fact: a stale Historic Table 2
    taxable-interest slice (not the full AGI range) whose family has no
    nonzero national total at the fact's own period.
    """

    if not _is_stale_soi_historic_taxable_interest_fact(fact):
        return False
    if _agi_bounds(fact) == ("-inf", "inf"):
        return False
    status = _filing_status_label(_dimensions(fact).get("filing_status"))
    total = stale_national_totals.get(
        (
            _measure_id(fact),
            status or "",
            _soi_return_universe_from_fact(fact),
            str(_period_value(fact)),
        )
    )
    return total in (None, 0)


def _soi_taxable_interest_kind(spec: TargetSpec) -> str | None:
    return _soi_taxable_interest_kind_from_measure(
        spec.metadata.get("source_measure_id", "")
    )


def _soi_taxable_interest_kind_from_measure(measure_id: str) -> str | None:
    if measure_id in _SOI_TOTAL_UPRATED_AMOUNT_MEASURES:
        return "amount"
    if measure_id in _SOI_TOTAL_UPRATED_RETURN_MEASURES:
        return "returns"
    return None


def _is_stale_soi_historic_taxable_interest_spec(spec: TargetSpec) -> bool:
    if spec.family != "irs_soi":
        return False
    if _soi_taxable_interest_kind(spec) is None:
        return False
    return ".historic_table_2." in spec.metadata.get("ledger_layout_record_set_id", "")


def _is_stale_soi_historic_taxable_interest_fact(fact: object) -> bool:
    if _source_name(fact) != "irs_soi":
        return False
    if _soi_taxable_interest_kind_from_measure(_measure_id(fact)) is None:
        return False
    return ".historic_table_2." in _str_at(fact, "layout", "record_set_id")


def _soi_taxable_interest_control_key_from_fact(
    fact: object,
) -> tuple[str, str, str] | None:
    if _source_name(fact) != "irs_soi":
        return None
    measure_id = _measure_id(fact)
    if _soi_taxable_interest_kind_from_measure(measure_id) is None:
        return None
    if _geography_level(fact) != "country":
        return None
    # Congressional-district aggregates are a processing-window subset of
    # the filing universe (and the feed's CD vintage stamp is in error —
    # microcosm#489); they never anchor the interest family.
    if _is_soi_congressional_district_record_set(fact):
        return None
    # Full AGI range only — a filing-status total is a valid control for its
    # own status family (the key carries the status), matching the
    # capital-gains template.
    if not _is_all_agi_range_fact(fact):
        return None
    status = _filing_status_label(_dimensions(fact).get("filing_status"))
    if status is None:
        return None
    universe = _soi_return_universe_from_fact(fact)
    if universe not in _SOI_TAXABLE_INTEREST_CONTROL_UNIVERSES:
        return None
    return (measure_id, status, universe)


def _soi_total_uprating_index(measure_id: str) -> str:
    if measure_id in _SOI_TOTAL_UPRATED_RETURN_MEASURES:
        return "total_taxable_interest_returns"
    return "total_taxable_interest_amount"


def _soi_all_returns_total_key(spec: TargetSpec) -> tuple[str, str, str] | None:
    """``(level, record set family, measure id)`` of an all-returns SOI total.

    A total is a row over the whole AGI line, every filing status and every
    return, with no other filter (a count of the returns with three or more
    EITC children is not one). Any other row gives ``None``.

    The key says nothing about the table's own universe: a table over a part
    of the returns that does not say so in these fields also gets a key. So
    a caller reads the keys of the record set families that it names, and no
    other.
    """

    if spec.family != "irs_soi":
        return None
    metadata = spec.metadata
    if _bounds_from_metadata(spec) != (-float("inf"), float("inf")):
        return None
    if metadata.get("filing_status") != "All":
        return None
    if metadata.get("soi_return_universe", "all_returns") != "all_returns":
        return None
    if any(
        key.startswith("ledger_filter_") and str(value) != "all"
        for key, value in metadata.items()
    ):
        return None
    level = metadata.get("ledger_geography_level", "")
    district = bool(metadata.get("congressional_district_geoid"))
    if district != (level == "congressional_district"):
        return None
    if level == "state" and not metadata.get("state_fips"):
        return None
    if level == "country" and metadata.get("state_fips"):
        return None
    return (
        str(level),
        _soi_record_set_family(metadata.get("ledger_layout_record_set_id", "")),
        str(metadata.get("source_measure_id", "")),
    )


def us_target_is_held_out_known_gap(spec: TargetSpec) -> bool:
    """Whether a declared known gap holds this row out of the national solve.

    A known gap of ``us/cross_grain_declarations.json`` can name rows that
    cannot be met together with another row and that no rule reconciles yet.
    The production national mode leaves them out by this test
    (``spec/target_sets.yaml``, mode ``national_state``). They stay in the
    compiled registry: the gates of a release run on all of it, and a local
    surface can need them (a state row is the parent of its district rows).
    """

    key = _soi_all_returns_total_key(spec)
    if key is None:
        return False
    level, record_set_family, measure = key
    return any(
        hold.family == spec.family
        and hold.level == level
        and hold.record_set_family == record_set_family
        and measure in hold.measures
        for hold in us_national_hold_outs()
    )


def _soi_pair_quantity(spec: TargetSpec) -> tuple[object, object, object]:
    """What a row of a declared pair binds: its variable, mode and universe."""

    metadata = spec.metadata
    return (
        metadata.get("variable"),
        metadata.get("measure_mode"),
        metadata.get("itemized_only"),
    )


class _NationalSoiShape(enum.Enum):
    """What the registry holds for one declared pair of the national pass."""

    #: No row of the pair: nothing to do and nothing to record.
    ABSENT = "absent"
    #: Rows of the pair, and no newer national row: left as they are.
    NO_CONTROL = "no control row"
    #: The newer national row, and no row of the state rows' own file or of
    #: a follower file: nothing to scale.
    CONTROL_ONLY = "no row of the state rows' own file"
    #: A control older than the state rows' own file: left as they are.
    OLDER_CONTROL = "older control"
    #: The control and the US total of the own file: the total stops binding,
    #: and every row below the control takes the pair's factor.
    SCALE = "scale"


@dataclass(frozen=True)
class _NationalSoiPlan:
    """The plan of one declared pair: its shape and the rows of each side.

    Indices are positions in the registry. A plan of the shape ``SCALE``
    names every row below the control that takes the pair's factor: the
    state rows of the own file and the rows of the follower files. The two
    are applied in one step, so no outcome can scale one and skip the other.
    """

    pair: NationalSoiPair
    shape: _NationalSoiShape
    reason: str = ""
    control: int | None = None
    own_total: int | None = None
    states: tuple[int, ...] = ()
    followers: tuple[int, ...] = ()
    #: The national rows that stop binding: the own total and its declared
    #: copies.
    retired: tuple[int, ...] = ()


def _nest_soi_state_rows_in_newer_national_controls(
    registry: TargetRegistry,
) -> TargetRegistry:
    """Give state rows the level of the newer national control (microcosm#1243).

    For a declared pair of measures, Historic Table 2 gives the state rows of
    a quantity and a US total of the same tax year, and a Publication 1304
    table gives a national total of the same concept for a newer tax year.
    Both national rows bound, and no weight vector meets both. The rule
    (decision 2 of microcosm#1760): the newer row is the national control,
    each state row keeps its share of the US total of its own file, and the
    Historic Table 2 US row stops binding.

    The arithmetic is the shared cross-grain operator's
    (:func:`microcosm.build.us_runtime.target_nesting.national_share_surface`):
    the control of the state rows is derived, the newer national value times
    the state rows' share of their own file's total, and the operator divides
    it among them. So each state row takes one factor, and the state rows are
    not scaled to sum to the national row. A state row lands at the control's
    period, and aging completes the remaining links from there
    (microcosm#488), as for rows 1 and 2. A row of a follower file (the
    district file) of a paired measure takes the same factor.

    The pass plans each pair into one shape (:class:`_NationalSoiShape`),
    then applies every plan. A pair is left as it is when the registry holds
    no control for it, no row below the control, or a control older than the
    state rows' own file. Where the control binds beside rows below it, the
    pass needs the US total of the state rows' own file and tax year: it
    refuses without one, because those rows would keep the level of their
    own year under a control of another. With the control and the own total,
    the own total stops binding and every row below the control (state rows
    and follower rows, with or without each other) takes the pair's factor.

    The pass records what it did (the factor of each pair, the rows that
    stop binding, the pairs it left) where a stage keeps the nesting
    receipts (:func:`target_nesting.start_nesting_receipts`).
    """

    nesting = us_national_soi_nesting()
    totals: dict[tuple[str, str, str], list[int]] = {}
    for index, spec in enumerate(registry.specs):
        key = _soi_all_returns_total_key(spec)
        if key is not None:
            totals.setdefault(key, []).append(index)
    plans = [
        _plan_national_soi_pair(pair, nesting, registry.specs, totals)
        for pair in nesting.pairs
    ]
    return _apply_national_soi_plans(registry, nesting, plans)


def _plan_national_soi_pair(
    pair: NationalSoiPair,
    nesting: NationalSoiNesting,
    specs: Sequence[TargetSpec],
    totals: Mapping[tuple[str, str, str], list[int]],
) -> _NationalSoiPlan:
    """Classify one pair into its shape, and check the rows that it scales.

    Refuses a pair whose rows cannot be one quantity under one control: two
    controls or two own totals, state rows of two periods, rows below the
    control with no US total of their own file and tax year, a row that
    another rule rebased, rows that bind another quantity or carry another
    publisher concept, a factor that is zero or negative, and a follower row
    of another tax year or quantity.
    """

    measure = pair.lower_measure
    own_family = nesting.lower_record_set_family
    states = tuple(totals.get(("state", own_family, measure), ()))
    own = tuple(totals.get(("country", own_family, measure), ()))
    control = tuple(
        totals.get(
            ("country", pair.control_record_set_family, pair.control_measure), ()
        )
    )
    # The rows of a follower file below the national level. A follower is
    # matched by its measure id (the two files name some IRS columns by two
    # publisher concepts), so it is checked for its tax year and quantity.
    followers = tuple(
        index
        for (level, family, row_measure), indexes in totals.items()
        if level != "country"
        and family in nesting.follower_record_set_families
        and row_measure == measure
        for index in indexes
    )
    if not control:
        if states or own or followers:
            return _NationalSoiPlan(
                pair, _NationalSoiShape.NO_CONTROL, _NationalSoiShape.NO_CONTROL.value
            )
        return _NationalSoiPlan(pair, _NationalSoiShape.ABSENT)
    if not (states or own or followers):
        return _NationalSoiPlan(
            pair,
            _NationalSoiShape.CONTROL_ONLY,
            _NationalSoiShape.CONTROL_ONLY.value,
            control=control[0],
        )
    if len(own) > 1 or len(control) != 1:
        raise ValueError(
            f"SOI measure {measure!r} has {len(own)} US total(s) "
            f"of its own file and {len(control)} national control(s); the "
            "national-to-state pass needs one of each."
        )
    control_spec = specs[control[0]]
    control_period = control_spec.metadata.get("source_period", "")
    state_periods = {specs[index].metadata.get("source_period", "") for index in states}
    if len(state_periods) > 1:
        raise ValueError(
            f"The state rows of SOI measure {measure!r} are of "
            f"{len(state_periods)} periods ({sorted(state_periods)}); "
            "latest-vintage selection keeps one."
        )
    follower_periods = {
        specs[index].metadata.get("source_period", "") for index in followers
    }
    own_period = specs[own[0]].metadata.get("source_period", "") if own else None
    if state_periods:
        (lower_period,) = state_periods
    elif own_period is not None:
        lower_period = own_period
    elif len(follower_periods) == 1:
        (lower_period,) = follower_periods
    else:
        raise ValueError(
            f"The follower rows of SOI measure {measure!r} are of "
            f"{len(follower_periods)} periods ({sorted(follower_periods)}), and "
            "the registry holds no state row or US total of their own file."
        )
    if not _period_not_before(
        _period_key_from_value(control_period),
        _period_key_from_value(lower_period),
    ):
        return _NationalSoiPlan(
            pair,
            _NationalSoiShape.OLDER_CONTROL,
            (
                f"the control is of {control_period}, older than the "
                f"state rows' own file ({lower_period})"
            ),
            control=control[0],
        )
    below = len(states) + len(followers)
    if below and own_period != lower_period:
        raise ValueError(
            f"SOI measure {measure!r}: {control_spec.name} binds "
            f"beside {below} row(s) below it of tax year {lower_period}, "
            "and the registry holds "
            + (
                f"the US total of their file for {own_period}"
                if own
                else "no US total of their file"
            )
            + ". The pass needs the US total of the state rows' own file and "
            "tax year to give each row below the control its share; without it "
            "those rows keep the level of their own year under a control of "
            "another."
        )
    own_spec = specs[own[0]]
    rebased = [
        specs[index].name
        for index in states
        if "uprating_factor" in specs[index].metadata
    ]
    if rebased:
        raise ValueError(
            f"{len(rebased)} state row(s) of SOI measure {measure!r} "
            f"are already rebased by another rule, e.g. {rebased[0]}; a row "
            "takes one control."
        )
    sides = [specs[index] for index in (*states, own[0], control[0])]
    quantities = {_soi_pair_quantity(side) for side in sides}
    if len(quantities) != 1:
        raise ValueError(
            f"The rows of SOI measure {measure!r} and of its "
            f"control {pair.control_measure!r} bind {len(quantities)} "
            f"quantities ({sorted(map(str, quantities))}); a pair is one "
            "quantity."
        )
    # The publisher's concept id of each row: the concept match of a pair was
    # checked for the declared one.
    concepts = {str(side.metadata.get("ledger_source_concept") or "") for side in sides}
    if concepts != {pair.source_concept}:
        raise ValueError(
            f"SOI measure {measure!r} is declared with the concept "
            f"{pair.source_concept!r}, and its rows carry "
            f"{sorted(concept or 'no concept' for concept in concepts)}; the "
            "concept match of the pair must be checked again."
        )
    if not control_spec.value * own_spec.value > 0.0:
        raise ValueError(
            f"SOI measure {measure!r}: the control "
            f"{control_spec.name} is {control_spec.value!r} and the US total "
            f"of the state rows' file, {own_spec.name}, is {own_spec.value!r}. "
            "The factor of the state rows is one over the other, so the two "
            "must be of one sign and not zero."
        )
    for index in followers:
        spec = specs[index]
        if "uprating_factor" in spec.metadata:
            raise ValueError(
                f"{spec.name} is already rebased by another rule; a row "
                "takes one factor."
            )
        if spec.metadata.get("source_period", "") != own_period:
            raise ValueError(
                f"{spec.name} is of tax year "
                f"{spec.metadata.get('source_period', '')!r}, and the state "
                f"rows of SOI measure {measure!r} are of {own_period!r}. A row "
                "of a follower file takes the factor of its state row only when "
                "the two files are of one tax year."
            )
        if _soi_pair_quantity(spec) != _soi_pair_quantity(own_spec):
            raise ValueError(
                f"{spec.name} binds {_soi_pair_quantity(spec)}, and the "
                f"state rows of SOI measure {measure!r} bind "
                f"{_soi_pair_quantity(own_spec)}; a follower takes the "
                "factor of its own quantity only."
            )
    copies = tuple(
        index
        for family in pair.retire_also
        for index in totals.get(("country", family, measure), ())
    )
    return _NationalSoiPlan(
        pair,
        _NationalSoiShape.SCALE,
        control=control[0],
        own_total=own[0],
        states=states,
        followers=followers,
        retired=(own[0], *copies),
    )


def _apply_national_soi_plans(
    registry: TargetRegistry,
    nesting: NationalSoiNesting,
    plans: Sequence[_NationalSoiPlan],
) -> TargetRegistry:
    """Apply the plans of the national pass, and record what it did."""

    from microcosm.build.us_runtime import target_nesting

    specs = list(registry.specs)
    left: list[dict[str, str]] = []
    scaled: list[_NationalSoiPlan] = []
    for plan in plans:
        match plan.shape:
            case _NationalSoiShape.ABSENT:
                continue
            case (
                _NationalSoiShape.NO_CONTROL
                | _NationalSoiShape.CONTROL_ONLY
                | _NationalSoiShape.OLDER_CONTROL
            ):
                left.append({"measure": plan.pair.lower_measure, "reason": plan.reason})
            case _NationalSoiShape.SCALE:
                scaled.append(plan)
            case _:
                assert_never(plan.shape)
    # The state rows of the scaled pairs go through the shared operator, one
    # pass for each pair.
    with_states = [plan for plan in scaled if plan.states]
    outcomes: list[list[Any]] = []
    operator_blocks: list[dict[str, Any]] = []
    if with_states:
        outcomes, operator_receipt = target_nesting.national_share_surface(
            nesting.pass_id,
            [
                target_nesting.ShareLeg(
                    concept=plan.pair.lower_measure,
                    control_name=specs[plan.control].name,
                    control_value=specs[plan.control].value,
                    total_name=specs[plan.own_total].name,
                    total_value=specs[plan.own_total].value,
                    lower=tuple(
                        (str(specs[index].metadata["state_fips"]), specs[index].value)
                        for index in plan.states
                    ),
                )
                for plan in with_states
            ],
        )
        operator_blocks = list(operator_receipt["blocks"])
    state_outcomes = {
        id(plan): (block, receipt_block)
        for plan, block, receipt_block in zip(
            with_states, outcomes, operator_blocks, strict=True
        )
    }
    blocks: list[dict[str, Any]] = []
    retired: set[int] = set()
    for plan in scaled:
        control_spec, own_spec = specs[plan.control], specs[plan.own_total]
        block, receipt_block = state_outcomes.get(id(plan), ([], None))
        # One factor for the pair: the operator's factor of its state rows,
        # or, with no state row, the same ratio, the control over the own
        # total.
        factor = block[0].factor if block else control_spec.value / own_spec.value
        for index, outcome in zip(plan.states, block, strict=True):
            spec = specs[index]
            specs[index] = replace(
                spec,
                value=outcome.value,
                metadata={
                    **dict(spec.metadata),
                    **cross_grain_metadata(
                        value_before=spec.value,
                        factor=outcome.factor,
                        control=outcome.control,
                        parent=control_spec.name,
                    ),
                    **_national_rebase_keys(
                        plan, spec, outcome.factor, control_spec, own_spec
                    ),
                },
            )
        # A row of a follower file takes the pair's factor at its own level.
        # It names no parent here: its parent is its state row, which the
        # state-to-district bridge gives it.
        for index in plan.followers:
            spec = specs[index]
            specs[index] = replace(
                spec,
                value=spec.value * factor,
                metadata={
                    **dict(spec.metadata),
                    **_national_rebase_keys(plan, spec, factor, control_spec, own_spec),
                },
            )
        blocks.append(
            {
                **(
                    receipt_block
                    if receipt_block is not None
                    else {
                        "concept": plan.pair.lower_measure,
                        "control": control_spec.name,
                        "control_value": control_spec.value,
                        "own_total": own_spec.name,
                        "own_total_value": own_spec.value,
                        "lower_rows": 0,
                        "derived_control": None,
                        "factor": factor,
                        "lower_sum_after": 0.0,
                    }
                ),
                "follower_rows": len(plan.followers),
            }
        )
        retired.update(plan.retired)
    target_nesting.record_pass_receipt(
        nesting.pass_id,
        {
            "pass": nesting.pass_id,
            "derive": target_nesting.us_derivation(nesting.pass_id),
            "legs": len(scaled),
            "lower_rows": sum(len(plan.states) for plan in scaled),
            "blocks": blocks,
            "left_as_they_are": left,
            "retired": sorted(registry.specs[index].name for index in retired),
        },
    )
    if not retired:
        return registry
    return TargetRegistry(
        [spec for index, spec in enumerate(specs) if index not in retired],
        country=registry.country,
    )


def _national_rebase_keys(
    plan: _NationalSoiPlan,
    spec: TargetSpec,
    factor: float,
    control_spec: TargetSpec,
    own_spec: TargetSpec,
) -> dict[str, str]:
    """The rebase keys of a row that took its pair's factor, in their order."""

    control_period = control_spec.metadata.get("source_period", "")
    return {
        "uprating_index": f"national_control_{plan.pair.control_measure}",
        "uprating_from_period": spec.metadata.get("source_period", ""),
        # The value lands at the CONTROL's period; target aging completes the
        # remaining links from there (#488).
        "uprating_to_period": control_period,
        "uprating_index_source_period": control_period,
        "uprating_index_source_record_id": control_spec.metadata.get(
            "ledger_source_record_id", control_spec.name
        ),
        "uprating_factor": _format_float(factor),
        "soi_share_total_source_record_id": own_spec.metadata.get(
            "ledger_source_record_id", own_spec.name
        ),
        "stale_distribution_rebased_to_active_total": "true",
    }


def _rebase_soi_state_agi_bands(
    registry: TargetRegistry,
    facts: tuple[object, ...],
) -> TargetRegistry:
    """Bind state HT2 AGI bands as shares of the state total that binds (#940).

    A state's income above $1M is what progressive state rate schedules tax,
    and state totals alone leave it unconstrained. #940 measured Build P's
    ACS-local release matching Colorado's return count and AGI within 0.12%
    while holding 24% of SOI's Colorado AGI above $1M; after the PUF fix
    (#982), one pre-calibration Colorado record carries 84% of it. The bands
    bind return counts and AGI from the $100k floor up, with $500k-$1M and
    $1M+ split.

    Each flagged band row becomes ``control x band / partition``:

    * ``partition`` is the sum of the same state's published bands of the
      same vintage, measure and record set over the whole AGI line (under $1
      to $1M+). HT2 publishes amounts additively exactly and counts rounded
      to tens, so the shares over one partition sum to one.
    * ``control`` is the state's HT2 ``state_broad`` all-returns total as the
      registry binds it: the selected, non-excluded row, so a band's share of
      the total it calibrates beside is the share it records. A state whose
      total does not bind has no control. Congressional-district
      ``<st>_total`` rows are a processing-window subset stamped with the
      wrong vintage and never anchor a state.

    The value lands at the control's period and ages with the state total
    (counts never age), so a state's bands keep summing to the same share of
    its bound total at every stage. The control may be older than the band:
    the latest published shares scale onto the level the state total binds
    at, which keeps the two consistent instead of mixing levels.

    The vintage is chosen before this pass, in latest-vintage selection
    (:func:`_with_one_state_agi_band_vintage`), so the exclusion vintage guard
    and receipt see only the band ids that can bind. A state with no control
    has its bands dropped, never shipped as unanchored nominal levels; the
    per-state ``irs_state_agi_top_tail_*`` release requirements then fail.
    """

    flagged = [
        spec
        for spec in registry.specs
        if spec.metadata.get(_SOI_STATE_AGI_BAND_REBASE_FLAG) == "true"
    ]
    if not flagged:
        return registry
    controls = _soi_state_agi_band_controls(registry)
    band_rows = _soi_state_agi_band_rows(facts)
    vintages: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for spec in flagged:
        vintages.setdefault(_state_agi_band_key(spec.metadata), set()).add(
            _state_agi_band_vintage(spec.metadata)
        )
    partitions: dict[tuple[str, str], float] = {}
    for key, kept in vintages.items():
        if len(kept) != 1:
            raise ValueError(
                f"State {key[0]} {key[1]} reached the AGI band rebase with more "
                f"than one vintage: {sorted(kept)}; latest-vintage selection "
                "keeps one (microcosm#940)."
            )
        group = (*key, *next(iter(kept)))
        partition = _state_agi_band_partition_total(group, band_rows.get(group, ()))
        if partition:
            partitions[key] = partition

    specs: list[TargetSpec] = []
    for spec in registry.specs:
        if spec.metadata.get(_SOI_STATE_AGI_BAND_REBASE_FLAG) != "true":
            specs.append(spec)
            continue
        key = _state_agi_band_key(spec.metadata)
        if key not in partitions or key not in controls:
            continue
        partition = partitions[key]
        control = controls[key]
        source_period = spec.metadata.get("source_period", "")
        share = spec.value / partition
        factor = control.value / partition
        specs.append(
            replace(
                spec,
                value=spec.value * factor,
                metadata={
                    **dict(spec.metadata),
                    "uprating_index": f"state_total_{key[1]}",
                    "uprating_from_period": source_period,
                    # Lands at the CONTROL's period; target aging completes
                    # the remaining links with the state total (#488).
                    "uprating_to_period": control.source_period,
                    "uprating_index_source_period": control.source_period,
                    "uprating_index_source_record_id": control.source_record_id,
                    "uprating_factor": _format_float(factor),
                    "state_agi_band_share": _format_float(share),
                    "stale_distribution_rebased_to_active_total": "true",
                },
            )
        )
    return TargetRegistry(specs, country=registry.country)


def _state_agi_band_key(metadata: Mapping[str, str]) -> tuple[str, str]:
    """(state FIPS, measure) of a flagged band reference or spec."""
    return (
        metadata.get("state_fips", ""),
        metadata.get("source_measure_id", ""),
    )


def _state_agi_band_vintage(metadata: Mapping[str, str]) -> tuple[str, str]:
    """(source period, period-free record set) of a compiled band spec."""
    return (
        metadata.get("source_period", ""),
        _normalized_record_set_id(metadata.get("ledger_layout_record_set_id", "")),
    )


def _state_agi_band_vintage_from_fact(fact: object) -> tuple[str, str]:
    """(source period, period-free record set) of a band fact."""
    return (
        str(_period_value(fact)),
        _normalized_record_set_id(_str_at(fact, "layout", "record_set_id")),
    )


def _with_one_state_agi_band_vintage(
    selected: tuple[tuple[str, LedgerTargetReference], ...],
    facts: tuple[object, ...],
    band_vintages: Mapping[str, tuple[str, str]],
) -> tuple[tuple[str, LedgerTargetReference], ...]:
    """Keep each state's AGI bands of one vintage: the newest that tiles (#940).

    Binding state bands keep their period in the selection key, so every
    eligible vintage (not after the target period) arrives here;
    ``band_vintages`` maps each band's source record id
    to its (period, record set). Per (state, measure) the newest vintage whose
    published partition tiles the AGI line is kept and every other vintage's
    rows are dropped: a collapsed ``500k_plus`` row from one year never binds
    beside another year's split ``500k_to_1m``/``1m_plus`` rows, and a newest
    vintage with a gap falls back to the last complete one. Choosing here,
    inside selection, means the exclusion vintage guard and the receipt audit
    only the band ids that can bind.
    """

    if not band_vintages:
        return selected
    band_rows = _soi_state_agi_band_rows(facts)
    vintages: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for source_record_id, reference in selected:
        if source_record_id in band_vintages:
            vintages.setdefault(_state_agi_band_key(reference.metadata), set()).add(
                band_vintages[source_record_id]
            )
    chosen = {
        key: _latest_complete_state_agi_band_vintage(key, kept, band_rows)
        for key, kept in vintages.items()
    }
    return tuple(
        (source_record_id, reference)
        for source_record_id, reference in selected
        if source_record_id not in band_vintages
        or chosen[_state_agi_band_key(reference.metadata)]
        == band_vintages[source_record_id]
    )


def _soi_state_agi_band_rows(
    facts: tuple[object, ...],
) -> dict[tuple[str, str, str, str], list[tuple[str, tuple[float, float, float]]]]:
    """Every published state HT2 AGI band of the binding measures.

    Keyed ``(state_fips, measure_id, period, period-free record set)``; each
    row is ``(source record id, (lower, upper, value))``, with ``value``
    ``None`` when it does not parse as a number. All bands count, those below
    the binding floor and negative AGI under $1 included. Rows are not
    validated here: a group is checked only when a binding band asks for its
    partition.
    """

    groups: dict[
        tuple[str, str, str, str], list[tuple[str, tuple[float, float, float | None]]]
    ] = {}
    for fact in facts:
        if _soi_state_agi_band_status(fact, _measure_id(fact)) is None:
            continue
        if _filing_status_label(_dimensions(fact).get("filing_status")) != "All":
            continue
        lower, upper = _agi_bounds(fact)
        key = (
            _state_fips(fact) or "",
            _measure_id(fact),
            str(_period_value(fact)),
            _normalized_record_set_id(_str_at(fact, "layout", "record_set_id")),
        )
        groups.setdefault(key, []).append(
            (
                _source_record_id(fact),
                (
                    _bound_from_metadata_value(lower),
                    _bound_from_metadata_value(upper),
                    _parsed_value_or_none(fact),
                ),
            )
        )
    return groups


def _state_agi_band_partition_total(
    key: tuple[str, str, str, str],
    rows: Iterable[tuple[str, tuple[float, float, float | None]]],
) -> float | None:
    """The sum of one group's bands if they tile the whole AGI line.

    A gap leaves the partition incomplete (``None``). A NaN bound, a value
    that is infinite, NaN or does not parse, overlapping bands, or one source
    record id with two different rows is a packaging error and raises; an
    identical re-emission of one id counts once. (A binding band's own fact is still subject to the compile's
    one-fact-per-record-id rule, which refuses any duplicate.)
    """

    state_fips, measure_id, period, record_set = key
    unique: dict[str, tuple[float, float, float]] = {}
    for source_record_id, row in rows:
        lower, upper, value = row
        if math.isnan(lower) or math.isnan(upper):
            raise ValueError(
                f"State AGI band {source_record_id} has a NaN bound: {row} "
                "(microcosm#940)."
            )
        if value is None or not math.isfinite(value):
            raise ValueError(
                f"State AGI band {source_record_id} has a value that is not a "
                f"finite number: {row} (microcosm#940)."
            )
        if unique.get(source_record_id, row) != row:
            raise ValueError(
                f"State AGI band {source_record_id} appears twice with different "
                f"bounds or values: {unique[source_record_id]} and {row} "
                "(microcosm#940)."
            )
        unique[source_record_id] = row
    cursor = -float("inf")
    complete = True
    for lower, upper, _ in sorted(unique.values()):
        if lower < cursor or upper <= lower:
            raise ValueError(
                f"Overlapping state AGI bands in {record_set} ({period}) "
                f"for state {state_fips} {measure_id}: a band starting at "
                f"{_format_bound(lower)} overlaps the one ending at "
                f"{_format_bound(cursor)}. One vintage's bands must tile the "
                "AGI line (microcosm#940)."
            )
        if lower > cursor:
            complete = False
        cursor = upper
    if not complete or cursor != float("inf"):
        return None
    return sum(value for _, _, value in unique.values())


def _latest_complete_state_agi_band_vintage(
    key: tuple[str, str],
    vintages: set[tuple[str, str]],
    band_rows: Mapping[
        tuple[str, str, str, str], list[tuple[str, tuple[float, float, float | None]]]
    ],
) -> tuple[str, str] | None:
    """The newest vintage of a state's bands with a complete, nonzero partition.

    Vintages are examined newest first and the search stops at the first
    complete one, so an older malformed vintage that could never bind cannot
    stop the compile. Two record sets of one period that both tile the line
    are ambiguous and raise.
    """

    by_period: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for vintage in vintages:
        by_period.setdefault(_period_key_from_value(vintage[0])[:2], []).append(vintage)
    for period_key in sorted(by_period, reverse=True):
        complete = [
            vintage
            for vintage in sorted(by_period[period_key])
            if _state_agi_band_partition_total(
                (*key, *vintage), band_rows.get((*key, *vintage), ())
            )
        ]
        if len(complete) > 1:
            raise ValueError(
                f"State {key[0]} {key[1]} has complete AGI band partitions in "
                f"more than one record set for one period: {complete} "
                "(microcosm#940)."
            )
        if complete:
            return complete[0]
    return None


def _soi_state_agi_band_controls(
    registry: TargetRegistry,
) -> dict[tuple[str, str], _SoiTotalControl]:
    """The bound HT2 ``state_broad`` all-returns total per (state, measure).

    Read from the registry, not the facts: the control is the row latest-
    vintage selection kept and the exclusions let through, so the bands are
    shares of the very total that calibrates beside them. Two such rows for
    one state and measure are ambiguous and raise.
    """

    controls: dict[tuple[str, str], _SoiTotalControl] = {}
    for spec in registry.specs:
        if spec.family != "irs_soi":
            continue
        metadata = spec.metadata
        measure_id = metadata.get("source_measure_id", "")
        if measure_id not in _SOI_STATE_AGI_BAND_MEASURES:
            continue
        if not _normalized_record_set_id(
            metadata.get("ledger_layout_record_set_id", "")
        ).startswith(_SOI_STATE_AGI_BAND_CONTROL_RECORD_SET_PREFIX):
            continue
        state_fips = metadata.get("state_fips", "")
        if (
            not state_fips
            or metadata.get("congressional_district_geoid")
            or metadata.get("ledger_geography_level") != "state"
        ):
            continue
        if _bounds_from_metadata(spec) != (-float("inf"), float("inf")):
            continue
        if metadata.get("filing_status") != "All":
            continue
        if metadata.get("soi_return_universe", "all_returns") != "all_returns":
            continue
        # The period that the value is at: a state total that took the
        # level of a newer national control sits at that control's period.
        source_period = (
            metadata.get("uprating_to_period") if "uprating_factor" in metadata else ""
        ) or metadata.get("source_period", "")
        candidate = _SoiTotalControl(
            value=spec.value,
            source_period=source_period,
            source_record_id=metadata.get("ledger_source_record_id", spec.name),
            period_key=_period_key_from_value(source_period),
        )
        key = (state_fips, measure_id)
        if key in controls:
            raise ValueError(
                f"Two state totals bind for state {state_fips} {measure_id}: "
                f"{controls[key].source_record_id} and {candidate.source_record_id}; "
                "a state's AGI bands need one control (microcosm#940)."
            )
        controls[key] = candidate
    return controls


@dataclass(frozen=True)
class _EitcActiveTotal:
    value: float
    source_period: str
    source_record_id: str
    period_key: tuple[int, int, str]


@dataclass(frozen=True)
class _EitcAgiTotal:
    value: float
    source_periods: tuple[str, ...]
    source_record_ids: tuple[str, ...]
    period_key: tuple[int, int, str]
    lower: float
    upper: float


def _eitc_active_totals(registry: TargetRegistry) -> dict[str, _EitcActiveTotal]:
    totals: dict[str, _EitcActiveTotal] = {}
    for spec in registry.specs:
        kind = _eitc_total_kind(spec)
        if kind is None:
            continue
        if spec.metadata.get("target_role") not in _eitc_total_roles(kind):
            continue
        source_period = spec.metadata.get("source_period", "")
        candidate = _EitcActiveTotal(
            value=spec.value,
            source_period=source_period,
            source_record_id=spec.metadata.get("ledger_source_record_id", spec.name),
            period_key=_period_key_from_value(source_period),
        )
        current = totals.get(kind)
        if current is None or _prefer_candidate(
            candidate.period_key,
            current.period_key,
            target_period_key=_period_key_from_value(spec.period),
        ):
            totals[kind] = candidate
    return totals


def _eitc_active_agi_totals(
    registry: TargetRegistry,
) -> dict[str, tuple[_EitcAgiTotal, ...]]:
    latest: dict[tuple[str, float, float], _EitcAgiTotal] = {}
    for spec in registry.specs:
        kind = _eitc_total_kind(spec)
        if kind is None or not _is_eitc_agi_total_spec(spec):
            continue
        lower, upper = _bounds_from_metadata(spec)
        candidate = _EitcAgiTotal(
            value=spec.value,
            source_periods=(spec.metadata.get("source_period", ""),),
            source_record_ids=(
                spec.metadata.get("ledger_source_record_id", spec.name),
            ),
            period_key=_period_key_from_value(spec.metadata.get("source_period", "")),
            lower=lower,
            upper=upper,
        )
        key = (kind, lower, upper)
        current = latest.get(key)
        if current is None or _prefer_candidate(
            candidate.period_key,
            current.period_key,
            target_period_key=_period_key_from_value(spec.period),
        ):
            latest[key] = candidate

    by_kind: dict[str, list[_EitcAgiTotal]] = {}
    for (kind, _, _), total in latest.items():
        by_kind.setdefault(kind, []).append(total)
    return {
        kind: tuple(sorted(totals, key=lambda item: (item.lower, item.upper)))
        for kind, totals in by_kind.items()
    }


def _eitc_source_decomposition_totals(
    registry: TargetRegistry,
) -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], float] = {}
    for spec in registry.specs:
        if not _is_eitc_decomposition_spec(spec):
            continue
        if spec.metadata.get("agi_lower_bound") != "-inf":
            continue
        if spec.metadata.get("agi_upper_bound") != "inf":
            continue
        kind = _eitc_total_kind(spec)
        if kind is None:
            continue
        source_period = spec.metadata.get("source_period", "")
        key = (kind, source_period)
        totals[key] = totals.get(key, 0.0) + spec.value
    return totals


def _eitc_source_total_fallbacks(
    registry: TargetRegistry,
) -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], float] = {}
    for spec in registry.specs:
        kind = _eitc_total_kind(spec)
        if kind is None:
            continue
        if spec.metadata.get("target_role") not in _eitc_total_roles(kind):
            continue
        source_period = spec.metadata.get("source_period", "")
        totals[(kind, source_period)] = spec.value
    return totals


def _eitc_source_decomposition_total_for_bounds(
    registry: TargetRegistry,
    *,
    kind: str | None,
    source_period: str,
    lower: float,
    upper: float,
) -> float | None:
    """Source-period Table 2.5 EITC inside ``[lower, upper)``, all child splits.

    Each child split's record set nests its AGI bins under its all-AGI total
    row, so summing every contained row would count a split twice once the
    interval holds both. Count only each split's outermost contained rows.
    """

    rows_by_split: dict[str, list[tuple[float, float, float]]] = {}
    for spec in registry.specs:
        if not _is_eitc_decomposition_spec(spec):
            continue
        if _eitc_total_kind(spec) != kind:
            continue
        if spec.metadata.get("source_period", "") != source_period:
            continue
        spec_lower, spec_upper = _bounds_from_metadata(spec)
        if _contains_bounds(lower, upper, spec_lower, spec_upper):
            rows_by_split.setdefault(
                spec.metadata.get("ledger_layout_record_set_id", ""), []
            ).append((spec_lower, spec_upper, spec.value))
    if not rows_by_split:
        return None
    return sum(
        _outermost_rows_total(record_set_id, rows)
        for record_set_id, rows in rows_by_split.items()
    )


def _outermost_rows_total(
    record_set_id: str,
    rows: list[tuple[float, float, float]],
) -> float:
    outermost = sorted(
        row
        for index, row in enumerate(rows)
        if not any(
            other_index != index
            and (other[0], other[1]) != (row[0], row[1])
            and _contains_bounds(other[0], other[1], row[0], row[1])
            for other_index, other in enumerate(rows)
        )
    )
    for previous, current in zip(outermost, outermost[1:], strict=False):
        if current[0] < previous[1]:
            raise ValueError(
                f"EITC decomposition {record_set_id!r} has overlapping AGI rows "
                f"[{_format_bound(previous[0])}, {_format_bound(previous[1])}) and "
                f"[{_format_bound(current[0])}, {_format_bound(current[1])}); "
                "its rows must nest or be disjoint."
            )
    if outermost == [(-math.inf, math.inf, 0.0)] and any(
        value > 0 for _, _, value in rows
    ):
        raise ValueError(
            f"EITC decomposition {record_set_id!r} has a zero all-AGI total "
            "over positive AGI bins."
        )
    return sum(value for _, _, value in outermost)


def _eitc_agi_uprating_metadata(
    spec: TargetSpec,
    *,
    kind: str | None,
    group: _EitcAgiTotal,
    factor: float,
) -> dict[str, str]:
    """A Table 2.5 row's metadata once it is uprated on its AGI group."""

    metadata = {
        **dict(spec.metadata),
        "uprating_index": _eitc_agi_uprating_index(kind),
        "uprating_from_period": spec.metadata.get("source_period", ""),
        "uprating_to_period": str(spec.period),
        "uprating_index_source_period": ",".join(group.source_periods),
        "uprating_agi_lower_bound": _format_bound(group.lower),
        "uprating_agi_upper_bound": _format_bound(group.upper),
        "uprating_factor": _format_float(factor),
    }
    if len(group.source_record_ids) == 1:
        metadata["uprating_index_source_record_id"] = group.source_record_ids[0]
    else:
        metadata["uprating_index_source_record_ids"] = ",".join(group.source_record_ids)
    return metadata


#: ``uprating_reconciliation`` of the Table 2.5 rows :func:`_rake_eitc_child_splits`
#: reconciled: the bins it raked and the total rows it raked them to.
_EITC_CHILD_SPLIT_RAKE = "two_margin_rake"
#: Largest relative miss of an AGI group's raked bins from its active EITC.
_EITC_RAKE_TOLERANCE = 1e-12
_EITC_RAKE_MAX_NEWTON_STEPS = 500
#: Levenberg-Marquardt damping of the Newton system's diagonal, tried in turn.
_EITC_RAKE_DAMPING = (0.0, 1e-10, 1e-6, 1e-3, 1.0, 1e3)
_EITC_RAKE_POLISH_SWEEPS = 100
#: The exact feasibility check enumerates the 2**n subsets of one side, so
#: the rake refuses a decomposition with more than this many child splits and
#: more than this many AGI groups.
_EITC_RAKE_MAX_CHECKED_SIDE = 16


class _EitcRow(NamedTuple):
    """One Table 2.5 row of a child split: its spec index and AGI bounds."""

    index: int
    lower: float
    upper: float


@dataclass(frozen=True)
class _EitcRakePlan:
    """One decomposition's rake: child splits are rows, AGI groups columns.

    ``leaves`` holds each bin's spec index, split and group; ``sums`` each
    subtotal row's spec index and the bins it holds; ``totals`` each split's
    all-AGI total row.
    """

    splits: tuple[str, ...]
    groups: tuple[_EitcAgiTotal, ...]
    leaves: tuple[tuple[int, int, int], ...]
    sums: tuple[tuple[int, tuple[int, ...]], ...]
    totals: tuple[int, ...]


def _rake_eitc_child_splits(
    specs: list[TargetSpec],
    *,
    sources: Mapping[tuple[str, str], TargetSpec],
    target_agi_totals: Mapping[str, tuple[_EitcAgiTotal, ...]],
) -> list[TargetSpec]:
    """Make each EITC child split's total row equal the sum of its AGI bins.

    After the per-row uprating, a split's total row keeps the all-AGI child
    split while each bin keeps its AGI group's. Where the groups grow at
    different rates the two disagree, by up to 16% per split on the pinned
    TY2024 feed, and calibration would see both. This rakes each
    decomposition's child x AGI-group matrix of source bins to the uprated
    total rows and the active AGI groups (:func:`_rake_two_margins`), so that:

    * each split's bins sum to its total row, which keeps its uprated value;
    * each AGI group's bins, over all splits, sum to the group's active EITC;
    * every bin of one split in one group takes one factor, so the source
      shape inside each (split, group) cell is kept.

    Keeping the all-AGI child split is the better-supported of the two
    levels. In a backtest on published Table 2.5, TY2013-2023
    (``experiments/eitc-child-split-rake-20261012/``), it predicted the next
    year's split totals with 40-70% of the error of keeping each AGI group's
    child split, which under-predicted childless EITC in every year pair
    without a structural change to the credit.

    A decomposition is raked when every split has one all-AGI total row and
    bins that tile AGI, and the active AGI bins tile AGI. Its groups are the
    finest unions of active bins that keep every bin inside one group, so
    a published row that straddles two active bins (a misplaced cell bound
    as one row) joins them. Any other decomposition keeps its per-row
    factors: one uprated on the all-returns total gives every row one
    factor, so its levels already agree, and a partial one has no total row
    to reconcile to. A group with no EITC in either year takes a zero
    factor. A group with active EITC but no source EITC in any split cannot
    be raked, and neither can a published zero row over positive bins; both
    are refused.
    """

    decompositions: dict[tuple[str, str, str], list[int]] = {}
    for index, spec in enumerate(specs):
        if not _is_eitc_decomposition_spec(spec):
            continue
        if spec.metadata.get("requires_total_eitc_uprating") != "true":
            continue
        kind = _eitc_total_kind(spec)
        if kind is None:
            continue
        key = (kind, spec.metadata.get("source_period", ""), str(spec.period))
        decompositions.setdefault(key, []).append(index)

    raked = list(specs)
    for (kind, source_period, period), indices in sorted(decompositions.items()):
        plan = _eitc_rake_plan(specs, indices, target_agi_totals.get(kind, ()))
        if plan is None:
            continue
        label = f"EITC decomposition ({kind}, TY{source_period} -> {period})"
        seed = [[0.0] * len(plan.groups) for _ in plan.splits]
        for index, split, group in plan.leaves:
            spec = specs[index]
            seed[split][group] += sources[(spec.name, str(spec.period))].value
        row_factors, column_factors = _rake_two_margins(
            seed,
            [specs[index].value for index in plan.totals],
            [group.value for group in plan.groups],
            label=label,
        )
        agi_index = _eitc_agi_uprating_index(kind)
        for index, split, group in plan.leaves:
            spec = specs[index]
            source = sources[(spec.name, str(spec.period))]
            factor = row_factors[split] * column_factors[group]
            # The group's own factor, active over source EITC. Where the
            # per-row uprating used this same group, take the factor it
            # recorded (its source sum counts the outermost published rows,
            # which can differ from the bins by rounding); a group with no
            # EITC in either year takes zero.
            agi_group = plan.groups[group]
            group_source = sum(row[group] for row in seed)
            if spec.metadata.get("uprating_index") == agi_index and (
                spec.metadata.get("uprating_agi_lower_bound"),
                spec.metadata.get("uprating_agi_upper_bound"),
            ) == (_format_bound(agi_group.lower), _format_bound(agi_group.upper)):
                group_factor_text = spec.metadata["uprating_factor"]
            else:
                group_factor_text = _format_float(
                    agi_group.value / group_source if group_source else 0.0
                )
            group_factor = float(group_factor_text)
            metadata = _eitc_agi_uprating_metadata(
                source, kind=kind, group=plan.groups[group], factor=factor
            )
            metadata["uprating_agi_group_factor"] = group_factor_text
            metadata["uprating_child_split_adjustment"] = _format_float(
                factor / group_factor if group_factor else 1.0
            )
            metadata["uprating_reconciliation"] = _EITC_CHILD_SPLIT_RAKE
            raked[index] = replace(spec, value=source.value * factor, metadata=metadata)
        for index in plan.totals:
            # A rake margin: it keeps its value and all-AGI factor.
            spec = specs[index]
            raked[index] = replace(
                spec,
                metadata={
                    **dict(spec.metadata),
                    "uprating_reconciliation": _EITC_CHILD_SPLIT_RAKE,
                },
            )
        for index, held in plan.sums:
            spec = specs[index]
            source = sources[(spec.name, str(spec.period))]
            if not source.value and any(
                sources[(specs[leaf].name, str(specs[leaf].period))].value
                for leaf in held
            ):
                raise ValueError(
                    f"{label}: the published row {spec.name} is zero, but bins "
                    "inside it are not; no factor for it would be true."
                )
            value = sum(raked[leaf].value for leaf in held)
            metadata = {
                **dict(spec.metadata),
                "uprating_reconciliation": _EITC_CHILD_SPLIT_RAKE,
            }
            if source.value:
                metadata["uprating_factor"] = _format_float(value / source.value)
            raked[index] = replace(spec, value=value, metadata=metadata)
    return raked


def _eitc_rake_plan(
    specs: list[TargetSpec],
    indices: list[int],
    active_agi_totals: tuple[_EitcAgiTotal, ...],
) -> _EitcRakePlan | None:
    """The rake of one decomposition, or ``None`` when it has nothing to
    reconcile (see :func:`_rake_eitc_child_splits`)."""

    rows_by_split: dict[str, list[_EitcRow]] = {}
    for index in indices:
        lower, upper = _bounds_from_metadata(specs[index])
        rows_by_split.setdefault(
            specs[index].metadata.get("ledger_layout_record_set_id", ""), []
        ).append(_EitcRow(index, lower, upper))

    splits = tuple(sorted(rows_by_split))
    split_leaves: dict[int, list[_EitcRow]] = {}
    sums: list[tuple[int, tuple[int, ...]]] = []
    totals: list[int] = []
    for split, record_set_id in enumerate(splits):
        rows = rows_by_split[record_set_id]
        whole = [row for row in rows if (row.lower, row.upper) == (-math.inf, math.inf)]
        if len(whole) != 1:
            return None
        total = whole[0]
        # Without an all-AGI group the total row took the all-returns factor.
        if _eitc_agi_uprating_group(specs[total.index], active_agi_totals) is None:
            return None
        totals.append(total.index)
        own = sorted(
            (
                row
                for row in rows
                if not any(_strictly_contains(row, other) for other in rows)
            ),
            key=lambda row: (row.lower, row.upper),
        )
        if not _tiles(own, -math.inf, math.inf):
            return None
        split_leaves[split] = own
        leaf_indices = {leaf.index for leaf in own}
        for row in rows:
            if row.index in leaf_indices or row.index == total.index:
                continue
            held = [
                leaf
                for leaf in own
                if _contains_bounds(row.lower, row.upper, leaf.lower, leaf.upper)
            ]
            if not _tiles(held, row.lower, row.upper):
                return None
            sums.append((row.index, tuple(leaf.index for leaf in held)))

    # The rake's AGI groups: the finest unions of the active bins that keep
    # every bin of every split inside one group. A bin that straddles two
    # active bins (a misplaced cell bound as one row, say) joins them.
    source_period_key = _period_key_from_value(
        specs[indices[0]].metadata.get("source_period", "")
    )
    active = sorted(
        (
            total
            for total in active_agi_totals
            if _period_not_before(total.period_key, source_period_key)
        ),
        key=lambda total: (total.lower, total.upper),
    )
    if any(
        previous.upper > current.lower
        for previous, current in zip(active, active[1:], strict=False)
    ):
        return None
    parent = list(range(len(active)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    leaf_bins: dict[int, list[int]] = {}
    for own in split_leaves.values():
        for leaf in own:
            touched = [
                k
                for k, bin_ in enumerate(active)
                if bin_.lower < leaf.upper and leaf.lower < bin_.upper
            ]
            if (
                not touched
                or active[touched[0]].lower > leaf.lower
                or active[touched[-1]].upper < leaf.upper
                or any(
                    active[a].upper != active[b].lower
                    for a, b in zip(touched, touched[1:], strict=False)
                )
            ):
                return None
            for k in touched[1:]:
                parent[root(k)] = root(touched[0])
            leaf_bins[leaf.index] = touched
    members: dict[int, list[int]] = {}
    for k in range(len(active)):
        members.setdefault(root(k), []).append(k)

    def block_lower(block: list[int]) -> float:
        return active[block[0]].lower

    blocks = sorted(members.values(), key=block_lower)
    groups = [
        _merge_eitc_agi_totals(
            [active[k] for k in block],
            lower=active[block[0]].lower,
            upper=active[block[-1]].upper,
        )
        for block in blocks
    ]
    group_of_bin = {k: g for g, block in enumerate(blocks) for k in block}
    leaves = [
        (leaf.index, split, group_of_bin[leaf_bins[leaf.index][0]])
        for split, own in split_leaves.items()
        for leaf in own
    ]
    return _EitcRakePlan(
        splits=splits,
        groups=tuple(groups),
        leaves=tuple(leaves),
        sums=tuple(sums),
        totals=tuple(totals),
    )


def _strictly_contains(outer: _EitcRow, inner: _EitcRow) -> bool:
    return (outer.lower, outer.upper) != (inner.lower, inner.upper) and (
        _contains_bounds(outer.lower, outer.upper, inner.lower, inner.upper)
    )


def _tiles(rows: list[_EitcRow], lower: float, upper: float) -> bool:
    """Whether rows sorted by bounds tile ``[lower, upper)``."""

    cursor = lower
    for row in rows:
        if row.lower != cursor:
            return False
        cursor = row.upper
    return cursor == upper


def _rake_two_margins(
    seed: list[list[float]],
    row_totals: list[float],
    column_totals: list[float],
    *,
    label: str,
) -> tuple[list[float], list[float]]:
    """Scale a nonnegative matrix to two margins: the iterative proportional
    fitting (IPF) solution.

    Returns row factors ``r`` and column factors ``s`` such that
    ``r[i] * s[j] * seed[i][j]`` sums to ``row_totals[i]`` across each row
    and to ``column_totals[j]`` down each column. With positive factors that
    scaling is unique, keeps every cross-product ratio of the seed and is the
    limit of IPF. IPF can take many thousands of sweeps on an ill-conditioned
    seed, so the scaling is found by damped Newton steps on its convex dual,
    min sum(x[i][j] * exp(u[i] + v[j])) - row_totals . u - column_totals . v.
    It returns only positive, finite factors for the positive margins, and
    only when the cells ``seed[i][j] * (r[i] * s[j])``, computed as the
    caller computes them, meet every row and column to
    :data:`_EITC_RAKE_TOLERANCE`. A zero margin gives its row or column a zero
    factor.

    Raises ``ValueError`` on non-finite or negative input, margins whose
    total exceeds float range or that disagree in total, and when no positive
    scaling exists (Menon 1968; Brualdi 1968): a positive margin whose row or
    column has no positive cell, or a set of rows whose totals exceed what the
    columns their cells reach can take, or exactly fill columns that other
    rows also reach. It also raises its "did not converge" error when it
    cannot meet both margins although a positive scaling exists. That happens
    when the cells and margins span more than float range (some 300 orders of
    magnitude), and it can happen within about 1e-9 of the total of the
    feasibility boundary, where the factors can span 20 orders of magnitude
    or more (microcosm#1235 review round 5).
    """

    if not all(
        math.isfinite(value)
        for value in itertools.chain(*seed, row_totals, column_totals)
    ):
        raise ValueError(f"{label}: cannot rake non-finite EITC.")
    if not (math.isfinite(sum(row_totals)) and math.isfinite(sum(column_totals))):
        raise ValueError(f"{label}: cannot rake EITC whose total exceeds float range.")
    if any(value < 0 for row in seed for value in row) or any(
        value < 0 for value in (*row_totals, *column_totals)
    ):
        raise ValueError(f"{label}: cannot rake negative EITC.")
    grand_total = sum(column_totals)
    if abs(sum(row_totals) - grand_total) > 1e-9 * max(abs(grand_total), 1.0):
        raise ValueError(
            f"{label}: the total rows sum to {sum(row_totals)!r} but the active "
            f"AGI groups to {grand_total!r}; the rake needs one total."
        )
    row_factors = [0.0] * len(seed)
    column_factors = [0.0] * len(column_totals)
    rows = [i for i, total in enumerate(row_totals) if total > 0]
    columns = [j for j, total in enumerate(column_totals) if total > 0]
    for j in columns:
        if not any(seed[i][j] > 0 for i in rows):
            raise ValueError(
                f"{label}: an AGI group with active EITC {column_totals[j]!r} has "
                "no source EITC to scale."
            )
    reach = {i: frozenset(j for j in columns if seed[i][j] > 0) for i in rows}
    for i in rows:
        if not reach[i]:
            raise ValueError(
                f"{label}: a child split with total {row_totals[i]!r} has no EITC "
                "in any AGI group with active EITC."
            )
    if not rows:
        return row_factors, column_factors
    _require_scalable(reach, row_totals, column_totals, label=label)

    # Work in log shares, so that no positive cell underflows to zero or
    # overflows when summed.
    log_seed = {(i, j): math.log(seed[i][j]) for i in rows for j in reach[i]}
    log_total = _log_sum_exp(log_seed.values())
    log_cells = {cell: value - log_total for cell, value in log_seed.items()}
    row_share = {i: row_totals[i] / grand_total for i in rows}
    column_share = {j: column_totals[j] / grand_total for j in columns}
    # Each connected block of the support has one free scale; pin the dual
    # of each block's largest column to zero, which keeps the Newton system
    # well conditioned when a block also has very small columns.
    pinned = _largest_column_of_each_block(rows, reach, column_totals)
    free = [("row", i) for i in rows] + [
        ("column", j) for j in columns if j not in pinned
    ]
    position = {variable: k for k, variable in enumerate(free)}
    # From the totals, not the shares: a share can underflow to zero.
    log_grand_total = math.log(grand_total)
    u = {
        i: math.log(row_totals[i])
        - log_grand_total
        - _log_sum_exp(log_cells[(i, j)] for j in reach[i])
        for i in rows
    }
    v = dict.fromkeys(columns, 0.0)

    def fitted(
        u: dict[int, float], v: dict[int, float]
    ) -> dict[tuple[int, int], float] | None:
        try:
            return {
                (i, j): math.exp(log_cell + u[i] + v[j])
                for (i, j), log_cell in log_cells.items()
            }
        except OverflowError:
            return None

    def objective(u: dict[int, float], v: dict[int, float]) -> float:
        fit = fitted(u, v)
        if fit is None:
            return math.inf
        return (
            sum(fit.values())
            - sum(row_share[i] * u[i] for i in rows)
            - sum(column_share[j] * v[j] for j in columns)
        )

    row_peaks = {i: max(seed[i][j] for j in reach[i]) for i in rows}

    def fit_row(i: int) -> float | None:
        """The factor that makes row i hold, summing in units of its largest
        cell so that huge cells cannot overflow; None if it cannot."""

        base = sum(seed[i][j] / row_peaks[i] * column_factors[j] for j in reach[i])
        if not 0 < base < math.inf:
            return None
        scale = row_totals[i] / row_peaks[i]
        if 0 < scale < math.inf:
            return scale / base
        # Divide by the normalized sum first when the intermediate ratio
        # overflows or underflows, even though the final factor may fit.
        return row_totals[i] / base / row_peaks[i]

    def column_miss() -> float:
        return max(
            abs(
                column_factors[j]
                * sum(row_factors[i] * seed[i][j] for i in rows if j in reach[i])
                / column_totals[j]
                - 1
            )
            for j in columns
        )

    def solved() -> bool:
        """Every factor positive and finite, and every row and column within
        tolerance with the cells computed as the caller computes them:
        ``seed[i][j] * (r[i] * s[j])``. Rows are fitted exactly, but a
        subnormal factor or an overflowing product can still miss them."""

        if not (
            all(0 < row_factors[i] < math.inf for i in rows)
            and all(0 < column_factors[j] < math.inf for j in columns)
        ):
            return False
        row_sums = dict.fromkeys(rows, 0.0)
        column_sums = dict.fromkeys(columns, 0.0)
        for i in rows:
            for j in reach[i]:
                cell = seed[i][j] * (row_factors[i] * column_factors[j])
                row_sums[i] += cell
                column_sums[j] += cell
        return all(
            abs(row_sums[i] / row_totals[i] - 1) <= _EITC_RAKE_TOLERANCE for i in rows
        ) and all(
            abs(column_sums[j] / column_totals[j] - 1) <= _EITC_RAKE_TOLERANCE
            for j in columns
        )

    def margin_miss(u: dict[int, float], v: dict[int, float]) -> float:
        fit = fitted(u, v)
        if fit is None:
            return math.inf
        row_sums = dict.fromkeys(rows, 0.0)
        column_sums = dict.fromkeys(columns, 0.0)
        for (i, j), value in fit.items():
            row_sums[i] += value
            column_sums[j] += value
        return max(
            *(_relative_miss(row_sums[i], row_share[i]) for i in rows),
            *(_relative_miss(column_sums[j], column_share[j]) for j in columns),
        )

    for _ in range(_EITC_RAKE_MAX_NEWTON_STEPS):
        fit = fitted(u, v)
        row_sums = dict.fromkeys(rows, 0.0)
        column_sums = dict.fromkeys(columns, 0.0)
        for (i, j), value in fit.items():
            row_sums[i] += value
            column_sums[j] += value
        # Take the columns from the duals, scale the rows to hold exactly
        # against the seed itself, then check the columns.
        try:
            for j in columns:
                column_factors[j] = math.exp(v[j])
        except OverflowError:
            break
        fitted_rows = {i: fit_row(i) for i in rows}
        if None in fitted_rows.values():
            break
        for i, factor in fitted_rows.items():
            row_factors[i] = factor
        worst = column_miss()
        if solved():
            return row_factors, column_factors
        if worst <= 1e-8:
            # Close to the solution: a few exact proportional-fitting sweeps
            # on the factors themselves clear the rounding the duals carry.
            for _ in range(_EITC_RAKE_POLISH_SWEEPS):
                reached = {
                    j: sum(row_factors[i] * seed[i][j] for i in rows if j in reach[i])
                    for j in columns
                }
                if not all(0 < value < math.inf for value in reached.values()):
                    break
                for j in columns:
                    column_factors[j] = column_totals[j] / reached[j]
                fitted_rows = {i: fit_row(i) for i in rows}
                if None in fitted_rows.values():
                    break
                for i, factor in fitted_rows.items():
                    row_factors[i] = factor
                if solved():
                    return row_factors, column_factors

        gradient = [0.0] * len(free)
        hessian = [[0.0] * len(free) for _ in free]
        for i in rows:
            k = position[("row", i)]
            gradient[k] = row_sums[i] - row_share[i]
            hessian[k][k] = row_sums[i]
        for j in columns:
            if j in pinned:
                continue
            k = position[("column", j)]
            gradient[k] = column_sums[j] - column_share[j]
            hessian[k][k] = column_sums[j]
        for (i, j), value in fit.items():
            if j in pinned:
                continue
            a, b = position[("row", i)], position[("column", j)]
            hessian[a][b] = hessian[b][a] = value
        current = objective(u, v)
        current_miss = margin_miss(u, v)
        moved = None
        # Newton's step, then ever more damped ones (Levenberg-Marquardt)
        # when rounding makes the system singular or the step overshoots.
        for damping in _EITC_RAKE_DAMPING:
            damped = [
                [
                    value * (1 + damping) if a == b else value
                    for b, value in enumerate(row)
                ]
                for a, row in enumerate(hessian)
            ]
            step = _solve_linear_system(damped, [-g for g in gradient])
            if step is None:
                continue
            slope = sum(g * d for g, d in zip(gradient, step, strict=True))
            length = 1.0
            while length > 1e-12:
                trial_u = {i: u[i] + length * step[position[("row", i)]] for i in rows}
                trial_v = {
                    j: v[j]
                    if j in pinned
                    else v[j] + length * step[position[("column", j)]]
                    for j in columns
                }
                trial = objective(trial_u, trial_v)
                # Armijo on the dual; near the optimum its gains fall below
                # rounding, so also take a step that shrinks the worst
                # relative margin miss without raising the dual beyond rounding.
                if trial <= current + 1e-4 * length * slope or (
                    trial <= current + 1e-12 * max(abs(current), 1.0)
                    and margin_miss(trial_u, trial_v) < current_miss
                ):
                    moved = (trial_u, trial_v)
                    break
                length /= 2
            if moved is not None:
                break
        if moved is None:
            break
        u, v = moved
    raise ValueError(
        f"{label}: raking to the child-split totals and the active AGI groups did "
        f"not converge in {_EITC_RAKE_MAX_NEWTON_STEPS} Newton steps."
    )


def _relative_miss(value: float, target: float) -> float:
    """|value / target - 1|, or infinity when a positive margin's share
    underflowed to zero and the miss cannot be measured."""

    return abs(value / target - 1) if target > 0 else math.inf


def _log_sum_exp(values: Iterable[float]) -> float:
    """log(sum(exp(value))), without overflow or underflow."""

    values = list(values)
    peak = max(values)
    return peak + math.log(sum(math.exp(value - peak) for value in values))


def _require_scalable(
    reach: Mapping[int, frozenset[int]],
    row_totals: list[float],
    column_totals: list[float],
    *,
    label: str,
) -> None:
    """Refuse margins that no positive scaling of the seed can meet.

    A positive scaling exists exactly when, for every set ``I`` of rows and
    the set ``J`` of columns their positive cells reach, the rows' totals
    are at most the columns' totals, and equal only if no other row reaches
    ``J`` (Menon 1968; Brualdi 1968): equality forces those other rows'
    cells in ``J`` to zero. The condition is symmetric in rows and columns.
    It is checked over every subset of the child splits when there are at
    most :data:`_EITC_RAKE_MAX_CHECKED_SIDE` of them, else of the AGI groups
    when there are at most that many, and refused otherwise.

    It refuses only what is certain for the margins as given, summed exactly:
    totals beyond the room by more than rounding, or exactly equal to it.
    Margins within rounding of the boundary go to the solver, which reports
    if it cannot meet them.
    """

    column_reach: dict[int, frozenset[int]] = {}
    for i, columns in reach.items():
        for j in columns:
            column_reach[j] = column_reach.get(j, frozenset()) | {i}
    if len(reach) <= _EITC_RAKE_MAX_CHECKED_SIDE:
        _require_side_scalable(
            reach,
            row_totals,
            column_totals,
            label=label,
            side="child splits",
            other="the AGI groups their bins reach",
        )
    elif len(column_reach) <= _EITC_RAKE_MAX_CHECKED_SIDE:
        _require_side_scalable(
            column_reach,
            column_totals,
            row_totals,
            label=label,
            side="AGI groups",
            other="the child splits with bins in them",
        )
    else:
        raise ValueError(
            f"{label}: the rake checks feasibility for at most "
            f"{_EITC_RAKE_MAX_CHECKED_SIDE} child splits or AGI groups; this "
            f"decomposition has {len(reach)} and {len(column_reach)}."
        )


def _require_side_scalable(
    reach: Mapping[int, frozenset[int]],
    totals: list[float],
    other_totals: list[float],
    *,
    label: str,
    side: str,
    other: str,
) -> None:
    # Exact sums of the margins as given: a float sum can round strict
    # slack to an exact-looking fill.
    exact = {k: Fraction(value) for k, value in enumerate(totals)}
    other_exact = {k: Fraction(value) for k, value in enumerate(other_totals)}
    members = sorted(reach)
    tolerance = Fraction(1, 10**12) * sum(other_exact.values())
    for size in range(1, len(members)):
        for subset in itertools.combinations(members, size):
            reached = frozenset().union(*(reach[k] for k in subset))
            held = sum(exact[k] for k in subset)
            room = sum(other_exact[k] for k in reached)
            if held > room + tolerance or (
                held == room
                and any(reach[k] & reached for k in members if k not in subset)
            ):
                raise ValueError(
                    f"{label}: no scaling of the source bins meets both "
                    f"margins: {side} {list(subset)} total {_approximate(held)}, "
                    f"and {other} total {_approximate(room)}."
                )


def _approximate(value: Fraction) -> str:
    """An exact sum as the nearest float, for a message; one beyond float
    range says so instead of raising."""

    try:
        return repr(float(value))
    except OverflowError:
        return "beyond float range"


def _largest_column_of_each_block(
    rows: list[int],
    reach: Mapping[int, frozenset[int]],
    column_totals: list[float],
) -> frozenset[int]:
    """The largest-margin column of each connected block of the support."""

    unassigned = set(rows)
    pinned = set()
    while unassigned:
        frontier = [unassigned.pop()]
        columns: set[int] = set()
        while frontier:
            i = frontier.pop()
            new = reach[i] - columns
            columns |= new
            for other in list(unassigned):
                if reach[other] & new:
                    unassigned.discard(other)
                    frontier.append(other)
        pinned.add(max(sorted(columns), key=lambda j: column_totals[j]))
    return frozenset(pinned)


def _solve_linear_system(
    matrix: list[list[float]], rhs: list[float]
) -> list[float] | None:
    """Solve a symmetric positive-definite system by Gaussian elimination with
    partial pivoting, after scaling it to a unit diagonal (Jacobi); ``None``
    if singular."""

    n = len(rhs)
    if any(matrix[k][k] <= 0 for k in range(n)):
        return None
    root = [math.sqrt(matrix[k][k]) for k in range(n)]
    augmented = [
        [*(matrix[k][c] / (root[k] * root[c]) for c in range(n)), rhs[k] / root[k]]
        for k in range(n)
    ]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(augmented[r][col]))
        if abs(augmented[pivot][col]) < 1e-300:
            return None
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        for r in range(col + 1, n):
            ratio = augmented[r][col] / augmented[col][col]
            if ratio:
                for c in range(col, n + 1):
                    augmented[r][c] -= ratio * augmented[col][c]
    solution = [0.0] * n
    for r in range(n - 1, -1, -1):
        tail = sum(augmented[r][c] * solution[c] for c in range(r + 1, n))
        solution[r] = (augmented[r][n] - tail) / augmented[r][r]
    return [solution[k] / root[k] for k in range(n)]


def _eitc_agi_uprating_group(
    spec: TargetSpec,
    active_agi_totals: tuple[_EitcAgiTotal, ...],
) -> _EitcAgiTotal | None:
    if not active_agi_totals:
        return None
    source_period_key = _period_key_from_value(spec.metadata.get("source_period", ""))
    spec_lower, spec_upper = _bounds_from_metadata(spec)
    containing = [
        total
        for total in active_agi_totals
        if _period_not_before(total.period_key, source_period_key)
        and _contains_bounds(total.lower, total.upper, spec_lower, spec_upper)
    ]
    if containing:
        return min(containing, key=lambda total: total.upper - total.lower)

    contained = [
        total
        for total in active_agi_totals
        if _period_not_before(total.period_key, source_period_key)
        and _contains_bounds(spec_lower, spec_upper, total.lower, total.upper)
    ]
    if not _covers_interval(contained, lower=spec_lower, upper=spec_upper):
        return None
    return _merge_eitc_agi_totals(contained, lower=spec_lower, upper=spec_upper)


def _merge_eitc_agi_totals(
    totals: list[_EitcAgiTotal],
    *,
    lower: float,
    upper: float,
) -> _EitcAgiTotal:
    source_periods = tuple(
        dict.fromkeys(period for total in totals for period in total.source_periods)
    )
    source_record_ids = tuple(
        dict.fromkeys(
            source_record_id
            for total in totals
            for source_record_id in total.source_record_ids
        )
    )
    return _EitcAgiTotal(
        value=sum(total.value for total in totals),
        source_periods=source_periods,
        source_record_ids=source_record_ids,
        period_key=max(total.period_key for total in totals),
        lower=lower,
        upper=upper,
    )


def _is_eitc_agi_total_spec(spec: TargetSpec) -> bool:
    if _is_eitc_decomposition_spec(spec):
        return False
    if spec.metadata.get("ledger_filter_eitc_child_count"):
        return False
    if spec.metadata.get("filing_status") != "All":
        return False
    if spec.metadata.get("state_fips"):
        return False
    if spec.metadata.get("source_measure_id") not in (
        _SOI_EITC_TOTAL_AMOUNT_MEASURES | _SOI_EITC_TOTAL_RETURN_MEASURES
    ):
        return False
    lower, upper = _bounds_from_metadata(spec)
    return not (lower == -float("inf") and upper == float("inf"))


def _bounds_from_metadata(spec: TargetSpec) -> tuple[float, float]:
    return (
        _bound_from_metadata_value(spec.metadata.get("agi_lower_bound", "-inf")),
        _bound_from_metadata_value(spec.metadata.get("agi_upper_bound", "inf")),
    )


def _bound_from_metadata_value(value: str) -> float:
    if value == "-inf":
        return -float("inf")
    if value == "inf":
        return float("inf")
    return float(value)


def _contains_bounds(
    outer_lower: float,
    outer_upper: float,
    inner_lower: float,
    inner_upper: float,
) -> bool:
    return outer_lower <= inner_lower and inner_upper <= outer_upper


def _covers_interval(
    totals: list[_EitcAgiTotal],
    *,
    lower: float,
    upper: float,
) -> bool:
    if not totals:
        return False
    cursor = lower
    for total in sorted(totals, key=lambda item: (item.lower, item.upper)):
        if total.lower != cursor:
            return False
        cursor = total.upper
        if cursor == upper:
            return True
        if cursor > upper:
            return False
    return cursor == upper


def _period_not_before(
    candidate: tuple[int, int, str],
    minimum: tuple[int, int, str],
) -> bool:
    if not candidate[0] or not minimum[0]:
        return True
    return candidate[1] >= minimum[1]


def _format_bound(value: float) -> str:
    if value == -float("inf"):
        return "-inf"
    if value == float("inf"):
        return "inf"
    return _format_float(value)


def _is_eitc_decomposition_spec(spec: TargetSpec) -> bool:
    metadata = spec.metadata
    if metadata.get("source_measure_id") not in (
        _SOI_EITC_DECOMPOSITION_AMOUNT_MEASURES
        | _SOI_EITC_DECOMPOSITION_RETURN_MEASURES
    ):
        return False
    return ".table_2_5.eitc_by_agi_children." in metadata.get(
        "ledger_layout_record_set_id", ""
    )


def _eitc_total_kind(spec: TargetSpec) -> str | None:
    measure_id = spec.metadata.get("source_measure_id", "")
    if measure_id in (
        _SOI_EITC_DECOMPOSITION_AMOUNT_MEASURES | _SOI_EITC_TOTAL_AMOUNT_MEASURES
    ):
        return "amount"
    if measure_id in (
        _SOI_EITC_DECOMPOSITION_RETURN_MEASURES | _SOI_EITC_TOTAL_RETURN_MEASURES
    ):
        return "returns"
    return None


def _eitc_total_roles(kind: str) -> frozenset[str]:
    if kind == "amount":
        return frozenset({"eitc_total"})
    if kind == "returns":
        return frozenset({"eitc_returns_total"})
    return frozenset()


def _eitc_uprating_index(kind: str | None) -> str:
    if kind == "returns":
        return "total_eitc_returns"
    return "total_eitc_amount"


def _eitc_agi_uprating_index(kind: str | None) -> str:
    if kind == "returns":
        return "agi_eitc_returns"
    return "agi_eitc_amount"


def _format_float(value: float) -> str:
    return f"{value:.15g}"


def _dynamic_us_fiscal_target_references(
    facts: tuple[object, ...],
    *,
    target_period: int | str,
    restamps: Mapping[str, SourceVintageCorrection] | None = None,
    attainment_targets: bool = False,
) -> tuple[LedgerTargetReference, ...]:
    selected = _latest_dynamic_target_references(
        facts,
        target_period=target_period,
        restamps=restamps,
        attainment_targets=attainment_targets,
    )
    _check_exclusion_vintage_scope(source_record_id for source_record_id, _ in selected)
    return tuple(reference for _, reference in selected)


def _latest_dynamic_target_references(
    facts: Iterable[object],
    *,
    target_period: int | str,
    restamps: Mapping[str, SourceVintageCorrection] | None = None,
    attainment_targets: bool = False,
) -> tuple[tuple[str, LedgerTargetReference], ...]:
    """Select one fact per model target shape: the latest eligible period.

    Returns ``(source_record_id, reference)`` pairs so the exclusion vintage
    guard and receipt can see which fact won each key. State AGI bands are
    the one family selected by vintage rather than per key: every eligible
    vintage is a candidate, and :func:`_with_one_state_agi_band_vintage` keeps one per
    state and measure (microcosm#940).

    Selection compares stamped periods. With ``restamps`` (the compile's
    :func:`source_vintage_corrections`), it refuses a key where a restamped
    fact competes with a truthful fact dated after the restamp's data year:
    the stamp would pick the older data (microcosm#1030 review).

    The latest period decides between two facts of one key, and nothing else
    does. Facts of one key at its latest period that give one value are one
    fact, the one of the smallest id. Facts that give different values refuse
    (:class:`ConflictingLatestFactsError`): to keep the first one in feed
    order would drop a part of a quantity, or pick one of two levels, with no
    trace (review of microcosm#1791).

    Without ``attainment_targets`` it skips every ACS S1501 attainment fact
    before building its reference, so the binder's refusals of a malformed
    S1501 row reach only a build that opts in (microcosm#297).
    """

    facts = tuple(facts)
    if not attainment_targets:
        facts = tuple(
            fact for fact in facts if _s1501_state_attainment_record_set(fact) is None
        )
    # Eligibility is part of selection. A stale Historic Table 2
    # taxable-interest slice binds only as a share of its own family's
    # national total at its own period, and the rebase drops it without one
    # (_rebase_stale_soi_taxable_interest_distributions). Such a slice must
    # not displace an older vintage that binds: the TY2023 state AGI-band
    # package carries taxable interest, and no TY2023 national Historic
    # Table 2 row is in the scope (microcosm#1760).
    stale_interest_totals = _soi_taxable_interest_stale_national_totals(facts)
    band_vintages: dict[str, tuple[str, str]] = {}
    candidates: list[
        tuple[
            tuple[str, ...],
            tuple[int, int, str],
            float,
            str,
            LedgerTargetReference,
        ]
    ] = []
    for fact in facts:
        reference = _reference_from_ledger_fact(
            fact,
            target_period=target_period,
        )
        if reference is not None and _is_unanchored_stale_interest_slice(
            fact, stale_interest_totals
        ):
            reference = None
        if reference is not None:
            key = _dynamic_target_key(fact)
            if reference.metadata.get(_SOI_STATE_AGI_BAND_REBASE_FLAG) == "true":
                # Every eligible vintage of a state AGI band stays a candidate: one
                # vintage is chosen per state and measure by partition
                # completeness, which per-band latest selection cannot see
                # (microcosm#940).
                key = (*key, str(_period_value(fact)))
                band_vintages[_source_record_id(fact)] = (
                    _state_agi_band_vintage_from_fact(fact)
                )
            elif (
                reference.family == "cms_aca"
                and reference.metadata.get("target_role") == "aca_ptc_recipients"
                and reference.metadata.get("state_fips")
            ):
                # Keep every eligible (record_set_id, canonical_period) cohort for
                # CMS ACA state APTC recipients so cohort selection chooses one
                # coherent vintage across states rather than splitting a complete
                # cohort, while collapsing equivalent period spellings within a
                # cohort (microcosm#1906).
                record_set_id = _cms_aca_record_set_id(
                    _source_record_id(fact),
                    _str_at(fact, "layout", "record_set_id"),
                )
                key = (
                    *key,
                    record_set_id,
                    _canonical_cms_period_key_token(
                        _period_value(fact),
                        declared_type=_str_at(fact, "period", "type"),
                    ),
                )
            elif (
                reference.family == "cms_aca"
                and reference.metadata.get("target_role") == "aca_ptc_recipients"
                and _geography_level(fact) == "country"
            ):
                # Keep every eligible direct country CMS ACA aptc_recipients
                # candidate through latest-vintage selection so reconciliation
                # compares all competing country rows independent of feed order
                # (microcosm#1906).
                source_record_id = _source_record_id(fact)
                record_set_id = _cms_aca_record_set_id(
                    source_record_id,
                    _str_at(fact, "layout", "record_set_id"),
                )
                key = (
                    *key,
                    record_set_id,
                    _canonical_cms_period_key_token(
                        _period_value(fact),
                        declared_type=_str_at(fact, "period", "type"),
                    ),
                    source_record_id,
                )
            candidates.append(
                (
                    key,
                    _cms_period_key(fact)
                    if reference.family == "cms_aca"
                    else _period_key(fact),
                    _numeric_value(fact),
                    _source_record_id(fact),
                    reference,
                )
            )
    if restamps:
        _refuse_restamps_that_shadow_newer_vintages(
            candidates,
            restamps,
            target_period_key=_period_key_from_value(target_period),
        )
    keys_with_positive_observations = {
        key for key, _, value, _, _ in candidates if value > 0
    }
    latest: dict[
        tuple[str, ...],
        tuple[tuple[int, int, str], str, LedgerTargetReference],
    ] = {}
    # The facts of each key at its latest period: (source record id, value).
    at_latest: dict[tuple[str, ...], list[tuple[str, float]]] = {}
    target_period_key = _period_key_from_value(target_period)
    for key, period_key, value, source_record_id, reference in candidates:
        if not _not_after_target_period(period_key, target_period_key):
            continue
        if (
            key in keys_with_positive_observations
            and value == 0
            and _zero_value_means_missing_for_latest_selection(reference)
        ):
            continue
        current = latest.get(key)
        if current is None or _prefer_candidate(
            period_key,
            current[0],
            target_period_key=target_period_key,
        ):
            latest[key] = (period_key, source_record_id, reference)
            at_latest[key] = [(source_record_id, value)]
        elif period_key == current[0]:
            at_latest[key].append((source_record_id, value))
            if source_record_id < current[1]:
                latest[key] = (period_key, source_record_id, reference)
    _require_one_value_at_the_latest_period(at_latest)
    selected_with_agi_vintage = _with_one_state_agi_band_vintage(
        tuple(
            (source_record_id, reference)
            for _, source_record_id, reference in latest.values()
        ),
        facts,
        band_vintages,
    )
    return _with_one_cms_aca_aptc_cohort(
        selected_with_agi_vintage,
        facts,
        target_period=target_period,
    )


class ConflictingLatestFactsError(LedgerRowConflictError):
    """Facts of one target shape at its latest period give different values.

    The selection's case of the shared rule for the rows that a step reads
    as one row (:func:`microcosm.build.ledger_cells.one_row_per_cell`).
    """


#: How many target shapes a refusal of the selection names in full.
_LATEST_CONFLICTS_NAMED = 5


def _require_one_value_at_the_latest_period(
    at_latest: Mapping[tuple[str, ...], list[tuple[str, float]]],
) -> None:
    """Refuse a target shape whose facts of its latest period disagree.

    ``at_latest`` holds the ``(source record id, value)`` of each fact of a
    selection key at the key's latest period. A source that gives a quantity
    one time gives one fact. Two facts with one value are a copy. Two facts
    with different values are two levels, or two parts, of one quantity, and
    no rule of the selection can choose between them.
    """

    conflicts = sorted(
        sorted(facts)
        for facts in at_latest.values()
        if len(facts) > 1 and not values_agree(value for _, value in facts)
    )
    if not conflicts:
        return
    named = "; ".join(
        ", ".join(
            f"{source_record_id} = {_format_float(value)}"
            for source_record_id, value in facts[:3]
        )
        for facts in conflicts[:_LATEST_CONFLICTS_NAMED]
    )
    raise ConflictingLatestFactsError(
        f"{len(conflicts)} target shape(s) have facts of one period with "
        f"different values, so the latest-vintage selection cannot choose: "
        f"{named}. Give each quantity one time at each place and period."
    )


def _refuse_restamps_that_shadow_newer_vintages(
    candidates: Iterable[
        tuple[tuple[str, ...], tuple[int, int, str], float, str, object]
    ],
    restamps: Mapping[str, SourceVintageCorrection],
    *,
    target_period_key: tuple[int, int, str],
) -> None:
    """Refuse a restamped candidate that would outrank newer truthful data.

    A TY2020 cell stamped 2023 beats a truthful TY2021 fact of the same
    target shape on the stamp alone, and the newer data would drop silently.
    A truthful fact dated from the year after the restamp's data year up to
    its stamp is shadowed; only candidates eligible at the target period
    count. None exists on the pinned feed: the ty2020 W-2 twins sit at the
    data year, not after it. State AGI bands carry their period in the
    selection key and compete as whole vintages per state and measure
    (microcosm#940), so they are compared at that grain.
    """

    eligible = [
        (_restamp_shadow_key(key, reference), period_key, source_record_id)
        for key, period_key, _, source_record_id, reference in candidates
        if _not_after_target_period(period_key, target_period_key)
    ]
    restamped_keys: dict[tuple[str, ...], list[SourceVintageCorrection]] = {}
    for key, _, source_record_id in eligible:
        restamp = restamps.get(source_record_id)
        if restamp is not None:
            restamped_keys.setdefault(key, []).append(restamp)
    if not restamped_keys:
        return
    conflicts: list[str] = []
    for key, period_key, source_record_id in eligible:
        if source_record_id in restamps or not period_key[0]:
            continue
        year = period_key[1] // 100
        for restamp in restamped_keys.get(key, ()):
            if restamp.data_year < year <= restamp.stamped_year:
                conflicts.append(
                    f"{restamp.source_record_id} ({restamp.label}) would outrank "
                    f"{source_record_id} ({year})"
                )
    if conflicts:
        raise RestampShadowsNewerVintageError(tuple(sorted(conflicts)))


def _restamp_shadow_key(key: tuple[str, ...], reference: object) -> tuple[str, ...]:
    """The key two candidates must share for one to shadow the other.

    Latest-vintage selection compares candidates per key. A state AGI band's
    key ends in its period, and :func:`_with_one_state_agi_band_vintage` then
    keeps one whole vintage per state and measure, so a restamped band can
    displace a truthful band of another period and other bounds.
    """

    metadata = getattr(reference, "metadata", None) or {}
    if metadata.get(_SOI_STATE_AGI_BAND_REBASE_FLAG) == "true":
        return ("state_agi_band", *_state_agi_band_key(metadata))
    return key


def _exclusion_vintage_bypasses(
    source_record_ids: Iterable[str],
) -> dict[str, tuple[str, ...]]:
    """Map each selected id that is another vintage of an excluded cell.

    The value lists the ``US_FISCAL_TARGET_SUPPORT_EXCLUSIONS`` keys the id
    matches once period tokens are stripped from both. An id that is itself a
    key never reaches selection, so every match is a different vintage, older
    or newer, of a reviewed exclusion.
    """

    excluded: dict[str, list[str]] = {}
    for key in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS:
        excluded.setdefault(_period_free_source_record_id(key), []).append(key)
    bypasses: dict[str, tuple[str, ...]] = {}
    for source_record_id in source_record_ids:
        if source_record_id in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS:
            continue
        keys = excluded.get(_period_free_source_record_id(source_record_id))
        if keys:
            bypasses[source_record_id] = tuple(sorted(keys))
    return bypasses


def _check_exclusion_vintage_scope(
    source_record_ids: Iterable[str],
) -> dict[str, tuple[str, ...]]:
    """Refuse a selected fact that sidesteps a reviewed exclusion by vintage.

    Latest-vintage selection falls back to whatever other vintage of an
    excluded cell the feed carries, so an exclusion keyed to one id silently
    stops excluding when a feed adds vintages (microcosm#956). A match passes
    only when its id is a reviewed ``US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES``
    entry; an all-vintage entry never gets here because its facts were dropped
    before selection. Returns the reviewed bypasses that passed.
    """

    bypasses = _exclusion_vintage_bypasses(source_record_ids)
    unreviewed = {
        source_record_id: keys
        for source_record_id, keys in bypasses.items()
        if source_record_id not in US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES
    }
    if unreviewed:
        raise ValueError(
            "Reviewed US fiscal target exclusions bypassed by another source "
            "vintage: "
            + "; ".join(
                f"{source_record_id} would calibrate in place of excluded "
                + ", ".join(keys)
                for source_record_id, keys in sorted(unreviewed.items())
            )
            + ". Scope the exclusion to every vintage "
            "(US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS) or record a "
            "reviewed bypass (US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES)."
        )
    return {
        source_record_id: keys
        for source_record_id, keys in bypasses.items()
        if source_record_id in US_FISCAL_TARGET_EXCLUSION_VINTAGE_BYPASSES
    }


def _zero_value_means_missing_for_latest_selection(
    reference: LedgerTargetReference,
) -> bool:
    return reference.family == "cms_medicaid" and reference.metadata.get(
        "target_role"
    ) in {"medicaid_enrollment", "medicaid_chip_enrollment"}


def _dynamic_target_key(fact: object) -> tuple[str, ...]:
    """Semantic identity for generated fiscal targets, excluding source period.

    Ledger should retain old source years. A Microcosm build should activate only
    one fact for each model target shape, choosing the latest source period
    separately. The key therefore includes source, measure, geography, layout,
    dimensions, and universe constraints, but strips period-like tokens from
    record-set identifiers such as ``irs_soi.ty2023.table_1_1``.
    """

    model_target_key = _model_target_key(fact)
    if model_target_key is not None:
        return model_target_key
    s1501 = _s1501_state_attainment_record_set(fact)
    if s1501 is not None:
        # The record set names its ACS year (``acs1_2024``), which
        # ``_is_period_token`` does not strip, so without this key two
        # vintages of one cell would both bind (microcosm#297 review).
        # Keyed on the class the binder checks, the educational_attainment
        # constraint, which it requires to equal the group-by value.
        return (
            "census_acs",
            "s1501_state_attainment",
            s1501["universe"],
            s1501["fips"],
            _s1501_constraint_class(fact),
            _measure_id(fact),
        )
    return (
        _source_name(fact),
        _measure_id(fact),
        _geography_level(fact),
        _geography_id(fact),
        _str_at(fact, "entity", "name"),
        _str_at(fact, "aggregation", "method"),
        _normalized_record_set_id(_str_at(fact, "layout", "record_set_id")),
        _str_at(fact, "layout", "groupby_dimension"),
        _str_at(fact, "layout", "groupby_value_id"),
        json.dumps(_canonical_dimensions(fact), sort_keys=True, separators=(",", ":")),
        json.dumps(_constraint_rows(fact), sort_keys=True, separators=(",", ":")),
    )


def _model_target_key(fact: object) -> tuple[str, ...] | None:
    source_name = _source_name(fact)
    mapping = _direct_target_mapping(fact)
    if mapping is None:
        indicator_mapping = INDICATOR_LEDGER_TARGETS.get(
            (source_name, _measure_id(fact))
        )
        if indicator_mapping is None:
            return None
        base_variable, family, metadata = indicator_mapping
        target_role = metadata.get("target_role", "")
        measure_mode = metadata.get("measure_mode", "indicator_sum")
    else:
        base_variable, family, metadata = mapping
        target_role = metadata.get("target_role", "")
        measure_mode = metadata.get("measure_mode", "sum")
    base_variables = (
        ",".join(base_variable) if isinstance(base_variable, tuple) else base_variable
    )
    return (
        family,
        base_variables,
        target_role,
        measure_mode,
        metadata.get("indicator_map_to", ""),
        metadata.get("indicator_filter_variable", ""),
        _geography_level(fact),
        _geography_id(fact),
        _state_fips(fact) or "",
        _str_at(fact, "layout", "groupby_value_id"),
        json.dumps(_canonical_dimensions(fact), sort_keys=True, separators=(",", ":")),
        json.dumps(_constraint_rows(fact), sort_keys=True, separators=(",", ":")),
    )


def _canonical_dimensions(fact: object) -> dict[str, object]:
    """A fact's dimensions without those that restrict nothing.

    ``income_range=all`` and a missing ``income_range`` count one population,
    as the compile reads them (``restricting`` of
    :mod:`microcosm.build.ledger_cells`). So the selection keys compare them as
    one, and the latest period of a source wins whichever way a year writes it
    (review of microcosm#1791).
    """

    return restricting(_dimensions(fact))


def _normalized_record_set_id(record_set_id: str) -> str:
    if not record_set_id:
        return ""
    return ".".join(
        part for part in record_set_id.split(".") if not _is_period_token(part)
    )


def _period_free_source_record_id(source_record_id: str) -> str:
    """The id with its period tokens stripped, e.g. ``ty2022`` or ``month2024_12``.

    Two vintages of one source cell share this form, which is how the
    exclusion vintage scope matches them. It reuses the record-set period-token
    rule of ``_dynamic_target_key``. That rule keys latest-vintage selection
    only for facts without a direct model target: a mapped fact is selected by
    ``_model_target_key``, so a sibling fact under a differently named record
    set that wins an excluded cell's model key is not matched here.
    """

    return _normalized_record_set_id(source_record_id)


class MissingSoiSourceColumnError(ValueError):
    """A congressional-district fact of a listed measure names no IRS column."""


def _is_source_column_concept_exclusion(fact: object) -> bool:
    """Whether an SOI fact reads a column its measure id does not mean.

    A congressional-district fact of a measure the register lists must name
    its column: without one the exclusion could not tell a mislabeled column
    from a corrected one, so the compile refuses instead of guessing.
    """
    if _source_name(fact) != "irs_soi":
        return False
    measure_id = _measure_id(fact)
    if measure_id not in {
        measure for measure, _ in US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS
    }:
        return False
    column = _str_at(fact, "layout", "source_column_id")
    if not column:
        # Any congressional-district package, whatever its data vintage: the
        # same family match as every other district guard (microcosm#1244).
        if _is_soi_congressional_district_record_set(fact):
            raise MissingSoiSourceColumnError(
                f"{_source_record_id(fact)} is a congressional-district "
                f"{measure_id} fact with no layout.source_column_id, so "
                "US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS cannot tell which "
                "IRS column it reads (microcosm#1038)."
            )
        return False
    return (measure_id, column) in US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS


def _without_source_column_concept_exclusions(
    facts: tuple[object, ...],
) -> tuple[object, ...]:
    """Drop facts read from a listed column, before the district crosswalk.

    The crosswalk sums several source districts into one current district and
    keeps one contributor's layout, so the column check must see each source
    fact: afterwards an excluded contribution could inherit a corrected
    column, and a fact with no column could hide behind one that has it.
    Raises ``MissingSoiSourceColumnError`` for a listed district fact with no
    column.
    """
    return tuple(
        fact for fact in facts if not _is_source_column_concept_exclusion(fact)
    )


def _is_all_vintage_support_exclusion(source_record_id: str) -> bool:
    return _period_free_source_record_id(source_record_id) in (
        _period_free_source_record_ids(US_FISCAL_TARGET_ALL_VINTAGE_SUPPORT_EXCLUSIONS)
    )


@cache
def _period_free_source_record_ids(source_record_ids: frozenset[str]) -> frozenset[str]:
    return frozenset(
        _period_free_source_record_id(source_record_id)
        for source_record_id in source_record_ids
    )


def _soi_return_universe_from_fact(fact: object) -> str:
    return _soi_return_universe_from_record_set_id(
        _str_at(fact, "layout", "record_set_id")
    )


def _soi_return_universe_from_record_set_id(record_set_id: str) -> str:
    normalized = _normalized_record_set_id(record_set_id)
    if "itemized_all_returns" in normalized:
        return "itemized_returns"
    if "all_returns_excluding_dependents" in normalized:
        return "returns_excluding_dependents"
    return "all_returns"


def _soi_record_set_family(record_set_id: str) -> str:
    """An SOI record set's table family, without period or data vintage.

    ``irs_soi.ty2023.table_1_4`` is ``table_1_4``,
    ``irs_soi.ty2022.historic_table_2.state_broad`` is ``historic_table_2`` and
    ``irs_soi.ty2023.congressional_district_2022.all_returns`` is
    ``congressional_district``.
    """
    parts = record_set_id.split(".")
    if parts[0] != "irs_soi":
        return ""
    rest = parts[2:] if len(parts) > 1 and _is_period_token(parts[1]) else parts[1:]
    if not rest:
        return ""
    family = rest[0]
    if family.startswith("congressional_district"):
        return "congressional_district"
    return family


def _is_soi_congressional_district_record_set(fact: object) -> bool:
    """Whether a fact comes from an IRS SOI congressional-district file.

    Matched by family, at any data vintage: the next IRS release
    (``congressional_district_2024``) must meet the same guards as the pinned
    ``congressional_district_2022`` package — never an interest control
    (microcosm#489) and no PTC amount target.
    """
    return (
        _soi_record_set_family(_str_at(fact, "layout", "record_set_id"))
        == "congressional_district"
    )


def _is_period_token(value: str) -> bool:
    normalized = value.lower().replace("-", "_")
    if normalized.startswith("month"):
        normalized = normalized[len("month") :]
    parts = normalized.split("_", maxsplit=1)
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        return len(parts[0]) == 4 and len(parts[1]) in {1, 2}
    if normalized[:2] in {"ty", "cy", "fy"}:
        normalized = normalized[2:]
    return normalized.isdigit() and len(normalized) == 4


def _period_key(fact: object) -> tuple[int, int, str]:
    return _period_key_from_value(_period_value(fact))


def _prefer_candidate(
    candidate: tuple[int, int, str],
    current: tuple[int, int, str],
    *,
    target_period_key: tuple[int, int, str],
) -> bool:
    candidate_is_eligible = _not_after_target_period(candidate, target_period_key)
    current_is_eligible = _not_after_target_period(current, target_period_key)
    if candidate_is_eligible != current_is_eligible:
        return candidate_is_eligible
    return candidate > current


def _not_after_target_period(
    source_period_key: tuple[int, int, str],
    target_period_key: tuple[int, int, str],
) -> bool:
    if not source_period_key[0] or not target_period_key[0]:
        return True
    return source_period_key[1] <= target_period_key[1]


def _reference_from_ledger_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    source_record_id = _source_record_id(fact)
    if source_record_id in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS:
        return None
    if _is_all_vintage_support_exclusion(source_record_id):
        return None
    if _is_source_column_concept_exclusion(fact):
        return None
    source_name = _source_name(fact)
    if source_name == "irs_soi":
        return _soi_reference_from_fact(
            fact,
            target_period=target_period,
        )
    if source_name == "census_stc":
        return _state_income_tax_reference_from_fact(fact, target_period=target_period)
    if source_name == "census_acs":
        if _s1501_state_attainment_record_set(fact) is not None:
            return _acs_attainment_reference_from_fact(
                fact,
                target_period=target_period,
            )
        if _geography_level(fact) != "congressional_district":
            return None
        return _population_age_reference_from_fact(
            fact,
            target_period=target_period,
        )
    if source_name == "census_pep":
        return _population_age_reference_from_fact(
            fact,
            target_period=target_period,
        )
    if source_name == "ssa":
        return _ssa_ssi_reference_from_fact(fact, target_period=target_period)
    if source_name == "bea":
        return _bea_reference_from_fact(fact, target_period=target_period)
    if source_name == FSA_SOURCE_NAME:
        # Federal Student Aid portfolio facts bind only through
        # plan_fsa_student_loan_targets, which reconciles the tables to one
        # in-scope control at one reference quarter (microcosm#1074).
        return None
    if source_name == "jct":
        # JCT facts never bind through dynamic dispatch: tax-expenditure rows
        # compile only as declared SimpleTaxExpenditureReform references
        # (fiscal_target_references.json), and the OBBBA Title VII
        # no-tax-provision projections (jct.obbba_title_vii.*, JCX-35-25)
        # are a fenced parity reviewed-exclusion until a build's target
        # period sits inside TY2025-TY2028 law — at 2024 law both channels
        # score exactly $0, and the 2026-law reform-coverage probes carry
        # the anchors (microcosm#451 items 3-4; sign and 45B-scope conversion
        # caveats are recorded in that parity fence).
        return None
    return _direct_reference_from_fact(fact, target_period=target_period)


def _soi_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    geography_level = _geography_level(fact)
    if geography_level not in {"country", "state", "congressional_district"}:
        return None
    congressional_district_geoid: str | None = None
    if geography_level == "congressional_district":
        congressional_district_geoid = _congressional_district_geoid(fact)
        if congressional_district_geoid is None:
            return None
    measure_id = _measure_id(fact)
    if (
        measure_id == "tax_filer_individual_count"
        and geography_level != "congressional_district"
    ):
        return None
    if (
        measure_id in US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES
        and _is_soi_congressional_district_record_set(fact)
    ):
        return None
    variable = SOI_AMOUNT_MEASURE_VARIABLES.get(measure_id)
    is_count = False
    if variable is None:
        variable = SOI_RETURN_MEASURE_VARIABLES.get(measure_id)
        is_count = variable is not None
    # The layout override must run before the unmapped early-return: W-2 item
    # facts carry the generic "amount" measure id, which no measure-id map can
    # route, and are identified by their layout alone (microcosm#451 item 3).
    override = _soi_layout_variable_override(fact, measure_id=measure_id)
    if override is not None:
        variable, is_count = override
    if variable is None:
        return None

    lower, upper = _agi_bounds(fact)
    cross_period_agi_slice = _is_untransformed_cross_period_agi_slice(
        fact,
        agi_lower_bound=lower,
        agi_upper_bound=upper,
        target_period=target_period,
    )
    requires_total_eitc_uprating = _is_cross_period_fact(
        fact, target_period=target_period
    ) and _is_soi_eitc_decomposition_fact(fact, measure_id)
    requires_total_soi_uprating = (
        cross_period_agi_slice
        and _is_cross_period_fact(fact, target_period=target_period)
        and _is_soi_total_uprated_decomposition_fact(fact, measure_id)
    )
    # A state's Historic Table 2 AGI band binds only as a share of its own
    # published partition, rebased onto the state total that binds
    # (_rebase_soi_state_agi_bands), and only from the $100k floor up, for all
    # filing statuses. Every other state band is refused at every vintage, so
    # no state band ever binds as a raw nominal level (microcosm#940).
    requires_state_agi_band_rebase = _is_soi_state_agi_band_fact(fact, measure_id)
    if (
        _soi_state_agi_band_status(fact, measure_id) is not None
        and not requires_state_agi_band_rebase
    ):
        return None
    if (
        cross_period_agi_slice
        and not requires_total_eitc_uprating
        and not requires_total_soi_uprating
        and not requires_state_agi_band_rebase
    ):
        return None
    status = _filing_status_label(_dimensions(fact).get("filing_status"))
    if status is None:
        return None

    source_record_id = _source_record_id(fact)
    if not source_record_id:
        return None
    display_variable = _soi_display_variable(variable)
    soi_return_universe = _soi_return_universe_from_fact(fact)
    metadata = {
        "source_measure_id": measure_id,
        "source_variable": variable,
        "source_period": str(_period_value(fact)),
        "target_period": str(target_period),
        "target_role": _soi_target_role(fact, measure_id),
        "variable": display_variable,
        "materializer": "irs_soi_slice",
        "measure_mode": _soi_measure_mode(variable, is_count=is_count),
        "agi_lower_bound": lower,
        "agi_upper_bound": upper,
        "filing_status": status,
        "soi_return_universe": soi_return_universe,
        **_soi_layout_filter_metadata(fact),
    }
    base_variables = _soi_base_variables(variable)
    if len(base_variables) == 1:
        metadata["base_variable"] = base_variables[0]
    elif len(base_variables) > 1:
        metadata["base_variables"] = ",".join(base_variables)
    if (
        variable in _SOI_ITEMIZED_ONLY_VARIABLES
        or soi_return_universe == "itemized_returns"
    ):
        metadata["itemized_only"] = "true"
    state_fips = _state_fips(fact)
    if congressional_district_geoid is not None:
        state_fips = congressional_district_geoid[:2]
    if state_fips:
        metadata["state_fips"] = state_fips
    if congressional_district_geoid is not None:
        metadata["congressional_district_geoid"] = congressional_district_geoid
    if requires_total_eitc_uprating:
        metadata["requires_total_eitc_uprating"] = "true"
    if requires_total_soi_uprating:
        metadata["requires_total_soi_uprating"] = "true"
    if requires_state_agi_band_rebase:
        metadata[_SOI_STATE_AGI_BAND_REBASE_FLAG] = "true"
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family="irs_soi",
        signed=_numeric_value(fact) < 0,
        metadata=metadata,
        hierarchy=_us_hierarchy_seed("irs_soi", display_variable),
    )


def _soi_measure_mode(variable: str, *, is_count: bool) -> str:
    if is_count:
        return "indicator_sum"
    return "sum"


def _soi_display_variable(variable: str) -> str:
    if variable == "ordinary_dividends":
        return "ordinary_dividend_income"
    return variable


def _soi_base_variables(variable: str) -> tuple[str, ...]:
    if variable == "count":
        return ()
    return _SOI_BASE_VARIABLE_OVERRIDES.get(variable, (SOI_VARIABLE_MAP[variable],))


def _soi_layout_variable_override(
    fact: object, *, measure_id: str
) -> tuple[str, bool] | None:
    groupby_dimension = _str_at(fact, "layout", "groupby_dimension")
    groupby_value = _str_at(fact, "layout", "groupby_value_id")
    if (
        measure_id == "return_count"
        and groupby_dimension in _SOI_EITC_CHILD_COUNT_LAYOUT_DIMENSIONS
        and groupby_value
        and groupby_value != "all"
    ):
        return "eitc", True
    if (
        measure_id == "return_count"
        and groupby_dimension == _SOI_FORM_W2_ITEM_LAYOUT_DIMENSION
        and groupby_value in _SOI_FORM_W2_SOCIAL_SECURITY_TIP_ITEMS
    ):
        return "tip_income", True
    if (
        measure_id == "amount"
        and groupby_dimension == _SOI_FORM_W2_ITEM_LAYOUT_DIMENSION
        and groupby_value in _SOI_FORM_W2_SOCIAL_SECURITY_TIP_ITEMS
    ):
        return "tip_income", False
    return None


def _soi_layout_filter_metadata(fact: object) -> dict[str, str]:
    eitc_child_count = _dimensions(fact).get("eitc_child_count")
    if eitc_child_count is not None:
        return {"ledger_filter_eitc_child_count": str(eitc_child_count)}
    groupby_dimension = _str_at(fact, "layout", "groupby_dimension")
    groupby_value = _str_at(fact, "layout", "groupby_value_id")
    if (
        groupby_dimension in _SOI_EITC_CHILD_COUNT_LAYOUT_DIMENSIONS
        and groupby_value
        and groupby_value != "all"
    ):
        return {"ledger_filter_eitc_child_count": groupby_value}
    return {}


def _is_soi_eitc_decomposition_fact(fact: object, measure_id: str) -> bool:
    if measure_id not in (
        _SOI_EITC_DECOMPOSITION_AMOUNT_MEASURES
        | _SOI_EITC_DECOMPOSITION_RETURN_MEASURES
    ):
        return False
    record_set_id = _str_at(fact, "layout", "record_set_id")
    return ".table_2_5.eitc_by_agi_children." in record_set_id


def _is_soi_total_uprated_decomposition_fact(
    fact: object,
    measure_id: str,
) -> bool:
    if measure_id not in _SOI_TOTAL_UPRATED_DECOMPOSITION_MEASURES:
        return False
    # Only Historic Table 2 slices are rescuable: they are the population the
    # rebase pass normalizes. A cross-period bounded interest slice from any
    # other table would compile flagged but never rebase — a silent stale
    # hard target, the exact microcosm#489 disease — so it is not rescued and
    # the cross-period gate drops it instead.
    if ".historic_table_2." not in _str_at(fact, "layout", "record_set_id"):
        return False
    return not _is_all_income_range(fact)


def _soi_state_agi_band_status(
    fact: object, measure_id: str
) -> Literal["binding", "below_floor"] | None:
    """Classify a state Historic Table 2 AGI band (#940).

    ``None`` unless the fact is a return count or AGI amount from a state
    record set of the Historic Table 2 AGI table, at state geography, in a
    bounded AGI band. Such a band is ``"binding"`` when its lower edge is at
    or above :data:`US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND`, and
    ``"below_floor"`` otherwise. The national shape of AGI belongs to Pub 1304
    Table 1.1, so the HT2 ``us`` rows are never state bands.
    """
    if measure_id not in _SOI_STATE_AGI_BAND_MEASURES:
        return None
    if not _normalized_record_set_id(
        _str_at(fact, "layout", "record_set_id")
    ).startswith(_SOI_STATE_AGI_BAND_RECORD_SET_PREFIX):
        return None
    if _geography_level(fact) != "state" or _state_fips(fact) is None:
        return None
    if _is_all_agi_range_fact(fact):
        return None
    lower, _ = _agi_bounds(fact)
    if _bound_from_metadata_value(lower) >= US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND:
        return "binding"
    return "below_floor"


def _is_soi_state_agi_band_fact(fact: object, measure_id: str) -> bool:
    """Whether a fact is a state HT2 AGI band that binds (#940): a binding-floor
    band (:func:`_soi_state_agi_band_status`) for all filing statuses."""
    return (
        _soi_state_agi_band_status(fact, measure_id) == "binding"
        and _filing_status_label(_dimensions(fact).get("filing_status")) == "All"
    )


def _state_income_tax_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    if _measure_id(fact) != "collections" or _geography_level(fact) != "state":
        return None
    state_fips = _state_fips(fact)
    source_record_id = _source_record_id(fact)
    if not state_fips or not source_record_id:
        return None
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family="state_income_tax",
        hierarchy=_us_hierarchy_seed(
            _source_name(fact),
            "individual_income_tax_collections",
        ),
        metadata={
            "source_measure_id": "collections",
            "source_period": str(_period_value(fact)),
            "target_period": str(target_period),
            "state_fips": state_fips,
            "target_role": "state_income_tax",
            "materializer": "policyengine_variable",
            "measure_mode": "sum",
            "base_variable": "state_income_tax",
        },
    )


def _population_age_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    if _measure_id(fact) != "population":
        return None
    geography_level = _geography_level(fact)
    congressional_district_geoid: str | None = None
    if geography_level == "country":
        state_fips = None
        geography_scope = "national"
    elif geography_level == "state":
        state_fips = _state_fips(fact)
        if state_fips is None:
            return None
        geography_scope = "state"
    elif geography_level == "congressional_district":
        congressional_district_geoid = _congressional_district_geoid(fact)
        if congressional_district_geoid is None:
            return None
        state_fips = congressional_district_geoid[:2]
        geography_scope = "congressional_district"
    else:
        return None
    source_record_id = _source_record_id(fact)
    if not source_record_id:
        return None
    lower, upper = _age_bounds(fact)
    if lower == "-inf" and upper == "inf":
        return None
    metadata = {
        "materializer": "population_age",
        "measure_mode": "indicator_sum",
        "source_measure_id": "population",
        "source_period": str(_period_value(fact)),
        "target_period": str(target_period),
        "target_role": "population_age",
        "geography_scope": geography_scope,
        "age_lower_bound": lower,
        "age_upper_bound": upper,
        AGE_BOUND_STAMP_SOURCE_KEY: _age_bound_stamp_source(fact),
    }
    groupby_value_id = _str_at(fact, "layout", "groupby_value_id")
    if groupby_value_id:
        metadata["age_group"] = groupby_value_id
    if state_fips:
        metadata["state_fips"] = state_fips
    if congressional_district_geoid is not None:
        metadata["congressional_district_geoid"] = congressional_district_geoid
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family="census_population",
        metadata=metadata,
        hierarchy=_us_hierarchy_seed(
            _source_name(fact),
            "resident_population",
        ),
    )


#: ACS S1501 state educational-attainment record sets
#: (``packages/census/acs_s1501_state_2024``, PolicyEngine/chronicle#310):
#: ``census_acs.acs1_<year>.s1501.state_attainment_<universe>.<state fips>``.
_S1501_STATE_ATTAINMENT_RECORD_SET = re.compile(
    r"census_acs\.acs1_(?P<year>\d{4})\.s1501\.state_attainment_"
    r"(?P<universe>25_plus|18_to_24)\.(?P<fips>\d{2})"
)
#: The age band each S1501 universe must declare, as ``_age_bounds`` reads it.
_S1501_UNIVERSE_AGE_BOUNDS = {"25_plus": ("25", "inf"), "18_to_24": ("18", "25")}
US_EDUCATIONAL_ATTAINMENT_TARGET_ROLE = "population_educational_attainment"


def _s1501_state_attainment_record_set(fact: object) -> re.Match[str] | None:
    return _S1501_STATE_ATTAINMENT_RECORD_SET.fullmatch(
        _str_at(fact, "layout", "record_set_id")
    )


def _s1501_constraint_class(fact: object) -> str:
    """The S1501 row's educational_attainment constraint values, joined, or
    ``all`` for a row without one (the universe total)."""

    values = [
        _str_at(row, "value")
        for row in _constraint_rows(fact)
        if _str_at(row, "variable") == "educational_attainment"
    ]
    return ",".join(values) if values else "all"


def _acs_attainment_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    """Compile one ACS S1501 state attainment cell (microcosm#297).

    Binds the population-25-and-over detail rows, one per state and class, as
    person counts of the auxiliary ``cps_educational_attainment`` column in
    the cell's age band. ACS population margins are raw survey quantities,
    which the fact-to-target doctrine admits (docs/us-fact-to-target.md); no
    tax-benefit quantity is involved. Returns ``None``, by design, for:

    - the universe ``Total`` rows, recognized only as the package writes them
      (``table_record_kind`` ``total``, group-by value ``all``, no attainment
      constraint): the population level by state and age binds from Census
      PEP, so a second, ACS-weighted level would only fight it;
    - the 18-to-24 universe: the ACS counts college students living in
      dormitories in the state of their college (group quarters), while the
      CPS counts them in their parents' household, so state cells at those
      ages measure a different residence concept. The receipt reports them
      held out;
    - Puerto Rico and any geography outside the 50 states and DC.

    A row whose state, record kind, category, age band or measure is not the
    reviewed one raises rather than drops, so a changed package cannot bind
    silently wrong: the state its geography names must be the one its record
    set names, a row without an attainment constraint must be an explicit
    total, and the 25-and-over universe binds only the seven single classes.
    """

    match = _s1501_state_attainment_record_set(fact)
    if match is None:
        return None
    if match["universe"] != S1501_BINDING_UNIVERSE:
        return None
    if _geography_level(fact) != "state":
        return None
    source_record_id = _source_record_id(fact)
    if not source_record_id:
        return None
    geography_fips = _geography_id(fact).removeprefix("0400000US")
    if geography_fips != match["fips"]:
        raise ValueError(
            f"S1501 fact {source_record_id} names state {geography_fips!r} in its "
            f"geography ({_geography_id(fact)!r}) but {match['fips']!r} in its "
            "record set."
        )
    state_fips = _state_fips(fact)
    if state_fips is None:
        return None
    record_kind = _str_at(fact, "layout", "table_record_kind")
    categories = [
        _str_at(row, "value")
        for row in _constraint_rows(fact)
        if _str_at(row, "variable") == "educational_attainment"
    ]
    if not categories:
        if (
            record_kind == "total"
            and _str_at(fact, "layout", "groupby_value_id") == "all"
        ):
            return None
        raise ValueError(
            f"S1501 fact {source_record_id} declares no educational_attainment "
            "constraint but is not the universe total row (table_record_kind "
            f"{record_kind!r}, groupby_value_id "
            f"{_str_at(fact, 'layout', 'groupby_value_id')!r})."
        )
    if record_kind != "detail":
        raise ValueError(
            f"S1501 fact {source_record_id} declares educational_attainment but "
            f"has table_record_kind {record_kind!r}, not 'detail'."
        )
    if len(categories) != 1 or any(
        _str_at(row, "operator") != "=="
        for row in _constraint_rows(fact)
        if _str_at(row, "variable") == "educational_attainment"
    ):
        raise ValueError(
            f"S1501 fact {source_record_id} declares educational_attainment "
            "other than as one equality constraint."
        )
    category = categories[0]
    groupby_value = _str_at(fact, "layout", "groupby_value_id")
    if groupby_value != category:
        raise ValueError(
            f"S1501 fact {source_record_id} names class {groupby_value!r} in its "
            f"group-by value but {category!r} in its educational_attainment "
            "constraint."
        )
    if category not in US_EDUCATIONAL_ATTAINMENT_CLASSES:
        # The 18-to-24 universe's merged categories (``bachelors_degree_or_
        # higher`` and the like) are not reviewed for the 25-and-over cells.
        raise ValueError(
            f"S1501 fact {source_record_id} has attainment category {category!r}, "
            "not one of the seven 25-and-over classes "
            f"{list(US_EDUCATIONAL_ATTAINMENT_CLASSES)}."
        )
    classes = frozenset({category})
    if _measure_id(fact) != "population":
        raise ValueError(
            f"S1501 fact {source_record_id} has measure {_measure_id(fact)!r}, "
            "not population."
        )
    lower, upper = _age_bounds(fact)
    expected_bounds = _S1501_UNIVERSE_AGE_BOUNDS[match["universe"]]
    if (lower, upper) != expected_bounds:
        raise ValueError(
            f"S1501 fact {source_record_id} declares ages [{lower}, {upper}), "
            f"not the {match['universe']} universe {list(expected_bounds)}."
        )
    metadata = {
        "materializer": US_EDUCATIONAL_ATTAINMENT_TARGET_MATERIALIZER,
        "measure_mode": "indicator_sum",
        "source_measure_id": "population",
        "source_period": str(_period_value(fact)),
        "target_period": str(target_period),
        "target_role": US_EDUCATIONAL_ATTAINMENT_TARGET_ROLE,
        "geography_scope": "state",
        "state_fips": state_fips,
        "age_lower_bound": lower,
        "age_upper_bound": upper,
        AGE_BOUND_STAMP_SOURCE_KEY: _age_bound_stamp_source(fact),
        "educational_attainment_category": category,
        US_EDUCATIONAL_ATTAINMENT_CLASSES_METADATA_KEY: ",".join(
            label for label in US_EDUCATIONAL_ATTAINMENT_CLASSES if label in classes
        ),
        "educational_attainment_column": US_CPS_EDUCATIONAL_ATTAINMENT_COLUMN,
    }
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family=US_EDUCATIONAL_ATTAINMENT_TARGET_FAMILY,
        metadata=metadata,
        hierarchy=_us_hierarchy_seed("census_acs", "educational_attainment"),
    )


# SSA by-area record sets carry an eligibility category (total/aged/blind/
# disabled) fused into ``layout.groupby_value_id`` (``all_areas_total``,
# ``alabama_aged`` …). Only the all-category ``total`` has a PolicyEngine-US
# counterpart: the model computes SSI receipt and amount but not the SSI
# eligibility-category split, so aged/blind/disabled sub-rows are reviewed
# exclusions in the target-parity manifest rather than silent drops.
#
# Role-separation guard (microcosm#508 owner adjudication, 2026-07-23): the
# by-area "aged" rows are the AGED ELIGIBILITY CATEGORY (Table 7.B1 national
# aged row: 1,161,623 — people who qualified under the age-65+ pathway), NOT
# the age-65+ population. The SSA by-age 65+ band (2,382,142) counts people
# aged 65+ across ALL eligibility categories — mostly disabled-category
# recipients who aged past 65. The category rows must never be "fixed" to the
# age bands or vice versa: category rows never compile (below), and the age
# bands bind only through the by-age record set's first-class age constraints
# under the distinct role ``ssa_ssi_age_band_recipients``.
_SSA_OASDI_SSI_PAYMENTS_RECORD_SET_TOKEN = "oasdi_ssi_payments"
_SSA_SSI_CALIBRATABLE_AREA_CATEGORY = "total"
#: Engine-computed SSI counterpart both by-area families bind through. Receipt
#: is an indicator sum of person-level ``ssi`` (recipients); federal payments
#: are its dollar sum — the same variable the national ``ssi_total`` payment
#: target already materializes.
_SSA_SSI_BASE_VARIABLE = "ssi"
_SSA_SSI_BY_AGE_RECORD_SET_TOKEN = ".ssi_federal_payment_recipients.by_age"
SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE = "ssa_ssi_age_band_recipients"
SSA_SSI_RECIPIENTS_TARGET_ROLE = "ssi_recipients"
SSA_SSI_STATE_PAYMENTS_TARGET_ROLE = "ssi_state_payments"


def _ssa_area_category(fact: object) -> str:
    """The SSA by-area eligibility category (``total``/``aged``/``blind``/...).

    Encoded as the suffix of ``layout.groupby_value_id``; empty when the fact is
    not an area-category row (e.g. the national OASDI payment aggregates).
    """
    groupby_value_id = _str_at(fact, "layout", "groupby_value_id")
    if not groupby_value_id:
        return ""
    return groupby_value_id.rsplit("_", 1)[-1]


def _ssa_ssi_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    """Compile an SSA (``source_name == "ssa"``) fact into a US target.

    Three SSA record sets reach here:

    - ``oasdi_ssi_payments`` — the six national OASDI benefit and SSI payment
      aggregates. Delegated unchanged to :func:`_direct_reference_from_fact` so
      the standing ``DIRECT_LEDGER_TARGETS`` ``ssa`` mappings (family ``ssa``:
      ``social_security_total`` … ``ssi_total``) never regress.
    - ``ssi_recipients.by_area_category`` — SSI recipients (a count) in the
      *federally administered* universe, which includes ~115k people receiving
      a state supplementary payment only (no federal SSI payment). The
      all-category ``total`` maps to an indicator sum of engine ``ssi`` receipt
      at STATE grain only (role ``ssi_recipients``). The national
      ``all_areas_total`` (7,404,820 in December 2024) is a non-binding
      witnessed reference per the microcosm#508 owner adjudication (2026-07-23):
      engine ``ssi`` is the federal payment, so the national caseload binds
      through the by-age *federal-payment* cells (Σ = 7,289,843) whose sum is
      the national goal — the #430-era rescale to 7,404,820 mixed universes.
      State rows keep binding as the only state-grain SSI caseload signal;
      their ~115k aggregate universe gap is a documented residual pending a
      state-level federal-payment source or a modeled state-supplement
      concept.
    - ``ssi_payments.by_area_category`` — SSI federal payments (a dollar sum).
      The national ``all_areas_total`` equals the ``oasdi_ssi_payments``
      ``ssi_payments`` figure already compiled as ``ssi_total``, so only the
      state ``total`` rows the national OASDI table does not carry are compiled
      here (role ``ssi_state_payments``).

    Non-``total`` eligibility categories (aged/blind/disabled) return ``None``;
    PolicyEngine-US does not model the SSI eligibility-category split, so those
    sub-rows are reviewed exclusions in the target-parity manifest.
    """
    record_set_id = _normalized_record_set_id(_str_at(fact, "layout", "record_set_id"))
    if _SSA_OASDI_SSI_PAYMENTS_RECORD_SET_TOKEN in record_set_id:
        return _direct_reference_from_fact(fact, target_period=target_period)

    if _SSA_SSI_BY_AGE_RECORD_SET_TOKEN in record_set_id:
        # SSA SSI Monthly Statistics Table 1: federal-payment recipients by
        # age group (microcosm#470). The age-band rows bind as national
        # indicator counts of engine ``ssi`` receipt sliced by the fact's
        # first-class age constraints — the ordinary-target replacement for
        # the retired take-up assignment goals (#469/#473). These three
        # disjoint, exhaustive bands ARE the national federal-payment goal:
        # their sum (7,289,843 in December 2024) is the caseload the solve
        # enforces, per the microcosm#508 adjudication. The all-ages row never
        # binds: it would double-weight the identical constraint the three
        # band rows already carry.
        if _measure_id(fact) != "recipient_count":
            return None
        if _geography_level(fact) != "country":
            return None
        lower, upper = _age_bounds(fact)
        if lower == "-inf" and upper == "inf":
            return None
        # Role-separation guard, second layer (microcosm#508 sol review
        # finding 7): the row's own groupby identity must agree with its
        # first-class age constraints before it may bind under the band
        # role. A mislabeled row — say an eligibility-category count
        # wearing the by-age layout — fails loudly instead of quietly
        # becoming a band target.
        groupby_value_id = _str_at(fact, "layout", "groupby_value_id")
        try:
            lower_value = float(lower)
            upper_value = float(upper)
        except (TypeError, ValueError):
            lower_value = upper_value = float("nan")
        # Keys are the pinned feed's actual by-age groupby vocabulary
        # (consumer facts v9.x): under_18 / age_18_to_64 / age_65_or_older,
        # with all_ages already returned above as the non-binding total.
        expected_bounds_by_band: dict[str, tuple[bool, bool]] = {
            "under_18": (lower_value <= 0, upper_value == 18.0),
            "age_18_to_64": (lower_value == 18.0, upper_value == 65.0),
            "age_65_or_older": (lower_value == 65.0, upper_value == float("inf")),
        }
        if groupby_value_id not in expected_bounds_by_band:
            raise ValueError(
                "SSA SSI by-age fact carries an unrecognized band groupby "
                f"{groupby_value_id!r}; the three-band contract "
                "(under_18/age_18_to_64/age_65_or_older, microcosm#470) "
                "admits no other binding rows."
            )
        if not all(expected_bounds_by_band[groupby_value_id]):
            raise ValueError(
                "SSA SSI by-age fact's groupby identity "
                f"{groupby_value_id!r} disagrees with its age constraints "
                f"[{lower!r}, {upper!r}); refusing to bind a mislabeled "
                "row under the band role (microcosm#508 role separation)."
            )
        # _age_bounds erases operator strictness, and the materializer
        # applies the half-open convention lower <= age < upper — so a row
        # spelled with "> lower" or "<= upper" would silently bind a
        # different stratum than its face value (sol review round 2,
        # finding 7). The pinned feed's band rows use >= / < exclusively.
        for constraint in _constraint_rows(fact):
            if not isinstance(constraint, dict):
                continue
            if str(constraint.get("variable") or "") != "age":
                continue
            operator = str(constraint.get("operator") or "")
            if operator not in {">=", "<"}:
                raise ValueError(
                    "SSA SSI by-age fact carries a non-canonical age "
                    f"constraint operator {operator!r} (expected '>=' for "
                    "the lower edge and '<' for the upper edge); refusing "
                    "to bind a stratum that materialization would reshape."
                )
        source_record_id = _source_record_id(fact)
        if not source_record_id:
            return None
        return LedgerTargetReference(
            name=source_record_id,
            ledger_source_record_id=source_record_id,
            entity="household",
            measure=source_record_id,
            period=target_period,
            family="ssa",
            hierarchy=_us_hierarchy_seed(
                _source_name(fact),
                "ssi_federal_payment_recipients",
                category_label="Federal SSI payment recipients",
            ),
            metadata={
                "materializer": "policyengine_variable",
                "measure_mode": "indicator_sum",
                "base_variable": _SSA_SSI_BASE_VARIABLE,
                "target_role": SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE,
                "source_measure_id": "recipient_count",
                "source_period": str(_period_value(fact)),
                "target_period": str(target_period),
                "age_lower_bound": lower,
                "age_upper_bound": upper,
                AGE_BOUND_STAMP_SOURCE_KEY: _age_bound_stamp_source(fact),
            },
        )

    measure_id = _measure_id(fact)
    if measure_id == "recipient_count":
        target_role = SSA_SSI_RECIPIENTS_TARGET_ROLE
        measure_mode = "indicator_sum"
    elif measure_id == "payment_amount":
        target_role = SSA_SSI_STATE_PAYMENTS_TARGET_ROLE
        measure_mode = "sum"
    else:
        return None

    if _ssa_area_category(fact) != _SSA_SSI_CALIBRATABLE_AREA_CATEGORY:
        return None

    geography_level = _geography_level(fact)
    if geography_level == "state":
        state_fips = _state_fips(fact)
        if state_fips is None:
            return None
    elif geography_level == "country":
        # Neither national by-area row binds. The payment duplicates the
        # OASDI-table ssi_total already compiled from oasdi_ssi_payments. The
        # recipient count (all_areas_total, 7,404,820 in December 2024) is
        # the *federally administered* universe — it includes ~115k
        # state-supplement-only recipients with no federal SSI payment — and
        # per the microcosm#508 owner adjudication (2026-07-23) it must not
        # bind engine ``ssi`` (the federal payment): it stays a non-binding
        # witnessed reference, and the national federal-payment caseload
        # binds as the sum of the three by-age band targets (7,289,843,
        # role ``ssa_ssi_age_band_recipients``). Only state rows compile.
        return None
    else:
        return None

    source_record_id = _source_record_id(fact)
    if not source_record_id:
        return None

    metadata = {
        "materializer": "policyengine_variable",
        "measure_mode": measure_mode,
        "base_variable": _SSA_SSI_BASE_VARIABLE,
        "target_role": target_role,
        "source_measure_id": measure_id,
        "source_period": str(_period_value(fact)),
        "target_period": str(target_period),
        "state_fips": state_fips,
    }
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family="ssa",
        metadata=metadata,
        hierarchy=_us_hierarchy_seed(
            _source_name(fact),
            ("ssi_recipients" if measure_id == "recipient_count" else "ssi_payments"),
        ),
    )


# BEA all-population (nonfiler-inclusive) income targets the retired us-data/
# eCPS pipeline calibrated to (us-data utils/loss.py
# BEA_NIPA_DIRECT_SUM_TARGETS, PR #994). Only the national wage and proprietors'
# income series are direct-sum targets here: us-data explicitly declined the
# NIPA interest/dividend totals because they include imputed interest,
# pension-plan dividends, and trust flows that are not a close microdata concept
# (PR #1059), and its state wage target (PR #1034) requires a place-of-work ->
# residence definitional adjustment the feed's raw SAINC4 line-50 facts cannot
# reproduce, so state wages are a documented reviewed exclusion. Every other BEA
# series in the feed is a ledger reference fact, not a calibration target.
_BEA_NATIONAL_WAGES_RECORD_SET = "bea_nipa.total_wages_salaries"
_BEA_NATIONAL_PROPRIETORS_RECORD_SET = "bea_nipa.proprietors_income"
#: The engine-computed counterparts us-data mapped these NIPA totals to.
_BEA_WAGES_BASE_VARIABLE = "employment_income_before_lsr"
_BEA_PROPRIETORS_BASE_VARIABLES = (
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
    "farm_operations_income",
    "partnership_s_corp_income",
)
BEA_NIPA_WAGES_TARGET_ROLE = "nipa_wages_and_salaries"
BEA_NIPA_PROPRIETORS_TARGET_ROLE = "nipa_proprietors_income"


def _bea_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    """Compile a BEA (``source_name == "bea"``) fact into a US target.

    Follows the retired us-data/eCPS mapping exactly (us-data
    utils/loss.py ``BEA_NIPA_DIRECT_SUM_TARGETS``, PR #994):

    - ``bea_nipa.total_wages_salaries`` (BEA NIPA Table 2.1 gross wages and
      salaries for all workers, **including nonfilers**; FRED A034RC) →
      economy-wide engine ``employment_income_before_lsr``, national. This is
      the ~$12.4T wage universe that filed tax returns and CPS-reported wages
      (~$4T in the base microdata) systematically undercount — the nonfiler /
      unreported-wage coverage gap the target was added to close (PR #994).
    - ``bea_nipa.proprietors_income`` (BEA NIPA Table 2.1 proprietors' income
      with IVA and CCAdj, all persons; FRED A041RC) → the same additive
      expression us-data used: Schedule C non-SSTB and SSTB self-employment
      income before labor-supply responses, farm operations income, and active
      partnership/S-corp income, national.

    Only these two national record sets compile; every other BEA series returns
    ``None`` (a reviewed exclusion in the target-parity manifest, whose fence
    records the NIPA interest/dividend decline and the state-wage
    residence-adjustment gap).
    """
    record_set_id = _normalized_record_set_id(_str_at(fact, "layout", "record_set_id"))
    if _geography_level(fact) != "country":
        return None

    if record_set_id == _BEA_NATIONAL_WAGES_RECORD_SET:
        base_variable: str | tuple[str, ...] = _BEA_WAGES_BASE_VARIABLE
        target_role = BEA_NIPA_WAGES_TARGET_ROLE
    elif record_set_id == _BEA_NATIONAL_PROPRIETORS_RECORD_SET:
        base_variable = _BEA_PROPRIETORS_BASE_VARIABLES
        target_role = BEA_NIPA_PROPRIETORS_TARGET_ROLE
    else:
        return None

    source_record_id = _source_record_id(fact)
    if not source_record_id:
        return None

    metadata = {
        "materializer": "policyengine_variable",
        "measure_mode": "sum",
        "target_role": target_role,
        "source_measure_id": _measure_id(fact),
        "source_period": str(_period_value(fact)),
        "target_period": str(target_period),
    }
    if isinstance(base_variable, tuple):
        metadata["base_variables"] = ",".join(base_variable)
    else:
        metadata["base_variable"] = base_variable
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family="bea",
        signed=_numeric_value(fact) < 0,
        metadata=metadata,
        hierarchy=_us_hierarchy_seed(
            _source_name(fact),
            target_role,
        ),
    )


def _direct_reference_from_fact(
    fact: object,
    *,
    target_period: int | str,
) -> LedgerTargetReference | None:
    source_name = _source_name(fact)
    measure_id = _measure_id(fact)
    mapping = _direct_target_mapping(fact)
    measure_mode = "sum"
    if mapping is None:
        indicator_mapping = INDICATOR_LEDGER_TARGETS.get((source_name, measure_id))
        if indicator_mapping is None:
            return None
        base_variable, family, metadata = indicator_mapping
        metadata = {"measure_mode": "indicator_sum", **metadata}
    else:
        base_variable, family, metadata = mapping
        metadata = dict(metadata)
    if metadata.get("calibration_role") == "validation_only":
        return None

    source_record_id = _source_record_id(fact)
    if not source_record_id:
        return None
    if _geography_level(fact) == "state":
        state_fips = _state_fips(fact)
        if state_fips is None:
            return None
    elif _geography_level(fact) != "country":
        return None
    else:
        state_fips = None

    metadata = {
        **metadata,
        "materializer": "policyengine_variable",
        "measure_mode": metadata.get("measure_mode", measure_mode),
        "source_measure_id": measure_id,
        "source_period": str(_period_value(fact)),
        "target_period": str(target_period),
    }
    if isinstance(base_variable, tuple):
        metadata["base_variables"] = ",".join(base_variable)
    else:
        metadata["base_variable"] = base_variable
    if state_fips:
        metadata["state_fips"] = state_fips
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family=family,
        signed=_numeric_value(fact) < 0,
        metadata=metadata,
        hierarchy=_us_hierarchy_seed(source_name, family),
        # These explicitly mapped CBO levels are publisher projections. Keep
        # their assertion intact without admitting projections for other inputs.
        assertion_policy=(
            "allow_source_projection"
            if source_name == "cbo"
            and measure_id == "projected_amount"
            and mapping is not None
            else "observed_only"
        ),
    )


def _direct_target_mapping(
    fact: object,
) -> tuple[str | tuple[str, ...], str, dict[str, str]] | None:
    source_name = _source_name(fact)
    measure_id = _measure_id(fact)
    group_value = _str_at(fact, "layout", "groupby_value_id") or None
    return DIRECT_LEDGER_TARGETS.get(
        (source_name, measure_id, group_value)
    ) or DIRECT_LEDGER_TARGETS.get((source_name, measure_id, None))


def _references_for_target_period(
    references: tuple[LedgerTargetReference, ...],
    *,
    target_period: int | str,
) -> tuple[LedgerTargetReference, ...]:
    return tuple(
        replace(
            reference,
            period=target_period,
            metadata={
                **dict(reference.metadata),
                "target_period": str(target_period),
            },
        )
        for reference in references
    )


def _soi_target_role(fact: object, measure_id: str) -> str:
    # W-2 item facts (generic "amount" measure id, layout-routed via the
    # form_w2_item override) get a named role so target aging can pin them
    # to the wages series: tips are a W-2 wage component, and the data are
    # TY2020 (the newest IRS W-2 table), so the SOI wages actuals are the
    # chain bridge into the CBO projection years (microcosm#451 item 3).
    # The feed's ty2023 rows restamp the same TY2020 cells; source_vintage
    # reads them at 2020 before aging.
    if (
        measure_id == "amount"
        and _str_at(fact, "layout", "groupby_dimension")
        == _SOI_FORM_W2_ITEM_LAYOUT_DIMENSION
        and _str_at(fact, "layout", "groupby_value_id")
        in _SOI_FORM_W2_SOCIAL_SECURITY_TIP_ITEMS
    ):
        return "w2_social_security_tips_total"
    if _is_all_income_range(fact):
        if measure_id == "premium_tax_credit_amount":
            return "aca_spending"
        if measure_id == "premium_tax_credit_returns":
            return "aca_ptc_returns"
    if _geography_level(fact) == "country" and _is_all_income_range(fact):
        roles = {
            "income_tax_before_credits_amount": "income_tax_before_credits_total",
            "income_tax_liability_amount": "federal_income_tax_total",
            "eitc_amount": "eitc_total",
            "total_earned_income_credit_amount": "eitc_total",
            "total_earned_income_credit_returns": "eitc_returns_total",
            "actc_amount": "refundable_ctc_total",
            "ctc_amount": "ctc_total",
            "charitable_amount": "charitable_deduction_total",
            "interest_paid_deduction_amount": "interest_deduction_total",
            "itemized_deductions_amount": "itemized_deduction_total",
            "limited_state_local_taxes_amount": "salt_deduction_total",
            "medical_dental_expense_amount": "medical_expense_deduction_total",
            "total_itemized_deductions_amount": "itemized_deduction_total",
            "unemployment_compensation_amount": "unemployment_compensation_total",
        }
        if measure_id in roles:
            return roles[measure_id]
    return "soi_fiscal_distribution"


def _is_all_income_range(fact: object) -> bool:
    dimensions = _dimensions(fact)
    return _is_all_agi_range_fact(fact) and (
        str(dimensions.get("filing_status", "all")) == "all"
    )


def _is_all_agi_range_fact(fact: object) -> bool:
    dimensions = _dimensions(fact)
    lower, upper = _agi_bounds(fact)
    return (
        str(dimensions.get("income_range", "all")) == "all"
        and lower == "-inf"
        and upper == "inf"
    )


def _is_untransformed_cross_period_agi_slice(
    fact: object,
    *,
    agi_lower_bound: str,
    agi_upper_bound: str,
    target_period: int | str,
) -> bool:
    """Refuse stale nominal SOI AGI bins as target-period hard targets."""
    if agi_lower_bound == "-inf" and agi_upper_bound == "inf":
        return False
    source_period_key = _period_key(fact)
    target_period_key = _period_key_from_value(target_period)
    if not source_period_key[0] or not target_period_key[0]:
        return False
    return source_period_key[1] != target_period_key[1]


def _is_cross_period_fact(fact: object, *, target_period: int | str) -> bool:
    source_period_key = _period_key(fact)
    target_period_key = _period_key_from_value(target_period)
    if not source_period_key[0] or not target_period_key[0]:
        return False
    return source_period_key[1] != target_period_key[1]


def _agi_bounds(fact: object) -> tuple[str, str]:
    lower = "-inf"
    upper = "inf"
    for constraint in _constraint_rows(fact):
        if not isinstance(constraint, dict):
            continue
        variable = str(constraint.get("variable") or "")
        if "adjusted_gross_income" not in variable:
            continue
        operator = str(constraint.get("operator") or "")
        value = constraint.get("value")
        if value is None:
            continue
        if operator in {">", ">="}:
            lower = str(float(value))
        elif operator in {"<", "<="}:
            upper = str(float(value))
    return lower, upper


#: Compiled metadata key, on every age-banded spec, that says where the
#: ``ledger_filter_age_{lower,upper}_bound`` keys ``ledger_targets`` stamps on
#: the same spec came from. Those keys restate the band :func:`_age_bounds`
#: compiles, but only a key stamped from a constraint row carries a known
#: operator (``_lower_bound`` is ``>=``, ``_upper_bound`` is ``<``); a
#: dimension of the same name, or an ``age`` dimension, can put an
#: operator-less value there instead (see
#: :func:`microcosm.build.ledger_targets.constraint_bound_shadowing_dimensions`).
#: The builder's fatal Ledger-filter guard accepts a restated age bound only
#: where this key reads :data:`AGE_BOUND_STAMP_FROM_CONSTRAINT_ROWS`.
AGE_BOUND_STAMP_SOURCE_KEY = "age_bound_stamp_source"
#: :data:`AGE_BOUND_STAMP_SOURCE_KEY` value for a fact with no dimension that
#: could shadow its age constraint rows. Any other value is
#: ``dimensions:<names>``, naming the dimensions that could.
AGE_BOUND_STAMP_FROM_CONSTRAINT_ROWS = "constraint_rows"


def _age_bound_stamp_source(fact: object) -> str:
    shadowing = constraint_bound_shadowing_dimensions(fact, "age")
    if shadowing:
        return "dimensions:" + ",".join(shadowing)
    return AGE_BOUND_STAMP_FROM_CONSTRAINT_ROWS


def _age_bounds(fact: object) -> tuple[str, str]:
    lower = "-inf"
    upper = "inf"
    for constraint in _constraint_rows(fact):
        if not isinstance(constraint, dict):
            continue
        if str(constraint.get("variable") or "") != "age":
            continue
        value = constraint.get("value")
        if value is None:
            continue
        operator = str(constraint.get("operator") or "")
        if operator in {">", ">="}:
            lower = _format_number(value)
        elif operator in {"<", "<="}:
            upper = _format_number(value)
    return lower, upper


def _format_number(value: object) -> str:
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return str(numeric)


def _filing_status_label(value: object) -> str | None:
    raw = str(value or "all").lower()
    labels = {
        "all": "All",
        "head_of_household": "Head of Household",
        "married_filing_jointly_surviving_spouse": (
            "Married Filing Jointly/Surviving Spouse"
        ),
        "married_filing_separately": "Married Filing Separately",
        "single": "Single",
    }
    return labels.get(raw)


def _state_fips(fact: object) -> str | None:
    geoid = _geography_id(fact)
    if not geoid.startswith("0400000US"):
        return None
    fips = geoid.removeprefix("0400000US")
    if fips not in US_STATE_FIPS_TO_POSTAL:
        return None
    return fips


def _congressional_district_geoid(fact: object) -> str | None:
    geoid = _geography_id(fact)
    for prefix in ("5001700US", "5001900US"):
        if geoid.startswith(prefix):
            congressional_district_geoid = geoid.removeprefix(prefix)
            break
    else:
        return None
    if len(congressional_district_geoid) != 4:
        return None
    if not congressional_district_geoid.isdigit():
        return None
    state_fips = congressional_district_geoid[:2]
    if state_fips not in US_STATE_FIPS_TO_POSTAL:
        return None
    return congressional_district_geoid


def _parsed_value_or_none(fact: object) -> float | None:
    """The fact's value as a float, or ``None`` when it does not parse."""
    try:
        return float(_at(fact, "value"))
    except (TypeError, ValueError):
        return None


def _numeric_value(fact: object) -> float:
    value = _at(fact, "value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _source_name(fact: object) -> str:
    return _str_at(fact, "observed_measure", "source_name") or _str_at(
        fact, "source", "source_name"
    )


def _measure_id(fact: object) -> str:
    return _str_at(fact, "observed_measure", "source_measure_id") or _str_at(
        fact, "layout", "measure_id"
    )


def _source_record_id(fact: object) -> str:
    return _str_at(fact, "lineage", "source_record_id")


def _period_value(fact: object) -> object:
    return _at(fact, "period", "value")


def _geography_level(fact: object) -> str:
    return _str_at(fact, "geography", "level")


def _geography_id(fact: object) -> str:
    return _str_at(fact, "geography", "id")


def _dimensions(fact: object) -> dict[str, object]:
    dimensions = _at(fact, "dimensions")
    return dict(dimensions) if isinstance(dimensions, dict) else {}


def _constraint_rows(fact: object) -> tuple[object, ...]:
    constraints = _at(fact, "constraints")
    if isinstance(constraints, list | tuple):
        return tuple(constraints)
    universe_constraints = _at(fact, "universe_constraints", "constraints")
    if isinstance(universe_constraints, list | tuple):
        return tuple(universe_constraints)
    return ()


def _at(obj: object, *path: str) -> Any:
    current = obj
    for key in path:
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return current


def _str_at(obj: object, *path: str) -> str:
    value = _at(obj, *path)
    return "" if value is None else str(value)


US_FISCAL_TARGET_REFERENCES: tuple[LedgerTargetReference, ...] = (
    _load_us_fiscal_target_references()
)
US_FISCAL_TARGET_LEDGER_REFERENCES: tuple[LedgerTargetReference, ...] = (
    US_FISCAL_TARGET_REFERENCES
)
# Compatibility constants only: target values are no longer packaged in
# Microcosm. Release builds must call compile_us_fiscal_target_registry() with an
# external Ledger consumer-facts artifact.
US_FISCAL_TARGET_SPECS: tuple[TargetSpec, ...] = ()
US_FISCAL_TARGET_REGISTRY = TargetRegistry(US_FISCAL_TARGET_SPECS, country="us")
US_FISCAL_LEDGER_PARITY_REGISTRY = TargetRegistry((), country="us")
US_FISCAL_LEDGER_PARITY_REPORT: LedgerTargetParityReport = LedgerTargetParityReport(
    passed=True,
    failures=(),
    details={"mode": "value-free references require external Ledger facts"},
)
US_JCT_TAX_EXPENDITURE_TARGET_SPECS: tuple[TargetSpec, ...] = ()
US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES: tuple[LedgerTargetReference, ...] = tuple(
    reference for reference in US_FISCAL_TARGET_REFERENCES if reference.family == "jct"
)
US_JCT_TAX_EXPENDITURE_REFORMS: tuple[SimpleTaxExpenditureReform, ...] = tuple(
    SimpleTaxExpenditureReform.from_target_reference(reference)
    for reference in US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES
)
US_STATE_INCOME_TAX_TARGET_SPECS: tuple[TargetSpec, ...] = ()
US_STATE_INCOME_TAX_TARGET_REFERENCES: tuple[LedgerTargetReference, ...] = tuple(
    reference
    for reference in US_FISCAL_TARGET_REFERENCES
    if reference.family == "state_income_tax"
)
US_SOI_FISCAL_TARGET_SPECS: tuple[TargetSpec, ...] = ()
US_SOI_FISCAL_TARGET_REFERENCES: tuple[LedgerTargetReference, ...] = tuple(
    reference
    for reference in US_FISCAL_TARGET_REFERENCES
    if reference.family == "irs_soi"
)


def _state_agi_top_tail_requirements() -> tuple[TargetCoverageRequirement, ...]:
    """One release requirement per state and measure for the $1M+ band (#940).

    State totals leave a state's top tail free, which is what progressive
    state rate schedules tax. A state's AGI above $1M is pinned only by its
    $1M+ AGI and return count together, and each measure's bands are dropped
    independently when its partition or bound state total is missing, so the
    release requires both rows for every state: a feed without the split
    Historic Table 2 state bands fails, naming each state it leaves free.
    """
    return tuple(
        TargetCoverageRequirement(
            requirement_id=f"irs_state_agi_top_tail_{postal.lower()}_{measure_id}",
            label=f"SOI {noun} of returns at $1M+ AGI in {postal}",
            accepted_families=("irs_soi",),
            required_metadata=(
                (_SOI_STATE_AGI_BAND_REBASE_FLAG, "true"),
                ("source_measure_id", measure_id),
                ("state_fips", state_fips),
                ("agi_lower_bound", "1000000.0"),
                ("agi_upper_bound", "inf"),
            ),
        )
        for state_fips, postal in sorted(US_STATE_FIPS_TO_POSTAL.items())
        for measure_id, noun in (
            ("adjusted_gross_income", "AGI"),
            ("return_count", "count"),
        )
    )


US_FISCAL_TARGET_COVERAGE_REQUIREMENTS: tuple[TargetCoverageRequirement, ...] = (
    TargetCoverageRequirement(
        requirement_id="federal_income_tax_total",
        label="Federal individual income tax return liability total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "federal_income_tax_total"),),
        notes=(
            "Must be the IRS SOI return-level income tax liability total. "
            "CBO individual income tax receipts are macro cash receipts and "
            "remain reference diagnostics, not hard return-level calibration "
            "targets."
        ),
    ),
    TargetCoverageRequirement(
        requirement_id="irs_agi_distribution",
        label="SOI AGI distribution and top-tail controls",
        accepted_name_substrings=(".adjusted_gross_income",),
        min_matches=20,
    ),
    *_state_agi_top_tail_requirements(),
    TargetCoverageRequirement(
        requirement_id="irs_wages_distribution",
        label="SOI wages by AGI bracket",
        accepted_name_substrings=(".wages_salaries_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_business_income_distribution",
        label="SOI business income by AGI bracket",
        accepted_name_substrings=(".schedule_c_income_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_partnership_s_corp_distribution",
        label="SOI partnership and S-corp income by AGI bracket",
        accepted_name_substrings=(".partnership_scorp_income_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_capital_gains_distribution",
        label="SOI capital gains by AGI bracket",
        accepted_name_substrings=(".net_capital_gains_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_dividends_distribution",
        label="SOI dividends by AGI bracket",
        accepted_name_substrings=(".ordinary_dividends_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_interest_distribution",
        label="SOI taxable interest by AGI bracket",
        accepted_name_substrings=(".taxable_interest_amount",),
        min_matches=100,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_pension_distribution",
        label="SOI pension income by AGI bracket",
        accepted_name_substrings=(".taxable_pension_income_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="irs_social_security_distribution",
        label="SOI Social Security by AGI bracket",
        accepted_name_substrings=(".taxable_social_security_amount",),
        min_matches=5,
    ),
    TargetCoverageRequirement(
        requirement_id="itemized_deduction_total",
        label="SOI itemized deduction amount total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "itemized_deduction_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="salt_deduction_total",
        label="SOI state and local tax deduction amount total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "salt_deduction_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="medical_expense_deduction_total",
        label="SOI medical expense deduction amount total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "medical_expense_deduction_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="social_security_total",
        label="SSA Social Security total",
        accepted_families=("ssa",),
        required_metadata=(("target_role", "social_security_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="ssi_total",
        label="SSA SSI total",
        accepted_families=("ssa",),
        required_metadata=(("target_role", "ssi_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="snap_total",
        label="USDA SNAP total",
        accepted_families=("usda_snap",),
        required_metadata=(("target_role", "snap_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="snap_state_benefits",
        label="USDA SNAP state benefit totals",
        accepted_families=("usda_snap",),
        required_metadata=(("target_role", "snap_total"),),
        required_metadata_keys=("state_fips",),
        min_matches=51,
        notes=(
            "FNS FY69-to-current state activity rows: 50 states plus DC. "
            "Territory rows (Guam, USVI) resolve no PolicyEngine state FIPS "
            "and are skipped at reference compilation, so they do not count."
        ),
    ),
    TargetCoverageRequirement(
        requirement_id="unemployment_compensation_total",
        label="SOI unemployment compensation total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "unemployment_compensation_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="ssa_social_security_components",
        label="SSA Social Security component totals",
        accepted_families=("ssa",),
        min_matches=4,
    ),
    TargetCoverageRequirement(
        requirement_id="eitc_total",
        label="SOI EITC total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "eitc_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="refundable_ctc_total",
        label="Refundable CTC total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "refundable_ctc_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="ctc_total",
        label="Child Tax Credit total",
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "ctc_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="aca_marketplace",
        label="ACA marketplace spending and enrollment",
        accepted_families=("cms_aca",),
        min_matches=2,
    ),
    TargetCoverageRequirement(
        requirement_id="medicaid_enrollment",
        label="Medicaid enrollment",
        accepted_families=("cms_medicaid",),
        required_metadata=(("target_role", "medicaid_enrollment"),),
    ),
    TargetCoverageRequirement(
        requirement_id="chip_enrollment",
        label="CHIP enrollment",
        accepted_families=("cms_medicaid",),
        required_metadata=(("target_role", "chip_enrollment"),),
    ),
    TargetCoverageRequirement(
        requirement_id="medicaid_chip_enrollment",
        label="Medicaid and CHIP combined enrollment",
        accepted_families=("cms_medicaid",),
        required_metadata=(("target_role", "medicaid_chip_enrollment"),),
    ),
    TargetCoverageRequirement(
        requirement_id="medicare_part_b_premium_total",
        label="Medicare Part B premium income from enrollees",
        accepted_families=("cms_medicare",),
        required_metadata=(("target_role", "medicare_part_b_premium_total"),),
    ),
    TargetCoverageRequirement(
        requirement_id="state_income_tax",
        label="State individual income tax collections",
        accepted_families=("state_income_tax",),
        required_metadata=(("target_role", "state_income_tax"),),
        min_matches=44,
    ),
    TargetCoverageRequirement(
        requirement_id="population_age_national",
        label="Census PEP national population by age",
        accepted_families=("census_population",),
        required_metadata=(
            ("target_role", "population_age"),
            ("geography_scope", "national"),
        ),
        min_matches=18,
    ),
    TargetCoverageRequirement(
        requirement_id="population_age_state",
        label="Census PEP state population by age",
        accepted_families=("census_population",),
        required_metadata=(
            ("target_role", "population_age"),
            ("geography_scope", "state"),
        ),
        min_matches=918,
    ),
    *(spec.coverage_requirement() for spec in US_JCT_TAX_EXPENDITURE_REFORMS),
)

US_FISCAL_MACRO_REALISM_BANDS: dict[str, tuple[float, float]] = {
    "federal_income_tax_to_gdp": (0.07, 0.11),
    "agi_to_gdp": (0.50, 0.70),
    "spm_below_threshold_rate": (0.06, 0.18),
}
