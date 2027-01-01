"""US fiscal target-profile requirements and declared target facts.

JCT tax-expenditure rows must be computed from simple neutralization reforms:
run baseline income tax, neutralize one provision, run income tax again, and
use ``reform_income_tax - baseline_income_tax`` as the per-household
calibration row. This avoids treating tax expenditures as ordinary aggregate
columns.
"""

from __future__ import annotations

import enum
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources import files
from itertools import pairwise
from typing import Any, Literal

from microcosm.build.cross_grain import CONTROL_KEY, FACTOR_KEY
from microcosm.build.gates import TargetCoverageRequirement
from microcosm.build.ledger_cells import (
    LedgerRowConflictError,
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
    target_spec_from_ledger_reference,
)
from microcosm.build.target_adjustments import (
    PublishedTotal,
    Rescale,
    SumOfRows,
    adjust,
    as_adjusted,
    saved,
    with_period,
)
from microcosm.build.target_holdouts import ROLE_SCORED_ONLY
from microcosm.build.target_invariants import Block, require_target_invariants
from microcosm.build.us_runtime.congressional_district_vintage import (
    CENSUS_DELEGATE_DISTRICT,
    congressional_district_plan_prefix_of_id,
    prepare_congressional_district_vintage_crosswalk,
    translate_congressional_district_facts_to_current_vintage,
)
from microcosm.build.us_runtime.cross_grain_declarations import (
    COUNTY_ACS_HOUSEHOLDS,
    COUNTY_SOI,
    DISTRICT_AGE,
    DISTRICT_POPULATION,
    DISTRICT_SOI,
    NATIONAL_AGI_CLASSES,
    STATE_AGI_BANDS,
    NationalSoiNesting,
    NationalSoiPair,
    load_us_cross_grain_declarations,
    us_bridge_closure_rtol,
    us_county_soi_nesting,
    us_derived_closure_rtol,
    us_district_soi_nesting,
    us_national_soi_nesting,
    us_partition_relation,
    us_pass_grains,
    us_population_nesting,
    us_state_agi_band_partition,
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
    FIXED_LOSS_LIMIT_ALIGNMENT,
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
from microcosm.data.us_engine_variables import SOI_NET_INCOME_LESS_LOSS_VARIABLES

__all__ = [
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
    "US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES",
    "US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS",
    "US_FISCAL_LEDGER_PARITY_REGISTRY",
    "US_FISCAL_LEDGER_PARITY_REPORT",
    "GIFT_COMPARISONS",
    "ITEMIZED_AGI_BANDS",
    "TOP_CHARITY_AMOUNT",
    "US_JCT_TAX_EXPENDITURE_REFORMS",
    "US_JCT_TAX_EXPENDITURE_TARGET_SPECS",
    "US_JCT_TAX_EXPENDITURE_TARGET_REFERENCES",
    "SOI_DIFFERENCE_CONCEPTS",
    "SOI_NET_INCOME_LESS_LOSS_VARIABLES",
    "SOI_VARIABLE_MAP",
    "UnregisteredSoiNetIncomeLessLossFamilyError",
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
    "require_national_pension_deduction",
    "soi_difference_concept_values",
    "us_fiscal_target_exclusion_receipt",
    "us_state_age_band_population_totals",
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

# The district files also carry health and IRA measures. Only the national
# Table 1.4 totals can bind here. An IRA count waits until a build shows how
# well the survey rows' joint IRA and workplace-plan draw fits. A 2024 build
# takes tax year 2023, the latest published. Move the year when 2024 arrives.
_PENSION_DEDUCTION = "self_employed_pension_contribution_ald"
_PENSION_TOTAL_2023 = f"irs_soi.ty2023.table_1_4.all.{_PENSION_DEDUCTION}"
_NATIONAL_TABLE_1_4_DEDUCTIONS = frozenset(
    {
        _PENSION_DEDUCTION,
        "self_employed_health_insurance_ald",
        "self_employed_health_insurance_ald_returns",
        "ira_deduction_amount",
    }
)

# The district file uses the same measure ids. Only these four national
# totals in Historic Table 2 supply education credits for the 2024 build.
_HISTORIC_TABLE_2 = "irs_soi.ty2023.historic_table_2.us"
_EDUCATION_CREDIT_TOTALS = {
    measure: f"{_HISTORIC_TABLE_2}.all.{measure}"
    for measure in (
        "nonrefundable_education_credit_amount",
        "nonrefundable_education_credit_returns",
        "refundable_education_credit_amount",
        "refundable_education_credit_returns",
    )
}


#: Declared in ``us/fiscal_target_registers.json`` (``soi_variables``), with the notes on its entries.
SOI_VARIABLE_MAP: dict[str, str] = us_fiscal_target_register("soi_variables")

#: Declared in ``us/fiscal_target_registers.json`` (``soi_base_variable_overrides``).
_SOI_BASE_VARIABLE_OVERRIDES: dict[str, tuple[str, ...]] = us_fiscal_target_register(
    "soi_base_variable_overrides"
)

#: Declared in ``us/fiscal_target_registers.json`` (``soi_difference_concepts``),
#: with the notes on its entries: SOI concepts that no single locked
#: PolicyEngine-US variable carries, each as ``(minuend, subtrahend)``. A tax
#: unit's value is :func:`soi_difference_concept_values` of the two, which the
#: release tool (``tools/build_us_fiscal_refresh_release.py``) materializes. A
#: concept here is never also a ``SOI_VARIABLE_MAP`` key (microcosm#1539).
SOI_DIFFERENCE_CONCEPTS: dict[str, tuple[str, str]] = us_fiscal_target_register(
    "soi_difference_concepts"
)


def soi_difference_concept_values(minuend, subtrahend):
    """A ``SOI_DIFFERENCE_CONCEPTS`` concept per tax unit.

    The value is ``minuend - subtrahend`` floored at zero and rounded half up
    to whole dollars, as Form 1040 computes line 22 from lines 18 and 21 and
    lets filers round. Both arguments hold one value per tax unit, in the same
    order. The release tool reads the result as every SOI column's value, so
    a returns row counts a unit exactly when its rounded value reaches $1.
    """

    import numpy as np

    minuend = np.asarray(minuend, dtype=np.float64)
    subtrahend = np.asarray(subtrahend, dtype=np.float64)
    if minuend.shape != subtrahend.shape:
        raise ValueError(
            "A SOI difference concept takes one minuend and one subtrahend value "
            f"per tax unit; got shapes {minuend.shape} and {subtrahend.shape}."
        )
    return np.floor(np.maximum(minuend - subtrahend, 0.0) + 0.5)


#: The return line each net-income-(less-loss) concept reports, stamped on its
#: specs as ``soi_source_concept``.
_SOI_NET_INCOME_LESS_LOSS_SOURCE_CONCEPTS: dict[str, str] = {
    "business_net_income_less_loss": (
        "form_1040_schedule_1_line_3_net_income_less_loss"
    ),
    "partnership_and_s_corp_net_income_less_loss": (
        "schedule_e_line_32_net_income_less_loss"
    ),
    "rent_and_royalty_net_income_less_loss": (
        "schedule_e_line_26_net_income_less_loss"
    ),
}
#: The SOI record-set families reviewed to publish the net-income-(less-loss)
#: columns under the ``schedule_c_income_*``, ``partnership_scorp_income_*``
#: and ``rental_royalty_income_*`` ids. A fact with one of those ids from any
#: other family refuses the compile, because the same id could name a one-sided
#: column there (microcosm#1035 is the capital-gains case of one id naming two
#: IRS measures).
_SOI_NET_INCOME_LESS_LOSS_FAMILIES = frozenset(
    {"historic_table_2", "congressional_district"}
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
#: The partition of a state's all-returns row by its Historic Table 2 AGI
#: bands (microcosm#940), as ``us/cross_grain_declarations.json`` declares it.
_SOI_STATE_AGI_BANDS = us_state_agi_band_partition()
_NATIONAL_CLASSES = us_state_agi_band_partition(NATIONAL_AGI_CLASSES)
_NATIONAL_CLASS_FLAG = "requires_national_agi_class_rebase"
NATIONAL_AGI_CLASS_EDGES = (
    _NATIONAL_CLASSES.binding_lower_bound,
    200_000,
    500_000,
    1_000_000,
    1_500_000,
    2_000_000,
    5_000_000,
    10_000_000,
    math.inf,
)
#: Lowest AGI edge a state Historic Table 2 band may have to bind
#: (microcosm#940). SOI counts and amounts use ``files_return_for_aca_ptc``,
#: including PTC-only filers (microcosm#1644). Keep this floor and the
#: national size-of-AGI floor (microcosm#958) until we measure a build
#: with the filer mask.
US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND = _SOI_STATE_AGI_BANDS.binding_lower_bound
_SOI_STATE_AGI_BAND_MEASURES = frozenset(_SOI_STATE_AGI_BANDS.measures)
#: The period-stripped record set prefix of a state's AGI bands.
_SOI_STATE_AGI_BAND_RECORD_SET_PREFIX = _SOI_STATE_AGI_BANDS.member_record_set_prefix
#: The flag of a band that binds. A release requirement reads it.
_SOI_STATE_AGI_BAND_REBASE_FLAG = "requires_state_agi_band_rebase"
# Only these national Schedule A measures use the published income shares.
# The amount decides which bands also support a return count.
_ITEMIZED_AGI_COUNTS = {
    "medical_dental_expense_amount": "medical_dental_expense_returns",
    "charitable_amount": "charitable_returns",
    "real_estate_taxes_amount": "real_estate_taxes_claims",
    "itemized_deductions_amount": "itemized_deductions_returns",
    "limited_state_local_taxes_amount": "limited_state_local_taxes_returns",
}
# The data holds no gambling losses or other miscellaneous deductions, which the
# published totals include. Dollar bands of the total would make other lines
# rise to fill that gap. Only return counts bind by income band. The
# national and state dollar totals still bind.
_ITEMIZED_AGI_AMOUNTS_LEFT_OUT = {
    "itemized_deductions_amount": (
        "The data lacks gambling losses and other miscellaneous deductions, "
        "which this amount includes."
    ),
}
_ITEMIZED_AGI_MIN_SHARE = 0.02
_ITEMIZED_AGI_TOTAL_RTOL = 0.005
ITEMIZED_AGI_BANDS = "national_itemized_agi_bands"
_ITEMIZED_TOTALS = "irs_soi.ty2023.table_2_1.itemized_all_returns"
_CHARITY_CLASSES = "irs_soi.ty2023.table_2_1.itemized_charitable_by_agi"
_CHARITY_MEASURES = ("charitable_amount", "charitable_returns")
# Each tuple ends one band and lists the upper edges of its Table 2.1 classes.
# The first class straddles the first Historic Table 2 cut at one dollar.
_CHARITY_BANDS = (
    ("under_10k", (5_000, 10_000)),
    ("10k_to_25k", (15_000, 20_000, 25_000)),
    ("25k_to_50k", (30_000, 35_000, 40_000, 45_000, 50_000)),
    ("50k_to_75k", (55_000, 60_000, 75_000)),
    ("75k_to_100k", (100_000,)),
    ("100k_to_200k", (200_000,)),
    ("200k_to_500k", (500_000,)),
    ("500k_to_1m", (1_000_000,)),
    ("1m_to_10m", (1_500_000, 2_000_000, 5_000_000, 10_000_000)),
    ("10m_plus", (math.inf,)),
)
TOP_CHARITY_AMOUNT = f"{_CHARITY_CLASSES}.10m_plus.charitable_amount"
GIFT_COMPARISONS = "national_gift_comparisons"
_GIFT_MEASURES = frozenset(
    f"charitable_{kind}_{basis}"
    for kind in ("cash", "noncash")
    for basis in ("amount", "returns")
)
_GIFT_NOTE = (
    "These are the year's gifts before percentage limits and before carryovers. "
    "Cash and noncash gifts plus carryovers exceeded the deduction by 30% in 2023. "
    "Do not add them to compare with the deduction."
)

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
#: The mask that each SOI table universe implies on the ``irs_soi`` slice. A
#: universe is read only through its mask: where the mask is set on a row
#: (:func:`_soi_reference_from_fact`) and where a row is a total of its
#: quantity (:func:`_soi_row_key`). A Table 2.1 row over
#: itemized returns and a Historic Table 2 row over all returns of a
#: Schedule A item both carry ``itemized_only``, so they bind one quantity.
#: A universe that is not here (returns excluding dependents) implies a mask
#: the slice cannot apply, so its rows total nothing (microcosm#1760).
_SOI_UNIVERSE_MASKS: Mapping[str, Mapping[str, str]] = {
    "all_returns": {},
    "itemized_returns": {"itemized_only": "true"},
}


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

#: Declared in ``us/fiscal_target_registers.json`` (``scored_only_district_measures``): the measures of an IRS SOI congressional-district file whose district rows compile and nest but never train, each with its reason and references (microcosm#1731). The compile does not read it: the ACS local release's ``state_cd`` district pass gives their rows the scored-only role.
US_FISCAL_TARGET_SCORED_ONLY_DISTRICT_MEASURES: dict[
    str, tuple[str, tuple[str, ...]]
] = us_fiscal_target_register("scored_only_district_measures")

#: Declared in ``us/fiscal_target_registers.json`` (``partial_year_record_sets``): the prefixes of the IRS SOI record set families whose facts count a part of a year, each with its reason (microcosm#1760).
US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS: dict[str, str] = us_fiscal_target_register(
    "partial_year_record_sets"
)


@dataclass(frozen=True)
class SimpleTaxExpenditureReform:
    """A JCT target row backed by one simple neutralization reform.

    The builder implementation should construct a PolicyEngine reform that
    calls ``neutralize_variable(neutralized_variable)``, calculate
    ``income_tax`` under both baseline and reform, and measure the
    household-level delta ``reform - baseline``. A scored-only row has
    no weight in calibration.
    """

    target_name: str
    neutralized_variable: str
    measure: str
    period: int | str
    source: str = ""
    kind: TaxExpenditureReformKind = "neutralize_variable"
    output_variable: str = "income_tax"
    matrix_row: TaxExpenditureMatrixRow = "reform_minus_baseline_income_tax"
    scored_only_reason: str = ""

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
            scored_only_reason=(
                reference.metadata["concept_note"]
                if reference.metadata.get("role") == ROLE_SCORED_ONLY
                else ""
            ),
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
                "measured as income_tax(reform) - income_tax(baseline)."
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


#: The ACS 2024 1-year age bands of each 119th-Congress district (table
#: S0101): eighteen five-year bands, 0 to 4 up to 85 and over, for every
#: district, DC's seat and Puerto Rico's (microcosm#1731). The ACS local-area
#: release binds them as shares of their state's Census Vintage 2025 groups,
#: so they bind only with ``district_age_band_targets``.
US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID = (
    "census_acs.s0101.congressional_district_age.v1"
)


def is_us_district_age_band_fact(fact: object) -> bool:
    """Whether ``fact`` is an ACS district age-band count (S0101)."""

    return (
        _str_at(fact, "layout", "record_set_spec_id")
        == US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID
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
    district_age_band_targets: bool = False,
    student_loan_targets: bool = False,
    national_agi_class_targets: bool = False,
    attainment_targets: bool = False,
    county_facts: Iterable[Mapping[str, Any]] | None = None,
    population_ladder: object | None = None,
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
        district_age_band_targets: Compile the ACS 2024 1-year age bands of
            each 119th-Congress district (S0101,
            ``US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID``) as ``census_population``
            targets, each a share of its state's Census Vintage 2025 age
            groups (:func:`target_nesting.nest_district_age_bands`,
            microcosm#1731), so it needs ``state_age_band_targets``. The ACS
            local-area release sets it; without it the compile drops those
            facts before it selects references, as it drops the Vintage 2025
            groups.
        national_agi_class_targets: Bind national Table 1.1 shares from $100k.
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
        county_facts: The rows of the pinned county facts
            (``us/chronicle_county_facts.json``), which a run passes only
            when a mode selects county rows (microcosm#922). The one call
            then adds the county tier: the county SOI rows as shares of
            their state rows, and the ACS households rows
            (:func:`target_nesting.nest_soi_levels`). A county row is a
            child, so every target that the compile makes without them has
            the same value with them (microcosm#1760, ruling 5).
        population_ladder: The PUMA ladder's district and county populations
            (:class:`target_nesting.LadderPopulations`), which a local run
            passes with ``district_age_band_targets``. The one call then adds
            the population tier (decision 4 of microcosm#1760): each state's
            total, the sum of its Census PEP age rows; each district's row,
            the sum of its ACS age bands as they nest in the state's age
            groups (the ruling of 15 December 2026 on microcosm#2036); and
            the ladder's county rows as shares of the total. These rows are
            children too, and a national build passes no ladder.
    """
    if district_age_band_targets and not state_age_band_targets:
        raise ValueError(
            "district_age_band_targets needs state_age_band_targets: the ACS "
            "district age bands are shares of their state's Census Vintage 2025 "
            "age groups (microcosm#1731)."
        )
    if population_ladder is not None and not district_age_band_targets:
        raise ValueError(
            "population_ladder needs district_age_band_targets: a district's "
            "population row is the sum of its ACS age bands as they nest in its "
            "state's Census age groups (microcosm#2036), and no district row "
            "falls back on the ladder's populations."
        )
    materialized_facts = _without_source_column_concept_exclusions(tuple(facts))
    # The crosswalk puts the district facts on the current plan, and names the
    # districts of each state, which the district rows of a state nest in.
    crosswalk = None
    if congressional_district_vintage_crosswalk is not None:
        # One read: the crosswalk may be a one-shot iterable of rows.
        crosswalk = prepare_congressional_district_vintage_crosswalk(
            congressional_district_vintage_crosswalk
        )
        materialized_facts = translate_congressional_district_facts_to_current_vintage(
            materialized_facts,
            crosswalk,
        )
    reference_facts = tuple(
        fact
        for fact in materialized_facts
        if (state_age_band_targets or not is_us_state_age_band_fact(fact))
        and (district_age_band_targets or not is_us_district_age_band_fact(fact))
    )
    national_rows = {}
    if national_agi_class_targets:
        national_rows = _national_class_rows(reference_facts, target_period)
        # Even same-year bands must pass the whole-table selection below.
        reference_facts = tuple(
            fact for fact in reference_facts if not _national_class_fact(fact)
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
        *_national_class_references(national_rows, target_period),
    )
    registry = compile_ledger_target_references(
        materialized_facts,
        references,
        country="us",
    )
    if national_rows:
        registry = TargetRegistry(
            [
                _without_agi_aliases(spec)
                if spec.metadata.get(_NATIONAL_CLASS_FLAG) == "true"
                else spec
                for spec in registry.specs
            ],
            country=registry.country,
        )
    if student_loan_plan is not None:
        # FSA references resolve at their own reference quarter; the plan
        # moves them to the build period at their reconciled values
        # (microcosm#1074), before any pass that reads periods or ages.
        registry = apply_fsa_student_loan_plan(
            registry, student_loan_plan, target_period=target_period
        )
    # From here to the end of the compile each target holds its source value
    # and its rescales (review of microcosm#1791, step 3): a pass changes a
    # value only by a typed rescale, and a row takes one control. The FSA
    # plan's values are the sources of its rows.
    registry = _with_typed_adjustments(registry)
    registry = _uprate_cross_period_eitc_decompositions(registry)
    registry = _with_derived_chip_enrollment_targets(registry)
    registry = _without_m_chip_state_chip_enrollment_targets(registry)
    registry = _with_derived_cms_aca_aptc_targets(
        registry,
        materialized_facts,
        target_period=target_period,
    )
    # The derived CHIP and APTC rows are new targets: their values are their
    # sources.
    registry = _with_typed_adjustments(registry)
    registry = _without_stale_soi_ptc_targets_superseded_by_cms_aca(registry)
    # The district age bands nest first: with the ladder, the one call makes
    # each district's population row as the sum of its nested bands
    # (microcosm#2036). The call passes the bands as they are.
    if district_age_band_targets:
        registry = _nest_district_age_bands(registry, crosswalk=crosswalk)
    # One call reconciles the SOI country, state and district rows, and the
    # state AGI bands, which are shares of the state total as it binds: a band
    # follows its state total onto the newer national level.
    registry = _nest_soi_levels(
        registry,
        materialized_facts,
        national_rows=national_rows,
        crosswalk=crosswalk,
        county_facts=county_facts,
        target_period=target_period,
        population_ladder=population_ladder,
    )
    # Fixes 1 and 3 of the quantities bound twice (ruled 4 December 2026): of
    # the national SOI rows that bind one column, a row over a universe that
    # the slice cannot apply leaves beside a row over one that it applies, and
    # a row of the earned income credit leaves beside the Table 2.5 row.
    registry = _one_national_soi_row_per_quantity(registry)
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
    # Age the gift comparisons like other SOI dollars. Counts stay at source.
    if str(target_period) == "2024":
        registry = _with_gift_comparisons(registry, materialized_facts, target_period)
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
    # Only the binding national totals age. Divide their final values among
    # the published bands before checking the period and column contracts.
    registry = _with_itemized_agi_bands(
        registry, materialized_facts, target_period=target_period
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
    parents = {
        spec.metadata[key]
        for spec in registry.specs
        for key in ("cross_grain_parent", "itemized_agi_parent")
        if spec.metadata.get(key)
    }

    def prefer(spec: TargetSpec) -> tuple[bool, ...]:
        # Keep the named total so its bands still share its loss budget.
        return (spec.name not in parents, *_dropped_by_solve_filters(spec))

    specs = one_target_per_ledger_cell(registry.specs, prefer=prefer)
    # Apply the same preference when distinct cells bind the same column.
    from microcosm.build.us_runtime.ledger_filter_rules import us_target_quantity

    specs = one_target_per_ledger_cell(specs, prefer=prefer, cell=us_target_quantity)
    # Partial feeds can omit pensions. If the series is present, neither
    # an income band nor an earlier year can replace the required total.
    if str(target_period) == "2024" and any(
        _measure_id(fact) == _PENSION_DEDUCTION for fact in reference_facts
    ):
        require_national_pension_deduction(specs)
    # The invariants of the registry, with one error for all (review of
    # microcosm#1791, step 5): each value is its source value times its
    # factors; each nested district, county (SOI and ACS households) or
    # population block still adds up to its state row after every pass that
    # ran after the nesting (the AGI
    # bands, the restamps and aging); a column bound at two levels is tied
    # across them; and each column has one target.
    require_us_target_invariants(specs)
    # The saved targets: the metadata that records each rescale is already in
    # place, so the saved registry has the bytes it had before the types.
    return TargetRegistry([saved(spec) for spec in specs], country=registry.country)


#: The metadata key of a national SOI row that names the rows of its
#: quantity that left beside it, each with its fix (fixes 1 and 3).
SUPERSEDED_NATIONAL_ROWS_KEY = "superseded_national_soi_rows"


def _one_national_soi_row_per_quantity(registry: TargetRegistry) -> TargetRegistry:
    """Fixes 1 and 3 of the quantities bound twice (ruled by María on 4
    December 2026, microcosm#1760).

    Of the national SOI rows that bind one column
    (:func:`~microcosm.build.us_runtime.ledger_filter_rules.us_target_quantity`)
    and give different values:

    - **fix 1:** a row over a universe that the slice cannot apply (Table 4.3,
      the returns excluding dependents) leaves beside a row over a universe
      that it applies (:data:`_SOI_UNIVERSE_MASKS`);
    - **fix 3:** a row of the earned income credit leaves beside the row of
      the table of the credit's decomposition (Table 2.5), which holds the
      national level of the credit.

    A row that a declared pair names as its control never leaves (the
    taxable interest rows of Table 4.3).

    Each row that stays names the rows that left
    (:data:`SUPERSEDED_NATIONAL_ROWS_KEY`). Rows of one value are left to
    the rule of one target for each cell (fix 4), and rows that still give
    two values refuse there.
    """

    from microcosm.build.us_runtime.ledger_filter_rules import us_target_quantity

    specs = registry.specs
    pass_id = us_national_soi_nesting().pass_id
    controls = {
        spec.metadata.get("cross_grain_parent")
        for spec in specs
        if spec.metadata.get("cross_grain_control", "").startswith(f"{pass_id}:")
    }
    groups: dict[tuple, list[int]] = {}
    for index, spec in enumerate(specs):
        if (
            spec.family == "irs_soi"
            and spec.metadata.get("ledger_geography_level") == "country"
        ):
            quantity = us_target_quantity(spec)
            if quantity is not None:
                groups.setdefault(quantity, []).append(index)
    leaving: dict[int, str] = {}
    staying: dict[int, list[str]] = {}
    for positions in groups.values():
        if len(positions) < 2 or values_agree(specs[i].value for i in positions):
            continue
        # A row that a declared pair names as its control never leaves.
        free = [i for i in positions if specs[i].name not in controls]
        rules: dict[int, str] = {}
        if any(_soi_universe_applied(specs[i]) for i in positions):
            for i in free:
                if not _soi_universe_applied(specs[i]):
                    rules[i] = "fix_1_universe"
        if any(_is_of_eitc_decomposition_table(specs[i]) for i in positions):
            for i in free:
                if specs[i].metadata.get(
                    "variable"
                ) == "eitc" and not _is_of_eitc_decomposition_table(specs[i]):
                    rules[i] = "fix_3_eitc_level"
        kept = [i for i in positions if i not in rules]
        if not rules or not kept:
            continue
        leaving.update(rules)
        for i in kept:
            staying.setdefault(i, []).extend(
                f"{rule}:{_fact_id(specs[j])}" for j, rule in sorted(rules.items())
            )
    if not leaving:
        return registry
    return TargetRegistry(
        [
            replace(
                spec,
                metadata={
                    **spec.metadata,
                    SUPERSEDED_NATIONAL_ROWS_KEY: ",".join(sorted(staying[index])),
                },
            )
            if index in staying
            else spec
            for index, spec in enumerate(specs)
            if index not in leaving
        ],
        country=registry.country,
    )


def _soi_universe_applied(spec: TargetSpec) -> bool:
    """Whether the slice applies the universe of an SOI row."""

    return spec.metadata.get("soi_return_universe") in _SOI_UNIVERSE_MASKS


def _fact_id(spec: TargetSpec) -> str:
    return spec.metadata.get("ledger_source_record_id") or spec.name


def _with_typed_adjustments(registry: TargetRegistry) -> TargetRegistry:
    """Give each plain target a typed record, with its value as its source."""

    return TargetRegistry(
        [as_adjusted(spec) for spec in registry.specs], country=registry.country
    )


#: The rank of each US level in I2 of the invariant check: a district and a
#: county are both below their state.
_US_LEVEL_RANK = {"country": 0, "state": 1, "congressional_district": 2, "county": 2}
#: The fields of a target's column that say where it is.
_PLACE_FIELDS = frozenset({"state_fips", "congressional_district_geoid", "county_fips"})


def require_us_target_invariants(specs: Sequence[TargetSpec]) -> None:
    """The shared invariant check, with what only the US knows.

    The US passes its column (``us_target_quantity`` of
    :mod:`~microcosm.build.us_runtime.ledger_filter_rules`), the blocks of its
    nesting passes, the level of each target and the relations that
    ``us/cross_grain_declarations.json`` declares (:func:`us_level_relation`).
    """

    from microcosm.build.us_runtime.ledger_filter_rules import us_target_quantity

    declared = load_us_cross_grain_declarations()

    def column(spec: TargetSpec) -> tuple[tuple[str, str], ...] | None:
        quantity = us_target_quantity(spec)
        if quantity is None:
            return None
        return tuple(field for field in quantity if field[0] not in _PLACE_FIELDS)

    require_target_invariants(
        specs,
        cell=us_target_quantity,
        blocks=_us_target_blocks(specs),
        column=column,
        rank=lambda spec: _US_LEVEL_RANK.get(_us_level(spec)),
        relation=lambda spec, higher: us_level_relation(spec, higher, declared),
    )


def _us_level(spec: TargetSpec) -> str | None:
    """A target's level: its fact's, or the one its pass gave it."""

    metadata = spec.metadata
    return metadata.get("ledger_geography_level") or metadata.get("geography_level")


def _us_target_blocks(specs: Sequence[TargetSpec]) -> list[Block]:
    """The blocks of the nesting passes: the district and county SOI blocks,
    the ACS households blocks and the population blocks, each with its
    declared tolerance."""

    from microcosm.build.us_runtime import target_nesting

    blocks = []
    for what, rtol, closure, sum_key in (
        (
            "SOI district",
            us_district_soi_nesting().closure_rtol,
            target_nesting.district_block_closure,
            "district_sum",
        ),
        (
            "SOI county",
            us_county_soi_nesting().closure_rtol,
            target_nesting.county_block_closure,
            "county_sum",
        ),
        (
            "ACS households",
            us_derived_closure_rtol(COUNTY_ACS_HOUSEHOLDS),
            target_nesting.households_block_closure,
            "county_sum",
        ),
        (
            "population",
            us_population_nesting().closure_rtol,
            target_nesting.population_block_closure,
            "lower_sum",
        ),
        (
            "ACS district age",
            us_bridge_closure_rtol(DISTRICT_AGE),
            target_nesting.district_age_block_closure,
            "district_sum",
        ),
    ):
        for entry in closure(specs, rtol=rtol):
            level = f" ({entry['level']})" if "level" in entry else ""
            blocks.append(
                Block(
                    block_id=f"{what} block of {entry['parent']}{level}",
                    parent_value=entry["parent_value"],
                    member_sum=float(entry[sum_key]),
                    rtol=rtol,
                )
            )
    return blocks


def us_level_relation(
    spec: TargetSpec, higher: Sequence[TargetSpec], declared: Mapping[str, Any]
) -> str | None:
    """The declared relation that ties a row to the level above it, or ``None``.

    I2 of the invariant check reads it for a row that took no control. In
    ``us/cross_grain_declarations.json``:

    - a ``relations`` entry that names the row's family and role at its level
      and the family and role of a row above it (a subset, or two
      independent measurements);
    - a ``same_measurement`` entry: one file at two levels, where a row above
      is of the row's own record set family;
    - two members of partitions declared independent of each other;
    - a ``known_gaps`` entry of the family, the two levels, the role and, if
      it names them, the measures.

    A local route says that no row above binds, so it ties no row that has
    one.
    """

    metadata = spec.metadata
    family = str(spec.family)
    level = _us_level(spec)
    higher_level = _us_level(higher[0])
    role = metadata.get("target_role")
    here = f"{family}.{role}@{level}"
    above = {
        f"{row.family}.{row.metadata.get('target_role')}@{higher_level}"
        for row in higher
    }
    for relation in declared["relations"]:
        targets = [str(target) for target in relation["targets"]]
        if here in targets and not above.isdisjoint(targets):
            return f"{relation['relation']}: {' / '.join(targets)}"
    record_set_family = _soi_record_set_family(
        metadata.get("ledger_layout_record_set_id", "")
    )
    for entry in declared["same_measurement"]:
        if (
            entry["family"] == family
            and entry["lower_grain"] == level
            and entry["higher_grain"] == higher_level
            and entry.get("record_set_family") == record_set_family
            and any(
                _soi_record_set_family(
                    row.metadata.get("ledger_layout_record_set_id", "")
                )
                == record_set_family
                for row in higher
            )
        ):
            return str(entry["id"])
    for gap in declared["known_gaps"]:
        if (
            gap["family"] == family
            and level in gap["levels"]
            and gap["higher_level"] == higher_level
            and (not gap.get("roles") or role in gap["roles"])
            and (
                not gap.get("measures")
                or metadata.get("source_measure_id") in gap["measures"]
            )
        ):
            return str(gap["id"])
    return us_partition_relation(spec, higher, declared)


def _dropped_by_solve_filters(spec: TargetSpec) -> tuple[bool]:
    """Which solve filters of the declared US target sets drop a target.

    ``national_state`` (``spec/target_sets.yaml``) drops a congressional-
    district target, a row of the district file whatever its level
    (``is_congressional_district_target``). Where targets of one cell give
    one value, the compile keeps one that this filter keeps, so a surface
    that drops the other sources still has the cell (review of
    microcosm#1791).
    """

    from microcosm.data.us_critical_targets import is_congressional_district_target

    return (is_congressional_district_target(spec.name, spec.metadata),)


def require_national_pension_deduction(specs: Sequence[TargetSpec]) -> None:
    """The national 2024 build requires the pension total even if the series is absent."""

    if not any(spec.name == _PENSION_TOTAL_2023 for spec in specs):
        raise ValueError(
            "Missing the IRS Table 1.4 all-returns pension deduction for 2024 "
            f"calibration. Expected {_PENSION_TOTAL_2023}."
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

    For 2024 the receipt also lists any missing education credit totals.
    Older feeds can omit them, so their absence does not stop a build.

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
    partial_year: set[str] = set()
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
        elif _is_partial_year_soi_record_set(fact):
            partial_year.add(source_record_id)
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
    missing_credits = set(_EDUCATION_CREDIT_TOTALS.values()).difference(selected_ids)
    return {
        "target_period": str(target_period),
        **(
            {"missing_education_credit_totals": sorted(missing_credits)}
            if str(target_period) == "2024" and missing_credits
            else {}
        ),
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
            "partial_year_record_set": {
                "action": "dropped",
                "scope": "SOI facts of a listed record set family prefix, every "
                "week and vintage",
                "entries": dict(
                    sorted(US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS.items())
                ),
                "source_record_ids": sorted(partial_year),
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
    levels. Prefer active AGI-bucket EITC facts when Ledger has them, preserving
    the latest child split inside each AGI bucket. Fall back to all-return EITC
    totals when only totals are available.
    """

    target_totals = _eitc_active_totals(registry)
    target_agi_totals = _eitc_active_agi_totals(registry)
    decomposition_totals = _eitc_source_decomposition_totals(registry)
    fallback_totals = _eitc_source_total_fallbacks(registry)
    source_totals = {
        **{key: total.value for key, total in fallback_totals.items()},
        **decomposition_totals,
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
                record = {
                    "uprating_index": _eitc_agi_uprating_index(kind),
                    "uprating_from_period": source_period,
                    "uprating_to_period": str(spec.period),
                    "uprating_index_source_period": ",".join(
                        agi_uprating_group.source_periods
                    ),
                    "uprating_agi_lower_bound": _format_bound(agi_uprating_group.lower),
                    "uprating_agi_upper_bound": _format_bound(agi_uprating_group.upper),
                    "uprating_factor": _format_float(factor),
                }
                if len(agi_uprating_group.source_record_ids) == 1:
                    record["uprating_index_source_record_id"] = (
                        agi_uprating_group.source_record_ids[0]
                    )
                else:
                    record["uprating_index_source_record_ids"] = ",".join(
                        agi_uprating_group.source_record_ids
                    )
                specs.append(
                    adjust(
                        spec,
                        Rescale(
                            rule=record["uprating_index"],
                            factor=factor,
                            control=",".join(agi_uprating_group.source_record_ids),
                            denominator=SumOfRows(
                                source=(
                                    f"{kind} decomposition {source_period} AGI "
                                    f"[{_format_bound(agi_uprating_group.lower)}, "
                                    f"{_format_bound(agi_uprating_group.upper)})"
                                ),
                                value=source_total,
                            ),
                            to_period=record["uprating_to_period"],
                        ),
                        record=record,
                    )
                )
                continue

        target_total = target_totals.get(kind or "")
        source_total = source_totals.get((kind, source_period))
        if target_total is None or source_total in (None, 0):
            continue
        factor = target_total.value / source_total
        fallback = fallback_totals.get((kind, source_period))
        specs.append(
            adjust(
                spec,
                Rescale(
                    rule=_eitc_uprating_index(kind),
                    factor=factor,
                    control=target_total.source_record_id,
                    denominator=(
                        SumOfRows(
                            source=f"{kind} decomposition {source_period}",
                            value=source_total,
                        )
                        if (kind, source_period) in decomposition_totals
                        else PublishedTotal(fallback.name, fallback.value)
                    ),
                    # Value lands at the CONTROL's period; aging owns the rest.
                    to_period=target_total.source_period,
                ),
                record={
                    "uprating_index": _eitc_uprating_index(kind),
                    "uprating_from_period": source_period,
                    "uprating_to_period": target_total.source_period,
                    "uprating_index_source_period": target_total.source_period,
                    "uprating_index_source_record_id": target_total.source_record_id,
                    "uprating_factor": _format_float(factor),
                },
            )
        )
    return TargetRegistry(specs, country=registry.country)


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
    """Whether selection drops this fact: an interest slice with no own total.

    A Historic Table 2 taxable-interest slice (not the full AGI range) binds
    as a share of the US total of its own file and period, under the
    Publication 1304 control (the pair of ``us/cross_grain_declarations.json``,
    in the one call over the SOI levels). A slice whose file has no nonzero
    US total at the fact's own period has no share, so it never binds.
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


def _soi_taxable_interest_kind_from_measure(measure_id: str) -> str | None:
    if measure_id in _SOI_TOTAL_UPRATED_AMOUNT_MEASURES:
        return "amount"
    if measure_id in _SOI_TOTAL_UPRATED_RETURN_MEASURES:
        return "returns"
    return None


def _is_stale_soi_historic_taxable_interest_fact(fact: object) -> bool:
    if _source_name(fact) != "irs_soi":
        return False
    if _soi_taxable_interest_kind_from_measure(_measure_id(fact)) is None:
        return False
    return ".historic_table_2." in _str_at(fact, "layout", "record_set_id")


def _soi_row_key(spec: TargetSpec) -> tuple[str, str, str, str] | None:
    """``(level, record set family, measure id, universe)`` of an SOI row.

    ``universe`` is empty for a return universe that implies a mask
    (:data:`_SOI_UNIVERSE_MASKS`), on a row that carries that mask: a Table
    2.1 row over itemized returns measures a Schedule A item, which only
    itemizers claim, as an all-returns row does. A universe with no mask
    keeps its name (returns excluding dependents): such a row measures the
    quantity of an all-returns row only where a pair declares the bridge
    (``control_universe``). A row that does not carry the mask its universe
    implies, or whose geography fields disagree with its level, gives
    ``None``. A caller reads the keys of the record set families that it
    names, and no other.
    """

    if spec.family != "irs_soi":
        return None
    metadata = spec.metadata
    universe = str(metadata.get("soi_return_universe", "all_returns"))
    implied = _SOI_UNIVERSE_MASKS.get(universe)
    if implied is not None:
        if any(metadata.get(key) != value for key, value in implied.items()):
            return None
        universe = ""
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
        universe,
    )


def _is_soi_total(spec: TargetSpec) -> bool:
    """Whether an SOI row is a total of its universe.

    A total is a row over the whole AGI line and every filing status, with
    no other filter (a count of the returns with three or more EITC
    children is not one). Whether two totals measure one quantity is the
    caller's check (:func:`_soi_pair_quantity`).
    """

    metadata = spec.metadata
    return (
        _bounds_from_metadata(spec) == (-float("inf"), float("inf"))
        and metadata.get("filing_status") == "All"
        and not any(
            key.startswith("ledger_filter_") and str(value) != "all"
            for key, value in metadata.items()
        )
    )


def _soi_rows_and_totals(
    specs: Sequence[TargetSpec],
) -> tuple[dict[tuple[str, str, str, str], list[int]], dict[tuple, list[int]]]:
    """The positions of the SOI rows, and of the totals, by :func:`_soi_row_key`."""

    rows: dict[tuple[str, str, str, str], list[int]] = {}
    totals: dict[tuple[str, str, str, str], list[int]] = {}
    for index, spec in enumerate(specs):
        key = _soi_row_key(spec)
        if key is None:
            continue
        rows.setdefault(key, []).append(index)
        if _is_soi_total(spec):
            totals.setdefault(key, []).append(index)
    return rows, totals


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
    #: The newer national row, and no row of the state rows' own file:
    #: nothing to scale.
    CONTROL_ONLY = "no row of the state rows' own file"
    #: A control older than the state rows' own file: left as they are.
    OLDER_CONTROL = "older control"
    #: The control and the US total of the own file: the total stops binding,
    #: and every other row of the own file takes the pair's factor.
    SCALE = "scale"


@dataclass(frozen=True)
class _NationalSoiPlan:
    """The plan of one declared pair: its shape and the rows of each side.

    Indices are positions in the registry. A plan of the shape ``SCALE``
    names the rows of the own file that take the pair's factor: the state
    rows outside the declared partitions, one leg for each concept, and the
    country rows other than the total, one national part. A row below them
    (a district row, or a member of a partition of a state row) takes the
    factor through its parent, in the same call (:func:`_nest_soi_levels`).
    """

    pair: NationalSoiPair
    shape: _NationalSoiShape
    reason: str = ""
    control: int | None = None
    own_total: int | None = None
    states: tuple[int, ...] = ()
    parts: tuple[int, ...] = ()
    #: The national rows that stop binding: the own total, its declared
    #: copies, and for a concept bridge every other national row of the
    #: state rows' concept.
    retired: tuple[int, ...] = ()


def _nest_district_age_bands(
    registry: TargetRegistry, *, crosswalk: object | None
) -> TargetRegistry:
    """Nest the ACS district age bands in their states' Census age groups.

    The district age tier of the ACS local-area release (microcosm#1731,
    :func:`target_nesting.nest_district_age_bands`): each district's ACS
    S0101 bands are shares of its state's Census Vintage 2025 age groups. The
    pass records its receipt where a stage keeps the nesting receipts.
    """

    from microcosm.build.us_runtime import target_nesting

    specs, receipt = target_nesting.nest_district_age_bands(
        registry.specs,
        crosswalk=crosswalk,
        state_record_set_spec_id=US_STATE_AGE_BAND_RECORD_SET_SPEC_ID,
        district_record_set_spec_id=US_DISTRICT_AGE_BAND_RECORD_SET_SPEC_ID,
    )
    if receipt is not None:
        target_nesting.record_pass_receipt(DISTRICT_AGE, receipt)
    return TargetRegistry(specs, country=registry.country)


def _nest_soi_levels(
    registry: TargetRegistry,
    facts: tuple[object, ...],
    *,
    national_rows: Mapping | None = None,
    crosswalk: object | None,
    county_facts: Iterable[Mapping[str, Any]] | None = None,
    target_period: int | str | None = None,
    population_ladder: object | None = None,
) -> TargetRegistry:
    """Reconcile the IRS SOI country, state and district rows in one call.

    **Country to state** (microcosm#1243). For a declared pair of measures,
    Historic Table 2 gives the state rows of a quantity and a US total of the
    same tax year, and a Publication 1304 table gives a national total of the
    same quantity for the same or a newer tax year. Both national rows bound,
    and no weight vector meets both. The rule (decision 2 of microcosm#1760):
    the Publication 1304 row is the national control, each row of the state
    rows' own file keeps its share of the US total of that file, and the
    Historic Table 2 US row stops binding. The control of the state rows of
    a concept is derived, the national value times their share of their own
    file's total, and the operator divides it among them. So each state row
    takes one factor, and the state rows are not scaled to sum to the
    national row. The own file's other US rows (the AGI bands of taxable
    interest) take the same factor, as an exhaustive partition of the same
    kind of derived parent. A row lands at the control's period, and aging
    completes the remaining links from there (microcosm#488).

    A pair can declare a bridge (``us/cross_grain_declarations.json``). A
    concept bridge (row 1 of microcosm#1760, capital gains: Historic Table 2
    counts Form 1040 line 7, gain or loss, and the model measures the Table
    1.4 Schedule D taxable net gain) binds the state rows only as shares:
    every other national row of their concept stops binding, and where no
    control that is not older than them binds, no row of their concept binds
    at any level ("no control, no target", ``without_control: drop``). A
    universe bridge (row 2, taxable interest: Table 4.3 over returns
    excluding dependents) names the control's universe, which the slice
    cannot mask.

    **State to AGI bands** (row 3, microcosm#940). The declared partition of
    a state's all-returns row: :func:`_state_agi_band_partitions`.

    **State to congressional district** (microcosm#1760). The Historic Table
    2 state row is the parent of the district file's rows of its concept on
    every surface (ruled 27 Nov 2026), national ``full`` included: each
    district row keeps its share of its state and takes the state row's
    level, after the state row took its national control. A district row
    takes its parent's period, so aging gives the two one factor
    (:func:`target_nesting.children_take_parent_periods`). The rules of the
    district surface are those of :func:`target_nesting.nest_soi_levels`. A
    compile with district rows and no crosswalk refuses.

    **State to county** (microcosm#922, #1760), only with ``county_facts``.
    The county file's rows are shares of the broad Historic Table 2 state
    rows, after those took their national control, and each state's ACS
    households row is the sum of its counties. The county rows are new
    targets at the end of the registry, the SOI rows and then the households
    rows. A county SOI row takes its parent's period, as a district row does.

    **State to district and county: population** (decision 4 of
    microcosm#1760), only with ``population_ladder``. Each state's total is
    the sum of its Census PEP age rows, a new target, and the ladder's
    district and county populations are its shares. These rows come after
    the county rows.

    One call of the shared operator does every tier, top down
    (:func:`target_nesting.nest_soi_levels`). First the pass plans each pair
    into one shape (:class:`_NationalSoiShape`). A pair is left as it is when
    the registry holds no control for it, no row of its own file, or a
    control older than the state rows' own file; a pair that declares
    ``without_control: drop`` then drops every row of its concept. Where the
    control binds beside rows of the own file, the pass needs the US total of
    that file and tax year: it refuses without one, because those rows would
    keep the level of their own year under a control of another. With the
    control and the own total, the own total stops binding and every other
    row of the own file takes the pair's factor.

    The pass records what it did where a stage keeps the nesting receipts
    (:func:`target_nesting.start_nesting_receipts`): the factor of each leg
    and part, the rows that stop binding or leave, the pairs it left, the
    district surface and the band partitions.
    """

    from microcosm.build.us_runtime import target_nesting
    from microcosm.build.us_runtime.ledger_filter_rules import soi_concept_identity

    nesting = us_national_soi_nesting()
    specs = registry.specs
    plans = _plan_national_soi_pairs(nesting, specs)
    # No control, no target: the rows of a concept that binds only as shares
    # of a control leave where no control binds.
    dropping = {
        plan.pair.source_concept: plan
        for plan in plans
        if plan.shape is not _NationalSoiShape.SCALE and plan.pair.drops_without_control
    }
    dropped_without_control: list[dict[str, Any]] = []
    if dropping:
        clashes = sorted(
            plan.pair.lower_measure
            for plan in plans
            if plan.shape is _NationalSoiShape.SCALE
            and plan.pair.source_concept in dropping
        )
        if clashes:
            raise ValueError(
                f"SOI pairs {clashes} scale rows of a concept that another pair "
                "drops for want of a control; one concept has one control."
            )
        gone = Counter(
            str(spec.metadata.get("ledger_source_concept"))
            for spec in specs
            if spec.family == "irs_soi"
            and spec.metadata.get("ledger_source_concept") in dropping
        )
        dropped_without_control = [
            {
                "measure": dropping[concept].pair.lower_measure,
                "concept": concept,
                "reason": dropping[concept].reason or dropping[concept].shape.value,
                "rows": count,
            }
            for concept, count in sorted(gone.items())
        ]
        specs = tuple(
            spec
            for spec in specs
            if not (
                spec.family == "irs_soi"
                and spec.metadata.get("ledger_source_concept") in dropping
            )
        )
        plans = _plan_national_soi_pairs(nesting, specs)
    left = [
        {"measure": plan.pair.lower_measure, "reason": plan.reason}
        for plan in plans
        if plan.shape
        in (
            _NationalSoiShape.NO_CONTROL,
            _NationalSoiShape.CONTROL_ONLY,
            _NationalSoiShape.OLDER_CONTROL,
        )
    ]
    scaled = [plan for plan in plans if plan.shape is _NationalSoiShape.SCALE]
    partitions, band_gone, band_receipt = _state_agi_band_partitions(specs, facts)
    partition_receipts = [band_receipt]
    if national_rows:
        classes, gone, receipt = _state_agi_band_partitions(
            specs, facts, national_rows=national_rows
        )
        partitions.extend(classes)
        band_gone.update(gone)
        partition_receipts.append(receipt)

    def share_leg(plan: _NationalSoiPlan, concept: str, rows: Sequence[int]):
        control, own = specs[plan.control], specs[plan.own_total]
        return target_nesting.ShareLeg(
            concept=concept,
            control_name=control.name,
            control_value=control.value,
            total_name=own.name,
            total_value=own.value,
            rows=tuple(rows),
        )

    legs: list[target_nesting.ShareLeg] = []
    parts: list[target_nesting.ShareLeg] = []
    for plan in scaled:
        # One leg for each concept of the state rows: the total, and each
        # slice (an AGI band of taxable interest).
        by_concept: dict[tuple[str, ...], list[int]] = {}
        for index in plan.states:
            by_concept.setdefault(soi_concept_identity(specs[index]), []).append(index)
        for identity, rows in by_concept.items():
            total = _is_soi_total(specs[rows[0]])
            legs.append(
                share_leg(
                    plan, plan.pair.lower_measure if total else "|".join(identity), rows
                )
            )
        if plan.parts:
            parts.append(
                share_leg(plan, f"{plan.pair.lower_measure}|country", plan.parts)
            )
    levels = target_nesting.nest_soi_levels(
        specs,
        legs,
        crosswalk=crosswalk,
        national_parts=parts,
        state_partitions=partitions,
        county_facts=county_facts,
        target_period=target_period,
        population_ladder=population_ladder,
    )
    nested = list(levels.specs)
    for index in band_gone:
        nested[index] = None
    blocks: list[dict[str, Any]] = [*levels.national, *levels.parts]
    retired: set[int] = set()
    for plan in scaled:
        control_spec, own_spec = specs[plan.control], specs[plan.own_total]
        for index in (*plan.states, *plan.parts):
            spec = nested[index]
            keys = _national_rebase_keys(
                plan,
                spec,
                float(spec.metadata[FACTOR_KEY]),
                control_spec,
                own_spec,
            )
            nested[index] = with_period(spec, keys["uprating_to_period"], record=keys)
        if not plan.states and not plan.parts:
            # With no other row of the own file, the pair's factor is the same
            # ratio, the control over the own total.
            blocks.append(
                {
                    "concept": plan.pair.lower_measure,
                    "control": control_spec.name,
                    "control_value": control_spec.value,
                    "own_total": own_spec.name,
                    "own_total_value": own_spec.value,
                    "lower_rows": 0,
                    "derived_control": None,
                    "factor": control_spec.value / own_spec.value,
                    "lower_sum_after": 0.0,
                }
            )
        retired.update(plan.retired)
    target_nesting.record_pass_receipt(
        nesting.pass_id,
        {
            "pass": nesting.pass_id,
            "derive": target_nesting.us_derivation(nesting.pass_id),
            "pairs": len(scaled),
            "legs": len(legs),
            "parts": len(parts),
            "lower_rows": sum(len(leg.rows) for leg in legs),
            "part_rows": sum(len(part.rows) for part in parts),
            "blocks": blocks,
            "left_as_they_are": left,
            "dropped_without_control": dropped_without_control,
            "retired": sorted(specs[index].name for index in retired),
        },
    )
    target_nesting.record_pass_receipt(DISTRICT_SOI, levels.district)
    for receipt in partition_receipts:
        partition = receipt["partition"]
        blocks = [row for row in levels.partitions if row["partition"] == partition]
        target_nesting.record_pass_receipt(partition, {**receipt, "partitions": blocks})
    if levels.county is not None:
        target_nesting.record_pass_receipt(COUNTY_SOI, levels.county)
        target_nesting.record_pass_receipt(COUNTY_ACS_HOUSEHOLDS, levels.households)
    if levels.population is not None:
        target_nesting.record_pass_receipt(DISTRICT_POPULATION, levels.population)
    _state_level, district_level = us_pass_grains(DISTRICT_SOI)
    _state_level, county_level = us_pass_grains(COUNTY_SOI)
    kept = target_nesting.members_take_parent_periods(
        [
            *(
                spec
                for index, spec in enumerate(nested)
                if spec is not None and index not in retired
            ),
            *levels.added,
        ],
        partition_ids=(STATE_AGI_BANDS, NATIONAL_AGI_CLASSES),
    )
    kept = target_nesting.children_take_parent_periods(kept, level=district_level)
    kept = target_nesting.children_take_parent_periods(kept, level=county_level)
    _require_bridged_concepts_bound(kept, scaled)
    return TargetRegistry(kept, country=registry.country)


def _require_bridged_concepts_bound(
    specs: Sequence[TargetSpec], scaled: Sequence[_NationalSoiPlan]
) -> None:
    """Refuse a row of a bridged concept that binds as a level of its own.

    A pair with a concept bridge binds its state rows' concept only as
    shares of its control: every row of that concept that stays must have
    taken a factor in the one call (``cross_grain_control``).
    """

    bridged = {
        plan.pair.source_concept: plan.pair
        for plan in scaled
        if plan.pair.concept_bridged
    }
    unbound = [
        spec.name
        for spec in specs
        if spec.family == "irs_soi"
        and spec.metadata.get("ledger_source_concept") in bridged
        and CONTROL_KEY not in spec.metadata
    ]
    if unbound:
        raise ValueError(
            f"{len(unbound)} IRS SOI row(s), e.g. {unbound[:3]}, measure a "
            "concept that a declared pair binds only as shares of a control "
            "of another concept, and took no factor in the one call over the "
            "SOI levels: they would bind a concept that the model does not "
            "measure."
        )


def _plan_national_soi_pairs(
    nesting: NationalSoiNesting, specs: Sequence[TargetSpec]
) -> list[_NationalSoiPlan]:
    """The plan of each declared pair, in the order of the declaration."""

    rows, totals = _soi_rows_and_totals(specs)
    members = frozenset(
        index for index, spec in enumerate(specs) if _is_state_agi_band_member(spec)
    )
    return [
        _plan_national_soi_pair(pair, nesting, specs, rows, totals, members)
        for pair in nesting.pairs
    ]


def _plan_national_soi_pair(
    pair: NationalSoiPair,
    nesting: NationalSoiNesting,
    specs: Sequence[TargetSpec],
    rows: Mapping[tuple[str, str, str, str], list[int]],
    totals: Mapping[tuple[str, str, str, str], list[int]],
    members: frozenset[int],
) -> _NationalSoiPlan:
    """Classify one pair into its shape, and check the rows that it scales.

    ``members`` are the members of the declared partitions of a state row:
    they follow their parent, and take no leg of their own.

    Refuses a pair whose rows cannot be one quantity under one control: two
    controls or two own totals, rows of the own file of two periods, rows of
    the own file with no US total of their own file and tax year, a row that
    another rule rebased, rows that bind another quantity or carry another
    publisher concept than the declared one, a factor that is zero or
    negative, and a universe bridge beside a national total of the quantity
    in the own universe of the state rows.
    """

    measure = pair.lower_measure
    own_family = nesting.lower_record_set_family
    in_states = tuple(rows.get(("state", own_family, measure, ""), ()))
    own = tuple(totals.get(("country", own_family, measure, ""), ()))
    parts = tuple(
        index
        for index in rows.get(("country", own_family, measure, ""), ())
        if index not in own
    )
    states = tuple(index for index in in_states if index not in members)
    control = tuple(
        totals.get(
            (
                "country",
                pair.control_record_set_family,
                pair.control_measure,
                pair.control_universe,
            ),
            (),
        )
    )
    # The members of a partition follow their parent (a state row of the
    # pair, or not): they hold the pair's rows, and the checks below read
    # the rows that take the pair's factor.
    lower = (*states, *parts)
    if pair.drops_without_control:
        # The rows leave by their concept where no control binds: each row of
        # the own file must carry it, or a row would stay at its own level.
        _require_pair_concept(
            measure,
            pair.source_concept,
            [specs[index] for index in (*in_states, *parts, *own)],
        )
    if not control:
        if in_states or parts or own:
            return _NationalSoiPlan(
                pair, _NationalSoiShape.NO_CONTROL, _NationalSoiShape.NO_CONTROL.value
            )
        return _NationalSoiPlan(pair, _NationalSoiShape.ABSENT)
    if not (in_states or parts or own):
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
    lower_periods = {specs[index].metadata.get("source_period", "") for index in lower}
    if len(lower_periods) > 1:
        raise ValueError(
            f"The rows of SOI measure {measure!r} below its own file's US "
            f"total are of {len(lower_periods)} periods ({sorted(lower_periods)}); "
            "latest-vintage selection keeps one."
        )
    own_period = specs[own[0]].metadata.get("source_period", "") if own else None
    if lower_periods:
        (lower_period,) = lower_periods
    else:
        lower_period = own_period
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
    if lower and own_period != lower_period:
        raise ValueError(
            f"SOI measure {measure!r}: {control_spec.name} binds "
            f"beside {len(lower)} row(s) of tax year {lower_period}, "
            "and the registry holds "
            + (
                f"the US total of their file for {own_period}"
                if own
                else "no US total of their file"
            )
            + ". The pass needs the US total of the state rows' own file and "
            "tax year to give each row of that file its share; without it "
            "those rows keep the level of their own year under a control of "
            "another."
        )
    own_spec = specs[own[0]]
    sides = [specs[index] for index in (*lower, own[0], control[0])]
    quantities = {_soi_pair_quantity(side) for side in sides}
    if len(quantities) != 1:
        raise ValueError(
            f"The rows of SOI measure {measure!r} and of its "
            f"control {pair.control_measure!r} bind {len(quantities)} "
            f"quantities ({sorted(map(str, quantities))}); a pair is one "
            "quantity."
        )
    # The publisher's concept id of each row: the concept match of a pair was
    # checked for the declared ones.
    _require_pair_concept(measure, pair.source_concept, sides[:-1])
    _require_pair_concept(measure, pair.control_concept, sides[-1:])
    if not control_spec.value * own_spec.value > 0.0:
        raise ValueError(
            f"SOI measure {measure!r}: the control "
            f"{control_spec.name} is {control_spec.value!r} and the US total "
            f"of the state rows' file, {own_spec.name}, is {own_spec.value!r}. "
            "The factor of the state rows is one over the other, so the two "
            "must be of one sign and not zero."
        )
    if pair.control_universe:
        # The bridge stands in for a national total of the state rows' own
        # universe. Where one binds outside the own file, it is the control.
        exact = sorted(
            specs[index].name
            for (level, family, _measure, universe), held in totals.items()
            if level == "country" and not universe and family != own_family
            for index in held
            if _soi_pair_quantity(specs[index]) == _soi_pair_quantity(own_spec)
            and specs[index].metadata.get("ledger_source_concept")
            == pair.source_concept
        )
        if exact:
            raise ValueError(
                f"SOI measure {measure!r} declares a universe bridge to "
                f"{pair.control_universe!r}, and the registry holds {exact}, a "
                "national total of the quantity in the state rows' own "
                "universe; declare it as the control of the pair."
            )
    copies = tuple(
        index
        for family in pair.retire_also
        for index in totals.get(("country", family, measure, ""), ())
    )
    if pair.concept_bridged:
        # The control owns the national level of the quantity, so no other
        # national row of the state rows' concept binds.
        kept = {own[0], *parts}
        copies += tuple(
            index
            for key, held in rows.items()
            if key[0] == "country"
            for index in held
            if index not in kept
            and specs[index].metadata.get("ledger_source_concept")
            == pair.source_concept
        )
    return _NationalSoiPlan(
        pair,
        _NationalSoiShape.SCALE,
        control=control[0],
        own_total=own[0],
        states=states,
        parts=parts,
        retired=tuple(dict.fromkeys((own[0], *copies))),
    )


def _require_pair_concept(
    measure: str, expected: str, held: Sequence[TargetSpec]
) -> None:
    """Refuse rows of a declared pair that carry another publisher concept."""

    concepts = {str(side.metadata.get("ledger_source_concept") or "") for side in held}
    if concepts - {expected}:
        raise ValueError(
            f"SOI measure {measure!r} is declared with the concept "
            f"{expected!r}, and its rows carry "
            f"{sorted(concept or 'no concept' for concept in concepts)}; "
            "the concept match of the pair must be checked again."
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


def _national_itemized_fact(fact: object) -> bool:
    return (
        _source_name(fact) == "irs_soi"
        and _geography_level(fact) == "country"
        and str(_period_value(fact)) == "2023"
        and _filing_status_label(_dimensions(fact).get("filing_status")) == "All"
    )


def _charity_bounds(fact: object) -> tuple[float, float]:
    """Check both spellings of each edge before using the half-open AGI mask."""
    lower, upper = map(float, _agi_bounds(fact))
    dimensions = _dimensions(fact)
    for key, edge in (("agi_lower_usd", lower), ("agi_upper_usd", upper)):
        if key in dimensions and float(dimensions[key]) != edge:
            raise ValueError(f"{_source_record_id(fact)} has a conflicting {key}.")
    edges = {">=": lower, "<": upper}
    for row in _constraint_rows(fact):
        if (
            not isinstance(row, dict)
            or "adjusted_gross_income" not in str(row.get("variable"))
            or row.get("operator") not in edges
            or float(row.get("value")) != edges.pop(row["operator"])
        ):
            raise ValueError(f"Unexpected constraint on {_source_record_id(fact)}.")
    return lower, upper


def _without_agi_aliases(spec: TargetSpec) -> TargetSpec:
    # _charity_bounds checked these two dimensions against the constraints.
    # The general filter guard still refuses them on every other table.
    metadata = dict(spec.metadata)
    metadata.pop("ledger_filter_agi_lower_usd", None)
    metadata.pop("ledger_filter_agi_upper_usd", None)
    return replace(spec, metadata=metadata)


def _gift_comparison_problem(
    table: str, measure: str, name: str, rows: Sequence[object]
) -> str:
    """Say why a gift comparison can't be measured. Empty means it can."""
    if not rows:
        return "The feed has no such national row."
    if name in US_FISCAL_TARGET_SUPPORT_EXCLUSIONS or (
        _is_all_vintage_support_exclusion(name)
    ):
        return "A reviewed exclusion covers this row."
    if len(rows) > 1:
        return "The feed has this row more than once."
    fact = rows[0]
    if _measure_id(fact) != measure or (
        _str_at(fact, "layout", "record_set_id") != table
    ):
        return "The row's table or measure doesn't match its id."
    value = _parsed_value_or_none(fact)
    if value is None or not math.isfinite(value) or value < 0:
        return "The row has no usable value."
    try:
        if table == _ITEMIZED_TOTALS:
            return "" if _is_all_income_range(fact) else "The row has an income range."
        if _charity_bounds(fact) != (10_000_000, math.inf):
            return "The row isn't the top class."
    except (TypeError, ValueError) as exc:
        return f"The row's income range is invalid. {exc}"
    return ""


def _with_gift_comparisons(
    registry: TargetRegistry, facts: tuple[object, ...], target_period: int | str
) -> TargetRegistry:
    """Measure each type of gift independently on all and top-class itemizers.

    These rows carry no loss weight, so a missing or faulty one doesn't stop a
    build. The receipt names each row left out and says why.
    """
    from microcosm.build.us_runtime import target_nesting

    rows: dict[str, list[object]] = {}
    for fact in facts:
        if _national_itemized_fact(fact):
            rows.setdefault(_source_record_id(fact), []).append(fact)
    added = []
    left_out = {}
    for table, group in ((_ITEMIZED_TOTALS, "all"), (_CHARITY_CLASSES, "10m_plus")):
        for measure in sorted(_GIFT_MEASURES):
            name = f"{table}.{group}.{measure}"
            matches = rows.get(name, [])
            problem = _gift_comparison_problem(table, measure, name, matches)
            if problem:
                left_out[name] = problem
            else:
                added.append(_gift_comparison(matches[0], table, target_period))
    target_nesting.record_pass_receipt(GIFT_COMPARISONS, {"left_out": left_out})
    if not added:
        return registry
    added.sort(key=lambda spec: spec.name)
    _check_exclusion_vintage_scope(spec.name for spec in added)
    return TargetRegistry([*registry.specs, *added], country=registry.country)


def _gift_comparison(fact: object, table: str, target_period: int | str) -> TargetSpec:
    reference = _soi_reference_from_fact(
        fact, target_period=target_period, gift_comparison=True
    )
    if reference is None:
        raise ValueError(f"Cannot map gift comparison {_source_record_id(fact)}.")
    spec = target_spec_from_ledger_reference(fact, reference, country="us")
    if table == _CHARITY_CLASSES:
        spec = _without_agi_aliases(spec)
    return as_adjusted(spec)


@dataclass(frozen=True)
class _ItemizedBand:
    name: str
    bounds: tuple[str, str]
    facts: tuple[object, ...]

    @property
    def value(self) -> float:
        return math.fsum(_numeric_value(fact) for fact in self.facts)


def _itemized_total_refusal(
    groups: Sequence[_ItemizedBand], total: float, table: str
) -> str:
    if not math.isfinite(total) or total <= 0:
        return f"{table} has no positive national total."
    if (
        abs(math.fsum(group.value for group in groups) - total)
        > _ITEMIZED_AGI_TOTAL_RTOL * total
    ):
        return f"The {table} band sum differs from the national row by over 0.5%."
    return ""


def _charity_partition(
    measure: str, classes: Sequence[object], total: float
) -> tuple[list[_ItemizedBand], str]:
    """Keep even rejected bands in the receipt. Validate before combining classes."""
    rows = []
    reason = ""
    for fact in classes:
        try:
            lower, upper = _charity_bounds(fact)
        except (TypeError, ValueError) as exc:
            reason = f"Invalid Table 2.1 class. {exc}"
            continue
        # The count breaks ties, so the sort never compares two facts.
        rows.append((lower, upper, len(rows), fact))
    rows.sort()
    lower = -math.inf
    groups = []
    for label, edges in _CHARITY_BANDS:
        upper = float(edges[-1])
        members = [(lo, hi, fact) for lo, hi, _, fact in rows if lower <= lo < upper]
        # Exact edge pairs catch gaps and overlaps inside a merged band too.
        expected = list(zip((lower, *edges[:-1]), edges, strict=True))
        if [(lo, hi) for lo, hi, _ in members] != expected:
            reason = reason or (
                f"Table 2.1 classes for {measure} have a gap, overlap or "
                f"unexpected edge in {label}."
            )
        groups.append(
            _ItemizedBand(
                f"{_CHARITY_CLASSES}.{label}.{measure}",
                (str(lower), str(upper)),
                tuple(fact for _, _, fact in members),
            )
        )
        lower = upper
    ids = {_source_record_id(fact) for fact in classes}
    member_count = sum(len(group.facts) for group in groups)
    if len(ids) != len(classes) or member_count != len(classes) or "" in ids:
        reason = reason or f"Table 2.1 has duplicate or invalid {measure} classes."
    if any(
        (value := _parsed_value_or_none(fact)) is None
        or not math.isfinite(value)
        or value < 0
        for fact in classes
    ):
        reason = f"Table 2.1 has an invalid {measure} value."
    return groups, reason or _itemized_total_refusal(
        groups, total, f"Table 2.1 {measure}"
    )


def _historic_partition(
    measure: str, facts: Sequence[object], total: float
) -> tuple[list[_ItemizedBand], str]:
    rows = {_source_record_id(fact): fact for fact in facts}
    tiling = _state_agi_band_tiling(
        ("US", measure, "2023", _HISTORIC_TABLE_2),
        (
            (
                _source_record_id(fact),
                (*map(float, _agi_bounds(fact)), _parsed_value_or_none(fact)),
            )
            for fact in facts
        ),
    )
    groups = [
        _ItemizedBand(name, _agi_bounds(rows[name]), (rows[name],))
        for name in sorted(rows)
    ]
    if not tiling:
        return (
            groups,
            "National Historic Table 2 bands do not cover the whole income range.",
        )
    return groups, _itemized_total_refusal(groups, total, "Historic Table 2")


def _with_itemized_agi_bands(
    registry: TargetRegistry, facts: tuple[object, ...], *, target_period: int | str
) -> TargetRegistry:
    """Allocate each national Schedule A total using its TY2023 income shares.

    As for the state bands, the denominator includes every published band.
    Counts can differ from the published total by rounding. Use that total
    to check the partition, then normalize the shares by the sum of the bands.
    The slice already requires a filer who itemizes, including below $100,000.
    """
    from microcosm.build.us_runtime import target_nesting

    def skipped(reason: str) -> TargetRegistry:
        target_nesting.record_pass_receipt(
            ITEMIZED_AGI_BANDS, {"bands": [], "status": "skipped", "reason": reason}
        )
        return registry

    if str(target_period) != "2024":
        return skipped(f"Build period {target_period} differs from the required 2024.")
    measures = set(_ITEMIZED_AGI_COUNTS) | set(_ITEMIZED_AGI_COUNTS.values())
    published: dict[str, float] = {}
    bands: dict[str, list[object]] = {}
    charity_totals: dict[str, float] = {}
    classes: dict[str, list[object]] = {}
    has_classes = False
    for fact in facts:
        table = _str_at(fact, "layout", "record_set_id")
        if table not in {_HISTORIC_TABLE_2, _ITEMIZED_TOTALS, _CHARITY_CLASSES}:
            continue
        measure = _measure_id(fact)
        if not _national_itemized_fact(fact):
            continue
        if table == _CHARITY_CLASSES:
            has_classes = True
            if measure in _CHARITY_MEASURES:
                classes.setdefault(measure, []).append(fact)
        elif measure not in measures:
            continue
        elif table == _ITEMIZED_TOTALS and _is_all_income_range(fact):
            if _source_record_id(fact) == f"{_ITEMIZED_TOTALS}.all.{measure}":
                charity_totals[measure] = _numeric_value(fact)
        elif table == _HISTORIC_TABLE_2:
            if _is_all_income_range(fact):
                published[measure] = _numeric_value(fact)
            else:
                bands.setdefault(measure, []).append(fact)
    if not bands and not has_classes:
        return skipped("No national Historic Table 2 income bands for tax year 2023.")

    # Choose the source once for both measures. A broken Table 2.1 partition
    # leaves both out, even if Historic Table 2 holds a complete distribution.
    charity = {}
    charity_reason = ""
    if has_classes:
        active = {
            spec.name
            for spec in registry
            if spec.name.startswith(_ITEMIZED_TOTALS) and spec.value > 0
        }
        for measure in _CHARITY_MEASURES:
            published[measure] = charity_totals.get(measure, 0.0)
            charity[measure], reason = _charity_partition(
                measure, classes.get(measure, ()), published[measure]
            )
            charity_reason = charity_reason or reason
            if f"{_ITEMIZED_TOTALS}.all.{measure}" not in active:
                charity_reason = (
                    charity_reason
                    or f"No Table 2.1 national target binds for {measure}."
                )
    else:
        charity_reason = "No Table 2.1 charity classes. Using Historic Table 2."

    # Use the existing national pairs, including the distinct measure ids
    # for total deductions and returns. Medical has its own HT2 control.
    nesting = us_national_soi_nesting()
    pairs = {pair.lower_measure: pair for pair in nesting.pairs}
    _, totals = _soi_rows_and_totals(registry.specs)
    added = []
    receipt = []
    for amount, count in _ITEMIZED_AGI_COUNTS.items():
        # Bands whose amount passes every check. Their return counts can bind.
        large_amounts = set()
        for measure in (amount, count):
            if measure not in bands and measure not in charity:
                continue
            pair = pairs.get(measure)
            # A partial feed can leave the HT2 total itself binding.
            # Look only at surviving totals, never a raw control value.
            keys = [("country", nesting.lower_record_set_family, measure, "")]
            if pair:
                keys.append(
                    (
                        "country",
                        pair.control_record_set_family,
                        pair.control_measure,
                        pair.control_universe,
                    )
                )
            indices = [index for key in keys for index in totals.get(key, ())]
            parent = registry.specs[indices[0]] if len(indices) == 1 else None
            total = published.get(measure, 0.0)
            if measure in charity:
                groups = charity[measure]
                refusal = charity_reason
                if parent is None or parent.name != f"{_ITEMIZED_TOTALS}.all.{measure}":
                    refusal = refusal or "No Table 2.1 national target binds."
            else:
                groups, refusal = _historic_partition(measure, bands[measure], total)
            if parent is None or parent.value <= 0:
                refusal = refusal or "No unique national target binds."
            members = tuple(
                _source_record_id(fact) for group in groups for fact in group.facts
            )
            denominator = (
                0.0
                if measure in charity and refusal
                else math.fsum(group.value for group in groups)
            )

            for group in groups:
                name = group.name
                bounds = group.bounds
                value = group.value if denominator > 0 else 0.0
                share = value / denominator if denominator > 0 else None
                reason = US_FISCAL_TARGET_SUPPORT_EXCLUSIONS.get(name) or refusal
                if not reason and _is_all_vintage_support_exclusion(name):
                    reason = "A reviewed exclusion covers all years of this band."
                if (
                    not reason
                    and measure == amount
                    and value < _ITEMIZED_AGI_MIN_SHARE * total
                ):
                    reason = "The band holds less than 2% of the national amount."
                if not reason and measure == count and bounds not in large_amounts:
                    reason = "The amount in this band is too small or left out."
                if not reason and measure == amount:
                    large_amounts.add(bounds)
                    reason = _ITEMIZED_AGI_AMOUNTS_LEFT_OUT.get(amount, "")
                receipt.append(
                    {
                        "source_record_id": name,
                        "members": [_source_record_id(fact) for fact in group.facts],
                        "share": share,
                        "target": parent.value * share
                        if parent and share is not None
                        else None,
                        "status": "skipped" if reason else "bound",
                        "reason": reason,
                    }
                )
                if reason:
                    continue
                assert parent is not None
                added.append(_itemized_agi_band(group, parent, denominator, members))
    _check_exclusion_vintage_scope(spec.name for spec in added)
    target_nesting.record_pass_receipt(
        ITEMIZED_AGI_BANDS,
        {
            "bands": receipt,
            "charity_source": _CHARITY_CLASSES if has_classes else _HISTORIC_TABLE_2,
            "charity_reason": charity_reason,
        },
    )
    return TargetRegistry([*registry.specs, *added], country=registry.country)


def _itemized_agi_band(
    group: _ItemizedBand,
    parent: TargetSpec,
    denominator: float,
    members: tuple[str, ...],
) -> TargetSpec:
    """Record the one rescale from the published band to the national level."""

    fact = group.facts[0]
    reference = _soi_reference_from_fact(
        fact, target_period=parent.period, itemized_agi_parent=parent.name
    )
    if reference is None:
        raise ValueError(f"Cannot map itemized band {_source_record_id(fact)}.")
    if len(group.facts) > 1:
        # A Ledger sum retains the member keys and the common hierarchy.
        reference = replace(
            reference,
            name=group.name,
            measure=group.name,
            ledger_source_record_id="",
            ledger_selector={
                "source_record_id": [_source_record_id(fact) for fact in group.facts]
            },
            value_operation="sum",
            expected_member_count=len(group.facts),
        )
    elif reference.name != group.name:
        reference = replace(reference, name=group.name, measure=group.name)
    spec = target_spec_from_ledger_reference(group.facts, reference, country="us")
    if _str_at(fact, "layout", "record_set_id") == _CHARITY_CLASSES:
        spec = _without_agi_aliases(spec)
    if len(group.facts) > 1:
        # The sum inherits one representative class. Its filters and label
        # describe only that member. Apply the outer edges of the union.
        metadata = dict(spec.metadata)
        for key in (
            "ledger_filter_us:statutes/26/62#adjusted_gross_income_lower_bound",
            "ledger_filter_us:statutes/26/62#adjusted_gross_income_upper_bound",
            "ledger_universe_constraint_set_key",
            "ledger_universe_constraint_count",
            "ledger_dimension_set_key",
            "ledger_fact_label",
            "ledger_layout_groupby_value_label",
            "ledger_aggregate_fact_key",
            "ledger_fact_key",
            "ledger_semantic_fact_key",
            "ledger_legacy_fact_key",
        ):
            metadata.pop(key, None)
        label = group.name.split(".")[-2]
        metadata.update(
            agi_lower_bound=group.bounds[0],
            agi_upper_bound=group.bounds[1],
            ledger_filter_income_range=label,
            ledger_layout_groupby_value_id=label,
            ledger_source_record_id=group.name,
        )
        spec = replace(spec, metadata=metadata)
    if _soi_pair_quantity(spec) != _soi_pair_quantity(parent):
        raise ValueError(f"{spec.name} and {parent.name} measure different quantities.")
    factor = parent.value / denominator
    # A diagnostic build can waive aging. Its shares stay at that same level
    # and must pass the same period check as the parent.
    period = as_adjusted(parent).value_period(parent.metadata["source_period"])
    return adjust(
        spec,
        Rescale(
            rule=ITEMIZED_AGI_BANDS,
            factor=factor,
            control=parent.name,
            denominator=SumOfRows(ITEMIZED_AGI_BANDS, denominator, members),
            to_period=period,
        ),
        value=parent.value * (spec.value / denominator),
        record={
            "uprating_index": ITEMIZED_AGI_BANDS,
            "uprating_from_period": spec.metadata["source_period"],
            "uprating_to_period": period,
            "uprating_index_source_record_id": parent.name,
            "uprating_index_source_period": period,
            "uprating_factor": _format_float(factor),
            "itemized_agi_share": _format_float(spec.value / denominator),
            "itemized_agi_band_sum": _format_float(denominator),
        },
    )


def _national_class_fact(fact: object) -> bool:
    return (
        _source_name(fact) == _NATIONAL_CLASSES.family
        and _measure_id(fact) in _NATIONAL_CLASSES.measures
        and _geography_level(fact) == _NATIONAL_CLASSES.grain
        and _normalized_record_set_id(_str_at(fact, "layout", "record_set_id"))
        == _NATIONAL_CLASSES.member_record_set_prefix
        and not _is_all_agi_range_fact(fact)
    )


def _is_suppressed_cell(fact: object) -> bool:
    """Whether a row is there and its value is empty. Without one it is broken."""
    present = "value" in fact if isinstance(fact, dict) else hasattr(fact, "value")
    return present and _at(fact, "value") is None


def _national_class_rows(facts, target_period):
    """Choose a complete table before selecting any individual cells."""
    years = {}
    for fact in facts:
        if not _national_class_fact(fact):
            continue
        year = str(_period_value(fact))
        if (
            _str_at(fact, "period", "type") != "tax_year"
            or int(year) > int(target_period)
            or _filing_status_label(_dimensions(fact).get("filing_status")) != "All"
        ):
            continue
        label = _str_at(fact, "layout", "groupby_value_id")
        if "selected" in label or "subtotal" in label or "selection" in label:
            continue
        key = ("", _measure_id(fact), year, _NATIONAL_CLASSES.member_record_set_prefix)
        years.setdefault(year, {}).setdefault(key, []).append(fact)

    for _, groups in sorted(years.items(), reverse=True):
        complete = {}
        edges = set()
        for key, candidates in groups.items():
            # A suppressed cell leaves a gap. A malformed amount, or a row
            # without one, still goes through the tiling check and raises.
            rows = [
                (fact, (*_charity_bounds(fact), _parsed_value_or_none(fact)))
                for fact in candidates
                if not _is_suppressed_cell(fact)
            ]
            # A cumulative selection such as $100k+ can accompany the
            # individual classes beginning at that same edge.
            starts = {lo for _, (lo, hi, _) in rows if hi < math.inf}
            top = max(
                (lo for _, (lo, hi, _) in rows if hi == math.inf), default=-math.inf
            )
            members = [
                (fact, row)
                for fact, row in rows
                if not (row[1] == math.inf and row[0] in starts and row[0] < top)
            ]
            tiling = _state_agi_band_tiling(
                key, [(_source_record_id(f), row) for f, row in members]
            )
            if tiling:
                complete[key] = members
                edges.add(tuple(sorted((lo, hi) for lo, hi, _ in tiling.values())))
        if len(complete) == len(_NATIONAL_CLASSES.measures) and len(edges) == 1:
            return complete
    return {}


def _national_class_references(groups, target_period):
    for rows in groups.values():
        for fact, (lower, _, _) in rows:
            if lower >= _NATIONAL_CLASSES.binding_lower_bound:
                reference = _reference_from_ledger_fact(
                    fact, target_period=target_period, national_class=True
                )
                if reference is not None:
                    yield reference


def _is_state_agi_band_member(spec: TargetSpec) -> bool:
    """Whether a spec is a band of the declared partition that binds (#940)."""

    return (
        spec.family == _SOI_STATE_AGI_BANDS.family
        and spec.metadata.get(_SOI_STATE_AGI_BAND_REBASE_FLAG) == "true"
    )


def _state_agi_band_partitions(
    specs: Sequence[TargetSpec],
    facts: tuple[object, ...],
    *,
    national_rows: Mapping | None = None,
) -> tuple[list[Any], set[int], dict[str, Any]]:
    """The declared partition of each state's all-returns row by AGI band (#940).

    A state's income above $1M is what progressive state rate schedules tax,
    and state totals alone leave it unconstrained. #940 measured Build P's
    ACS-local release matching Colorado's return count and AGI within 0.12%
    while holding 24% of SOI's Colorado AGI above $1M; after the PUF fix
    (#982), one pre-calibration Colorado record carries 84% of it. The bands
    bind return counts and AGI from the $100k floor up, with $500k-$1M and
    $1M+ split.

    For each state and measure of the partition
    (``us/cross_grain_declarations.json``):

    * the parent is the state's all-returns row of the partition's record set
      family, as the one call leaves it: after it took its national control,
      so a band's share is of the very total that calibrates beside it;
    * the members are the state's published bands of one vintage over the
      whole AGI line (under $1 to $1M+), from the facts. The bands that bind
      are specs; the others enter the denominator only. HT2 publishes amounts
      additively exactly and counts rounded to tens, so the shares over one
      partition sum to one.

    A band then takes ``parent x band / sum of the bands`` and the parent's
    period (:func:`target_nesting.members_take_parent_periods`), so a state's
    bands keep summing to the same share of its bound total at every stage.
    The parent may be older than the bands: the latest published shares
    scale onto the level the state total binds at. The vintage is chosen in
    latest-vintage selection (:func:`_with_one_state_agi_band_vintage`), so
    the exclusion vintage guard and receipt see only the band ids that can
    bind.

    A state with no parent, or whose bands do not tile the AGI line, has its
    bands dropped, never shipped as unanchored nominal levels; the per-state
    ``irs_state_agi_top_tail_*`` release requirements then fail.

    Returns the partitions, the positions of the bands that leave, and the
    receipt.

    Raises:
        ValueError: If a state's bands of one measure reach the partition in
            two vintages, if two all-returns rows bind for one state and
            measure, if a band that binds is not among the published bands of
            its group, or if a group is malformed
            (:func:`_state_agi_band_tiling`).
    """

    from types import SimpleNamespace

    from microcosm.build.us_runtime import target_nesting
    from microcosm.build.us_runtime.ledger_filter_rules import soi_concept_identity

    declared = _NATIONAL_CLASSES if national_rows else _SOI_STATE_AGI_BANDS
    flag = _NATIONAL_CLASS_FLAG if national_rows else _SOI_STATE_AGI_BAND_REBASE_FLAG
    groups: dict[tuple[str, str], list[int]] = {}
    for index, spec in enumerate(specs):
        if spec.family == declared.family and spec.metadata.get(flag) == "true":
            groups.setdefault(_state_agi_band_key(spec.metadata), []).append(index)
    receipt: dict[str, Any] = {
        "partition": declared.partition_id,
        "kind": declared.kind,
        "binding_lower_bound": declared.binding_lower_bound,
        "groups": len(groups),
    }
    if not groups:
        return [], set(), {**receipt, "partitioned": 0, "left_unbound": {}}
    _rows, totals = _soi_rows_and_totals(specs)
    parents: dict[tuple[str, str], list[int]] = {}
    for measure in declared.measures:
        for index in totals.get(
            (declared.grain, declared.record_set_family, measure, ""), ()
        ):
            parents.setdefault(
                (specs[index].metadata.get("state_fips", ""), measure), []
            ).append(index)
    band_rows = (
        {
            key: [(_source_record_id(f), row) for f, row in rows]
            for key, rows in national_rows.items()
        }
        if national_rows
        else _soi_state_agi_band_rows(facts)
    )
    partitions = []
    gone: set[int] = set()
    left: Counter = Counter()
    left_examples: dict[str, str] = {}
    for key, indices in sorted(groups.items()):
        vintages = {_state_agi_band_vintage(specs[index].metadata) for index in indices}
        if len(vintages) != 1:
            raise ValueError(
                f"State {key[0]} {key[1]} reached the AGI band partition with "
                f"more than one vintage: {sorted(vintages)}; latest-vintage "
                "selection keeps one (microcosm#940)."
            )
        group = (*key, *next(iter(vintages)))
        tiling = _state_agi_band_tiling(group, band_rows.get(group, ()))
        parent = parents.get(key, [])
        if len(parent) > 1:
            raise ValueError(
                f"Two all-returns rows bind for state {key[0]} {key[1]}: "
                f"{sorted(specs[index].name for index in parent)}; a state's AGI "
                "bands need one parent (microcosm#940)."
            )
        reason = (
            "no_parent" if not parent else "bands_do_not_tile" if not tiling else ""
        )
        if reason:
            gone.update(indices)
            left[reason] += len(indices)
            left_examples.setdefault(reason, specs[indices[0]].name)
            continue
        binding = {
            specs[index].metadata.get("ledger_source_record_id", specs[index].name)
            for index in indices
        }
        unknown = sorted(binding - set(tiling))
        if unknown:
            raise ValueError(
                f"State {key[0]} {key[1]} band(s) {unknown[:3]} bind and are not "
                f"among the state's published bands of {group[2:]} "
                "(microcosm#940)."
            )
        others = tuple(
            (
                soi_concept_identity(
                    SimpleNamespace(
                        metadata={
                            "source_measure_id": key[1],
                            "agi_lower_bound": _bound_metadata_value(lower),
                            "agi_upper_bound": _bound_metadata_value(upper),
                            "filing_status": "All",
                            "ledger_layout_record_set_id": group[3],
                        }
                    )
                ),
                value,
            )
            for source_record_id, (lower, upper, value) in sorted(tiling.items())
            if source_record_id not in binding
        )
        partitions.append(
            target_nesting.StatePartition(
                partition_id=declared.partition_id,
                parent=parent[0],
                members=tuple(
                    sorted(
                        indices, key=lambda index: _bounds_from_metadata(specs[index])
                    )
                ),
                others=others,
            )
        )
    return (
        partitions,
        gone,
        {
            **receipt,
            "partitioned": len(partitions),
            "left_unbound": dict(sorted(left.items())),
            "left_unbound_examples": dict(sorted(left_examples.items())),
        },
    )


def _bound_metadata_value(bound: float) -> str:
    """An AGI bound as the ``agi_*_bound`` metadata writes it."""

    if bound == -float("inf"):
        return "-inf"
    if bound == float("inf"):
        return "inf"
    return repr(float(bound))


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
    """The sum of one group's bands if they tile the whole AGI line, or ``None``."""

    tiling = _state_agi_band_tiling(key, rows)
    if tiling is None:
        return None
    return sum(value for _, _, value in tiling.values())


def _state_agi_band_tiling(
    key: tuple[str, str, str, str],
    rows: Iterable[tuple[str, tuple[float, float, float | None]]],
) -> dict[str, tuple[float, float, float]] | None:
    """One group's bands by source record id, if they tile the whole AGI line.

    A gap leaves the partition incomplete (``None``). A NaN bound, a value
    that is infinite, NaN or does not parse, overlapping bands, or one source
    record id with two different rows is a packaging error and raises; an
    identical re-emission of one id counts once. (A binding band's own fact
    is still subject to the compile's one-fact-per-record-id rule, which
    refuses any duplicate.)
    """

    state_fips, measure_id, period, record_set = key
    scope = "National Historic Table 2" if state_fips == "US" else "State"
    if not state_fips:
        scope = "National Table 1.1"
    unique: dict[str, tuple[float, float, float]] = {}
    for source_record_id, row in rows:
        lower, upper, value = row
        if math.isnan(lower) or math.isnan(upper):
            raise ValueError(
                f"{scope} AGI band {source_record_id} has a NaN bound: {row} "
                "(microcosm#940)."
            )
        if value is None or not math.isfinite(value):
            raise ValueError(
                f"{scope} AGI band {source_record_id} has a value that is not a "
                f"finite number: {row} (microcosm#940)."
            )
        if unique.get(source_record_id, row) != row:
            raise ValueError(
                f"{scope} AGI band {source_record_id} appears twice with different "
                f"bounds or values: {unique[source_record_id]} and {row} "
                "(microcosm#940)."
            )
        unique[source_record_id] = row
    cursor = -float("inf")
    complete = True
    for lower, upper, _ in sorted(unique.values()):
        if lower < cursor or upper <= lower:
            if not state_fips:
                raise ValueError(
                    f"Overlapping national Table 1.1 AGI classes for {measure_id} "
                    f"in tax year {period} at {lower}."
                )
            location = "US" if state_fips == "US" else f"state {state_fips}"
            label = scope if state_fips == "US" else "state"
            raise ValueError(
                f"Overlapping {label} AGI bands in {record_set} ({period}) "
                f"for {location} {measure_id}: a band starting at "
                f"{_format_bound(lower)} overlaps the one ending at "
                f"{_format_bound(cursor)}. One vintage's bands must tile the "
                "AGI line (microcosm#940)."
            )
        if lower > cursor:
            complete = False
        cursor = upper
    if not complete or cursor != float("inf"):
        return None
    return unique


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


@dataclass(frozen=True)
class _EitcActiveTotal:
    value: float
    source_period: str
    source_record_id: str
    period_key: tuple[int, int, str]
    #: The total of the table whose cells the decomposition is
    #: (:func:`_is_of_eitc_decomposition_table`).
    own_table: bool = False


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
            own_table=_is_of_eitc_decomposition_table(spec),
        )
        current = totals.get(kind)
        if (
            current is None
            or _prefer_candidate(
                candidate.period_key,
                current.period_key,
                target_period_key=_period_key_from_value(spec.period),
            )
            or (
                candidate.period_key == current.period_key
                and candidate.own_table > current.own_table
            )
        ):
            totals[kind] = candidate
    return totals


def _is_of_eitc_decomposition_table(spec: TargetSpec) -> bool:
    """Whether an EITC row is of the table whose cells are the decomposition.

    Between EITC totals of one period, this one is the active total: the
    cells by AGI and qualifying children add up to it, and it holds the
    national level of the credit (fix 3 of the quantities bound twice,
    microcosm#1760). Without it, which of two totals of one period the cells
    took would follow the order of the registry.
    """

    return (
        _soi_record_set_family(spec.metadata.get("ledger_layout_record_set_id", ""))
        == _EITC_DECOMPOSITION_RECORD_SET_FAMILY
    )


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
) -> dict[tuple[str, str], TargetSpec]:
    """The published all-return EITC total of each kind and source period.

    Between two totals of one kind and period, the decomposition's own
    table's (:func:`_is_of_eitc_decomposition_table`), then the last.
    """

    totals: dict[tuple[str, str], TargetSpec] = {}
    for spec in registry.specs:
        kind = _eitc_total_kind(spec)
        if kind is None:
            continue
        if spec.metadata.get("target_role") not in _eitc_total_roles(kind):
            continue
        key = (kind, spec.metadata.get("source_period", ""))
        current = totals.get(key)
        if current is None or (
            _is_of_eitc_decomposition_table(spec)
            >= _is_of_eitc_decomposition_table(current)
        ):
            totals[key] = spec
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
    return sum(value for _, _, value in outermost)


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
    # national total at its own period, and selection drops it without one
    # (_is_unanchored_stale_interest_slice). Such a slice must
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
    if "itemized_all_returns" in normalized or record_set_id == _CHARITY_CLASSES:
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
    family = _soi_record_set_family_token(record_set_id)
    if family.startswith("congressional_district"):
        return "congressional_district"
    return family


def _soi_record_set_family_token(record_set_id: str) -> str:
    """The literal table token, including any district plan vintage."""
    parts = record_set_id.split(".")
    if parts[0] != "irs_soi":
        return ""
    rest = parts[2:] if len(parts) > 1 and _is_period_token(parts[1]) else parts[1:]
    return rest[0] if rest else ""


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


def _is_partial_year_soi_record_set(fact: object) -> bool:
    """Whether a fact comes from an SOI record set that counts a part of a year.

    Matched by the prefix of its family
    (:data:`US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS`), at any week and data
    vintage.
    """

    if _source_name(fact) != "irs_soi":
        return False
    family = _soi_record_set_family(_str_at(fact, "layout", "record_set_id"))
    return any(
        family.startswith(prefix)
        for prefix in US_FISCAL_TARGET_PARTIAL_YEAR_RECORD_SETS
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
    national_class: bool = False,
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
            national_class=national_class,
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
    national_class: bool = False,
    itemized_agi_parent: str | None = None,
    gift_comparison: bool = False,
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
    # Only the two dedicated passes may read the new Table 2.1 rows.
    if (
        measure_id in _GIFT_MEASURES
        or _str_at(fact, "layout", "record_set_id") == _CHARITY_CLASSES
    ) and not (itemized_agi_parent or gift_comparison):
        return None
    if measure_id in _EDUCATION_CREDIT_TOTALS and (
        str(target_period) != "2024"
        or str(_period_value(fact)) != "2023"
        or geography_level != "country"
        or _str_at(fact, "layout", "record_set_id") != _HISTORIC_TABLE_2
        or _source_record_id(fact) != _EDUCATION_CREDIT_TOTALS[measure_id]
        or _str_at(fact, "layout", "groupby_value_id") != "all"
        or not _is_all_income_range(fact)
    ):
        return None
    if measure_id in _NATIONAL_TABLE_1_4_DEDUCTIONS:
        table = f"irs_soi.ty{_period_value(fact)}.table_1_4"
        if (
            geography_level != "country"
            or _str_at(fact, "layout", "record_set_id") != table
            or _source_record_id(fact) != f"{table}.all.{measure_id}"
            or not _is_all_income_range(fact)
            or (str(target_period) == "2024" and str(_period_value(fact)) != "2023")
        ):
            return None
    # The filer count (individuals on returns) compiles at every level like
    # every other SOI measure, so its district rows nest in its Historic
    # Table 2 state rows (ruled 7 December 2026, microcosm#1760). Until then
    # it compiled at district geography only, the scope of #187.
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
    if variable == "limited_capital_loss" and (
        geography_level != "country"
        or _soi_record_set_family_token(_str_at(fact, "layout", "record_set_id"))
        != "table_1_4"
    ):
        # Only the national table identifies the deductible loss separately.
        return None
    if variable in SOI_NET_INCOME_LESS_LOSS_VARIABLES:
        _require_soi_net_income_less_loss_family(fact, measure_id=measure_id)
    # A running count through one week of a filing season is a part of a
    # year, and binds no target (microcosm#1760).
    if _is_partial_year_soi_record_set(fact):
        return None

    lower, upper = _agi_bounds(fact)
    if variable in {"business_net_profits", "business_net_losses"}:
        # Only the national all-returns row binds, even in the build year.
        # Historic Table 2 and district rows keep their signed net concept.
        dimensions = _dimensions(fact)
        if (
            geography_level != "country"
            or _soi_record_set_family_token(_str_at(fact, "layout", "record_set_id"))
            != "table_1_4"
            or _soi_return_universe_from_fact(fact) != "all_returns"
            or _str_at(fact, "layout", "groupby_value_id") not in ("all", "total")
            or dimensions.get("income_range", "all") not in ("all", "total")
            or _filing_status_label(dimensions.get("filing_status")) != "All"
            or (lower, upper) != ("-inf", "inf")
        ):
            return None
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
    # published partition, nested in the state total that binds
    # (_state_agi_band_partitions), and only from the $100k floor up, for all
    # filing statuses. Every other state band is refused at every vintage, so
    # no state band ever binds as a raw nominal level (microcosm#940).
    requires_state_agi_band_rebase = _is_soi_state_agi_band_fact(fact, measure_id)
    if (
        _soi_state_agi_band_status(fact, measure_id) is not None
        and not requires_state_agi_band_rebase
    ):
        return None
    # A district file's AGI class binds only as a share of its state, divided
    # from the state's bands that the partition above leaves, and only from
    # the same $100k floor up, for all filing statuses (microcosm#1731,
    # target_nesting._nest_district_agi_classes). Every other district class
    # is refused at every vintage.
    requires_district_agi_class_nesting = _is_soi_district_agi_class_fact(
        fact, measure_id
    )
    if (
        _soi_district_agi_class_status(fact, measure_id) is not None
        and not requires_district_agi_class_nesting
    ):
        return None
    if (
        cross_period_agi_slice
        and not requires_total_eitc_uprating
        and not requires_total_soi_uprating
        and not requires_state_agi_band_rebase
        and not national_class
        and not requires_district_agi_class_nesting
        and itemized_agi_parent is None
        and not gift_comparison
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
    if measure_id == "net_capital_loss_amount":
        # The limit per return is fixed and the return count stays at source.
        metadata["period_alignment"] = FIXED_LOSS_LIMIT_ALIGNMENT
    source_concept = _SOI_NET_INCOME_LESS_LOSS_SOURCE_CONCEPTS.get(variable)
    if source_concept is not None:
        metadata["soi_source_concept"] = source_concept
    base_variables = _soi_base_variables(variable)
    if len(base_variables) == 1:
        metadata["base_variable"] = base_variables[0]
    elif len(base_variables) > 1:
        metadata["base_variables"] = ",".join(base_variables)
    if variable in _SOI_ITEMIZED_ONLY_VARIABLES:
        metadata["itemized_only"] = "true"
    metadata.update(_SOI_UNIVERSE_MASKS.get(soi_return_universe, {}))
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
    if national_class:
        metadata[_NATIONAL_CLASS_FLAG] = "true"
    if itemized_agi_parent is not None:
        metadata["itemized_agi_parent"] = itemized_agi_parent
    hierarchy = _us_hierarchy_seed("irs_soi", display_variable)
    if gift_comparison:
        metadata.update(role=ROLE_SCORED_ONLY, concept_note=_GIFT_NOTE)
    if measure_id in _EDUCATION_CREDIT_TOTALS or gift_comparison:
        unit = "returns" if is_count else "amount"
        hierarchy = replace(
            hierarchy, target_label=f"{hierarchy.category.label} ({unit})"
        )
    return LedgerTargetReference(
        name=source_record_id,
        ledger_source_record_id=source_record_id,
        entity="household",
        measure=source_record_id,
        period=target_period,
        family="irs_soi",
        signed=_numeric_value(fact) < 0,
        metadata=metadata,
        hierarchy=hierarchy,
    )


def _soi_measure_mode(variable: str, *, is_count: bool) -> str:
    if is_count:
        return "indicator_sum"
    return "sum"


#: The district file's family token, with or without its plan vintage
#: (``congressional_district_2022``); nothing else that starts the same way.
_SOI_CONGRESSIONAL_DISTRICT_FAMILY = re.compile(r"congressional_district(_\d{4})?")


class UnregisteredSoiNetIncomeLessLossFamilyError(ValueError):
    """A net-income-(less-loss) measure id arrived from an unreviewed family."""


def _soi_source_family(record_set_id: str) -> str:
    """Recognize only reviewed district tokens for signed income columns."""
    family = _soi_record_set_family_token(record_set_id)
    if _SOI_CONGRESSIONAL_DISTRICT_FAMILY.fullmatch(family):
        return "congressional_district"
    return family


def _require_soi_net_income_less_loss_family(fact: object, *, measure_id: str) -> None:
    """Refuse a net-income-(less-loss) id from a family nobody reviewed.

    Historic Table 2 and the congressional-district file publish these ids as
    one signed column per return line (microcosm#1228). Table 1.4 splits the
    same lines into one-sided "net income" and "net loss" columns, so the same
    id from it, or from any new family, could name a different measure.
    """
    record_set_id = _str_at(fact, "layout", "record_set_id")
    family = _soi_source_family(record_set_id)
    if family in _SOI_NET_INCOME_LESS_LOSS_FAMILIES:
        return
    raise UnregisteredSoiNetIncomeLessLossFamilyError(
        f"SOI measure {measure_id!r} from record set {record_set_id!r} (family "
        f"{family or '<none>'!r}) binds a signed net-income-(less-loss) "
        "concept, which only these families are reviewed to publish: "
        f"{sorted(_SOI_NET_INCOME_LESS_LOSS_FAMILIES)}. Review what the "
        "column counts and register the family, or map the id to a "
        "one-sided concept (microcosm#1228)."
    )


def _soi_display_variable(variable: str) -> str:
    if variable == "ordinary_dividends":
        return "ordinary_dividend_income"
    return variable


def _soi_base_variables(variable: str) -> tuple[str, ...]:
    if variable == "count":
        return ()
    if variable in SOI_DIFFERENCE_CONCEPTS:
        return SOI_DIFFERENCE_CONCEPTS[variable]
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


#: The record set family of the EITC decomposition by AGI and qualifying
#: children (``irs_soi.ty2023.table_2_5.eitc_by_agi_children``).
_EITC_DECOMPOSITION_RECORD_SET_FAMILY = "table_2_5"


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


def _soi_district_agi_class_status(
    fact: object, measure_id: str
) -> Literal["binding", "below_floor"] | None:
    """Classify an AGI class of an IRS SOI congressional-district file (#1731).

    ``None`` unless the fact is a return count or AGI amount of a district
    file, at congressional-district geography, in a bounded AGI class. Such a
    class is ``"binding"`` when its lower edge is at or above
    :data:`US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND`, the floor of the state
    bands it nests in, and ``"below_floor"`` otherwise, as the state bands
    below the floor are, until a build with the filer mask is measured
    (microcosm#1644).
    """
    if measure_id not in _SOI_STATE_AGI_BAND_MEASURES:
        return None
    if not _is_soi_congressional_district_record_set(fact):
        return None
    if _geography_level(fact) != "congressional_district":
        return None
    if _is_all_agi_range_fact(fact):
        return None
    lower, _ = _agi_bounds(fact)
    if _bound_from_metadata_value(lower) >= US_SOI_STATE_AGI_BAND_MINIMUM_LOWER_BOUND:
        return "binding"
    return "below_floor"


def _is_soi_district_agi_class_fact(fact: object, measure_id: str) -> bool:
    """Whether a fact is a district AGI class that binds (#1731): a class from
    the floor up (:func:`_soi_district_agi_class_status`) for all filing
    statuses."""
    return (
        _soi_district_agi_class_status(fact, measure_id) == "binding"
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
    # A district of any plan: the source plan of a district file, or the
    # current plan of a translated fact.
    prefix = congressional_district_plan_prefix_of_id(geoid)
    if prefix is None:
        return None
    congressional_district_geoid = geoid.removeprefix(prefix)
    state_fips = congressional_district_geoid[:2]
    if state_fips not in US_STATE_FIPS_TO_POSTAL:
        return None
    # The Census Bureau numbers DC's non-voting seat 98, and the households
    # carry it at seat 00 (congressional_district_geography). A district
    # fact already on the current plan is not translated, so its seat 98 is
    # read at 00 here, as the translation reads a source fact's (#1731).
    if congressional_district_geoid[2:] == CENSUS_DELEGATE_DISTRICT:
        congressional_district_geoid = f"{state_fips}00"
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


def _soi_requirement(
    key: str,
    label: str,
    measure: str,
    *,
    state: str | None = None,
    lower: float = -math.inf,
    upper: float = math.inf,
    national_class: bool = False,
) -> TargetCoverageRequirement:
    # District rows also carry state_fips. Require the grain as well as
    # the state, and both bounds so no class can stand in for a total.
    metadata = {
        "source_measure_id": measure,
        "ledger_geography_level": "state" if state else "country",
        "ledger_domain": "all_individual_income_tax_returns",
        "agi_lower_bound": str(float(lower)),
        "agi_upper_bound": str(float(upper)),
        "filing_status": "All",
        "soi_return_universe": "all_returns",
    }
    if state:
        postal = US_STATE_FIPS_TO_POSTAL[state]
        key += f"_{postal.lower()}"
        label += f" ({postal})"
        metadata["state_fips"] = state
    if national_class:
        metadata[_NATIONAL_CLASS_FLAG] = "true"
    return TargetCoverageRequirement(
        requirement_id=key,
        label=label,
        accepted_families=("irs_soi",),
        required_metadata=tuple(metadata.items()),
    )


def _soi_income_requirements() -> Iterable[TargetCoverageRequirement]:
    for key, noun, measure in (
        ("wages", "wages", "wages_salaries_amount"),
        ("business_income", "business income", "schedule_c_income_amount"),
        (
            "partnership_s_corp",
            "partnership and S-corp income",
            "partnership_scorp_income_amount",
        ),
        ("capital_gains", "capital gains", "net_capital_gains_amount"),
        ("dividends", "dividends", "ordinary_dividends_amount"),
        ("pension", "pension income", "taxable_pension_income_amount"),
        ("social_security", "Social Security", "taxable_social_security_amount"),
    ):
        for state in (None, *sorted(US_STATE_FIPS_TO_POSTAL)):
            yield _soi_requirement(
                f"irs_{key}_distribution",
                f"SOI {noun} national and state totals",
                measure,
                state=state,
            )


def _soi_interest_requirements() -> Iterable[TargetCoverageRequirement]:
    # Historic Table 2 splits the income line at $1, including losses below it.
    edges = (
        -math.inf,
        1,
        10_000,
        25_000,
        50_000,
        75_000,
        100_000,
        200_000,
        500_000,
        1_000_000,
        math.inf,
    )
    for kind in ("amount", "returns"):
        measure = f"taxable_interest_{kind}"
        key = "irs_interest_distribution"
        for lower, upper in pairwise(edges):
            # Preserve the existing requirement id on the first class.
            suffix = (
                "" if kind == "amount" and lower == -math.inf else f"_{kind}_{lower}"
            )
            yield _soi_requirement(
                key + suffix,
                f"SOI taxable interest {kind} at national AGI [{lower}, {upper})",
                measure,
                lower=lower,
                upper=upper,
            )
        for state in sorted(US_STATE_FIPS_TO_POSTAL):
            yield _soi_requirement(
                f"{key}_{kind}",
                f"SOI taxable interest {kind} state total",
                measure,
                state=state,
            )


def national_agi_class_requirements() -> tuple[TargetCoverageRequirement, ...]:
    """Require both measures of each Table 1.1 class when enabled."""
    return tuple(
        _soi_requirement(
            f"irs_agi_distribution_{measure}_{int(lower)}",
            f"SOI national {measure} at AGI [{lower}, {upper})",
            measure,
            lower=lower,
            upper=upper,
            national_class=True,
        )
        for lower, upper in pairwise(NATIONAL_AGI_CLASS_EDGES)
        for measure in _NATIONAL_CLASSES.measures
    )


US_FISCAL_TARGET_COVERAGE_REQUIREMENTS: tuple[TargetCoverageRequirement, ...] = (
    TargetCoverageRequirement(
        requirement_id="federal_income_tax_total",
        label=(
            "Federal income tax after nonrefundable credits (Form 1040 line 22) total"
        ),
        accepted_families=("irs_soi",),
        required_metadata=(("target_role", "federal_income_tax_total"),),
        notes=(
            "Must be the IRS SOI return-level total of income tax after "
            "nonrefundable credits (Form 1040 line 22, column A06500). "
            "CBO individual income tax receipts are macro cash receipts and "
            "remain reference diagnostics, not hard return-level calibration "
            "targets."
        ),
    ),
    _soi_requirement(
        "irs_agi_distribution",
        "SOI national AGI for all returns",
        "adjusted_gross_income",
    ),
    *_state_agi_top_tail_requirements(),
    *_soi_income_requirements(),
    *_soi_interest_requirements(),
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
