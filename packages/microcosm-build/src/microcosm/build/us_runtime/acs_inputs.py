"""Truth-preserving mappings from native ACS PUMS columns to frame inputs.

Combined ACS amounts stay combined. In particular, ``SSP``, ``RETP``, and
``INTP`` are retained as adjusted ACS predictors rather than being assigned to
one PolicyEngine component or split by invented fractions. The separate fit
transfer stage learns the component leaves from the ASEC x PUF spine. ACS
``RNTP`` and ``GRNTP`` likewise remain native rent predictors: neither is
pre-subsidy rent, so mapping one to that model leaf would double-subtract a
subsequently transferred housing subsidy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.acs_release_predictors import (
    crosswalk_acs_occupation_and_work_experience,
)
from microcosm.build.us_runtime.acs_transfer import (
    ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
    ACS_TAX_UNIT_ROLES,
    acs_semp_age_counts,
    acs_semp_values,
    acs_tax_unit_head_or_spouse,
)
from microcosm.build.us_runtime.spm_role_source import (
    NATIVE_SPM_ROLE,
    SPM_ADULT_RULE,
    SPM_ROLE_RULE,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.table_rows import selected_rows

__all__ = [
    "ACS_SPM_ROLE_PARTITION",
    "ACS_SPM_ROLE_RULE",
    "ACS_SPM_ROLE_SPLIT_PARTITION",
    "ACS_SPM_ROLE_SPLIT_RULE",
    "ACS_UNRESOLVED_PARENT_ID_MAPPINGS",
    "ACS_WEEKS_WORKED_REFERENCE",
    "ACS_WORK_EXPERIENCE_NATIVE_MAPPINGS",
    "ACS_GROUP_QUARTERS_CHILD_RULE",
    "AcsGroupQuartersChildrenResult",
    "AcsNativeInputResult",
    "ACS_SELF_EMPLOYMENT_IDENTITY_TOLERANCE",
    "AcsSpmRoleResult",
    "acs_weeks_worked_values",
    "acs_self_employment_identity_gate",
    "map_acs_native_inputs",
    "map_acs_weeks_worked",
    "with_acs_spm_independence_role",
    "without_acs_group_quarters_children",
]

#: Census's own WKWN definition in the 2024 ACS PUMS data dictionary, the
#: vintage of the ACS rows this lane reads: 1-52 weeks, blank (NIU) under 16
#: or with no work in the past 12 months. The Census API codes that blank 0.
ACS_WEEKS_WORKED_REFERENCE = (
    "https://www2.census.gov/programs-surveys/acs/tech_docs/pums/"
    "data_dict/PUMS_Data_Dictionary_2024.pdf#page=45"
)

_INFLATION_FACTOR_DENOMINATOR = 1_000_000.0

_HOUSEHOLD_TENURE = {
    1: "OWNED_WITH_MORTGAGE",
    2: "OWNED_OUTRIGHT",
    3: "RENTED",
    4: "NONE",  # occupied without payment of rent
}
_SPM_TENURE = {
    1: "OWNER_WITH_MORTGAGE",
    2: "OWNER_WITHOUT_MORTGAGE",
    3: "RENTER",
    4: "RENTER",  # occupied without payment: non-owner housing tenure
}

#: The ACS spine's value for the ASEC parent pointers, and why.
#:
#: ``acs_pums._with_structural_columns`` synthesizes PEPAR1/PEPAR2 from
#: RELSHIPP: for a biological/adopted/step child of the reference person
#: (25/26/27) PEPAR1 is always the reference person's line and PEPAR2 always
#: the spouse's. Optional SFN/SFR links add parents of subfamily children.
#: Neither construction is the ASEC's measured pointer. Exporting it would
#: conflate two constructions; and an ACS-minted ``person_id`` is renumbered by
#: the assembly offset after this mapping runs, so a resolved id would be stale
#: before it reached the pool. The ACS spine therefore reports the pointer as
#: unknown (0), which is exactly the value PolicyEngine-US reads as "fall back
#: to the count-based proxy" (microcosm#884, policyengine-us#9404).
_ACS_UNRESOLVED_PARENT_POINTER_TRANSFORMATION = (
    "0 (unknown): the ACS pointer is a synthesized reference-person link, "
    "not the ASEC measured parent pointer"
)
ACS_UNRESOLVED_PARENT_ID_MAPPINGS: tuple[tuple[str, str], ...] = (
    ("parent_1_id", "PEPAR1"),
    ("parent_2_id", "PEPAR2"),
)

#: Native work-experience receipts shared with the pre-assembly boundary.
#: The same reviewed crosswalk serves fiscal-refresh and fresh ACS releases.
ACS_WORK_EXPERIENCE_NATIVE_MAPPINGS: Mapping[str, tuple[str, tuple[str, ...], str]] = {
    "detailed_occupation_recode": (
        "POCCU2",
        ("OCCP", "AGEP", "ESR"),
        "OCCP via ACS_OCCP_TO_POCCU2; source-universe sentinels",
    ),
    "detailed_industry_recode": (
        "WEIND",
        ("INDP", "AGEP", "ESR"),
        "INDP via ACS_INDP_TO_WEIND; source-universe sentinels",
    ),
    "major_industry_recode": (
        "WEMIND",
        ("INDP", "AGEP", "ESR"),
        "WEIND_TO_WEMIND of INDP via ACS_INDP_TO_WEIND",
    ),
    "worked_last_year": (
        "WKSWORK",
        ("WKWN", "AGEP"),
        "WKWN > 0; blank outside past-year work universe becomes False",
    ),
}

_FORMULA_OWNED_AGGREGATES = frozenset(
    {
        "employment_income",
        "self_employment_income",
        "social_security",
        "taxable_pension_income",
        "interest_income",
        "dividend_income",
        "rent",
    }
)


#: RELSHIPP codes the ACS SPM independence role reads. 20 is the reference
#: person; 21/23 the opposite-/same-sex spouse of the reference person; 37/38
#: the institutional/noninstitutional group-quarters person, whom the PUMS
#: records as the only person of their own household.
_ACS_REFERENCE_PERSON = 20
_ACS_SPOUSE_OF_REFERENCE = (21, 23)
_ACS_GROUP_QUARTERS_PERSON = (37, 38)
_ACS_RELSHIPP_CODES = frozenset(range(20, 39))
_ACS_GROUP_QUARTERS_TYPEHUGQ = (2, 3)

#: The ACS arm of the SPM independence role, the ASEC rule
#: (:data:`~microcosm.build.us_runtime.spm_role_source.SPM_ROLE_RULE`) read on
#: the ACS spine's SPM partition. ``SPM_HEAD`` is each unit's head: the
#: reference person of a housing unit, or a group-quarters person, who is the
#: sole member of their unit. ``A_FAMTYP 1, A_FAMREL 1/2`` is the primary
#: family's reference person and spouse. ACS PUMS identifies no unrelated
#: subfamily, so the rule's ``A_FAMTYP 4`` branch has no ACS counterpart.
ACS_SPM_ROLE_RULE = (
    "RELSHIPP == 20 OR RELSHIPP in {21, 23} OR RELSHIPP in {37, 38}, "
    "on the one-SPM-unit-per-household ACS partition"
)

#: The SPM partition the rule is defined on. ACS PUMS carries no ``SPM_ID``,
#: so ``assign_us_unit_structure`` makes each household one SPM unit.
ACS_SPM_ROLE_PARTITION = "household (ACS PUMS carries no SPM_ID)"

#: Who the ACS local lane's split moves into a unit of their own
#: (microcosm#1023): ``RELSHIPP`` 34 (roommate or housemate) and 36 (other
#: nonrelative), aged 15 or over. The split's module,
#: :mod:`~microcosm.build.us_runtime.acs_local_spm_units`, holds the same values
#: (a test keeps them equal); this module does not import it, so the stacked
#: pool, which maps ACS rows through here, reaches no split code.
_ACS_SPLIT_OFF_RELATIONSHIPS = (34, 36)
_ACS_SPLIT_OFF_MIN_AGE = 15
_ACS_SPLIT_ISSUE = "microcosm#1023"
_ACS_SPLIT_OFF_CODES = " or ".join(str(code) for code in _ACS_SPLIT_OFF_RELATIONSHIPS)

#: The other partition the rule accepts: the ACS local lane's split
#: (:mod:`~microcosm.build.us_runtime.acs_local_spm_units`), where adult
#: roommates and other nonrelatives leave the reference person's unit. The
#: check reads structure only: every SPM unit of a housing unit but the
#: reference person's is one person, coded 34 or 36 and aged 15 or over.
ACS_SPM_ROLE_SPLIT_PARTITION = (
    "household, with each split-off ACS roommate or other nonrelative "
    f"(RELSHIPP {_ACS_SPLIT_OFF_CODES}, aged {_ACS_SPLIT_OFF_MIN_AGE} or "
    f"over) the only person of their own SPM unit ({_ACS_SPLIT_ISSUE})"
)

#: The rule on the split partition. The reference person's unit keeps the
#: household rule (microcosm#1264). A split-off unit's head is its only person,
#: the ASEC rule's ``SPM_HEAD`` branch, which reads no age, so a split-off
#: 15-to-17-year-old is an independent minor.
ACS_SPM_ROLE_SPLIT_RULE = (
    "RELSHIPP == 20 OR RELSHIPP in {21, 23} OR RELSHIPP in {37, 38}, OR the "
    f"only person of a split-off SPM unit (RELSHIPP {_ACS_SPLIT_OFF_CODES}, aged "
    f"{_ACS_SPLIT_OFF_MIN_AGE} or over), on the split partition"
)


@dataclass(frozen=True)
class AcsNativeInputResult:
    """Mapped ACS frame and JSON-ready native-column provenance."""

    frame: Frame
    native_inputs: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class AcsSpmRoleResult:
    """An ACS frame carrying the SPM independence role, plus its receipt."""

    frame: Frame
    provenance: Mapping[str, Any]


@fragmentation_warnings_silenced()
def map_acs_native_inputs(
    frame: Frame, *, family_links: bool = False
) -> AcsNativeInputResult:
    """Map measured ACS values without filling blanks or splitting totals."""

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS native input mapping requires the US schema.")
    tables = {
        entity: copy_for_pandas_writes(frame.table(entity)) for entity in frame.entities
    }
    person = tables["person"]
    household = tables["household"]
    spm_unit = tables["spm_unit"]
    native: dict[str, Mapping[str, Any]] = {}

    if "AGEP" in person:
        _add_native(
            person,
            "age",
            pd.to_numeric(person["AGEP"], errors="coerce").to_numpy(dtype=np.float64),
            entity="person",
            source_columns=("AGEP",),
            transformation="identity",
            register=native,
        )
    if "SEX" in person:
        sex = pd.to_numeric(person["SEX"], errors="coerce")
        bad = sex.notna() & ~sex.isin([1, 2])
        if bad.any():
            raise ValueError(
                "ACS SEX contains unsupported code(s): "
                f"{sorted(sex.loc[bad].unique().tolist())}."
            )
        if sex.isna().any():
            raise ValueError("ACS required SEX values must not be blank.")
        _add_native(
            person,
            "is_female",
            (sex == 2).to_numpy(dtype=bool),
            entity="person",
            source_columns=("SEX",),
            transformation="SEX == 2",
            register=native,
        )
    if "RELSHIPP" in person:
        relationship = pd.to_numeric(person["RELSHIPP"], errors="coerce")
        if relationship.isna().any():
            raise ValueError("ACS required RELSHIPP values must not be blank.")
        _add_native(
            person,
            "is_household_head",
            (relationship == 20).to_numpy(dtype=bool),
            entity="person",
            source_columns=("RELSHIPP",),
            transformation="RELSHIPP == 20",
            register=native,
        )
        # 22 and 24: the opposite-sex and same-sex unmarried partner of the
        # reference person (2024 ACS PUMS data dictionary), the ACS spine's
        # own answer to the ASEC PERRP 43/44/46/47 the CPS rows read (#38).
        _add_native(
            person,
            "is_unmarried_partner_of_household_head",
            relationship.isin([22, 24]).to_numpy(dtype=bool),
            entity="person",
            source_columns=("RELSHIPP",),
            transformation="RELSHIPP in {22, 24}",
            register=native,
        )

    _map_usual_hours(person, register=native)
    _map_work_experience(person, register=native)

    _map_adjusted_person_amount(
        person,
        source="WAGP",
        output="employment_income_before_lsr",
        register=native,
    )
    _map_adjusted_person_amount(
        person,
        source="SEMP",
        output="self_employment_income_before_lsr",
        register=native,
    )
    _map_adjusted_person_amount(
        person,
        source="SSIP",
        output="ssi_reported",
        register=native,
    )
    _map_adjusted_person_amount(
        person,
        source="SSP",
        output="acs_social_security_income",
        register=native,
    )
    _map_adjusted_person_amount(
        person,
        source="RETP",
        output="acs_retirement_income",
        register=native,
    )
    _map_adjusted_person_amount(
        person,
        source="INTP",
        output="acs_interest_dividend_rental_income",
        register=native,
    )

    for output, pointer_column in ACS_UNRESOLVED_PARENT_ID_MAPPINGS:
        if pointer_column in person:
            _add_native(
                person,
                output,
                np.zeros(len(person), dtype=np.int64),
                entity="person",
                source_columns=(pointer_column,),
                transformation=(
                    "0 (unknown): ACS RELSHIPP and SFN/SFR pointers are synthesized"
                    if family_links
                    else _ACS_UNRESOLVED_PARENT_POINTER_TRANSFORMATION
                ),
                register=native,
            )

    _map_tenure(person, household, spm_unit, register=native)
    _map_bedrooms(household, register=native)
    _map_housing_amounts(person, household, register=native)

    forbidden = sorted(
        _FORMULA_OWNED_AGGREGATES.intersection(
            column for table in tables.values() for column in table.columns
        )
    )
    if forbidden:
        raise ValueError(
            "ACS native mappings must not persist formula-owned aggregate "
            f"column(s): {forbidden}."
        )

    mapped = frame.replace_tables(**tables)
    return AcsNativeInputResult(mapped, native)


def with_acs_spm_independence_role(frame: Frame) -> AcsSpmRoleResult:
    """Derive ``is_spm_independent_minor_role`` for an ACS spine, or refuse.

    The engine declares the role a dataset source input
    (``policyengine_us.spm.DATASET_SOURCE_INPUTS``): a producer must deliver
    it and may not default it. ASEC rows get it from the Census SPM fields
    (:mod:`~microcosm.build.us_runtime.spm_independence_role`). The ACS has no
    SPM fields, but it has no SPM partition either: every ACS household is one
    SPM unit (:data:`ACS_SPM_ROLE_PARTITION`). On that partition the ASEC
    rule's unit head is the household's reference person, or the sole person
    of a group-quarters record, and its family branch is the reference
    person's spouse, so the rule is read off ``RELSHIPP``
    (:data:`ACS_SPM_ROLE_RULE`). On the pinned ASEC files, in households that
    are one SPM unit, this reading reproduces Census's own SPM adult and child
    counts in 215,342 of 215,343 units across the four pinned vintages
    (income years 2022 to 2025;
    ``experiments/acs-spm-role-asec-validation.md``).

    The ACS local lane splits that partition (microcosm#1023,
    :data:`ACS_SPM_ROLE_SPLIT_PARTITION`): adult roommates and other
    nonrelatives leave the reference person's unit, each alone in a unit of
    their own. The role accepts that partition too
    (:data:`ACS_SPM_ROLE_SPLIT_RULE`). The reference person's unit keeps the
    household rule, and a split-off unit's head is its only person, as the
    ASEC's ``SPM_HEAD`` is for the only member of a one-person unit. The rule
    reads no age, so a split-off person aged 15 to 17 is an independent minor.
    The check reads structure, not the split's rule: a split-off unit is any
    unit of a household that holds several, other than the reference
    person's, and it must be one person coded 34 or 36 and aged 15 or over.
    The household partition's receipt is unchanged; the split's names its
    partition and counts the split-off units and the 15-to-17-year-olds who
    head them.

    This is deliberately not part of :func:`map_acs_native_inputs`. That
    mapping also feeds the stacked pool, whose ASEC arm carries no role and
    whose ACS-row rule is an open decision (``docs/us-spm-role-stage.md``
    §7 Q1). A caller applies this only where the partner spine delivers the
    role too, so the pooled column is complete on both spines.

    Refuses rather than deriving (a refusal about units names up to five
    example unit ids, the others give counts) when: the frame already
    carries the role; ``RELSHIPP`` is missing, blank or outside the ACS codes
    20 to 38; ``age`` is missing or not finite (no other age range is
    checked); the SPM partition is neither the household partition nor its
    split (an SPM unit spans households; a household of several units has
    other than exactly one unit holding its reference person; or a split-off
    unit is not one person coded 34 or 36 and aged 15 or over); a unit has
    other than exactly one head, more than one spouse, or a group-quarters
    person beside anyone else; ``TYPEHUGQ`` (when present) disagrees with ``RELSHIPP`` about
    group quarters; or a housing-unit SPM unit is left with no classified
    adult. A group-quarters person under 15 is a one-person unit with no
    classified adult under any role; the source places group quarters outside
    the ACS SPM universe (:mod:`~microcosm.build.us_runtime.spm_universe_source`),
    so those units are counted in the receipt, not refused.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS SPM independence role requires the US schema.")
    person = frame.table("person")
    if NATIVE_SPM_ROLE in person:
        raise ValueError(
            f"ACS SPM independence role refuses to overwrite existing column "
            f"{NATIVE_SPM_ROLE!r}."
        )
    missing = [
        column
        for column in ("RELSHIPP", "age", "person_household_id", "person_spm_unit_id")
        if column not in person
    ]
    if missing:
        raise ValueError(
            f"ACS SPM independence role requires person column(s): {missing}."
        )

    relationship = pd.to_numeric(person["RELSHIPP"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    off_domain = np.isnan(relationship) | ~np.isin(
        relationship, sorted(_ACS_RELSHIPP_CODES)
    )
    if off_domain.any():
        raise ValueError(
            "ACS SPM independence role requires every RELSHIPP to be an ACS "
            f"relationship code in [20, 38]; {int(off_domain.sum())} row(s) are "
            "blank or off-domain."
        )
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(age).all():
        raise ValueError(
            "ACS SPM independence role requires an observed age for every person."
        )

    household_id = person["person_household_id"].to_numpy()
    unit_id = person["person_spm_unit_id"].to_numpy()
    reference = relationship == _ACS_REFERENCE_PERSON
    spouse = np.isin(relationship, _ACS_SPOUSE_OF_REFERENCE)
    group_quarters = np.isin(relationship, _ACS_GROUP_QUARTERS_PERSON)
    # Empty on the household partition, so every value below is as it was.
    split_off = _acs_split_off_persons(
        unit_id, household_id, reference=reference, relationship=relationship, age=age
    )
    head = reference | group_quarters | split_off
    units = pd.DataFrame(
        {
            "unit": unit_id,
            "persons": 1,
            "heads": head.astype(np.int64),
            "spouses": spouse.astype(np.int64),
            "group_quarters": group_quarters.astype(np.int64),
        }
    ).groupby("unit", sort=False)[["persons", "heads", "spouses", "group_quarters"]]
    counts = units.sum()
    _refuse_units(
        counts.index[counts["heads"] != 1],
        "not exactly one head (a RELSHIPP=20 reference person or one RELSHIPP "
        "37/38 group-quarters person)",
    )
    _refuse_units(
        counts.index[counts["spouses"] > 1],
        "more than one RELSHIPP 21/23 spouse of the reference person",
    )
    _refuse_units(
        counts.index[(counts["group_quarters"] > 0) & (counts["persons"] != 1)],
        "a RELSHIPP 37/38 group-quarters person shares the unit",
    )

    household = frame.table("household")
    if "TYPEHUGQ" in household:
        kind = pd.Series(
            pd.to_numeric(household["TYPEHUGQ"], errors="coerce").to_numpy(),
            index=household["household_id"].to_numpy(),
        )
        person_kind = pd.Series(household_id).map(kind).to_numpy(dtype=np.float64)
        if (np.isnan(person_kind) | ~np.isin(person_kind, (1, 2, 3))).any():
            raise ValueError(
                "ACS SPM independence role requires TYPEHUGQ in {1, 2, 3} for "
                "every person's household."
            )
        disagree = np.isin(person_kind, _ACS_GROUP_QUARTERS_TYPEHUGQ) != group_quarters
        if disagree.any():
            raise ValueError(
                "ACS SPM independence role found "
                f"{int(disagree.sum())} person(s) whose RELSHIPP and household "
                "TYPEHUGQ disagree about group quarters."
            )

    role = head | spouse
    adult = (age >= 18) | ((age >= 15) & role)
    unit_frame = pd.DataFrame(
        {
            "unit": unit_id,
            "adult": adult,
            "member_18_plus": age >= 18,
            "group_quarters": group_quarters,
        }
    ).groupby("unit", sort=False)
    unit_flags = unit_frame.agg(
        adult=("adult", "any"),
        member_18_plus=("member_18_plus", "any"),
        group_quarters=("group_quarters", "any"),
    )
    _refuse_units(
        unit_flags.index[~unit_flags["adult"] & ~unit_flags["group_quarters"]],
        "a housing unit left with no classified adult "
        f"({SPM_ADULT_RULE}); a zero-adult housing unit is a data defect, "
        "never an inferred adult",
    )

    minor = (age >= 15) & (age < 18)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    total_weight = float(weights.sum())
    minor_weight = float(weights[minor].sum())
    # The household partition's receipt is exactly what it was before the
    # split existed; the split's names its partition and counts its heads.
    split = bool(split_off.any())
    provenance = {
        "column": NATIVE_SPM_ROLE,
        "entity": "person",
        "source_columns": ["RELSHIPP"],
        "rule": ACS_SPM_ROLE_SPLIT_RULE if split else ACS_SPM_ROLE_RULE,
        "partition": ACS_SPM_ROLE_SPLIT_PARTITION if split else ACS_SPM_ROLE_PARTITION,
        "asec_rule": SPM_ROLE_RULE,
        "adult_rule": SPM_ADULT_RULE,
        "provenance": "acs_2024_1yr_native",
        "persons": int(len(person)),
        "spm_units": int(len(counts)),
        "role_true_persons": int(role.sum()),
        "role_branches": {
            "reference_person": int(reference.sum()),
            "spouse_of_reference_person": int(spouse.sum()),
            "group_quarters_sole_person": int(group_quarters.sum()),
            **({"split_off_sole_person": int(split_off.sum())} if split else {}),
        },
        **(
            {
                "split_off_spm_units": int(split_off.sum()),
                "split_off_persons_aged_15_to_17": int((split_off & minor).sum()),
            }
            if split
            else {}
        ),
        "persons_aged_15_to_17": int(minor.sum()),
        "independent_minor_persons": int((role & minor).sum()),
        "housing_units_classified_only_by_role": int(
            (
                unit_flags["adult"]
                & ~unit_flags["member_18_plus"]
                & ~unit_flags["group_quarters"]
            ).sum()
        ),
        "group_quarters_units_without_classified_adult": int(
            (~unit_flags["adult"] & unit_flags["group_quarters"]).sum()
        ),
        "weighted_role_share": (
            float(weights[role].sum()) / total_weight if total_weight else 0.0
        ),
        "weighted_minor_role_share": (
            float(weights[role & minor].sum()) / minor_weight if minor_weight else 0.0
        ),
    }

    derived = frame.with_columns("person", **{NATIVE_SPM_ROLE: role})
    return AcsSpmRoleResult(derived, provenance)


#: The ACS records the interim drop removes (microcosm#1263, decision d1484).
ACS_GROUP_QUARTERS_CHILD_RULE = (
    "TYPEHUGQ in {2, 3} (a group-quarters record, the record's only person) "
    "AND age < 15"
)
#: Census SEHSD-WP2020-09 pp. 6-7 limits the ACS SPM sample to housing units;
#: ``spm_universe_source`` declares ACS group quarters OUTSIDE on that basis.
_GROUP_QUARTERS_CHILDREN_AUTHORITY = (
    "Census SEHSD-WP2020-09 pp. 6-7: the ACS SPM universe is people in housing "
    "units; ACS group quarters are outside it "
    "(microcosm.build.us_runtime.spm_universe_source)"
)


@dataclass(frozen=True)
class AcsGroupQuartersChildrenResult:
    """An ACS frame without its group-quarters children, plus the receipt."""

    frame: Frame
    provenance: Mapping[str, Any]


def without_acs_group_quarters_children(
    frame: Frame, *, age_column: str = "age"
) -> AcsGroupQuartersChildrenResult:
    """Remove the ACS group-quarters records whose only person is under 15.

    An interim (microcosm#1263, decision d1484), not a source rule. No role
    can give such a person a classified adult under spm-calculator's rule
    (``age >= 18 OR (age >= 15 AND role)``), and an engine that does not scope
    SPM by measurement universe refuses every SPM measurement on a population
    containing one. The source places ACS group quarters outside the SPM
    universe, so the end state is to keep these records and exclude them from
    SPM measurement alone. Until the engine can, the staging builder removes
    them from the population. That also removes them from every fiscal total,
    which the receipt and the staging's reviewed limitation disclose. The
    builder stops calling this once the certified engine scopes SPM by
    universe.

    Refuses when ``TYPEHUGQ``, the age column or a membership column is
    missing or unreadable, or when a group-quarters record holds other than
    one person. Housing units are never touched, whatever their ages.
    ``age_column`` names the age: ``AGEP`` on the raw PUMS frame, where the
    staging applies this before any receipt is computed, or ``age`` on a
    mapped frame.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS group-quarters children require the US schema.")
    person = frame.table("person")
    household = frame.table("household")
    for table, columns, label in (
        (person, (age_column, "person_household_id"), "person"),
        (household, ("household_id", "TYPEHUGQ"), "household"),
    ):
        missing = [column for column in columns if column not in table]
        if missing:
            raise ValueError(
                f"ACS group-quarters children require {label} column(s): {missing}."
            )
    kind = pd.Series(
        pd.to_numeric(household["TYPEHUGQ"], errors="coerce").to_numpy(),
        index=household["household_id"].to_numpy(),
    )
    if not kind.isin((1, 2, 3)).all():
        raise ValueError(
            "ACS group-quarters children require TYPEHUGQ in {1, 2, 3} for every "
            "household."
        )
    household_id = person["person_household_id"].to_numpy()
    person_kind = pd.Series(household_id).map(kind).to_numpy(dtype=np.float64)
    if np.isnan(person_kind).any():
        raise ValueError(
            "ACS group-quarters children found persons in no declared household."
        )
    age = pd.to_numeric(person[age_column], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(age).all():
        raise ValueError(
            "ACS group-quarters children require an observed age for every person."
        )
    group_quarters = np.isin(person_kind, _ACS_GROUP_QUARTERS_TYPEHUGQ)
    persons_per_household = pd.Series(household_id).map(
        pd.Series(household_id).value_counts()
    )
    crowded = group_quarters & (persons_per_household.to_numpy() != 1)
    if crowded.any():
        raise ValueError(
            "ACS group-quarters children found "
            f"{int(crowded.sum())} person(s) in group-quarters records of more "
            "than one person; a group-quarters record is its only person's."
        )
    child = group_quarters & (age < 15)
    weights = frame.weights_for("household")
    household_weight = pd.Series(
        np.asarray(weights.values, dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    dropped_weight = float(household_weight.loc[np.unique(household_id[child])].sum())
    total_weight = float(household_weight.sum())
    provenance = {
        "rule": ACS_GROUP_QUARTERS_CHILD_RULE,
        "authority": _GROUP_QUARTERS_CHILDREN_AUTHORITY,
        "decision": "microcosm#1263 (d1484)",
        "status": "interim",
        "flip_condition": (
            "Keep these records, declared OUTSIDE the SPM universe, in the first "
            "release certified against an engine that scopes SPM measurement by "
            "spm_unit_spm_universe_status "
            "(microcosm.build.us_runtime.spm_measurement_gate."
            "engine_scopes_spm_universe)."
        ),
        "households_before": int(len(household)),
        "persons_before": int(len(person)),
        "group_quarters_households": int(group_quarters.sum()),
        "households_dropped": int(child.sum()),
        "persons_dropped": int(child.sum()),
        "household_weight_dropped": dropped_weight,
        "household_weight_share_dropped": (
            dropped_weight / total_weight if total_weight else 0.0
        ),
    }
    if not child.any():
        return AcsGroupQuartersChildrenResult(frame, provenance)
    return AcsGroupQuartersChildrenResult(frame.select(~child), provenance)


#: Dollar tolerance for :func:`acs_self_employment_identity_gate`. The native
#: mapping derives the base leaf from the same two columns, so a passing row
#: agrees to floating-point rounding; $1 absorbs storage round trips without
#: hiding a donor draw.
ACS_SELF_EMPLOYMENT_IDENTITY_TOLERANCE = 1.0

_SELF_EMPLOYMENT_LEAVES = (
    "self_employment_income_before_lsr",
    *ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS,
)
#: The two leaves an ACS row's SEMP may sit on. QBI reconciliation
#: (``qbi_inputs.with_us_qbi_input_reconciliation``) routes their sum wholly
#: to one of them, so at most one is nonzero.
_SEMP_ROUTED_LEAVES = (
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
)
#: Components no ACS producer separates from SEMP; on an ACS row they can only
#: be donor draws.
_NON_ACS_COMPONENTS = tuple(
    column
    for column in ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS
    if column not in _SEMP_ROUTED_LEAVES
)
#: microcosm#1387: the line-32 leaves and the passive subset the gate grades,
#: and the tax-unit columns its spouse clause reads. ACS SEMP includes
#: own-partnership income but not S-corp profit, so only partnership_income
#: must be zero where SEMP accounts for it.
_PARTNERSHIP = "partnership_income"
_S_CORP = "s_corp_income"
_PASSIVE = "passive_partnership_s_corp_income"
_TAX_UNIT = "person_tax_unit_id"
_TAX_UNIT_ROLE = "tax_unit_role_input"
_LINE_32_GATE_COLUMNS = (_PARTNERSHIP, _S_CORP, _PASSIVE, _TAX_UNIT, _TAX_UNIT_ROLE)


def acs_self_employment_identity_gate(
    person: pd.DataFrame,
    *,
    rows: np.ndarray | pd.Series,
    tolerance: float = ACS_SELF_EMPLOYMENT_IDENTITY_TOLERANCE,
) -> GateResult:
    """Require each ACS person's self-employment to be exactly their SEMP.

    ``rows`` selects the ACS person rows; the caller owns that provenance, so
    this check reads no origin tags. On a row that reports SEMP, the base
    self-employment leaf plus every self-employment component must equal
    ``SEMP * ADJINC / 1_000_000`` within ``tolerance`` dollars, so a donor
    draw added on top of SEMP fails (microcosm#1380). The sum alone would
    let draws cancel, so the gate also checks where SEMP sits: on the base
    leaf or, after QBI reconciliation, wholly on the SSTB leaf, never on
    both, and never on farm operations income or partnership self-employment
    net earnings, which ACS reports only inside SEMP. A row with blank SEMP
    is outside the ACS self-employment universe and must carry no
    self-employment; its blank leaves are reviewed structural nulls. A blank
    or infinite leaf or ``ADJINC`` on a row that reports SEMP fails, because
    the identity cannot be checked there, and so does an infinite SEMP,
    which is not a blank.

    The gate also grades the line-32 leaves (microcosm#1387). ACS SEMP
    includes own-partnership income, so ``partnership_income`` must be
    exactly zero on a row that reports a finite nonzero SEMP, on a tax-unit
    HEAD or SPOUSE row when a HEAD or SPOUSE of the same tax unit reports one
    (the form puts jointly received income under one person), and on a row
    with blank SEMP. ``s_corp_income`` is not constrained: ACS counts
    incorporated owners as wage workers. The passive subset must be zero
    wherever the person's or the tax unit's line 32 (partnership plus S-corp
    income) is zero, and an infinite line-32 or passive value fails. A
    tax-unit role outside HEAD/SPOUSE/DEPENDENT, or a missing role on a row
    with a tax unit, fails rather than exempting its unit. A blank
    ``partnership_income`` on one of those rows fails on its own, as an
    unmodeled cell rather than a double count. Every column the gate reads
    must be present; none is read as zero.

    ``SEMP`` must be a number or blank: a value that does not parse fails
    rather than being read as blank. With an ``age`` column, the gate
    records how many persons aged 15 or over have blank SEMP and how many
    under 15 have a finite one (real PUMS has neither: SEMP is asked from
    age 15), and fails when every person aged 15 or over has blank SEMP,
    which means the extract lost it. Tax units are grouped within the
    selected rows, so select whole tax units. The gate cannot see passive
    income left on a row whose partnership draw the transfer discarded while
    its S-corp income is nonzero; the transfer's receipt measures that
    (``passive_kept_on_discarded_rows``).
    """

    name = "acs_self_employment_identity"
    selected = np.asarray(rows, dtype=bool)
    if selected.shape != (len(person),):
        raise ValueError("rows must be a one-dimensional mask aligned to person.")
    read = ("SEMP", "ADJINC", *_SELF_EMPLOYMENT_LEAVES, *_LINE_32_GATE_COLUMNS)
    missing = [column for column in read if column not in person.columns]
    if missing:
        return GateResult(
            name=name,
            passed=False,
            failures=(
                "ACS self-employment identity needs person column(s) "
                f"{missing}; refusing to treat them as zero.",
            ),
            details={"missing_columns": missing},
        )

    # The age counts read ``age`` when the table has it.
    subset = selected_rows(
        person, selected, (*read, *(("age",) if "age" in person.columns else ()))
    )

    def numeric(column: str) -> np.ndarray:
        return pd.to_numeric(subset[column], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )

    semp, non_numeric_semp = acs_semp_values(subset["SEMP"])
    semp_age = acs_semp_age_counts(subset, semp)
    adjinc = numeric("ADJINC")
    leaves = np.column_stack([numeric(column) for column in _SELF_EMPLOYMENT_LEAVES])
    reported = np.isfinite(semp)
    blank_semp = np.isnan(semp)
    infinite_semp = np.isinf(semp)
    nonfinite_leaf = reported & ~np.isfinite(leaves).all(axis=1)
    nonfinite_adjinc = reported & ~np.isfinite(adjinc)
    checkable = reported & ~nonfinite_leaf & ~nonfinite_adjinc
    filled = np.where(np.isnan(leaves), 0.0, leaves)
    gap = np.zeros(len(subset), dtype=np.float64)
    gap[checkable] = filled[checkable].sum(axis=1) - (
        semp[checkable] * adjinc[checkable] / _INFLATION_FACTOR_DENOMINATOR
    )
    # Negated so a gap that overflows to a nonfinite value also fails.
    mismatched = checkable & ~(np.abs(gap) <= tolerance)
    outside_nonzero = blank_semp & (filled != 0.0).any(axis=1)
    position = {column: index for index, column in enumerate(_SELF_EMPLOYMENT_LEAVES)}
    non_acs_component = reported & np.column_stack(
        [filled[:, position[column]] != 0.0 for column in _NON_ACS_COMPONENTS]
    ).any(axis=1)
    split_across_routed = reported & np.column_stack(
        [filled[:, position[column]] != 0.0 for column in _SEMP_ROUTED_LEAVES]
    ).all(axis=1)

    # microcosm#1387: partnership income that SEMP already accounts for.
    partnership = numeric(_PARTNERSHIP)
    s_corp = numeric(_S_CORP)
    passive = numeric(_PASSIVE)
    # A blank cell is unmodeled and an infinite one is not a dollar amount;
    # each fails on its own below, not as a double count.
    partnership_blank = np.isnan(partnership)
    partnership_nonzero = np.isfinite(partnership) & (partnership != 0.0)
    own_semp = np.isfinite(semp) & (semp != 0.0)
    units = subset[_TAX_UNIT]
    head_or_spouse, malformed_role = acs_tax_unit_head_or_spouse(
        subset[_TAX_UNIT_ROLE], units
    )
    unit_reports = (
        pd.Series(own_semp & head_or_spouse, index=subset.index)
        .groupby(units, sort=False)
        .transform("any")
        .astype("boolean")
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    covered_spouse = head_or_spouse & unit_reports & ~own_semp & ~blank_semp
    partnership_on_semp = own_semp & partnership_nonzero
    partnership_on_spouse = covered_spouse & partnership_nonzero
    partnership_on_blank = blank_semp & partnership_nonzero
    partnership_blank_on_covered = partnership_blank & (
        own_semp | covered_spouse | blank_semp
    )
    line_32_values = np.column_stack([partnership, s_corp, passive])
    infinite_line_32 = np.isinf(line_32_values).any(axis=1)
    # Infinite inputs fail on their own clause; inf minus inf is NaN here.
    with np.errstate(invalid="ignore"):
        person_line_32 = pd.Series(
            np.where(np.isnan(partnership), 0.0, partnership)
            + np.where(np.isnan(s_corp), 0.0, s_corp),
            index=subset.index,
        )
        unit_line_32 = person_line_32.groupby(units, sort=False).transform("sum")
    no_line_32 = (person_line_32 == 0.0).to_numpy() | (unit_line_32 == 0.0).to_numpy(
        dtype=bool, na_value=False
    )
    passive_without_line_32 = no_line_32 & np.isfinite(passive) & (passive != 0.0)

    failures: list[str] = []
    if not selected.any():
        failures.append("No ACS person rows were selected for the check.")
    if mismatched.any():
        failures.append(
            f"{int(mismatched.sum())} ACS person row(s) reporting SEMP carry "
            "self-employment leaves that differ from SEMP * ADJINC / 1e6 by "
            f"more than ${tolerance:g} (largest gap "
            f"${float(np.abs(gap).max()):,.2f}); a donor component drawn on "
            "top of SEMP counts that income twice."
        )
    if outside_nonzero.any():
        failures.append(
            f"{int(outside_nonzero.sum())} ACS person row(s) with blank SEMP "
            "carry nonzero self-employment."
        )
    if non_acs_component.any():
        failures.append(
            f"{int(non_acs_component.sum())} ACS person row(s) reporting SEMP "
            f"carry nonzero {' or '.join(_NON_ACS_COMPONENTS)}, which ACS "
            "reports only inside SEMP; only a donor draw puts it there."
        )
    if split_across_routed.any():
        failures.append(
            f"{int(split_across_routed.sum())} ACS person row(s) reporting SEMP "
            "carry both base and SSTB self-employment; QBI reconciliation "
            "routes SEMP wholly to one of them."
        )
    if partnership_on_semp.any():
        failures.append(
            f"{int(partnership_on_semp.sum())} ACS person row(s) reporting a "
            "nonzero SEMP carry nonzero partnership_income; ACS SEMP already "
            "includes own-partnership income."
        )
    if partnership_on_spouse.any():
        failures.append(
            f"{int(partnership_on_spouse.sum())} ACS tax-unit head or spouse "
            "row(s) carry nonzero partnership_income while their tax unit's "
            "head or spouse reports a nonzero SEMP, which may hold the couple's "
            "jointly received partnership income."
        )
    if partnership_on_blank.any():
        failures.append(
            f"{int(partnership_on_blank.sum())} ACS person row(s) with blank "
            "SEMP carry nonzero partnership_income."
        )
    if partnership_blank_on_covered.any():
        failures.append(
            f"{int(partnership_blank_on_covered.sum())} ACS person row(s) where "
            "SEMP covers partnership income have a blank partnership_income; "
            "the cell was never modeled."
        )
    if non_numeric_semp.any():
        failures.append(
            f"{int(non_numeric_semp.sum())} ACS person row(s) have a SEMP that "
            "is not a number."
        )
    if (
        semp_age is not None
        and semp_age["persons_aged_15_plus"] > 0
        and semp_age["blank_semp_age_15_plus_rows"] == semp_age["persons_aged_15_plus"]
    ):
        failures.append(
            "SEMP is blank on every one of the "
            f"{semp_age['persons_aged_15_plus']} ACS person row(s) aged 15 or "
            "over; the extract has lost SEMP."
        )
    if passive_without_line_32.any():
        failures.append(
            f"{int(passive_without_line_32.sum())} ACS person row(s) carry "
            "passive_partnership_s_corp_income where the person's or the tax "
            "unit's partnership plus S-corp income is zero."
        )
    if malformed_role.any():
        failures.append(
            f"{int(malformed_role.sum())} ACS person row(s) have a "
            f"tax_unit_role_input outside {list(ACS_TAX_UNIT_ROLES)}, or none "
            "while in a tax unit, so their tax unit's partnership check "
            "cannot run."
        )
    if infinite_line_32.any():
        failures.append(
            f"{int(infinite_line_32.sum())} ACS person row(s) have an infinite "
            "partnership, S-corp or passive partnership/S-corp income."
        )
    if infinite_semp.any():
        failures.append(
            f"{int(infinite_semp.sum())} ACS person row(s) have an infinite SEMP."
        )
    if nonfinite_leaf.any():
        failures.append(
            f"{int(nonfinite_leaf.sum())} ACS person row(s) reporting SEMP have a "
            "blank or infinite self-employment leaf."
        )
    if nonfinite_adjinc.any():
        failures.append(
            f"{int(nonfinite_adjinc.sum())} ACS person row(s) reporting SEMP have "
            "a blank or infinite ADJINC."
        )
    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "tolerance": float(tolerance),
            "acs_person_rows": int(selected.sum()),
            "semp_reported_rows": int(reported.sum()),
            "mismatched_rows": int(mismatched.sum()),
            "max_abs_gap": float(np.abs(gap).max()) if len(gap) else 0.0,
            "excess_over_semp": float(gap[mismatched].clip(min=0.0).sum()),
            "blank_semp_rows": int(blank_semp.sum()),
            "blank_semp_nonzero_rows": int(outside_nonzero.sum()),
            "non_acs_component_rows": int(non_acs_component.sum()),
            "base_and_sstb_rows": int(split_across_routed.sum()),
            "infinite_semp_rows": int(infinite_semp.sum()),
            "nonfinite_leaf_rows": int(nonfinite_leaf.sum()),
            "nonfinite_adjinc_rows": int(nonfinite_adjinc.sum()),
            "partnership_on_semp_rows": int(partnership_on_semp.sum()),
            "partnership_on_positive_semp_rows": int(
                (partnership_on_semp & (semp > 0.0)).sum()
            ),
            "partnership_on_negative_semp_rows": int(
                (partnership_on_semp & (semp < 0.0)).sum()
            ),
            "partnership_on_spouse_rows": int(partnership_on_spouse.sum()),
            "partnership_on_blank_semp_rows": int(partnership_on_blank.sum()),
            "partnership_blank_on_covered_rows": int(
                partnership_blank_on_covered.sum()
            ),
            "non_numeric_semp_rows": int(non_numeric_semp.sum()),
            "semp_age": semp_age,
            "passive_without_line_32_rows": int(passive_without_line_32.sum()),
            "infinite_line_32_rows": int(infinite_line_32.sum()),
            "malformed_tax_unit_role_rows": int(malformed_role.sum()),
            "nonzero_rows_by_leaf": {
                column: int((filled[:, index] != 0.0).sum())
                for index, column in enumerate(_SELF_EMPLOYMENT_LEAVES)
            },
        },
    )


def _acs_split_off_persons(
    unit_id: np.ndarray,
    household_id: np.ndarray,
    *,
    reference: np.ndarray,
    relationship: np.ndarray,
    age: np.ndarray,
) -> np.ndarray:
    """Each person's membership of a split-off SPM unit, or a refusal.

    The role is defined on two partitions: the household partition, where
    nothing is split off, and its split (:data:`ACS_SPM_ROLE_SPLIT_PARTITION`).
    A split-off unit is any SPM unit of a household that holds several, other
    than the one with the household's reference person. Refuses an SPM unit
    that spans households, a household of several units in which other than
    exactly one unit holds a ``RELSHIPP`` 20 reference person, and a split-off
    unit that is not one person coded 34 or 36 and aged 15 or over. It reads
    the partition's structure only, never the split's own rule (the code-36
    age gap), which the split's gate checks.
    """

    membership = pd.DataFrame(
        {"unit": unit_id, "household": household_id, "reference": reference}
    )
    households_per_unit = membership.groupby("unit", sort=False)["household"].nunique()
    if (households_per_unit != 1).any():
        raise ValueError(
            "ACS SPM independence role is defined only on the household SPM "
            f"partition ({ACS_SPM_ROLE_PARTITION}) and its split "
            f"({ACS_SPM_ROLE_SPLIT_PARTITION}); "
            f"{int((households_per_unit != 1).sum())} SPM unit(s) span "
            "households. Any other ACS SPM partition must supply its own role."
        )
    units = membership.groupby("unit", sort=False).agg(
        household=("household", "first"),
        reference=("reference", "any"),
        persons=("reference", "size"),
    )
    households = units.groupby("household", sort=False).agg(
        units=("reference", "size"),
        reference_units=("reference", "sum"),
    )
    split_households = households.index[households["units"] > 1]
    unanchored = households.index[
        (households["units"] > 1) & (households["reference_units"] != 1)
    ]
    _refuse_units(
        units.index[units["household"].isin(unanchored)],
        "a household of several SPM units in which other than exactly one unit "
        "holds its RELSHIPP=20 reference person",
    )
    split_units = units.index[
        units["household"].isin(split_households) & ~units["reference"]
    ]
    _refuse_units(
        split_units[units.loc[split_units, "persons"].to_numpy() != 1],
        "a split-off SPM unit of more than one person (each split-off ACS "
        "person heads a unit of their own)",
    )
    split_off = np.isin(unit_id, split_units.to_numpy())
    _refuse_units(
        pd.Index(
            unit_id[split_off & ~np.isin(relationship, _ACS_SPLIT_OFF_RELATIONSHIPS)]
        ),
        "a split-off SPM unit whose person is not an ACS roommate or other "
        f"nonrelative (RELSHIPP {_ACS_SPLIT_OFF_CODES})",
    )
    _refuse_units(
        pd.Index(unit_id[split_off & (age < _ACS_SPLIT_OFF_MIN_AGE)]),
        f"a split-off SPM unit whose person is under {_ACS_SPLIT_OFF_MIN_AGE}",
    )
    return split_off


def _refuse_units(offending: pd.Index, problem: str) -> None:
    if len(offending):
        examples = [
            value.item() if isinstance(value, np.generic) else value
            for value in offending[:5]
        ]
        raise ValueError(
            f"ACS SPM independence role refuses {len(offending)} SPM unit(s) "
            f"with {problem}. Example unit id(s): {examples}."
        )


def _map_work_experience(
    person: pd.DataFrame, *, register: dict[str, Mapping[str, Any]]
) -> None:
    # Sparse in-memory frames may omit this entire source surface. The PUMS
    # loader requires it on every production archive; a partial surface never
    # silently drops the contract.
    if not {"OCCP", "INDP", "WKWN"}.intersection(person.columns):
        return
    mapped = crosswalk_acs_occupation_and_work_experience(person)
    for output, (
        source,
        columns,
        transformation,
    ) in ACS_WORK_EXPERIENCE_NATIVE_MAPPINGS.items():
        values = mapped[source].to_numpy()
        if output == "worked_last_year":
            values = values > 0
        _add_native(
            person,
            output,
            values,
            entity="person",
            source_columns=columns,
            transformation=transformation,
            register=register,
        )


def _map_usual_hours(
    person: pd.DataFrame, *, register: dict[str, Mapping[str, Any]]
) -> None:
    """Use annual usual hours, retaining unresolved blanks for transfer.

    The 2024 FTP dictionary (p. 45) uses blank WKHP for NIU, unlike the
    Census API's zero code. WKL can confirm past-year nonwork; age below 16
    only establishes survey-universe absence, not zero work. Current
    employment status cannot zero annual hours.
    """
    if "WKHP" not in person:
        return
    hours = _nullable_source_codes(person["WKHP"], minimum=1, maximum=99)
    worked = (
        _nullable_source_codes(person["WKL"], minimum=1, maximum=3)
        if "WKL" in person
        else pd.Series(np.nan, index=person.index)
    )
    age = (
        pd.to_numeric(person["AGEP"], errors="coerce")
        if "AGEP" in person
        else pd.Series(np.nan, index=person.index)
    )
    under_sixteen = age.ge(0) & age.lt(16)
    not_worked = worked.isin([2, 3])
    if (hours.notna() & (under_sixteen | not_worked)).any() or (
        under_sixteen & worked.notna()
    ).any():
        raise ValueError("ACS WKHP/WKL contradict their age or past-year universe.")
    structural_zero = hours.isna() & not_worked
    values = hours.mask(structural_zero, 0.0).to_numpy(dtype=float, na_value=np.nan)
    allocation = (
        _nullable_source_codes(person["FWKHP"], minimum=0, maximum=1)
        if "FWKHP" in person
        else pd.Series(np.nan, index=person.index)
    )
    output = "weekly_hours_worked_before_lsr"
    _add_native(
        person,
        output,
        values,
        entity="person",
        source_columns=tuple(
            column for column in ("WKHP", "AGEP", "WKL", "FWKHP") if column in person
        ),
        transformation="WKHP; zero only for source-confirmed past-year nonwork",
        register=register,
    )
    register[output] = {
        **register[output],
        "source_value_rows": int(hours.notna().sum()),
        "structural_zero_rows": int(structural_zero.sum()),
        "source_universe_unavailable_rows": int(under_sixteen.sum()),
        "allocated_value_rows": int((hours.notna() & allocation.eq(1)).sum()),
        "allocation_unknown_value_rows": int((hours.notna() & allocation.isna()).sum()),
        "reference": (
            "https://www2.census.gov/programs-surveys/acs/tech_docs/pums/"
            "data_dict/PUMS_Data_Dictionary_2024.pdf#page=45"
        ),
        "allocation_reference_page": 130,
    }


@fragmentation_warnings_silenced()
def map_acs_weeks_worked(frame: Frame) -> AcsNativeInputResult:
    """Map ACS ``WKWN`` to ``weeks_worked`` under the ``WKHP`` universe rules.

    ACS local lane only (microcosm#1021). :func:`map_acs_native_inputs`, which
    the multispine pool shares, does not call this, so the pool's native
    surface is unchanged. See :func:`acs_weeks_worked_values` for the rules.
    A frame without ``WKWN`` is returned unmapped with an empty receipt; the
    caller decides whether that is acceptable.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS weeks-worked mapping requires the US schema.")
    tables = {entity: frame.table(entity) for entity in frame.entities}
    person = copy_for_pandas_writes(tables["person"])
    tables["person"] = person
    native: dict[str, Mapping[str, Any]] = {}
    if "WKWN" in person:
        values, counts = acs_weeks_worked_values(person)
        output = "weeks_worked"
        _add_native(
            person,
            output,
            values,
            entity="person",
            source_columns=tuple(
                column for column in ("WKWN", "WKHP", "AGEP", "WKL") if column in person
            ),
            transformation=(
                "WKWN; zero only for source-confirmed past-year nonwork; "
                "blank together with WKHP"
            ),
            register=native,
        )
        native[output] = {
            **native[output],
            **counts,
            "reference": ACS_WEEKS_WORKED_REFERENCE,
        }
    mapped = frame.replace_tables(**tables)
    return AcsNativeInputResult(mapped, native)


def acs_weeks_worked_values(person: pd.DataFrame) -> tuple[np.ndarray, dict[str, int]]:
    """Weeks worked in the past 12 months from ``WKWN``, and their row counts.

    ``WKWN`` is 1-52. The 2024 FTP file leaves it blank for the universe
    ``WKHP`` also leaves blank: under 16, or no work in the past 12 months
    (the Census API codes that blank as 0, which this reader refuses, as it
    does for ``WKHP``). So, as for usual hours, a blank is a structural zero
    only where ``WKL`` confirms no work in the past 12 months (2 or 3); under
    16 it stays missing, since that is survey-universe absence rather than
    observed nonwork; and a value under 16 or with ``WKL`` 2/3 is a
    contradiction. ``WKWN`` and ``WKHP`` describe the same weeks, so a row
    carrying one without the other is refused.

    Raises:
        ValueError: On an invalid code, a missing ``WKHP``, a row carrying
            only one of ``WKWN``/``WKHP``, or a value outside its universe.
    """

    if "WKHP" not in person:
        raise ValueError(
            "ACS WKWN requires WKHP: weeks worked and usual hours share one "
            "past-year work universe, and the pairing is checked row by row."
        )
    weeks = _nullable_source_codes(person["WKWN"], minimum=1, maximum=52)
    hours = _nullable_source_codes(person["WKHP"], minimum=1, maximum=99)
    worked = (
        _nullable_source_codes(person["WKL"], minimum=1, maximum=3)
        if "WKL" in person
        else pd.Series(np.nan, index=person.index)
    )
    age = (
        pd.to_numeric(person["AGEP"], errors="coerce")
        if "AGEP" in person
        else pd.Series(np.nan, index=person.index)
    )
    unpaired = weeks.notna() != hours.notna()
    if unpaired.any():
        raise ValueError(
            f"ACS WKWN and WKHP must be blank together: {int(unpaired.sum())} "
            "row(s) carry weeks worked without usual hours or the reverse."
        )
    under_sixteen = age.ge(0) & age.lt(16)
    not_worked = worked.isin([2, 3])
    if (weeks.notna() & (under_sixteen | not_worked)).any() or (
        under_sixteen & worked.notna()
    ).any():
        raise ValueError("ACS WKWN/WKL contradict their age or past-year universe.")
    structural_zero = weeks.isna() & not_worked
    values = weeks.mask(structural_zero, 0.0).to_numpy(dtype=float, na_value=np.nan)
    return values, {
        "source_value_rows": int(weeks.notna().sum()),
        "structural_zero_rows": int(structural_zero.sum()),
        "source_universe_unavailable_rows": int(under_sixteen.sum()),
        "source_unresolved_rows": int(
            (weeks.isna() & ~structural_zero & ~under_sixteen).sum()
        ),
        "hours_paired_rows": int((weeks.notna() & hours.notna()).sum()),
    }


def _nullable_source_codes(
    source: pd.Series, *, minimum: int, maximum: int
) -> pd.Series:
    blank = source.isna() | source.astype("string").str.strip().eq("").fillna(False)
    values = pd.to_numeric(source.where(~blank), errors="coerce")
    numeric = values.to_numpy(dtype=float, na_value=np.nan)
    valid = (
        np.isfinite(numeric)
        & (numeric == np.floor(numeric))
        & (numeric >= minimum)
        & (numeric <= maximum)
    )
    if (~blank.to_numpy(dtype=bool) & ~valid).any():
        raise ValueError(
            f"ACS {source.name} requires blank or integer codes "
            f"within [{minimum}, {maximum}]."
        )
    return values


def _map_adjusted_person_amount(
    person: pd.DataFrame,
    *,
    source: str,
    output: str,
    register: dict[str, Mapping[str, Any]],
) -> None:
    if source not in person:
        return
    values = _adjusted_dollars(person[source], person, factor="ADJINC")
    _add_native(
        person,
        output,
        values,
        entity="person",
        source_columns=(source, "ADJINC"),
        transformation=f"{source} * ADJINC / 1_000_000",
        register=register,
    )


def _map_tenure(
    person: pd.DataFrame,
    household: pd.DataFrame,
    spm_unit: pd.DataFrame,
    *,
    register: dict[str, Mapping[str, Any]],
) -> None:
    if "TEN" not in household:
        return
    codes = pd.to_numeric(household["TEN"], errors="coerce")
    household_values = codes.map(_HOUSEHOLD_TENURE).astype(object)
    spm_values_at_household = codes.map(_SPM_TENURE).astype(object)
    unknown = codes.notna() & ~codes.isin(_HOUSEHOLD_TENURE)
    if unknown.any():
        raise ValueError(
            "ACS TEN contains unsupported code(s): "
            f"{sorted(codes.loc[unknown].unique().tolist())}."
        )
    _add_native(
        household,
        "tenure_type",
        household_values.to_numpy(),
        entity="household",
        source_columns=("TEN",),
        transformation="ACS TEN enum recode",
        register=register,
    )

    household_ids = household["household_id"].to_numpy()
    spm_by_household = pd.Series(
        spm_values_at_household.to_numpy(), index=household_ids
    )
    person_values = person["person_household_id"].map(spm_by_household)
    by_spm = pd.DataFrame(
        {
            "spm_unit_id": person["person_spm_unit_id"].to_numpy(),
            "value": person_values.to_numpy(),
        }
    )
    conflicting = by_spm.dropna().groupby("spm_unit_id")["value"].nunique() > 1
    if conflicting.any():
        raise ValueError("ACS SPM unit spans conflicting household tenure values.")
    spm_lookup = by_spm.drop_duplicates("spm_unit_id").set_index("spm_unit_id")["value"]
    _add_native(
        spm_unit,
        "spm_unit_tenure_type",
        spm_unit["spm_unit_id"].map(spm_lookup).to_numpy(),
        entity="spm_unit",
        source_columns=("TEN",),
        transformation="ACS TEN enum recode through SPM membership",
        register=register,
    )


def _map_bedrooms(
    household: pd.DataFrame,
    *,
    register: dict[str, Mapping[str, Any]],
) -> None:
    # Fresh archives require BDSP; older mapped/checkpoint source frames may
    # lack it. As with TEN, absence does not synthesize an engine default.
    if "BDSP" not in household:
        return
    source = household["BDSP"]
    values = pd.to_numeric(source, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    invalid = source.notna().to_numpy() & (
        ~np.isfinite(values)
        | (values < 0)
        | (values > 99)
        | (values != np.floor(values))
    )
    if invalid.any():
        raise ValueError("ACS BDSP must be an integer from 0 to 99 or missing.")
    # The 2024 dictionary's full count domain includes Census top codes.
    # Keep integer-valued float64, as other nullable native numeric inputs
    # do, so a GQ blank remains NaN through frame/checkpoint serialization.
    _add_native(
        household,
        "bedrooms",
        values,
        entity="household",
        source_columns=("BDSP",),
        transformation="ACS BDSP bedroom count; GQ blank stays missing",
        register=register,
    )


def _map_housing_amounts(
    person: pd.DataFrame,
    household: pd.DataFrame,
    *,
    register: dict[str, Mapping[str, Any]],
) -> None:
    adjusted: dict[str, np.ndarray] = {}
    for source, output in (
        ("RNTP", "acs_monthly_contract_rent"),
        ("GRNTP", "acs_monthly_gross_rent"),
        ("TAXAMT", "acs_annual_property_tax"),
    ):
        if source not in household:
            continue
        values = _adjusted_dollars(household[source], household, factor="ADJHSG")
        adjusted[source] = values
        _add_native(
            household,
            output,
            values,
            entity="household",
            source_columns=(source, "ADJHSG"),
            transformation=f"{source} * ADJHSG / 1_000_000",
            register=register,
        )

    if "is_household_head" not in person:
        return
    household_id = household["household_id"]
    if "TAXAMT" in adjusted:
        placed = _head_place(person, household_id, adjusted["TAXAMT"])
        _add_native(
            person,
            "real_estate_taxes",
            placed,
            entity="person",
            source_columns=("TAXAMT", "ADJHSG", "RELSHIPP"),
            transformation=("TAXAMT * ADJHSG / 1_000_000; reference-person carry"),
            register=register,
        )


def _head_place(
    person: pd.DataFrame,
    household_ids: pd.Series,
    household_values: np.ndarray,
) -> np.ndarray:
    lookup = pd.Series(household_values, index=household_ids.to_numpy())
    broadcast = person["person_household_id"].map(lookup).to_numpy(dtype=np.float64)
    is_head = person["is_household_head"].to_numpy(dtype=bool)
    # A measured household amount is stored once, on its reference person.
    # A missing source amount stays missing for every member; it is not a zero.
    return np.where(is_head, broadcast, np.where(np.isnan(broadcast), np.nan, 0.0))


def _adjusted_dollars(
    values: pd.Series,
    table: pd.DataFrame,
    *,
    factor: str,
) -> np.ndarray:
    if factor not in table:
        raise ValueError(
            f"ACS dollar source {values.name!r} requires adjustment column {factor!r}."
        )
    amount = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    adjustment = pd.to_numeric(table[factor], errors="coerce").to_numpy(
        dtype=np.float64
    )
    observed = ~np.isnan(amount)
    invalid_amount = observed & ~np.isfinite(amount)
    if invalid_amount.any():
        raise ValueError(f"ACS dollar source {values.name!r} must be finite.")
    invalid = observed & (~np.isfinite(adjustment) | (adjustment <= 0))
    if invalid.any():
        raise ValueError(
            f"ACS {factor} must be finite and positive wherever "
            f"{values.name!r} is observed."
        )
    return amount * (adjustment / _INFLATION_FACTOR_DENOMINATOR)


def _add_native(
    table: pd.DataFrame,
    output: str,
    values: np.ndarray,
    *,
    entity: str,
    source_columns: tuple[str, ...],
    transformation: str,
    register: dict[str, Mapping[str, Any]],
) -> None:
    if output in table:
        raise ValueError(
            f"ACS native mapping refuses to overwrite existing column {output!r}."
        )
    table[output] = values
    missing_rows = int(pd.isna(values).sum())
    register[output] = {
        "entity": entity,
        "source_columns": list(source_columns),
        "transformation": transformation,
        "provenance": "acs_2024_1yr_native",
        "observed_rows": int(len(values) - missing_rows),
        "missing_rows": missing_rows,
    }
