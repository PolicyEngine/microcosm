"""FRS household-grid relationships and the ONS household-composition split.

The stage (microcosm#791) reads the licensed FRS household grid — ``relhrp``
(each person's relationship to the household reference person) and the
pairwise ``R01``-``R14`` matrix — and derives four frame columns: the
relationship to the head, each person's role inside an ONS family, the family
index within the household, and the household's ONS Families and households
Table 7 type. From the same grid it marks two kinds of child for
policyengine-uk: those a local authority placed in the household, and those
in non-parental care, the two-child limit's kinship and friends care
exception. The ten household-type values are Chronicle's own category
identifiers for the ``ons.household_type`` dimension, so the frame value, the
manifest declaration, the contract row and the published fact share one
string.

Three code lists, three owners, each named for its source:

* ``FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES`` — DWP's FRS relationship codes
  (UK Data Service SN 9563, FRS 2024-25 question instructions, Household
  Grid: Relationship).
* ``ONS_FAMILY_LINK_CODES`` / ``ONS_DEPENDENT_CHILD_RULE`` /
  ``ONS_ONE_PERSON_AGE_SPLIT`` — the ONS household-type definitions
  (Families and households in the UK: 2025, Measuring the data / Glossary)
  expressed over those FRS codes.
* ``CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS`` — the Chronicle
  ``ons-families-households-2025`` package's ``ons.household_type`` value ids.

The manifest declares the same lists as the ``derive_ons_household_composition``
operation's parameters; :func:`assert_frs_relationships_stage_parameters`
refuses a build whose manifest and runtime disagree on any of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_spine import (
    frs_tab_artifacts,
    mint_vintage_ids,
    normalize_ids,
    read_pinned_tab,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.receipt_counts import rounded_count
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

__all__ = [
    "CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS",
    "FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES",
    "FRS_RELATIONSHIPS_DERIVE_OPERATION_KIND",
    "FRS_RELATIONSHIPS_DOCUMENTATION",
    "FRS_RELATIONSHIPS_OUTPUT_COLUMNS",
    "FRS_RELATIONSHIPS_RECIPROCITY_MISMATCH_TOLERANCE",
    "FRS_GRID_BLANK_CELL_RULE",
    "FRS_GRID_PARENT_CHILD_RULE",
    "FRS_GRID_REVERSE_CODES",
    "FRS_GRID_TRUNCATED_REVERSE_RULE",
    "FRS_RELATIONSHIPS_SOURCE_COLUMNS",
    "FRS_RELATIONSHIPS_STAGE_NAME",
    "FRS_RELATIONSHIPS_TABLES",
    "LOOKED_AFTER_CHILD_RULE",
    "NON_PARENTAL_CARE_CHILD_RULE",
    "ONS_DEPENDENT_CHILD_RULE",
    "ONS_FAMILY_LINK_CODES",
    "ONS_FAMILY_ROLE_VALUES",
    "ONS_ONE_PERSON_AGE_SPLIT",
    "RELATIONSHIP_TO_HEAD_HEAD_LABEL",
    "RELATIONSHIP_TO_HEAD_VALUES",
    "UKFRSRelationshipsResult",
    "UKFRSRelationshipsStageTransform",
    "add_frs_relationships",
    "assert_frs_relationships_stage_parameters",
    "derive_frs_relationships",
    "frs_relationships_domains",
    "frs_relationships_operation_parameters",
]

FRS_RELATIONSHIPS_STAGE_NAME = "frs_relationships"
FRS_RELATIONSHIPS_DERIVE_OPERATION_KIND = "derive_ons_household_composition"
FRS_RELATIONSHIPS_TABLES = ("adult", "child", "househol")
FRS_RELATIONSHIPS_OUTPUT_COLUMNS = (
    "relationship_to_head",
    "ons_family_role",
    "ons_family_index",
    "is_looked_after_by_local_authority",
    "child_limit_non_parental_caring_exception",
    "ons_household_type",
)
FRS_RELATIONSHIPS_PERSON_OUTPUT_COLUMNS = (
    "relationship_to_head",
    "ons_family_role",
    "ons_family_index",
    "is_looked_after_by_local_authority",
    "child_limit_non_parental_caring_exception",
)
FRS_RELATIONSHIPS_HOUSEHOLD_OUTPUT_COLUMNS = ("ons_household_type",)

#: Raw FRS columns the stage reads. ``grid`` is the pairwise relationship
#: matrix keyed to the within-household person number (``person_id % 1000``);
#: ``full_time_education`` lists the adult-tab flag in fallback order (the
#: 2024-25 tape carries ``educft``; earlier tapes carried ``fted``).
FRS_RELATIONSHIPS_SOURCE_COLUMNS: Mapping[str, Any] = {
    "head": "relhrp",
    "head_flag": "hrpid",
    "head_index": "hrpnum",
    "grid": [f"r{index:02d}" for index in range(1, 15)],
    "full_time_education": ["fted", "educft"],
}
FRS_HOUSEHOLD_GRID_MAX_PERSONS = 14

#: DWP FRS Household Grid relationship codes (UK Data Service SN 9563, FRS
#: 2024-25 question instructions, "Relationship"). Code 19 is not issued and
#: 97 is reserved; blank means the person is the household reference person.
FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES: Mapping[int, str] = {
    1: "SPOUSE",
    2: "COHABITEE",
    3: "CHILD",  # son/daughter, including adopted and legal dependent
    4: "STEP_CHILD",
    5: "FOSTER_CHILD",
    6: "CHILD_IN_LAW",
    7: "PARENT",  # father/mother or guardian
    8: "STEP_PARENT",
    9: "FOSTER_PARENT",
    10: "PARENT_IN_LAW",
    11: "SIBLING",  # brother/sister, including adopted
    12: "STEP_SIBLING",  # half-siblings are coded here per the instructions
    13: "FOSTER_SIBLING",
    14: "SIBLING_IN_LAW",
    15: "GRANDCHILD",
    16: "GRANDPARENT",
    17: "OTHER_RELATIVE",
    18: "OTHER_NON_RELATIVE",
    20: "CIVIL_PARTNER",
}
#: Each grid code's reverse: the code the pair's other person records toward
#: the first (a CHILD's parent records PARENT, a GRANDCHILD's grandparent
#: GRANDPARENT; a symmetric code is its own reverse).
FRS_GRID_REVERSE_CODES: Mapping[int, int] = MappingProxyType(
    {
        1: 1,
        2: 2,
        3: 7,
        4: 8,
        5: 9,
        6: 10,
        7: 3,
        8: 4,
        9: 5,
        10: 6,
        11: 11,
        12: 12,
        13: 13,
        14: 14,
        15: 16,
        16: 15,
        17: 17,
        18: 18,
        20: 20,
    }
)
#: FRS 2022-23 (UKDS SN 9252, 3rd edition) keeps, in a cell of a pair whose
#: later person is numbered 6 or above, only the first digit of a two-digit
#: code (11 SIBLING reads as 1 SPOUSE, 17 OTHER_RELATIVE as 1, and so on),
#: which pairs several people with one spouse (microcosm#1765). A cell that
#: holds the first digit of the two-digit reverse of its pair's other code
#: takes that reverse. Where both people are numbered 6 or above and both
#: cells read SPOUSE, both may be cut; they stay a couple only where both are
#: adults of one benefit unit, as an FRS couple is, and are otherwise blanked,
#: since the grid keeps no trace of their codes. The pattern is absent below
#: person 6 and in every other pinned vintage.
FRS_GRID_TRUNCATED_REVERSE_RULE: Mapping[str, Any] = MappingProxyType(
    {
        "vintages": ("2022_23",),
        "from_person": 6,
        "doubly_cut_pairs": (
            "a pair numbered from_person or above whose cells both read SPOUSE "
            "stays a couple only where both are adults of one benefit unit; "
            "otherwise both cells are blanked"
        ),
    }
)
#: A cell a household's grid leaves blank between two of its people takes the
#: reverse of the pair's other code, the one answer the grid allows (FRS
#: 2023-24 leaves such cells; microcosm#1765). A blank facing CHILD or PARENT
#: is first settled by the parent-child rule, by age, so the fill cannot make
#: a natural claim the ages do not fit reciprocal (the review of #1838).
FRS_GRID_BLANK_CELL_RULE = (
    "after the parent-child rule, which settles a blank facing CHILD or PARENT "
    "by age, take the reverse of the pair's other code"
)
#: The grid repairs, in the order the stage runs them; each one's receipt is
#: the distinct households it touched, rounded (``receipt_counts``), since the
#: build sidecar carries it (the review of #1838).
FRS_GRID_REPAIRS = (
    "truncated_reverses_restored",
    "doubly_cut_pairs_blanked",
    "parent_links_settled",
    "parent_links_dropped",
    "blank_cells_filled",
)
#: A pair whose cells conflict, where one side records a natural parent-child
#: link (CHILD or PARENT), is settled by age (microcosm#1765, María's ruling of
#: 1 December 2026). The link stands, and both cells say so, where the parent
#: is at least ``minimum_age_gap`` years older than the child. Otherwise the
#: link is a reporting error (most often a sibling recorded as a child) and
#: the declaring cell takes the reverse of the other side's code; a pair where
#: both sides record such a link and neither fits is blanked. Step and foster
#: links, which can join people close in age, are left to the reciprocity
#: guard.
FRS_GRID_PARENT_CHILD_RULE: Mapping[str, Any] = MappingProxyType(
    {
        "codes": (3, 7),
        "minimum_age_gap": 12,
        # The other side's codes the rule settles against (María's rulings of
        # 1 December 2026: option b, widened): blank, the three sibling codes,
        # grandchild and grandparent, another relative and a non-relative.
        "settles_against": (0, 11, 12, 13, 15, 16, 17, 18),
        "rule": (
            "a conflicting pair where one side records CHILD or PARENT and the "
            "other side records one of the codes settles_against (a sibling, a "
            "grandparent or grandchild, another relative or a non-relative, or "
            "nothing): the link stands, and both cells say so, where the parent "
            "is at least minimum_age_gap years older than the child; otherwise "
            "the declaring cell takes the reverse of the other side's code. A "
            "pair where both sides record CHILD or PARENT keeps the claim whose "
            "ages fit, and is blanked where neither does. Every other conflicting "
            "pair, step, foster, in-law and partner links among them, is left to "
            "the reciprocity guard"
        ),
    }
)
RELATIONSHIP_TO_HEAD_HEAD_LABEL = "HEAD"
RELATIONSHIP_TO_HEAD_VALUES: tuple[str, ...] = (
    RELATIONSHIP_TO_HEAD_HEAD_LABEL,
    *FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES.values(),
)

#: ONS "family" links over the FRS codes: a couple is any partner pair; a
#: child belongs to a parent's family through a natural/adopted or step link
#: (the parent's record carries the reciprocal parent code). Foster, in-law,
#: grandparent and sibling links never form a family (ONS treats foster
#: children and children living without a parent as one-person family units).
ONS_FAMILY_LINK_CODES: Mapping[str, tuple[int, ...]] = {
    "partner": (1, 2, 20),
    "child_of": (3, 4),
    "parent_of": (7, 8),
}
#: ONS dependent child: under 16, or 16-18 and in full-time education, and
#: (by construction of the family assignment) with no partner or own child in
#: the household. 19+ is non-dependent whatever the education status.
ONS_DEPENDENT_CHILD_RULE: Mapping[str, int] = {
    "unconditional_below_age": 16,
    "full_time_education_through_age": 18,
}
#: ONS one-person households split at 65 ("65 or over").
ONS_ONE_PERSON_AGE_SPLIT = 65
ONS_FAMILY_ROLE_VALUES: tuple[str, ...] = (
    "COUPLE_PARTNER",
    "LONE_PARENT",
    "DEPENDENT_CHILD",
    "NON_DEPENDENT_CHILD",
    "INDIVIDUAL",
)
ONS_INDIVIDUAL_FAMILY_INDEX = 0

#: Chronicle ``ons-families-households-2025`` Table 7 ``ons.household_type``
#: value ids, in the published row order. These are the frame values.
CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS: tuple[str, ...] = (
    "lone_households_under_65",
    "lone_households_over_65",
    "unrelated_adult_households",
    "couple_no_children_households",
    "couple_under_3_children_households",
    "couple_3_plus_children_households",
    "couple_non_dependent_children_only_households",
    "lone_parent_dependent_children_households",
    "lone_parent_non_dependent_children_households",
    "multi_family_households",
)
#: The reciprocity guard's tolerance: the most grid pairs a tape may leave
#: one-sided after the repairs below (the blank cells, a vintage's cut codes
#: and the parent-child conflicts), such as a step or foster parent link or a
#: partner link one side records, which the derivation still reads from
#: either side. It was reviewed on the pinned 2024-25 tape; a tape with more
#: refuses for review (microcosm#1765).
FRS_RELATIONSHIPS_RECIPROCITY_MISMATCH_TOLERANCE = 3
#: A child placed by a local authority (policyengine-uk's
#: ``is_looked_after_by_local_authority``): a child-table member under 16 whose
#: grid code toward an adult in their own benefit unit is foster child (5), or
#: toward whom that adult carries the reciprocal foster parent code (9). The
#: FRS puts foster children under 16 in the carer's benefit unit, so without
#: the flag the engine counts them as the carer's own children. At 16 or over
#: the FRS makes a foster child a local authority maintains a separate benefit
#: unit (Benefit Unit Allocation, rule d), so one who stays in the carer's
#: unit has no such allowance and is not marked.
LOOKED_AFTER_CHILD_RULE: Mapping[str, int] = {
    "foster_child_code": 5,
    "foster_parent_code": 9,
    "below_age": 16,
}
#: A child in non-parental care (policyengine-uk's
#: ``child_limit_non_parental_caring_exception``; UC Regs 2013 Sch 12 para 4,
#: CTC Regs 2002 reg 12): a child-table member whom no adult of their own
#: benefit unit claims as a natural, adopted or step child (the child's grid
#: code toward the adult is child or step child, 3 or 4, or the adult's toward
#: the child is parent or step parent, 7 or 8; either side's declaration
#: establishes the link) and whom no local authority placed there. Such a
#: child lives with kinship or friends carers, or with a claimant whose own
#: child is the child's parent. The flag is an upper bound on the exception:
#: a friend or family carer also needs one of para 4(2)'s conditions (a child
#: arrangements order, special guardianship, guardian's allowance, a kinship
#: care order, guardianship, a permanence order, or taking on a child who
#: would otherwise likely be looked after), which the FRS grid does not show,
#: so informal arrangements are flagged too (Vahid's review of #1426). The
#: multiple births, adoption and
#: non-consensual conception exceptions stay false: the FRS has no twin field,
#: and its birth dates are blank (María's ruling of 2026-11-02).
NON_PARENTAL_CARE_CHILD_RULE: Mapping[str, tuple[int, ...]] = {
    "child_codes": (3, 4),
    "parent_codes": (7, 8),
}

FRS_RELATIONSHIPS_DOCUMENTATION: Mapping[str, str] = {
    "frs_codes": (
        "UK Data Service SN 9563 (DOI 10.5255/UKDA-SN-9563-1), FRS 2024-25 "
        "question instructions, Household Grid: Relationship; HRP definition "
        "in the FRS background information and methodology"
    ),
    "ons_definitions": (
        "ONS Families and households in the UK: 2025, Measuring the data and "
        "Glossary (family, dependent and non-dependent children, one-family, "
        "two or more unrelated adults, multi-family households)"
    ),
    "category_ids": (
        "chronicle package ons-families-households-2025, Table 7, dimension "
        "ons.household_type value ids"
    ),
}


def frs_relationships_operation_parameters() -> dict[str, Any]:
    """The ``derive_ons_household_composition`` parameters the runtime implements."""

    return {
        "kind": FRS_RELATIONSHIPS_DERIVE_OPERATION_KIND,
        "source_columns": {
            "head": FRS_RELATIONSHIPS_SOURCE_COLUMNS["head"],
            "head_flag": FRS_RELATIONSHIPS_SOURCE_COLUMNS["head_flag"],
            "head_index": FRS_RELATIONSHIPS_SOURCE_COLUMNS["head_index"],
            "grid": list(FRS_RELATIONSHIPS_SOURCE_COLUMNS["grid"]),
            "full_time_education": list(
                FRS_RELATIONSHIPS_SOURCE_COLUMNS["full_time_education"]
            ),
        },
        "frs_household_grid_relationship_codes": [
            {"code": code, "label": label}
            for code, label in FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES.items()
        ],
        "head_label": RELATIONSHIP_TO_HEAD_HEAD_LABEL,
        "family_link_codes": {
            key: list(codes) for key, codes in ONS_FAMILY_LINK_CODES.items()
        },
        "dependent_child": dict(ONS_DEPENDENT_CHILD_RULE),
        "looked_after_child": dict(LOOKED_AFTER_CHILD_RULE),
        "non_parental_care_child": {
            key: list(codes) for key, codes in NON_PARENTAL_CARE_CHILD_RULE.items()
        },
        "one_person_age_split": ONS_ONE_PERSON_AGE_SPLIT,
        "family_role_values": list(ONS_FAMILY_ROLE_VALUES),
        "household_type_values": list(CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS),
        "reciprocity_mismatch_tolerance": (
            FRS_RELATIONSHIPS_RECIPROCITY_MISMATCH_TOLERANCE
        ),
        "grid_reverse_codes": [
            {"code": code, "reverse": reverse}
            for code, reverse in FRS_GRID_REVERSE_CODES.items()
        ],
        "truncated_reverse_rule": {
            "vintages": list(FRS_GRID_TRUNCATED_REVERSE_RULE["vintages"]),
            "from_person": FRS_GRID_TRUNCATED_REVERSE_RULE["from_person"],
            "doubly_cut_pairs": FRS_GRID_TRUNCATED_REVERSE_RULE["doubly_cut_pairs"],
        },
        "blank_cells": FRS_GRID_BLANK_CELL_RULE,
        "parent_child_conflicts": {
            "codes": list(FRS_GRID_PARENT_CHILD_RULE["codes"]),
            "minimum_age_gap": FRS_GRID_PARENT_CHILD_RULE["minimum_age_gap"],
            "settles_against": list(FRS_GRID_PARENT_CHILD_RULE["settles_against"]),
            "rule": FRS_GRID_PARENT_CHILD_RULE["rule"],
        },
        "documentation": dict(FRS_RELATIONSHIPS_DOCUMENTATION),
    }


def assert_frs_relationships_stage_parameters(stage: SourceStageSpec) -> None:
    """Closed-world drift assert: the manifest declares exactly this stage."""

    if stage.stage != FRS_RELATIONSHIPS_STAGE_NAME:
        raise ValueError(f"frs_relationships transform received stage {stage.stage!r}.")
    operations = list(stage.operations)
    kinds = [operation.kind for operation in operations]
    if kinds != ["read_tables", FRS_RELATIONSHIPS_DERIVE_OPERATION_KIND]:
        raise ValueError(
            "frs_relationships stage must declare read_tables followed by "
            f"{FRS_RELATIONSHIPS_DERIVE_OPERATION_KIND}, got {kinds}."
        )
    declared = {"kind": operations[1].kind, **dict(operations[1].parameters)}
    expected = frs_relationships_operation_parameters()
    for key, value in expected.items():
        if _plain(declared.get(key)) != _plain(value):
            raise ValueError(
                f"frs_relationships stage parameter drift: {key!r} declares "
                f"{declared.get(key)!r} but the runtime implements {value!r}."
            )
    extra = set(declared) - set(expected) - {"reason"}
    if extra:
        raise ValueError(
            f"frs_relationships stage declares parameter(s) {sorted(extra)} that "
            "the runtime does not implement."
        )
    if tuple(stage.outputs) != FRS_RELATIONSHIPS_OUTPUT_COLUMNS:
        raise ValueError(
            "frs_relationships stage outputs drift: manifest declares "
            f"{tuple(stage.outputs)!r}, runtime writes "
            f"{FRS_RELATIONSHIPS_OUTPUT_COLUMNS!r}."
        )


def _plain(value: Any) -> Any:
    """Normalise tuples/lists and mapping proxies so JSON and Python compare."""

    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def frs_relationships_domains() -> dict[str, tuple[str, ...]]:
    """Enum domains of the three string outputs, for gates and tests."""

    return {
        "relationship_to_head": RELATIONSHIP_TO_HEAD_VALUES,
        "ons_family_role": ONS_FAMILY_ROLE_VALUES,
        "ons_household_type": CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS,
    }


@dataclass(frozen=True)
class UKFRSRelationshipsResult:
    """Derived person and household columns plus the stage evidence."""

    person_values: pd.DataFrame
    household_values: pd.DataFrame
    evidence: Mapping[str, Any]


class UKFRSRelationshipsStageTransform:
    """Whole-stage callable for the FRS relationship and composition derivation."""

    def __init__(
        self,
        raw_dir: str | Path,
        *,
        stage: SourceStageSpec,
        vintage: str | None = None,
        vintage_ordinal: int = 0,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.stage = stage
        self.vintage = vintage
        self.vintage_ordinal = vintage_ordinal
        self.last_result: UKFRSRelationshipsResult | None = None

    def __call__(self, frame: Frame) -> Frame:
        result, new_frame = add_frs_relationships(
            frame,
            self.raw_dir,
            stage=self.stage,
            vintage=self.vintage,
            vintage_ordinal=self.vintage_ordinal,
        )
        self.last_result = result
        return new_frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return FRS_RELATIONSHIPS_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": dict(self.last_result.evidence)}


@fragmentation_warnings_silenced()
def add_frs_relationships(
    frame: Frame,
    raw_dir: str | Path,
    *,
    stage: SourceStageSpec,
    vintage: str | None = None,
    vintage_ordinal: int = 0,
) -> tuple[UKFRSRelationshipsResult, Frame]:
    """Read the pinned FRS tabs and write the four relationship columns."""

    assert_frs_relationships_stage_parameters(stage)
    artifacts = frs_tab_artifacts(
        stage, tables=FRS_RELATIONSHIPS_TABLES, vintage=vintage
    )
    tables = {
        table: mint_vintage_ids(
            normalize_ids(
                read_pinned_tab(
                    Path(raw_dir) / str(artifacts[table]["locator"]), artifacts[table]
                )
            ),
            vintage_ordinal,
        )
        for table in FRS_RELATIONSHIPS_TABLES
    }
    person = copy_for_pandas_writes(frame.table("person"))
    household = copy_for_pandas_writes(frame.table("household"))
    weights = frame.weights_for("household").values
    result = derive_frs_relationships(
        person,
        household,
        raw_adult=tables["adult"],
        raw_child=tables["child"],
        raw_household=tables["househol"],
        household_weights=weights,
        vintage=vintage,
    )
    for column in FRS_RELATIONSHIPS_PERSON_OUTPUT_COLUMNS:
        person[column] = result.person_values[column].to_numpy()
    for column in FRS_RELATIONSHIPS_HOUSEHOLD_OUTPUT_COLUMNS:
        household[column] = result.household_values[column].to_numpy()
    new_frame = uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=weights,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(new_frame)
    return result, new_frame


class FRSRelationshipsError(ValueError):
    """A licensed-tape defect the derivation refuses to paper over."""


def derive_frs_relationships(
    person: pd.DataFrame,
    household: pd.DataFrame,
    *,
    raw_adult: pd.DataFrame,
    raw_child: pd.DataFrame,
    raw_household: pd.DataFrame | None = None,
    household_weights: np.ndarray | pd.Series | None = None,
    reciprocity_mismatch_tolerance: int = (
        FRS_RELATIONSHIPS_RECIPROCITY_MISMATCH_TOLERANCE
    ),
    vintage: str | None = None,
) -> UKFRSRelationshipsResult:
    """Derive the relationship, family and household-type columns.

    ``person`` and ``household`` are frame tables (``person_id``,
    ``person_benunit_id``, ``person_household_id``, ``age``,
    ``is_household_head``; ``household_id``). ``raw_adult`` / ``raw_child`` / ``raw_household`` are
    the id-normalised FRS tabs. Pure pandas/numpy; no engine.

    Each household's grid is repaired before it is read: a blank cell takes
    the reverse of its pair's code (:data:`FRS_GRID_BLANK_CELL_RULE`), and in
    a ``vintage`` :data:`FRS_GRID_TRUNCATED_REVERSE_RULE` names, a truncated
    reverse code is restored, and a conflicting natural parent-child link is
    settled by age (:data:`FRS_GRID_PARENT_CHILD_RULE`). The evidence counts
    each repair.
    """

    raw = _aligned_raw_person(person, raw_adult, raw_child)
    person_ids = person["person_id"].to_numpy(dtype="int64")
    household_ids = person["person_household_id"].to_numpy(dtype="int64")
    benunit_ids = person["person_benunit_id"].to_numpy(dtype="int64")
    age_values = pd.to_numeric(person["age"], errors="coerce")
    if age_values.isna().any():
        # A blank age would read as 0 and silently make a dependent child.
        raise FRSRelationshipsError(
            f"{int(age_values.isna().sum())} frame person(s) carry a non-numeric "
            "age; the derivation refuses rather than reading them as 0."
        )
    ages = age_values.to_numpy()
    frame_head = person["is_household_head"].to_numpy(dtype=bool)
    person_index = person_ids % 1000
    grid_columns = list(FRS_RELATIONSHIPS_SOURCE_COLUMNS["grid"])
    grid = (
        raw[grid_columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype="int64")
    )
    relhrp = pd.to_numeric(
        raw[FRS_RELATIONSHIPS_SOURCE_COLUMNS["head"]], errors="coerce"
    )
    hrpid = pd.to_numeric(
        raw.get(FRS_RELATIONSHIPS_SOURCE_COLUMNS["head_flag"]), errors="coerce"
    )
    hrpid = (pd.Series(hrpid, index=raw.index).fillna(0) == 1).to_numpy(dtype=bool)
    fte_column = next(
        (
            column
            for column in FRS_RELATIONSHIPS_SOURCE_COLUMNS["full_time_education"]
            if column in raw.columns
        ),
        None,
    )
    fte_flag = (
        (pd.to_numeric(raw[fte_column], errors="coerce").fillna(0) == 1).to_numpy(
            dtype=bool
        )
        if fte_column is not None
        else np.zeros(len(raw), dtype=bool)
    )
    from_child_tab = (raw["_frs_table"] == "child").to_numpy(dtype=bool)
    in_fte = from_child_tab | fte_flag

    relationship_to_head, unmapped = _relationship_to_head(relhrp, hrpid)
    head_index_by_household = _head_index_by_household(raw_household)

    partner_codes = np.asarray(ONS_FAMILY_LINK_CODES["partner"])
    child_of_codes = np.asarray(ONS_FAMILY_LINK_CODES["child_of"])
    parent_of_codes = np.asarray(ONS_FAMILY_LINK_CODES["parent_of"])
    natural_child_code = int(ONS_FAMILY_LINK_CODES["child_of"][0])
    dep_rule = ONS_DEPENDENT_CHILD_RULE

    family_index = np.zeros(len(person), dtype="int64")
    role = np.full(len(person), "INDIVIDUAL", dtype=object)
    looked_after = np.zeros(len(person), dtype=bool)
    non_parental_care = np.zeros(len(person), dtype=bool)
    household_type: dict[int, str] = {}

    restore_from = (
        int(FRS_GRID_TRUNCATED_REVERSE_RULE["from_person"])
        if vintage in FRS_GRID_TRUNCATED_REVERSE_RULE["vintages"]
        else None
    )
    counters = {
        "head_invariant_violations": 0,
        "hrpnum_mismatches": 0,
        "person_index_gaps": 0,
        "grid_reciprocity_mismatches": 0,
        "multi_partner_persons": 0,
        "parent_tie_breaks": 0,
        "one_family_plus_individuals": 0,
    }
    #: The households each grid repair touched.
    repaired: dict[str, set[int]] = {name: set() for name in FRS_GRID_REPAIRS}
    dependency_counts = {
        "under_16": 0,
        "16_18_fte": 0,
        "16_18_not_fte": 0,
        "19_plus": 0,
    }

    order = np.argsort(household_ids, kind="stable")
    boundaries = np.flatnonzero(np.diff(household_ids[order])) + 1
    for rows in np.split(order, boundaries):
        household_id = int(household_ids[rows[0]])
        n = len(rows)
        p = person_index[rows]
        sort = np.argsort(p, kind="stable")
        rows = rows[sort]
        p = p[sort]
        if p.max() > FRS_HOUSEHOLD_GRID_MAX_PERSONS or not np.array_equal(
            p, np.arange(1, n + 1)
        ):
            counters["person_index_gaps"] += 1
        # M[i, j] = person i's relationship code toward person j.
        matrix = grid[rows][:, np.minimum(p, FRS_HOUSEHOLD_GRID_MAX_PERSONS) - 1]
        np.fill_diagonal(matrix, 0)
        if restore_from is not None:
            restored, blanked = _restore_truncated_reverses(
                matrix,
                p,
                restore_from,
                adult=~from_child_tab[rows],
                benunit=benunit_ids[rows],
            )
            if restored:
                repaired["truncated_reverses_restored"].add(household_id)
            if blanked:
                repaired["doubly_cut_pairs_blanked"].add(household_id)
        # The parent-child rule runs before the blank fill, so a natural claim
        # facing a blank cell is held to the ages first.
        settled, dropped = _settle_parent_child_conflicts(matrix, ages[rows])
        if settled:
            repaired["parent_links_settled"].add(household_id)
        if dropped:
            repaired["parent_links_dropped"].add(household_id)
        if _fill_blank_cells(matrix):
            repaired["blank_cells_filled"].add(household_id)
        partner = np.isin(matrix, partner_codes)
        child_of = np.isin(matrix, child_of_codes)
        parent_of = np.isin(matrix, parent_of_codes)
        foster_child_of = (matrix == LOOKED_AFTER_CHILD_RULE["foster_child_code"]) | (
            matrix.T == LOOKED_AFTER_CHILD_RULE["foster_parent_code"]
        )
        local_benunit = benunit_ids[rows]
        same_unit = local_benunit[:, None] == local_benunit[None, :]
        looked_after[rows] = (
            from_child_tab[rows]
            & (ages[rows] < LOOKED_AFTER_CHILD_RULE["below_age"])
            & (foster_child_of & same_unit).any(axis=1)
        )
        parented_by = np.isin(
            matrix, NON_PARENTAL_CARE_CHILD_RULE["child_codes"]
        ) | np.isin(matrix.T, NON_PARENTAL_CARE_CHILD_RULE["parent_codes"])
        unit_adult = same_unit & ~from_child_tab[rows][None, :]
        non_parental_care[rows] = (
            from_child_tab[rows]
            & ~looked_after[rows]
            & ~(parented_by & unit_adult).any(axis=1)
        )
        counters["grid_reciprocity_mismatches"] += int(
            np.triu(partner != partner.T, 1).sum()
        ) + int((child_of != parent_of.T).sum())

        heads = relationship_to_head[rows] == RELATIONSHIP_TO_HEAD_HEAD_LABEL
        if heads.sum() != 1 or not np.array_equal(heads, frame_head[rows]):
            counters["head_invariant_violations"] += 1
        expected_head_index = head_index_by_household.get(household_id)
        if expected_head_index is not None and (
            heads.sum() != 1 or int(p[heads][0]) != expected_head_index
        ):
            counters["hrpnum_mismatches"] += 1

        partner_any = partner | partner.T
        partner_count = partner_any.sum(axis=1)
        counters["multi_partner_persons"] += int((partner_count > 1).sum())
        has_partner = partner_count > 0
        child_of_any = child_of | parent_of.T
        has_own_child = child_of_any.any(axis=0)
        child_eligible = ~has_partner & ~has_own_child

        local_family = np.zeros(n, dtype="int64")
        local_role = np.full(n, "INDIVIDUAL", dtype=object)
        next_family = 1
        for i in range(n):
            for j in range(i + 1, n):
                if partner_any[i, j] and local_family[i] == 0 and local_family[j] == 0:
                    local_family[i] = local_family[j] = next_family
                    local_role[i] = local_role[j] = "COUPLE_PARTNER"
                    next_family += 1
        for i in range(n):
            if not child_eligible[i]:
                continue
            parents = np.flatnonzero(child_of_any[i])
            if parents.size == 0:
                continue
            couple_families = sorted(
                {
                    int(local_family[q])
                    for q in parents
                    if local_role[q] == "COUPLE_PARTNER"
                }
            )
            if couple_families:
                if len(couple_families) > 1:
                    counters["parent_tie_breaks"] += 1
                local_family[i] = couple_families[0]
                local_role[i] = "CHILD"
                continue
            candidates = [
                q for q in parents if local_role[q] in ("INDIVIDUAL", "LONE_PARENT")
            ]
            if not candidates:
                continue
            ranked = sorted(
                candidates,
                key=lambda q: (0 if matrix[i, q] == natural_child_code else 1, q),
            )
            if len({int(q) for q in ranked}) > 1:
                counters["parent_tie_breaks"] += 1
            q = ranked[0]
            if local_family[q] == 0:
                local_family[q] = next_family
                local_role[q] = "LONE_PARENT"
                next_family += 1
            local_family[i] = local_family[q]
            local_role[i] = "CHILD"

        local_ages = ages[rows]
        local_fte = in_fte[rows]
        for i in np.flatnonzero(local_role == "CHILD"):
            age = int(local_ages[i])
            if age < dep_rule["unconditional_below_age"]:
                dependent = True
                dependency_counts["under_16"] += 1
            elif age <= dep_rule["full_time_education_through_age"]:
                dependent = bool(local_fte[i])
                dependency_counts["16_18_fte" if dependent else "16_18_not_fte"] += 1
            else:
                dependent = False
                dependency_counts["19_plus"] += 1
            local_role[i] = "DEPENDENT_CHILD" if dependent else "NON_DEPENDENT_CHILD"

        families = next_family - 1
        if n == 1:
            value = (
                "lone_households_over_65"
                if int(local_ages[0]) >= ONS_ONE_PERSON_AGE_SPLIT
                else "lone_households_under_65"
            )
        elif families == 0:
            value = "unrelated_adult_households"
        elif families >= 2:
            value = "multi_family_households"
        else:
            members = local_family == 1
            if members.sum() < n:
                counters["one_family_plus_individuals"] += 1
            dependent = int((local_role[members] == "DEPENDENT_CHILD").sum())
            non_dependent = int((local_role[members] == "NON_DEPENDENT_CHILD").sum())
            if (local_role[members] == "COUPLE_PARTNER").any():
                if dependent >= 3:
                    value = "couple_3_plus_children_households"
                elif dependent >= 1:
                    value = "couple_under_3_children_households"
                elif non_dependent >= 1:
                    value = "couple_non_dependent_children_only_households"
                else:
                    value = "couple_no_children_households"
            elif dependent >= 1:
                value = "lone_parent_dependent_children_households"
            else:
                value = "lone_parent_non_dependent_children_households"
        household_type[household_id] = value
        family_index[rows] = local_family
        role[rows] = local_role

    household_table_ids = household["household_id"].to_numpy(dtype="int64")
    missing_households = [
        int(identifier)
        for identifier in household_table_ids
        if int(identifier) not in household_type
    ]
    if missing_households:
        raise FRSRelationshipsError(
            f"{len(missing_households)} household(s) carry no persons on the "
            f"frame and cannot be typed (first: {missing_households[:5]})."
        )
    typed = np.asarray(
        [household_type[int(identifier)] for identifier in household_table_ids],
        dtype=object,
    )
    if household_weights is None:
        weights = np.ones(len(household_table_ids), dtype=float)
    else:
        weights = np.asarray(household_weights, dtype=float)
    type_counts = {
        value: int((typed == value).sum())
        for value in CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS
    }
    type_weighted = {
        value: float(weights[typed == value].sum())
        for value in CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS
    }
    domain_violations = int(
        (~np.isin(relationship_to_head, RELATIONSHIP_TO_HEAD_VALUES)).sum()
        + (~np.isin(role, ONS_FAMILY_ROLE_VALUES)).sum()
        + (~np.isin(typed, CHRONICLE_ONS_HOUSEHOLD_TYPE_VALUE_IDS)).sum()
    )
    family_index_violations = int(((family_index == 0) != (role == "INDIVIDUAL")).sum())
    evidence: dict[str, Any] = {
        "stage": FRS_RELATIONSHIPS_STAGE_NAME,
        "households": int(len(household_table_ids)),
        "persons": int(len(person)),
        **counters,
        "grid_repair_households": {
            name: rounded_count(len(repaired[name])) for name in FRS_GRID_REPAIRS
        },
        "relhrp_unmapped_codes": unmapped,
        "family_index_violations": family_index_violations,
        "domain_violations": domain_violations,
        "dependency_counts": dependency_counts,
        "looked_after_children": int(looked_after.sum()),
        "non_parental_care_children": int(non_parental_care.sum()),
        "household_type_counts": type_counts,
        "household_type_weighted": type_weighted,
        "partition_closes": sum(type_counts.values()) == int(len(household_table_ids)),
        "full_time_education_source": fte_column,
        "reciprocity_mismatch_tolerance": int(reciprocity_mismatch_tolerance),
    }
    _refuse_defects(evidence, reciprocity_mismatch_tolerance)
    person_values = pd.DataFrame(
        {
            "relationship_to_head": relationship_to_head,
            "ons_family_role": role,
            "ons_family_index": family_index,
            "is_looked_after_by_local_authority": looked_after,
            "child_limit_non_parental_caring_exception": non_parental_care,
        },
        index=person.index,
    )
    household_values = pd.DataFrame(
        {"ons_household_type": typed}, index=household.index
    )
    return UKFRSRelationshipsResult(
        person_values=person_values,
        household_values=household_values,
        evidence=evidence,
    )


def _restore_truncated_reverses(
    matrix: np.ndarray,
    person_numbers: np.ndarray,
    from_person: int,
    *,
    adult: np.ndarray,
    benunit: np.ndarray,
) -> tuple[int, int]:
    """Repair one household's cut grid codes (:data:`FRS_GRID_TRUNCATED_REVERSE_RULE`).

    ``matrix`` is the household's grid in person-number order, and ``adult``
    and ``benunit`` mark each person's adult record and benefit unit. The cut
    is in a person's code toward a person numbered ``from_person`` or above,
    so only such a cell is restored: in a pair with one such person, the cell
    toward that person. Returns the cells restored and the doubly cut pairs
    blanked.
    """

    spouse = 1
    restored = 0
    blanked = 0
    for later in range(len(person_numbers)):
        if person_numbers[later] < from_person:
            continue
        for earlier in range(later):
            for cell, other in (
                ((earlier, later), (later, earlier)),
                ((later, earlier), (earlier, later)),
            ):
                if person_numbers[cell[1]] < from_person:
                    continue
                reverse = FRS_GRID_REVERSE_CODES.get(int(matrix[other]))
                # The cut keeps a code's first digit, so only a two-digit
                # code, one whose first digit is not zero, can be cut.
                first_digit = 0 if reverse is None else reverse // 10
                if first_digit and matrix[cell] == first_digit:
                    matrix[cell] = reverse
                    restored += 1
                    break
            couple = bool(
                adult[earlier] and adult[later] and benunit[earlier] == benunit[later]
            )
            if (
                person_numbers[earlier] >= from_person
                and matrix[earlier, later] == spouse
                and matrix[later, earlier] == spouse
                and not couple
            ):
                matrix[earlier, later] = matrix[later, earlier] = 0
                blanked += 1
    return restored, blanked


def _fill_blank_cells(matrix: np.ndarray) -> int:
    """Fill each blank off-diagonal cell with the reverse of its pair's code.

    A pair whose two cells are both blank stays blank. Returns the number of
    cells filled.
    """

    filled = 0
    blank = np.argwhere((matrix == 0) & ~np.eye(len(matrix), dtype=bool))
    for first, second in blank:
        reverse = FRS_GRID_REVERSE_CODES.get(int(matrix[second, first]))
        if reverse is not None:
            matrix[first, second] = reverse
            filled += 1
    return filled


def _settle_parent_child_conflicts(
    matrix: np.ndarray, ages: np.ndarray
) -> tuple[int, int]:
    """Settle one household's conflicting natural parent-child links by age.

    ``matrix`` is the household's grid in person-number order and ``ages``
    each person's age (:data:`FRS_GRID_PARENT_CHILD_RULE`). A pair whose one
    side records CHILD or PARENT and whose other side records a code the rule
    settles against is settled, and so is a pair whose two sides both record
    CHILD or PARENT; every other conflicting pair is left as it is, for the
    reciprocity guard. Returns the links that stand and the links dropped.
    """

    natural = FRS_GRID_PARENT_CHILD_RULE["codes"]
    natural_child, natural_parent = natural
    gap = FRS_GRID_PARENT_CHILD_RULE["minimum_age_gap"]
    settles_against = frozenset(FRS_GRID_PARENT_CHILD_RULE["settles_against"])
    child_codes = ONS_FAMILY_LINK_CODES["child_of"]
    parent_codes = ONS_FAMILY_LINK_CODES["parent_of"]
    settled = 0
    dropped = 0
    for first in range(len(matrix)):
        for second in range(first + 1, len(matrix)):
            ab, ba = int(matrix[first, second]), int(matrix[second, first])
            if (ab in child_codes) == (ba in parent_codes) and (ba in child_codes) == (
                ab in parent_codes
            ):
                continue
            if ab in natural and ba in natural:
                # Two natural claims: the claim the ages fit stands; where
                # neither does, the pair is blanked.
                # Each claim as (child, parent).
                claims = (
                    (first, second) if ab == natural_child else (second, first),
                    (second, first) if ba == natural_child else (first, second),
                )
                fits = [
                    (child, parent)
                    for child, parent in claims
                    if ages[parent] - ages[child] >= gap
                ]
                if fits:
                    child, parent = fits[0]
                    matrix[child, parent] = natural_child
                    matrix[parent, child] = natural_parent
                    settled += 1
                else:
                    matrix[first, second] = matrix[second, first] = 0
                    dropped += 1
                continue
            # The declaring cell, (row, column), and its natural code.
            if ab in natural and ba in settles_against:
                row, column, code = first, second, ab
            elif ba in natural and ab in settles_against:
                row, column, code = second, first, ba
            else:
                continue
            child, parent = (row, column) if code == natural_child else (column, row)
            if ages[parent] - ages[child] >= gap:
                matrix[child, parent] = natural_child
                matrix[parent, child] = natural_parent
                settled += 1
            else:
                matrix[row, column] = FRS_GRID_REVERSE_CODES.get(
                    int(matrix[column, row]), 0
                )
                dropped += 1
    return settled, dropped


def _refuse_defects(evidence: Mapping[str, Any], tolerance: int) -> None:
    failures: list[str] = []
    for key in (
        "head_invariant_violations",
        "hrpnum_mismatches",
        "person_index_gaps",
        "multi_partner_persons",
        "family_index_violations",
        "domain_violations",
    ):
        if int(evidence[key]) != 0:
            failures.append(f"{key}={evidence[key]}")
    if int(evidence["grid_reciprocity_mismatches"]) > int(tolerance):
        failures.append(
            "grid_reciprocity_mismatches="
            f"{evidence['grid_reciprocity_mismatches']} exceeds tolerance {tolerance}"
        )
    if evidence["relhrp_unmapped_codes"]:
        failures.append(f"relhrp_unmapped_codes={evidence['relhrp_unmapped_codes']}")
    if not evidence["partition_closes"]:
        failures.append("household-type partition does not close")
    if failures:
        raise FRSRelationshipsError(
            "FRS relationship derivation refused: " + "; ".join(failures) + "."
        )


def _aligned_raw_person(
    person: pd.DataFrame, raw_adult: pd.DataFrame, raw_child: pd.DataFrame
) -> pd.DataFrame:
    adult = raw_adult.copy()
    adult["_frs_table"] = "adult"
    child = raw_child.copy()
    child["_frs_table"] = "child"
    raw = pd.concat([adult, child], ignore_index=True, sort=False)
    required = [
        "person_id",
        FRS_RELATIONSHIPS_SOURCE_COLUMNS["head"],
        *FRS_RELATIONSHIPS_SOURCE_COLUMNS["grid"],
    ]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise FRSRelationshipsError(
            f"FRS adult/child tabs are missing relationship column(s): {missing}."
        )
    if FRS_RELATIONSHIPS_SOURCE_COLUMNS["head_flag"] not in adult.columns:
        raise FRSRelationshipsError(
            "FRS adult tab is missing the household reference person flag "
            f"{FRS_RELATIONSHIPS_SOURCE_COLUMNS['head_flag']!r}."
        )
    raw = raw.set_index(raw["person_id"].astype("int64"))
    if raw.index.duplicated().any():
        raise FRSRelationshipsError("FRS adult/child tabs repeat a person_id.")
    frame_ids = person["person_id"].astype("int64")
    absent = frame_ids[~frame_ids.isin(raw.index)]
    if len(absent):
        raise FRSRelationshipsError(
            f"{len(absent)} frame person(s) are absent from the FRS adult/child "
            f"tabs (first: {absent.head().tolist()})."
        )
    return raw.reindex(frame_ids.to_numpy()).reset_index(drop=True)


def _relationship_to_head(
    relhrp: pd.Series, hrpid: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    codes = relhrp.to_numpy(dtype=float)
    blank = np.isnan(codes) | (codes == 0)
    labels = np.full(len(codes), "", dtype=object)
    unmapped: dict[str, int] = {}
    labels[blank & hrpid] = RELATIONSHIP_TO_HEAD_HEAD_LABEL
    blank_non_head = int((blank & ~hrpid).sum())
    if blank_non_head:
        unmapped["blank_non_head"] = blank_non_head
    coded = ~blank
    for code, label in FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES.items():
        labels[coded & (codes == code)] = label
    for code in np.unique(codes[coded]):
        if int(code) not in FRS_HOUSEHOLD_GRID_RELATIONSHIP_CODES:
            unmapped[str(int(code))] = int((codes == code).sum())
    coded_head = int((coded & hrpid).sum())
    if coded_head:
        unmapped["coded_head"] = coded_head
    return labels, unmapped


def _head_index_by_household(raw_household: pd.DataFrame | None) -> dict[int, int]:
    if raw_household is None:
        return {}
    column = FRS_RELATIONSHIPS_SOURCE_COLUMNS["head_index"]
    if (
        column not in raw_household.columns
        or "household_id" not in raw_household.columns
    ):
        raise FRSRelationshipsError(
            f"FRS househol tab is missing {column!r} or household_id."
        )
    values = pd.to_numeric(raw_household[column], errors="coerce")
    ids = raw_household["household_id"].astype("int64")
    return {
        int(identifier): int(value)
        for identifier, value in zip(ids, values, strict=True)
        if pd.notna(value)
    }
