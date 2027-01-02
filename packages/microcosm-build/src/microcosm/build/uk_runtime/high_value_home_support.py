"""UK high-value home support: light copies of the top value stratum of owner
households (microcosm#1240, fix 1).

This stage copies every owner household in the top stratum of its FRS region
``m`` times at equal weight, each copy carrying its index in
``high_value_support_copy_index`` (0 on roots and unsplit households), the
explicit lineage the copy readers read (``household_lineage.UK_COPY_LINEAGE``).
Since microcosm#931 the
stratum ranks England and Wales owners on the values ``was_wealth`` reads off
their (MSOA, council tax band) cell's knots, or their constituency's where they
fall back (microcosm#1521), which the regional property uprating returns them
to. Each copy then takes a place of its own, as another clone of its
household would (María's ruling of 2026-11-25): its own geography key, an
area drawn from its parent's draw inputs, so at its parent's level, its local
authority, BRMA and fuel-relief flag
(:func:`~microcosm.build.uk_runtime.spine_geography.assign_uk_high_value_copy_areas`),
in Great Britain its council tax rescaled to its new authority's Band D
(:func:`~microcosm.build.uk_runtime.spine_council_tax.relocalise_uk_council_tax`),
and, in England and Wales, where the key its home is read at changed (its
(MSOA, council tax band) cell, or its constituency where it falls back), its
home read again off its new key's knots at the point its parent read its own
(:func:`~microcosm.build.uk_runtime.area_home_values.reread_area_home_values`,
María's ruling of 2026-11-30, microcosm#1815; the key since microcosm#1521):
a copy placed again reads every area-read column again. Every other column stays its parent's
(``uk_copy_area_agreement`` checks its region and clone index).

Deterministic and mass-conserving: every household's mass and the total
household mass are conserved exactly. The split's one draw is the stratum's
tie-break, a uniform keyed on each household's own id that orders
households tied on value (microcosm#931); the copies' areas are drawn on
their own keys, and Northern Ireland's BRMAs on their own ids. The home a
moved copy reads again draws nothing: its point is the one ``was_wealth``
kept.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.atomic_geography import AtomicSupport
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.stochastic_assignment import keyed_tie_order
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.area_home_values import (
    AREA_HOME_VALUES_REREAD_REWRITES,
    BAND_COLUMN,
    BAND_OBSERVED_COLUMN,
    CELLS_ARTIFACT_ROLE,
    CELLS_LEVEL,
    CELLS_RESOURCE,
    KNOTS_ARTIFACT_ROLE,
    KNOTS_LEVEL,
    KNOTS_RESOURCE,
    MSOA_COLUMN,
    REGIONAL_REFERENCE_ARTIFACT_ROLE,
    UKAreaHomeValuesReread,
    UKAreaHomeValuesResources,
    load_committed_area_home_values_resources,
    reread_area_home_values,
)
from microcosm.build.uk_runtime.atomic_area_conditioning import (
    UK_SPINE_ATOMIC_AREA_SEED,
    uk_conditioned_assignment_definition,
    uk_conditioned_supports,
)
from microcosm.build.uk_runtime.brma_area_layer import BRMAAreaLayer
from microcosm.build.uk_runtime.cgt_structure import _assert_closed_world_operations
from microcosm.build.uk_runtime.cgt_support import (
    CGT_SUPPORT_EXACT_TOTAL_EXCEPTION,
    _exact_support_weights,
)
from microcosm.build.uk_runtime.council_tax_band_d import (
    SCOTLAND_BAND_D_ARTIFACT_ROLE,
    SCOTLAND_BAND_D_RESOURCE,
    UK_BAND_D_ARTIFACT_ROLE,
    UK_BAND_D_ENGLAND_WALES_RESOURCE,
    UK_BAND_D_FISCAL_YEAR,
    UKCouncilTaxBandD,
    check_scotland_band_d_declaration,
    load_uk_council_tax_band_d,
)
from microcosm.build.uk_runtime.geographic_clones import ladder_clone_index_column
from microcosm.build.uk_runtime.household_lineage import (
    HIGH_VALUE_SUPPORT_COPY_COLUMN,
    HIGH_VALUE_SUPPORT_INDEX_COLUMN,
)
from microcosm.build.uk_runtime.local_authority_input import (
    UK_LOCAL_AUTHORITY_CODE_COLUMN,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.property_localisation import (
    RANK_BASIS_COLUMN,
    SLICE_POINT_COLUMN,
    SUPPORT_STRATUM_LOWER,
    owner_mask,
)
from microcosm.build.uk_runtime.receipt_counts import (
    UK_COUNTED_AMONG_CLONE_ZERO,
    ReceiptCells,
    distinct_count,
    record_source_households,
    rounded_count,
)
from microcosm.build.uk_runtime.regional_uprating import (
    UK_REGIONAL_LAND_VALUES_RESOURCE,
    regional_reference_factors,
)
from microcosm.build.uk_runtime.rfdr_area_layer import RFDRAreaLayer
from microcosm.build.uk_runtime.rowwise_geography import (
    AREA_TYPE_TO_CROSSWALK_COLUMN,
)
from microcosm.build.uk_runtime.spine_council_tax import (
    UK_COUNCIL_TAX_LOCALISE_EXCLUDED_REGIONS,
    UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES,
    UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES,
    relocalise_uk_council_tax,
    uk_scotland_band_d_verification,
)
from microcosm.build.uk_runtime.spine_geography import (
    HIGH_VALUE_COPY_AREAS_OPERATION_KIND,
    UK_HIGH_VALUE_COPY_AREAS_REWRITE_COLUMNS,
    UKHighValueCopyAreasResult,
    assign_uk_high_value_copy_areas,
    high_value_copy_area_parameters,
    load_committed_brma_counts,
    load_committed_brma_layer,
    load_committed_rfdr_layer,
    uk_copy_area_artifacts,
    uk_copy_area_predictor_operation,
)
from microcosm.frame import (
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.rules import assert_rules_engine_country

__all__ = [
    "HIGH_VALUE_SUPPORT_COPIES",
    "HIGH_VALUE_SUPPORT_COPIES_COLUMN",
    "HIGH_VALUE_SUPPORT_COPY_ID_FIELD",
    "HIGH_VALUE_SUPPORT_MASS_CHANGE_REASON",
    "HIGH_VALUE_SUPPORT_OPERATION_KIND",
    "HIGH_VALUE_SUPPORT_STAGE_NAME",
    "HIGH_VALUE_SUPPORT_STRATUM_LOWER",
    "HIGH_VALUE_SUPPORT_TIE_SALT",
    "HIGH_VALUE_SUPPORT_TIE_SEED",
    "UK_HIGH_VALUE_SUPPORT_REWRITES",
    "UKHighValueHomeSupportResult",
    "UKHighValueHomeSupportStageTransform",
    "high_value_support_operation_parameters",
    "high_value_support_tie_break",
    "select_high_value_support_households",
    "split_high_value_support_households",
    "support_uk_high_value_homes",
]

HIGH_VALUE_SUPPORT_STAGE_NAME = "high_value_home_support"
HIGH_VALUE_SUPPORT_OPERATION_KIND = "split_top_value_owner_households"
#: The family's copy count on every member of a split household, root
#: included; 1 on every household the stage left alone.
HIGH_VALUE_SUPPORT_COPIES_COLUMN = "high_value_support_copies"
#: Owner households at or above this weighted within-region rank of
#: ``main_residence_value`` are the stratum (ruled top 5 per cent).
HIGH_VALUE_SUPPORT_STRATUM_LOWER = SUPPORT_STRATUM_LOWER
#: Copies per stratum household, root included (ruled six).
HIGH_VALUE_SUPPORT_COPIES = 6
#: The copy-id field copy ``k`` takes ``k`` in (microcosm#931).
HIGH_VALUE_SUPPORT_COPY_ID_FIELD = "high_value_support"
#: The seed and salt of the stratum's tie-break: owners tied on value take
#: the order of a uniform keyed on their own household_id, then of their ids,
#: not of their ids alone, which always ranked a household's highest copy or
#: clone ordinal highest (microcosm#931).
HIGH_VALUE_SUPPORT_TIE_SEED = 0
HIGH_VALUE_SUPPORT_TIE_SALT = "high_value_home_support:value_tie"
HIGH_VALUE_SUPPORT_MASS_CHANGE_REASON = (
    "High-value home support divides every owner household in the top value "
    "stratum of its region into light copies at equal weight; every household's "
    "mass and the total household mass are conserved."
)
_PERSON_ID_COLUMNS = ("person_id", "person_household_id", "person_benunit_id")
_VALUE_COLUMN = "main_residence_value"
_TENURE_COLUMN = "tenure_type"
_REGION_COLUMN = "region"
_CONSTITUENCY_COLUMN = AREA_TYPE_TO_CROSSWALK_COLUMN["constituency"]
#: The columns the stage rewrites on its copies once they are made: their
#: place (the geography key, the area and ladder, the local authority, the
#: BRMA and the fuel-relief flag), then the household bill and rebate and the
#: person council tax reduction G6 wrote at the parent's authority
#: (microcosm#931), then the home G8 read at the parent's key and the
#: property total that holds it (microcosm#1815).
UK_HIGH_VALUE_SUPPORT_REWRITES = (
    *UK_HIGH_VALUE_COPY_AREAS_REWRITE_COLUMNS,
    *UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES,
    *UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES,
    *AREA_HOME_VALUES_REREAD_REWRITES,
)
#: Every artifact the copies' placement, council tax and homes read, by (role,
#: resource): the FRS release, the names roster, the BRMA layer and counts and
#: the RFDR layer, then the two Band D resources G6 prices at, then the
#: stock table's value block, the constituency knots and the regional
#: reference G8 reads homes at.
_ARTIFACTS = (
    *uk_copy_area_artifacts(),
    (UK_BAND_D_ARTIFACT_ROLE, UK_BAND_D_ENGLAND_WALES_RESOURCE),
    (SCOTLAND_BAND_D_ARTIFACT_ROLE, SCOTLAND_BAND_D_RESOURCE),
    (CELLS_ARTIFACT_ROLE, CELLS_RESOURCE),
    (KNOTS_ARTIFACT_ROLE, KNOTS_RESOURCE),
    (REGIONAL_REFERENCE_ARTIFACT_ROLE, UK_REGIONAL_LAND_VALUES_RESOURCE),
)
_VERIFY_KIND, _VERIFY_PARAMETERS = uk_scotland_band_d_verification()


@dataclass(frozen=True)
class UKHighValueHomeSupportResult:
    """Split frame and the executed-effect receipt of the support stage.

    The split alone (:func:`split_high_value_support_households`) leaves
    ``copy_areas``, ``band_d``, ``moved_sources``, ``home_values`` and
    ``reread_sources`` unset; the stage (:func:`support_uk_high_value_homes`)
    sets them once its copies are placed, their council tax rescaled and
    their homes read again. ``home_values`` stays unset on a frame whose WAS
    stage localised no home.

    ``region_rows`` and ``totals`` are the receipt's cells as it prints them
    (:class:`microcosm.build.uk_runtime.receipt_counts.ReceiptCells`): counts
    of distinct source households among geographic clone 0's rows, rounded,
    and weighted masses, withheld where one or two source households carry
    them. The row counts beside them (``households_selected``,
    ``copies_created``, ``households_before``, ``households_after``,
    ``owner_households``, ``moved_sources``, ``reread_sources``) are exact,
    for the code that reads the result; they are in no receipt and never in
    the repr.
    """

    frame: Frame
    region_rows: tuple[dict[str, object], ...]
    totals: Mapping[str, object] = field(repr=False)
    households_selected: int = field(repr=False)
    copies_created: int = field(repr=False)
    selected_mass: float = field(repr=False)
    households_before: int = field(repr=False)
    households_after: int = field(repr=False)
    owner_households: int = field(repr=False)
    old_total: float
    new_total: float
    stratum_lower: float = HIGH_VALUE_SUPPORT_STRATUM_LOWER
    copies: int = HIGH_VALUE_SUPPORT_COPIES
    copy_areas: UKHighValueCopyAreasResult | None = field(default=None, repr=False)
    band_d: UKCouncilTaxBandD | None = field(default=None, repr=False)
    moved_sources: int | None = field(default=None, repr=False)
    home_values: UKAreaHomeValuesReread | None = field(default=None, repr=False)
    reread_sources: int | None = field(default=None, repr=False)

    def evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = {
            "stage": HIGH_VALUE_SUPPORT_STAGE_NAME,
            "counted_among": UK_COUNTED_AMONG_CLONE_ZERO,
            "regions": [dict(row) for row in self.region_rows],
            "totals": dict(self.totals),
            "mass": {
                "old_total": float(self.old_total),
                "new_total": float(self.new_total),
            },
            "parameters": {
                "stratum_lower": float(self.stratum_lower),
                "copies": int(self.copies),
            },
        }
        if self.copy_areas is not None:
            evidence["copy_areas"] = self.copy_areas.evidence()
        if self.band_d is not None and self.moved_sources is not None:
            evidence["council_tax"] = {
                "band_d": {
                    "england_wales": {
                        "resource": UK_BAND_D_ENGLAND_WALES_RESOURCE,
                        "sha256": self.band_d.england_wales_sha256,
                    },
                    "scotland": {
                        "resource": SCOTLAND_BAND_D_RESOURCE,
                        "sha256": self.band_d.scotland_sha256,
                        "source_fact_feed": dict(self.band_d.scotland_source_fact_feed),
                    },
                },
                "counted_among": UK_COUNTED_AMONG_CLONE_ZERO,
                "moved_copy_source_households": rounded_count(self.moved_sources),
                "excluded_regions": list(UK_COUNCIL_TAX_LOCALISE_EXCLUDED_REGIONS),
            }
        if self.home_values is not None and self.reread_sources is not None:
            evidence["home_value"] = {
                "cells": {
                    "resource": CELLS_RESOURCE,
                    "sha256": self.home_values.cells_sha256,
                },
                "knots": {
                    "resource": KNOTS_RESOURCE,
                    "sha256": self.home_values.knots_sha256,
                },
                "regional_reference": {
                    "resource": UK_REGIONAL_LAND_VALUES_RESOURCE,
                    "sha256": self.home_values.regional_reference_sha256,
                },
                "slice_point_column": SLICE_POINT_COLUMN,
                "counted_among": UK_COUNTED_AMONG_CLONE_ZERO,
                "reread_copy_source_households": rounded_count(self.reread_sources),
            }
        if self.copy_areas is not None or self.band_d is not None:
            evidence["rewrites"] = list(UK_HIGH_VALUE_SUPPORT_REWRITES)
        return evidence


def high_value_support_operation_parameters() -> tuple[
    tuple[str, dict[str, object]], ...
]:
    """The reviewed operations the manifests must carry verbatim, in order.

    The split; the Scottish Band D resource's feed check, as G6 declares it;
    the engine predictor Northern Ireland's copies consume for their BRMA;
    then the copies' placement (:func:`high_value_copy_area_parameters`),
    their council tax rescaled to their new authority (microcosm#931) and
    their homes read again at their new key (microcosm#1815, microcosm#1521).
    """

    return (
        (
            HIGH_VALUE_SUPPORT_OPERATION_KIND,
            {
                "stratum_lower": HIGH_VALUE_SUPPORT_STRATUM_LOWER,
                "copies": HIGH_VALUE_SUPPORT_COPIES,
                "stratum_rule": (
                    "within each FRS region and geographic clone, owner households "
                    "(tenure owned outright "
                    "or with a mortgage, main_residence_value > 0, positive weight) "
                    "ordered by main_residence_value ascending, households tied on "
                    "it in ascending order of a uniform keyed on their own "
                    "household_id under seed and salt, then household_id ascending; "
                    "a household whose weighted mid-rank (cumulative weight before "
                    "it plus half its own, over the owner weight of its region and "
                    "clone) is at or above stratum_lower is selected"
                ),
                "seed": HIGH_VALUE_SUPPORT_TIE_SEED,
                "salt": HIGH_VALUE_SUPPORT_TIE_SALT,
                "copy_rule": (
                    "every selected household becomes copies rows at weight / "
                    f"copies, {CGT_SUPPORT_EXACT_TOTAL_EXCEPTION}"
                ),
                "id_remapping": (
                    "copy-id table field high_value_support; copy k takes every "
                    "entity id + k x the field's radix (10**12)"
                ),
                "flag_column": HIGH_VALUE_SUPPORT_COPY_COLUMN,
                "copies_column": HIGH_VALUE_SUPPORT_COPIES_COLUMN,
                "copy_index_column": HIGH_VALUE_SUPPORT_INDEX_COLUMN,
                "values": (
                    "every column copied unchanged, then each copy placed, its "
                    "council tax rescaled and its home read again at its new key "
                    "by assign_high_value_copy_areas; every other "
                    "column stays its parent's"
                ),
                "weight_kind_out": "importance",
                "conservation": "exact_total",
                "declared_factor": 1.0,
                "reason": HIGH_VALUE_SUPPORT_MASS_CHANGE_REASON,
            },
        ),
        (_VERIFY_KIND, dict(_VERIFY_PARAMETERS)),
        uk_copy_area_predictor_operation(),
        (
            HIGH_VALUE_COPY_AREAS_OPERATION_KIND,
            {
                **high_value_copy_area_parameters(),
                "council_tax": {
                    "authority_column": UK_LOCAL_AUTHORITY_CODE_COLUMN,
                    "band_d_resources": {
                        "england_wales": UK_BAND_D_ENGLAND_WALES_RESOURCE,
                        "scotland": SCOTLAND_BAND_D_RESOURCE,
                    },
                    "band_d_year": UK_BAND_D_FISCAL_YEAR,
                    "scaled_columns": {
                        "household": list(UK_COUNCIL_TAX_LOCALISE_HOUSEHOLD_REWRITES),
                        "person": list(UK_COUNCIL_TAX_LOCALISE_PERSON_REWRITES),
                    },
                    "rule": (
                        "on each copy whose local_authority_code changed, every "
                        "scaled column times the new authority's Band D over the "
                        "former one's, one correctly rounded product of exact "
                        "rationals: council_tax_localise's amount at the new "
                        "authority, since the copy keeps its parent's draw cell"
                    ),
                    "excluded_regions": list(UK_COUNCIL_TAX_LOCALISE_EXCLUDED_REGIONS),
                },
                "home_value": {
                    "cells": CELLS_RESOURCE,
                    "cells_level": CELLS_LEVEL,
                    "msoa_column": MSOA_COLUMN,
                    "band_column": BAND_COLUMN,
                    "band_observed_column": BAND_OBSERVED_COLUMN,
                    "constituency_column": _CONSTITUENCY_COLUMN,
                    "knots": KNOTS_RESOURCE,
                    "knots_level": KNOTS_LEVEL,
                    "regional_reference": UK_REGIONAL_LAND_VALUES_RESOURCE,
                    "slice_point_column": SLICE_POINT_COLUMN,
                    "factor_denominator": RANK_BASIS_COLUMN,
                    "rewritten_columns": list(AREA_HOME_VALUES_REREAD_REWRITES),
                    "rule": (
                        "on each England and Wales copy whose key changed (its "
                        "(msoa_code, council_tax_band) cell where it reads one, "
                        "else its constituency_code, as was_wealth's area home "
                        "values key it), main_residence_value is np.interp(the "
                        "slice point was_wealth kept, grid, the new key's knots) "
                        "divided by its FRS region's factor and multiplied back by "
                        "it, a home at its knots' cap taking the largest quotient "
                        "the factor multiplies back to the cap or below: the "
                        "value was_wealth's area home values and "
                        "regional_property_uprating leave a home of that point "
                        "there; the factor is regional_property_uprating's, taken "
                        "on the households before the split; property_wealth "
                        "moves by the same amount"
                    ),
                    "kept": (
                        "a copy in Scotland or Northern Ireland, a copy whose "
                        "key did not change and every root keep their "
                        "value; a frame whose WAS stage localised no home reads "
                        "none again"
                    ),
                },
                "rewrites": list(UK_HIGH_VALUE_SUPPORT_REWRITES),
            },
        ),
    )


def high_value_support_tie_break() -> tuple[int, str]:
    """The declared seed and salt of the stratum's tie-break.

    Read from the reviewed operation the manifests restate verbatim
    (:func:`high_value_support_operation_parameters`), so the stage keys its
    ties on the declared pair (microcosm#931).
    """

    operation = dict(high_value_support_operation_parameters())[
        HIGH_VALUE_SUPPORT_OPERATION_KIND
    ]
    return int(operation["seed"]), str(operation["salt"])


def _stratum_owners(
    tenure_type: np.ndarray, value: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """The households a region's stratum ranks: owners with a positive home
    value and a positive weight."""

    return (
        owner_mask(tenure_type)
        & (np.asarray(value, dtype=float) > 0)
        & (np.asarray(weights, dtype=float) > 0)
    )


def select_high_value_support_households(
    *,
    household_ids: np.ndarray,
    weights: np.ndarray,
    region: np.ndarray,
    tenure_type: np.ndarray,
    value: np.ndarray,
    stratum_lower: float = HIGH_VALUE_SUPPORT_STRATUM_LOWER,
    seed: int,
    salt: str,
    clone: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[dict[str, object], ...]]:
    """The owner households in the top value stratum of each region.

    Owners are ranked by value ascending, owners tied on value by a uniform
    keyed on their own household id under ``seed`` and ``salt``, then by id
    (:func:`microcosm.build.stochastic_assignment.keyed_tie_order`); ``seed``
    and ``salt`` have no default (the stage passes
    :func:`high_value_support_tie_break`). Returns the selection mask aligned
    to the inputs and one receipt row per region (owner households, owner
    mass, households selected, selected mass and the value rank the stratum
    starts at). A region without owner households selects nothing and says
    so.

    ``clone`` is each household's geographic clone. The stratum is then
    taken within each region and clone, on that clone's owners alone, so
    clone 0 selects what a one-clone spine selects whatever the other clones'
    values are (microcosm#1815): since the area home values read each clone's
    value at its own place, a household's clones no longer share one
    value, and a rank over every clone's owners moved clone 0's selection. A
    region's receipt row adds its clones up. Without ``clone`` the rows are
    one clone.
    """
    ids = np.asarray(household_ids)
    weight = np.asarray(weights, dtype=float)
    region = np.asarray(region).astype(str)
    values = np.asarray(value, dtype=float)
    if not (len(ids) == len(weight) == len(region) == len(values)):
        raise ValueError("High-value support selection inputs must align.")
    if not 0 < stratum_lower < 1:
        raise ValueError("stratum_lower must be in (0, 1).")
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError(
            "High-value support selection weights must be finite and non-negative."
        )
    if not np.isfinite(values).all():
        raise ValueError("High-value support selection values must be finite.")
    owner = _stratum_owners(tenure_type, values, weight)
    if clone is None:
        clones = np.zeros(len(ids), dtype=np.int64)
    else:
        clones = np.asarray(clone)
        if clones.shape != ids.shape:
            raise ValueError("High-value support selection inputs must align.")
    selected = np.zeros(len(ids), dtype=bool)
    rows: list[dict[str, object]] = []
    for code in sorted(set(region)):
        in_region = owner & (region == code)
        owners = 0
        owner_mass = 0.0
        chosen_count = 0
        chosen_mass = 0.0
        for index in np.unique(clones[in_region]).tolist():
            pool = np.flatnonzero(in_region & (clones == index))
            order = pool[keyed_tie_order(values[pool], ids[pool], seed=seed, salt=salt)]
            pool_weight = weight[order]
            total = float(pool_weight.sum())
            cumulative = np.cumsum(pool_weight)
            mid_rank = (cumulative - pool_weight / 2.0) / total
            chosen = order[mid_rank >= stratum_lower]
            selected[chosen] = True
            owners += int(pool.size)
            owner_mass += total
            chosen_count += int(chosen.size)
            chosen_mass += float(weight[chosen].sum())
        rows.append(
            {
                "region": code,
                "owner_households": owners,
                "owner_mass": owner_mass,
                "households_selected": chosen_count,
                "selected_mass": chosen_mass,
            }
        )
    return selected, tuple(rows)


@fragmentation_warnings_silenced()
def split_high_value_support_households(
    frame: Frame,
    *,
    stratum_lower: float = HIGH_VALUE_SUPPORT_STRATUM_LOWER,
    copies: int = HIGH_VALUE_SUPPORT_COPIES,
) -> UKHighValueHomeSupportResult:
    """Split the top value stratum of each region's owners into light copies.

    Each selected household of weight ``w`` becomes ``copies`` rows at
    ``w / copies``; the root keeps its ids, copy ``k`` takes every entity id
    plus ``k`` times the declared radix of the copy-id table's
    ``high_value_support`` field (so every incoming id must sit below it),
    records ``k`` in ``high_value_support_copy_index`` and carries a full copy
    of its person and benefit-unit rows. The exact-total correction lands on
    an unselected household, the first of the 64 heaviest that can carry it
    (:data:`microcosm.build.uk_runtime.cgt_support.CGT_SUPPORT_CORRECTION_CANDIDATES`),
    so every root and copy weighs bitwise ``w / copies``. Only where none of
    them can does spi_support's shared fallback place it, and that row can be
    a root or copy, then off ``w / copies`` by about one ulp of the total
    (:func:`microcosm.build.uk_runtime.cgt_support._exact_support_weights`).
    Refuses a frame this stage has already split.
    """
    if isinstance(copies, bool) or copies < 2:
        raise ValueError("High-value support copies must be an integer of at least 2.")
    validate_uk_national_frame(frame)
    # The person and benefit-unit tables are only read and joined below; the
    # household table gains the stage's columns before it is joined.
    person = frame.table("person")
    benunit = frame.table("benunit")
    household = copy_for_pandas_writes(frame.table("household"))
    for column in (
        HIGH_VALUE_SUPPORT_COPY_COLUMN,
        HIGH_VALUE_SUPPORT_COPIES_COLUMN,
        HIGH_VALUE_SUPPORT_INDEX_COLUMN,
    ):
        if column in household.columns:
            raise ValueError(
                f"The high-value home support stage already ran: the household "
                f"table carries {column!r}."
            )
    for column in (_VALUE_COLUMN, _TENURE_COLUMN, _REGION_COLUMN):
        if column not in household.columns:
            raise ValueError(
                f"The high-value home support stage needs household.{column}."
            )
    weights = np.asarray(frame.weights_for("household").values, dtype=float)
    old_total = frame.weights_for("household").total
    household_ids = household["household_id"].to_numpy()
    tie_seed, tie_salt = high_value_support_tie_break()
    selected, region_rows = select_high_value_support_households(
        household_ids=household_ids,
        weights=weights,
        region=household[_REGION_COLUMN].to_numpy(),
        tenure_type=household[_TENURE_COLUMN].to_numpy(),
        value=household[_VALUE_COLUMN].to_numpy(),
        stratum_lower=stratum_lower,
        seed=tie_seed,
        salt=tie_salt,
        clone=(
            household[ladder_clone_index_column("household")].to_numpy()
            if ladder_clone_index_column("household") in household.columns
            else None
        ),
    )
    # The receipt's cells, read on the incoming frame: every copy made below
    # shares its root's source household, so the copies add no source.
    cells = ReceiptCells.of(
        {"person": person, "benunit": benunit, "household": household},
        "household",
        weights,
        stage=HIGH_VALUE_SUPPORT_STAGE_NAME,
    )
    regions = household[_REGION_COLUMN].to_numpy().astype(str)
    owner = _stratum_owners(
        household[_TENURE_COLUMN].to_numpy(),
        household[_VALUE_COLUMN].to_numpy(),
        weights,
    )
    printed_rows: list[dict[str, object]] = []
    for row in region_rows:
        in_region = regions == str(row["region"])
        printed_rows.append(
            {
                "region": str(row["region"]),
                "owner_households": cells.count(owner & in_region),
                "owner_mass": cells.weighted(
                    float(row["owner_mass"]), owner & in_region
                ),
                "households_selected": cells.count(selected & in_region),
                "selected_mass": cells.weighted(
                    float(row["selected_mass"]), selected & in_region
                ),
            }
        )
    copy_counts = np.ones(len(household), dtype="int64")
    copy_counts[selected] = int(copies)
    for table, columns in (
        (person, _PERSON_ID_COLUMNS),
        (benunit, ("benunit_id",)),
        (household, ("household_id",)),
    ):
        for column in columns:
            copy_id_table.require_below(
                table[column],
                HIGH_VALUE_SUPPORT_COPY_ID_FIELD,
                what=f"incoming {column} values",
            )
    household[HIGH_VALUE_SUPPORT_COPY_COLUMN] = False
    household[HIGH_VALUE_SUPPORT_COPIES_COLUMN] = copy_counts
    household[HIGH_VALUE_SUPPORT_INDEX_COLUMN] = np.zeros(len(household), dtype="int64")
    incumbent_weights = weights / copy_counts
    copy_person: list[pd.DataFrame] = []
    copy_benunit: list[pd.DataFrame] = []
    copy_household: list[pd.DataFrame] = []
    copy_weights: list[np.ndarray] = []
    for k in range(1, int(copy_counts.max())):
        family = copy_counts > k
        family_ids = set(household_ids[family].tolist())
        members = person["person_household_id"].isin(family_ids).to_numpy()
        family_person = person.loc[members].copy()
        family_benunit = benunit.loc[
            benunit["benunit_id"].isin(set(family_person["person_benunit_id"]))
        ].copy()
        family_household = household.loc[family].copy()
        for column in _PERSON_ID_COLUMNS:
            family_person[column] = copy_id_table.mint(
                family_person[column], HIGH_VALUE_SUPPORT_COPY_ID_FIELD, k
            )
        family_benunit["benunit_id"] = copy_id_table.mint(
            family_benunit["benunit_id"], HIGH_VALUE_SUPPORT_COPY_ID_FIELD, k
        )
        family_household["household_id"] = copy_id_table.mint(
            family_household["household_id"], HIGH_VALUE_SUPPORT_COPY_ID_FIELD, k
        )
        family_household[HIGH_VALUE_SUPPORT_COPY_COLUMN] = True
        family_household[HIGH_VALUE_SUPPORT_INDEX_COLUMN] = np.full(
            int(family.sum()), k, dtype="int64"
        )
        copy_person.append(family_person)
        copy_benunit.append(family_benunit)
        copy_household.append(family_household)
        copy_weights.append(incumbent_weights[family])
    final_person = pd.concat([person, *copy_person], ignore_index=True)
    final_benunit = pd.concat([benunit, *copy_benunit], ignore_index=True)
    final_household = pd.concat([household, *copy_household], ignore_index=True)
    final_weights = np.concatenate([incumbent_weights, *copy_weights])
    exact = _exact_support_weights(
        final_weights,
        target=old_total,
        whole=np.flatnonzero(~selected & (incumbent_weights > 0.0)),
    )
    receipt = MassChangeRecord(
        entity="household",
        old_total=old_total,
        new_total=exact.total,
        declared_factor=1.0,
        reason=HIGH_VALUE_SUPPORT_MASS_CHANGE_REASON,
    )
    result = uk_national_frame(
        person=final_person,
        benunit=final_benunit,
        household=final_household,
        time_period=uk_time_period(frame),
        weight_kind=WeightKind.IMPORTANCE,
        household_weights=exact.values,
        mass_log=(*frame.mass_log, receipt),
    )
    validate_uk_national_frame(result)
    selected_mass = float(weights[selected].sum())
    return UKHighValueHomeSupportResult(
        frame=result,
        region_rows=tuple(printed_rows),
        totals={
            "owner_households": cells.count(owner),
            "households_selected": cells.count(selected),
            "selected_mass": cells.weighted(selected_mass, selected),
            "copy_rows_off_declared": rounded_count(
                _copy_rows_off_declared(
                    final_household[HIGH_VALUE_SUPPORT_INDEX_COLUMN].to_numpy(),
                    selected=int(selected.sum()),
                    copies=int(copies),
                )
            ),
        },
        households_selected=int(selected.sum()),
        copies_created=int((copy_counts - 1).sum()),
        selected_mass=selected_mass,
        households_before=int(len(household)),
        households_after=int(len(final_household)),
        owner_households=int(sum(int(row["owner_households"]) for row in region_rows)),
        old_total=float(old_total),
        new_total=float(exact.total),
        stratum_lower=float(stratum_lower),
        copies=int(copies),
    )


def _copy_rows_off_declared(
    copy_index: np.ndarray, *, selected: int, copies: int
) -> int:
    """How many copy rows the split frame is off its declared rule by.

    Every selected household carries one row at each copy index from 1 to
    ``copies`` - 1 and no other household carries a copy, so each of those
    indexes holds ``selected`` rows and no row holds a higher one. Returns
    the rows missing or in excess over the indexes, zero on a frame that
    kept the rule: the receipt prints it, and its gate holds it to zero.
    """

    index = np.asarray(copy_index, dtype=np.int64)
    held = np.bincount(index[index > 0], minlength=copies)[1:]
    expected = np.zeros(len(held), dtype=np.int64)
    expected[: copies - 1] = selected
    return int(np.abs(held - expected).sum())


def _with_tables(frame: Frame, household: pd.DataFrame, person: pd.DataFrame) -> Frame:
    """``frame`` with ``household`` and ``person`` in place of its own tables;
    ids, weights, strata, the mass log and the metadata are the frame's own,
    and the benefit-unit table and every column the two hold unchanged share
    the frame's memory."""

    # The household weights pass through unchanged. Annotated so the stage's
    # static walk meets microcosm.frame's Weights module; the check after
    # replace_tables is what uses the annotated name.
    weights: Weights = frame.weights_for("household")
    result = frame.replace_tables(household=household, person=person)
    if result.weights_for("household") is not weights:
        raise ValueError(
            "The high-value home support frame carries its input's household weights."
        )
    validate_uk_national_frame(result)
    return result


def support_uk_high_value_homes(
    frame: Frame,
    *,
    definition: Mapping[str, object],
    supports: Mapping[str, AtomicSupport],
    engine: object,
    brma_layer: BRMAAreaLayer,
    brma_layer_sha256: str,
    count_resource: Mapping[str, Any],
    count_resource_sha256: str,
    rfdr_layer: RFDRAreaLayer,
    rfdr_layer_sha256: str,
    band_d: UKCouncilTaxBandD,
    home_values: UKAreaHomeValuesResources,
    stratum_lower: float = HIGH_VALUE_SUPPORT_STRATUM_LOWER,
    copies: int = HIGH_VALUE_SUPPORT_COPIES,
) -> UKHighValueHomeSupportResult:
    """The whole stage: the split, each copy's place, council tax and home.

    :func:`split_high_value_support_households` first, at ``stratum_lower``
    and ``copies`` (the ruled ones unless a test passes others). Then every
    copy it made takes a place of its own
    (:func:`~microcosm.build.uk_runtime.spine_geography.assign_uk_high_value_copy_areas`):
    its own key and an area drawn from its parent's draw inputs, as another
    clone of its household would be (María's ruling of 2026-11-25). Then, on
    each Great Britain copy whose authority changed, the bill, the rebate and
    the person reduction G6 wrote at its parent's authority are rescaled to
    its new authority's Band D
    (:func:`~microcosm.build.uk_runtime.spine_council_tax.relocalise_uk_council_tax`).
    Then each England and Wales copy whose key changed (its (MSOA, band)
    cell, or its constituency where it falls back) reads its home again off
    its new key's knots, at the point ``was_wealth`` kept and under the
    regional uprating's factor, taken on ``frame``'s
    households before the split
    (:func:`~microcosm.build.uk_runtime.area_home_values.reread_area_home_values`,
    microcosm#1815). Every root and every other column keeps its values. The
    evidence adds the placement's and, among clone-0 rows, the distinct
    source households whose copies changed authority and those whose copies
    read their home again, each rounded.

    A frame that carries neither the kept draw nor the kept point holds no
    localised home (its WAS stage did not declare the area home values), so
    no home is read again. One that carries the draw without the point was
    built before the point was kept and is refused, by name.
    """

    incoming = frame.table("household")
    localised = RANK_BASIS_COLUMN in incoming.columns
    if localised != (SLICE_POINT_COLUMN in incoming.columns):
        raise ValueError(
            f"The high-value home support stage reads {RANK_BASIS_COLUMN!r} and "
            f"{SLICE_POINT_COLUMN!r} together: the WAS stage's area home values "
            "write both, and a moved copy reads its home again at the second "
            "under the factor on the first (microcosm#1815)."
        )
    factors = (
        regional_reference_factors(
            incoming,
            home_values.regional_reference,
            denominator_column=RANK_BASIS_COLUMN,
        )
        if localised
        else {}
    )
    split = split_high_value_support_households(
        frame, stratum_lower=stratum_lower, copies=copies
    )
    before = split.frame.table("household")[UK_LOCAL_AUTHORITY_CODE_COLUMN].to_numpy(
        dtype=object
    )
    constituencies_before = (
        split.frame.table("household")[_CONSTITUENCY_COLUMN].to_numpy(dtype=object)
        if localised
        else None
    )
    msoas_before = (
        split.frame.table("household")[MSOA_COLUMN].to_numpy(dtype=object)
        if localised
        else None
    )
    placed = assign_uk_high_value_copy_areas(
        split.frame,
        stage=HIGH_VALUE_SUPPORT_STAGE_NAME,
        definition=definition,
        supports=supports,
        engine=engine,
        brma_layer=brma_layer,
        brma_layer_sha256=brma_layer_sha256,
        count_resource=count_resource,
        count_resource_sha256=count_resource_sha256,
        rfdr_layer=rfdr_layer,
        rfdr_layer_sha256=rfdr_layer_sha256,
    )
    rescaled = relocalise_uk_council_tax(
        placed.frame.table("household"),
        placed.frame.table("person"),
        rows=placed.copies,
        authorities_before=before,
        band_d=band_d,
    )
    # Each table with its rescaled columns alone replaced; pandas shares the
    # other columns rather than copying the tables.
    household = placed.frame.table("household").assign(
        **{
            str(rescaled.council_tax.name): rescaled.council_tax,
            str(rescaled.council_tax_rebate.name): rescaled.council_tax_rebate,
        }
    )
    person = placed.frame.table("person").assign(
        **{
            str(rescaled.council_tax_benefit_reported.name): (
                rescaled.council_tax_benefit_reported
            )
        }
    )
    reread: UKAreaHomeValuesReread | None = None
    if constituencies_before is not None:
        reread = reread_area_home_values(
            household,
            rows=placed.copies,
            constituencies_before=constituencies_before,
            msoas_before=msoas_before,
            factors=factors,
            resources=home_values,
        )
        household = household.assign(
            **dict(
                zip(
                    AREA_HOME_VALUES_REREAD_REWRITES,
                    (reread.value, reread.property_wealth),
                    strict=True,
                )
            )
        )
    result = _with_tables(placed.frame, household, person)
    sources = record_source_households(
        result, "household", stage=HIGH_VALUE_SUPPORT_STAGE_NAME
    )
    clone_zero = _clone_zero(household)
    return replace(
        split,
        frame=result,
        copy_areas=placed,
        band_d=band_d,
        moved_sources=distinct_count(sources, rescaled.moved & clone_zero),
        home_values=reread,
        reread_sources=(
            None
            if reread is None
            else distinct_count(sources, reread.reread & clone_zero)
        ),
    )


def _clone_zero(household: pd.DataFrame) -> np.ndarray:
    """Rows of geographic clone 0: every row of a table without the index."""

    column = ladder_clone_index_column("household")
    if column not in household.columns:
        return np.ones(len(household), dtype=bool)
    return household[column].to_numpy(dtype=np.int64) == 0


def _assert_high_value_support_stage_parameters(stage: SourceStageSpec) -> None:
    """Bind the stage manifest to the reviewed code constants (closed world)."""
    _assert_closed_world_operations(stage, high_value_support_operation_parameters())
    if stage.stage != HIGH_VALUE_SUPPORT_STAGE_NAME:
        raise ValueError(
            f"Expected stage {HIGH_VALUE_SUPPORT_STAGE_NAME!r}, got {stage.stage!r}."
        )
    expected_outputs = (
        HIGH_VALUE_SUPPORT_COPY_COLUMN,
        HIGH_VALUE_SUPPORT_COPIES_COLUMN,
        HIGH_VALUE_SUPPORT_INDEX_COLUMN,
    )
    if (
        tuple(stage.outputs) != expected_outputs
        or tuple(stage.rewrites) != UK_HIGH_VALUE_SUPPORT_REWRITES
    ):
        raise ValueError(
            "The high-value home support stage writes exactly its flag, copy-count "
            "and copy-index columns, and rewrites its copies' place, council tax "
            f"and home; the manifest must declare outputs {expected_outputs} and "
            f"rewrites {UK_HIGH_VALUE_SUPPORT_REWRITES}, got "
            f"{tuple(stage.outputs)} / {tuple(stage.rewrites)}."
        )
    if stage.grain != "household":
        raise ValueError(
            "The high-value home support stage moves household mass; grain must be "
            f"'household', got {stage.grain!r}."
        )
    declared = sorted(
        (str(artifact.get("role")), str(artifact.get("resource")))
        for artifact in stage.artifacts
        if artifact.get("runtime_sha256_required") is True
    )
    if len(stage.artifacts) != len(_ARTIFACTS) or declared != sorted(_ARTIFACTS):
        raise ValueError(
            "The high-value home support stage reads the artifacts "
            f"{list(_ARTIFACTS)} (role, resource), each with "
            "runtime_sha256_required: true, and no other; the stage declares "
            f"{len(stage.artifacts)} artifact(s)."
        )


@dataclass(frozen=True)
class UKHighValueHomeSupportStageTransform:
    """Whole-stage transform for the high-value home support stage.

    ``engine`` is the UK rules engine and ``supports`` the three conditioned
    supports' bytes, keyed by system, each held to canonical bytes, as the
    SPI-copy area stage's transform takes them. ``band_d`` is the Band D the
    copies' council tax is rescaled at: the committed resources
    (``load_uk_council_tax_band_d``) unless a test supplies one.
    ``home_values`` holds the value block, the knots and the regional
    reference the moved copies' homes are read at again: the committed ones
    (``load_committed_area_home_values_resources``) unless a test supplies
    them. Constructing
    the transform checks the stage it runs as, builds G2's definition with
    G2's seed, decodes the supports and loads the committed BRMA layer and
    counts and the RFDR layer; running it runs the Scottish resource's
    runtime arm with the frame's period, then
    :func:`support_uk_high_value_homes`.
    """

    stage: SourceStageSpec
    engine: object = field(repr=False)
    supports: Mapping[str, bytes] = field(repr=False)
    band_d: UKCouncilTaxBandD | None = field(default=None, repr=False, compare=False)
    home_values: UKAreaHomeValuesResources | None = field(
        default=None, repr=False, compare=False
    )
    definition: Mapping[str, object] = field(init=False, repr=False, compare=False)
    decoded_supports: Mapping[str, AtomicSupport] = field(
        init=False, repr=False, compare=False
    )
    brma_layer: BRMAAreaLayer = field(init=False, repr=False, compare=False)
    brma_layer_sha256: str = field(init=False, compare=False)
    count_resource: Mapping[str, Any] = field(init=False, repr=False, compare=False)
    count_resource_sha256: str = field(init=False, compare=False)
    rfdr_layer: RFDRAreaLayer = field(init=False, repr=False, compare=False)
    rfdr_layer_sha256: str = field(init=False, compare=False)
    last_result: UKHighValueHomeSupportResult | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        _assert_high_value_support_stage_parameters(self.stage)
        if self.band_d is not None and not isinstance(self.band_d, UKCouncilTaxBandD):
            raise TypeError(
                "The high-value home support stage rescales council tax at a "
                "UKCouncilTaxBandD."
            )
        # The definition holds every support to canonical bytes.
        definition = uk_conditioned_assignment_definition(
            self.supports, seed=UK_SPINE_ATOMIC_AREA_SEED
        )
        decoded = uk_conditioned_supports(self.supports)
        brma_layer, brma_layer_sha256 = load_committed_brma_layer()
        counts, counts_sha256 = load_committed_brma_counts()
        rfdr_layer, rfdr_layer_sha256 = load_committed_rfdr_layer()
        band_d = (
            self.band_d if self.band_d is not None else load_uk_council_tax_band_d()
        )
        if self.home_values is not None and not isinstance(
            self.home_values, UKAreaHomeValuesResources
        ):
            raise TypeError(
                "The high-value home support stage reads its copies' homes again "
                "at a UKAreaHomeValuesResources."
            )
        home_values = (
            self.home_values
            if self.home_values is not None
            else load_committed_area_home_values_resources()
        )
        for name, value in (
            ("definition", definition),
            ("decoded_supports", MappingProxyType(decoded)),
            ("brma_layer", brma_layer),
            ("brma_layer_sha256", brma_layer_sha256),
            ("count_resource", MappingProxyType(dict(counts))),
            ("count_resource_sha256", counts_sha256),
            ("rfdr_layer", rfdr_layer),
            ("rfdr_layer_sha256", rfdr_layer_sha256),
            ("band_d", band_d),
            ("home_values", home_values),
        ):
            object.__setattr__(self, name, value)

    def __call__(self, frame: Frame) -> Frame:
        _assert_high_value_support_stage_parameters(self.stage)
        assert_rules_engine_country(self.engine, "uk")
        verify = next(
            operation
            for operation in self.stage.operations
            if operation.kind == _VERIFY_KIND
        )
        check_scotland_band_d_declaration(
            verify.parameters,
            stage=HIGH_VALUE_SUPPORT_STAGE_NAME,
            period=int(uk_time_period(frame)),
        )
        result = support_uk_high_value_homes(
            frame,
            definition=self.definition,
            supports=self.decoded_supports,
            engine=self.engine,
            brma_layer=self.brma_layer,
            brma_layer_sha256=self.brma_layer_sha256,
            count_resource=self.count_resource,
            count_resource_sha256=self.count_resource_sha256,
            rfdr_layer=self.rfdr_layer,
            rfdr_layer_sha256=self.rfdr_layer_sha256,
            band_d=self.band_d,
            home_values=self.home_values,
        )
        object.__setattr__(self, "last_result", result)
        return result.frame

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return (
            HIGH_VALUE_SUPPORT_COPY_COLUMN,
            HIGH_VALUE_SUPPORT_COPIES_COLUMN,
            HIGH_VALUE_SUPPORT_INDEX_COLUMN,
        )

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_result is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": self.last_result.evidence()}
