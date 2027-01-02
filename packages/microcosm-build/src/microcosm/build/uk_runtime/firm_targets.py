"""The UK firm solve's targets as a ``TargetRegistry`` (microcosm#2090).

:func:`uk_firm_target_registry` states each target as a ``TargetSpec``, with
its source, its hierarchy and the ``uk_firms_targets.json`` target it comes
from. :func:`uk_firm_solve_frame` builds the firm ``Frame`` the registry's
target set compiles on.

A spec may name only columns, so each cell a target counts (a turnover band, a
SIC division, an employment band) is a boolean column of that frame, named
``<axis>_<code>``: ``turnover_band_3``, ``sic_47``. The solve frame is the only
place these columns exist.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from microcosm.build.firms import FIRM_ENTITY, firm_frame
from microcosm.build.uk_runtime.firm_universe import (
    EMPLOYMENT_BAND_NAMES,
    HMRC_BAND_NAMES,
)
from microcosm.calibrate.hierarchy import (
    CalibrationHierarchy,
    HierarchyCategory,
    HierarchyDimension,
    HierarchyGeography,
    HierarchyNode,
)
from microcosm.calibrate.registry import TargetRegistry, TargetSpec
from microcosm.frame import Frame

__all__ = [
    "UK_FIRM_TARGET_FAMILIES",
    "UKFirmTargetFamily",
    "uk_firm_solve_frame",
    "uk_firm_target_loss_weights",
    "uk_firm_target_registry",
]

_PROVIDERS: Mapping[str, HierarchyNode] = {
    "hmrc": HierarchyNode("hmrc", "HM Revenue and Customs"),
    "ons": HierarchyNode("ons", "Office for National Statistics"),
}
#: Category ids are new here and provisional (microcosm#2090).
_VAT = HierarchyCategory("hmrc.vat", "VAT", "hmrc")
_UK_BUSINESS = HierarchyCategory("ons.uk_business", "UK Business", "ons")
_UNITED_KINGDOM = HierarchyGeography("K02000001", "United Kingdom", "country")

#: Cell axis -> (``uk_firms_targets.json`` dimension id, its label).
_DIMENSIONS: Mapping[str, tuple[str, str]] = {
    "turnover_band": ("uk.firm.annual_turnover", "Annual turnover"),
    "employment_band": ("uk.firm.employment_band", "Employment"),
    "sic": ("uk.firm.sic_code", "SIC division"),
}
#: Cell axis -> its band names, in code order. SIC codes have no list.
_BANDS: Mapping[str, tuple[str, ...]] = {
    "turnover_band": HMRC_BAND_NAMES,
    "employment_band": EMPLOYMENT_BAND_NAMES,
}


@dataclass(frozen=True)
class UKFirmTargetFamily:
    """One family of solve targets.

    Attributes:
        label: What the family's targets count.
        measure: The solve frame column they sum.
        axis: The cells they split firms by, or ``None`` for one total.
        category: The published source.
        contract_target_id: The ``uk_firms_targets.json`` target whose table the
            values come from. It names the table, not a resolved Ledger fact:
            a build may read the processed tables instead.
        source: The publication and table.
        importance: The ``UKFirmGenerationConfig`` field that sets the family's
            loss weight.
        signed: Whether a published value may be negative.
        notes: How the values differ from the published cells, if they do.
    """

    label: str
    measure: str
    axis: str | None
    category: HierarchyCategory
    contract_target_id: str
    source: str
    importance: str
    signed: bool = False
    notes: str = ""


_THOUSANDS = "In thousands of pounds."

#: The families in solve row order.
UK_FIRM_TARGET_FAMILIES: Mapping[str, UKFirmTargetFamily] = {
    "hmrc_vat_population": UKFirmTargetFamily(
        label="VAT registered traders",
        measure="propensity",
        axis="turnover_band",
        category=_VAT,
        contract_target_id="hmrc.vat.registered_trader_count.turnover_bands",
        source="HMRC VAT statistics: registered traders by turnover band",
        importance="turnover_importance",
    ),
    "ons_firm_population": UKFirmTargetFamily(
        label="Enterprises (total row)",
        measure="in_frame",
        axis=None,
        category=_UK_BUSINESS,
        contract_target_id="ons.uk_business.enterprise_count.sic_turnover_bands",
        source="ONS UK business: enterprises by SIC division and turnover band",
        importance="population_importance",
        notes="The table's total row.",
    ),
    "hmrc_vat_population_sector": UKFirmTargetFamily(
        label="VAT registered traders",
        measure="propensity",
        axis="sic",
        category=_VAT,
        contract_target_id="hmrc.vat.registered_trader_count.sic_sectors",
        source="HMRC VAT statistics: registered traders by trade sector",
        importance="sector_importance",
        notes=(
            "Scaled so the sectors sum to the turnover bands, which leave out "
            "traders of unknown turnover."
        ),
    ),
    "ons_firm_employment": UKFirmTargetFamily(
        label="Enterprises (summed over SIC)",
        measure="in_frame",
        axis="employment_band",
        category=_UK_BUSINESS,
        contract_target_id="ons.uk_business.enterprise_count.sic_employment_bands",
        source="ONS UK business: enterprises by SIC division and employment band",
        importance="employment_importance",
        notes="Summed over SIC divisions.",
    ),
    "hmrc_vat_liability_sector": UKFirmTargetFamily(
        label="Net VAT liability",
        measure="weighted_liability",
        axis="sic",
        category=_VAT,
        contract_target_id="hmrc.vat.net_liability.sic_sectors",
        source="HMRC VAT statistics: net VAT liability by trade sector",
        importance="vat_liability_sector_importance",
        signed=True,
        notes=_THOUSANDS,
    ),
    "hmrc_vat_liability": UKFirmTargetFamily(
        label="Net VAT liability",
        measure="weighted_liability",
        axis="turnover_band",
        category=_VAT,
        contract_target_id="hmrc.vat.net_liability.turnover_bands",
        source="HMRC VAT statistics: net VAT liability by turnover band",
        importance="vat_liability_band_importance",
        signed=True,
        notes=_THOUSANDS,
    ),
}


def uk_firm_target_registry(
    values: Mapping[str, Mapping[str, float]], *, period: str
) -> TargetRegistry:
    """The solve's targets as facts: family -> cell label -> value.

    ``values`` is ``firm_generation.uk_firm_target_values``'s; its order is the
    solve's row order. ``period`` is the build's data vintage, for every target,
    the ONS ones included.
    """

    return TargetRegistry(
        (
            _spec(family, label, value, period)
            for family, cells in values.items()
            for label, value in cells.items()
        ),
        country="uk",
    )


def uk_firm_solve_frame(
    registry: TargetRegistry,
    *,
    turnover_band: np.ndarray,
    sic_codes: np.ndarray,
    employment_band: np.ndarray,
    propensity: np.ndarray,
    frame_mask: np.ndarray,
    vat_liability_if_registered_k: np.ndarray,
    initial_weights: np.ndarray,
) -> Frame:
    """The firm ``Frame`` that ``registry``'s targets compile on.

    It holds the three measures and one boolean column per cell a target names.
    """

    axes = {
        "turnover_band": np.asarray(turnover_band),
        "sic": np.asarray(sic_codes),
        "employment_band": np.asarray(employment_band),
    }
    propensity = np.asarray(propensity, dtype=np.float64)
    columns = {
        "in_frame": np.asarray(frame_mask, dtype=bool).astype(np.float64),
        "propensity": propensity,
        "weighted_liability": (
            np.asarray(vat_liability_if_registered_k, dtype=np.float64) * propensity
        ),
    }
    for spec in registry:
        if spec.filter is not None and spec.filter not in columns:
            axis, code = spec.filter.rsplit("_", 1)
            columns[spec.filter] = axes[axis] == int(code)
    return firm_frame(
        columns,
        initial_weights,
        firm_id=np.arange(1, len(propensity) + 1, dtype=np.int64),
    )


def uk_firm_target_loss_weights(registry: TargetRegistry, config: object) -> np.ndarray:
    """Each target's loss weight: its family's importance in ``config``."""

    return np.array(
        [
            getattr(config, UK_FIRM_TARGET_FAMILIES[spec.family].importance)
            for spec in registry
        ],
        dtype=np.float64,
    )


def _spec(family_name: str, label: str, value: float, period: str) -> TargetSpec:
    family = UK_FIRM_TARGET_FAMILIES[family_name]
    name = f"{family_name}/{label}"
    if family.axis is None:
        column, dimensions, cell = None, (), ""
    else:
        dimension, code = _dimension(family.axis, label)
        column = f"{family.axis}_{code}"
        dimensions, cell = (dimension,), f", {dimension.value_label}"
    return TargetSpec(
        name=name,
        entity=FIRM_ENTITY,
        value=value,
        measure=family.measure,
        filter=column,
        period=period,
        source=family.source,
        family=family_name,
        signed=family.signed,
        notes=family.notes,
        metadata={"contract_target_id": family.contract_target_id},
        hierarchy=CalibrationHierarchy(
            provider=_PROVIDERS[family.category.provider_id],
            category=family.category,
            geography=_UNITED_KINGDOM,
            dimensions=dimensions,
            target=HierarchyNode(name, f"{family.label}{cell}"),
        ),
    )


def _dimension(axis: str, label: str) -> tuple[HierarchyDimension, int]:
    """The dimension value for one cell, and the cell's code."""

    dimension_id, dimension_label = _DIMENSIONS[axis]
    bands = _BANDS.get(axis)
    code = int(label) if bands is None else bands.index(label)
    if axis == "sic":
        value_label = f"SIC division {code:02d}"
    elif axis == "employment_band":
        value_label = f"{label} employees"
    else:
        value_label = label.replace("_", " ")
    return (
        HierarchyDimension(
            dimension_id,
            dimension_label,
            label,
            value_label,
            None if bands is None else code,
        ),
        code,
    )
