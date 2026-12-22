"""FRS council-tax cell-mean imputation, and Scotland's bills levelled to its published liability.

Stage ``frs_council_tax`` derives each household's bill from the FRS
household tab. Stage ``scottish_council_tax_level`` levels Scotland's bills
to the Scottish Government's measure of the 2024-25 liability once, after the
FRS years are aged, so a build that pools FRS years levels every year's bills
together in the anchor year's money (microcosm#1765).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_spine import (
    SCOTTISH_WATER_CHARGES_REDUCTION_RECIPIENT_SHARE,
    WEEKS_IN_YEAR,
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
from microcosm.build.uk_runtime.receipt_counts import (
    distinct_count,
    record_source_households,
    rounded_count,
    support_band,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

SCOTLAND_GVTREGNO = 12
NORTHERN_IRELAND_GVTREGNO = 13
#: Raw household cells the derivation reads; the pinned tab carries them all.
FRS_COUNCIL_TAX_RAW_COLUMNS = (
    "ctannual",
    "ctpaid",
    "ctreb",
    "ctrebamt",
    "gvtregno",
    "ctband",
    "adulth",
    "cwatamt1",
    "csewamt1",
    "cwatamtd",
)
#: FRS 2024-25 question CTPaid, "Does anyone living here pay Council Tax?":
#: 1 yes, 2 no because the council pays (a rebate), 3 no because the household
#: does not have to. Northern Ireland, which pays domestic rates, is not asked.
FRS_CTPAID_PAYS = 1
#: Share of the gross Scottish water and sewerage charges that DWP's CTANNUAL
#: carries for a council tax reduction recipient. Netting 65% of the gross
#: charges brings Scottish recipients' bills to the non-recipient cells (ratio
#: 1.00 overall, 0.98-1.01 in bands A-F; uk-data#499), the Water Charges
#: Reduction Scheme's 35% maximum; non-recipients carry the gross charges in
#: full, status discount or not: netted that way, discounted bills sit at
#: 0.75 to 0.76 of undiscounted ones in the same band, the 25% discount.
SCOTTISH_CHARGES_IN_RECIPIENT_BILL = SCOTTISH_WATER_CHARGES_REDUCTION_RECIPIENT_SHARE
FRS_COUNCIL_TAX_STAGE_NAME = "frs_council_tax"
#: The stage that levels Scotland's bills, after the FRS years are aged.
SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME = "scottish_council_tax_level"
#: The household region that marks a Scottish household on the frame.
SCOTLAND_REGION = "SCOTLAND"
FRS_COUNCIL_TAX_IMPUTATION_KIND = "impute_cell_means"
#: The household column naming the branch each stage-5 bill takes, or
#: ``not_levied`` in Northern Ireland (``derive_council_tax_provenance``):
#: one of the four values below.
FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN = "council_tax_bill_provenance"
#: The bill is the observed CTANNUAL, netted of Scotland's water and sewerage
#: charges, with any reported reduction added back: an observed gross bill. A
#: household without a reported reduction whose CTANNUAL is zero and whose
#: CTPAID is not 1 (2, 3 or blank) keeps its zero bill under this value too.
FRS_COUNCIL_TAX_BILL_OBSERVED_GROSS = "observed_gross"
#: CTANNUAL is negative or blank, or zero where someone pays and no reduction
#: is reported: the bill is the cell mean.
FRS_COUNCIL_TAX_BILL_MISSING = "missing"
#: A reduction is reported (CTREB 1) without a positive CTREBAMT: the bill is
#: the larger of the netted CTANNUAL and the cell mean.
FRS_COUNCIL_TAX_BILL_UNKNOWN_REDUCTION = "unknown_reduction"
#: Northern Ireland, which pays domestic rates, not council tax.
FRS_COUNCIL_TAX_BILL_NOT_LEVIED = "not_levied"
FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES = (
    FRS_COUNCIL_TAX_BILL_OBSERVED_GROSS,
    FRS_COUNCIL_TAX_BILL_MISSING,
    FRS_COUNCIL_TAX_BILL_UNKNOWN_REDUCTION,
    FRS_COUNCIL_TAX_BILL_NOT_LEVIED,
)
#: The graph's string dtype, which the provenance column is stored in.
_PROVENANCE_DTYPE = pd.StringDtype(storage="python")
#: The household columns the stage writes: the bill, then its provenance,
#: which the release boundary drops and council_tax_localise alone reads.
FRS_COUNCIL_TAX_OUTPUT_COLUMNS = ("council_tax", FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN)
FRS_COUNCIL_TAX_BUILD_PERIOD = 2024
VERIFY_VENDORED_FACT_RESOURCE_KIND = "verify_vendored_fact_resource"
#: S2(a) of the November event-data plan (microcosm#1095): the FRS's Scottish
#: bills sum to about 9% below the Scottish Government's own measure of the
#: 2024-25 liability, while the bound Scottish band stock already gives the
#: household mix, so the stage levels the bills' amounts, not the weights.
FRS_COUNCIL_TAX_LEVELLING_KIND = "level_scottish_council_tax"
SCOTTISH_BAND_D_LIABILITY_ROLE = "scotgov_band_d_liability_facts"
SCOTTISH_BAND_D_LIABILITY_RESOURCE = "scotgov_band_d_liability_facts.json"
#: CTAXBASE 2025's Band D equivalent dwellings before council tax reduction at
#: September 2024, the middle of 2024-25, for each council area.
SCOTTISH_BAND_D_EQUIVALENTS_RECORD_SET = "scotgov.ctaxbase2025.band_d_equivalents.y2024"
SCOTTISH_BAND_D_EQUIVALENTS_CONCEPT = "scotgov.council_tax.band_d_equivalents"
#: CTAS 2026's average Band D council tax for 2024-25, for each council area.
SCOTTISH_BAND_D_RATES_RECORD_SET = "scotgov.ctas2026.band_d.fy2024"
SCOTTISH_BAND_D_RATE_CONCEPT = "scotgov.council_tax.average_band_d"
SCOTTISH_COUNCIL_AREA_COUNT = 32
#: B11 of the November event-data plan's PR3 (microcosm#1095; Vahid's second
#: review of microcosm#1550, Should 2): the liability counts every chargeable
#: dwelling, including second homes and liable empty homes that no FRS
#: household occupies, so the level is the liability times Scotland's
#: main-residence share at September 2024, in dwellings, since no published
#: table splits Band D equivalents by class.
SCOTLAND_COUNTRY_CODE = "S92000003"
#: CTAXBASE 2024's chargeable dwellings in Scotland at September 2024.
SCOTTISH_CHARGEABLE_DWELLINGS_RECORD_SET = (
    "scotgov.ctaxbase2024.chargeable_dwellings.scotland"
)
SCOTTISH_CHARGEABLE_DWELLINGS_CONCEPT = "scotgov.chargeable_dwellings_total"
#: Second homes, and empty homes liable for council tax (empty more than six
#: months), in Scotland at September 2024 (Second homes and empty properties
#: in September 2025, from the councils' CTAXBASE returns).
SCOTTISH_SECOND_HOMES_RECORD_SET = (
    "scotgov.second_homes_empty_properties_2025.second_homes.y2024"
)
SCOTTISH_SECOND_HOMES_CONCEPT = "scotgov.council_tax.second_homes"
SCOTTISH_EMPTY_HOMES_RECORD_SET = (
    "scotgov.second_homes_empty_properties_2025.empty_properties.y2024"
)
SCOTTISH_EMPTY_HOMES_CONCEPT = "scotgov.council_tax.empty_properties"


def frs_council_tax_operation_parameters() -> dict[str, Any]:
    """The ``impute_cell_means`` declaration ``derive_council_tax`` implements."""

    return {
        "kind": FRS_COUNCIL_TAX_IMPUTATION_KIND,
        "cells": ["gvtregno", "ctband", "adulth == 1"],
        "donor_filter": "raw ctreb != 1 and ctannual > 0",
        "missing": (
            "raw ctannual < 0 or NaN, or ctannual == 0 with ctpaid == 1 and ctreb "
            "!= 1; a vintage whose HOUSEHOL tab lacks CTPAID (2022-23, 2023-24) "
            "takes it from WHYNOCT, which the FRS asks exactly when no council tax "
            "is paid and no reduction is received: 3 where WHYNOCT gives a reason, "
            "else 1, blank where CTREB is 1 and in Northern Ireland "
            "(frs_spine.ctpaid_from_whynoct; María's ruling of 1 Dec 2026, "
            "microcosm#1765)"
        ),
        "value": (
            "council tax before council tax reduction: CTANNUAL net of the "
            "Scottish water and sewerage charges ((CWATAMT1 + CSEWAMT1) x "
            "52, at 0.65 where CTREB is 1; CWATAMTD where CWATAMT1 is not "
            "positive), plus CTREBAMT x 52 where CTREB is 1 and CTREBAMT "
            "> 0; a CTREB 1 household without a positive CTREBAMT takes the "
            "larger of its netted CTANNUAL and its cell mean"
        ),
    }


def frs_council_tax_provenance_operation_parameters() -> dict[str, Any]:
    """The ``derive`` declaration ``derive_council_tax_provenance`` implements."""

    return {
        "kind": "derive",
        "output": FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
        "formula": (
            "first match: not_levied where raw gvtregno == 13 (Northern "
            "Ireland, which pays domestic rates), whatever branch its bill "
            "takes; else the branch derive_council_tax takes: missing where "
            "the bill is missing (raw ctannual < 0 or NaN, or ctannual == 0 "
            "with ctpaid == 1 and ctreb != 1); observed_gross where ctreb == 1 "
            "and ctrebamt > 0 (the reported reduction added back); "
            "unknown_reduction where ctreb == 1 (the larger of the netted "
            "ctannual and the cell mean); else observed_gross (the netted "
            "ctannual, kept at zero where ctannual == 0 and ctpaid != 1, as "
            "with ctpaid 2 and 3)"
        ),
    }


def frs_council_tax_resource_operation_parameters() -> dict[str, Any]:
    """The ``verify_vendored_fact_resource`` declaration the Scottish level reads."""

    return {
        "kind": VERIFY_VENDORED_FACT_RESOURCE_KIND,
        "artifact_role": SCOTTISH_BAND_D_LIABILITY_ROLE,
        "resource": SCOTTISH_BAND_D_LIABILITY_RESOURCE,
        "feed_pin": "chronicle_feed.json",
        "record_sets": [
            SCOTTISH_BAND_D_EQUIVALENTS_RECORD_SET,
            SCOTTISH_BAND_D_RATES_RECORD_SET,
            SCOTTISH_CHARGEABLE_DWELLINGS_RECORD_SET,
            SCOTTISH_SECOND_HOMES_RECORD_SET,
            SCOTTISH_EMPTY_HOMES_RECORD_SET,
        ],
        "source_vintage": (
            "CTAXBASE 2025 Band D equivalents at September 2024; CTAS 2026 "
            "average Band D for 2024-25; CTAXBASE 2024 chargeable dwellings, "
            "and second homes and empty properties (6 months +) from Second "
            "homes and empty properties in September 2025, in Scotland at "
            "September 2024"
        ),
        "mapped_build_period": FRS_COUNCIL_TAX_BUILD_PERIOD,
        "period_mapping": "september_base_within_and_band_d_of_the_build_tax_year",
        "require_before_source_read": True,
        "runtime_sha256_required": True,
        "fail_on_mismatch": True,
    }


def frs_council_tax_levelling_operation_parameters() -> dict[str, Any]:
    """The ``level_scottish_council_tax`` declaration ``level_scottish_council_tax`` implements."""

    return {
        "kind": FRS_COUNCIL_TAX_LEVELLING_KIND,
        "output": "council_tax",
        "households": "region == SCOTLAND",
        "level": (
            "the sum over Scotland's 32 council areas of CTAXBASE 2025's Band D "
            "equivalent dwellings before council tax reduction at September 2024 "
            "times CTAS 2026's average Band D council tax for 2024-25, times "
            "Scotland's main-residence share at September 2024: one less its "
            "second homes and its empty homes liable for council tax (empty more "
            "than 6 months) over its CTAXBASE 2024 chargeable dwellings, in "
            "dwellings, since no published table splits Band D equivalents by "
            "class"
        ),
        "stored": (
            "the Scottish households' council_tax as frs_council_tax derives it "
            "and frs_year_aging ages it, at the spine design weights"
        ),
        "factor": (
            "level / stored, one factor on every Scottish household's council_tax; "
            "a frame with no Scottish bill to level keeps its bills as derived; it "
            "runs once, after the FRS years are aged, so a build that pools FRS "
            "years levels every year's bills together (microcosm#1765)"
        ),
        "weights": "spine_design_weights",
    }


def frs_council_tax_operations() -> tuple[dict[str, Any], ...]:
    """Every declaration after ``read_tables``, in the order the stage runs them."""

    return (
        frs_council_tax_operation_parameters(),
        frs_council_tax_provenance_operation_parameters(),
    )


def scottish_council_tax_level_operations() -> tuple[dict[str, Any], ...]:
    """The levelling stage's declarations, in the order it runs them."""

    return (
        frs_council_tax_resource_operation_parameters(),
        frs_council_tax_levelling_operation_parameters(),
    )


def frs_council_tax_resource_artifact() -> dict[str, Any]:
    """The levelling stage's artifact for the vendored Scottish Band D facts."""

    return {
        "role": SCOTTISH_BAND_D_LIABILITY_ROLE,
        "kind": "public_aggregate_reference",
        "resource": SCOTTISH_BAND_D_LIABILITY_RESOURCE,
        "format": "json",
        "runtime_sha256_required": True,
    }


def assert_frs_council_tax_stage_parameters(stage: SourceStageSpec) -> None:
    """Closed-world drift assert: the manifest declares the implemented rules.

    The stage reads its table, imputes the bill
    (:func:`frs_council_tax_operation_parameters`) and derives the bill's
    provenance (:func:`frs_council_tax_provenance_operation_parameters`), in
    that order (:func:`frs_council_tax_operations`), each declaration exactly
    as those functions state it. Scotland's bills are levelled by stage
    ``scottish_council_tax_level``
    (:func:`assert_scottish_council_tax_level_stage_parameters`).
    """

    if stage.stage != FRS_COUNCIL_TAX_STAGE_NAME:
        raise ValueError(f"frs_council_tax transform received stage {stage.stage!r}.")
    operations = list(stage.operations)
    kinds = [operation.kind for operation in operations]
    expected_operations = frs_council_tax_operations()
    expected_kinds = ["read_tables", *(str(op["kind"]) for op in expected_operations)]
    if kinds != expected_kinds:
        raise ValueError(
            f"frs_council_tax stage must declare {', '.join(expected_kinds)}, in "
            f"that order, got {kinds}."
        )
    for operation, expected in zip(operations[1:], expected_operations, strict=True):
        declared = {"kind": operation.kind, **dict(operation.parameters)}
        drifted = sorted(
            key
            for key in {*declared, *expected}
            if _plain(declared.get(key)) != _plain(expected.get(key))
        )
        if drifted:
            raise ValueError(
                f"frs_council_tax {operation.kind} declaration drifted from the "
                f"rule the runtime implements on parameter(s) {drifted} "
                "(uk-data#496/#499, microcosm#1095, microcosm#931)."
            )


def assert_scottish_council_tax_level_stage_parameters(stage: SourceStageSpec) -> None:
    """Closed-world drift assert for the levelling stage.

    It checks the vendored Scottish Band D facts and levels Scotland's bills
    to them (:func:`scottish_council_tax_level_operations`), each declaration
    exactly as those functions state it, declares the facts' artifact once
    (:func:`frs_council_tax_resource_artifact`), writes no new column and
    rewrites ``council_tax`` alone.
    """

    if stage.stage != SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME:
        raise ValueError(
            f"The Scottish council tax level received stage {stage.stage!r}."
        )
    operations = list(stage.operations)
    expected_operations = scottish_council_tax_level_operations()
    kinds = [operation.kind for operation in operations]
    expected_kinds = [str(op["kind"]) for op in expected_operations]
    if kinds != expected_kinds:
        raise ValueError(
            f"{SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME} must declare "
            f"{', '.join(expected_kinds)}, in that order, got {kinds}."
        )
    for operation, expected in zip(operations, expected_operations, strict=True):
        declared = {"kind": operation.kind, **dict(operation.parameters)}
        drifted = sorted(
            key
            for key in {*declared, *expected}
            if _plain(declared.get(key)) != _plain(expected.get(key))
        )
        if drifted:
            raise ValueError(
                f"{SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME} {operation.kind} "
                "declaration drifted from the rule the runtime implements on "
                f"parameter(s) {drifted} (microcosm#1095, microcosm#1765)."
            )
    expected_artifact = frs_council_tax_resource_artifact()
    resources = [
        {key: artifact.get(key) for key in expected_artifact}
        for artifact in stage.artifacts
        if artifact.get("role") == SCOTTISH_BAND_D_LIABILITY_ROLE
    ]
    if resources != [expected_artifact]:
        raise ValueError(
            f"{SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME} must declare exactly one "
            f"{SCOTTISH_BAND_D_LIABILITY_ROLE} artifact, {expected_artifact}; "
            f"got {resources}."
        )
    if tuple(stage.outputs) or tuple(stage.rewrites) != ("council_tax",):
        raise ValueError(
            f"{SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME} rewrites council_tax alone "
            f"and writes no new column; the manifest declares outputs "
            f"{list(stage.outputs)} and rewrites {list(stage.rewrites)}."
        )


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class ScottishCouncilTaxLevel:
    """Scotland's 2024-25 council tax before council tax reduction, from its councils.

    The liability sums, over the 32 council areas, the area's Band D equivalent
    dwellings before council tax reduction times its average Band D council
    tax: the liability after discounts and exemptions that council tax
    reduction is then taken from, as the stage's bills are. ``total`` is that
    liability times Scotland's main-residence share, one less its second homes
    and liable empty homes over its chargeable dwellings at September 2024, so
    it leaves out the dwellings no FRS household occupies (B11).
    """

    total: float
    receipt: Mapping[str, Any]


def scottish_council_tax_level_from_rows(
    rows: Sequence[Mapping[str, Any]],
) -> ScottishCouncilTaxLevel:
    """The level from the vendored rows; refused unless both tables cover the same 32 areas."""

    def by_area(record_set: str, concept: str) -> dict[str, float]:
        values: dict[str, float] = {}
        for row in rows:
            layout = row.get("layout") or {}
            geography = row.get("geography") or {}
            if layout.get("record_set_id") != record_set:
                continue
            if geography.get("level") != "local_authority":
                continue
            if row.get("concept") != concept:
                raise ValueError(
                    f"{record_set} carries concept {row.get('concept')!r}, not {concept!r}."
                )
            area = str(geography.get("id"))
            if not area.startswith("S12"):
                raise ValueError(f"{record_set} carries a non-Scottish area {area!r}.")
            if area in values:
                raise ValueError(f"{record_set} carries {area} twice.")
            value = float(row["value"])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{record_set} gives {area} a non-positive value.")
            values[area] = value
        return values

    def scotland(record_set: str, concept: str) -> float:
        values: list[float] = []
        for row in rows:
            layout = row.get("layout") or {}
            geography = row.get("geography") or {}
            if layout.get("record_set_id") != record_set:
                continue
            if geography.get("level") != "country" or row.get("concept") != concept:
                continue
            if str(geography.get("id")) != SCOTLAND_COUNTRY_CODE:
                raise ValueError(
                    f"{record_set} carries a country other than Scotland, "
                    f"{geography.get('id')!r}."
                )
            value = float(row["value"])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{record_set} gives Scotland a non-positive {concept}."
                )
            values.append(value)
        if len(values) != 1:
            raise ValueError(
                f"The main-residence share needs Scotland's {concept} from "
                f"{record_set} once; got {len(values)}."
            )
        return values[0]

    equivalents = by_area(
        SCOTTISH_BAND_D_EQUIVALENTS_RECORD_SET, SCOTTISH_BAND_D_EQUIVALENTS_CONCEPT
    )
    rates = by_area(SCOTTISH_BAND_D_RATES_RECORD_SET, SCOTTISH_BAND_D_RATE_CONCEPT)
    if len(equivalents) != SCOTTISH_COUNCIL_AREA_COUNT or set(equivalents) != set(
        rates
    ):
        raise ValueError(
            f"The Scottish level needs Band D equivalents and Band D rates for the "
            f"same {SCOTTISH_COUNCIL_AREA_COUNT} council areas; got "
            f"{len(equivalents)} and {len(rates)}, "
            f"{len(set(equivalents) ^ set(rates))} unmatched."
        )
    liability = float(
        sum(equivalents[area] * rates[area] for area in sorted(equivalents))
    )
    chargeable = scotland(
        SCOTTISH_CHARGEABLE_DWELLINGS_RECORD_SET, SCOTTISH_CHARGEABLE_DWELLINGS_CONCEPT
    )
    second_homes = scotland(
        SCOTTISH_SECOND_HOMES_RECORD_SET, SCOTTISH_SECOND_HOMES_CONCEPT
    )
    empty_homes = scotland(
        SCOTTISH_EMPTY_HOMES_RECORD_SET, SCOTTISH_EMPTY_HOMES_CONCEPT
    )
    if second_homes + empty_homes >= chargeable:
        raise ValueError(
            "Scotland's second homes and liable empty homes must be fewer than "
            "its chargeable dwellings."
        )
    share = 1.0 - (second_homes + empty_homes) / chargeable
    total = liability * share
    return ScottishCouncilTaxLevel(
        total=total,
        receipt={
            "record_sets": [
                SCOTTISH_BAND_D_EQUIVALENTS_RECORD_SET,
                SCOTTISH_BAND_D_RATES_RECORD_SET,
                SCOTTISH_CHARGEABLE_DWELLINGS_RECORD_SET,
                SCOTTISH_SECOND_HOMES_RECORD_SET,
                SCOTTISH_EMPTY_HOMES_RECORD_SET,
            ],
            "council_areas": len(equivalents),
            "band_d_equivalents": float(sum(equivalents.values())),
            "liability_gbp": liability,
            # The Scottish Government's published counts at September 2024.
            "chargeable_dwellings": chargeable,
            "second_homes": second_homes,
            "empty_homes": empty_homes,
            "main_residence_share": share,
            "main_residence_share_basis": "dwellings",
            "level_gbp": total,
        },
    )


def load_scottish_council_tax_level() -> ScottishCouncilTaxLevel:
    """The level from the committed vendored resource, checked against the feed pin."""

    from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

    return scottish_council_tax_level_from_rows(
        vendored_rows(SCOTTISH_BAND_D_LIABILITY_RESOURCE)
    )


def level_scottish_council_tax(
    council_tax: np.ndarray,
    *,
    scottish: np.ndarray,
    weights: np.ndarray,
    level: ScottishCouncilTaxLevel,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Scale the Scottish bills by the one factor that takes their total to the level.

    The bills elsewhere and the weights are unchanged. A frame with no Scottish
    bill to level (a synthetic fixture's) keeps its bills, and the receipt says so.
    """

    bills = np.asarray(council_tax, dtype=float)
    scottish = np.asarray(scottish, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    stored = float(np.dot(weights[scottish], bills[scottish]))
    if not np.isfinite(stored) or stored < 0:
        raise ValueError("The Scottish council tax bills sum to no finite total.")
    receipt: dict[str, Any] = {
        **dict(level.receipt),
        "households": support_band(int(scottish.sum())),
        "stored_gbp": stored,
    }
    if stored == 0:
        return bills.copy(), {**receipt, "levelled": False, "factor": None}
    factor = level.total / stored
    levelled = bills.copy()
    levelled[scottish] = bills[scottish] * factor
    return levelled, {**receipt, "levelled": True, "factor": factor}


class UKFRSCouncilTaxStageTransform:
    """Whole-stage callable for FRS council-tax imputation.

    Running it writes each household's bill and the bill's provenance
    (:func:`add_frs_council_tax`), then keeps the provenance's receipt
    (:func:`council_tax_provenance_evidence`), counted on the frame it wrote,
    for :meth:`checkpoint_metadata`. Scotland's bills are levelled later, by
    :class:`UKScottishCouncilTaxLevelStageTransform`.
    """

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
        self.last_evidence: dict[str, Any] | None = None

    def __call__(self, frame: Frame) -> Frame:
        result = add_frs_council_tax(
            frame,
            self.raw_dir,
            stage=self.stage,
            vintage=self.vintage,
            vintage_ordinal=self.vintage_ordinal,
        )
        self.last_evidence = council_tax_provenance_evidence(
            result,
            result.table("household")[FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN],
        )
        return result

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return FRS_COUNCIL_TAX_OUTPUT_COLUMNS

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_evidence is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {"evidence": dict(self.last_evidence)}


class UKScottishCouncilTaxLevelStageTransform:
    """Stage ``scottish_council_tax_level``: levels Scotland's bills once.

    It runs after ``frs_year_aging``, so every pooled FRS year's bills are in
    the anchor year's money (microcosm#1765). The Scottish households
    (``region`` SCOTLAND) take one factor, the Scottish Government's measure
    of the 2024-25 liability over their bills at the spine design weights
    (:func:`level_scottish_council_tax`); every other bill and every weight
    is unchanged. Its evidence is the level's receipt.
    """

    def __init__(
        self,
        *,
        stage: SourceStageSpec,
        level: ScottishCouncilTaxLevel | None = None,
    ) -> None:
        self.stage = stage
        #: The Scottish level; read from the vendored resource when not given.
        self.level = level
        self.last_receipt: dict[str, Any] | None = None

    def __call__(self, frame: Frame) -> Frame:
        assert_scottish_council_tax_level_stage_parameters(self.stage)
        level = (
            self.level if self.level is not None else load_scottish_council_tax_level()
        )
        household = copy_for_pandas_writes(frame.table("household"))
        levelled, receipt = level_scottish_council_tax(
            household["council_tax"].to_numpy(dtype=float),
            scottish=(household["region"].astype(str) == SCOTLAND_REGION).to_numpy(),
            weights=frame.weights_for("household").values,
            level=level,
        )
        household["council_tax"] = levelled
        result = uk_national_frame(
            person=frame.table("person"),
            benunit=frame.table("benunit"),
            household=household,
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=frame.weights_for("household").values,
            mass_log=frame.mass_log,
        )
        validate_uk_national_frame(result)
        self.last_receipt = receipt
        return result

    def checkpoint_metadata(self) -> dict[str, object]:
        if self.last_receipt is None:
            raise RuntimeError("checkpoint metadata requires a completed stage run.")
        return {
            "evidence": {
                "stage": SCOTTISH_COUNCIL_TAX_LEVEL_STAGE_NAME,
                "scottish_level": dict(self.last_receipt),
            }
        }


@fragmentation_warnings_silenced()
def add_frs_council_tax(
    frame: Frame,
    raw_dir: str | Path,
    *,
    stage: SourceStageSpec,
    vintage: str | None = None,
    vintage_ordinal: int = 0,
) -> Frame:
    """Each household's bill and the branch the bill takes, on the frame.

    ``council_tax`` is :func:`derive_council_tax`'s bill, and
    ``FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN`` is
    :func:`derive_council_tax_provenance`'s flag, both from one set of masks;
    the flag is in the graph's string dtype (``StringDtype("python")``).
    Scotland's bills are levelled later, by stage
    ``scottish_council_tax_level``.
    """

    assert_frs_council_tax_stage_parameters(stage)
    artifacts = frs_tab_artifacts(stage, tables=("househol",), vintage=vintage)
    household_raw = mint_vintage_ids(
        normalize_ids(
            read_pinned_tab(
                Path(raw_dir) / str(artifacts["househol"]["locator"]),
                artifacts["househol"],
            )
        ),
        vintage_ordinal,
    )
    household = copy_for_pandas_writes(frame.table("household"))
    bill, provenance = _council_tax_branches(household, household_raw)
    household["council_tax"] = bill.reindex(household["household_id"]).to_numpy(
        dtype=float
    )
    household[FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN] = pd.Series(
        provenance.reindex(household["household_id"]).to_numpy(dtype=object),
        index=household.index,
        dtype=_PROVENANCE_DTYPE,
    )
    result = uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(result)
    return result


def derive_council_tax(
    household: pd.DataFrame, household_raw: pd.DataFrame
) -> pd.Series:
    """The council tax bill after discounts and before council tax reduction.

    FRS 2024-25 ``CTANNUAL`` is the "Annual CT amount after discounts/reduction"
    (DV summary, UKDS SN 9563), derived with the reported reduction ``CTREB`` /
    ``CTREBAMT``; the engine reads ``council_tax`` as the liability before
    council tax reduction. A household reporting a reduction (``CTREB`` 1)
    therefore gets its weekly ``CTREBAMT`` added back, a full reduction
    (``CTANNUAL`` 0) included: on the raw tab that restores the recipients'
    bills to the non-recipients' in the same region, band and single-adult
    cell (ratio 0.99 in England, 1.01 in Wales; uk-data#496/#499,
    microcosm#1095). A recipient with no positive amount has an unknown
    reduction and takes the larger of its bill and its cell's mean. Missing
    or negative bills take the cell mean. So does a zero bill where someone
    pays council tax (``CTPAID`` 1) and no reduction is reported, since such
    a household owes a bill (microcosm#1278). From April 2024 the band and
    "some other Council Tax block questions" left the FRS field interview:
    editing teams input the band from Valuation Office Agency and Scottish
    Assessors data, and the other answers "are then imputed during DWP's
    validation processes" (FRS 2024-25 background information and
    methodology, section 1.3). The methodology does not say whether
    ``CTPAID`` itself is still asked or is imputed. A
    non-recipient's zero bill otherwise stays zero: the household does not
    have to pay (``CTPAID`` 3), or says the council pays (``CTPAID`` 2)
    without reporting a reduction. The cells pool non-recipients with a
    positive bill only, since recipients' ``CTANNUAL`` is net of their
    reduction. FRS 2022-23 and 2023-24 predate ``CTPAID``; their tab reader
    derives it from ``WHYNOCT`` (:func:`~microcosm.build.uk_runtime.frs_spine.ctpaid_from_whynoct`,
    María's ruling of 1 December 2026, microcosm#1765).

    Scottish bills carry the water and sewerage charges, which council tax
    reduction does not cover. They are netted at the gross cells
    ``CWATAMT1`` + ``CSEWAMT1``, in full for non-recipients and at
    ``SCOTTISH_CHARGES_IN_RECIPIENT_BILL`` for recipients, the shares DWP's
    derivation embeds (uk-data#499); a household with no gross water cell
    nets its recorded ``CWATAMTD``. The charge a household pays is a separate
    quantity, ``frs_spine.scottish_water_and_sewerage_weekly``.
    """

    return _council_tax_branches(household, household_raw)[0]


def _council_tax_branches(
    household: pd.DataFrame, household_raw: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """``derive_council_tax``'s bill, and the branch each bill takes.

    One set of masks chooses both, so the provenance names the branch the
    bill took on every row outside Northern Ireland, where it reads
    ``not_levied`` whatever the branch.
    """

    missing_columns = sorted(set(FRS_COUNCIL_TAX_RAW_COLUMNS) - set(household_raw))
    if missing_columns:
        raise KeyError(f"FRS council tax needs raw household cells {missing_columns}.")
    raw = household_raw.set_index("household_id")
    aligned = raw.reindex(household["household_id"])

    def number(column: str) -> pd.Series:
        return pd.to_numeric(aligned[column], errors="coerce")

    def positive(column: str) -> pd.Series:
        return number(column).fillna(0.0).clip(lower=0.0)

    ctannual = number("ctannual")
    gvtregno = number("gvtregno")
    ctband = number("ctband")
    single_adult = number("adulth") == 1
    recipient = number("ctreb") == 1
    reduction = positive("ctrebamt") * WEEKS_IN_YEAR
    known_reduction = recipient & (reduction > 0)

    gross_charges = positive("cwatamt1") + positive("csewamt1")
    netted_weekly = np.where(
        positive("cwatamt1") > 0,
        gross_charges * np.where(recipient, SCOTTISH_CHARGES_IN_RECIPIENT_BILL, 1.0),
        positive("cwatamtd"),
    )
    netted = np.where(gvtregno == SCOTLAND_GVTREGNO, netted_weekly * WEEKS_IN_YEAR, 0.0)
    tax_only = pd.Series(np.maximum(ctannual - netted, 0), index=aligned.index)

    donors = ~recipient & (ctannual > 0)
    cell_mean = (
        tax_only[donors]
        .groupby([gvtregno[donors], ctband[donors], single_adult[donors]], dropna=False)
        .mean()
    )
    keys = pd.MultiIndex.from_arrays([gvtregno, ctband, single_adult])
    imputed = pd.Series(keys.map(cell_mean).to_numpy(dtype=float), index=aligned.index)
    imputed = imputed.fillna(0.0).clip(lower=0)

    pays = number("ctpaid") == FRS_CTPAID_PAYS
    paying_zero = (ctannual == 0) & pays & ~recipient
    missing = (ctannual < 0) | ctannual.isna() | paying_zero
    gross = np.where(
        missing,
        imputed,
        np.where(
            known_reduction,
            np.maximum(ctannual - netted + reduction, 0),
            np.where(recipient, np.maximum(tax_only, imputed), tax_only),
        ),
    )
    # The bill's own branches in the bill's order, after Northern Ireland: the
    # first condition that holds names the row.
    provenance = np.select(
        [
            (gvtregno == NORTHERN_IRELAND_GVTREGNO).to_numpy(dtype=bool),
            missing.to_numpy(dtype=bool),
            known_reduction.to_numpy(dtype=bool),
            recipient.to_numpy(dtype=bool),
        ],
        [
            FRS_COUNCIL_TAX_BILL_NOT_LEVIED,
            FRS_COUNCIL_TAX_BILL_MISSING,
            FRS_COUNCIL_TAX_BILL_OBSERVED_GROSS,
            FRS_COUNCIL_TAX_BILL_UNKNOWN_REDUCTION,
        ],
        default=FRS_COUNCIL_TAX_BILL_OBSERVED_GROSS,
    )
    return (
        pd.Series(gross, index=aligned.index).fillna(0.0).clip(lower=0),
        pd.Series(provenance, index=aligned.index, dtype=_PROVENANCE_DTYPE),
    )


def derive_council_tax_provenance(
    household: pd.DataFrame, household_raw: pd.DataFrame
) -> pd.Series:
    """The branch each household's ``derive_council_tax`` bill takes.

    One of ``FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES`` per household, on the
    bill's index, in the graph's string dtype (``StringDtype("python")``).
    The first that holds: ``not_levied`` in Northern Ireland (raw GVTREGNO
    ``NORTHERN_IRELAND_GVTREGNO``); ``missing`` where the bill takes the cell
    mean as a missing one; ``observed_gross`` where a reported reduction is
    added back; ``unknown_reduction`` for any other household reporting a
    reduction; else ``observed_gross``. The masks are the bill's own, so
    outside Northern Ireland the value is the branch the bill took.
    """

    return _council_tax_branches(household, household_raw)[1]


def council_tax_provenance_evidence(
    frame: Frame | Mapping[str, pd.DataFrame], provenance: Any
) -> dict[str, Any]:
    """Stage 5's receipt of its bill provenance, by distinct true sources.

    ``provenance`` holds one of ``FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES`` for
    each household row of ``frame`` (a frame, or its tables by entity), in
    row order. Each value's carriers are counted in distinct true source
    households through ``receipt_counts.record_source_households`` (before
    the first copying step each household is its own source; a copy or clone
    counts as its source), UK-wide, and recorded as
    ``receipt_counts.rounded_count`` gives them, every value present, zero
    included. Refusals name the column (and the four values), never a value
    read or a count.
    """

    sources = record_source_households(
        frame, "household", stage=FRS_COUNCIL_TAX_STAGE_NAME, before_copies=True
    )
    values = np.asarray(provenance, dtype=object)
    if values.ndim != 1 or len(values) != len(sources):
        raise ValueError(
            f"{FRS_COUNCIL_TAX_STAGE_NAME}'s bill provenance receipt needs one "
            f"{FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN} value per household row."
        )
    flags = pd.Series(values)
    if not flags.isin(FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES).all():
        raise ValueError(
            f"{FRS_COUNCIL_TAX_STAGE_NAME}'s "
            f"{FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN} holds a value outside "
            f"{list(FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES)}."
        )
    return {
        "stage": FRS_COUNCIL_TAX_STAGE_NAME,
        "bill_provenance_sources": {
            value: rounded_count(
                distinct_count(sources, (flags == value).to_numpy(dtype=bool))
            )
            for value in FRS_COUNCIL_TAX_BILL_PROVENANCE_VALUES
        },
    }
