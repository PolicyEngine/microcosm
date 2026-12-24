"""ACA inputs for the ACS tax units of the ACS local lane.

The ACS transfer leaves the ACA inputs to the runtime, and the local lane
ran no ACA stage, so every ACS tax unit reached the engine pass with
``takes_up_aca_if_eligible`` and ``selected_marketplace_plan_benchmark_ratio``
missing, and the reviewed-null fill gave them the engine defaults, ``True``
and ``1.0`` (microcosm#1720). Every eligible ACS unit then received the full
premium tax credit. In the county proof of concept of 17 November 2026 the
pooled file started at 1.85 times the state SOI return count and 1.42 times
the amount, and the release solve removed the excess through the weights of
eligible ACS units instead of choosing takers among them (the microcosm#170
mechanism).

This stage assigns the ACA inputs on ACS tax units with the donor's own
method, the fiscal lane's ``aca_marketplace_inputs`` manifest stage, against
what the donor rows leave of the stage's state counts. From policyengine-us
2.180.7 (microcosm#1985) the stage writes seven tax-unit inputs: subsidized
take-up, unsubsidized Marketplace take-up
(``takes_up_unsubsidized_aca_marketplace``), the plan ratio, and the four
Option E1 price-response inputs (``aca_take_up_draw`` and its reference
probability, net premium share and co-share). It fills only missing ACS
cells; donor values and any stored ACS value are kept.

- **Engine pre-pass.** Like the fiscal lane, the stage reads, for each tax
  unit, the weight of its people eligible for the credit, the credit before
  the filing gate (``aca_ptc_before_filing_gate``, which does not read the
  take-up flag), the benchmark (SLCSP) premiums, the reported premium, the
  ACA MAGI, the poverty guideline and their ratio (``aca_magi_fraction``),
  which places the unit in a CMS FPL band, and the weight of its people the
  engine counts as Marketplace enrollees where there is no credit (the
  unsubsidized pool): the fiscal lane's ACA tax-unit table. The caller
  supplies it as a callable (:data:`AcaTaxUnitTable`) that receives a person
  mask, the tax-unit columns to set by tax-unit ID and the target tables; it
  builds its own view of the masked persons' whole households (the builder
  owns the views, the simulations and their household batching). The stage
  calls it on
  the donor households first, with their stored cells, then on the ACS
  households, where a missing cell reads its engine default (take-up
  ``True``, a ratio of ``1.0``, unsubsidized take-up ``True`` and the static
  price-response inputs), as the reviewed fill gave them. The pass runs
  after the SSI and Medicaid assignment: Medicaid eligibility bars the
  credit (``gov.aca.ineligible_coverage``) and reads SSI receipt.
- **Residual targets.** The donor H5's flags were drawn against the full
  state counts, and pool assembly then scaled every donor weight by
  ``1 - acs_share``. Each ACS target is the residual: the state count minus
  the donor rows' contribution, floored at zero. The contribution is summed
  as the stage sums the ACS rows: on the weight column of the operation that
  reads the table (eligible people for the CMS counts, Marketplace enrollee
  people for the unsubsidized counts), over the units that operation's
  variable and domain select, at this frame's pre-calibration weights. The
  compiled registry holds no unsubsidized count, so the stage reads the CMS
  2024 OEP counts (QHP minus APTC plan selections) from the manifest step's
  pinned asset (``targets_asset``), as the handler would, and passes their
  residual: the handler's own fallback would apply the national counts to
  the ACS rows alone. Where the ACS capacity is below a residual the
  shortfall is recorded; where the donor rows alone exceed a count the
  excess is recorded.
- **The stage** runs on the ACS tax units against the residual tables,
  through :func:`~microcosm.build.source_runtime.run_source_stage` with the
  fiscal lane's ACA handlers (microcosm#1905, decision d3800). Each unit's
  draw is divided by the propensity of its state and CMS 2024 OEP FPL band,
  computed against the CMS residual after the kept anchors, so the takers
  follow the state's FPL-band mix; then a draw at the CMS residual rate and
  a calibration to the CMS APTC recipient residual, which binds.
  Unsubsidized take-up follows (policyengine-us 2.180.7): a draw at the
  unsubsidized residual rate among the units with Marketplace enrollees and
  no credit, and a calibration to that residual, which binds. The
  derivation of the price-response inputs then sets take-up True for every
  unsubsidized buyer, so full-price Marketplace enrollment reaches the
  engine, and places each unit's draw against a reference take-up
  probability: the staged ACS units' weighted take-up rate in the unit's
  state and CMS FPL band (the derivation's rule over the rows it runs on).
  The baseline reproduces the assigned flag, and a reform's net premium
  moves it, as on the donor. The ratio is (premium + credit) / SLCSP for
  takers, clipped to 0.5-1.5, and 1.0 otherwise; without a bronze table the
  stage stops after the clip, as the fiscal lane does.
- **Anchors.** Each assignment's anchor is the manifest stage's own column,
  which staging writes on the ACS persons from the PUMS subsidy item
  ``HIMRKS``
  (:mod:`~microcosm.build.us_runtime.acs_local_coverage_anchors`):
  ``reported_has_subsidized_marketplace_health_coverage_at_interview`` for
  subsidized take-up and
  ``reported_has_unsubsidized_marketplace_health_coverage_at_interview``
  for unsubsidized take-up. The fiscal lane reads an absent anchor column
  as False (``_aca_source_person_table``), and so does this stage. Kept
  anchors take up (the stage's ``preserve_true_anchors``).
- **Stored cells.** Staging writes none, and each is kept. A stored take-up
  True is a subsidized anchor that is never thinned. A unit stored False
  stays out of the stage, with unsubsidized take-up False and the static
  price-response inputs (the engine defaults: a draw of -1.0, which the
  engine reads as no draw), so its stored flag stands. A stored unsubsidized
  True is an unsubsidized anchor that is never thinned; a stored False keeps
  the unit out of that assignment. A unit with either flag stored gets the
  static price-response inputs.
- **Thinning.** Where a state's anchors weigh more than their residual in
  the table their calibration binds to (the CMS APTC recipients for
  subsidized take-up, the unsubsidized counts for unsubsidized take-up),
  each reported anchor there stays anchored with probability (residual -
  stored-True mass) / anchored mass, on its own keyed draw, with one keep
  stream for each flag: the Medicaid stage's rule for its ``HINS4``
  anchors, in the shared
  :func:`~microcosm.build.anchor_thinning.thin_anchors_to_residuals`. The
  mass is counted as the binding operation counts it, over its domain. A
  unit not kept is an ordinary non-anchor, which the calibration can still
  select where the kept anchors fall short of the residual. The draw meets
  the residual in expectation, so a thinned state's delivery is reported,
  not graded against the tolerance. The receipt records each state's
  anchored mass, keep probability and thinned rows, and the kept anchors'
  excess over every table's residual.
- **Draws** come from seeded blake2b uniforms on the donor stage's stream
  (``aca:takes_up_aca_if_eligible``), keyed on
  ``acs_2024_1yr:SERIALNO:<lowest SPORDER of the unit>``, so a unit's draw
  depends only on the build seed and its own record. They fill the stage's
  base draw column, which both assignments read, as on the donor, and which
  the stage divides by the FPL-band propensity into its fill draw. Each
  anchor keep draw has a stream of its own.

The receipt records, per table and state, the count, the donor rows'
contribution, the residual, the ACS capacity and delivery, the pooled total
and any shortfall or excess; the people per taker unit of each set of rows
(microcosm#168); the ACS rows' FPL-band mix against the CMS 2024 OEP shares
in the fiscal lane's diagnostics form (microcosm#232); the derived and static
price-response rows and whether each derived draw reproduces its flag; and
a digest of the ACS assignment. :func:`acs_local_aca_take_up_signal_gate`
grades the inputs and the receipt. The lane reports that verdict and never
stops on it.

The donor's own price-response inputs are kept, so they must come from the
engine this build runs on (microcosm#2269). Staging records which engine built
the donor (:func:`acs_local_aca_donor_engine_receipt`), and staging and the
release's materialize stage both refuse a donor from another engine that holds
draws (:func:`acs_local_aca_donor_engine_refusal`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.anchor_thinning import AnchorThinning, thin_anchors_to_residuals
from microcosm.build.gates import GateResult
from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.aca_take_up import (
    CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE,
    US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS,
    US_ACA_UNSUBSIDIZED_TARGET_TABLE,
    load_cms_aca_oep_2024_unsubsidized_state_targets,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_ACA_DONOR_ENGINE_ISSUE",
    "ACS_LOCAL_ACA_DONOR_ENGINE_KEY",
    "ACS_LOCAL_ACA_PLAN_RATIO_COLUMN",
    "ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS",
    "ACS_LOCAL_ACA_STAGE",
    "ACS_LOCAL_ACA_TAKE_UP_COLUMN",
    "ACS_LOCAL_ACA_TAKE_UP_COLUMNS",
    "ACS_LOCAL_ACA_TAKE_UP_GATE_NAME",
    "ACS_LOCAL_ACA_TAKE_UP_ISSUE",
    "ACS_LOCAL_ACA_TAKE_UP_METHOD",
    "ACS_LOCAL_ACA_UNSUBSIDIZED_TAKE_UP_COLUMN",
    "AcaTaxUnitTable",
    "acs_local_aca_donor_engine_receipt",
    "acs_local_aca_donor_engine_refusal",
    "acs_local_aca_take_up_assignment",
    "acs_local_aca_take_up_reads",
    "acs_local_aca_take_up_signal_gate",
    "with_acs_local_aca_take_up",
    "with_recorded_acs_local_aca_take_up",
]

ACS_LOCAL_ACA_TAKE_UP_ISSUE = "microcosm#1720"
ACS_LOCAL_ACA_TAKE_UP_GATE_NAME = "acs_local_aca_take_up_signal"
ACS_LOCAL_ACA_TAKE_UP_METHOD = (
    "donor_aca_marketplace_stage_on_acs_tax_units_at_donor_residual_targets"
)
ACS_LOCAL_ACA_DONOR_ENGINE_ISSUE = "microcosm#2269"
#: The staging summary's key for the donor engine receipt.
ACS_LOCAL_ACA_DONOR_ENGINE_KEY = "acs_local_aca_donor_engine"
#: The fiscal lane's ACA manifest stage, run here on the ACS tax units.
ACS_LOCAL_ACA_STAGE = "aca_marketplace_inputs"
ACS_LOCAL_ACA_TAKE_UP_COLUMN = "takes_up_aca_if_eligible"
ACS_LOCAL_ACA_UNSUBSIDIZED_TAKE_UP_COLUMN = "takes_up_unsubsidized_aca_marketplace"
ACS_LOCAL_ACA_PLAN_RATIO_COLUMN = "selected_marketplace_plan_benchmark_ratio"
#: The Option E1 price-response inputs (policyengine-us 2.180.7), in the
#: derivation's order: the draw, the reference take-up probability, the
#: reference net premium share and the reference co-share.
ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS: tuple[str, ...] = tuple(
    US_ACA_PRICE_RESPONSE_OUTPUT_COLUMNS
)
#: The tax-unit inputs this stage owns on ACS rows: the manifest stage's
#: declared outputs, in its order.
ACS_LOCAL_ACA_TAKE_UP_COLUMNS: tuple[str, ...] = (
    ACS_LOCAL_ACA_TAKE_UP_COLUMN,
    ACS_LOCAL_ACA_UNSUBSIDIZED_TAKE_UP_COLUMN,
    ACS_LOCAL_ACA_PLAN_RATIO_COLUMN,
    *ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS,
)
_TAKE_UP = ACS_LOCAL_ACA_TAKE_UP_COLUMN
_UNSUB = ACS_LOCAL_ACA_UNSUBSIDIZED_TAKE_UP_COLUMN
_RATIO = ACS_LOCAL_ACA_PLAN_RATIO_COLUMN
_DRAW, _REFERENCE_PROBABILITY = ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS[:2]
_FLAGS = (_TAKE_UP, _UNSUB)
#: The engine defaults a missing cell reads: in the ACS pre-pass view, on a
#: donor row the release did not store, and as the static price-response
#: inputs of a unit whose stored flag stands. A draw below 0 is no draw: the
#: engine then reads the take-up flag as stored (``effective_takes_up_aca``).
_ENGINE_DEFAULTS: Mapping[str, bool | float] = {
    _TAKE_UP: True,
    _UNSUB: True,
    _RATIO: 1.0,
    "aca_take_up_draw": -1.0,
    "aca_take_up_reference_probability": 1.0,
    "aca_take_up_reference_net_premium_share": 0.0,
    "aca_take_up_reference_coshare": 0.0,
}
#: A stored price-response cell's valid range, ``(lowest, highest,
#: highest_included)``: a draw in [-1, 1) (below 0, no draw), the others in
#: [0, 1].
_PRICE_RESPONSE_RANGES: Mapping[str, tuple[float, float, bool]] = {
    "aca_take_up_draw": (-1.0, 1.0, False),
    "aca_take_up_reference_probability": (0.0, 1.0, True),
    "aca_take_up_reference_net_premium_share": (0.0, 1.0, True),
    "aca_take_up_reference_coshare": (0.0, 1.0, True),
}
#: The receipt's and gate's label for each column's cells.
_CELL_LABELS: Mapping[str, str] = {
    _TAKE_UP: "take_up",
    _UNSUB: "unsubsidized_take_up",
    _RATIO: "ratio",
    **{column: column for column in ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS},
}
_STATE = "state_fips"
_ID = "tax_unit_id"
_PERSON_TAX_UNIT = "person_tax_unit_id"
_SPORDER = "SPORDER"
_SERIALNO = "SERIALNO"
#: The deprecated alias the fiscal lane falls back on for observed coverage.
_COVERAGE_ALIAS = "has_marketplace_health_coverage"
_DRAW_KEY_FORMAT = f"{ACS_2024_1YR_SPINE}:SERIALNO:<lowest SPORDER of the unit>"
_WEIGHTS_BASIS = "acs_rows_pre_calibration_frame_household_weights"
_TARGET_BASIS = (
    "each state count minus the donor rows' contribution (stored flags and "
    "ratio x engine eligibility and credit on the donor households x "
    "pre-calibration frame weights, summed on the weight column of the stage "
    "operation that reads the table), floored at 0"
)
_ANCHOR_RULE = (
    "the manifest stage's own anchor column on the ACS persons, which "
    "staging writes from the PUMS subsidy item HIMRKS, read as the fiscal "
    "lane reads it (False where the column is absent: observed Marketplace "
    "coverage is broader than subsidized coverage, _aca_source_person_table). "
    "A stored ACS take-up True is also an anchor and is never thinned, and "
    "a stored False stays out of the stage. Kept anchors take up "
    "(preserve_true_anchors); their excess over any residual is recorded"
)
_UNSUBSIDIZED_ANCHOR_RULE = (
    "the manifest stage's own unsubsidized anchor column on the ACS persons, "
    "which staging writes where HINS2 == 1, HIMRKS == 2 (direct purchase "
    "without a premium subsidy) and the Marketplace flag is True (ruled 10 "
    "Dec 2026), read as the fiscal lane reads it (False where the column is "
    "absent). A stored ACS unsubsidized take-up True is also an anchor and "
    "is never thinned, and a stored False keeps the unit out of the "
    "assignment. Kept anchors take up (preserve_true_anchors); their excess "
    "over the residual is recorded"
)
#: Each anchor keep draw's own blake2b stream, apart from the take-up draw.
_ANCHOR_KEEP_STREAM = "acs_local_aca_subsidized_anchor_keep"
_UNSUBSIDIZED_ANCHOR_KEEP_STREAM = "acs_local_aca_unsubsidized_anchor_keep"
_THINNING_RULE = (
    "where a state's counted stored-True and reported anchor mass in the "
    "binding table exceeds its residual, each reported anchor there stays "
    "anchored with probability (residual - stored-True mass) / reported "
    "anchor mass, on a keyed draw: the Medicaid stage's HINS4 rule "
    "(microcosm.build.anchor_thinning). A unit not kept is an ordinary "
    "non-anchor, which the stage can still select"
)
_PRICE_RESPONSE_RULE = (
    "derive_aca_price_response_inputs on the staged ACS tax units, as on the "
    "donor: take-up is set True for every unsubsidized buyer, the reference "
    "probability is the staged ACS units' weighted take-up rate in the "
    "unit's state and CMS FPL band (the national band rate in a cell of "
    "fewer than 10 rows; 0.06, or 0.02 below 100% FPL, where there is no "
    "credit), and the draw lies below it exactly for takers. A unit with a "
    "stored take-up or unsubsidized cell gets the static inputs, the engine "
    "defaults (a draw of -1.0, which the engine reads as no draw), so its "
    "stored flags stand"
)
#: The ACA MAGI as a fraction of the poverty line, which the stage's fill
#: draw reads for each unit's CMS FPL band (microcosm#1905). The engine may
#: leave it non-finite; such a unit's band is unknown, with neutral
#: propensity, as on the donor.
_MAGI_FRACTION = "aca_magi_fraction"
_ELIGIBLE = "is_aca_ptc_eligible"
#: Units with people the engine counts as Marketplace enrollees and no
#: credit: the unsubsidized assignment's pool, and their people's weight.
_UNSUB_ELIGIBLE = "is_aca_unsubsidized_eligible"
_UNSUB_WEIGHT = "aca_unsubsidized_person_weight"
#: The columns of the fiscal lane's ACA tax-unit table the stage reads.
_ENGINE_TABLE_COLUMNS = (
    _ID,
    _STATE,
    "tax_unit_weight",
    "household_weight",
    _ELIGIBLE,
    _UNSUB_WEIGHT,
    _UNSUB_ELIGIBLE,
    "health_insurance_premiums_without_medicare_part_b",
    "assigned_aca_ptc",
    "weighted_assigned_aca_ptc",
    "slcsp",
    "aca_ptc_slcsp",
    "aca_magi",
    "aca_fpg",
    "aca_take_up_rate",
    "aca_unsubsidized_take_up_rate",
    _MAGI_FRACTION,
)
#: The boolean columns of that table; the others must be finite numbers,
#: except the MAGI fraction.
_ENGINE_TABLE_FLAGS = (_ELIGIBLE, _UNSUB_ELIGIBLE)
_CREDIT = "assigned_aca_ptc"
_HOUSEHOLD_WEIGHT = "household_weight"
_PEOPLE_WEIGHT = "tax_unit_weight"
#: The operations this stage knows how to run on the ACS rows and account
#: for. Any other kind in the manifest stage is refused, so a change to the
#: donor's stage is reviewed here before it reaches ACS rows.
_PREPARE_FILL_DRAWS = "prepare_aca_fpl_fill_draws"
_DERIVE_PRICE_RESPONSE = "derive_aca_price_response_inputs"
_KNOWN_OPERATIONS = frozenset(
    {
        "aggregate_person_to_tax_unit",
        _PREPARE_FILL_DRAWS,
        "assign_binary_from_rate",
        "calibrate_binary_assignment",
        _DERIVE_PRICE_RESPONSE,
        "compute_ratio",
        "support_clip",
    }
)
#: The derivation's parameters that name an engine-table column.
_DERIVATION_TABLE_PARAMETERS = (
    "state_column",
    "weight",
    "unsubsidized_weight",
    "slcsp",
    "ptc",
    "magi",
    "fpg",
)
_STATE_NUMBERS = ("target", "donor", "residual", "acs_capacity", "acs_delivered")

#: The fiscal lane's ACA tax-unit table over the households of the masked
#: persons. The stage hands a boolean mask over the frame's person rows, the
#: tax-unit columns to set on that view, each a Series indexed by
#: ``tax_unit_id``, and the target tables the table's take-up rates and
#: person weights read; never a frame. The callable builds the view from the
#: frame it holds
#: (:func:`~microcosm.build.us_runtime.take_up_engine_view.take_up_engine_view`)
#: and returns one row per tax unit of the view, with its ``tax_unit_id``.
#: The stage places the rows by tax-unit ID.
AcaTaxUnitTable = Callable[
    [np.ndarray, Mapping[str, pd.Series], Mapping[str, pd.DataFrame]],
    pd.DataFrame,
]


@dataclass(frozen=True)
class _TableRole:
    """How the manifest stage counts one target table.

    ``variable`` is the operation's boolean (a column or ``column < x``),
    ``domain`` the units it may move, and ``weight`` the tax-unit column the
    table's counts are summed on.
    """

    operation: str
    variable: str
    weight: str
    domain: str | None


@dataclass(frozen=True)
class _StagePlan:
    """What the manifest stage reads, as this stage needs it.

    ``base_draw`` is the column this stage fills with the keyed draws;
    ``fill_draw`` is the column the stage's own preparation step derives from
    it (the base draw over the FPL-band propensity). ``anchors`` maps each
    take-up flag to its anchor column, and ``asset_tables`` each target
    table a calibration reads from a pinned asset when it is absent to that
    asset.
    """

    stage: Any
    roles: Mapping[str, _TableRole]
    base_draw: str
    fill_draw: str
    draw_stream: str
    aggregates: tuple[str, ...]
    anchors: Mapping[str, str]
    late_tables: frozenset[str]
    asset_tables: Mapping[str, str]


@dataclass(frozen=True)
class _Anchors:
    """One flag's anchors on the ACS tax units, after thinning."""

    column: str
    stream: str
    table: str
    role: _TableRole
    residuals: pd.DataFrame
    reported_persons: int
    reported_units: np.ndarray
    stored_true: np.ndarray
    reported_anchor: np.ndarray
    thinning: AnchorThinning
    thinned: np.ndarray
    anchored: np.ndarray


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _finite(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def _stage_plan() -> _StagePlan:
    """The manifest stage and what its operations read.

    Raises:
        ValueError: If the stage is not the shape this stage runs on ACS
            rows: its outputs are :data:`ACS_LOCAL_ACA_TAKE_UP_COLUMNS`; only
            :data:`_KNOWN_OPERATIONS`; one preparation of a fill draw from a
            base draw on ``aca_magi_fraction``, reading only tables a
            calibration counts; every draw one of those two; one assignment
            of each take-up flag, subsidized first, each on one anchor of its
            own that its calibration preserves, with a rate and eligibility
            from the engine table; a pinned asset only for the unsubsidized
            counts; one derivation of the price-response inputs from those
            flags, anchors, draws and the preparation's FPL band, reading
            engine-table columns; and person aggregates that carry both
            anchors.
    """

    from microcosm.build.us_runtime import (  # local: package init owns the manifest
        US_SOURCE_MANIFEST,
    )

    stage = US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    if tuple(stage.outputs) != ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage declares outputs "
            f"{list(stage.outputs)}, not {list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS)}; "
            "review this stage."
        )
    unknown = sorted(
        {operation.kind for operation in stage.operations} - _KNOWN_OPERATIONS
    )
    if unknown:
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage has operation(s) {unknown} that "
            "this stage does not run on ACS rows; review this stage."
        )
    roles: dict[str, _TableRole] = {}
    draws: set[str] = set()
    prepared: list[Mapping[str, Any]] = []
    derived: list[Mapping[str, Any]] = []
    aggregates: tuple[str, ...] = ()
    assigned: list[str] = []
    anchors: dict[str, set[str]] = {}
    read: set[str] = set()
    late: set[str] = set()
    assets: dict[str, str] = {}
    other_assets: list[str] = []
    clipped = False
    for operation in stage.operations:
        params = operation.parameters
        if "draw" in params:
            draws.add(str(params["draw"]))
        if operation.kind == "aggregate_person_to_tax_unit":
            aggregates = tuple(str(name) for name in params["aggregates"])
        elif operation.kind == _PREPARE_FILL_DRAWS:
            prepared.append(params)
        elif operation.kind == _DERIVE_PRICE_RESPONSE:
            derived.append(params)
        elif operation.kind == "assign_binary_from_rate":
            output = str(params["output"])
            assigned.append(output)
            anchors.setdefault(output, set()).add(str(params["reported_true_anchor"]))
            read |= {str(params["rate_column"]), str(params["eligibility"])}
        elif operation.kind == "support_clip":
            clipped = True
        elif operation.kind == "calibrate_binary_assignment":
            variable = str(params["variable"])
            if params.get("preserve_true_anchor") is not None:
                anchors.setdefault(variable, set()).add(
                    str(params["preserve_true_anchor"])
                )
            for name in params["targets"]:
                roles.setdefault(
                    str(name),
                    _TableRole(
                        operation=operation.kind,
                        variable=variable,
                        weight=str(params["weight"]),
                        domain=params.get("domain"),
                    ),
                )
                if clipped:
                    late.add(str(name))
            asset = params.get("targets_asset")
            if asset is not None:
                # The handler reads only the unsubsidized counts from the
                # pinned CMS asset; any other asset is a change to review.
                if (
                    asset == CMS_ACA_OEP_2024_FPL_BANDS_RESOURCE
                    and US_ACA_UNSUBSIDIZED_TARGET_TABLE in params["targets"]
                ):
                    assets[US_ACA_UNSUBSIDIZED_TARGET_TABLE] = str(asset)
                else:
                    other_assets.append(str(asset))
    preparation = prepared[0] if len(prepared) == 1 else {}
    derivation = derived[0] if len(derived) == 1 else {}
    fill = str(preparation.get("output") or "")
    base = str(preparation.get("base_draw") or "")
    # The preparation's tables must be counted too: their residuals are what
    # it reads on the ACS rows.
    uncounted = {str(name) for name in preparation.get("targets") or ()} - set(roles)
    flag_anchors = {flag: sorted(anchors.get(flag, ())) for flag in _FLAGS}
    one_anchor_each = all(len(names) == 1 for names in flag_anchors.values()) and (
        flag_anchors[_TAKE_UP] != flag_anchors[_UNSUB]
    )
    anchor = {flag: (names[0] if names else "") for flag, names in flag_anchors.items()}
    # The derivation must read this stage's own flags, anchors, draws and
    # FPL band, and values the engine table carries.
    expected = {
        "on_domain": _ELIGIBLE,
        "takes_up_subsidized": _TAKE_UP,
        "takes_up_unsubsidized": _UNSUB,
        "subsidized_anchor": anchor[_TAKE_UP],
        "unsubsidized_anchor": anchor[_UNSUB],
        "base_draw": base,
        "fill_draw": fill,
        "fpl_band_column": preparation.get("fpl_band_output"),
    }
    derivation_reads_this_stage = (
        bool(derivation)
        and all(
            str(derivation.get(key)) == str(value) for key, value in expected.items()
        )
        and {str(derivation.get(key)) for key in _DERIVATION_TABLE_PARAMETERS}
        <= set(_ENGINE_TABLE_COLUMNS)
    )
    if (
        not fill
        or not base
        or preparation.get("fpl_column") != _MAGI_FRACTION
        or preparation.get("anchor_column") not in (None, anchor[_TAKE_UP])
        or uncounted
        or not draws <= {fill, base}
        or assigned != list(_FLAGS)
        or not one_anchor_each
        or not read <= set(_ENGINE_TABLE_COLUMNS)
        or other_assets
        or not derivation_reads_this_stage
        or not set(anchor.values()) <= set(aggregates)
    ):
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage no longer prepares one fill draw "
            f"from one base draw on {_MAGI_FRACTION}, reads only those draws, "
            "assigns each take-up flag once on its own anchor at rates the "
            "engine table carries, reads a pinned asset only for the "
            "unsubsidized counts, and derives the price-response inputs from "
            "those flags, anchors and draws; review this stage."
        )
    return _StagePlan(
        stage=stage,
        roles=roles,
        base_draw=base,
        fill_draw=fill,
        # The stream the preparation draws its base draw on when the column
        # is absent (prepare_us_aca_fpl_fill_draws_from_manifest): the
        # subsidized flag's, which the unsubsidized assignment also reads.
        draw_stream=f"aca:{_TAKE_UP}",
        aggregates=aggregates,
        anchors=anchor,
        late_tables=frozenset(late),
        asset_tables=assets,
    )


def _checked_tables(
    target_tables: Mapping[str, pd.DataFrame], plan: _StagePlan
) -> dict[str, pd.DataFrame]:
    """One finite, nonnegative count per zero-padded state in each table."""

    unread = sorted(set(target_tables) - set(plan.roles))
    if unread:
        raise ValueError(
            f"No operation of {ACS_LOCAL_ACA_STAGE} reads target table(s) "
            f"{unread}; their residuals cannot be summed."
        )
    if not target_tables:
        raise ValueError("ACS local ACA take-up requires its state target tables.")
    checked: dict[str, pd.DataFrame] = {}
    for name, table in target_tables.items():
        missing = [column for column in (_STATE, "target") if column not in table]
        if missing:
            raise ValueError(f"ACA target table {name} lacks column(s) {missing}.")
        states = table[_STATE].astype(str).str.zfill(2)
        values = pd.to_numeric(table["target"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if states.duplicated().any():
            raise ValueError(
                f"ACA target table {name} repeats state(s) "
                f"{sorted(states[states.duplicated()])}."
            )
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"ACA target table {name} must be finite and >= 0.")
        checked[name] = pd.DataFrame({_STATE: states.to_numpy(), "target": values})
    return checked


def _boolean_cells(values: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(flags, present, invalid)`` of a nullable boolean column."""

    present = values.notna().to_numpy(dtype=bool)
    valid = present & values.isin([0, 1]).to_numpy(dtype=bool)
    flags = np.zeros(len(values), dtype=bool)
    flags[valid] = values[valid].astype(bool).to_numpy(dtype=bool)
    return flags, present, present & ~valid


def _ratio_cells(values: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ratios, present, invalid)``; a valid ratio is finite and positive."""

    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    present = values.notna().to_numpy(dtype=bool)
    valid = present & np.isfinite(numbers) & (numbers > 0)
    return np.where(valid, numbers, np.nan), present, present & ~valid


def _price_response_cells(
    values: pd.Series, column: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(numbers, present, invalid)``; a valid cell lies in the column's range."""

    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    present = values.notna().to_numpy(dtype=bool)
    lowest, highest, highest_included = _PRICE_RESPONSE_RANGES[column]
    with np.errstate(invalid="ignore"):
        below = numbers <= highest if highest_included else numbers < highest
        valid = present & np.isfinite(numbers) & (numbers >= lowest) & below
    return np.where(valid, numbers, np.nan), present, present & ~valid


def _cells(values: pd.Series, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(values, present, invalid)`` of one of the stage's columns."""

    if column in _FLAGS:
        return _boolean_cells(values)
    if column == _RATIO:
        return _ratio_cells(values)
    return _price_response_cells(values, column)


def _us_engine_version(package: object) -> str | None:
    """The version a manifest's ``built_with_model_package`` record names.

    ``None`` for a record of another package, or one without a resolved
    version, as the release contract reads it.
    """

    if not isinstance(package, Mapping) or package.get("name") != "policyengine-us":
        return None
    version = package.get("version")
    if not isinstance(version, str) or version in {"", "unknown", "not-installed"}:
        return None
    return version


def acs_local_aca_donor_engine_receipt(
    base: Frame, donor_release: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Whether the donor holds take-up draws, and which engine built it.

    ``donor_release`` is the donor identity staging reads from the donor's
    release manifest (``built_with_model_package``), or ``None`` for a staging
    without a manifest. A draw is a stored value of 0 or more: the engine reads
    a tax unit without one from its stored take-up flag
    (``effective_takes_up_aca``), whichever engine built it.
    """

    tax_unit = base.table("tax_unit")
    draws = 0
    if _DRAW in tax_unit:
        draws = int((pd.to_numeric(tax_unit[_DRAW], errors="coerce") >= 0).sum())
    return {
        "issue": ACS_LOCAL_ACA_DONOR_ENGINE_ISSUE,
        "donor_tax_units_with_draw": draws,
        "donor_manifest_given": donor_release is not None,
        "donor_engine": (
            None
            if donor_release is None
            else _us_engine_version(donor_release.get("built_with_model_package"))
        ),
    }


def acs_local_aca_donor_engine_refusal(
    receipt: Mapping[str, Any], *, engine: str | None
) -> str | None:
    """Why a build on ``engine`` can't use the donor, or ``None`` if it can.

    Each draw is stored beside the 2024 net premium its own engine worked out.
    An engine that works out another 2024 premium for the same household reads
    the difference as a price change, and the unit enrolls or drops out with
    no change in policy (microcosm#2269). So a donor that holds draws must come
    from ``engine``, and its manifest must say so.

    A staging without a donor manifest is not refused: nothing names its
    donor's engine, and the release contract refuses to publish a build whose
    donor is unnamed.
    """

    draws = receipt["donor_tax_units_with_draw"]
    donor_engine = receipt["donor_engine"]
    if not draws or not receipt["donor_manifest_given"]:
        return None
    if donor_engine is not None and donor_engine == engine:
        return None
    built_with = (
        "names no policyengine-us version"
        if donor_engine is None
        else f"says policyengine-us {donor_engine} built it"
    )
    return (
        f"The national donor holds Marketplace take-up draws for {draws:,} tax "
        f"units, and its release manifest {built_with}. This build runs "
        f"policyengine-us {engine}. The draws go with the 2024 premiums their "
        "own engine worked out, so another engine can change enrollment with "
        f"no change in policy ({ACS_LOCAL_ACA_DONOR_ENGINE_ISSUE}). Use a "
        "national donor built on this engine."
    )


def acs_local_aca_take_up_reads() -> dict[str, tuple[str, ...]]:
    """The columns the stage reads of the frame, by table.

    Besides each table's ID, the person table's memberships and the person
    and tax-unit origin tags: on the person table ``SPORDER``, each person
    aggregate of the manifest stage (observed Marketplace coverage and both
    anchors, an absent anchor reading False) and the deprecated coverage
    alias the stage falls back on; on the tax-unit table the stage's seven
    columns; on the household table ``SERIALNO`` and ``state_fips``. The
    stage builds no view of the rows: its engine callable does
    (:data:`AcaTaxUnitTable`).
    """

    plan = _stage_plan()
    return {
        "person": (_SPORDER, *plan.aggregates, _COVERAGE_ALIAS),
        "tax_unit": ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
        "household": (_SERIALNO, _STATE),
    }


def _engine_table(
    function: AcaTaxUnitTable,
    mask: np.ndarray,
    columns: Mapping[str, pd.Series],
    tables: Mapping[str, pd.DataFrame],
    *,
    ids: np.ndarray,
    label: str,
) -> pd.DataFrame:
    """The callable's table, placed by tax-unit ID in the order of ``ids``:
    the tax units of the masked persons, in frame order."""

    raw = function(mask, columns, tables)
    missing = [column for column in _ENGINE_TABLE_COLUMNS if column not in raw]
    if missing:
        raise ValueError(
            f"The {label} ACA engine pre-pass table lacks column(s) {missing}."
        )
    table = raw.loc[:, list(_ENGINE_TABLE_COLUMNS)].set_index(_ID)
    if not table.index.is_unique or len(table) != len(ids):
        raise ValueError(
            f"The {label} ACA engine pre-pass returned {len(table)} rows for "
            f"{len(ids)} tax units, or repeated a tax unit."
        )
    table = table.reindex(ids)
    # A non-finite MAGI fraction is an unknown FPL band, as on the donor.
    numbers = table.drop(
        columns=[_STATE, *_ENGINE_TABLE_FLAGS, _MAGI_FRACTION]
    ).to_numpy(dtype=np.float64)
    if table[_STATE].isna().any() or not np.isfinite(numbers).all():
        raise ValueError(
            f"The {label} ACA engine pre-pass does not cover every tax unit with "
            "a state and finite values."
        )
    table = table.reset_index()
    table[_STATE] = table[_STATE].astype(str).str.zfill(2)
    for column in _ENGINE_TABLE_FLAGS:
        table[column] = table[column].fillna(False).astype(bool)
    table[_MAGI_FRACTION] = pd.to_numeric(table[_MAGI_FRACTION], errors="coerce")
    return table


def _selected(table: pd.DataFrame, role: _TableRole, *, label: str) -> np.ndarray:
    """The units ``role``'s operation counts, as the stage's handlers read it."""

    from microcosm.build.us_runtime.source_runtime import (
        _binary_calibration_value_state,
    )

    values = _binary_calibration_value_state(table, role.variable, label=label)
    selected = values.values(table).to_numpy(dtype=bool)
    return selected & _domain(table, role, label=label)


def _domain(table: pd.DataFrame, role: _TableRole, *, label: str) -> np.ndarray:
    """The units ``role``'s domain admits, as the stage's handler reads it.

    The fiscal lane's ACA handler reads an ``and`` conjunction clause by
    clause (the bronze step's domain, microcosm#1905); it passes any other
    domain to the US handler's own reading.
    """

    from microcosm.build.us_runtime.aca_take_up import _aca_domain_clause_mask
    from microcosm.build.us_runtime.source_runtime import _domain_mask

    domain = role.domain
    if isinstance(domain, str) and " and " in domain:
        mask = pd.Series(True, index=table.index)
        for clause in domain.split(" and "):
            mask &= _aca_domain_clause_mask(table, clause, label=label)
        return mask.to_numpy(dtype=bool)
    return _domain_mask(table, domain, label=label).to_numpy(dtype=bool)


def _state_sums(
    table: pd.DataFrame, selected: np.ndarray, column: str
) -> dict[str, float]:
    weights = pd.to_numeric(table[column], errors="coerce").fillna(0.0)
    sums = (
        pd.DataFrame(
            {_STATE: table[_STATE].to_numpy(), "w": np.where(selected, weights, 0.0)}
        )
        .groupby(_STATE, sort=True)["w"]
        .sum()
    )
    return {str(state): float(value) for state, value in sums.items()}


def _state_counts(states: np.ndarray, selected: np.ndarray) -> dict[str, int]:
    """The number of selected rows in each state (every state listed)."""

    counts = (
        pd.Series(np.asarray(selected, dtype=bool))
        .groupby(np.asarray(states).astype(str), sort=True)
        .sum()
    )
    return {str(state): int(value) for state, value in counts.items()}


def _state_max(
    table: pd.DataFrame, selected: np.ndarray, column: str
) -> dict[str, float]:
    weights = pd.to_numeric(table[column], errors="coerce").fillna(0.0)
    frame = pd.DataFrame(
        {_STATE: table[_STATE].to_numpy(), "w": np.where(selected, weights, 0.0)}
    )
    return {
        str(state): float(value)
        for state, value in frame.groupby(_STATE, sort=True)["w"].max().items()
    }


def _with_stored(table: pd.DataFrame, values: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """``table`` with each of ``values``' columns set, flags as booleans."""

    result = table.copy()
    for column, cells in values.items():
        result[column] = np.asarray(
            cells, dtype=bool if column in _FLAGS else np.float64
        )
    return result


def _acs_draw_keys(frame: Frame, tax_unit_ids: np.ndarray) -> np.ndarray:
    """``acs_2024_1yr:SERIALNO:<lowest SPORDER>`` per ACS tax unit; unique."""

    person = frame.table("person")
    household = frame.table("household")
    # Three columns only: never a second copy of the ACS person rows.
    members = person.loc[
        person[_PERSON_TAX_UNIT].isin(tax_unit_ids),
        [_PERSON_TAX_UNIT, "person_household_id", _SPORDER],
    ]
    serial = members["person_household_id"].map(
        household.set_index("household_id")[_SERIALNO]
    )
    order = pd.to_numeric(members[_SPORDER], errors="coerce")
    if serial.isna().any() or order.isna().any():
        raise ValueError(
            "Every ACS person needs its household SERIALNO and its SPORDER to key "
            "the ACA take-up draws."
        )
    units = pd.DataFrame(
        {
            "unit": members[_PERSON_TAX_UNIT].to_numpy(),
            "serial": serial.astype(str).to_numpy(),
            "order": order.astype(np.int64).to_numpy(),
        }
    )
    if (units.groupby("unit")["serial"].nunique() > 1).any():
        raise ValueError("An ACS tax unit spans two ACS households.")
    first = units.sort_values(["unit", "order"]).groupby("unit", sort=False).first()
    keys = (
        f"{ACS_2024_1YR_SPINE}:" + first["serial"] + ":" + first["order"].astype(str)
    ).reindex(tax_unit_ids)
    if keys.isna().any():
        raise ValueError("An ACS tax unit has no person to key its ACA draw.")
    if keys.duplicated().any():
        raise ValueError(
            f"{int(keys.duplicated().sum())} ACS tax unit draw key(s) repeat; "
            f"{_DRAW_KEY_FORMAT} must identify one unit."
        )
    return keys.to_numpy(dtype=object)


def _filled_flags(
    values: pd.Series, missing: np.ndarray, assigned: np.ndarray
) -> pd.Series:
    if not missing.any():
        return values
    filled = values.astype(object)
    filled.loc[missing] = assigned[missing]
    return filled.astype(bool) if filled.notna().all() else filled


def _filled_numbers(
    values: pd.Series, missing: np.ndarray, assigned: np.ndarray
) -> pd.Series:
    if not missing.any():
        return values
    filled = pd.to_numeric(values, errors="coerce").astype(np.float64)
    filled.loc[missing] = assigned[missing]
    return filled


def _filled(
    values: pd.Series, missing: np.ndarray, assigned: np.ndarray, column: str
) -> pd.Series:
    """``values`` with the ``missing`` cells taken from ``assigned``."""

    if column in _FLAGS:
        return _filled_flags(values, missing, assigned)
    return _filled_numbers(values, missing, assigned)


def _with_filled_cells(
    frame: Frame, rows: np.ndarray, values: Mapping[str, np.ndarray]
) -> Frame:
    """``frame`` with each column's missing cells in ``rows`` from ``values``.

    ``values`` holds, per column, one value per row of ``rows``; a stored
    cell is never overwritten.
    """

    tax_unit = frame.table("tax_unit")
    filled: dict[str, pd.Series] = {}
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        _, present, _ = _cells(tax_unit[column], column)
        missing = rows & ~present
        if not missing.any():
            continue
        full = np.zeros(len(tax_unit), dtype=bool if column in _FLAGS else np.float64)
        full[rows] = values[column]
        filled[column] = _filled(tax_unit[column], missing, full, column)
    return frame.with_columns("tax_unit", **filled) if filled else frame


def _assignment_sha256(
    tax_unit_ids: np.ndarray, values: Mapping[str, np.ndarray]
) -> str:
    """Digest of the ACS tax units' inputs, to prove two passes agree."""

    table = pd.DataFrame(
        {
            _ID: np.asarray(tax_unit_ids),
            **{
                column: np.asarray(
                    values[column], dtype=bool if column in _FLAGS else np.float64
                )
                for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
            },
        }
    )
    hashed = pd.util.hash_pandas_object(table, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _acs_masks(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """ACS persons and ACS tax units, by their origin tags."""

    person = frame.table("person")
    tax_unit = frame.table("tax_unit")
    tags = [spine_column(entity) for entity in ("person", "tax_unit")]
    for table, tag in zip((person, tax_unit), tags, strict=True):
        if tag not in table or table[tag].isna().any():
            raise ValueError(
                f"ACS local ACA take-up requires complete origin tags: {tag}."
            )
    return (
        person[tags[0]].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool),
        tax_unit[tags[1]].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool),
    )


def _rows(
    names: tuple[str, ...],
    tables: Mapping[str, pd.DataFrame],
    sums: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, list[dict[str, Any]]]:
    """Per table, one accounting row per target state."""

    result: dict[str, list[dict[str, Any]]] = {}
    for name in names:
        rows: list[dict[str, Any]] = []
        table = tables[name]
        for state, target in zip(table[_STATE], table["target"], strict=True):
            target = float(target)
            donor = sums["donor"][name].get(state, 0.0)
            residual = max(target - donor, 0.0)
            capacity = sums["capacity"][name].get(state, 0.0)
            delivered = sums["delivered"][name].get(state, 0.0)
            anchored = sums["anchored"][name].get(state, 0.0)
            pooled = donor + delivered
            rows.append(
                {
                    _STATE: str(state),
                    "target": target,
                    "donor": donor,
                    "donor_share_of_target": donor / target if target > 0 else None,
                    "residual": residual,
                    "acs_capacity": capacity,
                    "acs_delivered": delivered,
                    "acs_max_unit_weight": sums["max_unit"][name].get(state, 0.0),
                    # Kept anchors take up even above a residual (the stage's
                    # preserve_true_anchors): the keep draw meets the binding
                    # table only in expectation and no other table at all.
                    # Recorded, not graded.
                    "acs_anchored": anchored,
                    "anchor_excess": max(anchored - residual, 0.0),
                    "pooled": pooled,
                    "pooled_relative_error": (
                        (pooled - target) / target if target > 0 else None
                    ),
                    "capacity_shortfall": max(residual - capacity, 0.0),
                    "donor_excess": max(donor - target, 0.0),
                }
            )
        result[name] = rows
    return result


def _taker_weights(table: pd.DataFrame) -> tuple[float, float]:
    """``(people, units)`` of the takers with a positive credit.

    People are the eligible-people weight the CMS counts read, units the
    household weight of each tax unit.
    """

    takers = (
        table[_TAKE_UP].to_numpy(dtype=bool)
        & table[_ELIGIBLE].to_numpy(dtype=bool)
        & (table[_CREDIT].to_numpy(dtype=np.float64) > 0)
    )
    return (
        float(table[_PEOPLE_WEIGHT].to_numpy(dtype=np.float64)[takers].sum()),
        float(table[_HOUSEHOLD_WEIGHT].to_numpy(dtype=np.float64)[takers].sum()),
    )


def _composition(
    donor: tuple[float, float], acs: tuple[float, float]
) -> dict[str, Any]:
    """Eligible people per taker tax unit, for each set of rows (#168).

    ``donor`` and ``acs`` are :func:`_taker_weights` of each set of rows.
    """

    def ratio(people: float, units: float) -> float | None:
        return people / units if units > 0 else None

    return {
        "people_weight": _PEOPLE_WEIGHT,
        "unit_weight": _HOUSEHOLD_WEIGHT,
        "donor": ratio(*donor),
        "acs": ratio(*acs),
        "pooled": ratio(donor[0] + acs[0], donor[1] + acs[1]),
    }


def _binding_table(
    plan: _StagePlan, tables: Mapping[str, pd.DataFrame], flag: str = _TAKE_UP
) -> str:
    """The count table whose residuals the calibration of ``flag`` meets.

    The first given table of the calibration's list, as its handler picks
    one (``_first_available_target_table``).
    """

    first = [
        name
        for name, role in plan.roles.items()
        if role.operation == "calibrate_binary_assignment"
        and role.variable == flag
        and name in tables
    ]
    if not first:
        raise ValueError(
            f"No target table the {ACS_LOCAL_ACA_STAGE} stage's calibration of "
            f"{flag} reads was given."
        )
    return first[0]


def with_acs_local_aca_take_up(
    frame: Frame,
    *,
    seed: int,
    target_tables: Mapping[str, pd.DataFrame],
    aca_tax_units: AcaTaxUnitTable,
    period: int = 2024,
) -> tuple[Frame, dict[str, Any]]:
    """Fill the missing ACS-row ACA inputs; keep every other cell.

    Args:
        frame: The local lane's multispine US frame, after the SSI and
            Medicaid take-up stage. Its person and tax-unit tables must carry
            complete origin tags, its tax-unit table the stage's seven
            columns, its person table ``SPORDER`` and observed Marketplace
            coverage, and its household table ``SERIALNO`` and
            ``state_fips``. ACS persons must fill whole households.
        seed: The build seed for the draws.
        target_tables: The fiscal lane's ACA state tables
            (``state_fips``, ``target``) by name, as the ACS local release
            reads them from its compiled registry. A table a calibration
            reads from a pinned asset (the CMS unsubsidized counts) is read
            from it when absent.
        aca_tax_units: Returns the fiscal lane's ACA tax-unit table for
            every tax unit of the masked persons (:data:`AcaTaxUnitTable`),
            with the target tables its rates and person weights read: first
            the donor households (their stored cells, no column handed, the
            full tables), then the ACS households (the stage's seven columns
            handed, missing cells reading their engine defaults, the
            residual tables).
        period: The year the stage runs for.

    Returns:
        The frame with filled ACS cells and a JSON-ready receipt, including
        each table's and state's donor contribution, residual, delivery,
        shortfall and excess, and a digest of the ACS assignment.

    Raises:
        ValueError: If the frame is not US-schema, origin tags or a required
            column are missing, an ACS household holds a non-ACS person, an
            ACS row lacks what its draw key reads, a stored ACS cell is
            invalid, the targets are malformed, or the callable returns a
            table that does not hold exactly the masked persons' tax units.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS local ACA take-up requires the US schema.")
    plan = _stage_plan()
    if not target_tables:
        raise ValueError("ACS local ACA take-up requires its state target tables.")
    given = dict(target_tables)
    sources = {str(name): "given" for name in given}
    for name, resource in plan.asset_tables.items():
        if name not in given:
            given[name] = load_cms_aca_oep_2024_unsubsidized_state_targets()
            sources[name] = f"pinned_asset:{resource}"
    tables = _checked_tables(given, plan)
    person = frame.table("person")
    tax_unit = frame.table("tax_unit")
    household = frame.table("household")
    absent = [
        f"tax_unit.{column}"
        for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
        if column not in tax_unit
    ]
    # The person memberships and SPORDER; the coverage columns are checked
    # where the stage table is built, and an absent anchor reads False.
    absent += [
        f"person.{column}"
        for column in (_PERSON_TAX_UNIT, _SPORDER)
        if column not in person
    ]
    absent += [
        f"household.{column}"
        for column in (_SERIALNO, _STATE)
        if column not in household
    ]
    if absent:
        raise ValueError(
            f"ACS local ACA take-up requires column(s) {absent}; a missing "
            "column would reach the engine at its default, universal take-up "
            "of the premium tax credit for the take-up flag."
        )
    acs_persons, acs_units = _acs_masks(frame)
    if not acs_units.any():
        raise ValueError("ACS local ACA take-up found no ACS tax units.")
    household_ids = person["person_household_id"]
    acs_households = pd.unique(household_ids[acs_persons])
    mixed = household_ids.isin(acs_households).to_numpy(dtype=bool) & ~acs_persons
    if mixed.any():
        raise ValueError(
            f"{int(mixed.sum())} non-ACS person(s) share a household with ACS "
            "persons; the engine pre-pass evaluates whole ACS households."
        )
    unit_ids = tax_unit[_ID].to_numpy()
    acs_ids = unit_ids[acs_units]
    member_units = person.loc[acs_persons, _PERSON_TAX_UNIT]
    if set(member_units) != set(acs_ids):
        raise ValueError(
            "The ACS-tagged tax units are not exactly the tax units of the ACS persons."
        )
    keys = _acs_draw_keys(frame, acs_ids)
    position = pd.Series(np.arange(len(unit_ids)), index=unit_ids)

    cells = {
        column: _cells(tax_unit[column], column)
        for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
    }
    invalid_acs = {
        column: int((invalid & acs_units).sum())
        for column, (_, _, invalid) in cells.items()
        if (invalid & acs_units).any()
    }
    if invalid_acs:
        raise ValueError(
            "Stored ACS ACA cells must be boolean take-up flags, a finite "
            "positive ratio and price-response inputs in their ranges; these "
            f"columns hold invalid cells: {invalid_acs}."
        )

    def stored_or_default(column: str, at: np.ndarray) -> np.ndarray:
        """Each unit's stored cell at ``at``, or the engine default."""

        values, present, invalid = cells[column]
        usable = present[at] & ~invalid[at]
        return np.where(usable, values[at], _ENGINE_DEFAULTS[column])

    # The donor rows' contribution sets each ACS residual target. A donor
    # cell the release did not store reads its engine default, as the
    # engine pass would read it; the receipt counts such cells.
    donor_units = ~acs_units
    donor_counts: dict[str, int] = {"tax_units": int(donor_units.sum())}
    for column in (*_FLAGS, _RATIO):
        _, present, invalid = cells[column]
        donor_counts[f"missing_{_CELL_LABELS[column]}_cells"] = int(
            (donor_units & ~present).sum()
        )
        donor_counts[f"invalid_{_CELL_LABELS[column]}_cells"] = int(
            (donor_units & invalid).sum()
        )
    sums: dict[str, dict[str, dict[str, float]]] = {
        kind: {name: {} for name in tables}
        for kind in ("donor", "capacity", "delivered", "max_unit", "anchored")
    }
    donor_takers = (0.0, 0.0)
    if donor_units.any():
        donor_persons = ~acs_persons
        engine = _engine_table(
            aca_tax_units,
            donor_persons,
            {},
            tables,
            ids=unit_ids[
                np.isin(
                    unit_ids, person.loc[donor_persons, _PERSON_TAX_UNIT].to_numpy()
                )
            ],
            label="donor",
        )
        at = position.reindex(engine[_ID].to_numpy()).to_numpy()
        evaluated = _with_stored(
            engine,
            {column: stored_or_default(column, at) for column in (*_FLAGS, _RATIO)},
        )
        donor_counts["eligible_tax_units"] = int(
            (evaluated[_ELIGIBLE] & (evaluated[_CREDIT] > 0)).sum()
        )
        donor_counts["unsubsidized_eligible_tax_units"] = int(
            evaluated[_UNSUB_ELIGIBLE].sum()
        )
        for name in tables:
            role = plan.roles[name]
            chosen = _selected(evaluated, role, label=f"donor {name}")
            sums["donor"][name] = _state_sums(evaluated, chosen, role.weight)
        donor_takers = _taker_weights(evaluated)
        del engine, evaluated
    residual_tables = {
        name: pd.DataFrame(
            {
                _STATE: table[_STATE].to_numpy(),
                "target": np.maximum(
                    table["target"].to_numpy(dtype=np.float64)
                    - np.asarray(
                        [sums["donor"][name].get(state, 0.0) for state in table[_STATE]]
                    ),
                    0.0,
                ),
            }
        )
        for name, table in tables.items()
    }

    # Engine pre-pass over the ACS households only, handed the stage's
    # columns by tax-unit ID: missing cells read the engine defaults, as the
    # reviewed fill gave them before this stage. The ACS persons' tax units
    # are exactly the ACS-tagged ones (checked above), in frame order.
    at = np.flatnonzero(acs_units)
    engine = _engine_table(
        aca_tax_units,
        acs_persons,
        {
            column: pd.Series(stored_or_default(column, at), index=acs_ids)
            for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
        },
        residual_tables,
        ids=acs_ids,
        label="ACS",
    )
    acs = {
        column: (values[acs_units], present[acs_units])
        for column, (values, present, _) in cells.items()
    }
    take_up_stored, take_up_present = acs[_TAKE_UP]
    unsub_stored, unsub_present = acs[_UNSUB]
    staged = ~take_up_present | take_up_stored.astype(bool)
    # A stored unsubsidized False keeps the unit out of that assignment, so
    # neither the stage nor the accounting counts it in the pool.
    unsub_excluded = unsub_present & ~unsub_stored.astype(bool)
    engine[_UNSUB_ELIGIBLE] = engine[_UNSUB_ELIGIBLE].to_numpy(dtype=bool) & (
        ~unsub_excluded
    )

    # Each flag's anchors: the manifest stage's own column, where staging
    # writes it on the ACS persons (absent, it reads False, as the fiscal
    # lane's person table does), and the flag's stored True. Reported
    # anchors above a state's residual in the flag's binding table are
    # thinned to it: the Medicaid stage's HINS4 rule, on the flag's own keep
    # stream. A stored True is never thinned.
    units_of = person.loc[acs_persons, _PERSON_TAX_UNIT]
    states = engine[_STATE].to_numpy()

    def thinned_anchors(flag: str, stream: str) -> _Anchors:
        column = plan.anchors[flag]
        reported = (
            person.loc[acs_persons, column].fillna(False).astype(bool).to_numpy()
            if column in person
            else np.zeros(len(units_of), dtype=bool)
        )
        reported_units = np.isin(acs_ids, units_of.to_numpy()[reported])
        values, present = acs[flag]
        stored_true = present & values.astype(bool) & staged
        reported_anchor = ~present & reported_units & staged
        table = _binding_table(plan, tables, flag)
        role = plan.roles[table]
        residuals = residual_tables[table]
        thinning = thin_anchors_to_residuals(
            groups=states,
            weights=pd.to_numeric(engine[role.weight], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64),
            counted=_domain(engine, role, label=f"ACS {table}"),
            fixed=stored_true,
            anchors=reported_anchor,
            residuals=dict(
                zip(
                    residuals[_STATE],
                    residuals["target"].to_numpy(dtype=np.float64),
                    strict=True,
                )
            ),
            keys=keys,
            seed=int(seed),
            stream=stream,
        )
        return _Anchors(
            column=column,
            stream=stream,
            table=table,
            role=role,
            residuals=residuals,
            reported_persons=int(reported.sum()),
            reported_units=reported_units,
            stored_true=stored_true,
            reported_anchor=reported_anchor,
            thinning=thinning,
            thinned=reported_anchor & ~thinning.kept,
            anchored=stored_true | thinning.kept,
        )

    subsidized = thinned_anchors(_TAKE_UP, _ANCHOR_KEEP_STREAM)
    unsubsidized = thinned_anchors(_UNSUB, _UNSUBSIDIZED_ANCHOR_KEEP_STREAM)
    anchors = {_TAKE_UP: subsidized, _UNSUB: unsubsidized}

    stage_units = engine.loc[staged, list(_ENGINE_TABLE_COLUMNS)].reset_index(drop=True)
    # The keyed draws fill the base draw column; the stage's preparation
    # divides it by each unit's FPL-band propensity into the fill draw, and
    # the unsubsidized assignment reads it as it is, as on the donor.
    stage_units[plan.base_draw] = stable_identity_uniforms(
        keys[staged], seed=int(seed), salt=plan.draw_stream
    )
    # The stage's person table: each ACS person's tax unit, its observed
    # Marketplace coverage (the fiscal lane falls back on the deprecated
    # alias, as here) and both anchors. Built column by column, so the ACS
    # person rows are never copied whole.
    coverage: dict[str, np.ndarray] = {}
    lacking: list[str] = []
    for column in plan.aggregates:
        if column in plan.anchors.values():
            continue
        source = column if column in person else _COVERAGE_ALIAS
        if source not in person:
            lacking.append(column)
            continue
        coverage[column] = (
            person.loc[acs_persons, source].fillna(False).astype(bool).to_numpy()
        )
    if lacking:
        raise ValueError(
            f"ACS local ACA take-up requires observed coverage {lacking} (or "
            f"{_COVERAGE_ALIAS}) on the ACS persons, as the fiscal lane does."
        )
    person_table = pd.DataFrame(
        {
            _ID: units_of.to_numpy(),
            **coverage,
            **{
                entry.column: units_of.isin(set(acs_ids[entry.anchored])).to_numpy()
                for entry in anchors.values()
            },
        }
    )
    del coverage
    person_table = person_table.loc[
        person_table[_ID].isin(set(stage_units[_ID]))
    ].reset_index(drop=True)
    stop_after = (
        None if any(name in tables for name in plan.late_tables) else "support_clip"
    )
    from microcosm.build.us_runtime import (  # local: package init owns the manifest
        us_aca_source_operation_handlers,
    )

    output = run_source_stage(
        plan.stage,
        tables={
            "cps_person": person_table,
            "tax_unit": stage_units,
            # Every table the stage reads is a residual, the unsubsidized
            # counts included, so the handler's asset fallback never runs.
            **residual_tables,
        },
        # The fiscal lane's ACA handlers: the FPL fill-draw preparation, the
        # required draws and the price-response derivation (microcosm#1905,
        # microcosm#1985).
        operation_handlers=us_aca_source_operation_handlers(),
        config=SourceRuntimeConfig(seed=int(seed), target_year=int(period)),
        stop_after=stop_after,
    )
    del person_table, stage_units
    aligned = output.set_index(_ID).reindex(engine.loc[staged, _ID].to_numpy())
    if aligned[list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS)].isna().any().any():
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage output does not cover every staged "
            "ACS tax unit."
        )
    # Each ACS unit's inputs: a stored cell stands; a staged unit's missing
    # flag and ratio come from the stage; a unit stored False keeps its flags
    # False. The price-response inputs come from the stage only where it
    # filled both flags; elsewhere they are static, so the flags stand.
    derived = staged & ~take_up_present & ~unsub_present
    final: dict[str, np.ndarray] = {}
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        values, present = acs[column]
        flag = column in _FLAGS
        dtype = bool if flag else np.float64
        out = np.where(
            present, values, False if flag else _ENGINE_DEFAULTS[column]
        ).astype(dtype)
        from_stage = np.zeros(len(acs_ids), dtype=dtype)
        from_stage[staged] = aligned[column].to_numpy(dtype=dtype)
        filled = ~present & (staged if column in (*_FLAGS, _RATIO) else derived)
        out[filled] = from_stage[filled]
        final[column] = out
    del output, aligned
    take_up, unsub, ratio = final[_TAKE_UP], final[_UNSUB], final[_RATIO]

    evaluated = _with_stored(engine, {_TAKE_UP: take_up, _UNSUB: unsub, _RATIO: ratio})
    for name in tables:
        role = plan.roles[name]
        chosen = _selected(evaluated, role, label=f"ACS {name}")
        domain = _domain(evaluated, role, label=f"ACS {name}") & staged
        sums["delivered"][name] = _state_sums(evaluated, chosen, role.weight)
        sums["capacity"][name] = _state_sums(evaluated, domain, role.weight)
        sums["max_unit"][name] = _state_max(evaluated, domain, role.weight)
        if role.variable in anchors:
            sums["anchored"][name] = _state_sums(
                evaluated, domain & anchors[role.variable].anchored, role.weight
            )
    acs_takers = _taker_weights(evaluated)
    # The fiscal lane's diagnostics over the ACS rows, against the binding
    # residuals: the takers' CMS FPL-band mix (microcosm#232). Its CMS counts
    # are national; its shares are what compare.
    from microcosm.build.us_runtime.aca_take_up import us_aca_take_up_diagnostics

    fpl_diagnostics = us_aca_take_up_diagnostics(
        evaluated.assign(**{subsidized.column: subsidized.anchored}),
        state_targets=subsidized.residuals,
        weights_basis=_WEIGHTS_BASIS,
    )["national"]
    del evaluated

    result = _with_filled_cells(frame, acs_units, final)
    final_cells = {
        column: _cells(result.table("tax_unit").loc[acs_units, column], column)
        for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
    }
    unfilled = {
        column: int((~present).sum()) for column, (_, present, _) in final_cells.items()
    }
    weights = engine[_HOUSEHOLD_WEIGHT].to_numpy(dtype=np.float64)
    eligible = engine[_ELIGIBLE].to_numpy(dtype=bool) & (
        engine[_CREDIT].to_numpy(dtype=np.float64) > 0
    )
    unsub_eligible = engine[_UNSUB_ELIGIBLE].to_numpy(dtype=bool)
    takers = take_up & eligible
    buyers = unsub & unsub_eligible
    names = tuple(tables)
    clipped = takers & np.isfinite(ratio)

    def weighted_share(selected: np.ndarray, within: np.ndarray) -> float | None:
        total = float(weights[within].sum())
        return float(weights[selected & within].sum()) / total if total > 0 else None

    def anchor_entry(entry: _Anchors, rule: str, flags: np.ndarray) -> dict[str, Any]:
        thinning = entry.thinning
        anchor_rows = _state_counts(states, entry.reported_anchor)
        thinned_rows = _state_counts(states, entry.thinned)
        returning_rows = _state_counts(states, entry.thinned & flags)
        return {
            "rule": rule,
            "column": entry.column,
            "column_on_acs_persons": bool(entry.column in person),
            "reported_acs_persons": entry.reported_persons,
            "reported_tax_units": int(entry.reported_units.sum()),
            "stored_true_tax_units": int(entry.stored_true.sum()),
            "anchored_tax_units": int(entry.anchored.sum()),
            "thinning": {
                "rule": _THINNING_RULE,
                "table": entry.table,
                "weight": entry.role.weight,
                "stream": entry.stream,
                "draw_key": _DRAW_KEY_FORMAT,
                "anchor_tax_units": int(entry.reported_anchor.sum()),
                "thinned_tax_units": int(entry.thinned.sum()),
                "thinned_tax_units_taking_up": int((entry.thinned & flags).sum()),
                "thinned_states": thinning.thinned_groups,
                "states": [
                    {
                        _STATE: str(state),
                        "residual": float(residual),
                        "stored_true_mass": thinning.fixed_mass.get(str(state), 0.0),
                        "anchor_mass": thinning.anchor_mass.get(str(state), 0.0),
                        "keep_probability": thinning.keep_probability.get(
                            str(state), 1.0
                        ),
                        "anchor_rows": anchor_rows.get(str(state), 0),
                        "thinned_rows": thinned_rows.get(str(state), 0),
                        "thinned_rows_taking_up": returning_rows.get(str(state), 0),
                    }
                    for state, residual in zip(
                        entry.residuals[_STATE],
                        entry.residuals["target"],
                        strict=True,
                    )
                ],
            },
        }

    # Each derived unit's draw must reproduce its flag in float32, as the
    # engine compares them (effective_takes_up_aca); stored cells stand.
    draw_cells = acs[_DRAW][1] | acs[_REFERENCE_PROBABILITY][1]
    checked = derived & ~draw_cells
    reproduced = (
        final[_DRAW].astype(np.float32)
        < final[_REFERENCE_PROBABILITY].astype(np.float32)
    ) == take_up
    price_present = np.column_stack(
        [acs[column][1] for column in ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS]
    )
    static = ~derived & ~price_present.all(axis=1)

    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_ACA_TAKE_UP_ISSUE,
        "method": ACS_LOCAL_ACA_TAKE_UP_METHOD,
        "stage": ACS_LOCAL_ACA_STAGE,
        "stop_after": stop_after,
        "spine": ACS_2024_1YR_SPINE,
        "seed": int(seed),
        "draw_key": _DRAW_KEY_FORMAT,
        "draw_stream": plan.draw_stream,
        "base_draw": plan.base_draw,
        "fill_draw": plan.fill_draw,
        "operations": [operation.kind for operation in plan.stage.operations],
        "columns": list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS),
        "acs_tax_units": int(acs_units.sum()),
        "acs_households": int(len(acs_households)),
        "weights_basis": _WEIGHTS_BASIS,
        "target_basis": _TARGET_BASIS,
        # The registry's tables, and each one read from a pinned asset.
        "target_sources": sources,
        "anchor": anchor_entry(subsidized, _ANCHOR_RULE, take_up),
        "unsubsidized_anchor": anchor_entry(
            unsubsidized, _UNSUBSIDIZED_ANCHOR_RULE, unsub
        ),
        "engine_prepass": {
            "rows": "donor_households_then_acs_households",
            "donor": donor_counts,
            "missing_cells_read_as": dict(_ENGINE_DEFAULTS),
            "missing_take_up_cells_read_as": _ENGINE_DEFAULTS[_TAKE_UP],
            "missing_ratio_cells_read_as": _ENGINE_DEFAULTS[_RATIO],
            "potential_credit": (
                "aca_ptc_before_filing_gate, the fiscal lane's candidate "
                "credit (microcosm#1905): it does not read the take-up flag"
            ),
            "fpl_column": _MAGI_FRACTION,
            "acs_eligible_tax_units": int(eligible.sum()),
            "acs_unsubsidized_eligible_tax_units": int(unsub_eligible.sum()),
        },
        "binding_table": subsidized.table,
        "unsubsidized_binding_table": unsubsidized.table,
        "tables": {
            name: {
                "operation": plan.roles[name].operation,
                "variable": plan.roles[name].variable,
                "weight": plan.roles[name].weight,
                "domain": plan.roles[name].domain,
                "binds": name in (subsidized.table, unsubsidized.table),
                "source": sources[name],
                "states": rows,
            }
            for name, rows in _rows(names, tables, sums).items()
        },
        "composition": _composition(donor_takers, acs_takers),
        "fpl_diagnostics": {"rows": "acs_tax_units", **fpl_diagnostics},
        "take_up": {
            "column": _TAKE_UP,
            "filled_rows": int((~take_up_present).sum()),
            "preserved_acs_rows": int(take_up_present.sum()),
            "stored_false_rows_kept": int((take_up_present & ~staged).sum()),
            "unfilled_acs_rows": unfilled[_TAKE_UP],
            "taker_tax_units": int(takers.sum()),
            "anchored_taker_tax_units": int((takers & subsidized.anchored).sum()),
            "anchor_share_of_takers": (
                float((takers & subsidized.anchored).sum()) / float(takers.sum())
                if takers.any()
                else None
            ),
            "weighted_anchor_share_of_takers": weighted_share(
                subsidized.anchored, takers
            ),
            "weighted_take_up_share_of_eligible": weighted_share(takers, eligible),
            "weighted_take_up_share": weighted_share(
                take_up, np.ones(len(take_up), dtype=bool)
            ),
            # The derivation sets take-up True for every unsubsidized buyer,
            # so full-price Marketplace enrollment reaches the engine.
            "set_by_unsubsidized_buyers": int((derived & buyers & ~eligible).sum()),
        },
        "unsubsidized_take_up": {
            "column": _UNSUB,
            "filled_rows": int((~unsub_present).sum()),
            "preserved_acs_rows": int(unsub_present.sum()),
            "stored_false_rows_kept": int(unsub_excluded.sum()),
            "unfilled_acs_rows": unfilled[_UNSUB],
            "buyer_tax_units": int(buyers.sum()),
            "anchored_buyer_tax_units": int((buyers & unsubsidized.anchored).sum()),
            "anchor_share_of_buyers": (
                float((buyers & unsubsidized.anchored).sum()) / float(buyers.sum())
                if buyers.any()
                else None
            ),
            "weighted_buyer_share_of_eligible": weighted_share(buyers, unsub_eligible),
            "buyers_without_take_up": int((buyers & ~take_up).sum()),
        },
        "plan_ratio": {
            "column": _RATIO,
            "filled_rows": int((~acs[_RATIO][1]).sum()),
            "preserved_acs_rows": int(acs[_RATIO][1].sum()),
            "unfilled_acs_rows": unfilled[_RATIO],
            "taker_share_below_1": weighted_share(clipped & (ratio < 1.0), clipped),
            "taker_share_at_lower_clip": weighted_share(
                clipped & (ratio <= 0.5), clipped
            ),
            "taker_share_at_upper_clip": weighted_share(
                clipped & (ratio >= 1.5), clipped
            ),
        },
        "price_response": {
            "columns": list(ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS),
            "rule": _PRICE_RESPONSE_RULE,
            "static_inputs": {
                column: _ENGINE_DEFAULTS[column]
                for column in ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS
            },
            "derived_rows": int(derived.sum()),
            "static_rows": int(static.sum()),
            "preserved_acs_rows": int(price_present.any(axis=1).sum()),
            "unfilled_acs_rows": max(
                unfilled[column] for column in ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS
            ),
            "checked_rows": int(checked.sum()),
            "draws_not_reproducing_take_up": int((checked & ~reproduced).sum()),
            "weighted_mean_reference_probability_of_eligible": (
                float(
                    np.average(
                        final[_REFERENCE_PROBABILITY][derived & eligible],
                        weights=weights[derived & eligible],
                    )
                )
                if weights[derived & eligible].sum() > 0
                else None
            ),
        },
        "assigned_sha256": _assignment_sha256(
            acs_ids, {column: values for column, (values, _, _) in final_cells.items()}
        ),
    }
    return result, _json_ready(receipt)


def acs_local_aca_take_up_assignment(frame: Frame) -> pd.DataFrame:
    """The ACS tax units' ids and complete ACA inputs, in tax-unit order.

    Raises:
        ValueError: If origin tags are missing or an ACS cell is missing or
            invalid.
    """

    _, acs_units = _acs_masks(frame)
    rows = frame.table("tax_unit").loc[acs_units]
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        if column not in rows:
            raise ValueError(f"The frame has no {column}.")
    values: dict[str, np.ndarray] = {}
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        cells, present, invalid = _cells(rows[column], column)
        if not present.all() or invalid.any():
            raise ValueError(
                "The ACS ACA inputs are not complete on the ACS tax units; run "
                "the ACS local ACA take-up stage first."
            )
        values[column] = cells
    return pd.DataFrame({_ID: rows[_ID].to_numpy(), **values})


def with_recorded_acs_local_aca_take_up(
    frame: Frame, recorded: pd.DataFrame, *, assigned_sha256: str
) -> Frame:
    """Apply a recorded ACS assignment and prove it reproduces its digest.

    ``recorded`` is :func:`acs_local_aca_take_up_assignment` of the frame
    the stage ran on. It must cover exactly this frame's ACS tax units, in
    order; stored ACS cells must agree with it, missing ones take its
    values, and the resulting ACS assignment must hash to
    ``assigned_sha256``.

    Raises:
        ValueError: On any mismatch.
    """

    _, acs_units = _acs_masks(frame)
    tax_unit = frame.table("tax_unit")
    ids = tax_unit.loc[acs_units, _ID].to_numpy()
    required = (_ID, *ACS_LOCAL_ACA_TAKE_UP_COLUMNS)
    if (
        any(column not in recorded for column in required)
        or len(recorded) != len(ids)
        or not np.array_equal(recorded[_ID].to_numpy(), ids)
    ):
        raise ValueError(
            "The recorded ACS ACA take-up does not cover this frame's ACS tax "
            "units in order."
        )
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        if column not in tax_unit:
            raise ValueError(f"The frame has no {column}.")
    values = {
        column: np.asarray(
            recorded[column].to_numpy(),
            dtype=bool if column in _FLAGS else np.float64,
        )
        for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
    }
    for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        stored, present, invalid = _cells(tax_unit.loc[acs_units, column], column)
        if invalid.any() or (stored[present] != values[column][present]).any():
            raise ValueError(
                "Stored ACS ACA cells disagree with the recorded assignment."
            )
    if _assignment_sha256(ids, values) != assigned_sha256:
        raise ValueError("The recorded ACS ACA take-up does not reproduce its digest.")
    return _with_filled_cells(frame, acs_units, values)


def _residual_failures(
    name: str, rows: object, *, residual_relative_tolerance: float
) -> list[str]:
    """Each state's residual must be its count minus the donor contribution.

    The two are written from the same floats, so only a changed formula
    differs by more than ``residual_relative_tolerance`` of the count.
    """

    if not isinstance(rows, list) or not rows:
        return [f"receipt: no state rows for {name}."]
    failures: list[str] = []
    for row in rows:
        numbers = (
            [_finite(row.get(key)) for key in _STATE_NUMBERS]
            if isinstance(row, Mapping)
            else [float("nan")]
        )
        state = row.get(_STATE) if isinstance(row, Mapping) else "?"
        if not all(np.isfinite(numbers)):
            failures.append(f"receipt: {name} state {state} has nonfinite values.")
            continue
        target, donor, residual = numbers[:3]
        expected = max(target - donor, 0.0)
        if abs(residual - expected) > residual_relative_tolerance * max(target, 1.0):
            failures.append(
                f"receipt: {name} state {state} targets {residual:.0f}, not the "
                f"donor residual {expected:.0f}."
            )
    return failures


def _keep_probabilities(
    receipt: Mapping[str, Any], key: str = "anchor"
) -> dict[str, float]:
    """Each binding-table state's anchor keep probability under ``key``."""

    anchor = receipt.get(key)
    thinning = anchor.get("thinning") if isinstance(anchor, Mapping) else None
    rows = thinning.get("states") if isinstance(thinning, Mapping) else None
    if not isinstance(rows, list):
        return {}
    return {
        str(row.get(_STATE)): _finite(row.get("keep_probability"))
        for row in rows
        if isinstance(row, Mapping)
    }


def _binding_grades(
    rows: list,
    keep: Mapping[str, float],
    *,
    returns_relative_tolerance: float,
    saturated_relative_tolerance: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Grade each state of the binding table; return failures and statuses.

    A saturated state assigns every unit in the domain, so its delivery must
    equal its capacity within ``saturated_relative_tolerance`` of it, the
    play of floating-point summation order. Where the capacity exceeds the
    residual, the delivered count must be within
    ``returns_relative_tolerance`` of the residual, or within one unit's
    weight, the greedy fill's step.
    """

    tolerance = returns_relative_tolerance
    failures: list[str] = []
    graded: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        state = row.get(_STATE)
        residual = _finite(row.get("residual"))
        capacity = _finite(row.get("acs_capacity"))
        delivered = _finite(row.get("acs_delivered"))
        step = _finite(row.get("acs_max_unit_weight"))
        anchored = _finite(row.get("acs_anchored", 0.0))
        probability = keep.get(str(state))
        if not all(np.isfinite([residual, capacity, delivered])):
            continue
        error = (delivered - residual) / residual if residual > 0 else None
        if probability is not None and probability < 1.0:
            # The reported anchors above the residual were thinned to it on
            # a keyed draw, which meets it in expectation only: reported.
            status = "anchors_thinned"
        elif residual <= 0:
            status = "donor_meets_count"
        elif np.isfinite(anchored) and anchored >= residual:
            # Anchors that are never thinned (a stored True) take up even
            # above the residual: the excess is reported, not failed.
            status = "anchor_excess"
        elif capacity <= 0:
            status = "no_acs_capacity"
        elif capacity <= residual:
            status = "saturated"
            if abs(delivered - capacity) > saturated_relative_tolerance * capacity:
                failures.append(
                    f"state {state}: ACS capacity {capacity:.0f} cannot reach the "
                    f"residual {residual:.0f}, so every eligible unit should "
                    f"take up, but delivery is {delivered:.0f}."
                )
        elif abs(delivered - residual) <= max(
            tolerance * residual, step if np.isfinite(step) else 0.0
        ):
            status = "within_tolerance"
        else:
            status = "outside_tolerance"
            failures.append(
                f"state {state}: delivered ACS count {delivered:.0f} misses the "
                f"donor residual {residual:.0f} by {error:+.1%}, beyond "
                f"{tolerance:.0%} and one unit's weight."
            )
        graded.append(
            {
                _STATE: state,
                "status": status,
                "relative_error": error,
                "capacity_shortfall": max(residual - capacity, 0.0),
                "anchor_excess": (
                    max(anchored - residual, 0.0) if np.isfinite(anchored) else None
                ),
                "keep_probability": probability,
            }
        )
    return failures, graded


#: Each binding table the receipt names, with the anchor entry whose keep
#: probabilities it reports and the gate's detail keys.
_BINDING_ENTRIES = (
    ("binding_table", "anchor", ""),
    ("unsubsidized_binding_table", "unsubsidized_anchor", "unsubsidized_"),
)


def _receipt_failures(
    receipt: object,
    acs_units: int,
    details: dict[str, Any],
    *,
    residual_relative_tolerance: float,
    saturated_relative_tolerance: float,
    returns_relative_tolerance: float,
) -> list[str]:
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("issue") != ACS_LOCAL_ACA_TAKE_UP_ISSUE
        or receipt.get("method") != ACS_LOCAL_ACA_TAKE_UP_METHOD
    ):
        details["receipt"] = {"present": False}
        return [
            f"No acs_local_aca_take_up receipt ({ACS_LOCAL_ACA_TAKE_UP_ISSUE}); "
            "the ACS rows' ACA take-up cannot be shown to be assigned."
        ]
    failures: list[str] = []
    if type(receipt.get("seed")) is not int:
        failures.append("receipt: no integer seed.")
    if receipt.get("acs_tax_units") != acs_units:
        failures.append(
            f"receipt: records {receipt.get('acs_tax_units')!r} ACS tax unit(s) "
            f"but the frame has {acs_units}."
        )
    digest = receipt.get("assigned_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        failures.append("receipt: no assignment digest.")
    for key, column in (
        ("take_up", _TAKE_UP),
        ("unsubsidized_take_up", _UNSUB),
        ("plan_ratio", _RATIO),
    ):
        entry = receipt.get(key)
        if not isinstance(entry, Mapping) or entry.get("column") != column:
            failures.append(f"receipt: no {key} entry for {column}.")
        elif entry.get("unfilled_acs_rows") != 0:
            failures.append(
                f"receipt: {column} left {entry.get('unfilled_acs_rows')!r} ACS "
                "row(s) unfilled."
            )
    price = receipt.get("price_response")
    if not isinstance(price, Mapping) or price.get("columns") != list(
        ACS_LOCAL_ACA_PRICE_RESPONSE_COLUMNS
    ):
        failures.append("receipt: no price_response entry.")
    else:
        if price.get("unfilled_acs_rows") != 0:
            failures.append(
                f"receipt: the price-response inputs left "
                f"{price.get('unfilled_acs_rows')!r} ACS row(s) unfilled."
            )
        if price.get("draws_not_reproducing_take_up") != 0:
            failures.append(
                f"receipt: {price.get('draws_not_reproducing_take_up')!r} derived "
                "ACS draw(s) do not reproduce their take-up flag."
            )
    tables = receipt.get("tables")
    bindings = [receipt.get(key) for key, _, _ in _BINDING_ENTRIES]
    if not isinstance(tables, Mapping) or any(name not in tables for name in bindings):
        failures.append("receipt: no table accounting with its binding tables.")
        details["receipt"] = {"present": True, "failures": len(failures)}
        return failures
    for name, entry in tables.items():
        rows = entry.get("states") if isinstance(entry, Mapping) else None
        failures += _residual_failures(
            str(name), rows, residual_relative_tolerance=residual_relative_tolerance
        )
    for (_, anchor_key, prefix), binding in zip(
        _BINDING_ENTRIES, bindings, strict=True
    ):
        binding_entry = tables[binding]
        rows = (
            binding_entry.get("states") if isinstance(binding_entry, Mapping) else None
        )
        keep = _keep_probabilities(receipt, anchor_key)
        binding_failures, graded = _binding_grades(
            rows if isinstance(rows, list) else [],
            keep,
            returns_relative_tolerance=returns_relative_tolerance,
            saturated_relative_tolerance=saturated_relative_tolerance,
        )
        failures += [f"{binding}: {line}" for line in binding_failures]
        details[f"{prefix}binding_table"] = binding
        details[f"{prefix}binding_states"] = graded
        details[f"{prefix}thinned_states"] = sorted(
            state for state, probability in keep.items() if probability < 1.0
        )
    # Kept anchors above a table's residual: reported per table, not failed.
    details["anchor_excess_states"] = {
        str(name): sum(
            1
            for row in entry.get("states") or []
            if isinstance(row, Mapping) and _finite(row.get("anchor_excess")) > 0
        )
        for name, entry in tables.items()
        if isinstance(entry, Mapping)
    }
    details["composition"] = receipt.get("composition")
    details["receipt"] = {"present": True, "failures": len(failures)}
    return failures


def acs_local_aca_take_up_signal_gate(
    frame: Frame,
    *,
    receipt: Mapping[str, Any] | None,
    residual_relative_tolerance: float,
    saturated_relative_tolerance: float,
    acs_local_aca_returns_relative_tolerance: float,
) -> GateResult:
    """Grade the ACS rows' ACA inputs. The lane only reports it.

    Fails when a column of :data:`ACS_LOCAL_ACA_TAKE_UP_COLUMNS` is absent,
    an ACS cell is missing or invalid (a take-up flag that is not boolean, a
    ratio that is not finite and positive, a price-response input outside
    its range), the ACS take-up is constant while some state of the binding
    table has a residual and ACS capacity, or ``receipt`` does not show the
    materialize assignment: no unfilled ACS unit, every derived draw
    reproducing its take-up flag, every table's residual equal to its count
    minus the donor contribution, and in each binding table (the CMS APTC
    recipient count, microcosm#1905, for take-up, and the CMS unsubsidized
    count for unsubsidized take-up) each state's delivered ACS count within
    ``acs_local_aca_returns_relative_tolerance`` of its residual, or of one
    unit's weight, where the ACS capacity exceeds it, and equal to the
    capacity (within ``saturated_relative_tolerance``) where it does not.
    States whose reported anchors the receipt
    thinned to the residual (the keep draw meets it in expectation only),
    states the donor rows already meet, states whose stored anchors alone
    meet the residual, states without ACS capacity, shortfalls, excesses,
    the kept anchors' excess over any table, the people per taker unit and
    the FPL-band mix are reported, not failed.

    The ACS local release records this verdict in its receipt and in its
    diagnostic gate battery entry, and never stops on it (microcosm#1720).
    The three tolerances are that entry's in ``us/checks.json``, their only
    source (microcosm#1585 item 11); ``residual_relative_tolerance`` bounds a
    receipt residual's difference from its count minus the donor
    contribution, relative to the count.
    """

    failures: list[str] = []
    details: dict[str, Any] = {
        "columns": list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS),
        "relative_tolerance": acs_local_aca_returns_relative_tolerance,
    }
    try:
        _, acs_units = _acs_masks(frame)
    except ValueError as exc:
        return GateResult(
            name=ACS_LOCAL_ACA_TAKE_UP_GATE_NAME,
            passed=False,
            failures=(str(exc),),
            details=details,
        )
    tax_unit = frame.table("tax_unit")
    tag = spine_column("tax_unit")
    if set(tax_unit[tag].unique()) - {ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE}:
        failures.append("ACA take-up origin tags contain an unsupported spine.")
    absent = [
        column for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS if column not in tax_unit
    ]
    if absent:
        failures.append(
            f"Missing tax-unit column(s) {absent}; the engine default is "
            "universal take-up at the benchmark plan."
        )
    else:
        acs: dict[str, int] = {}
        for column in ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
            _, present, invalid = _cells(tax_unit[column], column)
            label = _CELL_LABELS[column]
            acs[f"missing_{label}_rows"] = int((acs_units & ~present).sum())
            acs[f"invalid_{label}_rows"] = int((acs_units & invalid).sum())
        flags, flag_present, flag_invalid = _boolean_cells(tax_unit[_TAKE_UP])
        details["acs"] = {
            **acs,
            "unique_take_up_values": int(
                np.unique(flags[acs_units & flag_present & ~flag_invalid]).size
            ),
        }
        for key, count in acs.items():
            if count:
                failures.append(
                    f"{ACS_2024_1YR_SPINE}: {count} {key.replace('_', ' ')}."
                )
    failures += _receipt_failures(
        receipt,
        int(acs_units.sum()),
        details,
        residual_relative_tolerance=residual_relative_tolerance,
        saturated_relative_tolerance=saturated_relative_tolerance,
        returns_relative_tolerance=acs_local_aca_returns_relative_tolerance,
    )
    open_states = [
        row
        for row in details.get("binding_states", [])
        if row["status"] in {"saturated", "within_tolerance", "outside_tolerance"}
    ]
    if open_states and details.get("acs", {}).get("unique_take_up_values", 2) < 2:
        failures.append(
            f"{ACS_2024_1YR_SPINE}: ACA take-up is constant although "
            f"{len(open_states)} state(s) have a residual the ACS rows can fill."
        )
    return GateResult(
        name=ACS_LOCAL_ACA_TAKE_UP_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details=_json_ready(details),
    )
