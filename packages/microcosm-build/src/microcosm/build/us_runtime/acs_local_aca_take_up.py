"""ACA take-up and plan ratio for the ACS tax units of the ACS local lane.

The ACS transfer leaves both ACA inputs to the runtime, and the local lane
ran no ACA stage, so every ACS tax unit reached the engine pass with
``takes_up_aca_if_eligible`` and ``selected_marketplace_plan_benchmark_ratio``
missing, and the reviewed-null fill gave them the engine defaults, ``True``
and ``1.0`` (microcosm#1720). Every eligible ACS unit then received the full
premium tax credit. In the county proof of concept of 17 November 2026 the
pooled file started at 1.85 times the state SOI return count and 1.42 times
the amount, and the release solve removed the excess through the weights of
eligible ACS units instead of choosing takers among them (the microcosm#170
mechanism).

This stage assigns both inputs on ACS tax units with the donor's own method,
the fiscal lane's ``aca_marketplace_inputs`` manifest stage, against what
the donor rows leave of the stage's state counts. It fills only missing ACS
cells; donor values and any stored ACS value are kept.

- **Engine pre-pass.** Like the fiscal lane, the stage reads, for each tax
  unit, the weight of its people eligible for the credit, the credit before
  the filing gate (``aca_ptc_before_filing_gate``, which does not read the
  take-up flag), the benchmark (SLCSP) premium, the reported premium and
  the ACA MAGI as a fraction of the poverty line (``aca_magi_fraction``),
  which places the unit in a CMS FPL band: the fiscal lane's ACA tax-unit
  table. The caller supplies it as a callable over a view of whole
  households (the builder owns the simulations and their household
  batching). The stage calls it on the donor households first, with their
  stored flags, then on the ACS households, where a missing take-up cell
  reads ``True`` and a missing ratio ``1.0``, the engine defaults the
  reviewed fill gave them. The pass runs after the SSI and Medicaid
  assignment: Medicaid eligibility bars the credit
  (``gov.aca.ineligible_coverage``) and reads SSI receipt.
- **Residual targets.** The donor H5's flags were drawn against the full
  state counts, and pool assembly then scaled every donor weight by
  ``1 - acs_share``. Each ACS target is the residual: the state count minus
  the donor rows' contribution, floored at zero. The contribution is summed
  as the stage sums the ACS rows: on the weight column of the operation that
  reads the table (eligible people for the CMS counts), over the units that
  operation's variable and domain select, at this frame's pre-calibration
  weights. Where the ACS capacity is below a residual the shortfall is
  recorded; where the donor rows alone exceed a count the excess is
  recorded.
- **The stage** runs on the ACS tax units against the residual tables,
  through :func:`~microcosm.build.source_runtime.run_source_stage` with the
  fiscal lane's ACA handlers (microcosm#1905, decision d3800). Each unit's
  draw is divided by the propensity of its state and CMS 2024 OEP FPL band,
  computed against the CMS residual after the kept anchors, so the takers
  follow the state's FPL-band mix; then a draw at the CMS residual rate and
  a calibration to the CMS APTC recipient residual, which binds. The ratio
  is (premium + credit) / SLCSP for takers, clipped to 0.5-1.5, and 1.0
  otherwise; without a bronze table the stage stops after the clip, as the
  fiscal lane does. The donor stage's unsubsidized take-up and Option E1
  price-response steps (policyengine-us 2.180.7, microcosm#1985) run on the
  donor only: this stage skips them, and ACS tax units keep those columns
  as registered fills.
- **Anchor.** The anchor is the manifest stage's own column,
  ``reported_has_subsidized_marketplace_health_coverage_at_interview``,
  which staging writes on the ACS persons from the PUMS item that separates
  subsidized Marketplace coverage (``HIMRKS``). The fiscal lane reads it as
  False where the column is absent, because observed Marketplace coverage
  is broader than subsidized coverage (``_aca_source_person_table``), and
  so does this stage. Kept anchors take up (the stage's
  ``preserve_true_anchors``). A stored ACS take-up cell (staging writes
  none) is kept: a stored ``True`` is an anchor that is never thinned, and
  a unit stored ``False`` stays out of the stage.
- **Thinning.** Where a state's anchors weigh more than its residual in the
  binding table, each reported anchor there stays anchored with probability
  (residual - stored-True mass) / anchored mass, on its own keyed draw: the
  Medicaid stage's rule for its ``HINS4`` anchors, in the shared
  :func:`~microcosm.build.anchor_thinning.thin_anchors_to_residuals`. The
  mass is counted as the binding operation counts it, over its domain,
  where the credit is positive. A unit not kept is an ordinary non-anchor,
  which the calibration can still select where the kept anchors fall short
  of the residual. The draw meets the residual in expectation, so a thinned
  state's delivery is reported, not graded against the tolerance. The
  receipt records each state's anchored mass, keep probability and thinned
  rows, and the kept anchors' excess over every table's residual.
- **Draws** come from seeded blake2b uniforms on the donor stage's stream
  (``aca:takes_up_aca_if_eligible``), keyed on
  ``acs_2024_1yr:SERIALNO:<lowest SPORDER of the unit>``, so a unit's draw
  depends only on the build seed and its own record. They fill the stage's
  base draw column, which the stage divides by the FPL-band propensity into
  its fill draw. The anchor keep draw has a stream of its own.

The receipt records, per table and state, the count, the donor rows'
contribution, the residual, the ACS capacity and delivery, the pooled total
and any shortfall or excess; the people per taker unit of each set of rows
(microcosm#168); the ACS rows' FPL-band mix against the CMS 2024 OEP shares
in the fiscal lane's diagnostics form (microcosm#232); and a digest of the
ACS assignment. :func:`acs_local_aca_take_up_signal_gate` grades the flags
and the receipt. The lane reports that verdict and never stops on it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.anchor_thinning import thin_anchors_to_residuals
from microcosm.build.gates import GateResult
from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_ACA_PLAN_RATIO_COLUMN",
    "ACS_LOCAL_ACA_RETURNS_RELATIVE_TOLERANCE",
    "ACS_LOCAL_ACA_STAGE",
    "ACS_LOCAL_ACA_TAKE_UP_COLUMN",
    "ACS_LOCAL_ACA_TAKE_UP_COLUMNS",
    "ACS_LOCAL_ACA_TAKE_UP_GATE_NAME",
    "ACS_LOCAL_ACA_TAKE_UP_ISSUE",
    "ACS_LOCAL_ACA_TAKE_UP_METHOD",
    "AcaTaxUnitTable",
    "acs_local_aca_take_up_assignment",
    "acs_local_aca_take_up_signal_gate",
    "with_acs_local_aca_take_up",
    "with_recorded_acs_local_aca_take_up",
]

ACS_LOCAL_ACA_TAKE_UP_ISSUE = "microcosm#1720"
ACS_LOCAL_ACA_TAKE_UP_GATE_NAME = "acs_local_aca_take_up_signal"
ACS_LOCAL_ACA_TAKE_UP_METHOD = (
    "donor_aca_marketplace_stage_on_acs_tax_units_at_donor_residual_targets"
)
#: The fiscal lane's ACA manifest stage, run here on the ACS tax units.
ACS_LOCAL_ACA_STAGE = "aca_marketplace_inputs"
ACS_LOCAL_ACA_TAKE_UP_COLUMN = "takes_up_aca_if_eligible"
ACS_LOCAL_ACA_PLAN_RATIO_COLUMN = "selected_marketplace_plan_benchmark_ratio"
#: The tax-unit inputs this stage owns on ACS rows: the manifest stage's
#: declared outputs, in its order.
ACS_LOCAL_ACA_TAKE_UP_COLUMNS: tuple[str, ...] = (
    ACS_LOCAL_ACA_TAKE_UP_COLUMN,
    ACS_LOCAL_ACA_PLAN_RATIO_COLUMN,
)
#: Grading only: where the ACS capacity exceeds a state's residual in the
#: binding table, the delivered ACS count should be within this share of the
#: residual (or within one unit's weight, the greedy fill's step). The lane
#: reports the verdict and never stops on it.
ACS_LOCAL_ACA_RETURNS_RELATIVE_TOLERANCE = 0.02

_TAKE_UP = ACS_LOCAL_ACA_TAKE_UP_COLUMN
_RATIO = ACS_LOCAL_ACA_PLAN_RATIO_COLUMN
#: The engine defaults a missing cell reads in the ACS pre-pass view.
_TAKE_UP_DEFAULT = True
_RATIO_DEFAULT = 1.0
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
    "each state count minus the donor rows' contribution (stored flag and "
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
#: The anchor keep draw's own blake2b stream, apart from the take-up draw.
_ANCHOR_KEEP_STREAM = "acs_local_aca_subsidized_anchor_keep"
_THINNING_RULE = (
    "where a state's counted stored-True and reported anchor mass in the "
    "binding table exceeds its residual, each reported anchor there stays "
    "anchored with probability (residual - stored-True mass) / reported "
    "anchor mass, on a keyed draw: the Medicaid stage's HINS4 rule "
    "(microcosm.build.anchor_thinning). A unit not kept is an ordinary "
    "non-anchor, which the stage can still select"
)
#: The ACA MAGI as a fraction of the poverty line, which the stage's fill
#: draw reads for each unit's CMS FPL band (microcosm#1905). The engine may
#: leave it non-finite; such a unit's band is unknown, with neutral
#: propensity, as on the donor.
_MAGI_FRACTION = "aca_magi_fraction"
#: The columns of the fiscal lane's ACA tax-unit table the stage reads.
_ENGINE_TABLE_COLUMNS = (
    _ID,
    _STATE,
    "tax_unit_weight",
    "household_weight",
    "is_aca_ptc_eligible",
    "health_insurance_premiums_without_medicare_part_b",
    "assigned_aca_ptc",
    "weighted_assigned_aca_ptc",
    "slcsp",
    "aca_take_up_rate",
    _MAGI_FRACTION,
)
_ELIGIBLE = "is_aca_ptc_eligible"
_CREDIT = "assigned_aca_ptc"
_HOUSEHOLD_WEIGHT = "household_weight"
_PEOPLE_WEIGHT = "tax_unit_weight"
#: The operations this stage knows how to run on the ACS rows and account
#: for. Any other kind in the manifest stage is refused, so a change to the
#: donor's stage is reviewed here before it reaches ACS rows.
_PREPARE_FILL_DRAWS = "prepare_aca_fpl_fill_draws"
_KNOWN_OPERATIONS = frozenset(
    {
        "aggregate_person_to_tax_unit",
        _PREPARE_FILL_DRAWS,
        "assign_binary_from_rate",
        "calibrate_binary_assignment",
        "compute_ratio",
        "support_clip",
    }
)
#: The donor stage's outputs that stay on the donor (microcosm#1985): from
#: policyengine-us 2.180.7 the stage also draws unsubsidized Marketplace
#: take-up and derives the four Option E1 price-response inputs. ACS tax
#: units keep these columns as registered fills (the
#: takes_up_unsubsidized_aca_marketplace, aca_take_up_draw and three
#: aca_take_up_reference_* entries of acs_local_reviewed_fill_consumers.yaml),
#: so this stage skips the steps that write them: the derivation, and the
#: assignment and calibration of the unsubsidized flag. The skipped steps
#: must be exactly :data:`_DONOR_ONLY_STEPS`; the kept steps are checked as
#: :func:`_stage_plan` lists (it does not check which column their one anchor
#: names).
_DONOR_ONLY_OUTPUTS = (
    "takes_up_unsubsidized_aca_marketplace",
    "aca_take_up_draw",
    "aca_take_up_reference_probability",
    "aca_take_up_reference_net_premium_share",
    "aca_take_up_reference_coshare",
)
_DONOR_ONLY_OPERATIONS = frozenset({"derive_aca_price_response_inputs"})
_UNSUBSIDIZED = "takes_up_unsubsidized_aca_marketplace"
_UNSUBSIDIZED_ANCHOR = (
    "reported_has_unsubsidized_marketplace_health_coverage_at_interview"
)
#: Stand-ins in :data:`_DONOR_ONLY_STEPS` for what the kept steps name: the
#: base draw, the fill draw and the one reported anchor.
_BASE_DRAW, _FILL_DRAW, _KEPT_ANCHOR = "<base draw>", "<fill draw>", "<kept anchor>"
#: The kept step that every skipped step follows directly: the take-up flag's
#: calibration.
_DONOR_ONLY_AFTER = ("calibrate_binary_assignment", _TAKE_UP)
#: The skipped steps, in manifest order, as (kind, column written, the string
#: parameters that name a draw, an anchor or a take-up flag): the unsubsidized
#: flag's assignment and calibration on its reported anchor and the base draw,
#: then the Option E1 derivation, which reads both flags, both anchors and both
#: draws. A missing, extra, moved or reordered donor-only step, or one that
#: names another draw, anchor or flag, is refused (microcosm#1985).
_DONOR_ONLY_STEPS = (
    (
        "assign_binary_from_rate",
        _UNSUBSIDIZED,
        (("draw", _BASE_DRAW), ("reported_true_anchor", _UNSUBSIDIZED_ANCHOR)),
    ),
    (
        "calibrate_binary_assignment",
        _UNSUBSIDIZED,
        (("draw", _BASE_DRAW), ("preserve_true_anchor", _UNSUBSIDIZED_ANCHOR)),
    ),
    (
        "derive_aca_price_response_inputs",
        "",
        (
            ("takes_up_subsidized", _TAKE_UP),
            ("takes_up_unsubsidized", _UNSUBSIDIZED),
            ("subsidized_anchor", _KEPT_ANCHOR),
            ("unsubsidized_anchor", _UNSUBSIDIZED_ANCHOR),
            ("base_draw", _BASE_DRAW),
            ("fill_draw", _FILL_DRAW),
        ),
    ),
)
#: Parameter-name parts that mark a skipped step's draw, anchor or flag.
_STEP_READ_MARKS = ("draw", "anchor", "takes_up")
#: The anchor parameters of an assignment or calibration step.
_ANCHOR_PARAMETERS = ("reported_true_anchor", "preserve_true_anchor")
#: A receipt's residual must be its count minus the donor contribution; the
#: two are written from the same floats, so only a changed formula differs.
_RESIDUAL_RELATIVE_TOLERANCE = 1e-9
#: A saturated state assigns every unit in the domain: delivery equals
#: capacity up to floating-point summation order.
_SATURATED_RELATIVE_TOLERANCE = 1e-6
_STATE_NUMBERS = ("target", "donor", "residual", "acs_capacity", "acs_delivered")

#: The fiscal lane's ACA tax-unit table over a view of whole households,
#: given the target tables its take-up rate and person weights read.
AcaTaxUnitTable = Callable[[Frame, Mapping[str, pd.DataFrame]], pd.DataFrame]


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
    it (the base draw over the FPL-band propensity). ``stage`` is the
    manifest stage without its donor-only steps; ``donor_only`` lists those
    steps as ``(index, kind, output)`` in the manifest stage.
    """

    stage: Any
    roles: Mapping[str, _TableRole]
    base_draw: str
    fill_draw: str
    draw_stream: str
    aggregates: tuple[str, ...]
    anchor: str
    late_tables: frozenset[str]
    donor_only: tuple[tuple[int, str, str], ...] = ()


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

    The donor-only steps (:data:`_DONOR_ONLY_OUTPUTS`, microcosm#1985) are
    left out of the returned stage, and so are their anchors from the person
    aggregation, so the ACS person table never reads the unsubsidized anchor.

    Raises:
        ValueError: If the stage is not the shape this stage runs on ACS
            rows: its outputs are :data:`ACS_LOCAL_ACA_TAKE_UP_COLUMNS` and
            the donor-only outputs; only :data:`_KNOWN_OPERATIONS` once the
            donor-only steps are skipped; one preparation of a fill draw
            from a base draw on ``aca_magi_fraction``, reading only tables a
            calibration counts; every draw one of those two; one reported
            anchor; the take-up flag's draw stream; and its person
            aggregates. Or if the skipped steps are not exactly
            :data:`_DONOR_ONLY_STEPS`, each directly after
            :data:`_DONOR_ONLY_AFTER`. The anchor check counts anchors; it
            does not check which column the one anchor names.
    """

    from microcosm.build.us_runtime import (  # local: package init owns the manifest
        US_SOURCE_MANIFEST,
    )

    stage = US_SOURCE_MANIFEST.stage_map()[ACS_LOCAL_ACA_STAGE]
    acs_outputs = tuple(
        name for name in stage.outputs if name not in _DONOR_ONLY_OUTPUTS
    )
    donor_outputs = [name for name in stage.outputs if name in _DONOR_ONLY_OUTPUTS]
    donor_outputs_changed = sorted(donor_outputs) != sorted(_DONOR_ONLY_OUTPUTS)
    if acs_outputs != ACS_LOCAL_ACA_TAKE_UP_COLUMNS or donor_outputs_changed:
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage declares outputs "
            f"{list(stage.outputs)}, not {list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS)} "
            f"and the donor-only {list(_DONOR_ONLY_OUTPUTS)}; review this stage."
        )

    def is_donor_only(operation: Any) -> bool:
        params = operation.parameters
        if operation.kind in _DONOR_ONLY_OPERATIONS:
            return True
        if operation.kind == "assign_binary_from_rate":
            return params.get("output") in _DONOR_ONLY_OUTPUTS
        if operation.kind == "calibrate_binary_assignment":
            return params.get("variable") in _DONOR_ONLY_OUTPUTS
        return False

    def written(operation: Any) -> str:
        params = operation.parameters
        return str(params.get("output") or params.get("variable") or "")

    skipped = [
        (index, operation)
        for index, operation in enumerate(stage.operations)
        if is_donor_only(operation)
    ]
    kept_operations = [
        operation for operation in stage.operations if not is_donor_only(operation)
    ]
    unknown = sorted(
        {operation.kind for operation in kept_operations} - _KNOWN_OPERATIONS
    )
    if unknown:
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage has operation(s) {unknown} that "
            "this stage does not run on ACS rows; review this stage."
        )

    def named_anchors(operations: list[Any]) -> set[str]:
        return {
            str(operation.parameters[key])
            for operation in operations
            for key in (*_ANCHOR_PARAMETERS, "anchor_column")
            if operation.parameters.get(key) is not None
        }

    # The skipped steps' anchors (the unsubsidized one) leave the person
    # aggregation too: no ACS writer stages them, and the person table below
    # would otherwise fill one from the deprecated coverage alias.
    skipped_anchors = named_anchors([operation for _, operation in skipped])
    dropped = skipped_anchors - named_anchors(kept_operations)
    roles: dict[str, _TableRole] = {}
    draws: set[str] = set()
    prepared: list[Mapping[str, Any]] = []
    aggregates: tuple[str, ...] = ()
    anchors: set[str] = set()
    stream = ""
    late: set[str] = set()
    clipped = False
    kept: list[Any] = []
    for operation in kept_operations:
        params = operation.parameters
        if "draw" in params:
            draws.add(str(params["draw"]))
        if operation.kind == "aggregate_person_to_tax_unit":
            aggregates = tuple(
                str(name) for name in params["aggregates"] if str(name) not in dropped
            )
            if dropped:
                operation = replace(
                    operation, parameters={**params, "aggregates": list(aggregates)}
                )
        elif operation.kind == _PREPARE_FILL_DRAWS:
            prepared.append(params)
            if params.get("anchor_column") is not None:
                anchors.add(str(params["anchor_column"]))
        elif operation.kind == "assign_binary_from_rate":
            anchors.add(str(params["reported_true_anchor"]))
            # The handlers' own stream when the base draw column is absent.
            stream = f"aca:{params['output']}"
        elif operation.kind == "support_clip":
            clipped = True
        elif operation.kind == "calibrate_binary_assignment":
            if params.get("preserve_true_anchor") is not None:
                anchors.add(str(params["preserve_true_anchor"]))
            for name in params["targets"]:
                roles.setdefault(
                    str(name),
                    _TableRole(
                        operation=operation.kind,
                        variable=str(params["variable"]),
                        weight=str(params["weight"]),
                        domain=params.get("domain"),
                    ),
                )
                if clipped:
                    late.add(str(name))
        kept.append(operation)
    preparation = prepared[0] if len(prepared) == 1 else {}
    fill = str(preparation.get("output") or "")
    base = str(preparation.get("base_draw") or "")
    # The preparation's tables must be counted too: their residuals are what
    # it reads on the ACS rows.
    uncounted = {str(name) for name in preparation.get("targets") or ()} - set(roles)
    if (
        not fill
        or not base
        or preparation.get("fpl_column") != _MAGI_FRACTION
        or uncounted
        or not draws <= {fill, base}
        or len(anchors) != 1
        # The last kept assignment's stream must be the take-up flag's: on
        # the donor's full stage the last one is the unsubsidized flag's.
        or stream != f"aca:{_TAKE_UP}"
        or not aggregates
    ):
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage no longer prepares one fill draw "
            f"from one base draw on {_MAGI_FRACTION}, reads only those draws, "
            "and keeps one reported anchor, the take-up flag's draw stream and "
            "its person aggregates; review this stage."
        )

    anchor = next(iter(anchors))
    stand_ins = {_BASE_DRAW: base, _FILL_DRAW: fill, _KEPT_ANCHOR: anchor}

    def step(index: int, operation: Any) -> tuple[Any, ...]:
        before = [
            kept_operation
            for kept_operation in stage.operations[:index]
            if not is_donor_only(kept_operation)
        ]
        follows = (str(before[-1].kind), written(before[-1])) if before else ()
        reads = {
            str(key): value
            for key, value in operation.parameters.items()
            if isinstance(value, str)
            and any(mark in str(key) for mark in _STEP_READ_MARKS)
        }
        return str(operation.kind), written(operation), follows, reads

    observed_steps = [step(index, operation) for index, operation in skipped]
    expected_steps = [
        (
            kind,
            column,
            _DONOR_ONLY_AFTER,
            {key: stand_ins.get(value, value) for key, value in reads},
        )
        for kind, column, reads in _DONOR_ONLY_STEPS
    ]
    if observed_steps != expected_steps:
        raise ValueError(
            f"The {ACS_LOCAL_ACA_STAGE} stage's donor-only steps are "
            f"{observed_steps}, not {expected_steps} (kind, column written, "
            "the kept step each follows, the draws, anchors and flags each "
            "names); review this stage."
        )
    return _StagePlan(
        stage=replace(
            stage,
            operations=tuple(kept),
            outputs=ACS_LOCAL_ACA_TAKE_UP_COLUMNS,
            nonnegative_outputs=tuple(
                name
                for name in stage.nonnegative_outputs
                if name in ACS_LOCAL_ACA_TAKE_UP_COLUMNS
            ),
        ),
        roles=roles,
        base_draw=base,
        fill_draw=fill,
        draw_stream=stream,
        aggregates=aggregates,
        anchor=anchor,
        late_tables=frozenset(late),
        donor_only=tuple(
            (index, str(operation.kind), written(operation))
            for index, operation in skipped
        ),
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


def _engine_table(
    function: AcaTaxUnitTable,
    view: Frame,
    tables: Mapping[str, pd.DataFrame],
    *,
    label: str,
) -> pd.DataFrame:
    """The callable's table, one row per view tax unit, in the view's order."""

    raw = function(view, tables)
    missing = [column for column in _ENGINE_TABLE_COLUMNS if column not in raw]
    if missing:
        raise ValueError(
            f"The {label} ACA engine pre-pass table lacks column(s) {missing}."
        )
    ids = view.table("tax_unit")[_ID].to_numpy()
    table = raw.loc[:, list(_ENGINE_TABLE_COLUMNS)].set_index(_ID)
    if not table.index.is_unique or len(table) != len(ids):
        raise ValueError(
            f"The {label} ACA engine pre-pass returned {len(table)} rows for "
            f"{len(ids)} tax units, or repeated a tax unit."
        )
    table = table.reindex(ids)
    # A non-finite MAGI fraction is an unknown FPL band, as on the donor.
    numbers = table.drop(columns=[_STATE, _ELIGIBLE, _MAGI_FRACTION]).to_numpy(
        dtype=np.float64
    )
    if table[_STATE].isna().any() or not np.isfinite(numbers).all():
        raise ValueError(
            f"The {label} ACA engine pre-pass does not cover every tax unit with "
            "a state and finite values."
        )
    table = table.reset_index()
    table[_STATE] = table[_STATE].astype(str).str.zfill(2)
    table[_ELIGIBLE] = table[_ELIGIBLE].fillna(False).astype(bool)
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


def _with_stored(
    table: pd.DataFrame, take_up: np.ndarray, ratio: np.ndarray
) -> pd.DataFrame:
    result = table.copy()
    result[_TAKE_UP] = np.asarray(take_up, dtype=bool)
    result[_RATIO] = np.asarray(ratio, dtype=np.float64)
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


def _with_tax_unit(frame: Frame, tax_unit: pd.DataFrame) -> Frame:
    return Frame(
        {
            entity: tax_unit if entity == "tax_unit" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _filled_flags(
    values: pd.Series, missing: np.ndarray, assigned: np.ndarray
) -> pd.Series:
    if not missing.any():
        return values
    filled = values.astype(object)
    filled.loc[missing] = assigned[missing]
    return filled.astype(bool) if filled.notna().all() else filled


def _filled_ratios(
    values: pd.Series, missing: np.ndarray, assigned: np.ndarray
) -> pd.Series:
    if not missing.any():
        return values
    filled = pd.to_numeric(values, errors="coerce").astype(np.float64)
    filled.loc[missing] = assigned[missing]
    return filled


def _assignment_sha256(
    tax_unit_ids: np.ndarray, take_up: np.ndarray, ratio: np.ndarray
) -> str:
    """Digest of the ACS tax units' two inputs, to prove two passes agree."""

    table = pd.DataFrame(
        {
            _ID: np.asarray(tax_unit_ids),
            _TAKE_UP: np.asarray(take_up, dtype=bool),
            _RATIO: np.asarray(ratio, dtype=np.float64),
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


def _binding_table(plan: _StagePlan, tables: Mapping[str, pd.DataFrame]) -> str:
    """The count table whose residuals the stage's take-up calibration meets.

    The first given table of the calibration's list, as its handler picks
    one (``_first_available_target_table``).
    """

    first = [
        name
        for name, role in plan.roles.items()
        if role.operation == "calibrate_binary_assignment"
        and role.variable == _TAKE_UP
        and name in tables
    ]
    if not first:
        raise ValueError(
            f"No target table the {ACS_LOCAL_ACA_STAGE} stage's take-up "
            "calibration reads was given."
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
    """Fill missing ACS-row ACA take-up and plan ratio; keep every other cell.

    Args:
        frame: The local lane's multispine US frame, after the SSI and
            Medicaid take-up stage. Its person and tax-unit tables must carry
            complete origin tags, its tax-unit table both ACA columns, its
            person table ``SPORDER`` and observed Marketplace coverage, and
            its household table ``SERIALNO`` and ``state_fips``. ACS persons
            must fill whole households.
        seed: The build seed for the draws.
        target_tables: The fiscal lane's ACA state tables
            (``state_fips``, ``target``) by name, as the ACS local release
            reads them from its compiled registry.
        aca_tax_units: Returns the fiscal lane's ACA tax-unit table for
            every tax unit of the view it is given, with the target tables
            its rate and person weights read: first the donor households
            (their stored flags, the full tables), then the ACS households
            (missing cells read ``True`` and ``1.0``, the residual tables).
        period: The year the stage runs for.

    Returns:
        The frame with filled ACS cells and a JSON-ready receipt, including
        each table's and state's donor contribution, residual, delivery,
        shortfall and excess, and a digest of the ACS assignment.

    Raises:
        ValueError: If the frame is not US-schema, origin tags or a required
            column are missing, an ACS household holds a non-ACS person, an
            ACS row lacks what its draw key reads, the targets are malformed,
            or the callable returns a table that does not cover the view.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS local ACA take-up requires the US schema.")
    plan = _stage_plan()
    tables = _checked_tables(target_tables, plan)
    person = frame.table("person")
    tax_unit = frame.table("tax_unit")
    household = frame.table("household")
    absent = [
        f"tax_unit.{column}" for column in (_TAKE_UP, _RATIO) if column not in tax_unit
    ]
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
            "take-up column would reach the engine as universal take-up."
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

    stored_flags, flag_present, flag_invalid = _boolean_cells(tax_unit[_TAKE_UP])
    stored_ratio, ratio_present, ratio_invalid = _ratio_cells(tax_unit[_RATIO])
    if (flag_invalid & acs_units).any() or (ratio_invalid & acs_units).any():
        raise ValueError(
            "Stored ACS ACA cells must be a boolean take-up flag and a finite "
            f"positive ratio; {int((flag_invalid & acs_units).sum())} flag and "
            f"{int((ratio_invalid & acs_units).sum())} ratio cell(s) are not."
        )

    # The donor rows' contribution sets each ACS residual target. A donor
    # cell the release did not store reads its engine default, as the
    # engine pass would read it; the receipt counts such cells.
    donor_units = ~acs_units
    donor_counts = {
        "tax_units": int(donor_units.sum()),
        "missing_take_up_cells": int((donor_units & ~flag_present).sum()),
        "invalid_take_up_cells": int((donor_units & flag_invalid).sum()),
        "missing_ratio_cells": int((donor_units & ~ratio_present).sum()),
        "invalid_ratio_cells": int((donor_units & ratio_invalid).sum()),
    }
    sums: dict[str, dict[str, dict[str, float]]] = {
        kind: {name: {} for name in tables}
        for kind in ("donor", "capacity", "delivered", "max_unit", "anchored")
    }
    donor_takers = (0.0, 0.0)
    if donor_units.any():
        view = frame.select(~acs_persons)
        engine = _engine_table(aca_tax_units, view, tables, label="donor")
        del view
        donor_ids = engine[_ID].to_numpy()
        position = pd.Series(np.arange(len(unit_ids)), index=unit_ids)
        at = position.reindex(donor_ids).to_numpy()
        donor_flags = np.where(
            flag_present[at] & ~flag_invalid[at], stored_flags[at], _TAKE_UP_DEFAULT
        )
        donor_ratio = np.where(
            ratio_present[at] & ~ratio_invalid[at], stored_ratio[at], _RATIO_DEFAULT
        )
        evaluated = _with_stored(engine, donor_flags, donor_ratio)
        donor_counts["eligible_tax_units"] = int(
            (evaluated[_ELIGIBLE] & (evaluated[_CREDIT] > 0)).sum()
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

    # Engine pre-pass over the ACS households only. ``select`` copied every
    # table, so the view is this stage's own: its missing cells read the
    # engine defaults, as the reviewed fill gave them before this stage.
    view = frame.select(acs_persons)
    view_units = view.table("tax_unit")
    at = pd.Series(np.arange(len(unit_ids)), index=unit_ids).reindex(
        view_units[_ID].to_numpy()
    )
    at = at.to_numpy()
    view_units[_TAKE_UP] = np.where(
        flag_present[at], stored_flags[at], _TAKE_UP_DEFAULT
    )
    view_units[_RATIO] = np.where(ratio_present[at], stored_ratio[at], _RATIO_DEFAULT)
    engine = _engine_table(aca_tax_units, view, residual_tables, label="ACS")
    del view, view_units
    engine = engine.set_index(_ID).reindex(acs_ids).reset_index()
    acs_flag_present = flag_present[acs_units]
    acs_stored = stored_flags[acs_units]
    acs_ratio_present = ratio_present[acs_units]
    acs_stored_ratio = stored_ratio[acs_units]
    staged = ~acs_flag_present | acs_stored
    # The manifest stage's own anchor column, where staging writes it on the
    # ACS persons; absent, it reads False, as the fiscal lane's person table
    # does. A unit is anchored where a member reports it or its stored cell
    # is True; a unit stored False stays out of the stage.
    units_of = person.loc[acs_persons, _PERSON_TAX_UNIT]
    reported = (
        person.loc[acs_persons, plan.anchor].fillna(False).astype(bool).to_numpy()
        if plan.anchor in person
        else np.zeros(len(units_of), dtype=bool)
    )
    reported_units = np.isin(acs_ids, units_of.to_numpy()[reported])
    stored_true = acs_flag_present & acs_stored
    reported_anchor = ~acs_flag_present & reported_units
    # Reported anchors above a state's residual in the binding table are
    # thinned to it: the Medicaid stage's HINS4 rule, on this stage's own
    # keep stream. A stored True is never thinned.
    binding = _binding_table(plan, tables)
    binding_role = plan.roles[binding]
    binding_residuals = residual_tables[binding]
    thinning = thin_anchors_to_residuals(
        groups=engine[_STATE].to_numpy(),
        weights=pd.to_numeric(engine[binding_role.weight], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64),
        counted=_domain(engine, binding_role, label=f"ACS {binding}"),
        fixed=stored_true,
        anchors=reported_anchor,
        residuals=dict(
            zip(
                binding_residuals[_STATE],
                binding_residuals["target"].to_numpy(dtype=np.float64),
                strict=True,
            )
        ),
        keys=keys,
        seed=int(seed),
        stream=_ANCHOR_KEEP_STREAM,
    )
    thinned = reported_anchor & ~thinning.kept
    anchored = stored_true | thinning.kept

    stage_units = engine.loc[staged, list(_ENGINE_TABLE_COLUMNS)].reset_index(drop=True)
    # The keyed draws fill the base draw column; the stage's preparation
    # divides it by each unit's FPL-band propensity into the fill draw.
    stage_units[plan.base_draw] = stable_identity_uniforms(
        keys[staged], seed=int(seed), salt=plan.draw_stream
    )
    # The stage's person table: each ACS person's tax unit, its observed
    # Marketplace coverage (the fiscal lane falls back on the deprecated
    # alias, as here) and the anchor. Built column by column, so the ACS
    # person rows are never copied whole.
    coverage: dict[str, np.ndarray] = {}
    lacking: list[str] = []
    for column in plan.aggregates:
        if column == plan.anchor:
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
    anchored_ids = set(acs_ids[anchored])
    person_table = pd.DataFrame(
        {
            _ID: units_of.to_numpy(),
            **coverage,
            plan.anchor: units_of.isin(anchored_ids).to_numpy(),
        }
    )
    del units_of, coverage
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
            **residual_tables,
        },
        # The fiscal lane's ACA handlers: the FPL fill-draw preparation and
        # the required draws (microcosm#1905).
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
    take_up = np.where(acs_flag_present, acs_stored, False)
    ratio = np.where(acs_ratio_present, acs_stored_ratio, _RATIO_DEFAULT)
    staged_take_up = aligned[_TAKE_UP].astype(bool).to_numpy()
    staged_ratio = aligned[_RATIO].astype(np.float64).to_numpy()
    take_up[staged] = np.where(
        acs_flag_present[staged], take_up[staged], staged_take_up
    )
    ratio[staged] = np.where(acs_ratio_present[staged], ratio[staged], staged_ratio)
    del output, aligned

    evaluated = _with_stored(engine, take_up, ratio)
    for name in tables:
        role = plan.roles[name]
        chosen = _selected(evaluated, role, label=f"ACS {name}")
        domain = _domain(evaluated, role, label=f"ACS {name}") & staged
        sums["delivered"][name] = _state_sums(evaluated, chosen, role.weight)
        sums["capacity"][name] = _state_sums(evaluated, domain, role.weight)
        sums["max_unit"][name] = _state_max(evaluated, domain, role.weight)
        if role.variable == _TAKE_UP:
            sums["anchored"][name] = _state_sums(
                evaluated, domain & anchored, role.weight
            )
    acs_takers = _taker_weights(evaluated)
    # The fiscal lane's diagnostics over the ACS rows, against the binding
    # residuals: the takers' CMS FPL-band mix (microcosm#232). Its CMS counts
    # are national; its shares are what compare.
    from microcosm.build.us_runtime.aca_take_up import us_aca_take_up_diagnostics

    fpl_diagnostics = us_aca_take_up_diagnostics(
        evaluated.assign(**{plan.anchor: anchored}),
        state_targets=residual_tables[binding],
        weights_basis=_WEIGHTS_BASIS,
    )["national"]
    del evaluated

    missing_take_up = np.zeros(len(tax_unit), dtype=bool)
    missing_take_up[acs_units] = ~acs_flag_present
    missing_ratio = np.zeros(len(tax_unit), dtype=bool)
    missing_ratio[acs_units] = ~acs_ratio_present
    result = frame
    if missing_take_up.any() or missing_ratio.any():
        full_take_up = np.zeros(len(tax_unit), dtype=bool)
        full_take_up[acs_units] = take_up
        full_ratio = np.full(len(tax_unit), _RATIO_DEFAULT, dtype=np.float64)
        full_ratio[acs_units] = ratio
        updated = tax_unit.copy()
        updated[_TAKE_UP] = _filled_flags(
            tax_unit[_TAKE_UP], missing_take_up, full_take_up
        )
        updated[_RATIO] = _filled_ratios(tax_unit[_RATIO], missing_ratio, full_ratio)
        result = _with_tax_unit(frame, updated)

    final = result.table("tax_unit").loc[acs_units, [_TAKE_UP, _RATIO]]
    final_flags, final_flag_present, _ = _boolean_cells(final[_TAKE_UP])
    final_ratio, final_ratio_present, _ = _ratio_cells(final[_RATIO])
    weights = engine[_HOUSEHOLD_WEIGHT].to_numpy(dtype=np.float64)
    eligible = engine[_ELIGIBLE].to_numpy(dtype=bool) & (
        engine[_CREDIT].to_numpy(dtype=np.float64) > 0
    )
    takers = take_up & eligible
    names = tuple(tables)
    clipped = takers & np.isfinite(ratio)

    def weighted_share(selected: np.ndarray, within: np.ndarray) -> float | None:
        total = float(weights[within].sum())
        return float(weights[selected & within].sum()) / total if total > 0 else None

    states = engine[_STATE].to_numpy()
    anchor_rows = _state_counts(states, reported_anchor)
    thinned_rows = _state_counts(states, thinned)
    returning_rows = _state_counts(states, thinned & take_up)
    thinning_rows = [
        {
            _STATE: str(state),
            "residual": float(residual),
            "stored_true_mass": thinning.fixed_mass.get(str(state), 0.0),
            "anchor_mass": thinning.anchor_mass.get(str(state), 0.0),
            "keep_probability": thinning.keep_probability.get(str(state), 1.0),
            "anchor_rows": anchor_rows.get(str(state), 0),
            "thinned_rows": thinned_rows.get(str(state), 0),
            "thinned_rows_taking_up": returning_rows.get(str(state), 0),
        }
        for state, residual in zip(
            binding_residuals[_STATE], binding_residuals["target"], strict=True
        )
    ]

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
        # The donor stage's steps this stage skips (microcosm#1985).
        "donor_only_operations": [
            {"index": index, "kind": kind, "output": output}
            for index, kind, output in plan.donor_only
        ],
        "columns": list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS),
        "acs_tax_units": int(acs_units.sum()),
        "acs_households": int(len(acs_households)),
        "weights_basis": _WEIGHTS_BASIS,
        "target_basis": _TARGET_BASIS,
        "anchor": {
            "rule": _ANCHOR_RULE,
            "column": plan.anchor,
            "column_on_acs_persons": bool(plan.anchor in person),
            "reported_acs_persons": int(reported.sum()),
            "reported_tax_units": int(reported_units.sum()),
            "stored_true_tax_units": int(stored_true.sum()),
            "anchored_tax_units": int(anchored.sum()),
            "thinning": {
                "rule": _THINNING_RULE,
                "table": binding,
                "weight": binding_role.weight,
                "stream": _ANCHOR_KEEP_STREAM,
                "draw_key": _DRAW_KEY_FORMAT,
                "anchor_tax_units": int(reported_anchor.sum()),
                "thinned_tax_units": int(thinned.sum()),
                "thinned_tax_units_taking_up": int((thinned & take_up).sum()),
                "thinned_states": thinning.thinned_groups,
                "states": thinning_rows,
            },
        },
        "engine_prepass": {
            "rows": "donor_households_then_acs_households",
            "donor": donor_counts,
            "missing_take_up_cells_read_as": _TAKE_UP_DEFAULT,
            "missing_ratio_cells_read_as": _RATIO_DEFAULT,
            "potential_credit": (
                "aca_ptc_before_filing_gate, the fiscal lane's candidate "
                "credit (microcosm#1905): it does not read the take-up flag"
            ),
            "fpl_column": _MAGI_FRACTION,
            "acs_eligible_tax_units": int(eligible.sum()),
        },
        "binding_table": binding,
        "tables": {
            name: {
                "operation": plan.roles[name].operation,
                "variable": plan.roles[name].variable,
                "weight": plan.roles[name].weight,
                "domain": plan.roles[name].domain,
                "binds": name == binding,
                "states": rows,
            }
            for name, rows in _rows(names, tables, sums).items()
        },
        "composition": _composition(donor_takers, acs_takers),
        "fpl_diagnostics": {"rows": "acs_tax_units", **fpl_diagnostics},
        "take_up": {
            "column": _TAKE_UP,
            "filled_rows": int((~acs_flag_present).sum()),
            "preserved_acs_rows": int(acs_flag_present.sum()),
            "stored_false_rows_kept": int((acs_flag_present & ~acs_stored).sum()),
            "unfilled_acs_rows": int((~final_flag_present).sum()),
            "taker_tax_units": int(takers.sum()),
            "anchored_taker_tax_units": int((takers & anchored).sum()),
            "anchor_share_of_takers": (
                float((takers & anchored).sum()) / float(takers.sum())
                if takers.any()
                else None
            ),
            "weighted_anchor_share_of_takers": weighted_share(anchored, takers),
            "weighted_take_up_share_of_eligible": weighted_share(takers, eligible),
            "weighted_take_up_share": weighted_share(
                take_up, np.ones(len(take_up), dtype=bool)
            ),
        },
        "plan_ratio": {
            "column": _RATIO,
            "filled_rows": int((~acs_ratio_present).sum()),
            "preserved_acs_rows": int(acs_ratio_present.sum()),
            "unfilled_acs_rows": int((~final_ratio_present).sum()),
            "taker_share_below_1": weighted_share(clipped & (ratio < 1.0), clipped),
            "taker_share_at_lower_clip": weighted_share(
                clipped & (ratio <= 0.5), clipped
            ),
            "taker_share_at_upper_clip": weighted_share(
                clipped & (ratio >= 1.5), clipped
            ),
        },
        "assigned_sha256": _assignment_sha256(acs_ids, final_flags, final_ratio),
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
    flags, flag_present, flag_invalid = _boolean_cells(rows[_TAKE_UP])
    ratio, ratio_present, ratio_invalid = _ratio_cells(rows[_RATIO])
    if not (flag_present.all() and ratio_present.all()) or (
        flag_invalid.any() or ratio_invalid.any()
    ):
        raise ValueError(
            "The ACS ACA inputs are not complete on the ACS tax units; run the "
            "ACS local ACA take-up stage first."
        )
    return pd.DataFrame({_ID: rows[_ID].to_numpy(), _TAKE_UP: flags, _RATIO: ratio})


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
    flags = np.asarray(recorded[_TAKE_UP].to_numpy(), dtype=bool)
    ratio = np.asarray(recorded[_RATIO].to_numpy(), dtype=np.float64)
    stored_flags, flag_present, flag_invalid = _boolean_cells(
        tax_unit.loc[acs_units, _TAKE_UP]
    )
    stored_ratio, ratio_present, ratio_invalid = _ratio_cells(
        tax_unit.loc[acs_units, _RATIO]
    )
    if (
        flag_invalid.any()
        or ratio_invalid.any()
        or (stored_flags[flag_present] != flags[flag_present]).any()
        or (stored_ratio[ratio_present] != ratio[ratio_present]).any()
    ):
        raise ValueError("Stored ACS ACA cells disagree with the recorded assignment.")
    if _assignment_sha256(ids, flags, ratio) != assigned_sha256:
        raise ValueError("The recorded ACS ACA take-up does not reproduce its digest.")
    missing_take_up = np.zeros(len(tax_unit), dtype=bool)
    missing_take_up[acs_units] = ~flag_present
    missing_ratio = np.zeros(len(tax_unit), dtype=bool)
    missing_ratio[acs_units] = ~ratio_present
    full_flags = np.zeros(len(tax_unit), dtype=bool)
    full_flags[acs_units] = flags
    full_ratio = np.full(len(tax_unit), _RATIO_DEFAULT, dtype=np.float64)
    full_ratio[acs_units] = ratio
    updated = tax_unit.copy()
    updated[_TAKE_UP] = _filled_flags(tax_unit[_TAKE_UP], missing_take_up, full_flags)
    updated[_RATIO] = _filled_ratios(tax_unit[_RATIO], missing_ratio, full_ratio)
    return _with_tax_unit(frame, updated)


def _residual_failures(name: str, rows: object) -> list[str]:
    """Each state's residual must be its count minus the donor contribution."""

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
        if abs(residual - expected) > _RESIDUAL_RELATIVE_TOLERANCE * max(target, 1.0):
            failures.append(
                f"receipt: {name} state {state} targets {residual:.0f}, not the "
                f"donor residual {expected:.0f}."
            )
    return failures


def _keep_probabilities(receipt: Mapping[str, Any]) -> dict[str, float]:
    """Each binding-table state's anchor keep probability in the receipt."""

    anchor = receipt.get("anchor")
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
    rows: list, keep: Mapping[str, float]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Grade each state of the binding table; return failures and statuses."""

    tolerance = ACS_LOCAL_ACA_RETURNS_RELATIVE_TOLERANCE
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
            if abs(delivered - capacity) > _SATURATED_RELATIVE_TOLERANCE * capacity:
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


def _receipt_failures(
    receipt: object, acs_units: int, details: dict[str, Any]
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
    for key, column in (("take_up", _TAKE_UP), ("plan_ratio", _RATIO)):
        entry = receipt.get(key)
        if not isinstance(entry, Mapping) or entry.get("column") != column:
            failures.append(f"receipt: no {key} entry for {column}.")
        elif entry.get("unfilled_acs_rows") != 0:
            failures.append(
                f"receipt: {column} left {entry.get('unfilled_acs_rows')!r} ACS "
                "row(s) unfilled."
            )
    tables = receipt.get("tables")
    binding = receipt.get("binding_table")
    if not isinstance(tables, Mapping) or binding not in tables:
        failures.append("receipt: no table accounting with its binding table.")
        details["receipt"] = {"present": True, "failures": len(failures)}
        return failures
    for name, entry in tables.items():
        rows = entry.get("states") if isinstance(entry, Mapping) else None
        failures += _residual_failures(str(name), rows)
    binding_entry = tables[binding]
    rows = binding_entry.get("states") if isinstance(binding_entry, Mapping) else None
    keep = _keep_probabilities(receipt)
    binding_failures, graded = _binding_grades(
        rows if isinstance(rows, list) else [], keep
    )
    failures += binding_failures
    details["binding_table"] = binding
    details["binding_states"] = graded
    details["thinned_states"] = sorted(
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
    frame: Frame, *, receipt: Mapping[str, Any] | None
) -> GateResult:
    """Grade the ACS rows' ACA take-up and plan ratio. The lane only reports it.

    Fails when either column is absent, an ACS cell is missing or invalid
    (a take-up flag that is not boolean, a ratio that is not finite and
    positive), the ACS take-up is constant while some state of the binding
    table has a residual and ACS capacity, or ``receipt`` does not show the
    materialize assignment: no unfilled ACS unit, every table's residual
    equal to its count minus the donor contribution, and in the binding
    table (the CMS APTC recipient count, microcosm#1905) each state's
    delivered ACS count within
    :data:`ACS_LOCAL_ACA_RETURNS_RELATIVE_TOLERANCE` of its residual, or of
    one unit's weight, where the ACS capacity exceeds it, and equal to the
    capacity where it does not. States whose reported anchors the receipt
    thinned to the residual (the keep draw meets it in expectation only),
    states the donor rows already meet, states whose stored anchors alone
    meet the residual, states without ACS capacity, shortfalls, excesses,
    the kept anchors' excess over any table, the people per taker unit and
    the FPL-band mix are reported, not failed.

    The ACS local release records this verdict in its receipt and in a
    diagnostic shadow entry and never stops on it (microcosm#1720).
    """

    failures: list[str] = []
    details: dict[str, Any] = {
        "columns": list(ACS_LOCAL_ACA_TAKE_UP_COLUMNS),
        "relative_tolerance": ACS_LOCAL_ACA_RETURNS_RELATIVE_TOLERANCE,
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
        flags, flag_present, flag_invalid = _boolean_cells(tax_unit[_TAKE_UP])
        _, ratio_present, ratio_invalid = _ratio_cells(tax_unit[_RATIO])
        acs = {
            "missing_take_up_rows": int((acs_units & ~flag_present).sum()),
            "invalid_take_up_rows": int((acs_units & flag_invalid).sum()),
            "missing_ratio_rows": int((acs_units & ~ratio_present).sum()),
            "invalid_ratio_rows": int((acs_units & ratio_invalid).sum()),
            "unique_take_up_values": int(
                np.unique(flags[acs_units & flag_present & ~flag_invalid]).size
            ),
        }
        details["acs"] = acs
        for key, count in acs.items():
            if key != "unique_take_up_values" and count:
                failures.append(
                    f"{ACS_2024_1YR_SPINE}: {count} {key.replace('_', ' ')}."
                )
    failures += _receipt_failures(receipt, int(acs_units.sum()), details)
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
