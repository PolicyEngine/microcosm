"""SNAP take-up: anchored count-calibration to FNS state caseloads.

The ``snap_take_up`` stage (microcosm #243) anchors take-up on reported ASEC
receipt and fills non-reporters to the *national* FNS participation rate.
CPS SNAP receipt underreporting is strongly state-dependent, so a national
fill leaves the states with the worst underreporting short of taker
households no reweighting can recover: in the buildi-sparse release the
calibration undershoots ten state benefit targets by 7-43% while a
per-record feasibility audit shows every state but California is reachable
under the weight cap, and the state taker-household counts err from -38% to
+325% against FNS caseloads (microcosm #372).

This stage recalibrates the fill per state, following the Medicaid pattern
(microcosm #331) at SPM-unit grain:

1. **Anchor**: an SPM unit whose raw ASEC ``SPM_SNAPSUB`` subsidy is
   positive reported receiving SNAP and always takes up (survey
   measurement first) — the same anchor the national stage enforces.
2. **Fill**: non-reporters draw against an in-build state fill rate (the
   FNS state household caseload over weighted modeled-eligible units —
   computed transparently here, never cited as a sourced rate), then the
   assignment is greedily calibrated to the FNS state average-monthly
   household counts among eligible non-anchored units
   (``calibrate_binary_assignment``), so unsaturated states hit their
   administrative caseload up to unit-weight granularity.

Caseload semantics are **fiscal-year average monthly** stocks: the targets
are the FNS ``average_monthly_households`` facts (the same rows the
``snap_households`` calibration targets compile from). The take-up flag is
one value for the year, so a unit counts toward a state's average month in
proportion to the months it would receive a benefit (microcosm#1713). The
builder passes ``benefit_month_share``, the share of the year's twelve months
with a positive ``snap_if_takes_up``. A unit with no such month is outside
the domain, and the rate prior, the count calibration and the diagnostics all
weigh a unit by its weight times its share (``snap_month_weight``). Without
it, the share is the December eligibility flag, the stage's earlier basis: a
unit eligible in December counted as a whole household, and a unit eligible
only earlier in the year kept its drawn flag outside the count. The stage
fills to household counts only. FNS average monthly persons is a
weight-calibration target (``snap_persons``, microcosm#1843) over the
SNAP-unit members of these units, so it moves weight between taker units
rather than choosing them.

**Fill order by income and assets.** Both the rate prior and count
calibration use ``snap_fill_draw``, the stable draw divided by the joint
propensity for the SPM unit's carried income relative to its 2024 Census
poverty threshold and its household's imputed liquid assets. A unit with a
higher factor comes forward at the same draw. The builder measures the
factors once on small December SIPP households
(:mod:`~microcosm.build.us_runtime.snap_fill_asset_propensity`). Eligibility
and month weights set each state's rate and counts but no unit's factor.
Without a propensity the fill uses the stable draw unchanged.

**A supplied anchor and supplied draw keys** (microcosm#1712 part B). The
ACS local lane runs this stage on its ACS rows
(:mod:`~microcosm.build.us_runtime.acs_local_snap_take_up`). Those rows carry
no ASEC ``SPM_SNAPSUB`` and no ASEC source identity, so the caller passes
each SPM unit's reported-receipt anchor (``reported_receipt``) and the keys of
its stable draws (``draw_keys``). Without them the stage reads the anchor
from ``SPM_SNAPSUB`` and keys each draw as before.

**Off-domain rates for residual targets** (microcosm#1712 part B). That
lane fills only part of each state's count, so its ``state_targets`` are
residuals and the in-build rate is the residual over its rows'
eligibles: 0 where other rows already deliver the count, 1 where the
residual exceeds its eligibles. It also passes each state's full rate
(``off_domain_state_rates``), at which its units outside the domain draw
instead, as the first carry-over below intends. The count calibration
reads only units in the domain, so no count changes.

Two deliberate carry-overs from the Medicaid stage:

- **Off-domain units keep their draw-based propensity** rather than being
  forced ``False``: the assign operation runs without an ``eligibility``
  mask, so a unit outside today's modeled eligibility carries a take-up
  value at the state fill rate. The engine's eligibility gate makes this
  invisible at baseline, but an eligibility-expanding reform then enrolls
  newly eligible units at a plausible propensity instead of a silent zero.
- **Saturation is recorded, not failed**: where the FNS count meets or
  exceeds the modeled eligible weight, every eligible unit takes up and the
  state is reported ``saturated`` — an eligibility-undercount symptom
  (California's feasibility ceiling of 1.05x its caseload), distinct from
  the all-True landmine the gates exist to catch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.snap_take_up import (
    US_SNAP_TAKE_UP_OUTPUT_COLUMN,
    US_SNAP_TAKE_UP_RAW_COLUMN,
)
from microcosm.build.us_runtime.take_up import (
    _stable_unit_draws,
    _units_with_source_identity,
)
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_SNAP_BENEFIT_MONTH_SHARE_COLUMN",
    "US_SNAP_CASELOAD_TOLERANCE",
    "US_SNAP_FILL_DRAW_COLUMN",
    "US_SNAP_FILL_PROPENSITY_COLUMN",
    "US_SNAP_HOUSEHOLDS_TARGET_TABLE",
    "US_SNAP_MONTH_WEIGHT_COLUMN",
    "US_SNAP_STATE_TAKE_UP_ANCHOR",
    "US_SNAP_STATE_TAKE_UP_STAGE",
    "us_snap_source_spm_unit_table",
    "us_snap_state_take_up_diagnostics",
    "us_snap_state_take_up_gate",
    "with_us_snap_state_take_up",
    "with_us_snap_state_take_up_rate",
    "write_us_snap_state_take_up_diagnostics",
]

US_SNAP_STATE_TAKE_UP_STAGE = "snap_state_take_up"
US_SNAP_STATE_TAKE_UP_ANCHOR = "snap_reported_receipt"
US_SNAP_ELIGIBILITY_COLUMN = "is_snap_eligible"
US_SNAP_FILL_PROPENSITY_COLUMN = "snap_fill_propensity"
US_SNAP_FILL_DRAW_COLUMN = "snap_fill_draw"
US_SNAP_BENEFIT_MONTH_SHARE_COLUMN = "snap_benefit_month_share"
US_SNAP_MONTH_WEIGHT_COLUMN = "snap_month_weight"
US_SNAP_HOUSEHOLDS_TARGET_TABLE = "usda_snap_households_by_state"

#: Relative miss tolerance for an unsaturated state's calibrated caseload
#: against its FNS count. Greedy calibration overshoots by at most one unit
#: weight per state; the gate widens this to the state's largest unit weight
#: where that exceeds 2%, so small-state granularity never reads as a real
#: calibration failure.
US_SNAP_CASELOAD_TOLERANCE = 0.02

_DRAW_COLUMN = "stable_spm_unit_draw"
_RATE_COLUMN = "snap_take_up_rate"
_WEIGHT_COLUMN = "spm_unit_weight"


def us_snap_source_spm_unit_table(
    frame: Frame,
    *,
    is_snap_eligible: np.ndarray,
    state_fips: np.ndarray,
    seed: int,
    fill_propensity: np.ndarray | None = None,
    benefit_month_share: np.ndarray | None = None,
    reported_receipt: np.ndarray | None = None,
    draw_keys: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble the SPM-unit-grain stage table the manifest operations consume.

    Engine-derived columns (eligibility, state) are supplied by the caller —
    the builder owns the simulation, this module owns assembly. The
    reported-receipt anchor is derived here from the person table's raw ASEC
    ``SPM_SNAPSUB`` column, matching the national ``snap_take_up`` stage's
    anchor exactly, unless the caller supplies it (``reported_receipt``).

    Args:
        frame: A US-schema frame whose person table still carries the raw
            ``SPM_SNAPSUB`` column (not read when ``reported_receipt`` is
            given).
        is_snap_eligible: SPM-unit-aligned boolean eligibility from the
            engine (``is_snap_eligible`` at spm_unit grain).
        state_fips: SPM-unit-aligned state FIPS codes (any numeric/str form;
            normalized to zero-padded two-char strings to match target rows).
        seed: Build-wide imputation seed for the stable draws.
        fill_propensity: SPM-unit-aligned relative take-up propensity
            (microcosm#1712 part 2); the fill draw is the stable draw divided
            by it. ``None`` sets every propensity to 1.
        benefit_month_share: SPM-unit-aligned share of the year's months with
            a positive benefit if the unit takes up (microcosm#1713). It must
            be positive exactly where ``is_snap_eligible`` is true. ``None``
            uses the eligibility flag itself (share 1 or 0).
        reported_receipt: SPM-unit-aligned boolean reported-receipt anchor,
            for rows without ``SPM_SNAPSUB`` (microcosm#1712 part B: the ACS
            local lane's ``receives_snap``). ``None`` derives it from
            ``SPM_SNAPSUB``.
        draw_keys: SPM-unit-aligned text keys of the stable draws, for units
            without source identity (microcosm#1712 part B: the ACS local
            lane keys a unit on its housing unit's ``SERIALNO`` and its
            lowest ``SPORDER``). Each unit draws
            ``stable_identity_uniforms`` of its key, salted with the take-up
            variable, as a unit with source identity draws on that identity.
            ``None`` keys each unit as before.

    Raises:
        ValueError: If the frame is not US-schema, the raw anchor column is
            missing with no supplied anchor, the supplied arrays do not
            align with the spm_unit table, a supplied anchor is not boolean,
            a draw key is missing or repeats, a propensity is not positive
            and finite, or a month share is outside [0, 1] or disagrees with
            the eligibility flag.
    """
    if frame.schema != US_SCHEMA:
        raise ValueError("US SNAP state take-up requires the US schema.")
    spm_unit = frame.table("spm_unit")
    count = len(spm_unit)
    if len(is_snap_eligible) != count or len(state_fips) != count:
        raise ValueError(
            "US SNAP state take-up inputs must align with the spm_unit table: "
            f"{count} units, {len(is_snap_eligible)} eligibility values, "
            f"{len(state_fips)} state codes."
        )
    person = frame.table("person")
    if reported_receipt is None and US_SNAP_TAKE_UP_RAW_COLUMN not in person.columns:
        raise ValueError(
            f"US SNAP state take-up requires the raw {US_SNAP_TAKE_UP_RAW_COLUMN!r} "
            "reported-subsidy column on the person table."
        )

    table = _units_with_source_identity(frame, "spm_unit").rename(
        columns={"_weight": _WEIGHT_COLUMN}
    )
    if reported_receipt is None:
        subsidy = pd.to_numeric(
            person[US_SNAP_TAKE_UP_RAW_COLUMN], errors="coerce"
        ).fillna(0.0)
        reported = (
            person.assign(_subsidy=subsidy)
            .groupby("person_spm_unit_id")["_subsidy"]
            .max()
            .gt(0.0)
        )
        table[US_SNAP_STATE_TAKE_UP_ANCHOR] = (
            reported.reindex(table["spm_unit_id"]).fillna(False).to_numpy(dtype=bool)
        )
    else:
        table[US_SNAP_STATE_TAKE_UP_ANCHOR] = _supplied_anchor(reported_receipt, count)
    eligible = np.asarray(is_snap_eligible, dtype=bool)
    table[US_SNAP_ELIGIBILITY_COLUMN] = eligible
    share = _benefit_month_share(benefit_month_share, eligible)
    table[US_SNAP_BENEFIT_MONTH_SHARE_COLUMN] = share
    table[US_SNAP_MONTH_WEIGHT_COLUMN] = (
        pd.to_numeric(table[_WEIGHT_COLUMN], errors="coerce").fillna(0.0).to_numpy()
        * share
    )
    table["state_fips"] = _normalize_state_fips(state_fips)
    if draw_keys is None:
        table[_DRAW_COLUMN] = _stable_unit_draws(
            table,
            id_column="spm_unit_id",
            seed=seed,
            variable=US_SNAP_TAKE_UP_OUTPUT_COLUMN,
        )
    else:
        table[_DRAW_COLUMN] = stable_identity_uniforms(
            _supplied_draw_keys(draw_keys, count),
            seed=seed,
            salt=US_SNAP_TAKE_UP_OUTPUT_COLUMN,
        )
    propensity = _fill_propensity(fill_propensity, count)
    table[US_SNAP_FILL_PROPENSITY_COLUMN] = propensity
    table[US_SNAP_FILL_DRAW_COLUMN] = (
        pd.to_numeric(table[_DRAW_COLUMN], errors="coerce").to_numpy() / propensity
    )
    return table


def _supplied_anchor(reported_receipt: np.ndarray, count: int) -> np.ndarray:
    anchor = np.asarray(reported_receipt)
    if anchor.shape != (count,):
        raise ValueError(
            "US SNAP state take-up reported_receipt must align with the spm_unit "
            f"table: {count} units, {anchor.shape[0] if anchor.ndim else 0} "
            "anchors."
        )
    if anchor.dtype != np.bool_:
        raise ValueError(
            "US SNAP state take-up reported_receipt must be boolean, not "
            f"{anchor.dtype}."
        )
    return anchor.copy()


def _supplied_draw_keys(draw_keys: np.ndarray, count: int) -> pd.Series:
    keys = pd.Series(np.asarray(draw_keys, dtype=object))
    if len(keys) != count:
        raise ValueError(
            "US SNAP state take-up draw_keys must align with the spm_unit "
            f"table: {count} units, {len(keys)} keys."
        )
    if keys.isna().any():
        raise ValueError("US SNAP state take-up draw_keys contains missing keys.")
    keys = keys.astype(str)
    if keys.duplicated().any():
        raise ValueError(
            f"{int(keys.duplicated().sum())} US SNAP state take-up draw key(s) "
            "repeat; each key must identify one SPM unit."
        )
    return keys


def _fill_propensity(fill_propensity: np.ndarray | None, count: int) -> np.ndarray:
    if fill_propensity is None:
        return np.ones(count, dtype=np.float64)
    propensity = np.asarray(fill_propensity, dtype=np.float64)
    if propensity.shape != (count,):
        raise ValueError(
            "US SNAP state take-up fill_propensity must align with the spm_unit "
            f"table: {count} units, {propensity.shape[0]} propensities."
        )
    if not np.isfinite(propensity).all() or (propensity <= 0).any():
        raise ValueError(
            "US SNAP state take-up fill_propensity must be positive and finite."
        )
    return propensity


def _benefit_month_share(
    benefit_month_share: np.ndarray | None, eligible: np.ndarray
) -> np.ndarray:
    """The checked month share, or the eligibility flag as a share."""
    if benefit_month_share is None:
        return eligible.astype(np.float64)
    share = np.asarray(benefit_month_share, dtype=np.float64)
    if share.shape != eligible.shape:
        raise ValueError(
            "US SNAP state take-up benefit_month_share must align with the "
            f"spm_unit table: {eligible.shape[0]} units, {share.shape[0]} shares."
        )
    if not np.isfinite(share).all() or (share < 0).any() or (share > 1).any():
        raise ValueError(
            "US SNAP state take-up benefit_month_share must lie in [0, 1]."
        )
    if not np.array_equal(share > 0, eligible):
        raise ValueError(
            "US SNAP state take-up benefit_month_share must be positive exactly "
            "where is_snap_eligible is true."
        )
    return share


def _count_weight_column(table: pd.DataFrame) -> str:
    """The month-weighted column when the table has one, else the unit weight."""
    return (
        US_SNAP_MONTH_WEIGHT_COLUMN
        if US_SNAP_MONTH_WEIGHT_COLUMN in table.columns
        else _WEIGHT_COLUMN
    )


def _normalize_state_fips(values: np.ndarray) -> np.ndarray:
    """Zero-padded two-char state codes from numeric or string input.

    Missing values are refused rather than silently becoming the string
    ``'nan'`` and surfacing later as a states-without-targets gate failure.
    """
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError("US SNAP state take-up state_fips contains missing values.")
    text = series.astype(str).str.replace(r"\.0$", "", regex=True)
    return text.str.zfill(2).to_numpy()


def with_us_snap_state_take_up_rate(
    table: pd.DataFrame, state_targets: pd.DataFrame
) -> pd.DataFrame:
    """Derive the in-build state fill rate: FNS caseload over weighted eligibles.

    This mirrors the Medicaid stage's rate derivation and is an assignment
    prior, not a sourced participation rate — the calibration operation is
    what makes unsaturated states hit their count. The ratio is computed
    transparently in-build so the contract never records it as provenance
    (the doctrine's model-relative-ratio rule). Eligible units weigh their
    ``snap_month_weight`` where the table carries it, so the denominator is
    the average month's eligible units (microcosm#1713).
    """
    result = copy_for_pandas_writes(table)
    if state_targets.empty:
        result[_RATE_COLUMN] = 0.0
        return result
    _require_target_columns(state_targets)
    eligible = result[US_SNAP_ELIGIBILITY_COLUMN].fillna(False).astype(bool)
    weight_column = _count_weight_column(result)
    weighted_eligible = (
        result.loc[eligible].groupby("state_fips")[weight_column].sum().astype(float)
    )
    targets = state_targets.groupby("state_fips")["target"].sum().astype(float)
    rates = (targets / weighted_eligible).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    result[_RATE_COLUMN] = (
        result["state_fips"].map(rates).fillna(0.0).clip(lower=0.0, upper=1.0)
    )
    return result


def _require_target_columns(state_targets: pd.DataFrame) -> None:
    missing = [
        column for column in ("state_fips", "target") if column not in state_targets
    ]
    if missing:
        raise ValueError(
            "US SNAP household caseload targets require columns "
            f"['state_fips', 'target']; missing {missing}."
        )


def _with_off_domain_rates(
    table: pd.DataFrame, off_domain_state_rates: pd.DataFrame
) -> pd.DataFrame:
    """Draw every unit outside the domain at its state's supplied rate.

    ``off_domain_state_rates`` holds one rate in [0, 1] per state
    (``state_fips``, ``rate``). A unit with ``is_snap_eligible`` false
    takes its state's rate in place of the in-build one; a unit whose
    state has no rate is refused, so none keeps the in-build rate unseen.
    """
    missing = [
        column
        for column in ("state_fips", "rate")
        if column not in off_domain_state_rates
    ]
    if missing:
        raise ValueError(
            "US SNAP state take-up off_domain_state_rates require columns "
            f"['state_fips', 'rate']; missing {missing}."
        )
    states = pd.Series(
        _normalize_state_fips(off_domain_state_rates["state_fips"].to_numpy())
    )
    if states.duplicated().any():
        raise ValueError(
            "US SNAP state take-up off_domain_state_rates repeat state(s) "
            f"{sorted(states[states.duplicated()].unique())}."
        )
    rates = pd.to_numeric(off_domain_state_rates["rate"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any():
        raise ValueError(
            "US SNAP state take-up off_domain_state_rates must lie in [0, 1]."
        )
    result = copy_for_pandas_writes(table)
    outside = ~result[US_SNAP_ELIGIBILITY_COLUMN].fillna(False).astype(bool)
    codes = result.loc[outside, "state_fips"]
    mapped = codes.map(pd.Series(rates, index=states.to_numpy()))
    if mapped.isna().any():
        raise ValueError(
            "US SNAP state take-up off_domain_state_rates hold no rate for "
            f"state(s) {sorted(codes[mapped.isna()].unique())}, where units "
            "outside the domain draw."
        )
    result.loc[outside, _RATE_COLUMN] = mapped.to_numpy(dtype=np.float64)
    return result


def with_us_snap_state_take_up(
    frame: Frame,
    *,
    is_snap_eligible: np.ndarray,
    state_fips: np.ndarray,
    state_targets: pd.DataFrame,
    seed: int,
    fill_propensity: np.ndarray | None = None,
    fill_propensity_record: dict[str, object] | None = None,
    benefit_month_share: np.ndarray | None = None,
    reported_receipt: np.ndarray | None = None,
    draw_keys: np.ndarray | None = None,
    off_domain_state_rates: pd.DataFrame | None = None,
) -> tuple[Frame, dict[str, object]]:
    """Assign ``takes_up_snap_if_eligible`` onto the frame's spm_unit table.

    Runs the ``snap_state_take_up`` manifest stage (anchor OR draw-under-rate,
    then greedy count-calibration among eligible non-anchored units) and
    writes the flag back. The column is always recomputed — this stage owns
    the final surface; the national ``snap_take_up`` fill it replaces is the
    assignment prior, not the answer.

    ``fill_propensity``, ``benefit_month_share``, ``reported_receipt`` and
    ``draw_keys`` are passed to :func:`us_snap_source_spm_unit_table`;
    ``fill_propensity_record`` (how it was measured) rides the diagnostics.
    The national tool passes neither ``reported_receipt`` nor ``draw_keys``.

    ``off_domain_state_rates`` (``state_fips``, ``rate``) sets the draw rate
    of every unit outside the domain (``is_snap_eligible`` false) to its
    state's, for a caller whose ``state_targets`` are residuals
    (microcosm#1712 part B): their in-build rate is the residual over the
    caller's eligibles, 0 where other rows already deliver the count. The
    count calibration reads only units in the domain, so the counts do not
    move. ``None`` keeps every unit at the in-build rate; the national tool
    passes none.

    Returns:
        The new frame and the release diagnostics payload
        (:func:`us_snap_state_take_up_diagnostics` of the assigned table).

    Raises:
        ValueError: If ``state_targets`` is empty or malformed — an empty
            feed would silently revert every state to the national fill, so
            it refuses to run rather than degrade. Also if
            ``off_domain_state_rates`` is malformed or holds no rate for a
            state with a unit outside the domain.
    """
    from microcosm.build.us_runtime import (  # local: package init owns the manifest
        US_SOURCE_MANIFEST,
        us_source_operation_handlers,
    )

    if state_targets.empty:
        raise ValueError(
            "US SNAP state take-up requires non-empty FNS state household "
            "caseload targets; an empty feed would ship the national fill."
        )
    _require_target_columns(state_targets)
    table = us_snap_source_spm_unit_table(
        frame,
        is_snap_eligible=is_snap_eligible,
        state_fips=state_fips,
        seed=seed,
        fill_propensity=fill_propensity,
        benefit_month_share=benefit_month_share,
        reported_receipt=reported_receipt,
        draw_keys=draw_keys,
    )
    table = with_us_snap_state_take_up_rate(table, state_targets)
    if off_domain_state_rates is not None:
        table = _with_off_domain_rates(table, off_domain_state_rates)

    stage = US_SOURCE_MANIFEST.stage_map()[US_SNAP_STATE_TAKE_UP_STAGE]
    output = run_source_stage(
        stage,
        tables={
            "spm_unit": table,
            US_SNAP_HOUSEHOLDS_TARGET_TABLE: state_targets,
        },
        operation_handlers=us_source_operation_handlers(),
        config=SourceRuntimeConfig(seed=seed),
    )

    spm_unit = frame.table("spm_unit")
    assigned = (
        output.set_index("spm_unit_id")[US_SNAP_TAKE_UP_OUTPUT_COLUMN]
        .reindex(spm_unit["spm_unit_id"])
        .to_numpy()
    )
    if pd.isna(assigned).any():
        raise ValueError(
            "US SNAP state take-up stage output does not cover every SPM unit."
        )
    result = frame.with_columns(
        "spm_unit", **{US_SNAP_TAKE_UP_OUTPUT_COLUMN: assigned.astype(bool)}
    )
    diagnostics = us_snap_state_take_up_diagnostics(
        output,
        state_targets,
        benefit_month_basis=(
            "december_eligibility"
            if benefit_month_share is None
            else "months_with_positive_snap_if_takes_up"
        ),
    )
    diagnostics["fill_propensity"] = (
        None if fill_propensity_record is None else dict(fill_propensity_record)
    )
    return result, diagnostics


def us_snap_state_take_up_diagnostics(
    assigned: pd.DataFrame,
    state_targets: pd.DataFrame,
    *,
    benefit_month_basis: str = "december_eligibility",
) -> dict[str, object]:
    """The #372 caseload surface, by state and nationally.

    ``assigned`` is the stage output table (spm_unit grain, carrying the
    flag, eligibility, anchor, weight, and state). Each state row records
    eligible weight, anchored weight, the modeled caseload (flag AND
    eligible — the engine's gate), the FNS target, the caseload/eligibility
    ratio, and whether the state is ``saturated`` (target at or above
    eligible weight, so full take-up is the calibrated answer, not a
    landmine).

    Weights are each unit's ``snap_month_weight`` where the table carries it,
    so eligible, anchored and caseload weights are average-month counts
    (microcosm#1713); ``benefit_month_basis`` records what the shares mean.
    """
    eligible = assigned[US_SNAP_ELIGIBILITY_COLUMN].fillna(False).astype(bool)
    anchored = assigned[US_SNAP_STATE_TAKE_UP_ANCHOR].fillna(False).astype(bool)
    takes_up = assigned[US_SNAP_TAKE_UP_OUTPUT_COLUMN].fillna(False).astype(bool)
    weights = pd.to_numeric(
        assigned[_count_weight_column(assigned)], errors="coerce"
    ).fillna(0.0)
    caseload = takes_up & eligible
    # The anchor is unmasked by design, so EVERY reported recipient must
    # carry the flag — a unit-level invariant the gate checks even in
    # saturated states, where aggregate comparisons cannot see a dropped
    # anchor.
    anchor_violated = anchored & ~takes_up

    targets_by_state: dict[str, float] = {}
    if not state_targets.empty:
        _require_target_columns(state_targets)
        targets_by_state = (
            state_targets.groupby("state_fips")["target"].sum().astype(float).to_dict()
        )

    states = []
    for state, group in assigned.groupby("state_fips", sort=True):
        index = group.index
        eligible_weight = float(weights[index][eligible[index]].sum())
        caseload_weight = float(weights[index][caseload[index]].sum())
        anchored_eligible_weight = float(
            weights[index][(anchored & eligible)[index]].sum()
        )
        target = targets_by_state.get(str(state))
        saturated = target is not None and target >= eligible_weight
        states.append(
            {
                "state_fips": str(state),
                "target": target,
                "eligible_weight": eligible_weight,
                "anchored_eligible_weight": anchored_eligible_weight,
                "caseload_weight": caseload_weight,
                "caseload_to_eligibility_ratio": (
                    caseload_weight / eligible_weight if eligible_weight > 0 else None
                ),
                "saturated": bool(saturated),
                "anchored_not_taking_up_count": int(anchor_violated[index].sum()),
                # Greedy calibration lands within one unit of the count; the
                # gate uses this to size the granularity allowance.
                "max_unit_weight": float(weights[index].max()) if len(index) else 0.0,
            }
        )

    total_eligible = float(weights[eligible].sum())
    total_caseload = float(weights[caseload].sum())
    return {
        "schema_version": 2,
        "classification": "release_diagnostics",
        "issues": ["microcosm#372", "microcosm#243", "microcosm#1713"],
        "variable": US_SNAP_TAKE_UP_OUTPUT_COLUMN,
        "anchor": US_SNAP_STATE_TAKE_UP_ANCHOR,
        "caseload_semantics": "fiscal_year_average_monthly_households",
        "benefit_month_basis": benefit_month_basis,
        "target_table": US_SNAP_HOUSEHOLDS_TARGET_TABLE,
        # Stage-time surface: weights are the pre-calibration design weights.
        # Post-calibration weighted caseload is pulled to the same FNS counts
        # by the snap_households weight-calibration targets, but eligible/
        # anchored weights here have no post-calibration counterpart.
        "weights_basis": "pre_calibration_design_weights",
        "national": {
            "eligible_weight": total_eligible,
            "caseload_weight": total_caseload,
            "caseload_to_eligibility_ratio": (
                total_caseload / total_eligible if total_eligible > 0 else None
            ),
            "target_total": float(sum(targets_by_state.values()))
            if targets_by_state
            else None,
            "anchored_not_taking_up_count": int(anchor_violated.sum()),
        },
        "states": states,
        "states_without_targets": sorted(
            {str(s) for s in assigned["state_fips"].unique()} - set(targets_by_state)
        ),
        "saturated_states": sorted(
            row["state_fips"] for row in states if row["saturated"]
        ),
    }


def us_snap_state_take_up_gate(
    diagnostics: dict[str, object],
    *,
    tolerance: float = US_SNAP_CASELOAD_TOLERANCE,
) -> GateResult:
    """Require a non-degenerate, count-faithful SNAP take-up surface.

    Fails when:

    - any state has no FNS household caseload target (a feed hole would
      silently revert that state to the national fill);
    - any state carries a positive FNS count with zero modeled-eligible
      weight — an eligibility-feed collapse. Such a state classifies as
      ``saturated`` (the count trivially exceeds zero eligibility), so
      without this check it would skip the count checks and ship silently
      wrong;
    - any reported recipient lost the flag — a unit-level invariant checked
      in EVERY state, saturated or not;
    - an unsaturated state fully enrolls its eligibles when the reachable
      floor (FNS count or anchor mass, whichever is higher) sits meaningfully
      below eligibility — the universal-take-up landmine. Full take-up
      explained by anchor mass or by a floor within granularity of
      eligibility is a legitimate calibrated outcome, not a landmine;
    - an unsaturated state misses its floor by more than the granularity
      allowance (``tolerance`` relative, widened to one unit weight where
      that is larger — greedy calibration lands within one unit).

    Saturated states (FNS count at or above modeled eligible weight) skip
    the count checks: there, full take-up IS the calibrated answer and the
    shortfall is an eligibility-undercount question outside this stage's
    scope.
    """
    failures: list[str] = []
    states = diagnostics.get("states", [])
    missing = diagnostics.get("states_without_targets", [])
    if missing:
        failures.append(
            f"states without FNS household caseload targets: {missing} — the "
            "feed is incomplete; those states would ship the national fill."
        )
    for row in states:
        state = row["state_fips"]
        target = row["target"]
        violations = int(row.get("anchored_not_taking_up_count", 0))
        if violations:
            failures.append(
                f"state {state}: {violations} reported recipient(s) lost the "
                "flag; the reported-receipt anchor was not preserved."
            )
        if target is not None and target > 0 and float(row["eligible_weight"]) <= 0:
            failures.append(
                f"state {state}: FNS count {target:.0f} with zero "
                "modeled-eligible weight — the eligibility feed collapsed; "
                "its saturated classification is a division artifact, not a "
                "calibrated answer."
            )
            continue
        if target is None or row["saturated"]:
            continue
        eligible_weight = float(row["eligible_weight"])
        caseload_weight = float(row["caseload_weight"])
        anchored_weight = float(row["anchored_eligible_weight"])
        max_unit_weight = float(row.get("max_unit_weight", 0.0))
        # An unsaturated state's floor is its anchor mass: when reported
        # receipt already exceeds the FNS count, calibration cannot remove
        # anchored units (by design) and the count is unreachable downward.
        floor = max(float(target), anchored_weight)
        granularity = max(tolerance * eligible_weight, max_unit_weight)
        if (
            eligible_weight > 0
            and caseload_weight >= eligible_weight
            and floor < eligible_weight - granularity
        ):
            failures.append(
                f"state {state}: caseload equals eligibility while the "
                f"reachable floor {floor:.0f} sits below eligible weight "
                f"{eligible_weight:.0f} — the universal-take-up landmine."
            )
            continue
        allowed_miss = max(tolerance * floor, max_unit_weight)
        if floor > 0 and abs(caseload_weight - floor) > allowed_miss:
            failures.append(
                f"state {state}: caseload weight {caseload_weight:.0f} misses "
                f"the FNS count {target:.0f} (floor {floor:.0f}) by more than "
                f"the granularity allowance {allowed_miss:.0f}."
            )
    return GateResult(
        name="snap_state_take_up",
        passed=not failures,
        failures=tuple(failures),
        details=diagnostics,
    )


def write_us_snap_state_take_up_diagnostics(
    payload: dict[str, object], path: Path | str
) -> Path:
    """Write the SNAP state take-up diagnostics artifact as strict JSON."""
    path = Path(path)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False))
    return path
