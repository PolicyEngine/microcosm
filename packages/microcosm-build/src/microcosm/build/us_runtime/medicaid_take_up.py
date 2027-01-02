"""Medicaid take-up: anchored count-calibration to CMS state snapshots.

policyengine-us gates ``medicaid_enrolled`` on ``is_medicaid_eligible`` and the
data-seeded ``takes_up_medicaid_if_eligible`` flag, which defaults to ``True``:
without a dataset value, enrollment mechanically equals eligibility (72.30M ==
72.30M in the published 2024 release — microcosm #170). Worse, weight
calibration targets ``medicaid_enrolled`` against CMS counts, so an all-True
flag forces the solver to shrink the *eligible* population toward enrollment
counts, biasing weights for everything correlated with Medicaid eligibility.

No administrative participation *rate* clears the take-up contract's
provenance bar (us-data's state rates were MACPAC enrollment over modeled
eligibility — a model-relative ratio), so this stage cites no rate. It follows
the native ACA stage pattern instead (``count_calibrated`` in the contract):

1. **Anchor**: persons reporting Medicaid coverage at interview
   (``has_medicaid_health_coverage_at_interview``, CPS ASEC) always take up.
   The CPS undercounts Medicaid against administrative counts, so the anchor
   is a floor, not the answer.
2. **Fill**: everyone else draws against an in-build state fill rate (CMS
   state enrollment over weighted modeled eligibles — computed transparently
   here, never cited as a sourced rate), then the assignment is greedily
   calibrated to the CMS state enrollment counts among eligible non-anchored
   persons (``calibrate_binary_assignment``), so unsaturated states hit their
   administrative count exactly up to unit-weight granularity.

Enrollment semantics are **point-in-time** (average month): the anchor is
interview-point coverage and the targets are month-tagged CMS snapshots
(``cms_medicaid.month2024_12.state_enrollment.*``), never ever-enrolled-in-year
counts — the Urban HIPSM convention (microcosm #332). Within-year churn is out
of scope. The anchor and target are different months of the same year (ASEC
reports coverage as of the ~February-April interview; the snapshot is
December): both are point-in-time stocks, and with 2024 enrollment declining
through the unwinding, spring reporters can exceed a December count in some
states — the gate's anchor-floor rule absorbs exactly that direction rather
than reading it as a calibration miss.

Two deliberate asymmetries with the ACA stage:

- **Off-domain persons keep their draw-based propensity** rather than being
  forced ``False``: the assign operation runs without an ``eligibility`` mask,
  so a person outside today's modeled eligibility carries a take-up value at
  the state fill rate. The engine's eligibility gate makes this invisible at
  baseline, but a reform that expands eligibility then enrolls newly eligible
  people at a plausible propensity instead of a silent zero. (Not a behavioral
  model — that is future utility-layer work; this only avoids hard-coding "no
  reform response" into the data.)
- **Saturation is recorded, not failed**: where the CMS count exceeds the
  modeled eligible weight, every eligible person enrolls and the state is
  reported ``saturated`` — an eligibility-undercount symptom (#170's -2.4%
  combined shortfall), distinct from the all-True landmine the gate exists to
  catch.

People whose only way into Medicaid is a buy-in for workers with disabilities
sign up against their own counts. States report few people in these programs
(22,659 in California in December 2024), but far more people qualify in the
model, and a saturated state would enroll all of them.
:func:`us_medicaid_buy_in_sign_ups` keeps every reporter, adds others in draw
order while the state's published count has room, and leaves the rest out with
the flag ``False``. The people it signs up enter the stage as anchors, so they
count toward the state's CMS total and everyone else fills what is left of it.
The flag has no route or year, so those left out also stay out under a reform
that gives them another way in. A state with such people and no published count
keeps the steps above, and the diagnostics list it.

CHIP is deliberately not assigned here: CMS ``total_chip_enrollment`` mixes
M-CHIP into a concept the model does not materialize (microcosm #321); CHIP
follows this pattern once the ledger splits the concepts.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.us_runtime.take_up import (
    _SOURCE_IDENTITY_COLUMNS,
    _stable_unit_draws,
)
from microcosm.calibrate import TargetRegistry, TargetSpec
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_MEDICAID_BUY_IN_CODE",
    "US_MEDICAID_BUY_IN_COUNTS_RESOURCE",
    "US_MEDICAID_ELIGIBLE_CODE",
    "US_MEDICAID_ENROLLMENT_SUBSTITUTIONS",
    "US_MEDICAID_ENROLLMENT_TARGET_ROLE",
    "US_MEDICAID_ENROLLMENT_TARGET_TABLE",
    "US_MEDICAID_ENROLLMENT_TOLERANCE",
    "US_MEDICAID_TAKE_UP_ANCHOR",
    "US_MEDICAID_TAKE_UP_STAGE",
    "US_MEDICAID_TAKE_UP_VARIABLE",
    "MedicaidEnrollmentSubstitution",
    "apply_us_medicaid_enrollment_substitutions",
    "split_us_medicaid_eligibility_codes",
    "us_medicaid_buy_in_counts",
    "us_medicaid_buy_in_sign_ups",
    "us_medicaid_source_person_table",
    "us_medicaid_take_up_diagnostics",
    "us_medicaid_take_up_gate",
    "with_us_medicaid_state_population_weights",
    "with_us_medicaid_take_up",
    "with_us_medicaid_take_up_rate",
    "write_us_medicaid_take_up_diagnostics",
]

US_MEDICAID_TAKE_UP_STAGE = "medicaid_take_up"
US_MEDICAID_TAKE_UP_VARIABLE = "takes_up_medicaid_if_eligible"
US_MEDICAID_TAKE_UP_ANCHOR = "has_medicaid_health_coverage_at_interview"
US_MEDICAID_ELIGIBILITY_COLUMN = "is_medicaid_eligible"
#: Person column: the workers' buy-in is the person's only way into Medicaid.
US_MEDICAID_BUY_IN_COLUMN = "medicaid_buy_in_only"

#: The eligibility run gives each person one code, the sum of these: eligible
#: in the build year, and the workers' buy-in is the only way in. The buy-in
#: code alone marks someone who qualifies only in a later year.
US_MEDICAID_ELIGIBLE_CODE = 1
US_MEDICAID_BUY_IN_CODE = 2

#: Published enrollment in each state's workers' buy-in, with its date, what it
#: covers and its source.
US_MEDICAID_BUY_IN_COUNTS_RESOURCE = (
    "microcosm.build.us_runtime.data/medicaid_workers_buy_in_enrollment.json"
)
US_MEDICAID_ENROLLMENT_TARGET_TABLE = "cms_medicaid_enrollment_by_state"

#: The ``target_role`` the CMS state Medicaid enrollment specs carry; the
#: reviewed-substitution register keys on it to find the natural per-state
#: count specs and to rot-check a substitution against a backfilled month.
US_MEDICAID_ENROLLMENT_TARGET_ROLE = "medicaid_enrollment"

#: Relative miss tolerance for an unsaturated state's calibrated enrollment
#: against its CMS count. Greedy calibration overshoots by at most one unit
#: weight per state; the gate widens this to the state's largest person
#: weight where that exceeds 2%, so small-state granularity never reads as a
#: real calibration failure.
US_MEDICAID_ENROLLMENT_TOLERANCE = 0.02

_DRAW_COLUMN = "stable_person_draw"
_RATE_COLUMN = "medicaid_take_up_rate"


def _stable_person_draws(person: pd.DataFrame, *, seed: int) -> np.ndarray:
    """Seeded uniform draws keyed by stable source identity per person.

    Delegates to the seeded take-up stages' shared blake2b keying
    (:func:`microcosm.build.us_runtime.take_up._stable_unit_draws` at person
    grain) so support-channel clones of one source person draw together,
    reruns are bit-reproducible, and a future keying change lands in one
    place.
    """
    return _stable_unit_draws(
        person,
        id_column="person_id",
        seed=seed,
        variable=US_MEDICAID_TAKE_UP_VARIABLE,
    )


def split_us_medicaid_eligibility_codes(
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(eligible, buy_in_only)`` from the eligibility run's person codes."""
    codes = np.asarray(codes).astype(np.uint8)
    eligible = (codes & US_MEDICAID_ELIGIBLE_CODE) > 0
    buy_in_only = (codes & US_MEDICAID_BUY_IN_CODE) > 0
    return eligible, buy_in_only


def us_medicaid_buy_in_counts() -> dict[str, float]:
    """Each state's published workers' buy-in enrollment, by state FIPS code."""
    package, filename = US_MEDICAID_BUY_IN_COUNTS_RESOURCE.split("/")
    table = json.loads(files(package).joinpath(filename).read_text(encoding="utf-8"))
    return {state: float(row["count"]) for state, row in table["states"].items()}


def us_medicaid_buy_in_sign_ups(
    table: pd.DataFrame, counts: Mapping[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """``(signed_up, left_out)`` among the buy-in people of the counted states.

    Every one of them who reported Medicaid signs up, even above the state's
    count. Others follow in draw order while the count has room for their
    whole weight. A record too heavy for the room left is passed over, so the
    additions never pass the count or split a record.

    Args:
        table: The person-grain stage table, with the buy-in column.
        counts: The people each state's sign-ups may reach, by state FIPS code.
    """
    states = table["state_fips"].to_numpy()
    weights = table["person_weight"].to_numpy(dtype=np.float64)
    draws = table[_DRAW_COLUMN].to_numpy(dtype=np.float64)
    counted = table["state_fips"].isin(list(counts)).to_numpy()
    group = table[US_MEDICAID_BUY_IN_COLUMN].to_numpy(dtype=bool) & counted
    signed_up = group & table[US_MEDICAID_TAKE_UP_ANCHOR].to_numpy(dtype=bool)
    for state, count in counts.items():
        in_state = states == state
        room = float(count) - weights[signed_up & in_state].sum()
        others = np.flatnonzero(group & ~signed_up & in_state)
        for row in others[np.argsort(draws[others], kind="stable")]:
            if 0.0 < weights[row] <= room:
                signed_up[row] = True
                room = room - weights[row]
    return signed_up, group & ~signed_up


def us_medicaid_source_person_table(
    frame: Frame,
    *,
    is_medicaid_eligible: np.ndarray,
    state_fips: np.ndarray,
    seed: int,
    buy_in_only: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble the person-grain stage table the manifest operations consume.

    Engine-derived columns (eligibility, state) are supplied by the caller —
    the builder owns the simulation, this module owns assembly — and the
    reported-coverage anchor must already ride the person table (a CPS-carried
    column).

    Args:
        frame: A US-schema frame.
        is_medicaid_eligible: Person-aligned boolean eligibility from the
            engine (``is_medicaid_eligible`` materialized at person grain).
        state_fips: Person-aligned state FIPS codes (any numeric/str form;
            normalized to zero-padded two-char strings to match target rows).
        seed: Build-wide imputation seed for the stable draws.
        buy_in_only: Person-aligned flag for people whose only way into
            Medicaid is a workers' buy-in; nobody when it is left out.

    Raises:
        ValueError: If the frame is not US-schema, the anchor column is
            missing, or the supplied arrays do not align with the person
            table.
    """
    if frame.schema != US_SCHEMA:
        raise ValueError("US Medicaid take-up requires the US schema.")
    person = frame.table("person")
    count = len(person)
    if buy_in_only is None:
        buy_in_only = np.zeros(count, dtype=bool)
    if {len(is_medicaid_eligible), len(state_fips), len(buy_in_only)} != {count}:
        raise ValueError(
            "US Medicaid take-up inputs must align with the person table: "
            f"{count} persons, {len(is_medicaid_eligible)} eligibility values, "
            f"{len(state_fips)} state codes, {len(buy_in_only)} buy-in values."
        )
    if US_MEDICAID_TAKE_UP_ANCHOR not in person.columns:
        raise ValueError(
            f"US Medicaid take-up requires the {US_MEDICAID_TAKE_UP_ANCHOR!r} "
            "reported-coverage column on the person table."
        )

    columns = {
        "person_id": person["person_id"].to_numpy(),
        US_MEDICAID_TAKE_UP_ANCHOR: person[US_MEDICAID_TAKE_UP_ANCHOR]
        .fillna(False)
        .to_numpy(dtype=bool),
        US_MEDICAID_ELIGIBILITY_COLUMN: np.asarray(is_medicaid_eligible, dtype=bool),
        US_MEDICAID_BUY_IN_COLUMN: np.asarray(buy_in_only, dtype=bool),
        "state_fips": _normalize_state_fips(state_fips),
        "person_weight": np.asarray(
            frame.resolve_weights("person").values, dtype=np.float64
        ),
    }
    for column in _SOURCE_IDENTITY_COLUMNS:
        if column in person.columns:
            columns[column] = person[column].to_numpy()
    table = pd.DataFrame(columns)
    table[_DRAW_COLUMN] = _stable_person_draws(table, seed=seed)
    return table


def _normalize_state_fips(values: np.ndarray) -> np.ndarray:
    """Zero-padded two-char state codes from numeric or string input.

    Deliberately NOT named like the builder's ``_state_fips_text`` (which has
    different semantics — int coercion, bytes handling) so the two cannot be
    confused; missing values are refused rather than silently becoming the
    string ``'nan'`` and surfacing later as a states-without-targets gate
    failure.
    """
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError("US Medicaid take-up state_fips contains missing values.")
    text = series.astype(str).str.replace(r"\.0$", "", regex=True)
    return text.str.zfill(2).to_numpy()


def with_us_medicaid_take_up_rate(
    table: pd.DataFrame, state_targets: pd.DataFrame
) -> pd.DataFrame:
    """Derive the in-build state fill rate: CMS count over weighted eligibles.

    This mirrors the ACA stage's rate derivation and is an assignment prior,
    not a sourced participation rate — the calibration operation is what makes
    unsaturated states hit their count. The ratio is computed transparently
    in-build so the contract never records it as provenance (the doctrine's
    model-relative-ratio rule).
    """
    result = copy_for_pandas_writes(table)
    if state_targets.empty:
        result[_RATE_COLUMN] = 0.0
        return result
    _require_target_columns(state_targets)
    eligible = result[US_MEDICAID_ELIGIBILITY_COLUMN].fillna(False).astype(bool)
    weighted_eligible = (
        result.loc[eligible].groupby("state_fips")["person_weight"].sum().astype(float)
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
            "US Medicaid enrollment targets require columns "
            f"['state_fips', 'target']; missing {missing}."
        )


def _require_population_columns(state_population_targets: pd.DataFrame) -> None:
    missing = [
        column
        for column in ("state_fips", "population")
        if column not in state_population_targets
    ]
    if missing:
        raise ValueError(
            "US Medicaid state population targets require columns "
            f"['state_fips', 'population']; missing {missing}."
        )


def with_us_medicaid_state_population_weights(
    table: pd.DataFrame,
    state_population_targets: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Scale each state's stage person weights to its Census PEP population target.

    Pre-calibration weights carry only a national population factor, leaving
    individual states far from their Census resident population (for example,
    Texas at 51% of Census population in #1656). Dividing a full-population CMS
    Medicaid count by an underweighted state's modeled eligibles clips the fill
    rate to 1.0 and marks every person in the state ``takes_up_medicaid_if_eligible
    = True``. Scaling only the stage table's ``person_weight`` by each state's
    ``target_population / pre_calibration_population`` aligns the stage's
    denominator with the administrative count without mutating the release
    frame's household weights.
    """
    if state_population_targets.empty:
        raise ValueError(
            "US Medicaid state population scaling requires non-empty state "
            "population targets."
        )
    _require_population_columns(state_population_targets)
    normalized_targets = state_population_targets.copy(deep=True)
    normalized_targets["state_fips"] = _normalize_state_fips(
        normalized_targets["state_fips"].to_numpy()
    )
    duplicated = normalized_targets["state_fips"][
        normalized_targets["state_fips"].duplicated()
    ].unique()
    if len(duplicated):
        raise ValueError(
            "US Medicaid state population targets carry duplicate state rows "
            f"for state_fips {sorted(duplicated)}."
        )
    populations = pd.to_numeric(normalized_targets["population"], errors="coerce")
    invalid = populations.isna() | ~np.isfinite(populations) | (populations <= 0.0)
    if invalid.any():
        bad_states = sorted(normalized_targets.loc[invalid, "state_fips"].tolist())
        raise ValueError(
            "US Medicaid state population targets must be positive and finite; "
            f"invalid state_fips {bad_states}."
        )
    target_by_state = dict(
        zip(
            normalized_targets["state_fips"].tolist(),
            populations.astype(float).tolist(),
            strict=True,
        )
    )

    result = table.copy(deep=True)
    frame_states = sorted({str(state) for state in result["state_fips"].unique()})
    missing_states = sorted(set(frame_states) - set(target_by_state))
    if missing_states:
        raise ValueError(
            "US Medicaid state population targets are missing state(s) present "
            f"in the frame: {missing_states}."
        )

    weights = pd.to_numeric(result["person_weight"], errors="coerce")
    if weights.isna().any() or not np.isfinite(weights).all() or (weights < 0.0).any():
        raise ValueError(
            "US Medicaid take-up stage table requires finite non-negative "
            "person weights."
        )
    pre_cal_by_state = weights.groupby(result["state_fips"]).sum().astype(float)
    scaling: dict[str, dict[str, float]] = {}
    scale_map: dict[str, float] = {}
    for state in frame_states:
        pre_cal_pop = float(pre_cal_by_state.get(state, 0.0))
        if not math.isfinite(pre_cal_pop) or pre_cal_pop <= 0.0:
            raise ValueError(
                f"State {state!r} has non-positive pre-calibration person "
                f"weight {pre_cal_pop!r}; cannot scale to Census population."
            )
        target_pop = float(target_by_state[state])
        factor = target_pop / pre_cal_pop
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(
                f"State {state!r} produced invalid population scale factor "
                f"{factor!r} from target {target_pop!r} / pre-calibration "
                f"population {pre_cal_pop!r}."
            )
        scale_map[state] = factor
        scaling[state] = {
            "pre_calibration_population": pre_cal_pop,
            "target_population": target_pop,
            "population_scale_factor": factor,
        }

    factors = result["state_fips"].map(scale_map).to_numpy(dtype=np.float64)
    scaled_weights = weights.to_numpy(dtype=np.float64) * factors
    if not np.isfinite(scaled_weights).all() or (scaled_weights < 0.0).any():
        raise ValueError(
            "US Medicaid state population scaling produced non-finite or "
            "negative person weights."
        )
    result["person_weight"] = scaled_weights
    return result, scaling


def with_us_medicaid_take_up(
    frame: Frame,
    *,
    is_medicaid_eligible: np.ndarray,
    state_fips: np.ndarray,
    state_targets: pd.DataFrame,
    seed: int,
    buy_in_only: np.ndarray | None = None,
    substitutions: Sequence[dict[str, object]] = (),
    state_population_targets: pd.DataFrame | None = None,
) -> tuple[Frame, dict[str, object]]:
    """Assign ``takes_up_medicaid_if_eligible`` onto the frame's person table.

    Runs the ``medicaid_take_up`` manifest stage (anchor OR draw-under-rate,
    then greedy count-calibration among eligible non-anchored persons) and
    writes the flag back. The column is always recomputed — this stage owns
    it; a persisted landmine is repaired, not trusted.

    ``buy_in_only`` marks the people whose only way into Medicaid is a
    workers' buy-in. They sign up first, against the published buy-in counts
    (:func:`us_medicaid_buy_in_sign_ups`); the stage then runs with those
    signed up as anchors and without those left out.

    When ``state_population_targets`` is provided (Census PEP state resident
    populations, columns ``state_fips`` and ``population``), each state's
    stage-table person weights are scaled to its target population before fill
    rates and greedy calibration run (microcosm#1656). The returned frame keeps
    its original household weights untouched.

    ``substitutions`` are the reviewed CMS enrollment substitution records in
    effect (from :func:`apply_us_medicaid_enrollment_substitutions`); they are
    threaded into the diagnostics so the gate can rot-check them and the
    release artifact records them.

    Returns:
        The new frame and the release diagnostics payload
        (:func:`us_medicaid_take_up_diagnostics` of the assigned table).

    Raises:
        ValueError: If ``state_targets`` is empty or malformed — an empty
            feed would silently revert every state to anchored-only
            enrollment, so it refuses to run rather than degrade.
    """
    from microcosm.build.us_runtime import (  # local: package init owns the manifest
        US_SOURCE_MANIFEST,
        us_source_operation_handlers,
    )

    if state_targets.empty:
        raise ValueError(
            "US Medicaid take-up requires non-empty CMS state enrollment "
            "targets; an empty feed would ship anchored-only enrollment."
        )
    _require_target_columns(state_targets)
    table = us_medicaid_source_person_table(
        frame,
        is_medicaid_eligible=is_medicaid_eligible,
        state_fips=state_fips,
        seed=seed,
        buy_in_only=buy_in_only,
    )
    population_scaling: dict[str, dict[str, float]] | None = None
    weights_basis = "pre_calibration_design_weights"
    if state_population_targets is not None:
        table, population_scaling = with_us_medicaid_state_population_weights(
            table, state_population_targets
        )
        weights_basis = "state_population_scaled_pre_calibration_weights"
    # The rate is over everyone eligible, those left out below included, so
    # people outside modeled eligibility draw against the same rate as before.
    table = with_us_medicaid_take_up_rate(table, state_targets)
    signed_up, left_out = us_medicaid_buy_in_sign_ups(
        table, us_medicaid_buy_in_counts()
    )
    stage_table = table.assign(
        **{US_MEDICAID_TAKE_UP_ANCHOR: table[US_MEDICAID_TAKE_UP_ANCHOR] | signed_up}
    ).loc[~left_out]

    stage = US_SOURCE_MANIFEST.stage_map()[US_MEDICAID_TAKE_UP_STAGE]
    output = run_source_stage(
        stage,
        tables={
            "person": stage_table,
            US_MEDICAID_ENROLLMENT_TARGET_TABLE: state_targets,
        },
        operation_handlers=us_source_operation_handlers(),
        config=SourceRuntimeConfig(seed=seed),
    )

    assigned = (
        output.set_index("person_id")[US_MEDICAID_TAKE_UP_VARIABLE]
        .reindex(table["person_id"])
        .to_numpy()
    )
    if pd.isna(assigned[~left_out]).any():
        raise ValueError(
            "US Medicaid take-up stage output does not cover every person."
        )
    assigned = np.where(left_out, False, assigned).astype(bool)
    result = frame.with_columns("person", **{US_MEDICAID_TAKE_UP_VARIABLE: assigned})
    diagnostics = us_medicaid_take_up_diagnostics(
        table.assign(**{US_MEDICAID_TAKE_UP_VARIABLE: assigned}),
        state_targets,
        substitutions=substitutions,
        weights_basis=weights_basis,
        population_scaling=population_scaling,
    )
    return result, diagnostics


def us_medicaid_take_up_diagnostics(
    assigned: pd.DataFrame,
    state_targets: pd.DataFrame,
    *,
    substitutions: Sequence[dict[str, object]] = (),
    weights_basis: str = "pre_calibration_design_weights",
    population_scaling: Mapping[str, Mapping[str, float]] | None = None,
    stage_time: Mapping[str, object] | None = None,
    buy_in_counts: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """The #170 eligibility-to-enrollment surface, by state and nationally.

    ``assigned`` is the stage output table (person grain, carrying the flag,
    eligibility, anchor, weight, and state). Each state row records eligible
    weight, anchored-eligible weight, modeled enrollment (flag AND eligible —
    the engine's gate), the CMS target, the enrollment/eligibility ratio, the
    unclipped/clipped stage fill rate, off-domain (ineligible) take-up rate,
    and whether the state is ``saturated`` (target at or above reachable
    weight, so full enrollment is the calibrated answer, not a landmine).

    ``reachable_weight`` is the eligible weight without the workers' buy-in
    people a published count leaves out, whom the stage never draws, and
    ``kept_eligible_weight`` the part it cannot remove: the reporters, and the
    buy-in people signed up against a published count. The
    ``buy_in_*`` fields give the state's people whose only way into Medicaid
    is a workers' buy-in: all of them, those eligible in the build year (the
    rest qualify only in a later year), those who reported Medicaid, those
    signed up, and the count they were signed up against. ``buy_in_counts``
    is that count by state, the published ones when it is left out. A state
    with such people and no count is in ``buy_in_states_without_counts``.

    ``substitutions`` are the reviewed CMS enrollment substitution records
    (:func:`apply_us_medicaid_enrollment_substitutions`) in effect for this
    build. They ride the diagnostics so the gate can rot-check them and the
    release artifact records them.

    ``stage_time``, when attached to the post-calibration release payload,
    preserves the stage-time saturation, rate-clipping, and population-scaling
    surface inside ``us_medicaid_take_up.json`` (microcosm#1656).
    """
    eligible = assigned[US_MEDICAID_ELIGIBILITY_COLUMN].fillna(False).astype(bool)
    anchored = assigned[US_MEDICAID_TAKE_UP_ANCHOR].fillna(False).astype(bool)
    takes_up = assigned[US_MEDICAID_TAKE_UP_VARIABLE].fillna(False).astype(bool)
    weights = pd.to_numeric(assigned["person_weight"], errors="coerce").fillna(0.0)
    enrolled = takes_up & eligible
    if buy_in_counts is None:
        buy_in_counts = us_medicaid_buy_in_counts()
    buy_in = (
        assigned[US_MEDICAID_BUY_IN_COLUMN].fillna(False).astype(bool)
        if US_MEDICAID_BUY_IN_COLUMN in assigned
        else pd.Series(False, index=assigned.index)
    )
    counted = assigned["state_fips"].isin(list(buy_in_counts))
    reachable = eligible & ~(buy_in & counted & ~takes_up)
    # The stage can remove neither the reporters nor the buy-in people signed
    # up against a published count.
    kept = anchored | (buy_in & counted & takes_up)
    # The anchor is unmasked by design, so EVERY anchored reporter must carry
    # the flag — a person-level invariant the gate checks even in saturated
    # states, where aggregate comparisons cannot see a dropped anchor.
    anchor_violated = anchored & ~takes_up

    targets_by_state: dict[str, float] = {}
    if not state_targets.empty:
        _require_target_columns(state_targets)
        targets_by_state = (
            state_targets.groupby("state_fips")["target"].sum().astype(float).to_dict()
        )

    states = []
    for state, group in assigned.groupby("state_fips", sort=True):
        state_code = str(state)
        index = group.index
        eligible_weight = float(weights[index][eligible[index]].sum())
        reachable_weight = float(weights[index][reachable[index]].sum())
        enrolled_weight = float(weights[index][enrolled[index]].sum())
        anchored_eligible_weight = float(
            weights[index][(anchored & eligible)[index]].sum()
        )
        ineligible_mask = (~eligible)[index]
        ineligible_weight = float(weights[index][ineligible_mask].sum())
        ineligible_take_up_weight = float(
            weights[index][ineligible_mask & takes_up[index]].sum()
        )
        target = targets_by_state.get(state_code)
        saturated = target is not None and target >= reachable_weight
        raw_rate = (
            float(target / eligible_weight)
            if target is not None and eligible_weight > 0
            else None
        )
        if raw_rate is not None and not math.isfinite(raw_rate):
            raw_rate = None
        fill_rate_unclipped = raw_rate
        if raw_rate is not None:
            fill_rate_clipped: float | None = float(min(max(raw_rate, 0.0), 1.0))
        elif target is not None:
            # Matches with_us_medicaid_take_up_rate: non-finite / zero-eligible
            # ratios fall back to 0.0 rather than clipping to 1.0.
            fill_rate_clipped = 0.0
        else:
            fill_rate_clipped = None
        row: dict[str, object] = {
            "state_fips": state_code,
            "target": target,
            "eligible_weight": eligible_weight,
            "reachable_weight": reachable_weight,
            "anchored_eligible_weight": anchored_eligible_weight,
            "kept_eligible_weight": float(
                weights[index][(kept & eligible)[index]].sum()
            ),
            "enrolled_weight": enrolled_weight,
            "enrollment_to_eligibility_ratio": (
                enrolled_weight / eligible_weight if eligible_weight > 0 else None
            ),
            "fill_rate_unclipped": fill_rate_unclipped,
            "fill_rate_clipped": fill_rate_clipped,
            "ineligible_weight": ineligible_weight,
            "ineligible_take_up_weight": ineligible_take_up_weight,
            "ineligible_take_up_rate": (
                ineligible_take_up_weight / ineligible_weight
                if ineligible_weight > 0
                else None
            ),
            "saturated": bool(saturated),
            "anchored_not_taking_up_count": int(anchor_violated[index].sum()),
            # Greedy calibration lands within one person of the count;
            # the gate uses this to size the granularity allowance.
            "max_person_weight": float(weights[index].max()) if len(index) else 0.0,
            "buy_in_weight": float(weights[index][buy_in[index]].sum()),
            "buy_in_eligible_weight": float(
                weights[index][(buy_in & eligible)[index]].sum()
            ),
            "buy_in_reported_weight": float(
                weights[index][(buy_in & anchored)[index]].sum()
            ),
            "buy_in_signed_up_weight": float(
                weights[index][(buy_in & takes_up)[index]].sum()
            ),
            "buy_in_count": buy_in_counts.get(state_code),
        }
        if population_scaling is not None and state_code in population_scaling:
            row.update(
                {
                    str(key): float(val)
                    for key, val in population_scaling[state_code].items()
                }
            )
        states.append(row)

    total_eligible = float(weights[eligible].sum())
    total_enrolled = float(weights[enrolled].sum())
    saturated_states = sorted(row["state_fips"] for row in states if row["saturated"])
    clipped_rate_states = sorted(
        row["state_fips"]
        for row in states
        if row["fill_rate_unclipped"] is not None
        and float(row["fill_rate_unclipped"]) > 1.0
    )
    payload: dict[str, object] = {
        "schema_version": 1,
        "classification": "release_diagnostics",
        "issues": ["microcosm#331", "microcosm#170", "microcosm#332", "microcosm#1656"],
        "variable": US_MEDICAID_TAKE_UP_VARIABLE,
        "anchor": US_MEDICAID_TAKE_UP_ANCHOR,
        "enrollment_semantics": "point_in_time_monthly_snapshot",
        "target_table": US_MEDICAID_ENROLLMENT_TARGET_TABLE,
        "weights_basis": str(weights_basis),
        "national": {
            "eligible_weight": total_eligible,
            "enrolled_weight": total_enrolled,
            "enrollment_to_eligibility_ratio": (
                total_enrolled / total_eligible if total_eligible > 0 else None
            ),
            "target_total": float(sum(targets_by_state.values()))
            if targets_by_state
            else None,
            "anchored_not_taking_up_count": int(anchor_violated.sum()),
            "saturated_state_count": len(saturated_states),
        },
        "states": states,
        "states_without_targets": sorted(
            {str(s) for s in assigned["state_fips"].unique()} - set(targets_by_state)
        ),
        "saturated_states": saturated_states,
        "clipped_rate_states": clipped_rate_states,
        "buy_in_counts_asset": US_MEDICAID_BUY_IN_COUNTS_RESOURCE,
        "buy_in_states_without_counts": sorted(
            assigned.loc[buy_in & ~counted, "state_fips"].astype(str).unique()
        ),
        "medicaid_enrollment_substitutions": [dict(record) for record in substitutions],
    }
    if stage_time is not None:
        payload["stage_time"] = dict(stage_time)
    return payload


def us_medicaid_take_up_gate(
    diagnostics: dict[str, object],
    *,
    tolerance: float = US_MEDICAID_ENROLLMENT_TOLERANCE,
) -> GateResult:
    """Require a non-degenerate, count-faithful Medicaid take-up surface.

    Fails when:

    - any state has no CMS enrollment target (a feed hole would silently
      revert that state to anchored-only enrollment);
    - any state carries a positive CMS count with zero modeled-eligible
      weight — an eligibility-feed collapse. Such a state classifies as
      ``saturated`` (the count trivially exceeds zero eligibility), so
      without this check it would skip the count checks and ship silently
      wrong;
    - any anchored reporter lost the flag — a person-level invariant checked
      in EVERY state, saturated or not (aggregate comparisons cannot see a
      dropped anchor once calibration back-fills to the count);
    - a state with a published buy-in count signs up more of its buy-in people
      than both that count and their own reports allow, saturated or not;
    - an unsaturated state enrolls everyone it can reach (its eligibles, less
      the workers' buy-in people a published count leaves out) when the
      floor (CMS count or kept weight, whichever is higher) sits meaningfully
      below that — the #170 landmine. Full enrollment explained by
      kept weight or by a floor within granularity of that weight is a
      legitimate calibrated outcome, not a landmine;
    - an unsaturated state misses its floor by more than the granularity
      allowance (``tolerance`` relative, widened to one person weight where
      that is larger — greedy calibration lands within one person).

    Saturated states (CMS count at or above reachable weight) skip the
    count checks: there, full enrollment IS the calibrated answer and the
    shortfall is an eligibility-undercount question outside this stage's
    scope.

    Finally, the gate enforces the anti-rot half of the reviewed-substitution
    register (:func:`apply_us_medicaid_enrollment_substitutions`): a
    substitution whose substituted-for month has since been backfilled by CMS
    (``stale``) fails the gate, so a reviewed substitution cannot outlive its
    justification (the #286 stale-exclusion doctrine).
    """
    failures: list[str] = []
    states = diagnostics.get("states", [])
    missing = diagnostics.get("states_without_targets", [])
    if missing:
        failures.append(
            f"states without CMS enrollment targets: {missing} — the feed is "
            "incomplete; those states would ship anchored-only enrollment."
        )
    for row in states:
        state = row["state_fips"]
        target = row["target"]
        violations = int(row.get("anchored_not_taking_up_count", 0))
        if violations:
            failures.append(
                f"state {state}: {violations} anchored reporter(s) lost the "
                "flag; the reported-coverage anchor was not preserved."
            )
        buy_in_count = row.get("buy_in_count")
        if buy_in_count is not None:
            signed_up = float(row["buy_in_signed_up_weight"])
            reported = float(row["buy_in_reported_weight"])
            allowed = max(float(buy_in_count), reported)
            if signed_up > allowed and not math.isclose(signed_up, allowed):
                failures.append(
                    f"state {state}: {signed_up:.0f} workers' buy-in people "
                    f"signed up, above both the buy-in count "
                    f"{buy_in_count:.0f} and the {reported:.0f} who reported "
                    "Medicaid."
                )
        if target is not None and target > 0 and float(row["eligible_weight"]) <= 0:
            failures.append(
                f"state {state}: CMS count {target:.0f} with zero "
                "modeled-eligible weight — the eligibility feed collapsed; "
                "its saturated classification is a division artifact, not a "
                "calibrated answer."
            )
            continue
        if target is None or row["saturated"]:
            continue
        reachable_weight = float(row["reachable_weight"])
        enrolled_weight = float(row["enrolled_weight"])
        kept_weight = float(row["kept_eligible_weight"])
        max_person_weight = float(row.get("max_person_weight", 0.0))
        # An unsaturated state's floor is the weight the stage keeps: when
        # reported coverage and buy-in sign-ups already exceed the CMS count,
        # calibration cannot remove those persons (by design) and the count is
        # unreachable downward.
        floor = max(float(target), kept_weight)
        granularity = max(tolerance * reachable_weight, max_person_weight)
        if (
            reachable_weight > 0
            and enrolled_weight >= reachable_weight
            and floor < reachable_weight - granularity
        ):
            failures.append(
                f"state {state}: enrollment equals the reachable weight "
                f"{reachable_weight:.0f} while the floor {floor:.0f} sits "
                "below it — the universal-take-up landmine (#170)."
            )
            continue
        allowed_miss = max(tolerance * floor, max_person_weight)
        if floor > 0 and abs(enrolled_weight - floor) > allowed_miss:
            failures.append(
                f"state {state}: enrolled weight {enrolled_weight:.0f} misses "
                f"the CMS count {target:.0f} (floor {floor:.0f}) by more than "
                f"the granularity allowance {allowed_miss:.0f}."
            )
    for record in diagnostics.get("medicaid_enrollment_substitutions", []):
        if record.get("stale"):
            failures.append(
                f"state {record['state_fips']}: the reviewed Medicaid "
                f"enrollment substitution ({record['issue']}) is stale — CMS "
                f"now reports a genuine {record['substituted_for_source_period']}"
                " count, so the nearest-prior-month substitution "
                f"({record['substitute_source_record_id']}) has outlived its "
                "justification and must be removed from the register."
            )
    return GateResult(
        name="medicaid_take_up",
        passed=not failures,
        failures=tuple(failures),
        details=diagnostics,
    )


@dataclass(frozen=True)
class MedicaidEnrollmentSubstitution:
    """One reviewed CMS Medicaid enrollment substitution (microcosm #386).

    Maps a state whose point-in-time CMS enrollment snapshot is unreported at
    source to its nearest-prior reported month, so the count-calibration gate
    ships a cited administrative value instead of failing closed or silently
    degrading that state to anchored-only enrollment. No Ledger fact is
    synthesized: the substitution lives at the registry-compile/gate layer, is
    recorded in the compiled spec's metadata (so the release certification
    panel renders it) and in the take-up diagnostics.

    The register is anti-rot: a substitution applies only while its
    substituted-for month is genuinely absent (the unreported month's
    zero-valued CMS row compiles to no ``medicaid_enrollment`` spec). The
    moment CMS backfills a real count for that state-month, the natural spec
    reappears and :func:`us_medicaid_take_up_gate` fails on the now-stale
    entry — the substitution cannot outlive its justification.

    Attributes:
        state_fips: Zero-padded two-char state FIPS the substitution covers.
        substituted_for_source_record_id: The missing point-in-time Ledger
            fact (the unreported month) this stands in for.
        substituted_for_source_period: Source month of the missing fact
            (``"2024-12"``); the natural spec's reappearance at this state is
            what makes the entry stale.
        substitute_source_record_id: The nearest-prior-month Ledger fact the
            value is taken from.
        substitute_source_period: Source month of the substitute fact
            (``"2024-11"``).
        substitute_value: The substitute fact's administrative count, verified
            against the pinned Ledger source.
        reason: Why the substituted-for month is missing — quotes the CMS
            footnote.
        issue: Tracking issue (``"microcosm#386"``).
        state_name: The state's display name, reviewed with the entry. A feed
            that carries Chronicle labels gives every natural state spec a
            calibration hierarchy, and the substituted state has no fact in
            the substituted-for month to take a label from, so the register
            supplies it. It is never derived from the FIPS code.
    """

    state_fips: str
    substituted_for_source_record_id: str
    substituted_for_source_period: str
    substitute_source_record_id: str
    substitute_source_period: str
    substitute_value: float
    reason: str
    issue: str
    state_name: str = ""


#: The reviewed CMS Medicaid enrollment substitution register. Rhode Island is
#: the only hole in the pinned April-2026 CMS PI feed: its December-2024 Total
#: Medicaid Enrollment is reported as 0 under an "Unable to Provide Data"
#: footnote and never backfilled, so the point-in-time snapshot compiles to no
#: FIPS-44 ``medicaid_enrollment`` spec and the count-calibration gate fails
#: closed (microcosm#386, blocking the #368 Build J re-certification).
US_MEDICAID_ENROLLMENT_SUBSTITUTIONS: tuple[MedicaidEnrollmentSubstitution, ...] = (
    MedicaidEnrollmentSubstitution(
        state_fips="44",
        substituted_for_source_record_id=(
            "cms_medicaid.month2024_12.state_enrollment.ri.total_medicaid_enrollment"
        ),
        substituted_for_source_period="2024-12",
        substitute_source_record_id=(
            "cms_medicaid.month2024_11.state_enrollment.ri.total_medicaid_enrollment"
        ),
        substitute_source_period="2024-11",
        substitute_value=273_400.0,
        reason=(
            "CMS reports Rhode Island December 2024 Total Medicaid Enrollment "
            'as 0 with the footnote "Unable to Provide Data due to System '
            'Limitations" (pi-dataset-april-2026-release.csv, both the '
            "preliminary P/N and final U/Y rows); RI did not report the month "
            "and the April 2026 release still carries the footnoted 0. "
            "Substituted RI's nearest prior reported month, November 2024 "
            "(Total Medicaid Enrollment 273,400)."
        ),
        issue="microcosm#386",
        state_name="Rhode Island",
    ),
)


def apply_us_medicaid_enrollment_substitutions(
    registry: TargetRegistry,
    *,
    substitutions: Sequence[MedicaidEnrollmentSubstitution] = (
        US_MEDICAID_ENROLLMENT_SUBSTITUTIONS
    ),
) -> tuple[TargetRegistry, tuple[dict[str, object], ...]]:
    """Apply the reviewed CMS Medicaid enrollment substitution register.

    For each register entry whose substituted-for month is genuinely missing,
    injects a ``medicaid_enrollment`` :class:`~microcosm.calibrate.TargetSpec`
    for the state — the cited nearest-prior-month count, carrying the
    substitution provenance in its metadata so it flows into the compiled
    registry, the take-up target table, and the release certification panel.
    An entry whose substituted-for month has since compiled to a genuine
    per-state spec (CMS backfilled a real count) is marked ``stale`` and NOT
    injected; :func:`us_medicaid_take_up_gate` fails on it (the #286
    stale-exclusion doctrine, applied to a substitution register).

    A registry that carries no ``medicaid_enrollment`` state family at all
    (e.g. a diagnostic run whose targets omit the CMS enrollment facts) has
    nothing for the register to stand in — every entry is recorded
    ``applied=False, stale=False`` and injected nowhere. Medicaid-absence is
    not this register's failure to raise: the take-up stage's own empty-target
    guard (:func:`with_us_medicaid_take_up`) owns that condition.

    Returns:
        The augmented registry and one diagnostic record per register entry
        (consumed by the take-up gate and written to the release diagnostics).

    Raises:
        ValueError: If an active substitution's ``substitute_source_record_id``
            is not a well-formed CMS state-enrollment fact id (a malformed
            register entry, surfaced by :func:`_state_enrollment_record_id_parts`).
    """
    natural = _medicaid_enrollment_state_specs(registry)
    template = next(iter(natural.values()), None)
    specs = list(registry.specs)
    records: list[dict[str, object]] = []
    for substitution in substitutions:
        state_fips = substitution.state_fips.zfill(2)
        stale = state_fips in natural
        # `template is None` iff the registry has no natural medicaid_enrollment
        # state spec, so the substitution has no calibration shape to clone and
        # no family to stand in — inapplicable here, not injected and not stale.
        applied = not stale and template is not None
        records.append(
            {
                "state_fips": state_fips,
                "substituted_for_source_record_id": (
                    substitution.substituted_for_source_record_id
                ),
                "substituted_for_source_period": (
                    substitution.substituted_for_source_period
                ),
                "substitute_source_record_id": (
                    substitution.substitute_source_record_id
                ),
                "substitute_source_period": substitution.substitute_source_period,
                "substitute_value": float(substitution.substitute_value),
                "reason": substitution.reason,
                "issue": substitution.issue,
                "applied": applied,
                "stale": stale,
            }
        )
        if not applied:
            # Stale: CMS backfilled the substituted-for month, so the natural
            # spec is already in the registry — inject nothing (a second row
            # would be a duplicate state target) and let the gate fail on the
            # now-stale register entry. No family: nothing to substitute into.
            continue
        specs.append(_substituted_medicaid_enrollment_spec(template, substitution))
    return TargetRegistry(specs, country=registry.country), tuple(records)


def _medicaid_enrollment_state_specs(
    registry: TargetRegistry,
) -> dict[str, TargetSpec]:
    """Natural state-level ``medicaid_enrollment`` specs keyed by state FIPS.

    Prior substitutions (metadata ``medicaid_enrollment_substitution == 'true'``)
    are excluded so applying the register is idempotent and a substitution is
    rot-checked only against a genuine, CMS-reported per-state count.
    """
    specs: dict[str, TargetSpec] = {}
    for spec in registry.specs:
        metadata = spec.metadata
        if metadata.get("target_role") != US_MEDICAID_ENROLLMENT_TARGET_ROLE:
            continue
        if metadata.get("ledger_geography_level") != "state":
            continue
        if metadata.get("medicaid_enrollment_substitution") == "true":
            continue
        state_fips = metadata.get("state_fips")
        if state_fips:
            specs[str(state_fips).zfill(2)] = spec
    return specs


def _substituted_medicaid_enrollment_spec(
    template: TargetSpec,
    substitution: MedicaidEnrollmentSubstitution,
) -> TargetSpec:
    """A ``medicaid_enrollment`` spec standing in for an unreported month.

    Clones the calibration/materialization shape of an existing state's
    ``medicaid_enrollment`` spec (same base variable, measure mode,
    materializer, geography level, groupby dimension) so the substituted state
    calibrates and materializes identically, then re-points the state identity
    and value to the register's nearest-prior-month count and stamps the
    substitution provenance into the metadata. No Ledger fact is synthesized:
    the substituted value is the cited prior-month administrative count, and
    the spec is visibly marked ``medicaid_enrollment_substitution`` so the
    release certification panel can render it.
    """
    state_fips = substitution.state_fips.zfill(2)
    record_set_id, groupby_value_id = _state_enrollment_record_id_parts(
        substitution.substitute_source_record_id
    )
    name = (
        f"{substitution.substitute_source_record_id}.medicaid_enrollment_substitution"
    )
    metadata = dict(template.metadata)
    # Per-fact content-hash keys describe the template state's row; drop them
    # rather than stamp a neighbouring state's identity onto this one.
    for per_fact_key in (
        "ledger_fact_key",
        "ledger_aggregate_fact_key",
        "ledger_semantic_fact_key",
        "ledger_legacy_fact_key",
    ):
        metadata.pop(per_fact_key, None)
    metadata.update(
        {
            "state_fips": state_fips,
            "ledger_geography_id": f"0400000US{state_fips}",
            "ledger_layout_groupby_value_id": groupby_value_id,
            "ledger_layout_record_set_id": record_set_id,
            "ledger_source_record_id": substitution.substitute_source_record_id,
            "ledger_fact_period": substitution.substitute_source_period,
            "source_period": substitution.substitute_source_period,
            "medicaid_enrollment_substitution": "true",
            "substituted_for_source_record_id": (
                substitution.substituted_for_source_record_id
            ),
            "substituted_for_source_period": (
                substitution.substituted_for_source_period
            ),
            "substitution_reason": substitution.reason,
            "substitution_issue": substitution.issue,
        }
    )
    return replace(
        template,
        name=name,
        measure=name,
        value=float(substitution.substitute_value),
        metadata=metadata,
        hierarchy=_substituted_hierarchy(
            template,
            substitution,
            name=name,
            state_fips=state_fips,
            groupby_value_id=groupby_value_id,
        ),
    )


def _substituted_hierarchy(
    template: TargetSpec,
    substitution: MedicaidEnrollmentSubstitution,
    *,
    name: str,
    state_fips: str,
    groupby_value_id: str,
):
    """The template's calibration hierarchy, re-pointed at the substituted state.

    A feed without Chronicle labels compiles specs with no hierarchy, and the
    clone has none either. A labelled feed gives the template one whose target
    id is the template's own name, whose geography is the template's state and
    whose state dimension carries the template's value, so a plain ``replace``
    would stamp a neighbouring state onto this spec and then fail the
    registry's rule that a hierarchy's target id equals its spec name. The
    provider, category and target label are the family's and carry over; the
    geography, the state dimension and the target id are this state's. The
    state's label comes from the reviewed register entry, never from its FIPS
    code.
    """
    hierarchy = template.hierarchy
    if hierarchy is None:
        return None
    state_name = substitution.state_name.strip()
    if not state_name:
        raise ValueError(
            "Medicaid enrollment substitution for state FIPS "
            f"{state_fips!r} needs a reviewed state_name: the compiled family "
            "carries a calibration hierarchy, and the substituted state has "
            "no fact to take a label from."
        )
    template_value_id = template.metadata.get("ledger_layout_groupby_value_id")
    groupby_dimension = template.metadata.get("ledger_layout_groupby_dimension")
    # The template's rank is its own state's row in the CMS table, not the
    # substituted state's, so the substituted value carries no rank.
    dimensions = tuple(
        replace(
            dimension,
            value_id=groupby_value_id,
            value_label=state_name,
            value_rank=None,
        )
        if dimension.value_id == template_value_id
        and groupby_dimension in (None, "", dimension.id)
        else dimension
        for dimension in hierarchy.dimensions
    )
    return replace(
        hierarchy,
        geography=replace(
            hierarchy.geography,
            id=f"0400000US{state_fips}",
            label=state_name,
        ),
        dimensions=dimensions,
        target=replace(hierarchy.target, id=name),
    )


def _state_enrollment_record_id_parts(record_id: str) -> tuple[str, str]:
    """``(record_set_id, state groupby value id)`` from a CMS enrollment id.

    Ledger CMS state-enrollment fact ids are
    ``cms_medicaid.month{YYYY}_{MM}.state_enrollment.{state}.{measure}``; a
    malformed id fails loudly rather than stamping a misleading provenance.
    """
    parts = record_id.split(".")
    if len(parts) != 5 or parts[2] != "state_enrollment":
        raise ValueError(
            "Medicaid enrollment substitution source_record_id must look like "
            "'cms_medicaid.month{YYYY}_{MM}.state_enrollment.{state}.{measure}';"
            f" got {record_id!r}."
        )
    return ".".join(parts[:3]), parts[3]


def write_us_medicaid_take_up_diagnostics(
    payload: dict[str, object], path: Path | str
) -> Path:
    """Write the Medicaid take-up diagnostics artifact as strict JSON."""
    path = Path(path)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False))
    return path
