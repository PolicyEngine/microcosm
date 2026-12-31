"""SSI and Medicaid take-up for the ACS rows of the retained ACS local lane.

The ACS transfer leaves take-up draws to the runtime, and the local lane runs
neither the fiscal lane's ``ssi_take_up`` nor its ``medicaid_take_up`` stage.
Every ACS person therefore reached the engine pass with
``takes_up_ssi_if_eligible`` and ``takes_up_medicaid_if_eligible`` missing,
and the reviewed-null fill gave both the engine default, ``True``
(microcosm#1022): every ACS person the engine found eligible received SSI and
enrolled in Medicaid. With real SSI disability criteria on the ACS rows
(:mod:`~microcosm.build.us_runtime.acs_local_ssi_disability`), universal SSI
take-up overstates ACS SSI, and universal Medicaid take-up makes the state CMS
enrollment targets shrink the weights of eligible ACS persons instead of
selecting enrollees among them (the microcosm#170 bias).

This stage assigns both flags on ACS rows with the donor stages' own methods,
against what the donor rows leave of the donor stages' counts. It fills only
missing ACS cells; donor-spine values and any stored ACS value are kept.

- **Engine pre-pass.** Like the donor stages, both assignments read the
  engine: SSI candidates are ``uncapped_ssi > 0`` in December 2024 and the
  Medicaid domain is ``is_medicaid_eligible``. The caller supplies both as
  callables (:data:`EngineValues`) that receive a person mask and the
  take-up columns to set, by person ID; each builds its own view of the
  masked persons' whole households (the builder owns the views, the
  simulations and their household batching). The stage calls them first on
  the donor households, to measure what the donor rows already deliver, then
  on the ACS households. In the columns handed for the ACS households a
  missing take-up cell reads ``True``, and the Medicaid pass is handed the
  SSI flags just assigned, because
  SSI receipt is a Medicaid eligibility category
  (``is_ssi_recipient_for_medicaid``), exactly as the fiscal lane assigns SSI
  before Medicaid. From policyengine-us 2.180.7 ``is_medicaid_eligible``
  reads the children's Medicaid take-up: the adult group's child-coverage
  test (42 CFR 435.119(c)) counts a child's ``medicaid_enrolled``. The
  pre-pass can therefore count a caretaker as eligible only through a child
  whose cell reads ``True`` there; if the stage then assigns that child no
  take-up and the child has no other listed coverage, the final pass finds
  the caretaker ineligible (reviewed limitation
  ``acs_local_ssi_medicaid_take_up``, unmeasured, microcosm#2035).
- **Residual targets.** The donor H5's flags were drawn against the full SSA
  and CMS counts, and pool assembly then scaled every donor weight by
  ``1 - acs_share``. The donor rows therefore already deliver part of each
  count, and that part need not match the ACS rows' share of a band's or
  state's person weight (microcosm#1060 review). Each ACS target is the
  residual: the count minus the donor rows' pooled recipient weight in the
  same SSA age band or state, floored at zero. A donor recipient carries its
  stored flag and is an SSI candidate (for Medicaid, eligible with its own
  SSI flags) in the donor pre-pass, weighted by this frame's pre-calibration
  person weight. Donor plus ACS then carries the count before calibration
  moves any weight. Where the ACS capacity is below the residual every ACS
  candidate takes up and the shortfall is recorded; where ACS anchors alone
  exceed it the excess is recorded.
- **SSI** follows :mod:`~microcosm.build.us_runtime.ssi_take_up`. An ACS
  person with ``ssi_reported`` (the adjusted native ``SSIP``) above zero
  always takes SSI up, the ACS counterpart of the donor's ``SSI_VAL`` anchor,
  so reporters are a floor even above the residual. ``SSIP`` is asked from
  age 15, so a blank below 15 reads as no report and a blank at 15 or over is
  refused. Everyone else draws once against the band prior
  ``(residual - reporter floor) / (capacity - reporter floor)`` of
  :func:`~microcosm.build.us_runtime.ssi_take_up._band_prior`, measured on the
  ACS rows' candidate weight. In a saturated band (capacity at or below the
  residual) every open candidate takes up and non-candidates draw at the
  prior's reporter-rate fallback. All three SSA bands draw, as on the donor,
  and the under-18 band is fenced from grading exactly as the donor's
  delivery gate fences it.
- **Medicaid** runs the donor's ``medicaid_take_up`` manifest stage on the
  ACS rows against the residual state counts: anchors take up, everyone else
  draws against the in-build state fill rate, and the assignment is greedily
  calibrated to each state's residual among eligible non-anchored persons
  (every eligible person enrolls where the residual exceeds eligibility).
  The anchor is ACS ``HINS4 == 1``: "Medicaid, Medical Assistance, or any
  kind of government-assistance plan for those with low incomes or a
  disability". It also covers CHIP and state-funded plans, so it is broader
  than the ASEC's current-Medicaid anchor and is not forced wholesale. Where
  a state's anchored eligible weight exceeds its residual, each HINS4 record
  there stays anchored with probability residual / HINS4 anchored eligible
  weight, on its own keyed draw; a record not kept is an ordinary
  non-anchor, which can still draw or be calibrated in. The state's excess
  is recorded. The treatment is state-level because the CMS counts are:
  policyengine-us 2.145.3 gives CHIP its own ``takes_up_chip_if_eligible`` and
  makes CHIP eligibility exclusive of Medicaid eligibility, so HINS4 CHIP
  children already fall outside the measured (Medicaid-eligible) anchor
  mass, and the ledger has no child/adult split of the Medicaid counts to
  stratify against.
- **Draws** come from seeded blake2b uniforms on the donor stages' streams,
  keyed on ``acs_2024_1yr:SERIALNO:SPORDER``, so a person's draw depends only
  on the build seed and their own record. The HINS4 keep draw has a stream of
  its own.
- **Workers' buy-ins.** ACS persons whose only way into Medicaid is a buy-in
  for workers with disabilities sign up first, by the donor stage's rule
  (:func:`~microcosm.build.us_runtime.medicaid_take_up.us_medicaid_buy_in_sign_ups`),
  against what the donor rows' buy-in sign-ups leave of the state's published
  buy-in count. Their ``HINS4`` anchors are never thinned. Those signed up
  count toward the state's residual; the rest stay out of the stage. A state
  without a published count keeps the steps above.

The receipt records, per band and state, the count, the donor rows' pooled
contribution, the residual, the ACS capacity, the ACS assignment, the pooled
total and any shortfall or excess, and a digest of the ACS assignment.
:func:`acs_local_ssi_medicaid_take_up_signal_gate` grades both the flags and
the receipt.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.anchor_thinning import thin_anchors_to_residuals
from microcosm.build.gates import GateResult
from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.medicaid_take_up import (
    _DRAW_COLUMN as _MEDICAID_DRAW_COLUMN,
)
from microcosm.build.us_runtime.medicaid_take_up import (
    US_MEDICAID_BUY_IN_COLUMN,
    US_MEDICAID_ELIGIBILITY_COLUMN,
    US_MEDICAID_ENROLLMENT_TARGET_TABLE,
    US_MEDICAID_TAKE_UP_ANCHOR,
    US_MEDICAID_TAKE_UP_STAGE,
    US_MEDICAID_TAKE_UP_VARIABLE,
    _normalize_state_fips,
    _stable_person_draws,
    split_us_medicaid_eligibility_codes,
    us_medicaid_buy_in_counts,
    us_medicaid_buy_in_sign_ups,
    us_medicaid_take_up_diagnostics,
    us_medicaid_take_up_gate,
    with_us_medicaid_take_up_rate,
)
from microcosm.build.us_runtime.ssi_take_up import (
    US_SSI_TAKE_UP_AGE_TARGETS,
    US_SSI_TAKE_UP_ENFORCED_BAND_KEYS,
    US_SSI_TAKE_UP_OUTPUT_COLUMNS,
    _age_band_values,
    _band_prior,
    _normalize_targets,
    _stable_source_draw,
)
from microcosm.build.us_runtime.take_up_engine_view import placed_by_id
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_MEDICAID_ELIGIBILITY_DEFINITION",
    "ACS_LOCAL_MEDICAID_TAKE_UP_COLUMN",
    "ACS_LOCAL_SSI_CANDIDATE_DEFINITION",
    "ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS",
    "ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME",
    "ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE",
    "ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD",
    "ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS",
    "ACS_LOCAL_SSI_TAKE_UP_COLUMN",
    "EngineValues",
    "acs_local_ssi_medicaid_take_up_assignment",
    "acs_local_ssi_medicaid_take_up_signal_gate",
    "with_acs_local_ssi_medicaid_take_up",
    "with_recorded_acs_local_ssi_medicaid_take_up",
]

ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE = "microcosm#1022"
ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME = "acs_local_ssi_medicaid_take_up_signal"
ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD = (
    "donor_stage_methods_on_acs_rows_at_donor_residual_targets"
)
ACS_LOCAL_SSI_TAKE_UP_COLUMN = US_SSI_TAKE_UP_OUTPUT_COLUMNS[0]
ACS_LOCAL_MEDICAID_TAKE_UP_COLUMN = US_MEDICAID_TAKE_UP_VARIABLE
#: The person flags this stage owns on ACS rows.
ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS: tuple[str, ...] = (
    ACS_LOCAL_SSI_TAKE_UP_COLUMN,
    ACS_LOCAL_MEDICAID_TAKE_UP_COLUMN,
)
ACS_LOCAL_SSI_CANDIDATE_DEFINITION = "uncapped_ssi > 0 at 2024-12"
ACS_LOCAL_MEDICAID_ELIGIBILITY_DEFINITION = (
    "is_medicaid_eligible at 2024, with the ACS rows' SSI take-up assigned"
)

_SSI = ACS_LOCAL_SSI_TAKE_UP_COLUMN
_MEDICAID = ACS_LOCAL_MEDICAID_TAKE_UP_COLUMN
_AGE = "age"
#: Adjusted native ACS ``SSIP``: the SSI reporter anchor.
_REPORTED_SSI = "ssi_reported"
#: ``SSIP`` is asked of persons aged 15 and over.
_SSIP_MINIMUM_AGE = 15
#: ACS Medicaid/means-tested coverage item (1 yes, 2 no), asked of everyone.
_MEDICAID_COVERAGE = "HINS4"
_MEDICAID_COVERED = 1
_STATE = "state_fips"
_DRAW_KEY_FORMAT = f"{ACS_2024_1YR_SPINE}:SERIALNO:SPORDER"
_WEIGHTS_BASIS = "acs_rows_pre_calibration_frame_person_weights"
_TARGET_BASIS = (
    "each SSA band count and CMS state count minus the donor rows' pooled "
    "recipient weight there (stored flag x engine candidacy or eligibility on "
    "the donor households x pre-calibration frame person weight), floored at 0"
)
#: The HINS4 keep draw's own blake2b stream (microcosm#1060 review).
_HINS4_KEEP_STREAM = "acs_local_medicaid_hins4_anchor_keep"
_HINS4_TREATMENT = (
    "HINS4 == 1 anchors take up, except where a state's anchored eligible "
    "weight exceeds its residual: there each HINS4 record stays anchored with "
    "probability (residual - stored anchored weight) / HINS4 anchored eligible "
    "weight, on a keyed draw; a record not kept is an ordinary non-anchor. An "
    "anchor whose only way in is a workers' buy-in is always kept in a state "
    "with a published buy-in count"
)
_BAND_KEYS = tuple(band.key for band in US_SSI_TAKE_UP_AGE_TARGETS)
_BAND_NUMBERS = (
    "national_target",
    "donor_recipient_weight",
    "residual_target",
    "candidate_capacity",
    "reporter_candidate_floor",
    "selected_recipient_weight",
)
_STATE_NUMBERS = (
    "cms_count",
    "donor_enrolled_weight",
    "residual_target",
    "hins4_keep_probability",
)

#: The columns the stage reads of the frame, by table, besides each table's
#: ID, the person table's memberships and the person origin tag. It builds no
#: view of the rows: its engine callables do (:data:`EngineValues`).
ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "person": (
            _SSI,
            _MEDICAID,
            _AGE,
            _REPORTED_SSI,
            _MEDICAID_COVERAGE,
            "SPORDER",
        ),
        "household": ("SERIALNO", _STATE),
    }
)

#: The person columns the step copies for the ACS persons: their IDs and
#: households, besides the columns it reads, but no whole person row.
_ACS_ROW_COLUMNS: tuple[str, ...] = (
    "person_id",
    "person_household_id",
    *(
        column
        for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS["person"]
        if column != _AGE
    ),
)

#: An engine pre-pass over the households of the masked persons. The stage
#: hands a boolean mask over the frame's person rows and the person columns
#: to set on that view, each a Series indexed by ``person_id``, never a
#: frame; the callable builds the view from the frame it holds
#: (:func:`~microcosm.build.us_runtime.take_up_engine_view.take_up_engine_view`)
#: and returns one value per masked person, as a Series indexed by
#: ``person_id``. The stage places the values by person ID.
EngineValues = Callable[[np.ndarray, Mapping[str, pd.Series]], pd.Series]


def _boolean_cells(values: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(flags, present, invalid)`` of a nullable boolean column."""

    present = values.notna().to_numpy(dtype=bool)
    valid = present & values.isin([0, 1]).to_numpy(dtype=bool)
    flags = np.zeros(len(values), dtype=bool)
    flags[valid] = values[valid].astype(bool).to_numpy(dtype=bool)
    return flags, present, present & ~valid


def _numeric(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)


def _share(weights: np.ndarray, flags: np.ndarray) -> float:
    total = float(weights.sum())
    return float(weights[flags].sum()) / total if total > 0 else 0.0


def _finite(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    return number


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _filled(values: pd.Series, missing: np.ndarray, assigned: np.ndarray) -> pd.Series:
    if not missing.any():
        return values
    filled = values.astype(object)
    filled.loc[missing] = assigned[missing]
    return filled.astype(bool) if filled.notna().all() else filled


def _acs_draw_keys(household: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """``acs_2024_1yr:SERIALNO:SPORDER`` per ACS person; must be unique."""

    serial = rows["person_household_id"].map(
        household.set_index("household_id")["SERIALNO"]
    )
    order = pd.to_numeric(rows["SPORDER"], errors="coerce")
    if serial.isna().any() or order.isna().any():
        raise ValueError(
            "Every ACS person needs its household SERIALNO and its SPORDER to key "
            "the SSI and Medicaid take-up draws."
        )
    keys = (
        f"{ACS_2024_1YR_SPINE}:"
        + serial.astype(str)
        + ":"
        + order.astype(np.int64).astype(str)
    ).reset_index(drop=True)
    if keys.duplicated().any():
        raise ValueError(
            f"{int(keys.duplicated().sum())} ACS person draw key(s) repeat; "
            f"{_DRAW_KEY_FORMAT} must identify one person."
        )
    return keys.to_numpy(dtype=object)


def _ssi_reporters(rows: pd.DataFrame, age: np.ndarray) -> np.ndarray:
    """ACS persons with ``ssi_reported > 0``; a blank reads as none below 15."""

    raw = rows[_REPORTED_SSI]
    values = pd.to_numeric(raw, errors="coerce")
    invalid = raw.notna() & values.isna()
    if invalid.any() or not np.isfinite(values.fillna(0.0).to_numpy()).all():
        raise ValueError(
            f"ACS {_REPORTED_SSI} contains nonnumeric or nonfinite values; the SSI "
            "reporter anchor cannot be read."
        )
    blank = values.isna().to_numpy(dtype=bool) & (age >= _SSIP_MINIMUM_AGE)
    if blank.any():
        raise ValueError(
            f"{int(blank.sum())} ACS person(s) aged {_SSIP_MINIMUM_AGE} or over have "
            f"no {_REPORTED_SSI}; SSIP is asked from {_SSIP_MINIMUM_AGE}, so a blank "
            "there is not a report of no SSI."
        )
    return values.fillna(0.0).to_numpy(dtype=np.float64) > 0.0


def _checked_state_targets(state_targets: pd.DataFrame) -> pd.DataFrame:
    """One finite, nonnegative CMS count per zero-padded state code."""

    missing = [
        column for column in ("state_fips", "target") if column not in state_targets
    ]
    if missing:
        raise ValueError(
            "ACS Medicaid take-up state targets require columns "
            f"['state_fips', 'target']; missing {missing}."
        )
    if state_targets.empty:
        raise ValueError(
            "ACS Medicaid take-up requires CMS state enrollment targets; an empty "
            "table would leave ACS enrollment anchored-only."
        )
    table = pd.DataFrame(
        {
            "state_fips": _normalize_state_fips(state_targets["state_fips"].to_numpy()),
            "target": pd.to_numeric(state_targets["target"], errors="coerce"),
        }
    )
    if table["state_fips"].duplicated().any():
        raise ValueError(
            "ACS Medicaid take-up state targets repeat state(s) "
            f"{sorted(table.loc[table['state_fips'].duplicated(), 'state_fips'])}."
        )
    values = table["target"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("ACS Medicaid take-up state targets must be finite and >= 0.")
    return table


def _group_sums(
    groups: np.ndarray, weights: np.ndarray, selected: np.ndarray
) -> dict[str, float]:
    """The weight of the selected rows in each group (every group listed)."""

    table = pd.DataFrame(
        {
            "group": np.asarray(groups).astype(str),
            "weight": np.where(selected, weights, 0.0),
        }
    )
    sums = table.groupby("group", sort=True)["weight"].sum()
    return {str(group): float(value) for group, value in sums.items()}


def _donor_contribution(
    frame: Frame,
    donor: np.ndarray,
    *,
    bands: np.ndarray,
    state: np.ndarray,
    weights: np.ndarray,
    uncapped_ssi: EngineValues,
    medicaid_eligibility: EngineValues,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, int]]:
    """The donor rows' pooled SSI recipients by band, and their Medicaid
    enrollees and workers' buy-in sign-ups by state.

    A donor recipient carries its stored flag and is an SSI candidate
    (``uncapped_ssi > 0``) or Medicaid-eligible (with the donor's own SSI
    flags) when the engine evaluates the donor households: the product the
    engine gates receipt on. Each is summed on this frame's pre-calibration
    person weight, which pool assembly already scaled by ``1 - acs_share``.
    The callables are handed the donor mask and no column to set, so they
    evaluate the donor households with their stored cells.
    """

    counts = {"rows": int(donor.sum()), "ssi_candidate_rows": 0}
    counts["medicaid_eligible_rows"] = 0
    if not donor.any():
        return {}, {}, {}, counts
    rows = frame.table("person").loc[donor, ["person_id", _SSI, _MEDICAID]]
    ssi_flags, ssi_present, ssi_invalid = _boolean_cells(rows[_SSI])
    medicaid_flags, medicaid_present, medicaid_invalid = _boolean_cells(rows[_MEDICAID])
    incomplete = int((~ssi_present | ssi_invalid).sum()) + int(
        (~medicaid_present | medicaid_invalid).sum()
    )
    if incomplete:
        raise ValueError(
            f"{incomplete} donor SSI/Medicaid take-up cell(s) are missing or not "
            "boolean; the donor rows' pooled recipients set the ACS residual "
            "targets, so they must be complete."
        )
    person_ids = rows["person_id"].to_numpy()
    uncapped = _engine_values(
        uncapped_ssi, donor, {}, person_ids=person_ids, label="donor uncapped_ssi"
    ).astype(np.float64)
    candidate = uncapped > 0.0
    eligible, buy_in_only = split_us_medicaid_eligibility_codes(
        _engine_values(
            medicaid_eligibility,
            donor,
            {},
            person_ids=person_ids,
            label="donor Medicaid eligibility",
        )
    )
    donor_weights = weights[donor]
    counts["ssi_candidate_rows"] = int(candidate.sum())
    counts["medicaid_eligible_rows"] = int(eligible.sum())
    return (
        _group_sums(bands[donor], donor_weights, candidate & ssi_flags),
        _group_sums(state[donor], donor_weights, eligible & medicaid_flags),
        _group_sums(state[donor], donor_weights, buy_in_only & medicaid_flags),
        counts,
    )


def _engine_values(
    function: EngineValues,
    mask: np.ndarray,
    columns: Mapping[str, pd.Series],
    *,
    person_ids: np.ndarray,
    label: str,
) -> np.ndarray:
    """``function``'s values for the masked persons, placed by person ID in
    the order of ``person_ids`` (the masked persons, in frame order)."""

    values = placed_by_id(
        function(mask, columns),
        person_ids,
        label=f"The engine pre-pass's {label} values",
    )
    if values.dtype != np.bool_ and not np.isfinite(values.astype(np.float64)).all():
        raise ValueError(f"The engine pre-pass returned nonfinite {label} values.")
    return values


def _ssi_assignment(
    *,
    keys: np.ndarray,
    bands: np.ndarray,
    weights: np.ndarray,
    candidate: np.ndarray,
    reporter: np.ndarray,
    flags: np.ndarray,
    present: np.ndarray,
    targets: Mapping[str, float],
    donor: Mapping[str, float],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """ACS-aligned SSI flags and one diagnostics row per SSA band.

    Each band's target is its SSA count minus the donor rows' pooled
    recipient weight, floored at zero. Stored cells are kept (a stored
    ``True`` counts toward the floor, a stored ``False`` leaves the
    capacity); a missing reporter takes up, even above the residual; every
    other missing cell draws once against its band prior. Where the capacity
    cannot reach the residual, every open candidate takes up and the
    shortfall is recorded.
    """

    missing = ~present
    fixed_true = (present & flags) | (missing & reporter)
    open_rows = missing & ~reporter
    assigned = np.where(present, flags, reporter)
    draws = np.ones(len(keys), dtype=np.float64)
    if open_rows.any():
        draws[open_rows] = [
            _stable_source_draw(str(key), seed=int(seed)) for key in keys[open_rows]
        ]
    rows: list[dict[str, Any]] = []
    for definition in US_SSI_TAKE_UP_AGE_TARGETS:
        key = definition.key
        in_band = bands == key
        target = float(targets[key])
        donor_weight = float(donor.get(key, 0.0))
        residual = max(target - donor_weight, 0.0)
        candidates = in_band & candidate
        capacity = float(weights[candidates & (fixed_true | open_rows)].sum())
        floor = float(weights[candidates & fixed_true].sum())
        prior = _band_prior(residual, capacity, floor)
        drawing = in_band & open_rows
        assigned[drawing] = draws[drawing] < prior
        saturated = bool(capacity <= residual)
        all_candidates = saturated and floor < residual
        if all_candidates:
            # The capacity cannot reach the residual: every open candidate
            # takes up; non-candidates keep the prior's reporter-rate fallback.
            assigned[drawing & candidate] = True
        delivered = float(weights[candidates & assigned].sum())
        pooled = donor_weight + delivered
        rows.append(
            {
                "age_band": key,
                "label": definition.label,
                "enforced": key in US_SSI_TAKE_UP_ENFORCED_BAND_KEYS,
                "national_target": target,
                "donor_recipient_weight": donor_weight,
                "donor_share_of_target": donor_weight / target,
                "residual_target": residual,
                "acs_person_rows": int(in_band.sum()),
                "candidate_rows": int(candidates.sum()),
                "reporter_rows": int((in_band & reporter).sum()),
                "drawn_rows": int(drawing.sum()),
                "candidate_capacity": capacity,
                "reporter_candidate_floor": floor,
                "assignment_prior": float(prior),
                "all_candidates_assigned": all_candidates,
                "selected_recipient_weight": delivered,
                "relative_error": (
                    (delivered - residual) / residual if residual > 0 else None
                ),
                "pooled_recipient_weight": pooled,
                "pooled_relative_error": (pooled - target) / target,
                "saturated": saturated,
                "capacity_shortfall": max(residual - capacity, 0.0),
                "anchor_excess": max(floor - residual, 0.0),
                "donor_excess": max(donor_weight - target, 0.0),
            }
        )
    return assigned, rows


def _medicaid_assignment(
    *,
    person_ids: np.ndarray,
    keys: np.ndarray,
    state: np.ndarray,
    weights: np.ndarray,
    eligible: np.ndarray,
    buy_in_only: np.ndarray,
    anchor: np.ndarray,
    flags: np.ndarray,
    present: np.ndarray,
    state_targets: pd.DataFrame,
    donor: Mapping[str, float],
    donor_buy_in: Mapping[str, float],
    seed: int,
    substitutions: Sequence[Mapping[str, object]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """ACS-aligned Medicaid flags, the donor stage's diagnostics and the
    per-state residual accounting.

    Each state's target is its CMS count minus the donor rows' pooled
    enrollment, floored at zero. A missing cell with ``HINS4 == 1`` anchors,
    but where the state's anchored eligible weight exceeds that residual each
    such record stays anchored with probability (residual - stored anchored
    weight) / HINS4 anchored eligible weight, on its own keyed draw (the
    shared rule, :func:`~microcosm.build.anchor_thinning.thin_anchors_to_residuals`).
    The ``medicaid_take_up`` manifest stage then runs on the ACS rows whose cell
    is missing or stored ``True`` (a stored ``False`` stays out of the
    stage), with the kept HINS4 records and stored ``True`` cells as the
    preserved anchor.

    ACS persons whose only way in is a workers' buy-in are set first, against
    the published buy-in counts less the donor rows' buy-in sign-ups. Those
    signed up are anchors, and count as stored weight in the probability
    above. The others are left out of the stage.
    """

    from microcosm.build.us_runtime import (  # local: package init owns the manifest
        US_SOURCE_MANIFEST,
        us_source_operation_handlers,
    )

    codes = state_targets["state_fips"].astype(str).to_numpy()
    counts = state_targets["target"].to_numpy(dtype=np.float64)
    donor_weight = np.array([float(donor.get(code, 0.0)) for code in codes])
    residual = np.maximum(counts - donor_weight, 0.0)
    stage_targets = pd.DataFrame({"state_fips": codes, "target": residual})

    missing = ~present
    stored_true = present & flags
    hins4 = missing & anchor
    table = pd.DataFrame(
        {
            "person_id": person_ids,
            US_MEDICAID_TAKE_UP_ANCHOR: stored_true | hins4,
            US_MEDICAID_ELIGIBILITY_COLUMN: eligible,
            US_MEDICAID_BUY_IN_COLUMN: buy_in_only & (missing | flags),
            "state_fips": state,
            "person_weight": weights,
            _MEDICAID_DRAW_COLUMN: _stable_person_draws(
                pd.DataFrame({"person_id": keys}), seed=int(seed)
            ),
        }
    )
    buy_in_counts = {
        code: max(count - float(donor_buy_in.get(code, 0.0)), 0.0)
        for code, count in us_medicaid_buy_in_counts().items()
    }
    signed_up, left_out = us_medicaid_buy_in_sign_ups(table, buy_in_counts)
    buy_in = signed_up | left_out
    staged = (missing | flags) & ~left_out
    thinning = thin_anchors_to_residuals(
        groups=state,
        weights=weights,
        counted=eligible,
        fixed=stored_true | signed_up,
        anchors=hins4 & ~buy_in,
        residuals=dict(zip(codes, residual, strict=True)),
        keys=keys,
        seed=int(seed),
        stream=_HINS4_KEEP_STREAM,
    )
    stored_weight, hins4_weight = thinning.fixed_mass, thinning.anchor_mass
    keep, kept = thinning.keep_probability, thinning.kept | (hins4 & buy_in)
    table[US_MEDICAID_TAKE_UP_ANCHOR] = stored_true | kept
    fixed_true = stored_true | kept | signed_up
    # The rate is over everyone eligible, those left out included, as in the
    # donor stage.
    rated = with_us_medicaid_take_up_rate(
        table.assign(**{US_MEDICAID_TAKE_UP_ANCHOR: fixed_true}).loc[staged | left_out],
        stage_targets,
    )
    stage_table = rated.loc[~left_out[staged | left_out]]
    stage = US_SOURCE_MANIFEST.stage_map()[US_MEDICAID_TAKE_UP_STAGE]
    output = run_source_stage(
        stage,
        tables={
            "person": stage_table,
            US_MEDICAID_ENROLLMENT_TARGET_TABLE: stage_targets,
        },
        operation_handlers=us_source_operation_handlers(),
        config=SourceRuntimeConfig(seed=int(seed)),
    )
    staged_flags = (
        output.set_index("person_id")[US_MEDICAID_TAKE_UP_VARIABLE]
        .reindex(stage_table["person_id"])
        .to_numpy()
    )
    if pd.isna(staged_flags).any():
        raise ValueError(
            "The medicaid_take_up stage output does not cover every staged ACS person."
        )
    assigned = np.where(present, flags, False)
    fill = np.zeros(len(assigned), dtype=bool)
    fill[staged] = missing[staged]
    assigned[fill] = staged_flags.astype(bool)[missing[staged]]
    diagnostics = us_medicaid_take_up_diagnostics(
        table.assign(**{US_MEDICAID_TAKE_UP_VARIABLE: assigned}).loc[staged | left_out],
        stage_targets,
        substitutions=[dict(record) for record in substitutions],
        weights_basis=_WEIGHTS_BASIS,
        buy_in_counts=buy_in_counts,
    )
    diagnostics["anchor"] = (
        f"ACS {_MEDICAID_COVERAGE} == {_MEDICAID_COVERED} (Medicaid, Medical "
        "Assistance, or any government-assistance plan for those with low incomes "
        "or a disability), kept with a keyed probability where the state's "
        "anchored eligible weight exceeds its residual"
    )
    diagnostics["issues"] = [
        *diagnostics.get("issues", []),
        ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE,
    ]
    ones = np.ones(len(assigned), dtype=np.float64)
    capacity = _group_sums(state, weights, eligible & staged)
    enrolled = _group_sums(state, weights, eligible & assigned)
    kept_weight = _group_sums(state, weights, eligible & fixed_true)
    hins4_rows = _group_sums(state, ones, hins4)
    thinned_rows = _group_sums(state, ones, hins4 & ~kept)
    rows: list[dict[str, Any]] = []
    for code, count, donor_value, target in zip(
        codes, counts, donor_weight, residual, strict=True
    ):
        anchored = stored_weight.get(code, 0.0) + hins4_weight.get(code, 0.0)
        acs_enrolled = enrolled.get(code, 0.0)
        pooled = float(donor_value) + acs_enrolled
        rows.append(
            {
                "state_fips": str(code),
                "cms_count": float(count),
                "donor_enrolled_weight": float(donor_value),
                "donor_share_of_target": (
                    float(donor_value) / float(count) if count > 0 else None
                ),
                "residual_target": float(target),
                "acs_eligible_weight": capacity.get(code, 0.0),
                "anchored_eligible_weight": anchored,
                "anchor_excess": max(anchored - float(target), 0.0),
                "hins4_keep_probability": keep[code],
                "hins4_anchor_rows": int(hins4_rows.get(code, 0.0)),
                "hins4_thinned_rows": int(thinned_rows.get(code, 0.0)),
                "kept_anchor_eligible_weight": kept_weight.get(code, 0.0),
                "acs_enrolled_weight": acs_enrolled,
                "pooled_enrolled_weight": pooled,
                "pooled_relative_error": (
                    (pooled - float(count)) / float(count) if count > 0 else None
                ),
                "capacity_shortfall": max(float(target) - capacity.get(code, 0.0), 0.0),
                "donor_excess": max(float(donor_value) - float(count), 0.0),
                "donor_buy_in_weight": float(donor_buy_in.get(code, 0.0)),
            }
        )
    return assigned, {
        "hins4_treatment": _HINS4_TREATMENT,
        "hins4_keep_stream": _HINS4_KEEP_STREAM,
        "hins4_anchor_rows": int(hins4.sum()),
        "hins4_thinned_rows": int((hins4 & ~kept).sum()),
        "thinned_states": sorted(code for code, value in keep.items() if value < 1.0),
        "state_targets": rows,
        "staged_rows": int(staged.sum()),
        "stored_false_rows_kept": int((present & ~flags).sum()),
        "diagnostics": _json_ready(diagnostics),
    }


def _assignment_sha256(
    person_ids: np.ndarray, ssi: np.ndarray, medicaid: np.ndarray
) -> str:
    """Digest of the ACS persons' two take-up flags, to prove two passes agree."""

    table = pd.DataFrame(
        {
            "person_id": np.asarray(person_ids),
            _SSI: np.asarray(ssi, dtype=bool),
            _MEDICAID: np.asarray(medicaid, dtype=bool),
        }
    )
    hashed = pd.util.hash_pandas_object(table, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def with_acs_local_ssi_medicaid_take_up(
    frame: Frame,
    *,
    seed: int,
    ssi_band_targets: Mapping[str, float],
    medicaid_state_targets: pd.DataFrame,
    uncapped_ssi: EngineValues,
    medicaid_eligibility: EngineValues,
    acs_local_ssi_band_relative_tolerance: float,
    medicaid_substitutions: Sequence[Mapping[str, object]] = (),
) -> tuple[Frame, dict[str, Any]]:
    """Fill missing ACS-row SSI and Medicaid take-up; keep every other cell.

    Args:
        frame: The local lane's multispine US frame, after the income, SSI
            disability-criteria and SNAP/TANF take-up stages. Its person
            table must carry complete origin tags, both take-up columns,
            ``age`` on every row, ``ssi_reported``, ``HINS4`` and ``SPORDER``;
            its household table ``SERIALNO`` and ``state_fips``. ACS persons
            must fill whole households.
        seed: The build seed for the draws.
        ssi_band_targets: The SSA federal-payment recipient counts per age
            band (``under_18``, ``18_64``, ``65_plus``), as the fiscal lane
            reads them from the calibration registry.
        medicaid_state_targets: CMS state Medicaid enrollment counts
            (``state_fips``, ``target``), after reviewed substitutions.
        uncapped_ssi: Returns December 2024 ``uncapped_ssi`` for every
            masked person (:data:`EngineValues`): first the donor households
            (their stored flags, no column handed), then the ACS households
            (both take-up columns handed, missing cells reading ``True``).
        medicaid_eligibility: Returns the national run's Medicaid eligibility
            code (2024 ``is_medicaid_eligible``, and whether a workers' buy-in
            is the only way in; a plain boolean reads as eligibility) for every
            masked person: the donor households with their own SSI flags,
            then the ACS households, handed the SSI take-up now assigned and
            the same Medicaid take-up as the SSI pass.
        acs_local_ssi_band_relative_tolerance: The relative tolerance within
            which an enforced SSI band whose prior was count-truthful must
            deliver its residual count, as the SSI and Medicaid take-up
            entries of ``us/checks.json`` declare it. The receipt records it;
            it moves no draw.
        medicaid_substitutions: The reviewed CMS substitution records in
            effect, for the donor gate's staleness check.

    Returns:
        The frame with filled ACS cells and a JSON-ready receipt, including
        each band's and state's donor contribution, residual, shortfall and
        excess, and a digest of the ACS assignment.

    Raises:
        ValueError: If the frame is not US-schema, origin tags or a required
            column are missing, an ACS household holds a non-ACS person, a
            donor take-up cell is missing, an ACS row lacks what its draw or
            anchor reads, the targets are malformed, or an engine callable
            returns values that are not one per masked person by person ID.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS local SSI/Medicaid take-up requires the US schema.")
    person = frame.table("person")
    household = frame.table("household")
    tag = spine_column("person")
    if tag not in person or person[tag].isna().any():
        raise ValueError(
            f"ACS local SSI/Medicaid take-up requires complete origin tags: {tag}."
        )
    absent = [
        column
        for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS["person"]
        if column not in person
    ]
    absent += [
        f"household.{column}"
        for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_READS["household"]
        if column not in household
    ]
    if absent:
        raise ValueError(
            f"ACS local SSI/Medicaid take-up requires column(s) {absent}; a "
            "missing take-up column would reach the engine as universal take-up."
        )
    targets = _normalize_targets(ssi_band_targets)
    state_targets = _checked_state_targets(medicaid_state_targets)
    acs = person[tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    if not acs.any():
        raise ValueError("ACS local SSI/Medicaid take-up found no ACS person rows.")
    household_ids = person["person_household_id"]
    acs_households = pd.unique(household_ids[acs])
    mixed = household_ids.isin(acs_households).to_numpy(dtype=bool) & ~acs
    if mixed.any():
        raise ValueError(
            f"{int(mixed.sum())} non-ACS person(s) share a household with ACS "
            "persons; the engine pre-pass evaluates whole ACS households."
        )
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    age = _numeric(person[_AGE])
    if not np.isfinite(age).all():
        raise ValueError(
            "ACS local SSI/Medicaid take-up needs a finite age on every person: "
            "the ACS band shares read both spines."
        )
    bands = _age_band_values(age)
    state = _normalize_state_fips(frame.broadcast(_STATE).to_numpy())
    rows = person.loc[acs, list(_ACS_ROW_COLUMNS)]
    person_ids = rows["person_id"].to_numpy()
    keys = _acs_draw_keys(household, rows)
    acs_age = age[acs]
    acs_weights = weights[acs]
    reporter = _ssi_reporters(rows, acs_age)
    coverage = _numeric(rows[_MEDICAID_COVERAGE])
    anchor = coverage == _MEDICAID_COVERED
    ssi_flags, ssi_present, ssi_invalid = _boolean_cells(rows[_SSI])
    medicaid_flags, medicaid_present, medicaid_invalid = _boolean_cells(rows[_MEDICAID])
    if ssi_invalid.any() or medicaid_invalid.any():
        raise ValueError(
            "Stored ACS SSI/Medicaid take-up cells must be boolean; "
            f"{int(ssi_invalid.sum())} SSI and {int(medicaid_invalid.sum())} "
            "Medicaid cell(s) are not."
        )
    # The donor rows' pooled contribution sets each ACS residual target
    # (microcosm#1060 review). Donor households hold no ACS person.
    donor_ssi, donor_medicaid, donor_buy_in, donor_counts = _donor_contribution(
        frame,
        ~acs,
        bands=bands,
        state=state,
        weights=weights,
        uncapped_ssi=uncapped_ssi,
        medicaid_eligibility=medicaid_eligibility,
    )

    # Engine pre-pass over the ACS households only, handed both take-up
    # columns by person ID: missing take-up cells read True, as the engine
    # default would. From policyengine-us 2.180.7 is_medicaid_eligible reads
    # the children's Medicaid flags through the adult group's child-coverage
    # test, so this pass can count a caretaker the final pass drops (module
    # docstring).
    medicaid_handed = pd.Series(
        np.where(medicaid_present, medicaid_flags, True), index=person_ids
    )
    uncapped = _engine_values(
        uncapped_ssi,
        acs,
        {
            _SSI: pd.Series(np.where(ssi_present, ssi_flags, True), index=person_ids),
            _MEDICAID: medicaid_handed,
        },
        person_ids=person_ids,
        label="uncapped_ssi",
    ).astype(np.float64)
    candidate = uncapped > 0.0
    ssi_assigned, ssi_bands = _ssi_assignment(
        keys=keys,
        bands=bands[acs],
        weights=acs_weights,
        candidate=candidate,
        reporter=reporter,
        flags=ssi_flags,
        present=ssi_present,
        targets=targets,
        donor=donor_ssi,
        seed=int(seed),
    )
    # SSI receipt is a Medicaid eligibility category: evaluate it with the
    # SSI flags this stage just assigned. Only the SSI column differs from
    # the SSI pass's, so a pooled run reuses that pass's batch files.
    eligible, buy_in_only = split_us_medicaid_eligibility_codes(
        _engine_values(
            medicaid_eligibility,
            acs,
            {
                _SSI: pd.Series(ssi_assigned, index=person_ids),
                _MEDICAID: medicaid_handed,
            },
            person_ids=person_ids,
            label="Medicaid eligibility",
        )
    )
    medicaid_assigned, medicaid = _medicaid_assignment(
        person_ids=person_ids,
        keys=keys,
        state=state[acs],
        weights=acs_weights,
        eligible=eligible,
        buy_in_only=buy_in_only,
        anchor=anchor,
        flags=medicaid_flags,
        present=medicaid_present,
        state_targets=state_targets,
        donor=donor_medicaid,
        donor_buy_in=donor_buy_in,
        seed=int(seed),
        substitutions=medicaid_substitutions,
    )

    ssi_missing = np.zeros(len(person), dtype=bool)
    ssi_missing[acs] = ~ssi_present
    medicaid_missing = np.zeros(len(person), dtype=bool)
    medicaid_missing[acs] = ~medicaid_present
    result = frame
    if ssi_missing.any() or medicaid_missing.any():
        full_ssi = np.zeros(len(person), dtype=bool)
        full_ssi[acs] = ssi_assigned
        full_medicaid = np.zeros(len(person), dtype=bool)
        full_medicaid[acs] = medicaid_assigned
        updated = copy_for_pandas_writes(person)
        updated[_SSI] = _filled(person[_SSI], ssi_missing, full_ssi)
        updated[_MEDICAID] = _filled(person[_MEDICAID], medicaid_missing, full_medicaid)
        result = frame.replace_tables(person=updated)

    final = result.table("person").loc[acs, [_SSI, _MEDICAID]]
    final_ssi, final_ssi_present, _ = _boolean_cells(final[_SSI])
    final_medicaid, final_medicaid_present, _ = _boolean_cells(final[_MEDICAID])
    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE,
        "method": ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "seed": int(seed),
        "draw_key": _DRAW_KEY_FORMAT,
        "columns": list(ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS),
        "acs_persons": int(acs.sum()),
        "acs_households": int(len(acs_households)),
        "weights_basis": _WEIGHTS_BASIS,
        "target_basis": _TARGET_BASIS,
        "engine_prepass": {
            "rows": "donor_households_then_acs_households",
            "donor_rows": donor_counts["rows"],
            "donor_ssi_candidate_rows": donor_counts["ssi_candidate_rows"],
            "donor_medicaid_eligible_rows": donor_counts["medicaid_eligible_rows"],
            "missing_take_up_cells_read_as": True,
            "ssi_candidate_definition": ACS_LOCAL_SSI_CANDIDATE_DEFINITION,
            "medicaid_eligibility_definition": (
                ACS_LOCAL_MEDICAID_ELIGIBILITY_DEFINITION
            ),
            "ssi_candidate_rows": int(candidate.sum()),
            "medicaid_eligible_rows": int(eligible.sum()),
        },
        "ssi": {
            "column": _SSI,
            "filled_rows": int((~ssi_present).sum()),
            "preserved_acs_rows": int(ssi_present.sum()),
            "unfilled_acs_rows": int((~final_ssi_present).sum()),
            "reporter_anchor": (
                f"{_REPORTED_SSI} (adjusted ACS SSIP) > 0; SSIP is asked from age "
                f"{_SSIP_MINIMUM_AGE}, so a blank below it reads as no report"
            ),
            "reporter_rows": int(reporter.sum()),
            "relative_tolerance": acs_local_ssi_band_relative_tolerance,
            "enforced_band_keys": list(US_SSI_TAKE_UP_ENFORCED_BAND_KEYS),
            "bands": ssi_bands,
            "weighted_take_up_share": _share(acs_weights, final_ssi),
        },
        "medicaid": {
            "column": _MEDICAID,
            "filled_rows": int((~medicaid_present).sum()),
            "preserved_acs_rows": int(medicaid_present.sum()),
            "unfilled_acs_rows": int((~final_medicaid_present).sum()),
            "anchor": f"ACS {_MEDICAID_COVERAGE} == {_MEDICAID_COVERED}",
            "anchor_rows": int(anchor.sum()),
            "blank_coverage_rows_as_false": int(np.isnan(coverage).sum()),
            "weighted_take_up_share": _share(acs_weights, final_medicaid),
            **medicaid,
        },
        "assigned_sha256": _assignment_sha256(person_ids, final_ssi, final_medicaid),
    }
    return result, receipt


def acs_local_ssi_medicaid_take_up_assignment(frame: Frame) -> pd.DataFrame:
    """The ACS persons' ids and complete take-up flags, in person order.

    Raises:
        ValueError: If origin tags are missing or an ACS cell is missing or
            not boolean.
    """

    person = frame.table("person")
    tag = spine_column("person")
    if tag not in person or person[tag].isna().any():
        raise ValueError(f"Missing person origin tags: {tag}.")
    acs = person[tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    columns: dict[str, np.ndarray] = {
        "person_id": person.loc[acs, "person_id"].to_numpy()
    }
    for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS:
        if column not in person:
            raise ValueError(f"The frame has no {column}.")
        flags, present, invalid = _boolean_cells(person.loc[acs, column])
        if not present.all() or invalid.any():
            raise ValueError(
                f"{column} is not a complete boolean on the ACS rows; run the "
                "ACS local SSI/Medicaid take-up stage first."
            )
        columns[column] = flags
    return pd.DataFrame(columns)


def with_recorded_acs_local_ssi_medicaid_take_up(
    frame: Frame, recorded: pd.DataFrame, *, assigned_sha256: str
) -> Frame:
    """Apply a recorded ACS assignment and prove it reproduces its digest.

    ``recorded`` is :func:`acs_local_ssi_medicaid_take_up_assignment` of the
    frame the stage ran on. It must cover exactly this frame's ACS persons, in
    order; stored ACS cells must agree with it, missing ones take its values,
    and the resulting ACS assignment must hash to ``assigned_sha256``.

    Raises:
        ValueError: On any mismatch.
    """

    person = frame.table("person")
    tag = spine_column("person")
    if tag not in person or person[tag].isna().any():
        raise ValueError(f"Missing person origin tags: {tag}.")
    acs = person[tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    ids = person.loc[acs, "person_id"].to_numpy()
    required = ("person_id", *ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS)
    if (
        any(column not in recorded for column in required)
        or len(recorded) != len(ids)
        or not np.array_equal(recorded["person_id"].to_numpy(), ids)
    ):
        raise ValueError(
            "The recorded ACS SSI/Medicaid take-up does not cover this frame's "
            "ACS persons in order."
        )
    updated = copy_for_pandas_writes(person)
    final: dict[str, np.ndarray] = {}
    for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS:
        values = np.asarray(recorded[column].to_numpy(), dtype=bool)
        if column not in person:
            raise ValueError(f"The frame has no {column}.")
        flags, present, invalid = _boolean_cells(person.loc[acs, column])
        if invalid.any() or (flags[present] != values[present]).any():
            raise ValueError(
                f"Stored ACS {column} cells disagree with the recorded assignment."
            )
        missing = np.zeros(len(person), dtype=bool)
        missing[acs] = ~present
        full = np.zeros(len(person), dtype=bool)
        full[acs] = values
        updated[column] = _filled(person[column], missing, full)
        final[column] = values
    if _assignment_sha256(ids, final[_SSI], final[_MEDICAID]) != assigned_sha256:
        raise ValueError(
            "The recorded ACS SSI/Medicaid take-up does not reproduce its digest."
        )
    return frame.replace_tables(person=updated)


def _residual_failure(
    label: str,
    count: float,
    donor: float,
    residual: float,
    *,
    residual_relative_tolerance: float,
) -> list[str]:
    """A receipt residual must be its count minus the donor contribution.

    The two are written from the same floats, so only a changed formula
    differs by more than ``residual_relative_tolerance`` of the count.
    """

    expected = max(count - donor, 0.0)
    if abs(residual - expected) <= residual_relative_tolerance * max(count, 1.0):
        return []
    return [
        f"receipt: {label} targets {residual:.0f}, not the donor residual "
        f"{expected:.0f} (count {count:.0f} minus the donor rows' pooled "
        f"recipients {donor:.0f})."
    ]


def _grade_ssi_bands(
    bands: object,
    *,
    band_relative_tolerance: float,
    residual_relative_tolerance: float,
    saturated_relative_tolerance: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Grade each recorded SSA band; return failures and per-band statuses.

    Every band's target must be its donor residual. Only an enforced band
    whose prior was count-truthful is held to ``band_relative_tolerance``:
    under-18 is fenced as on the donor, a band the donor already meets or
    whose anchors alone meet its residual keeps them, and a saturated band
    must have assigned every candidate, its delivery equal to its capacity
    within ``saturated_relative_tolerance`` of it, the play of floating-point
    summation order.
    """

    if not isinstance(bands, Sequence) or [
        entry.get("age_band") if isinstance(entry, Mapping) else None for entry in bands
    ] != list(_BAND_KEYS):
        return [f"receipt: SSI bands must be exactly {list(_BAND_KEYS)}."], []
    tolerance = band_relative_tolerance
    failures: list[str] = []
    graded: list[dict[str, Any]] = []
    for entry in bands:
        key = str(entry["age_band"])
        numbers = [_finite(entry.get(name)) for name in _BAND_NUMBERS]
        if not all(np.isfinite(numbers)):
            failures.append(
                f"receipt: SSI band {key!r} has missing or nonfinite values."
            )
            continue
        count, donor, residual, capacity, floor, delivered = numbers
        failures += _residual_failure(
            f"SSI band {key!r}",
            count,
            donor,
            residual,
            residual_relative_tolerance=residual_relative_tolerance,
        )
        error = (delivered - residual) / residual if residual > 0 else None
        if key not in US_SSI_TAKE_UP_ENFORCED_BAND_KEYS:
            status = "fenced"
        elif residual <= 0:
            status = "donor_meets_count"
        elif floor >= residual:
            status = "anchor_excess"
        elif capacity <= 0:
            status = "no_acs_capacity"
            failures.append(
                f"SSI band {key!r}: the ACS rows carry no candidate weight in an "
                f"enforced band with a residual of {residual:.0f}."
            )
        elif capacity <= residual:
            status = "saturated"
            if abs(delivered - capacity) > saturated_relative_tolerance * capacity:
                failures.append(
                    f"SSI band {key!r}: candidate capacity {capacity:.0f} cannot "
                    f"reach the residual {residual:.0f}, so every candidate must "
                    f"take up, but delivered weight is {delivered:.0f}."
                )
        elif abs(error) <= tolerance:
            status = "within_tolerance"
        else:
            status = "outside_tolerance"
            failures.append(
                f"SSI band {key!r}: delivered ACS candidate weight {delivered:.0f} "
                f"misses the donor residual {residual:.0f} by {error:+.1%}, "
                f"beyond {tolerance:.0%}; the prior was count-truthful there."
            )
        graded.append(
            {
                "age_band": key,
                "status": status,
                "relative_error": error,
                "capacity_shortfall": max(residual - capacity, 0.0),
                "anchor_excess": max(floor - residual, 0.0),
            }
        )
    return failures, graded


def _medicaid_residual_failures(
    medicaid: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    *,
    residual_relative_tolerance: float,
) -> list[str]:
    """Each state's target must be its donor residual, and the donor gate
    must have graded exactly those residuals."""

    rows = medicaid.get("state_targets")
    if not isinstance(rows, Sequence) or not rows:
        return ["receipt: no Medicaid state residual rows."]
    failures: list[str] = []
    residuals: dict[str, float] = {}
    for row in rows:
        numbers = (
            [_finite(row.get(name)) for name in _STATE_NUMBERS]
            if isinstance(row, Mapping)
            else [float("nan")]
        )
        code = str(row.get("state_fips")) if isinstance(row, Mapping) else "?"
        if not all(np.isfinite(numbers)):
            failures.append(
                f"receipt: Medicaid state {code} has missing or nonfinite values."
            )
            continue
        count, donor, residual, keep = numbers
        residuals[code] = residual
        failures += _residual_failure(
            f"Medicaid state {code}",
            count,
            donor,
            residual,
            residual_relative_tolerance=residual_relative_tolerance,
        )
        if not 0.0 <= keep <= 1.0:
            failures.append(
                f"receipt: Medicaid state {code} HINS4 keep probability {keep!r} "
                "is not a probability."
            )
    for state in diagnostics.get("states", []):
        code = str(state.get("state_fips"))
        target = state.get("target")
        if target is None or code not in residuals:
            continue
        if abs(float(target) - residuals[code]) > residual_relative_tolerance * max(
            residuals[code], 1.0
        ):
            failures.append(
                f"receipt: Medicaid state {code} was graded against {target!r}, "
                f"not its donor residual {residuals[code]:.0f}."
            )
    return failures


def _thinned_hins4(receipt: object) -> tuple[frozenset[str], int]:
    """The states whose HINS4 anchors the receipt thinned, and how many rows."""

    medicaid = receipt.get("medicaid") if isinstance(receipt, Mapping) else None
    if not isinstance(medicaid, Mapping):
        return frozenset(), 0
    rows = medicaid.get("state_targets")
    states = frozenset(
        str(row.get("state_fips"))
        for row in (rows if isinstance(rows, Sequence) else [])
        if isinstance(row, Mapping) and _finite(row.get("hins4_keep_probability")) < 1.0
    )
    thinned = medicaid.get("hins4_thinned_rows")
    return states, thinned if type(thinned) is int else 0


def _receipt_failures(
    receipt: object,
    acs_rows: int,
    details: dict[str, Any],
    *,
    band_relative_tolerance: float,
    residual_relative_tolerance: float,
    saturated_relative_tolerance: float,
) -> list[str]:
    """The materialize receipt must show a complete, graded assignment."""

    if (
        not isinstance(receipt, Mapping)
        or receipt.get("issue") != ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE
        or receipt.get("method") != ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD
    ):
        details["receipt"] = {"present": False}
        return [
            "No acs_local_ssi_medicaid_take_up receipt "
            f"({ACS_LOCAL_SSI_MEDICAID_TAKE_UP_ISSUE}); the ACS rows' SSI and "
            "Medicaid take-up cannot be shown to be assigned. Re-run --stage "
            "materialize."
        ]
    failures: list[str] = []
    if type(receipt.get("seed")) is not int:
        failures.append("receipt: no integer seed.")
    if receipt.get("acs_persons") != acs_rows:
        failures.append(
            f"receipt: records {receipt.get('acs_persons')!r} ACS person(s) but "
            f"the frame has {acs_rows}."
        )
    digest = receipt.get("assigned_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        failures.append("receipt: no assignment digest.")
    for program, column in (("ssi", _SSI), ("medicaid", _MEDICAID)):
        entry = receipt.get(program)
        if not isinstance(entry, Mapping) or entry.get("column") != column:
            failures.append(f"receipt: no {program} entry for {column}.")
            continue
        if type(entry.get("filled_rows")) is not int:
            failures.append(f"receipt: no {program} filled-row count.")
        if entry.get("unfilled_acs_rows") != 0:
            failures.append(
                f"receipt: {program} left {entry.get('unfilled_acs_rows')!r} ACS "
                "row(s) unfilled."
            )
    ssi = receipt.get("ssi")
    band_failures, graded = _grade_ssi_bands(
        ssi.get("bands") if isinstance(ssi, Mapping) else None,
        band_relative_tolerance=band_relative_tolerance,
        residual_relative_tolerance=residual_relative_tolerance,
        saturated_relative_tolerance=saturated_relative_tolerance,
    )
    failures += band_failures
    details["ssi_bands"] = graded
    medicaid = receipt.get("medicaid")
    diagnostics = medicaid.get("diagnostics") if isinstance(medicaid, Mapping) else None
    if not isinstance(diagnostics, Mapping):
        failures.append("receipt: no Medicaid state diagnostics.")
    else:
        try:
            medicaid_gate = us_medicaid_take_up_gate(dict(diagnostics))
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(f"receipt: malformed Medicaid state diagnostics ({exc!r}).")
        else:
            failures += [f"medicaid: {failure}" for failure in medicaid_gate.failures]
            details["medicaid_saturated_states"] = list(
                diagnostics.get("saturated_states", [])
            )
        failures += _medicaid_residual_failures(
            medicaid,
            diagnostics,
            residual_relative_tolerance=residual_relative_tolerance,
        )
        details["medicaid_thinned_states"] = sorted(_thinned_hins4(receipt)[0])
    details["receipt"] = {"present": True, "failures": len(failures)}
    return failures


def acs_local_ssi_medicaid_take_up_signal_gate(
    frame: Frame,
    *,
    receipt: Mapping[str, Any] | None,
    residual_relative_tolerance: float,
    saturated_relative_tolerance: float,
    acs_local_ssi_band_relative_tolerance: float,
) -> GateResult:
    """Require complete, anchored, count-faithful SSI and Medicaid take-up.

    Fails when either column is absent or has a missing or non-boolean cell on
    either spine (the reviewed-null fill would make it universal take-up), is
    constant on a spine, or when an ACS ``ssi_reported`` reporter lacks SSI
    take-up, or an ACS ``HINS4 == 1`` person lacks Medicaid take-up outside
    the states whose HINS4 anchors the receipt thinned (or beyond the thinned
    row count). It also fails unless ``receipt`` shows the materialize
    assignment with no unfilled ACS row, every band's and state's target
    equal to its count minus the donor rows' pooled contribution, each
    enforced SSI band (18-64, 65+) within
    ``acs_local_ssi_band_relative_tolerance`` of that residual wherever the
    prior was count-truthful, every candidate assigned in a saturated
    enforced band, and the donor Medicaid gate passing on the ACS state
    diagnostics at the residuals. The under-18 band, SSI bands the donor
    already meets or whose anchors exceed the residual, saturated Medicaid
    states, shortfalls, excesses and the weighted shares are reported, not
    failed. Donor cells are graded for completeness and variation only; the
    donor release's own gates graded their values.

    The three tolerances are the entry's in ``us/checks.json``, their only
    source (microcosm#1585 item 11). A count-truthful band's expected
    delivery equals its residual by construction, so only a broken draw
    misses the band tolerance. A receipt residual may
    differ from its count minus the donor contribution by
    ``residual_relative_tolerance`` of the count, since both are written from
    the same floats, and a saturated band's delivery from its capacity by
    ``saturated_relative_tolerance`` of it. The receipt's Medicaid re-grade
    runs at the donor Medicaid gate's own tolerance.
    """

    person = frame.table("person")
    tag = spine_column("person")
    failures: list[str] = []
    per_spine: dict[str, Any] = {}
    details: dict[str, Any] = {
        "columns": list(ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS),
        "per_spine": per_spine,
        "ssi_relative_tolerance": acs_local_ssi_band_relative_tolerance,
    }
    if tag not in person or person[tag].isna().any():
        failures.append(f"Missing person origin tags: {tag}.")
        return GateResult(
            name=ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME,
            passed=False,
            failures=tuple(failures),
            details=details,
        )
    if set(person[tag].unique()) - {ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE}:
        failures.append(
            "SSI/Medicaid take-up origin tags contain an unsupported spine."
        )
    acs = person[tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    absent = [
        column
        for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS
        if column not in person
    ]
    if absent:
        failures.append(
            f"Missing person column(s) {absent}; the engine default is universal "
            "take-up."
        )
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    cells = {
        column: _boolean_cells(person[column])
        for column in ACS_LOCAL_SSI_MEDICAID_TAKE_UP_COLUMNS
        if column in person
    }
    for spine in (ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE):
        selected = person[tag].eq(spine).to_numpy(dtype=bool)
        columns: dict[str, Any] = {}
        per_spine[spine] = {"rows": int(selected.sum()), "columns": columns}
        if not selected.any():
            failures.append(f"{spine}: no person rows.")
            continue
        for column, (flags, present, invalid) in cells.items():
            valid = selected & present & ~invalid
            entry = {
                "missing_rows": int((selected & ~present).sum()),
                "invalid_rows": int((selected & invalid).sum()),
                "unique_values": int(np.unique(flags[valid]).size),
                "weighted_take_up_share": _share(weights[valid], flags[valid]),
            }
            columns[column] = entry
            if entry["missing_rows"]:
                failures.append(
                    f"{spine}: {column} has {entry['missing_rows']} missing row(s); "
                    "the reviewed-null fill would make them universal take-up."
                )
            if entry["invalid_rows"]:
                failures.append(
                    f"{spine}: {column} has {entry['invalid_rows']} non-boolean row(s)."
                )
            if entry["unique_values"] < 2:
                failures.append(
                    f"{spine}: {column} is constant; universal take-up is the "
                    "engine-default landmine."
                )
    anchors: dict[str, Any] = {}
    details["acs_anchors"] = anchors
    for column, source, anchored in (
        (
            _SSI,
            _REPORTED_SSI,
            lambda: np.nan_to_num(_numeric(person[_REPORTED_SSI]), nan=0.0) > 0.0,
        ),
        (
            _MEDICAID,
            _MEDICAID_COVERAGE,
            lambda: _numeric(person[_MEDICAID_COVERAGE]) == _MEDICAID_COVERED,
        ),
    ):
        if column not in cells:
            continue
        if source not in person:
            failures.append(
                f"Missing person column {source}; the ACS {column} anchor cannot "
                "be verified."
            )
            continue
        flags, present, invalid = cells[column]
        reporters = acs & anchored()
        dropped = reporters & present & ~invalid & ~flags
        entry = {"source": source, "acs_anchor_rows": int(reporters.sum())}
        if column == _MEDICAID and dropped.any():
            # HINS4 anchors are thinned, not forced, where a state's anchored
            # eligible weight exceeds its residual (microcosm#1060 review).
            thinned_states, thinned_rows = _thinned_hins4(receipt)
            if thinned_states and _STATE in frame.table("household"):
                state = _normalize_state_fips(frame.broadcast(_STATE).to_numpy())
                thinned = dropped & np.isin(state, sorted(thinned_states))
                entry["thinned"] = int(thinned.sum())
                if int(thinned.sum()) > thinned_rows:
                    failures.append(
                        f"{ACS_2024_1YR_SPINE}: {int(thinned.sum())} HINS4 "
                        f"anchor(s) lack {column} in thinned states, above the "
                        f"receipt's {thinned_rows} thinned row(s)."
                    )
                dropped = dropped & ~thinned
        entry["dropped"] = int(dropped.sum())
        anchors[column] = entry
        if dropped.any():
            failures.append(
                f"{ACS_2024_1YR_SPINE}: {int(dropped.sum())} person(s) anchored by "
                f"{source} do not carry {column}; anchors must take up"
                + (
                    " outside the states whose HINS4 anchors the receipt thins."
                    if column == _MEDICAID
                    else "."
                )
            )
    failures += _receipt_failures(
        receipt,
        int(acs.sum()),
        details,
        band_relative_tolerance=acs_local_ssi_band_relative_tolerance,
        residual_relative_tolerance=residual_relative_tolerance,
        saturated_relative_tolerance=saturated_relative_tolerance,
    )
    return GateResult(
        name=ACS_LOCAL_SSI_MEDICAID_TAKE_UP_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )
