"""SNAP take-up for the ACS rows of the retained ACS local lane (microcosm#1712).

The engine-free take-up stage
(:mod:`~microcosm.build.us_runtime.acs_local_take_up`) gives every ACS SPM
unit its first ``takes_up_snap_if_eligible``: a ``receives_snap`` reporter
takes up, and the others draw to one national rate over all ACS units. The
national file assigns the flag with the ``snap_state_take_up`` stage instead
(:mod:`~microcosm.build.us_runtime.snap_state_take_up`, microcosm#372):
anchored on reported receipt, drawn at a rate per state and count-calibrated
to FNS's average-monthly households, with each unit counted by the months it
would receive a benefit (microcosm#1713) and the fill ordered by SPM-unit
income and household liquid assets (microcosm#1712 part 2). This stage runs
that stage on the ACS rows, after an engine pre-pass, and owns the final value
of the flag on every ACS SPM unit. Donor rows keep the take-up the national gave them.

- **Engine pre-pass.** The domain is the national stage's: an SPM unit with a
  positive share of 2024's twelve months with ``snap_if_takes_up > 0``, which
  counts by its weight times that share. The caller supplies the share as a
  callable (the builder owns the simulations and their household batching),
  which the stage hands a mask over the frame's persons and the SPM-unit
  columns to set, none here: the caller builds the view of those persons'
  households that the engine runs on
  (:func:`~microcosm.build.us_runtime.take_up_engine_view.take_up_engine_view`).
  The stage calls it first for the donor households, then for the ACS
  households, and selects the ACS rows for the state assignment only once the
  second call has returned, so it holds no copy of any rows while the engine
  runs (tracker task 3.1 · 5). Every engine input of the ACS rows is filled
  by then: the flag itself holds the engine-free draw, which
  ``snap_if_takes_up`` does not read, and SSI, Medicaid and ACA take-up hold
  their stages' assignments.
- **Residual targets.** The donor H5's flags were drawn against the full FNS
  counts, and pool assembly then scaled every donor weight by
  ``1 - acs_share``, so the donor rows already deliver part of each count
  (the microcosm#1060 review of the SSI and Medicaid stage). Each state's
  target is FNS's FY2024 average-monthly households (the ``usda_snap`` rows
  the release calibrates to) minus the donor rows' part on the pooled
  weights: the sum of weight times month share over donor SPM units that take
  up, from the same pass over the donor households. A state whose donor rows
  already deliver the count gets a residual of 0, recorded as such.
- **Anchor.** An ACS unit with ``receives_snap`` always takes up: staging's
  anchor on native household ``FS``
  (:mod:`~microcosm.build.us_runtime.acs_local_receipt_anchors`). A missing
  cell reads as no report, as in the engine-free stage.
- **Fill.** The national stage's manifest operations: every other unit in
  the domain draws at the in-build state rate, the residual over the ACS
  rows' domain households, then the assignment is calibrated to the
  state's residual among the non-anchored units in the domain. A unit
  outside the domain draws at the state's full rate instead, FNS's count
  over the donor and ACS rows' domain households together, capped at 1,
  as the national stage's off-domain units draw at their state's count
  over its eligibles. Were those units drawn at the residual rate, which is
  0 where the donor rows already deliver the count and 1 where the residual
  exceeds the ACS domain, a reform that widens eligibility would enroll
  those states' newly eligible units at 0 or 1. Each unit's
  draw is divided by its fill propensity, the factor the donor release
  measured (the ``fill_propensity`` record of its
  ``us_snap_state_take_up.json``). The joint table reads the unit's income
  over its poverty threshold, from the income inputs its members carry, and
  its household's liquid assets (``bank_account_assets + stock_assets +
  bond_assets`` of its members). A donor built before that table recorded
  factors for the liquid assets alone, and those read the assets alone.
- **Draw keys.** ACS units carry no ASEC source identity, and pool assembly
  offsets their ``spm_unit_id`` by the donor's ids, so a draw keyed on the id
  would move with the donor and the pool's order. Each ACS unit draws on
  ``acs_2024_1yr:SERIALNO:<lowest SPORDER of its members>`` instead, which
  identifies one SPM unit of one housing unit.

Every step is by SPM unit, and a housing unit may hold several SPM units
(microcosm#1061): each draws on its own key, counts by its own month share and
takes its household's liquid-asset band, with a joint donor its own income
ratio too, as SPM units of one household do on the donor.

The receipt records, by state, the FNS count, the donor rows' part and
their domain households, the residual, the full rate, the ACS rows' domain
and anchored households, the households the stage assigns, saturation, the
anchored and filled units, the take-up share among units in the domain and
the take-up share among the non-reporters outside it, whose draws at the
full rate are divided by their fill propensity. It also records
the share of all ACS units that take up, which finalize's take-up gate
reports without grading (the band it held that share to was set for the
engine-free stage's national-rate draw; this stage's gate grades the
counts), and how many ACS units the stage moved from that draw.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.snap_fill_asset_propensity import (
    SnapFillAssetOnlyPropensity,
    SnapFillAssetPropensity,
    snap_fill_propensity_shape,
    us_snap_fill_income_columns,
    us_snap_unit_fill_propensity,
)
from microcosm.build.us_runtime.snap_state_take_up import (
    US_SNAP_CASELOAD_TOLERANCE,
    _normalize_state_fips,
    us_snap_state_take_up_gate,
    with_us_snap_state_take_up,
)
from microcosm.build.us_runtime.snap_take_up import US_SNAP_TAKE_UP_OUTPUT_COLUMN
from microcosm.build.us_runtime.take_up_engine_view import placed_by_id
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_SNAP_DOMAIN_DEFINITION",
    "ACS_LOCAL_SNAP_DRAW_KEY",
    "ACS_LOCAL_SNAP_MONTH_SHARE_VARIABLE",
    "ACS_LOCAL_SNAP_TAKE_UP_COLUMN",
    "ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME",
    "ACS_LOCAL_SNAP_TAKE_UP_ISSUE",
    "ACS_LOCAL_SNAP_TAKE_UP_METHOD",
    "acs_local_snap_take_up_assignment",
    "acs_local_snap_take_up_signal_gate",
    "with_acs_local_snap_take_up",
    "with_recorded_acs_local_snap_take_up",
]

ACS_LOCAL_SNAP_TAKE_UP_ISSUE = "microcosm#1712"
ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME = "acs_local_snap_take_up_signal"
ACS_LOCAL_SNAP_TAKE_UP_METHOD = (
    "snap_state_take_up_on_acs_rows_at_donor_residual_targets"
)
#: The SPM-unit flag this stage owns on ACS rows.
ACS_LOCAL_SNAP_TAKE_UP_COLUMN = US_SNAP_TAKE_UP_OUTPUT_COLUMN
#: The engine pre-pass's variable: each SPM unit's share of 2024's twelve
#: months with a positive ``snap_if_takes_up`` (microcosm#1713).
ACS_LOCAL_SNAP_MONTH_SHARE_VARIABLE = "snap_benefit_month_share"
ACS_LOCAL_SNAP_DOMAIN_DEFINITION = (
    "share of 2024's twelve months with snap_if_takes_up > 0, above 0; a unit "
    "counts by its weight times that share"
)
ACS_LOCAL_SNAP_DRAW_KEY = f"{ACS_2024_1YR_SPINE}:SERIALNO:<lowest SPORDER of the unit>"

_COLUMN = ACS_LOCAL_SNAP_TAKE_UP_COLUMN
_REPORTED = "receives_snap"
_STATE = "state_fips"
_WEIGHTS_BASIS = "pre_calibration_frame_spm_unit_weights"
_TARGET_BASIS = (
    "each state's FNS FY2024 average-monthly households minus the donor rows' "
    "pooled take-up (stored flag x month share on the donor households x "
    "pre-calibration SPM-unit weight), floored at 0"
)
_ANCHOR_DEFINITION = (
    "receives_snap (staging's anchor on native household FS); a missing cell "
    "reads as no report"
)
_OFF_DOMAIN_RATE_BASIS = (
    "units outside the domain draw at each state's full rate: FNS FY2024 "
    "average-monthly households over the donor and ACS rows' domain "
    "households (pre-calibration SPM-unit weight x month share), capped at 1 "
    "and 0 with no domain households, as the national stage's off-domain "
    "units draw at their state's count over its eligibles"
)
_OFF_DOMAIN_SHARE_BASIS = (
    "share of the ACS units outside the domain, other than receives_snap "
    "reporters, that take up, by pre-calibration SPM-unit weight: each "
    "unit's draw is divided by its fill propensity before it is held against "
    "the full rate, so the share need not equal the rate"
)
#: The engine callable: given a mask over the frame's persons, which marks
#: whole households, and the SPM-unit columns to set on them by ID, the month
#: share of each of those persons' SPM units, indexed by ``spm_unit_id``.
SnapMonthShare = Callable[[np.ndarray, Mapping[str, pd.Series]], pd.Series]


def _flags(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Boolean values with missing cells as ``False``, and the present mask."""

    present = values.notna().to_numpy(dtype=bool)
    flags = np.zeros(len(values), dtype=bool)
    flags[present] = values[present].astype(bool).to_numpy(dtype=bool)
    return flags, present


def _share(weights: np.ndarray, flags: np.ndarray) -> float:
    total = float(weights.sum())
    return float(weights[flags].sum()) / total if total > 0 else 0.0


def _full_rate(count: float, domain_households: float) -> float:
    """A state's count over its domain households, capped at 1; 0 without."""

    return min(1.0, count / domain_households) if domain_households > 0 else 0.0


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _checked_state_targets(state_targets: pd.DataFrame) -> pd.DataFrame:
    """One finite, nonnegative FNS household count per zero-padded state."""

    missing = [
        column for column in ("state_fips", "target") if column not in state_targets
    ]
    if missing:
        raise ValueError(
            "ACS SNAP take-up state targets require columns "
            f"['state_fips', 'target']; missing {missing}."
        )
    if state_targets.empty:
        raise ValueError(
            "ACS SNAP take-up requires FNS state household caseload targets; an "
            "empty table would leave the ACS rows at the national-rate draw."
        )
    table = pd.DataFrame(
        {
            "state_fips": _normalize_state_fips(state_targets["state_fips"].to_numpy()),
            "target": pd.to_numeric(state_targets["target"], errors="coerce"),
        }
    )
    if table["state_fips"].duplicated().any():
        raise ValueError(
            "ACS SNAP take-up state targets repeat state(s) "
            f"{sorted(table.loc[table['state_fips'].duplicated(), 'state_fips'])}."
        )
    values = table["target"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("ACS SNAP take-up state targets must be finite and >= 0.")
    return table


def _unit_states(frame: Frame) -> np.ndarray:
    """Each SPM unit's zero-padded state code, through its persons."""

    person = frame.table("person")
    states = pd.Series(
        _normalize_state_fips(frame.broadcast(_STATE).to_numpy()),
        index=person["person_spm_unit_id"].to_numpy(),
    )
    per_unit = states.groupby(level=0).agg(["first", "nunique"])
    if per_unit["nunique"].gt(1).any():
        raise ValueError(
            f"{int(per_unit['nunique'].gt(1).sum())} SPM unit(s) span several states."
        )
    aligned = per_unit["first"].reindex(frame.table("spm_unit")["spm_unit_id"])
    if aligned.isna().any():
        raise ValueError(
            f"{int(aligned.isna().sum())} SPM unit(s) have no person to read a "
            "state from."
        )
    return aligned.to_numpy(dtype=object)


def _acs_draw_keys(frame: Frame, units: np.ndarray) -> np.ndarray:
    """``acs_2024_1yr:SERIALNO:<lowest SPORDER>`` per selected SPM unit."""

    person = frame.table("person")
    household = frame.table("household")
    serial = person["person_household_id"].map(
        household.set_index("household_id")["SERIALNO"]
    )
    order = pd.to_numeric(person["SPORDER"], errors="coerce")
    ids = frame.table("spm_unit").loc[units, "spm_unit_id"]
    members = person["person_spm_unit_id"].isin(ids).to_numpy(dtype=bool)
    if serial[members].isna().any() or order[members].isna().any():
        raise ValueError(
            "Every ACS person needs its household SERIALNO and its SPORDER to key "
            "the SNAP take-up draws."
        )
    rows = pd.DataFrame(
        {
            "unit": person.loc[members, "person_spm_unit_id"].to_numpy(),
            "serial": serial[members].astype(str).to_numpy(),
            "order": order[members].astype(np.int64).to_numpy(),
        }
    )
    serials = rows.groupby("unit")["serial"].agg(["first", "nunique"])
    if serials["nunique"].gt(1).any():
        raise ValueError(
            f"{int(serials['nunique'].gt(1).sum())} ACS SPM unit(s) span several "
            "housing units; the draw key names one SERIALNO."
        )
    lowest = rows.groupby("unit")["order"].min().reindex(ids)
    if lowest.isna().any():
        raise ValueError(
            f"{int(lowest.isna().sum())} ACS SPM unit(s) have no person to key "
            "their SNAP take-up draw on."
        )
    keys = (
        f"{ACS_2024_1YR_SPINE}:"
        + serials["first"].reindex(ids).astype(str)
        + ":"
        + lowest.astype(np.int64).astype(str)
    ).reset_index(drop=True)
    if keys.duplicated().any():
        raise ValueError(
            f"{int(keys.duplicated().sum())} ACS SPM unit draw key(s) repeat; "
            f"{ACS_LOCAL_SNAP_DRAW_KEY} must identify one SPM unit."
        )
    return keys.to_numpy(dtype=object)


def _month_share(
    function: SnapMonthShare, persons: np.ndarray, *, units: np.ndarray, label: str
) -> np.ndarray:
    """The callable's month shares for the masked persons' SPM units, in the
    order of ``units``, checked."""

    values = placed_by_id(
        function(persons, {}),
        units,
        label=f"The engine pre-pass's {label} month shares",
    ).astype(np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(
            f"The engine pre-pass returned {label} month shares outside [0, 1]."
        )
    return values


def _state_sums(states: np.ndarray, values: np.ndarray) -> dict[str, float]:
    sums = pd.Series(values, index=np.asarray(states, dtype=object)).groupby(
        level=0, sort=True
    )
    return {str(state): float(value) for state, value in sums.sum().items()}


def _assignment_sha256(spm_unit_ids: np.ndarray, flags: np.ndarray) -> str:
    """Digest of the ACS units' flags, to prove two passes agree."""

    table = pd.DataFrame(
        {"spm_unit_id": np.asarray(spm_unit_ids), _COLUMN: np.asarray(flags, bool)}
    )
    hashed = pd.util.hash_pandas_object(table, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _origin_masks(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """``(ACS SPM units, ACS persons)``; refuses incomplete tags."""

    spm_unit = frame.table("spm_unit")
    person = frame.table("person")
    household = frame.table("household")
    for table, entity in (
        (spm_unit, "spm_unit"),
        (person, "person"),
        (household, "household"),
    ):
        tag = spine_column(entity)
        if tag not in table or table[tag].isna().any():
            raise ValueError(f"ACS local SNAP take-up requires complete {tag} tags.")
    known = {ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE}
    if set(spm_unit[spine_column("spm_unit")].unique()) - known:
        raise ValueError("ACS local SNAP take-up found an unsupported spine.")
    units = spm_unit[spine_column("spm_unit")].eq(ACS_2024_1YR_SPINE).to_numpy(bool)
    persons = person[spine_column("person")].eq(ACS_2024_1YR_SPINE).to_numpy(bool)
    return units, persons


def _acs_income_nulls(
    frame: Frame,
    acs_persons: np.ndarray,
    propensity: SnapFillAssetPropensity | SnapFillAssetOnlyPropensity,
    reviewed: Collection[str],
) -> dict[str, int] | None:
    """The ACS persons' nulls in what the joint income ratio reads, by column.

    The ratio reads a null income input as zero and a null head flag as False.
    That matches the released file only where the build's reviewed-null
    register fills the column with that engine default, so any other null is
    refused. An asset-only propensity reads no income: None.
    """
    if not isinstance(propensity, SnapFillAssetPropensity):
        return None
    person = frame.table("person")
    columns = [*us_snap_fill_income_columns(person.columns), "is_household_head"]
    missing = person.loc[acs_persons, columns].isna().sum()
    nulls = {str(column): int(count) for column, count in missing.items() if count}
    allowed = set(reviewed)
    unreviewed = {
        column: n for column, n in sorted(nulls.items()) if column not in allowed
    }
    if unreviewed:
        raise ValueError(
            "ACS persons carry nulls in SNAP fill inputs that the build's "
            "reviewed-null register does not fill with what the joint fill reads "
            "for a null (zero income, or False for is_household_head): "
            f"{unreviewed}. The fill would read them that way with no reviewed "
            "default behind it."
        )
    return dict(sorted(nulls.items()))


def with_acs_local_snap_take_up(
    frame: Frame,
    *,
    seed: int,
    state_targets: pd.DataFrame,
    benefit_month_share: SnapMonthShare,
    fill_propensity: SnapFillAssetPropensity | SnapFillAssetOnlyPropensity,
    fill_propensity_source: Mapping[str, object] | None = None,
    reviewed_income_nulls: Collection[str] = (),
) -> tuple[Frame, dict[str, Any]]:
    """Assign the ACS SPM units' SNAP take-up with the national state stage.

    Args:
        frame: The local lane's multispine US frame, after the engine-free
            take-up stage (which gives the flag its first value on ACS units)
            and the SSI, Medicaid and ACA take-up stages. Its spm_unit table
            must carry complete origin tags, a complete
            ``takes_up_snap_if_eligible`` and ``receives_snap``; its person
            table ``SPORDER``, the three imputed liquid-asset columns and,
            for a joint propensity, the income inputs, ``age`` and
            ``is_household_head``; its
            household table ``SERIALNO`` and ``state_fips``. ACS persons must
            fill whole households and SPM units.
        seed: The build seed for the draws.
        state_targets: FNS FY2024 average-monthly households by state
            (``state_fips``, ``target``), the ``usda_snap`` rows the release
            calibrates to.
        benefit_month_share: Given a boolean mask over the frame's persons
            and the SPM-unit columns to set (none), returns the share of
            2024's twelve months with a positive ``snap_if_takes_up`` of each
            of those persons' SPM units, as a Series indexed by
            ``spm_unit_id``: first for the donor households (their stored
            flags), then for the ACS households.
        fill_propensity: The donor release's fill propensity
            (:func:`~microcosm.build.us_runtime.snap_fill_asset_propensity.snap_fill_asset_propensity_from_record`):
            the joint income-by-asset table, or the asset-only factors of a
            donor built before it.
        fill_propensity_source: Where the propensity was read from (a file's
            name and sha256), for the receipt.
        reviewed_income_nulls: Person columns the joint table's income ratio
            reads that the build's reviewed-null register fills with an engine
            default equal to what the ratio reads for a null (zero, or False
            for ``is_household_head``). With a joint propensity, a null on an
            ACS person in any other such column is refused, and the receipt
            records the nulls read as that default, by column.

    Returns:
        The frame with the ACS units' flags assigned, and a JSON-ready
        receipt.

    Raises:
        ValueError: If the frame is not US-schema, a tag or column is missing,
            a flag is incomplete, an ACS household or SPM unit holds a donor
            person, an ACS unit lacks what its draw key reads, the targets
            are malformed, the engine callable returns other SPM units than
            it was asked for or a share outside [0, 1], or, with a joint
            propensity, an ACS person carries a null income input outside
            ``reviewed_income_nulls``.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS local SNAP take-up requires the US schema.")
    spm_unit = frame.table("spm_unit")
    person = frame.table("person")
    household = frame.table("household")
    absent = [f"spm_unit.{c}" for c in (_COLUMN, _REPORTED) if c not in spm_unit]
    absent += [f"person.{c}" for c in ("SPORDER",) if c not in person]
    absent += [f"household.{c}" for c in ("SERIALNO", _STATE) if c not in household]
    if absent:
        raise ValueError(f"ACS local SNAP take-up requires column(s) {absent}.")
    targets = _checked_state_targets(state_targets)
    acs, acs_persons = _origin_masks(frame)
    if not acs.any():
        raise ValueError("ACS local SNAP take-up found no ACS SPM units.")
    acs_ids = spm_unit.loc[acs, "spm_unit_id"].to_numpy()
    in_acs_unit = person["person_spm_unit_id"].isin(acs_ids).to_numpy(dtype=bool)
    acs_households = pd.unique(person.loc[acs_persons, "person_household_id"])
    in_acs_household = (
        person["person_household_id"].isin(acs_households).to_numpy(dtype=bool)
    )
    if (in_acs_unit != acs_persons).any() or (in_acs_household != acs_persons).any():
        raise ValueError(
            "ACS persons must fill whole ACS SPM units and households; the "
            "engine pre-pass evaluates whole ACS households."
        )
    flags, present = _flags(spm_unit[_COLUMN])
    if not present.all():
        raise ValueError(
            f"{int((~present).sum())} {_COLUMN} cell(s) are missing: the donor "
            "rows carry the national's flags and the engine-free stage seeds "
            "the ACS rows' first value; run the ACS local take-up stage first."
        )
    weights = np.asarray(frame.resolve_weights("spm_unit").values, dtype=np.float64)
    state = _unit_states(frame)
    donor = ~acs
    # The ACS rows' income and factors are checked before either engine pass
    # runs, so a refusal here costs no pass and no pass failure hides it.
    income_nulls = _acs_income_nulls(
        frame, acs_persons, fill_propensity, reviewed_income_nulls
    )
    propensity = us_snap_unit_fill_propensity(frame, fill_propensity)[acs]

    # The donor rows' pooled part of each state's count (microcosm#1060
    # review): their stored flag times their month share times their weight.
    donor_share = np.zeros(int(donor.sum()), dtype=np.float64)
    if donor.any():
        donor_share = _month_share(
            benefit_month_share,
            ~acs_persons,
            units=spm_unit.loc[donor, "spm_unit_id"].to_numpy(),
            label="donor",
        )
    donor_part = _state_sums(
        state[donor], np.where(flags[donor], weights[donor] * donor_share, 0.0)
    )

    reported, reported_present = _flags(spm_unit.loc[acs, _REPORTED])
    keys = _acs_draw_keys(frame, acs)
    acs_state = state[acs]
    acs_weights = weights[acs]
    engine_free = flags[acs]

    residual_rows = []
    for row in targets.itertuples(index=False):
        donor_households = donor_part.get(row.state_fips, 0.0)
        residual_rows.append(
            {
                "state_fips": row.state_fips,
                "target": max(0.0, float(row.target) - donor_households),
                "source_record_id": f"{row.state_fips}:fns_minus_donor_part",
            }
        )
    residuals = pd.DataFrame(residual_rows)

    acs_share = _month_share(
        benefit_month_share, acs_persons, units=acs_ids, label="ACS"
    )
    domain = acs_share > 0
    month_weight = acs_weights * acs_share
    # Each state's full rate, for its ACS units outside the domain: its count
    # over the donor and ACS rows' domain households together. The residual
    # rate is 0 where the donor rows already meet the count and 1 where the
    # residual exceeds the ACS domain.
    donor_domain = _state_sums(state[donor], weights[donor] * donor_share)
    acs_domain = {
        code: float(month_weight[(acs_state == code) & domain].sum())
        for code in targets["state_fips"]
    }
    full_rates = {
        row.state_fips: _full_rate(
            float(row.target),
            donor_domain.get(row.state_fips, 0.0) + acs_domain[row.state_fips],
        )
        for row in targets.itertuples(index=False)
    }
    # A state without an FNS count has none to draw to; the state stage's
    # gate then fails the run on it.
    for code in pd.unique(acs_state):
        full_rates.setdefault(str(code), 0.0)
    assigned_view, diagnostics = with_us_snap_state_take_up(
        frame.select(acs_persons),
        is_snap_eligible=domain,
        state_fips=acs_state,
        state_targets=residuals,
        seed=int(seed),
        fill_propensity=propensity,
        fill_propensity_record=fill_propensity.record(),
        benefit_month_share=acs_share,
        reported_receipt=reported,
        draw_keys=keys,
        off_domain_state_rates=pd.DataFrame(
            {"state_fips": list(full_rates), "rate": list(full_rates.values())}
        ),
    )
    assigned_table = assigned_view.table("spm_unit")
    if not np.array_equal(assigned_table["spm_unit_id"].to_numpy(), acs_ids):
        raise ValueError("The SNAP state stage reordered the ACS SPM units.")
    assigned = assigned_table[_COLUMN].to_numpy(dtype=bool)
    del assigned_view, assigned_table

    final = flags.copy()
    final[acs] = assigned
    updated = copy_for_pandas_writes(spm_unit)
    updated[_COLUMN] = final
    result = frame.replace_tables(spm_unit=updated)

    # The units outside the domain whose flags the full rate's draw sets.
    off_domain_drawn = ~domain & ~reported
    states = []
    by_state = {
        row["state_fips"]: row for row in diagnostics.get("states", ())
    }  # the national stage's rows, at the residuals
    for row in targets.itertuples(index=False):
        code = row.state_fips
        here = acs_state == code
        stage_row = by_state.get(code, {})
        donor_households = donor_part.get(code, 0.0)
        domain_here = here & domain
        off_drawn = here & off_domain_drawn
        states.append(
            {
                "state_fips": code,
                "fns_households": float(row.target),
                "donor_take_up_households": donor_households,
                "donor_domain_households": donor_domain.get(code, 0.0),
                "residual_target": max(0.0, float(row.target) - donor_households),
                "residual_floored": bool(float(row.target) <= donor_households),
                "full_state_rate": full_rates[code],
                "acs_spm_units": int(here.sum()),
                "domain_units": int(domain_here.sum()),
                "domain_households": acs_domain[code],
                "off_domain_units": int((here & ~domain).sum()),
                "off_domain_take_up_share": (
                    _share(acs_weights[off_drawn], assigned[off_drawn])
                    if off_drawn.any()
                    else None
                ),
                "anchored_units": int((here & reported).sum()),
                "anchored_domain_households": float(
                    month_weight[domain_here & reported].sum()
                ),
                "filled_units": int((domain_here & assigned & ~reported).sum()),
                "assigned_households": float(
                    month_weight[domain_here & assigned].sum()
                ),
                "take_up_share_in_domain": (
                    _share(month_weight[domain_here], assigned[domain_here])
                    if domain_here.any()
                    else None
                ),
                "saturated": bool(stage_row.get("saturated", False)),
            }
        )
    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_SNAP_TAKE_UP_ISSUE,
        "method": ACS_LOCAL_SNAP_TAKE_UP_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "seed": int(seed),
        "column": _COLUMN,
        "draw_key": ACS_LOCAL_SNAP_DRAW_KEY,
        "acs_spm_units": int(acs.sum()),
        "acs_households": int(len(acs_households)),
        "weights_basis": _WEIGHTS_BASIS,
        "target_basis": _TARGET_BASIS,
        "domain_definition": ACS_LOCAL_SNAP_DOMAIN_DEFINITION,
        "off_domain_rate_basis": _OFF_DOMAIN_RATE_BASIS,
        "off_domain_take_up_share_basis": _OFF_DOMAIN_SHARE_BASIS,
        "engine_prepass": {
            "rows": "donor_households_then_acs_households",
            "variable": ACS_LOCAL_SNAP_MONTH_SHARE_VARIABLE,
            "donor_spm_units": int(donor.sum()),
            "donor_domain_units": int((donor_share > 0).sum()),
            "acs_domain_units": int(domain.sum()),
        },
        "anchor": {
            "column": _REPORTED,
            "definition": _ANCHOR_DEFINITION,
            "anchored_units": int(reported.sum()),
            "missing_receipt_units_as_non_reporters": int((~reported_present).sum()),
        },
        "fill_propensity": {
            "source": None
            if fill_propensity_source is None
            else dict(fill_propensity_source),
            # Which stored shape the donor's record had: the joint table, or
            # the asset-only factors of a donor built before it.
            "shape": snap_fill_propensity_shape(fill_propensity),
            "acs_income_nulls_read_as_engine_default": income_nulls,
            "record": fill_propensity.record(),
        },
        "states": states,
        "residual_floored_states": [
            row["state_fips"] for row in states if row["residual_floored"]
        ],
        "saturated_states": list(diagnostics.get("saturated_states", ())),
        "national": {
            "fns_households": float(targets["target"].sum()),
            "donor_take_up_households": float(sum(donor_part.values())),
            "donor_domain_households": float(sum(donor_domain.values())),
            "residual_target": float(sum(row["residual_target"] for row in states)),
            "domain_households": float(month_weight[domain].sum()),
            "assigned_households": float(month_weight[domain & assigned].sum()),
            "take_up_share_in_domain": _share(month_weight[domain], assigned[domain]),
            "off_domain_take_up_share": (
                _share(acs_weights[off_domain_drawn], assigned[off_domain_drawn])
                if off_domain_drawn.any()
                else None
            ),
        },
        # Finalize's take-up gate reports the share of all ACS units that take
        # up, without the band set for the engine-free national-rate draw.
        "engine_free_draw": {
            "acs_units_changed": int((assigned != engine_free).sum()),
            "weighted_take_up_share_before": _share(acs_weights, engine_free),
            "weighted_take_up_share_after": _share(acs_weights, assigned),
        },
        "diagnostics": _json_ready(diagnostics),
        "assigned_sha256": _assignment_sha256(acs_ids, assigned),
    }
    return result, _json_ready(receipt)


def acs_local_snap_take_up_assignment(frame: Frame) -> pd.DataFrame:
    """The ACS SPM units' ids and complete SNAP take-up, in SPM-unit order.

    Raises:
        ValueError: If origin tags are missing or an ACS cell is missing.
    """

    acs, _persons = _origin_masks(frame)
    spm_unit = frame.table("spm_unit")
    if _COLUMN not in spm_unit:
        raise ValueError(f"The frame has no {_COLUMN}.")
    flags, present = _flags(spm_unit.loc[acs, _COLUMN])
    if not present.all():
        raise ValueError(
            f"{_COLUMN} is not complete on the ACS SPM units; run the ACS local "
            "SNAP take-up stage first."
        )
    return pd.DataFrame(
        {"spm_unit_id": spm_unit.loc[acs, "spm_unit_id"].to_numpy(), _COLUMN: flags}
    )


def with_recorded_acs_local_snap_take_up(
    frame: Frame, recorded: pd.DataFrame, *, assigned_sha256: str
) -> Frame:
    """Apply a recorded ACS assignment and prove it reproduces its digest.

    ``recorded`` is :func:`acs_local_snap_take_up_assignment` of the frame the
    stage ran on. It must cover exactly this frame's ACS SPM units, in order,
    and hash to ``assigned_sha256``. It replaces the ACS units' flags, which
    hold the engine-free stage's first value until then; donor cells are
    kept.

    Raises:
        ValueError: On any mismatch.
    """

    acs, _persons = _origin_masks(frame)
    spm_unit = frame.table("spm_unit")
    ids = spm_unit.loc[acs, "spm_unit_id"].to_numpy()
    if (
        any(column not in recorded for column in ("spm_unit_id", _COLUMN))
        or len(recorded) != len(ids)
        or not np.array_equal(recorded["spm_unit_id"].to_numpy(), ids)
    ):
        raise ValueError(
            "The recorded ACS SNAP take-up does not cover this frame's ACS SPM "
            "units in order."
        )
    values = np.asarray(recorded[_COLUMN].to_numpy(), dtype=bool)
    if _assignment_sha256(ids, values) != assigned_sha256:
        raise ValueError("The recorded ACS SNAP take-up does not reproduce its digest.")
    if _COLUMN not in spm_unit:
        raise ValueError(f"The frame has no {_COLUMN}.")
    flags, present = _flags(spm_unit[_COLUMN])
    if not present[~acs].all():
        raise ValueError(f"The donor rows' {_COLUMN} is not complete.")
    flags[acs] = values
    updated = copy_for_pandas_writes(spm_unit)
    updated[_COLUMN] = flags
    return frame.replace_tables(spm_unit=updated)


def _receipt_failures(
    receipt: Mapping[str, Any], *, residual_relative_tolerance: float
) -> list[str]:
    """What the receipt's own numbers contradict."""

    failures: list[str] = []
    for row in receipt.get("states", ()):
        count = float(row.get("fns_households", np.nan))
        donor = float(row.get("donor_take_up_households", np.nan))
        residual = float(row.get("residual_target", np.nan))
        expected = max(0.0, count - donor)
        if not np.isfinite([count, donor, residual]).all() or abs(
            residual - expected
        ) > residual_relative_tolerance * max(1.0, abs(expected)):
            failures.append(
                f"state {row.get('state_fips')}: residual {residual} is not the FNS "
                f"count {count} minus the donor part {donor}, floored at 0."
            )
        if bool(row.get("residual_floored")) != (count <= donor):
            failures.append(
                f"state {row.get('state_fips')}: residual_floored disagrees with "
                "its count and donor part."
            )
        domain = float(row.get("donor_domain_households", np.nan)) + float(
            row.get("domain_households", np.nan)
        )
        rate = float(row.get("full_state_rate", np.nan))
        if (
            not np.isfinite([count, domain, rate]).all()
            or abs(rate - _full_rate(count, domain)) > residual_relative_tolerance
        ):
            failures.append(
                f"state {row.get('state_fips')}: full_state_rate {rate} is not "
                f"the FNS count {count} over the donor and ACS domain "
                f"households {domain}, capped at 1."
            )
    return failures


def acs_local_snap_take_up_signal_gate(
    frame: Frame,
    *,
    receipt: Mapping[str, Any] | None,
    residual_relative_tolerance: float,
) -> GateResult:
    """Require the ACS SNAP take-up this stage recorded, count-faithful.

    Fails when the receipt is missing or of another method, the ACS flags are
    incomplete or are not the receipt's assignment, an ACS ``receives_snap``
    reporter does not take up, a state's residual is not its FNS count minus
    the donor part (floored at 0) or its full rate is not its count over the
    donor and ACS domain households (capped at 1), or the national stage's
    gate (``us_snap_state_take_up_gate`` at ``US_SNAP_CASELOAD_TOLERANCE``)
    fails on the stage's diagnostics at the residuals. The share of all ACS
    units that take up is reported, not graded.

    ``residual_relative_tolerance`` is the entry's in ``us/checks.json``, its
    only source (microcosm#1585 item 11): a receipt's residual may differ
    from its count minus the donor part by that share of the count, and its
    full rate from its count over the domain by that much, since each pair is
    written from the same floats and only a changed formula differs. The
    state re-grade runs at the national stage's own tolerance.
    """

    failures: list[str] = []
    details: dict[str, Any] = {}
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("issue") != ACS_LOCAL_SNAP_TAKE_UP_ISSUE
        or receipt.get("method") != ACS_LOCAL_SNAP_TAKE_UP_METHOD
    ):
        return GateResult(
            name=ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME,
            passed=False,
            failures=(
                "no ACS local SNAP take-up receipt "
                f"({ACS_LOCAL_SNAP_TAKE_UP_ISSUE}): the ACS rows carry the "
                "engine-free national-rate draw.",
            ),
            details=details,
        )
    try:
        assignment = acs_local_snap_take_up_assignment(frame)
    except ValueError as error:
        failures.append(str(error))
    else:
        if _assignment_sha256(
            assignment["spm_unit_id"].to_numpy(), assignment[_COLUMN].to_numpy()
        ) != receipt.get("assigned_sha256"):
            failures.append(
                "the ACS SPM units' SNAP take-up is not the assignment the "
                "receipt records."
            )
        acs, _persons = _origin_masks(frame)
        spm_unit = frame.table("spm_unit")
        if _REPORTED in spm_unit:
            reported, _ = _flags(spm_unit.loc[acs, _REPORTED])
            dropped = int((reported & ~assignment[_COLUMN].to_numpy()).sum())
            details["reporters_not_taking_up"] = dropped
            if dropped:
                failures.append(
                    f"{dropped} ACS SPM unit(s) report SNAP receipt but carry no "
                    "take-up."
                )
        else:
            failures.append(f"missing spm_unit.{_REPORTED}.")
    failures += _receipt_failures(
        receipt, residual_relative_tolerance=residual_relative_tolerance
    )
    if "tanf_receipt" in receipt:
        from .acs_local_tanf_take_up import acs_local_tanf_take_up_signal_gate

        tanf = acs_local_tanf_take_up_signal_gate(
            frame,
            receipt=receipt["tanf_receipt"],
            residual_relative_tolerance=residual_relative_tolerance,
        )
        details[tanf.name] = {"passed": tanf.passed, "failures": list(tanf.failures)}
        failures.extend(tanf.failures)
    diagnostics = receipt.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        national = us_snap_state_take_up_gate(
            dict(diagnostics), tolerance=US_SNAP_CASELOAD_TOLERANCE
        )
        details["state_gate"] = {
            "passed": national.passed,
            "failures": list(national.failures),
        }
        failures += [f"state stage: {failure}" for failure in national.failures]
    else:
        failures.append("the receipt holds no state-stage diagnostics.")
    engine_free = receipt.get("engine_free_draw") or {}
    details["acs_weighted_take_up_share"] = engine_free.get(
        "weighted_take_up_share_after"
    )
    return GateResult(
        name=ACS_LOCAL_SNAP_TAKE_UP_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details=details,
    )
