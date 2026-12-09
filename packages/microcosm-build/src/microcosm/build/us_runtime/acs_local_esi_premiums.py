"""Employer premiums on the ACS spine of the retained ACS local lane (#454).

The lane's staging frame pools a dense ASEC-by-PUF donor release with the ACS
spine (:func:`~.base_pool.with_optional_acs_spine`). The donor carries
``employer_sponsored_insurance_premiums`` from the ``meps_esi_premiums`` stage.
ACS has no policyholder flag, payment status, coverage tier or firm size, so
the stage cannot run on its rows, and the declared ACS transfer plan does not
name the column. Three steps put it on every row, on the stage's scale:

1. **Qualify the donor** (:func:`prepare_acs_local_esi_premium_donor`). The
   donor must carry the column and the raw ASEC fields the stage read, and
   pass the stage's own signal gate. The transfer then fits on its ASEC
   observation role only (support clone 0), whose wages are the measured CPS
   wages. The lane's other transfers fit on the PUF-detail role, whose wages
   are PUF-imputed while its premium is a copy of the source person's: on
   those rows the premium no longer follows the wage predictor.
2. **Transfer** the column onto the ACS rows with the lane's own one-family
   plan (:func:`acs_local_esi_premium_transfer_target_families`). The declared
   ACS plan and the shared pool plan are untouched; neither names the column.
3. **Anchor** the pooled frame (:func:`with_acs_local_esi_premium_anchor`)
   with the mixed-frame kernel,
   :func:`~.esi_premiums.with_us_esi_premium_pool_anchor`: it clears the
   premium where the ACS person reports zero wages and scales the rest so both
   spines carry the same weighted premium per unit of household mass. The
   donor rows are never rewritten.

The kernel tells the two kinds of row apart by the CPS record id
(``PERIDNUM``) and the raw ASEC fields, which the donor rows carry and the ACS
rows do not, as the ESI gates do with ``allow_transferred_rows=True``. Every
call this module makes to those gates passes it: the pooled frame holds
transferred rows by design. The kernel refuses a transferred row whose wage
is missing. ACS PUMS leaves ``WAGP`` blank below age 15, outside its earnings
universe, and the lane keeps that blank in the staging frame. The anchor
therefore reads those
people's wages as zero under the named universe rule of
:mod:`.acs_income_universe`, in its view of the frame only. A blank raw
``WAGP`` at age 15 or older is refused, however the mapped wage was filled.

The kernel also resolves that rule itself
(:func:`~.acs_income_universe.resolve_acs_pums_earnings_universe`), but only
on rows whose support channel is ``"acs"``. This lane's ACS rows carry the
late spine's channel (``acs_2024_1yr``), so the kernel's check sees none of
them, and the lane applies the rule before calling it
(:func:`_wages_under_the_acs_universe`).

Invariant: the lane-wide weighted column equals the donor rows' weighted
column divided by their share of household mass. Pooling multiplies every
donor household weight by that share, so the lane-wide column is the donor
release's own.

The kernel and both gates read a handful of columns, but the kernel copies
every table it is given and each gate copies the person table. This module
hands them a narrow view of the pooled frame: the staging frame holds two full
spines, and the lane's memory budget has no room for further copies of them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_runtime import SourceRuntimeError
from microcosm.build.us_runtime.acs_income_universe import (
    ACS_PUMS_EARNINGS_MINIMUM_AGE,
    ACS_PUMS_EARNINGS_SOURCE_COLUMNS,
)
from microcosm.build.us_runtime.acs_transfer import (
    TargetFamilies,
    resolve_acs_donor_channel,
)
from microcosm.build.us_runtime.esi_premiums import (
    US_ESI_EMPLOYER_PREMIUM_COLUMN,
    US_ESI_PREMIUMS_OUTPUT_COLUMNS,
    US_ESI_PREMIUMS_POOL_ANCHOR_PERSON_INPUTS,
    US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS,
    US_ESI_PREMIUMS_WAGE_COLUMN,
    _cps_record_evidence,
    us_esi_premiums_anchor_gate,
    us_esi_premiums_signal_gate,
    with_us_esi_premium_pool_anchor,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    has_assembled_support_metadata,
    has_support_role_metadata,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_ESI_PREMIUM_FAMILY",
    "ACS_LOCAL_ESI_PREMIUM_GATE_HOUSEHOLD_COLUMNS",
    "ACS_LOCAL_ESI_PREMIUM_GATE_PERSON_COLUMNS",
    "acs_local_esi_premium_anchor_gate",
    "acs_local_esi_premium_gate_payload",
    "acs_local_esi_premium_gates",
    "acs_local_esi_premium_signal_gate",
    "acs_local_esi_premium_transfer_target_families",
    "prepare_acs_local_esi_premium_donor",
    "with_acs_local_esi_premium_anchor",
]

#: The lane plan's family name. No other transfer plan names the premium: the
#: declared ACS plan and the shared pool plan
#: (``multispine_pool.pool_transfer_target_families``) carry no ESI family.
ACS_LOCAL_ESI_PREMIUM_FAMILY = "source_operator_esi_premiums"

_PERSON = US_SCHEMA.person_entity
_STATE_COLUMN = "state_fips"
#: Raw ASEC person fields whose presence marks a row the stage derived itself.
_RAW_EVIDENCE_COLUMNS: tuple[str, ...] = tuple(
    column
    for column in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS
    if column != _STATE_COLUMN
)
#: The CPS record id. The kernel requires it beside the raw fields on every
#: row the stage derived, and blank on every transferred row.
_CPS_RECORD_ID_COLUMN = "PERIDNUM"
_CLONE_INDEX_COLUMN = support_clone_index_column(_PERSON)
_SOURCE_ID_COLUMN = support_source_id_column(_PERSON)
_AGE_COLUMN = "age"
#: The raw PUMS field the ACS wage is mapped from, and the named rule that
#: makes its blank a zero: the field applies to people aged 15 and older.
_ACS_WAGE_SOURCE_COLUMN = ACS_PUMS_EARNINGS_SOURCE_COLUMNS[US_ESI_PREMIUMS_WAGE_COLUMN]
_ACS_WAGE_UNIVERSE_RULE = (
    f"acs_2024_pums_{_ACS_WAGE_SOURCE_COLUMN.lower()}"
    f"_age_{ACS_PUMS_EARNINGS_MINIMUM_AGE}_plus"
)
#: Person columns the pool anchor kernel reads, without the support source
#: id. Given both the source id and the clone index, the kernel looks a
#: clone's wages up by ``person_source_id`` across the whole frame, so it
#: needs that id unique there. This lane does not make it so: ACS rows keep
#: their pre-remap ids as source ids, which can repeat a donor's. Every ACS
#: row here is its own source record, so the view omits the source id and the
#: kernel reads each row's own wages. The clone index stays: the kernel's
#: ACS earnings universe requires it.
_ANCHOR_PERSON_COLUMNS: tuple[str, ...] = (
    *US_ESI_PREMIUMS_OUTPUT_COLUMNS,
    *(
        column
        for column in US_ESI_PREMIUMS_POOL_ANCHOR_PERSON_INPUTS
        if column != _SOURCE_ID_COLUMN
    ),
)
#: Person columns the two ESI gates read: the output, the raw fields and
#: State the cells are recomputed from, the record id that settles each
#: row's kind, wages and support provenance for the transferred-row summary,
#: and the stable source identity the donor's clones are compared by.
_GATE_PERSON_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *US_ESI_PREMIUMS_OUTPUT_COLUMNS,
            *US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS,
            *US_ESI_PREMIUMS_POOL_ANCHOR_PERSON_INPUTS,
            "source_year",
            "source_household_id",
            "source_person_id",
        )
    )
)
_GATE_HOUSEHOLD_COLUMNS: tuple[str, ...] = (_STATE_COLUMN,)
#: The columns the two gates read, for a caller that loads only some columns
#: of the calibrated file (R2's finalize).
ACS_LOCAL_ESI_PREMIUM_GATE_PERSON_COLUMNS: tuple[str, ...] = _GATE_PERSON_COLUMNS
ACS_LOCAL_ESI_PREMIUM_GATE_HOUSEHOLD_COLUMNS: tuple[str, ...] = _GATE_HOUSEHOLD_COLUMNS


def acs_local_esi_premium_transfer_target_families() -> TargetFamilies:
    """The lane's separate ASEC-only pass for the employer premium."""

    return {_PERSON: {ACS_LOCAL_ESI_PREMIUM_FAMILY: US_ESI_PREMIUMS_OUTPUT_COLUMNS}}


def _narrow_view(
    frame: Frame,
    *,
    person_columns: tuple[str, ...],
    household_columns: tuple[str, ...] = (),
    person_values: Mapping[str, np.ndarray] | None = None,
) -> Frame:
    """The frame's structure and weights with only the named value columns.

    ``person_values`` replaces a person column in the view; the frame's own
    column is not touched.
    """

    schema = frame.schema
    tables: dict[str, pd.DataFrame] = {}
    for entity in frame.entities:
        table = frame.table(entity)
        if entity == schema.person_entity:
            keep = [
                schema.entity_id_column(entity),
                *(schema.membership_column(group) for group in schema.group_entities),
                *person_columns,
            ]
        else:
            keep = [schema.entity_id_column(entity)]
            if entity == "household":
                keep.extend(household_columns)
        present = list(dict.fromkeys(column for column in keep if column in table))
        tables[entity] = table.loc[:, present]
    if person_values:
        person = tables[schema.person_entity].copy(deep=False)
        for column, values in person_values.items():
            person[column] = values
        tables[schema.person_entity] = person
    return Frame(
        tables,
        schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def prepare_acs_local_esi_premium_donor(
    frame: Frame,
) -> tuple[Frame, dict[str, object]]:
    """Qualify the dense donor and select the rows the lane's transfer fits on.

    Refuses a donor that lacks the stage's output or the raw ASEC fields it
    read, that has a row without every raw field or without a CPS record id,
    that fails the stage's signal gate, or whose support roles cannot be told
    apart. Returns the ASEC observation role (support clone 0) and a receipt.
    The donor frame itself is not changed.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("Local ESI premium donor requires the US schema.")
    person = frame.table(_PERSON)
    missing = [
        column
        for column in (*US_ESI_PREMIUMS_OUTPUT_COLUMNS, *_RAW_EVIDENCE_COLUMNS)
        if column not in person
    ]
    if missing:
        raise ValueError(
            f"Local ESI premium donor lacks {missing}: the donor release was "
            "built without the meps_esi_premiums stage (microcosm#454). The "
            "lane transfers the employer premium from a donor that carries it "
            "and never defaults it."
        )
    if _CPS_RECORD_ID_COLUMN not in person:
        raise ValueError(
            f"Local ESI premium donor lacks {_CPS_RECORD_ID_COLUMN!r}, the CPS "
            "record id that marks its rows as the ones the stage derived. "
            "Without it the pooled frame cannot tell them from the ACS rows."
        )
    if US_ESI_PREMIUMS_WAGE_COLUMN not in person:
        raise ValueError(
            f"Local ESI premium donor lacks {US_ESI_PREMIUMS_WAGE_COLUMN!r}, the "
            "wage the transfer conditions the premium on."
        )
    if not has_support_role_metadata(
        person, entity=_PERSON
    ) or has_assembled_support_metadata(person, entity=_PERSON):
        raise ValueError(
            "Local ESI premium donor requires explicit legacy ASEC observation "
            "roles; unclassified or multispine records need their own source "
            "lineage."
        )
    # Every donor row is a CPS record the stage derived its premium from, so
    # it carries every raw field and a record id, refused here before any fit.
    # The gate below grades by row kind, as it grades the pooled frame: a row
    # that lost both would pass it as a transferred row, without a ratio check
    # when its household holds no weight, and its observation role would
    # still reach the fit.
    complete = (
        person[list(_RAW_EVIDENCE_COLUMNS)].notna().all(axis=1).to_numpy(dtype=bool)
    )
    recorded = _cps_record_evidence(person)
    gaps = [
        f"{int(count)} row(s) {what}"
        for count, what in (
            ((~complete).sum(), "without every raw ASEC field"),
            (
                (~recorded).sum(),
                f"without a CPS record id ({_CPS_RECORD_ID_COLUMN!r})",
            ),
        )
        if count
    ]
    if gaps:
        raise ValueError(
            f"Local ESI premium donor has {' and '.join(gaps)}. Every donor row "
            "is a CPS record whose premium the stage derived, so it carries "
            "both; the lane never fits the transfer on a row that lost them."
        )
    gate = us_esi_premiums_signal_gate(
        _narrow_view(
            frame,
            person_columns=_GATE_PERSON_COLUMNS,
            household_columns=_GATE_HOUSEHOLD_COLUMNS,
        ),
        allow_transferred_rows=True,
    )
    if not gate.passed:
        raise ValueError(
            "Local ESI premium donor fails the meps_esi_premiums signal gate: "
            + "; ".join(gate.failures)
        )
    donor, role = resolve_acs_donor_channel(frame, BASE_ASEC_SUPPORT_CHANNEL)
    donor_person = donor.table(_PERSON)
    employer = donor_person[US_ESI_EMPLOYER_PREMIUM_COLUMN].to_numpy(dtype=np.float64)
    wages = pd.to_numeric(
        donor_person[US_ESI_PREMIUMS_WAGE_COLUMN], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(wages).all():
        raise ValueError(
            "Local ESI premium donor has ASEC observations with no "
            f"{US_ESI_PREMIUMS_WAGE_COLUMN!r}; the transfer never treats a "
            "missing wage as zero."
        )
    weights = np.asarray(frame.resolve_weights(_PERSON).values, dtype=np.float64)
    donor_weights = np.asarray(donor.resolve_weights(_PERSON).values, dtype=np.float64)
    positive = employer > 0
    return donor, {
        "producer": "meps_esi_premiums",
        "donor_channel": role,
        "donor_wage_column": US_ESI_PREMIUMS_WAGE_COLUMN,
        "donor_wage_basis": "measured CPS ASEC wages of the observation role",
        "donor_rows": int(frame.n(_PERSON)),
        "asec_observation_rows": int(donor.n(_PERSON)),
        "donor_employer_premium_total": float(
            weights @ person[US_ESI_EMPLOYER_PREMIUM_COLUMN].to_numpy(dtype=np.float64)
        ),
        "asec_observation_positive_share": (
            float(donor_weights[positive].sum() / donor_weights.sum())
            if donor_weights.sum()
            else 0.0
        ),
        # The structural zero the transfer has to learn: how much of the
        # observation role's premium mass sits on people with no measured
        # wages (employed at interview, no wages in the income year).
        "asec_observation_premium_share_without_wages": (
            float(
                donor_weights[positive & ~(wages > 0)]
                @ employer[positive & ~(wages > 0)]
            )
            / float(donor_weights @ employer)
            if float(donor_weights @ employer)
            else 0.0
        ),
        "donor_signal_gate": {"passed": True, "failures": []},
    }


def _wages_under_the_acs_universe(
    person: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, object]]:
    """Wages for the anchor's view, under the ACS PUMS earnings universe.

    PUMS asks ``WAGP`` of people aged 15 and older and leaves it blank below.
    The lane keeps that blank in the staging frame, and the anchor refuses a
    missing wage, so a transferred row below the age floor whose raw field is
    blank and whose mapped wage is null reads as a zero wage here, in the view
    only. The rest of the rule is refused as
    :func:`~.acs_income_universe.resolve_acs_pums_earnings_universe` refuses
    it on rows with the ``"acs"`` support channel:

    - a blank raw field at 15 or older, or at an unknown age, is missing
      evidence however a producer filled the mapped wage;
    - below 15, a raw field that is not blank or a mapped wage that is
      neither null nor zero is a mapping fault.

    Any other missing wage stays missing, and the kernel refuses it.
    """

    wages = pd.to_numeric(
        person[US_ESI_PREMIUMS_WAGE_COLUMN], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    transferred = person[list(_RAW_EVIDENCE_COLUMNS)].isna().all(axis=1).to_numpy()
    age = pd.to_numeric(person[_AGE_COLUMN], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    raw_blank = person[_ACS_WAGE_SOURCE_COLUMN].isna().to_numpy()
    below = transferred & (age < ACS_PUMS_EARNINGS_MINIMUM_AGE)
    # An unknown age is not evidence of being outside the universe.
    eligible = transferred & ~below
    unasked = eligible & raw_blank
    if unasked.any():
        raise SourceRuntimeError(
            f"Local ESI premium anchor: {int(unasked.sum())} transferred row(s) "
            f"aged {ACS_PUMS_EARNINGS_MINIMUM_AGE} or older, or of unknown age, "
            f"have a blank raw {_ACS_WAGE_SOURCE_COLUMN!r}, which PUMS asks of "
            "them. A missing wage is not a zero wage, even after a producer "
            "filled the mapped column."
        )
    mapped_nonzero = np.isfinite(wages) & (wages != 0.0)
    off_universe = below & (~raw_blank | mapped_nonzero)
    if off_universe.any():
        raise SourceRuntimeError(
            f"Local ESI premium anchor: {int(off_universe.sum())} transferred "
            f"row(s) below age {ACS_PUMS_EARNINGS_MINIMUM_AGE} carry a raw "
            f"{_ACS_WAGE_SOURCE_COLUMN!r} or a nonzero mapped wage. PUMS leaves "
            "the field blank there, so this is a mapping fault, not the "
            "universe rule."
        )
    blank = transferred & np.isnan(wages)
    outside = below & np.isnan(wages)
    wages = np.where(outside, 0.0, wages)
    return wages, {
        "rule_id": _ACS_WAGE_UNIVERSE_RULE,
        "minimum_age": ACS_PUMS_EARNINGS_MINIMUM_AGE,
        "raw_source_column": _ACS_WAGE_SOURCE_COLUMN,
        "eligible_transferred_rows": int(eligible.sum()),
        "transferred_rows_below_minimum_age": int(below.sum()),
        "transferred_rows_with_blank_wage": int(blank.sum()),
        "transferred_rows_outside_universe_read_as_zero": int(outside.sum()),
        # The staging frame keeps the source's blanks; the zeros exist in the
        # anchor's view only.
        "frame_cells_written": 0,
    }


def with_acs_local_esi_premium_anchor(frame: Frame) -> tuple[Frame, dict[str, object]]:
    """Hold the pooled lane frame's transferred premiums to the donor's scale.

    Runs :func:`~.esi_premiums.with_us_esi_premium_pool_anchor` on a narrow
    view of ``frame`` and writes the anchored column back. Rows with the raw
    ASEC fields (the donor spine) are never rewritten. On the other rows the
    premium is cleared where the person reports zero wages and the rest is
    scaled by one factor, so both spines carry the same weighted premium per
    unit of household mass. A blank ACS wage below age 15 is a zero wage
    (:func:`_wages_under_the_acs_universe`); any other missing wage is
    refused. A frame already on that scale, or with no transferred row, is
    returned unchanged. Returns the frame and the kernel's receipt.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("Local ESI premium anchor requires the US schema.")
    person = frame.table(_PERSON)
    absent = [column for column in _ANCHOR_PERSON_COLUMNS if column not in person]
    if absent:
        raise SourceRuntimeError(
            f"Local ESI premium anchor: the person table lacks {absent}; it "
            "needs the transferred premium on every row, the raw ASEC fields "
            "that mark the donor rows and the wages that place the structural "
            "zeros."
        )
    if _CLONE_INDEX_COLUMN in person:
        transferred = person[list(_RAW_EVIDENCE_COLUMNS)].isna().all(axis=1)
        clone_index = pd.to_numeric(person[_CLONE_INDEX_COLUMN], errors="coerce")
        clones = transferred & ~clone_index.eq(0)
        if clones.any():
            raise SourceRuntimeError(
                f"Local ESI premium anchor: {int(clones.sum())} row(s) without "
                "raw ASEC fields are not clone-0 source records. The lane reads "
                "each transferred person's own wages; support clones of "
                "transferred rows would need the kernel's lookup by a unique "
                "'person_source_id', which this lane's ids are not."
            )
    wages, wage_universe = _wages_under_the_acs_universe(person)
    view = _narrow_view(
        frame,
        person_columns=_ANCHOR_PERSON_COLUMNS,
        person_values={US_ESI_PREMIUMS_WAGE_COLUMN: wages},
    )
    anchored, receipt = with_us_esi_premium_pool_anchor(view)
    receipt = dict(receipt) | {
        "kernel": "with_us_esi_premium_pool_anchor",
        "transferred_source_record": "each transferred row is its own source record",
        "wage_universe": wage_universe,
        # Why the kernel's own ACS earnings-universe receipt counts no rows.
        "kernel_wage_evidence_scope": (
            "the kernel resolves the ACS earnings universe on rows with the "
            "'acs' support channel; this lane's ACS rows carry the late "
            "spine's, so wage_universe applies the rule"
        ),
    }
    if anchored is view:
        return frame, receipt
    id_column = US_SCHEMA.entity_id_column(_PERSON)
    anchored_person = anchored.table(_PERSON)
    if not np.array_equal(
        anchored_person[id_column].to_numpy(), person[id_column].to_numpy()
    ):
        raise SourceRuntimeError(
            "Local ESI premium anchor: the kernel reordered the person table."
        )
    tables = {
        entity: (person.copy(deep=False) if entity == _PERSON else frame.table(entity))
        for entity in frame.entities
    }
    tables.update({name: frame.link(name) for name in frame.links})
    for column in US_ESI_PREMIUMS_OUTPUT_COLUMNS:
        tables[_PERSON][column] = anchored_person[column].to_numpy(dtype=np.float64)
    result = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )
    return result, receipt


def _gate_view(frame: Frame) -> Frame:
    return _narrow_view(
        frame,
        person_columns=_GATE_PERSON_COLUMNS,
        household_columns=_GATE_HOUSEHOLD_COLUMNS,
    )


def acs_local_esi_premium_signal_gate(frame: Frame) -> GateResult:
    """The ESI premium signal gate on a lane frame, graded by row kind.

    The donor rows, which carry the raw ASEC fields, get the full MEPS-IC
    recomputation, and the ACS rows are compared with them
    (``allow_transferred_rows=True``; Route A's callers keep the default,
    which refuses a transferred row). It runs on a narrow view; the verdict
    is that of the full frame.
    """

    return us_esi_premiums_signal_gate(_gate_view(frame), allow_transferred_rows=True)


def acs_local_esi_premium_anchor_gate(frame: Frame, *, time_period: int) -> GateResult:
    """The ESI premium anchor gate on a lane frame, graded by row kind.

    As :func:`acs_local_esi_premium_signal_gate`, for the anchor-universe
    total against the anchor for ``time_period``.
    """

    return us_esi_premiums_anchor_gate(
        _gate_view(frame), time_period=time_period, allow_transferred_rows=True
    )


def acs_local_esi_premium_gates(
    frame: Frame, *, time_period: int
) -> tuple[GateResult, GateResult]:
    """Both ESI premium gates on a lane frame: ``(signal, anchor)``.

    The gates grade a pooled frame by row kind: the donor rows, which carry
    the raw ASEC fields, get the full MEPS-IC recomputation, and the ACS rows
    are compared with them (``allow_transferred_rows=True``; Route A's callers
    keep the default, which refuses a transferred row). Each gate runs on its
    own narrow view of the frame, with the same columns; the verdicts are
    those of the full frame. The staging build calls this pair; the ACS local
    release calls the two gates one by one, each beside its entry of the gate
    battery's shadow (microcosm#1585 item 11).
    """

    return (
        acs_local_esi_premium_signal_gate(frame),
        acs_local_esi_premium_anchor_gate(frame, time_period=time_period),
    )


def _strict_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json(item) for item in value]
    if isinstance(value, np.generic):
        return _strict_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def acs_local_esi_premium_gate_payload(gate: GateResult) -> dict[str, object]:
    """One gate verdict for a lane summary or gate report.

    Failures are kept verbatim, so a diagnostic build that waived them still
    records what was red. Non-finite detail values become ``null``: the
    staging summary is written as strict JSON.
    """

    return {
        "name": gate.name,
        "passed": bool(gate.passed),
        "failures": list(gate.failures),
        "details": _strict_json(dict(gate.details)),
    }
