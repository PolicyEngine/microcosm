"""Runtime-owned take-up and default-fill inputs for the ACS rows of the
retained ACS local lane.

The ACS transfer leaves take-up draws to the runtime, and the local lane runs
neither ``snap_take_up`` nor ``snap_state_take_up``. Every ACS SPM unit
therefore reached the engine pass with ``takes_up_snap_if_eligible`` and
``takes_up_tanf_if_eligible`` missing, and the reviewed-null fill gave them
the engine default, ``True``: every eligible ACS unit took both programs up
(microcosm#1019, the take-up counterpart of the #765 hours defect).

This is a fresh-build repair for that lane. It fills only missing cells on
ACS-spine rows; donor-spine values and any stored ACS value are kept.

- SNAP follows :mod:`~microcosm.build.us_runtime.snap_take_up`: a unit with
  reported ``receives_snap`` always takes up, and non-reporters draw at the
  rate that puts the weighted ACS take-up share on the national FNS
  participation rate of the ``snap_take_up`` manifest stage. On ACS rows the
  reporters are constrained by native household ``FS``: the only SPM unit of
  an FS == 1 housing unit, or in one with several units the units the QRF
  names (the reference unit when it names none), which staging writes over
  the QRF transfer
  (:mod:`~microcosm.build.us_runtime.acs_local_receipt_anchors`,
  microcosm#1022).
- TANF initially uses the take-up contract's seeded Bernoulli draw at its
  administrative rate, with no receipt anchor, exactly as the contract seeds
  it elsewhere. Because the draw is independent of the transferred
  ``receives_tanf``, the receipt cross-tabs the two on ACS units and reports
  the weighted share of TANF reporters that drew ``False`` (informational,
  never graded).
- EITC uses the same contract's seeded Bernoulli draw, on tax units, at the
  National Taxpayer Advocate's rates by number of qualifying children
  (counted from members' ages), also with no receipt anchor (microcosm#1675).
  At the engine default every eligible ACS tax unit claimed the credit, and
  the release's state SOI EITC targets then shrank the weights of eligible
  ACS units instead of choosing claimants among them, the bias the SSI and
  Medicaid stage avoids for Medicaid (microcosm#170).
- WIC take-up is not drawn here: staging draws the ACS rows' decisions with
  the national generator
  (:mod:`~microcosm.build.us_runtime.acs_local_wic_take_up`, microcosm#1154).
  This stage refuses a frame where the column is incomplete, and the gate
  grades it on both spines.

Three more inputs reached the engine pass missing on every ACS row and took
an engine default that biases SNAP (microcosm#1022). None needs the engine:

- ``is_snap_abawd_discretionary_exempt`` (person) mirrors the donor's
  :mod:`~microcosm.build.us_runtime.snap_discretionary_exemption` seeding:
  a person aged 18-64 is flagged when a stable draw falls below the
  ``snap_abawd_discretionary_exemption`` manifest rate. ACS persons carry no
  complete source identity, so the draws key on
  ``acs_2024_1yr:SERIALNO:SPORDER`` (``SPORDER`` alone repeats in every
  household). The flag is a cap-based proxy, not an observed exemption
  assignment: no survey records which people a state exempts, so, like the
  donor, it is an upper-bound propensity drawn at the statutory cap across
  all adults 18-64, which the engine intersects with modeled ABAWD coverage.
  Actual state usage runs below the cap.
- ``receives_housing_assistance`` (SPM unit) copies the transferred
  ``takes_up_housing_assistance_if_eligible``; on the donor both come from
  ``SPM_CAPHOUSESUB > 0`` and are equal by construction
  (:mod:`~microcosm.build.us_runtime.housing_inputs`). Units in an ACS
  group-quarters household (``TYPEHUGQ`` 2/3) have no housing unit and get
  ``False``. Staging sets their transferred take-up flag False too
  (microcosm#975, ``acs_local_group_quarters_housing``).
- ``takes_up_medicare_if_eligible`` (person) is native ACS ``HINS3 == 1``
  (Medicare coverage at interview), the ACS counterpart of the donor's
  measured ``MCARE == 1``
  (:mod:`~microcosm.build.us_runtime.medicare_take_up`): coverage is the
  take-up signal and the engine applies eligibility. ``HINS3`` covers every
  person; a blank or a code other than 1/2 reads as not covered, and the
  receipt and gate count both (unweighted, weighted and at 65+) for review.

One more shipped at an engine default although it does not move SNAP in
practice (microcosm#1022); the helpers of
:mod:`~microcosm.build.us_runtime.acs_local_vehicles_head_start` fill it here
too:

- ``takes_up_head_start_if_eligible`` (person): persons aged 3-5 draw a
  stable uniform keyed on ``acs_2024_1yr:SERIALNO:SPORDER`` and take up below
  the donor spine's weighted share there, the output of the donor's SIPP
  model; everyone else is ``False``.

The same helpers record native ACS ``VEH`` in the receipt as vehicle
availability only. ``VEH`` counts vehicles available, long-term leased and
employer-provided ones included, while ``household_vehicles_owned`` is an
owned count that San Francisco CAAP, Los Angeles General Relief and
``lives_in_vehicle`` read on its own, so ``VEH`` is written to no engine
input (microcosm#1064 review): ``household_vehicles_owned`` and
``household_vehicles_value`` keep the reviewed engine default, 0, on ACS
rows, and the gate fails on any other ACS owned count.

SNAP draws come from :func:`~microcosm.build.us_runtime.take_up._stable_unit_draws`,
which keys a unit without complete source identity on its own ids, so the
assignment depends only on ``seed``, the frame and its weights. That draw is
the flag's first value only: the engine pre-pass of the SNAP take-up stage
needs every engine input filled, and that stage
(:mod:`~microcosm.build.us_runtime.acs_local_snap_take_up`, microcosm#1712
part B) then owns the final value on ACS rows, with the national lane's
per-state recalibration to FNS households. Other ``takes_up_*`` flags on ACS
rows are not this stage's: SSI and Medicaid take-up are assigned after an
engine pre-pass by
:mod:`~microcosm.build.us_runtime.acs_local_ssi_medicaid_take_up`, ACA
take-up and the Marketplace plan ratio after one more by
:mod:`~microcosm.build.us_runtime.acs_local_aca_take_up` (microcosm#1720),
and the rest still ship at the engine default (microcosm#1022). Early Head
Start's flag is not stored either, and from policyengine-us 2.239.23 a dataset
without it pays no Early Head Start. The gate here does not grade them.

The gate's own thresholds (the discretionary and Head Start share factors
and the Medicare share floor at 65+) are the take-up entry's in
``us/checks.json``, their only source (microcosm#1585 item 11). The stage
takes the ones its receipt records as keywords, which the release tool reads
from the same entry. The TANF share band is the shared take-up band
(:data:`_SHARE_BANDS`), which the entry declares and the gate battery pins
equal to it; SNAP has none here (microcosm#1712 part B).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.acs_local_vehicles_head_start import (
    ACS_VEHICLES_AVAILABLE,
    HEAD_START_AGES,
    US_HEAD_START_TAKE_UP_COLUMN,
    US_VEHICLES_OWNED_COLUMN,
    donor_head_start_share,
    grade_head_start,
    grade_vehicles_owned,
    head_start_fill,
    vehicles_available_summary,
)
from microcosm.build.us_runtime.acs_local_wic_take_up import (
    US_WIC_TAKE_UP_COLUMN,
    require_complete_us_wic_take_up,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import ASEC_PUF_DONOR_SPINE
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.medicare_take_up import (
    US_MEDICARE_TAKE_UP_OUTPUT_COLUMNS,
)
from microcosm.build.us_runtime.snap_discretionary_exemption import (
    _COVERED_AGE_RANGE,
    US_SNAP_DISCRETIONARY_EXEMPTION_OUTPUT_COLUMN,
    _exemption_rate,
    _stable_person_draws,
    us_snap_discretionary_exemption_stage_spec,
)
from microcosm.build.us_runtime.snap_take_up import (
    US_SNAP_TAKE_UP_OUTPUT_COLUMN,
    _take_up_rate,
    us_snap_take_up_stage_spec,
)
from microcosm.build.us_runtime.take_up import (
    US_TAKE_UP_SHARE_BAND,
    _eitc_child_count_by_tax_unit,
    _seed_program,
    _stable_unit_draws,
    _units_with_source_identity,
)
from microcosm.build.us_runtime.take_up_contract import (
    TakeUpProgram,
    seeded_take_up_programs,
)
from microcosm.frame import Frame, copy_for_pandas_writes
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_EITC_TAKE_UP_ISSUE",
    "ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE",
    "ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS",
    "ACS_LOCAL_TAKE_UP_COLUMNS",
    "ACS_LOCAL_TAKE_UP_GATE_NAME",
    "ACS_VEHICLES_AVAILABLE_RECEIPT",
    "US_EITC_TAKE_UP_OUTPUT_COLUMN",
    "US_HOUSING_ASSISTANCE_RECEIPT_COLUMN",
    "US_TANF_TAKE_UP_OUTPUT_COLUMN",
    "acs_local_take_up_signal_gate",
    "with_acs_local_take_up_inputs",
]

US_TANF_TAKE_UP_OUTPUT_COLUMN = "takes_up_tanf_if_eligible"
US_HOUSING_ASSISTANCE_RECEIPT_COLUMN = "receives_housing_assistance"
#: The tax-unit take-up flag this stage owns on ACS rows (microcosm#1675).
US_EITC_TAKE_UP_OUTPUT_COLUMN = "takes_up_eitc"
ACS_LOCAL_EITC_TAKE_UP_ISSUE = "microcosm#1675"

#: The SPM-unit take-up flags this stage owns on ACS rows.
ACS_LOCAL_TAKE_UP_COLUMNS: tuple[str, ...] = (
    US_SNAP_TAKE_UP_OUTPUT_COLUMN,
    US_TANF_TAKE_UP_OUTPUT_COLUMN,
)
ACS_LOCAL_TAKE_UP_GATE_NAME = "acs_local_take_up_signal"

ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE = "microcosm#1022"
_DISCRETIONARY = US_SNAP_DISCRETIONARY_EXEMPTION_OUTPUT_COLUMN
_HOUSING = US_HOUSING_ASSISTANCE_RECEIPT_COLUMN
(_MEDICARE,) = US_MEDICARE_TAKE_UP_OUTPUT_COLUMNS
_VEHICLES_OWNED = US_VEHICLES_OWNED_COLUMN
_HEAD_START = US_HEAD_START_TAKE_UP_COLUMN
#: The ``(entity, column)`` inputs this stage fills on ACS rows without the
#: engine (microcosm#1022). ``household_vehicles_owned`` is not one: ACS
#: ``VEH`` counts vehicles available, not owned, so the owned count keeps its
#: reviewed default and ``VEH`` is recorded under
#: :data:`ACS_VEHICLES_AVAILABLE_RECEIPT` (microcosm#1064 review).
ACS_LOCAL_ENGINE_FREE_FILL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("person", _DISCRETIONARY),
    ("spm_unit", _HOUSING),
    ("person", _MEDICARE),
    ("person", _HEAD_START),
)
#: The ``engine_free_fills`` receipt key of the ACS ``VEH`` availability
#: summary, which reaches no engine input.
ACS_VEHICLES_AVAILABLE_RECEIPT = "vehicles_available"

_ID_COLUMN = "spm_unit_id"
_TAX_UNIT_ID_COLUMN = "tax_unit_id"
#: Reported SNAP receipt: the survey anchor (on ACS rows, native household
#: FS from staging, microcosm#1022; the QRF transfer's before it).
_REPORTED_SNAP_COLUMN = "receives_snap"
#: Reported (on ACS rows, QRF-transferred) TANF receipt. It is not an anchor
#: for the TANF draw; the receipt only cross-tabs it against that draw.
_REPORTED_TANF_COLUMN = "receives_tanf"
_SNAP_OPERATION = "derive_snap_take_up"
#: The SPM-unit take-up flags the gate checks on both spines.
_SHARE_COLUMNS = (US_SNAP_TAKE_UP_OUTPUT_COLUMN, US_TANF_TAKE_UP_OUTPUT_COLUMN)
#: The share bands it grades on the ACS spine: the shared take-up bands,
#: which other entries pin too. The take-up entry declares them, and the
#: battery holds that equal to these. SNAP has none: the ACS SNAP take-up
#: stage (microcosm#1712 part B) assigns the ACS rows' SNAP take-up to each
#: state's FNS count and its gate grades those counts at materialize, so the
#: share of all ACS units taking up follows the states' rates, not the
#: national-rate draw ``snap_take_up``'s band was set for. The gate still
#: reports the share.
_SHARE_BANDS: dict[str, tuple[float, float]] = {
    US_TANF_TAKE_UP_OUTPUT_COLUMN: US_TAKE_UP_SHARE_BAND[US_TANF_TAKE_UP_OUTPUT_COLUMN],
}
#: The weighted ACS share band of the EITC take-up flag the gate grades beside
#: the SPM-unit flags: the contract's band. WIC take-up has none here: the
#: national generator draws it at its category rates and staging records the
#: shares (microcosm#1154).
_EITC_SHARE_BAND = US_TAKE_UP_SHARE_BAND[US_EITC_TAKE_UP_OUTPUT_COLUMN]
#: The contract's EITC rate bins by number of qualifying children.
_EITC_CHILD_BINS = ("0", "1", "2", "3+")

_AGE_COLUMN = "age"
_DISCRETIONARY_OPERATION = "derive_snap_abawd_discretionary_exemption"
_DRAW_KEY_FORMAT = f"{ACS_2024_1YR_SPINE}:SERIALNO:SPORDER"

#: The transferred SPM-unit flag the housing receipt copies.
_HOUSING_TAKE_UP = "takes_up_housing_assistance_if_eligible"
_HOUSEHOLD_KIND = "TYPEHUGQ"
_HOUSEHOLD_KINDS = (1, 2, 3)
#: ACS group quarters (institutional, noninstitutional): no housing unit.
_GROUP_QUARTERS_KINDS = (2, 3)

#: ACS Medicare coverage item (1 yes, 2 no), asked of every person.
_MEDICARE_COVERAGE = "HINS3"
_MEDICARE_COVERED = 1
_MEDICARE_CODES = (1, 2)
_MEDICARE_AGE = 65

#: What the engine default would do to each column, for gate failures.
_ENGINE_DEFAULT_EFFECT = {
    _DISCRETIONARY: "no one is discretionarily exempt",
    _HOUSING: "no one receives housing assistance",
    _MEDICARE: "every eligible person enrolls in Medicare",
    _HEAD_START: "every Head Start-eligible child aged 3-5 takes Head Start up",
    US_EITC_TAKE_UP_OUTPUT_COLUMN: "every eligible tax unit claims the EITC",
    US_WIC_TAKE_UP_COLUMN: "every eligible person takes WIC up",
}


def _flags(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Boolean values with missing cells as ``False``, and the present mask."""
    present = values.notna().to_numpy(dtype=bool)
    flags = np.zeros(len(values), dtype=bool)
    flags[present] = values[present].astype(bool).to_numpy(dtype=bool)
    return flags, present


def _numeric(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)


def _snap_rate() -> tuple[float, str]:
    """The national rate and citation of the ``snap_take_up`` manifest stage."""
    stage = us_snap_take_up_stage_spec()
    operations = [op for op in stage.operations if op.kind == _SNAP_OPERATION]
    if len(operations) != 1:
        raise ValueError(
            f"The {stage.stage!r} stage must declare exactly one {_SNAP_OPERATION!r} "
            f"operation; found {len(operations)}."
        )
    rate = _take_up_rate(operations[0])
    return rate, str(operations[0].parameters["take_up_rate"]["source"])


def _discretionary_rate() -> tuple[float, str]:
    """The exemption rate and citation of the donor's manifest stage."""
    stage = us_snap_discretionary_exemption_stage_spec()
    operations = [op for op in stage.operations if op.kind == _DISCRETIONARY_OPERATION]
    if len(operations) != 1:
        raise ValueError(
            f"The {stage.stage!r} stage must declare exactly one "
            f"{_DISCRETIONARY_OPERATION!r} operation; found {len(operations)}."
        )
    rate = _exemption_rate(operations[0])
    return rate, str(operations[0].parameters["exemption_rate"]["source"])


def _discretionary_share_band(
    rate: float, factors: tuple[float, float]
) -> tuple[float, float]:
    low, high = factors
    return rate * low, rate * high


def _covered_age(age: np.ndarray) -> np.ndarray:
    """The donor seeding's potentially ABAWD-covered band; a blank age is not."""
    low, high = _COVERED_AGE_RANGE
    return (age >= low) & (age <= high)


def _contract_program(variable: str) -> TakeUpProgram:
    for program in seeded_take_up_programs():
        if program.variable == variable:
            return program
    raise ValueError(f"The take-up contract does not seed {variable!r}.")


def _tanf_program() -> TakeUpProgram:
    return _contract_program(US_TANF_TAKE_UP_OUTPUT_COLUMN)


def _eitc_program() -> TakeUpProgram:
    return _contract_program(US_EITC_TAKE_UP_OUTPUT_COLUMN)


def _eitc_child_bins(frame: Frame) -> np.ndarray:
    """Each tax unit's contract rate bin ("0", "1", "2", "3+"), in table order."""
    ids = frame.table("tax_unit")[_TAX_UNIT_ID_COLUMN]
    counts = (
        _eitc_child_count_by_tax_unit(frame).reindex(ids).fillna(0).to_numpy(dtype=int)
    )
    return np.where(counts >= 3, "3+", counts.astype(str))


def _filled(values: pd.Series, missing: np.ndarray, assigned: np.ndarray) -> pd.Series:
    if not missing.any():
        return values
    filled = values.astype(object)
    filled.loc[missing] = assigned[missing]
    return filled.astype(bool) if filled.notna().all() else filled


def _share(weights: np.ndarray, flags: np.ndarray) -> float:
    total = float(weights.sum())
    return float(weights[flags].sum()) / total if total > 0 else 0.0


def _tanf_receipt_crosstab(
    spm_unit: pd.DataFrame, weights: np.ndarray
) -> dict[str, object]:
    """Transferred ``receives_tanf`` by assigned TANF take-up (informational).

    TANF take-up is the contract's Bernoulli draw with no receipt anchor, so
    a unit with transferred ``receives_tanf`` can draw ``False``. This
    weighted 2x2 table over the given (ACS) units measures that overlap, and
    ``receives_tanf_drew_false_share`` is the weighted share of reporters
    without take-up. Missing receipt cells read as non-reporters. It is
    recorded for review (microcosm#1051), never graded.
    """
    if _REPORTED_TANF_COLUMN not in spm_unit:
        return {
            "available": False,
            "graded": False,
            "reason": f"spm_unit carries no {_REPORTED_TANF_COLUMN} column",
        }
    reports, reports_present = _flags(spm_unit[_REPORTED_TANF_COLUMN])
    takes_up = _flags(spm_unit[US_TANF_TAKE_UP_OUTPUT_COLUMN])[0]
    total = float(weights.sum())
    cells: dict[str, dict[str, object]] = {}
    for report_label, report_mask in (
        ("receives_tanf", reports),
        ("no_receives_tanf", ~reports),
    ):
        for take_label, take_mask in (
            ("takes_up", takes_up),
            ("no_take_up", ~takes_up),
        ):
            cell = report_mask & take_mask
            weight = float(weights[cell].sum())
            cells[f"{report_label}__{take_label}"] = {
                "units": int(cell.sum()),
                "weight": weight,
                "weight_share": weight / total if total > 0 else 0.0,
            }
    reporter_weight = float(weights[reports].sum())
    drew_false = reports & ~takes_up
    return {
        "available": True,
        "graded": False,
        "units": int(len(reports)),
        "weight": total,
        "missing_receipt_rows_as_non_reporters": int((~reports_present).sum()),
        "cells": cells,
        "receives_tanf_units": int(reports.sum()),
        "receives_tanf_weight": reporter_weight,
        "receives_tanf_drew_false_units": int(drew_false.sum()),
        "receives_tanf_drew_false_share": (
            float(weights[drew_false].sum()) / reporter_weight
            if reporter_weight > 0
            else None
        ),
        "note": (
            "TANF take-up is drawn independently of the transferred "
            "receives_tanf (the take-up contract has no TANF receipt anchor); "
            "this table measures the overlap and is not graded."
        ),
    }


def _hins3_audit(
    coverage: pd.Series, age: np.ndarray, weights: np.ndarray
) -> dict[str, object]:
    """Blank and invalid ``HINS3`` cells among the given persons (informational).

    ``HINS3`` is asked of every person with codes 1/2, so a blank is a loader
    gap and any other value a miscode. Both read as not covered; the counts
    are reported for review (microcosm#1022), never a failure.
    """
    numeric = pd.to_numeric(coverage, errors="coerce").to_numpy(dtype=np.float64)
    blank = coverage.isna().to_numpy(dtype=bool)
    invalid = ~blank & ~np.isin(numeric, _MEDICARE_CODES)
    aged = age >= _MEDICARE_AGE

    def counts(cells: np.ndarray) -> dict[str, object]:
        return {
            "rows": int(cells.sum()),
            "weight": float(weights[cells].sum()),
            "rows_65_plus": int((cells & aged).sum()),
            "weight_65_plus": float(weights[cells & aged].sum()),
        }

    return {
        "persons": int(len(coverage)),
        "persons_65_plus": int(aged.sum()),
        "valid_codes": list(_MEDICARE_CODES),
        "blank": counts(blank),
        "invalid": counts(invalid),
        "treatment": "read as not covered; informational, not graded",
    }


def _acs_person_draw_keys(
    frame: Frame, rows: np.ndarray, *, purpose: str = "discretionary-exemption"
) -> pd.Series:
    """``acs_2024_1yr:SERIALNO:SPORDER`` for the selected persons; unique."""
    household = frame.table("household")
    person = frame.table("person")
    if "SERIALNO" not in household or "SPORDER" not in person:
        raise ValueError(
            f"ACS local take-up keys the {purpose} draws on household "
            "SERIALNO and person SPORDER; the frame lacks one of them."
        )
    selected = person.loc[rows]
    serial = selected["person_household_id"].map(
        household.set_index("household_id")["SERIALNO"]
    )
    order = pd.to_numeric(selected["SPORDER"], errors="coerce")
    if serial.isna().any() or order.isna().any():
        raise ValueError(
            f"Every ACS person in the {purpose} draws needs its household "
            "SERIALNO and its SPORDER."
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
    return keys


def _unit_household_kinds(frame: Frame) -> np.ndarray:
    """``TYPEHUGQ`` of each SPM unit's household, aligned to the spm_unit table.

    NaN where the household table lacks the column, the unit has no member,
    or the household carries no code (donor households).
    """
    unit_ids = frame.table("spm_unit")[_ID_COLUMN]
    household = frame.table("household")
    if _HOUSEHOLD_KIND not in household:
        return np.full(len(unit_ids), np.nan)
    person = frame.table("person")
    unit_household = person.drop_duplicates("person_spm_unit_id").set_index(
        "person_spm_unit_id"
    )["person_household_id"]
    kinds = pd.to_numeric(
        household.set_index("household_id")[_HOUSEHOLD_KIND], errors="coerce"
    )
    return pd.to_numeric(
        unit_ids.map(unit_household).map(kinds), errors="coerce"
    ).to_numpy(dtype=np.float64)


def _discretionary_fill(
    frame: Frame,
    acs_persons: np.ndarray,
    *,
    seed: int,
    discretionary_share_factors: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Missing ACS cells, their seeded flags, and the receipt entry."""
    person = frame.table("person")
    _, present = _flags(person[_DISCRETIONARY])
    missing = acs_persons & ~present
    rate, source = _discretionary_rate()
    covered = _covered_age(_numeric(person[_AGE_COLUMN]))
    assigned = np.zeros(len(person), dtype=bool)
    drawn = missing & covered
    if missing.any():
        # Keys for every filled person, so a repeated key is refused even when
        # the person is outside the covered ages; only the covered draw.
        keys = _acs_person_draw_keys(frame, missing)
        draws = _stable_person_draws(
            pd.DataFrame({"person_id": keys[covered[missing]].to_numpy()}),
            seed=int(seed),
        )
        assigned[drawn] = draws < rate
    return (
        missing,
        assigned,
        {
            "source": (
                "the snap_abawd_discretionary_exemption stage's seeding: age "
                f"{_COVERED_AGE_RANGE[0]}-{_COVERED_AGE_RANGE[1]} and a stable "
                "draw below the manifest rate"
            ),
            "interpretation": (
                "cap-based proxy: an upper-bound propensity drawn at the "
                "statutory cap across all adults "
                f"{_COVERED_AGE_RANGE[0]}-{_COVERED_AGE_RANGE[1]}, not an "
                "observed exemption assignment"
            ),
            "rate": rate,
            "rate_source": source,
            "covered_ages": list(_COVERED_AGE_RANGE),
            "draw_key": _DRAW_KEY_FORMAT,
            "filled_rows": int(missing.sum()),
            "preserved_rows": int((acs_persons & present).sum()),
            "covered_filled_rows": int(drawn.sum()),
            "exempt_filled_rows": int(assigned.sum()),
            "share_band": list(
                _discretionary_share_band(rate, discretionary_share_factors)
            ),
        },
    )


def _housing_fill(
    frame: Frame, acs_units: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Missing ACS receipt cells, their copied flags, and the receipt entry."""
    spm_unit = frame.table("spm_unit")
    _, present = _flags(spm_unit[_HOUSING])
    missing = acs_units & ~present
    take_up, take_up_present = _flags(spm_unit[_HOUSING_TAKE_UP])
    kinds = _unit_household_kinds(frame)
    unknown = missing & ~np.isin(kinds, _HOUSEHOLD_KINDS)
    if unknown.any():
        raise ValueError(
            f"{int(unknown.sum())} ACS SPM unit(s) have no household {_HOUSEHOLD_KIND} "
            "1/2/3; the housing-assistance receipt cannot tell a housing unit from "
            "group quarters."
        )
    group_quarters = np.isin(kinds, _GROUP_QUARTERS_KINDS)
    uncopied = missing & ~group_quarters & ~take_up_present
    if uncopied.any():
        raise ValueError(
            f"{int(uncopied.sum())} ACS housing-unit SPM unit(s) have no transferred "
            f"{_HOUSING_TAKE_UP} to copy into {_HOUSING}."
        )
    assigned = take_up & ~group_quarters
    return (
        missing,
        assigned,
        {
            "source": (
                f"copy of the transferred {_HOUSING_TAKE_UP} (equal to "
                f"{_HOUSING} on the donor by construction); False in "
                f"{_HOUSEHOLD_KIND} 2/3 group quarters"
            ),
            "filled_rows": int(missing.sum()),
            "preserved_rows": int((acs_units & present).sum()),
            "group_quarters_filled_false": int((missing & group_quarters).sum()),
            # Group-quarters units whose take-up flag is True: 0 on a staging
            # run that sets it False there (microcosm#975); this receipt stays
            # False either way.
            "group_quarters_take_up_true": int(
                (acs_units & group_quarters & take_up_present & take_up).sum()
            ),
        },
    )


def _medicare_fill(
    frame: Frame, acs_persons: np.ndarray, *, medicare_aged_share_floor: float
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Missing ACS Medicare cells, their native flags, and the receipt entry."""
    person = frame.table("person")
    _, present = _flags(person[_MEDICARE])
    missing = acs_persons & ~present
    coverage = _numeric(person[_MEDICARE_COVERAGE])
    return (
        missing,
        coverage == _MEDICARE_COVERED,
        {
            "source": (
                f"ACS {_MEDICARE_COVERAGE} == {_MEDICARE_COVERED} (Medicare "
                "coverage at interview), as the donor maps ASEC MCARE == 1; "
                "coverage is the take-up signal and the engine applies "
                "eligibility"
            ),
            "filled_rows": int(missing.sum()),
            "preserved_rows": int((acs_persons & present).sum()),
            "blank_coverage_rows_as_false": int((missing & np.isnan(coverage)).sum()),
            "aged_share_floor": medicare_aged_share_floor,
        },
    )


def _assignment_sha256(
    spm_unit: pd.DataFrame,
    units: np.ndarray,
    person: pd.DataFrame,
    persons: np.ndarray,
    tax_unit: pd.DataFrame,
    tax_units: np.ndarray,
) -> str:
    """Digest of the ACS rows' ids and assigned cells, to prove two passes
    agree. ACS ``VEH`` is not in it: it reaches no engine input."""
    selected = (
        pd.DataFrame(
            {
                _ID_COLUMN: spm_unit.loc[units, _ID_COLUMN].to_numpy(),
                **{
                    column: _flags(spm_unit.loc[units, column])[0]
                    for column in (*ACS_LOCAL_TAKE_UP_COLUMNS, _HOUSING)
                },
            }
        ),
        pd.DataFrame(
            {
                "person_id": person.loc[persons, "person_id"].to_numpy(),
                **{
                    column: _flags(person.loc[persons, column])[0]
                    for column in (_DISCRETIONARY, _MEDICARE, _HEAD_START)
                },
            }
        ),
        pd.DataFrame(
            {
                _TAX_UNIT_ID_COLUMN: tax_unit.loc[
                    tax_units, _TAX_UNIT_ID_COLUMN
                ].to_numpy(),
                US_EITC_TAKE_UP_OUTPUT_COLUMN: _flags(
                    tax_unit.loc[tax_units, US_EITC_TAKE_UP_OUTPUT_COLUMN]
                )[0],
            }
        ),
    )
    digest = hashlib.sha256()
    for table in selected:
        hashed = pd.util.hash_pandas_object(table, index=False).to_numpy()
        digest.update(hashed.tobytes())
    return digest.hexdigest()


def with_acs_local_take_up_inputs(
    frame: Frame,
    *,
    seed: int,
    discretionary_share_factors: tuple[float, float],
    medicare_aged_share_floor: float,
    head_start_share_factors: tuple[float, float],
) -> tuple[Frame, dict[str, object]]:
    """Fill missing ACS-row take-up and default-fill inputs; keep every other cell.

    The SNAP flag this fills is the first value only: the local release's
    SNAP take-up stage
    (:func:`~microcosm.build.us_runtime.acs_local_snap_take_up.with_acs_local_snap_take_up`)
    reads it as an engine input in its pre-pass and then assigns the final
    value on every ACS SPM unit (microcosm#1712 part B).

    The three thresholds are the ones the gate grades the fills against, as
    the take-up entry of ``us/checks.json`` declares them; the receipt records
    them with each fill. They move no draw.

    Args:
        frame: The local lane's multispine US frame. Its spm_unit and person
            and tax_unit tables must carry complete origin tags; tax_unit
            ``takes_up_eitc``; person a complete boolean
            ``takes_up_wic_if_eligible``, which staging draws for ACS rows;
            spm_unit both take-up
            columns, ``receives_snap``, ``receives_housing_assistance`` and
            the transferred ``takes_up_housing_assistance_if_eligible``;
            person ``is_snap_abawd_discretionary_exempt``,
            ``takes_up_medicare_if_eligible``,
            ``takes_up_head_start_if_eligible``, ``age`` and ACS ``HINS3``;
            household ACS ``VEH`` and ``TYPEHUGQ``, and complete household
            origin tags. Filling a discretionary or Head Start cell also
            needs household ``SERIALNO`` and person ``SPORDER``.
        seed: The build seed for the draws.
        discretionary_share_factors: The multiples of the manifest exemption
            rate that bound the weighted exempt share of ACS persons aged
            18-64.
        medicare_aged_share_floor: The weighted Medicare take-up share ACS
            persons 65+ must reach. ACS coverage runs well above 90% there,
            so a lower share means a miscoded item.
        head_start_share_factors: The multiples of the donor spine's Head
            Start take-up share that bound the ACS share among ages 3-5.

    Returns:
        The frame with filled ACS cells (unchanged if none were missing) and
        a JSON-ready receipt, including a digest of the ACS assignment and
        the ACS ``VEH`` vehicle-availability summary, which reaches no engine
        input: ``household_vehicles_owned`` is left to its reviewed default.

    Raises:
        ValueError: If the frame is not US-schema, origin tags are missing,
            a required column is absent, or an ACS row lacks what its fill
            reads (a unique draw key, a group-quarters code, a transferred
            housing take-up flag), or the donor spine's Head Start share is
            unreadable.
    """
    if frame.schema != US_SCHEMA:
        raise ValueError("ACS local take-up inputs require the US schema.")
    spm_unit = frame.table("spm_unit")
    person = frame.table("person")
    household = frame.table("household")
    tax_unit = frame.table("tax_unit")
    tag = spine_column("spm_unit")
    person_tag = spine_column("person")
    household_tag = spine_column("household")
    tax_tag = spine_column("tax_unit")
    for table, column in (
        (spm_unit, tag),
        (person, person_tag),
        (household, household_tag),
        (tax_unit, tax_tag),
    ):
        if column not in table or table[column].isna().any():
            raise ValueError(
                f"ACS local take-up requires complete origin tags: {column}."
            )
    absent = [
        column
        for column in (*ACS_LOCAL_TAKE_UP_COLUMNS, _REPORTED_SNAP_COLUMN)
        if column not in spm_unit
    ]
    if absent:
        raise ValueError(
            f"ACS local take-up requires spm_unit column(s) {absent}; a missing "
            "donor column would reach the engine as universal take-up."
        )
    if US_EITC_TAKE_UP_OUTPUT_COLUMN not in tax_unit:
        raise ValueError(
            "ACS local take-up requires tax_unit column "
            f"{US_EITC_TAKE_UP_OUTPUT_COLUMN!r}; a missing donor column would "
            "reach the engine as universal take-up."
        )
    # microcosm#1154: staging draws the ACS rows' WIC decisions; never filled.
    require_complete_us_wic_take_up(person, what="ACS local take-up")
    absent = [
        f"{entity}.{column}"
        for entity, columns in (
            ("spm_unit", (_HOUSING, _HOUSING_TAKE_UP)),
            (
                "person",
                (
                    _DISCRETIONARY,
                    _MEDICARE,
                    _HEAD_START,
                    _AGE_COLUMN,
                    _MEDICARE_COVERAGE,
                ),
            ),
            ("household", (ACS_VEHICLES_AVAILABLE, _HOUSEHOLD_KIND)),
        )
        for column in columns
        if column not in frame.table(entity)
    ]
    if absent:
        staging = (
            f" ACS {ACS_VEHICLES_AVAILABLE} comes from staging: re-run "
            "tools/build_us_acs_multispine_base.py with the current builder."
            if ACS_VEHICLES_AVAILABLE not in household
            else ""
        )
        raise ValueError(
            f"ACS local take-up requires column(s) {absent} for the engine-free "
            "fills and the vehicle-availability receipt "
            f"({ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE}); a missing fill input would "
            f"reach the engine at its default.{staging}"
        )
    acs = spm_unit[tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    acs_persons = person[person_tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    acs_households = (
        household[household_tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    )
    donor_persons = person[person_tag].eq(ASEC_PUF_DONOR_SPINE).to_numpy(dtype=bool)
    acs_tax_units = tax_unit[tax_tag].eq(ACS_2024_1YR_SPINE).to_numpy(dtype=bool)
    units = _units_with_source_identity(frame, "spm_unit")
    if not np.array_equal(units[_ID_COLUMN].to_numpy(), spm_unit[_ID_COLUMN]):
        raise ValueError("SPM-unit source identity does not align with the table.")
    weights = units["_weight"].to_numpy(dtype=np.float64)
    acs_weight = float(weights[acs].sum())

    # SNAP: reporters take up; non-reporters draw to the national rate.
    snap_flags, snap_present = _flags(spm_unit[US_SNAP_TAKE_UP_OUTPUT_COLUMN])
    snap_missing = acs & ~snap_present
    reported, reported_present = _flags(spm_unit[_REPORTED_SNAP_COLUMN])
    anchored = snap_missing & reported
    open_units = snap_missing & ~reported
    rate, rate_source = _snap_rate()
    # Weight the non-reporter draws must add for the ACS share to reach the
    # rate; when reporters and stored cells already exceed it, no one draws.
    shortfall = (
        rate * acs_weight
        - float(weights[acs & snap_present & snap_flags].sum())
        - float(weights[anchored].sum())
    )
    open_weight = float(weights[open_units].sum())
    draw_rate = (
        min(1.0, max(0.0, shortfall) / open_weight) if open_weight > 0.0 else 0.0
    )
    snap_assigned = anchored.copy()
    if open_units.any():
        draws = _stable_unit_draws(
            units.loc[open_units],
            id_column=_ID_COLUMN,
            seed=int(seed),
            variable=US_SNAP_TAKE_UP_OUTPUT_COLUMN,
        )
        snap_assigned[open_units] = draws < draw_rate

    # TANF: the contract's seeded Bernoulli draw, no receipt anchor.
    program = _tanf_program()
    seeded, _ = _seed_program(frame, program, seed=int(seed))
    if not np.array_equal(seeded[_ID_COLUMN], spm_unit[_ID_COLUMN].to_numpy()):
        raise ValueError("Seeded TANF take-up does not align with the spm_unit table.")
    tanf_assigned = np.asarray(seeded[US_TANF_TAKE_UP_OUTPUT_COLUMN], dtype=bool)
    tanf_missing = acs & ~_flags(spm_unit[US_TANF_TAKE_UP_OUTPUT_COLUMN])[1]

    # EITC (microcosm#1675): the contract's seeded Bernoulli draw by number of
    # qualifying children, no receipt anchor, as for TANF.
    eitc_program = _eitc_program()
    eitc_seeded, _ = _seed_program(frame, eitc_program, seed=int(seed))
    if not np.array_equal(
        eitc_seeded[_TAX_UNIT_ID_COLUMN], tax_unit[_TAX_UNIT_ID_COLUMN].to_numpy()
    ):
        raise ValueError("Seeded EITC take-up does not align with the tax_unit table.")
    eitc_assigned = np.asarray(eitc_seeded[US_EITC_TAKE_UP_OUTPUT_COLUMN], dtype=bool)
    eitc_missing = acs_tax_units & ~_flags(tax_unit[US_EITC_TAKE_UP_OUTPUT_COLUMN])[1]

    # microcosm#1022: the engine-free fills.
    discretionary_missing, discretionary_assigned, discretionary = _discretionary_fill(
        frame,
        acs_persons,
        seed=int(seed),
        discretionary_share_factors=discretionary_share_factors,
    )
    housing_missing, housing_assigned, housing = _housing_fill(frame, acs)
    medicare_missing, medicare_assigned, medicare = _medicare_fill(
        frame, acs_persons, medicare_aged_share_floor=medicare_aged_share_floor
    )
    household_weights = np.asarray(
        frame.resolve_weights("household").values, dtype=np.float64
    )
    # microcosm#1064 review: VEH counts vehicles available, not owned; it
    # is recorded here and written to no engine input.
    vehicles_available = vehicles_available_summary(
        household, acs_households, household_weights
    )
    head_start_missing, head_start_assigned, head_start = head_start_fill(
        person,
        acs_persons,
        donor_persons,
        np.asarray(frame.resolve_weights("person").values, dtype=np.float64),
        seed=int(seed),
        draw_keys=lambda rows: _acs_person_draw_keys(
            frame, rows, purpose="Head Start take-up"
        ),
        head_start_share_factors=head_start_share_factors,
    )

    result = frame
    replaced: dict[str, pd.DataFrame] = {}
    if snap_missing.any() or tanf_missing.any() or housing_missing.any():
        updated = copy_for_pandas_writes(spm_unit)
        for column, missing, assigned in (
            (US_SNAP_TAKE_UP_OUTPUT_COLUMN, snap_missing, snap_assigned),
            (US_TANF_TAKE_UP_OUTPUT_COLUMN, tanf_missing, tanf_assigned),
            (_HOUSING, housing_missing, housing_assigned),
        ):
            updated[column] = _filled(spm_unit[column], missing, assigned)
        replaced["spm_unit"] = updated
    if (
        discretionary_missing.any()
        or medicare_missing.any()
        or head_start_missing.any()
    ):
        updated = copy_for_pandas_writes(person)
        for column, missing, assigned in (
            (_DISCRETIONARY, discretionary_missing, discretionary_assigned),
            (_MEDICARE, medicare_missing, medicare_assigned),
            (_HEAD_START, head_start_missing, head_start_assigned),
        ):
            updated[column] = _filled(person[column], missing, assigned)
        replaced["person"] = updated
    if eitc_missing.any():
        updated = copy_for_pandas_writes(tax_unit)
        updated[US_EITC_TAKE_UP_OUTPUT_COLUMN] = _filled(
            tax_unit[US_EITC_TAKE_UP_OUTPUT_COLUMN], eitc_missing, eitc_assigned
        )
        replaced["tax_unit"] = updated
    if replaced:
        result = frame.replace_tables(**replaced)
    final = result.table("spm_unit")
    final_person = result.table("person")
    final_tax_unit = result.table("tax_unit")
    acs_weights = weights[acs]
    tax_weights = np.asarray(
        result.resolve_weights("tax_unit").values, dtype=np.float64
    )
    eitc_flags = _flags(final_tax_unit[US_EITC_TAKE_UP_OUTPUT_COLUMN])[0]
    child_bins = _eitc_child_bins(result)
    person_weights = np.asarray(
        result.resolve_weights("person").values, dtype=np.float64
    )
    age = _numeric(final_person[_AGE_COLUMN])
    covered = acs_persons & _covered_age(age)
    aged = acs_persons & (age >= _MEDICARE_AGE)
    head_start_ages = (
        acs_persons & (age >= HEAD_START_AGES[0]) & (age <= HEAD_START_AGES[1])
    )
    discretionary["weighted_covered_exempt_share"] = _share(
        person_weights[covered], _flags(final_person.loc[covered, _DISCRETIONARY])[0]
    )
    housing["weighted_receipt_share"] = _share(
        acs_weights, _flags(final.loc[acs, _HOUSING])[0]
    )
    medicare["weighted_aged_take_up_share"] = _share(
        person_weights[aged], _flags(final_person.loc[aged, _MEDICARE])[0]
    )
    head_start["weighted_age_domain_take_up_share"] = _share(
        person_weights[head_start_ages],
        _flags(final_person.loc[head_start_ages, _HEAD_START])[0],
    )
    medicare["hins3_audit"] = _hins3_audit(
        final_person.loc[acs_persons, _MEDICARE_COVERAGE],
        age[acs_persons],
        person_weights[acs_persons],
    )
    receipt: dict[str, object] = {
        "issue": "microcosm#1019",
        "seed": int(seed),
        "spine": ACS_2024_1YR_SPINE,
        "acs_spm_units": int(acs.sum()),
        "acs_tax_units": int(acs_tax_units.sum()),
        "programs": {
            US_SNAP_TAKE_UP_OUTPUT_COLUMN: {
                "rate": rate,
                "rate_source": rate_source,
                "filled_rows": int(snap_missing.sum()),
                "preserved_rows": int((acs & snap_present).sum()),
                "reported_receipt_rows": int(anchored.sum()),
                "missing_receipt_rows_as_non_reporters": int(
                    (snap_missing & ~reported_present).sum()
                ),
                "non_reporter_draw_rate": draw_rate,
                "weighted_take_up_share": _share(
                    acs_weights,
                    _flags(final.loc[acs, US_SNAP_TAKE_UP_OUTPUT_COLUMN])[0],
                ),
            },
            US_TANF_TAKE_UP_OUTPUT_COLUMN: {
                "rate": program.rate.get("value"),
                "rate_source": program.rate.get("source"),
                "filled_rows": int(tanf_missing.sum()),
                "preserved_rows": int((acs & ~tanf_missing).sum()),
                "weighted_take_up_share": _share(
                    acs_weights,
                    _flags(final.loc[acs, US_TANF_TAKE_UP_OUTPUT_COLUMN])[0],
                ),
                "receipt_crosstab": _tanf_receipt_crosstab(final.loc[acs], acs_weights),
            },
            US_EITC_TAKE_UP_OUTPUT_COLUMN: {
                "issue": ACS_LOCAL_EITC_TAKE_UP_ISSUE,
                "entity": "tax_unit",
                "rates_by_num_children": eitc_program.rate.get(
                    "values_by_num_children"
                ),
                "rate_source": eitc_program.rate.get("source"),
                "filled_rows": int(eitc_missing.sum()),
                "preserved_rows": int((acs_tax_units & ~eitc_missing).sum()),
                "weighted_take_up_share": _share(
                    tax_weights[acs_tax_units], eitc_flags[acs_tax_units]
                ),
                "by_num_children": {
                    label: {
                        "acs_tax_units": int(
                            (acs_tax_units & (child_bins == label)).sum()
                        ),
                        "weighted_take_up_share": _share(
                            tax_weights[acs_tax_units & (child_bins == label)],
                            eitc_flags[acs_tax_units & (child_bins == label)],
                        ),
                    }
                    for label in _EITC_CHILD_BINS
                },
            },
        },
        "engine_free_fills": {
            "issue": ACS_LOCAL_ENGINE_FREE_FILLS_ISSUE,
            "acs_persons": int(acs_persons.sum()),
            "acs_households": int(acs_households.sum()),
            "columns": {
                _DISCRETIONARY: discretionary,
                _HOUSING: housing,
                _MEDICARE: medicare,
                _HEAD_START: head_start,
            },
            ACS_VEHICLES_AVAILABLE_RECEIPT: vehicles_available,
        },
        "assigned_sha256": _assignment_sha256(
            final, acs, final_person, acs_persons, final_tax_unit, acs_tax_units
        ),
    }
    return result, receipt


def _flag_entry(
    values: pd.Series, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    flags, present = _flags(values)
    return (
        flags,
        present,
        {
            "missing_rows": int((~present).sum()),
            "unique_values": len(np.unique(flags[present])),
            "share": _share(weights, flags),
        },
    )


def _complete_flags(
    table: pd.DataFrame,
    column: str,
    weights: np.ndarray,
    *,
    entity: str,
    columns: dict[str, object],
    failures: list[str],
) -> tuple[np.ndarray, dict[str, object]] | None:
    """Record one column's completeness and variation; ``None`` if absent."""
    if column not in table:
        failures.append(f"missing {column}.")
        return None
    flags, present, entry = _flag_entry(table[column], weights)
    entry["entity"] = entity
    columns[column] = entry
    if not present.all():
        failures.append(
            f"{column} has missing rows; an engine-default fill means "
            f"{_ENGINE_DEFAULT_EFFECT[column]}."
        )
    if entry["unique_values"] < 2:
        failures.append(
            f"{column} is constant; the engine default is the same landmine."
        )
    return flags, entry


def _engine_free_fill_grades(
    frame: Frame,
    *,
    units: np.ndarray,
    persons: np.ndarray,
    households: np.ndarray,
    unit_weights: np.ndarray,
    person_weights: np.ndarray,
    household_weights: np.ndarray,
    head_start_donor_share: float | None,
    graded: bool,
    columns: dict[str, object],
    discretionary_share_factors: tuple[float, float],
    medicare_aged_share_floor: float,
    head_start_share_factors: tuple[float, float],
) -> list[str]:
    """Grade the #1022 columns on one spine's rows; record entries in ``columns``.

    Every spine must carry each fill complete and non-constant. Only
    ``graded`` (ACS) rows are held to the fill's own contract: the exempt
    share band and age scope, the copied housing receipt, native ``HINS3``
    Medicare coverage, and Head Start take-up within ages 3-5 around the
    donor spine's share. The owned vehicle count is graded per spine by
    :func:`grade_vehicles_owned`: complete and varying on donor rows, the
    reviewed default on ACS rows, where ``VEH`` is recorded as availability
    only. Donor rows are otherwise reported only.
    """
    person = frame.table("person").loc[persons]
    spm_unit = frame.table("spm_unit").loc[units]
    household = frame.table("household").loc[households]
    person_weights = person_weights[persons]
    unit_weights = unit_weights[units]
    household_weights = household_weights[households]
    failures: list[str] = []
    recorded = {"columns": columns, "failures": failures}
    graded_flags = _complete_flags(
        person, _DISCRETIONARY, person_weights, entity="person", **recorded
    )
    if graded_flags is not None:
        failures += _grade_discretionary(
            person,
            graded_flags[0],
            person_weights,
            graded_flags[1],
            graded=graded,
            discretionary_share_factors=discretionary_share_factors,
        )
    graded_flags = _complete_flags(
        spm_unit, _HOUSING, unit_weights, entity="spm_unit", **recorded
    )
    if graded_flags is not None:
        failures += _grade_housing(
            spm_unit,
            graded_flags[0],
            _unit_household_kinds(frame)[units],
            graded_flags[1],
            graded=graded,
        )
    graded_flags = _complete_flags(
        person, _MEDICARE, person_weights, entity="person", **recorded
    )
    if graded_flags is not None:
        failures += _grade_medicare(
            person,
            graded_flags[0],
            person_weights,
            graded_flags[1],
            graded=graded,
            medicare_aged_share_floor=medicare_aged_share_floor,
        )
    vehicles: dict[str, object] = {"entity": "household"}
    if _VEHICLES_OWNED not in household:
        failures.append(f"missing {_VEHICLES_OWNED}.")
    else:
        columns[_VEHICLES_OWNED] = vehicles
        failures += grade_vehicles_owned(
            household, household_weights, vehicles, graded=graded
        )
    graded_flags = _complete_flags(
        person, _HEAD_START, person_weights, entity="person", **recorded
    )
    if graded_flags is not None:
        failures += grade_head_start(
            person,
            graded_flags[0],
            person_weights,
            graded_flags[1],
            donor_share=head_start_donor_share,
            graded=graded,
            head_start_share_factors=head_start_share_factors,
        )
    return failures


def _grade_discretionary(
    person: pd.DataFrame,
    flags: np.ndarray,
    weights: np.ndarray,
    entry: dict[str, object],
    *,
    graded: bool,
    discretionary_share_factors: tuple[float, float],
) -> list[str]:
    if _AGE_COLUMN not in person:
        return [f"missing {_AGE_COLUMN}; the exempt share cannot be scoped."]
    rate, _ = _discretionary_rate()
    low, high = _discretionary_share_band(rate, discretionary_share_factors)
    covered = _covered_age(_numeric(person[_AGE_COLUMN]))
    share = _share(weights[covered], flags[covered])
    outside = int((flags & ~covered).sum())
    entry.update(
        covered_exempt_share=share,
        share_band=[low, high],
        exempt_outside_covered_ages=outside,
    )
    if not graded:
        return []
    failures = []
    if not (low <= share <= high):
        failures.append(
            f"{_DISCRETIONARY} share among ages {_COVERED_AGE_RANGE[0]}-"
            f"{_COVERED_AGE_RANGE[1]} is {share:.3f}, outside [{low:.3f}, "
            f"{high:.3f}] around the manifest rate {rate}."
        )
    if outside:
        failures.append(
            f"{outside} person(s) outside ages {_COVERED_AGE_RANGE[0]}-"
            f"{_COVERED_AGE_RANGE[1]} carry {_DISCRETIONARY}."
        )
    return failures


def _grade_housing(
    spm_unit: pd.DataFrame,
    flags: np.ndarray,
    kinds: np.ndarray,
    entry: dict[str, object],
    *,
    graded: bool,
) -> list[str]:
    if _HOUSING_TAKE_UP not in spm_unit:
        return [f"missing {_HOUSING_TAKE_UP}; the housing receipt cannot be checked."]
    take_up, _ = _flags(spm_unit[_HOUSING_TAKE_UP])
    group_quarters = np.isin(kinds, _GROUP_QUARTERS_KINDS)
    disagreeing = int((~group_quarters & (flags != take_up)).sum())
    gq_receiving = int((group_quarters & flags).sum())
    unknown = int((~np.isin(kinds, _HOUSEHOLD_KINDS)).sum())
    entry.update(
        disagrees_with_take_up=disagreeing,
        group_quarters_units=int(group_quarters.sum()),
        group_quarters_receiving=gq_receiving,
    )
    if not graded:
        return []
    failures = []
    if unknown:
        failures.append(
            f"{unknown} SPM unit(s) have no household {_HOUSEHOLD_KIND} 1/2/3."
        )
    if disagreeing:
        failures.append(
            f"{_HOUSING} differs from the transferred {_HOUSING_TAKE_UP} on "
            f"{disagreeing} housing-unit SPM unit(s)."
        )
    if gq_receiving:
        failures.append(
            f"{gq_receiving} group-quarters SPM unit(s) receive housing assistance."
        )
    return failures


def _grade_medicare(
    person: pd.DataFrame,
    flags: np.ndarray,
    weights: np.ndarray,
    entry: dict[str, object],
    *,
    graded: bool,
    medicare_aged_share_floor: float,
) -> list[str]:
    if not graded:
        return []
    failures = []
    if _MEDICARE_COVERAGE not in person:
        return [f"missing {_MEDICARE_COVERAGE}; Medicare take-up cannot be checked."]
    native = _numeric(person[_MEDICARE_COVERAGE]) == _MEDICARE_COVERED
    mismatched = int((flags != native).sum())
    entry["differs_from_native_coverage"] = mismatched
    entry["hins3_audit"] = _hins3_audit(
        person[_MEDICARE_COVERAGE],
        _numeric(person[_AGE_COLUMN])
        if _AGE_COLUMN in person
        else np.full(len(person), np.nan),
        weights,
    )
    if mismatched:
        failures.append(
            f"{_MEDICARE} differs from ACS {_MEDICARE_COVERAGE} == "
            f"{_MEDICARE_COVERED} on {mismatched} person(s)."
        )
    if _AGE_COLUMN not in person:
        return [*failures, f"missing {_AGE_COLUMN}; the aged share cannot be scoped."]
    aged = _numeric(person[_AGE_COLUMN]) >= _MEDICARE_AGE
    if aged.any():
        share = _share(weights[aged], flags[aged])
        entry["aged_take_up_share"] = share
        if share < medicare_aged_share_floor:
            failures.append(
                f"{_MEDICARE} share among ages {_MEDICARE_AGE}+ is {share:.3f}, "
                f"below {medicare_aged_share_floor}."
            )
    return failures


def _grade_take_up_flag(
    table: pd.DataFrame,
    selected: np.ndarray,
    column: str,
    weights: np.ndarray,
    band: tuple[float, float] | None,
    *,
    entity: str,
    graded: bool,
    columns: dict[str, object],
) -> list[str]:
    """Grade one tax-unit or person take-up flag on one spine's rows.

    ``band`` is the ACS spine's weighted share band, or ``None`` for none.
    """
    if column not in table:
        return [f"missing {entity}.{column}."]
    if not selected.any():
        return [f"no {entity} rows."]
    flags, present = _flags(table.loc[selected, column])
    share = _share(weights[selected], flags)
    unique = len(np.unique(flags[present]))
    columns[column] = {
        "entity": entity,
        "missing_rows": int((~present).sum()),
        "unique_values": unique,
        "take_up_share": share,
        "share_band": None if band is None else list(band),
    }
    failures: list[str] = []
    if not present.all():
        failures.append(
            f"{column} has missing rows; an engine-default fill means "
            f"{_ENGINE_DEFAULT_EFFECT[column]}."
        )
    if unique < 2:
        failures.append(
            f"{column} is constant; universal take-up is the engine-default landmine."
        )
    if graded and band is not None and not (band[0] <= share <= band[1]):
        failures.append(
            f"{column} take-up share {share:.3f} outside plausibility band "
            f"[{band[0]}, {band[1]}]."
        )
    return failures


def acs_local_take_up_signal_gate(
    frame: Frame,
    *,
    state_tanf: bool = False,
    discretionary_share_factors: tuple[float, float],
    medicare_aged_share_floor: float,
    head_start_share_factors: tuple[float, float],
) -> GateResult:
    """Require complete, anchored, plausible ACS-lane runtime inputs per origin.

    For each spine, fails when a flag is missing, has missing cells, or is
    constant (the engine-default universal take-up this lane shipped). On the
    ACS spine, whose cells this stage assigns, it also fails when the seeded
    TANF share (without state TANF) leaves its band or a ``receives_snap`` reporter does
    not take SNAP up. The ACS SNAP share is reported, not graded: the ACS
    SNAP take-up stage (microcosm#1712 part B) assigns those cells to each
    state's FNS count, and its gate grades the counts at materialize; the
    band ``snap_take_up`` holds it to was set for the national-rate draw
    that stage replaces. The #1022 fills are held to the same completeness and
    variation on both spines and, on the ACS spine, to their fills: an
    exempt share of ages 18-64 around the manifest rate and no one exempt
    outside them, a housing receipt equal to the transferred take-up flag
    (``False`` in group quarters), Medicare take-up equal to ``HINS3 == 1``
    with a high share at 65+ (blank and invalid ``HINS3`` cells are counted
    in the ACS detail but not graded), and Head Start take-up only at ages
    3-5, at a share around the donor spine's. EITC take-up (tax unit,
    microcosm#1675) and WIC take-up (person, microcosm#1154) are held to the
    same completeness and variation on both spines, and EITC take-up on the
    ACS spine to the contract's band; WIC's category shares are staging's
    receipt, drawn by the national generator. The owned vehicle count must be
    complete and vary on the donor spine and stay at the reviewed default on
    the ACS spine (missing, or 0 once filled): ACS ``VEH`` counts vehicles
    available, not owned, and is recorded beside it as information only
    (microcosm#1064 review). Donor-spine shares and anchors are reported but
    not graded: those cells come from the donor release, whose own gates
    graded them. Other ``takes_up_*`` columns are not graded
    (microcosm#1022).

    The TANF share band is the shared take-up band in :data:`_SHARE_BANDS`,
    which the entry declares and the battery pins. The other thresholds are
    the take-up entry's in ``us/checks.json``, their only source
    (microcosm#1585 item 11): ``discretionary_share_factors`` and
    ``head_start_share_factors`` are the multiples of the manifest exemption
    rate and of the donor spine's Head Start share that bound those shares;
    ``medicare_aged_share_floor`` is the Medicare share at 65+ that ACS
    coverage must reach.
    """
    spm_unit = frame.table("spm_unit")
    person = frame.table("person")
    household = frame.table("household")
    tax_unit = frame.table("tax_unit")
    tag = spine_column("spm_unit")
    person_tag = spine_column("person")
    household_tag = spine_column("household")
    tax_tag = spine_column("tax_unit")
    failures: list[str] = []
    by_spine: dict[str, object] = {}
    if tag not in spm_unit or spm_unit[tag].isna().any():
        failures.append(f"Missing SPM-unit origin tags: {tag}.")
    elif person_tag not in person or person[person_tag].isna().any():
        failures.append(f"Missing person origin tags: {person_tag}.")
    elif household_tag not in household or household[household_tag].isna().any():
        failures.append(f"Missing household origin tags: {household_tag}.")
    elif tax_tag not in tax_unit or tax_unit[tax_tag].isna().any():
        failures.append(f"Missing tax-unit origin tags: {tax_tag}.")
    else:
        weights = np.asarray(frame.resolve_weights("spm_unit").values, dtype=float)
        person_weights = np.asarray(frame.resolve_weights("person").values, dtype=float)
        household_weights = np.asarray(
            frame.resolve_weights("household").values, dtype=float
        )
        tax_weights = np.asarray(frame.resolve_weights("tax_unit").values, dtype=float)
        head_start_share: float | None = None
        if _HEAD_START in person and _AGE_COLUMN in person:
            try:
                head_start_share = donor_head_start_share(
                    person[_HEAD_START],
                    _numeric(person[_AGE_COLUMN]),
                    person[person_tag].eq(ASEC_PUF_DONOR_SPINE).to_numpy(dtype=bool),
                    person_weights,
                )
            except ValueError as exc:
                failures.append(f"{ACS_2024_1YR_SPINE}: {exc}")
        for spine in (ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE):
            selected = spm_unit[tag].eq(spine).to_numpy(dtype=bool)
            # Only the ACS cells are this stage's output; grade their
            # plausibility and anchor. Donor cells are graded upstream.
            graded = spine == ACS_2024_1YR_SPINE
            columns: dict[str, object] = {}
            by_spine[spine] = {
                "rows": int(selected.sum()),
                "graded": graded,
                "columns": columns,
            }
            if not selected.any():
                failures.append(f"{spine}: no spm_unit rows.")
                continue
            for column in _SHARE_COLUMNS:
                if column not in spm_unit:
                    failures.append(f"{spine}: missing {column}.")
                    continue
                state_assigned = (
                    graded and state_tanf and column == US_TANF_TAKE_UP_OUTPUT_COLUMN
                )
                band = None if state_assigned else _SHARE_BANDS.get(column)
                flags, present = _flags(spm_unit.loc[selected, column])
                share = _share(weights[selected], flags)
                unique = len(np.unique(flags[present]))
                entry: dict[str, object] = {
                    "missing_rows": int((~present).sum()),
                    "unique_values": unique,
                    "take_up_share": share,
                    "share_band": None if band is None else list(band),
                }
                columns[column] = entry
                if not present.all():
                    failures.append(
                        f"{spine}: {column} has missing rows; an engine-default "
                        "fill is universal take-up."
                    )
                if unique < 2 and not state_assigned:
                    failures.append(
                        f"{spine}: {column} is constant; universal take-up is the "
                        "engine-default landmine."
                    )
                if graded and band is not None and not band[0] <= share <= band[1]:
                    failures.append(
                        f"{spine}: {column} take-up share {share:.3f} outside "
                        f"plausibility band [{band[0]}, {band[1]}]."
                    )
                if column != US_SNAP_TAKE_UP_OUTPUT_COLUMN:
                    continue
                if _REPORTED_SNAP_COLUMN not in spm_unit:
                    failures.append(
                        f"{spine}: missing {_REPORTED_SNAP_COLUMN}; the reported-"
                        "receipt anchor cannot be verified."
                    )
                    continue
                reported, _ = _flags(spm_unit.loc[selected, _REPORTED_SNAP_COLUMN])
                not_taking_up = int((reported & present & ~flags).sum())
                entry["reporters_not_taking_up"] = not_taking_up
                if graded and not_taking_up:
                    failures.append(
                        f"{spine}: {not_taking_up} SPM unit(s) report SNAP receipt "
                        "but carry no take-up; reported recipients must take up."
                    )
            failures += [
                f"{spine}: {failure}"
                for failure in _engine_free_fill_grades(
                    frame,
                    units=selected,
                    persons=person[person_tag].eq(spine).to_numpy(dtype=bool),
                    households=household[household_tag].eq(spine).to_numpy(dtype=bool),
                    unit_weights=weights,
                    person_weights=person_weights,
                    household_weights=household_weights,
                    head_start_donor_share=head_start_share,
                    graded=graded,
                    columns=columns,
                    discretionary_share_factors=discretionary_share_factors,
                    medicare_aged_share_floor=medicare_aged_share_floor,
                    head_start_share_factors=head_start_share_factors,
                )
            ]
            for table, entity, selected_rows, entity_weights, column, band in (
                (
                    tax_unit,
                    "tax_unit",
                    tax_unit[tax_tag].eq(spine).to_numpy(dtype=bool),
                    tax_weights,
                    US_EITC_TAKE_UP_OUTPUT_COLUMN,
                    _EITC_SHARE_BAND,
                ),
                (
                    person,
                    "person",
                    person[person_tag].eq(spine).to_numpy(dtype=bool),
                    person_weights,
                    US_WIC_TAKE_UP_COLUMN,
                    None,
                ),
            ):
                failures += [
                    f"{spine}: {failure}"
                    for failure in _grade_take_up_flag(
                        table,
                        selected_rows,
                        column,
                        entity_weights,
                        band,
                        entity=entity,
                        graded=graded,
                        columns=columns,
                    )
                ]
        known = {ASEC_PUF_DONOR_SPINE, ACS_2024_1YR_SPINE}
        if (
            set(spm_unit[tag].unique()) - known
            or set(person[person_tag].unique()) - known
            or set(household[household_tag].unique()) - known
            or set(tax_unit[tax_tag].unique()) - known
        ):
            failures.append("Local take-up origin tags contain an unsupported spine.")
    return GateResult(
        name=ACS_LOCAL_TAKE_UP_GATE_NAME,
        passed=not failures,
        failures=tuple(failures),
        details={"per_spine": by_spine},
    )
