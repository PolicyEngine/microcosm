"""Take excess farm rent off the ACS returns of the local-area staging.

The national base takes farm rent off tax-file copies until gains and losses are
each as common as in the tax file. The shared transfer then draws farm rent for
the ACS people from that base, and the draw gives it to too many of them again.
No target names farm rent alone, so calibration can't be relied on to correct
that. This step applies the national rule's own function once more, with the
finished national base in the tax file's place. It runs after the last step that
changes farm rent on ACS people.

- **Unit.** A return: a tax unit's head and spouse together, as in the national
  rule. The base holds a return's total, split between the two or placed on one
  of them, so a count of its people would describe that placement. The ACS draw
  is per person and can give one return two holders.
- **Dependents.** A dependent's farm rent is a share of their own INTP answer,
  which their amounts must add up to
  (:mod:`~microcosm.build.us_runtime.acs_local_dependent_income`), so they keep
  it. It isn't on the head's return, and the receipt counts it apart.
- **What stays.** Nobody gains farm rent, no amount that is kept changes, and no
  other column is written. ``farm_rent_income_would_be_qualified`` stays as drawn,
  as on a tax-file copy that loses its farm rent: without an amount it has no
  effect.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_transfer import acs_tax_unit_head_or_spouse
from microcosm.build.us_runtime.puf_support import (
    _RENTAL_SEED,
    _rental_carriers,
    _thin_puf_rental_carriers,
)
from microcosm.frame import Frame

__all__ = [
    "ACS_LOCAL_FARM_RENT_HOLDERS_KEY",
    "ACS_LOCAL_FARM_RENT_HOLDERS_METHOD",
    "ACS_LOCAL_FARM_RENT_HOLDERS_SALT",
    "FarmRentReturns",
    "acs_local_farm_rent_holders_record_failures",
    "acs_local_farm_rent_holders_signal_gate",
    "farm_rent_returns",
    "with_acs_local_farm_rent_holders",
]

ACS_LOCAL_FARM_RENT_HOLDERS_KEY = "acs_local_farm_rent_holders"
#: The rule a receipt was written under.
ACS_LOCAL_FARM_RENT_HOLDERS_METHOD = "donor_share_of_returns_by_sign_v1"
#: The key of this step's own order. The order doesn't look at the amounts.
ACS_LOCAL_FARM_RENT_HOLDERS_SALT = "acs_local_farm_rent_holders"
_GATE_NAME = f"{ACS_LOCAL_FARM_RENT_HOLDERS_KEY}_signal"
_FARM_RENT = "farm_rent_income"
_ROLE = "tax_unit_role_input"
_LEGS = {"positive": 1, "negative": -1}


@dataclass(frozen=True)
class FarmRentReturns:
    """Each tax unit's farm rent, its head's and spouse's, and its weight.

    ``unit`` gives each person's tax unit row, ``filer`` marks heads and spouses
    and ``person_amounts`` reads a blank as zero.
    """

    amounts: np.ndarray
    weights: np.ndarray
    unit: np.ndarray
    filer: np.ndarray
    person_amounts: np.ndarray


def farm_rent_returns(frame: Frame) -> FarmRentReturns:
    """Read the farm rent of every tax unit of ``frame``."""

    person = frame.table("person")
    missing = [column for column in (_FARM_RENT, _ROLE) if column not in person]
    if missing:
        raise ValueError(f"Farm rent holders need person column(s) {missing}.")
    membership = person["person_tax_unit_id"]
    filer, malformed = acs_tax_unit_head_or_spouse(person[_ROLE], membership)
    if malformed.any():
        raise ValueError(
            f"{int(malformed.sum())} person(s) with a missing or malformed {_ROLE}."
        )
    units = pd.Index(frame.table("tax_unit")["tax_unit_id"].to_numpy())
    unit = units.get_indexer(membership.to_numpy())
    person_amounts = (
        pd.to_numeric(person[_FARM_RENT]).fillna(0.0).to_numpy(dtype=np.float64)
    )
    return FarmRentReturns(
        amounts=np.bincount(
            unit, weights=np.where(filer, person_amounts, 0.0), minlength=len(units)
        ),
        weights=np.asarray(frame.resolve_weights("tax_unit").values, dtype=np.float64),
        unit=unit,
        filer=filer,
        person_amounts=person_amounts,
    )


def _holders(amounts: np.ndarray, weights: np.ndarray) -> dict[str, dict[str, float]]:
    """The returns with gains and with losses: count, weight and share."""

    weighted = _rental_carriers(amounts, weights)
    total = float(weights.sum())
    return {
        "tax_units": {
            leg: int((sign * amounts > 0).sum()) for leg, sign in _LEGS.items()
        },
        "weighted_tax_units": weighted,
        "rates": {
            leg: weight / total if total > 0 else 0.0
            for leg, weight in weighted.items()
        },
    }


def with_acs_local_farm_rent_holders(
    frame: Frame, donor: FarmRentReturns
) -> tuple[Frame, dict[str, Any]]:
    """Make farm rent as common on the ACS returns as on the donor's.

    ``frame`` holds ACS rows only, after the last step that changes their farm
    rent. ``donor`` is the finished national base, read with its own weights.
    Gains and losses count separately, by weight. The return that crosses the
    donor's share stays, and a sign that the donor lacks goes to nobody.
    """

    returns = farm_rent_returns(frame)
    record: dict[str, Any] = {}
    removed = _thin_puf_rental_carriers(
        returns.amounts,
        returns.weights,
        frame.table("tax_unit")["tax_unit_id"].to_numpy(),
        donor.amounts,
        donor.weights,
        output=_FARM_RENT,
        diagnostics=record,
        salt=ACS_LOCAL_FARM_RENT_HOLDERS_SALT,
    )
    for leg, sign in _LEGS.items():
        if record["donor_rates"][leg] == 0:
            # The rule keeps the return that crosses the target, also at zero.
            # On the national base the pin clears it. There's no pin here.
            removed |= sign * returns.amounts > 0
    cleared = removed[returns.unit] & returns.filer & (returns.person_amounts != 0)
    dependents = ~returns.filer & (returns.person_amounts != 0)
    person_weights = returns.weights[returns.unit]
    receipt = {
        "method": ACS_LOCAL_FARM_RENT_HOLDERS_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "column": _FARM_RENT,
        "unit": "tax_unit",
        "people": "head_and_spouse",
        "seed": _RENTAL_SEED,
        "salt": ACS_LOCAL_FARM_RENT_HOLDERS_SALT,
        "donor": _holders(donor.amounts, donor.weights),
        "acs_before": _holders(returns.amounts, returns.weights),
        "acs_after": _holders(np.where(removed, 0.0, returns.amounts), returns.weights),
        "people_cleared": int(cleared.sum()),
        "dependents_kept": {
            "people": int(dependents.sum()),
            "weighted_people": float(person_weights[dependents].sum()),
        },
    }
    values = frame.table("person")[_FARM_RENT].mask(cleared, 0.0)
    return frame.with_columns("person", **{_FARM_RENT: values}), receipt


def _receipt_failures(receipt: object) -> list[str]:
    """What stops a receipt from showing that the current rule ran."""

    if not isinstance(receipt, Mapping):
        return ["Missing farm rent holder receipt."]
    failures = []
    if receipt.get("method") != ACS_LOCAL_FARM_RENT_HOLDERS_METHOD:
        failures.append(
            f"The receipt's method isn't {ACS_LOCAL_FARM_RENT_HOLDERS_METHOD}."
        )
    for block in ("donor", "acs_before", "acs_after"):
        entry = receipt.get(block)
        for measure in ("tax_units", "weighted_tax_units", "rates"):
            legs = entry.get(measure) if isinstance(entry, Mapping) else None
            if not isinstance(legs, Mapping) or any(
                type(legs.get(leg)) not in (int, float)
                or not math.isfinite(legs[leg])
                or legs[leg] < 0
                for leg in _LEGS
            ):
                failures.append(f"The receipt has no {block} {measure} by sign.")
    return failures


def acs_local_farm_rent_holders_record_failures(
    summary: Mapping[str, Any],
) -> list[str]:
    """What stops a staging summary from showing that the step ran and passed."""

    failures = _receipt_failures(summary.get(ACS_LOCAL_FARM_RENT_HOLDERS_KEY))
    gate = summary.get(f"{ACS_LOCAL_FARM_RENT_HOLDERS_KEY}_gate")
    if (
        not isinstance(gate, Mapping)
        or gate.get("name") != _GATE_NAME
        or gate.get("passed") is not True
        or gate.get("failures") != []
    ):
        failures.append("The summary has no passing farm rent holder gate.")
    return failures


def acs_local_farm_rent_holders_signal_gate(
    frame: Frame, *, acs_rows: np.ndarray, receipt: Mapping[str, Any] | None
) -> GateResult:
    """Count the finished staging's holders again, on both halves.

    ``acs_rows`` marks the ACS people. The other rows are the national base's.
    Pooling scales each half's weights by one factor, so the shares must be the
    receipt's, and no sign may be more common on the ACS returns than on the
    donor's by more than the one return that crosses the share.
    """

    selected = np.asarray(acs_rows, dtype=bool)
    if selected.shape != (len(frame.table("person")),):
        raise ValueError("acs_rows must be a mask aligned to the person table.")
    failures = _receipt_failures(receipt)
    if failures:
        return GateResult(name=_GATE_NAME, passed=False, failures=tuple(failures))
    returns = farm_rent_returns(frame)
    acs = np.zeros(len(returns.amounts), dtype=bool)
    acs[returns.unit[selected]] = True
    details = {
        half: _holders(returns.amounts[rows], returns.weights[rows])
        for half, rows in (("acs", acs), ("donor", ~acs))
    }
    for half, block in (("acs", "acs_after"), ("donor", "donor")):
        for leg in _LEGS:
            found, recorded = details[half]["rates"][leg], receipt[block]["rates"][leg]
            if not math.isclose(found, recorded, rel_tol=1e-9):
                failures.append(
                    f"{half}: the share of returns with {leg} farm rent is {found}, "
                    f"and the receipt says {recorded}."
                )
    for leg, sign in _LEGS.items():
        share = details["donor"]["rates"][leg]
        kept = returns.weights[acs & (sign * returns.amounts > 0)]
        spare = kept.max(initial=0.0) / returns.weights[acs].sum() if share else 0.0
        if details["acs"]["rates"][leg] > (share + spare) * (1 + 1e-9):
            failures.append(
                f"acs: {leg} farm rent is more common than on the donor's returns "
                f"({details['acs']['rates'][leg]} against {share})."
            )
    return GateResult(
        name=_GATE_NAME, passed=not failures, failures=tuple(failures), details=details
    )
