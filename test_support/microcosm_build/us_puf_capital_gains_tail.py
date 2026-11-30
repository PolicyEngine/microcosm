"""Frames and golden scenarios for the PUF capital-gains tail survival check.

``synthetic_tail_frame`` builds a small US frame whose tax units carry tail
provenance directly, without running the transfer, so property tests can draw
many shapes cheaply. ``survival_golden_outcomes`` runs a survival check over
fixed ``K = 1`` scenarios and returns each receipt's JSON or error text. It
takes the check as an argument and imports nothing the pre-location code
lacked, so the same scenarios can be run against the original implementation
to compute the pinned golden.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.block_location import clone_frame_for_location
from microcosm.build.us_runtime.puf_capital_gains_tail import (
    PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN,
    PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN,
)
from microcosm.build.us_runtime.puf_support import (
    US_PERSON_REFERENCE_ID_COLUMNS,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

#: The tail transfer's default donor ID for a tax unit it did not replace.
UNAPPLIED_DONOR_SOURCE_ID = -1


def located_frame(frame: Frame, clones: int) -> Frame:
    """Location-clone ``frame`` the way the base-h5 line does, after the tail."""

    return clone_frame_for_location(
        frame, clones, person_reference_columns=US_PERSON_REFERENCE_ID_COLUMNS
    )


def synthetic_tail_frame(
    household_weights: Sequence[float],
    tax_units_per_household: Sequence[int],
    applied: Sequence[bool],
    donor_ids: Sequence[int],
) -> Frame:
    """Return a household-weighted US frame with one person per tax unit.

    ``applied`` and ``donor_ids`` are per tax unit, in household order. An
    unapplied tax unit records the transfer's default donor ID (-1), so only
    applied rows carry the caller's donor IDs.
    """

    counts = np.asarray(tax_units_per_household, dtype=np.int64)
    if len(counts) != len(household_weights) or (counts < 1).any():
        raise ValueError("every household needs at least one tax unit.")
    total = int(counts.sum())
    if len(applied) != total or len(donor_ids) != total:
        raise ValueError("applied and donor_ids must have one value per tax unit.")
    household_ids = np.arange(1, len(counts) + 1, dtype=np.int64)
    member_household = np.repeat(household_ids, counts)
    unit_ids = np.arange(1, total + 1, dtype=np.int64)
    applied_values = np.asarray(applied, dtype=bool)
    donors = np.where(
        applied_values,
        np.asarray(donor_ids, dtype=np.int64),
        UNAPPLIED_DONOR_SOURCE_ID,
    )
    tables = {
        "person": pd.DataFrame(
            {
                "person_id": unit_ids,
                "person_household_id": member_household,
                "person_tax_unit_id": unit_ids,
                "person_spm_unit_id": member_household,
                "person_family_id": member_household,
                "person_marital_unit_id": unit_ids,
            }
        ),
        "household": pd.DataFrame({"household_id": household_ids}),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": unit_ids,
                support_source_id_column("tax_unit"): unit_ids,
                PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN: applied_values,
                PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN: donors,
            }
        ),
        "spm_unit": pd.DataFrame({"spm_unit_id": household_ids}),
        "family": pd.DataFrame({"family_id": household_ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": unit_ids}),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray(household_weights, dtype=np.float64),
                WeightKind.DESIGN,
            )
        },
    )


def rebuild_frame(
    frame: Frame,
    *,
    tables: Mapping[str, pd.DataFrame] | None = None,
    household_weights: np.ndarray | None = None,
) -> Frame:
    """Return ``frame`` with entity tables or household weights replaced."""

    rebuilt = {name: frame.table(name).copy() for name in frame.entities}
    rebuilt.update(tables or {})
    weights = {name: frame.weights_for(name) for name in frame.weighted_entities}
    if household_weights is not None:
        weights["household"] = Weights(
            np.asarray(household_weights, dtype=np.float64),
            weights["household"].kind,
        )
    return Frame(
        rebuilt,
        frame.schema,
        weights,
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def household_person_mask(frame: Frame, keep_households: np.ndarray) -> np.ndarray:
    """Person mask that keeps exactly the households flagged in household order."""

    household_ids = frame.table("household")["household_id"].to_numpy()
    kept = household_ids[np.asarray(keep_households, dtype=bool)]
    return frame.table("person")["person_household_id"].isin(kept).to_numpy()


def tail_household_mask(frame: Frame) -> np.ndarray:
    """Households, in table order, that contain an applied tail tax unit."""

    tax_unit = frame.table("tax_unit")
    applied_units = tax_unit.loc[
        tax_unit[PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN].astype(bool), "tax_unit_id"
    ]
    person = frame.table("person")
    carriers = person.loc[
        person["person_tax_unit_id"].isin(applied_units), "person_household_id"
    ]
    return frame.table("household")["household_id"].isin(carriers).to_numpy()


def tail_weight_by_donor(frame: Frame) -> pd.Series:
    """Summed effective weight of each donor's applied tail tax units."""

    tax_unit = frame.table("tax_unit")
    applied = tax_unit[PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN].astype(bool).to_numpy()
    return (
        pd.Series(frame.resolve_weights("tax_unit").values[applied])
        .groupby(
            tax_unit[PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN].to_numpy()[applied]
        )
        .sum()
    )


def survival_outcome(run: Callable[[], Mapping[str, object]]) -> str:
    """Return a check's receipt as JSON (key order kept) or its error text."""

    try:
        receipt = run()
    except ValueError as error:
        return f"ValueError: {error}"
    return json.dumps(dict(receipt))


def golden_sha256(outcomes: Mapping[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(dict(outcomes), sort_keys=True).encode("utf-8")
    ).hexdigest()


def golden_synthetic_frame() -> Frame:
    """A fixed synthetic frame: five households, four applied tail units."""

    return synthetic_tail_frame(
        household_weights=[120.5, 7.25, 3.0, 950.0, 0.75],
        tax_units_per_household=[2, 1, 1, 3, 1],
        applied=[False, True, True, False, True, False, False, True],
        donor_ids=[0, 404, 17, 0, 999_999_999, 0, 0, 3],
    )


def survival_golden_outcomes(
    check: Callable[..., Mapping[str, object]],
    transferred: Frame,
    absent: Frame,
) -> dict[str, str]:
    """Run ``check`` over fixed ``K = 1`` scenarios and return every outcome.

    ``transferred`` must carry at least two applied tail tax units whose
    persons have support clone index 2 and at least one household without a
    tail unit; ``absent`` must carry no tail columns.
    """

    person = transferred.table("person")
    without_tail = transferred.select(
        ~person[support_clone_index_column("person")].eq(2).to_numpy()
    )
    carriers = tail_household_mask(transferred)
    first_plain = int(np.flatnonzero(~carriers)[0])
    keep = np.ones(len(carriers), dtype=bool)
    keep[first_plain] = False
    without_plain = transferred.select(household_person_mask(transferred, keep))
    tax_unit = transferred.table("tax_unit")
    applied = tax_unit[PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN].astype(bool)
    duplicated = tax_unit.copy()
    duplicated.loc[applied, PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN] = int(
        tax_unit.loc[applied, PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN].iloc[0]
    )
    with_duplicate = rebuild_frame(transferred, tables={"tax_unit": duplicated})
    without_donor_column = rebuild_frame(
        transferred,
        tables={
            "tax_unit": tax_unit.drop(
                columns=[PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN]
            )
        },
    )
    weights = transferred.weights_for("household").values.copy()
    weights[np.flatnonzero(carriers)[0]] *= 2.0
    reweighted = rebuild_frame(transferred, household_weights=weights)
    synthetic = golden_synthetic_frame()
    synthetic_keep = ~tail_household_mask(synthetic)
    synthetic_keep[np.flatnonzero(synthetic_keep)[0]] = False
    synthetic_keep |= tail_household_mask(synthetic)
    synthetic_subset = synthetic.select(
        household_person_mask(synthetic, synthetic_keep)
    )
    synthetic_dropped = synthetic.select(
        household_person_mask(synthetic, ~tail_household_mask(synthetic))
    )

    scenarios: dict[str, Callable[[], Mapping[str, object]]] = {
        "retained": lambda: check(transferred, transferred),
        "retained_require_present": lambda: check(
            transferred, transferred, require_present=True
        ),
        "retained_without_plain_household": lambda: check(transferred, without_plain),
        "not_present": lambda: check(absent, absent),
        "not_present_required": lambda: check(absent, absent, require_present=True),
        "missing_tail": lambda: check(transferred, without_tail),
        "extra_tail": lambda: check(without_tail, transferred),
        "dropped_donor_column": lambda: check(transferred, without_donor_column),
        "duplicated_donor": lambda: check(with_duplicate, with_duplicate),
        "reweighted_carrier": lambda: check(transferred, reweighted),
        "synthetic_retained": lambda: check(synthetic, synthetic),
        "synthetic_subset": lambda: check(synthetic, synthetic_subset),
        "synthetic_missing": lambda: check(synthetic, synthetic_dropped),
    }
    return {name: survival_outcome(run) for name, run in scenarios.items()}
