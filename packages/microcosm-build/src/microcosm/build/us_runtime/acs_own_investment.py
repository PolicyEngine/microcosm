"""Split ACS heads' and spouses' own adjusted INTP after the last tax draw."""

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_local_dependent_income import (
    _ANSWER_GROUPS,
    _movement,
    _numbers,
    _population,
    _reconcile,
    _write,
)
from microcosm.build.us_runtime.acs_local_farm_rent_holders import (
    FarmRentReturns,
    with_acs_local_farm_rent_holders,
)
from microcosm.build.us_runtime.acs_local_tax_scale_predictors import (
    ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE as ANSWER,
)
from microcosm.frame import Frame, copy_for_pandas_writes

PARTS = _ANSWER_GROUPS["investment"]


def _answered(person: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    _, _, adults, _ = _population(person, rows)
    answer = _numbers(person, ANSWER, adults)
    if (person[ANSWER].iloc[adults].notna().to_numpy() & ~np.isfinite(answer)).any():
        raise ValueError("Invalid ACS investment answer.")
    return adults[np.isfinite(answer)]


def _split(source: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    draws = np.column_stack([_numbers(source, c, rows) for c in PARTS])
    if np.isinf(draws).any():
        raise ValueError("Nonfinite ACS investment draw.")
    split, _, _ = _reconcile(
        "investment",
        list(PARTS),
        np.nan_to_num(draws, copy=False),
        _numbers(source, ANSWER, rows),
    )
    return split


def require_own_investment(
    person: pd.DataFrame, acs_rows: np.ndarray, *, before: pd.DataFrame | None = None
) -> None:
    """Check totals after pooling and the full transition at the draw boundary."""
    if acs_rows.shape != (len(person),):
        raise ValueError("Misaligned ACS person mask.")
    rows = _answered(person, np.flatnonzero(acs_rows))
    answer = _numbers(person, ANSWER, rows)
    total = np.zeros(len(rows))
    for column in PARTS:
        values = _numbers(person, column, rows)
        if column != "rental_income" and (values < 0).any():
            raise ValueError(f"Negative ACS {column} after reconciliation.")
        total += values
    if not np.allclose(total, answer, rtol=1e-12, atol=1e-8):
        raise ValueError("ACS investment split does not match adjusted INTP.")
    if before is None:
        return
    # Replay from the original draws in blocks to bound peak memory.
    for start in range(0, len(rows), 100_000):
        block = rows[start : start + 100_000]
        expected = _split(before, block)
        for i, column in enumerate(PARTS):
            if not np.array_equal(_numbers(person, column, block), expected[:, i]):
                raise ValueError(f"Wrong investment share for {column}.")
    untouched = np.ones(len(person), dtype=bool)
    untouched[rows] = False
    for column in before:
        if column in PARTS:
            same = np.array_equal(
                _numbers(before, column, untouched),
                _numbers(person, column, untouched),
                equal_nan=True,
            )
        else:
            same = before[column].equals(person[column])
        if not same:
            raise ValueError(f"Own investment changed protected {column} values.")


def with_own_investment(frame: Frame) -> tuple[Frame, dict]:
    """Reconcile on the ACS-only frame, recording ACS design-weight totals."""
    source = frame.table("person")
    everyone = np.arange(len(source))
    rows = _answered(source, everyone)
    weights = np.asarray(frame.resolve_weights("person").values, dtype=float)
    states = np.asarray(frame.broadcast("state_fips"), dtype=np.int64)
    groups = pd.Series(states).groupby(states).indices
    split = _split(source, rows)
    person = copy_for_pandas_writes(source)
    all_people = {}
    by_state = {f"{state:02d}": {} for state in groups}
    for i, column in enumerate(PARTS):
        _write(person, column, rows, split[:, i])
        before = np.nan_to_num(_numbers(source, column, everyone))[:, None]
        after = np.nan_to_num(_numbers(person, column, everyone))[:, None]
        all_people[column] = _movement(before, after, weights)
        for state, positions in groups.items():
            by_state[f"{state:02d}"][column] = _movement(
                before[positions], after[positions], weights[positions]
            )
    require_own_investment(person, np.ones(len(person), dtype=bool), before=source)
    return frame.replace_tables(person=person), {
        "method": "own_investment_v1",
        "answered": len(rows),
        "all": all_people,
        "states": by_state,
    }


def with_own_investment_and_farm_rent_holders(
    frame: Frame, donor: FarmRentReturns
) -> tuple[Frame, dict, dict]:
    """Split each answer, take excess farm rent off, and split the rest again.

    The first split drops farm losses, which can turn a couple's loss into a
    gain, so the farm rent rule counts after it. The second split gives the
    answers of those who lost farm rent to their other investment income. It
    changes no one else's, and nobody starts or stops holding farm rent.
    The first receipt's ``before`` and the second's ``after`` make one receipt.
    """
    frame, first = with_own_investment(frame)
    frame, farm_rent = with_acs_local_farm_rent_holders(frame, donor)
    frame, last = with_own_investment(frame)

    def joined(old: dict, new: dict) -> dict:
        return {
            column: {**new[column], "before": old[column]["before"]} for column in new
        }

    last["all"] = joined(first["all"], last["all"])
    last["states"] = {
        state: joined(first["states"][state], columns)
        for state, columns in last["states"].items()
    }
    return frame, last, farm_rent
