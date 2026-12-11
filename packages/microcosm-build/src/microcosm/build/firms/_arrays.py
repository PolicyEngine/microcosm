"""Array argument checks shared by the firm mechanics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def as_1d(name: str, values: object, length: int | None = None) -> np.ndarray:
    """``values`` as a one-dimensional array, optionally of ``length`` entries."""

    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if length is not None and len(array) != length:
        raise ValueError(f"{name} has {len(array)} entries; expected {length}")
    return array


_INT64 = np.iinfo(np.int64)
#: The smallest float too large for a signed 64-bit integer.
_FLOAT_INT64_LIMIT = float(2**63)


def _not_an_id(value: object) -> str | None:
    """What ``value`` is when it is no id, without quoting it; None for an id."""

    if isinstance(value, (bool, np.bool_)):
        return "a boolean"
    if isinstance(value, np.timedelta64):  # a NumPy integer subclass
        return "a value of type timedelta64"
    if isinstance(value, (int, np.integer)):
        whole = _INT64.min <= int(value) <= _INT64.max
        return None if whole else "a number outside the signed 64-bit integer range"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "NaN"
        if np.isinf(value):
            return "an infinity"
        if value != np.trunc(value):
            return "a fraction"
        whole = -_FLOAT_INT64_LIMIT <= value < _FLOAT_INT64_LIMIT
        return None if whole else "a number outside the signed 64-bit integer range"
    if value is None or value is pd.NA or value is pd.NaT:
        return "a missing value"
    if isinstance(value, (str, bytes)):
        return "text"
    return f"a value of type {type(value).__name__}"


def whole_ids(name: str, values: object) -> np.ndarray:
    """``values`` as signed 64-bit ids, refusing any id the conversion would change.

    Whole numbers of any number type are ids, so 1.0 is id 1. Fractions, NaN,
    infinities, missing values, booleans, text and numbers outside the signed
    64-bit range are not. The contract is policyengine-uk's
    (``data/entity_contract.whole_identifiers``) with one difference: that one
    keeps an unsigned column beyond the signed range as it is, and this one
    refuses it, because firm tables hold signed ids. The error names the row
    and the kind of value, and does not quote the value.
    """

    if not hasattr(values, "dtype"):
        # A list's own numbers: np.asarray would round or convert a mixed one.
        values = np.array(values, dtype=object)
    array = as_1d(name, values)
    kind = array.dtype.kind
    if kind == "i":
        return array.astype(np.int64)
    if kind == "u":
        refused = np.flatnonzero(array > _INT64.max)
    elif kind == "f":
        with np.errstate(invalid="ignore", over="ignore"):
            whole = np.isfinite(array) & (array == np.trunc(array))
            inside = (array >= -_FLOAT_INT64_LIMIT) & (array < _FLOAT_INT64_LIMIT)
        refused = np.flatnonzero(~(whole & inside))
    else:
        refused = np.flatnonzero([_not_an_id(value) is not None for value in array])
    if len(refused):
        row = int(refused[0])
        raise ValueError(
            f"{name} holds {_not_an_id(array[row])} in row {row}; ids are whole "
            "numbers within the signed 64-bit integer range"
        )
    return array.astype(np.int64)
