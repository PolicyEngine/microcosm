"""Canonical pandas dtype policy for serialized :class:`microcosm.frame.Frame`s."""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.frame import Frame

__all__ = [
    "CANONICAL_STRING_DTYPE",
    "canonical_string_series",
    "canonicalize_frame_string_dtypes",
    "canonicalize_table_string_dtypes",
]

CANONICAL_STRING_DTYPE = pd.StringDtype(storage="python", na_value=np.nan)
"""One physical dtype for semantic strings at build serialization boundaries."""


def canonicalize_table_string_dtypes(
    table: pd.DataFrame,
    *,
    boundary: str,
    table_name: str,
    reject_untyped_all_missing_object: bool = False,
) -> pd.DataFrame:
    """Return ``table`` with every unambiguous string column canonicalized.

    Object columns are semantic strings only when every observed scalar is a
    Python or NumPy string. Mixed string/non-string object columns fail closed
    before pandas can stringify values and erase the ambiguity.
    """

    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"table must be a pandas DataFrame, got {type(table).__name__}."
        )
    if not isinstance(boundary, str) or not boundary:
        raise ValueError("boundary must be a non-empty string.")
    if not isinstance(table_name, str) or not table_name:
        raise ValueError("table_name must be a non-empty string.")
    if not isinstance(reject_untyped_all_missing_object, bool):
        raise TypeError("reject_untyped_all_missing_object must be a bool.")

    result = table
    for column in table.columns:
        series = table[column]
        canonical = canonical_string_series(
            series,
            boundary=boundary,
            table_name=table_name,
            column=column,
            reject_untyped_all_missing_object=reject_untyped_all_missing_object,
        )
        if canonical is series:
            continue
        if result is table:
            result = table.copy(deep=False)
        result[column] = canonical
    return result


def canonical_string_series(
    series: pd.Series,
    *,
    boundary: str,
    table_name: str,
    column: object,
    reject_untyped_all_missing_object: bool = False,
) -> pd.Series:
    """One column as :func:`canonicalize_table_string_dtypes` stores it.

    Returns ``series`` itself when it needs no change, otherwise a converted
    copy. Raises ``TypeError`` for a mixed string and non-string object column,
    and, when ``reject_untyped_all_missing_object`` is set, for a nonempty
    object column whose every value is missing.
    """

    dtype = series.dtype
    if isinstance(dtype, pd.StringDtype):
        if dtype != CANONICAL_STRING_DTYPE:
            return series.astype(CANONICAL_STRING_DTYPE)
        return series
    if not pd.api.types.is_object_dtype(dtype):
        return series

    observed = series.dropna().to_numpy(dtype=object, copy=False)
    if not len(observed):
        if reject_untyped_all_missing_object and len(series):
            raise TypeError(
                f"String dtype boundary {boundary!r} found ambiguous "
                f"all-missing object column {table_name}.{column}: no "
                "observed values establish its semantic type; declare an "
                "explicit dtype before serialization."
            )
        return series
    string_observed = np.fromiter(
        (isinstance(value, (str, np.str_)) for value in observed),
        dtype=bool,
        count=len(observed),
    )
    if string_observed.any() and not string_observed.all():
        offending_types = sorted(
            {
                f"{type(value).__module__}.{type(value).__qualname__}"
                for value, is_string in zip(
                    observed,
                    string_observed,
                    strict=True,
                )
                if not is_string
            }
        )
        raise TypeError(
            f"String dtype boundary {boundary!r} found ambiguous object "
            f"column {table_name}.{column}: semantic strings cannot mix "
            "with non-string values; offending value types: "
            f"{offending_types}."
        )

    if not string_observed.any():
        return series
    return series.astype(CANONICAL_STRING_DTYPE)


def canonicalize_frame_string_dtypes(
    frame: Frame,
    *,
    boundary: str,
    in_place: bool = False,
) -> Frame:
    """Canonicalize string columns across every registered entity and link.

    ``in_place`` is reserved for newly produced or freshly loaded frames whose
    tables are exclusively owned by the active boundary. It avoids duplicating
    every unchanged numeric block in a wide frame.
    """

    if not isinstance(frame, Frame):
        raise TypeError(f"frame must be a Frame, got {type(frame).__name__}.")
    if not isinstance(in_place, bool):
        raise TypeError("in_place must be a bool.")

    tables: dict[str, pd.DataFrame] = {}
    changed = False
    for name in (*frame.entities, *frame.links):
        source = frame.table(name) if name in frame.entities else frame.link(name)
        canonical = canonicalize_table_string_dtypes(
            source,
            boundary=boundary,
            table_name=name,
        )
        tables[name] = canonical
        changed |= canonical is not source
    if in_place:
        for name, canonical in tables.items():
            source = frame.table(name) if name in frame.entities else frame.link(name)
            if canonical is source:
                continue
            for column in source.columns:
                if canonical[column].dtype != source[column].dtype:
                    source[column] = canonical[column]
        return frame
    if not changed:
        return frame
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )
