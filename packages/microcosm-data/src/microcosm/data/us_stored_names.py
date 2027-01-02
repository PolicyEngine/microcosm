"""The names US release files store the four Social Security amounts under.

Microcosm's build code names a person's four Social Security amounts
``social_security_retirement``, ``social_security_disability``,
``social_security_survivors`` and ``social_security_dependents``.
policyengine-us takes each as the input ``<name>_reported`` and computes the
old name from it, falling back to the old name only when a dataset stores it.
Every US release file, and every set of tables Microcosm hands to
policyengine-us, stores the ``_reported`` names; the build code keeps its own.

This module is Microcosm's own list of the four pairs, so no Microcosm code
reads policyengine-us's list. Writers rename with :func:`stored_tables` (or
:func:`stored_columns` for a list of names, :func:`stored_layout` for a
record of each table's names), readers rename back with
:func:`build_tables` (or :func:`build_columns`), and the release checks refuse
a file that stores an old name with :func:`old_name_failures`. The renames
touch the person table only, keep each column at its position, and never
change a value or a data type. Only column names are read here, so the module
does not import pandas.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

__all__ = [
    "BUILD_SOCIAL_SECURITY_NAMES",
    "REPORTED_SOCIAL_SECURITY_NAMES",
    "build_columns",
    "build_tables",
    "old_name_failures",
    "stored_columns",
    "stored_layout",
    "stored_tables",
]

#: Each build name of the four amounts, mapped to the name a release file
#: stores it under.
REPORTED_SOCIAL_SECURITY_NAMES: Mapping[str, str] = MappingProxyType(
    {
        name: f"{name}_reported"
        for name in (
            "social_security_retirement",
            "social_security_disability",
            "social_security_survivors",
            "social_security_dependents",
        )
    }
)

#: The reverse of :data:`REPORTED_SOCIAL_SECURITY_NAMES`: each stored name
#: mapped to its build name.
BUILD_SOCIAL_SECURITY_NAMES: Mapping[str, str] = MappingProxyType(
    {stored: build for build, stored in REPORTED_SOCIAL_SECURITY_NAMES.items()}
)

_PERSON_TABLE = "person"


def _both_names_error(columns: Iterable[object]) -> ValueError | None:
    """The error for a set of columns holding both names of one amount."""

    present = set(columns)
    doubled = [
        (build, stored)
        for build, stored in REPORTED_SOCIAL_SECURITY_NAMES.items()
        if build in present and stored in present
    ]
    if not doubled:
        return None
    pairs = "; ".join(f"both {build!r} and {stored!r}" for build, stored in doubled)
    return ValueError(
        f"The person columns hold {pairs}. Each Social Security amount is "
        "stored under one name: drop one of the two columns."
    )


def _renamed(columns: Iterable[object], names: Mapping[str, str]) -> list[object]:
    columns = list(columns)
    error = _both_names_error(columns)
    if error is not None:
        raise error
    return [names.get(column, column) for column in columns]  # type: ignore[call-overload]


def stored_columns(columns: Iterable[object]) -> list[object]:
    """``columns`` with each build name of the four amounts renamed to its
    stored name, in the same order.

    Raises ``ValueError`` if ``columns`` holds both names of one amount.
    """

    return _renamed(columns, REPORTED_SOCIAL_SECURITY_NAMES)


def build_columns(columns: Iterable[object]) -> list[object]:
    """``columns`` with each stored name of the four amounts renamed to its
    build name, in the same order: the reverse of :func:`stored_columns`.

    Raises ``ValueError`` if ``columns`` holds both names of one amount.
    """

    return _renamed(columns, BUILD_SOCIAL_SECURITY_NAMES)


def stored_layout(
    columns_by_table: Mapping[str, Iterable[object]],
) -> dict[str, list[object]]:
    """A record of each table's column names, as a release file written now
    stores them: the person table's names through :func:`stored_columns`,
    every other table's as they are, each as a new list in the same order.

    Raises ``ValueError`` if the person table holds both names of one amount.
    """

    return {
        table: stored_columns(columns) if table == _PERSON_TABLE else list(columns)
        for table, columns in columns_by_table.items()
    }


def _renamed_tables(
    tables: Mapping[str, Any], names: Mapping[str, str]
) -> dict[str, Any]:
    renamed = dict(tables)
    person = tables.get(_PERSON_TABLE)
    if person is None:
        return renamed
    columns = list(person.columns)
    error = _both_names_error(columns)
    if error is not None:
        raise error
    to_rename = {column: names[column] for column in columns if column in names}
    if to_rename:
        renamed[_PERSON_TABLE] = person.rename(columns=to_rename)
    return renamed


def stored_tables(tables: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the ``tables`` mapping whose person table stores the four
    amounts under their ``_reported`` names.

    Only the ``"person"`` entry changes, and only when it holds a build name:
    every other entry (other tables, a ``time_period``) is passed through as
    the same object, and a person table that holds none of the build names is
    returned as it is. The person table is renamed with its own
    ``rename(columns=...)``, so each column keeps its position, values and data
    type, and the caller's table keeps its names.

    Raises ``ValueError`` if the person table holds both names of one amount.
    """

    return _renamed_tables(tables, REPORTED_SOCIAL_SECURITY_NAMES)


def build_tables(tables: Mapping[str, Any]) -> dict[str, Any]:
    """The reverse of :func:`stored_tables`: a copy of the ``tables`` mapping
    whose person table holds the four amounts under their build names.

    Raises ``ValueError`` if the person table holds both names of one amount.
    """

    return _renamed_tables(tables, BUILD_SOCIAL_SECURITY_NAMES)


def old_name_failures(
    columns_by_table: Mapping[str, Iterable[object]],
) -> list[str]:
    """One failure line for each old name a release file stores.

    ``columns_by_table`` maps each stored table to its column names. Every table
    is searched, not only the person table, since a release file must not
    store an old name anywhere. Each line quotes the old name as
    ``stored column '<name>'``, names every table that stores it, and names
    the ``_reported`` column to store instead. Lines are in column order; an
    empty list is a pass.
    """

    tables_by_column: dict[str, set[str]] = {}
    for table, columns in columns_by_table.items():
        for column in columns:
            if column in REPORTED_SOCIAL_SECURITY_NAMES:
                tables_by_column.setdefault(str(column), set()).add(str(table))
    failures = []
    for column in sorted(tables_by_column):
        tables = sorted(tables_by_column[column])
        where = f"{', '.join(tables)} table{'s' if len(tables) > 1 else ''}"
        failures.append(
            f"stored column '{column}' ({where}) is the build name of a Social "
            "Security amount. A US release file stores it as "
            f"'{REPORTED_SOCIAL_SECURITY_NAMES[column]}', the input "
            "policyengine-us reads, on the person table."
        )
    return failures
