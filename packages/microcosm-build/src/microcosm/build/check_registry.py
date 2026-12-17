"""The one way to look up check bindings by check name.

Every entry of a country's check file names a check, and every check name is
unique across countries: a US check is ``us_<name>``, a UK check
``uk_<name>`` (``uk_stage_<check>`` for a stage receipt check), and the
checks Belgium, New Zealand, Armenia and Canada share keep their plain names.
Each name has exactly one binding
(:class:`~microcosm.build.gate_battery.GateBinding`): its check function,
its parameter keys and where it gets its evidence. The bindings are data in
three modules, one per kind of country:

- the US: :data:`~microcosm.build.us_runtime.battery_bindings.US_CHECK_SPECS`,
  one spec per check, bound here by
  :class:`~microcosm.build.us_runtime.battery_bindings.USCheckBinding`;
- the UK: :data:`~microcosm.build.uk_runtime.battery_bindings.UK_CHECK_BINDINGS`;
- the shared checks:
  :data:`~microcosm.build.transport.gate_bindings.SHARED_CHECK_BINDINGS`.

Each call returns a new read-only mapping from check name to binding and
imports only the module that holds its country's bindings, so a US process
never loads the UK checks' modules, and the other countries' check node,
which hashes every binding it is given, sees only the shared ones.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from microcosm.build.gate_battery import GateBinding

__all__ = [
    "SHARED_CHECK_COUNTRIES",
    "all_check_bindings",
    "check_bindings",
    "shared_check_bindings",
]

#: The countries whose checks are the shared ones.
SHARED_CHECK_COUNTRIES = frozenset({"nz", "be", "am", "ca"})


def _us_bindings(tool: Any) -> dict[str, GateBinding]:
    from microcosm.build.us_runtime.battery_bindings import (
        US_CHECK_SPECS,
        USCheckBinding,
    )

    return {
        name: USCheckBinding(spec, tool=tool) for name, spec in US_CHECK_SPECS.items()
    }


def _uk_bindings() -> dict[str, GateBinding]:
    from microcosm.build.uk_runtime.battery_bindings import UK_CHECK_BINDINGS

    return _by_name(UK_CHECK_BINDINGS, "UK")


def _shared_bindings() -> dict[str, GateBinding]:
    from microcosm.build.transport.gate_bindings import SHARED_CHECK_BINDINGS

    return _by_name(SHARED_CHECK_BINDINGS, "shared")


def _by_name(bindings: Collection[GateBinding], kind: str) -> dict[str, GateBinding]:
    by_name: dict[str, GateBinding] = {}
    for binding in bindings:
        if binding.name in by_name:
            raise ValueError(f"the {kind} check {binding.name!r} is bound twice.")
        by_name[binding.name] = binding
    return by_name


def _selected(
    bindings: dict[str, GateBinding], country: str, checks: Collection[str] | None
) -> Mapping[str, GateBinding]:
    if checks is None:
        return MappingProxyType(bindings)
    if isinstance(checks, str):
        raise TypeError("checks is a collection of check names, not one name.")
    unbound = sorted(set(checks) - set(bindings))
    if unbound:
        raise ValueError(
            f"country {country!r} binds no check named {unbound}; every entry "
            "must name a check its country binds."
        )
    return MappingProxyType({name: bindings[name] for name in sorted(set(checks))})


def check_bindings(
    country: str,
    *,
    checks: Collection[str] | None = None,
    tool: Any = None,
) -> Mapping[str, GateBinding]:
    """A new read-only mapping from check name to binding for ``country``.

    Args:
        country: ``"us"``, ``"uk"``, or one of the countries that share
            their checks (``"nz"``, ``"be"``, ``"am"``, ``"ca"``).
        checks: Only these checks; every one must be bound for the country.
        tool: For the US only: the build tool's namespace (its module, or
            its live ``globals()``), which a binding's ``tool:`` reference
            resolves against now. An unresolved reference raises. Without
            it a US binding resolves its module references and leaves its
            ``tool:`` references unresolved; evaluating such a binding
            raises ``ValueError`` naming the check.

    Raises:
        ValueError: For another country, a check the country doesn't bind,
            a ``tool`` given for a country other than the US, or a ``tool:``
            reference the tool doesn't have.
    """

    if country == "us":
        if checks is None:
            return MappingProxyType(_us_bindings(tool))
        return _us_selected(checks, tool)
    if tool is not None:
        raise ValueError(
            f"tool is the namespace US checks call; country {country!r} takes none."
        )
    if country == "uk":
        return _selected(_uk_bindings(), country, checks)
    if country in SHARED_CHECK_COUNTRIES:
        return _selected(_shared_bindings(), country, checks)
    raise ValueError(
        f"no check bindings for country {country!r}; known: "
        f"{sorted({'us', 'uk', *SHARED_CHECK_COUNTRIES})}."
    )


def _us_selected(checks: Collection[str], tool: Any) -> Mapping[str, GateBinding]:
    """The named US checks only, so only their references are resolved."""

    from microcosm.build.us_runtime.battery_bindings import (
        US_CHECK_SPECS,
        USCheckBinding,
    )

    if isinstance(checks, str):
        raise TypeError("checks is a collection of check names, not one name.")
    unbound = sorted(set(checks) - set(US_CHECK_SPECS))
    if unbound:
        raise ValueError(
            f"country 'us' binds no check named {unbound}; every entry must "
            "name a check its country binds."
        )
    return MappingProxyType(
        {
            name: USCheckBinding(US_CHECK_SPECS[name], tool=tool)
            for name in sorted(set(checks))
        }
    )


def shared_check_bindings() -> Mapping[str, GateBinding]:
    """The checks Belgium, New Zealand, Armenia and Canada share, by name."""

    return MappingProxyType(_shared_bindings())


def all_check_bindings() -> Mapping[str, GateBinding]:
    """Every country's bindings in one mapping, US ``tool:`` references
    unresolved.

    Raises:
        ValueError: If a check name is bound twice, by two countries or
            within one.
    """

    merged: dict[str, GateBinding] = {}
    for bindings in (_us_bindings(None), _uk_bindings(), _shared_bindings()):
        twice = sorted(set(bindings) & set(merged))
        if twice:
            raise ValueError(f"check names bound twice: {twice}.")
        merged.update(bindings)
    return MappingProxyType(merged)
