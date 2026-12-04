"""The versions ``uv.lock`` locks, for tests whose recorded outputs depend on them.

A test that keeps output digests recorded under particular library versions
skips where the installed versions differ, so a lock change would leave it
skipping everywhere without saying so. Comparing the recorded versions with
the lock instead fails in the change that moves the lock, on every platform.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable
from functools import cache

from test_support.paths import REPOSITORY_ROOT


@cache
def _locked_package_versions() -> dict[str, frozenset[str]]:
    lock = tomllib.loads((REPOSITORY_ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions: dict[str, set[str]] = {}
    for package in lock["package"]:
        if "version" in package:
            versions.setdefault(package["name"], set()).add(package["version"])
    return {name: frozenset(found) for name, found in versions.items()}


def locked_versions(distributions: Iterable[str]) -> dict[str, str]:
    """Each named distribution's version in the repository's ``uv.lock``.

    Raises ``LookupError`` for a distribution the lock does not hold, or holds
    at more than one version, since one recorded version could not match it.
    """

    locked = _locked_package_versions()
    result: dict[str, str] = {}
    for distribution in distributions:
        found = locked.get(distribution, frozenset())
        if len(found) != 1:
            raise LookupError(
                f"uv.lock holds {distribution!r} at {sorted(found) or 'no'} "
                "version(s); expected exactly one."
            )
        (result[distribution],) = found
    return result
