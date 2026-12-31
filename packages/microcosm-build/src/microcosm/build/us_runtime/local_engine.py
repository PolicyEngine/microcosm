"""The core dependency of the US engine used by the local ACS build."""

import sys
import tomllib
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path


@lru_cache(maxsize=1)
def _us_core(contents: bytes) -> str:
    packages = tomllib.loads(contents.decode())["package"]
    (engine,) = (
        package for package in packages if package["name"] == "policyengine-us"
    )
    (core,) = (
        dependency
        for dependency in engine["dependencies"]
        if dependency["name"] == "policyengine-core"
    )
    # uv can omit the edge version when the lock has only one core.
    if "version" not in core:
        (core,) = (
            package for package in packages if package["name"] == "policyengine-core"
        )
    pin = core["version"]
    if not isinstance(pin, str) or not pin.strip():
        raise ValueError(f"invalid version {pin!r}")
    return pin


def checked_core(
    lock: Path,
    *,
    stage: str,
    expected: str | None = None,
    refusal: type[BaseException] = SystemExit,
) -> str:
    """Check the live installation, including a module loaded before an update."""
    try:
        pin = _us_core(lock.read_bytes())
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise refusal(
            f"{lock}: expected one policyengine-us dependency on a versioned "
            f"policyengine-core, found {exc}. Restore the lock and re-run {stage}."
        ) from exc
    try:
        installed = version("policyengine-core")
    except Exception as exc:
        raise refusal(
            f"{lock}: expected policyengine-core {pin}, found unreadable metadata "
            f"({exc}). Sync the US environment and re-run {stage}."
        ) from exc
    loaded = getattr(sys.modules.get("policyengine_core"), "__version__", installed)
    for source, found in (
        ("installed", installed),
        ("loaded", loaded),
        ("stage start", pin if expected is None else expected),
    ):
        if found != pin:
            raise refusal(
                f"{lock}: expected policyengine-core {pin}, found {source} "
                f"{found!r}. Sync the US environment and re-run {stage}."
            )
    return pin
