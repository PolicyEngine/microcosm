"""Deprecated entry point for the preserved ACS local-release staging builder.

The late-ACS staging lineage remains supported until microcosm#578 increment 4
retires the local-release overlay.  Its implementation lives under
``tools/_legacy`` so new work cannot mistake it for the assembly-first pool
builder, while this historical command and its helper imports keep working.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    # The one thread setting, MICROCOSM_THREADS, fills the OpenMP, BLAS,
    # numexpr and joblib thread variables, and the libraries read those when
    # they load. The imports below load numpy before the implementation file
    # does, so this comes first. Without the setting nothing is set. This runs
    # only for the command: tests and other tools import this file. The helper
    # is loaded from this file's folder, which is not on the import path under
    # ``python -m`` or ``python -P``. E402 is ignored for this file in
    # pyproject for this block.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from us_build_thread_environment import (
        apply_resource_options,
        set_build_thread_environment,
    )

    del sys.path[0]
    # --memory-budget and --max-cores reach MICROCOSM_MEMORY_BUDGET and
    # MICROCOSM_MAX_CORES first, so every thread count, and every child
    # process, is held to them (tracker task 1.8 · 1).
    apply_resource_options(sys.argv[1:])
    set_build_thread_environment()

import importlib.util
import warnings
from types import ModuleType

from microcosm.build.us_runtime.h5_io import (
    LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    load_legacy_calibrated_us_h5,
    write_nullable_us_h5,
)
from microcosm.frame import Frame

__all__ = ["_load_base_frame", "_write_dataset", "main"]

_LEGACY_PATH = (
    Path(__file__).resolve().parent
    / "_legacy"
    / "build_us_acs_multispine_base.py"
)
_DEPRECATION_MESSAGE = (
    "tools/build_us_acs_multispine_base.py is deprecated and remains available "
    "only for the supported ACS local-release chain. It will be removed by "
    "microcosm#578 increment 4; new multispine builds must use "
    "tools/build_us_multispine_pool.py."
)


def _load_legacy_module() -> ModuleType:
    """Load the moved implementation without making ``tools`` a package."""

    module_name = "_microcosm_legacy_us_acs_multispine_base"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, _LEGACY_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load preserved legacy builder at {_LEGACY_PATH}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


_legacy = _load_legacy_module()


def _load_base_frame(path: Path) -> Frame:
    """Load a legacy calibrated US H5 for the local-release lane."""

    return load_legacy_calibrated_us_h5(path)


def _write_dataset(
    frame: Frame,
    path: Path,
    *,
    period: int,
    artifact_kind: str = LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
) -> None:
    """Write a legacy-lane H5 through the shared verified atomic writer."""

    write_nullable_us_h5(
        frame,
        path,
        period=period,
        artifact_kind=artifact_kind,
    )


def main(argv: list[str] | None = None) -> int:
    """Warn, then run the preserved local-release staging implementation."""

    # Some optional numerical dependencies install a process-wide ``ignore``
    # filter for every Warning during import.  The command's removal notice is
    # part of this compatibility shim's public contract, so make this one
    # warning visible without changing the caller's warning policy.
    with warnings.catch_warnings():
        warnings.simplefilter("always", DeprecationWarning)
        warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _legacy.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
