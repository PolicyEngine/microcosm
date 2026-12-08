"""The operator's setting for the US release build's pooled policyengine-us runs.

The release build (``tools/build_us_fiscal_refresh_release.py``) runs
policyengine-us over its household batches in the shared worker pool
(:mod:`microcosm.build.worker_pool`) in two places:

- target compilation and the export audit's compilation
  (:mod:`microcosm.build.us_runtime.target_compilation_pool`, tracker task
  2.3 · 1);
- the five population-wide input runs, December SSI, ACA source inputs,
  Medicaid eligibility, SNAP eligibility and the other-health-insurance
  premiums, and the whole-frame reruns of December SSI and Medicaid after
  calibration (:mod:`microcosm.build.us_runtime.input_run_pool`, tracker task
  2.3 · 2).

One variable, ``MICROCOSM_BUILD_ENGINE_WORKERS``, chooses how all of them run
(Anthony, 7 December 2026): unset, blank or ``auto`` for each one's own
formula, a positive whole number for that many pool workers, or ``serial`` to
run every one in the build process alone, as before. Each formula plans from
its own memory figures. Post-export scoring, which certification runs, has its
own variable, ``MICROCOSM_POST_EXPORT_WORKERS``
(:mod:`microcosm.build.us_runtime.post_export_pool`).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

__all__ = [
    "BUILD_ENGINE_WORKERS_VARIABLE",
    "BuildEngineWorkersError",
    "requested_build_engine_workers",
]

#: The variable an operator sets: unset, blank or ``auto`` for each pooled
#: run's formula, a positive whole number for that many pool workers, or
#: ``serial`` to run in the build process alone, as before.
BUILD_ENGINE_WORKERS_VARIABLE = "MICROCOSM_BUILD_ENGINE_WORKERS"


class BuildEngineWorkersError(ValueError):
    """``MICROCOSM_BUILD_ENGINE_WORKERS`` or a resource setting is not a
    setting."""


def requested_build_engine_workers(
    environment: Mapping[str, str] = os.environ,
) -> int | str | None:
    """What ``MICROCOSM_BUILD_ENGINE_WORKERS`` in ``environment`` asks for:
    ``None`` for the formula (unset, blank or ``auto``), ``"serial"``, or a
    number of workers.

    Raises:
        BuildEngineWorkersError: For a value that is not a setting.
    """
    value = environment.get(BUILD_ENGINE_WORKERS_VARIABLE, "")
    if value in ("", "auto"):
        return None
    if value == "serial":
        return "serial"
    if value.isascii() and value.isdigit():
        try:
            count = int(value)
        except ValueError:  # longer than int() will parse
            count = 0
        if count > 0:
            return count
    raise BuildEngineWorkersError(
        f"{BUILD_ENGINE_WORKERS_VARIABLE} must be auto, serial or a positive "
        "whole number of pool workers for the build's policyengine-us runs, got "
        f"{value!r}."
    )
