"""The QRF's thread counts: its fit jobs and prediction workers.

``microcosm.fit.qrf`` reads two variables, ``POPULACE_FIT_N_JOBS`` (fit jobs)
and ``POPULACE_FIT_PREDICT_WORKERS`` (prediction workers). Every build that
fits or predicts with the QRF, US or UK, reads them the same way, so two
records hold them, both through this module (tracker task 3.2 · 1):

- the resource plan a build records (:mod:`microcosm.build.resource_plan`,
  its ``qrf`` block);
- the US base build's primary-QRF worker binding
  (:mod:`microcosm.build.us_runtime.worker_identity`, its
  ``audit_thread_controls``).

The module imports only the standard library, so building a resource plan
loads no country's code. :func:`default_predict_workers` imports
``microcosm.fit.qrf`` only when it is called.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Final

__all__ = [
    "PREDICT_WORKERS_FALLBACK",
    "audit_thread_controls",
    "default_predict_workers",
    "thread_controls",
]

#: ``resolution`` of an unset POPULACE_FIT_PREDICT_WORKERS: the QRF draw's
#: default width, ``joblib.cpu_count()``.
PREDICT_WORKERS_FALLBACK: Final = "joblib_cpu_count_fallback"


def default_predict_workers() -> int:
    """The QRF draw's own width for an unset ``POPULACE_FIT_PREDICT_WORKERS``.

    The worker resolves the same value through ``microcosm.fit.qrf``, so the
    binding records the pool width the worker uses. Imported here rather
    than at module level, which loads only the standard library.
    """

    from microcosm.fit.qrf import default_predict_workers as qrf_predict_workers

    return qrf_predict_workers()


def thread_controls(
    *,
    unset_predict_workers: Callable[[], int],
    unset_predict_workers_resolution: str,
) -> dict[str, object]:
    """Read and check the thread-count variables the worker inherits.

    An unset or blank ``POPULACE_FIT_PREDICT_WORKERS`` records
    ``unset_predict_workers()`` under ``unset_predict_workers_resolution``.
    """

    fit_jobs_raw = os.environ.get("POPULACE_FIT_N_JOBS")
    if fit_jobs_raw is None:
        fit_jobs = -1
    else:
        try:
            fit_jobs = int(fit_jobs_raw)
        except ValueError as error:
            raise ValueError(
                "POPULACE_FIT_N_JOBS must be a positive integer for the "
                "primary-QRF worker binding."
            ) from error
        if fit_jobs < 1 or str(fit_jobs) != fit_jobs_raw:
            raise ValueError(
                "POPULACE_FIT_N_JOBS must be a canonical positive integer for "
                "the primary-QRF worker binding."
            )
    predict_workers_raw = os.environ.get("POPULACE_FIT_PREDICT_WORKERS")
    if predict_workers_raw is None or not predict_workers_raw.strip():
        predict_workers = unset_predict_workers()
        predict_workers_source = unset_predict_workers_resolution
    else:
        try:
            predict_workers = int(predict_workers_raw)
        except ValueError as error:
            raise ValueError(
                "POPULACE_FIT_PREDICT_WORKERS must be a positive integer for the "
                "primary-QRF worker binding."
            ) from error
        if predict_workers < 1 or str(predict_workers) != predict_workers_raw:
            raise ValueError(
                "POPULACE_FIT_PREDICT_WORKERS must be a canonical positive "
                "integer for the primary-QRF worker binding."
            )
        predict_workers_source = "environment_override"
    return {
        "POPULACE_FIT_N_JOBS": {
            "configured": fit_jobs_raw,
            "resolved": fit_jobs,
        },
        "POPULACE_FIT_PREDICT_WORKERS": {
            "configured": predict_workers_raw,
            "resolved": predict_workers,
            "resolution": predict_workers_source,
        },
    }


def audit_thread_controls() -> dict[str, object]:
    """The thread counts this process would launch the worker with.

    The run's resource plan records them too
    (:mod:`microcosm.build.resource_plan`, tracker task 1.8 · 4).
    """

    return thread_controls(
        unset_predict_workers=default_predict_workers,
        unset_predict_workers_resolution=PREDICT_WORKERS_FALLBACK,
    )
