"""What the resource-plan tests share, in their engine-free shared and US files.

``packages/microcosm-build/tests/engine_free/shared/test_resource_plan.py``
tests the plan every build command records; the US file of the same name
tests the QRF block the US build commands pass it.
"""

from __future__ import annotations

from collections.abc import Mapping

from microcosm.build import host_resources

GIB = 2**30
#: ``MICROCOSM_THREADS`` and the thread variables a plan records, in its order.
THREAD_NAMES = (
    "MICROCOSM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
    "NUMEXPR_MAX_THREADS",
)


def fixture_budget(
    environment: Mapping[str, str] | None = None,
) -> host_resources.ResourceBudget:
    """The budget of a machine with 32 GiB and 6 usable cores, under the
    budget settings in ``environment`` (none by default)."""
    return host_resources.resource_budget(
        dict(environment or {}), total_memory_bytes=32 * GIB, usable_cores=6
    )
