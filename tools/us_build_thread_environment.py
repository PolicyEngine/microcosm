"""The thread settings of the US build commands: ``MICROCOSM_THREADS`` and
``MICROCOSM_MAX_CORES``.

An operator who wants to set the thread count of the US release, base, ACS
staging and ACS local-release commands sets ``MICROCOSM_THREADS`` to a positive
whole number. Each command calls :func:`set_build_thread_environment` before
numpy loads, because the libraries read their variables when they load, so this
module uses only the standard library. It copies the count into every variable
in ``FILLED_VARIABLES`` that is unset or blank. A variable that already has a
value keeps it.

Without the setting, the base, ACS staging and ACS local-release commands set
nothing, and each library chooses its own count as it always has, until the
ACS local-release command imports the release tool. The release tool passes
its own default instead, ``min(os.cpu_count(), 16)``
(:func:`release_default_thread_count`), and also applies it when imported.

``--max-cores N`` (``MICROCOSM_MAX_CORES``, tracker task 1.8 · 1) is the most
threads any library may use. Each command copies the option into the variable
first (:func:`apply_resource_options`). With it, the count is the thread
setting or the release default, at most N; a variable already set above N is
lowered to N, and a ``MICROCOSM_THREADS`` above N is refused. N binds only when
it is below the machine's CPU count, since no library uses more threads than
that: only then does a command with no count of its own fill N, a blank value
(the library's own count) become N, or a value that is not a count get
refused. A cap that binds nothing changes nothing, as without it.

On Linux the OpenBLAS thread count can change output bytes: OpenBLAS splits a
large dot product between its threads, and the order of the additions moves
the last bits of the sum. So a build's output can match one made without the
setting only when the count equals the CPUs OpenBLAS would otherwise use, and
a ``--max-cores`` below that count can change output bytes.

The machine's CPU count and the ``--max-cores`` rules come from
``microcosm.build.host_resources``, loaded from its file by
``load_host_resources.py`` in this folder, which must be on the import path
when this module is imported, as the commands arrange.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping, Sequence

from load_host_resources import load_host_resources

#: The variable that holds the one thread count.
THREAD_SETTING = "MICROCOSM_THREADS"

#: The variable that holds the most cores, and so threads, a build may use.
MAX_CORES_SETTING = "MICROCOSM_MAX_CORES"

#: The release tool's default thread count is the machine's CPUs, at most this.
RELEASE_DEFAULT_MAXIMUM = 16

#: The variables the thread setting fills, with what reads each one.
FILLED_VARIABLES = (
    # OpenMP: scikit-learn's sign classifier and torch. OpenBLAS and numexpr
    # read it when their own variable is unset. Once it is set, scikit-learn
    # stops limiting itself to physical cores, a CPU quota and
    # LOKY_MAX_CPU_COUNT.
    "OMP_NUM_THREADS",
    # OpenBLAS, which numpy and scipy bundle on Linux. It reads this before
    # its older name, GOTO_NUM_THREADS, and uses no more threads than the CPUs
    # it may run on.
    "OPENBLAS_NUM_THREADS",
    # Intel MKL, which torch's Linux x86-64 builds include. torch also takes
    # its own thread count from it, ahead of OMP_NUM_THREADS.
    "MKL_NUM_THREADS",
    # BLIS, which nothing installed here uses.
    "BLIS_NUM_THREADS",
    # Apple's Accelerate, which numpy uses on macOS.
    "VECLIB_MAXIMUM_THREADS",
    # numexpr, which pandas uses for large element-wise arithmetic.
    "NUMEXPR_NUM_THREADS",
    # The limit on joblib.cpu_count(), which sizes the QRF's tree-building
    # jobs and prediction workers when POPULACE_FIT_* are unset.
    "LOKY_MAX_CPU_COUNT",
)

#: numexpr's maximum thread count when ``NUMEXPR_MAX_THREADS`` is unset. It
#: refuses a larger count and runs one thread, so a larger count fills that
#: variable too.
NUMEXPR_DEFAULT_MAXIMUM = 64
NUMEXPR_MAXIMUM_VARIABLE = "NUMEXPR_MAX_THREADS"

__all__ = [
    "FILLED_VARIABLES",
    "max_cores_binds",
    "MAX_CORES_SETTING",
    "NUMEXPR_DEFAULT_MAXIMUM",
    "NUMEXPR_MAXIMUM_VARIABLE",
    "RELEASE_DEFAULT_MAXIMUM",
    "THREAD_SETTING",
    "apply_resource_options",
    "release_default_thread_count",
    "set_build_thread_environment",
    "thread_setting",
]


def thread_setting(environment: Mapping[str, str] = os.environ) -> int | None:
    """The count in ``MICROCOSM_THREADS``, or None if it is unset or blank.

    Only a plain positive whole number is accepted. Anything else is refused
    rather than ignored, because the operator asked for a count.
    """

    value = environment.get(THREAD_SETTING, "")
    if value == "":
        return None
    if value.isascii() and value.isdigit():
        try:
            count = int(value)
        except ValueError:  # longer than int() will parse
            count = 0
        if count > 0:
            return count
    raise ValueError(
        f"{THREAD_SETTING} must be a positive whole number of threads, got {value!r}"
    )


def apply_resource_options(
    argv: Sequence[str], environment: MutableMapping[str, str] = os.environ
) -> None:
    """Copy a command's ``--memory-budget`` and ``--max-cores`` into
    ``MICROCOSM_MEMORY_BUDGET`` and ``MICROCOSM_MAX_CORES``
    (``host_resources.apply_resource_options``), before the thread variables
    are set and numpy loads."""

    load_host_resources().apply_resource_options(argv, environment)


def release_default_thread_count() -> int:
    """The release tool's default thread count: the machine's CPUs
    (``os.cpu_count()``), at most :data:`RELEASE_DEFAULT_MAXIMUM`."""

    return min(load_host_resources().machine_cpu_count() or 1, RELEASE_DEFAULT_MAXIMUM)


def max_cores_binds(environment: Mapping[str, str] = os.environ) -> bool:
    """Whether ``MICROCOSM_MAX_CORES`` is set below the machine's CPU count
    (``os.cpu_count()``), which no library's own count exceeds, and so can
    limit a thread count. An unknown CPU count counts as above any cap."""

    host_resources = load_host_resources()
    max_cores = host_resources.max_cores_setting(environment)
    if max_cores is None:
        return False
    return max_cores < (host_resources.machine_cpu_count() or max_cores + 1)


def _whole_number(text: str) -> int | None:
    if not (text.isascii() and text.isdigit()):
        return None
    try:
        number = int(text)
    except ValueError:  # longer than int() will parse
        return None
    return number if number > 0 else None


def _held_to(name: str, value: str, max_cores: int, *, cap_binds: bool) -> str:
    """``value`` held to ``max_cores``: each level of an OpenMP list, or the
    one count, lowered where above it, and the value as written where none
    is. A value that is not a count is kept where the cap binds nothing and
    refused where it binds."""
    levels = value.split(",") if name == "OMP_NUM_THREADS" else [value]
    counts = [_whole_number(level) for level in levels]
    if all(count is not None for count in counts):
        if all(count <= max_cores for count in counts):
            return value
        return ",".join(str(min(count, max_cores)) for count in counts)
    if not cap_binds:
        return value
    raise ValueError(
        f"{name}={value!r} is not a whole number of threads, so it cannot be "
        f"held to {MAX_CORES_SETTING}={max_cores}"
    )


def set_build_thread_environment(
    environment: MutableMapping[str, str] = os.environ,
    *,
    default_count: int | None = None,
    capped_default_count: int | None = None,
) -> None:
    """Copy the thread setting, or ``default_count``, into each unset variable.

    With neither, nothing changes, unless ``MICROCOSM_MAX_CORES`` is set. A
    variable in ``FILLED_VARIABLES`` that already has a value keeps it. The
    thread setting also replaces a blank value: most libraries ignore one, and
    joblib fails on a blank ``LOKY_MAX_CPU_COUNT``. ``default_count`` keeps a
    blank value, as the release tool's default always has.

    ``MICROCOSM_MAX_CORES`` holds every count at or below it: the count
    becomes the smaller of it and the thread setting or ``default_count``; a
    variable already set above it is lowered to it; and a thread setting above
    it is refused. It binds only when it is below the machine's CPU count
    (:func:`max_cores_binds`), which no library's own count exceeds. Only a
    cap that binds fills a command with neither count, with the smaller of it
    and ``capped_default_count`` (the ACS local-release command and the
    release dry run pass the release default there), replaces a blank value
    (with the cap itself: a blank value stands for the library's own count),
    or refuses a value that is not a count; each level of an OpenMP list is
    held to it. So a cap that binds nothing changes nothing.
    """

    host_resources = load_host_resources()
    setting = thread_setting(environment)
    max_cores = host_resources.max_cores_setting(environment)
    if max_cores is not None and setting is not None and setting > max_cores:
        raise ValueError(
            f"{THREAD_SETTING}={setting} is above {MAX_CORES_SETTING}={max_cores}"
        )
    count = setting if setting is not None else default_count
    # A cap binds only below the machine's CPU count, which no library's own
    # count exceeds; one that binds nothing changes nothing.
    cap_binds = max_cores_binds(environment)
    # A blank value stands for the library's own count: the thread setting
    # replaces it, and so does a cap that binds, with the cap itself.
    blank_count = setting
    if blank_count is None and cap_binds:
        blank_count = max_cores
    if max_cores is not None:
        if count is not None:
            count = min(count, max_cores)
        elif cap_binds:
            count = min(capped_default_count or max_cores, max_cores)
    if count is None and max_cores is None:
        return
    names = list(FILLED_VARIABLES)
    if count is not None and count > NUMEXPR_DEFAULT_MAXIMUM:
        names.append(NUMEXPR_MAXIMUM_VARIABLE)
    for name in names:
        current = environment.get(name)
        if count is not None and current is None:
            environment[name] = str(count)
        elif current == "" and blank_count is not None:
            environment[name] = str(
                blank_count if max_cores is None else min(blank_count, max_cores)
            )
        elif max_cores is not None and current and name in FILLED_VARIABLES:
            environment[name] = _held_to(name, current, max_cores, cap_binds=cap_binds)
