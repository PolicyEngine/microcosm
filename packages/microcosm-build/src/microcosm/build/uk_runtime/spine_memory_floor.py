"""The memory floor of a UK spine with more than one geographic clone (microcosm#1815).

A full-sample spine of several clones holds every clone's rows through its
donor fits and gates. The 15-clone, one-year spine peaked at 68.4 GiB, in
``hmrc_spi_income_spine``, so a host of 64 GiB stops there, hours in. The
cut tool's ``dense-spine`` command held the host to a floor first; the spine
build itself, which ``tools/build_uk_frs_spine.py`` and a dense build's
spine request run, held none. This module is the one floor both read, and
the one refusal.

The figure is one build's: it is measured again from the next spine's step
figures (``stage_resource_use`` in its build record), with its clone count
and its FRS years. A smaller spine needs less,
and ``--min-memory-gib`` lowers the floor or, at 0, removes it.
"""

from __future__ import annotations

from microcosm.build import host_resources

__all__ = [
    "UK_MULTI_CLONE_SPINE_MEMORY_OPTION",
    "UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB",
    "uk_spine_memory_floor_applies",
    "uk_spine_memory_floor_check",
]

#: The floor, in GiB, of a full-sample spine of more than one geographic
#: clone: above the 15-clone spine's measured peak, with room for the system
#: (microcosm#931).
UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB = 72.0
#: The option that sets another floor, on the spine build and the cut tool.
UK_MULTI_CLONE_SPINE_MEMORY_OPTION = "--min-memory-gib"
_NEED = "the peak of a full-sample spine of several geographic clones"
#: No reading given: the check reads the memory itself.
_READ_IT = object()


def uk_spine_memory_floor_applies(
    *, clones: int, sample_fraction: float, synthetic: bool
) -> bool:
    """Whether a spine build is held to the floor: more than one geographic
    clone, the full sample, and licensed inputs. A one-clone spine, a sampled
    rung and the synthetic fixture stay far below it."""

    return int(clones) > 1 and float(sample_fraction) == 1.0 and not synthetic


def uk_spine_memory_floor_check(
    min_memory_gib: float,
    *,
    reading: object = _READ_IT,
) -> host_resources.MemoryFloorCheck:
    """The memory this process may use against ``min_memory_gib``.

    The memory is read once (``host_resources.memory_ceiling``: physical
    memory, the lowest limit on the process's own control group and those
    above it, or a Modal container's request) unless ``reading`` gives it;
    ``None`` there is a memory that cannot be read. The verdict's sentence
    names the figure's source.
    """

    if reading is _READ_IT:
        try:
            reading = host_resources.memory_ceiling()
        except host_resources.HostResourcesError:
            reading = None
    return host_resources.check_memory_floor(
        min_memory_gib,
        reading=reading,  # type: ignore[arg-type]
        need=_NEED,
        option=UK_MULTI_CLONE_SPINE_MEMORY_OPTION,
    )
