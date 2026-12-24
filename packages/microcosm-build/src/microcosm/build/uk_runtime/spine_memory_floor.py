"""The memory floor of a UK spine with more than one geographic clone (microcosm#1815).

A full-sample spine of several clones holds every clone's rows through its
donor fits and gates, so a host with too little memory stops hours in. The cut
tool's ``dense-spine`` command held the host to a floor first; the spine build
itself, which ``tools/build_uk_frs_spine.py`` and a dense build's spine request
run, held none. This module is the one floor both read, and the one refusal.

The floor is one finished build's largest resident memory plus a margin.
:data:`UK_MULTI_CLONE_SPINE_MEASURED_PEAK` holds that peak and names the build:
its survey years, its copies of each household, its record on the Hugging Face
Hub, its commit and its day. The peak is the largest ``peak_rss_bytes`` of the
steps in the build's own record, ``stage_profile.json``: the resident memory of
the build's one main process, read about every quarter second while a step ran.
It leaves out memory swapped to disk, child processes and the work between
steps. Newer builds record a footprint that counts those too
(``stage_resource_use.run_tree_peak_footprint_bytes`` in the spine's
``.build.json``), so a newer build's figure can be higher for the same work.

The figure is for that recipe, on that commit's code and survey files. Another
recipe can need more or less: a spine of one survey year at 15 copies, which
holds fewer FRS household rows, peaked at 68.4 GiB on 24 November 2026, on
older code.
``--min-memory-gib`` sets another floor for one run or, at 0, removes it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from microcosm.build import host_resources

__all__ = [
    "UK_MULTI_CLONE_SPINE_FLOOR_MARGIN",
    "UK_MULTI_CLONE_SPINE_MEASURED_PEAK",
    "UK_MULTI_CLONE_SPINE_MEMORY_OPTION",
    "UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB",
    "UKSpineMeasuredPeak",
    "uk_spine_memory_floor_applies",
    "uk_spine_memory_floor_check",
    "uk_spine_recipe_text",
]


def uk_spine_recipe_text(survey_years: int, household_copies: int) -> str:
    """A spine's survey years and copies in words, such as "3 survey years at
    5 copies"."""

    years = "survey year" if survey_years == 1 else "survey years"
    copies = "copy" if household_copies == 1 else "copies"
    return f"{survey_years} {years} at {household_copies} {copies}"


@dataclass(frozen=True)
class UKSpineMeasuredPeak:
    """The largest resident memory a finished full-sample spine recorded.

    Attributes:
        peak_bytes: The largest ``peak_rss_bytes`` in the build's record.
        survey_years: The survey years the build pooled.
        household_copies: Its copies of each household.
        source: The record's path on the Hugging Face Hub: the dataset
            repository, then the file in it.
        commit: The full SHA of the Microcosm commit it ran.
        measured_on: The day it finished (UTC).
    """

    peak_bytes: int
    survey_years: int
    household_copies: int
    source: str
    commit: str
    measured_on: date

    @property
    def recipe(self) -> str:
        """The build's survey years and copies, in words."""

        return uk_spine_recipe_text(self.survey_years, self.household_copies)


#: The build the floor comes from: of the finished ones of the local recipe,
#: the newest with its record on the Hub when the floor was set (24 December
#: 2026). Its peak was in ``hmrc_spi_income_spine``.
UK_MULTI_CLONE_SPINE_MEASURED_PEAK = UKSpineMeasuredPeak(
    peak_bytes=56_012_263_424,
    survey_years=3,
    household_copies=5,
    source=(
        "policyengine/microcosm-uk-build-inputs/spines/k5-pooled-f86cbdca4/"
        "stage_profile.json"
    ),
    commit="f86cbdca4c8dca0f59e0783595ada1ecf65f1ace",
    measured_on=date(2026, 12, 9),
)
#: The room above the measured peak, as a share of it, for the rest of the
#: system and for the difference between two builds of one recipe.
UK_MULTI_CLONE_SPINE_FLOOR_MARGIN = 0.10
#: The floor, in GiB, of a full-sample spine of more than one geographic
#: clone: the measured peak plus the margin, rounded up to a whole GiB.
UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB = float(
    math.ceil(
        UK_MULTI_CLONE_SPINE_MEASURED_PEAK.peak_bytes
        * (1 + UK_MULTI_CLONE_SPINE_FLOOR_MARGIN)
        / 2**30
    )
)
#: The option that sets another floor, on the spine build and the cut tool.
UK_MULTI_CLONE_SPINE_MEMORY_OPTION = "--min-memory-gib"
_NEED = (
    f"the peak of a full-sample spine of {UK_MULTI_CLONE_SPINE_MEASURED_PEAK.recipe}"
)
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
