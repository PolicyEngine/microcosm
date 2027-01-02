"""Checks that a UK step builds its result without copying its input frame's tables.

A step that stops deep-copying its input frame's tables takes a table it writes
to from ``copy_for_pandas_writes``, a new DataFrame over the same data, and
passes a table it only reads as it is. Under pandas copy-on-write its result
then holds the input's memory for every column the step does not write. The
checks here run one step on one input frame:

- :func:`check_result_shares_unchanged_columns`: each column the step leaves
  unchanged is the input's memory;
- :func:`check_input_unchanged_and_receipts_carried`: the input frame's
  contents are what they were before the step, the result's mass log starts
  with the input's, and its metadata is what ``uk_national_frame`` builds for
  the input's time period;
- :func:`check_no_fragmentation_warning`: the step adds columns to a person
  or household table of many pandas blocks, as a checkpoint read gives,
  without pandas' "highly fragmented" warning;
- :func:`check_recorded_contents`: the result's contents have the digest
  recorded at the commit before the step stopped copying, so no value, data
  type or row order moved.

A step that fits a model, or whose stored values go through a BLAS product,
can round its last digit differently on another machine. Its digest is
recorded per operating system and machine, and :func:`check_recorded_contents`
skips where none is recorded, or where the libraries that compute it have
other versions than :data:`RECORDED_DEPENDENCIES`. Every other digest holds on
every platform.
"""

from __future__ import annotations

import platform
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version

import pytest

from microcosm.build.uk_runtime.national_frame import uk_national_frame, uk_time_period
from microcosm.frame import Frame
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.microcosm_build.frame_contents import (
    frame_columns_in_other_memory,
    frame_contents_sha256,
    with_platform_independent_floats,
)

#: The libraries the digests recorded per machine were computed with.
RECORDED_DEPENDENCIES = {
    "numpy": "2.4.6",
    "pandas": "3.0.3",
    "scipy": "1.17.1",
    "scikit-learn": "1.10.0",
    "quantile-forest": "1.5.0",
}

#: A digest checked on every platform, or one per ``(system, machine)``.
RecordedDigest = str | Mapping[tuple[str, str], str]


@dataclass(frozen=True)
class SharingStep:
    """One step function, the frame it runs on and the contents its result had.

    ``run`` calls the step on a frame and returns the frame it builds.
    ``source`` builds a new input frame on each call. ``digest`` is the
    recorded SHA-256 of the result's contents (:data:`RecordedDigest`), and
    ``digest_rounded`` is whether the result's floats are rounded before they
    are digested. ``written_entities`` names the tables the step adds columns
    to, which :func:`check_no_fragmentation_warning` splits into many blocks.
    """

    run: Callable[[Frame], Frame]
    source: Callable[[], Frame]
    digest: RecordedDigest
    digest_rounded: bool = False
    written_entities: tuple[str, ...] = ("person", "household")

    def contents_sha256(self, result: Frame) -> str:
        if self.digest_rounded:
            result = with_platform_independent_floats(result)
        return frame_contents_sha256(result)


def check_result_shares_unchanged_columns(step: SharingStep) -> None:
    """Every column the step's result holds unchanged is the input's memory."""

    source = step.source()

    result = step.run(source)

    in_other_memory = frame_columns_in_other_memory(result, source)
    assert in_other_memory == {}, f"unchanged columns copied: {in_other_memory}"


def check_input_unchanged_and_receipts_carried(step: SharingStep) -> None:
    """The input frame is as it was, and the result carries its receipts."""

    source = step.source()
    before = frame_contents_sha256(source)

    result = step.run(source)

    assert frame_contents_sha256(source) == before
    assert frame_contents_sha256(result) != before
    assert result.mass_log[: len(source.mass_log)] == source.mass_log
    rebuilt = uk_national_frame(
        person=result.table("person"),
        benunit=result.table("benunit"),
        household=result.table("household"),
        household_weights=result.weights_for("household").values,
        time_period=uk_time_period(source),
    )
    assert result.metadata == rebuilt.metadata


def check_no_fragmentation_warning(step: SharingStep) -> None:
    """pandas warns when a column is inserted into a table of over 100 blocks.

    A build's person and household tables can hold one block per column, and a
    table from ``copy_for_pandas_writes`` keeps them.
    """

    source = step.source()

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        for entity in step.written_entities:
            step.run(with_fragmented_table(source, entity))

    assert fragmentation_warning_messages(recorded) == []


def check_recorded_contents(name: str, step: SharingStep) -> None:
    """The step's result has the digest recorded for it on this machine."""

    observed = step.contents_sha256(step.run(step.source()))

    expected = recorded_digest(name, step.digest, observed)
    assert observed == expected, f"{name} gave {observed}, recorded {expected}"


def recorded_digest(name: str, recorded: RecordedDigest, observed: str) -> str:
    """The digest recorded for step ``name`` on this machine, or a skip.

    A digest recorded per machine is checked only on a machine it was
    recorded on, and only under the library versions it was recorded with.
    """

    if isinstance(recorded, str):
        return recorded
    here = (platform.system(), platform.machine())
    if here not in recorded:
        warnings.warn(
            f"No digest of {name} is recorded for {here}; it gave {observed}.",
            stacklevel=2,
        )
        pytest.skip(f"The digest of {name} is recorded on {sorted(recorded)} only.")
    installed = {library: version(library) for library in RECORDED_DEPENDENCIES}
    if installed != RECORDED_DEPENDENCIES:
        pytest.skip(
            f"The digest of {name} was recorded with {RECORDED_DEPENDENCIES}, "
            f"not {installed}."
        )
    return recorded[here]


def on_this_machine(digest: str) -> dict[tuple[str, str], str]:
    """``digest`` recorded for macOS on Apple silicon only."""

    return {("Darwin", "arm64"): digest}
