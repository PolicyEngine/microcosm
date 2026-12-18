"""The per-stage cost model the builds plan from (tracker tasks 2.6 · 1 and
3.2 · 1).

The model is package data, :data:`MODEL_FILENAME` beside this module. It holds
one entry per telemetry stage that recent builds ran: its pipeline, its run
kind (``release``, ``certification``, ``build``, ``spine`` ...), its stage ID,
the sample fraction the run built at (1.0 for a full-size run), for a build
whose resource plan records a ``household_recipe`` the survey years it read
and the copies it made of each household (``None`` for a build whose plan
records none), and, for a pooled stage, the batch band of its batches (up to
:data:`SMALL_BATCH_HOUSEHOLDS` households, or more). Each entry keeps the
readings of the :data:`RUNS_KEPT` newest runs that measured the stage, newest
first, and each figure the planner reads is the largest over them, with the
run it came from:

- ``tree_peak``: the largest memory of the run's whole process tree while the
  stage ran;
- ``main_process_peak``: the largest memory of the build's own process (for a
  pooled stage, the process that runs the pool);
- ``worker_peak``: for a pooled stage, the largest memory any one worker
  reached;
- ``one_worker_peak``: the largest total, at one reading of the process
  tree, of the build's own process and its largest child process at that
  reading: what the build process and one worker held at the same moment
  (tracker task 3.1 · 2). Only the build's own figures when a stage ends
  measure it, so a reading from before them has none;
- ``cpu_seconds``: the CPU time the stage used, user and system;
- ``wall_seconds``: the stage's elapsed time.

A peak says how it was measured: ``footprint`` (macOS ``phys_footprint``,
Linux ``VmRSS + VmSwap``) or ``rss`` (resident memory), and where it came
from (:data:`SOURCES`). An entry no run has measured keeps no readings and
says why (``unmeasured``). The model holds measured figures only; any margin
belongs to the planner that reads it.

Readings from every machine are merged; each reading records its machine
(operating system, memory, cores) and the thread count it ran with.
:mod:`microcosm.build.stage_cost_readings` reads them from the telemetry
collector, and ``tools/refresh_stage_cost_model.py`` merges a refresh into
the packaged file for a person to commit.

The module imports only the standard library, so the planner and Route A's
supervisor can load it from its file before or without the microcosm
packages, as ``tools/load_host_resources.py`` loads
:mod:`microcosm.build.host_resources`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final

__all__ = [
    "BATCH_BANDS",
    "FIGURE_NAMES",
    "LARGE_BATCHES",
    "MACHINE_FIELDS",
    "MEASURES",
    "MODEL_FILENAME",
    "MODEL_KIND",
    "RUNS_KEPT",
    "SCHEMA_VERSION",
    "SMALL_BATCHES",
    "SMALL_BATCH_HOUSEHOLDS",
    "SOURCES",
    "CpuTime",
    "Figure",
    "FigureChange",
    "KeyedReading",
    "Peak",
    "StageCost",
    "StageCostModel",
    "StageCostModelError",
    "StageKey",
    "StageReading",
    "batch_band",
    "load_stage_cost_model",
    "merge_readings",
    "model_document",
    "model_text",
    "packaged_model_path",
    "read_stage_cost_model_document",
    "write_stage_cost_model",
]

MODEL_KIND: Final = "microcosm_stage_cost_model"
#: Schema 2 added ``survey_years`` and ``household_copies`` to each entry's
#: key (tracker task 3.2 · 1), and schema 3 ``one_worker_peak`` to every
#: reading (tracker task 3.1 · 2); an earlier schema is refused.
SCHEMA_VERSION: Final = 3
MODEL_FILENAME: Final = "stage_cost_model.json"

#: How many runs' readings each entry keeps: its figures are the largest over
#: the three newest runs that measured the stage (Anthony, 5 December 2026).
RUNS_KEPT: Final = 3

#: The largest batch, in households, of the small batch band. The
#: pooled-stage planner (:mod:`microcosm.build.pool_planner`) finds each
#: stage's figures by it, through :meth:`StageCostModel.find`: Route A's
#: builds pass ``--maximum-microsim-batch-size 2000``.
SMALL_BATCH_HOUSEHOLDS: Final = 2_000
#: Batches of 1 to :data:`SMALL_BATCH_HOUSEHOLDS` households.
SMALL_BATCHES: Final = f"up_to_{SMALL_BATCH_HOUSEHOLDS}"
#: Larger batches, a whole-file batch (``0``) and a batch size not known.
LARGE_BATCHES: Final = f"over_{SMALL_BATCH_HOUSEHOLDS}"
BATCH_BANDS: Final = (SMALL_BATCHES, LARGE_BATCHES)

#: How a peak was measured: the memory a process holds whether or not it is in
#: RAM (``footprint``), or its resident memory (``rss``).
MEASURES: Final = ("footprint", "rss")
#: Where a figure came from: the build's own figures when a stage ends
#: (:mod:`microcosm.build.stage_resource_use`), the base's figures for a
#: step's process (:mod:`microcosm.build.stage_profile`), the emitter's
#: heartbeat readings of the process tree, the stage's start and end
#: events, or a worker pool's own report of the largest footprint it read
#: from any worker (``peak_worker_memory_bytes``, tracker task 2.6 · 5).
SOURCES: Final = (
    "stage_end_figures",
    "base_step_figures",
    "heartbeat_readings",
    "stage_events",
    "pool_report",
)
FIGURE_NAMES: Final = (
    "tree_peak",
    "main_process_peak",
    "worker_peak",
    "one_worker_peak",
    "cpu_seconds",
    "wall_seconds",
)
#: What a reading records of the machine it ran on (the emitter's
#: ``environment``).
MACHINE_FIELDS: Final = (
    "kind",
    "os",
    "architecture",
    "cpu_model",
    "logical_cpus",
    "memory_total_bytes",
)
_PEAK_FIGURES: Final = (
    "tree_peak",
    "main_process_peak",
    "worker_peak",
    "one_worker_peak",
)
_MODEL_KEYS: Final = ("kind", "schema_version", "runs_kept", "entries")
_ENTRY_KEYS: Final = (
    "pipeline",
    "run_kind",
    "stage",
    "sample_fraction",
    "survey_years",
    "household_copies",
    "batch_band",
    "pooled",
    "unmeasured",
    "readings",
)
_READING_KEYS: Final = (
    "run_id",
    "run_started_at",
    "stage_ended_at",
    "commit",
    "machine",
    "threads",
    "batch_size",
    "tree_peak",
    "main_process_peak",
    "worker_peak",
    "one_worker_peak",
    "cpu_seconds",
    "wall_seconds",
)
_MACHINE_TEXT: Final = ("kind", "os", "architecture", "cpu_model")


class StageCostModelError(ValueError):
    """A model document, or a reading merged into one, that is not valid."""


def batch_band(maximum_batch_size: int | None) -> str:
    """The batch band of batches of up to ``maximum_batch_size`` households:
    :data:`SMALL_BATCHES` from 1 to :data:`SMALL_BATCH_HOUSEHOLDS`, otherwise
    :data:`LARGE_BATCHES`, also for a whole-file batch (``0``) and a size not
    known (``None``)."""
    if (
        maximum_batch_size is not None
        and 0 < int(maximum_batch_size) <= SMALL_BATCH_HOUSEHOLDS
    ):
        return SMALL_BATCHES
    return LARGE_BATCHES


def packaged_model_path() -> Path:
    """The model the package ships, beside this module."""
    return Path(__file__).resolve().with_name(MODEL_FILENAME)


# --------------------------------------------------------------------------- #
# The model's parts                                                            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StageKey:
    """What one entry describes.

    Attributes:
        pipeline: The telemetry pipeline whose runs the readings come from.
        run_kind: The telemetry run kind, such as ``release``.
        stage: The telemetry stage ID; for a worker pool the pooled-stage
            planner plans, the planner's stage name (``post_export_scoring``,
            ``pooled_target_compilation``, or an input run's name).
        sample_fraction: The fraction of the households the run built on; 1.0
            for a full-size run.
        batch_band: For a pooled stage, :data:`SMALL_BATCHES` or
            :data:`LARGE_BATCHES`; ``None`` otherwise.
        survey_years: For a build whose plan records a household recipe,
            how many survey years it read; ``None`` for a build whose plan
            records none.
        household_copies: For a build whose plan records a household recipe,
            how many copies it made of each household; ``None`` exactly when
            ``survey_years`` is.
    """

    pipeline: str
    run_kind: str
    stage: str
    sample_fraction: float
    batch_band: str | None
    survey_years: int | None = None
    household_copies: int | None = None

    def sort_key(self) -> tuple[str, str, str, float, int, int, str]:
        """The entries' order in the model: by pipeline, run kind and stage,
        a full-size run's before a sample's, then by survey years and
        household copies (an entry with neither first), then the
        small batch band."""
        return (
            self.pipeline,
            self.run_kind,
            self.stage,
            -self.sample_fraction,
            0 if self.survey_years is None else self.survey_years,
            0 if self.household_copies is None else self.household_copies,
            "" if self.batch_band is None else str(BATCH_BANDS.index(self.batch_band)),
        )

    def describe(self) -> str:
        """The key in a line of text."""
        words = [self.pipeline, self.run_kind, self.stage]
        if self.sample_fraction != 1.0:
            words.append(f"sample {self.sample_fraction:g}")
        if self.survey_years is not None:
            words.append(f"survey years {self.survey_years}")
        if self.household_copies is not None:
            words.append(f"household copies {self.household_copies}")
        if self.batch_band is not None:
            words.append(f"batches {self.batch_band}")
        return " ".join(words)


@dataclass(frozen=True)
class Peak:
    """A memory peak, how it was measured and where it came from."""

    bytes: int
    measure: str
    source: str


@dataclass(frozen=True)
class CpuTime:
    """CPU seconds, user and system, and where they came from."""

    seconds: float
    source: str


@dataclass(frozen=True)
class StageReading:
    """One run's reading of one stage.

    ``machine`` holds :data:`MACHINE_FIELDS`; ``threads`` is the run's
    ``MICROCOSM_THREADS`` as its resource plan recorded it; ``batch_size``
    the largest batch a pooled stage ran with; ``one_worker_peak`` the
    build process and its largest child at one reading, for a pooled stage
    or any other. A figure the run did not measure is ``None``.
    """

    run_id: str
    run_started_at: str
    stage_ended_at: str
    commit: str | None
    machine: Mapping[str, Any]
    threads: str | None
    batch_size: int | None
    tree_peak: Peak | None
    main_process_peak: Peak | None
    worker_peak: Peak | None
    one_worker_peak: Peak | None
    cpu_seconds: CpuTime | None
    wall_seconds: float | None

    def newness(self) -> tuple[datetime, datetime, str]:
        """Larger for a newer reading: by its run's start, then its stage's
        end, then its run ID."""
        return (
            _instant(self.run_started_at),
            _instant(self.stage_ended_at),
            self.run_id,
        )


@dataclass(frozen=True)
class Figure:
    """An entry's figure: the largest over its readings, the run whose
    reading it is, and, for a peak, how it was measured; for CPU seconds and
    peaks, where it came from."""

    value: float
    run_id: str
    measure: str | None
    source: str | None


@dataclass(frozen=True)
class StageCost:
    """One entry: a stage's readings, newest first, or why it has none."""

    key: StageKey
    pooled: bool
    readings: tuple[StageReading, ...]
    unmeasured: str | None

    @property
    def measured(self) -> bool:
        return bool(self.readings)

    def figure(self, name: str) -> Figure | None:
        """The largest of the readings' figure ``name`` (one of
        :data:`FIGURE_NAMES`), from the newest run that reached it; ``None``
        when no reading measured it."""
        if name not in FIGURE_NAMES:
            raise KeyError(name)
        best: Figure | None = None
        for reading in self.readings:
            candidate = _reading_figure(reading, name)
            if candidate is not None and (best is None or candidate.value > best.value):
                best = candidate
        return best


@dataclass(frozen=True)
class StageCostModel:
    """Every entry, in :meth:`StageKey.sort_key` order."""

    entries: tuple[StageCost, ...]
    runs_kept: int = RUNS_KEPT

    def find(
        self,
        pipeline: str,
        stage: str,
        *,
        run_kind: str,
        sample_fraction: float = 1.0,
        maximum_batch_size: int | None = None,
        survey_years: int | None = None,
        household_copies: int | None = None,
    ) -> StageCost | None:
        """The entry of ``stage`` in runs of ``pipeline`` and ``run_kind`` at
        ``sample_fraction``, of ``survey_years`` and ``household_copies``
        (``None`` for a build that records no household recipe); for a pooled
        stage, the one of the batch band of ``maximum_batch_size``
        (:func:`batch_band`). ``None`` when the model has none."""
        fraction = float(sample_fraction)
        unpooled = StageKey(
            pipeline, run_kind, stage, fraction, None, survey_years, household_copies
        )
        pooled = StageKey(
            pipeline,
            run_kind,
            stage,
            fraction,
            batch_band(maximum_batch_size),
            survey_years,
            household_copies,
        )
        for entry in self.entries:
            if entry.key in (unpooled, pooled):
                return entry
        return None

    def newest_run_started_at(self, *, household_recipe: bool) -> str | None:
        """The start of the newest run any entry keeps a reading of, among
        the entries that name survey years and household copies when
        ``household_recipe`` is true, or among those that name neither when
        it is false."""
        readings = [
            reading
            for entry in self.entries
            if (entry.key.survey_years is not None) == household_recipe
            for reading in entry.readings
        ]
        if not readings:
            return None
        return max(readings, key=StageReading.newness).run_started_at


@dataclass(frozen=True)
class KeyedReading:
    """A reading and the entry it belongs to."""

    key: StageKey
    pooled: bool
    reading: StageReading


@dataclass(frozen=True)
class FigureChange:
    """A figure a merge changed: its value or measure moved, or it was
    measured for the first time, or no kept reading measures it any more."""

    key: StageKey
    figure: str
    before: Figure | None
    after: Figure | None


def _reading_figure(reading: StageReading, name: str) -> Figure | None:
    if name in _PEAK_FIGURES:
        peak: Peak | None = getattr(reading, name)
        if peak is None:
            return None
        return Figure(peak.bytes, reading.run_id, peak.measure, peak.source)
    if name == "cpu_seconds":
        if reading.cpu_seconds is None:
            return None
        return Figure(
            reading.cpu_seconds.seconds,
            reading.run_id,
            None,
            reading.cpu_seconds.source,
        )
    if reading.wall_seconds is None:
        return None
    return Figure(reading.wall_seconds, reading.run_id, None, None)


# --------------------------------------------------------------------------- #
# Reading and checking a document                                              #
# --------------------------------------------------------------------------- #


def _instant(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _refuse(where: str, problem: str) -> StageCostModelError:
    return StageCostModelError(f"{where}: {problem}")


def _keys(value: object, expected: tuple[str, ...], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _refuse(where, "is not an object")
    if set(value) != set(expected):
        unknown = sorted(set(value) - set(expected))
        missing = sorted(set(expected) - set(value))
        raise _refuse(where, f"has unknown keys {unknown} and lacks {missing}")
    return value


def _text(value: object, where: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise _refuse(where, f"is {value!r}, not text")
    return value


def _count(value: object, where: str, *, optional: bool = False) -> int | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _refuse(where, f"is {value!r}, not a whole number of 0 or more")
    return value


def _seconds(value: object, where: str, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise _refuse(where, f"is {value!r}, not a number of seconds of 0 or more")
    return float(value)


def _time(value: object, where: str) -> str:
    text = _text(value, where)
    assert text is not None
    try:
        instant = _instant(text)
    except ValueError:
        raise _refuse(where, f"is {text!r}, not an ISO 8601 time") from None
    if instant.tzinfo is None:
        raise _refuse(where, f"{text!r} names no time zone")
    return text


def _peak(value: object, where: str) -> Peak | None:
    if value is None:
        return None
    fields = _keys(value, ("bytes", "measure", "source"), where)
    if fields["measure"] not in MEASURES:
        raise _refuse(where, f"measure {fields['measure']!r} is not one of {MEASURES}")
    if fields["source"] not in SOURCES:
        raise _refuse(where, f"source {fields['source']!r} is not one of {SOURCES}")
    size = _count(fields["bytes"], f"{where} bytes")
    assert size is not None
    return Peak(size, fields["measure"], fields["source"])


def _cpu(value: object, where: str) -> CpuTime | None:
    if value is None:
        return None
    fields = _keys(value, ("seconds", "source"), where)
    if fields["source"] not in SOURCES:
        raise _refuse(where, f"source {fields['source']!r} is not one of {SOURCES}")
    seconds = _seconds(fields["seconds"], f"{where} seconds")
    assert seconds is not None
    return CpuTime(seconds, fields["source"])


def _machine(value: object, where: str) -> dict[str, Any]:
    fields = _keys(value, MACHINE_FIELDS, where)
    machine: dict[str, Any] = {}
    for name in MACHINE_FIELDS:
        if name in _MACHINE_TEXT:
            machine[name] = _text(fields[name], f"{where} {name}", optional=True)
        else:
            machine[name] = _count(fields[name], f"{where} {name}", optional=True)
    return machine


def _reading(value: object, where: str, *, pooled: bool) -> StageReading:
    fields = _keys(value, _READING_KEYS, where)
    run_id = _text(fields["run_id"], f"{where} run_id")
    assert run_id is not None
    where = f"{where} (run {run_id})"
    reading = StageReading(
        run_id=run_id,
        run_started_at=_time(fields["run_started_at"], f"{where} run_started_at"),
        stage_ended_at=_time(fields["stage_ended_at"], f"{where} stage_ended_at"),
        commit=_text(fields["commit"], f"{where} commit", optional=True),
        machine=_machine(fields["machine"], f"{where} machine"),
        threads=_text(fields["threads"], f"{where} threads", optional=True),
        batch_size=_count(fields["batch_size"], f"{where} batch_size", optional=True),
        tree_peak=_peak(fields["tree_peak"], f"{where} tree_peak"),
        main_process_peak=_peak(
            fields["main_process_peak"], f"{where} main_process_peak"
        ),
        worker_peak=_peak(fields["worker_peak"], f"{where} worker_peak"),
        one_worker_peak=_peak(fields["one_worker_peak"], f"{where} one_worker_peak"),
        cpu_seconds=_cpu(fields["cpu_seconds"], f"{where} cpu_seconds"),
        wall_seconds=_seconds(
            fields["wall_seconds"], f"{where} wall_seconds", optional=True
        ),
    )
    _check_reading(reading, where, pooled=pooled)
    return reading


def _check_reading(reading: StageReading, where: str, *, pooled: bool) -> None:
    if reading.worker_peak is not None and not pooled:
        raise _refuse(where, "has a worker peak, but its stage is not pooled")


def _check_key(key: StageKey, pooled: bool, where: str) -> None:
    for name in ("pipeline", "run_kind", "stage"):
        _text(getattr(key, name), f"{where} {name}")
    fraction = key.sample_fraction
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, int | float)
        or not 0 < fraction <= 1
    ):
        raise _refuse(
            where, f"sample_fraction {fraction!r} is not above 0 and at most 1"
        )
    if not isinstance(pooled, bool):
        raise _refuse(where, f"pooled is {pooled!r}, not true or false")
    if pooled and key.batch_band not in BATCH_BANDS:
        raise _refuse(
            where,
            f"a pooled stage's batch_band {key.batch_band!r} is not one of "
            f"{BATCH_BANDS}",
        )
    if not pooled and key.batch_band is not None:
        raise _refuse(where, "has a batch_band, but its stage is not pooled")
    recipe = (key.survey_years, key.household_copies)
    if recipe != (None, None) and not all(
        not isinstance(number, bool) and isinstance(number, int) and number >= 1
        for number in recipe
    ):
        raise _refuse(
            where,
            f"survey_years {key.survey_years!r} and household_copies "
            f"{key.household_copies!r} are not both whole numbers of 1 or more, "
            "nor both null",
        )


def _check_readings(
    readings: tuple[StageReading, ...], where: str, *, runs_kept: int
) -> None:
    if len(readings) > runs_kept:
        raise _refuse(where, f"keeps {len(readings)} readings, over {runs_kept}")
    run_ids = [reading.run_id for reading in readings]
    if len(set(run_ids)) != len(run_ids):
        raise _refuse(where, f"keeps one run's reading twice ({run_ids})")
    newness = [reading.newness() for reading in readings]
    if newness != sorted(newness, reverse=True):
        raise _refuse(where, f"readings are not newest first ({run_ids})")


def _entry(value: object, index: int, *, runs_kept: int) -> StageCost:
    where = f"entry {index}"
    fields = _keys(value, _ENTRY_KEYS, where)
    fraction = fields["sample_fraction"]
    key = StageKey(
        pipeline=fields["pipeline"],
        run_kind=fields["run_kind"],
        stage=fields["stage"],
        sample_fraction=fraction,
        batch_band=fields["batch_band"],
        survey_years=fields["survey_years"],
        household_copies=fields["household_copies"],
    )
    pooled = fields["pooled"]
    _check_key(key, pooled, where)
    key = StageKey(
        key.pipeline,
        key.run_kind,
        key.stage,
        float(fraction),
        key.batch_band,
        key.survey_years,
        key.household_copies,
    )
    where = f"entry {index} ({key.describe()})"
    if not isinstance(fields["readings"], list):
        raise _refuse(where, "readings is not a list")
    readings = tuple(
        _reading(reading, f"{where} reading {number}", pooled=pooled)
        for number, reading in enumerate(fields["readings"])
    )
    _check_readings(readings, where, runs_kept=runs_kept)
    unmeasured = fields["unmeasured"]
    if readings and unmeasured is not None:
        raise _refuse(where, "has readings and a reason it is unmeasured")
    if not readings:
        _text(unmeasured, f"{where} has no readings, and its reason (unmeasured)")
    return StageCost(key=key, pooled=pooled, readings=readings, unmeasured=unmeasured)


def _sorted_entries(entries: Iterable[StageCost], where: str) -> tuple[StageCost, ...]:
    ordered = sorted(entries, key=lambda entry: entry.key.sort_key())
    seen: dict[tuple[str, str, str, float, int | None, int | None], bool] = {}
    for entry in ordered:
        key = entry.key
        stage = (
            key.pipeline,
            key.run_kind,
            key.stage,
            key.sample_fraction,
            key.survey_years,
            key.household_copies,
        )
        if stage in seen and (not entry.pooled or not seen[stage]):
            raise _refuse(where, f"holds {key.describe()} twice")
        seen[stage] = entry.pooled
    keys = [entry.key for entry in ordered]
    if len(set(keys)) != len(keys):
        raise _refuse(where, "holds one stage twice")
    return tuple(ordered)


def read_stage_cost_model_document(document: object) -> StageCostModel:
    """The model ``document`` holds, refusing one that is not a model with
    :class:`StageCostModelError`."""
    fields = _keys(document, _MODEL_KEYS, "the model")
    if fields["kind"] != MODEL_KIND:
        raise _refuse("the model", f"kind {fields['kind']!r} is not {MODEL_KIND!r}")
    schema = fields["schema_version"]
    if isinstance(schema, bool) or schema != SCHEMA_VERSION:
        raise _refuse("the model", f"schema_version {schema!r} is not {SCHEMA_VERSION}")
    runs_kept = fields["runs_kept"]
    if isinstance(runs_kept, bool) or runs_kept != RUNS_KEPT:
        raise _refuse(
            "the model", f"runs_kept {runs_kept!r} is not {RUNS_KEPT}, the count read"
        )
    if not isinstance(fields["entries"], list):
        raise _refuse("the model", "entries is not a list")
    entries = [
        _entry(entry, index, runs_kept=RUNS_KEPT)
        for index, entry in enumerate(fields["entries"])
    ]
    return StageCostModel(
        entries=_sorted_entries(entries, "the model"), runs_kept=RUNS_KEPT
    )


def _refuse_constant(name: str) -> object:
    raise ValueError(f"{name} is not strict JSON")


def load_stage_cost_model(path: Path | str | None = None) -> StageCostModel:
    """The model in the file at ``path``; the packaged model by default."""
    path = packaged_model_path() if path is None else Path(path)
    try:
        document = json.loads(
            path.read_text(encoding="utf-8"), parse_constant=_refuse_constant
        )
    except (OSError, ValueError) as error:
        raise StageCostModelError(
            f"the stage cost model {path} cannot be read: {error}"
        ) from error
    try:
        return read_stage_cost_model_document(document)
    except StageCostModelError as error:
        raise StageCostModelError(f"{path}: {error}") from error


# --------------------------------------------------------------------------- #
# Writing a model                                                              #
# --------------------------------------------------------------------------- #


def _peak_document(peak: Peak | None) -> dict[str, object] | None:
    if peak is None:
        return None
    return {"bytes": peak.bytes, "measure": peak.measure, "source": peak.source}


def _reading_document(reading: StageReading) -> dict[str, object]:
    return {
        "run_id": reading.run_id,
        "run_started_at": reading.run_started_at,
        "stage_ended_at": reading.stage_ended_at,
        "commit": reading.commit,
        "machine": {name: reading.machine.get(name) for name in MACHINE_FIELDS},
        "threads": reading.threads,
        "batch_size": reading.batch_size,
        "tree_peak": _peak_document(reading.tree_peak),
        "main_process_peak": _peak_document(reading.main_process_peak),
        "worker_peak": _peak_document(reading.worker_peak),
        "one_worker_peak": _peak_document(reading.one_worker_peak),
        "cpu_seconds": (
            None
            if reading.cpu_seconds is None
            else {
                "seconds": reading.cpu_seconds.seconds,
                "source": reading.cpu_seconds.source,
            }
        ),
        "wall_seconds": reading.wall_seconds,
    }


def model_document(model: StageCostModel) -> dict[str, object]:
    """The JSON document of ``model``, as its file holds it."""
    return {
        "kind": MODEL_KIND,
        "schema_version": SCHEMA_VERSION,
        "runs_kept": model.runs_kept,
        "entries": [
            {
                "pipeline": entry.key.pipeline,
                "run_kind": entry.key.run_kind,
                "stage": entry.key.stage,
                "sample_fraction": entry.key.sample_fraction,
                "survey_years": entry.key.survey_years,
                "household_copies": entry.key.household_copies,
                "batch_band": entry.key.batch_band,
                "pooled": entry.pooled,
                "unmeasured": entry.unmeasured,
                "readings": [_reading_document(reading) for reading in entry.readings],
            }
            for entry in model.entries
        ],
    }


def model_text(model: StageCostModel) -> str:
    """The text of ``model``'s file: the same model always gives the same
    text, so a refresh's diff shows only what moved."""
    return json.dumps(model_document(model), indent=2, allow_nan=False) + "\n"


def write_stage_cost_model(model: StageCostModel, path: Path | str) -> None:
    """Write ``model`` to ``path`` in one rename, so a reader never sees part
    of it."""
    path = Path(path)
    text = model_text(model)
    # What is written must read back as the same model.
    read_stage_cost_model_document(json.loads(text))
    staged = path.with_name(f".{path.name}.tmp")
    try:
        staged.write_text(text, encoding="utf-8")
        os.replace(staged, path)
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- #
# Merging new readings                                                         #
# --------------------------------------------------------------------------- #


def _changed(before: Figure | None, after: Figure | None) -> bool:
    if before is None or after is None:
        return before is not after
    return (before.value, before.measure) != (after.value, after.measure)


def merge_readings(
    model: StageCostModel, readings: Iterable[KeyedReading]
) -> tuple[StageCostModel, list[FigureChange]]:
    """``model`` with ``readings`` added, and the figures that changed.

    Each entry keeps the readings of its :data:`RUNS_KEPT` newest runs; a
    run's reading replaces the one the entry kept of the same run. A stage no
    entry describes gets a new entry, and an unmeasured entry given a reading
    is measured; no entry is ever removed. A reading whose pooled flag
    contradicts its entry's is refused with :class:`StageCostModelError`.
    """
    entries = {entry.key: entry for entry in model.entries}
    touched: list[StageKey] = []
    for keyed in readings:
        where = f"the reading of {keyed.key.describe()} (run {keyed.reading.run_id})"
        _check_key(keyed.key, keyed.pooled, where)
        # Every field checked as the loader checks a file's.
        reading = _reading(_reading_document(keyed.reading), where, pooled=keyed.pooled)
        existing = entries.get(keyed.key)
        if existing is not None and existing.pooled != keyed.pooled:
            raise _refuse(
                where,
                f"says the stage is {'' if keyed.pooled else 'not '}pooled, and "
                "the model's entry says otherwise",
            )
        kept = [
            earlier
            for earlier in (() if existing is None else existing.readings)
            if earlier.run_id != reading.run_id
        ]
        kept.append(reading)
        kept.sort(key=StageReading.newness, reverse=True)
        entries[keyed.key] = StageCost(
            key=keyed.key,
            pooled=keyed.pooled,
            readings=tuple(kept[: model.runs_kept]),
            unmeasured=None,
        )
        if keyed.key not in touched:
            touched.append(keyed.key)
    merged = StageCostModel(
        entries=_sorted_entries(entries.values(), "the merged model"),
        runs_kept=model.runs_kept,
    )
    before = {entry.key: entry for entry in model.entries}
    changes: list[FigureChange] = []
    for key in sorted(touched, key=StageKey.sort_key):
        old = before.get(key)
        new = entries[key]
        for name in FIGURE_NAMES:
            old_figure = None if old is None else old.figure(name)
            new_figure = new.figure(name)
            if _changed(old_figure, new_figure):
                changes.append(FigureChange(key, name, old_figure, new_figure))
    return merged, changes
