#!/usr/bin/env python3
"""Compare the builds two ``route_a.sh --sample`` runs left on the same sample.

Usage::

    python tools/compare_us_sample_builds.py BEFORE AFTER --out DIR \\
        [--absolute-tolerance A] [--relative-tolerance R]

``BEFORE`` and ``AFTER`` are the ``RUN_ROOT`` folders of two finished
5% national runs (``route_a.sh --sample``). Each holds the
``ROUTE_A_SAMPLED.json`` record that names the run's build folder and its
sample, and, for a run ``tools/run_us_before_after.py`` started,
``before_after_side.json`` with the run's thread count and system.

Every file in the two build folders is compared, and a file on one side
only is a difference:

- an H5 file by its groups, datasets and attributes, read with h5py, so
  two files holding the same data in other places compare as identical. A
  pandas table is reported by column (``/household:employment_income``),
  in either of the formats PyTables stores tables in, with the IDs of the
  differing rows from the table's ``<table>_id`` column. A change in a
  PyTables column index is reported under its column, and only when the
  column itself has no difference. An attribute that cannot be read is a
  difference;
- ``.npy`` and ``.npz`` arrays element by element, with household IDs from
  the build's ID file or an ``*_id`` array beside them, the calibration
  archive's per-target arrays with its target names, and other rows by
  position. Object arrays, such as the archive's target names, are
  unpickled only as NumPy arrays;
- JSON files value by value, with each list element named by its
  ``name``, ``target_name`` or ``id`` field or its first string item;
- any other file by its bytes, or, for text, line by line.

Values are compared bit for bit: ``-0.0`` and ``0.0`` differ, and so does
a change in a float's last bit. Before comparing, each side's sample
folder, build folder, run folder, root folder, worktree and release ID are
replaced in every string by placeholders (``<build>``, ``<run>``, ...), so
a path into a side's own folders compares equal and a path to anything
else does not. A SHA-256 equal to the digest of a file in the side's build
folder becomes ``<sha256 of PATH>``, naming that file, which is compared
itself: the release records digests of files that hold its release ID. For a side whose worktree no side record names, any path
to a worktree ``route_a.sh`` made (``.../microcosm-route-a-<commit>``)
becomes ``<worktree>``.

Fields named in ``IGNORED_FIELDS``, ``IGNORED_KEY_NAMES`` and
``IGNORED_KEY_SUFFIXES`` hold run metadata or fingerprints of how the
build works rather than what it produced; they are not differences, and
the report lists each one whose values differ.

Before comparing files, the tool refuses (exit 2) two runs that read
different samples, whose calibrations ran with different thread counts
or did not record them, whose side records show different thread counts,
operating systems or CPU architectures, or either of which has no sample
record or build record. It warns when the CPU models differ, when a side
has no side record, and when a build failed its release checks.

Exit codes: 0 when every compared value is identical, 1 when any differs,
2 when no comparison was possible, a refusal or an error the tool did not
expect. A tolerance never changes the exit
code: ``--absolute-tolerance`` and ``--relative-tolerance`` only split
each differing count into the values within ``|after - before| <=
absolute + relative * |before|`` and those outside, for diagnosis.

The report is ``DIR/comparison.json``: per file and per column or field,
the number of values compared and differing, the largest absolute and
relative difference, both sides' totals, and the IDs of up to 10
differing rows, but no household's values; and the ignored fields that
differed. ``DIR/comparison.md`` summarises it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import pickle
import re
import struct
import sys
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import h5py
import numpy as np

SAMPLED_RECORD_FILENAME = "ROUTE_A_SAMPLED.json"
SIDE_RECORD_FILENAME = "before_after_side.json"
BUILD_RECORD_FILENAME = "build_record.json"
REPORT_FILENAME = "comparison.json"
SUMMARY_FILENAME = "comparison.md"
REPORT_KIND = "microcosm_us_before_after_comparison"
SIDE_RECORD_KIND = "microcosm_us_before_after_side"

EXIT_IDENTICAL = 0
EXIT_DIFFERENT = 1
EXIT_REFUSED = 2

#: At most this many differing rows are named per column or field.
ROWS_LISTED = 10
#: An ignored field's values are listed when their JSON is at most this long.
IGNORED_VALUE_CHARACTERS = 200

H5_SUFFIXES = frozenset({".h5", ".hdf5", ".hdf"})
#: ``.npy`` files whose rows are named by another ``.npy`` file beside them.
NPY_ROW_ID_FILES = {
    "final_household_weights.npy": ("final_household_weight_ids.npy", "household_id"),
}
#: The calibration archive's arrays with one row per target, which its
#: ``target_names`` array names.
NPZ_TARGET_NAMES = "target_names"
NPZ_TARGET_ARRAYS = frozenset(
    {
        "target_names",
        "target_values",
        "initial_estimates",
        "final_estimates",
        "relative_errors",
    }
)


@dataclass(frozen=True)
class IgnoredField:
    """A JSON field that is not compared.

    ``file`` is the file's name, in whichever folder of the build it is
    (the release writes ``build_record.json`` at the top and
    ``calibration_diagnostics.json`` in ``build/``), or ``*`` for every
    JSON file. ``path`` is the field's keys joined by dots: ``*`` stands for
    any one key or list position and ``**`` for any number of keys.
    """

    file: str
    path: str
    reason: str


_TARGET_SET_DIGEST = (
    "the digest of the whole target set, which also covers how the build "
    "compiled its targets; the target names and values are compared field "
    "by field"
)

_TARGET_COMPILATION_WORKERS = (
    "how many pool workers compiled the targets, their memory limits and "
    "what the pool did, which depend on the machine and the settings; the "
    "compiled target values are compared"
)

#: The fields that are not compared, by file. The first rule that matches
#: a field names it in the report; key-name rules come after these.
IGNORED_FIELDS: tuple[IgnoredField, ...] = (
    IgnoredField(
        "build_record.json",
        "build",
        "the build's release ID, which holds its commit and start time",
    ),
    IgnoredField("build_record.json", "built_at", "when the build ran"),
    IgnoredField("build_record.json", "code.git_commit", "the commit the build ran at"),
    IgnoredField(
        "build_record.json",
        "runtime",
        "the versions of the packages the build ran with, which each "
        "commit's lock file sets",
    ),
    IgnoredField("build_record.json", "timing", "how long each step took"),
    IgnoredField(
        "build_record.json",
        "staging",
        "the staging upload's settings and results; a 5% national run uploads nothing",
    ),
    IgnoredField(
        "build_record.json", "staging_settings", "the staging settings the build had"
    ),
    IgnoredField(
        "build_record.json",
        "record_sha256",
        "the digest of the build record, which covers its run metadata",
    ),
    IgnoredField(
        "build_record.json",
        "post_export_scoring_plan",
        "how post-export scoring was planned: its method label, batch sizes "
        "and each consumer's plan; the scores themselves are compared in "
        "the diagnostics and evidence files",
    ),
    IgnoredField(
        "build_record.json",
        "manifest.calibration_runtime",
        "the calibration's torch version and thread counts; the thread "
        "counts are compared before any file, and a difference refuses the "
        "comparison",
    ),
    IgnoredField(
        "build_record.json", "manifest.target_surface.sha256", _TARGET_SET_DIGEST
    ),
    IgnoredField(
        "build_record.json",
        "files.*.sha256",
        "file digests; each file's content is compared itself, and an H5 "
        "file's bytes differ between two writes of the same data",
    ),
    IgnoredField(
        "build_record.json",
        "files.*.path",
        "where each file was written; the set of files in the build folder "
        "is compared itself",
    ),
    IgnoredField(
        "build_record.json",
        "manifest.diagnostics_outcome.sha256",
        "the digest of calibration_diagnostics.json, which is compared field by field",
    ),
    IgnoredField(
        "build_record.json",
        "layout.build_dir",
        "the name of the build's folder for its own files",
    ),
    IgnoredField(
        "build_record.json",
        "layout.artifact_root",
        "the name of the build's folder for the H5 and calibration archive",
    ),
    IgnoredField(
        "calibration_diagnostics.json",
        "build.target_compilation.target_materialization_cache",
        "the target-value cache's folder, hits and digests, which depend on "
        "what earlier runs left in the cache and on the code's digest",
    ),
    IgnoredField(
        "calibration_diagnostics.json",
        "build.target_compilation.target_frame_checkpoint",
        "the saved target frame's file and digest, which depend on the code's digest",
    ),
    IgnoredField(
        "calibration_diagnostics.json",
        "build.target_compilation.target_frame_materializer_identity_sha256",
        "a digest of the code that computes target values",
    ),
    IgnoredField(
        "build_record.json",
        "manifest.dropped.target_compilation_workers",
        _TARGET_COMPILATION_WORKERS,
    ),
    # The diagnostics' build.target_compilation and the build manifest's
    # gates.target_compilation each hold the same compilation record.
    IgnoredField(
        "*",
        "**.target_compilation.target_compilation_workers",
        _TARGET_COMPILATION_WORKERS,
    ),
    IgnoredField(
        "calibration_diagnostics.json",
        "build.input_run_workers",
        "how many pool workers ran each population-wide input run, their "
        "memory limits and what each pool did, which depend on the machine "
        "and the settings; the inputs the runs wrote are compared",
    ),
    IgnoredField(
        "final_household_weights.json",
        "identity.schema_version",
        "the version of the saved target frame's format; the inputs the "
        "identity names are compared",
    ),
    IgnoredField(
        "final_household_weights.json",
        "identity.materializer_version",
        "the version of the code that computes target values; the inputs the "
        "identity names are compared",
    ),
    IgnoredField("*", "**.target_surface.sha256", _TARGET_SET_DIGEST),
)

#: Keys that are not compared in any JSON file, wherever they are.
IGNORED_KEY_NAMES: tuple[str, ...] = (
    "built_at",
    "created_at",
    "generated_at",
    "git_commit",
    "build_commit",
    "source_build_commit",
    "run_id",
)
IGNORED_KEY_NAMES_REASON = (
    "run metadata: when something ran, at which commit, or under which run ID"
)
#: Key endings that are not compared in any JSON file.
IGNORED_KEY_SUFFIXES: tuple[str, ...] = ("_seconds",)
IGNORED_KEY_SUFFIXES_REASON = "how long a step took"


# --- Tolerance ----------------------------------------------------------------


@dataclass(frozen=True)
class Tolerance:
    """Splits differing numbers into within and outside; ``None`` when unset."""

    absolute: float
    relative: float

    def within(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", over="ignore"):
            return np.abs(after - before) <= self.absolute + self.relative * np.abs(
                before
            )


def _non_negative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from error
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(
            f"a tolerance must be a finite number of at least 0, not {text}"
        )
    return value


# --- Difference records -------------------------------------------------------


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _plain(value: Any) -> Any:
    """A row ID as a JSON value."""

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def _record(
    location: str,
    kind: str,
    *,
    values_compared: int | None = None,
    values_different: int | None = 1,
    rows: Sequence[Any] = (),
    row_label: str | None = None,
    before: Any = None,
    after: Any = None,
) -> dict[str, Any]:
    """A difference that is not in values: structure, presence or attribute."""

    record: dict[str, Any] = {
        "location": location,
        "kind": kind,
        "values_compared": values_compared,
        "values_different": values_different,
        "within_tolerance": None,
        "outside_tolerance": None,
        "largest_absolute_difference": None,
        "largest_relative_difference": None,
        "before_total": None,
        "after_total": None,
        "differing_rows": [_plain(row) for row in rows[:ROWS_LISTED]],
        "row_label": row_label,
    }
    if before is not None or after is not None:
        record["before"] = before
        record["after"] = after
    return record


def _value_record(
    location: str,
    *,
    values_compared: int,
    values_different: int,
    numeric_before: np.ndarray,
    numeric_after: np.ndarray,
    before_total: float | None,
    after_total: float | None,
    rows: Sequence[Any],
    row_label: str | None,
    tolerance: Tolerance | None,
) -> dict[str, Any]:
    """Differing values at one location.

    ``numeric_before`` and ``numeric_after`` hold the differing pairs that
    are numbers; the other differing values (text, Booleans, a number
    against text) count as outside any tolerance.
    """

    record = _record(
        location,
        "values",
        values_compared=values_compared,
        values_different=values_different,
        rows=rows,
        row_label=row_label,
    )
    if numeric_before.size:
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            absolute = np.abs(numeric_after - numeric_before)
            scale = np.abs(numeric_before)
            relative = absolute[scale > 0] / scale[scale > 0]
        finite_absolute = absolute[np.isfinite(absolute)]
        finite_relative = relative[np.isfinite(relative)]
        if finite_absolute.size:
            record["largest_absolute_difference"] = float(finite_absolute.max())
        if finite_relative.size:
            record["largest_relative_difference"] = float(finite_relative.max())
    record["before_total"] = _finite(before_total)
    record["after_total"] = _finite(after_total)
    if tolerance is not None:
        within = int(np.count_nonzero(tolerance.within(numeric_before, numeric_after)))
        record["within_tolerance"] = within
        record["outside_tolerance"] = values_different - within
    return record


# --- Comparing arrays ---------------------------------------------------------


def _object_token(value: Any) -> tuple[Any, ...]:
    """What an element of an object array is, for bit-for-bit comparison."""

    if isinstance(value, np.ndarray):
        return ("array", str(value.dtype), value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return ("scalar", str(value.dtype), value.tobytes())
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", struct.pack("<d", value))
    if isinstance(value, (str, bytes)):
        return (type(value).__name__, value)
    if value is None:
        return ("none",)
    if value is PANDAS_MISSING_VALUE:
        return ("missing",)
    return ("other", type(value).__name__, repr(value))


def _element_bytes(array: np.ndarray) -> np.ndarray:
    """One row of bytes per element of ``array``."""

    flat = np.ascontiguousarray(array).reshape(-1)
    return flat.view(np.uint8).reshape(flat.size, array.dtype.itemsize)


def _compare_arrays(
    location: str,
    before: np.ndarray,
    after: np.ndarray,
    *,
    row_ids: np.ndarray | None,
    row_label: str | None,
    tolerance: Tolerance | None,
) -> dict[str, Any] | None:
    """The difference between two arrays, element by element and bit for bit.

    Rows are positions along the first axis, named by ``row_ids`` (read from
    the before side) when it has one ID per row.
    """

    if before.dtype != after.dtype:
        return _record(
            location, "dtype", before=str(before.dtype), after=str(after.dtype)
        )
    # As stored: a zero-dimensional array and a one-element array differ.
    if before.shape != after.shape:
        return _record(
            location, "shape", before=list(before.shape), after=list(after.shape)
        )
    before = np.atleast_1d(before)
    after = np.atleast_1d(after)
    if before.dtype.hasobject:
        differing = np.fromiter(
            (
                _object_token(before_value) != _object_token(after_value)
                for before_value, after_value in zip(
                    before.reshape(-1), after.reshape(-1), strict=True
                )
            ),
            dtype=bool,
            count=before.size,
        ).reshape(before.shape)
    else:
        differing = np.any(
            _element_bytes(before) != _element_bytes(after), axis=1
        ).reshape(before.shape)
    values_different = int(np.count_nonzero(differing))
    if not values_different:
        return None
    differing_row = differing.reshape(before.shape[0], -1).any(axis=1)
    if row_ids is not None and len(row_ids) == before.shape[0]:
        rows = list(np.asarray(row_ids)[differing_row][:ROWS_LISTED])
        label = row_label or "row"
    else:
        rows = list(np.flatnonzero(differing_row)[:ROWS_LISTED])
        label = "row"
    kind = before.dtype.kind
    numeric = kind in "iuf"
    empty = np.zeros(0)
    return _value_record(
        location,
        values_compared=int(before.size),
        values_different=values_different,
        numeric_before=before[differing].astype(np.float64) if numeric else empty,
        numeric_after=after[differing].astype(np.float64) if numeric else empty,
        before_total=float(np.sum(before, dtype=np.float64))
        if kind in "iufb"
        else None,
        after_total=float(np.sum(after, dtype=np.float64)) if kind in "iufb" else None,
        rows=rows,
        row_label=label,
        tolerance=tolerance,
    )


# --- Path placeholders --------------------------------------------------------


_NAME_CHARACTERS = r"A-Za-z0-9._-"
#: A path to a worktree ``route_a.sh`` made for a commit, for a side whose
#: worktree no side record names. Its folder names hold only letters,
#: digits, dots, underscores and hyphens, so the pattern does not reach back
#: over other text in the same string, such as a folder joined by a colon.
_WORKTREE_PATH = re.compile(
    rf"(?<![{_NAME_CHARACTERS}])/(?:[{_NAME_CHARACTERS}]+/)*"
    rf"microcosm-route-a-[0-9a-f]{{12}}(?![{_NAME_CHARACTERS}])"
)
_WORKTREE_NAME = re.compile(r"microcosm-route-a-[0-9a-f]{12}")
#: A SHA-256 in hexadecimal, as the build writes digests.
_DIGEST = re.compile(r"(?<![0-9A-Fa-f])[0-9a-f]{64}(?![0-9A-Fa-f])")


@dataclass
class Placeholders:
    """Replaces one side's own folders, release ID and file digests in strings.

    ``digests`` maps the SHA-256 of each file in the side's build folder to
    the file's path there: a record of a build file's digest, such as the
    second evaluation's ``report_sha256``, then names the file, which is
    compared itself, rather than bytes that hold the side's release ID.
    """

    replacements: list[tuple[re.Pattern[str], str]] = field(default_factory=list)
    digests: dict[str, str] = field(default_factory=dict)

    @classmethod
    def for_side(
        cls,
        *,
        folders: Iterable[tuple[Path | None, str]],
        release_id: str | None,
        worktree_known: bool,
        file_digests: Mapping[str, str],
    ) -> Placeholders:
        literals: dict[str, str] = {}
        for folder, placeholder in folders:
            if folder is None:
                continue
            for text in (str(folder), str(folder.resolve())):
                # Only absolute paths: a relative one is a word in text.
                if len(text) > 1 and text.startswith("/"):
                    literals.setdefault(text.rstrip("/"), placeholder)
        replacements = [
            (
                re.compile(
                    rf"(?<![{_NAME_CHARACTERS}]){re.escape(text)}(?![{_NAME_CHARACTERS}])"
                ),
                placeholder,
            )
            for text, placeholder in sorted(
                literals.items(), key=lambda item: len(item[0]), reverse=True
            )
        ]
        if not worktree_known:
            replacements.append((_WORKTREE_PATH, "<worktree>"))
        replacements.append((_WORKTREE_NAME, "microcosm-route-a-<commit>"))
        if release_id:
            replacements.append(
                (
                    re.compile(
                        rf"(?<![{_NAME_CHARACTERS}]){re.escape(release_id)}"
                        rf"(?![{_NAME_CHARACTERS}])"
                    ),
                    "<release-id>",
                )
            )
        digests: dict[str, str] = {}
        for relative, digest in sorted(file_digests.items()):
            digests.setdefault(digest, relative)
        return cls(replacements, digests)

    def _digest(self, match: re.Match[str]) -> str:
        relative = self.digests.get(match.group(0))
        return f"<sha256 of {relative}>" if relative else match.group(0)

    def text(self, value: str) -> str:
        if self.digests:
            value = _DIGEST.sub(self._digest, value)
        for pattern, placeholder in self.replacements:
            value = pattern.sub(placeholder, value)
        return value

    def json(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.json(item) for item in value]
        if isinstance(value, dict):
            return {self.text(key): self.json(item) for key, item in value.items()}
        return value


# --- JSON ---------------------------------------------------------------------


_ABSENT = object()


def _field_name(path: Sequence[str | int], *, positions: bool) -> str:
    text = ""
    for part in path:
        if isinstance(part, int):
            text += f"[{part}]" if positions else "[*]"
        else:
            text += f".{part}" if text else part
    return text or "(whole file)"


def _pattern_matches(pattern: Sequence[str], path: Sequence[str | int]) -> bool:
    if not pattern:
        return not path
    head, rest = pattern[0], pattern[1:]
    if head == "**":
        return any(
            _pattern_matches(rest, path[start:]) for start in range(len(path) + 1)
        )
    if not path or (head != "*" and head != path[0]):
        return False
    return _pattern_matches(rest, path[1:])


def ignored_rule(file: str, path: Sequence[str | int]) -> tuple[str, str] | None:
    """The rule name and reason that make a JSON field not compared, if any."""

    name = PurePosixPath(file).name
    for rule in IGNORED_FIELDS:
        if rule.file in ("*", name) and _pattern_matches(rule.path.split("."), path):
            return rule.path, rule.reason
    last = path[-1] if path else None
    if isinstance(last, str):
        if last in IGNORED_KEY_NAMES:
            return f"key {last}", IGNORED_KEY_NAMES_REASON
        for suffix in IGNORED_KEY_SUFFIXES:
            if last.endswith(suffix):
                return f"key ending {suffix}", IGNORED_KEY_SUFFIXES_REASON
    return None


def _json_token(value: Any) -> tuple[Any, ...]:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", struct.pack("<d", value))
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("null",)
    return ("json", json.dumps(value, sort_keys=True))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _listed_value(value: Any) -> Any:
    if value is _ABSENT:
        return "(absent)"
    text = json.dumps(value, sort_keys=True)
    if len(text) <= IGNORED_VALUE_CHARACTERS:
        return value
    return f"({len(text)} characters of JSON)"


def _element_label(element: Any, position: int) -> tuple[Any, str, bool]:
    """A list element's row ID, what it is, and whether it names the row."""

    if isinstance(element, dict):
        for key in ("name", "target_name", "id"):
            value = element.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                return value, key, True
    if isinstance(element, list) and element and isinstance(element[0], str):
        return element[0], "first item", True
    return position, "position", False


@dataclass
class _JsonLocation:
    """What was found at one field pattern of a JSON file."""

    compared: int = 0
    different: int = 0
    numeric_before: list[float] = field(default_factory=list)
    numeric_after: list[float] = field(default_factory=list)
    before_total: float = 0.0
    after_total: float = 0.0
    totals: bool = True
    rows: list[Any] = field(default_factory=list)
    row_label: str | None = None


def _compare_json(
    file: str,
    before: Any,
    after: Any,
    tolerance: Tolerance | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The differences and the ignored differences between two JSON values,
    both already with placeholders for their side's folders."""

    locations: dict[str, _JsonLocation] = {}
    structure: dict[tuple[str, str], dict[str, Any]] = {}
    ignored: list[dict[str, Any]] = []

    def note_structure(
        path: Sequence[str | int], kind: str, row: Any, label: str | None
    ) -> None:
        key = (_field_name(path, positions=False), kind)
        record = structure.get(key)
        if record is None:
            structure[key] = _record(
                key[0], kind, rows=[row] if row is not None else [], row_label=label
            )
            return
        record["values_different"] += 1
        if row is not None and len(record["differing_rows"]) < ROWS_LISTED:
            record["differing_rows"].append(_plain(row))

    def walk(
        path: tuple[str | int, ...],
        before_value: Any,
        after_value: Any,
        row: tuple[Any, str] | None,
    ) -> None:
        rule = ignored_rule(file, path) if path else None
        if rule is not None:
            if (
                before_value is _ABSENT
                or after_value is _ABSENT
                or (
                    json.dumps(before_value, sort_keys=True)
                    != json.dumps(after_value, sort_keys=True)
                )
            ):
                ignored.append(
                    {
                        "file": file,
                        "field": _field_name(path, positions=True),
                        "rule": rule[0],
                        "reason": rule[1],
                        "before": _listed_value(before_value),
                        "after": _listed_value(after_value),
                    }
                )
            return
        row_id, row_label = row if row is not None else (None, None)
        if before_value is _ABSENT or after_value is _ABSENT:
            kind = "only_after" if before_value is _ABSENT else "only_before"
            note_structure(path, kind, row_id, row_label)
            return
        if isinstance(before_value, dict) and isinstance(after_value, dict):
            keys = list(before_value) + [
                key for key in after_value if key not in before_value
            ]
            for key in keys:
                walk(
                    (*path, key),
                    before_value.get(key, _ABSENT),
                    after_value.get(key, _ABSENT),
                    row,
                )
            return
        if isinstance(before_value, list) and isinstance(after_value, list):
            for position in range(max(len(before_value), len(after_value))):
                element_before = (
                    before_value[position] if position < len(before_value) else _ABSENT
                )
                element_after = (
                    after_value[position] if position < len(after_value) else _ABSENT
                )
                named = (
                    element_before if element_before is not _ABSENT else element_after
                )
                label, label_kind, names_row = _element_label(named, position)
                element_row = (
                    row if (row is not None and not names_row) else (label, label_kind)
                )
                walk((*path, position), element_before, element_after, element_row)
            return
        if isinstance(before_value, (dict, list)) or isinstance(
            after_value, (dict, list)
        ):
            note_structure(path, "type", row_id, row_label)
            return
        location = locations.setdefault(
            _field_name(path, positions=False), _JsonLocation()
        )
        location.compared += 1
        if _is_number(before_value) and _is_number(after_value):
            location.before_total += float(before_value)
            location.after_total += float(after_value)
        else:
            location.totals = False
        if _json_token(before_value) == _json_token(after_value):
            return
        location.different += 1
        if _is_number(before_value) and _is_number(after_value):
            location.numeric_before.append(float(before_value))
            location.numeric_after.append(float(after_value))
        if row is not None and len(location.rows) < ROWS_LISTED:
            location.rows.append(row_id)
            location.row_label = location.row_label or row_label

    walk((), before, after, None)
    records = [
        _value_record(
            name,
            values_compared=location.compared,
            values_different=location.different,
            numeric_before=np.asarray(location.numeric_before, dtype=np.float64),
            numeric_after=np.asarray(location.numeric_after, dtype=np.float64),
            before_total=location.before_total if location.totals else None,
            after_total=location.after_total if location.totals else None,
            rows=location.rows,
            row_label=location.row_label,
            tolerance=tolerance,
        )
        for name, location in locations.items()
        if location.different
    ]
    records.extend(structure.values())
    return records, ignored


# --- H5 -----------------------------------------------------------------------


class _PandasMissingValue:
    """Stands for ``pandas.NA`` in an unpickled array, without importing pandas."""

    def __repr__(self) -> str:
        return "<NA>"


PANDAS_MISSING_VALUE = _PandasMissingValue()


class _ArrayUnpickler(pickle.Unpickler):
    """Loads a pickled NumPy array and nothing else.

    PyTables stores a pandas table's text columns as one pickled object
    array, and the frame writer stores a nullable Boolean column with
    missing values as Python Booleans and ``pandas.NA``; this reads them
    without running any other code the file names.
    """

    _MISSING = frozenset({("pandas", "NA"), ("pandas._libs.missing", "NA")})

    _ALLOWED = frozenset(
        {
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "scalar"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
        }
    )

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self._MISSING:
            return PANDAS_MISSING_VALUE
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"not a NumPy array: {module}.{name}")
        return super().find_class(module, name)


def _unpickle_array(data: bytes) -> np.ndarray | None:
    try:
        value = _ArrayUnpickler(io.BytesIO(data)).load()
    except (
        pickle.UnpicklingError,
        EOFError,
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
    ):
        return None
    return value if isinstance(value, np.ndarray) else None


def _text(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    return str(value)


def _attribute_token(node: h5py.HLObject, name: str) -> tuple[Any, ...]:
    try:
        value = node.attrs[name]
    except (OSError, TypeError, ValueError, KeyError):
        try:
            raw = h5py.h5a.open(node.id, name.encode())
            buffer = np.empty(raw.shape, dtype=raw.dtype)
            raw.read(buffer)
        except (OSError, TypeError, ValueError, KeyError) as error:
            return ("unreadable", type(error).__name__)
        return ("raw", str(buffer.dtype), buffer.shape, buffer.tobytes())
    if isinstance(value, h5py.Empty):
        return ("empty", str(value.dtype))
    if isinstance(value, (str, bytes)):
        return (type(value).__name__, value)
    array = np.asarray(value)
    if array.dtype.hasobject:
        return (
            "objects",
            array.shape,
            tuple(_object_token(item) for item in array.reshape(-1)),
        )
    return ("array", str(array.dtype), array.shape, array.tobytes())


def _attribute_kind(token: tuple[Any, ...]) -> str:
    if token[0] == "unreadable":
        return f"unreadable ({token[1]})"
    return f"readable ({token[0]})"


def _attribute_location(path: str, name: str) -> str:
    return f"/@{name}" if path == "/" else f"{path}@{name}"


def _compare_attributes(
    path: str, before: h5py.HLObject, after: h5py.HLObject
) -> list[dict[str, Any]]:
    records = []
    names = list(before.attrs) + [
        name for name in after.attrs if name not in before.attrs
    ]
    for name in names:
        location = _attribute_location(path, name)
        if name not in before.attrs or name not in after.attrs:
            kind = "only_after" if name not in before.attrs else "only_before"
            records.append(_record(location, kind))
            continue
        before_token = _attribute_token(before, name)
        after_token = _attribute_token(after, name)
        if "unreadable" in (before_token[0], after_token[0]):
            # Nothing shows the two are the same. The record names what each
            # side holds (an error's name, or the kind of value), never bytes.
            records.append(
                _record(
                    location,
                    "unreadable",
                    before=_attribute_kind(before_token),
                    after=_attribute_kind(after_token),
                )
            )
        elif before_token != after_token:
            records.append(_record(location, "attribute"))
    return records


def _h5_nodes(handle: h5py.File) -> dict[str, h5py.HLObject]:
    nodes: dict[str, h5py.HLObject] = {"/": handle}

    def visit(name: str, node: h5py.HLObject) -> None:
        nodes[f"/{name}"] = node

    handle.visititems(visit)
    return nodes


def _is_fixed_frame(node: h5py.HLObject | None) -> bool:
    """Whether ``node`` is a pandas table in PyTables' fixed format, which
    stores its columns in blocks of the same type."""

    return (
        isinstance(node, h5py.Group)
        and _text(node.attrs.get("pandas_type", b"")) == "frame"
        and "nblocks" in node.attrs
    )


_FIXED_FRAME_BLOCK = re.compile(r"^block\d+_(items|values)$")
_COLUMN_INDEX = re.compile(
    r"^(?P<group>.*)/_i_(?P<table>[^/]+)/(?P<column>[^/]+)(/.*)?$"
)


def _index_column(path: str) -> str | None:
    """The column a PyTables column index under ``path`` belongs to."""

    match = _COLUMN_INDEX.match(path)
    if match is None:
        return None
    table = "" if match["table"] == "table" else f"/{match['table']}"
    return f"{match['group'] or '/'}{table}:{match['column']}"


def _fixed_frame_columns(group: h5py.Group) -> dict[str, np.ndarray]:
    """A fixed-format pandas table's columns, by name, in stored order."""

    columns: dict[str, np.ndarray] = {}
    for block in range(int(group.attrs["nblocks"])):
        items = [_text(item) for item in group[f"block{block}_items"][()]]
        stored = group[f"block{block}_values"]
        data = b""
        if stored.dtype.hasobject:
            # Pickled: a block of Python objects, or a pandas text column.
            data = b"".join(
                np.asarray(element).tobytes() for element in stored[()].reshape(-1)
            )
            values = _unpickle_array(data)
        else:
            values = stored[()]
        if values is not None and values.ndim == 1 and len(items) == 1:
            # A column of a pandas extension type is a block of its own,
            # stored with one dimension.
            values = values.reshape(-1, 1)
        if (
            values is not None
            and values.ndim == 2
            and _text(stored.attrs.get("transposed", 0)) in ("0", "False")
        ):
            values = values.T
        if values is None or values.ndim != 2 or values.shape[1] != len(items):
            # Not a block this tool reads: compare its stored bytes.
            values = np.empty((1, len(items)), dtype=object)
            values[:] = data or np.asarray(stored[()]).tobytes()
        for position, item in enumerate(items):
            columns[item] = values[:, position]
    return columns


def _row_ids(
    columns: Mapping[str, np.ndarray], table: str
) -> tuple[np.ndarray | None, str | None]:
    name = f"{table}_id"
    if name in columns:
        return columns[name], name
    return None, None


def _compare_columns(
    base: str,
    table: str,
    before: Mapping[str, np.ndarray],
    after: Mapping[str, np.ndarray],
    tolerance: Tolerance | None,
) -> list[dict[str, Any]]:
    records = []
    row_ids, row_label = _row_ids(before, table)
    names = list(before) + [name for name in after if name not in before]
    for name in names:
        location = f"{base}:{name}"
        if name not in before or name not in after:
            kind = "only_after" if name not in before else "only_before"
            records.append(_record(location, kind))
            continue
        record = _compare_arrays(
            location,
            before[name],
            after[name],
            row_ids=row_ids,
            row_label=row_label,
            tolerance=tolerance,
        )
        if record is not None:
            records.append(record)
    return records


def _read_dataset(dataset: h5py.Dataset) -> np.ndarray | None:
    if dataset.shape is None:
        return None
    return np.asarray(dataset[()])


def _compare_dataset(
    path: str,
    before: h5py.Dataset,
    after: h5py.Dataset,
    tolerance: Tolerance | None,
) -> list[dict[str, Any]]:
    before_data = _read_dataset(before)
    after_data = _read_dataset(after)
    if before_data is None or after_data is None:
        if (before_data is None) != (after_data is None) or before.dtype != after.dtype:
            return [
                _record(path, "shape", before=str(before.shape), after=str(after.shape))
            ]
        return []
    if before_data.dtype.names and after_data.dtype.names:
        parent, _, name = path.rpartition("/")
        base = (parent or "/") if name == "table" else path
        table = base.rstrip("/").rpartition("/")[2]
        if before_data.shape != after_data.shape:
            return [
                _record(
                    base,
                    "shape",
                    before=list(before_data.shape),
                    after=list(after_data.shape),
                )
            ]
        return _compare_columns(
            base,
            table,
            {name: before_data[name] for name in before_data.dtype.names},
            {name: after_data[name] for name in after_data.dtype.names},
            tolerance,
        )
    record = _compare_arrays(
        path, before_data, after_data, row_ids=None, row_label=None, tolerance=tolerance
    )
    return [record] if record is not None else []


def _compare_h5(
    before_path: Path, after_path: Path, tolerance: Tolerance | None
) -> list[dict[str, Any]]:
    with (
        h5py.File(before_path, "r") as before_file,
        h5py.File(after_path, "r") as after_file,
    ):
        before_nodes = _h5_nodes(before_file)
        after_nodes = _h5_nodes(after_file)
        records: list[dict[str, Any]] = []
        index_changes: dict[str, list[str]] = {}
        one_sided: list[str] = []
        paths = list(before_nodes) + [
            path for path in after_nodes if path not in before_nodes
        ]
        for path in sorted(paths):
            if any(path.startswith(f"{parent}/") for parent in one_sided):
                continue
            before_node = before_nodes.get(path)
            after_node = after_nodes.get(path)
            found: list[dict[str, Any]] = []
            if before_node is None or after_node is None:
                one_sided.append(path)
                found.append(
                    _record(
                        path, "only_after" if before_node is None else "only_before"
                    )
                )
            else:
                found.extend(_compare_attributes(path, before_node, after_node))
                parent, _, name = path.rpartition("/")
                in_fixed_frame = (
                    _FIXED_FRAME_BLOCK.match(name)
                    and _is_fixed_frame(before_nodes.get(parent or "/"))
                    and _is_fixed_frame(after_nodes.get(parent or "/"))
                )
                if isinstance(before_node, h5py.Dataset) != isinstance(
                    after_node, h5py.Dataset
                ):
                    found.append(_record(path, "node_type"))
                elif isinstance(before_node, h5py.Dataset):
                    if not in_fixed_frame:
                        found.extend(
                            _compare_dataset(path, before_node, after_node, tolerance)
                        )
                elif _is_fixed_frame(before_node) and _is_fixed_frame(after_node):
                    table = path.rpartition("/")[2]
                    found.extend(
                        _compare_columns(
                            path,
                            table,
                            _fixed_frame_columns(before_node),
                            _fixed_frame_columns(after_node),
                            tolerance,
                        )
                    )
            column = _index_column(path)
            if column is None:
                records.extend(found)
            elif found:
                index_changes.setdefault(column, []).append(path)
        reported = {record["location"] for record in records}
        for column, nodes in index_changes.items():
            if column not in reported:
                records.append(
                    _record(
                        column,
                        "index",
                        values_different=len(nodes),
                        rows=nodes,
                        row_label="index node",
                    )
                )
        return records


# --- Arrays in .npy and .npz files --------------------------------------------


def _id_array(
    arrays: Mapping[str, np.ndarray], length: int
) -> tuple[np.ndarray | None, str | None]:
    for name in sorted(arrays):
        if (
            name.endswith("_id")
            and arrays[name].ndim == 1
            and len(arrays[name]) == length
        ):
            return arrays[name], name
    return None, None


def _read_npy(handle: BinaryIO) -> np.ndarray:
    """One ``.npy`` array; an object array is unpickled as an array only."""

    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
    else:
        raise ValueError(f"unsupported .npy format version {version}")
    if not dtype.hasobject:
        handle.seek(0)
        return np.lib.format.read_array(handle, allow_pickle=False)
    array = _ArrayUnpickler(handle).load()
    if not isinstance(array, np.ndarray) or array.shape != tuple(shape):
        raise ValueError("an object array's pickle is not the array its header names")
    return array


def _load_npy(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        return _read_npy(handle)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            name = member[: -len(".npy")] if member.endswith(".npy") else member
            arrays[name] = _read_npy(io.BytesIO(archive.read(member)))
    return arrays


def _compare_npy(
    relative: str, before_path: Path, after_path: Path, tolerance: Tolerance | None
) -> list[dict[str, Any]]:
    before = _load_npy(before_path)
    after = _load_npy(after_path)
    row_ids, row_label = None, None
    sibling = NPY_ROW_ID_FILES.get(Path(relative).name)
    if sibling is not None and (before_path.parent / sibling[0]).is_file():
        row_ids = _load_npy(before_path.parent / sibling[0])
        row_label = sibling[1]
    record = _compare_arrays(
        Path(relative).stem,
        before,
        after,
        row_ids=row_ids,
        row_label=row_label,
        tolerance=tolerance,
    )
    return [record] if record is not None else []


def _compare_npz(
    before_path: Path, after_path: Path, tolerance: Tolerance | None
) -> list[dict[str, Any]]:
    before = _load_npz(before_path)
    after = _load_npz(after_path)
    target_names = before.get(NPZ_TARGET_NAMES)
    records = []
    for name in list(before) + [name for name in after if name not in before]:
        if name not in before or name not in after:
            records.append(
                _record(name, "only_after" if name not in before else "only_before")
            )
            continue
        array = np.atleast_1d(before[name])
        if (
            name in NPZ_TARGET_ARRAYS
            and target_names is not None
            and target_names.ndim == 1
            and len(target_names) == array.shape[0]
        ):
            row_ids, row_label = target_names, "target_name"
        else:
            row_ids, row_label = _id_array(before, array.shape[0])
        record = _compare_arrays(
            name,
            before[name],
            after[name],
            row_ids=row_ids,
            row_label=row_label,
            tolerance=tolerance,
        )
        if record is not None:
            records.append(record)
    return records


# --- Other files --------------------------------------------------------------


def _compare_other(
    relative: str,
    before_path: Path,
    after_path: Path,
    before_placeholders: Placeholders,
    after_placeholders: Placeholders,
) -> list[dict[str, Any]]:
    before_bytes = before_path.read_bytes()
    after_bytes = after_path.read_bytes()
    try:
        before_text = before_placeholders.text(before_bytes.decode("utf-8"))
        after_text = after_placeholders.text(after_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        return [_record(relative, "bytes")]
    if before_text == after_text:
        return []
    before_lines = before_text.splitlines()
    after_lines = after_text.splitlines()
    total = max(len(before_lines), len(after_lines))
    differing = [
        number + 1
        for number in range(total)
        if number >= len(before_lines)
        or number >= len(after_lines)
        or before_lines[number] != after_lines[number]
    ]
    return [
        _record(
            relative,
            "lines",
            values_compared=total,
            values_different=len(differing) or 1,
            rows=differing,
            row_label="line",
        )
    ]


# --- Files --------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files(build_dir: Path) -> dict[str, Path]:
    return {
        path.relative_to(build_dir).as_posix(): path
        for path in sorted(build_dir.rglob("*"))
        if path.is_file()
    }


def _compare_file(
    relative: str,
    before_path: Path,
    after_path: Path,
    before: Side,
    after: Side,
    tolerance: Tolerance | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    before_digest = before.file_digests.get(relative) or _sha256(before_path)
    after_digest = after.file_digests.get(relative) or _sha256(after_path)
    if before_digest == after_digest:
        return [], []
    suffix = before_path.suffix.lower()
    try:
        if suffix == ".json":
            return _compare_json(
                relative,
                before.placeholders.json(json.loads(before_path.read_text())),
                after.placeholders.json(json.loads(after_path.read_text())),
                tolerance,
            )
        if suffix in H5_SUFFIXES:
            return _compare_h5(before_path, after_path, tolerance), []
        if suffix == ".npy":
            return _compare_npy(relative, before_path, after_path, tolerance), []
        if suffix == ".npz":
            return _compare_npz(before_path, after_path, tolerance), []
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        zipfile.BadZipFile,
        pickle.UnpicklingError,
    ) as error:
        return [
            _record(
                relative,
                "unreadable",
                before=type(error).__name__,
                after=str(error)[:200],
            )
        ], []
    return (
        _compare_other(
            relative, before_path, after_path, before.placeholders, after.placeholders
        ),
        [],
    )


# --- The two sides ------------------------------------------------------------


@dataclass
class Side:
    """One finished sample run, as its records describe it."""

    label: str
    root: Path
    sampled: dict[str, Any]
    build_dir: Path
    build_record: dict[str, Any]
    side_record: dict[str, Any] | None
    placeholders: Placeholders
    #: Each file in the build folder, by its path there: its SHA-256.
    file_digests: dict[str, str]

    @property
    def commit(self) -> str | None:
        if self.side_record and self.side_record.get("commit"):
            return str(self.side_record["commit"])
        value = self.sampled.get("build_commit")
        return str(value) if value else None

    @property
    def calibration_runtime(self) -> dict[str, Any] | None:
        manifest = self.build_record.get("manifest")
        runtime = (
            manifest.get("calibration_runtime") if isinstance(manifest, dict) else None
        )
        return runtime if isinstance(runtime, dict) else None

    @property
    def host(self) -> dict[str, Any] | None:
        if self.side_record is None:
            return None
        host = self.side_record.get("host")
        return host if isinstance(host, dict) else None

    def summary(self) -> dict[str, Any]:
        runtime = self.calibration_runtime or {}
        return {
            "root": str(self.root),
            "commit": self.commit,
            "build_dir": str(self.build_dir),
            "release_id": self.sampled.get("release_id"),
            "sample_sha256": self.sampled.get("sample_sha256"),
            "threads": self.side_record.get("threads") if self.side_record else None,
            "calibration_threads": {
                "torch_num_threads": runtime.get("torch_num_threads"),
                "omp_num_threads": runtime.get("omp_num_threads"),
            },
            "host": self.host,
            "side_record": self.side_record is not None,
            "release_checks_failed": bool(self.sampled.get("release_gates_failed")),
        }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_side(label: str, root: Path) -> tuple[Side | None, list[str]]:
    """A side's records, or why it cannot be compared."""

    # A relative root such as ``before`` would otherwise become a word that
    # is replaced in every string.
    root = root.resolve()
    sampled_path = root / SAMPLED_RECORD_FILENAME
    if not sampled_path.is_file():
        return None, [
            f"the {label} side has no {SAMPLED_RECORD_FILENAME} in {root}: it is "
            "not the RUN_ROOT of a finished `route_a.sh --sample` run"
        ]
    try:
        sampled = _read_json(sampled_path)
    except (OSError, ValueError) as error:
        return None, [
            f"the {label} side's {SAMPLED_RECORD_FILENAME} cannot be read: {error}"
        ]
    build_dir_text = sampled.get("build_dir") if isinstance(sampled, dict) else None
    if not build_dir_text:
        return None, [
            f"the {label} side's {SAMPLED_RECORD_FILENAME} names no build_dir"
        ]
    build_dir = Path(str(build_dir_text))
    record_path = build_dir / BUILD_RECORD_FILENAME
    if not record_path.is_file():
        return None, [
            f"the {label} side's build folder {build_dir} has no "
            f"{BUILD_RECORD_FILENAME}: its build did not finish"
        ]
    try:
        build_record = _read_json(record_path)
    except (OSError, ValueError) as error:
        return None, [
            f"the {label} side's {BUILD_RECORD_FILENAME} cannot be read: {error}"
        ]
    side_record = None
    side_path = root / SIDE_RECORD_FILENAME
    if side_path.is_file():
        try:
            side_record = _read_json(side_path)
        except (OSError, ValueError) as error:
            return None, [
                f"the {label} side's {SIDE_RECORD_FILENAME} cannot be read: {error}"
            ]
        if (
            not isinstance(side_record, dict)
            or side_record.get("kind") != SIDE_RECORD_KIND
        ):
            return None, [
                f"the {label} side's {SIDE_RECORD_FILENAME} is not a "
                f"{SIDE_RECORD_KIND} record"
            ]
    run_dir = (
        build_dir.parent.parent if build_dir.parent.name == "release-out" else None
    )
    sample_h5 = sampled.get("sample_h5")
    worktree = side_record.get("worktree") if side_record else None
    file_digests = {
        relative: _sha256(path) for relative, path in _files(build_dir).items()
    }
    placeholders = Placeholders.for_side(
        folders=(
            (Path(str(sample_h5)).parent if sample_h5 else None, "<sample-dir>"),
            (build_dir, "<build>"),
            (run_dir, "<run>"),
            (root, "<side>"),
            (Path(str(worktree)) if worktree else None, "<worktree>"),
        ),
        release_id=sampled.get("release_id"),
        worktree_known=bool(worktree),
        file_digests=file_digests,
    )
    side = Side(
        label=label,
        root=root,
        sampled=sampled,
        build_dir=build_dir,
        build_record=build_record if isinstance(build_record, dict) else {},
        side_record=side_record,
        placeholders=placeholders,
        file_digests=file_digests,
    )
    return side, []


def check_sides(before: Side, after: Side) -> tuple[list[str], list[str]]:
    """The refusals and warnings for comparing two sides."""

    refusals: list[str] = []
    warnings: list[str] = []
    before_sample = before.sampled.get("sample_sha256")
    after_sample = after.sampled.get("sample_sha256")
    if not before_sample or before_sample != after_sample:
        refusals.append(
            "the two runs read different samples (sample SHA-256 before "
            f"{before_sample}, after {after_sample}); run the after side on the "
            "before side's sample"
        )
    for side in (before, after):
        runtime = side.calibration_runtime
        if runtime is None or runtime.get("torch_num_threads") is None:
            refusals.append(
                f"the {side.label} side's build record does not record its "
                "calibration's thread counts (manifest.calibration_runtime), so "
                "the two runs cannot be shown to use the same thread settings"
            )
    before_runtime = before.calibration_runtime or {}
    after_runtime = after.calibration_runtime or {}
    for name in ("torch_num_threads", "omp_num_threads"):
        if (
            before_runtime.get("torch_num_threads") is not None
            and after_runtime.get("torch_num_threads") is not None
            and before_runtime.get(name) != after_runtime.get(name)
        ):
            refusals.append(
                f"the two builds' calibrations ran with different thread counts: "
                f"{name} before {before_runtime.get(name)}, after {after_runtime.get(name)}"
            )
    if before.side_record is not None and after.side_record is not None:
        if before.side_record.get("threads") != after.side_record.get("threads"):
            refusals.append(
                "the two runs were given different thread counts: before "
                f"{before.side_record.get('threads')}, after "
                f"{after.side_record.get('threads')}"
            )
        before_host = before.host or {}
        after_host = after.host or {}
        for key, name in (
            ("operating_system", "operating systems"),
            ("architecture", "CPU architectures"),
        ):
            if before_host.get(key) != after_host.get(key):
                refusals.append(
                    f"the two runs ran on different {name}: before "
                    f"{before_host.get(key)}, after {after_host.get(key)}"
                )
        if before_host.get("cpu_model") != after_host.get("cpu_model"):
            warnings.append(
                "the two runs ran on different CPU models (before "
                f"{before_host.get('cpu_model')}, after {after_host.get('cpu_model')}); "
                "numerical libraries can choose other code for another CPU model, "
                "which can change floating-point results"
            )
    for side in (before, after):
        if side.side_record is None:
            warnings.append(
                f"the {side.label} side has no {SIDE_RECORD_FILENAME} (a run "
                "tools/run_us_before_after.py did not start): its operating "
                "system, CPU architecture and CPU model are unknown, and its "
                "thread counts are read from its build record only"
            )
        if side.sampled.get("release_gates_failed"):
            warnings.append(
                f"the {side.label} side's build failed its release checks "
                "(route_a.sh exited 3); its build record lists the failures, and "
                "its files are compared all the same"
            )
    return refusals, warnings


# --- The report ---------------------------------------------------------------


def compare(
    before_root: Path, after_root: Path, tolerance: Tolerance | None
) -> dict[str, Any]:
    """The comparison report for two sides' run folders."""

    before, before_refusals = read_side("before", before_root)
    after, after_refusals = read_side("after", after_root)
    refusals = before_refusals + after_refusals
    warnings: list[str] = []
    if before is not None and after is not None:
        refusals, warnings = check_sides(before, after)
    files: dict[str, Any] = {}
    ignored: list[dict[str, Any]] = []
    if not refusals and before is not None and after is not None:
        before_files = _files(before.build_dir)
        after_files = _files(after.build_dir)
        names = sorted(set(before_files) | set(after_files))
        for relative in names:
            if relative not in after_files or relative not in before_files:
                files[relative] = {
                    "status": "only_after"
                    if relative not in before_files
                    else "only_before",
                    "differences": [],
                }
                continue
            differences, ignored_here = _compare_file(
                relative,
                before_files[relative],
                after_files[relative],
                before,
                after,
                tolerance,
            )
            ignored.extend(ignored_here)
            files[relative] = {
                "status": "different" if differences else "identical",
                "differences": differences,
            }
    if refusals:
        exit_code, verdict = EXIT_REFUSED, "refused"
    elif any(entry["status"] != "identical" for entry in files.values()):
        exit_code, verdict = EXIT_DIFFERENT, "different"
    else:
        exit_code, verdict = EXIT_IDENTICAL, "identical"
    records = [record for entry in files.values() for record in entry["differences"]]
    value_records = [record for record in records if record["kind"] == "values"]
    return {
        "kind": REPORT_KIND,
        "schema_version": 1,
        "verdict": verdict,
        "exit_code": exit_code,
        "refusals": refusals,
        "warnings": warnings,
        "before": before.summary()
        if before
        else {"root": str(before_root), "commit": None},
        "after": after.summary()
        if after
        else {"root": str(after_root), "commit": None},
        "tolerance": {
            "absolute": tolerance.absolute if tolerance else None,
            "relative": tolerance.relative if tolerance else None,
        },
        "files": files,
        "ignored_differences": ignored,
        "summary": {
            "files_compared": len(files),
            "files_different": sum(
                entry["status"] != "identical" for entry in files.values()
            ),
            "differences": len(records),
            "values_different": sum(
                record["values_different"] for record in value_records
            ),
            "values_within_tolerance": (
                sum(record["within_tolerance"] for record in value_records)
                if tolerance
                else None
            ),
            "ignored_fields_different": len(ignored),
        },
    }


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def _difference_line(record: dict[str, Any]) -> str:
    location = f"`{record['location']}`"
    if record["kind"] != "values":
        extra = ""
        if "before" in record:
            extra = f" (before {record['before']}, after {record['after']})"
        rows = ""
        if record["differing_rows"]:
            rows = f"; {record['row_label']}: " + ", ".join(
                str(row) for row in record["differing_rows"]
            )
        return f"  - {location}: {record['kind'].replace('_', ' ')}{extra}{rows}"
    parts = [
        f"{record['values_different']} of {record['values_compared']} values differ"
    ]
    if record["largest_absolute_difference"] is not None:
        parts.append(
            "largest absolute difference "
            f"{_number(record['largest_absolute_difference'])}"
        )
    if record["largest_relative_difference"] is not None:
        parts.append(
            "largest relative difference "
            f"{_number(record['largest_relative_difference'])}"
        )
    if record["before_total"] is not None or record["after_total"] is not None:
        parts.append(
            f"totals {_number(record['before_total'])} before, "
            f"{_number(record['after_total'])} after"
        )
    if record["within_tolerance"] is not None:
        parts.append(
            f"{record['within_tolerance']} within the tolerance, "
            f"{record['outside_tolerance']} outside"
        )
    if record["differing_rows"]:
        parts.append(
            f"{record['row_label']}: "
            + ", ".join(str(row) for row in record["differing_rows"])
        )
    return f"  - {location}: " + "; ".join(parts)


def summary_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Before-and-after comparison: {report['verdict']}", ""]
    for label in ("before", "after"):
        side = report[label]
        lines.append(
            f"- {label.capitalize()}: commit {side.get('commit')}, build "
            f"{side.get('release_id')}, folder {side.get('root')}"
        )
    tolerance = report["tolerance"]
    lines.append(
        "- Tolerance: none"
        if tolerance["absolute"] is None
        else f"- Tolerance: absolute {tolerance['absolute']}, relative "
        f"{tolerance['relative']} (it splits each differing count and never "
        "changes the exit code)"
    )
    lines.append(f"- Exit code: {report['exit_code']}")
    if report["refusals"]:
        lines += ["", "## Refused", ""]
        lines += [f"- {refusal}" for refusal in report["refusals"]]
    if report["warnings"]:
        lines += ["", "## Warnings", ""]
        lines += [f"- {warning}" for warning in report["warnings"]]
    if report["files"]:
        lines += ["", "## Files", ""]
        for relative, entry in report["files"].items():
            lines.append(f"- `{relative}`: {entry['status'].replace('_', ' ')}")
            lines += [_difference_line(record) for record in entry["differences"]]
    if report["ignored_differences"]:
        lines += ["", "## Ignored fields that differed", ""]
        for entry in report["ignored_differences"]:
            lines.append(
                f"- `{entry['file']}` `{entry['field']}` (rule `{entry['rule']}`): "
                f"{entry['reason']}"
            )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILENAME).write_text(json.dumps(report, indent=1) + "\n")
    (out / SUMMARY_FILENAME).write_text(summary_markdown(report))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the builds two `route_a.sh --sample` runs left on the same "
            "sample. Exit 0 when identical, 1 when any value differs, 2 when no "
            "comparison is possible."
        )
    )
    parser.add_argument("before", type=Path, help="the before run's RUN_ROOT folder")
    parser.add_argument("after", type=Path, help="the after run's RUN_ROOT folder")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=f"folder for {REPORT_FILENAME} and {SUMMARY_FILENAME}",
    )
    parser.add_argument(
        "--absolute-tolerance",
        type=_non_negative_float,
        default=None,
        help="for diagnosis: count differing numbers within this absolute difference",
    )
    parser.add_argument(
        "--relative-tolerance",
        type=_non_negative_float,
        default=None,
        help=(
            "for diagnosis: count differing numbers within this difference "
            "relative to the before value"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    tolerance = None
    if (
        arguments.absolute_tolerance is not None
        or arguments.relative_tolerance is not None
    ):
        tolerance = Tolerance(
            absolute=arguments.absolute_tolerance or 0.0,
            relative=arguments.relative_tolerance or 0.0,
        )
    try:
        # An earlier report would read as this comparison's if this one
        # fails, so it is deleted first.
        for name in (REPORT_FILENAME, SUMMARY_FILENAME):
            (arguments.out / name).unlink(missing_ok=True)
        report = compare(arguments.before, arguments.after, tolerance)
        write_report(report, arguments.out)
    except Exception as error:  # noqa: BLE001 - exit 1 is kept for differences
        print(
            f"no comparison possible: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    print(
        f"{report['verdict']}: {arguments.out / SUMMARY_FILENAME} "
        f"(exit {report['exit_code']})"
    )
    return int(report["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
