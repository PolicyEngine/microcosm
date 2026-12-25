#!/usr/bin/env python3
"""Run the US release's post-export stages on a household subsample of an export.

``tools/build_us_fiscal_refresh_release.py`` runs its post-export stages only
after a full build: Route A's attempt on build 310842b98 ran 49,304 s before
its reform-coverage smoke failed on four stale probe definitions (#1046), and
nothing after the smoke had ever run on a Route A export. This tool runs those
stages on a subsample written by ``tools/sample_us_export_households.py`` (or
on any written US release H5) through the release tool's own functions,
consumers, writers and file names:

1. ``stored_inputs``: the #1031 stored-input gate (``_stored_input_gate_failures``)
   on the loaded frame. The release's written-H5 premise compares the
   pre-write export frame with the written bytes, so it is recorded as not
   reproducible rather than run against itself.
2. ``qrf_tail_concentration``: the QRF tail concentration measure and the
   comparison with its list of reviewed exclusions
   (``_qrf_tail_concentration_gate``, ``_qrf_tail_gate_lines``), which the
   release runs on the export frame just before the write. The release reads
   the receipts that the committed list (``us/qrf_tail_reviewed_exclusions.json``)
   holds for its base dataset; the probe grades the reference build's recorded
   exclusions, or the flat ``column -> reason`` file ``--qrf-tail-register``
   names, with the same thresholds.

The stored-input check runs through its binding (``_national_gate_value``),
with the thresholds the release measures with.
3. ``take_up_participation``: ``us_take_up_participation_diagnostics`` and the
   stale count-calibrated check ``_main`` raises on.
4. ``reform_coverage_smoke``: the release's smoke consumer on the
   household-batched scorer, from the plan the engine-free dry run records:
   with the reform passes in the shared worker pool and the baseline passes
   in this process (``_PooledPostExportScorer``), as the command scores by
   default, or every pass in this process
   (``_HouseholdBatchedPostExportScorer``, with
   ``MICROCOSM_POST_EXPORT_WORKERS=serial``).
5. ``reform_validation``: ``_reform_validation_consumer``. With the build's
   ``calibration_diagnostics.json`` its in-sample JCT rows come from the fit,
   as in the release; without it they are simulated (one extra reform pass
   each, recorded).
6. ``demographics``: the age distribution and the geography coverage.
7. ``source_coverage``: ``us_source_coverage_diagnostics`` for the build's
   target surface (the reference release manifest's, unless
   ``--target-surface`` says otherwise).

The engine stages run in ``_main``'s order (smoke, validation, demographics on
one scorer, then source coverage). As in certification, the scorer registers
every engine stage's recorded baseline plan, so one shared baseline pass, run
when the first stage opens, serves them all; with the release tool's
``_PostExportPooling`` (``ExportProbe(post_export_pooling=...)``) the baseline
passes run in this process and the stages' recorded reform passes in the
shared worker pool, as certification scores them. The command does so by default, with certification's worker
settings, unless ``MICROCOSM_POST_EXPORT_WORKERS=serial``, and the report
records the probe's resource plan with the workers it chose
(``ExportProbe(resource_plan=...)``, tracker task 1.8 · 4). The frame-based stages (1-3) run first,
while the loaded frame is held, instead of after the scorer as in ``_main``:
they read only the frame, so the order changes no verdict. Unlike the
release, a stage that raises is recorded with its traceback and the next
stage still runs, so one probe names every failure the build would have
reached one at a time; each verdict's ``release_consequence`` says what the
release would do. The batch size gives at least three batches, so the
multi-batch path (and its population-aggregate refusals) runs. The report's
``not_reproduced`` block lists the release steps that need build state the
export does not carry.

**Which verdicts transfer to full scale.** A subsample is a stratified
sample with a take-all stratum and ratio-estimator weights (see the
sampler's docstring). Every verdict carries an ``authority``:

- ``authoritative``: the verdict does not depend on the population's size (a
  stage that raised, a stored column name, a baseline plan), it was settled on
  the source export itself, or it is a smoke probe whose effect clears or
  misses its floor by at least ``--se-multiplier`` design-based standard
  errors, with a variance estimate that rests on at least
  ``--min-effective-households`` effective households.
- ``informational``: scale-dependent. A smoke probe whose variance estimate
  rests on too few effective households or whose effect is within ``k``
  standard errors of its floor, the QRF tail on the subsample (its top-k and
  minimum-carrier rules count records), unweighted record counts
  (demographics' ``n_under_50`` and ``n_under_100``, a state with no sampled
  record), a take-up column constant on the subsample, and every weighted
  estimate (validation budget effects, age bands, take-up shares).

The smoke's standard errors come from the gate's own arrays: each probe's
baseline and reform values are captured through the ``simulate`` seam and
summed per household with the engine's own row weights (policyengine-core
stores weights as float32 and uprates them to later periods, so the mapping
of rows to households is checked against one weight factor per key, not
equality). The per-household effects must add up to the gate's effect, or
no standard error is reported. They feed the linearized variance of the
sampler's estimator: zero for a certainty household, and
``N_h^2 (1 - n_h / N_h) / n_h * S^2(w (y - R_h))`` per stratum for the drawn
ones (the ratio estimator's Taylor linearization; exact when weights are equal
within a stratum). A weighted total a few records dominate is usually
underestimated by a sample that missed them, with a standard error that is
too small for the same reason; the sampler therefore keeps the dominant
households of every probe's input mass with certainty, and the probe grants
authority only to a variance estimate that at least
``--min-effective-households`` households effectively carry
(``(sum q)^2 / sum q^2`` over their variance terms).

``--reference-release-dir`` (a full-size build's release directory: the
builder's ``releases/<release>/`` since microcosm#1570, or an older build's
``releases/<build id>/``) adds each
smoke probe's full-scale effect and z-score, a row-by-row validation
comparison, the build's target surface, its QRF register and its in-sample
fit, and two fidelity checks: the probe's baseline plans and reform pass
counts must equal the build manifest's, and the source export's QRF tail
result must equal the release's ``qrf_tail_concentration.json``. With
``--source-export`` (the receipt's source by default) the tool settles the
engine-free scale-dependent verdicts exactly on the source: QRF tail,
take-up diagnostics and geography record counts, read column by column.

Every stage records wall time, CPU time and peak resident memory (sampled
every 0.5 s with psutil, else the process peak); every batch-outer scoring
pass is one line of ``passes.jsonl``, naming the process that ran it. With
pooled scoring the baseline passes run in this process, before the pool
starts, and are written as in the serial path; after a failed merged pass,
though, every registered stage's own pass runs then (the held-out reports'
too, which the probe never opens), all under the first stage. A reform pass
is one pass a pool worker ran, with the worker's process ID, its wall and CPU
time, and the worker's memory footprint and peak resident memory. Each stage
records the CPU time of the worker passes whose results reached it
(``worker_cpu_seconds``), and the report's ``post_export_scoring.execution``
holds the pool's settings and report (worker starts, failed attempts, peak
worker memory) and each baseline pass run here. A worker's line is written
when the pass's results reach this process, so a pass whose results never do
(the stage stopped, or the scorer closed first) has none, and the remaining
passes of a stage that stopped early are written, and counted, under the stage
that passes over them. A unit that fails on every attempt fails the stage that
asks for it, and the pool goes on with the other units in fresh workers; if
no worker can start, each later stage that needs the pool records that it
could not run as the probe's own failure, not the release's.

Usage::

    .venv/bin/python tools/probe_us_post_export.py \\
        --export <subsample dir>/populace_us_2024.h5 --out <dir> \\
        [--sample-receipt <subsample dir>/sample_receipt.json] \\
        [--reference-release-dir <build out>/releases/<release>]

writes ``<dir>/probe_report.json``, ``<dir>/passes.jsonl`` and each stage's
artifact under the release tool's file name (``reform_coverage_smoke.json``,
``reform_validation.json``, ``demographics.json``, ``us_source_coverage.json``,
``us_take_up_participation.json``, ``qrf_tail_concentration.json``). None of
them certifies anything.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import linecache
import math
import os
import platform
import stat
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# ---------------------------------------------------------------------------
# What this run is made of, read before the heavy imports below
# ---------------------------------------------------------------------------

#: The repository paths whose state a receipt or report records: the tools and
#: the editable microcosm packages they import.
WATCHED_PATHS = ("tools", "packages")
#: Reads of a file that keeps changing while it is read, before it is
#: recorded as unstable.
_STABLE_READ_ATTEMPTS = 3
#: Opening a path never blocks (a FIFO put there after the lstat) and never
#: follows a link put there; what was opened is checked before it is read.
_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
#: What a directory that is not the top of a git repository is recorded as.
_PLAIN_DIRECTORY = ("040000", "", "directory, not read")


def _nested_repository(path: Path) -> tuple[str, str]:
    """What the directory ``path`` holds, as ``(kind, detail)``:

    - ``("repository", commit)`` at the top of a git repository with a
      commit checked out (a submodule, or a clone left under a watched path);
    - ``("directory", "")`` with no ``.git`` entry (so also a submodule that
      is not checked out);
    - ``("unidentified", why)`` with a ``.git`` entry git does not resolve to
      a commit checked out at ``path``: a broken or unborn repository, a
      ``.git`` below the top of one, or a lookup that failed.

    Git's output is parsed as bytes, so no path is decoded or resolved.
    """
    try:
        os.lstat(path / ".git")
    except FileNotFoundError:
        return ("directory", "")
    except OSError as error:
        return ("unidentified", f"errno {error.errno}")
    try:
        run = subprocess.run(
            [
                "git",
                "--no-optional-locks",
                "-C",
                str(path),
                "rev-parse",
                "--show-prefix",
                "--verify",
                "HEAD",
            ],
            capture_output=True,
        )
    except OSError as error:
        return ("unidentified", f"errno {error.errno}")
    if run.returncode:
        return ("unidentified", f"git exit {run.returncode}")
    prefix, _, head = run.stdout.partition(b"\n")
    if prefix:
        return ("unidentified", "not the top of its repository")
    try:
        return ("repository", head.strip().decode("ascii"))
    except UnicodeDecodeError:
        return ("unidentified", "HEAD not ascii")


def _spelled(root: Path, path: bytes, listings: dict) -> bytes | None:
    """``path`` as the directory entries on disk spell it, or ``None`` when
    a directory above it exists but cannot be listed.

    On a case-insensitive file system ``tools/A.py`` opens the entry
    ``tools/a.py``, and git may list either spelling, by what HEAD and the
    index hold. Naming what is there makes a case-only rename a difference
    whatever git lists or has staged. A component with no entry of its exact
    spelling takes the entry it opens (the same device and inode; one equal
    ignoring case first, then in byte order). An absent path is returned as
    given. Names that differ only in Unicode normalization are different
    names here, as they are on disk. A directory whose permissions let known
    names be opened but not the directory be read (execute without read)
    leaves the spelling unknown, so ``None``: the caller records the path as
    unreadable, never as HEAD's. ``listings`` caches each directory's entries
    for one state.
    """
    spelled: list[bytes] = []
    parent = os.fsencode(root)
    for part in path.split(b"/"):
        if parent not in listings:
            try:
                listings[parent] = frozenset(os.listdir(parent))
            except (FileNotFoundError, NotADirectoryError):
                listings[parent] = None  # nothing is below it
            except OSError:
                listings[parent] = False  # there, but it cannot be listed
        names = listings[parent]
        if names is False:
            return None
        if names is not None and part not in names:
            try:
                target = os.lstat(os.path.join(parent, part))
            except OSError:
                return path  # nothing there by any spelling
            folded = os.fsdecode(part).casefold()
            for name in sorted(
                names, key=lambda name: (os.fsdecode(name).casefold() != folded, name)
            ):
                try:
                    info = os.lstat(os.path.join(parent, name))
                except OSError:
                    continue
                if (info.st_dev, info.st_ino) == (target.st_dev, target.st_ino):
                    part = name
                    break
        spelled.append(part)
        parent = os.path.join(parent, part)
    return b"/".join(spelled)


def _worktree_entry(path: Path, object_format: str) -> tuple[str, str, str] | None:
    """A working-tree path's git mode, git object id and content (the sha256
    of a file's bytes or a link's target), or ``None`` if nothing is there.

    - A file is read in chunks, so a large one does not raise the process's
      peak memory. If its inode, device, size, mode or modification time
      changes while it is read (an edit, or a replacement by rename), it is
      read again; after :data:`_STABLE_READ_ATTEMPTS` reads it is recorded as
      ``unstable``, which never matches HEAD. A change within one timestamp
      tick that keeps the inode and the size is not detected.
    - A path replaced after its lstat (by a FIFO, a socket, a device or a
      link) is never read as a file: it is opened without blocking or
      following a link, the opened descriptor's type is checked before any
      read, and the path is read again as what it now is.
    - A directory is recorded as a repository (mode ``160000``, the commit
      checked out, as a submodule is compared with HEAD), a plain directory
      or an unidentified repository (:func:`_nested_repository`); its files
      are not read.
    - A FIFO, socket or device is recorded by its type and never read.
    - A path that cannot be read is recorded by its errno, size and
      modification time, never as matching HEAD; its bytes are not covered.
    """

    def signature(info) -> tuple:
        return (info.st_ino, info.st_dev, info.st_size, info.st_mode, info.st_mtime_ns)

    for _ in range(_STABLE_READ_ATTEMPTS):
        try:
            before = path.lstat()
        except FileNotFoundError:
            return None
        except OSError as error:
            return ("unreadable", "", f"errno {error.errno}")
        if stat.S_ISDIR(before.st_mode):
            kind, detail = _nested_repository(path)
            if kind == "repository":
                return ("160000", detail, f"repository at {detail}")
            if kind == "directory":
                return _PLAIN_DIRECTORY
            return ("040000", "", f"repository unidentified: {detail}")
        if not (stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode)):
            return ("special", "", f"file type {stat.S_IFMT(before.st_mode):o}")
        blob = hashlib.new(object_format)
        plain = hashlib.sha256()
        try:
            if stat.S_ISLNK(before.st_mode):
                mode, target = "120000", os.fsencode(os.readlink(path))
                blob.update(b"blob %d\0" % len(target) + target)
                plain.update(target)
                opened = finished = before
                complete = True
            else:
                mode = "100755" if before.st_mode & stat.S_IXUSR else "100644"
                with open(os.open(path, _READ_FLAGS), "rb") as handle:
                    opened = os.fstat(handle.fileno())
                    if not stat.S_ISREG(opened.st_mode):
                        continue  # replaced since the lstat: read what is there
                    blob.update(b"blob %d\0" % opened.st_size)
                    size = 0
                    while chunk := handle.read(1 << 20):
                        size += len(chunk)
                        blob.update(chunk)
                        plain.update(chunk)
                    finished = os.fstat(handle.fileno())
                complete = size == opened.st_size
            after = path.lstat()
        except FileNotFoundError:
            continue  # removed while read: the next attempt sees what is there
        except OSError as error:
            try:
                replaced = signature(path.lstat()) != signature(before)
            except OSError:
                replaced = True
            if replaced:
                continue  # replaced while read (a link put there refuses the open)
            return (
                "unreadable",
                "",
                f"errno {error.errno} size {before.st_size} mtime {before.st_mtime_ns}",
            )
        if (
            complete
            and len({signature(i) for i in (before, opened, finished, after)}) == 1
        ):
            return (mode, blob.hexdigest(), plain.hexdigest())
    return ("unstable", "", "changed while read")


def _git_state(root: Path | None = None) -> tuple[str | None, bool | None, str | None]:
    """The repository's state under :data:`WATCHED_PATHS`: HEAD; whether the
    working tree there differs from HEAD's tree; and a sha256 of the
    differences, ``None`` when there are none. ``(None, None, None)``
    outside a git checkout or without git.

    Every path in HEAD's tree, every index entry and every untracked,
    unignored file git lists under those paths (regular files and links; git
    lists no FIFO, socket or device it cannot track) is named as the
    directory entries spell it (:func:`_spelled`) and compared with HEAD by
    content: its mode and git object id, computed from the working tree here
    (:func:`_worktree_entry`), never taken from the index's cached stat
    data. So staging, a same-bytes rewrite, the assume-unchanged bit,
    ``core.filemode`` and ``core.ignorecase`` change nothing, a case-only
    rename is a difference, and a file staged while this runs is still seen:
    one ``ls-files`` call lists the index and the untracked files together.
    A path below a directory that cannot be listed is recorded as
    unreadable, as its spelling cannot be checked (the digest then also
    depends on which names git lists there). A skip-worktree entry missing
    from the working tree (a sparse checkout) counts as unchanged, as git
    counts it. A submodule counts as unchanged
    when its directory is at the commit HEAD records or is not checked out
    (no ``.git``), and as a difference when it is missing, replaced by a
    file, at another commit or unidentified, as git counts it.

    HEAD is resolved once and every read uses it. Only plumbing runs
    (``rev-parse``, ``ls-tree``, ``ls-files``), none of which writes the
    index, so these reads never hold the lock a concurrent ``git add``
    needs. No diff text is hashed, so the user's git configuration cannot
    change the digest. Every watched file is read: on this repository
    (1,651 files, 111 MB on 2026-10-10) a read took 0.2 to 3 s.
    """
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)

    def git(*args: str) -> list[bytes]:
        out = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            capture_output=True,
            check=True,
        ).stdout
        return [item for item in out.split(b"\0") if item]

    try:
        head = git("rev-parse", "--verify", "-z", "HEAD")[0].strip().decode("ascii")
        object_format = (
            git("rev-parse", "--show-object-format")[0].strip().decode("ascii")
        )
        committed: dict[bytes, tuple[str, str]] = {}
        for entry in git("ls-tree", "-r", "-z", head, "--", *WATCHED_PATHS):
            meta, _, path = entry.partition(b"\t")
            mode, _kind, oid = meta.split(b" ")
            committed[path] = (mode.decode("ascii"), oid.decode("ascii"))
        listed: set[bytes] = set()
        skip_worktree: set[bytes] = set()
        for entry in git(
            "ls-files",
            "-z",
            "-t",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            *WATCHED_PATHS,
        ):
            tag, path = entry[:1], entry[2:]
            listed.add(path)
            if tag == b"S":
                skip_worktree.add(path)
    except (
        OSError,
        subprocess.CalledProcessError,
        IndexError,
        UnicodeDecodeError,
        ValueError,
    ):
        return None, None, None
    # What is there, by the spelling on disk: a committed path whose entry is
    # spelled otherwise is absent by its own spelling.
    worktree: dict[bytes, tuple[str, str, str] | None] = {}
    listings: dict = {}
    for path in set(committed) | listed:
        spelled = _spelled(root, path, listings)
        if spelled is None:
            worktree[path] = ("unreadable", "", "in a directory that cannot be listed")
        elif spelled not in worktree:
            worktree[spelled] = _worktree_entry(
                root / os.fsdecode(spelled), object_format
            )
    digest = hashlib.sha256()
    differences = 0
    for path in sorted(set(committed) | set(worktree)):
        expected = committed.get(path)
        entry = worktree.get(path)
        if entry is None:
            if expected is None or path in skip_worktree:
                continue  # staged then deleted, or outside a sparse checkout
            record = b"deleted"
        elif expected is not None and (
            expected == entry[:2]
            or (expected[0] == "160000" and entry == _PLAIN_DIRECTORY)
        ):
            continue  # HEAD's bytes and mode; a submodule not checked out
        else:
            record = f"{entry[0]} {entry[2]}".encode()
        differences += 1
        digest.update(path + b"\0" + record + b"\0")
    if not differences:
        return head, False, None
    return head, True, digest.hexdigest()


def _installed_distributions() -> dict[str, object]:
    """The installed distributions' names and versions: a count and a sha256
    of the sorted ``name==version`` lines. It is an inventory, so equal
    digests mean the same names and versions, not the same installed bytes.
    A distribution whose metadata cannot be read is listed by its location
    (or ``unknown location``) and error type and counted under
    ``unreadable``. Lines are encoded with ``surrogatepass``, so a name or
    location that is not valid UTF-8 (a surrogate-escaped path) is hashed,
    one-to-one, not raised. No ``Exception`` escapes."""
    import importlib.metadata as metadata

    try:
        distributions = list(metadata.distributions())
    except Exception as error:  # the inventory must never stop a run
        try:
            why = f"{type(error).__name__}: {error}"
        except Exception:
            why = type(error).__name__
        return {"count": None, "sha256": None, "unreadable": None, "error": why}
    lines: set[str] = set()
    unreadable = 0
    for dist in distributions:
        try:
            lines.add(f"{str(dist.metadata['Name'] or '').lower()}=={dist.version}")
        except Exception as error:  # one bad record costs only itself
            unreadable += 1
            try:
                where = str(getattr(dist, "_path", None))
            except Exception:
                where = "unknown location"
            lines.add(f"!unreadable {where}: {type(error).__name__}")
    ordered = sorted(lines)
    return {
        "count": len(ordered),
        "sha256": hashlib.sha256(
            "\n".join(ordered).encode("utf-8", "surrogatepass")
        ).hexdigest(),
        "unreadable": unreadable,
    }


def _pin_traceback_source(paths, source: bytes) -> None:
    """Make tracebacks through ``paths`` quote ``source``, the bytes that
    ran: linecache keeps an entry with no modification time as it is."""
    text = importlib.util.decode_source(source)
    lines = text.splitlines(True)
    for path in {str(path) for path in paths}:
        linecache.cache[path] = (len(text), None, lines, path)


# This file's bytes and the repository state, read before the heavy imports
# below. The bytes are the ones a loader that read this file once handed over
# (the probe's _load_tool), or else this file read now, milliseconds after
# Python read it to compile what runs; tracebacks from this file quote them.
# The packages imported later come from whatever the tree holds then:
# _tool_source_record compares.
_SOURCE_AT_LOAD = globals().pop("__loaded_source__", None)
if _SOURCE_AT_LOAD is None:
    _SOURCE_AT_LOAD = Path(__file__).read_bytes()
_pin_traceback_source((__file__, sys._getframe(0).f_code.co_filename), _SOURCE_AT_LOAD)
_STATE_AT_LOAD = _git_state()
_TOOL_SOURCE: dict[str, object] = {
    "commit": _STATE_AT_LOAD[0],
    "dirty": _STATE_AT_LOAD[1],
    "changes_sha256": _STATE_AT_LOAD[2],
    "sha256": hashlib.sha256(_SOURCE_AT_LOAD).hexdigest(),
    "installed_distributions": _installed_distributions(),
}


import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

#: Bump with any change to the report layout or the authority rules. 3 added
#: the probe's resource plan (``resource_plan``, tracker task 1.8 · 4).
PROBE_REPORT_SCHEMA_VERSION = 3
REPORT_FILENAME = "probe_report.json"
PASSES_FILENAME = "passes.jsonl"
#: Route A's ``--maximum-microsim-batch-size``; the per-batch cost then
#: matches the build's.
DEFAULT_BATCH_SIZE = 2_000
MINIMUM_BATCHES = 3
DEFAULT_SE_MULTIPLIER = 4.0
#: Effective households the variance estimate must rest on for its standard
#: error to confer authority (see ``classify_probe``).
DEFAULT_MIN_EFFECTIVE_HOUSEHOLDS = 30.0
#: Tolerance of the per-household effect decomposition check, relative to
#: ``sum |w r| + sum |w b|`` (the same arrays summed in another order).
DECOMPOSITION_RTOL = 1e-9
#: Residuals this small relative to the stratum's largest ``w * y`` are
#: rounding, not variation.
VARIANCE_RESIDUAL_RTOL = 1e-12
#: Largest relative spread of the engine's row weights around one factor of
#: the household weights: float32 storage and a float32 uprating step each
#: round by at most 2^-24 (6e-8).
ROW_WEIGHT_SCALE_RTOL = 1e-6
STAGES = (
    "stored_inputs",
    "qrf_tail_concentration",
    "take_up_participation",
    "reform_coverage_smoke",
    "reform_validation",
    "demographics",
    "source_coverage",
)
#: Release steps after (or around) the export write the probe cannot run
#: standalone, and why; recorded in every report.
NOT_REPRODUCED = (
    {
        "step": "written-H5 stored-input premise (#1031)",
        "why": "compares the pre-write export frame's modeled stored tables with "
        "the written bytes; the probe has only the written bytes",
    },
    {
        "step": "calibration NPZ (_write_npz)",
        "why": "needs the calibration result and target registry",
    },
    {
        "step": "us_medicaid_take_up.json, us_snap_state_take_up.json, "
        "us_ssi_take_up.json",
        "why": "computed by pre-export stages from target specs, seeds and "
        "priors; the export does not carry their inputs",
    },
    {
        "step": "source coverage fiscal_target_sources, CD vintage crosswalk, "
        "fiscal-target exclusion receipt",
        "why": "need the compiled target specs and build metadata",
    },
    {
        "step": "release and build manifests (_build_manifests), publisher preflight",
        "why": "bind the build's gate evidence, calibration and artifacts",
    },
    {
        "step": "--audit-export-targets",
        "why": "needs the calibration result and target specs (and was off in "
        "the published Route A build)",
    },
)
AUTHORITATIVE = "authoritative"
INFORMATIONAL = "informational"

_TOOLS = Path(__file__).resolve().parent


def _load_tool(module_name: str, filename: str):
    """Import a sibling tool by path (``tools/`` is not a package).

    The module is registered in ``sys.modules`` before it executes, as
    ``dataclasses`` resolves string annotations through it; an already
    imported module of that name is reused.
    """
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _TOOLS / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    # Read the file once and execute those bytes, so the report's hash is of
    # the code that ran (the loader would read the file again). Tracebacks
    # quote the same bytes: linecache keeps an entry with no mtime as is. A
    # tool that records its own bytes (the sampler) takes these from
    # ``__loaded_source__`` instead of reading its file again.
    path = str(_TOOLS / filename)
    source = (_TOOLS / filename).read_bytes()
    module.__loaded_sha256__ = hashlib.sha256(source).hexdigest()
    module.__loaded_source__ = source
    _pin_traceback_source((path,), source)
    sys.modules[module_name] = module
    try:
        exec(  # the loader's exec_module, minus its second read of the file
            compile(source, path, "exec", dont_inherit=True), module.__dict__
        )
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def load_sampler():
    return _load_tool("sample_us_export_households", "sample_us_export_households.py")


def load_builder():
    return _load_tool(
        "build_us_fiscal_refresh_release", "build_us_fiscal_refresh_release.py"
    )


# ---------------------------------------------------------------------------
# Batch size
# ---------------------------------------------------------------------------


def choose_batch_size(
    n_households: int,
    requested: int | None = None,
    *,
    minimum_batches: int = MINIMUM_BATCHES,
) -> int:
    """The largest batch size up to ``requested`` giving ``minimum_batches``.

    ``household_batches.household_position_batches`` cuts ``n`` households into
    ``ceil(n / size)`` batches, which is at least ``m`` exactly when
    ``size < n / (m - 1)``; the largest such size is ``ceil(n / (m - 1)) - 1``
    (``n`` itself when ``m`` is 1). ``ceil(n / m)`` is not enough: four
    households in batches of two make two batches.
    """
    n_households = int(n_households)
    minimum_batches = int(minimum_batches)
    if minimum_batches < 1:
        raise ValueError(f"minimum_batches must be positive; got {minimum_batches}.")
    if n_households < minimum_batches:
        raise ValueError(
            f"{n_households} household(s) cannot fill {minimum_batches} batches; "
            "the probe needs the multi-batch scoring path."
        )
    if requested is not None and int(requested) < 1:
        raise ValueError(f"batch size must be positive; got {requested!r}.")
    if minimum_batches == 1:
        ceiling = n_households
    else:
        ceiling = -(-n_households // (minimum_batches - 1)) - 1
    return ceiling if requested is None else min(int(requested), ceiling)


def batch_count(n_households: int, batch_size: int) -> int:
    return math.ceil(int(n_households) / int(batch_size))


# ---------------------------------------------------------------------------
# The sample design, rebuilt from the subsample and its receipt
# ---------------------------------------------------------------------------


class SampleDesign:
    """What the variance formula needs, one entry per sampled household.

    Rebuilt from the subsample itself (household ids, adjusted weights, the
    stratum columns the receipt used) and the receipt (certainty ids and each
    stratum's eligible and drawn counts and weight factor). ``verify`` checks
    the rebuilt design against the receipt's counts and weight totals.
    """

    def __init__(
        self,
        *,
        household_ids: np.ndarray,
        labels: np.ndarray,
        certainty: np.ndarray,
        adjusted_weights: np.ndarray,
        source_weights: np.ndarray,
        strata: Mapping[str, Mapping[str, object]],
        fraction: float | None,
    ) -> None:
        self.household_ids = np.asarray(household_ids, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=object)
        self.certainty = np.asarray(certainty, dtype=bool)
        self.adjusted_weights = np.asarray(adjusted_weights, dtype=np.float64)
        self.source_weights = np.asarray(source_weights, dtype=np.float64)
        self.strata = {str(key): dict(value) for key, value in strata.items()}
        self.fraction = fraction
        n = len(self.household_ids)
        for name in ("labels", "certainty", "adjusted_weights", "source_weights"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"SampleDesign.{name} is not aligned to its ids.")
        if len(np.unique(self.household_ids)) != n:
            raise ValueError("SampleDesign household ids must be unique.")
        self._position = pd.Series(np.arange(n), index=self.household_ids)

    @property
    def is_census(self) -> bool:
        """True when nothing was sampled (a full export: zero design variance)."""
        return not self.strata or all(
            int(record["drawn_noncertainty_households"])
            == int(record["eligible_noncertainty_households"])
            for record in self.strata.values()
        )

    def aligned(self, values: pd.Series) -> np.ndarray:
        """``values`` (indexed by household id) in design order; absent = 0."""
        series = pd.Series(values, dtype=np.float64)
        unknown = series.index.difference(self._position.index)
        if len(unknown):
            raise ValueError(
                f"{len(unknown)} household id(s) are not in the sample design."
            )
        return series.reindex(self.household_ids).fillna(0.0).to_numpy()

    def total(self, values: pd.Series) -> float:
        """The estimator ``sum_h W_h y_h`` over the sample (adjusted weights)."""
        return float(np.dot(self.adjusted_weights, self.aligned(values)))

    def variance_terms(self, values: pd.Series) -> np.ndarray | None:
        """Per-household terms of :meth:`variance` (``None``: not estimable)."""
        return stratified_variance_terms(
            self.aligned(values),
            source_weights=self.source_weights,
            labels=self.labels,
            certainty=self.certainty,
            strata=self.strata,
        )

    def variance(self, values: pd.Series) -> float:
        """Linearized design variance of :meth:`total` (``nan``: not estimable)."""
        terms = self.variance_terms(values)
        return math.nan if terms is None else float(terms.sum())

    def verify(self) -> list[str]:
        """Disagreements between the rebuilt design and the receipt."""
        problems: list[str] = []
        present = set(self.labels.tolist())
        unknown = sorted(present - set(self.strata))
        if unknown:
            problems.append(f"sampled households in unreceipted strata {unknown}")
        for label, record in self.strata.items():
            in_stratum = self.labels == label
            drawn = int((in_stratum & ~self.certainty).sum())
            certain = int((in_stratum & self.certainty).sum())
            if drawn != int(record["drawn_noncertainty_households"]):
                problems.append(
                    f"stratum {label!r}: {drawn} drawn households in the "
                    f"subsample, {record['drawn_noncertainty_households']} "
                    "in the receipt"
                )
            if certain != int(record["certainty_households"]):
                problems.append(
                    f"stratum {label!r}: {certain} certainty households in the "
                    f"subsample, {record['certainty_households']} in the receipt"
                )
            realized = float(self.adjusted_weights[in_stratum].sum())
            source = float(record["source_weight_total"])
            if not math.isclose(realized, source, rel_tol=1e-9, abs_tol=0.0):
                problems.append(
                    f"stratum {label!r}: subsample weight total {realized!r} "
                    f"differs from the receipt's source total {source!r}"
                )
        return problems


def stratified_variance_terms(
    values: np.ndarray,
    *,
    source_weights: np.ndarray,
    labels: np.ndarray,
    certainty: np.ndarray,
    strata: Mapping[str, Mapping[str, object]],
) -> np.ndarray | None:
    """Each sampled household's share of the linearized variance of the
    sampler's estimator of ``sum w_h y_h``; ``None`` if it is not estimable.

    The estimator is ``sum_certainty w y + sum_h X_h * R_h`` with ``X_h`` the
    stratum's eligible non-certainty weight mass and ``R_h`` the drawn
    households' weighted mean of ``y`` (the sampler's ratio adjustment). A
    certainty household contributes no variance. Stratum ``h`` (``n`` of ``N``
    eligible households drawn without replacement) contributes
    ``N^2 (1 - n/N) / n * S^2(e)``, ``e = w (y - R_h)`` over its drawn
    households: the ratio estimator's first-order Taylor linearization. The
    residuals of a stratum sum to 0, so ``S^2(e) = sum e_i^2 / (n - 1)`` and
    household ``i`` contributes ``N^2 (1 - n/N) / (n (n - 1)) * e_i^2``.
    Not estimable when a stratum drew one household of several.
    """
    values = np.asarray(values, dtype=np.float64)
    source_weights = np.asarray(source_weights, dtype=np.float64)
    labels = np.asarray(labels, dtype=object)
    certainty = np.asarray(certainty, dtype=bool)
    terms = np.zeros(len(values), dtype=np.float64)
    for label, record in strata.items():
        drawn = (labels == label) & ~certainty
        n = int(drawn.sum())
        eligible = int(record["eligible_noncertainty_households"])
        if n == 0 or n >= eligible:
            continue
        if n < 2:
            return None
        weights = source_weights[drawn]
        y = values[drawn]
        mass = float(weights.sum())
        if mass <= 0.0:
            # The sampler draws a weightless stratum only when all of it
            # weighs 0 (it refuses a zero-mass draw from a weighted stratum):
            # the stratum adds exactly 0 to every total.
            continue
        ratio = float(np.dot(weights, y)) / mass
        residual = weights * (y - ratio)
        residual = residual - residual.mean()  # 0 up to rounding
        # A y that is constant over the stratum has residuals of exactly 0;
        # floating point leaves them at rounding level (ratio = c (1 +- eps)),
        # which would pass for a tiny variance spread over many households.
        scale = float(np.abs(weights * y).max())
        residual[np.abs(residual) <= VARIANCE_RESIDUAL_RTOL * scale] = 0.0
        terms[drawn] = eligible**2 * (1.0 - n / eligible) / (n * (n - 1)) * residual**2
    return terms


def stratified_ratio_variance(
    values: np.ndarray,
    *,
    source_weights: np.ndarray,
    labels: np.ndarray,
    certainty: np.ndarray,
    strata: Mapping[str, Mapping[str, object]],
) -> float:
    """The linearized design variance (see :func:`stratified_variance_terms`);
    ``nan`` when it is not estimable."""
    terms = stratified_variance_terms(
        values,
        source_weights=source_weights,
        labels=labels,
        certainty=certainty,
        strata=strata,
    )
    return math.nan if terms is None else float(terms.sum())


def effective_variance_households(terms: np.ndarray | None) -> float:
    """How many households the variance estimate effectively rests on:
    ``(sum q)^2 / sum q^2`` over the per-household variance terms ``q``.

    A variance estimated mostly from one or two drawn households (a heavy
    tail, or an effect only a handful of sampled households carry) is itself
    so noisy that its standard error bounds nothing, however small it came
    out. 0 when the estimate is 0 or not estimable.
    """
    if terms is None:
        return 0.0
    total = float(terms.sum())
    squares = float(np.square(terms).sum())
    return 0.0 if total <= 0.0 or squares <= 0.0 else total * total / squares


def design_from_sample(
    household: pd.DataFrame,
    person: pd.DataFrame,
    adjusted_weights: np.ndarray,
    receipt: Mapping[str, Any] | None,
    *,
    sampler,
) -> SampleDesign:
    """Rebuild the design of a subsample (or a census, with no receipt)."""
    household_ids = household["household_id"].to_numpy()
    adjusted = np.asarray(adjusted_weights, dtype=np.float64)
    if receipt is None:
        return SampleDesign(
            household_ids=household_ids,
            labels=np.full(len(household_ids), "all", dtype=object),
            certainty=np.ones(len(household_ids), dtype=bool),
            adjusted_weights=adjusted,
            source_weights=adjusted,
            strata={},
            fraction=None,
        )
    design = receipt["design"]
    used = list(design["strata_columns"]["used"])
    labels, _ = sampler.household_stratum_labels(household, person, used)
    certain_ids = np.asarray(receipt["certainty"]["household_ids"], dtype=np.int64)
    certainty = np.isin(household_ids, certain_ids)
    strata = receipt["strata"]
    # A label the receipt does not know gets no factor (nan), and verify()
    # reports it as an unreceipted stratum instead of the load failing here.
    factors = np.asarray(
        [
            1.0
            if is_certain
            else float(
                strata.get(str(label), {}).get("noncertainty_weight_factor", math.nan)
            )
            for label, is_certain in zip(labels, certainty, strict=True)
        ],
        dtype=np.float64,
    )
    return SampleDesign(
        household_ids=household_ids,
        labels=labels,
        certainty=certainty,
        adjusted_weights=adjusted,
        source_weights=adjusted / factors,
        strata=strata,
        fraction=float(design["fraction"]),
    )


# ---------------------------------------------------------------------------
# Capturing the smoke's arrays through the simulate seam
# ---------------------------------------------------------------------------


class SimulateRecorder:
    """Wraps a consumer's ``simulate`` seam and keeps every scored result.

    ``baseline`` holds the baseline simulation's results by
    ``(variable, period, map_to)``; ``reforms`` holds one such mapping per
    ``simulate(reform)`` call, in call order. The smoke gate builds one reform
    per probe, in probe order, so ``reforms[i]`` is probe ``i``'s.
    """

    def __init__(self, simulate: Callable[[Any], Any]) -> None:
        self._simulate = simulate
        self.baseline: dict[tuple[str, int, str | None], Any] = {}
        self.reforms: list[dict[tuple[str, int, str | None], Any]] = []

    def __call__(self, reform):
        simulation = self._simulate(reform)
        if reform is None:
            store = self.baseline
        else:
            store = {}
            self.reforms.append(store)
        return _RecordingSimulation(simulation, store)


class _RecordingSimulation:
    def __init__(self, simulation, store) -> None:
        self._simulation = simulation
        self._store = store

    def calculate(self, variable, period=None, map_to=None):
        if map_to is None:
            result = self._simulation.calculate(variable, period)
        else:
            result = self._simulation.calculate(variable, period, map_to=map_to)
        self._store[(str(variable), int(str(period)), map_to)] = result
        return result


def _as_float(values) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype == bool:
        return array.astype(np.float64)
    return np.asarray(pd.to_numeric(pd.Series(array), errors="coerce"), np.float64)


class HouseholdRowMap:
    """Household id of every engine row, per entity, over the scorer's batches.

    The scorer concatenates each batch engine's values in batch order; within
    a batch the engine keeps the dataset's table order, which is the batch
    frame's. ``households(entity)`` is that household id per row, and
    ``weights(entity)`` the batch frame's household weight of each row's
    household (float64, at the dataset's period).
    """

    def __init__(self, batch_frames: Sequence[Any], *, sampler) -> None:
        # The sequence itself, not a tuple of its items: the scorer's batches
        # are files, read one at a time as they are indexed, so the map holds
        # one batch frame at a time, as certification's scorer does.
        self._batches = batch_frames
        self._sampler = sampler
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._row_counts: dict[str, int] = {}

    def _build(self, entity: str) -> tuple[np.ndarray, np.ndarray]:
        if entity not in self._cache:
            households: list[np.ndarray] = []
            weights: list[np.ndarray] = []
            for batch in self._batches:
                person = batch.table("person")
                ids = (
                    None
                    if entity == "person"
                    else batch.table(entity)[f"{entity}_id"].to_numpy()
                )
                rows = np.asarray(
                    self._sampler.household_of_rows(entity, person, ids), np.int64
                )
                household_weight = pd.Series(
                    np.asarray(batch.weights_for("household").values, np.float64),
                    index=batch.table("household")["household_id"].to_numpy(),
                )
                households.append(rows)
                weights.append(household_weight.reindex(rows).to_numpy())
            self._cache[entity] = (np.concatenate(households), np.concatenate(weights))
        return self._cache[entity]

    def households(self, entity: str) -> np.ndarray:
        return self._build(entity)[0]

    def weights(self, entity: str) -> np.ndarray:
        return self._build(entity)[1]

    def n_rows(self, entity: str) -> int:
        # Each batch is read from its file, so count once per entity.
        if entity not in self._row_counts:
            self._row_counts[entity] = int(
                sum(batch.n(entity) for batch in self._batches)
            )
        return self._row_counts[entity]


def row_weight_scale(engine_weights, household_weights) -> float | None:
    """The one positive factor taking household weights to the engine's row
    weights, or ``None`` if no single factor does.

    policyengine-core stores ``household_weight`` as float32 and projects it to
    every row of every entity (``Microsimulation.get_weights``); at a period
    after the dataset's it uprates the weight by the population ratio
    (``household_weight``'s ``uprating``: 1.0165 from 2024 to 2026). So the
    engine's row weights equal the household weights up to one per-period
    factor and float32 rounding (relative 2^-24 per step). A row whose
    household weighs 0 must weigh 0.
    """
    engine = np.asarray(engine_weights, dtype=np.float64)
    household = np.asarray(household_weights, dtype=np.float64)
    if engine.shape != household.shape or not np.isfinite(engine).all():
        return None
    zero = household == 0.0
    if np.any(engine[zero] != 0.0):
        return None
    if zero.all():
        return 1.0
    ratios = engine[~zero] / household[~zero]
    scale = float(np.median(ratios))
    if not (math.isfinite(scale) and scale > 0.0):
        return None
    if float(np.max(np.abs(ratios / scale - 1.0))) > ROW_WEIGHT_SCALE_RTOL:
        return None
    return scale


class HouseholdEffects:
    """One probe's weighted effect per household and how it was mapped.

    ``weighted[h]`` is ``sum over household h's rows of w_row * (reform -
    baseline)`` with the engine's own row weights, so ``weighted.sum()`` is
    the gate's ``reform_total - baseline_total`` up to summation order. Every
    row of household ``h`` weighs ``weight_scale * W_h`` (up to float32
    rounding), so the design's estimator of that total is ``sum_h W_h y_h``
    with ``y_h = weight_scale * unweighted[h]`` (:meth:`per_household`).
    Dividing ``weighted[h]`` by ``W_h`` instead would carry the engine's
    float32 rounding (about 1e-7, different for every household) into
    ``y_h``: a variance of that noise alone, spread over every household.
    """

    def __init__(
        self,
        weighted: pd.Series,
        *,
        unweighted: pd.Series,
        entity: str,
        weight_scale: float,
        magnitude: float,
    ) -> None:
        self.weighted = weighted
        #: ``sum over household h's rows of (reform - baseline)``.
        self.unweighted = unweighted
        self.entity = entity
        self.weight_scale = weight_scale
        #: ``sum |w r| + sum |w b|``: the scale of the summation-order error.
        self.magnitude = magnitude

    def per_household(self) -> pd.Series:
        """``y_h``: each household's effect per unit of its household weight."""
        return self.unweighted * self.weight_scale


def household_effects(
    baseline,
    reform,
    *,
    entity: str | None,
    row_map: HouseholdRowMap,
    entities: Iterable[str],
) -> tuple[HouseholdEffects | None, str | None, str]:
    """One probe's per-household weighted effects, or why they are refused.

    Returns ``(effects, entity, reason)``. The measure's rows are mapped to
    households through the scorer's batch frames: the measure's entity (from
    the engine's variable metadata, or else every entity whose row count
    matches) must have one weight factor per row against its household's
    weight (:func:`row_weight_scale`), and an inferred entity must be
    unambiguous. A missing value counts as 0, as ``MicroSeries.sum`` skips it.
    """
    base_weights = np.asarray(getattr(baseline, "weights", None), dtype=np.float64)
    reform_weights = np.asarray(getattr(reform, "weights", None), dtype=np.float64)
    if base_weights.shape != reform_weights.shape or not np.array_equal(
        base_weights, reform_weights
    ):
        return None, entity, "baseline and reform rows carry different weights"
    n = len(base_weights)
    candidates = [entity] if entity is not None else list(entities)
    matches: list[tuple[str, float]] = []
    for candidate in candidates:
        if row_map.n_rows(candidate) != n:
            continue
        scale = row_weight_scale(base_weights, row_map.weights(candidate))
        if scale is not None:
            matches.append((candidate, scale))
    if not matches:
        return (
            None,
            entity,
            "no entity's batch-frame households reproduce the engine's row "
            "weights up to one factor",
        )
    households = row_map.households(matches[0][0])
    if any(
        not np.array_equal(row_map.households(other), households)
        for other, _ in matches[1:]
    ):
        return None, entity, f"row entity is ambiguous among {[m for m, _ in matches]}"
    base_values = np.nan_to_num(_as_float(baseline), nan=0.0)
    reform_values = np.nan_to_num(_as_float(reform), nan=0.0)
    base = base_values * base_weights
    reformed = reform_values * base_weights
    weighted = pd.Series(reformed - base).groupby(households).sum()
    unweighted = pd.Series(reform_values - base_values).groupby(households).sum()
    effects = HouseholdEffects(
        weighted,
        unweighted=unweighted,
        entity=matches[0][0],
        weight_scale=matches[0][1],
        magnitude=float(np.abs(reformed).sum() + np.abs(base).sum()),
    )
    return effects, effects.entity, "decomposed"


# ---------------------------------------------------------------------------
# Authority rules
# ---------------------------------------------------------------------------


def classify_probe(
    *,
    signed_magnitude: float,
    floor: float,
    standard_error: float | None,
    take_all: bool,
    drawn_effect_households: int | None,
    effective_households: float | None,
    census: bool,
    noncarrier_effect_households: int | None = None,
    se_multiplier: float = DEFAULT_SE_MULTIPLIER,
    min_effective_households: float = DEFAULT_MIN_EFFECTIVE_HOUSEHOLDS,
) -> tuple[str, str]:
    """``(authority, reason)`` for one smoke probe's verdict at this sample.

    Rules, in order:

    1. A census (no sample) is authoritative.
    2. No finite standard error is informational.
    3. A take-all probe (every pool carrier kept at its source weight) none
       of whose drawn households carries an effect, and none of whose
       sampled households without its binding inputs carries one either
       (``noncarrier_effect_households == 0``), is authoritative: its effect
       is the certainty households' exactly. Otherwise rules 4 and 5 decide.
    4. A variance estimate resting on fewer than ``min_effective_households``
       effective households (:func:`effective_variance_households`) is
       informational. ``S^2`` is estimated from the drawn households, so a
       sample in which none or few of them carry the effect, or one of them
       dominates it, gives a standard error that bounds nothing.
    5. A margin to the floor of at least ``se_multiplier`` standard errors is
       authoritative; anything nearer is informational.

    The defaults of rules 4 and 5 were calibrated on the published Route A
    export (see ``docs/us-release-build-rule.md``).
    """
    if census:
        return AUTHORITATIVE, "scored on the full export (no sample)"
    if standard_error is None or not math.isfinite(standard_error):
        return (
            INFORMATIONAL,
            "no design-based standard error for this probe, so a full-scale "
            "verdict cannot be bounded",
        )
    if take_all and not drawn_effect_households and noncarrier_effect_households == 0:
        return (
            AUTHORITATIVE,
            "take-all probe: every pool carrier is a certainty household at its "
            "source weight and no other household carries an effect, so the "
            "effect has zero design variance",
        )
    effective = 0.0 if effective_households is None else float(effective_households)
    if effective < min_effective_households:
        return (
            INFORMATIONAL,
            f"the variance estimate rests on {effective:.1f} effective "
            f"household(s) (fewer than {min_effective_households:g}); the "
            "standard error is not reliable",
        )
    margin = float(signed_magnitude) - float(floor)
    distance = (
        f"{abs(margin) / standard_error:.1f} standard errors"
        if standard_error > 0
        else "a zero standard error"
    )
    if abs(margin) >= se_multiplier * standard_error:
        return (
            AUTHORITATIVE,
            f"the effect is {distance} {'above' if margin >= 0 else 'below'} "
            f"the floor (threshold {se_multiplier:g})",
        )
    return (
        INFORMATIONAL,
        f"the effect is within {se_multiplier:g} standard errors of the floor "
        f"({distance})",
    )


def signed_magnitude(effect: float, expected_sign: str) -> float:
    """The gate's direction-normalized magnitude (``us_reform_coverage_smoke_gate``)."""
    if expected_sign == "either":
        return abs(float(effect))
    return float(effect) if expected_sign == "positive" else -float(effect)


#: Reference-smoke fields that define a probe; a change in any of them since
#: the reference run makes its effect a different quantity.
PROBE_DEFINITION_FIELDS = (
    "budget_measure",
    "binding_inputs",
    "min_abs_effect",
    "expected_sign",
    "period",
)


def reference_comparison(
    row: Mapping[str, Any], reference: Mapping[str, Any], *, probe
) -> dict[str, Any]:
    """One probe's subsample effect against a full-size run's.

    ``same_definition`` compares the fields the reference recorded with the
    probe's current definition; ``z`` is the difference in standard errors
    (``None`` without one).
    """
    current = {
        "budget_measure": str(probe.budget_measure),
        "binding_inputs": [str(leaf) for leaf in probe.binding_inputs],
        "min_abs_effect": float(probe.min_abs_effect),
        "expected_sign": str(probe.expected_sign),
        "period": int(row["period"]),
    }
    recorded = {
        "budget_measure": str(reference.get("budget_measure")),
        "binding_inputs": [str(leaf) for leaf in reference.get("binding_inputs", ())],
        "min_abs_effect": float(reference.get("min_abs_effect", math.nan)),
        "expected_sign": str(reference.get("expected_sign")),
        "period": int(reference.get("period", -1)),
    }
    changed = [
        field for field in PROBE_DEFINITION_FIELDS if current[field] != recorded[field]
    ]
    effect = float(row["effect"])
    reference_effect = float(reference["effect"])
    standard_error = row.get("standard_error")
    return {
        "effect": reference_effect,
        "passed": bool(reference["passed"]),
        "same_definition": not changed,
        "changed_fields": changed,
        "difference": effect - reference_effect,
        "relative_difference": None
        if reference_effect == 0.0
        else (effect - reference_effect) / abs(reference_effect),
        "z": None
        if not standard_error
        else (effect - reference_effect) / float(standard_error),
        "verdict_agrees": bool(row["passed"]) == bool(reference["passed"]),
    }


def calibration_result_from_diagnostics(payload: Mapping[str, Any]) -> SimpleNamespace:
    """The calibration result the release's in-sample rows read, rebuilt from
    a build's ``calibration_diagnostics.json``.

    ``_in_sample_estimates`` and ``_in_sample_targets`` read each target's
    ``name`` and its diagnostic's ``final_estimate`` and ``target``; the
    diagnostics file records them as ``target_name``, ``final_estimate`` and
    ``target`` (``microcosm.calibrate.diagnostics._target_row``).
    """
    rows = list(payload["targets"])
    return SimpleNamespace(
        diagnostics=[
            SimpleNamespace(
                final_estimate=row.get("final_estimate"), target=row.get("target")
            )
            for row in rows
        ],
        problem=SimpleNamespace(
            targets=[SimpleNamespace(name=str(row["target_name"])) for row in rows]
        ),
    )


def _plan_digest(plan: Sequence[Any]) -> str:
    return hashlib.sha256(
        json.dumps([list(map(str, key)) for key in plan], sort_keys=True).encode()
    ).hexdigest()


def compare_reform_validation(
    payload: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any]:
    """Subsample budget effects against a full-size run's, row by row."""

    def effects(document) -> dict[str, float | None]:
        return {
            str(row["id"]): (row.get("microcosm") or {}).get("budget_effect")
            for row in document.get("reforms", ())
        }

    mine = effects(payload)
    theirs = effects(reference)
    relative: dict[str, float] = {}
    for reform_id in sorted(set(mine) & set(theirs)):
        left, right = mine[reform_id], theirs[reform_id]
        if left is None or right is None or float(right) == 0.0:
            continue
        relative[reform_id] = (float(left) - float(right)) / abs(float(right))
    magnitudes = sorted(abs(value) for value in relative.values())
    return {
        "rows_compared": len(relative),
        "only_in_probe": sorted(set(mine) - set(theirs)),
        "only_in_reference": sorted(set(theirs) - set(mine)),
        "median_abs_relative_difference": None
        if not magnitudes
        else magnitudes[len(magnitudes) // 2],
        "max_abs_relative_difference": None if not magnitudes else magnitudes[-1],
        "relative_difference": relative,
        "authority": INFORMATIONAL,
    }


def compare_qrf_tail(
    result: Mapping[str, Any], reference: Mapping[str, Any]
) -> dict[str, Any]:
    """The probe's source-export QRF tail result against a release's
    ``qrf_tail_concentration.json`` (same frame columns and weights, so the
    shares must agree to rounding).

    It compares the single-record measurements, and the reason behind each
    unmeasured output, when the release recorded them, and none against a
    release built before its surface carried them."""
    differences: list[str] = []
    tail = reference["tail_concentration"]
    if bool(tail["passed"]) != bool(result["passed"]):
        differences.append(
            f"verdict {result['passed']} vs the release's {tail['passed']}"
        )
    mine = result["surface"].get("checked_sparse_columns", [])
    theirs = reference["surface"].get("checked_sparse_columns", [])
    if sorted(mine) != sorted(theirs):
        differences.append(
            f"checked columns differ: only probe {sorted(set(mine) - set(theirs))}, "
            f"only release {sorted(set(theirs) - set(mine))}"
        )
    shares = result["details"].get("top_share", {}) or {}
    reference_shares = tail["details"].get("top_share", {}) or {}
    for column in sorted(set(shares) & set(reference_shares)):
        left, right = shares[column], reference_shares[column]
        if left is None or right is None:
            if left != right:
                differences.append(f"{column}: top share {left} vs {right}")
            continue
        if not math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12):
            differences.append(f"{column}: top share {left!r} vs {right!r}")
    block = _single_record_block(result["surface"])
    reference_block = _single_record_block(reference["surface"])
    if block is None or reference_block is None:
        block = reference_block = {"columns": {}, "unmeasured": {}}
    measured, recorded = block["columns"], reference_block["columns"]
    if sorted(measured) != sorted(recorded):
        differences.append(
            "single-record columns differ: only probe "
            f"{sorted(set(measured) - set(recorded))}, only release "
            f"{sorted(set(recorded) - set(measured))}"
        )
    compared = sorted(set(measured) & set(recorded))
    for column in compared:
        for field in ("carriers", "top_1_share", "top_1_weight", "top_k_share"):
            left, right = measured[column].get(field), recorded[column].get(field)
            if left is None or right is None:
                if left != right:
                    differences.append(f"{column}: {field} {left} vs {right}")
                continue
            if not math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12):
                differences.append(f"{column}: {field} {left!r} vs {right!r}")
    skipped, recorded_skipped = block["unmeasured"], reference_block["unmeasured"]
    if sorted(skipped) != sorted(recorded_skipped):
        differences.append(
            "unmeasured columns differ: only probe "
            f"{sorted(set(skipped) - set(recorded_skipped))}, only release "
            f"{sorted(set(recorded_skipped) - set(skipped))}"
        )
    for column in sorted(set(skipped) & set(recorded_skipped)):
        if skipped[column] != recorded_skipped[column]:
            differences.append(
                f"{column}: unmeasured as {skipped[column]!r} vs "
                f"{recorded_skipped[column]!r}"
            )
    return {
        "differences": differences,
        "columns_compared": len(shares),
        "single_record_columns_compared": len(compared),
    }


def _single_record_block(surface: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """A tail surface's single-record block (``columns`` and ``unmeasured``),
    if it has one."""
    return surface.get("single_record_concentration")


def compare_post_export_plans(
    records: Mapping[str, Mapping[str, Any]],
    reference_manifest: Mapping[str, Any],
) -> list[str]:
    """Differences between the probe's scoring records and the plans a
    release's ``build_manifest.json`` recorded (``post_export_scoring``)."""
    reference = (reference_manifest.get("post_export_scoring") or {}).get(
        "consumers", {}
    )
    problems: list[str] = []
    for name, record in records.items():
        recorded = reference.get(name)
        if recorded is None:
            problems.append(f"{name}: the reference release recorded no plan")
            continue
        if record["baseline_plan"] != recorded.get("baseline_plan"):
            mine = {
                json.dumps(key, sort_keys=True)
                for key in record["baseline_plan"]["keys"]
            }
            theirs = {
                json.dumps(key, sort_keys=True)
                for key in (recorded.get("baseline_plan") or {}).get("keys", ())
            }
            problems.append(
                f"{name}: baseline plan differs ({len(mine - theirs)} key(s) only "
                f"in the probe, {len(theirs - mine)} only in the reference)"
            )
        for field in ("reform_passes", "reform_systems"):
            if field not in recorded:
                problems.append(f"{name}: the reference recorded no {field}")
            elif int(record[field]) != int(recorded[field]):
                problems.append(
                    f"{name}: {field} {record[field]} vs the reference's "
                    f"{recorded[field]}"
                )
    return problems


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


class RssSampler:
    """Peak resident memory of this process since the last reset.

    Samples ``psutil``'s current RSS every ``interval`` seconds. Without
    psutil (it comes with policyengine-core, so an engine-free environment
    lacks it) the peak is the process's lifetime ``ru_maxrss``, which cannot
    be reset; ``source`` says which one a report holds.
    """

    def __init__(self, interval: float = 0.5) -> None:
        try:
            import psutil
        except ImportError:
            self._process = None
            self.source = "ru_maxrss (process lifetime peak; psutil absent)"
        else:
            self._process = psutil.Process()
            self.source = "psutil rss sampled every 0.5 s"
        self._interval = interval
        self._peak = 0
        self._lock = threading.Lock()
        if self._process is not None:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            rss = self._process.memory_info().rss
            with self._lock:
                self._peak = max(self._peak, rss)
            time.sleep(self._interval)

    def current(self) -> int:
        if self._process is None:
            return _lifetime_peak_rss()
        return int(self._process.memory_info().rss)

    def reset(self) -> int:
        with self._lock:
            self._peak = self.current()
            return self._peak

    def peak(self) -> int:
        with self._lock:
            return max(self._peak, self.current())


def _lifetime_peak_rss() -> int:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _gib(value: float) -> float:
    return round(float(value) / 2**30, 3)


class StageClock:
    """Runs each stage, recording wall/CPU/peak RSS and any exception.

    With pooled scoring, the CPU time of the passes pool workers ran, whose
    results reached this process during a stage, is that stage's
    ``worker_cpu_seconds`` (:meth:`add_worker_pass`); ``cpu_seconds`` is this
    process's alone.
    """

    def __init__(self, sampler: RssSampler | None) -> None:
        self.sampler = sampler
        self.current = "setup"
        self._worker_cpu = 0.0
        self._worker_passes = 0
        #: The exception the last stage raised, if it raised.
        self.last_error: Exception | None = None

    def add_worker_pass(self, cpu_seconds: float) -> None:
        self._worker_cpu += float(cpu_seconds)
        self._worker_passes += 1

    def run(self, name: str, fn: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
        self.current = name
        self._worker_cpu = 0.0
        self._worker_passes = 0
        self.last_error = None
        before = self.sampler.reset() if self.sampler else 0
        wall = time.perf_counter()
        cpu = time.process_time()
        record: dict[str, Any]
        try:
            record = {"status": "completed", **dict(fn() or {})}
        except Exception as error:  # every stage failure is a finding
            self.last_error = error
            record = {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        record["timing"] = {
            "wall_seconds": round(time.perf_counter() - wall, 3),
            "cpu_seconds": round(time.process_time() - cpu, 3),
            "rss_before_gib": _gib(before),
            "peak_rss_gib": _gib(self.sampler.peak()) if self.sampler else None,
            "worker_passes": self._worker_passes,
            "worker_cpu_seconds": round(self._worker_cpu, 3),
        }
        print(
            f"[probe] {name}: {record['status']} in "
            f"{record['timing']['wall_seconds']:.1f} s",
            flush=True,
        )
        return record


def _timed_scorer_class(builder, passes_path: Path, clock: StageClock, base=None):
    """The release scorer (``base``, the serial one unless given), with one
    ``passes.jsonl`` line per scoring pass it runs in this process."""

    base = base or builder._HouseholdBatchedPostExportScorer

    class TimedScorer(base):
        def _score(self, keys, *, label, reform_system=None, **options):
            # ``options`` is whatever else the release scorer takes, such as a
            # reform pass's outer progress counter.
            sampler = clock.sampler
            before = sampler.reset() if sampler else 0
            wall = time.perf_counter()
            cpu = time.process_time()
            failed = True
            try:
                values = super()._score(
                    keys, label=label, reform_system=reform_system, **options
                )
                failed = False
                return values
            finally:
                row = {
                    "stage": clock.current,
                    "label": label,
                    "keys": len(keys),
                    "reform": reform_system is not None,
                    "batches": self.n_batches,
                    "process": "certifying process",
                    "failed": failed,
                    "wall_seconds": round(time.perf_counter() - wall, 3),
                    "cpu_seconds": round(time.process_time() - cpu, 3),
                    "rss_before_gib": _gib(before),
                    "peak_rss_gib": _gib(sampler.peak()) if sampler else None,
                }
                with passes_path.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")

    return TimedScorer


# ---------------------------------------------------------------------------
# Source settlement (engine-free, column by column)
# ---------------------------------------------------------------------------


def source_columns_frame(
    source_path: Path,
    columns: Iterable[str],
    *,
    sampler,
    chunk_bytes: int,
    chunk_rows: int | None = None,
):
    """The source export restricted to ids, memberships, household weights and
    ``columns`` (each read from whichever entity table stores it).

    The take-up diagnostics and the QRF tail gate read only their own columns
    and the household weights (resolved to each entity), so this frame gives
    their exact full-scale results without loading the source's 900k-row
    person table whole. Columns no table stores are simply absent, as they
    are from the source. A release stores the four Social Security amounts
    under their ``_reported`` names; asked for by build name, they are read
    under either name and returned under the build name
    (``microcosm.data.us_stored_names``).
    """
    from microcosm.data.us_stored_names import (
        BUILD_SOCIAL_SECURITY_NAMES,
        build_tables,
    )
    from microcosm.frame import Frame, WeightKind, Weights
    from microcosm.frame.units import US_SCHEMA

    wanted = set(columns)
    tables: dict[str, pd.DataFrame] = {}
    with pd.HDFStore(str(source_path), mode="r") as store:
        for entity in sampler.US_ENTITIES:
            stored = sampler.table_columns(store, entity)
            structural = (
                ["person_id", *sampler.PERSON_MEMBERSHIP_COLUMNS]
                if entity == "person"
                else [f"{entity}_id"]
            )
            if entity == "household":
                structural.append(sampler.HOUSEHOLD_WEIGHT_COLUMN)
            selected = [
                *structural,
                *[
                    column
                    for column in stored
                    if column in wanted
                    or (
                        entity == "person"
                        and BUILD_SOCIAL_SECURITY_NAMES.get(column) in wanted
                    )
                ],
            ]
            tables[entity] = sampler.read_table_rows(
                store,
                entity,
                columns=list(dict.fromkeys(selected)),
                chunk_bytes=chunk_bytes,
                chunk_rows=chunk_rows,
            )
    tables = build_tables(tables)
    weights = tables["household"].pop(sampler.HOUSEHOLD_WEIGHT_COLUMN)
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(weights.to_numpy(np.float64), WeightKind.CALIBRATED)},
    )


def split_take_up_gate_failures(
    failures: Iterable[str],
) -> tuple[list[str], list[str], list[str]]:
    """``us_take_up_signal_gate`` failures as (missing, constant, share band)."""
    missing: list[str] = []
    constant: list[str] = []
    band: list[str] = []
    for failure in failures:
        if "missing seeded take-up column" in failure:
            missing.append(failure)
        elif "constant column" in failure:
            constant.append(failure)
        else:
            band.append(failure)
    return missing, constant, band


def stale_count_calibrated(payload: Mapping[str, Any]) -> list[str]:
    """``_main``'s stale count-calibrated check over a take-up payload."""
    return [
        str(row["variable"])
        for row in payload["programs"]
        if row.get("populace_treatment") == "count_calibrated"
        and row.get("ships_at_engine_default")
    ]


# ---------------------------------------------------------------------------
# The probe
# ---------------------------------------------------------------------------


def _verdict(
    stage: str,
    check: str,
    verdict: str,
    authority: str,
    reason: str,
    consequence: str,
) -> dict[str, str]:
    return {
        "stage": stage,
        "check": check,
        "verdict": verdict,
        "authority": authority,
        "reason": reason,
        "release_consequence": consequence,
    }


def _moved(commit, changes) -> bool | None:
    """Whether the repository state differs from the one at load; ``None``
    when either moment has no git state."""
    if commit is None or _TOOL_SOURCE["commit"] is None:
        return None
    return (commit, changes) != (_TOOL_SOURCE["commit"], _TOOL_SOURCE["changes_sha256"])


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _module_sha256(module: Any) -> dict[str, str | None]:
    """A sibling tool's sha256, the file it was taken from and when:
    ``"at load"`` for a module :func:`_load_tool` loaded (the bytes it
    executed); ``"at write"`` for one passed in (its file when the record is
    written, which may be newer than the code that ran); ``None`` when there
    is no file to read."""
    loaded = getattr(module, "__loaded_sha256__", None)
    path = getattr(module, "__file__", None)
    if loaded is not None:
        return {"sha256": loaded, "file": path, "hashed": "at load"}
    if path is None:
        return {"sha256": None, "file": None, "hashed": None}
    try:
        return {"sha256": _file_sha256(path), "file": path, "hashed": "at write"}
    except OSError as error:
        return {
            "sha256": None,
            "file": path,
            "hashed": f"unreadable at write ({error})",
        }


def _tool_source_record(tools: Mapping[str, Any]) -> dict[str, object]:
    """``_TOOL_SOURCE``, each sibling tool's sha256 (:func:`_module_sha256`)
    and the repository state when the record is written.

    ``moved_since_load`` is true when HEAD or the differences from it under
    :data:`WATCHED_PATHS` changed since this file loaded; modules imported in
    between may then come from either state.
    """
    commit, dirty, changes = _git_state()
    return {
        **_TOOL_SOURCE,
        "tools": {name: _module_sha256(module) for name, module in tools.items()},
        "commit_at_write": commit,
        "dirty_at_write": dirty,
        "changes_sha256_at_write": changes,
        "moved_since_load": _moved(commit, changes),
    }


def _package_versions() -> dict[str, str | None]:
    import importlib.metadata as metadata

    versions: dict[str, str | None] = {}
    for name in ("policyengine-us", "policyengine-core", "numpy", "pandas"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


class ExportProbe:
    """One probe run: the stages, their records and the verdicts.

    Construct it, then :meth:`run`. Stage methods run in ``_main``'s order;
    the frame-based stages (stored inputs, take-up) run while the loaded frame
    is held and the frame is freed before the scorer loads its own copy.
    """

    def __init__(
        self,
        export_path: Path | str,
        out_dir: Path | str,
        *,
        sample_receipt: Mapping[str, Any] | None = None,
        receipt_path: Path | None = None,
        source_export: Path | None = None,
        source_settlement: bool = True,
        stages: Sequence[str] = STAGES,
        batch_size: int | None = DEFAULT_BATCH_SIZE,
        target_surface: str = "full",
        target_surface_source: str = "default",
        dropped_congressional_district_targets: int | None = None,
        reference_smoke: Mapping[str, Any] | None = None,
        reference_build_manifest: Mapping[str, Any] | None = None,
        reference_validation: Mapping[str, Any] | None = None,
        calibration_diagnostics: Mapping[str, Any] | None = None,
        reference_qrf_tail: Mapping[str, Any] | None = None,
        qrf_tail_register: Mapping[str, str] | None = None,
        reference_paths: Mapping[str, str | None] | None = None,
        se_multiplier: float = DEFAULT_SE_MULTIPLIER,
        min_effective_households: float = DEFAULT_MIN_EFFECTIVE_HOUSEHOLDS,
        release_id: str | None = None,
        probes: Sequence[Any] | None = None,
        builder=None,
        sampler=None,
        scorer_options: Mapping[str, Any] | None = None,
        post_export_pooling=None,
        resource_plan: Mapping[str, Any] | None = None,
        load_frame: Callable[..., Any] | None = None,
        measure_entity: Callable[[str], str | None] | None = None,
        sample_rss: bool = True,
        census: bool = False,
        chunk_bytes: int | None = None,
        chunk_rows: int | None = None,
    ) -> None:
        self.builder = builder or load_builder()
        self.sampler = sampler or load_sampler()
        unknown = sorted(set(stages) - set(STAGES))
        if unknown:
            raise ValueError(f"unknown stage(s) {unknown}; choose from {list(STAGES)}.")
        if target_surface not in self.builder.TARGET_SURFACE_MODES:
            raise ValueError(
                f"target_surface must be one of {self.builder.TARGET_SURFACE_MODES}."
            )
        if not (math.isfinite(se_multiplier) and se_multiplier > 0):
            raise ValueError("se_multiplier must be a positive finite number.")
        self.export_path = Path(export_path).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.receipt = sample_receipt
        if sample_receipt is not None and census:
            raise ValueError(
                "census=True (--census) contradicts the sample receipt given or "
                "found beside the export: a subsample is not a full population."
            )
        if sample_receipt is None and not census:
            raise ValueError(
                "No sample receipt: the probe cannot tell a subsample from a "
                "full export, and would label every scale-dependent verdict "
                "authoritative. Pass the sampler's receipt, or census=True "
                "(--census) to score the export as a full population."
            )
        # A subsample whose every stratum was taken whole is a census too
        # (set again from the rebuilt design in _design).
        self.census = sample_receipt is None
        if not source_settlement:
            source_export = None
        elif source_export is None and sample_receipt is not None:
            candidate = Path(str(sample_receipt["source"]["path"]))
            source_export = candidate if candidate.exists() else None
        self.source_export = (
            None if source_export is None else Path(source_export).resolve()
        )
        self.stages = tuple(stages)
        self.batch_size_requested = batch_size
        self.target_surface = target_surface
        self.target_surface_source = target_surface_source
        self.dropped_cd_targets = dropped_congressional_district_targets
        self.reference_smoke = reference_smoke
        self.reference_build_manifest = reference_build_manifest
        self.reference_validation = reference_validation
        self.calibration_diagnostics = calibration_diagnostics
        self.reference_qrf_tail = reference_qrf_tail
        if qrf_tail_register is None and reference_qrf_tail is not None:
            qrf_tail_register = reference_qrf_tail["surface"]["reviewed_exclusions"]
        self.qrf_tail_register = (
            None if qrf_tail_register is None else dict(qrf_tail_register)
        )
        self.reference_paths = dict(reference_paths or {})
        self.se_multiplier = float(se_multiplier)
        self.min_effective_households = float(min_effective_households)
        self.release_id = release_id
        self.custom_probes = probes is not None
        if probes is None:
            from microcosm.build.us_runtime.release_input_coverage import (
                us_release_reform_coverage_probes,
            )

            probes = us_release_reform_coverage_probes()
        self.probes = tuple(probes)
        self.scorer_options = dict(scorer_options or {})
        # The release tool's ``_PostExportPooling``: with it the engine
        # stages' reform passes run in the shared worker pool, as
        # certification runs them; without it every pass runs in this process. The pool settings name
        # the workers' engine, so one given to the scorer as well is refused.
        if post_export_pooling is not None and self.scorer_options:
            raise ValueError(
                "post_export_pooling names the workers' engine; scorer_options "
                f"({', '.join(sorted(self.scorer_options))}) would be dropped. "
                "Give the engine in the pool settings instead."
            )
        self.post_export_pooling = post_export_pooling
        self.resource_plan = None if resource_plan is None else dict(resource_plan)
        self.load_frame = load_frame
        self.measure_entity = measure_entity
        self.chunk_bytes = int(chunk_bytes or self.sampler.DEFAULT_CHUNK_BYTES)
        self.chunk_rows = chunk_rows
        self.clock = StageClock(RssSampler() if sample_rss else None)
        self.passes_path = self.out_dir / PASSES_FILENAME
        self.frame = None
        self.scorer = None
        self.scoring_plan = None
        self.stage_request_errors: dict[str, Exception] = {}
        self.n_households: int | None = None
        self.sha256: str | None = None
        self.design: SampleDesign | None = None
        self.design_problems: list[str] = []
        self.batch_size: int | None = None
        self.carriers_by_probe: dict[str, np.ndarray] = {}
        self.verdicts: list[dict[str, str]] = []
        self.report: dict[str, Any] = self._report_header(receipt_path)

    # ---- plumbing ---------------------------------------------------------

    def _report_header(self, receipt_path: Path | None) -> dict[str, Any]:
        receipt = self.receipt
        return {
            "schema_version": PROBE_REPORT_SCHEMA_VERSION,
            "tool": "tools/probe_us_post_export.py",
            "tool_source": self._tool_source(),
            "packages": _package_versions(),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "host": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
            },
            # The plan the probe ran under: its budget, threads, batch size
            # and post-export workers (tracker task 1.8 · 4).
            "resource_plan": self.resource_plan,
            "classification": "probe diagnostics (not release evidence)",
            "export": str(self.export_path),
            "stages_requested": list(self.stages),
            "rules": {
                "se_multiplier": self.se_multiplier,
                "min_effective_households": self.min_effective_households,
                "authoritative": (
                    "does not depend on the population's size, clears or misses "
                    "its floor by at least se_multiplier design-based standard "
                    "errors, or was computed on the source export"
                ),
                "informational": (
                    "scale-dependent at this sample: a variance estimate "
                    "resting on fewer than min_effective_households effective "
                    "households, within se_multiplier standard errors of the "
                    "floor, an unweighted record count, a column constant on "
                    "the subsample, or a weighted estimate"
                ),
            },
            "sample": None
            if receipt is None
            else {
                "receipt_path": None if receipt_path is None else str(receipt_path),
                "fraction": receipt["design"]["fraction"],
                "seed": receipt["design"]["seed"],
                "certainty_threshold": receipt["design"]["certainty_threshold"],
                "source_sha256": receipt["source"]["sha256"],
                "source_households": receipt["source"]["rows"]["household"],
                "sampled_households": receipt["selection"]["households"],
                "certainty_households": receipt["selection"]["certainty_households"],
                "subsample_sha256": receipt["output"]["sha256"],
            },
            "source_export": None
            if self.source_export is None
            else str(self.source_export),
            "target_surface": {
                "mode": self.target_surface,
                "dropped_congressional_district_targets": self.dropped_cd_targets,
                "source": self.target_surface_source,
            },
            "not_reproduced": [dict(step) for step in NOT_REPRODUCED],
            "references": {
                "paths": self.reference_paths,
                "smoke": self.reference_smoke is not None,
                "validation": self.reference_validation is not None,
                "build_manifest": self.reference_build_manifest is not None,
                "calibration_diagnostics": self.calibration_diagnostics is not None,
                "qrf_tail": self.reference_qrf_tail is not None,
            },
            "stages": {},
            "verdicts": self.verdicts,
        }

    def _tool_source(self) -> dict[str, object]:
        return _tool_source_record(
            {
                "tools/build_us_fiscal_refresh_release.py": self.builder,
                "tools/sample_us_export_households.py": self.sampler,
            }
        )

    def _write_report(self) -> None:
        self.report["tool_source"] = self._tool_source()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self.out_dir / REPORT_FILENAME, self.report)

    def _stage(self, name: str, fn: Callable[[], Mapping[str, Any]], consequence):
        record = self.clock.run(name, fn)
        stopped = getattr(self.builder, "PostExportPoolStoppedError", None)
        if stopped is not None and isinstance(self.clock.last_error, stopped):
            # The pool stopped in an earlier stage, whose record names why;
            # this stage was not scored, which is not a release failure.
            consequence = "probe integrity"
        self.report["stages"][name] = record
        if record["status"] == "error":
            self.verdicts.append(
                _verdict(
                    name,
                    "the stage runs",
                    "error",
                    AUTHORITATIVE,
                    (
                        "the probe could not run this step (a failure of the "
                        f"probe or its inputs, not of the release): {record['error']}"
                    )
                    if consequence in PROBE_CONSEQUENCES
                    else (
                        "the stage raised (a code or definition failure does not "
                        f"depend on the sample): {record['error']}"
                    ),
                    consequence,
                )
            )
        self._write_report()
        return record

    def _add(self, *args) -> None:
        self.verdicts.append(_verdict(*args))

    def _release_id(self) -> str:
        return self.release_id or f"probe-{(self.sha256 or 'unknown')[:12]}"

    # ---- run --------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.passes_path.write_text("")
        ready = all(
            self._stage(name, step, consequence)["status"] == "completed"
            for name, step, consequence in (
                ("identify", self._identify, "probe integrity"),
                ("load", self._load, "raises"),
                ("design", self._design, "probe integrity"),
            )
        )
        if ready:
            if "stored_inputs" in self.stages:
                self._stage("stored_inputs", self._stored_inputs, "raises")
            if "qrf_tail_concentration" in self.stages:
                self._stage("qrf_tail_concentration", self._qrf_tail, "raises")
            if "take_up_participation" in self.stages:
                self._stage("take_up_participation", self._take_up, "raises")
            # Free the loaded frame before the scorer loads its own copy.
            self.frame = None
            engine = [
                stage
                for stage in (
                    "reform_coverage_smoke",
                    "reform_validation",
                    "demographics",
                )
                if stage in self.stages
            ]
            if engine:
                self._stage("open_scorer", self._open_scorer, "raises")
            if self.scorer is not None:
                try:
                    if "reform_coverage_smoke" in self.stages:
                        self._stage("reform_coverage_smoke", self._smoke, "raises")
                    if "reform_validation" in self.stages:
                        self._stage("reform_validation", self._validation, "raises")
                    if "demographics" in self.stages:
                        self._stage("demographics", self._demographics, "raises")
                finally:
                    builder = self.builder
                    self.report["post_export_scoring"] = (
                        builder._post_export_scoring_manifest_block(self.scorer)
                    )
                    self.report["scored_dataset_sha256"] = (
                        builder._close_post_export_scorer(self.scorer)
                    )
                    self.scorer = None
                self._stage(
                    "post_export_scoring_plans",
                    self._compare_plans,
                    "fidelity of this probe to the release",
                )
            if "source_coverage" in self.stages:
                self._stage("source_coverage", self._source_coverage, "recorded")
        self.report["summary"] = _summary(self.report, self.receipt)
        self.report["process_peak_rss_gib"] = _gib(_lifetime_peak_rss())
        self.report["process_peak_rss_source"] = (
            "resource.getrusage(RUSAGE_SELF).ru_maxrss (the process's lifetime peak)"
        )
        self.report["rss_source"] = (
            None if self.clock.sampler is None else self.clock.sampler.source
        )
        self._write_report()
        return self.report

    def _compare_plans(self) -> dict[str, Any]:
        """Did the probe score the plans the reference release recorded?

        A consumer's baseline plan and its reform pass and system counts do
        not depend on the data, so a difference means the probe's code or
        inputs (probes, specs, calibration result) differ from the build's.
        """
        reference = self.reference_build_manifest
        scoring = self.report.get("post_export_scoring")
        if reference is None or scoring is None:
            return {"compared": False}
        records = {
            name: record
            for name, record in scoring["consumers"].items()
            if not (
                name == "reform_validation" and self.calibration_diagnostics is None
            )
        }
        problems = compare_post_export_plans(records, reference)
        self.report["reference_plan_comparison"] = {
            "consumers": sorted(records),
            "problems": problems,
        }
        self._add(
            "post_export_scoring",
            "baseline plans and reform passes match the reference release's "
            "build manifest",
            "fail" if problems else "pass",
            AUTHORITATIVE,
            "; ".join(problems)
            or f"identical for {', '.join(sorted(records))} (plans do not "
            "depend on the data)",
            "fidelity of this probe to the release",
        )
        return {"compared": True, "problems": problems}

    # ---- load ---------------------------------------------------------------

    def _identify(self) -> dict[str, Any]:
        """The scored bytes are the receipt's subsample (a probe input check)."""
        self.sha256 = self.sampler.sha256_file(self.export_path)
        if self.receipt is not None and self.receipt["output"]["sha256"] != self.sha256:
            raise ValueError(
                f"{self.export_path} (SHA-256 {self.sha256}) is not the subsample "
                f"the receipt describes ({self.receipt['output']['sha256']})."
            )
        return {"sha256": self.sha256}

    def _load(self) -> dict[str, Any]:
        """The release's own loader reads the export (a failure here is one
        the release's post-export scorer would hit too)."""
        load = self.load_frame or self.builder._load_frame
        self.frame = load(self.export_path, expected_sha256=self.sha256)
        frame = self.frame
        return {
            "sha256": self.sha256,
            "rows": {entity: int(frame.n(entity)) for entity in frame.entities},
        }

    def _design(self) -> dict[str, Any]:
        """Rebuild the sample design, bind the source, size the batches."""
        sampler = self.sampler
        frame = self.frame
        self.design = design_from_sample(
            frame.table("household"),
            frame.table("person"),
            frame.weights_for("household").values,
            self.receipt,
            sampler=sampler,
        )
        self.design_problems = [] if self.census else self.design.verify()
        if not self.design_problems and self.design.is_census:
            self.census = True
        if not self.census:
            self._add(
                "design",
                "the sample design rebuilt from the subsample verifies against "
                "its receipt",
                "fail" if self.design_problems else "pass",
                AUTHORITATIVE,
                "; ".join(self.design_problems)
                or "strata, certainty households, draws and weight totals agree "
                "(without this no standard error is reported)",
                "probe integrity",
            )
        self._verify_source()
        n = int(frame.n("household"))
        self.n_households = n
        self.batch_size = choose_batch_size(n, self.batch_size_requested)
        for probe in self.probes:
            self.carriers_by_probe[str(probe.id)] = probe_carrier_households(
                frame, probe.binding_inputs, sampler=sampler
            )
        return {
            "household_weight_total": float(self.design.adjusted_weights.sum()),
            "batch_size": self.batch_size,
            "n_batches": batch_count(n, self.batch_size),
            "census": self.census,
            "strata": len(self.design.strata),
            "verified_against_receipt": not self.design_problems,
            "problems": self.design_problems,
        }

    def _verify_source(self) -> None:
        """Bind the source export to the receipt's digest before any verdict
        is settled on it; a different file disables source settlement."""
        if self.source_export is None or self.receipt is None:
            return
        expected = str(self.receipt["source"]["sha256"])
        observed = self.sampler.sha256_file(self.source_export)
        self.report["source_export_sha256"] = observed
        if observed == expected:
            return
        self._add(
            "design",
            "the source export is the receipt's source",
            "fail",
            AUTHORITATIVE,
            f"{self.source_export} has SHA-256 {observed}, the receipt's source "
            f"{expected}; no verdict is settled on it",
            "probe integrity",
        )
        self.source_export = None

    # ---- 1. stored inputs (#1031) -------------------------------------------

    def _stored_inputs(self) -> dict[str, Any]:
        builder = self.builder
        failures, details = builder._national_gate_value(
            "us_national_stored_inputs",
            builder.EvidenceContext(
                frame=self.frame, artifacts={"stored_inputs_stage": "export frame"}
            ),
        )
        self._add(
            "stored_inputs",
            "stored-input gate (#1031): stored columns the installed engine "
            "does not define",
            "fail" if failures else "pass",
            AUTHORITATIVE,
            "column names do not depend on the sample, and the sampler verified "
            "that the subsample stores exactly the source's tables and columns: "
            + ("; ".join(failures) or "no refused stored column"),
            "raises",
        )
        # The release's written-H5 premise compares the writer's model of the
        # in-memory export frame with the bytes the writer produced. Here the
        # frame is loaded from the bytes being graded, so that comparison
        # holds by construction and proves nothing; it is recorded, not run.
        self._add(
            "stored_inputs",
            "written-H5 stored-input premise (#1031)",
            "not_run",
            INFORMATIONAL,
            "not reproducible standalone: it compares the pre-write export "
            "frame's modeled stored tables with the written bytes, and the "
            "probe has only the written bytes",
            "raises",
        )
        return {"gate_failures": failures, "gate_details": details}

    # ---- QRF tail concentration (pre-export terminal gate) ---------------------

    def _qrf_tail(self) -> dict[str, Any]:
        builder = self.builder
        register = dict(self.qrf_tail_register or {})
        register_source = (
            "none: every concentrated column fails"
            if self.qrf_tail_register is None
            else f"{len(register)} reviewed exclusion(s)"
        )

        def evaluate(frame) -> dict[str, Any]:
            # The release's check reads the committed list's receipts for the
            # build's base (_qrf_tail_concentration_check); the probe has no
            # base, so it measures with the exclusions it was given.
            gate, surface = builder._qrf_tail_concentration_gate(
                frame, reviewed_exclusions=register
            )
            mismatch = builder._qrf_tail_register_mismatch(register, gate)
            # The release's own lines for a failing column and a mismatch.
            gate_lines, register_lines = builder._qrf_tail_gate_lines(
                gate, mismatch, allow_concentration=False
            )
            failures = [*gate_lines, *register_lines]
            return {
                "passed": not failures,
                "failures": failures,
                "register_mismatch": mismatch,
                "details": dict(gate.details),
                "surface": surface,
            }

        subsample = evaluate(self.frame)
        record: dict[str, Any] = {"register": register_source, "subsample": subsample}
        self._add(
            "qrf_tail_concentration",
            "QRF tail gate and register (subsample)",
            "pass" if subsample["passed"] else "fail",
            AUTHORITATIVE if self.census else INFORMATIONAL,
            "top_k = 100 and min_nonzero_records = 500 are record counts, so "
            "the subsample checks different columns and tails than the pool: "
            + ("; ".join(subsample["failures"]) or "passed"),
            "raises (pre-export terminal gate)",
        )
        if self.source_export is not None:
            qrf_columns = sorted(builder._qrf_imputed_source_outputs())
            source_frame = source_columns_frame(
                self.source_export,
                qrf_columns,
                sampler=self.sampler,
                chunk_bytes=self.chunk_bytes,
                chunk_rows=self.chunk_rows,
            )
            source = evaluate(source_frame)
            del source_frame
            record["source"] = source
            self._add(
                "qrf_tail_concentration",
                "QRF tail gate and register (source export)",
                "pass" if source["passed"] else "fail",
                AUTHORITATIVE,
                "settled on the source export's QRF columns at its weights: "
                + ("; ".join(source["failures"]) or "passed"),
                "raises (pre-export terminal gate)",
            )
            if self.reference_qrf_tail is not None:
                comparison = compare_qrf_tail(source, self.reference_qrf_tail)
                record["reference"] = comparison
                self._add(
                    "qrf_tail_concentration",
                    "source-export QRF tail result equals the release's "
                    "qrf_tail_concentration.json",
                    "pass" if not comparison["differences"] else "fail",
                    AUTHORITATIVE,
                    "; ".join(comparison["differences"])
                    or (
                        "same verdict, columns, top-k shares and single-record "
                        "measurements"
                        if comparison["single_record_columns_compared"]
                        else "same verdict, columns and top-k shares"
                    ),
                    "fidelity of this probe to the release",
                )
        _write_json(self.out_dir / "qrf_tail_concentration.json", record)
        return {
            key: value
            for key, value in record.items()
            if key in ("register", "reference")
        } | {
            name: {"passed": result["passed"], "failures": result["failures"]}
            for name, result in record.items()
            if name in ("subsample", "source")
        }

    # ---- take-up participation ------------------------------------------------

    def _take_up(self) -> dict[str, Any]:
        builder = self.builder
        payload = builder.us_take_up_participation_diagnostics(self.frame)
        builder.write_us_take_up_participation_diagnostics(
            payload, self.out_dir / "us_take_up_participation.json"
        )
        stale = stale_count_calibrated(payload)
        record: dict[str, Any] = {
            "gate": payload["gate"],
            "stale_count_calibrated": stale,
            "seeded_program_count": payload["seeded_program_count"],
            "shares": _take_up_shares(payload),
        }
        # A stored column's absence does not depend on the sample. A column
        # that varies on the subsample varies on the pool, but a constant one
        # may not, and a share is a weighted estimate.
        failures = list(payload["gate"]["failures"])
        missing, constant, band = split_take_up_gate_failures(failures)
        from microcosm.build.us_runtime.take_up_contract import (
            load_take_up_contract,
        )

        programs = load_take_up_contract().programs
        entity_of = {program.variable: program.entity for program in programs}
        stale_missing = [
            variable
            for variable in stale
            if variable not in self.frame.table(entity_of[variable]).columns
        ]
        stale_constant = [
            variable for variable in stale if variable not in stale_missing
        ]
        record["stale_count_calibrated_missing"] = stale_missing
        record["stale_count_calibrated_constant"] = stale_constant
        scale_note = "" if self.census else " (weighted estimates at this sample)"
        self._add(
            "take_up_participation",
            "take-up signal gate: missing seeded columns",
            "fail" if missing else "pass",
            AUTHORITATIVE,
            "; ".join(missing) or "every seeded column is stored",
            "diagnostic",
        )
        self._add(
            "take_up_participation",
            "take-up signal gate: constant columns",
            "fail" if constant else "pass",
            INFORMATIONAL if constant and not self.census else AUTHORITATIVE,
            "; ".join(constant)
            or "every stored seeded column varies here, so it varies on the pool",
            "diagnostic",
        )
        self._add(
            "take_up_participation",
            "take-up signal gate: share bands",
            "fail" if band else "pass",
            AUTHORITATIVE if self.census else INFORMATIONAL,
            ("; ".join(band) or "every share inside its band") + scale_note,
            "diagnostic",
        )
        self._add(
            "take_up_participation",
            "stale count-calibrated take-up columns: missing",
            "fail" if stale_missing else "pass",
            AUTHORITATIVE,
            f"not stored, so they ship at the engine default: {stale_missing}"
            if stale_missing
            else "every count-calibrated column is stored",
            "raises",
        )
        self._add(
            "take_up_participation",
            "stale count-calibrated take-up columns: constant",
            "fail" if stale_constant else "pass",
            INFORMATIONAL if stale_constant and not self.census else AUTHORITATIVE,
            f"constant here, so they ship at the engine default: {stale_constant}"
            if stale_constant
            else "every stored count-calibrated column varies here, so it varies "
            "on the pool",
            "raises",
        )
        if self.source_export is not None:
            source_frame = source_columns_frame(
                self.source_export,
                [program.variable for program in programs],
                sampler=self.sampler,
                chunk_bytes=self.chunk_bytes,
                chunk_rows=self.chunk_rows,
            )
            source_payload = builder.us_take_up_participation_diagnostics(source_frame)
            del source_frame
            builder.write_us_take_up_participation_diagnostics(
                source_payload, self.out_dir / "us_take_up_participation.source.json"
            )
            source_stale = stale_count_calibrated(source_payload)
            record["source"] = {
                "gate": source_payload["gate"],
                "stale_count_calibrated": source_stale,
                "shares": _take_up_shares(source_payload),
            }
            self._add(
                "take_up_participation",
                "take-up signal gate (source export)",
                "pass" if source_payload["gate"]["passed"] else "fail",
                AUTHORITATIVE,
                "settled on the source export: "
                + ("; ".join(source_payload["gate"]["failures"]) or "passed"),
                "diagnostic",
            )
            self._add(
                "take_up_participation",
                "stale count-calibrated take-up columns (source export)",
                "fail" if source_stale else "pass",
                AUTHORITATIVE,
                f"settled on the source export: {source_stale or 'none'}",
                "raises",
            )
        return record

    # ---- the household-batched scorer ----------------------------------------

    def _engine_consumers(self) -> dict[str, Callable[[], Any]]:
        """The consumers whose plans the scorer registers, in ``_main``'s
        order: for each, a function that returns its consumer (a function of
        the ``simulate`` seam).

        The engine stages to run, and the held-out reports certification
        always registers (``_post_export_holdout_consumers``, so the probe
        names no held-out module itself): the probe does not report them, but
        their keys are in certification's merged baseline pass, so the
        probe's merged pass is that pass (its keys, its time and memory, and
        its failure and fallback when a held-out report's key fails).
        """
        builder = self.builder
        makers: dict[str, Callable[[], Any]] = {
            "reform_coverage_smoke": self._smoke_consumer,
            "reform_validation": lambda: self._validation_consumer()[0],
            "demographics": lambda: builder._demographics_consumer,
        }
        consumers = {name: make for name, make in makers.items() if name in self.stages}
        for name, consumer in builder._post_export_holdout_consumers().items():
            consumers[name] = lambda consumer=consumer: consumer
        return consumers

    def _record_stage_requests(self) -> dict[str, Any]:
        """Each engine stage's recorded requests, from its own dry run.

        A stage whose consumer cannot be made, or whose dry run raises, is
        left out of the plan, and its own stage raises that error, so the
        other stages still run (the release would refuse the plan before its
        export instead).
        """
        requests: dict[str, Any] = {}
        self.stage_request_errors = {}
        for name, make in self._engine_consumers().items():
            try:
                requests[name] = self.builder._record_post_export_consumer_requests(
                    name, make()
                )
            except Exception as error:
                self.stage_request_errors[name] = error
        return requests

    def _open_scorer(self) -> dict[str, Any]:
        """Record the engine stages' plan and open the scorer it registers.

        As in certification, every stage's baseline plan is registered, so
        one merged baseline pass serves them all; with ``post_export_pooling``
        the baseline passes run here and the recorded reform passes in the
        shared worker pool, and each pass a worker ran is one line of
        ``passes.jsonl``, as is each pass run here.
        """
        builder = self.builder
        requests = self._record_stage_requests()
        plan = builder._PostExportScoringPlan(
            n_households=int(self.n_households or 0),
            maximum_batch_size=self.batch_size,
            baseline_plans={
                name: recorded.baseline_plan for name, recorded in requests.items()
            },
            reform_passes={
                name: len(recorded.reform_passes) for name, recorded in requests.items()
            },
            consumer_requests=requests,
        )
        self.scoring_plan = plan
        if self.post_export_pooling is not None:
            # Its baseline passes run here, each timed as in the serial path.
            scorer_cls = _timed_scorer_class(
                builder,
                self.passes_path,
                self.clock,
                base=builder._PooledPostExportScorer,
            )
            scorer = scorer_cls(
                self.export_path,
                maximum_microsim_batch_size=self.batch_size,
                consumer_requests=plan.consumer_requests,
                pooling=self.post_export_pooling,
                load_frame=self.load_frame,
            )
            scorer.pass_timing_listener = self._record_worker_pass
        else:
            scorer_cls = _timed_scorer_class(builder, self.passes_path, self.clock)
            scorer = scorer_cls(
                self.export_path,
                maximum_microsim_batch_size=self.batch_size,
                load_frame=self.load_frame,
                baseline_plans=plan.baseline_plans,
                **self.scorer_options,
            )
        if scorer.dataset_sha256 != self.sha256:
            scorer.close()
            raise ValueError("The scorer loaded different bytes than the probe.")
        if scorer.n_batches < MINIMUM_BATCHES:
            scorer.close()
            raise ValueError(
                f"The scorer built {scorer.n_batches} batch(es); the probe needs "
                f"at least {MINIMUM_BATCHES}."
            )
        self.scorer = scorer
        # A held-out report has no stage here to raise its dry run's error, so
        # the probe's merged pass then differs from certification's (whose
        # plan would fail before its export).
        unregistered = {
            name: f"{type(error).__name__}: {error}"
            for name, error in self.stage_request_errors.items()
            if name not in self.stages
        }
        for name, error in unregistered.items():
            self._add(
                "open_scorer",
                f"{name}'s plan is registered as in certification",
                "error",
                AUTHORITATIVE,
                f"its engine-free dry run failed ({error}), so the probe's merged "
                "baseline pass leaves out its keys; the release's plan would "
                "fail before its export",
                "fidelity of this probe to the release",
            )
        return {
            "mode": "serial" if self.post_export_pooling is None else "pooled",
            "n_households": scorer.n_households,
            "n_batches": scorer.n_batches,
            "max_batch_households": scorer.max_batch_households,
            "maximum_batch_size": scorer.maximum_batch_size,
            "registered_consumers": list(plan.baseline_plans),
            "unregistered_consumers": unregistered,
        }

    def _record_worker_pass(self, row: Mapping[str, Any]) -> None:
        """One line of ``passes.jsonl`` per pass a pool worker ran, written as
        its results reach this process, under the stage running then."""
        self.clock.add_worker_pass(row["cpu_seconds"])
        footprint = row.get("footprint_bytes")
        line = {
            "stage": self.clock.current,
            "label": row["label"],
            "keys": row["keys"],
            "reform": row["reform"],
            "batches": row["batches"],
            "batch_start": row["batch_start"],
            "process": "pool worker",
            "worker_pid": row["worker_pid"],
            "failed": row["failed"],
            "wall_seconds": row["wall_seconds"],
            "cpu_seconds": row["cpu_seconds"],
            "worker_footprint_gib": None if footprint is None else _gib(footprint),
            "worker_peak_rss_gib": _gib(row["peak_rss_bytes"]),
        }
        with self.passes_path.open("a") as handle:
            handle.write(json.dumps(line) + "\n")

    def _scoring(self, name: str):
        """Open ``name`` on the scorer with its registered plan."""
        error = self.stage_request_errors.get(name)
        if error is not None:
            # The stage fails with its own dry run's error, as it would if it
            # had recorded its plan itself.
            raise error
        plan = self.scoring_plan
        return self.scorer.open_consumer(
            name,
            plan.baseline_plan(name),
            planned_reform_passes=plan.planned_reform_passes(name),
        )

    def _resolve_entity(self, variable: str) -> str | None:
        if self.measure_entity is not None:
            return self.measure_entity(variable)
        system = getattr(
            getattr(self.scorer, "_microsimulation_cls", None),
            "default_tax_benefit_system_instance",
            None,
        )
        variables = getattr(system, "variables", None)
        if variables is None or variable not in variables:
            return None
        return str(variables[variable].entity.key)

    # ---- 2. reform-coverage smoke ----------------------------------------------

    def _smoke_consumer(self) -> Callable[[Callable[[Any], Any]], Any]:
        builder = self.builder
        probes = self.probes
        if not self.custom_probes:
            # The release's own consumer: the shipped probes, in its order.
            return builder._reform_coverage_smoke_consumer

        def gate_for(simulate):
            return builder.us_reform_coverage_smoke_gate(
                simulate=simulate, probes=probes, period=builder.PERIOD
            )

        return gate_for

    def _smoke(self) -> dict[str, Any]:
        probes = self.probes
        gate_for = self._smoke_consumer()
        scoring = self._scoring("reform_coverage_smoke")
        plan = self.scoring_plan.baseline_plan("reform_coverage_smoke")
        recorder = SimulateRecorder(scoring.simulate)
        gate = gate_for(recorder)
        scoring_record = self.scorer.finish_consumer(scoring)
        _write_json(
            self.out_dir / "reform_coverage_smoke.json",
            {
                "schema_version": 1,
                "enforced": True,
                "reform_coverage_smoke": {
                    "passed": gate.passed,
                    "failures": list(gate.failures),
                    "details": dict(gate.details),
                },
                "post_export_scoring": scoring_record,
            },
        )
        # Everything below is the probe's own analysis of the gate's result.
        # The gate's per-probe pass/fail is recorded for every probe whatever
        # happens here; a failure only costs that probe its standard error.
        setup_error = None
        row_map = None
        if len(recorder.reforms) != len(probes):
            setup_error = (
                f"the smoke built {len(recorder.reforms)} reform simulations for "
                f"{len(probes)} probes"
            )
        else:
            try:
                row_map = HouseholdRowMap(self.scorer._batches(), sampler=self.sampler)
            except Exception as error:
                setup_error = f"{type(error).__name__}: {error}"
        reference_results: dict[str, Any] = {}
        reference_error = None
        if self.reference_smoke is not None:
            try:
                reference_results = dict(
                    (
                        (self.reference_smoke.get("reform_coverage_smoke") or {}).get(
                            "details"
                        )
                        or {}
                    ).get("results")
                    or {}
                )
            except (AttributeError, TypeError, ValueError) as error:
                reference_error = (
                    f"the reference smoke file is malformed "
                    f"({type(error).__name__}: {error}); no probe is compared"
                )
        results = gate.details.get("results", {})
        rows = []
        for index, probe in enumerate(probes):
            result = results.get(str(probe.id))
            if result is None:
                self._add(
                    "reform_coverage_smoke",
                    f"probe {probe.id}",
                    "error",
                    AUTHORITATIVE,
                    "the gate recorded no result for this probe",
                    "probe integrity",
                )
                continue
            if setup_error is None:
                row = self._smoke_row(
                    probe,
                    result,
                    recorder.baseline,
                    recorder.reforms[index],
                    row_map,
                )
            else:
                row = self._smoke_row(probe, result, None, None, None)
                row["decomposition"] = f"analysis not run: {setup_error}"
            reference = reference_results.get(str(probe.id))
            if reference is not None:
                try:
                    row["reference"] = reference_comparison(row, reference, probe=probe)
                except Exception as error:
                    row["reference"] = {
                        "error": f"{type(error).__name__}: {error} (the reference "
                        "row lacks a field the comparison reads)"
                    }
            rows.append(row)
            self._add(
                "reform_coverage_smoke",
                f"probe {probe.id}",
                "pass" if row["passed"] else "fail",
                row["authority"],
                row["authority_reason"],
                "raises",
            )
        return {
            "passed": gate.passed,
            "failures": list(gate.failures),
            "analysis_setup_error": setup_error,
            "reference_error": reference_error,
            "baseline_keys": len(plan),
            "reform_passes": scoring_record["reform_passes"],
            "reform_systems": scoring_record["reform_systems"],
            "probes": rows,
        }

    def _smoke_row(self, probe, result, baseline, reform_results, row_map):
        """The gate's verdict for one probe and, if it can be had, the design
        analysis behind its authority. A failure in that analysis is the
        probe tool's, not the release's: it leaves the standard error unset
        (so the verdict is informational) and names the error."""
        pool = self._receipt_probe(probe.id)
        take_all = bool(pool.get("certainty"))
        magnitude = signed_magnitude(result["effect"], probe.expected_sign)
        carriers = self.carriers_by_probe.get(str(probe.id), np.asarray([], np.int64))
        analysis: dict[str, Any] = {
            "measure_entity": None,
            "standard_error": None,
            "decomposition": "not attempted",
            "engine_weight_scale": None,
            "drawn_effect_households": None,
            "effective_variance_households": None,
            "certainty_effect_households": None,
            "noncarrier_effect": None,
            "noncarrier_effect_households": None,
        }
        try:
            if baseline is None:
                analysis["decomposition"] = "analysis not run"
            else:
                analysis.update(
                    self._smoke_analysis(
                        probe, result, baseline, reform_results, row_map, carriers
                    )
                )
        except Exception as error:  # the probe's own failure, not the release's
            analysis["decomposition"] = (
                f"analysis error ({type(error).__name__}: {error}); no standard error"
            )
            analysis["standard_error"] = None
        authority, reason = classify_probe(
            signed_magnitude=magnitude,
            floor=float(probe.min_abs_effect),
            standard_error=analysis["standard_error"],
            take_all=take_all,
            drawn_effect_households=analysis["drawn_effect_households"],
            effective_households=analysis["effective_variance_households"],
            noncarrier_effect_households=analysis["noncarrier_effect_households"],
            census=self.census,
            se_multiplier=self.se_multiplier,
            min_effective_households=self.min_effective_households,
        )
        return {
            "probe": str(probe.id),
            "period": int(result["period"]),
            "budget_measure": probe.budget_measure,
            "baseline_total": float(result["baseline_total"]),
            "reform_total": float(result["reform_total"]),
            "effect": float(result["effect"]),
            "min_abs_effect": float(probe.min_abs_effect),
            "expected_sign": probe.expected_sign,
            "signed_magnitude": magnitude,
            "margin_to_floor": magnitude - float(probe.min_abs_effect),
            "passed": bool(result["passed"]),
            **analysis,
            "pool_carrier_households": pool.get("carrier_households"),
            "expected_sampled_carriers": pool.get("expected_sampled_carriers"),
            "take_all": take_all,
            "sampled_carrier_households": int(len(carriers)),
            "authority": authority,
            "authority_reason": reason,
        }

    def _receipt_probe(self, probe_id) -> dict[str, Any]:
        """The receipt's record of one probe (empty if there is none, or if
        the receipt does not record probes)."""
        if self.receipt is None:
            return {}
        records = self.receipt.get("probes") or ()
        return next(
            (
                dict(record)
                for record in records
                if isinstance(record, Mapping)
                and str(record.get("probe")) == str(probe_id)
            ),
            {},
        )

    def _smoke_analysis(
        self, probe, result, baseline, reform_results, row_map, carriers
    ) -> dict[str, Any]:
        builder = self.builder
        key = (probe.budget_measure, int(result["period"]), None)
        effects, entity, decomposition = household_effects(
            baseline[key],
            reform_results[key],
            entity=self._resolve_entity(probe.budget_measure),
            row_map=row_map,
            entities=("person", *builder.US_SCHEMA.group_entities),
        )
        out: dict[str, Any] = {"measure_entity": entity, "decomposition": decomposition}
        if effects is None:
            return out
        out["engine_weight_scale"] = effects.weight_scale
        if self.design_problems:
            out["decomposition"] = (
                "the sample design did not verify against its receipt"
            )
            return out
        direction = 1.0 if probe.effect_direction == "reform_minus_baseline" else -1.0
        reconstructed = direction * float(effects.weighted.sum())
        if not math.isclose(
            reconstructed,
            float(result["effect"]),
            rel_tol=0.0,
            abs_tol=DECOMPOSITION_RTOL * effects.magnitude + 1e-6,
        ):
            out["decomposition"] = (
                f"per-household effects total {reconstructed!r}; the gate "
                f"scored {result['effect']!r}"
            )
            return out
        terms = self.design.variance_terms(effects.per_household())
        bearing = self.design.aligned(effects.unweighted) != 0.0
        out.update(
            standard_error=None if terms is None else math.sqrt(float(terms.sum())),
            effective_variance_households=effective_variance_households(terms),
            drawn_effect_households=int((bearing & ~self.design.certainty).sum()),
            certainty_effect_households=int((bearing & self.design.certainty).sum()),
            noncarrier_effect=direction
            * float(effects.weighted[~effects.weighted.index.isin(carriers)].sum()),
            noncarrier_effect_households=int(
                (
                    (effects.unweighted != 0.0)
                    & ~effects.unweighted.index.isin(carriers)
                ).sum()
            ),
        )
        return out

    # ---- 3. reform validation -----------------------------------------------

    def _validation_consumer(self):
        """Reform validation's consumer and how its in-sample rows are scored."""
        builder = self.builder
        if self.calibration_diagnostics is None:
            result = SimpleNamespace(
                diagnostics=[], problem=SimpleNamespace(targets=[])
            )
            in_sample = (
                "simulated on the subsample: no --calibration-diagnostics, so "
                "the release's in-sample rows (taken from its calibration fit, "
                "never simulated) cost one extra reform pass each here"
            )
        else:
            result = calibration_result_from_diagnostics(self.calibration_diagnostics)
            in_sample = (
                "taken from the build's calibration fit (--calibration-"
                "diagnostics), as the release does; full-scale values, not "
                "subsample estimates"
            )
        payload_for = builder._reform_validation_consumer(
            result=result, release_id=self._release_id()
        )
        return payload_for, in_sample

    def _validation(self) -> dict[str, Any]:
        builder = self.builder
        payload_for, in_sample = self._validation_consumer()
        scoring = self._scoring("reform_validation")
        plan = self.scoring_plan.baseline_plan("reform_validation")
        payload = payload_for(scoring.simulate)
        scoring_record = self.scorer.finish_consumer(scoring)
        builder.write_reform_validation(
            payload, self.out_dir / "reform_validation.json"
        )
        rows = payload.get("reforms", [])
        scored = [
            row
            for row in rows
            if (row.get("microcosm") or {}).get("budget_effect") is not None
        ]
        self._add(
            "reform_validation",
            "every reform scores through the batched scorer",
            "pass",
            AUTHORITATIVE,
            "the stage ran to completion; whether a reform raises does not "
            "depend on the sample, but its budget effects are weighted "
            "estimates (informational)",
            "raises",
        )
        record: dict[str, Any] = {
            "baseline_keys": len(plan),
            "baseline_plan_sha256": _plan_digest(plan),
            "reform_passes": scoring_record["reform_passes"],
            "reform_systems": scoring_record["reform_systems"],
            "rows": len(rows),
            "rows_with_budget_effect": len(scored),
            "in_sample_rows": in_sample,
        }
        if self.reference_validation is not None:
            record["reference"] = compare_reform_validation(
                payload, self.reference_validation
            )
        return record

    # ---- 4. demographics ------------------------------------------------------

    def _demographics(self) -> dict[str, Any]:
        builder = self.builder
        scoring = self._scoring("demographics")
        ages, weights = builder._demographics_consumer(scoring.simulate)
        self.scorer.finish_consumer(scoring)
        payload = builder.demographics_payload(
            ages, weights, period=builder.PERIOD, release_id=self._release_id()
        )
        payload["geography_coverage"] = builder.geography_coverage_payload(
            self.export_path
        )
        builder.write_demographics(payload, self.out_dir / "demographics.json")
        geography = payload["geography_coverage"]
        record: dict[str, Any] = {
            "total_population": payload["total_population"],
            "states": _geography_summary(geography["states"]),
            "congressional_districts": _geography_summary(
                geography["congressional_districts"]
            ),
        }
        self._add(
            "demographics",
            "age distribution and geography coverage",
            "pass",
            AUTHORITATIVE,
            "the stage scored ages through the batched scorer and read the "
            "geography counts; the age bands are weighted estimates",
            "raises",
        )
        scale = "" if self.census else "; unweighted record counts scale with p"
        for level in ("states", "congressional_districts"):
            summary = record[level]
            if summary is not None:
                self._add(
                    "demographics",
                    f"{level}: geographies under 50 / 100 household records",
                    f"{summary['n_under_50']} / {summary['n_under_100']}",
                    AUTHORITATIVE if self.census else INFORMATIONAL,
                    f"{summary['n_geographies']} geographies{scale}",
                    "diagnostic",
                )
        if self.source_export is not None:
            source = builder.geography_coverage_payload(self.source_export)
            record["source"] = {
                level: _geography_summary(source[level])
                for level in ("states", "congressional_districts")
            }
            for level in ("states", "congressional_districts"):
                summary = record["source"][level]
                if summary is not None:
                    self._add(
                        "demographics",
                        f"{level}: geographies under 50 / 100 household records "
                        "(source export)",
                        f"{summary['n_under_50']} / {summary['n_under_100']}",
                        AUTHORITATIVE,
                        f"settled on the source export: {summary['n_geographies']} "
                        "geographies",
                        "diagnostic",
                    )
            missing = sorted(
                set(source["states"]["counts"]) - set(geography["states"]["counts"])
            )
            record["states_without_sampled_records"] = missing
            self._add(
                "demographics",
                "states with source records but none sampled",
                "fail" if missing else "pass",
                INFORMATIONAL,
                f"{missing or 'none'}: such a state has zero support only in the "
                "subsample",
                "diagnostic",
            )
        return record

    # ---- 5. source coverage ---------------------------------------------------

    def _source_coverage(self) -> dict[str, Any]:
        builder = self.builder
        reproduced = "complete"
        if self.target_surface == builder.TARGET_SURFACE_FULL:
            active, surface_exclusions = builder._source_coverage_aliases(None)
        elif self.dropped_cd_targets is not None:
            active, surface_exclusions = builder._source_coverage_aliases(
                {
                    "mode": self.target_surface,
                    "dropped_congressional_district_targets": int(
                        self.dropped_cd_targets
                    ),
                }
            )
        else:
            # The alias sets do not depend on the count; only the reason text
            # names it, and only the build knows it.
            active = builder.DIRECT_ACTIVE_ALIASES
            surface_exclusions = {
                alias: (
                    "Not calibrated by this release: --target-surface "
                    f"{self.target_surface} dropped all congressional-district-"
                    "classified targets (the count is not known to the probe)."
                )
                for alias in builder.CONGRESSIONAL_DISTRICT_SOURCE_ALIASES
            }
            reproduced = "gate reproduced; the dropped-target count is not"
        coverage = builder.us_source_coverage_diagnostics(
            active_target_aliases=active,
            reviewed_exclusions={
                **builder._reviewed_exclusions(active),
                **surface_exclusions,
            },
        )
        coverage["fiscal_target_support_exclusions"] = [
            {"source_record_id": source_record_id, "reason": reason}
            for source_record_id, reason in sorted(
                builder.US_FISCAL_TARGET_SUPPORT_EXCLUSIONS.items()
            )
        ]
        coverage["probe_not_reproduced"] = [
            "fiscal_target_sources (needs the compiled target specs)",
            "congressional_district_vintage_crosswalk (build metadata)",
            f"{builder.US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY} (build receipt)",
        ]
        builder.write_us_source_coverage_diagnostics(
            coverage, self.out_dir / "us_source_coverage.json"
        )
        gate = coverage["gate"]
        self._add(
            "source_coverage",
            "source coverage gate",
            "pass" if gate["passed"] else "fail",
            AUTHORITATIVE,
            "does not read the dataset: " + ("; ".join(gate["failures"]) or "passed"),
            "recorded (surfaces at publish)",
        )
        return {
            "target_surface": self.target_surface,
            "reproduced": reproduced,
            "gate": gate,
        }


def probe_carrier_households(frame, binding_inputs, *, sampler) -> np.ndarray:
    """Households of ``frame`` with a nonzero value of any binding input.

    The sampler's support semantics (booleans count as 1, missing as 0); a
    leaf is read from the first entity table storing it.
    """
    union: list[np.ndarray] = []
    person = frame.table("person")
    for leaf in binding_inputs:
        for entity in frame.entities:
            table = frame.table(entity)
            if leaf not in table.columns:
                continue
            ids = None if entity == "person" else table[f"{entity}_id"].to_numpy()
            households = np.asarray(sampler.household_of_rows(entity, person, ids))
            nonzero = sampler.numeric_support_values(table[leaf]) != 0.0
            union.append(np.unique(households[nonzero]))
            break
    return np.unique(np.concatenate(union)) if union else np.asarray([], np.int64)


def probe_export(export_path, out_dir, **options) -> dict[str, Any]:
    """Run the probe on ``export_path``; see :class:`ExportProbe`."""
    return ExportProbe(export_path, out_dir, **options).run()


def _take_up_shares(payload: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(row["variable"]): float(row["take_up_share"])
        for row in payload["programs"]
        if row.get("take_up_share") is not None
    }


def _geography_summary(summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if summary is None:
        return None
    return {key: value for key, value in summary.items() if key != "counts"}


#: Verdict consequences about the probe itself rather than the release.
PROBE_CONSEQUENCES = ("probe integrity", "fidelity of this probe to the release")


def _summary(report: Mapping[str, Any], receipt) -> dict[str, Any]:
    failing = [row for row in report["verdicts"] if row["verdict"] in ("fail", "error")]
    probe_failures = [
        row for row in failing if row["release_consequence"] in PROBE_CONSEQUENCES
    ]
    failing = [row for row in failing if row not in probe_failures]
    summary: dict[str, Any] = {
        "probe_failures": probe_failures,
        "authoritative_failures": [
            row for row in failing if row["authority"] == AUTHORITATIVE
        ],
        "informational_failures": [
            row for row in failing if row["authority"] == INFORMATIONAL
        ],
        "stage_status": {
            name: record.get("status") for name, record in report["stages"].items()
        },
    }
    if receipt is not None:
        ratio = receipt["source"]["rows"]["household"] / max(
            1, receipt["selection"]["households"]
        )
        summary["full_scale_extrapolation"] = {
            "method": (
                "stage wall time x source households / sampled households: a "
                "rough linear extrapolation of the engine stages, not a "
                "measurement"
            ),
            "household_ratio": ratio,
            "wall_seconds": {
                name: round(record["timing"]["wall_seconds"] * ratio, 1)
                for name, record in report["stages"].items()
                if name
                in (
                    "open_scorer",
                    "reform_coverage_smoke",
                    "reform_validation",
                    "demographics",
                )
                and "timing" in record
            },
        }
    return summary


#: Files of a release directory (``releases/<release>/``, or an older build's
#: ``releases/<build id>/``) the probe reads.
REFERENCE_FILES = {
    "smoke": "reform_coverage_smoke.json",
    "validation": "reform_validation.json",
    "build_manifest": "build_manifest.json",
    "release_manifest": "release_manifest.json",
    "calibration_diagnostics": "calibration_diagnostics.json",
    "qrf_tail": "qrf_tail_concentration.json",
}


def resolve_target_surface(
    flag: str | None,
    dropped: int | None,
    release_manifest: Mapping[str, Any] | None,
    build_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The build's target surface: the flag, else the reference release
    manifest's ``target_surface_selection``, else, for a build not yet
    certified, its ``build_record.json``'s, else ``full``.

    A manifest in the build-folder layout (microcosm#1570) names its build in
    ``build`` and records the selection at its top level; one in the tagged
    layout records it in its ``build`` object. A build that has not been
    certified has no manifest; its record carries the selection under
    ``manifest`` (microcosm#1585 item 11, PR 4a).
    """
    build = None if release_manifest is None else release_manifest.get("build")
    tagged = isinstance(build, Mapping)
    details = build if tagged else release_manifest or {}
    selection = details.get("target_surface_selection")
    field = "build.target_surface_selection" if tagged else "target_surface_selection"
    source = f"reference release_manifest.json {field}"
    if release_manifest is None and build_record is not None:
        selection = (build_record.get("manifest") or {}).get("target_surface_selection")
        source = "reference build_record.json manifest.target_surface_selection"
        if not selection and flag is None:
            return {
                "mode": "full",
                "dropped_congressional_district_targets": dropped,
                "source": source,
            }
    if flag is not None:
        return {
            "mode": flag,
            "dropped_congressional_district_targets": dropped,
            "source": "--target-surface",
        }
    if selection:
        return {
            "mode": str(selection["mode"]),
            "dropped_congressional_district_targets": (
                dropped
                if dropped is not None
                else selection.get("dropped_congressional_district_targets")
            ),
            "source": source,
        }
    return {
        "mode": "full",
        "dropped_congressional_district_targets": dropped,
        "source": "default (no flag and no reference release manifest)",
    }


def reference_paths(
    release_dir: Path | None, **explicit: Path | None
) -> dict[str, Path | None]:
    """Each reference file: the explicit path, else the release directory's."""
    paths: dict[str, Path | None] = {}
    for key, filename in REFERENCE_FILES.items():
        path = explicit.get(key)
        if path is None and release_dir is not None:
            candidate = Path(release_dir) / filename
            path = candidate if candidate.exists() else None
        paths[key] = path
    return paths


def load_qrf_tail_register(path: Path) -> dict[str, str]:
    """A flat QRF tail list: a JSON object of ``column -> reason``.

    Each reason must be a non-empty string. The release builds no longer read
    such a file: they read the receipts of the committed list
    ``us/qrf_tail_reviewed_exclusions.json`` for their base. The probe keeps
    it to grade a candidate set of exclusions on an export.

    Raises:
        ValueError: If the file is not such an object.
    """

    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(
            f"QRF tail list {path} must be a JSON object of column -> reason."
        )
    register: dict[str, str] = {}
    for column, reason in payload.items():
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "Every QRF tail exclusion needs a non-empty reason; "
                f"{column!r} in {path} has {reason!r}."
            )
        register[str(column)] = reason
    return register


def _read_json(path: Path | None):
    return None if path is None else json.loads(Path(path).read_text())


def reference_build_record(release_dir: Path | None) -> Path | None:
    """The record of the build whose directory is the reference.

    A build writes ``build_record.json`` in its ``--out`` directory: one
    level above the build's own directory, ``build/``, and two above the
    release directory certification places the build in,
    ``releases/<release>/`` (microcosm#1585 item 11).
    """
    if release_dir is None:
        return None
    resolved = Path(release_dir).resolve()
    for root in (resolved.parent, resolved.parent.parent):
        candidate = root / "build_record.json"
        if candidate.is_file():
            return candidate
    return None


#: The stages that score the export on the engine, in ``_main``'s order.
ENGINE_STAGES = ("reform_coverage_smoke", "reform_validation", "demographics")


def post_export_worker_plan_for(
    stages: Sequence[str], builder=None, *, maximum_batch_size: int | None = None
):
    """Certification's post-export worker plan for a run of ``stages``, or
    ``None``.

    Read from ``MICROCOSM_POST_EXPORT_WORKERS`` and this machine as
    certification reads it (``_post_export_worker_plan_from_environment``),
    each worker planned for batches of up to ``maximum_batch_size``
    households (the probe's ``--batch-size``), and only when an engine stage
    runs: a probe of the frame-based stages alone chooses no workers, so it
    runs on any machine.
    """
    if not any(stage in ENGINE_STAGES for stage in stages):
        return None
    return (builder or load_builder())._post_export_worker_plan_from_environment(
        maximum_batch_size=maximum_batch_size
    )


def post_export_pool_for(post_export_workers, builder=None):
    """The pool ``post_export_workers`` starts, as certification starts it;
    ``None`` without a plan, or for a serial one."""
    if post_export_workers is None:
        return None
    return (builder or load_builder())._post_export_pooling(post_export_workers)


def probe_resource_plan(post_export_workers, *, batch_size: int | None) -> dict:
    """The probe's resource plan, which its report records (tracker task
    1.8 · 4): the budget its worker plan read, or this machine's for a probe
    of the frame-based stages alone, its ``--batch-size`` and the post-export
    workers it chose, if any.

    A probe of the frame-based stages alone reads no budget for its work, so
    a budget it cannot read (a setting above the machine's memory, say) is
    recorded as the plan's ``error`` and stops nothing; one with an engine
    stage has already stopped on it, as certification does.
    """
    from microcosm.build import host_resources
    from microcosm.build.resource_plan import (
        RESOURCE_PLAN_SCHEMA_VERSION,
        BatchSize,
        resource_plan,
    )

    batch = BatchSize("--batch-size", batch_size)
    if post_export_workers is None:
        try:
            budget = host_resources.resource_budget()
        except host_resources.HostResourcesError as error:
            return {
                "schema_version": RESOURCE_PLAN_SCHEMA_VERSION,
                "error": str(error),
                "batch_size": batch.record(),
            }
    else:
        budget = post_export_workers.budget
    return resource_plan(
        budget,
        batch_size=batch,
        post_export_workers=(
            None if post_export_workers is None else post_export_workers.record()
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export", type=Path, required=True, help="H5 to score")
    parser.add_argument("--out", type=Path, required=True, help="report directory")
    parser.add_argument(
        "--sample-receipt",
        type=Path,
        default=None,
        help="the sampler's receipt (default: sample_receipt.json beside "
        "--export; without one the probe refuses unless --census is given)",
    )
    parser.add_argument(
        "--source-export",
        type=Path,
        default=None,
        help="the sampled export, for settling verdicts (default: the receipt's)",
    )
    parser.add_argument(
        "--no-source-settlement",
        action="store_true",
        help="never read the source export",
    )
    parser.add_argument("--stages", default=",".join(STAGES))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--target-surface",
        default=None,
        help="the build's --target-surface (default: the reference release "
        "manifest's, else full)",
    )
    parser.add_argument(
        "--dropped-congressional-district-targets", type=int, default=None
    )
    parser.add_argument(
        "--reference-release-dir",
        type=Path,
        default=None,
        help="a full-size build's release directory (releases/<release>/, or "
        "an older build's releases/<build id>/): "
        "defaults --reference-smoke, --reference-validation, "
        "--reference-build-manifest and --calibration-diagnostics to its files. "
        "A build not yet certified works too, as its own build/ directory: "
        "its target surface then comes from the build_record.json in its "
        "--out directory. A build whose release gates failed is refused, "
        "unless it is certified at the evidence tier",
    )
    parser.add_argument(
        "--reference-smoke",
        type=Path,
        default=None,
        help="a full-size run's reform_coverage_smoke.json to compare against",
    )
    parser.add_argument(
        "--reference-validation",
        type=Path,
        default=None,
        help="a full-size run's reform_validation.json to compare against",
    )
    parser.add_argument(
        "--reference-build-manifest",
        type=Path,
        default=None,
        help="a full-size run's build_manifest.json, whose post_export_scoring "
        "plans the probe's must match",
    )
    parser.add_argument(
        "--calibration-diagnostics",
        type=Path,
        default=None,
        help="the build's calibration_diagnostics.json: reform validation then "
        "takes its in-sample rows from the fit, as the release does",
    )
    parser.add_argument("--se-multiplier", type=float, default=DEFAULT_SE_MULTIPLIER)
    parser.add_argument(
        "--min-effective-households",
        type=float,
        default=DEFAULT_MIN_EFFECTIVE_HOUSEHOLDS,
    )
    parser.add_argument(
        "--qrf-tail-register",
        type=Path,
        default=None,
        help="a JSON object of column -> reason to grade the QRF tail with "
        "(default: the reference qrf_tail_concentration.json's reviewed "
        "exclusions). A release reads the receipts the committed list "
        "us/qrf_tail_reviewed_exclusions.json holds for its base instead.",
    )
    parser.add_argument("--release-id", default=None)
    parser.add_argument(
        "--census",
        action="store_true",
        help="score --export as a full population (no sample receipt); "
        "without a receipt the probe refuses unless this is given",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=None,
        help="rows per chunked source read (default: sized from 128 MiB)",
    )
    args = parser.parse_args(argv)
    # A failed build keeps its H5 to be evaluated, which the probe may score
    # as --export, but it is no reference (microcosm#1585 item 11): neither
    # its directories nor any of its files given as one (review of #1681).
    # --calibration-diagnostics is the scored build's own fit, so a failed
    # build's goes with its export.
    # A sample build (--sample-receipt) ran on a sample of its base's
    # households, so it is no reference either (tracker task 1.9 · 2).
    for flag, reference in (
        ("--reference-release-dir", args.reference_release_dir),
        ("--reference-smoke", args.reference_smoke),
        ("--reference-validation", args.reference_validation),
        ("--reference-build-manifest", args.reference_build_manifest),
    ):
        sample_build = (
            None
            if reference is None
            else load_builder()._sample_build_holding(reference)
        )
        if sample_build is not None:
            parser.error(
                f"{flag} {reference} belongs to {sample_build}. A sample build "
                "can be scored as --export, but not taken as the reference."
            )
        failed = (
            None
            if reference is None
            else load_builder()._failed_build_holding(reference)
        )
        if failed is not None:
            parser.error(
                f"{flag} {reference} belongs to {failed}. A failed build can be "
                "scored as --export, but not taken as the reference."
            )

    receipt_path = args.sample_receipt
    if receipt_path is None:
        candidate = args.export.resolve().parent / "sample_receipt.json"
        receipt_path = candidate if candidate.exists() else None
    receipt = None if receipt_path is None else json.loads(receipt_path.read_text())
    references = reference_paths(
        args.reference_release_dir,
        smoke=args.reference_smoke,
        validation=args.reference_validation,
        build_manifest=args.reference_build_manifest,
        calibration_diagnostics=args.calibration_diagnostics,
    )
    surface = resolve_target_surface(
        args.target_surface,
        args.dropped_congressional_district_targets,
        _read_json(references["release_manifest"]),
        _read_json(reference_build_record(args.reference_release_dir)),
    )
    register = None
    if args.qrf_tail_register is not None:
        register = load_qrf_tail_register(args.qrf_tail_register)
    # As certification: pooled scoring unless MICROCOSM_POST_EXPORT_WORKERS
    # says serial; a bad setting, or a machine too small for one worker,
    # stops here, before the export is loaded.
    stages = tuple(stage.strip() for stage in args.stages.split(",") if stage)
    post_export_workers = post_export_worker_plan_for(
        stages, maximum_batch_size=args.batch_size
    )
    post_export_pooling = post_export_pool_for(post_export_workers)
    report = probe_export(
        args.export,
        args.out,
        sample_receipt=receipt,
        receipt_path=receipt_path,
        source_export=args.source_export,
        source_settlement=not args.no_source_settlement,
        stages=stages,
        batch_size=args.batch_size,
        target_surface=surface["mode"],
        target_surface_source=surface["source"],
        dropped_congressional_district_targets=surface[
            "dropped_congressional_district_targets"
        ],
        reference_smoke=_read_json(references["smoke"]),
        reference_validation=_read_json(references["validation"]),
        reference_build_manifest=_read_json(references["build_manifest"]),
        calibration_diagnostics=_read_json(references["calibration_diagnostics"]),
        reference_qrf_tail=_read_json(references["qrf_tail"]),
        qrf_tail_register=register,
        chunk_rows=args.chunk_rows,
        reference_paths={
            key: None if path is None else str(path) for key, path in references.items()
        },
        se_multiplier=args.se_multiplier,
        min_effective_households=args.min_effective_households,
        release_id=args.release_id,
        census=args.census,
        post_export_pooling=post_export_pooling,
        resource_plan=probe_resource_plan(
            post_export_workers, batch_size=args.batch_size
        ),
    )
    summary = report["summary"]
    print(
        f"[probe] {len(summary['authoritative_failures'])} authoritative and "
        f"{len(summary['informational_failures'])} informational release "
        f"failure(s), {len(summary['probe_failures'])} probe failure(s); "
        f"report {Path(args.out) / REPORT_FILENAME}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
