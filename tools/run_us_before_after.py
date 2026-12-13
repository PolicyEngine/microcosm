#!/usr/bin/env python3
"""Run the 5% national run at two commits on one sample, and compare them.

Usage::

    python tools/run_us_before_after.py run --settings ROUTE_A_ENV \\
        --before COMMIT --after COMMIT --out DIR [--threads N] \\
        [--reuse-before RUN_ROOT] [--absolute-tolerance A] [--relative-tolerance R]

    python tools/run_us_before_after.py side --settings ROUTE_A_ENV \\
        --commit COMMIT --side-root DIR [--threads N] [--sample-from RUN_ROOT]

``side`` runs one commit's 5% national run: that commit's own
``tools/route_a/route_a.sh --sample``, from the worktree route_a.sh uses for
the commit (``$WT_ROOT/microcosm-route-a-<first 12 digits>``, made here if it
is missing), with ``RUN_ROOT`` set to ``--side-root``. The settings it runs
with, ``<side root>/route_a.env``, read the operator's ``ROUTE_A_ENV`` and
then set the commit, the run folder, ``STOP_BEFORE_RELEASE=0`` and, with
``--sample-from``, the sample
another side drew (``SAMPLE_DRAWN_RECEIPT`` and ``SAMPLE_DRAWN_SHA``, with that
sample's base, fraction and seed), which route_a.sh checks and builds on
without drawing one. Every thread variable route_a.sh's stages read
(``MICROCOSM_THREADS`` and those ``tools/us_build_thread_environment.py``
fills) holds one count, ``--threads``, by default the smaller of the CPU
count and 16. ``<side root>/before_after_side.json`` records the commit, the
count, the variables, the operating system, CPU architecture and CPU model,
and route_a.sh's exit code. A commit whose route_a.sh has no sample mode, or
no drawn-sample setting when one is needed, is refused before anything is
made: run a branch of that commit that carries them.

``run`` runs the before commit in ``DIR/before``, then the after commit in
``DIR/after`` on the before side's sample, with one thread count, and
compares them with ``tools/compare_us_sample_builds.py`` into
``DIR/comparison``. With ``--reuse-before``, a finished run of the before
commit is compared instead of a new one; its thread count, read from its
build record, is the after side's unless ``--threads`` names it, and a
side record naming another operating system or CPU architecture is refused
before the after side runs.

Exit codes: ``side`` exits 0 when route_a.sh finished with a build (exit 0,
or 3 for a build that failed its release checks, and
``ROUTE_A_SAMPLED.json`` written), 1 when it did not, and 2 when the side
was refused. ``run`` exits with the comparison's code (0 identical, 1
different, 2 refused) and 2 when a side did not finish. Either exits 2 on
an error it did not expect.

Running a side starts the 5% national run: a data build. It needs the
inputs the operator's settings name and stays within a 32 GB machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from modal_us_stage_plan import git_environment  # noqa: E402
from us_build_thread_environment import (  # noqa: E402
    FILLED_VARIABLES,
    NUMEXPR_DEFAULT_MAXIMUM,
    NUMEXPR_MAXIMUM_VARIABLE,
    THREAD_SETTING,
)

del sys.path[0]

SIDE_RECORD_FILENAME = "before_after_side.json"
SIDE_RECORD_KIND = "microcosm_us_before_after_side"
SAMPLED_RECORD_FILENAME = "ROUTE_A_SAMPLED.json"
SIDE_SETTINGS_FILENAME = "route_a.env"
DRIVER = Path("tools") / "route_a" / "route_a.sh"
#: route_a.sh's exit code for a build that failed its release checks.
DRIVER_RELEASE_CHECKS_FAILED = 3
#: The comparison's folder under --out, and the report files
#: compare_us_sample_builds.py writes there.
COMPARISON_FOLDER = "comparison"
COMPARISON_REPORT_FILENAMES = ("comparison.json", "comparison.md")

EXIT_FINISHED = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2


class SideRefusedError(Exception):
    """A side or run that cannot start, and why."""


# --- Settings, commits and worktrees ------------------------------------------


def read_settings(settings: Path) -> tuple[Path, Path]:
    """The checkout and the worktree folder the operator's settings name."""

    if not settings.is_file():
        raise SideRefusedError(f"no settings file at {settings}")
    script = 'set +u; . "$1" >/dev/null; printf "%s\\n%s\\n" "${MAIN-}" "${WT_ROOT-}"'
    result = subprocess.run(
        ["bash", "-c", script, "settings", str(settings)],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = result.stdout.splitlines()
    if result.returncode != 0 or len(lines) != 2 or not all(lines):
        raise SideRefusedError(
            f"{settings} does not set MAIN and WT_ROOT: {result.stderr.strip()}"
        )
    return Path(lines[0]), Path(lines[1])


def _git(repository: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repository), *arguments],
        env=git_environment(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )


def resolve_commit(main: Path, commit: str) -> str:
    """The full digest of ``commit`` in ``main``, fetching once if needed."""

    for attempt in range(2):
        found = _git(main, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
        if found.returncode == 0:
            return found.stdout.strip()
        if attempt == 0:
            _git(main, "fetch", "--quiet", "origin")
    raise SideRefusedError(
        f"commit {commit} is not in {main}, even after git fetch origin"
    )


def check_driver(main: Path, commit: str, *, drawn_sample: bool) -> None:
    """Refuse a commit whose route_a.sh cannot run this side."""

    shown = _git(main, "show", f"{commit}:{DRIVER.as_posix()}")
    if shown.returncode != 0:
        raise SideRefusedError(f"commit {commit} has no {DRIVER}")
    if not re.search(r"^\s*--sample\)", shown.stdout, flags=re.MULTILINE):
        raise SideRefusedError(
            f"commit {commit}'s {DRIVER} has no --sample mode: run a branch of "
            "that commit that carries it (see tools/route_a/README.md)"
        )
    if drawn_sample and "SAMPLE_DRAWN_RECEIPT" not in shown.stdout:
        raise SideRefusedError(
            f"commit {commit}'s {DRIVER} cannot build on another run's sample "
            "(it has no SAMPLE_DRAWN_RECEIPT setting): run a branch of that "
            "commit that carries it (see tools/route_a/README.md)"
        )


def ensure_worktree(main: Path, worktree_root: Path, commit: str) -> Path:
    """The worktree route_a.sh uses for ``commit``, made if missing."""

    worktree = worktree_root / f"microcosm-route-a-{commit[:12]}"
    if worktree.exists():
        head = _git(worktree, "rev-parse", "HEAD").stdout.strip()
        if head != commit:
            raise SideRefusedError(
                f"{worktree} exists but is at {head or 'no commit'}, not {commit}"
            )
        return worktree
    worktree_root.mkdir(parents=True, exist_ok=True)
    added = _git(main, "worktree", "add", "--detach", str(worktree), commit)
    if added.returncode != 0:
        raise SideRefusedError(
            f"git worktree add {worktree} {commit} failed: {added.stderr.strip()}"
        )
    return worktree


# --- Threads and the machine ----------------------------------------------------


def default_threads() -> int:
    return min(os.cpu_count() or 1, 16)


def thread_environment(count: int) -> dict[str, str]:
    """Every thread variable a stage reads, holding ``count``."""

    variables = {THREAD_SETTING: str(count)}
    variables.update({name: str(count) for name in FILLED_VARIABLES})
    if count > NUMEXPR_DEFAULT_MAXIMUM:
        variables[NUMEXPR_MAXIMUM_VARIABLE] = str(count)
    return variables


def side_environment(base: Mapping[str, str], count: int) -> dict[str, str]:
    environment = git_environment(base)
    # numexpr runs one thread when its maximum is below the count, so a
    # caller's own maximum is dropped unless the count needs a larger one.
    environment.pop(NUMEXPR_MAXIMUM_VARIABLE, None)
    environment.update(thread_environment(count))
    return environment


def cpu_model() -> str:
    """The CPU's model name, as the operating system reports it."""

    if platform.system() == "Darwin":
        found = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        if found.returncode == 0 and found.stdout.strip():
            return found.stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            name, _, value = line.partition(":")
            if name.strip() in ("model name", "Model") and value.strip():
                return value.strip()
    return platform.processor() or "unknown"


def host() -> dict[str, str]:
    return {
        "operating_system": platform.system(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model(),
    }


# --- One side -------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def drawn_sample_settings(sample_from: Path) -> dict[str, str]:
    """The settings that make route_a.sh build on another side's sample."""

    record_path = sample_from / SAMPLED_RECORD_FILENAME
    if not record_path.is_file():
        raise SideRefusedError(
            f"{sample_from} has no {SAMPLED_RECORD_FILENAME}: it is not the "
            "RUN_ROOT of a finished `route_a.sh --sample` run"
        )
    record = _read_json(record_path)
    names = {
        "SAMPLE_BASE_H5": "sampled_base_h5",
        "SAMPLE_BASE_SHA": "sampled_base_sha256",
        "SAMPLE_FRACTION": "sample_fraction",
        "SAMPLE_SEED": "sample_seed",
        "SAMPLE_DRAWN_RECEIPT": "sample_receipt",
        "SAMPLE_DRAWN_SHA": "sample_sha256",
    }
    missing = [field for field in names.values() if record.get(field) in (None, "")]
    if missing:
        raise SideRefusedError(f"{record_path} does not record {', '.join(missing)}")
    return {setting: str(record[field]) for setting, field in names.items()}


def write_side_settings(
    side_root: Path,
    settings: Path,
    *,
    commit: str,
    drawn: Mapping[str, str],
) -> Path:
    lines = [
        "# Written by tools/run_us_before_after.py for one side of a",
        "# before-and-after comparison: the operator's settings, then this side's.",
        "# shellcheck source=/dev/null",
        f". {shlex.quote(str(settings.resolve()))}",
        f"COMMIT={commit}",
        "PREFLIGHT_COMMIT=",
        # A side always runs to the build; stopping before the release
        # leaves nothing to compare.
        "STOP_BEFORE_RELEASE=0",
        f"RUN_ROOT={shlex.quote(str(side_root))}",
        *(f"{name}={shlex.quote(value)}" for name, value in drawn.items()),
    ]
    path = side_root / SIDE_SETTINGS_FILENAME
    path.write_text("\n".join(lines) + "\n")
    return path


def check_earlier_attempt(side_root: Path, commit: str, threads: int) -> None:
    """Refuse to resume a side folder another commit or thread count ran in."""

    path = side_root / SIDE_RECORD_FILENAME
    if not path.is_file():
        return
    earlier = _read_json(path)
    if earlier.get("commit") != commit:
        raise SideRefusedError(
            f"{side_root} holds a run of commit {earlier.get('commit')}, not "
            f"{commit}: use another side folder"
        )
    if earlier.get("threads") != threads:
        raise SideRefusedError(
            f"{side_root} holds a run with {earlier.get('threads')} threads, not "
            f"{threads}: use another side folder, or the same thread count"
        )


def run_side(
    *,
    settings: Path,
    commit: str,
    side_root: Path,
    threads: int,
    sample_from: Path | None,
    environment: Mapping[str, str] = os.environ,
) -> int:
    """Run one commit's 5% national run; refuses with :class:`SideRefusedError`."""

    main, worktree_root = read_settings(settings)
    full = resolve_commit(main, commit)
    side_root = side_root.resolve()
    drawn = drawn_sample_settings(sample_from.resolve()) if sample_from else {}
    check_driver(main, full, drawn_sample=bool(drawn))
    check_earlier_attempt(side_root, full, threads)
    worktree = ensure_worktree(main, worktree_root, full)
    side_root.mkdir(parents=True, exist_ok=True)
    side_settings = write_side_settings(side_root, settings, commit=full, drawn=drawn)
    run_environment = side_environment(environment, threads)
    run_environment["ROUTE_A_ENV"] = str(side_settings)
    record: dict[str, Any] = {
        "kind": SIDE_RECORD_KIND,
        "schema_version": 1,
        "commit": full,
        "threads": threads,
        "thread_environment": thread_environment(threads),
        "host": host(),
        "worktree": str(worktree),
        "settings": str(settings.resolve()),
        "side_settings": str(side_settings),
        "sample_from": str(sample_from.resolve()) if sample_from else None,
        "route_a_exit_code": None,
    }
    record_path = side_root / SIDE_RECORD_FILENAME
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    print(
        f"side {full[:12]}: route_a.sh --sample in {side_root} with {threads} threads"
    )
    finished = subprocess.run(
        ["bash", str(worktree / DRIVER), "--sample"],
        cwd=worktree,
        env=run_environment,
        check=False,
    )
    record["route_a_exit_code"] = finished.returncode
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    if finished.returncode not in (0, DRIVER_RELEASE_CHECKS_FAILED):
        print(
            f"side {full[:12]}: route_a.sh exited {finished.returncode}; see "
            f"{side_root / 'route_a.log'}",
            file=sys.stderr,
        )
        return EXIT_FAILED
    if not (side_root / SAMPLED_RECORD_FILENAME).is_file():
        print(
            f"side {full[:12]}: route_a.sh exited {finished.returncode} without "
            f"writing {side_root / SAMPLED_RECORD_FILENAME}, so it built nothing "
            "to compare",
            file=sys.stderr,
        )
        return EXIT_FAILED
    if finished.returncode == DRIVER_RELEASE_CHECKS_FAILED:
        print(
            f"side {full[:12]}: the build failed its release checks (route_a.sh "
            "exit 3); its files are compared all the same"
        )
    return EXIT_FINISHED


# --- Both sides -----------------------------------------------------------------


def check_reused_run_machine(run_root: Path) -> None:
    """Refuses a reused run whose side record names another system.

    The comparison would refuse it too, but only after the after side ran.
    A run with no side record is left to the comparison's thread check.
    """

    record_path = run_root / SIDE_RECORD_FILENAME
    if not record_path.is_file():
        return
    recorded = _read_json(record_path).get("host")
    recorded = recorded if isinstance(recorded, dict) else {}
    here = host()
    for key, name in (
        ("operating_system", "operating system"),
        ("architecture", "CPU architecture"),
    ):
        if recorded.get(key) != here[key]:
            raise SideRefusedError(
                f"the reused before run ran on {name} {recorded.get(key)!r}, and "
                f"this machine's is {here[key]!r}: the builds' bytes can differ "
                "between them, so the comparison would refuse the two runs"
            )


def reused_run_threads(run_root: Path, before_commit: str) -> int:
    """The thread count a finished before run's calibration recorded."""

    record_path = run_root / SAMPLED_RECORD_FILENAME
    if not record_path.is_file():
        raise SideRefusedError(
            f"{run_root} has no {SAMPLED_RECORD_FILENAME}: it is not the "
            "RUN_ROOT of a finished `route_a.sh --sample` run"
        )
    sampled = _read_json(record_path)
    if sampled.get("build_commit") != before_commit:
        raise SideRefusedError(
            f"{run_root} is a run of commit {sampled.get('build_commit')}, not the "
            f"before commit {before_commit}"
        )
    build_record_path = Path(str(sampled.get("build_record", "")))
    if not build_record_path.is_file():
        raise SideRefusedError(
            f"{run_root}'s build record {build_record_path} is missing"
        )
    build_record = _read_json(build_record_path)
    manifest = build_record.get("manifest")
    runtime = (
        manifest.get("calibration_runtime") if isinstance(manifest, dict) else None
    )
    count = runtime.get("torch_num_threads") if isinstance(runtime, dict) else None
    if not isinstance(count, int) or count < 1:
        raise SideRefusedError(
            f"{build_record_path} does not record its calibration's thread count "
            "(manifest.calibration_runtime.torch_num_threads)"
        )
    return count


def run_both(arguments: argparse.Namespace) -> int:
    settings: Path = arguments.settings
    out: Path = arguments.out.resolve()
    # An earlier comparison's report would read as this run's if this run
    # ends before it compares anything.
    for name in COMPARISON_REPORT_FILENAMES:
        (out / COMPARISON_FOLDER / name).unlink(missing_ok=True)
    main, _ = read_settings(settings)
    before_commit = resolve_commit(main, arguments.before)
    after_commit = resolve_commit(main, arguments.after)
    if arguments.reuse_before is not None:
        before_root = arguments.reuse_before.resolve()
        recorded = reused_run_threads(before_root, before_commit)
        check_reused_run_machine(before_root)
        if arguments.threads is not None and arguments.threads != recorded:
            raise SideRefusedError(
                f"the reused before run's calibration ran with {recorded} threads, "
                f"not --threads {arguments.threads}: leave --threads out to use "
                f"{recorded}"
            )
        threads = recorded
        check_driver(main, after_commit, drawn_sample=True)
    else:
        threads = arguments.threads or default_threads()
        check_driver(main, before_commit, drawn_sample=False)
        check_driver(main, after_commit, drawn_sample=True)
        # Both folders are checked before the before side builds for hours.
        check_earlier_attempt(out / "after", after_commit, threads)
        before_root = out / "before"
        code = run_side(
            settings=settings,
            commit=before_commit,
            side_root=before_root,
            threads=threads,
            sample_from=None,
        )
        if code != EXIT_FINISHED:
            print("the before side did not finish; nothing compared", file=sys.stderr)
            return EXIT_REFUSED
    after_root = out / "after"
    code = run_side(
        settings=settings,
        commit=after_commit,
        side_root=after_root,
        threads=threads,
        sample_from=before_root,
    )
    if code != EXIT_FINISHED:
        print("the after side did not finish; nothing compared", file=sys.stderr)
        return EXIT_REFUSED
    sys.path.insert(0, str(TOOLS))
    try:
        from compare_us_sample_builds import main as compare
    finally:
        del sys.path[0]
    options = ["--out", str(out / COMPARISON_FOLDER)]
    if arguments.absolute_tolerance is not None:
        options += ["--absolute-tolerance", str(arguments.absolute_tolerance)]
    if arguments.relative_tolerance is not None:
        options += ["--relative-tolerance", str(arguments.relative_tolerance)]
    return compare([str(before_root), str(after_root), *options])


# --- Command line ---------------------------------------------------------------


def _positive_int(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise argparse.ArgumentTypeError(f"not a positive whole number: {text!r}")
    return int(text)


def _tolerance(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from error
    if not value >= 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(
            f"a tolerance must be a finite number of at least 0, not {text}"
        )
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the 5% national run at two commits on one sample, and compare them."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    side = commands.add_parser("side", help="run one commit's 5%% national run")
    side.add_argument(
        "--settings", type=Path, required=True, help="the operator's route_a.env"
    )
    side.add_argument("--commit", required=True, help="the commit to run")
    side.add_argument(
        "--side-root", type=Path, required=True, help="this side's RUN_ROOT"
    )
    side.add_argument(
        "--threads",
        type=_positive_int,
        default=None,
        help="the one thread count for every thread variable (default: the smaller of the CPU count and 16)",
    )
    side.add_argument(
        "--sample-from",
        type=Path,
        default=None,
        help="the RUN_ROOT of a finished run whose sample this side builds on",
    )
    both = commands.add_parser("run", help="run two commits and compare them")
    both.add_argument(
        "--settings", type=Path, required=True, help="the operator's route_a.env"
    )
    both.add_argument("--before", required=True, help="the before commit")
    both.add_argument("--after", required=True, help="the after commit")
    both.add_argument(
        "--out",
        type=Path,
        required=True,
        help="folder for before/, after/ and comparison/",
    )
    both.add_argument(
        "--threads",
        type=_positive_int,
        default=None,
        help="the one thread count for every thread variable (default: the smaller of the CPU count and 16)",
    )
    both.add_argument(
        "--reuse-before",
        type=Path,
        default=None,
        help="the RUN_ROOT of a finished run of the before commit, compared instead of a new one",
    )
    both.add_argument(
        "--absolute-tolerance",
        type=_tolerance,
        default=None,
        help="passed to the comparison: for diagnosis only",
    )
    both.add_argument(
        "--relative-tolerance",
        type=_tolerance,
        default=None,
        help="passed to the comparison: for diagnosis only",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "side":
            return run_side(
                settings=arguments.settings,
                commit=arguments.commit,
                side_root=arguments.side_root,
                threads=arguments.threads or default_threads(),
                sample_from=arguments.sample_from,
            )
        return run_both(arguments)
    except SideRefusedError as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as error:  # noqa: BLE001 - exit 1 is kept for differences
        print(
            f"stopped, nothing compared: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
