"""Modal app: run ``tools/run_uk_cut.py`` off this machine.

For when the build Mac is busy, short of disk or asleep. ``--build`` names the
UK build and has no default, so nobody starts the wrong one: ``national``
runs ``run_uk_cut.py all``, and ``local`` the local-area build,
``run_uk_cut.py local`` (``BUILDS``). The container clones microcosm at a
pushed commit on ``main``, syncs that commit's own lock with the ``uk``
extra, and runs the build's one command with its work directory on the
``microcosm-uk-cuts`` Modal volume, so fetched inputs and every step's outputs
survive the container and a rerun resumes.

The volume holds the UK Data Service survey files and everything built from
them. All of PolicyEngine is licensed to use those files, and only
PolicyEngine can sign in to its Modal workspace, so a build runs in any of the
workspace's environments (``docs/national-build-runbook.md``).

The build hands its uploads to the separately installed ``microcosm-emitter``
(microcosm#1410, #1460), which the runner's preflight starts to check write
access, and the workspace lock pins only its interface. So the image installs
the emitter on its own, at or above the release
``minimum_emitter_version.json`` names in the checkout that launches the app,
as the US Modal image does. The build enforces the minimum of the commit it
clones, so the plan refuses a commit whose minimum is higher than the
launching checkout's; launch from a checkout at or after the commit. As in the
US image, the image first drops the compromised eMudhra certificate
authorities (an upgraded CA store, a hash-pinned pip, uv 0.13.4 and a certifi
floor) before it downloads anything else.

Each container has 8 cores and no more, and up to 24 hours, on a machine Modal
does not interrupt: 96 GiB of memory for the national build, 128 GiB for the
local-area build. Before the build starts, it checks that a file on the volume
can be locked, a folder there renamed, a file there replaced by renaming
another over it, and an HDF5 file there written and read back, within 10
minutes, and it builds nothing otherwise. The build gets 23.5 of the 24 hours.
Then the container stops the build's process group, prints in its own log the
launch that goes on from the unfinished step, saves the volume, and exits 75.
The telemetry emitter, which runs in a session of its own, ends by itself
once the build has.

The local-area build stops once for a person's review when its first build
fails only checks a person may sign: it exits 6, and the container prints in
its own log how to copy that build back, put the review's folder on the
volume, and launch again at the sign-off's head commit
(``after_review_stop``). The review stays on a person's machine: drafting it
needs their login, the date and their reasons, and its pull request is the
review. The launch prints what the container printed after either stop, and
ends with the container's exit code.

Plan only (plain Python; contacts no Modal service and sends nothing; it
prints the container's size and price)::

    python tools/modal_uk_cut.py --build national --commit <sha on main> --label sat24

``modal run`` creates the app before its entrypoint runs, so it attaches the
credentials only when ``MICROCOSM_UK_CUT_MODAL_RUN=1`` says the run is
deliberate, and the entrypoint refuses a launch without it, or without
``--run``. Run (paid).
``HF_TOKEN``, the one credential a build needs, goes to Modal as an ephemeral
secret for this run only: Modal holds it for the run, but no named secret
keeps it::

    MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --build national --commit <sha> --label sat24 --run
    MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --build local --commit <sha> --label k5 --run

``--retry-spine`` and ``--checks`` (its values in one quoted argument, such
as ``--checks "build=enforce promotion=report"``) go on to either build;
``--retry-national`` and ``--re-resolve-reference`` to the national build;
``--retry-local-build`` and ``--gate-review-date`` to the local-area build.
The launch refuses an option of the other build, and ``--publish``
(``PUBLISH_REFUSED``): every finished build is verified, staged and uploaded.
The build refuses to start an unfinished step again without its option. Both
builds also get ``--require-collector-record``: the emitter's queue of
undelivered events goes with the container, so either build ends the run
with exit 2 when it became current before the collector accepted the record
of it, naming the command that sends the record again from a person's
machine.

Read a finished national build's receipt (with the launch's ``--env``, if it
had one; the local-area build writes none)::

    modal volume get microcosm-uk-cuts cuts/<label>-<sha9>/cut_receipt.json -
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from itertools import takewhile
from pathlib import Path
from typing import NamedTuple

import modal

APP_NAME = "microcosm-uk-cut"
VOLUME_NAME = "microcosm-uk-cuts"
WORK = "/work"
REPO_URL = "https://github.com/PolicyEngine/microcosm.git"
CHECKOUT = "/microcosm"
PYTHON_VERSION = "3.13"  # the version PR CI tests the lock with
# The compromised eMudhra (emSign) roots, whose intermediate keys were
# disclosed on 2026-10-20, are dropped as in the US Modal image
# (tools/modal_us_stage_plan.py, whose values the tests compare with these).
# uv verifies HTTPS against a CA list compiled into it, and 0.13.4 is the
# first release whose list drops them.
UV_VERSION = "0.13.4"
# Modal's cached debian_slim base carries pip 25.3, whose bundled certifi
# still contains emSign ECC Root CA - G3, so the image replaces it with this
# pip before downloading anything else. The wheel's sha256, as PyPI publishes
# it, not the connection, makes that one download authentic.
PIP_VERSION = "26.2.2"
PIP_WHEEL_SHA256 = "fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
PIP_BOOTSTRAP_REQUIREMENTS = "/tmp/pip-bootstrap.txt"
# The first certifi release without emSign ECC Root CA - G3, for the image's
# own Python, which Modal's client in the container runs on. Stated, since
# Modal reuses a cached layer while its definition is unchanged.
CERTIFI_MINIMUM_VERSION = "2026.10.19"
SHA = re.compile(r"^[0-9a-f]{40}$")
#: The launcher's opt-in for attaching credentials to a ``modal run``.
RUN_OPT_IN = "MICROCOSM_UK_CUT_MODAL_RUN"
#: The one credential a build needs.
CREDENTIAL = "HF_TOKEN"
#: The oldest emitter release a build starts, written once in microcosm-build's
#: package data (``MINIMUM_EMITTER_VERSION`` in
#: ``microcosm.build.telemetry_emitter``); read by its path, since the launcher
#: cannot import microcosm. ``plan`` also reads the cloned commit's copy.
MINIMUM_EMITTER_VERSION_PATH = (
    "packages/microcosm-build/src/microcosm/build/minimum_emitter_version.json"
)
MINIMUM_EMITTER_VERSION_FILE = (
    Path(__file__).resolve().parents[1] / MINIMUM_EMITTER_VERSION_PATH
)
EMITTER_RELEASE = re.compile(r"\d+\.\d+\.\d+")
#: Where the image installs the emitter command, outside the environment the
#: container syncs, and the variable through which the build's interface
#: finds it (the interface also searches PATH).
EMITTER_BIN_DIR = "/usr/local/bin"
EMITTER_COMMAND = f"{EMITTER_BIN_DIR}/microcosm-emitter"
EMITTER_COMMAND_ENV = "MICROCOSM_EMITTER_COMMAND"

#: The most Modal lets one function call run.
TIMEOUT_SECONDS = 24 * 3600
#: How long after the container starts the build is stopped, leaving the rest
#: of TIMEOUT_SECONDS to stop it, save the volume and say how to go on.
BUILD_TIME_LIMIT_SECONDS = 23 * 3600 + 30 * 60
#: How long the build's processes have after SIGTERM before SIGKILL: the
#: spine and national builds record their end when SIGTERM stops them.
STOP_GRACE_SECONDS = 60
#: How long the volume check may take: a mount that hangs would otherwise keep
#: the paid container until its timeout.
VOLUME_CHECK_TIMEOUT_SECONDS = 600
#: ``cut``'s exit code after the time limit stopped the build (sysexits'
#: EX_TEMPFAIL: launch again to go on).
TIME_LIMIT_EXIT_CODE = 75
#: ``cut``'s exit code when the volume failed its check and nothing was built
#: (sysexits' EX_IOERR).
VOLUME_CHECK_EXIT_CODE = 74
#: ``tools/run_uk_cut.py local``'s exit code when it stopped for a person's
#: review of its first build (``SIGNOFF_EXIT_CODE`` there), which the
#: container passes on.
REVIEW_STOP_EXIT_CODE = 6
#: The setting through which the build plans its memory and workers with the
#: container's size, not the size of Modal's whole machine, in the form the US
#: runner gives its stages (``tool_environment`` in
#: ``tools/modal_us_stage_plan.py``; read by ``microcosm.build.host_resources``).
MODAL_RESOURCES_ENV = "MICROCOSM_MODAL_RESOURCES"
# Modal's list prices, as the US runner states them
# (tools/modal_us_stage_plan.py, whose values the tests compare with these):
# per core and per GiB of memory, each second, times three on a machine Modal
# does not interrupt.
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
NONPREEMPTIBLE_PRICE_MULTIPLIER = 3.0


class Build(NamedTuple):
    """A UK build the command runs: its ``tools/run_uk_cut.py`` command, its
    container, and the launch's options for it."""

    #: What ``--build`` calls it.
    name: str
    #: The ``tools/run_uk_cut.py`` command that runs it.
    command: str
    #: The class name the build reports for its container.
    resource_class: str
    #: The container's cores, which are also its limit: without one Modal lets
    #: the container use, and bills, 16 cores above the request.
    cores: float
    #: The container's memory. It has no limit, as in the US runner: a
    #: container that passes one is ended at once.
    memory_mib: int
    #: The option the build needs to start each of these steps again when an
    #: attempt was left unfinished; it starts any other step again by itself.
    restart_options: Mapping[str, str]
    #: The launch's options that go on to the build, besides ``--commit``,
    #: ``--label`` and ``--run``; the launch refuses the others.
    launch_options: frozenset[str]
    #: Whether the build stops for a person's review of its first build
    #: (REVIEW_STOP_EXIT_CODE); a launch at the review's commit then goes on
    #: in that build's run folder (``run_folder``).
    stops_for_review: bool

    def hourly_usd(self) -> float:
        """The container's list price for an hour."""

        per_second = (
            self.cores * CPU_USD_PER_CORE_SECOND
            + self.memory_mib / 1024 * MEMORY_USD_PER_GIB_SECOND
        )
        return per_second * 3600 * NONPREEMPTIBLE_PRICE_MULTIPLIER


# Both containers are ones Modal does not interrupt: Modal interrupts an
# ordinary container about 0.67 times an hour (the US runbook), and an
# interrupted step starts again.
#
# The national build. On 19 December 2026 a build on a 32 GB Mac took 2.5
# hours without its scoring and certification (33 minutes for the spine, 45 for
# the dry run and 70 for the calibration). Modal took 2.2 to 3.9 times a Mac's
# time on US stages (#1645), so a whole build takes about 7 to 12 hours, which
# 10 hours would not surely cover. The spine used 3.9 cores on average and the
# calibration 1.0, so 8 cores. The largest measured peak was 37.3 GiB, but
# those of the score and the certification were not measured, so 96 GiB.
#
# The local-area build. On 19 December 2026 its first build on a 32 GB Mac
# peaked at 87.1 GiB, and a US step needed up to 24 GB more on Modal than on a
# Mac, so 128 GiB, with the national build's 8 cores. Its spine took 2 hours
# 14 minutes on the Mac (9 December), its first build 8 hours 32 minutes and
# its second 50 minutes, so the whole build takes 26 to 45 hours on Modal, in
# up to three launches. Its solve is its longest step, 5 hours 45 minutes on
# the Mac, so 12.7 to 22.4 hours on Modal, and it can't be saved halfway: it
# has to fit in one launch's 23.5 hours (docs/national-build-runbook.md).
BUILDS = {
    build.name: build
    for build in (
        Build(
            name="national",
            command="all",
            resource_class="uk-national",
            cores=8.0,
            memory_mib=96 * 1024,
            restart_options={
                "reference": "--re-resolve-reference",
                "spine": "--retry-spine",
                "national-dry-run": "--retry-national",
                "national": "--retry-national",
            },
            launch_options=frozenset(
                {
                    "--retry-spine",
                    "--retry-national",
                    "--re-resolve-reference",
                    "--checks",
                }
            ),
            stops_for_review=False,
        ),
        Build(
            name="local",
            command="local",
            resource_class="uk-local",
            cores=8.0,
            memory_mib=128 * 1024,
            restart_options={
                "dense-spine": "--retry-spine",
                "local-build-1": "--retry-local-build",
                "local-build-2": "--retry-local-build",
            },
            # It refuses --re-resolve-reference: its second build repeats the
            # first's reference.
            launch_options=frozenset(
                {
                    "--retry-spine",
                    "--retry-local-build",
                    "--gate-review-date",
                    "--checks",
                }
            ),
            stops_for_review=True,
        ),
    )
}
#: The options every later launch of a build keeps, as the launch was given
#: them: without them the next launch would check the second build on another
#: date, or make a build current that this launch's checks would not.
KEPT_OPTIONS = ("--gate-review-date", "--checks")
#: The local-area build's folders in its run folder (``CutPaths.local_build(1)``
#: and ``CutPaths.local_signoff`` in ``tools/run_uk_cut.py``): its first build,
#: and the review's draft that its second build stands on.
BUILD_1_FOLDER = "local-build-1"
REVIEW_FOLDER = "local-signoff"
#: The steps of the local-area build's state file that ``run_folder`` reads
#: (``local_cut_paths`` in ``tools/run_uk_cut.py``): the first build, with its
#: commit; the stop for the review; and the second build, with the commit it
#: runs at.
BUILD_1_STEP = "local-build-1"
REVIEW_STOP_STEP = "local-signoff"
BUILD_2_STEP = "local-build-2"
#: The option with which the local-area build continues a run whose second
#: build started at another commit (``local_cut_paths``'s ``retry``).
RETRY_LOCAL_BUILD = "--retry-local-build"
#: Why ``--publish`` is refused by name (as Project 18's 3.1 · 6 has it).
PUBLISH_REFUSED = (
    "--publish is refused: a run uploads every finished build itself, after "
    "verifying and staging it, and makes it the release's current build when "
    "its verification report allows it; leave the option out, or pass "
    "--checks promotion=skip to upload it without making it current."
)
#: Where the commands after a review stop put a run's first build and its
#: review on the operator's machine: outside every git checkout, since the
#: drafter refuses to write into one and the survey files must never be
#: committed.
OPERATOR_REVIEW_FOLDER = "~/microcosm-uk-review"
#: A placeholder in a printed command, which the operator replaces.
PLACEHOLDER = re.compile(r"<[^<>\s]+>")
#: Each environment of the workspace has its own volume.
ENVIRONMENT_ADVICE = (
    "If you launched with --env, add the same --env to the launch below, "
    "before the file name, and to each modal volume command: in another "
    "environment the build would start from the beginning."
)
#: What certification's assembly writes that certification refuses to write
#: over (``certify_uk_build`` in ``tools/certify_build.py``), under the build
#: folder: the release folder and the calibration weights beside the dataset.
ASSEMBLED_RELEASE_FOLDER = "releases/microcosm-uk-2024-25-national"
ASSEMBLED_WEIGHTS = "artifacts/microcosm_uk_2024_25_calibration.npz"
#: The format of the times the build's state file records.
STATE_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
#: Run by the build environment's Python, whose h5py the build writes its
#: HDF5 files with (the image's own Python has none), on the volume's mount,
#: ``sys.argv[1]``. It works in a temporary folder there, which it removes.
#: The build locks files with ``flock`` (the Logbook, the stage profiles),
#: renames folders to move an unfinished attempt aside, and replaces files by
#: renaming a new one over them (its state file, its record of verified inputs).
VOLUME_CHECK_SCRIPT = """
import fcntl, os, sys, tempfile

import h5py
import numpy

with tempfile.TemporaryDirectory(prefix=".volume-check-", dir=sys.argv[1]) as folder:
    with open(os.path.join(folder, "lock"), "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    before = os.path.join(folder, "before")
    after = os.path.join(folder, "after")
    os.mkdir(before)
    open(os.path.join(before, "file"), "w").close()
    os.rename(before, after)
    if not os.path.isfile(os.path.join(after, "file")):
        raise SystemExit("a renamed folder lost its file")
    with open(os.path.join(after, "file.tmp"), "w") as new_file:
        new_file.write("new")
    os.replace(os.path.join(after, "file.tmp"), os.path.join(after, "file"))
    with open(os.path.join(after, "file")) as replaced:
        if replaced.read() != "new":
            raise SystemExit("a file renamed over another kept the old contents")
    written = numpy.arange(1024, dtype="float64")
    h5_path = os.path.join(after, "check.h5")
    with h5py.File(h5_path, "w") as h5_file:
        h5_file.create_dataset("values", data=written)
    with h5py.File(h5_path, "r") as h5_file:
        read_back = h5_file["values"][()]
    if not numpy.array_equal(read_back, written):
        raise SystemExit("an HDF5 file read back other values")
print(
    "volume check: a file locked, a folder renamed, a file replaced, "
    "an HDF5 file written and read back"
)
"""


def pip_bootstrap_command() -> str:
    """The shell step that replaces the base's pip before any package download.

    ``--require-hashes`` refuses any file whose sha256 is not
    ``PIP_WHEEL_SHA256``, whatever index or certificate answers the request.
    """

    requirement = f"pip=={PIP_VERSION} --hash=sha256:{PIP_WHEEL_SHA256}"
    path = shlex.quote(PIP_BOOTSTRAP_REQUIREMENTS)
    return (
        f"printf '%s\\n' {shlex.quote(requirement)} > {path}"
        f" && python -m pip install --require-hashes --no-deps -r {path}"
        f" && rm {path}"
    )


def _minimum_release(text: str, source: str) -> str:
    """The release a ``minimum_emitter_version.json`` text names; ``source`` names it."""

    try:
        data = json.loads(text)
    except ValueError as error:
        raise SystemExit(
            f"cannot read the emitter's minimum release from {source} "
            f"({type(error).__name__})."
        ) from None
    version = data.get("minimum_emitter_version") if isinstance(data, dict) else None
    if not isinstance(version, str) or EMITTER_RELEASE.fullmatch(version) is None:
        raise SystemExit(f'{source} must hold {{"minimum_emitter_version": "X.Y.Z"}}.')
    return version


def minimum_emitter_version() -> str:
    """The oldest emitter release a build starts, as the launching checkout says.

    Refuses a ``MINIMUM_EMITTER_VERSION_FILE`` that is missing or does not
    hold ``{"minimum_emitter_version": "X.Y.Z"}``.
    """

    path = MINIMUM_EMITTER_VERSION_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"cannot read the emitter's minimum release from {path} "
            f"({type(error).__name__})."
        ) from None
    return _minimum_release(text, str(path))


def emitter_requirement() -> str:
    """What the image installs: at least the oldest emitter release a build starts."""

    return f"microcosm-emitter>={minimum_emitter_version()}"


def commit_minimum_emitter_version(commit: str) -> str | None:
    """The oldest emitter release the build at ``commit`` starts.

    ``None`` when the commit has no ``minimum_emitter_version.json``: commits
    before microcosm#1522 kept an older minimum in code. Refuses a commit
    whose tree or file git cannot read here: ``git show`` exits 128 alike
    for a missing path and an unreadable commit, so ``git ls-tree``, which
    lists nothing for a missing path, tells them apart first.
    """

    checkout = Path(__file__).resolve().parents[1]
    listed = subprocess.run(
        ["git", "ls-tree", "--name-only", commit, "--", MINIMUM_EMITTER_VERSION_PATH],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0:
        raise SystemExit(
            f"cannot read {commit[:9]}'s tree here (git ls-tree exited "
            f"{listed.returncode}); fetch it, then plan again."
        )
    if not listed.stdout.strip():
        return None
    shown = subprocess.run(
        ["git", "show", f"{commit}:{MINIMUM_EMITTER_VERSION_PATH}"],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode != 0:
        raise SystemExit(
            f"cannot read {MINIMUM_EMITTER_VERSION_PATH} at {commit[:9]} here "
            f"(git show exited {shown.returncode}); fetch it, then plan again."
        )
    return _minimum_release(
        shown.stdout, f"{MINIMUM_EMITTER_VERSION_PATH} at {commit[:9]}"
    )


def _release_order(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _secrets() -> list[modal.Secret]:
    # The launcher attaches the credential only to a deliberate run: modal run
    # sends the app's secrets before the entrypoint can refuse. In the
    # container the environment carries the same values the launcher passed, so
    # the dependency lists agree.
    if modal.is_local() and os.environ.get(RUN_OPT_IN) != "1":
        return []
    token = os.environ.get(CREDENTIAL)
    return [modal.Secret.from_dict({CREDENTIAL: token})] if token else []


def _image() -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version=PYTHON_VERSION)
        # Naming ca-certificates upgrades the base's CA store, which git and
        # the standard library's ssl module read, to the distribution's
        # current release, without the eMudhra roots.
        .apt_install("git", "build-essential", "libhdf5-dev", "ca-certificates")
        # Before the base's pip downloads anything else.
        .run_commands(pip_bootstrap_command())
        .pip_install(f"uv=={UV_VERSION}", f"certifi>={CERTIFI_MINIMUM_VERSION}")
        .env(
            {
                "UV_LINK_MODE": "copy",
                "PYTHONDONTWRITEBYTECODE": "1",
                # The image's Python meets the lock and the emitter.
                "UV_PYTHON_DOWNLOADS": "never",
                EMITTER_COMMAND_ENV: EMITTER_COMMAND,
            }
        )
    )
    if modal.is_local():
        # The newest release at or above the minimum when Modal first builds
        # this step; Modal reuses the layer while the minimum is unchanged.
        # Running its version fails the image build if the command cannot run.
        image = image.run_commands(
            f"UV_TOOL_BIN_DIR={EMITTER_BIN_DIR} uv tool install "
            f"{shlex.quote(emitter_requirement())}",
            f"{EMITTER_COMMAND} version",
        )
    return image


image = _image()
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _sh(argv: list[str], **kwargs) -> None:
    print("$", " ".join(argv), flush=True)
    subprocess.run(argv, check=True, **kwargs)


def _without_credential(env: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in env.items() if key != CREDENTIAL}


def modal_resources_setting(build: Build) -> str:
    """``build``'s container size, as MODAL_RESOURCES_ENV gives it to the build."""

    return json.dumps(
        {
            "class": build.resource_class,
            "cpu": build.cores,
            "cpu_limit": build.cores,
            "memory_mib": build.memory_mib,
        }
    )


def _check_volume(python: str) -> str | None:
    """Why the volume can't hold the build (VOLUME_CHECK_SCRIPT, run by
    ``python``), or ``None`` when it can."""

    try:
        checked = subprocess.run(
            [python, "-I", "-c", VOLUME_CHECK_SCRIPT, WORK],
            env=_without_credential(dict(os.environ)),
            capture_output=True,
            text=True,
            check=False,
            timeout=VOLUME_CHECK_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"the check did not end within {VOLUME_CHECK_TIMEOUT_SECONDS} seconds"
    if checked.returncode == 0:
        print(checked.stdout.strip(), flush=True)
        return None
    lines = (checked.stderr or checked.stdout).strip().splitlines()
    return lines[-1] if lines else f"the check exited {checked.returncode}"


def _signal_group(group: int, signal_number: int) -> None:
    try:
        os.killpg(group, signal_number)
    except ProcessLookupError:
        pass  # no process of the group is left


def _group_alive(group: int) -> bool:
    """Whether any process is left in ``group`` (as ``process_group_alive`` in
    ``tools/modal_us_stage_plan.py`` checks)."""

    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _run_build(argv: list[str], env: dict[str, str], deadline: float) -> int | None:
    """Run the build in a process group of its own until it ends or until
    ``deadline`` (``time.monotonic()``).

    Returns its exit code, or ``None`` when the deadline came first: then every
    process of the group gets SIGTERM, and whatever is left once the group is
    empty or STOP_GRACE_SECONDS later gets SIGKILL.
    """

    build = subprocess.Popen(argv, cwd=CHECKOUT, env=env, process_group=0)
    try:
        return build.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pass
    print(
        f"[time limit] {BUILD_TIME_LIMIT_SECONDS / 3600:g} hours have passed; "
        "stopping the build",
        flush=True,
    )
    _signal_group(build.pid, signal.SIGTERM)
    give_up = time.monotonic() + STOP_GRACE_SECONDS
    # The build's own process ends at once; the steps it started may take a
    # moment to record their end. poll() collects the build's process, which
    # would otherwise keep the group alive.
    while time.monotonic() < give_up:
        if build.poll() is not None and not _group_alive(build.pid):
            break
        time.sleep(0.2)
    _signal_group(build.pid, signal.SIGKILL)
    build.wait()
    return None


def build_folder(work: str | Path, commit: str, label: str) -> Path:
    """The build folder ``tools/run_uk_cut.py`` makes in ``work``
    (``CutPaths.cut``)."""

    return Path(work) / "cuts" / f"{label}-{commit[:9]}"


def _running_steps(state_path: Path) -> list[tuple[str, str]]:
    """``(started_at, step)`` for each step the build's state file
    (``Runner.record`` in ``tools/run_uk_cut.py``) marks as running."""

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    steps = state.get("steps") if isinstance(state, dict) else None
    if not isinstance(steps, dict):
        return []
    return [
        (str(record.get("started_at", "")), name)
        for name, record in steps.items()
        if isinstance(record, dict) and record.get("status") == "running"
    ]


def _unfinished_step(state_path: Path, started_after: str | None) -> str | None:
    """The step the build's state file marks as running, the one started last
    if an earlier stop left another so marked; ``None`` without one.

    With ``started_after`` (a STATE_TIME_FORMAT time), only a step started
    then or later counts: one an earlier launch left marked running, which
    that launch's successor finished without marking it done, is not this
    launch's unfinished step.
    """

    running = _running_steps(state_path)
    if started_after is not None:
        running = [entry for entry in running if entry[0] >= started_after]
    return max(running)[1] if running else None


def _restart_options(
    state_path: Path,
    step: str | None,
    started_after: str | None,
    given_options: Sequence[str],
    restart_options: Mapping[str, str],
) -> list[str]:
    """The restart options the next launch needs, from the build's
    ``restart_options``.

    The option ``step``, this launch's unfinished step, needs; then each
    option this launch was given for a step an earlier launch left marked
    running and this launch did not run: either it never reached the step,
    which is still unfinished, or it found the step finished and skipped it,
    and then ``--retry-spine`` and ``--retry-national`` do nothing. An option
    nobody gave is never added for such a step: the step may be finished
    (``_unfinished_step``), and ``--re-resolve-reference`` would set a
    finished reference aside.
    """

    options = [restart_options[step]] if step in restart_options else []
    if started_after is None:
        return options
    not_reached = {
        name for started, name in _running_steps(state_path) if started < started_after
    }
    for name, option in restart_options.items():
        if name in not_reached and option in given_options and option not in options:
            options.append(option)
    return options


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    """Whether commit ``ancestor`` is ``descendant`` or one of its ancestors,
    in the container's clone, which has the whole history."""

    checked = subprocess.run(
        ["git", "-C", CHECKOUT, "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        check=False,
    )
    return checked.returncode == 0


def _state_steps(state_path: Path) -> dict:
    """The steps a build's state file records, empty without any."""

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    steps = state.get("steps") if isinstance(state, dict) else None
    return steps if isinstance(steps, dict) else {}


def _step_field(steps: Mapping, step: str, field: str) -> object:
    record = steps.get(step)
    return record.get(field) if isinstance(record, dict) else None


def _build_1_commit(state_path: Path) -> str | None:
    """The commit the local-area build's state file records for its first
    build, ``None`` without one."""

    commit = _step_field(_state_steps(state_path), BUILD_1_STEP, "commit")
    return commit if isinstance(commit, str) and SHA.match(commit) else None


def _continued_build_1(
    state_path: Path, commit: str, *, retry: bool = False
) -> str | None:
    """The first build's commit, when a launch at ``commit`` goes on in the
    run whose state file this is: its first build stopped for the review, and
    its second build has not started, or runs at ``commit``, or, with
    ``retry`` (``--retry-local-build``), started at another commit and didn't
    finish. ``None`` otherwise."""

    steps = _state_steps(state_path)
    if not isinstance(steps.get(REVIEW_STOP_STEP), dict):
        return None
    if _step_field(steps, BUILD_2_STEP, "checkout_commit") not in (None, commit):
        if not retry or _step_field(steps, BUILD_2_STEP, "status") == "done":
            return None
    return _build_1_commit(state_path)


def run_folder(
    build: Build,
    work: str | Path,
    commit: str,
    label: str,
    *,
    is_ancestor: Callable[[str, str], bool] | None = None,
    retry: bool = False,
) -> Path:
    """The folder in ``work`` where ``build`` of ``commit`` named ``label``
    keeps its files.

    The national build's is always its commit's (``build_folder``). The
    local-area build's second build runs at a later commit, the sign-off's
    head, in its first build's folder, as ``local_cut_paths`` in
    ``tools/run_uk_cut.py`` finds it. Of the label's folders, it is the one
    whose name ends in its first build's commit, whose first build stopped
    for the review, whose second build has not started or runs at
    ``commit``, or with ``retry`` (the launch's ``--retry-local-build``)
    started elsewhere and didn't finish (``_continued_build_1``), and whose
    first build's commit is ``commit`` or an ancestor of it. With none, or
    where the build refuses (more than one, or a second build unfinished at
    another commit without ``retry``), the commit's own folder: a refused
    build prints neither text that names the folder. ``is_ancestor``
    defaults to git in the container's clone (``_is_ancestor``).
    """

    own = build_folder(work, commit, label)
    cuts = Path(work) / "cuts"
    if not build.stops_for_review or not cuts.is_dir():
        return own
    descends = is_ancestor or _is_ancestor
    name = re.compile(rf"{re.escape(label)}-[0-9a-f]{{9}}")
    matches = [
        folder
        for folder in sorted(cuts.iterdir())
        if folder.is_dir()
        and name.fullmatch(folder.name)
        and (first := _continued_build_1(folder / "state.json", commit, retry=retry))
        is not None
        and first[:9] == folder.name[-9:]
        and (first == commit or descends(first, commit))
    ]
    return matches[0] if len(matches) == 1 else own


def _kept_options(
    given_options: Sequence[str], keep: Iterable[str] = KEPT_OPTIONS
) -> list[str]:
    """Each option of ``keep`` that ``given_options`` hold, with its value as
    the launch takes it: ``--checks``'s modes, given to the build one by one,
    in one value."""

    given = list(given_options)
    kept: list[str] = []
    for option in keep:
        if option in given:
            values = takewhile(
                lambda token: not token.startswith("--"),
                given[given.index(option) + 1 :],
            )
            kept += [option, " ".join(values)]
    return kept


def _command_text(tokens: Iterable[str]) -> str:
    """A shell command of ``tokens``, each quoted but a PLACEHOLDER."""

    return " ".join(
        token if PLACEHOLDER.fullmatch(token) else shlex.quote(token)
        for token in tokens
    )


def launch_command(
    commit: str,
    label: str,
    *,
    build: str,
    options: Sequence[str] = (),
) -> str:
    """The paid launch of ``build`` of ``commit`` named ``label``."""

    return _command_text(
        [
            f"{RUN_OPT_IN}=1",
            "modal",
            "run",
            "--detach",
            "tools/modal_uk_cut.py",
            "--build",
            build,
            "--commit",
            commit,
            "--label",
            label,
            "--run",
            *options,
        ]
    )


def how_to_go_on(
    work: str | Path,
    commit: str,
    label: str,
    *,
    build: str,
    container_started_at: str | None = None,
    given_options: Sequence[str] = (),
) -> str:
    """What to do after the time limit stopped ``build`` in ``work``.

    The launch that goes on, with the options this launch was given that
    every launch keeps (KEPT_OPTIONS), then the restart options it needs
    (``_restart_options``): only a step started at or after
    ``container_started_at`` counts as this launch's unfinished step
    (``_unfinished_step``), and of ``given_options``, the options this launch
    was given, those for such steps it did not run are passed on. After a
    stop in the certification's assembly, first the files certification
    refuses to write over, which a person moves aside. The volume is the
    launch's own environment's, so the text says to use that again.
    """

    entry = BUILDS[build]
    work = Path(work)
    folder = run_folder(
        entry, work, commit, label, retry=RETRY_LOCAL_BUILD in given_options
    )
    state_path = folder / "state.json"
    step = _unfinished_step(state_path, container_started_at)
    restart = _restart_options(
        state_path, step, container_started_at, given_options, entry.restart_options
    )
    launch = launch_command(
        commit,
        label,
        build=build,
        options=[*_kept_options(given_options), *restart],
    )
    stopped = (
        f"The build reached its time limit of {BUILD_TIME_LIMIT_SECONDS / 3600:g} "
        "hours "
        + (f"in its step {step!r}" if step else "while none of its steps ran")
        + f". Its files are on the volume {VOLUME_NAME}, in the Modal environment "
        f"this launch ran in. {ENVIRONMENT_ADVICE}"
    )
    if step == "certify":
        assembled = [
            path
            for path in (folder / ASSEMBLED_RELEASE_FOLDER, folder / ASSEMBLED_WEIGHTS)
            if path.exists() or path.is_symlink()
        ]
        if assembled:
            listing = "\n".join(f"  {path.relative_to(work)}" for path in assembled)
            return (
                f"{stopped} Certification had begun to assemble the release, and "
                "refuses to write over what it assembled, so copy each of these "
                "paths from the volume to your machine, then delete it from the "
                "volume "
                '(docs/national-build-runbook.md, "Running the UK build on '
                'Modal"):\n' + listing + "\nThen launch again:\n  " + launch
            )
    return f"{stopped} To go on from where it stopped, launch again:\n  {launch}"


def after_review_stop(
    work: str | Path,
    commit: str,
    label: str,
    *,
    given_options: Sequence[str] = (),
) -> str:
    """What to do after the local-area build of ``commit`` stopped for a
    person's review of its first build (REVIEW_STOP_EXIT_CODE).

    Copy the first build to the operator's machine, draft the review there in
    a checkout of the first build's commit, open its pull request from a
    branch of that commit, put the draft on the volume, and, once the pull
    request has merged with a merge commit, launch again at the sign-off's
    head commit (docs/uk-dense-release-assembly-runbook-762.md, "The sign-off
    PR"), with a review date the operator picks in the range the draft
    printed. That launch keeps this one's ``--checks``; its
    ``--gate-review-date`` is the new review's. The commands name the run
    folder the build used (``run_folder``), which a launch at the sign-off's
    head shares with the first build.
    """

    folder = run_folder(
        BUILDS["local"], work, commit, label, retry=RETRY_LOCAL_BUILD in given_options
    )
    run = folder.name
    first = _build_1_commit(folder / "state.json") or commit
    review = f"{OPERATOR_REVIEW_FOLDER}/{run}"
    build_1 = f"{review}/{BUILD_1_FOLDER}"
    signoff = f"{review}/{REVIEW_FOLDER}"
    on_volume = f"cuts/{run}"
    launch = launch_command(
        "<sha>",
        label,
        build="local",
        options=[
            "--gate-review-date",
            "<YYYY-MM-DD>",
            *_kept_options(given_options, keep=("--checks",)),
        ],
    )
    return "\n".join(
        [
            "The local-area build stopped for a person's review of its first "
            f"build (exit {REVIEW_STOP_EXIT_CODE}). Its files are on the volume "
            f"{VOLUME_NAME}, in the Modal environment this launch ran in. Only "
            "someone who may read the UK survey files copies them back: the "
            "first build's folder holds data built from them. " + ENVIRONMENT_ADVICE,
            "The build's own message, earlier in the container's log (modal app "
            "logs <app ID>), names the checks that failed, those the sign-off "
            "PR signs by hand, and why a later launch stopped again (not yet: "
            "...). Its drafter command names the container's folders: use the "
            "one in step 2. Until its second build starts, this run takes over every "
            "later local-area launch of this label at a descendant of its "
            "first build's commit; to give it up instead, launch the next "
            "build with another --label.",
            "1. Copy the first build to your machine, outside every git checkout "
            "(skip this step if you copied this first build after an earlier "
            "stop and it hasn't run again since; delete your copy first if it "
            "has, since modal volume get refuses to write over files already there):",
            f"  mkdir -p {review}",
            f"  modal volume get {VOLUME_NAME} {on_volume}/{BUILD_1_FOLDER} {review}",
            "2. In a checkout of the first build's commit, "
            f"{first}, draft the review with these folders, then commit "
            "its patch on a branch from that commit and open its pull request "
            '(docs/uk-dense-release-assembly-runbook-762.md, "The sign-off '
            'PR"):',
            "  uv run --no-sync python tools/draft_uk_dense_signoff.py "
            f"--run-dir {build_1} --approved-by <login> --approved-on "
            f"<YYYY-MM-DD> --gate-clock <review date> --out {signoff}",
            "   Put the draft on the volume, after deleting the folder an earlier "
            f"review left there, if any (modal volume rm -r {VOLUME_NAME} "
            f"{on_volume}/{REVIEW_FOLDER}):",
            f"  modal volume put {VOLUME_NAME} {signoff} {on_volume}/{REVIEW_FOLDER}",
            "3. Merge the pull request with a merge commit, which keeps its "
            "head commit in main's history. Then launch again at that head "
            "commit, the sign-off's head, not at the merge commit, with the "
            "review date you gave the drafter, or another in the range the "
            "draft printed and not later than today (UTC), which the build "
            "refuses:",
            f"  {launch}",
        ]
    )


def _container_options(build: Build) -> dict:
    """The Modal function options of ``build``'s container: the same image,
    volume and credential for both builds."""

    return {
        "image": image,
        "volumes": {WORK: volume},
        "secrets": SECRETS,
        "cpu": (build.cores, build.cores),
        "memory": build.memory_mib,
        "timeout": TIMEOUT_SECONDS,
        "nonpreemptible": True,
    }


def _build_in_container(
    build: str, commit: str, label: str, extra: Sequence[str]
) -> tuple[int, str | None]:
    """Clone at ``commit``, sync, check the volume, and run ``build`` with its
    state on the volume for at most BUILD_TIME_LIMIT_SECONDS.

    Returns the build's exit code and the text printed for the operator,
    ``None`` when none was. VOLUME_CHECK_EXIT_CODE when the volume failed its
    check and nothing was built; TIME_LIMIT_EXIT_CODE when the time limit
    stopped the build, with how to go on (``how_to_go_on``);
    REVIEW_STOP_EXIT_CODE when the local-area build stopped for the review,
    with what to do then (``after_review_stop``). The text is printed in the
    container's log before the volume is saved, which can fail.
    """

    entry = BUILDS[build]
    deadline = time.monotonic() + BUILD_TIME_LIMIT_SECONDS
    started_at = datetime.now(UTC).strftime(STATE_TIME_FORMAT)
    _sh(["git", "clone", "--quiet", REPO_URL, CHECKOUT])
    _sh(["git", "-C", CHECKOUT, "checkout", "--quiet", commit])
    python = f"{CHECKOUT}/.venv/bin/python"
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": f"{CHECKOUT}/.venv"}
    # The sync installs third-party packages and needs no credential.
    _sh(
        ["uv", "sync", "--all-packages", "--locked", "--extra", "uk"],
        cwd=CHECKOUT,
        env=_without_credential(env),
    )
    problem = _check_volume(python)
    if problem is not None:
        print(
            f"REFUSED: the volume {VOLUME_NAME} cannot hold the build "
            f"({problem}); nothing was built.",
            flush=True,
        )
        return VOLUME_CHECK_EXIT_CODE, None
    env[MODAL_RESOURCES_ENV] = modal_resources_setting(entry)
    argv = [
        python,
        "tools/run_uk_cut.py",
        entry.command,
        "--label",
        label,
        "--work-dir",
        WORK,
        # A volume reports no meaningful free space.
        "--min-free-gb",
        "0",
        # The emitter's queue of undelivered events goes with the container.
        "--require-collector-record",
        *extra,
    ]
    told = None
    try:
        code = _run_build(argv, env, deadline)
        if code is None:
            told = how_to_go_on(
                WORK,
                commit,
                label,
                build=build,
                container_started_at=started_at,
                given_options=extra,
            )
        elif code == REVIEW_STOP_EXIT_CODE and entry.stops_for_review:
            told = after_review_stop(WORK, commit, label, given_options=extra)
        if told is not None:
            print(told, flush=True)
    finally:
        volume.commit()
    return (TIME_LIMIT_EXIT_CODE if code is None else code), told


#: Made once, so both containers carry the same secret.
SECRETS = _secrets()


@app.function(**_container_options(BUILDS["national"]))
def cut(commit: str, label: str, extra: list[str]) -> tuple[int, str | None]:
    """The national build, ``tools/run_uk_cut.py all``
    (``_build_in_container``)."""

    return _build_in_container("national", commit, label, extra)


@app.function(**_container_options(BUILDS["local"]))
def cut_local(commit: str, label: str, extra: list[str]) -> tuple[int, str | None]:
    """The local-area build, ``tools/run_uk_cut.py local``
    (``_build_in_container``)."""

    return _build_in_container("local", commit, label, extra)


def container_summary(build: str) -> str:
    """``build``'s container size and its price, as ``plan`` prints them."""

    entry = BUILDS[build]
    memory_gib = entry.memory_mib // 1024
    hourly = entry.hourly_usd()
    extra_gib_hour = MEMORY_USD_PER_GIB_SECOND * 3600 * NONPREEMPTIBLE_PRICE_MULTIPLIER
    return (
        f"container: {entry.cores:g} cores and no more, {memory_gib} GiB, up to "
        f"{TIMEOUT_SECONDS // 3600} hours on a machine Modal does not interrupt; "
        f"the build stops after {BUILD_TIME_LIMIT_SECONDS / 3600:g} hours\n"
        f"price: ${hourly:.2f} an hour, at most "
        f"${hourly * TIMEOUT_SECONDS / 3600:.2f} for one launch, plus "
        f"${extra_gib_hour:.3f} an hour for each GiB the build uses above "
        f"{memory_gib} GiB"
    )


def _build_entry(build: str) -> Build:
    """``build`` from BUILDS; refuses a name it does not have."""

    if build not in BUILDS:
        raise SystemExit(
            f"--build must be one of {', '.join(BUILDS)}, not {build!r}; "
            "nothing was built."
        )
    return BUILDS[build]


def refuse_other_builds_options(build: str, given: Iterable[str]) -> None:
    """Refuse, before anything starts, the options in ``given`` that ``build``
    does not take."""

    entry = _build_entry(build)
    for option in given:
        if option in entry.launch_options:
            continue
        others = [
            other.name for other in BUILDS.values() if option in other.launch_options
        ]
        raise SystemExit(
            f"--build {build} takes no {option}"
            + (f" ({option} is for --build {', '.join(others)})" if others else "")
            + "; nothing was built."
        )


def plan(commit: str, label: str, *, build: str) -> list[str]:
    """Check a build's commit and label, print the plan, and name missing
    credentials.

    Contacts no Modal service, so planning sends nothing anywhere.
    """

    entry = _build_entry(build)
    if not SHA.match(commit):
        raise SystemExit("--commit must be a full 40-character sha on main.")
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,40}$", label):
        raise SystemExit("--label must be a short name (letters, digits, . _ -).")
    on_main = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "origin/main"],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    if on_main.returncode != 0:
        raise SystemExit(
            f"{commit} is not on origin/main here (git fetch first); Modal cuts "
            "build only from main."
        )
    # The image installs this checkout's minimum and the build enforces the
    # commit's, so a higher one at the commit would stop preflight in the
    # paid container, where the emitter's upgrade advice cannot be followed.
    image_minimum = minimum_emitter_version()
    commit_minimum = commit_minimum_emitter_version(commit)
    if commit_minimum is not None and (
        _release_order(commit_minimum) > _release_order(image_minimum)
    ):
        raise SystemExit(
            f"{commit[:9]} needs microcosm-emitter>={commit_minimum}, but this "
            f"checkout's image installs microcosm-emitter>={image_minimum}, which "
            "the build's preflight would refuse; launch from a checkout at or "
            f"after {commit[:9]}."
        )
    missing = [] if os.environ.get(CREDENTIAL) else [CREDENTIAL]
    print(
        f"{entry.name} build (tools/run_uk_cut.py {entry.command}) of {label} at "
        f"{commit[:9]} on Modal; "
        f"work dir {VOLUME_NAME}:{WORK}; emitter microcosm-emitter>={image_minimum}; "
        f"missing credentials: {missing or 'none'}"
    )
    print(container_summary(entry.name))
    return missing


def _review_date(given: str) -> None:
    """Refuse a ``--gate-review-date`` that is not a date as YYYY-MM-DD, or
    that is later than today's date in the container, which is UTC: the
    build refuses a review date that hasn't come yet."""

    try:
        review_date = date.fromisoformat(given)
    except ValueError:
        given_is_a_date = False
    else:
        given_is_a_date = re.fullmatch(r"\d{4}-\d{2}-\d{2}", given) is not None
    if not given_is_a_date:
        raise SystemExit(
            f"--gate-review-date must be a date as YYYY-MM-DD, not {given!r}; "
            "nothing was built."
        )
    today = datetime.now(UTC).date()
    if review_date > today:
        raise SystemExit(
            f"--gate-review-date {given} is later than today ({today}, UTC), "
            "which the build refuses; nothing was built."
        )


@app.local_entrypoint()
def main(
    commit: str,
    label: str,
    build: str,
    run: bool = False,
    publish: bool = False,
    retry_spine: bool = False,
    retry_national: bool = False,
    re_resolve_reference: bool = False,
    retry_local_build: bool = False,
    gate_review_date: str = "",
    checks: str = "",
) -> None:
    opted_in = os.environ.get(RUN_OPT_IN) == "1"
    if publish:
        raise SystemExit(PUBLISH_REFUSED + " Nothing was built.")
    if not run or not opted_in:
        raise SystemExit(
            "modal run is only for a deliberate, paid run: set "
            f"{RUN_OPT_IN}=1 and pass --run. To plan, run "
            "`python tools/modal_uk_cut.py --build <national|local> "
            "--commit <sha> --label <label>`, which contacts no Modal service."
            + (
                f" The credentials in this environment were already sent to "
                f"Modal ({RUN_OPT_IN}=1); nothing was built."
                if opted_in
                else ""
            )
        )
    flags = [
        option
        for option, given in (
            ("--retry-spine", retry_spine),
            ("--retry-national", retry_national),
            ("--re-resolve-reference", re_resolve_reference),
            ("--retry-local-build", retry_local_build),
        )
        if given
    ]
    valued = [
        option
        for option, given in (
            ("--gate-review-date", gate_review_date),
            ("--checks", checks),
        )
        if given
    ]
    refuse_other_builds_options(build, [*flags, *valued])
    if gate_review_date:
        _review_date(gate_review_date)
    missing = plan(commit, label, build=build)
    if missing:
        raise SystemExit(
            f"give {', '.join(missing)} to this command (VAR=… modal run …), "
            "not exported to the shell, then --run again."
        )
    extra = [
        *flags,
        *(["--gate-review-date", gate_review_date] if gate_review_date else []),
        *(["--checks", *checks.split()] if checks else []),
    ]
    if build == "local":
        code, told = cut_local.remote(commit, label, extra)
    else:
        code, told = cut.remote(commit, label, extra)
    if told is not None:
        print(told, flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plan a UK build on Modal.")
    parser.add_argument("--build", required=True, choices=sorted(BUILDS))
    parser.add_argument("--commit", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--checks",
        default="",
        help="tools/run_uk_cut.py's --checks values, in one quoted argument",
    )
    parser.add_argument("--publish", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.publish:
        parser.error(PUBLISH_REFUSED)
    plan(options.commit, options.label, build=options.build)
    print(
        "Plan only. To build (paid): "
        + launch_command(
            options.commit,
            options.label,
            build=options.build,
            options=["--checks", options.checks] if options.checks else [],
        )
    )
