"""Modal app: run ``tools/run_uk_cut.py`` off this machine.

For when the build Mac is busy, short of disk or asleep. The container
clones microcosm at a pushed commit on ``main``, syncs that commit's own
lock with the ``uk`` extra, and runs the same one command with its work
directory on the ``microcosm-uk-cuts`` Modal volume, so fetched inputs and
every step's outputs survive the container and a rerun resumes.

The app and its volume are in the Modal environment ``microcosm-uk``
(``UK_ENVIRONMENT``): a part of the workspace with its own apps, logs,
secrets and volumes, which only the people named in it can open, and the
workspace's owners and managers. The volume holds the UK Data Service survey
files and everything built from them, so a launch in any other environment is
refused and gets no token. Anthony Volk decided on 2026-12-24 that our terms
for these files cover Modal (``docs/national-build-runbook.md``).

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

The container has 8 cores and no more, 96 GiB of memory and up to 24 hours,
on a machine Modal does not interrupt. Before the build starts, it checks that
a file on the volume can be locked, a folder there renamed, a file there
replaced by renaming another over it, and an HDF5 file there written and read
back, within 10 minutes, and it builds nothing otherwise. The build gets
23.5 of the 24 hours. Then the container stops the build's process group,
prints in its own log the launch that goes on from the unfinished step, saves
the volume, and exits 75. The telemetry emitter, which runs in a session of
its own, ends by itself once the build has.

Plan only (plain Python; contacts no Modal service and sends nothing; it
prints the container's size and price)::

    python tools/modal_uk_cut.py --commit <sha on main> --label sat24

``modal run`` creates the app before its entrypoint runs, so it attaches the
credentials only when ``MICROCOSM_UK_CUT_MODAL_RUN=1`` says the run is
deliberate and ``--env microcosm-uk`` names the environment, and the
entrypoint refuses a launch without either, or without ``--run``. Run (paid).
``HF_TOKEN``, the one credential a build needs, goes to Modal as an ephemeral
secret for this run only: Modal holds it for the run, but no named secret
keeps it::

    MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach --env microcosm-uk tools/modal_uk_cut.py --commit <sha> --label sat24 --run
    MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach --env microcosm-uk tools/modal_uk_cut.py --commit <sha> --label sat24 --run --checks promotion=skip

Every finished build is verified, staged and uploaded, and made the
release's current build when its verification report allows it;
``--checks`` goes on to ``tools/run_uk_cut.py`` (its values in one quoted
argument, such as ``--checks "build=enforce promotion=report"``), and
``--publish`` is refused. The build always gets
``--require-collector-record``: the emitter's event queue file goes with
the container, so a build made current while the collector hasn't accepted
its ``releases-record`` submission stops the run, naming the command that
sends it again from a build machine.

``--retry-spine``, ``--retry-national`` and ``--re-resolve-reference`` go on
to the build, which refuses to start an unfinished step again without them.

Read a finished run's receipt::

    modal volume get --env microcosm-uk microcosm-uk-cuts cuts/<label>-<sha9>/cut_receipt.json -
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
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "microcosm-uk-cut"
VOLUME_NAME = "microcosm-uk-cuts"
#: The Modal environment the app and its volume are in. It is made with
#: ``modal environment create --restricted``, so only the people named in it
#: can open its apps, logs, secrets and volumes, and the workspace's owners and
#: managers always can (``docs/national-build-runbook.md``).
UK_ENVIRONMENT = "microcosm-uk"
#: Where ``modal run --env <name>`` puts the environment on the operator's
#: machine before it loads this file (``ensure_env`` in Modal's
#: ``_environments``). A profile's own environment doesn't set it, so only a
#: launch that names the environment passes.
MODAL_ENVIRONMENT_VARIABLE = "MODAL_ENVIRONMENT"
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

# The container. On 19 December 2026 a build on a 32 GB Mac took 2.5 hours
# without its scoring and certification (33 minutes for the spine, 45 for the
# dry run and 70 for the calibration). Modal took 2.2 to 3.9 times a Mac's
# time on US stages (#1645), so a whole build takes about 7 to 12 hours, which
# 10 hours would not surely cover. Modal interrupts an ordinary container
# about 0.67 times an hour (the US runbook), and an interrupted step starts
# again, so the container is one Modal does not interrupt. The spine used 3.9
# cores on average and the calibration 1.0, so 8 cores, with a limit of 8:
# without one Modal lets the container use, and bills, 16 cores above the
# request. The largest measured peak was 37.3 GiB, but those of the score and
# the certification were not measured, so 96 GiB. Memory has no limit, as in
# the US runner: a container that passes one is ended at once.
CONTAINER_CORES = 8.0
CONTAINER_MEMORY_MIB = 96 * 1024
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
#: The setting through which the build plans its memory and workers with the
#: container's size, not the size of Modal's whole machine, in the form the US
#: runner gives its stages (``tool_environment`` in
#: ``tools/modal_us_stage_plan.py``; read by ``microcosm.build.host_resources``).
MODAL_RESOURCES_ENV = "MICROCOSM_MODAL_RESOURCES"
#: The class name the build reports for the container.
RESOURCE_CLASS = "uk-national"
# Modal's list prices, as the US runner states them
# (tools/modal_us_stage_plan.py, whose values the tests compare with these):
# per core and per GiB of memory, each second, times three on a machine Modal
# does not interrupt.
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
NONPREEMPTIBLE_PRICE_MULTIPLIER = 3.0
#: The option ``tools/run_uk_cut.py all`` needs to start each of these steps
#: again when an attempt was left unfinished; it starts any other step again
#: by itself.
RESTART_OPTIONS = {
    "reference": "--re-resolve-reference",
    "spine": "--retry-spine",
    "national-dry-run": "--retry-national",
    "national": "--retry-national",
}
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


def launched_in_uk_environment() -> bool:
    """Whether ``modal run`` was given ``--env microcosm-uk`` on this machine."""

    return os.environ.get(MODAL_ENVIRONMENT_VARIABLE) == UK_ENVIRONMENT


def _secrets() -> list[modal.Secret]:
    # The launcher attaches the credential only to a deliberate run in the UK
    # environment: modal run sends the app's secrets before the entrypoint can
    # refuse. Only the launcher checks: in the container the environment
    # carries the same values the launcher passed, so the dependency lists
    # agree.
    if modal.is_local() and not (
        os.environ.get(RUN_OPT_IN) == "1" and launched_in_uk_environment()
    ):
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
volume = modal.Volume.from_name(
    VOLUME_NAME, environment_name=UK_ENVIRONMENT, create_if_missing=True
)


def _sh(argv: list[str], **kwargs) -> None:
    print("$", " ".join(argv), flush=True)
    subprocess.run(argv, check=True, **kwargs)


def _without_credential(env: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in env.items() if key != CREDENTIAL}


def modal_resources_setting() -> str:
    """The container's size, as MODAL_RESOURCES_ENV gives it to the build."""

    return json.dumps(
        {
            "class": RESOURCE_CLASS,
            "cpu": CONTAINER_CORES,
            "cpu_limit": CONTAINER_CORES,
            "memory_mib": CONTAINER_MEMORY_MIB,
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
) -> list[str]:
    """The restart options the next launch needs.

    The option ``step``, this launch's unfinished step, needs; then each
    option this launch was given for a step an earlier launch left marked
    running and this launch did not run: either it never reached the step,
    which is still unfinished, or it found the step finished and skipped it,
    and then ``--retry-spine`` and ``--retry-national`` do nothing. An option
    nobody gave is never added for such a step: the step may be finished
    (``_unfinished_step``), and ``--re-resolve-reference`` would set a
    finished reference aside.
    """

    options = [RESTART_OPTIONS[step]] if step in RESTART_OPTIONS else []
    if started_after is None:
        return options
    not_reached = {
        name for started, name in _running_steps(state_path) if started < started_after
    }
    for name, option in RESTART_OPTIONS.items():
        if name in not_reached and option in given_options and option not in options:
            options.append(option)
    return options


#: Why ``--publish`` is refused by name.
PUBLISH_REFUSED = (
    "--publish is refused: a run uploads every finished build itself, after "
    "verifying and staging it, and makes it the release's current build when "
    "its verification report allows it; leave the option out, or pass "
    "--checks promotion=skip to upload it without making it current."
)


def launch_command(
    commit: str,
    label: str,
    *,
    checks: Sequence[str] = (),
    options: Sequence[str] = (),
) -> str:
    """The paid launch of a build of ``commit`` named ``label``, with its
    ``--checks`` values in one argument, as the entrypoint takes them."""

    return shlex.join(
        [
            f"{RUN_OPT_IN}=1",
            "modal",
            "run",
            "--detach",
            "--env",
            UK_ENVIRONMENT,
            "tools/modal_uk_cut.py",
            "--commit",
            commit,
            "--label",
            label,
            "--run",
            *(["--checks", " ".join(checks)] if checks else []),
            *options,
        ]
    )


def how_to_go_on(
    work: str | Path,
    commit: str,
    label: str,
    *,
    checks: Sequence[str] = (),
    container_started_at: str | None = None,
    given_options: Sequence[str] = (),
) -> str:
    """What to do after the time limit stopped the build in ``work``.

    The launch that goes on, with the options it needs (``_restart_options``):
    only a step started at or after ``container_started_at`` counts as this
    launch's unfinished step (``_unfinished_step``), and of ``given_options``,
    the options this launch was given, those for such steps it did not run
    are passed on. After a stop in the certification's assembly, first the files
    certification refuses to write over, which a person moves aside.
    """

    work = Path(work)
    folder = build_folder(work, commit, label)
    state_path = folder / "state.json"
    step = _unfinished_step(state_path, container_started_at)
    launch = launch_command(
        commit,
        label,
        checks=checks,
        options=_restart_options(state_path, step, container_started_at, given_options),
    )
    stopped = (
        f"The build reached its time limit of {BUILD_TIME_LIMIT_SECONDS / 3600:g} "
        "hours "
        + (f"in its step {step!r}" if step else "while none of its steps ran")
        + f". Its files are on the volume {VOLUME_NAME} in the Modal environment "
        f"{UK_ENVIRONMENT}."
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


@app.function(
    image=image,
    volumes={WORK: volume},
    secrets=_secrets(),
    cpu=(CONTAINER_CORES, CONTAINER_CORES),
    memory=CONTAINER_MEMORY_MIB,
    timeout=TIMEOUT_SECONDS,
    nonpreemptible=True,
)
def cut(commit: str, label: str, checks: list[str], extra: list[str]) -> int:
    """Clone at ``commit``, sync, check the volume, and run the build with its
    state on the volume for at most BUILD_TIME_LIMIT_SECONDS.

    The build gets ``checks`` as its ``--checks`` and always
    ``--require-collector-record``: the emitter's event queue file goes with
    the container, so nothing would retry a ``releases-record`` submission
    the collector hasn't accepted.

    Returns the build's exit code; VOLUME_CHECK_EXIT_CODE when the volume
    failed its check and nothing was built; TIME_LIMIT_EXIT_CODE when the time
    limit stopped the build, after it printed how to go on (``how_to_go_on``)
    and saved the volume.
    """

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
        return VOLUME_CHECK_EXIT_CODE
    env[MODAL_RESOURCES_ENV] = modal_resources_setting()
    argv = [
        python,
        "tools/run_uk_cut.py",
        "all",
        "--label",
        label,
        "--work-dir",
        WORK,
        # A volume reports no meaningful free space.
        "--min-free-gb",
        "0",
        *(["--checks", *checks] if checks else []),
        "--require-collector-record",
        *extra,
    ]
    try:
        code = _run_build(argv, env, deadline)
        if code is None:
            # Before the commit, which can fail.
            print(
                how_to_go_on(
                    WORK,
                    commit,
                    label,
                    checks=checks,
                    container_started_at=started_at,
                    given_options=extra,
                ),
                flush=True,
            )
    finally:
        volume.commit()
    return TIME_LIMIT_EXIT_CODE if code is None else code


def _hourly_usd() -> float:
    per_second = (
        CONTAINER_CORES * CPU_USD_PER_CORE_SECOND
        + CONTAINER_MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
    )
    return per_second * 3600 * NONPREEMPTIBLE_PRICE_MULTIPLIER


def container_summary() -> str:
    """The environment, the container's size and its price, as ``plan`` prints them."""

    memory_gib = CONTAINER_MEMORY_MIB // 1024
    hourly = _hourly_usd()
    extra_gib_hour = MEMORY_USD_PER_GIB_SECOND * 3600 * NONPREEMPTIBLE_PRICE_MULTIPLIER
    return (
        f"Modal environment {UK_ENVIRONMENT}, which only the people named in it "
        "can open\n"
        f"container: {CONTAINER_CORES:g} cores and no more, {memory_gib} GiB, up to "
        f"{TIMEOUT_SECONDS // 3600} hours on a machine Modal does not interrupt; "
        f"the build stops after {BUILD_TIME_LIMIT_SECONDS / 3600:g} hours\n"
        f"price: ${hourly:.2f} an hour, at most "
        f"${hourly * TIMEOUT_SECONDS / 3600:.2f} for one launch, plus "
        f"${extra_gib_hour:.3f} an hour for each GiB the build uses above "
        f"{memory_gib} GiB"
    )


def plan(commit: str, label: str, *, checks: Sequence[str] = ()) -> list[str]:
    """Check a cut's commit and label, print the plan, and name missing credentials.

    Contacts no Modal service, so planning sends nothing anywhere.
    """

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
        f"cut {label} at {commit[:9]} on Modal; checks="
        f"{' '.join(checks) or 'the build default'}; "
        f"work dir {VOLUME_NAME}:{WORK}; emitter microcosm-emitter>={image_minimum}; "
        f"missing credentials: {missing or 'none'}"
    )
    print(container_summary())
    return missing


@app.local_entrypoint()
def main(
    commit: str,
    label: str,
    run: bool = False,
    publish: bool = False,
    checks: str = "",
    retry_spine: bool = False,
    retry_national: bool = False,
    re_resolve_reference: bool = False,
) -> None:
    opted_in = os.environ.get(RUN_OPT_IN) == "1"
    in_uk_environment = launched_in_uk_environment()
    if publish:
        raise SystemExit(PUBLISH_REFUSED + " Nothing was built.")
    if not run or not opted_in:
        raise SystemExit(
            "modal run is only for a deliberate, paid run: set "
            f"{RUN_OPT_IN}=1, pass --run and launch with --env {UK_ENVIRONMENT}. "
            "To plan, run "
            "`python tools/modal_uk_cut.py --commit <sha> --label <label>`, "
            "which contacts no Modal service."
            + (
                f" The credentials in this environment were already sent to "
                f"Modal ({RUN_OPT_IN}=1); nothing was built."
                if opted_in and in_uk_environment
                else ""
            )
        )
    if not in_uk_environment:
        launched = os.environ.get(MODAL_ENVIRONMENT_VARIABLE)
        raise SystemExit(
            f"UK builds run only in the Modal environment {UK_ENVIRONMENT}, "
            "which only the people named in it can open, and this launch "
            + (f"is in {launched!r}" if launched else "names no environment")
            + f": pass --env {UK_ENVIRONMENT} to modal run. No credential was "
            "sent to Modal; nothing was built."
        )
    check_values = checks.split()
    missing = plan(commit, label, checks=check_values)
    if missing:
        raise SystemExit(
            f"give {', '.join(missing)} to this command (VAR=… modal run …), "
            "not exported to the shell, then --run again."
        )
    extra = [
        option
        for option, given in (
            ("--retry-spine", retry_spine),
            ("--retry-national", retry_national),
            ("--re-resolve-reference", re_resolve_reference),
        )
        if given
    ]
    code = cut.remote(commit, label, check_values, extra)
    raise SystemExit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plan a UK cut on Modal.")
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
    check_values = options.checks.split()
    plan(options.commit, options.label, checks=check_values)
    print(
        "Plan only. To build (paid): "
        + launch_command(options.commit, options.label, checks=check_values)
    )
