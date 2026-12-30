"""Modal app: run one US Microcosm build stage off this machine.

The plan (``MICROCOSM_MODAL_PLAN``, see ``tools/modal_us_stage_plan.py``)
names one stage of a registered tool, the pushed commit that runs it, the
run it belongs to, and every input by URI and sha256. The image is a
shallow clone of that commit synced from its own ``uv.lock``; inputs are
copied from the content-addressed inputs volume or downloaded from the
Hugging Face Hub at an explicit revision, and verified against the plan's
digests before the tool starts; the tool's state (checkpoints, calibrated
H5, release directory) is mirrored to the runs volume, and every file in it
is listed with its sha256 in a receipt written next to it.

Check (cheap, the default; builds the image, verifies the clone and that
the plan's branch contains its commit, the environment, the tool's own
argument parser on the built argv, every input digest, the run's prior
state against its latest receipt, its attempts and budget, and, for a stage
that declares how much state it mirrors, the runs volume's write rate,
without running the stage)::

    MICROCOSM_MODAL_PLAN=plan.json modal run tools/modal_us_stage.py

Run the stage (paid; sized per stage in the plan module)::

    MICROCOSM_MODAL_PLAN=plan.json modal run --detach tools/modal_us_stage.py --run --spawn

``--spawn`` returns once the stage is spawned; ``--run`` alone waits on it
(see ``main``).

With ``--run``, the launch first runs this machine's ``microcosm-emitter
telemetry-token``, which exchanges the operator's Hugging Face login for a
collector token that only writes telemetry and lasts the stage's class
timeout plus an hour. It reaches the container in a Modal secret made for
this launch, never in the plan, and the stage's build gets it so that its
emitter can send telemetry; no Hugging Face credential reaches the build.
The launch refuses, launching nothing, when the token cannot be obtained or
is shorter than asked for. A plan with ``MICROCOSM_TELEMETRY_REQUIRED=0``
in its env asks for none, and its build runs without telemetry. That
opt-out exists only for people outside PolicyEngine who run Microcosm
without access to the collector; PolicyEngine's own plans keep telemetry
required.

Set ``MICROCOSM_MODAL_HF_SECRET=<modal secret name>`` only when an input
lives in a gated or private Hugging Face repo; public releases need no
token, and no secret is attached otherwise. Nothing here uploads to the Hub
or publishes: packaging a release directory is as far as a stage goes.

Runbook: ``docs/us-modal-stage-runbook.md``.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import modal

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import modal_us_stage_plan as plan_lib  # noqa: E402

PLAN_ENV = "MICROCOSM_MODAL_PLAN"
HF_SECRET_ENV = "MICROCOSM_MODAL_HF_SECRET"
APP_NAME = "microcosm-us-stage"
PLAN_MODULE_REMOTE = "/root/modal_us_stage_plan.py"
#: Beside the plan module's copy, where that copy looks for it first
#: (``plan_lib.minimum_emitter_version_file``).
MINIMUM_EMITTER_VERSION_REMOTE = str(
    PurePosixPath(PLAN_MODULE_REMOTE).with_name(
        plan_lib.MINIMUM_EMITTER_VERSION_FILENAME
    )
)


def _local_plan() -> tuple[dict, plan_lib.Plan] | None:
    """The plan, read locally when the app is defined; None in the container."""

    if not modal.is_local():
        return None
    path = os.environ.get(PLAN_ENV)
    if not path:
        raise SystemExit(
            f"Set {PLAN_ENV}=<plan.json>; the image is pinned to the plan's commit."
        )
    try:
        return plan_lib.load_plan(Path(path))
    except plan_lib.PlanError as error:
        raise SystemExit(f"REFUSED plan {path}: {error}") from None


_LOADED = _local_plan()


def _image() -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version=plan_lib.IMAGE_PYTHON_VERSION)
        # Naming ca-certificates upgrades the base image's copy to the
        # distribution's current release, which drops the compromised
        # eMudhra roots; git's GitHub fetch and the stdlib's ssl module
        # verify against that system CA store.
        .apt_install("git", "build-essential", "ca-certificates")
        # The cached base's pip 25.3 still trusts emSign ECC Root CA - G3
        # through its own certifi, whatever the system CA store holds
        # (plan_lib.IMAGE_PIP_VERSION). Replace it with the hash-pinned pip
        # 26.2.2 before pip downloads anything else.
        .run_commands(plan_lib.image_pip_bootstrap_command())
        # The runner itself (not the build) runs on the image's interpreter;
        # it needs the Hub client to stage hf:// inputs. The build runs in
        # IMAGE_VENV, synced from the pinned tree's own lock.
        .pip_install(
            f"uv=={plan_lib.IMAGE_UV_VERSION}",
            f"huggingface_hub=={plan_lib.RUNNER_HF_HUB_VERSION}",
            f"certifi>={plan_lib.RUNNER_CERTIFI_MINIMUM_VERSION}",
        )
        .env(dict(plan_lib.IMAGE_ENVIRONMENT))
    )
    if _LOADED is not None:
        _, plan = _LOADED
        image = image.run_commands(*plan_lib.image_build_commands(plan))
        image = image.add_local_file(
            str(_HERE / "modal_us_stage_plan.py"), PLAN_MODULE_REMOTE
        )
        # The launching checkout's emitter floor, beside the plan module's
        # copy, which has no checkout around it: the check, which runs in the
        # container, reports the install step from it.
        image = image.add_local_file(
            str(plan_lib.minimum_emitter_version_file()),
            MINIMUM_EMITTER_VERSION_REMOTE,
        )
    return image


def _secrets() -> list[modal.Secret]:
    name = os.environ.get(HF_SECRET_ENV) if modal.is_local() else None
    return [modal.Secret.from_name(name)] if name else []


app = modal.App(APP_NAME)
image = _image()
inputs_volume = modal.Volume.from_name(plan_lib.INPUTS_VOLUME, create_if_missing=True)
runs_volume = modal.Volume.from_name(plan_lib.RUNS_VOLUME, create_if_missing=True)
VOLUMES = {plan_lib.INPUTS_MOUNT: inputs_volume, plan_lib.RUNS_MOUNT: runs_volume}


# --------------------------------------------------------------------------- #
# In-container helpers                                                          #
# --------------------------------------------------------------------------- #


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(*parts: str) -> str:
    return subprocess.check_output(
        ["git", "-C", plan_lib.IMAGE_REPO_ROOT, *parts],
        text=True,
        env=plan_lib.git_environment(os.environ),
    ).strip()


def _git_state(plan: plan_lib.Plan) -> dict[str, object]:
    head = _git("rev-parse", "HEAD")
    clean = _git("status", "--porcelain") == ""
    # Files of the pinned tree the tool reads by path (the base's district
    # crosswalk), hashed against the registration, and the inputs whose digest
    # the tree pins (the base's facts file), compared with the plan.
    tree_files = [
        *plan_lib.tree_file_rows(plan.tool, plan_lib.IMAGE_REPO_ROOT),
        *plan_lib.tree_pin_rows(plan, plan_lib.IMAGE_REPO_ROOT),
    ]
    return {
        "head": head,
        "head_matches_plan": head == plan.commit,
        "tree_clean": clean,
        "branch_checked_out": _git("branch", "--show-current"),
        **_verify_branch(plan),
        "tool_present": plan.tool.script is None
        or (Path(plan_lib.IMAGE_REPO_ROOT) / plan.tool.script).is_file(),
        "tree_files": tree_files,
        "tree_files_verified": not any("problem" in row for row in tree_files),
    }


def _verify_branch(plan: plan_lib.Plan) -> dict[str, object]:
    """Prove the plan's commit is on its branch on the remote, as of now.

    The image checks the branch name out with ``checkout -B``, which would
    name any commit; the tool records that name, so it is verified here, at
    run time rather than in the cached image layer.
    """

    scratch = tempfile.mkdtemp(prefix="branch-check-")
    # A missing or private repository must fail, not wait for a password,
    # and the fetch must land in the scratch repository, not in one an
    # inherited GIT_DIR names.
    env = {**plan_lib.git_environment(os.environ), "GIT_TERMINAL_PROMPT": "0"}
    try:
        init, fetch, rev_parse, ancestry = plan_lib.branch_check_argvs(
            plan.repo_url, plan.branch, plan.commit, str(Path(scratch) / "repo.git")
        )
        subprocess.run(init, check=True, capture_output=True, timeout=60, env=env)
        fetched = subprocess.run(
            fetch, capture_output=True, text=True, timeout=300, env=env
        )
        if fetched.returncode != 0:
            return plan_lib.branch_verdict(
                plan.branch,
                plan.commit,
                fetch_returncode=fetched.returncode,
                fetch_stderr=fetched.stderr,
            )
        tip = subprocess.run(
            rev_parse, capture_output=True, text=True, timeout=60, env=env
        ).stdout.strip()
        ancestor = subprocess.run(ancestry, capture_output=True, timeout=300, env=env)
        return plan_lib.branch_verdict(
            plan.branch,
            plan.commit,
            fetch_returncode=0,
            tip=tip or None,
            ancestor_returncode=ancestor.returncode,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {
            "branch_verified": False,
            "branch_tip": None,
            "branch_check": f"{type(error).__name__}: {error}",
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _cpu_visibility() -> dict[str, object]:
    """What this container shows a tool that sizes its pools from the CPUs.

    The base's pinned tool sizes its primary-QRF predict pool from
    ``os.cpu_count()`` when POPULACE_FIT_PREDICT_WORKERS is unset (4b57d15a2
    microcosm-fit qrf.py ``_predict_workers``), and BLAS and OpenMP read the
    ``*_NUM_THREADS`` variables. ``nproc`` is no measure of the first: GNU
    nproc takes OMP_NUM_THREADS as its minimum.
    """

    return {
        "os_cpu_count": os.cpu_count(),
        "cpu_affinity": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "thread_env": {
            key: value
            for key, value in sorted(os.environ.items())
            if key.endswith("_NUM_THREADS")
        },
    }


def _emitter_version() -> plan_lib.EmitterVersionAnswer | None:
    """The installed emitter's ``version`` answer, or None if it does not run.

    It runs without the runner's credentials or the collector token, which
    ``version`` does not need. It runs the command itself, not through
    microcosm-emitter-interface's ``emitter_version``: the runner runs on the
    image's interpreter, where the image installs uv, huggingface_hub and
    certifi besides Modal's own client, and not the interface; the build's
    environment, which has the interface, is separate.
    """

    try:
        answer = subprocess.run(
            [plan_lib.IMAGE_EMITTER_COMMAND, "version"],
            capture_output=True,
            text=True,
            timeout=60,
            env=plan_lib.emitter_query_environment(os.environ),
        )
        version = json.loads(answer.stdout) if answer.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return version if isinstance(version, dict) else None


def _emitter_status(env: dict[str, str]) -> plan_lib.UndeliveredEventsRecord:
    """What the image emitter's ``status`` reports, as the receipt records it.

    The runner calls this once the tool has exited and its output has ended:
    the emitter the build started holds that output until it has delivered
    what it could and stopped, so by then its event queue file is final.
    ``status`` reads that file read-only and prints each run in it; the
    runner never reads the file itself. It runs without
    ``--event-queue-file``, in the tool's environment ``env`` without
    credentials or the collector token, so the emitter's default path is the
    one the build computed. A failure is recorded as a problem line and
    never raises. Like ``_emitter_version``, it runs the command itself,
    since the image's interpreter does not have microcosm-emitter-interface.
    """

    try:
        answer = subprocess.run(
            [plan_lib.IMAGE_EMITTER_COMMAND, "status"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=plan_lib.EMITTER_STATUS_TIMEOUT_SECONDS,
            env=plan_lib.emitter_query_environment(env),
        )
    except subprocess.TimeoutExpired:
        return plan_lib.undelivered_events_problem(
            "`microcosm-emitter status` did not answer within "
            f"{plan_lib.EMITTER_STATUS_TIMEOUT_SECONDS} s"
        )
    except (OSError, subprocess.SubprocessError) as error:
        return plan_lib.undelivered_events_problem(
            f"`microcosm-emitter status` could not run ({type(error).__name__})"
        )
    return plan_lib.undelivered_events_from_status(
        answer.returncode, answer.stdout, answer.stderr
    )


def _runner_identity() -> dict[str, object]:
    identity: dict[str, object] = {
        "python": sys.version.split()[0],
        # The separately installed emitter the build starts for telemetry and
        # staging hand-overs; the image installs the newest release.
        "microcosm_emitter": _emitter_version(),
        # Platform and CPU visibility, for comparing a Modal run with a local
        # one: BLAS, OpenMP and the base's QRF pool size their thread pools
        # from what they see.
        "platform": platform.platform(),
        "machine": platform.machine(),
        **_cpu_visibility(),
    }
    for name, path in {
        "modal_us_stage_plan.py": PLAN_MODULE_REMOTE,
        "modal_us_stage.py": __file__,
    }.items():
        try:
            identity[f"{name}_sha256"] = plan_lib.sha256_file(path)[0]
        except OSError:
            identity[f"{name}_sha256"] = None
    lock = Path(plan_lib.IMAGE_REPO_ROOT) / "uv.lock"
    identity["uv_lock_sha256"] = (
        plan_lib.sha256_file(lock)[0] if lock.exists() else None
    )
    return identity


def _run_dir(plan: plan_lib.Plan) -> Path:
    return Path(plan_lib.RUNS_MOUNT) / "runs" / plan.run_id


def _hf_download(ref: plan_lib.InputRef, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=ref.repo_id,
            filename=ref.path_in_repo,
            revision=ref.revision,
            repo_type=ref.repo_type,
            local_dir=str(dest_dir),
        )
    )


def _hf_lfs_sha256(ref: plan_lib.InputRef) -> tuple[str | None, int | None]:
    """The Hub's recorded LFS sha256 and size, without downloading."""

    from huggingface_hub import HfApi

    infos = HfApi().get_paths_info(
        ref.repo_id, [ref.path_in_repo], revision=ref.revision, repo_type=ref.repo_type
    )
    if not infos:
        raise FileNotFoundError(f"{ref.uri} not found on the Hub")
    info = infos[0]
    lfs = getattr(info, "lfs", None)
    if lfs is None:
        return None, getattr(info, "size", None)
    sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    size = lfs.get("size") if isinstance(lfs, dict) else getattr(lfs, "size", None)
    return sha, size


def _stage_input(ref: plan_lib.InputRef, work: Path) -> dict[str, object]:
    """Copy or download one input to its stable local path; verify its digest."""

    local = Path(plan_lib.input_local_path(str(work), ref))
    if ref.kind == "volume":
        source = Path(plan_lib.INPUTS_MOUNT) / ref.volume_path
        if not source.is_file():
            raise plan_lib.PlanError(
                f"input {ref.name!r}: {ref.uri} is not on {plan_lib.INPUTS_VOLUME}"
            )
        sha, size = plan_lib.copy_with_sha256(source, local)
    else:
        downloaded = _hf_download(ref, work / "hf" / ref.name)
        local.parent.mkdir(parents=True, exist_ok=True)
        os.replace(downloaded, local)
        sha, size = plan_lib.sha256_file(local)
    plan_lib.verify_digest(ref, sha)
    return {"name": ref.name, "uri": ref.uri, "sha256": sha, "bytes": size}


def _check_input(ref: plan_lib.InputRef, work: Path) -> dict[str, object]:
    row: dict[str, object] = {"name": ref.name, "uri": ref.uri, "expected": ref.sha256}
    try:
        if ref.kind == "volume":
            source = Path(plan_lib.INPUTS_MOUNT) / ref.volume_path
            if not source.is_file():
                row["problem"] = f"not on {plan_lib.INPUTS_VOLUME}"
                return row
            sha, size = plan_lib.sha256_file(source)
            row["how"] = "hashed on the volume"
        else:
            sha, size = _hf_lfs_sha256(ref)
            row["how"] = "Hub LFS metadata"
            if sha is None:  # small non-LFS file: download it and hash
                path = _hf_download(ref, work / "hf-check" / ref.name)
                sha, size = plan_lib.sha256_file(path)
                row["how"] = "downloaded and hashed"
        row.update(sha256=sha, bytes=size)
        if sha != ref.sha256:
            row["problem"] = "sha256 mismatch"
    except Exception as error:  # noqa: BLE001 - reported, not swallowed
        row["problem"] = f"{type(error).__name__}: {error}"
    return row


_PARSE_SNIPPET = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("stage_tool", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parser = module
for name in sys.argv[2].split("."):
    parser = getattr(parser, name)
args = parser(sys.argv[3:])
print(json.dumps({"stages": list(getattr(args, "stages", [])) or None}))
"""


def _parse_check(
    plan: plan_lib.Plan, argv: list[str], env: dict[str, str]
) -> dict[str, object]:
    """Run the pinned tool's own argument parser on the built argv.

    For a tool that passes what follows ``--`` on to another program
    (``ToolSpec.forwards_to``), that program's parser runs on those arguments.
    """

    if plan.tool.script is None:
        return {"returncode": 0, "skipped": "inline tool; nothing to parse"}
    python, _, script, *tool_argv = argv
    if plan.tool.forwards_to is not None:
        script = plan.tool.forwards_to
        tool_argv = tool_argv[tool_argv.index("--") + 1 :]
    if plan.tool.parse_function and plan_lib.SAMPLE_RECEIPT_INPUT in plan.inputs:
        # The build's parser opens a base sample's receipt and hashes the base
        # it describes, so both must be at their planned paths.
        try:
            for name in plan_lib.SAMPLE_PARSER_INPUTS:
                _stage_input(plan.inputs[name], Path(plan_lib.WORK_ROOT))
        except Exception as error:  # noqa: BLE001 - reported, not swallowed
            return {
                "returncode": None,
                "problem": "the tool's parser could not run, because a file it "
                f"reads could not be staged: {type(error).__name__}: {error}",
            }
    if plan.tool.parse_function is None:
        cmd = [python, "-B", script, "--help"]
    else:
        cmd = [python, "-B", "-c", _PARSE_SNIPPET, script, plan.tool.parse_function]
        cmd += tool_argv
    proc = subprocess.run(
        cmd,
        cwd=plan_lib.IMAGE_REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=900,
    )
    return {
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-4000:],
    }


def _write_probe(plan: plan_lib.Plan) -> dict[str, object]:
    """Time a copy of WRITE_PROBE_BYTES to the runs volume, and its commit.

    Only for a stage that declares ``mirrored_state_gib`` (the base). The
    copy is the one the runner's push makes (``plan_lib.copy_hashed`` to a
    temporary name, then a rename) followed by ``runs_volume.commit()``; the
    probe file is deleted afterwards, outside every run's directory.
    """

    stage = plan.stage_spec
    if stage.mirrored_state_gib is None:
        return plan_lib.write_probe_verdict(stage, 0, 0.0)
    local = Path(plan_lib.WORK_ROOT) / "write-probe" / "probe.bin"
    local.parent.mkdir(parents=True, exist_ok=True)
    chunk = 8 * 1024 * 1024
    with open(local, "wb") as handle:
        for _ in range(max(1, plan_lib.WRITE_PROBE_BYTES // chunk)):
            handle.write(os.urandom(chunk))
    probe_dir = Path(plan_lib.RUNS_MOUNT) / "write-probes"
    target = (
        probe_dir / f"{_modal_ids().get('input_id') or 'local'}-{time.time_ns()}.bin"
    )
    tmp = target.with_name(f".{target.name}{plan_lib.MIRROR_PARTIAL_SUFFIX}")
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        _, size = plan_lib.copy_hashed(local, tmp)
        os.replace(tmp, target)
        runs_volume.commit()
        seconds = time.monotonic() - started
        verdict = plan_lib.write_probe_verdict(stage, size, seconds)
    except Exception as error:  # noqa: BLE001 - reported as a check problem
        verdict = {"problem": f"write probe failed: {type(error).__name__}: {error}"}
    finally:
        for path in (tmp, target, local):
            path.unlink(missing_ok=True)
        try:
            runs_volume.commit()
        except Exception as error:  # noqa: BLE001 - the probe's result stands
            print(f"write probe cleanup commit failed: {error}", flush=True)
    return verdict


class _BudgetWatch(threading.Thread):
    """Stop the tool once the plan's max_wall_seconds has passed.

    The tool runs in its own process group (``process_group=0``), and the
    whole group is stopped: a tool that runs stages as child interpreters
    must not leave one running behind the hashing and mirroring.

    The runner reads the tool's output to its end before it sets ``done``,
    and the emitter a build starts (in its own session, so outside the
    group) holds that output while it delivers its last events, for up to
    about EMITTER_DRAIN_SECONDS after the build exits. A tool that has
    exited and left nothing in its group finished before its budget: the
    watch stops nothing and does not mark the stage stopped at the budget.
    """

    def __init__(
        self,
        proc: subprocess.Popen,
        max_wall_seconds: int | None,
        grace_seconds: float = plan_lib.STOP_GRACE_SECONDS,
    ) -> None:
        super().__init__(daemon=True)
        self.proc = proc
        self.max_wall_seconds = max_wall_seconds
        self.grace_seconds = grace_seconds
        self.done = threading.Event()
        self.fired = False

    def run(self) -> None:
        if self.max_wall_seconds is None or self.done.wait(self.max_wall_seconds):
            return
        # poll() reaps the tool first, so the group check below does not
        # count the tool itself.
        if self.proc.poll() is not None and not plan_lib.process_group_alive(
            self.proc.pid
        ):
            return
        self.fired = True
        print(f"BUDGET: stopping the tool after {self.max_wall_seconds}s", flush=True)
        plan_lib.stop_process_group(self.proc, grace_seconds=self.grace_seconds)


def _modal_ids() -> dict[str, str | None]:
    """This container's Modal input and call ids, recorded for the audit."""

    ids: dict[str, str | None] = {}
    for key, name in (
        ("input_id", "current_input_id"),
        ("function_call_id", "current_function_call_id"),
    ):
        try:
            value = getattr(modal, name)()
        except Exception:  # noqa: BLE001 - absent outside a container
            value = None
        ids[key] = value if isinstance(value, str) else None
    return ids


class _Attempt(threading.Thread):
    """This container's record in ``runs/<run_id>/attempts/``.

    Modal restarts a preempted function from scratch on the same input, and
    ``retries=0`` does not stop that. The record is written when the attempt
    starts, rewritten and committed every ``ATTEMPT_HEARTBEAT_SECONDS``, and
    ended once with an outcome (``end``). The records charge the attempts
    preemption cut short to the plan's ``max_wall_seconds`` and serve as the
    run's lock (``plan_lib.live_attempts``).
    """

    def __init__(self, plan: plan_lib.Plan, plan_sha256: str, started: float) -> None:
        super().__init__(daemon=True)
        self.plan = plan
        self.plan_sha256 = plan_sha256
        self.started = started
        self.attempt_id = datetime.fromtimestamp(started, UTC).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
        self.path = _run_dir(plan) / "attempts" / f"{plan.stage}-{self.attempt_id}.json"
        self.modal = _modal_ids()
        self.stop = threading.Event()
        # Serializes writes, commits and reloads of the runs volume between the
        # heartbeat and the main thread; a reload fails while a file is open.
        self.lock = threading.Lock()
        self.ended = False

    def _write(self, **final: object) -> None:
        record = plan_lib.attempt_record(
            self.plan,
            self.plan_sha256,
            attempt_id=self.attempt_id,
            started_epoch=self.started,
            last_seen_epoch=time.time(),
            modal=self.modal,
            **final,  # type: ignore[arg-type]
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(tmp, self.path)
        runs_volume.commit()

    def write(self) -> None:
        """Write or refresh the running record; a no-op once ended."""

        with self.lock:
            if not self.ended:
                self._write()

    def end(
        self,
        outcome: str,
        *,
        finished: bool,
        receipt: str | None = None,
        note: str | None = None,
    ) -> None:
        """Write the final record once; no heartbeat can overwrite it after."""

        self.stop.set()
        with self.lock:
            if self.ended:
                return
            self.ended = True
            self._write(finished=finished, receipt=receipt, outcome=outcome, note=note)

    def records(self) -> list[dict]:
        """Every attempt record of the run, as committed now."""

        with self.lock:
            runs_volume.reload()
        return _attempt_records(self.plan)

    def run(self) -> None:
        while not self.stop.wait(plan_lib.ATTEMPT_HEARTBEAT_SECONDS):
            try:
                self.write()
            except Exception as error:  # noqa: BLE001 - a missed beat only undercounts
                print(f"attempt heartbeat failed: {error}", flush=True)


def _receipts(run_dir: Path) -> list[tuple[str, dict, str]]:
    """``(file name, parsed receipt or {}, sha256)`` for each of a run's receipts."""

    receipts_dir = run_dir / "receipts"
    if not receipts_dir.exists():
        return []
    return [
        (path.name, _load_json(path) or {}, plan_lib.sha256_file(path)[0])
        for path in sorted(receipts_dir.glob("*.json"))
    ]


def _attempt_records(plan: plan_lib.Plan) -> list[dict]:
    attempts_dir = _run_dir(plan) / "attempts"
    if not attempts_dir.exists():
        return []
    records = [_load_json(path) for path in sorted(attempts_dir.glob("*.json"))]
    return [record for record in records if record]


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _state_problems(plan: plan_lib.Plan) -> tuple[dict | None, list[str]]:
    """The run's identity file, and why its state refuses this stage.

    Read from the runs volume as it was last reloaded.
    """

    state = _run_dir(plan) / "state"
    identity = _load_json(state / plan_lib.ACS_RUN_IDENTITY.path)
    return identity, plan_lib.prior_state_problems(plan, state, identity)


# --------------------------------------------------------------------------- #
# Functions                                                                     #
# --------------------------------------------------------------------------- #


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.CHECK.modal_cpu,
    memory=plan_lib.CHECK.memory_mib,
    timeout=plan_lib.CHECK.timeout_s,
    retries=0,
)
def check_stage(plan_data: dict) -> dict:
    """Validate image, clone, environment, argv and inputs; run nothing."""

    plan = plan_lib.parse_plan(plan_data)
    work = Path(plan_lib.WORK_ROOT)
    report: dict[str, object] = {"summary": plan_lib.summarize(plan)}
    problems: list[str] = []

    git = _git_state(plan)
    report["git"] = git
    if not git["head_matches_plan"]:
        problems.append(f"clone HEAD {git['head']} is not the plan commit")
    if not git["tree_clean"]:
        problems.append("the image's clone is dirty")
    if not git["branch_verified"]:
        problems.append(f"branch not verified: {git['branch_check']}")
    if not git["tool_present"]:
        problems.append(f"{plan.tool.script} is not in commit {plan.commit}")
    problems += [
        f"tree file {row['name']} ({row['path']}): {row['problem']}"
        for row in git["tree_files"]
        if "problem" in row
    ]
    # What this (check-class) container shows a tool of its CPUs. The stage
    # runs in its own class, whose receipt records the same fields
    # (runner.os_cpu_count, cpu_affinity, thread_env); this is an early hint.
    report["check_container_cpu"] = _cpu_visibility()
    # What this (check-class) container's work disk reports. The stage's own
    # container checks its own disk before staging; this is an early hint,
    # but one the check fails on: it must not say OK for a stage whose run
    # would refuse on a disk like this one.
    work.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(work)
    would_refuse = plan_lib.work_disk_problem(plan.stage_spec, disk.free)
    report["work_disk"] = {
        "total_bytes": disk.total,
        "free_bytes": disk.free,
        "stage_needs_gib": plan.stage_spec.min_free_disk_gib,
        "would_refuse": would_refuse,
    }
    if would_refuse:
        problems.append(
            f"work disk: {would_refuse} (measured in the check container; the "
            "stage's own container measures its disk before staging and refuses "
            "below the same floor)"
        )
    # Whether the stage's state could be mirrored inside the runner's reserve
    # after the tool, at the write rate this container sees on the runs volume.
    probe = _write_probe(plan)
    report["runs_volume_write_probe"] = probe
    if "problem" in probe:
        problems.append(str(probe["problem"]))

    # The probe and the parser run in the environment the stage would get.
    tool_env, env_removed = plan_lib.tool_environment(
        os.environ,
        plan.env,
        telemetry_run_id=plan_lib.telemetry_run_id(plan),
        resources=plan.resources,
        reads_public_hub=plan.tool.reads_public_hub,
    )
    report["tool_env_removed"] = env_removed
    report["python_hash_seed"] = plan_lib.hash_seed_record(
        plan.tool, os.environ, tool_env
    )
    seed_problem = plan_lib.hash_seed_problem(tool_env)
    if seed_problem:
        problems.append(seed_problem)
    env_probe = subprocess.run(
        [
            f"{plan_lib.IMAGE_VENV}/bin/python",
            "-c",
            "import json, importlib.metadata as m; import microcosm.build; "
            "print(json.dumps({p: m.version(p) for p in "
            "('policyengine-us', 'policyengine-core', 'microcosm-build')}))",
        ],
        cwd=plan_lib.IMAGE_REPO_ROOT,
        env=tool_env,
        text=True,
        capture_output=True,
        timeout=600,
    )
    report["environment"] = (
        json.loads(env_probe.stdout)
        if env_probe.returncode == 0
        else {"error": env_probe.stderr[-2000:]}
    )
    if env_probe.returncode != 0:
        problems.append("the synced environment does not import microcosm.build")
    report["emitter"] = _emitter_version()
    if report["emitter"] is None:
        problems.append(
            f"the emitter command {plan_lib.IMAGE_EMITTER_COMMAND} does not run"
        )
    # A check asks for no collector token; whether the image's emitter could
    # take one, which the paid run refuses without.
    report["telemetry"], telemetry_problem = plan_lib.telemetry_check_report(
        plan, report["emitter"]
    )
    if telemetry_problem:
        problems.append(telemetry_problem)

    argv = plan_lib.planned_argv(plan)
    reads_sample = plan_lib.SAMPLE_RECEIPT_INPUT in plan.inputs
    if reads_sample:
        runs_volume.reload()
    if not git["tool_present"]:
        parse = {"returncode": None}
    elif reads_sample and _state_problems(plan)[1]:
        # A stage that is refused for its run's state must not first stage a
        # base and its sample's receipt.
        parse = {
            "returncode": None,
            "problem": "the tool's parser was not run: it reads the sampled base "
            "and its receipt, which are not staged while the run's state is refused",
        }
    else:
        parse = _parse_check(plan, argv, tool_env)
    report["tool_argument_parse"] = parse
    if parse["returncode"] != 0:
        problems.append(
            str(parse.get("problem", "the pinned tool's parser refuses the built argv"))
        )

    inputs = [_check_input(ref, work) for ref in plan.inputs.values()]
    report["inputs"] = inputs
    problems += [
        f"input {row['name']}: {row['problem']}" for row in inputs if "problem" in row
    ]
    # The ACS fetcher treats either a size or digest mismatch as a cache
    # miss and downloads. Refuse it here as well as before creating links.
    problems += plan_lib.input_link_problems(plan, inputs)

    # Reloaded after the inputs are hashed, which can take minutes: the attempts
    # below are judged by how recent their records are.
    runs_volume.reload()
    volume_state = _run_dir(plan) / "state"
    report["prior_run_identity"], state_problems = _state_problems(plan)
    problems += state_problems
    # The state the run would pull, hashed in place against its latest receipt.
    latest = plan_lib.latest_receipt(
        [(name, data) for name, data, _ in _receipts(_run_dir(plan))], plan.run_id
    )
    report["prior_state_verified_against"] = latest[0] if latest else None
    problems += plan_lib.pulled_state_problems(volume_state, latest)
    records = _attempt_records(plan)
    prior_attempts = plan_lib.unfinished_attempts(
        records, plan, plan_lib.plan_digest(plan_data)
    )
    report["prior_unfinished_attempts"] = prior_attempts
    remaining = plan_lib.remaining_wall_seconds(plan, prior_attempts)
    report["remaining_wall_seconds"] = remaining
    if remaining is not None and remaining < plan_lib.MIN_ATTEMPT_SECONDS:
        problems.append(
            "earlier unfinished attempts used this plan's max_wall_seconds budget"
        )
    # The run's lock, without the wait a run would do.
    now = time.time()
    running = plan_lib.recent_unfinished_attempts(records, plan.run_id, now=now)
    report["recent_unfinished_attempts"] = running
    problems += [
        f"attempt {item.get('attempt_id')} ({item.get('stage')}) of this run wrote "
        f"its record {now - float(item.get('last_seen_epoch') or 0.0):.0f}s ago and "
        "may still be running; a run waits to see and refuses if it is"
        for item in running
    ]

    report["problems"] = problems
    report["ok"] = not problems
    return report


class _Refusal(plan_lib.PlanError):
    """A check stopped an attempt before it staged anything.

    The image's clone (its commit, its branch on the remote, the tool and the
    pinned files it reads), the run's lock, its state after the wait for that
    lock, its budget, the work disk, the hash seed, or the collector token.
    The attempt record is finished, so nothing is charged.
    """


#: What ``_git_state`` must find true before an attempt stages anything.
_CLONE_CHECKS = (
    "head_matches_plan",
    "tree_clean",
    "branch_verified",
    "tool_present",
    "tree_files_verified",
)


def _clone_refusal(git: dict[str, object]) -> str | None:
    """Why the image's clone does not match the plan, or None when it does.

    The failed checks and their reasons come before the clone's whole state:
    an attempt record keeps only the first ``ATTEMPT_NOTE_MAX_CHARS`` of a
    refusal, and the state alone is longer than that for a tool that pins
    files in the tree. The branch check's reason comes after the pinned
    files' reasons: after a fetch that timed out it quotes the whole fetch
    command, and would otherwise push them past that limit.
    """

    failed = [key for key in _CLONE_CHECKS if not git[key]]
    if not failed:
        return None
    reasons = [f"{key} is false" for key in failed]
    tree_files = git.get("tree_files")
    reasons += [
        f"{row.get('name')}: {row['problem']}"
        for row in (tree_files if isinstance(tree_files, list) else [])
        if isinstance(row, dict) and "problem" in row
    ]
    if not git["branch_verified"] and git.get("branch_check"):
        reasons.append(str(git["branch_check"]))
    return (
        f"image clone does not match the plan: {'; '.join(reasons)}. Clone state: {git}"
    )


def _run_stage(plan_data: dict) -> dict:
    container_started = time.time()
    plan = plan_lib.parse_plan(plan_data)

    runs_volume.reload()

    # 1. Refuse a foreign or missing predecessor before recording an attempt.
    #    The check reads only the runs volume, so it runs before the record.
    _, problems = _state_problems(plan)
    if problems:
        raise plan_lib.PlanError("; ".join(problems))

    # 2. Record this attempt before the image's clone is checked against the
    #    plan: that check fetches the plan's branch, which can take minutes,
    #    and a second launch of the run in that time must find this record at
    #    its lock (step 3), wait and refuse. The heartbeat runs until the
    #    final record, so the branch check, the lock wait, staging, the tool,
    #    hashing and mirroring are all charged if preemption cuts the attempt
    #    short. Any exception from here on leaves the attempt unfinished
    #    (charged) with outcome "error"; only a receipt or a refusal before
    #    staging (_Refusal) finishes it.
    plan_sha256 = plan_lib.plan_digest(plan_data)
    attempt = _Attempt(plan, plan_sha256, container_started)
    attempt.write()
    attempt.start()
    try:
        # 2b. The image's clone: the plan's commit, clean, on the plan's
        #     branch on the remote, with the tool and the pinned files it
        #     reads. A clone that does not match is refused before staging.
        git = _git_state(plan)
        clone_problem = _clone_refusal(git)
        if clone_problem:
            raise _Refusal(clone_problem)
        return _attempt_stage(plan, plan_data, plan_sha256, attempt, git)
    except _Refusal as refusal:
        attempt.end(
            plan_lib.OUTCOME_REFUSED,
            finished=True,
            note=str(refusal)[: plan_lib.ATTEMPT_NOTE_MAX_CHARS],
        )
        raise
    except BaseException as error:
        try:
            attempt.end(
                plan_lib.OUTCOME_ERROR,
                finished=False,
                note=f"{type(error).__name__}: {error}"[
                    : plan_lib.ATTEMPT_NOTE_MAX_CHARS
                ],
            )
        except Exception as record_error:  # noqa: BLE001 - keep the first error
            print(f"attempt record failed: {record_error}", flush=True)
        raise


def _attempt_stage(
    plan: plan_lib.Plan,
    plan_data: dict,
    plan_sha256: str,
    attempt: _Attempt,
    git: dict[str, object],
) -> dict:
    work = Path(plan_lib.WORK_ROOT)
    state = work / "state"
    run_dir = _run_dir(plan)

    # 3. The run's lock: an earlier attempt of this run that is still
    #    writing its record would race on the state directory.
    running = plan_lib.live_attempts(
        attempt.records,
        plan.run_id,
        own_attempt_id=attempt.attempt_id,
        now=time.time,
        sleep=time.sleep,
        log=lambda message: print(message, flush=True),
    )
    if running:
        names = ", ".join(
            f"{item.get('attempt_id')} ({item.get('stage')})" for item in running
        )
        raise _Refusal(
            f"run {plan.run_id!r} has a running attempt: {names}. Run one stage "
            "of a run at a time; wait for it or stop its app"
        )

    # 3b. The run's state again: an attempt that ended during the wait may have
    #     written what this stage writes once. The lock's last step reloaded the
    #     volume, under the attempt's own lock.
    _, problems = _state_problems(plan)
    if problems:
        raise _Refusal("; ".join(problems))

    # 4. Charge the attempts of this plan that started before this one and
    #    never finished to its budget. A later attempt is not this one's to
    #    charge: while it runs it refuses itself at the lock and ends
    #    finished, and one that died is charged by any launch after it.
    prior_attempts = plan_lib.unfinished_attempts(
        attempt.records(), plan, plan_sha256, before=attempt.attempt_id
    )
    budget_seconds = plan_lib.remaining_wall_seconds(plan, prior_attempts)
    if budget_seconds is not None and budget_seconds < plan_lib.MIN_ATTEMPT_SECONDS:
        raise _Refusal(
            f"{len(prior_attempts)} earlier unfinished attempt(s) of this plan used "
            f"the max_wall_seconds budget ({plan.max_wall_seconds}s); not starting. "
            "To launch again, raise max_wall_seconds (a new plan digest) or use a "
            "new run_id"
        )
    if prior_attempts:
        print(
            f"ATTEMPTS: {len(prior_attempts)} earlier unfinished attempt(s); "
            f"tool budget for this attempt {budget_seconds}s",
            flush=True,
        )

    # 4b. A stage that declares its scratch need refuses a container whose
    #     work disk is smaller, before paying to stage anything.
    work.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(work)
    work_disk = {"total_bytes": disk.total, "free_bytes_before_staging": disk.free}
    disk_problem = plan_lib.work_disk_problem(plan.stage_spec, disk.free)
    if disk_problem:
        raise _Refusal(disk_problem)

    # 4c. The tool's environment, fixed before anything is pulled or staged:
    #     credentials and the container's PYTHONHASHSEED withheld, the Hub
    #     offline (except for a tool that reads its public files), the plan's
    #     overrides last, and the stage's telemetry run
    #     (<plan run_id>.<stage>) and the container's resource class. An
    #     environment that would give the tool a hash seed other than none or
    #     "0" (what Route A's local base recorded) is refused here, cheaply.
    env, env_removed = plan_lib.tool_environment(
        os.environ,
        plan.env,
        telemetry_run_id=plan_lib.telemetry_run_id(plan),
        resources=plan.resources,
        reads_public_hub=plan.tool.reads_public_hub,
    )
    hash_seed = plan_lib.hash_seed_record(plan.tool, os.environ, env)
    seed_problem = plan_lib.hash_seed_problem(env)
    if seed_problem:
        raise _Refusal(seed_problem)

    # 4d. Telemetry, before anything is pulled or staged: unless the plan
    #     sets MICROCOSM_TELEMETRY_REQUIRED=0, the collector token from the
    #     launch's secret must be complete, come from the collector the
    #     image's emitter sends to, and stay usable as long as the emitter may
    #     send it: past the budget's SIGKILL of the tool (its SIGTERM plus
    #     STOP_GRACE_SECONDS) and the emitter's drain (token_needed_until). A
    #     preemption restart too long after the launch is refused here too;
    #     the operator launches again.
    telemetry, telemetry_problem = plan_lib.telemetry_check(
        plan, os.environ, _emitter_version(), container_started=attempt.started
    )
    if telemetry_problem:
        raise _Refusal(telemetry_problem)

    # 5. This run's prior state (checkpoints, calibrated H5) onto local disk,
    #    hashed as it is copied and verified against the run's latest receipt
    #    before anything uses it (one read of each file); then the inputs to
    #    stable local paths, each digest verified.
    pulled_outputs, pulled = plan_lib.mirror_tree_hashed(run_dir / "state", state)
    receipts = _receipts(run_dir)
    latest = plan_lib.latest_receipt(
        [(name, data) for name, data, _ in receipts], plan.run_id
    )
    problems = plan_lib.pulled_outputs_problems(pulled_outputs, latest)
    if problems:
        why = (
            "because that receipt kept outputs off the volume "
            "(outputs_not_mirrored: a finished stage with nothing to resume)"
            if latest and latest[1].get("outputs_not_mirrored")
            else "so a stage was cut short after changing it"
        )
        raise plan_lib.PlanError(
            f"run {plan.run_id!r}: its state on {plan_lib.RUNS_VOLUME} is not what "
            f"its latest receipt lists, {why}; use a new run_id. "
            + "; ".join(problems[:10])
        )
    # The pulled files' digests, so the push does not read them again when
    # the tool leaves them untouched.
    known = plan_lib.known_hashes(state, pulled_outputs)
    prior = [{"file": name, "sha256": sha} for name, _, sha in receipts]
    inputs_verified = [_stage_input(ref, work) for ref in plan.inputs.values()]
    link_problems = plan_lib.input_link_problems(plan, inputs_verified)
    if link_problems:
        raise plan_lib.PlanError("; ".join(link_problems))
    input_paths = {
        name: plan_lib.input_local_path(str(work), ref)
        for name, ref in plan.inputs.items()
    }
    input_links = plan_lib.link_staged_inputs(plan, input_paths, work)
    # Files the tool would otherwise fetch into its home cache, copied from
    # the staged inputs and verified (the base's 2023 ASEC archive).
    home_seeds = plan_lib.seed_home_cache(
        plan,
        input_paths,
        env.get("HOME") or Path.home(),
    )

    # 6. The stage itself, in the pinned tree, logged to the state directory.
    #    Its own process group, so the budget stops every process it spawns.
    #    Its budget is the plan's remaining max_wall_seconds, cut to what the
    #    container has left before the class timeout less the runner's
    #    reserve: time spent above (pulling state, staging) comes out of the
    #    tool, so hashing, mirroring and the receipt always fit.
    tool_budget = plan_lib.tool_budget(
        plan, budget_seconds, time.time() - attempt.started
    )
    if int(tool_budget["seconds"]) < plan_lib.MIN_ATTEMPT_SECONDS:
        raise plan_lib.PlanError(
            f"only {tool_budget['seconds']}s of tool time is left before the "
            f"class timeout ({tool_budget}); pulling and staging took the "
            "container's time"
        )
    if tool_budget["limited_by"] != "max_wall_seconds":
        print(
            f"BUDGET: the tool may run {tool_budget['seconds']}s "
            f"(limited by {tool_budget['limited_by']})",
            flush=True,
        )
    argv = plan_lib.planned_argv(plan)
    started_at, started = _now(), time.time()
    log_path = state / "logs" / f"{plan.stage}-{started_at.replace(':', '')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {' '.join(argv)}", flush=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            argv,
            cwd=plan_lib.IMAGE_REPO_ROOT,
            env=env,
            text=True,
            stdin=subprocess.DEVNULL,  # a background group must not read a tty
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            process_group=0,
        )
        budget = _BudgetWatch(proc, int(tool_budget["seconds"]))
        budget.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)
        returncode = proc.wait()
        budget.done.set()
    wall = time.time() - started
    peak_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    finished_at = _now()
    # The output has ended, so the emitter the build started has stopped:
    # what its event queue file still holds is final. Its own `status`
    # reports each run's undelivered events; a failure is only recorded.
    telemetry = {**telemetry, "undelivered_events": _emitter_status(env)}

    # 7. Outputs: mirror the state tree to the volume, hashing each file as it
    #    is copied (a file pulled and left untouched keeps its verified
    #    digest), then the receipt. The stage's mirror_first paths (the base's
    #    output and the evidence for it) go first, so a push the class
    #    timeout cuts short has written them. After a clean exit a stage
    #    whose other state only serves a resume copies just those paths and
    #    hashes the rest (push_copy_only). The heartbeat keeps running, so
    #    this is charged too.
    copy_only = plan_lib.push_copy_only(
        plan.stage_spec, returncode=returncode, stopped_at_budget=budget.fired
    )
    outputs, pushed, not_mirrored = plan_lib.push_state(
        state,
        run_dir / "state",
        known=known,
        first=plan.stage_spec.mirror_first,
        copy_only=copy_only,
    )
    print(f"PUSH: {pushed}", flush=True)
    receipt = plan_lib.build_receipt(
        plan,
        plan_data,
        argv=argv,
        returncode=returncode,
        started_at=started_at,
        finished_at=finished_at,
        wall_seconds=wall,
        peak_rss_bytes=peak_kib * 1024,
        inputs_verified=inputs_verified,
        outputs=outputs,
        git=git,
        runner={
            **_runner_identity(),
            "state_pulled": pulled,
            "state_pushed": pushed,
            "tool_env_removed": env_removed,
            "python_hash_seed": hash_seed,
            "modal": attempt.modal,
            "work_disk": work_disk,
            "home_seeds": home_seeds,
            "input_links": input_links,
            "tool_budget": tool_budget,
            # The token's expiry and origin, never its value, and what the
            # image emitter's `status` reported after the tool.
            "telemetry": telemetry,
        },
        prior_receipts=prior,
        stopped_at_budget=budget.fired,
        container_wall_seconds=time.time() - attempt.started,
        prior_attempts=prior_attempts,
        budget_seconds=budget_seconds,
        attempt_id=attempt.attempt_id,
        prior_state_verified_against=latest[0] if latest else None,
        outputs_not_mirrored=not_mirrored,
    )
    receipts_dir = run_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    name = f"{plan.stage}-{started_at.replace(':', '')}.json"
    tmp = receipts_dir / f".{name}.tmp"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(tmp, receipts_dir / name)
    attempt.end(plan_lib.OUTCOME_RECEIPT, finished=True, receipt=f"receipts/{name}")
    receipt["receipt_path"] = f"runs/{plan.run_id}/receipts/{name}"
    shutil.rmtree(work / "hf", ignore_errors=True)
    return receipt


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.HEAVY.modal_cpu,
    memory=plan_lib.HEAVY.memory_mib,
    timeout=plan_lib.HEAVY.timeout_s,
    retries=0,
)
def run_stage_heavy(plan_data: dict) -> dict:
    return _run_stage(plan_data)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.HEAVY.modal_cpu,
    memory=plan_lib.HEAVY.memory_mib,
    timeout=plan_lib.HEAVY.timeout_s,
    retries=0,
    nonpreemptible=True,
)
def run_stage_heavy_nonpreemptible(plan_data: dict) -> dict:
    return _run_stage(plan_data)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.LIGHT.modal_cpu,
    memory=plan_lib.LIGHT.memory_mib,
    timeout=plan_lib.LIGHT.timeout_s,
    retries=0,
)
def run_stage_light(plan_data: dict) -> dict:
    return _run_stage(plan_data)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.LIGHT.modal_cpu,
    memory=plan_lib.LIGHT.memory_mib,
    timeout=plan_lib.LIGHT.timeout_s,
    retries=0,
    nonpreemptible=True,
)
def run_stage_light_nonpreemptible(plan_data: dict) -> dict:
    return _run_stage(plan_data)


# The local-area release's materialize. There is no runner without
# nonpreemptible: parse_plan refuses such a plan (see plan_lib.LONG).
@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.LONG.modal_cpu,
    memory=plan_lib.LONG.memory_mib,
    timeout=plan_lib.LONG.timeout_s,
    retries=0,
    nonpreemptible=True,
)
def run_stage_long_nonpreemptible(plan_data: dict) -> dict:
    return _run_stage(plan_data)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.CHECK.modal_cpu,
    memory=plan_lib.CHECK.memory_mib,
    timeout=plan_lib.CHECK.timeout_s,
    retries=0,
)
def run_stage_small(plan_data: dict) -> dict:
    return _run_stage(plan_data)


# The PUF-support base's class. Its CPU limit equals its request
# (plan_lib.BASE.modal_cpu is (4.0, 4.0)), and Modal throttles CPU use above
# the limit: without it Modal's default soft limit is 16 cores above the
# request and use above the request is billed (modal.com/docs/guide/resources),
# and the pinned tool sizes its QRF pools from the CPUs it sees. Memory stays
# request-only (see plan_lib.BASE). No ephemeral_disk: the default
# per-container quota (512 GiB, same page) holds its ~50 GB, and the stage
# checks its free space before staging (StageSpec.min_free_disk_gib).
@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.BASE.modal_cpu,
    memory=plan_lib.BASE.memory_mib,
    timeout=plan_lib.BASE.timeout_s,
    retries=0,
)
def run_stage_base(plan_data: dict) -> dict:
    return _run_stage(plan_data)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.BASE.modal_cpu,
    memory=plan_lib.BASE.memory_mib,
    timeout=plan_lib.BASE.timeout_s,
    retries=0,
    nonpreemptible=True,
)
def run_stage_base_nonpreemptible(plan_data: dict) -> dict:
    return _run_stage(plan_data)


# ACS staging fits QRFs across cores (16 requested and limited), with the
# memory and timeout allowances from full-staging-a3; see plan_lib.ACS_STAGING.
@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.ACS_STAGING.modal_cpu,
    memory=plan_lib.ACS_STAGING.memory_mib,
    timeout=plan_lib.ACS_STAGING.timeout_s,
    retries=0,
)
def run_stage_acs_staging(plan_data: dict) -> dict:
    return _run_stage(plan_data)


@app.function(
    image=image,
    volumes=VOLUMES,
    secrets=_secrets(),
    cpu=plan_lib.ACS_STAGING.modal_cpu,
    memory=plan_lib.ACS_STAGING.memory_mib,
    timeout=plan_lib.ACS_STAGING.timeout_s,
    retries=0,
    nonpreemptible=True,
)
def run_stage_acs_staging_nonpreemptible(plan_data: dict) -> dict:
    return _run_stage(plan_data)


RUNNERS = {
    ("heavy", False): run_stage_heavy,
    ("heavy", True): run_stage_heavy_nonpreemptible,
    ("light", False): run_stage_light,
    ("light", True): run_stage_light_nonpreemptible,
    ("long", True): run_stage_long_nonpreemptible,
    ("check", False): run_stage_small,
    ("base", False): run_stage_base,
    ("base", True): run_stage_base_nonpreemptible,
    ("acs-staging", False): run_stage_acs_staging,
    ("acs-staging", True): run_stage_acs_staging_nonpreemptible,
}


@app.local_entrypoint()
def main(run: bool = False, spawn: bool = False) -> None:
    """Check the plan (default) or, with --run, execute the stage.

    ``--run`` waits for the stage, prints a summary of its receipt and exits
    nonzero unless the stage COMPLETED. A waited-on call can be lost with its
    client: on 2026-10-19 the Route A rerun base's first attempt was
    cancelled 99 s after the launching Mac went to sleep (attributed to the
    sleep from its timing).

    ``--run --spawn`` spawns the stage, prints its function call id and
    returns at once. Run it under ``modal run --detach``. A probe that day
    showed a call spawned under ``--detach`` finishing after its client had
    exited; client sleep, and a spawn without ``--detach``, were not tested.

    A spawned stage's outcome is read from the runs volume, not this
    client's exit code. A COMPLETED or FAILED stage writes a receipt under
    ``runs/<run_id>/receipts/``. A refusal or an exception writes only an
    attempt record under ``runs/<run_id>/attempts/``, with ``outcome``
    ``refused`` or ``error``. A plan that does not parse, or whose run's
    state refuses the stage (``_run_stage``), writes nothing; an image clone
    that does not match the plan writes a ``refused`` record. A killed
    container leaves an attempt
    record whose ``last_seen_epoch`` stops advancing.
    ``modal.FunctionCall.from_id(<id>).get()``, run with the modal tool's
    interpreter, blocks until the call ends. It returns the receipt
    (COMPLETED or FAILED), or re-raises the error of an attempt that raised:
    a rejected plan, a refusal or an exception, which ``_run_stage``
    re-raises. Every attempt of a run shares its run_id, so match the attempt
    record by ``modal.function_call_id`` and the receipt by ``attempt_id``.

    Before either, ``--run`` obtains the stage's collector token from this
    machine's emitter (``plan_lib.request_telemetry_token``) and attaches it
    in a Modal secret made for this launch, unless the plan sets
    ``MICROCOSM_TELEMETRY_REQUIRED=0``. It refuses to launch, launching
    nothing, when the token cannot be obtained. The plan sent to the stage is
    unchanged, so its digest and the attempt budget keyed on it stay the
    same, and no receipt copies the token. The output shows the token's
    expiry and origin, never its value.
    """

    assert _LOADED is not None
    plan_data, plan = _LOADED
    if spawn and not run:
        raise SystemExit("--spawn needs --run (and modal run --detach)")
    if not run:
        report = check_stage.remote(plan_data)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            raise SystemExit(f"CHECK FAILED: {report['problems']}")
        print("CHECK OK")
        return
    runner = RUNNERS[(plan.resources.name, plan.nonpreemptible)]
    try:
        token = plan_lib.request_telemetry_token(plan, os.environ)
    except plan_lib.PlanError as error:
        raise SystemExit(f"REFUSED to launch: {error}") from None
    if token is None:
        print(
            f"TELEMETRY: the plan sets {plan_lib.TELEMETRY_REQUIRED_ENV}=0, so no "
            "collector token was requested and the stage runs without telemetry "
            "(an opt-out only for people outside PolicyEngine without access to "
            "the collector)",
            file=sys.stderr,
        )
    else:
        # with_options replaces the function's secrets, so the Hub secret,
        # if one is named, goes again with the token's.
        runner = runner.with_options(
            secrets=[*_secrets(), modal.Secret.from_dict(token.secret_values())]
        )
    collector_token = None if token is None else token.record()
    if spawn:
        call = runner.spawn(plan_data)
        print(
            json.dumps(
                {
                    "run_id": plan.run_id,
                    "stage": plan.stage,
                    "function_call_id": call.object_id,
                    "collector_token": collector_token,
                },
                indent=2,
            )
        )
        return
    receipt = runner.remote(plan_data)
    brief = {
        key: receipt[key]
        for key in (
            "status",
            "stage",
            "run_id",
            "wall_seconds",
            "peak_rss_bytes",
            "returncode",
            "estimated_usd_at_list_price",
            "receipt_path",
        )
    }
    for key in (
        "stopped_at_budget",
        "container_wall_seconds",
        "estimated_usd_container_at_list_price",
        "estimated_usd_all_attempts_at_list_price",
    ):
        brief[key] = receipt.get(key)
    brief["outputs"] = len(receipt["outputs"])
    brief["collector_token"] = collector_token
    print(json.dumps(brief, indent=2))
    # FAILED covers a nonzero exit and a stop at the max_wall_seconds budget,
    # which a tool that handles the stop signal can still end with exit 0.
    if receipt["status"] != "COMPLETED":
        raise SystemExit(
            f"STAGE {receipt['status']} (returncode {receipt['returncode']}, "
            f"stopped_at_budget {receipt['stopped_at_budget']}; "
            f"receipt {receipt['receipt_path']})"
        )
