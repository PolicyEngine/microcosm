"""Route A continues into the US local-area build (tracker task 3.1 · 9).

After the sparse build's verify, stage-bundle and upload stages, Route A
certifies, verifies (with its promotion group skipped), stages and uploads
the dense build, never making it current, then builds the US local-area
release from the dense build's household file and ends it in verification,
staging and upload (``tools/route_a/local_area.sh``). These tests run the
driver from the end of the sparse release to its end on fake stage commands,
as the verification and upload tests of ``test_route_a_driver.py`` do, and
its commit check on a throwaway repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_support.microcosm_build.route_a_driver import (
    ROUTE_A_TOOLS,
    run_driver_settings,
    write_executable,
)

#: The US release repository, which both national builds and the local-area
#: build are uploaded to.
_US_RELEASE_REPOSITORY = "policyengine/populace-us"
_NATIONAL_RELEASE = "microcosm-us-2024-national"
_LOCAL_RELEASE = "microcosm-us-2024-local"
#: The token the fake secret store gives for the builder's item.
_BUILDER_TOKEN = "fixture-builder-token"
_SPARSE_BUILD = "populace-us-2024-sparse"
_DENSE_BUILD = "populace-us-2024-dense"
_LOCAL_BUILD = "populace-us-2024-buildo-acs-local-cccccccccccc-20261228T120000Z"
#: The release stages' telemetry runs, which their build records name.
_SPARSE_RUN_ID = "populace-us-2024-sparse-telemetry"
_DENSE_RUN_ID = "populace-us-2024-dense-telemetry"
_COMMIT = "c" * 40
_LATER_COMMIT = "d" * 40
_DENSE_DATASET = "microcosm_us_2024.h5"
_UV = "/fixture/bin/uv"
_FEED = "/fixture/consumer_facts.jsonl"
_FEED_SHA = "f" * 64
#: The local-area build's options from LOCAL_RELEASE_ARGS, given to each step.
_LOCAL_RELEASE_ARGS = "--families snap,medicaid --seed 0"
_LOCAL_RUN_ID = re.compile(r"us-acs-local-release-cccccccccccc-\d{8}T\d{6}Z")
_REGISTER = (
    "packages/microcosm-build/src/microcosm/build/us_runtime/"
    "acs_local_reviewed_fill_consumers.yaml"
)
#: The stages of a run that builds everything, in order.
_NATIONAL_STAGES = ["certify", "preflight-release", "verify", "stage-bundle", "upload"]
_DENSE_STAGES = ["dense-certify", "dense-verify", "dense-stage-bundle", "dense-upload"]
_LOCAL_STAGES = [
    "local-staging",
    "local-fills-check",
    "local-materialize",
    "local-calibrate",
    "local-qa",
    "local-finalize",
    "local-package",
    "local-verify",
    "local-stage-bundle",
    "local-upload",
]
_LOCAL_RELEASE_STEPS = ["materialize", "calibrate", "qa", "finalize", "package"]

#: The fake of every command a stage after the sparse release runs. It
#: records its call, then does what the real command does to the files the
#: driver reads. Each build's certification writes the build its settings
#: name for that build folder, its verification the report they name for
#: that build, and its upload whether the build became current.
_FAKE_STAGE_COMMAND = """
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

fixture = Path(os.environ["ROUTE_A_FAKE_FIXTURE"])
command = Path(sys.argv[0]).name
worktree = str(Path(sys.argv[0]).parents[2])
arguments = sys.argv[1:]
if command == "python":
    # "python -B tools/<tool>.py ...": the tool is the command.
    command = Path(arguments[1]).name
    arguments = arguments[2:]
watched = (
    "HF_TOKEN",
    "HF_HUB_OFFLINE",
    "UV",
    "MICROCOSM_TELEMETRY_RUN_ID",
    "POPULACE_ACS_POOL_PEAK_LIMIT_BYTES",
    "POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES",
)
with (fixture / "calls.jsonl").open("a", encoding="utf-8") as calls:
    calls.write(
        json.dumps(
            {
                "command": command,
                "argv": arguments,
                "worktree": worktree,
                "cwd": os.getcwd(),
                "env": {name: os.environ.get(name) for name in watched},
            }
        )
        + "\\n"
    )
settings = json.loads((fixture / "settings.json").read_text(encoding="utf-8"))


def option(name):
    return arguments[arguments.index(name) + 1]


def build_of(release_dir):
    manifest = json.loads((Path(release_dir) / "release_manifest.json").read_text())
    return manifest["build"]


if command == "certify_build.py":
    out = Path(arguments[0])
    release_dir = out / "releases" / settings["national_release"]
    release_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"release": settings["national_release"], "build": settings["builds"][out.name]}
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    (release_dir / "national_release.check_results.json").write_text("{}")
    (release_dir / "us_snap_state_take_up.json").write_text("{}")
elif command == "preflight_us_release_gates.py":
    report = Path(option("--json-out"))
    report.write_text("{}")
    report.with_name(report.stem + ".check_results.json").write_text("{}")
elif command == "build_us_acs_multispine_base.py":
    Path(option("--out-h5")).write_text("staging")
    Path(option("--summary")).write_text("{}")
elif command == "check_us_acs_local_reviewed_fills.py":
    Path(option("--out")).write_text(json.dumps(settings["fills_report"]))
    sys.exit(settings["fills_returncode"])
elif command == "build_us_acs_local_release.py":
    if option("--stage") in settings["failing_steps"]:
        sys.exit(f"the fixture fails {option('--stage')}")
    checkpoints = Path(option("--checkpoint-dir"))
    checkpoints.mkdir(parents=True, exist_ok=True)
    (checkpoints / "check_results.json").write_text("{}")
    if option("--stage") == "package":
        release_dir = Path(option("--out")) / "releases" / settings["local_release"]
        if release_dir.exists():
            sys.exit(f"{release_dir} already exists from an earlier package")
        release_dir.mkdir(parents=True)
        manifest = {"release": settings["local_release"], "build": settings["local_build"]}
        (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
elif command == "microcosm-verify-release-build":
    build = build_of(arguments[0])
    if build in settings["verify_without_report"]:
        # As with_hf_token.sh exits when it cannot read the token.
        sys.exit(1)
    report = settings["reports"][build]
    if option("--checks") == "promotion=skip":
        skipped = {"mode": "skip", "verdict": "skipped", "entries": 3,
                   "blocking": [], "waived": []}
        report = {**report, "verdict": "failed",
                  "groups": {**report["groups"], "promotion": skipped}}
    parts = [
        json.loads(Path(arguments[index + 1]).read_text())
        for index, argument in enumerate(arguments)
        if argument == "--part-results"
    ]
    if any(part.get("promotion") == "failed" for part in parts):
        # A part whose check results fail the promotion group.
        failed = {"mode": "enforce", "verdict": "failed", "entries": 3,
                  "blocking": ["fixture_part_entry"], "waived": []}
        report = {**report, "verdict": "failed",
                  "groups": {**report["groups"], "promotion": failed}}
    # Each verification writes a report of its own, as its verified_at does.
    report = {**report, "verified_at": datetime.now(timezone.utc).isoformat()}
    (Path(arguments[0]) / "verification_report.json").write_text(json.dumps(report))
    sys.exit(0 if report["verdict"] == "passed" else 1)
elif command == "microcosm-stage-release-build":
    release_dir = Path(arguments[0])
    digest = hashlib.sha256(
        (release_dir / "verification_report.json").read_bytes()
    ).hexdigest()
    if "--run-id" in arguments:
        run_id = option("--run-id")
    else:
        run_id = f"{build_of(release_dir)}-v-fixture"
    # Each staged run holds a build and the digest of its report; a run
    # that holds this build with another report refuses it.
    held = fixture / "staged" / run_id
    holding = f"{build_of(release_dir)} {digest}"
    if (
        held.is_file()
        and held.read_text().split()[0] == build_of(release_dir)
        and held.read_text() != holding
    ):
        print(
            f"error: staged/{run_id}/ already holds build {build_of(release_dir)} "
            "with another verification report",
            file=sys.stderr,
        )
        sys.exit(1)
    held.parent.mkdir(exist_ok=True)
    held.write_text(holding)
    if build_of(release_dir) in settings["failing_after_staging"]:
        sys.exit(f"the fixture fails the staging of {build_of(release_dir)} after staging it")
    print(json.dumps({"mode": "staged", "run_id": run_id}))
elif command == "microcosm-publish-release-build":
    build = build_of(arguments[0])
    if build in settings["failing_uploads"]:
        sys.exit(f"the fixture fails the upload of {build}")
    # The report the folder holds, as the publisher reads it.
    report = json.loads((Path(arguments[0]) / "verification_report.json").read_text())
    current = (
        report["groups"]["promotion"]["verdict"] == "passed"
        or build in settings["made_current_builds"]
    )
    (fixture / f"hub-{build}.txt").write_text(f"1 {int(current)}\\n")
    if build in settings["failing_after_listing"]:
        sys.exit(f"the fixture fails the upload of {build} after listing it")
"""


def _report(
    *, build: str = "passed", promotion: str = "passed", candidate: bool = True
) -> dict:
    """A verification report with these group verdicts (3.1 · 1's shape)."""

    def group(verdict: str, failure: str) -> dict:
        return {
            "mode": "skip" if verdict == "skipped" else "enforce",
            "verdict": verdict,
            "entries": 3,
            "blocking": [] if verdict in ("passed", "skipped") else [failure],
            "waived": [],
        }

    passed = build == "passed" and promotion == "passed" and candidate
    return {
        "verdict": "passed" if passed else "failed",
        "release_candidate": candidate,
        "verified_at": "2026-12-28T12:00:00Z",
        "groups": {
            "build": group(build, "fixture_build_entry"),
            "promotion": group(promotion, "fixture_promotion_entry"),
        },
    }


#: The dense build's report: its promotion group skipped, so it fails.
_DENSE_REPORT = _report(promotion="skipped")
#: A reviewed-fill report whose refusals are all the register's.
_REGISTER_REFUSAL = {
    "passed": False,
    "refusals": ["finalize gate: acs_local_fill snap_take_up has no ruling"],
    "gate": {
        "name": "acs_local_reviewed_fills",
        "passed": False,
        "failures": ["acs_local_fill snap_take_up has no ruling"],
    },
}
#: A reviewed-fill report with a refusal of the staging itself too.
_STAGING_REFUSAL = {
    "passed": False,
    "refusals": [
        "the staging was made on policyengine-us 2.0.0, not 1.0.0",
        "finalize gate: acs_local_fill snap_take_up has no ruling",
    ],
    "gate": {
        "name": "acs_local_reviewed_fills",
        "passed": False,
        "failures": ["acs_local_fill snap_take_up has no ruling"],
    },
}


def _worktree(tmp_path: Path, commit: str) -> Path:
    """A worktree of ``commit`` whose environment's commands are fakes."""
    worktree = tmp_path / f"worktree-{commit[:12]}"
    commands = worktree / ".venv" / "bin"
    commands.mkdir(parents=True, exist_ok=True)
    for name in (
        "python",
        "microcosm-verify-release-build",
        "microcosm-stage-release-build",
        "microcosm-publish-release-build",
    ):
        write_executable(commands / name, f"#!{sys.executable}\n{_FAKE_STAGE_COMMAND}")
    return worktree


def _local_area_run(
    tmp_path: Path,
    *,
    sparse_report: dict | None = None,
    dense_report: dict | None = None,
    local_report: dict | None = None,
    dense_release_returncode: int = 0,
    blocked: str = "0",
    staging: str = "1",
    fills_returncode: int = 0,
    fills_report: dict | None = None,
    local_area: str = "1",
    local_commit: str = _COMMIT,
    dense_build: str = _DENSE_BUILD,
    failing_steps: tuple[str, ...] = (),
    made_current_builds: tuple[str, ...] = (),
    failing_uploads: tuple[str, ...] = (),
    staging_args: str = "--period 2024 --seed 0",
    release_args: str = _LOCAL_RELEASE_ARGS,
    promotion_checks: str = "enforce",
    verify_without_report: tuple[str, ...] = (),
    failing_after_listing: tuple[str, ...] = (),
    failing_after_staging: tuple[str, ...] = (),
) -> tuple[subprocess.CompletedProcess[str], Path, list[dict]]:
    """Run the driver from the end of the sparse release (tracker task 3.1 ·
    5) to its end, with the driver's own stage commands, token wrapper and
    local-area stages, on fake commands (:data:`_FAKE_STAGE_COMMAND`).
    ``write_config`` records each stage's configuration and ``run_stage``
    runs its command as the supervisor would, accepting the codes the driver
    names. ``local_commit`` is LOCAL_COMMIT, whose worktree is the build
    commit's when it is the build commit. A second call on the same
    ``tmp_path`` reruns the driver on the same run directory, keeping every
    stage that finished. ``failing_steps`` are the local-area tool's steps
    whose fake exits 1, ``made_current_builds`` the builds whose fake
    upload makes them current whatever their report says, and
    ``failing_uploads`` the builds whose fake upload exits 1.
    ``staging_args`` and ``release_args`` are LOCAL_STAGING_ARGS and
    LOCAL_RELEASE_ARGS. ``run_stage`` keeps a stage whose supervisor result
    (``RESULT.json``) accepts it, as the driver's does. ``promotion_checks``
    is the promotion mode, which the fake verification follows, and
    ``verify_without_report`` the builds whose fake verification exits 1
    with no report, as the token wrapper does when it cannot read the token.
    The fake upload reads the report the release folder holds, and exits 1
    after listing the builds in ``failing_after_listing``, as an upload whose
    publication landed after its wait ended does. A build
    verified again stages under ``<build>-v-fixture``, the fixture's
    verification run ID. Returns the run, its run root and this run's calls in
    order."""
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index("REL_RELEASE=microcosm-us-2024-national\n")
    fixture = tmp_path / "fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    calls_file = fixture / "calls.jsonl"
    calls_file.unlink(missing_ok=True)
    worktree = _worktree(tmp_path, _COMMIT)
    local_worktree = _worktree(tmp_path, local_commit)
    secret = write_executable(
        tmp_path / "agent-secret",
        '#!/bin/sh\n[ "$1 $2" = "get HUGGING_FACE_TOKEN_MAX" ] && '
        f"echo {_BUILDER_TOKEN}\n",
    )
    ladder = tmp_path / "us_puma_ladder_2020.npz"
    ladder.write_text("ladder")
    run_root = tmp_path / "run-root"
    run = run_root / "run-abc"
    (run / "release-sup").mkdir(parents=True, exist_ok=True)
    (run / "release-sup" / "ACCEPTED").write_text(
        f"returncode={dense_release_returncode} 2026-12-28 10:00:00\n"
    )
    (run / "sparse-release-sup").mkdir(parents=True, exist_ok=True)
    (run / "sparse-release-sup" / "ACCEPTED").write_text(
        "returncode=0 2026-12-28 11:00:00\n"
    )
    sparse_out = run / "release-out" / _SPARSE_BUILD
    dense_out = run / "release-out" / dense_build
    for out, run_id in ((sparse_out, _SPARSE_RUN_ID), (dense_out, _DENSE_RUN_ID)):
        (out / "artifacts").mkdir(parents=True, exist_ok=True)
        record = {
            "staging": {"run_id": run_id},
            "layout": {
                "artifact_root": "artifacts",
                "dataset_filename": _DENSE_DATASET,
            },
        }
        (out / "build_record.json").write_text(json.dumps(record))
        (out / "check_results.json").write_text("{}")
        (out / "artifacts" / _DENSE_DATASET).write_text("households")
    base_out = run / "base-out"
    base_out.mkdir(exist_ok=True)
    (base_out / "check_results.json").write_text("{}")
    (fixture / "settings.json").write_text(
        json.dumps(
            {
                "national_release": _NATIONAL_RELEASE,
                "local_release": _LOCAL_RELEASE,
                "builds": {_SPARSE_BUILD: _SPARSE_BUILD, dense_build: dense_build},
                "local_build": _LOCAL_BUILD,
                "reports": {
                    _SPARSE_BUILD: sparse_report or _report(),
                    dense_build: dense_report or _DENSE_REPORT,
                    _LOCAL_BUILD: local_report or _report(),
                },
                "fills_returncode": fills_returncode,
                "fills_report": fills_report or {"passed": True, "refusals": []},
                "failing_steps": list(failing_steps),
                "made_current_builds": list(made_current_builds),
                "failing_uploads": list(failing_uploads),
                "verify_without_report": list(verify_without_report),
                "failing_after_listing": list(failing_after_listing),
                "failing_after_staging": list(failing_after_staging),
            }
        )
    )
    settings = {
        "RUN_ROOT": str(run_root),
        "RUN": str(run),
        "REL_OUT": str(sparse_out),
        "RID": _SPARSE_BUILD,
        "PY": sys.executable,
        "C": _COMMIT,
        "PC": _COMMIT,
        "LC": local_commit,
        "PEUS": "2.145.3",
        "BASE_H5": str(base_out / "base_populace_us_2024_puf_support.h5"),
        "BASE_SHA": "b" * 64,
        "FEED": _FEED,
        "FEED_SHA": _FEED_SHA,
        "PF_BLOCKED": blocked,
        "PF_ACCEPT": "0 2",
        "BUILT_FAILED_GATES_RC": "3",
        "REL_RC": "0",
        "BUILD_FAILED_GATES": "0",
        "SPARSE_BUILT_HOUSEHOLDS": "57240",
        "SPARSE_KEPT_HOUSEHOLDS": "",
        "SPARSE_SIZE": "57240 households asked for; its build record names no count kept",
        "DENSE_RID": dense_build,
        "DENSE_REL_OUT": str(dense_out),
        "DENSE_REL_RC": str(dense_release_returncode),
        "DENSE_BUILD_FAILED_GATES": "1" if dense_release_returncode == 3 else "0",
        "DENSE_DRY_RUN": "not run",
        "ROUTE_A_BUILD_CHECKS": "enforce",
        "ROUTE_A_PROMOTION_CHECKS": promotion_checks,
        "ROUTE_A_STAGING": staging,
        "REFERENCE_BUILD": "",
        "LOG": str(run_root / "route_a.log"),
        "MODE": "run",
        "W": str(worktree),
        "PW": str(worktree),
        "LW": str(local_worktree),
        "LOCAL_AREA": local_area,
        "LOCAL_PUMA_LADDER": str(ladder),
        "LOCAL_STAGING_ARGS": staging_args,
        "LOCAL_RELEASE_ARGS": release_args,
        "UV": _UV,
        "TOKEN_WRAPPER": str(ROUTE_A_TOOLS / "with_hf_token.sh"),
        "AGENT_SECRET": str(secret),
        "BUILD_ENV": '{"PYTHONUNBUFFERED": "1"}',
        "PF_ENV": '{"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}',
    }
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]
    acceptance = source[
        source.index("stage_done() {") : source.index("# --- 1. Clean worktree")
    ]
    functions = "".join(
        _function(source, name) + "\n"
        for name in (
            "dry_run_outcome",
            "certify_command",
            "verify_command",
            "stage_bundle_command",
            "upload_command",
        )
    )
    script = "set -u\n" + "".join(
        f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
    )
    script += f"export ROUTE_A_FAKE_FIXTURE={shlex.quote(str(fixture))}\n"
    script += helpers + acceptance
    script += f". {shlex.quote(str(ROUTE_A_TOOLS / 'local_area.sh'))}\n"
    script += (
        "NOSECRETS=(/usr/bin/env -u HF_TOKEN HF_HUB_OFFLINE=1)\n"
        "PROBE_LAUNCHER=(/usr/bin/env -u HF_TOKEN)\n"
        'PF_COMMON=(--base-h5 "$BASE_H5")\n'
        "PF_MODE=(--new-lineage)\n"
        "wait_prior_supervisor() { :; }\n"
        "write_config() {\n"
        "  local name=$1 wall=$3 cpu=$4 cwd=$5 envj=$6; shift 7\n"
        '  "$PY" -c \'import json, sys; json.dump({"argv": sys.argv[6:], '
        '"cwd": sys.argv[2], "env": json.loads(sys.argv[3]), '
        '"wall_seconds": int(sys.argv[4]), "cpu_seconds": int(sys.argv[5])}, '
        'open(sys.argv[1], "w"), indent=1)\' '
        '"$RUN/$name-config.json" "$cwd" "$envj" "$wall" "$cpu" "$@"\n'
        "}\n"
        "run_stage() {\n"
        "  local name=$1 accept=$2 dir=$RUN/$1-sup rc\n"
        '  if rc=$(result_accepted "$dir" "$accept"); then\n'
        '    echo "returncode=$rc fixture" > "$dir/ACCEPTED"; return 0\n'
        "  fi\n"
        '  mkdir -p "$dir"\n'
        '  echo "$name" >> "$RUN/stages-run.txt"\n'
        '  "$PY" -c \'import json, os, subprocess, sys\n'
        "config = json.load(open(sys.argv[1]))\n"
        'with open(sys.argv[2], "w") as log:\n'
        '    sys.exit(subprocess.run(config["argv"], cwd=config["cwd"], '
        'env={**os.environ, **config["env"]}, stdout=log, '
        "stderr=subprocess.STDOUT).returncode)' "
        '"$RUN/$name-config.json" "$dir/run.log"\n'
        "  rc=$?\n"
        '  case " $accept " in *" $rc "*) '
        'echo "returncode=$rc fixture" > "$dir/ACCEPTED"; return 0 ;; esac\n'
        '  fail "$name exited $rc; log $dir/run.log"\n'
        "}\n"
        'release_upload_state() { cat "$ROUTE_A_FAKE_FIXTURE/hub-$1.txt" '
        "2>/dev/null || echo '0 0'; }\n"
        'upload_state() { release_upload_state "$1" "$REL_RELEASE"; }\n'
        # The run ID microcosm-stage-release-build names a verified folder by,
        # which reads a report the fixture's folders do not list.
        'verification_run_id() { echo "$(release_folder_build "$1")-v-fixture"; }\n'
        # What the fake staging repository holds under run $1, in place of
        # the driver's read of the Hub: absent, also when the run holds
        # another build, as staged_report_state says.
        "staged_state() {\n"
        '  "$PY" - "$ROUTE_A_FAKE_FIXTURE/staged/$1" "${2:-$REL_DIR}" <<\'EOF\'\n'
        "import hashlib\n"
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        "held, folder = Path(sys.argv[1]), Path(sys.argv[2])\n"
        'build = json.loads((folder / "release_manifest.json").read_text())["build"]\n'
        'report = (folder / "verification_report.json").read_bytes()\n'
        "holding = held.read_text().split() if held.is_file() else []\n"
        "if not holding or holding[0] != build:\n"
        '    print("absent")\n'
        "elif holding[1] == hashlib.sha256(report).hexdigest():\n"
        '    print("same_report")\n'
        "else:\n"
        '    print("other_report")\n'
        "EOF\n"
        "}\n"
    )
    script += functions + source[start:]
    (run / "stages-run.txt").unlink(missing_ok=True)
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        env={"PATH": os.environ["PATH"]},
    )
    calls = (
        [json.loads(line) for line in calls_file.read_text().splitlines()]
        if calls_file.exists()
        else []
    )
    return result, run_root, calls


def _function(source: str, name: str) -> str:
    match = re.search(rf"(?ms)^{name}\(\)\s*\{{.*?^\}}", source)
    assert match is not None, f"driver has no {name} function"
    return match.group(0)


def _stages(run_root: Path) -> list[str]:
    """The stages this run ran, in order."""
    path = run_root / "run-abc" / "stages-run.txt"
    return path.read_text().splitlines() if path.exists() else []


def _config(run_root: Path, stage: str) -> dict:
    return json.loads((run_root / "run-abc" / f"{stage}-config.json").read_text())


def _calls_of(calls: list[dict], command: str) -> list[dict]:
    return [call for call in calls if call["command"] == command]


def _call(calls: list[dict], command: str) -> dict:
    (found,) = _calls_of(calls, command)
    return found


def _step(calls: list[dict], step: str) -> dict:
    (found,) = [
        call
        for call in _calls_of(calls, "build_us_acs_local_release.py")
        if _option(call["argv"], "--stage") == step
    ]
    return found


def _option(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def _hand_off(run_root: Path, name: str = "ROUTE_A_DONE.json") -> dict:
    return json.loads((run_root / name).read_text())


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def test_a_passed_sparse_build_continues_into_the_local_area_build(
    tmp_path: Path,
) -> None:
    """A run whose sparse build's report has a passed build group, whose
    dense release exited 0 and whose preflights were not blocked certifies,
    verifies, stages and uploads the dense build, then makes the local-area
    build from it, whatever the sparse report's promotion group says."""
    result, root, _ = _local_area_run(tmp_path / "a")
    assert result.returncode == 0, _output(result)
    assert _stages(root) == _NATIONAL_STAGES + _DENSE_STAGES + _LOCAL_STAGES
    hand_off = _hand_off(root)
    assert hand_off["local_area"]["build"] == _LOCAL_BUILD
    assert hand_off["local_area"]["uploaded"] is True

    not_current, root, _ = _local_area_run(
        tmp_path / "b", sparse_report=_report(promotion="failed")
    )
    assert not_current.returncode == 5, _output(not_current)
    assert _stages(root) == _NATIONAL_STAGES + _DENSE_STAGES + _LOCAL_STAGES


def test_a_failed_sparse_build_group_stops_before_it(tmp_path: Path) -> None:
    """A sparse build whose report's build group failed is not uploaded, and
    no local-area stage runs: the run ends with its national outcome, 3."""
    result, root, calls = _local_area_run(
        tmp_path, sparse_report=_report(build="failed")
    )
    assert result.returncode == 3, _output(result)
    assert not [stage for stage in _stages(root) if stage.startswith("local-")]
    assert not _calls_of(calls, "build_us_acs_multispine_base.py")
    local_area = _hand_off(root)["local_area"]
    assert local_area["build"] is None
    assert local_area["uploaded"] is False
    assert "the sparse build's report has a failed build group" in local_area["not_run"]


def test_a_failed_dense_release_stops_before_it(tmp_path: Path) -> None:
    """A dense release stage that did not exit 0 (3: it failed its release
    checks) gets no dense stage and no local-area stage."""
    result, root, calls = _local_area_run(tmp_path, dense_release_returncode=3)
    assert result.returncode == 0, _output(result)
    assert _stages(root) == _NATIONAL_STAGES
    assert [_call(calls, "certify_build.py")["argv"][0]] == [
        str(root / "run-abc" / "release-out" / _SPARSE_BUILD)
    ]
    hand_off = _hand_off(root)
    assert hand_off["dense_build"]["verdict"] is None
    assert hand_off["dense_build"]["uploaded"] is False
    assert "the dense release stage exited 3" in hand_off["local_area"]["not_run"]


def test_the_local_area_build_reads_the_dense_household_file(tmp_path: Path) -> None:
    """local-staging (R1) reads the dense build's H5, the file its build
    record names, with its release manifest as the donor's; materialize reads
    the run's feed and the dense build's SNAP take-up report; every R2 step
    reads R1's staging."""
    result, root, calls = _local_area_run(tmp_path)
    assert result.returncode == 0, _output(result)
    dense_out = root / "run-abc" / "release-out" / _DENSE_BUILD
    dense_release = dense_out / "releases" / _NATIONAL_RELEASE
    local = root / "run-abc" / "local"
    staging = _call(calls, "build_us_acs_multispine_base.py")
    assert _option(staging["argv"], "--base-h5") == str(
        dense_out / "artifacts" / _DENSE_DATASET
    )
    assert _option(staging["argv"], "--donor-release-manifest") == str(
        dense_release / "release_manifest.json"
    )
    assert _option(staging["argv"], "--out-h5") == str(
        local / "acs_multispine_staging.h5"
    )
    assert _option(staging["argv"], "--summary") == str(
        local / "acs_multispine_staging.summary.json"
    )
    assert _option(staging["argv"], "--puma-ladder") == str(
        tmp_path / "us_puma_ladder_2020.npz"
    )
    assert staging["argv"][-4:] == ["--period", "2024", "--seed", "0"]
    # Online without credentials, as the probe runs, with the runbook's
    # memory limits.
    assert staging["env"]["HF_TOKEN"] is None
    assert staging["env"]["HF_HUB_OFFLINE"] is None
    assert staging["env"]["POPULACE_ACS_POOL_PEAK_LIMIT_BYTES"] == "100000000000"
    assert staging["env"]["POPULACE_STAGING_EXPORT_PEAK_LIMIT_BYTES"] == "100000000000"
    materialize = _step(calls, "materialize")
    assert _option(materialize["argv"], "--feed") == _FEED
    assert _option(materialize["argv"], "--feed-sha256") == _FEED_SHA
    assert _option(materialize["argv"], "--donor-snap-take-up") == str(
        dense_release / "us_snap_state_take_up.json"
    )
    for step in _LOCAL_RELEASE_STEPS:
        argv = _step(calls, step)["argv"]
        assert _option(argv, "--staging-h5") == str(local / "acs_multispine_staging.h5")
        assert _option(argv, "--checkpoint-dir") == str(local / "checkpoints")
        assert _option(argv, "--checks") == "enforce"
        assert " ".join(argv).endswith(_LOCAL_RELEASE_ARGS)


def test_the_local_area_build_ends_in_verify_stage_and_upload(tmp_path: Path) -> None:
    """local-verify, local-stage-bundle and local-upload run 3.1 · 6's three
    commands on the local-area release folder, with the local part file and
    the builder's token, and the hand-off names their results."""
    result, root, calls = _local_area_run(tmp_path)
    assert result.returncode == 0, _output(result)
    local = root / "run-abc" / "local"
    release_dir = local / "out" / "releases" / _LOCAL_RELEASE
    [_, _, local_verify] = _calls_of(calls, "microcosm-verify-release-build")
    assert local_verify["argv"] == [
        str(release_dir),
        "--artifact-root",
        str(local / "out"),
        "--part-results",
        str(local / "checkpoints" / "check_results.json"),
        "--checks",
        "promotion=enforce",
    ]
    [_, _, local_stage] = _calls_of(calls, "microcosm-stage-release-build")
    run_id = _option(local_stage["argv"], "--run-id")
    assert _LOCAL_RUN_ID.fullmatch(run_id)
    [_, _, local_upload] = _calls_of(calls, "microcosm-publish-release-build")
    assert local_upload["argv"] == [
        str(release_dir),
        "--repo-id",
        _US_RELEASE_REPOSITORY,
        "--artifact-root",
        str(local / "out"),
    ]
    assert local_upload["env"]["UV"] == _UV
    for call in (local_verify, local_stage, local_upload):
        assert call["env"]["HF_TOKEN"] == _BUILDER_TOKEN
        assert call["worktree"] == str(tmp_path / f"worktree-{_COMMIT[:12]}")
    report = release_dir / "verification_report.json"
    assert _hand_off(root)["local_area"] == {
        "build": _LOCAL_BUILD,
        "local_commit": _COMMIT,
        "verdict": "passed",
        "report": {
            "path": str(report),
            "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        },
        "staged_run_id": run_id,
        "uploaded": True,
        "made_current": True,
        "not_run": None,
        "stopped": None,
        "next": (
            f"The local-area build {_LOCAL_BUILD} is uploaded and is the current "
            "build of microcosm-us-2024-local."
        ),
    }


@pytest.mark.parametrize(
    ("sparse_report", "local_report", "returncode"),
    [
        # National 0 and local-area 3: the local-area report fails its build
        # group, so it is not uploaded.
        (_report(), _report(build="failed"), 3),
        # National 5 and local-area 0.
        (_report(promotion="failed"), _report(), 5),
        # National 0 and local-area 5.
        (_report(), _report(promotion="failed"), 5),
        (_report(), _report(), 0),
    ],
)
def test_the_exit_code_is_the_worse_of_the_national_and_local_area_outcomes(
    tmp_path: Path, sparse_report: dict, local_report: dict, returncode: int
) -> None:
    result, root, _ = _local_area_run(
        tmp_path, sparse_report=sparse_report, local_report=local_report
    )
    assert result.returncode == returncode, _output(result)
    assert "local-stage-bundle" in _stages(root)
    local_build_failed = local_report["groups"]["build"]["verdict"] != "passed"
    assert ("local-upload" in _stages(root)) is not local_build_failed


def test_the_worse_exit_code_orders_3_then_4_then_5_then_0() -> None:
    """worse_exit_code, read alone: the local-area outcome is empty when the
    local-area build did not reach verification."""
    pairs = [
        ("0", "3"),
        ("3", "0"),
        ("4", ""),
        ("5", "0"),
        ("0", "5"),
        ("0", "0"),
        ("4", "5"),
        ("0", ""),
    ]
    script = f". {shlex.quote(str(ROUTE_A_TOOLS / 'local_area.sh'))}\n" + "".join(
        f'worse_exit_code "{national}" "{local}"\n' for national, local in pairs
    )
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=20, check=True
    )
    assert result.stdout.split() == ["3", "3", "4", "5", "5", "0", "4", "0"]


def test_a_dense_build_that_was_not_uploaded_stops_before_the_local_area_build(
    tmp_path: Path,
) -> None:
    """The dense report's build group failed, so dense-upload does not run
    and neither does local-staging: the run ends with its national
    outcome."""
    result, root, calls = _local_area_run(
        tmp_path, dense_report=_report(build="failed", promotion="skipped")
    )
    assert result.returncode == 0, _output(result)
    assert _stages(root) == _NATIONAL_STAGES + _DENSE_STAGES[:3]
    assert len(_calls_of(calls, "microcosm-publish-release-build")) == 1
    hand_off = _hand_off(root)
    assert hand_off["dense_build"]["uploaded"] is False
    assert hand_off["local_area"]["not_run"] == (
        "the dense build was not uploaded: the dense report's build group "
        "failed, release candidate 1"
    )


def test_a_failed_dense_report_is_verified_and_staged(tmp_path: Path) -> None:
    """The fake dense-verify exits 1 for a failed report, which the stage
    accepts, and dense-stage-bundle stages the build with it under the dense
    release stage's own run."""
    result, root, calls = _local_area_run(
        tmp_path, dense_report=_report(build="failed", promotion="skipped")
    )
    assert result.returncode == 0, _output(result)
    run = root / "run-abc"
    assert (
        (run / "dense-verify-sup" / "ACCEPTED").read_text().startswith("returncode=1 ")
    )
    [_, dense_stage] = _calls_of(calls, "microcosm-stage-release-build")
    dense_release = run / "release-out" / _DENSE_BUILD / "releases" / _NATIONAL_RELEASE
    assert dense_stage["argv"][0] == str(dense_release)
    assert _option(dense_stage["argv"], "--run-id") == _DENSE_RUN_ID
    dense_build = _hand_off(root)["dense_build"]
    assert dense_build["verdict"] == "failed"
    assert dense_build["staged_run_id"] == _DENSE_RUN_ID
    assert dense_build["report"]["path"] == str(
        dense_release / "verification_report.json"
    )


@pytest.mark.parametrize("staging", ["1", "0"])
def test_only_the_package_step_stages_and_gets_the_token(
    tmp_path: Path, staging: str
) -> None:
    """With ROUTE_A_STAGING=1, local-package alone among the stages before
    local-verify runs with the builder's token, under the telemetry run
    LOCAL_RUN_ID that local-stage-bundle stages the bundle under. With
    ROUTE_A_STAGING=0 it runs as the other steps do, with --no-staging, and
    local-stage-bundle does not run."""
    result, root, calls = _local_area_run(tmp_path, staging=staging)
    assert result.returncode == 0, _output(result)
    package = _step(calls, "package")
    others = [_step(calls, step) for step in _LOCAL_RELEASE_STEPS[:-1]] + [
        _call(calls, "check_us_acs_local_reviewed_fills.py")
    ]
    for call in others:
        assert call["env"]["HF_TOKEN"] is None
        assert call["env"]["HF_HUB_OFFLINE"] == "1"
        assert call["env"]["MICROCOSM_TELEMETRY_RUN_ID"] is None
        assert "--no-staging" not in call["argv"]
    assert _call(calls, "build_us_acs_multispine_base.py")["env"]["HF_TOKEN"] is None
    local_area = _hand_off(root)["local_area"]
    if staging == "1":
        assert package["env"]["HF_TOKEN"] == _BUILDER_TOKEN
        run_id = package["env"]["MICROCOSM_TELEMETRY_RUN_ID"]
        assert _LOCAL_RUN_ID.fullmatch(run_id)
        assert "--no-staging" not in package["argv"]
        [*_, local_stage] = _calls_of(calls, "microcosm-stage-release-build")
        assert _option(local_stage["argv"], "--run-id") == run_id
        assert "local-stage-bundle" in _stages(root)
        assert local_area["staged_run_id"] == run_id
    else:
        assert package["env"]["HF_TOKEN"] is None
        assert package["env"]["HF_HUB_OFFLINE"] == "1"
        assert package["env"]["MICROCOSM_TELEMETRY_RUN_ID"] is None
        assert package["argv"][-1 - len(_LOCAL_RELEASE_ARGS.split())] == "--no-staging"
        assert "local-stage-bundle" not in _stages(root)
        assert not [
            call
            for call in _calls_of(calls, "microcosm-stage-release-build")
            if _LOCAL_RELEASE in call["argv"][0]
        ]
        assert local_area["staged_run_id"] is None
    assert _option(package["argv"], "--out") == str(root / "run-abc" / "local" / "out")


def test_blocked_preflights_skip_the_dense_upload_and_the_local_area_build(
    tmp_path: Path,
) -> None:
    """A run whose release-gate preflights were blocked (an empty
    PREFLIGHT_NEW_LINEAGE_ARGS) verifies and stages the dense build, uploads
    neither build, runs no local-area stage, writes ROUTE_A_BLOCKED.json and
    exits 4."""
    result, root, calls = _local_area_run(tmp_path, blocked="1")
    assert result.returncode == 4, _output(result)
    stages = _stages(root)
    assert stages[-1] == "dense-stage-bundle"
    assert not [stage for stage in stages if stage.startswith("local-")]
    assert "dense-upload" not in stages
    assert not _calls_of(calls, "microcosm-publish-release-build")
    blocked = _hand_off(root, "ROUTE_A_BLOCKED.json")
    assert blocked["dense_build"]["uploaded"] is False
    assert blocked["local_area"]["not_run"] == (
        "the dense build was not uploaded: the release-gate preflights were blocked"
    )
    assert not (root / "ROUTE_A_DONE.json").exists()


@pytest.mark.parametrize("staging", ["1", "0"])
def test_the_dense_build_is_staged_uploaded_and_never_made_current(
    tmp_path: Path, staging: str
) -> None:
    """The dense build is certified, verified with its promotion group
    skipped, staged under its release stage's run (unless ROUTE_A_STAGING=0)
    and uploaded into the national release by the builder's token, without
    being made current."""
    result, root, calls = _local_area_run(tmp_path, staging=staging)
    assert result.returncode == 0, _output(result)
    dense_out = root / "run-abc" / "release-out" / _DENSE_BUILD
    dense_release = dense_out / "releases" / _NATIONAL_RELEASE
    [_, dense_certify] = _calls_of(calls, "certify_build.py")
    assert dense_certify["argv"][0] == str(dense_out)
    assert ("--no-staging" in dense_certify["argv"]) is (staging == "0")
    [_, dense_verify, _] = _calls_of(calls, "microcosm-verify-release-build")
    assert dense_verify["argv"][0] == str(dense_release)
    assert dense_verify["argv"][-2:] == ["--checks", "promotion=skip"]
    assert _option(dense_verify["argv"], "--artifact-root") == str(
        dense_out / "artifacts"
    )
    stage_calls = [
        call
        for call in _calls_of(calls, "microcosm-stage-release-build")
        if call["argv"][0] == str(dense_release)
    ]
    [_, dense_upload, _] = _calls_of(calls, "microcosm-publish-release-build")
    assert dense_upload["argv"] == [
        str(dense_release),
        "--repo-id",
        _US_RELEASE_REPOSITORY,
        "--artifact-root",
        str(dense_out / "artifacts"),
    ]
    assert dense_upload["env"]["HF_TOKEN"] == _BUILDER_TOKEN
    assert dense_upload["env"]["UV"] == _UV
    dense_build = _hand_off(root)["dense_build"]
    assert dense_build["uploaded"] is True
    assert dense_build["made_current"] is False
    assert dense_build["verdict"] == "failed"
    if staging == "1":
        [dense_stage] = stage_calls
        assert _option(dense_stage["argv"], "--run-id") == _DENSE_RUN_ID
        assert dense_build["staged_run_id"] == _DENSE_RUN_ID
    else:
        assert stage_calls == []
        assert "dense-stage-bundle" not in _stages(root)
        assert dense_build["staged_run_id"] is None


def test_the_local_area_donor_names_the_uploaded_dense_build(tmp_path: Path) -> None:
    """R1 reads its donor's identity from the release manifest it is given
    (--donor-release-manifest), which names the dense build as a build of
    the national release; that build is the one dense-upload uploaded into
    the US release repository before local-staging starts."""
    result, root, calls = _local_area_run(tmp_path)
    assert result.returncode == 0, _output(result)
    staging = _call(calls, "build_us_acs_multispine_base.py")
    manifest = json.loads(
        Path(_option(staging["argv"], "--donor-release-manifest")).read_text()
    )
    assert manifest == {"release": _NATIONAL_RELEASE, "build": _DENSE_BUILD}
    commands = [call["command"] for call in calls]
    dense_upload = [
        index
        for index, call in enumerate(calls)
        if call["command"] == "microcosm-publish-release-build"
        and _NATIONAL_RELEASE in call["argv"][0]
        and _DENSE_BUILD in call["argv"][0]
    ]
    assert dense_upload == [commands.index("build_us_acs_multispine_base.py") - 1]
    assert (tmp_path / "fixture" / f"hub-{_DENSE_BUILD}.txt").read_text() == "1 0\n"
    assert (
        _option(calls[dense_upload[0]]["argv"], "--repo-id") == _US_RELEASE_REPOSITORY
    )


def test_a_refused_fill_check_stops_for_review(tmp_path: Path) -> None:
    """A reviewed-fill check whose refusals are all the register's stops the
    run with exit 6 and a message naming its report, the register and the
    runbook section; the check runs again on the next run, the staging is
    kept."""
    result, root, calls = _local_area_run(
        tmp_path, fills_returncode=2, fills_report=_REGISTER_REFUSAL
    )
    assert result.returncode == 6, _output(result)
    report = root / "run-abc" / "local" / "reviewed_fills_precheck.json"
    [message] = [line for line in result.stdout.splitlines() if "REVIEW NEEDED" in line]
    assert str(report) in message
    assert _REGISTER in message
    assert "section 3 of docs/us-county-files-final-build.md" in message
    assert "LOCAL_COMMIT" in message
    assert _stages(root)[-1] == "local-fills-check"
    assert not _calls_of(calls, "build_us_acs_local_release.py")
    assert not (root / "run-abc" / "local-fills-check-sup").exists()
    assert not (root / "ROUTE_A_FAILED").exists()
    # The national builds' hand-off is written before the local-area stages
    # run, and the stop is added to it (review round 1).
    hand_off = _hand_off(root)
    assert hand_off["uploaded"] is True
    assert hand_off["dense_build"]["uploaded"] is True
    assert hand_off["local_area"]["stopped"] == (
        f"stopped for a reviewed-fill ruling: read {report}"
    )

    again, root, calls = _local_area_run(
        tmp_path, fills_returncode=2, fills_report=_REGISTER_REFUSAL
    )
    assert again.returncode == 6, _output(again)
    assert _stages(root) == ["local-fills-check"]
    assert [call["command"] for call in calls] == [
        "check_us_acs_local_reviewed_fills.py"
    ]


def test_a_staging_refusal_fails_the_fill_check_stage(tmp_path: Path) -> None:
    """A refusal of the staging itself, which no ruling fixes, fails the
    stage (exit 1) naming the report."""
    result, root, calls = _local_area_run(
        tmp_path, fills_returncode=2, fills_report=_STAGING_REFUSAL
    )
    assert result.returncode == 1, _output(result)
    failure = (root / "ROUTE_A_FAILED").read_text()
    assert str(root / "run-abc" / "local" / "reviewed_fills_precheck.json") in failure
    assert "refused the staging itself" in failure
    assert not _calls_of(calls, "build_us_acs_local_release.py")
    hand_off = _hand_off(root)
    assert hand_off["uploaded"] is True
    assert hand_off["dense_build"]["uploaded"] is True
    assert hand_off["local_area"]["stopped"] == (
        "the run had not finished the local-area stages"
    )


def test_a_new_dense_donor_continues_into_calibration(tmp_path: Path) -> None:
    """A dense build no person has reviewed is the donor without a stop: the
    local-area tool measures its limitations at materialize (3.1 · 8), so
    local-calibrate follows local-materialize, and the run does not exit 6."""
    new_dense_build = "populace-us-2024-dense-never-reviewed"
    result, root, calls = _local_area_run(tmp_path, dense_build=new_dense_build)
    assert result.returncode == 0, _output(result)
    stages = _stages(root)
    assert stages[stages.index("local-materialize") + 1] == "local-calibrate"
    staging = _call(calls, "build_us_acs_multispine_base.py")
    assert new_dense_build in _option(staging["argv"], "--base-h5")


def test_a_rerun_at_the_local_commit_continues_in_the_same_run_directory(
    tmp_path: Path,
) -> None:
    """After a review stop, a rerun with LOCAL_COMMIT set to a later commit
    that holds the ruling keeps every finished stage, and runs the
    reviewed-fill check and the stages from local-materialize on in
    LOCAL_COMMIT's worktree, in the same run directory."""
    stopped, root, _ = _local_area_run(
        tmp_path, fills_returncode=2, fills_report=_REGISTER_REFUSAL
    )
    assert stopped.returncode == 6, _output(stopped)
    result, root, calls = _local_area_run(tmp_path, local_commit=_LATER_COMMIT)
    assert result.returncode == 0, _output(result)
    assert _stages(root) == _LOCAL_STAGES[1:]
    local_worktree = str(tmp_path / f"worktree-{_LATER_COMMIT[:12]}")
    assert {call["worktree"] for call in calls} == {local_worktree}
    for stage in _LOCAL_STAGES[1:]:
        assert _config(root, stage)["cwd"] == local_worktree
    assert _hand_off(root)["local_area"]["local_commit"] == _LATER_COMMIT
    assert (
        (root / "run-abc" / "local-package.run_id")
        .read_text()
        .startswith(_LATER_COMMIT + " ")
    )


def test_a_changed_local_commit_reruns_from_materialize(tmp_path: Path) -> None:
    """A rerun at another LOCAL_COMMIT after the local-area build finished
    keeps the staging and runs the reviewed-fill check and every stage from
    local-materialize on again, setting aside the earlier package's output;
    the package chooses its run anew."""
    first, root, _ = _local_area_run(tmp_path)
    assert first.returncode == 0, _output(first)
    first_run = (root / "run-abc" / "local-package.run_id").read_text()
    assert first_run.startswith(_COMMIT + " ")
    result, root, calls = _local_area_run(tmp_path, local_commit=_LATER_COMMIT)
    assert result.returncode == 0, _output(result)
    assert _stages(root) == _LOCAL_STAGES[1:]
    assert not _calls_of(calls, "build_us_acs_multispine_base.py")
    run = root / "run-abc"
    assert list(run.glob("local-materialize-sup.at-cccccccccccc-*"))
    assert list((run / "local").glob("out.set-aside-*"))
    assert (run / "local-package.run_id").read_text().startswith(_LATER_COMMIT + " ")
    package = _step(calls, "package")
    assert (
        package["env"]["MICROCOSM_TELEMETRY_RUN_ID"]
        == ((run / "local-package.run_id").read_text().split()[1])
    )

    same, root, calls = _local_area_run(tmp_path, local_commit=_LATER_COMMIT)
    assert same.returncode == 0, _output(same)
    assert _stages(root) == []
    assert calls == []


#: The options host_resources adds to both build tools' parsers, through
#: module constants.
_RESOURCE_OPTIONS = ("--memory-budget", "--max-cores")
#: The local-area tools of the throwaway repository's commits, each with
#: the options it declares: the driver's, and those the tests' settings pass.
_FIXTURE_TOOLS = {
    "tools/_legacy/build_us_acs_multispine_base.py": (
        "--base-h5 --donor-release-manifest --puma-ladder --out-h5 --summary "
        "--inputs-dir --period --seed"
    ),
    "tools/check_us_acs_local_reviewed_fills.py": "--staging-summary --out",
    "tools/build_us_acs_local_release.py": (
        "--stage --staging-h5 --staging-summary --checkpoint-dir --ladder "
        "--out-h5 --checks --feed --feed-sha256 --donor-snap-take-up --out "
        "--no-staging --families --seed"
    ),
    "tools/us_acs_local_county_surface.py": "--county-facts --county-facts-sha256",
    "packages/microcosm-build/src/microcosm/build/host_resources.py": (
        "--memory-budget --max-cores"
    ),
}


def _declaring(options: str) -> str:
    return "".join(f"parser.add_argument({option!r})\n" for option in options.split())


def _declaring_by_constants(options: str) -> str:
    """Declarations through module constants, as host_resources makes them."""
    names = [f"OPTION_{index}" for index in range(len(options.split()))]
    constants = "".join(
        f"{name}: Final = {option!r}\n"
        for name, option in zip(names, options.split(), strict=True)
    )
    return constants + "".join(f"parser.add_argument({name})\n" for name in names)


def _git_repository(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A throwaway repository standing in for ``$MAIN``: the build commit,
    a later commit on main that holds a ruling, a later commit that locks
    another policyengine-us, and a commit beside the build commit's history.
    Returns it and those commits' IDs."""
    main = tmp_path / "main-repo"
    main.mkdir(parents=True)
    git = [
        "git",
        "-C",
        str(main),
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]

    def run(*args: str) -> str:
        return subprocess.run(
            [*git, *args], check=True, capture_output=True, text=True, timeout=20
        ).stdout.strip()

    def commit(files: dict[str, str], message: str) -> str:
        for relative, text in files.items():
            path = main / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        run("add", "-A")
        run("commit", "-q", "-m", message)
        return run("rev-parse", "HEAD")

    def lock(version: str) -> str:
        return (
            'version = 1\n\n[[package]]\nname = "policyengine-us"\n'
            f'version = "{version}"\n'
        )

    run("init", "-q")
    tools = {tool: _declaring(options) for tool, options in _FIXTURE_TOOLS.items()}
    resources = "packages/microcosm-build/src/microcosm/build/host_resources.py"
    tools[resources] = _declaring_by_constants(_FIXTURE_TOOLS[resources])
    root = commit({"uv.lock": lock("1.0.0"), "README": "root\n", **tools}, "root")
    build = commit({"README": "build\n"}, "build")
    ruling = commit({_REGISTER: "ruling\n"}, "ruling")
    run("update-ref", "refs/remotes/origin/main", ruling)
    run("checkout", "-q", "-b", "engine", build)
    engine = commit({"uv.lock": lock("2.0.0")}, "engine")
    run("update-ref", "refs/remotes/origin/engine", engine)
    run("checkout", "-q", "-b", "beside", root)
    beside = commit({"README": "beside\n"}, "beside")
    run("update-ref", "refs/remotes/origin/beside", beside)
    return main, {"build": build, "ruling": ruling, "engine": engine, "beside": beside}


def _commit_check(
    tmp_path: Path,
    local_commit: str,
    arguments: tuple[str, ...] = (),
    **settings: str,
) -> list[str]:
    main, commits = _git_repository(tmp_path)
    # run_driver_settings runs a copy of the driver from tmp_path, its
    # SCRIPT_DIR, so the option checker the check calls goes beside it.
    shutil.copyfile(ROUTE_A_TOOLS / "check_flags.py", tmp_path / "check_flags.py")
    result = run_driver_settings(
        tmp_path,
        {"MAIN": str(main), "LOCAL_AREA": "1", **settings},
        f"\ncheck_commit {commits['build']} {commits['build']} {commits[local_commit]}\n"
        """
for x in ${COMMIT_NOTES[@]+"${COMMIT_NOTES[@]}"}; do printf 'NOTE %s\\n' "$x"; done
for x in ${COMMIT_BLOCKERS[@]+"${COMMIT_BLOCKERS[@]}"}; do printf 'BLOCKER %s\\n' "$x"; done
""",
        arguments,
    )
    assert result.returncode == 0, result.stderr.decode()
    return [
        line.replace(commits["build"], "<build>").replace(
            commits[local_commit], "<local>"
        )
        for line in result.stdout.decode().splitlines()
    ]


def test_the_local_commit_must_descend_from_the_build_commit(tmp_path: Path) -> None:
    """LOCAL_COMMIT must be the build commit or a later commit on its
    history; one on main that descends from it is accepted."""
    accepted = _commit_check(
        tmp_path / "a", "ruling", LOCAL_PUMA_LADDER="/fixture/ladder"
    )
    assert (
        "NOTE local-area commit <local> descends from the build commit <build>"
        in accepted
    )
    assert not [line for line in accepted if line.startswith("BLOCKER local-area")]
    assert not [
        line for line in accepted if "LOCAL_COMMIT" in line and "BLOCKER" in line
    ]

    beside = _commit_check(
        tmp_path / "b",
        "beside",
        LOCAL_PUMA_LADDER="/fixture/ladder",
        REQUIRE_ON_MAIN="0",
    )
    assert (
        "BLOCKER local-area commit <local> (LOCAL_COMMIT) does not descend from the "
        "build commit <build>: the local-area build continues the run's own builds, "
        "so LOCAL_COMMIT must be the build commit or a later commit on its history"
    ) in beside


def test_the_local_commit_must_lock_the_same_policyengine_us(tmp_path: Path) -> None:
    lines = _commit_check(
        tmp_path, "engine", LOCAL_PUMA_LADDER="/fixture/ladder", REQUIRE_ON_MAIN="0"
    )
    assert (
        "BLOCKER uv.lock at the local-area commit <local> (LOCAL_COMMIT) locks "
        "policyengine-us 2.0.0, and at the build commit <build> 1.0.0: the "
        "local-area build must run on the engine the dense build was made on"
    ) in lines
    assert (
        "NOTE local-area commit <local> descends from the build commit <build>" in lines
    )


#: The settings of a run that builds the local-area build.
_LOCAL_AREA_SETTINGS = {"LOCAL_AREA": "1", "LOCAL_PUMA_LADDER": "/fixture/ladder"}


@pytest.mark.parametrize(
    ("settings", "refusal"),
    [
        ({"LOCAL_AREA": "1"}, "set LOCAL_PUMA_LADDER"),
        (
            {"LOCAL_AREA": "1", "LOCAL_PUMA_LADDER": "ladder.npz"},
            "must be an absolute path",
        ),
        ({"LOCAL_AREA": "yes"}, "LOCAL_AREA must be 0 or 1"),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_STAGING_ARGS": "--base-h5 other.h5"},
            "may not carry --base-h5",
        ),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_STAGING_ARGS": "--allow-esi-premium-gaps"},
            "cannot be released",
        ),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_RELEASE_ARGS": "--checks=report"},
            "set ROUTE_A_CHECKS",
        ),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_RELEASE_ARGS": "--no-staging"},
            "may not carry --no-staging",
        ),
        (
            {
                **_LOCAL_AREA_SETTINGS,
                "LOCAL_RELEASE_ARGS": "--donor-snap-take-up x.json",
            },
            "the driver sets it",
        ),
        # Options that keep the build from being a release, which package
        # would refuse only after days of earlier steps (review round 1).
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_STAGING_ARGS": "--max-households 1000"},
            "cannot be released",
        ),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_RELEASE_ARGS": "--allow-partial-geography"},
            "cannot be released",
        ),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_RELEASE_ARGS": "--sample-fraction 0.1"},
            "cannot be released",
        ),
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_RELEASE_ARGS": "--sample-fraction=0.5"},
            "cannot be released",
        ),
        # The donor's files are where staging recorded them (tracker task
        # 3.1 · 8's options).
        (
            {**_LOCAL_AREA_SETTINGS, "LOCAL_RELEASE_ARGS": "--donor-h5 other.h5"},
            "staging records the dense build's files",
        ),
    ],
)
def test_the_local_area_settings_refuse_what_the_driver_sets(
    tmp_path: Path, settings: dict[str, str], refusal: str
) -> None:
    """A run that builds the local-area build needs its ladder, and refuses
    an option the driver sets or one that keeps the build from being a
    release (exit 64)."""
    result = run_driver_settings(tmp_path, settings, "\necho SETTINGS_READ\n")
    assert result.returncode == 64, result.stdout.decode() + result.stderr.decode()
    assert refusal in result.stderr.decode()
    assert b"SETTINGS_READ" not in result.stdout


@pytest.mark.parametrize(
    "settings",
    [
        {"LOCAL_RELEASE_ARGS": "--sample-fraction 1.0"},
        {"LOCAL_RELEASE_ARGS": "--sample-fraction=1"},
        {"LOCAL_STAGING_ARGS": "--source-manifest /fixture/acs_source_manifest.json"},
    ],
)
def test_the_local_area_settings_accept_a_whole_sample_and_a_source_manifest(
    tmp_path: Path, settings: dict[str, str]
) -> None:
    """A sample fraction of 1 is the whole staging, and the staging's ACS
    source manifest is an option the driver does not set."""
    result = run_driver_settings(
        tmp_path, {**_LOCAL_AREA_SETTINGS, **settings}, "\necho SETTINGS_READ\n"
    )
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()
    assert b"SETTINGS_READ" in result.stdout


def test_the_readme_and_example_document_the_local_area_build() -> None:
    readme = " ".join((ROUTE_A_TOOLS / "README.md").read_text(encoding="utf-8").split())
    assert "## The US local-area build" in readme
    for setting in (
        "LOCAL_AREA",
        "LOCAL_PUMA_LADDER",
        "LOCAL_COMMIT",
        "LOCAL_STAGING_ARGS",
        "LOCAL_RELEASE_ARGS",
    ):
        assert f"| `{setting}` |" in readme
    for stage in _DENSE_STAGES + _LOCAL_STAGES:
        assert f"`{stage}`" in readme
    # The settings rows name what the driver refuses (review round 2).
    [staging_row] = re.findall(r"\| `LOCAL_STAGING_ARGS` \|[^|]*\|", readme)
    assert "`--source-manifest`" not in staging_row
    assert "`--max-households`" in staging_row
    [release_row] = re.findall(r"\| `LOCAL_RELEASE_ARGS` \|[^|]*\|", readme)
    for refused in ("`--allow-`", "`--sample-fraction`", "`--donor-h5`"):
        assert refused in release_row
    assert "`local_area.sh`" in readme
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    assert ': "${LOCAL_AREA:=1}"' in example
    # The driver refuses every fraction but 1 (review round 3).
    assert "--sample-fraction` other than 1" in readme
    assert "below 1" not in readme
    assert "--sample-fraction other than 1" in " ".join(
        line.lstrip("# ") for line in example.splitlines()
    )
    for setting in (
        "LOCAL_PUMA_LADDER",
        "LOCAL_COMMIT",
        "LOCAL_STAGING_ARGS",
        "LOCAL_RELEASE_ARGS",
    ):
        assert f'# : "${{{setting}:=' in example


def test_a_failed_local_area_stage_leaves_the_national_hand_off(
    tmp_path: Path,
) -> None:
    """A local-area stage that fails stops the run (exit 1) after the
    national builds' hand-off is written: it names the sparse build's upload
    and the dense build's, and says the local-area stages had not finished.
    The run that finishes rewrites it (review round 1)."""
    result, root, _ = _local_area_run(tmp_path, failing_steps=("calibrate",))
    assert result.returncode == 1, _output(result)
    assert "local-calibrate" in (root / "ROUTE_A_FAILED").read_text()
    hand_off = _hand_off(root)
    assert hand_off["uploaded"] is True
    assert hand_off["made_current"] is True
    assert hand_off["dense_build"]["uploaded"] is True
    assert hand_off["dense_build"]["made_current"] is False
    assert hand_off["local_area"]["stopped"] == (
        "the run had not finished the local-area stages"
    )
    assert hand_off["local_area"]["uploaded"] is False

    again, root, _ = _local_area_run(tmp_path)
    assert again.returncode == 0, _output(again)
    hand_off = _hand_off(root)
    assert hand_off["local_area"]["stopped"] is None
    assert hand_off["local_area"]["uploaded"] is True


def test_a_dense_build_made_current_stops_the_run(tmp_path: Path) -> None:
    """The dense build's promotion group is skipped, so its upload never makes
    it current; a releases.json that names it current stops the run before
    the local-area build, and the hand-off says the dense build's stages had
    not finished (review round 1)."""
    result, root, calls = _local_area_run(tmp_path, made_current_builds=(_DENSE_BUILD,))
    assert result.returncode == 1, _output(result)
    failure = (root / "ROUTE_A_FAILED").read_text()
    assert f"the dense build {_DENSE_BUILD}" in failure
    assert "current build" in failure
    assert "local-staging" not in _stages(root)
    hand_off = _hand_off(root)
    assert hand_off["uploaded"] is True
    # What the dense build's stages did is recorded as each ends, so the
    # hand-off says the dense build was uploaded and made current, and that
    # the sparse build is no longer current (review round 2).
    assert hand_off["dense_build"]["verdict"] == "failed"
    assert hand_off["dense_build"]["uploaded"] is True
    assert hand_off["dense_build"]["made_current"] is True
    stopped = hand_off["local_area"]["stopped"]
    assert stopped.startswith("the run stopped: ")
    assert _DENSE_BUILD in stopped
    assert "the sparse build is no longer its current build" in stopped

    # When the sparse build was not made current, the hand-off does not say
    # it no longer is (review round 3).
    not_current, root, _ = _local_area_run(
        tmp_path / "sparse-not-current",
        sparse_report=_report(promotion="failed"),
        made_current_builds=(_DENSE_BUILD,),
    )
    assert not_current.returncode == 1, _output(not_current)
    stopped = _hand_off(root)["local_area"]["stopped"]
    assert _DENSE_BUILD in stopped
    assert "no longer" not in stopped


def test_a_blocked_run_whose_report_does_not_allow_its_upload_exits_3(
    tmp_path: Path,
) -> None:
    """A run whose preflights were blocked exits 3, not 4, when the sparse
    build's report does not allow its upload either (target 2; review round
    1): a person reading the exit code fixes the build first."""
    result, root, _ = _local_area_run(
        tmp_path, blocked="1", sparse_report=_report(build="failed")
    )
    assert result.returncode == 3, _output(result)
    assert _hand_off(root, "ROUTE_A_BLOCKED.json")["uploaded"] is False

    passed, _, _ = _local_area_run(tmp_path / "passed", blocked="1")
    assert passed.returncode == 4, _output(passed)


def test_a_new_dense_build_packages_under_a_new_run(tmp_path: Path) -> None:
    """A dense build made again under a new ID sets aside the local-area
    package's stored telemetry run with its stages, so the new build is not
    staged under the run that holds the earlier build's release folder
    (review round 1)."""
    first, root, calls = _local_area_run(tmp_path)
    assert first.returncode == 0, _output(first)
    stored = (root / "run-abc" / "local-package.run_id").read_text()
    other = "populace-us-2024-dense-again"
    again, root, calls = _local_area_run(tmp_path, dense_build=other)
    assert again.returncode == 0, _output(again)
    [set_aside] = (root / "run-abc").glob("local-package.run_id.set-aside-*")
    assert set_aside.read_text() == stored
    assert "local-package" in _stages(root)


def test_a_package_kept_from_a_run_without_staging_is_not_staged_later(
    tmp_path: Path,
) -> None:
    """A local-area package kept from a run with ROUTE_A_STAGING=0 staged no
    run, so a rerun with staging on stops (exit 1) before it would stage the
    release folder under a run that has none of the package's files, and says
    what to set aside (review round 1)."""
    first, root, _ = _local_area_run(tmp_path, staging="0")
    assert first.returncode == 0, _output(first)
    again, root, calls = _local_area_run(tmp_path, staging="1")
    assert again.returncode == 1, _output(again)
    failure = (root / "ROUTE_A_FAILED").read_text()
    assert "local-package ran with ROUTE_A_STAGING=0" in failure
    assert "local-stage-bundle" not in _stages(root)
    assert not [
        call
        for call in _calls_of(calls, "microcosm-stage-release-build")
        if _LOCAL_RELEASE in call["argv"][0]
    ]


def test_a_run_without_the_local_area_build_resolves_no_local_commit(
    tmp_path: Path,
) -> None:
    """With LOCAL_AREA=0 nothing reads LOCAL_COMMIT, so a LOCAL_COMMIT that
    names no commit does not stop the run; with LOCAL_AREA=1 it does (review
    round 1)."""
    main, commits = _git_repository(tmp_path)
    source = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    start = source.index("LC=$C\n")
    end = source.index("refuse_bad_release_args\n", start)
    helpers = source[source.index("log() {") : source.index("free_bytes() {")]

    def resolve(
        local_area: str, mode: str = "run", checks: str = "enforce"
    ) -> subprocess.CompletedProcess[str]:
        settings = {
            "MAIN": str(main),
            "C": commits["build"],
            "MODE": mode,
            "ROUTE_A_BUILD_CHECKS": checks,
            "LOCAL_AREA": local_area,
            "LOCAL_COMMIT": "0" * 40,
            "RUN_ROOT": str(tmp_path),
            "LOG": str(tmp_path / f"route_a-{local_area}-{mode}-{checks}.log"),
        }
        script = "set -u\n" + "".join(
            f"{key}={shlex.quote(value)}\n" for key, value in settings.items()
        )
        script += f". {shlex.quote(str(ROUTE_A_TOOLS / 'local_area.sh'))}\n"
        script += helpers + source[start:end] + 'echo "LC=$LC"\n'
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, timeout=30
        )

    without = resolve("0")
    assert without.returncode == 0, _output(without)
    assert f"LC={commits['build']}" in without.stdout
    with_build = resolve("1")
    assert with_build.returncode == 1, _output(with_build)
    assert "LOCAL_COMMIT " + "0" * 40 + " not found" in with_build.stdout
    # A probe or sample run reaches no local-area stage (review round 2).
    for mode in ("probe", "sample"):
        probe = resolve("1", mode)
        assert probe.returncode == 0, _output(probe)
        assert f"LC={commits['build']}" in probe.stdout
    # Nor does a run whose checks are skipped, which ends after its sparse
    # build (review round 3).
    skipped = resolve("1", "run", "skip")
    assert skipped.returncode == 0, _output(skipped)
    assert f"LC={commits['build']}" in skipped.stdout


def _example_options(setting: str) -> list[str]:
    """The options route_a.env.example's commented setting carries."""
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    [value] = re.findall(rf'# : "\$\{{{setting}:=([^"]*)\}}"', example)
    return [word for word in value.split() if word.startswith("--")]


def test_the_local_area_tools_declare_every_option_the_driver_passes() -> None:
    """The real staging tool, reviewed-fill check and local-area tool declare
    every option the driver passes them, and those the example's settings
    carry, and host_resources' options, which both build tools accept, as
    the commit check asks of the run's commits (review rounds 1 and 2)."""
    constants = subprocess.run(
        [
            "bash",
            "-c",
            f". {shlex.quote(str(ROUTE_A_TOOLS / 'local_area.sh'))}\n"
            'printf "%s\\n" "$LOCAL_STAGING_SOURCES" "$LOCAL_STAGING_FLAGS" '
            '"$LOCAL_FILLS_CHECK_SOURCES" "$LOCAL_FILLS_CHECK_FLAGS" '
            '"$LOCAL_RELEASE_SOURCES" "$LOCAL_RELEASE_FLAGS"\n',
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert constants.returncode == 0, _output(constants)
    lines = constants.stdout.splitlines()
    tools = {
        lines[0]: lines[1].split()
        + _example_options("LOCAL_STAGING_ARGS")
        + list(_RESOURCE_OPTIONS),
        lines[2]: lines[3].split(),
        lines[4]: lines[5].split()
        + _example_options("LOCAL_RELEASE_ARGS")
        + list(_RESOURCE_OPTIONS),
    }
    repository = ROUTE_A_TOOLS.parents[1]
    for sources, flags in tools.items():
        assert flags, sources
        checked = subprocess.run(
            [sys.executable, str(ROUTE_A_TOOLS / "check_flags.py"), *flags],
            input="\n".join(
                (repository / source).read_text(encoding="utf-8")
                for source in sources.split()
            ),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert checked.returncode == 0, (sources, _output(checked))


@pytest.mark.parametrize(
    ("settings", "undeclared"),
    [
        ({"LOCAL_RELEASE_ARGS": "--chec report"}, "--chec"),
        ({"LOCAL_STAGING_ARGS": "--inputs /fixture/acs"}, "--inputs"),
    ],
)
def test_the_commit_check_refuses_an_option_the_local_area_tools_do_not_declare(
    tmp_path: Path, settings: dict[str, str], undeclared: str
) -> None:
    """An option of LOCAL_STAGING_ARGS or LOCAL_RELEASE_ARGS that the tool at
    its commit does not declare, such as an abbreviation argparse would
    expand, blocks the run; the driver's own options are declared there
    (review round 1)."""

    def local_area_tools(lines: list[str]) -> list[str]:
        return [line for line in lines if any(tool in line for tool in _FIXTURE_TOOLS)]

    accepted = local_area_tools(
        _commit_check(
            tmp_path / "accepted", "ruling", LOCAL_PUMA_LADDER="/fixture/ladder"
        )
    )
    assert len([line for line in accepted if "declares every option" in line]) == 3
    assert not [line for line in accepted if line.startswith("BLOCKER")]
    refused = local_area_tools(
        _commit_check(
            tmp_path / "refused",
            "ruling",
            LOCAL_PUMA_LADDER="/fixture/ladder",
            **settings,
        )
    )
    [blocker] = [line for line in refused if line.startswith("BLOCKER")]
    assert blocker.startswith("BLOCKER ")
    assert blocker.endswith(f"does not declare: {undeclared}")


def test_the_flag_checker_reads_options_named_by_constants() -> None:
    """An option declared through a module constant, as host_resources
    declares --memory-budget and --max-cores, counts as declared; a constant
    no add_argument call passes declares nothing (review round 2)."""
    source = (
        "from typing import Final\n"
        'MEMORY_BUDGET_OPTION: Final = "--memory-budget"\n'
        'MAX_CORES_OPTION = "--max-cores"\n'
        'UNRELATED = "--not-declared"\n'
        "def add_resource_arguments(parser):\n"
        "    parser.add_argument(MEMORY_BUDGET_OPTION, type=str)\n"
        "    parser.add_argument(MAX_CORES_OPTION)\n"
    )

    def check(*flags: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROUTE_A_TOOLS / "check_flags.py"), *flags],
            input=source,
            capture_output=True,
            text=True,
            timeout=30,
        )

    declared = check("--memory-budget", "--max-cores=6")
    assert declared.returncode == 0, _output(declared)
    undeclared = check("--memory-budget", "--not-declared")
    assert undeclared.returncode == 1
    assert undeclared.stderr.strip().endswith("does not declare: --not-declared")


def test_the_commit_check_accepts_the_resource_options(tmp_path: Path) -> None:
    """--memory-budget and --max-cores, which host_resources declares
    through module constants, pass the commit check in either local-area
    setting (review round 2)."""
    lines = _commit_check(
        tmp_path,
        "ruling",
        LOCAL_PUMA_LADDER="/fixture/ladder",
        LOCAL_STAGING_ARGS="--memory-budget 64G --period 2024",
        LOCAL_RELEASE_ARGS="--max-cores 6 --families snap",
    )
    local_area_tools = [
        line for line in lines if any(tool in line for tool in _FIXTURE_TOOLS)
    ]
    assert not [line for line in local_area_tools if line.startswith("BLOCKER")]
    assert (
        len([line for line in local_area_tools if "declares every option" in line]) == 3
    )


def test_a_probe_run_does_not_check_the_local_commit(tmp_path: Path) -> None:
    """A probe run reaches no local-area stage, so the commit check reads
    neither LOCAL_COMMIT nor the local-area tools (review round 2)."""
    lines = _commit_check(
        tmp_path,
        "ruling",
        ("--probe",),
        LOCAL_PUMA_LADDER="/fixture/ladder",
        LOCAL_RELEASE_ARGS="--chec report",
    )
    assert (
        "NOTE a probe run builds no local-area build, so LOCAL_COMMIT is not read"
        in lines
    )
    assert not [line for line in lines if "local-area" in line and "BLOCKER" in line]
    assert not [line for line in lines if any(tool in line for tool in _FIXTURE_TOOLS)]


def test_a_failed_local_upload_keeps_the_local_area_results(tmp_path: Path) -> None:
    """A local-area upload that fails stops the run (exit 1) with the
    local-area build, its report, verdict and staged run in the hand-off,
    since each result is recorded as its stage ends (review round 2)."""
    result, root, _ = _local_area_run(tmp_path, failing_uploads=(_LOCAL_BUILD,))
    assert result.returncode == 1, _output(result)
    assert "local-upload" in (root / "ROUTE_A_FAILED").read_text()
    local = _hand_off(root)["local_area"]
    assert local["build"] == _LOCAL_BUILD
    assert local["verdict"] == "passed"
    assert local["report"] is not None
    assert local["staged_run_id"]
    assert local["uploaded"] is False
    assert local["stopped"] == "the run had not finished the local-area stages"


@pytest.mark.parametrize(
    ("run", "not_run"),
    [
        ({"local_area": "0"}, "LOCAL_AREA=0"),
        ({"blocked": "1"}, "the release-gate preflights were blocked"),
    ],
)
def test_the_hand_off_says_why_the_dense_build_was_not_uploaded(
    tmp_path: Path, run: dict, not_run: str
) -> None:
    """The dense build's entry says why its stages did not run, or stopped
    before its upload (review round 2)."""
    _, root, _ = _local_area_run(tmp_path, **run)
    name = "ROUTE_A_BLOCKED.json" if run.get("blocked") == "1" else "ROUTE_A_DONE.json"
    assert _hand_off(root, name)["dense_build"]["not_run"] == not_run


@pytest.mark.parametrize(
    ("changed", "stage"),
    [
        ({"staging_args": "--period 2024 --seed 1"}, "local-staging"),
        ({"release_args": "--families snap,medicaid --seed 1"}, "local-materialize"),
    ],
)
def test_changed_local_area_settings_stop_a_rerun(
    tmp_path: Path, changed: dict, stage: str
) -> None:
    """A stage kept from an earlier run with other LOCAL_STAGING_ARGS or
    LOCAL_RELEASE_ARGS stops the rerun (exit 1) before any stage, as a kept
    national release run with other options does, so one build never mixes
    steps run with two settings (review round 2)."""
    first, root, _ = _local_area_run(tmp_path, failing_steps=("calibrate",))
    assert first.returncode == 1, _output(first)
    again, root, calls = _local_area_run(tmp_path, **changed)
    assert again.returncode == 1, _output(again)
    failure = (root / "ROUTE_A_FAILED").read_text()
    assert f"{stage} ran with other settings" in failure
    assert not _calls_of(calls, "build_us_acs_local_release.py")
    same, root, _ = _local_area_run(tmp_path)
    assert same.returncode == 0, _output(same)


def test_a_stage_an_earlier_supervisor_finished_keeps_its_settings(
    tmp_path: Path,
) -> None:
    """A local-area step that the supervisor of a stopped driver finished,
    with no driver's acceptance, is kept as the driver's own is: a rerun
    with other LOCAL_RELEASE_ARGS stops before it, and its recorded settings
    stay those it ran with; a rerun with the same settings keeps it (review
    round 3)."""
    first, root, _ = _local_area_run(tmp_path, failing_steps=("calibrate",))
    assert first.returncode == 1, _output(first)
    run = root / "run-abc"
    _as_an_earlier_supervisor_left_it(run / "local-materialize-sup")
    recorded = (run / "local-materialize.settings").read_text()
    again, root, calls = _local_area_run(
        tmp_path, release_args="--families snap,medicaid --seed 1"
    )
    assert again.returncode == 1, _output(again)
    assert (
        "local-materialize ran with other settings"
        in (root / "ROUTE_A_FAILED").read_text()
    )
    assert (run / "local-materialize.settings").read_text() == recorded
    assert not _calls_of(calls, "build_us_acs_local_release.py")
    same, root, calls = _local_area_run(tmp_path)
    assert same.returncode == 0, _output(same)
    steps = [
        call["argv"][call["argv"].index("--stage") + 1]
        for call in _calls_of(calls, "build_us_acs_local_release.py")
    ]
    assert "materialize" not in steps
    assert "calibrate" in steps


def test_a_package_an_earlier_supervisor_finished_without_staging_is_not_staged(
    tmp_path: Path,
) -> None:
    """A package the supervisor of a stopped driver finished with
    ROUTE_A_STAGING=0 staged no run, so a rerun with staging on stops before
    local-stage-bundle, as for a package the driver accepted, and the
    recorded staging setting stays 0 (review round 3)."""
    first, root, _ = _local_area_run(tmp_path, staging="0")
    assert first.returncode == 0, _output(first)
    run = root / "run-abc"
    _as_an_earlier_supervisor_left_it(run / "local-package-sup")
    again, root, calls = _local_area_run(tmp_path, staging="1")
    assert again.returncode == 1, _output(again)
    assert (
        "local-package ran with ROUTE_A_STAGING=0"
        in (root / "ROUTE_A_FAILED").read_text()
    )
    assert (run / "local-package.staging").read_text().strip() == "0"


def _as_an_earlier_supervisor_left_it(stage_dir: Path) -> None:
    """Leave a stage the driver accepted as the supervisor of a stopped
    driver leaves one: its result, without the driver's ACCEPTED file."""
    (stage_dir / "ACCEPTED").unlink()
    (stage_dir / "RESULT.json").write_text(
        json.dumps({"refusal": None, "returncode": 0}, indent=1), encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("run", "words"),
    [
        ({}, ("is uploaded and is the current build of microcosm-us-2024-local",)),
        (
            {"local_report": _report(promotion="failed")},
            ("is not its current build", "verification_report.json"),
        ),
        (
            {"local_report": _report(build="failed")},
            ("was verified and not uploaded", "blocking entries"),
        ),
        ({"local_area": "0"}, ("No local-area build: LOCAL_AREA=0",)),
    ],
)
def test_the_hand_off_says_what_to_do_about_the_local_area_build(
    tmp_path: Path, run: dict, words: tuple[str, ...]
) -> None:
    """The hand-off's local_area entry has its own next, as the national
    build's has (review round 3)."""
    _, root, _ = _local_area_run(tmp_path, **run)
    next_step = _hand_off(root)["local_area"]["next"]
    for word in words:
        assert word in next_step


def test_the_flag_checker_reads_only_module_constants() -> None:
    """Only a name assigned an option string at a module's top level
    declares through add_argument: one a function assigns does not (review
    round 3)."""
    source = (
        'MODULE_OPTION = "--module-option"\n'
        "def build(parser):\n"
        '    flag = "--function-option"\n'
        "    parser.add_argument(MODULE_OPTION)\n"
        "def other(parser, flag):\n"
        "    parser.add_argument(flag)\n"
    )
    checked = subprocess.run(
        [
            sys.executable,
            str(ROUTE_A_TOOLS / "check_flags.py"),
            "--module-option",
            "--function-option",
        ],
        input=source,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert checked.returncode == 1
    assert checked.stderr.strip().endswith("does not declare: --function-option")


def test_a_run_whose_checks_are_skipped_needs_no_ladder(tmp_path: Path) -> None:
    """A run whose checks are skipped ends after its sparse build, so it
    needs no LOCAL_PUMA_LADDER (review round 3)."""
    result = run_driver_settings(
        tmp_path,
        {"LOCAL_AREA": "1", "ROUTE_A_CHECKS": "skip"},
        "\necho SETTINGS_READ\n",
    )
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()
    assert b"SETTINGS_READ" in result.stdout


def _fail_the_promotion_group_in_the_local_part(root: Path) -> None:
    """Change the local part's check results so they fail the promotion
    group, as the fake verification reads them."""
    (root / "run-abc" / "local" / "checkpoints" / "check_results.json").write_text(
        '{"promotion": "failed"}'
    )


def test_a_rerun_with_another_local_part_verifies_again(tmp_path: Path) -> None:
    """A local-verify kept from an earlier run is run again when the part
    file it reads changed (the sparse build's rule: build_verification's
    verification record), and the new report is staged under its
    verification's own run ID, since the package's run holds the earlier
    report's bundle. The new report's promotion group failed, so the build
    is uploaded and not made current: exit 5, never current on the earlier
    report (Vahid's review of #2422)."""
    first, root, _ = _local_area_run(tmp_path, failing_uploads=(_LOCAL_BUILD,))
    assert first.returncode == 1, _output(first)
    run = root / "run-abc"
    first_run_id = _hand_off(root)["local_area"]["staged_run_id"]
    assert (run / "local-verify-sup" / "GIVEN.json").is_file()
    _fail_the_promotion_group_in_the_local_part(root)
    again, root, calls = _local_area_run(tmp_path)
    assert again.returncode == 5, _output(again)
    assert _stages(root) == ["local-verify", "local-stage-bundle", "local-upload"]
    [stage] = _calls_of(calls, "microcosm-stage-release-build")
    assert _option(stage["argv"], "--run-id") == f"{_LOCAL_BUILD}-v-fixture"
    assert _option(stage["argv"], "--run-id") != first_run_id
    local_area = _hand_off(root)["local_area"]
    assert local_area["staged_run_id"] == f"{_LOCAL_BUILD}-v-fixture"
    assert local_area["uploaded"] is True
    assert local_area["made_current"] is False
    assert "changed since it was verified" in _output(again)
    assert list(run.glob("local-verify-sup.superseded-*"))
    assert list(run.glob("local-stage-bundle-sup.superseded-*"))
    # A third run with the same inputs keeps every stage, and reads the run
    # the build was staged under.
    third, root, calls = _local_area_run(tmp_path)
    assert third.returncode == 5, _output(third)
    assert _stages(root) == []
    assert _hand_off(root)["local_area"]["staged_run_id"] == f"{_LOCAL_BUILD}-v-fixture"


def test_a_rerun_with_another_promotion_mode_uploads_no_local_area_build(
    tmp_path: Path,
) -> None:
    """The sparse build is uploaded before the local-area stages start, so a
    rerun with another promotion mode stops at the sparse build's verify
    stage, as that build is listed, and never uploads the local-area build
    on the report verified with the earlier mode (Vahid's review of
    #2422)."""
    first, root, _ = _local_area_run(tmp_path, failing_uploads=(_LOCAL_BUILD,))
    assert first.returncode == 1, _output(first)
    again, root, calls = _local_area_run(tmp_path, promotion_checks="skip")
    assert again.returncode == 1, _output(again)
    failed = (root / "ROUTE_A_FAILED").read_text()
    assert f"verify: build {_SPARSE_BUILD} is already uploaded" in failed
    assert not _calls_of(calls, "microcosm-publish-release-build")
    assert not _calls_of(calls, "microcosm-verify-release-build")


def test_a_build_uploaded_on_its_report_is_not_verified_again(tmp_path: Path) -> None:
    """A local-area build already uploaded on its report stops a rerun whose
    local part changed: the upload read the earlier report (Vahid's review
    of #2422)."""
    first, root, _ = _local_area_run(tmp_path)
    assert first.returncode == 0, _output(first)
    _fail_the_promotion_group_in_the_local_part(root)
    again, root, calls = _local_area_run(tmp_path)
    assert again.returncode == 1, _output(again)
    failed = (root / "ROUTE_A_FAILED").read_text()
    assert f"local-verify: build {_LOCAL_BUILD} is already uploaded" in failed
    assert "changed since it was verified" in failed
    assert not _calls_of(calls, "microcosm-verify-release-build")


@pytest.mark.parametrize(
    ("build", "stage"), [(_DENSE_BUILD, "dense-verify"), (_LOCAL_BUILD, "local-verify")]
)
def test_a_verify_that_wrote_no_report_runs_again(
    tmp_path: Path, build: str, stage: str
) -> None:
    """A verify stage that exits 1 with no report, as the token wrapper does
    when it cannot read the token, is set aside, so the rerun verifies
    again instead of stopping at the missing report (Vahid's review of
    #2422)."""
    first, root, _ = _local_area_run(tmp_path, verify_without_report=(build,))
    assert first.returncode == 1, _output(first)
    run = root / "run-abc"
    failed = (root / "ROUTE_A_FAILED").read_text()
    assert "wrote no new verification report" in failed
    assert f"{stage} exited 1" in failed
    assert "token lookup" in failed
    assert not (run / f"{stage}-sup").exists()
    assert list(run.glob(f"{stage}-sup.failed-*"))
    again, root, _ = _local_area_run(tmp_path)
    assert again.returncode == 0, _output(again)
    assert stage in _stages(root)


def test_a_build_the_listing_holds_is_not_verified_again(tmp_path: Path) -> None:
    """An upload that listed the local-area build and then failed, as one
    whose publication landed after its wait ended does, leaves local-upload
    unfinished. A rerun whose local part changed asks releases.json, and
    stops, since the listed build cannot change; a rerun with the part
    restored uploads again (3.1 · 7's rule, after Vahid's review of
    #2418)."""
    first, root, _ = _local_area_run(tmp_path, failing_after_listing=(_LOCAL_BUILD,))
    assert first.returncode == 1, _output(first)
    part = root / "run-abc" / "local" / "checkpoints" / "check_results.json"
    verified_part = part.read_text()
    _fail_the_promotion_group_in_the_local_part(root)
    again, root, calls = _local_area_run(tmp_path)
    assert again.returncode == 1, _output(again)
    failed = (root / "ROUTE_A_FAILED").read_text()
    assert f"local-verify: build {_LOCAL_BUILD} is already uploaded" in failed
    assert "changed since it was verified" in failed
    assert not _calls_of(calls, "microcosm-verify-release-build")
    assert (root / "run-abc" / "local-verify-sup" / "ACCEPTED").exists()
    part.write_text(verified_part)
    same, root, calls = _local_area_run(tmp_path)
    assert same.returncode == 0, _output(same)
    assert _stages(root) == ["local-upload"]


def test_a_verify_again_that_wrote_no_new_report_is_not_accepted(
    tmp_path: Path,
) -> None:
    """A local-verify run again keeps the earlier report in the folder until
    it writes its own. One that exits 1 without writing it, as the token
    wrapper does when it cannot read the token, is set aside and stops the
    run, so the earlier report, whose promotion group passed, is never
    uploaded as this run's (as 3.1 · 6 does after Vahid's review of
    #2419)."""
    first, root, _ = _local_area_run(tmp_path, failing_uploads=(_LOCAL_BUILD,))
    assert first.returncode == 1, _output(first)
    _fail_the_promotion_group_in_the_local_part(root)
    again, root, calls = _local_area_run(
        tmp_path, verify_without_report=(_LOCAL_BUILD,)
    )
    assert again.returncode == 1, _output(again)
    run = root / "run-abc"
    failed = (root / "ROUTE_A_FAILED").read_text()
    assert "local-verify exited 1, but wrote no new verification report" in failed
    assert not _calls_of(calls, "microcosm-publish-release-build")
    assert not _calls_of(calls, "microcosm-stage-release-build")
    assert not (run / "local-verify-sup").exists()
    third, root, calls = _local_area_run(tmp_path)
    assert third.returncode == 5, _output(third)
    assert _stages(root) == ["local-verify", "local-stage-bundle", "local-upload"]
    assert _hand_off(root)["local_area"]["made_current"] is False


def test_a_bundle_staged_by_a_failed_stage_does_not_stop_a_build_verified_again(
    tmp_path: Path,
) -> None:
    """A local-stage-bundle that staged the bundle and then failed, as one
    stopped after its upload does, is not kept, yet the package's run holds
    the earlier report's bundle. A rerun that verifies the build again
    stages the new report under its verification's own run ID, read from
    what the staging repository holds, as the sparse build's stage-bundle
    does; the package's run would refuse it on every rerun."""
    first, root, _ = _local_area_run(tmp_path, failing_after_staging=(_LOCAL_BUILD,))
    assert first.returncode == 1, _output(first)
    assert "local-stage-bundle did not stage" in (root / "ROUTE_A_FAILED").read_text()
    package_run_id = _hand_off(root)["local_area"]["staged_run_id"]
    _fail_the_promotion_group_in_the_local_part(root)
    again, root, calls = _local_area_run(tmp_path)
    assert again.returncode == 5, _output(again)
    [stage] = _calls_of(calls, "microcosm-stage-release-build")
    assert _option(stage["argv"], "--run-id") == f"{_LOCAL_BUILD}-v-fixture"
    assert _option(stage["argv"], "--run-id") != package_run_id
    local_area = _hand_off(root)["local_area"]
    assert local_area["staged_run_id"] == f"{_LOCAL_BUILD}-v-fixture"
    assert local_area["made_current"] is False
