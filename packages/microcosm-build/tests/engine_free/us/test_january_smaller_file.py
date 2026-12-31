"""An invented January folder. No population data, network or live login."""

import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from test_support.microcosm_build.route_a_driver import (
    REQUIRED_SETTINGS,
    ROUTE_A_TOOLS,
    write_executable,
)
from tools.build_us_fiscal_refresh_release import _us_build_record_digest

COMMIT = "2c8afd253820f6627be7ca404971026cf1732088"
REF = "populace-us-2024-spm-20260915"
SHA = hashlib.sha256(b"").hexdigest()
PRIVATE = "tax amount 173.49"


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def seal(record):
    record["record_sha256"] = _us_build_record_digest(record)
    return record


def sample(home, states):
    data = home / "sample.h5"
    pd.DataFrame({"household_id": range(len(states)), "state_fips": states}).to_hdf(
        data, key="household", mode="w"
    )
    record = {
        "kind": "microcosm_us_national_build_record",
        "schema_version": 7,
        "code": {"git_commit": COMMIT},
        "terminal_gate_failures": [],
        "manifest": {
            "default_dataset": {
                "method": "l0_refit",
                "sparse": True,
                "l0_target_records": 104000,
                "n_exported_households": len(states),
            }
        },
        "files": {
            "dataset": {
                "path": "artifacts/data.h5",
                "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            }
        },
    }
    dump(home / "sample.json", record)
    return record


# The real driver builds the commands, chooses the release, accepts stages,
# checks inputs on resumption and writes both receipts. Replace the supervisor.
SUPERVISOR = """
import json, shutil, sys
from pathlib import Path
home = Path.home()
out, config = map(Path, sys.argv[1:])
out.mkdir()
shutil.copy(config, out / 'COMMAND.json')
args = json.loads(config.read_text())['argv']
stage = out.name[:-4]
with (home / 'stages').open('a') as log:
    print(stage, file=log)
if stage == 'release':
    folder = Path(args[args.index('--out') + 1])
    (folder / 'artifacts').mkdir(parents=True)
    shutil.copy(home / 'sample.h5', folder / 'artifacts/data.h5')
    record = json.loads((home / 'sample.json').read_text())
    record['build'] = folder.name
    sys.path.insert(0, str((home / 'microcosm/tools/route_a').resolve().parents[1]))
    from tools.build_us_fiscal_refresh_release import _us_build_record_digest
    record['record_sha256'] = _us_build_record_digest(record)
    (folder / 'build_record.json').write_text(json.dumps(record))
if stage == 'certify':
    folder = Path(args[args.index('tools/certify_build.py') + 1])
    rel = folder / 'releases/microcosm-us-2024-national'
    rel.mkdir(parents=True)
    for name in ['release', 'build']:
        (rel / (name + '_manifest.json')).write_text(json.dumps(
            dict(build=folder.name, release=rel.name)))
    (rel / 'release_certification.json').write_text(json.dumps(
        dict(comparison=dict(reference=json.loads((home / 'current').read_text())))))
if stage == 'publisher-preflight':
    assert '--preflight-only' in args
    (out / 'run.log').write_text(json.dumps(dict(valid=True)))
(out / 'RESULT.json').write_text(json.dumps(dict(refusal=None, returncode=0), indent=1))
"""


@pytest.fixture
def app(tmp_path, monkeypatch, request):
    home = tmp_path / "January folder"
    repo = home / "microcosm"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools/route_a").symlink_to(ROUTE_A_TOOLS, target_is_directory=True)
    script = home / "smaller_file.py"
    shutil.copy(ROUTE_A_TOOLS / "january_smaller_file.py", script)
    link = tmp_path / "link.py"
    link.symlink_to(script)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{home}:/usr/bin:/bin")
    for key in (
        "RUN_ROOT WT_ROOT COMMIT ROUTE_A_ENV SPARSE_CUT_RUN_ROOT ROUTE_A_CERTIFY "
        "RELEASE_RAM_GIB MICROCOSM_MEMORY_BUDGET HF_TOKEN PYTHONPATH UV_FROZEN"
    ).split():
        monkeypatch.setenv(key, PRIVATE)
    spec = importlib.util.spec_from_file_location("smaller", link)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=10**11))
    m.full = home / "_route-a-runs-national-2c8afd25"
    m.dense = m.full / "run-2c8afd253820"
    m.root = home / (m.full.name + "-sparse-cut-104000-x8")
    m.run = m.root / m.dense.name
    m.folder = m.run / "release-out/candidate"
    m.record = m.folder / "build_record.json"
    m.built = m.root / "ROUTE_A_BUILT.json"
    m.command = m.run / "release-sup/COMMAND.json"
    m.work = home / "microcosm-route-a-2c8afd253820"
    m.link = link
    m.cleanup = request.addfinalizer
    write_executable(
        home / "git",
        """#!/bin/bash
case " $* " in
  *" status "*) cat "$HOME/dirty" ;;
  *) cat "$HOME/head" ;;
esac
""",
    )
    (home / "dirty").touch()
    (home / "head").write_text(COMMIT)
    write_executable(
        home / "python3", f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n'
    )
    (home / m.LOGIN).write_text("""
import sys
from pathlib import Path
if sys.argv[1:] != [str(Path.home() / 'route_a.env')]:
    print('NOT READY: wrong settings')
    sys.exit(1)
print('READY: ok')
""")
    (home / m.STOP).write_text(
        "import sys, pathlib\npathlib.Path('stopped').write_text(sys.argv[1])"
    )
    for name in ("pinned", "current"):
        dump(home / name, dict(build=REF, sha256=SHA))
    (m.work / "tools").mkdir(parents=True)
    (m.work / "tools/resolve_us_reference.py").write_text("""
import sys
from pathlib import Path
name = 'pinned' if '--build' in sys.argv else 'current'
with (Path.home() / 'calls').open('a') as log:
    print(name, file=log)
print((Path.home() / name).read_text())
""")
    binaries = m.work / ".venv/bin"
    binaries.mkdir(parents=True)
    (binaries.parent / ".route_a_synced").touch()
    write_executable(
        binaries / "microcosm-publish-release-build", "#!/bin/bash\nexit 1"
    )
    (home / "stages.py").write_text(SUPERVISOR)
    write_executable(
        binaries / "python",
        """#!/bin/bash
case "$1" in
    */stage_memory.py) echo 0 ;;
    */load_host_resources.py) echo 100000000000 ;;
    */supervise.py) shift; exec python3 "$HOME/stages.py" "$@" ;;
    */sample_series.py) exit 0 ;;
    -c) if [[ "$2" == *policyengine-us* ]]; then echo test; else exec python3 "$@"; fi ;;
    *) exec python3 "$@" ;;
esac
""",
    )
    cross = (
        m.work
        / "packages/microcosm-build/src/microcosm/build/us_runtime/data/congressional_district_vintage_crosswalk.csv"
    )
    cross.parent.mkdir(parents=True)
    cross.touch()
    values = dict.fromkeys(REQUIRED_SETTINGS, str(home))
    values.update(
        RUN_ROOT=str(m.full),
        COMMIT=COMMIT,
        PYTHON=sys.executable,
        CHAIN_LOG=str(home / "dirty"),
        CROSSWALK_SHA=SHA,
        PREFLIGHT_NEW_LINEAGE_ARGS="--new-lineage",
        ROUTE_A_STAGING="0",
    )
    (home / "second.env").write_text(
        "".join(f"{k}={shlex.quote(v)}\n" for k, v in values.items())
    )
    # The driver's fetch is the point where its setup functions are defined.
    m.JANUARY.write_text("""
[[ -z ${HF_TOKEN-}${MICROCOSM_MEMORY_BUDGET-}${UV_FROZEN-}${PYTHONPATH-} ]] || exit 61
. "$HOME/second.env"
git() {
    if [[ " $* " == *" fetch "* ]]; then
        verify_inputs() { INPUT_PROBLEMS=(); }
        check_commit() { COMMIT_NOTES=(); COMMIT_BLOCKERS=(); }
        free_bytes() { echo 200000000000; }
        if [[ "$MODE" == run ]]; then
            echo "$ROUTE_A_CERTIFY $CERTIFY_FLAG" >> "$HOME/starts"
            if [[ -f "$HOME/exit" ]]; then exit "$(cat "$HOME/exit")"; fi
        fi
    else
        command git "$@"
    fi
}
pgrep() { return 1; }
""")
    dump(
        m.full / "ROUTE_A_DONE.json",
        dict(
            state="done",
            tier="certified",
            release_id="dense",
            build="dense",
            build_commit=COMMIT,
            base_sha256=SHA,
        ),
    )
    dump(
        m.dense / "release-config.json",
        dict(
            source_identity=dict(build_commit=COMMIT),
            argv=[
                "tools/build_us_fiscal_refresh_release.py",
                "--seed",
                "0",
                "--dense-default-dataset",
            ],
        ),
    )
    (m.dense / "base-sup").mkdir()
    (m.dense / "base-sup/ACCEPTED").touch()
    (m.dense / "base.sha256").write_text(SHA)
    (m.dense / "base-out").mkdir()
    (m.dense / "base-out/base_populace_us_2024_puf_support.h5").touch()
    dump(
        m.root / "reference/reference.json",
        dict(
            reference=dict(selection="pinned", build=REF, sha256=SHA),
            input_mass_reference=dict(sha256=SHA, label=REF),
        ),
    )
    (m.root / "reference/input_mass_reference.json").touch()
    (m.root / "route_a.log").touch()
    return m


def test_whole_way(app):
    m = app
    sample(m.HERE, [6, 6, 1])
    assert m.main(["check"]) == 0
    assert m.main(["build"]) == 0
    counted = m.read(m.MEMORY)
    assert counted["california"] == 2
    assert m.main(["check"]) == 0
    assert counted == m.read(m.MEMORY)
    assert m.main(["build"]) == 0
    assert m.main(["certify"]) == 0
    assert (m.HERE / "starts").read_text().splitlines() == ["0 0", "1 1"]
    assert (m.HERE / "calls").read_text().splitlines() == ["pinned", "current"] * 2
    assert (m.HERE / "stages").read_text().splitlines() == [
        "prefetch",
        "preflight-base",
        "release-dry-run",
        "release",
        "certify",
        "preflight-release",
        "publisher-preflight",
    ]
    for name in ("artifacts", "release-checkpoints"):
        dump(m.root / name / "RESULT.json", {})
    (m.root / "linked.key").symlink_to(m.JANUARY)
    assert m.main(["pack"]) == 0
    with tarfile.open(m.ARCHIVE) as tar:
        names = tar.getnames()
        assert {"ROUTE_A_DONE.json", m.MEMORY.name, m.REPORT.name} <= set(names)
        assert all(x.isfile() for x in tar)
        assert not any(
            "artifacts" in n or "checkpoints" in n or "linked" in n for n in names
        )
    for key in ("release_id", "data_sha256", "record_sha256"):
        assert m.read(m.MEMORY)[key] == counted[key]
    assert m.main(["certify", "--again-after-we-wrote"]) == 1
    assert "already certified" in m.REPORT.read_text()
    assert "HF_TOKEN" in m.REPORT.read_text()
    assert PRIVATE not in m.REPORT.read_text() + m.MEMORY.read_text()


def prepared(m, states=(6, 1)):
    """Stage a finished release for independent fault cases."""
    assert m.main(["check"]) == 0
    record = sample(m.HERE, states)
    record["build"] = "candidate"
    dump(m.record, seal(record))
    (m.folder / "artifacts").mkdir()
    shutil.copy(m.HERE / "sample.h5", m.folder / "artifacts/data.h5")
    dump(
        m.command,
        dict(
            argv=[
                "--release-id",
                "candidate",
                "--l0-target-records",
                "104000",
                "--max-weight-ratio",
                "8",
            ]
        ),
    )
    (m.command.parent / "ACCEPTED").write_text("returncode=0 now")
    (m.run / "base.sha256").write_text(SHA)
    (m.run / "release-inputs.key").write_text(SHA)
    dump(
        m.built,
        dict(
            state="built",
            certified=False,
            release_gates_failed=False,
            build_commit=COMMIT,
            release_id="candidate",
            build_record=str(m.record),
            base_sha256=SHA,
            preflight_base="returncode=2 now",
            release_dry_run="returncode=0 now",
        ),
    )
    state = m.read(m.MEMORY)
    state.update(started=True, finished=True)
    dump(m.MEMORY, state)
    return state


def counted(m):
    state = prepared(m)
    _, _, hashes = m.dataset(m.root, state)
    state.update(hashes, go=True)
    dump(m.MEMORY, state)


def change(path, **changes):
    dump(path, json.loads(path.read_bytes()) | changes)


def lock_driver(m):
    script = m.HERE / "route_a.sh"
    script.write_text("read -t 30 answer\n")
    driver = subprocess.Popen(["/bin/bash", script], stdin=subprocess.PIPE)
    m.cleanup(driver.communicate)
    pid = m.root / ".route_a.lock/pid"
    pid.parent.mkdir()
    pid.write_text(str(driver.pid))


def fail_after_scoring(m):
    rel = m.folder / "releases/microcosm-us-2024-evidence"
    for name in ("release", "build"):
        dump(rel / f"{name}_manifest.json", dict(release=rel.name, build="candidate"))
    dump(
        m.folder / "certification_failures.json",
        dict(attempts=[dict(step="build_checks")]),
    )
    dump(m.run / "certify-sup/RESULT.json", dict(refusal=None, returncode=1))


@pytest.mark.parametrize(
    ("command", "fault", "message"),
    [
        (
            "check",
            lambda m: (m.HERE / "head").write_text(COMMIT[:12]),
            "Wrong checkout",
        ),
        ("check", lambda m: (m.HERE / "dirty").write_text(" M file"), "Tracked files"),
        (
            "check",
            lambda m: change(m.full / "ROUTE_A_DONE.json", state="built"),
            "unfinished",
        ),
        (
            "check",
            lambda m: change(m.full / "ROUTE_A_DONE.json", tier="evidence"),
            "Wrong full build tier",
        ),
        (
            "check",
            lambda m: change(m.full / "ROUTE_A_DONE.json", build="other"),
            "IDs differ",
        ),
        (
            "check",
            lambda m: change(m.full / "ROUTE_A_DONE.json", build_commit="wrong"),
            "Wrong full build commit",
        ),
        (
            "check",
            lambda m: (m.dense / "base-sup/ACCEPTED").unlink(),
            "base was not accepted",
        ),
        ("check", lambda m: (m.dense / "base.sha256").unlink(), "Full base hash"),
        (
            "check",
            lambda m: (m.dense / "release-config.json").unlink(),
            "Full release settings",
        ),
        (
            "check",
            lambda m: change(
                m.dense / "release-config.json",
                source_identity=dict(build_commit="wrong"),
            ),
            "Wrong release commit",
        ),
        ("check", lock_driver, "Another start"),
        (
            "check",
            lambda m: change(m.HERE / "pinned", build="other"),
            "Pinned reference changed",
        ),
        (
            "check",
            lambda m: change(m.HERE / "current", build="other"),
            "Current reference changed",
        ),
        (
            "check",
            lambda m: change(m.HERE / "current", sha256="0" * 64),
            "Current reference hash",
        ),
        (
            "check",
            lambda m: (m.HERE / m.LOGIN).write_text('print("NOT READY:")'),
            "Login is not ready",
        ),
        ("check", lambda m: (m.HERE / m.LOGIN).write_text("exit(1)"), "Login exited 1"),
        ("build", lambda m: None, "No successful check"),
        ("certify", lambda m: change(m.MEMORY, go=False), "No passing count"),
        (
            "certify",
            lambda m: change(m.MEMORY, release_id="other"),
            "counted release changed",
        ),
        ("certify", lambda m: change(m.built, release_id="other"), "driver IDs differ"),
        (
            "certify",
            lambda m: (m.command.parent / "ACCEPTED").unlink(),
            "no acceptance",
        ),
        (
            "certify",
            lambda m: (m.run / "release-inputs.key").unlink(),
            "Missing release input",
        ),
        (
            "certify",
            lambda m: (m.folder / "artifacts/data.h5").write_bytes(
                (m.HERE / "sample.h5").read_bytes() + b"x"
            ),
            "data changed",
        ),
        (
            "certify",
            lambda m: m.record.write_bytes(m.record.read_bytes() + b" "),
            "counted files changed",
        ),
        (
            "certify",
            lambda m: change(m.HERE / "current", sha256="0" * 64),
            "Current reference hash",
        ),
        (
            "certify",
            lambda m: change(m.HERE / "pinned", sha256="0" * 64),
            "Pinned reference hash",
        ),
        (
            "certify",
            lambda m: (m.HERE / "current").unlink(),
            "Current reference exited",
        ),
        ("certify", lambda m: m.JANUARY.write_text("false"), "Settings changed"),
        (
            "certify",
            lambda m: (m.HERE / "second.env").write_text("false"),
            "Settings changed",
        ),
        ("certify", lambda m: m.OVERLAY.write_text("false"), "Settings changed"),
        (
            "certify",
            lambda m: Path(m.read(m.MEMORY)["overlay"]).write_text("false"),
            "Settings changed",
        ),
        ("certify", lambda m: (m.run / "certify-sup").mkdir(), "wait for our reply"),
        ("certify", fail_after_scoring, "final checks failed"),
    ],
)
def test_no_start(app, command, fault, message, capsys):
    m = app
    if command == "certify":
        counted(m)
    fault(m)
    assert m.main([command]) == (75 if fault is lock_driver else 1)
    assert message in capsys.readouterr().out.splitlines()[-1]
    assert not (m.HERE / "starts").exists()


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("RUN_ROOT=/wrong", "Wrong RUN_ROOT"),
        ("unset RUN_ROOT", "Wrong RUN_ROOT"),
        ("RUN_ROOT=_route-a-runs-national-2c8afd25", "Wrong RUN_ROOT"),
        ("RUN_ROOT=\"$RUN_ROOT\"$'\\n'", "Unexpected settings output"),
        ("WT_ROOT=relative", "Wrong WT_ROOT"),
        ("unset WT_ROOT", "Wrong WT_ROOT"),
        ("COMMIT=wrong", "Wrong settings commit"),
        ("echo noise", "Unexpected settings output"),
        ("false", "January settings failed"),
    ],
)
def test_settings(app, line, reason):
    app.JANUARY.write_text(app.JANUARY.read_text() + line + "\n")
    assert app.main(["check"]) == 1
    assert reason in app.REPORT.read_text()
    assert not app.OVERLAY.exists()


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("inputs: 0", "inputs: 1", "clean input"),
        ("inputs:", "BLOCKER", "BLOCKER"),
        ("inputs:", "INPUT PROBLEM", "INPUT PROBLEM"),
        ("inputs:", "PREFLIGHT_NEW_LINEAGE_ARGS empty", "empty"),
        ("build commit 2", "build commit 3", "resolved commits"),
        ("RUN_ROOT /", "RUN_ROOT /x", "resolved root"),
        ("; settings /", "; settings /x", "settings folder"),
        ("104000 --", "104001 --", "target-records"),
        ("104000 --", "104000 --l0-target-records=1 --", "target-records"),
        ("ratio 8", "ratio 7", "weight-ratio"),
        ("ratio 8", "ratio 8 --max-weight-ratio 8", "weight-ratio"),
        ("ratio 8", "ratio 8 --dense-default-dataset", "dense-default"),
        ("ratio 8", "ratio 8 --fence-ssi-adult-bands", "fence-ssi"),
    ],
)
def test_resolution(app, monkeypatch, old, new, reason):
    original = app.Run.call

    def call(self, name, *args, **kwargs):
        output = original(self, name, *args, **kwargs)
        return output.replace(old, new) if name == "Resolve" else output

    monkeypatch.setattr(app.Run, "call", call)
    assert app.main(["check"]) == 1
    assert reason in app.REPORT.read_text()
    assert not (app.HERE / "calls").exists()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("build", "Wrong or failed"),
        ("method", "Wrong method"),
        ("l0_target_records", "household target"),
        ("record_sha256", "record digest"),
        ("base_sha256", "base changed"),
        ("preflight_base", "preflight_base"),
        ("release_dry_run", "release_dry_run"),
        ("release_gates_failed", "did not pass"),
        ("build_record", "outside"),
        ("folder", "record folder"),
        ("link", "outside"),
        ("cap", "weight-ratio"),
    ],
)
def test_count_refuses(app, fault, reason):
    m = app
    state = prepared(m)
    record = m.read(m.record)
    if fault in ("method", "l0_target_records"):
        record["manifest"]["default_dataset"][fault] = "dense_no_l0"
        dump(m.record, seal(record))
    elif fault == "build":
        record["build"] = "other"
        dump(m.record, seal(record))
    elif fault == "record_sha256":
        change(m.record, record_sha256=SHA)
    elif fault == "build_record":
        change(m.built, build_record=str(m.HERE / "sample.json"))
    elif fault == "folder":
        change(m.built, build_record=str(m.root / "build_record.json"))
    elif fault == "link":
        data = m.folder / "artifacts/data.h5"
        data.unlink()
        data.symlink_to(m.HERE / "sample.h5")
    elif fault == "cap":
        change(m.command, argv=m.read(m.command)["argv"][:-1] + ["7"])
    else:
        change(m.built, **{fault: "BLOCKED"})
    with pytest.raises(m.StopError, match=reason):
        m.count(m.root, state)


@pytest.mark.parametrize(
    ("ca", "other", "status", "note"),
    [
        (6200, [1], 0, False),
        (6201, [1], 0, True),
        (6300, [1], 0, True),
        (6301, [1], 1, False),
        (0, [1], 2, False),
        (1, [1] * 6301, 1, False),
        (1, [None], 2, False),
        (1, [43], 2, False),
    ],
    ids=["roomy", "note", "limit", "over", "zero", "other", "missing", "unknown"],
)
def test_states(app, ca, other, status, note):
    prepared(app, [6] * ca + other)
    assert app.main(["build"]) == int(status != 0)
    state = app.read(app.MEMORY)
    assert state["history"][-1]["exits"][-1] == ["Home count", status]
    assert state["go"] == (status == 0)
    assert ("NOTE over" in app.REPORT.read_text()) == note
    if len(other) > 1:
        assert state["largest"] == 1


@pytest.mark.parametrize("rc", [1, 2, 3, 4, 64, 75, 99])
def test_exit(app, rc):
    assert app.main(["check"]) == 0
    (app.HERE / "exit").write_text(str(rc))
    assert app.main(["build"]) == (75 if rc == 75 else 1)
    state = app.read(app.MEMORY)
    assert state["history"][-1]["exits"][-1] == ["Build", rc]
    assert not state.get("finished")


def test_retry(app):
    counted(app)
    (app.HERE / "exit").write_text("1")
    assert app.main(["certify"]) == 1
    assert app.main(["certify"]) == 1
    assert "wait for our reply" in app.REPORT.read_text()
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert "extra attempt was used" in app.REPORT.read_text()
    assert (app.HERE / "starts").read_text().splitlines() == ["1 1", "1 1"]


def fail_stage(m, stage):
    """Let one stage of the stand-in supervisor end with exit code 1."""
    path = m.HERE / "stages.py"
    whole = path.read_text()
    path.write_text(
        whole.replace("returncode=0)", f"returncode=int(stage == {stage!r}))")
    )
    assert path.read_text() != whole
    return lambda: path.write_text(whole)


@pytest.mark.parametrize("stage", ["preflight-release", "publisher-preflight"])
def test_later_step(app, stage):
    """A step after certification fails twice; the driver then goes on there."""
    m = app
    sample(m.HERE, [6, 1])
    mend = fail_stage(m, stage)
    assert m.main(["check"]) == m.main(["build"]) == 0
    assert m.main(["certify"]) == 1
    assert not m.built.exists()
    assert m.main(["certify"]) == 1
    assert "wait for our reply" in m.REPORT.read_text()
    for _ in range(2):
        assert m.main(["certify", "--again-after-we-wrote"]) == 1
        assert "Certification exited 1" in m.REPORT.read_text().splitlines()[-1]
    mend()
    assert m.main(["certify", "--again-after-we-wrote"]) == 0
    assert m.read(m.MEMORY)["certified"]
    stages = (m.HERE / "stages").read_text().splitlines()
    assert stages.count("certify") == stages.count("release") == 1
    assert stages.count(stage) == 4


def test_certification_ends_without_its_window(app):
    """The supervisor finished alone: no acceptance file, and the hand-over stays."""
    m = app
    sample(m.HERE, [6, 1])
    mend = fail_stage(m, "publisher-preflight")
    assert m.main(["check"]) == m.main(["build"]) == 0
    handover = m.built.read_bytes()
    assert m.main(["certify"]) == 1
    mend()
    (m.run / "certify-sup/ACCEPTED").unlink()
    m.built.write_bytes(handover)
    assert m.main(["certify"]) == 1
    assert "wait for our reply" in m.REPORT.read_text()
    assert m.main(["certify", "--again-after-we-wrote"]) == 0
    assert (m.HERE / "stages").read_text().splitlines().count("certify") == 1


@pytest.mark.parametrize("fault", ["data", "record"])
def test_later_step_keeps_the_counted_file(app, fault):
    m = app
    sample(m.HERE, [6, 1])
    fail_stage(m, "publisher-preflight")
    assert m.main(["check"]) == m.main(["build"]) == 0
    assert m.main(["certify"]) == 1
    data = next(m.run.glob("release-out/*/artifacts/data.h5"))
    if fault == "data":
        data.write_bytes(data.read_bytes() + b"x")
    else:
        path = data.parents[1] / "build_record.json"
        dump(path, seal(m.read(path) | {"built_at": "later"}))
    starts = (m.HERE / "starts").read_text()
    assert m.main(["certify", "--again-after-we-wrote"]) == 1
    words = {"data": "The data changed", "record": "The counted files changed"}
    assert words[fault] in m.REPORT.read_text()
    assert (m.HERE / "starts").read_text() == starts


def test_restart_before_the_first_log_line(app):
    assert app.main(["check"]) == 0
    (app.root / "route_a.log").unlink()
    (app.HERE / app.STOP).write_text("exit(2)")
    (app.HERE / "exit").write_text("64")
    for _ in range(2):
        assert app.main(["build"]) == 1
        assert "Build exited 64" in app.REPORT.read_text().splitlines()[-1]
    assert app.main(["stop"]) == 1
    assert "no run folder" in app.REPORT.read_text()


def test_interrupt_and_restart(app, monkeypatch):
    assert app.main(["check"]) == 0
    original = subprocess.run

    def interrupt(args, **kwargs):
        if "tools/route_a/route_a.sh" in args:
            raise KeyboardInterrupt
        return original(args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", interrupt)
        assert app.main(["build"]) == 1
    stopped = app.HERE / "stopped"
    assert stopped.read_text() == str(app.root)
    stopped.unlink()
    (app.HERE / "exit").write_text("4")
    assert app.main(["build"]) == 1
    assert stopped.read_text() == str(app.root)
    assert "Build was blocked" in app.REPORT.read_text()


def test_concurrent(app):
    assert app.main(["check"]) == 0
    with app.SCRIPT.open() as stream:
        app.fcntl.flock(stream, app.fcntl.LOCK_EX)
        other = subprocess.run(
            [sys.executable, "-I", app.link, "build"], capture_output=True
        )
    assert other.returncode == 75
    assert other.stdout.startswith(b"WAIT:")
    assert not (app.HERE / "starts").exists()


def test_atomic(app):
    assert app.main(["check"]) == 0
    with app.MEMORY.open() as old:
        assert app.main(["stop"]) == 0
        assert len(json.load(old)["history"]) == 1
    assert len(app.read(app.MEMORY)["history"]) == 2


def test_archive_read(app, monkeypatch):
    assert app.main(["check"]) == 0
    original = tarfile.open

    def broken(path, mode, **kwargs):
        if mode.startswith("r"):
            raise tarfile.ReadError(PRIVATE)
        return original(path, mode, **kwargs)

    monkeypatch.setattr(tarfile, "open", broken)
    assert app.main(["pack"]) == 1
    assert "ReadError" in app.REPORT.read_text()
    assert PRIVATE not in app.REPORT.read_text() + app.MEMORY.read_text()


def test_private_error(app, monkeypatch):
    def fail(path):
        raise OSError(PRIVATE)

    monkeypatch.setattr(shutil, "disk_usage", fail)
    assert app.main(["check"]) == 1
    assert "Disk space failed (OSError)" in app.REPORT.read_text()
    assert PRIVATE not in app.REPORT.read_text() + app.MEMORY.read_text()
    assert app.main(["pack"]) == 0


def test_disk(app, monkeypatch):
    assert app.main(["check"]) == 0
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=10**11 - 1)
    )
    assert app.main(["check"]) == 1
    assert app.main(["build"]) == 1
    assert not (app.HERE / "starts").exists()


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("state", "blocked", "unfinished"),
        ("tier", "evidence", "tier"),
        ("published", True, "Publication"),
        ("build", "another", "final ID"),
        ("release_id", "another", "final ID"),
        ("publisher_preflight_only", "", "No publisher verdict"),
        ("publisher_preflight_only", '{"valid":false}', "Publisher check failed"),
        ("comparison", "other", "Wrong comparison"),
        ("sha256", "f" * 64, "Wrong comparison"),
    ],
)
def test_receipt(app, monkeypatch, field, value, reason):
    counted(app)

    def finish(self, certify):
        assert certify
        receipt = dict(
            state="done",
            tier="certified",
            published=False,
            release_id="candidate",
            build="candidate",
            publisher_preflight_only='{"valid":true}',
        )
        ref = dict(build=REF, sha256=SHA)
        if field == "comparison":
            ref["build"] = value
        elif field == "sha256":
            ref["sha256"] = value
        else:
            receipt[field] = value
        dump(app.root / "ROUTE_A_DONE.json", receipt)
        dump(
            app.folder
            / "releases/microcosm-us-2024-national/release_certification.json",
            dict(comparison=dict(reference=ref)),
        )

    monkeypatch.setattr(app.Run, "driver", finish)
    assert app.main(["certify"]) == 1
    assert reason in app.REPORT.read_text()
    assert not app.read(app.MEMORY).get("certified")


@pytest.mark.parametrize("status", [0, 1, 2])
def test_stop(app, status):
    (app.HERE / app.STOP).write_text(f"exit({status})")
    assert app.main(["stop"]) == int(status != 0)
    assert ("still running" in app.REPORT.read_text()) == (status == 1)


def test_saved_reference(app):
    counted(app)
    change(
        app.root / "reference/reference.json",
        reference=dict(build=REF, sha256="0" * 64),
    )
    assert app.main(["certify"]) == 1
    assert "saved comparison changed" in app.REPORT.read_text()
    assert not (app.HERE / "starts").exists()


def test_missing_archived_receipt(app, monkeypatch):
    prepared(app)
    original = tarfile.TarFile.add

    def omit(self, path, **kwargs):
        if path != app.built:
            original(self, path, **kwargs)

    monkeypatch.setattr(tarfile.TarFile, "add", omit)
    assert app.main(["pack"]) == 1
    assert "Archive lacks the receipt" in app.REPORT.read_text()


def test_settings_before_build(app):
    assert app.main(["check"]) == 0
    app.JANUARY.write_text("false")
    assert app.main(["build"]) == 1
    assert "Settings changed" in app.REPORT.read_text()
    assert not (app.HERE / "starts").exists()


def test_environment(app):
    assert app.main(["check"]) == 0
    for name in ("HF_TOKEN", "SPARSE_CUT_RUN_ROOT", "MICROCOSM_MEMORY_BUDGET"):
        assert name in app.REPORT.read_text()
    assert PRIVATE not in app.REPORT.read_text() + app.MEMORY.read_text()


def test_pack_after_bad_settings(app):
    app.JANUARY.write_text("false")
    assert app.main(["check"]) == 1
    assert app.main(["pack"]) == 0
    with tarfile.open(app.ARCHIVE) as tar:
        assert set(tar.getnames()) == {app.MEMORY.name, app.REPORT.name}


def test_two_terminals_and_ctrl_c(app):
    assert app.main(["check"]) == 0
    # Hold the first driver at its stand-in fetch until the terminal interrupts it.
    os.mkfifo(app.HERE / "exit")
    args = [sys.executable, "-I", app.link, "build"]
    with subprocess.Popen(
        args, start_new_session=True, stdout=subprocess.PIPE, text=True
    ) as first:
        try:
            deadline = time.monotonic() + 10
            while not (app.HERE / "starts").exists():
                assert first.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            second = subprocess.run(args, capture_output=True, text=True, timeout=5)
            assert second.returncode == 75 and second.stdout.startswith("WAIT:")
            os.killpg(first.pid, signal.SIGINT)
            output, _ = first.communicate(timeout=10)
        finally:
            if first.poll() is None:
                os.killpg(first.pid, signal.SIGKILL)
        assert first.returncode == 1
        assert "STOP: Build interrupted" in output
    assert (app.HERE / "stopped").read_text() == str(app.root)
    assert (app.HERE / "starts").read_text().splitlines() == ["0 0"]


def test_detached_certification(app, capsys):
    counted(app)
    sup = app.run / "certify-sup"
    dump(sup / "COMMAND.json", dict(started_at_unix=time.time()))
    # The supervisor exits immediately, leaving a separate session behind.
    supervisor = """
import subprocess
child = subprocess.Popen(['/bin/sleep', '60'], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(child.pid)
"""
    pid = int(subprocess.check_output([sys.executable, "-c", supervisor]))
    try:
        dump(sup / "PID.json", {"pid": pid})
        (app.HERE / app.STOP).write_text("""
import json, os, signal, sys
from pathlib import Path
root = Path(sys.argv[1])
if not (root / 'route_a.log').is_file():
    sys.exit(2)
sup = next(root.glob('*/certify-sup'))
pid = json.loads((sup / 'PID.json').read_text())['pid']
if not json.loads((sup / 'COMMAND.json').read_text())['started_at_unix']:
    sys.exit(0)
os.kill(pid, signal.SIGTERM)
Path('stopped').touch()
""")
        # The driver has to find the first certification gone.
        with app.JANUARY.open("a") as settings:
            settings.write(
                f"[[ $MODE != run ]] || ! kill -0 {pid} 2>/dev/null || touch both\n"
            )
        change(app.MEMORY, settings={})
        assert app.main(["certify"]) == 1
        advice = capsys.readouterr().out.splitlines()[-1]
        os.kill(pid, 0)
        (app.HERE / "exit").write_text("1")
        assert app.main(["certify", "--again-after-we-wrote"]) == 1
        exits = app.read(app.MEMORY)["history"][-1]["exits"]
        assert (app.HERE / "stopped").exists()
        assert exits.index(["Stop helper", 0]) < exits.index(["Certification", 1])
        assert not list(app.HERE.rglob("both"))
        assert advice.startswith("STOP: Certification was started before")
        assert advice.endswith(app.command_line("stop"))
    finally:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def test_manifests_without_result(app, capsys):
    counted(app)
    fail_after_scoring(app)
    (app.run / "certify-sup/RESULT.json").unlink()
    (app.folder / "certification_failures.json").unlink()
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert "manifests are complete but no result" in capsys.readouterr().out
    assert not (app.HERE / "starts").exists()


def test_login_path(app, capsys):
    assert app.main(["check"]) == 0
    assert "READY: ok" in capsys.readouterr().out.splitlines()
    (app.HERE / app.LOGIN).write_text("print('NOT READY: log in again')\nexit(1)")
    assert app.main(["check"]) == 1
    assert "NOT READY: log in again" in capsys.readouterr().out.splitlines()
    assert "log in again" not in app.REPORT.read_text()


def test_driver_lock(app, monkeypatch):
    pid = app.root / ".route_a.lock/pid"
    pid.parent.mkdir()
    pid.write_text(str(os.getpid()))
    app.idle(app.root)
    assert not pid.parent.exists()
    lock_driver(app)
    with pytest.raises(app.BusyError):
        app.idle(app.root)
    assert pid.is_file()
    with monkeypatch.context() as patch:

        def unreadable(self):
            raise PermissionError

        patch.setattr(Path, "read_text", unreadable)
        with pytest.raises(PermissionError):
            app.idle(app.root)
    assert pid.is_file()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0, stdout=f"{os.getuid() + 1} bash route_a.sh"
        ),
    )
    app.idle(app.root)
    assert not pid.parent.exists()


def test_physical_root(app):
    link = app.HERE.parent / "linked"
    link.symlink_to(app.HERE, target_is_directory=True)
    parents = [link]
    other = app.HERE.with_name(app.HERE.name.swapcase())
    if other.exists() and other.samefile(app.HERE):
        parents.append(other)
    original = app.JANUARY.read_text()
    for parent in parents:
        root = shlex.quote(str(parent / app.NATIONAL))
        app.JANUARY.write_text(original + f"RUN_ROOT={root}\n")
        assert app.main(["check"]) == 0
        assert app.read(app.MEMORY)["root"] == str(app.root.resolve())
    sample(app.HERE, [6])
    assert app.main(["build"]) == 0


@pytest.mark.parametrize("busy", ["script", "driver"])
def test_wait_option(app, capsys, busy):
    counted(app)
    change(app.MEMORY, attempts=1)
    args = ["certify", "--again-after-we-wrote"]
    with app.SCRIPT.open() as stream:
        if busy == "script":
            app.fcntl.flock(stream, app.fcntl.LOCK_EX)
        else:
            (app.HERE / "exit").write_text("75")
        assert app.main(args) == 75
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("WAIT:")
    assert line.endswith(shlex.join(["python3", "-I", str(app.SCRIPT), *args]))


@pytest.mark.parametrize("command", ["check", "build"])
def test_restart_message(app, capsys, command):
    assert app.main(["check"]) == 0
    if command == "check":
        change(app.MEMORY, started=True, resume=True)
    else:
        (app.HERE / "exit").write_text("130")
    assert app.main([command]) == 1
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("STOP: Build")
    assert "send us" in line and "start nothing" not in line
    assert line.endswith(app.command_line("build"))


def test_lock_without_its_pid(app, monkeypatch):
    lock = app.root / ".route_a.lock"
    lock.mkdir()
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    app.idle(app.root)
    assert not lock.exists() and waits == [2]
    # A driver that has just started writes its number during the wait.
    lock.mkdir()
    other = app.HERE / "number"
    lock_folder, app_root = lock, app.root

    def start(seconds):
        lock_folder.rmdir()
        lock_driver(app)
        shutil.copy(app_root / ".route_a.lock/pid", other)

    monkeypatch.setattr(time, "sleep", start)
    with pytest.raises(app.BusyError):
        app.idle(app.root)
    assert (lock / "pid").read_text() == other.read_text()
    (lock / "pid").rename(lock / "unknown")
    monkeypatch.setattr(time, "sleep", waits.append)
    with pytest.raises(app.StopError, match="no owner"):
        app.idle(app.root)
    assert (lock / "unknown").is_file()


def test_check_after_a_failed_build(app, capsys):
    assert app.main(["check"]) == 0
    for code, resume in ((1, False), (130, True), (3, False)):
        (app.HERE / "exit").write_text(str(code))
        assert app.main(["build"]) == 1
        capsys.readouterr()
        assert app.main(["check"]) == 1
        line = capsys.readouterr().out.splitlines()[-1]
        assert line.endswith(app.command_line("build")) == resume
        assert ("start nothing" in line) != resume


@pytest.mark.parametrize("failed", [False, True])
def test_waiting_keeps_the_advice(app, capsys, failed):
    assert app.main(["check"]) == 0
    if failed:
        (app.HERE / "exit").write_text("1")
        assert app.main(["build"]) == 1
    (app.HERE / "exit").write_text("75")
    assert app.main(["build"]) == 75
    assert app.main(["check"]) == 1
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.endswith(app.command_line("build")) != failed


def test_interrupt_while_the_driver_ends(app, capsys):
    assert app.main(["check"]) == 0
    (app.HERE / app.STOP).write_text("exit(1)")
    (app.HERE / "exit").write_text("130")
    assert app.main(["build"]) == 1
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("STOP: Build interrupted.")
    assert line.endswith(app.command_line("build"))


def test_interrupted_certification_still_runs(app, capsys):
    counted(app)
    (app.HERE / app.STOP).write_text("exit(1)")
    (app.HERE / "exit").write_text("130")
    assert app.main(["certify"]) == 1
    assert "do what the line above says" in capsys.readouterr().out.splitlines()[-1]


@pytest.mark.parametrize("fault", ["attempts", "offline", "manifests"])
def test_a_certification_runs_on_when_no_new_one_can_start(app, fault):
    counted(app)
    change(app.MEMORY, attempts=1 + (fault == "attempts"))
    dump(app.run / "certify-sup/COMMAND.json", {})
    if fault == "offline":
        (app.HERE / "current").unlink()
    elif fault == "manifests":
        fail_after_scoring(app)
        (app.run / "certify-sup/RESULT.json").unlink()
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert not (app.HERE / "stopped").exists()
    assert not (app.HERE / "starts").exists()


def test_manifests_that_appear_during_the_checks(app, monkeypatch):
    counted(app)
    change(app.MEMORY, attempts=1)
    dump(app.run / "certify-sup/COMMAND.json", {})
    references = app.Run.references

    def finish(self):
        references(self)
        fail_after_scoring(app)
        (app.run / "certify-sup/RESULT.json").unlink()

    monkeypatch.setattr(app.Run, "references", finish)
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert "no result was written" in app.REPORT.read_text()
    assert not (app.HERE / "stopped").exists()
    assert not (app.HERE / "starts").exists()


@pytest.mark.parametrize("command", ["check", "certify"])
def test_no_stop_after_the_last_attempt(app, capsys, command):
    counted(app)
    change(app.MEMORY, started=True, attempts=2)
    assert app.main([command]) == 1
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("STOP: The extra attempt was used, start nothing")


def test_stop_leaves_the_lock_to_the_other_window(app):
    assert app.main(["check"]) == 0
    pid = app.root / ".route_a.lock/pid"
    pid.parent.mkdir()
    pid.write_text(str(os.getpid()))
    with app.SCRIPT.open() as stream:
        app.fcntl.flock(stream, app.fcntl.LOCK_EX)
        assert app.main(["stop"]) == 0
    assert (app.HERE / "stopped").exists()
    assert pid.is_file()


def test_missing_helper(app):
    for name in (app.LOGIN, app.STOP):
        text = (app.HERE / name).read_text()
        (app.HERE / name).unlink()
        assert app.main(["check"]) == 1
        assert f"{name} is missing" in app.REPORT.read_text().splitlines()[-1]
        (app.HERE / name).write_text(text)
    counted(app)
    change(app.MEMORY, attempts=1)
    (app.HERE / app.STOP).unlink()
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert "stop_step.py is missing" in app.REPORT.read_text()
    (app.HERE / app.STOP).write_text("exit(2)")
    assert app.main(["certify", "--again-after-we-wrote"]) == 1
    assert "Stop helper exited 2" in app.REPORT.read_text()
    assert not (app.HERE / "starts").exists()


@pytest.mark.parametrize("where", ["stop_step.py", "_count"])
def test_second_interrupt(app, monkeypatch, capsys, where):
    assert app.main(["check"]) == 0
    sample(app.HERE, [6])
    if where != "_count":
        (app.HERE / "exit").write_text("130")
    original, shown = subprocess.run, []

    def interrupt(args, **kwargs):
        if where in [Path(arg).name for arg in args[-2:]]:
            shown.append(capsys.readouterr().out)
            raise KeyboardInterrupt
        return original(args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", interrupt)
        assert app.main(["build"]) == 1
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("STOP: Build interrupted.")
    assert line.endswith(app.command_line("build"))
    assert ("can take two minutes" in shown[0]) == (where != "_count")
    assert app.main(["check"]) == 1
    assert capsys.readouterr().out.splitlines()[-1].endswith(app.command_line("build"))


def test_stop_clears_a_number_used_again(app):
    assert app.main(["check"]) == 0
    pid = app.root / ".route_a.lock/pid"
    pid.parent.mkdir()
    pid.write_text(str(os.getpid()))
    assert app.main(["stop"]) == 0
    assert not pid.parent.exists()
    lock_driver(app)
    assert app.main(["stop"]) == 0
    assert pid.is_file()
    (app.HERE / "stopped").unlink()
    pid.write_text("")
    assert app.main(["stop"]) == 0
    assert (app.HERE / "stopped").exists()


def test_login_warning(app):
    path = app.HERE / app.LOGIN
    path.write_text("print('a warning first')\n" + path.read_text())
    assert app.main(["check"]) == 0


@pytest.mark.parametrize("status", [0, 1, 2])
def test_stop_advice(app, capsys, status):
    advice = "Press Ctrl-C in the build window first" if status == 1 else "Step checked"
    (app.HERE / app.STOP).write_text(f"print({advice!r})\nexit({status})")
    assert app.main(["stop"]) == int(status != 0)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == advice
    assert lines[-1].startswith("STOP:" if status else "DONE:")
    assert ("do what the line above says" in lines[-1]) == (status == 1)
    assert advice not in app.REPORT.read_text() + app.MEMORY.read_text()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("gate", "Wrong or failed build record"),
        ("size", "Wrong number of homes"),
        ("duplicate", "Missing or repeated home ID"),
    ],
)
def test_record_checks(app, fault, reason):
    state = prepared(app)
    record = app.read(app.record)
    if fault == "gate":
        record["terminal_gate_failures"] = ["failed"]
    elif fault == "size":
        record["manifest"]["default_dataset"]["n_exported_households"] = 3
    else:
        data = app.folder / "artifacts/data.h5"
        homes = pd.read_hdf(data, "household")
        homes["household_id"] = [1, 1]
        homes.to_hdf(data, key="household", mode="w")
        record["files"]["dataset"]["sha256"] = app.digest(data)
    dump(app.record, seal(record))
    with pytest.raises(app.StopError, match=reason):
        app.count(app.root, state)
