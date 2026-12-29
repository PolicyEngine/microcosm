"""tools/modal_uk_cut.py, imported against a stub ``modal`` module."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[5]


def _load_app(monkeypatch, tool="modal_uk_cut.py"):
    """A Modal tool as the launcher sees it: ``modal.is_local()`` is true."""

    stub = MagicMock(name="modal")
    stub.is_local.return_value = True
    stub.App.return_value.function.side_effect = lambda **options: (
        lambda function: setattr(function, "modal_options", options) or function
    )
    stub.App.return_value.local_entrypoint.side_effect = lambda **_: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", stub)
    spec = importlib.util.spec_from_file_location(
        f"{tool.removesuffix('.py')}_under_test", ROOT / "tools" / tool
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module, stub


#: The retired UK report-signing variable, which no run sends any more.
RETIRED_SIGNING_KEY_VARIABLE = "MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY"
#: What ``modal run --env <name>`` sets on the operator's machine before it
#: loads the file (``ensure_env`` in Modal's ``_environments``).
MODAL_ENVIRONMENT_VARIABLE = "MODAL_ENVIRONMENT"


def _launch_in(monkeypatch, environment):
    """The operator's machine during ``modal run --env <environment>``; with
    ``None``, a ``modal run`` without ``--env``."""

    if environment is None:
        monkeypatch.delenv(MODAL_ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(MODAL_ENVIRONMENT_VARIABLE, environment)


def test_a_deliberate_run_sends_only_the_hub_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv(RETIRED_SIGNING_KEY_VARIABLE, "key-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, stub = _load_app(monkeypatch)
    stub.Secret.from_dict.assert_called_once_with({"HF_TOKEN": "hf-test"})
    assert module.cut.modal_options["secrets"] == [stub.Secret.from_dict.return_value]


def test_planning_asks_for_no_signing_key(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.delenv(RETIRED_SIGNING_KEY_VARIABLE, raising=False)
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    assert module.plan("a" * 40, "t") == []
    assert "missing credentials: none" in capsys.readouterr().out


def test_the_image_carries_no_local_file(monkeypatch):
    """No signing-key registry rides into the container any more."""

    _, stub = _load_app(monkeypatch)
    assert not [
        entry for entry in stub.mock_calls if entry[0].endswith("add_local_file")
    ]


def test_without_the_opt_in_no_credential_is_attached(monkeypatch):
    """modal run sends an app's secrets before its entrypoint runs."""

    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.delenv("MICROCOSM_UK_CUT_MODAL_RUN", raising=False)
    module, stub = _load_app(monkeypatch)
    stub.Secret.from_dict.assert_not_called()
    assert module.cut.modal_options["secrets"] == []
    with pytest.raises(SystemExit, match="deliberate, paid run"):
        module.main("a" * 40, "t", run=True)


def _git_answering(module, commit_minimum, *, commit_readable=True):
    """``subprocess.run`` for ``plan``: the commit is on main, and its
    ``minimum_emitter_version.json`` names ``commit_minimum`` (``None``: the
    commit has no such file, as before microcosm#1522). Without
    ``commit_readable``, git cannot read the commit's tree, and answers
    ``ls-tree`` and ``show`` as it does then."""

    def run(argv, **kwargs):
        unreadable = module.subprocess.CompletedProcess(
            argv, 128, stdout="", stderr="fatal: not a tree object"
        )
        if argv[:2] == ["git", "ls-tree"]:
            if not commit_readable:
                return unreadable
            listed = "" if commit_minimum is None else f"{argv[-1]}\n"
            return module.subprocess.CompletedProcess(argv, 0, stdout=listed, stderr="")
        if argv[:2] == ["git", "show"]:
            if not commit_readable or commit_minimum is None:
                return unreadable
            return module.subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps({"minimum_emitter_version": commit_minimum}),
                stderr="",
            )
        return module.subprocess.CompletedProcess(argv, 0)

    return run


def _launching_minimum():
    from microcosm.build.telemetry_emitter import MINIMUM_EMITTER_VERSION

    return MINIMUM_EMITTER_VERSION


def test_planning_contacts_no_modal_service(monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    module, stub = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    stub.reset_mock()
    assert module.plan("a" * 40, "t") == ["HF_TOKEN"]
    assert stub.mock_calls == []
    assert "missing credentials" in capsys.readouterr().out


def _image_steps(stub, step):
    """The calls named ``step`` the module made on the stub, in order."""

    return [entry for entry in stub.mock_calls if entry[0].split(".")[-1] == step]


def _image_chain(stub):
    """Each image-definition call as (step name, arguments), in order."""

    return [
        (name.rsplit(".", 1)[-1], args)
        for name, args, _ in stub.mock_calls
        if name.startswith("Image.debian_slim")
    ]


def _emitter_installs(stub):
    return [
        step.args
        for step in _image_steps(stub, "run_commands")
        if any("microcosm-emitter" in command for command in step.args)
    ]


def _load_us_plan(monkeypatch):
    """The US Modal stage runner's plan module, loaded by path like the tools."""

    spec = importlib.util.spec_from_file_location(
        "modal_us_stage_plan_beside_uk_launcher",
        ROOT / "tools" / "modal_us_stage_plan.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # dataclasses resolve string annotations through sys.modules.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_the_image_trusts_no_compromised_certificate_authority(monkeypatch):
    """As the US Modal image does, before anything is downloaded.

    The compromised eMudhra (emSign) roots: uv before 0.13.4 compiles them in,
    the cached base's pip 25.3 bundles them, and the base's CA store, which
    git and the standard library read, holds them until it is upgraded.
    """

    us_plan = _load_us_plan(monkeypatch)
    _, stub = _load_app(monkeypatch)
    chain = _image_chain(stub)
    assert [name for name, _ in chain] == [
        "debian_slim",
        "apt_install",
        "run_commands",
        "pip_install",
        "env",
        "run_commands",
    ]
    assert "ca-certificates" in chain[1][1]
    assert chain[2][1] == (us_plan.image_pip_bootstrap_command(),)
    # certifi for the image's own Python, which Modal's client uses.
    assert chain[3][1] == (
        f"uv=={us_plan.IMAGE_UV_VERSION}",
        f"certifi>={us_plan.RUNNER_CERTIFI_MINIMUM_VERSION}",
    )


def test_the_image_installs_the_emitter_at_the_builds_minimum_release(monkeypatch):
    """The pre-flight starts the separately installed emitter (#1410, #1460)."""

    _, stub = _load_app(monkeypatch)
    assert _emitter_installs(stub) == [
        (
            "UV_TOOL_BIN_DIR=/usr/local/bin uv tool install "
            f"'microcosm-emitter>={_launching_minimum()}'",
            "/usr/local/bin/microcosm-emitter version",
        )
    ]


def test_the_build_is_pointed_at_the_installed_emitter(monkeypatch):
    _, stub = _load_app(monkeypatch)
    (environment,) = _image_steps(stub, "env")
    assert environment.args[0].get("MICROCOSM_EMITTER_COMMAND") == (
        "/usr/local/bin/microcosm-emitter"
    )


def test_uv_never_downloads_a_python_in_the_image(monkeypatch):
    """The image's 3.13 meets the lock and the emitter, as CI tests the lock."""

    _, stub = _load_app(monkeypatch)
    (environment,) = _image_steps(stub, "env")
    assert environment.args[0].get("UV_PYTHON_DOWNLOADS") == "never"


def test_the_launchers_agree_on_the_emitter(monkeypatch):
    us_plan = _load_us_plan(monkeypatch)
    module, _ = _load_app(monkeypatch)
    assert module.emitter_requirement() == us_plan.image_emitter_requirement()
    assert module.EMITTER_COMMAND == us_plan.IMAGE_EMITTER_COMMAND
    assert module.EMITTER_COMMAND_ENV == us_plan.EMITTER_COMMAND_ENV


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "[]",
        '{"minimum_emitter_version": 17}',
        '{"minimum_emitter_version": "0.17"}',
        '{"minimum_emitter_version": "0.17.0 "}',
    ],
)
def test_an_unreadable_minimum_release_stops_the_image_definition(
    monkeypatch, tmp_path, content
):
    module, _ = _load_app(monkeypatch)
    version_file = tmp_path / "minimum_emitter_version.json"
    if content is not None:
        version_file.write_text(content, encoding="utf-8")
    monkeypatch.setattr(
        module, "MINIMUM_EMITTER_VERSION_FILE", version_file, raising=False
    )
    with pytest.raises(SystemExit, match=re.escape(str(version_file))):
        module._image()


def test_the_container_defines_the_image_without_the_checkout(monkeypatch, tmp_path):
    """The container imports the module at /root, with no checkout around it."""

    module, stub = _load_app(monkeypatch)
    monkeypatch.setattr(
        module,
        "MINIMUM_EMITTER_VERSION_FILE",
        tmp_path / "missing" / "minimum_emitter_version.json",
        raising=False,
    )
    stub.is_local.return_value = False
    stub.reset_mock()
    module._image()
    assert _emitter_installs(stub) == []
    assert _image_steps(stub, "add_local_file") == []


def test_the_plan_names_the_emitter_the_image_installs(monkeypatch, capsys):
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    module.plan("a" * 40, "t")
    assert f"emitter microcosm-emitter>={_launching_minimum()}" in (
        capsys.readouterr().out
    )


def test_the_plan_refuses_a_commit_that_needs_a_newer_emitter(monkeypatch):
    """Preflight in the paid container would refuse the image's emitter."""

    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(module.subprocess, "run", _git_answering(module, "99.0.0"))
    with pytest.raises(SystemExit, match=r"99\.0\.0.*checkout at or after"):
        module.plan("a" * 40, "t")


def test_the_plan_refuses_a_commit_whose_tree_it_cannot_read(monkeypatch):
    """git answers a missing commit and a missing path alike (exit 128)."""

    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        _git_answering(module, _launching_minimum(), commit_readable=False),
    )
    with pytest.raises(SystemExit, match="aaaaaaaaa"):
        module.plan("a" * 40, "t")


def test_the_plan_refuses_a_commit_whose_minimum_it_cannot_read(monkeypatch):
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(module.subprocess, "run", _git_answering(module, "0.17"))
    with pytest.raises(SystemExit, match="aaaaaaaaa"):
        module.plan("a" * 40, "t")


@pytest.mark.parametrize("commit_minimum", ["launching", "0.13.0", None])
def test_the_plan_accepts_a_commit_the_image_emitter_satisfies(
    monkeypatch, commit_minimum
):
    """The same minimum, an older one, or none: commits before microcosm#1522
    kept an older minimum in code."""

    module, _ = _load_app(monkeypatch)
    if commit_minimum == "launching":
        commit_minimum = _launching_minimum()
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, commit_minimum)
    )
    module.plan("a" * 40, "t")


def test_an_opted_in_run_without_run_says_the_credentials_were_sent(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, _ = _load_app(monkeypatch)
    with pytest.raises(SystemExit, match="already sent to Modal"):
        module.main("a" * 40, "t")


def test_missing_credentials_are_asked_for_one_command(monkeypatch):
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    with pytest.raises(SystemExit, match="to this command") as refusal:
        module.main("a" * 40, "t", run=True)
    assert "export " not in str(refusal.value).replace("exported", "")


def test_the_container_syncs_without_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    assert module.cut("a" * 40, "t", [], []) == 0
    sync_env = next(
        env for argv, env in container.shell_commands if argv[:2] == ["uv", "sync"]
    )
    assert "HF_TOKEN" not in sync_env
    assert container.recorded_build()["env"]["HF_TOKEN"] == "hf-test"


# --------------------------------------------------------------------------- #
# The Modal environment: any of the workspace's                                #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("environment", [None, "main", "staging"])
def test_a_deliberate_run_launches_in_any_environment(monkeypatch, environment):
    """Everyone who can sign in to the workspace may read the UK files, so the
    launch goes ahead whichever environment it names, or without one."""

    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    _launch_in(monkeypatch, environment)
    module, stub = _load_app(monkeypatch)
    assert module.cut.modal_options["secrets"] == [stub.Secret.from_dict.return_value]
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    launched = []
    monkeypatch.setattr(
        module.cut,
        "remote",
        lambda *arguments: launched.append(arguments) or 0,
        raising=False,
    )
    with pytest.raises(SystemExit) as ended:
        module.main("a" * 40, "t", run=True)
    assert ended.value.code == 0
    # The build gets the launch's --checks values (none here) in place of
    # the retired publish switch (tracker task 3.1 · 6).
    assert launched == [("a" * 40, "t", [], [])]


def test_the_container_attaches_the_launchers_secrets_without_the_opt_in(monkeypatch):
    """Only the operator's machine checks the opt-in, so the container's list
    of secrets is the one the launch sent."""

    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.delenv("MICROCOSM_UK_CUT_MODAL_RUN", raising=False)
    module, stub = _load_app(monkeypatch)
    stub.is_local.return_value = False
    stub.Secret.from_dict.reset_mock()
    assert module._secrets() == [stub.Secret.from_dict.return_value]
    stub.Secret.from_dict.assert_called_once_with({"HF_TOKEN": "hf-test"})


def test_the_volume_is_looked_up_in_the_launchs_own_environment(monkeypatch):
    _, stub = _load_app(monkeypatch)
    stub.Volume.from_name.assert_called_once_with(
        "microcosm-uk-cuts", create_if_missing=True
    )


# --------------------------------------------------------------------------- #
# The container: its size, its time, and the build's settings                  #
# --------------------------------------------------------------------------- #

#: Eight cores, no more, and 96 GiB (2026-12-24 design of task 4.2 · 5).
CONTAINER_CORES = 8.0
CONTAINER_MEMORY_MIB = 96 * 1024


def test_one_launch_runs_up_to_24_hours_on_8_cores_without_interruption(
    monkeypatch,
):
    module, _ = _load_app(monkeypatch)
    options = module.cut.modal_options
    assert options["cpu"] == (CONTAINER_CORES, CONTAINER_CORES)
    assert options["memory"] == CONTAINER_MEMORY_MIB
    assert options["timeout"] == 24 * 3600
    assert options.get("nonpreemptible") is True
    # The build gets 23.5 of the 24 hours: the rest stops it, saves the
    # volume and says how to go on.
    assert getattr(module, "BUILD_TIME_LIMIT_SECONDS", None) == 23.5 * 3600


class _Container:
    """``cut`` as the container runs it, around a stand-in for the build."""

    def __init__(
        self, monkeypatch, tmp_path, module, build_source, *, ignore_sigterm=False
    ):
        self.checkout = tmp_path / "checkout"
        python = self.checkout / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        # A wrapper, not a link, so this Python finds its own packages. With
        # ``ignore_sigterm`` it starts Python with SIGTERM already ignored, so
        # a stop can't come before the stand-in has set up.
        trap = "trap '' TERM\n" if ignore_sigterm else ""
        python.write_text(f'#!/bin/sh\n{trap}exec {shlex.quote(sys.executable)} "$@"\n')
        python.chmod(0o755)
        (self.checkout / "tools").mkdir()
        (self.checkout / "tools" / "run_uk_cut.py").write_text(build_source)
        self.work = tmp_path / "work"
        self.work.mkdir()
        self.shell_commands = []
        monkeypatch.setattr(module, "CHECKOUT", str(self.checkout))
        monkeypatch.setattr(module, "WORK", str(self.work))
        # The clone, the checkout and the sync.
        monkeypatch.setattr(
            module,
            "_sh",
            lambda argv, **kwargs: self.shell_commands.append(
                (argv, kwargs.get("env"))
            ),
        )

    def recorded_build(self):
        """What ``RECORDING_BUILD`` saw, or ``None`` if the build never ran."""

        record = self.checkout / "tools" / "build.json"
        return json.loads(record.read_text()) if record.exists() else None


def _container(monkeypatch, tmp_path, module, build_source, **options):
    return _Container(monkeypatch, tmp_path, module, build_source, **options)


#: A build that records its arguments and environment, and ends at once.
RECORDING_BUILD = """
import json, os, sys
from pathlib import Path

Path(sys.argv[0]).with_name("build.json").write_text(
    json.dumps({"argv": sys.argv[1:], "env": dict(os.environ)})
)
"""

#: A build that outlasts any limit a test sets: it and the process it starts
#: ignore SIGTERM, and the process it starts writes its ID beside the build.
#: Like the build, it marks its step running in the state file of the one
#: build folder under ``--work-dir``, beside a reference step an earlier
#: launch's stop left marked running.
OUTLASTING_BUILD = """
import json, signal, subprocess, sys, time
from datetime import UTC, datetime
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
helper = subprocess.Popen(
    [sys.executable, "-c",
     "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
     "time.sleep(30)"]
)
Path(sys.argv[0]).with_name("helper.pid").write_text(str(helper.pid))
work = Path(sys.argv[sys.argv.index("--work-dir") + 1])
for folder in (work / "cuts").glob("*"):
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    (folder / "state.json").write_text(json.dumps({"steps": {
        "reference": {"status": "running", "started_at": "2026-01-01T00:00:00Z"},
        "spine": {"status": "running", "started_at": now},
    }}))
time.sleep(30)
"""

#: A build that ends at once on SIGTERM, and starts a process that takes half
#: a second after SIGTERM to write ``helper-ended`` beside the build and end,
#: as the spine and national builds record their end before they exit.
GRACEFUL_BUILD = """
import subprocess, sys, time
from pathlib import Path

here = Path(sys.argv[0]).parent
subprocess.Popen([sys.executable, str(here / "helper.py"), str(here)])
time.sleep(30)
"""
GRACEFUL_HELPER = """
import signal, sys, time
from pathlib import Path

here = Path(sys.argv[1])


def end(signal_number, frame):
    time.sleep(0.5)
    (here / "helper-ended").write_text("ended after SIGTERM")
    raise SystemExit(0)


signal.signal(signal.SIGTERM, end)
(here / "helper-ready").write_text("")
time.sleep(30)
"""


def test_the_build_plans_with_the_containers_own_size(monkeypatch, tmp_path):
    """Not with the memory and cores of Modal's whole machine."""

    from microcosm.build import host_resources

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    assert module.cut("a" * 40, "t", [], []) == 0
    environment = container.recorded_build()["env"]
    setting = environment.get("MICROCOSM_MODAL_RESOURCES")
    assert setting is not None
    assert host_resources.usable_cores(environ=environment) == CONTAINER_CORES
    assert host_resources.total_memory_bytes(environ=environment) == (
        CONTAINER_MEMORY_MIB * 2**20
    )
    # In the form the US runner gives its stages.
    us_plan = _load_us_plan(monkeypatch)
    request = json.loads(setting)
    us_form, _ = us_plan.tool_environment(
        {},
        {"MICROCOSM_TELEMETRY_REQUIRED": "0"},
        resources=us_plan.Resources(
            request["class"],
            cpu=CONTAINER_CORES,
            memory_mib=CONTAINER_MEMORY_MIB,
            timeout_s=24 * 3600,
            cpu_limit=CONTAINER_CORES,
        ),
    )
    assert setting == us_form["MICROCOSM_MODAL_RESOURCES"]


# --------------------------------------------------------------------------- #
# The volume check before the build                                             #
# --------------------------------------------------------------------------- #


def test_the_volume_check_passes_on_a_usable_folder_and_leaves_nothing(
    monkeypatch, tmp_path
):
    module, _ = _load_app(monkeypatch)
    script = getattr(module, "VOLUME_CHECK_SCRIPT", None)
    assert script is not None, "the command checks no volume"
    work = tmp_path / "work"
    work.mkdir()
    checked = subprocess.run(
        [sys.executable, "-c", script, str(work)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, checked.stderr
    assert list(work.iterdir()) == []


def test_a_volume_that_fails_the_check_starts_no_build(monkeypatch, tmp_path, capfd):
    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    # No folder can be made inside a file.
    unusable = tmp_path / "a-file"
    unusable.write_text("")
    monkeypatch.setattr(module, "WORK", str(unusable / "work"))
    assert module.cut("a" * 40, "t", [], []) == 74
    assert container.recorded_build() is None
    assert "volume" in capfd.readouterr().out


# --------------------------------------------------------------------------- #
# The time limit, and how to go on                                              #
# --------------------------------------------------------------------------- #


def _still_running(pid):
    """Whether process ``pid`` runs: neither gone nor ended and unreaped."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.exists():
        return proc_stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    listed = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    )
    return bool(listed.stdout.strip()) and not listed.stdout.strip().startswith("Z")


def _build_state(work, commit, label, steps):
    """The state file ``tools/run_uk_cut.py`` keeps, with these ``steps``."""

    from tools import run_uk_cut

    paths = run_uk_cut.CutPaths(Path(work), label, commit)
    paths.cut.mkdir(parents=True, exist_ok=True)
    paths.state.write_text(
        json.dumps({"label": label, "commit": commit, "steps": steps})
    )
    return paths


def test_a_build_that_reaches_the_time_limit_is_stopped_and_says_how_to_go_on(
    monkeypatch, tmp_path, capfd
):
    module, _ = _load_app(monkeypatch)
    container = _container(
        monkeypatch, tmp_path, module, OUTLASTING_BUILD, ignore_sigterm=True
    )
    # Long enough for the stand-in and its helper to start on a loaded machine.
    monkeypatch.setattr(module, "BUILD_TIME_LIMIT_SECONDS", 5, raising=False)
    monkeypatch.setattr(module, "STOP_GRACE_SECONDS", 1, raising=False)
    # Checked by its own tests; here it would only spend the second.
    monkeypatch.setattr(module, "_check_volume", lambda python: None, raising=False)
    commit = "a" * 40
    # The build folder; the stand-in writes its state.
    _build_state(container.work, commit, "t", {})
    started = time.monotonic()
    assert module.cut(commit, "t", ["promotion=skip"], []) == 75
    assert time.monotonic() - started < 25
    helper = int((container.checkout / "tools" / "helper.pid").read_text())
    deadline = time.monotonic() + 10
    while _still_running(helper) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _still_running(helper), "the build's process group still runs"
    assert module.volume.commit.called
    printed = capfd.readouterr().out
    # The whole launch: the reference its stand-in leaves marked running from
    # before brings no --re-resolve-reference.
    assert _the_launch_line(printed).strip() == (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --commit {commit} --label t --run "
        "--checks promotion=skip --retry-spine"
    )


def test_the_builds_processes_get_their_grace_period_after_sigterm(
    monkeypatch, tmp_path
):
    """The build's own process ends at once on SIGTERM; the processes it
    started still get STOP_GRACE_SECONDS to record their end."""

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, GRACEFUL_BUILD)
    (container.checkout / "tools" / "helper.py").write_text(GRACEFUL_HELPER)
    monkeypatch.setattr(module, "BUILD_TIME_LIMIT_SECONDS", 6, raising=False)
    monkeypatch.setattr(module, "STOP_GRACE_SECONDS", 10, raising=False)
    monkeypatch.setattr(module, "_check_volume", lambda python: None, raising=False)
    assert module.cut("a" * 40, "t", [], []) == 75
    tools = container.checkout / "tools"
    assert (tools / "helper-ready").exists(), "the helper never set up"
    assert (tools / "helper-ended").exists(), "SIGKILL came before the grace ended"


def test_the_way_to_go_on_is_printed_even_when_saving_the_volume_fails(
    monkeypatch, tmp_path, capfd
):
    module, _ = _load_app(monkeypatch)
    _container(monkeypatch, tmp_path, module, OUTLASTING_BUILD)
    monkeypatch.setattr(module, "BUILD_TIME_LIMIT_SECONDS", 2, raising=False)
    monkeypatch.setattr(module, "STOP_GRACE_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(module, "_check_volume", lambda python: None, raising=False)
    module.volume.commit.side_effect = RuntimeError("the volume refused the commit")
    with pytest.raises(RuntimeError, match="refused the commit"):
        module.cut("a" * 40, "t", [], [])
    assert "modal run --detach tools/" in capfd.readouterr().out


def test_a_volume_check_that_does_not_finish_starts_no_build(monkeypatch, tmp_path):
    """A mount that hangs would otherwise keep the paid container for 24 hours."""

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    monkeypatch.setattr(
        module, "VOLUME_CHECK_SCRIPT", "import time; time.sleep(20)", raising=False
    )
    monkeypatch.setattr(module, "VOLUME_CHECK_TIMEOUT_SECONDS", 1, raising=False)
    assert module.cut("a" * 40, "t", [], []) == 74
    assert container.recorded_build() is None


def _how_to_go_on(module):
    how_to_go_on = getattr(module, "how_to_go_on", None)
    assert how_to_go_on is not None, "the command says nothing of how to go on"
    return how_to_go_on


def _how_to_go_on_with_given_options(module):
    how_to_go_on = _how_to_go_on(module)
    assert "given_options" in inspect.signature(how_to_go_on).parameters, (
        "how to go on is not told the options the launch was given"
    )
    return how_to_go_on


def _the_launch_line(text):
    launch_lines = [line for line in text.splitlines() if "modal run" in line]
    assert len(launch_lines) == 1, f"no single launch in: {text!r}"
    return launch_lines[0]


@pytest.mark.parametrize(
    ("step", "option"),
    [
        ("reference", "--re-resolve-reference"),
        ("spine", "--retry-spine"),
        ("national-dry-run", "--retry-national"),
        ("national", "--retry-national"),
        ("score", None),
        ("reform-validation", None),
        ("certify", None),
        ("stage1", None),
        ("verify", None),
        ("stage", None),
        ("upload", None),
        (None, None),
    ],
)
def test_the_launch_that_goes_on_has_the_option_the_unfinished_step_needs(
    monkeypatch, tmp_path, step, option
):
    """``tools/run_uk_cut.py`` refuses to restart these steps without it; any
    other step, and a stop between steps, restarts by itself."""

    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    commit = "b" * 40
    steps = {"fetch-like": {"status": "done"}}
    if step is not None:
        steps[step] = {"status": "running", "started_at": "2026-12-25T01:00:00Z"}
    _build_state(tmp_path, commit, "t", steps)
    text = _how_to_go_on(module)(tmp_path, commit, "t")
    launch = (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --commit {commit} --label t --run"
    )
    expected = launch if option is None else f"{launch} {option}"
    (launch_line,) = [line for line in text.splitlines() if "modal run" in line]
    assert launch_line.strip() == expected
    if option is not None:
        parsed = run_uk_cut._parse(["all", "--label", "t", option])
        assert getattr(parsed, option.removeprefix("--").replace("-", "_")) is True


def test_the_step_that_ran_last_is_the_unfinished_one(monkeypatch, tmp_path):
    """An earlier launch's stop can leave a step marked running that a later
    launch skipped, since its files were done."""

    module, _ = _load_app(monkeypatch)
    commit = "c" * 40
    _build_state(
        tmp_path,
        commit,
        "t",
        {
            "spine": {"status": "running", "started_at": "2026-12-24T01:00:00Z"},
            "national": {"status": "running", "started_at": "2026-12-25T01:00:00Z"},
        },
    )
    text = _how_to_go_on(module)(tmp_path, commit, "t")
    assert "--retry-national" in text
    assert "--retry-spine" not in text


def test_a_certification_stopped_in_its_assembly_names_the_files_to_move(
    monkeypatch, tmp_path
):
    """Certification refuses to assemble over a release folder or weights."""

    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    commit = "d" * 40
    paths = _build_state(
        tmp_path,
        commit,
        "t",
        {"certify": {"status": "running", "started_at": "2026-12-25T01:00:00Z"}},
    )
    paths.release_dir.mkdir(parents=True)
    weights = paths.candidate_h5.with_name(
        f"{run_uk_cut.CANDIDATE_NAME}_calibration.npz"
    )
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"")
    text = _how_to_go_on(module)(tmp_path, commit, "t", checks=["promotion=skip"])
    listed = [str(path.relative_to(tmp_path)) for path in (paths.release_dir, weights)]
    for listed_path in listed:
        assert listed_path in text
    # Once they are moved, the same launch goes on, with no restart option.
    launch_line = _the_launch_line(text)
    assert text.index(launch_line) > max(text.index(entry) for entry in listed)
    assert launch_line.strip() == (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --commit {commit} --label t --run --checks promotion=skip"
    )


def test_a_certification_stopped_before_it_assembled_anything_goes_on_by_itself(
    monkeypatch, tmp_path
):
    """The assembly's staging folder, a release folder set aside and the
    summary block nothing: certification refuses only the release folder and
    the weights."""

    module, _ = _load_app(monkeypatch)
    commit = "e" * 40
    paths = _build_state(
        tmp_path,
        commit,
        "t",
        {"certify": {"status": "running", "started_at": "2026-12-25T01:00:00Z"}},
    )
    releases = paths.release_dir.parent
    (releases / ".assemble-0123456789abcdef").mkdir(parents=True)
    (releases / f"{paths.release_dir.name}.superseded-20261225T000000Z").mkdir()
    (paths.cut / "assemble_summary.json").write_text("{}")
    text = _how_to_go_on(module)(tmp_path, commit, "t")
    (launch_line,) = [line for line in text.splitlines() if "modal run" in line]
    assert launch_line.strip() == (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --commit {commit} --label t --run"
    )


@pytest.mark.parametrize("assembled", [False, True])
def test_the_way_to_go_on_says_to_launch_in_the_same_environment(
    monkeypatch, tmp_path, assembled
):
    """In another environment the launch would find another volume, and start
    the build from the beginning."""

    module, _ = _load_app(monkeypatch)
    commit = "a" * 40
    paths = _build_state(
        tmp_path,
        commit,
        "t",
        {"certify": {"status": "running", "started_at": "2026-12-25T01:00:00Z"}},
    )
    if assembled:
        paths.release_dir.mkdir(parents=True)
    text = _how_to_go_on(module)(tmp_path, commit, "t")
    # Modal refuses an --env after the file name.
    advice = (
        "If you launched with --env, add the same --env to the launch below, "
        "before the file name"
    )
    assert advice in text
    assert text.index(advice) < text.index(_the_launch_line(text))


def test_a_step_marked_running_before_this_container_started_is_not_the_unfinished_one(
    monkeypatch, tmp_path
):
    """A reference left marked running by an earlier launch, whose next launch
    finished it without marking it done, must not bring --re-resolve-reference,
    which would set the finished reference aside."""

    module, _ = _load_app(monkeypatch)
    commit = "f" * 40
    _build_state(
        tmp_path,
        commit,
        "t",
        {"reference": {"status": "running", "started_at": "2026-12-24T01:00:00Z"}},
    )
    how_to_go_on = _how_to_go_on(module)
    assert "container_started_at" in inspect.signature(how_to_go_on).parameters
    text = how_to_go_on(
        tmp_path,
        commit,
        "t",
        container_started_at="2026-12-25T00:00:00Z",
    )
    assert "--re-resolve-reference" not in text
    assert "modal run --detach tools/" in text


@pytest.mark.parametrize(
    ("step", "option"),
    [
        ("reference", "--re-resolve-reference"),
        ("spine", "--retry-spine"),
        ("national", "--retry-national"),
    ],
)
def test_a_stop_before_the_build_reaches_an_unfinished_step_keeps_the_option_it_was_given(
    monkeypatch, tmp_path, step, option
):
    """A launch given ``option`` for a step an earlier launch left unfinished,
    and stopped before it reached that step, passes the option on: without it
    the next launch is refused at that step."""

    module, _ = _load_app(monkeypatch)
    commit = "1" * 40
    _build_state(
        tmp_path,
        commit,
        "t",
        {step: {"status": "running", "started_at": "2026-12-24T01:00:00Z"}},
    )
    text = _how_to_go_on_with_given_options(module)(
        tmp_path,
        commit,
        "t",
        container_started_at="2026-12-25T00:00:00Z",
        given_options=(option,),
    )
    launch_line = _the_launch_line(text)
    assert shlex.split(launch_line)[-1] == option


def test_an_option_given_for_a_step_that_is_not_unfinished_is_not_passed_on(
    monkeypatch, tmp_path
):
    module, _ = _load_app(monkeypatch)
    commit = "2" * 40
    _build_state(
        tmp_path,
        commit,
        "t",
        {
            "spine": {"status": "done", "started_at": "2026-12-24T01:00:00Z"},
            "national": {"status": "running", "started_at": "2026-12-25T02:00:00Z"},
        },
    )
    text = _how_to_go_on_with_given_options(module)(
        tmp_path,
        commit,
        "t",
        container_started_at="2026-12-25T00:00:00Z",
        given_options=("--retry-spine",),
    )
    launch_line = _the_launch_line(text)
    assert shlex.split(launch_line)[-1] == "--retry-national"
    assert "--retry-spine" not in launch_line


def test_the_container_tells_how_to_go_on_its_start_and_its_options(
    monkeypatch, tmp_path
):
    module, _ = _load_app(monkeypatch)
    _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    monkeypatch.setattr(module, "_check_volume", lambda python: None, raising=False)
    monkeypatch.setattr(
        module, "_run_build", lambda argv, env, deadline: None, raising=False
    )
    told = {}

    def record_how_to_go_on(*args, **kwargs):
        told.update(kwargs)
        return "how to go on"

    monkeypatch.setattr(module, "how_to_go_on", record_how_to_go_on, raising=False)
    assert module.cut("a" * 40, "t", [], ["--retry-national"]) == 75
    assert list(told.get("given_options", ())) == ["--retry-national"]
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", told["container_started_at"]
    )


def test_the_container_records_its_start_as_the_build_records_its_steps(
    monkeypatch,
):
    """Step times and the container's start are compared as text, so both
    must be in the format ``Runner.record`` writes."""

    from datetime import datetime

    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    recorded = run_uk_cut._now()
    parsed = datetime.strptime(recorded, module.STATE_TIME_FORMAT)
    assert parsed.strftime(module.STATE_TIME_FORMAT) == recorded


@pytest.mark.parametrize(
    ("step", "refusing_function"),
    [
        ("reference", "run_reference"),
        ("spine", "run_spine"),
        ("national-dry-run", "run_national"),
        ("national", "run_national"),
    ],
)
def test_each_restart_option_is_the_one_the_builds_refusal_names(
    monkeypatch, step, refusing_function
):
    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    assert set(module.RESTART_OPTIONS) == {
        "reference",
        "spine",
        "national-dry-run",
        "national",
    }
    # The refusal that names the option is in the step's own function.
    source = inspect.getsource(getattr(run_uk_cut, refusing_function))
    assert module.RESTART_OPTIONS[step] in source


# --------------------------------------------------------------------------- #
# Launching                                                                     #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("parameter", "option"),
    [
        ("retry_spine", "--retry-spine"),
        ("retry_national", "--retry-national"),
        ("re_resolve_reference", "--re-resolve-reference"),
    ],
)
def test_the_launch_passes_each_option_on_to_the_build(monkeypatch, parameter, option):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, _ = _load_app(monkeypatch)
    assert parameter in inspect.signature(module.main).parameters
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    launched = []
    monkeypatch.setattr(
        module.cut,
        "remote",
        lambda *arguments: launched.append(arguments) or 0,
        raising=False,
    )
    with pytest.raises(SystemExit) as ended:
        module.main("a" * 40, "t", run=True, **{parameter: True})
    assert ended.value.code == 0
    assert launched == [("a" * 40, "t", [], [option])]


def _container_price(us_plan, hours=1.0):
    """List price of the container for ``hours``, from the US runner's rates."""

    per_second = (
        CONTAINER_CORES * us_plan.CPU_USD_PER_CORE_SECOND
        + CONTAINER_MEMORY_MIB / 1024 * us_plan.MEMORY_USD_PER_GIB_SECOND
    )
    return per_second * 3600 * hours * us_plan.NONPREEMPTIBLE_PRICE_MULTIPLIER


def test_the_plan_names_the_size_and_the_price(monkeypatch, capsys):
    us_plan = _load_us_plan(monkeypatch)
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    module.plan("a" * 40, "t")
    printed = capsys.readouterr().out
    extra_gib_hour = (
        us_plan.MEMORY_USD_PER_GIB_SECOND
        * 3600
        * us_plan.NONPREEMPTIBLE_PRICE_MULTIPLIER
    )
    for words in (
        "8 cores",
        "96 GiB",
        "24 hours",
        f"${_container_price(us_plan):.2f} an hour",
        f"at most ${_container_price(us_plan, hours=24):.2f}",
        f"${extra_gib_hour:.3f}",
    ):
        assert words in printed


def test_the_plan_prints_the_paid_launch(monkeypatch, capsys):
    _load_app(monkeypatch)  # leaves the stub modal in place
    real_run = subprocess.run
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: (
            subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            if argv[:1] == ["git"]
            else real_run(argv, **kwargs)
        ),
    )
    monkeypatch.setattr(
        sys, "argv", ["modal_uk_cut.py", "--commit", "a" * 40, "--label", "t"]
    )
    runpy.run_path(str(ROOT / "tools" / "modal_uk_cut.py"), run_name="__main__")
    assert (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py"
    ) in capsys.readouterr().out


CHRONICLE = "modal_rebuild_uk_chronicle_artifact.py"


def test_the_chronicle_rebuild_sends_no_token_without_the_opt_in(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.delenv("MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD", raising=False)
    module, stub = _load_app(monkeypatch, CHRONICLE)
    stub.Secret.from_dict.assert_not_called()
    assert module.rebuild.modal_options["secrets"] == []
    with pytest.raises(SystemExit, match="paid rebuild"):
        module.main()
    with pytest.raises(SystemExit, match="MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD"):
        module.main(build=True, upload=True)


def test_an_opted_in_chronicle_upload_attaches_the_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD", "1")
    module, stub = _load_app(monkeypatch, CHRONICLE)
    stub.Secret.from_dict.assert_called_once_with({"HF_TOKEN": "hf-test"})
    with pytest.raises(SystemExit, match="already sent to Modal"):
        module.main()


def test_chronicle_planning_contacts_no_modal_service(monkeypatch, capsys):
    module, stub = _load_app(monkeypatch, CHRONICLE)
    stub.reset_mock()
    summary = module.plan()
    assert summary["chronicle_commit"] == module.PIN["source_commit"]
    assert stub.mock_calls == []


def test_checks_reach_the_driver_and_publish_is_refused(monkeypatch, tmp_path):
    """The build gets the launch's ``--checks`` and always
    ``--require-collector-record``: a container's event queue file goes with
    the container, so a current build the collector has no record of must
    stop the run. ``--publish`` is refused by name, since every finished
    build uploads."""

    monkeypatch.setenv("HF_TOKEN", "hf-test")
    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    assert module.cut("a" * 40, "t", ["promotion=skip"], ["--retry-national"]) == 0
    argv = container.recorded_build()["argv"]
    assert argv[argv.index("--checks") + 1 :][:1] == ["promotion=skip"]
    assert "--require-collector-record" in argv
    assert "--publish" not in argv
    assert argv[-1] == "--retry-national"

    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    _launch_in(monkeypatch, None)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    launched = []
    monkeypatch.setattr(
        module.cut,
        "remote",
        lambda *arguments: launched.append(arguments) or 0,
        raising=False,
    )
    with pytest.raises(SystemExit) as ended:
        module.main("a" * 40, "t", run=True, checks="build=enforce promotion=report")
    assert ended.value.code == 0
    assert launched == [("a" * 40, "t", ["build=enforce", "promotion=report"], [])]
    with pytest.raises(SystemExit) as refused:
        module.main("a" * 40, "t", run=True, publish=True)
    assert "--publish" in str(refused.value.code)
    assert "uploads" in str(refused.value.code)
    assert len(launched) == 1
    assert "--publish" not in module.launch_command("a" * 40, "t")
    assert module.launch_command("a" * 40, "t", checks=["promotion=skip"]).endswith(
        "--run --checks promotion=skip"
    )
