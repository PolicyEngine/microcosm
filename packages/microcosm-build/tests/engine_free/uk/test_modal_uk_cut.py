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
from datetime import UTC, datetime, timedelta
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


def _launch(module, *arguments, **options):
    """``main`` as ``modal run`` calls it, with ``--build`` among ``options``."""

    assert "build" in inspect.signature(module.main).parameters, (
        "the launch names no build"
    )
    return module.main(*arguments, **options)


def _plan(module, *arguments, **options):
    """``plan``, with ``build`` among ``options``."""

    assert "build" in inspect.signature(module.plan).parameters, (
        "the plan names no build"
    )
    return module.plan(*arguments, **options)


def _ended(result):
    """What a build's Modal function returned: its exit code and the text it
    printed for the operator, ``None`` when it printed none."""

    assert isinstance(result, tuple) and len(result) == 2, (
        f"the function returned {result!r}, not its exit code and its text"
    )
    return result


def _replace_remote(monkeypatch, function, launched, ended=(0, None)):
    """``function.remote`` records its arguments in ``launched`` and returns
    ``ended``, the exit code and the text, as the container would."""

    monkeypatch.setattr(
        function,
        "remote",
        lambda *arguments: launched.append(arguments) or ended,
        raising=False,
    )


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
    assert _plan(module, "a" * 40, "t", build="national") == []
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
        _launch(module, "a" * 40, "t", build="national", run=True)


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
    assert _plan(module, "a" * 40, "t", build="national") == ["HF_TOKEN"]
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
    _plan(module, "a" * 40, "t", build="national")
    assert f"emitter microcosm-emitter>={_launching_minimum()}" in (
        capsys.readouterr().out
    )


def test_the_plan_refuses_a_commit_that_needs_a_newer_emitter(monkeypatch):
    """Preflight in the paid container would refuse the image's emitter."""

    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(module.subprocess, "run", _git_answering(module, "99.0.0"))
    with pytest.raises(SystemExit, match=r"99\.0\.0.*checkout at or after"):
        _plan(module, "a" * 40, "t", build="national")


def test_the_plan_refuses_a_commit_whose_tree_it_cannot_read(monkeypatch):
    """git answers a missing commit and a missing path alike (exit 128)."""

    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        _git_answering(module, _launching_minimum(), commit_readable=False),
    )
    with pytest.raises(SystemExit, match="aaaaaaaaa"):
        _plan(module, "a" * 40, "t", build="national")


def test_the_plan_refuses_a_commit_whose_minimum_it_cannot_read(monkeypatch):
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(module.subprocess, "run", _git_answering(module, "0.17"))
    with pytest.raises(SystemExit, match="aaaaaaaaa"):
        _plan(module, "a" * 40, "t", build="national")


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
    _plan(module, "a" * 40, "t", build="national")


def test_an_opted_in_run_without_run_says_the_credentials_were_sent(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, _ = _load_app(monkeypatch)
    with pytest.raises(SystemExit, match="already sent to Modal"):
        _launch(module, "a" * 40, "t", build="national")


def test_missing_credentials_are_asked_for_one_command(monkeypatch):
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    with pytest.raises(SystemExit, match="to this command") as refusal:
        _launch(module, "a" * 40, "t", build="national", run=True)
    assert "export " not in str(refusal.value).replace("exported", "")


def test_the_container_syncs_without_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    assert _ended(module.cut("a" * 40, "t", []))[0] == 0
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
    _replace_remote(monkeypatch, module.cut, launched)
    with pytest.raises(SystemExit) as ended:
        _launch(module, "a" * 40, "t", build="national", run=True)
    assert ended.value.code == 0
    assert launched == [("a" * 40, "t", [])]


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
#: The local-area build's container: the same 8 cores and 128 GiB, its peak of
#: 87.1 GiB on a Mac (19 December 2026) and up to 24 GB more, the most a US
#: step needed above its Mac figure on Modal (2026-12-24 design of task 4.2 · 8).
LOCAL_CONTAINER_MEMORY_MIB = 128 * 1024


def _builds(module):
    """The command's table of builds, by the name ``--build`` takes."""

    builds = getattr(module, "BUILDS", None)
    assert builds is not None, "the command has no table of builds"
    return builds


def _local_function(module):
    """The Modal function that runs the local-area build."""

    function = getattr(module, "cut_local", None)
    assert function is not None, "the command has no function for the local build"
    return function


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
    assert _ended(module.cut("a" * 40, "t", []))[0] == 0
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
# The two builds: national and local-area                                       #
# --------------------------------------------------------------------------- #


def test_the_size_table_gives_each_build_its_command_and_container(monkeypatch):
    module, _ = _load_app(monkeypatch)
    builds = _builds(module)
    assert set(builds) == {"national", "local"}
    assert {name: build.command for name, build in builds.items()} == {
        "national": "all",
        "local": "local",
    }
    assert (builds["national"].cores, builds["national"].memory_mib) == (
        CONTAINER_CORES,
        CONTAINER_MEMORY_MIB,
    )
    assert (builds["local"].cores, builds["local"].memory_mib) == (
        CONTAINER_CORES,
        LOCAL_CONTAINER_MEMORY_MIB,
    )


def test_the_local_area_build_runs_in_a_container_of_128_gib(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, stub = _load_app(monkeypatch)
    options = _local_function(module).modal_options
    assert options["cpu"] == (CONTAINER_CORES, CONTAINER_CORES)
    assert options["memory"] == LOCAL_CONTAINER_MEMORY_MIB
    assert options["timeout"] == 24 * 3600
    assert options.get("nonpreemptible") is True
    # The same volume, image and credential as the national build's: one
    # secret, made once.
    national = module.cut.modal_options
    for option in ("volumes", "image"):
        assert options[option] == national[option]
    assert options["secrets"] is national["secrets"]
    assert options["secrets"] == [stub.Secret.from_dict.return_value]
    stub.Secret.from_dict.assert_called_once_with({"HF_TOKEN": "hf-test"})


def test_both_builds_functions_take_the_same_arguments(monkeypatch):
    """Neither takes --publish: every finished build is uploaded, and
    tools/run_uk_cut.py refuses it (Project 18's 3.1 · 6)."""

    module, _ = _load_app(monkeypatch)
    for function in (module.cut, _local_function(module)):
        assert list(inspect.signature(function).parameters) == [
            "commit",
            "label",
            "extra",
        ]


def test_the_local_area_build_plans_with_its_own_containers_size(monkeypatch, tmp_path):
    from microcosm.build import host_resources

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    assert _ended(_local_function(module)("a" * 40, "t", [])) == (0, None)
    environment = container.recorded_build()["env"]
    assert host_resources.usable_cores(environ=environment) == CONTAINER_CORES
    assert host_resources.total_memory_bytes(environ=environment) == (
        LOCAL_CONTAINER_MEMORY_MIB * 2**20
    )


@pytest.mark.parametrize(
    ("build", "command"), [("national", "all"), ("local", "local")]
)
def test_each_build_starts_its_own_command(monkeypatch, tmp_path, build, command):
    """Both pass the option that stops a run whose build became current
    before the collector accepted its record, since the emitter's queue of
    unsent events goes with the container (Project 18's 3.1 · 6)."""

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    if build == "national":
        ended = module.cut("a" * 40, "t", [])
    else:
        ended = _local_function(module)("a" * 40, "t", [])
    assert _ended(ended) == (0, None)
    assert container.recorded_build()["argv"] == [
        command,
        "--label",
        "t",
        "--work-dir",
        str(container.work),
        "--min-free-gb",
        "0",
        "--require-collector-record",
    ]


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
    assert _ended(module.cut("a" * 40, "t", []))[0] == 74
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
        try:
            return proc_stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            # The process ended and was reaped after the checks above: Linux
            # removes its /proc entry, or refuses the read of one being removed.
            return False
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
    code, told = _ended(module.cut(commit, "t", ["--checks", "promotion=skip"]))
    assert code == 75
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
    launch = (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --build national --commit {commit} --label t "
        "--run --checks promotion=skip --retry-spine"
    )
    assert _the_launch_line(printed).strip() == launch
    # The launch's own machine prints the same text (main).
    assert _the_launch_line(told).strip() == launch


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
    assert _ended(module.cut("a" * 40, "t", []))[0] == 75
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
        module.cut("a" * 40, "t", [])
    assert "modal run --detach tools/" in capfd.readouterr().out


def test_a_volume_check_that_does_not_finish_starts_no_build(monkeypatch, tmp_path):
    """A mount that hangs would otherwise keep the paid container for 24 hours."""

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    monkeypatch.setattr(
        module, "VOLUME_CHECK_SCRIPT", "import time; time.sleep(20)", raising=False
    )
    monkeypatch.setattr(module, "VOLUME_CHECK_TIMEOUT_SECONDS", 1, raising=False)
    assert _ended(module.cut("a" * 40, "t", []))[0] == 74
    assert container.recorded_build() is None


def _how_to_go_on(module):
    how_to_go_on = getattr(module, "how_to_go_on", None)
    assert how_to_go_on is not None, "the command says nothing of how to go on"
    assert "build" in inspect.signature(how_to_go_on).parameters, (
        "how to go on is not told which build stopped"
    )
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
    text = _how_to_go_on(module)(tmp_path, commit, "t", build="national")
    launch = (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --build national --commit {commit} --label t --run"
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
    text = _how_to_go_on(module)(tmp_path, commit, "t", build="national")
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
    text = _how_to_go_on(module)(
        tmp_path,
        commit,
        "t",
        build="national",
        given_options=("--checks", "promotion=skip"),
    )
    listed = [str(path.relative_to(tmp_path)) for path in (paths.release_dir, weights)]
    for listed_path in listed:
        assert listed_path in text
    # Once they are moved, the same launch goes on, with no restart option.
    launch_line = _the_launch_line(text)
    assert text.index(launch_line) > max(text.index(entry) for entry in listed)
    assert launch_line.strip() == (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --build national --commit {commit} --label t --run "
        "--checks promotion=skip"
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
    text = _how_to_go_on(module)(tmp_path, commit, "t", build="national")
    (launch_line,) = [line for line in text.splitlines() if "modal run" in line]
    assert launch_line.strip() == (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --build national --commit {commit} --label t --run"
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
    text = _how_to_go_on(module)(tmp_path, commit, "t", build="national")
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
        build="national",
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
        build="national",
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
        build="national",
        container_started_at="2026-12-25T00:00:00Z",
        given_options=("--retry-spine",),
    )
    launch_line = _the_launch_line(text)
    assert shlex.split(launch_line)[-1] == "--retry-national"
    assert "--retry-spine" not in launch_line


@pytest.mark.parametrize(
    ("step", "option"),
    [
        ("dense-spine", "--retry-spine"),
        ("local-build-1", "--retry-local-build"),
        ("local-build-2", "--retry-local-build"),
        ("local-signoff-verify", None),
        ("verify", None),
        (None, None),
    ],
)
def test_a_local_area_build_stopped_at_the_time_limit_goes_on_with_its_steps_option(
    monkeypatch, tmp_path, step, option
):
    module, _ = _load_app(monkeypatch)
    commit = "b" * 40
    steps = {"ladder": {"status": "done"}}
    if step is not None:
        steps[step] = {"status": "running", "started_at": "2026-12-25T01:00:00Z"}
    _build_state(tmp_path, commit, "t", steps)
    text = _how_to_go_on(module)(tmp_path, commit, "t", build="local")
    launch = (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach "
        f"tools/modal_uk_cut.py --build local --commit {commit} --label t --run"
    )
    expected = launch if option is None else f"{launch} {option}"
    assert _the_launch_line(text).strip() == expected


def test_a_local_area_build_stopped_in_build_2_goes_on_in_build_1s_folder(
    monkeypatch, tmp_path
):
    """The launch after the review is at a later commit, and the build goes on
    in the folder build 1 ran in, named by build 1's commit."""

    module, _ = _load_app(monkeypatch)
    build_1_commit, review_commit = "a" * 40, "b" * 40
    _build_state(
        tmp_path,
        build_1_commit,
        "t",
        {
            "local-build-1": {"status": "done", "commit": build_1_commit},
            "local-signoff": {"failing": ["uk_local_target_fit"]},
            "local-build-2": {
                "status": "running",
                "started_at": "2026-12-26T01:00:00Z",
                "checkout_commit": review_commit,
            },
        },
    )
    monkeypatch.setattr(
        module,
        "_is_ancestor",
        lambda ancestor, descendant: (
            (ancestor, descendant) == (build_1_commit, review_commit)
        ),
        raising=False,
    )
    text = _how_to_go_on(module)(
        tmp_path,
        review_commit,
        "t",
        build="local",
        container_started_at="2026-12-26T00:00:00Z",
    )
    launch = shlex.split(_the_launch_line(text))
    assert launch[-1] == "--retry-local-build"
    assert launch[launch.index("--commit") + 1] == review_commit


def test_a_build_2_retried_at_another_commit_goes_on_in_build_1s_folder(
    monkeypatch, tmp_path
):
    """With --retry-local-build, the command continues a run whose build 2
    started at another commit (local_cut_paths's retry), so the text after
    the time limit reads that run's state."""

    module, _ = _load_app(monkeypatch)
    build_1_commit, earlier_review, review_commit = "a" * 40, "c" * 40, "b" * 40
    _build_state(
        tmp_path,
        build_1_commit,
        "t",
        {
            "local-build-1": {"status": "done", "commit": build_1_commit},
            "local-signoff": {"failing": ["uk_local_target_fit"]},
            "local-build-2": {
                "status": "running",
                "started_at": "2026-12-26T01:00:00Z",
                "checkout_commit": earlier_review,
            },
        },
    )
    monkeypatch.setattr(
        module, "_is_ancestor", lambda ancestor, descendant: True, raising=False
    )
    text = _how_to_go_on(module)(
        tmp_path,
        review_commit,
        "t",
        build="local",
        container_started_at="2026-12-26T00:00:00Z",
        given_options=["--retry-local-build"],
    )
    launch = shlex.split(_the_launch_line(text))
    assert launch[-1] == "--retry-local-build"
    assert "local-build-2" in text


def test_the_next_launch_keeps_the_checks_and_the_gate_review_date(
    monkeypatch, tmp_path
):
    """Without them the next launch would check build 2 on another date, or
    make a build current that this launch's checks would not."""

    module, _ = _load_app(monkeypatch)
    commit = "b" * 40
    _build_state(
        tmp_path,
        commit,
        "t",
        {"local-build-2": {"status": "running", "started_at": "2026-12-26T01:00:00Z"}},
    )
    text = _how_to_go_on_with_given_options(module)(
        tmp_path,
        commit,
        "t",
        build="local",
        container_started_at="2026-12-26T00:00:00Z",
        given_options=[
            "--gate-review-date",
            "2026-12-29",
            "--checks",
            "build=enforce",
            "promotion=skip",
            "--retry-local-build",
        ],
    )
    assert shlex.split(_the_launch_line(text))[-5:] == [
        "--gate-review-date",
        "2026-12-29",
        "--checks",
        "build=enforce promotion=skip",
        "--retry-local-build",
    ]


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
    assert _ended(module.cut("a" * 40, "t", ["--retry-national"]))[0] == 75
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


#: The steps whose unfinished attempt each build starts again only with an
#: option, and the function of ``tools/run_uk_cut.py`` that refuses without it.
#: The local-area build's two builds are Project 18's 3.1 · 7.
RESTART_REFUSALS = {
    "national": {
        "reference": "run_reference",
        "spine": "run_spine",
        "national-dry-run": "run_national",
        "national": "run_national",
    },
    "local": {
        "dense-spine": "run_dense_spine",
        "local-build-1": "run_local_build",
        "local-build-2": "run_local_build",
    },
}


@pytest.mark.parametrize(
    ("build", "step"),
    [(build, step) for build, steps in RESTART_REFUSALS.items() for step in steps],
)
def test_each_restart_option_is_the_one_the_builds_refusal_names(
    monkeypatch, build, step
):
    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    restart_options = _builds(module)[build].restart_options
    assert set(restart_options) == set(RESTART_REFUSALS[build])
    # The refusal that names the option is in the step's own function.
    source = inspect.getsource(getattr(run_uk_cut, RESTART_REFUSALS[build][step]))
    assert restart_options[step] in source


# --------------------------------------------------------------------------- #
# The local-area build's stop for a person's review                            #
# --------------------------------------------------------------------------- #

#: A local-area build that stops for a person's review, as ``run_uk_cut.py
#: local`` does after build 1 fails only checks a person may sign: it records
#: build 1 at the commit named in ``build-1-commit`` beside it, and the stop
#: for the review (the step ``local-signoff``, with the checks that failed), in
#: the state file of the run folder that commit names, and exits 6.
REVIEW_STOP_BUILD = """
import json, sys
from pathlib import Path

here = Path(sys.argv[0]).parent
work = Path(sys.argv[sys.argv.index("--work-dir") + 1])
label = sys.argv[sys.argv.index("--label") + 1]
commit = (here / "build-1-commit").read_text()
folder = work / "cuts" / f"{label}-{commit[:9]}"
(folder / "local-build-1").mkdir(parents=True, exist_ok=True)
(folder / "state.json").write_text(json.dumps({"steps": {
    "local-build-1": {"status": "done", "commit": commit},
    "local-signoff": {"failing": ["uk_local_target_fit"]},
}}))
print("stopped for the sign-off: run tools/draft_uk_dense_signoff.py")
raise SystemExit(6)
"""


def _review_stop_container(monkeypatch, tmp_path, module, build_1_commit):
    container = _container(monkeypatch, tmp_path, module, REVIEW_STOP_BUILD)
    (container.checkout / "tools" / "build-1-commit").write_text(build_1_commit)
    # Checked by its own tests.
    monkeypatch.setattr(module, "_check_volume", lambda python: None, raising=False)
    return container


def test_a_stop_for_the_review_says_how_to_bring_its_files_back_and_go_on(
    monkeypatch, tmp_path, capfd
):
    module, _ = _load_app(monkeypatch)
    commit = "a" * 40
    _review_stop_container(monkeypatch, tmp_path, module, commit)
    code, told = _ended(_local_function(module)(commit, "t", []))
    # The build's own code.
    assert code == 6
    assert module.volume.commit.called
    assert told is not None
    # In the container's log too.
    assert told.strip() in capfd.readouterr().out
    run = f"t-{commit[:9]}"
    lines = [line.strip() for line in told.splitlines()]
    copy_back = (
        f"modal volume get microcosm-uk-cuts cuts/{run}/local-build-1 "
        f"~/microcosm-uk-review/{run}"
    )
    put_review = (
        f"modal volume put microcosm-uk-cuts ~/microcosm-uk-review/{run}/local-signoff "
        f"cuts/{run}/local-signoff"
    )
    launch = (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py "
        "--build local --commit <sha> --label t --run --gate-review-date <YYYY-MM-DD>"
    )
    for command in (f"mkdir -p ~/microcosm-uk-review/{run}", copy_back, put_review):
        assert command in lines
    assert _the_launch_line(told).strip() == launch
    # In the order they are run.
    assert told.index(copy_back) < told.index(put_review) < told.index(launch)
    assert "may read the UK survey files" in told
    assert "add the same --env" in told
    # The second build runs at the sign-off's head, which the pull request's
    # merge commit keeps in main's history (the dense runbook's "The sign-off
    # PR"), not at that merge commit.
    assert "merge commit" in told
    assert "head commit" in told
    # Why the build stopped, and which checks failed, are in its own message.
    assert "modal app logs" in told
    # That message's drafter command names the container's folders.
    assert "use the one in step 2" in told
    # A second stop of the same first build finds its copy already there.
    assert "skip this step" in told
    # The delete names the earlier review's folder, and nothing else.
    assert told.count("modal volume rm") == 1
    assert f"modal volume rm -r microcosm-uk-cuts cuts/{run}/local-signoff)" in told


def test_the_review_stops_drafter_command_is_one_the_drafter_takes(
    monkeypatch, tmp_path
):
    """The printed drafter command, with its placeholders filled in, parses
    with tools/draft_uk_dense_signoff.py's own parser, and names the copied
    first build and the review's folder."""

    from tools import draft_uk_dense_signoff

    module, _ = _load_app(monkeypatch)
    commit = "a" * 40
    _review_stop_container(monkeypatch, tmp_path, module, commit)
    _, told = _ended(_local_function(module)(commit, "t", []))
    drafter = next(
        line for line in told.splitlines() if "draft_uk_dense_signoff.py" in line
    )
    for placeholder, value in (
        ("<login>", "a-reviewer"),
        ("<YYYY-MM-DD>", "2026-12-28"),
        ("<review date>", "2026-12-28"),
    ):
        drafter = drafter.replace(placeholder, value)
    assert not re.search(r"<[^<>]+>", drafter)
    words = shlex.split(drafter)
    arguments = words[words.index("tools/draft_uk_dense_signoff.py") + 1 :]
    parsed = draft_uk_dense_signoff.parse_args(arguments)
    review = Path(f"~/microcosm-uk-review/t-{commit[:9]}")
    assert parsed.run_dir == review / "local-build-1"
    assert parsed.out == review / "local-signoff"
    assert parsed.gate_clock == "2026-12-28"


def test_a_review_stop_in_a_retried_build_2_names_build_1s_folder(
    monkeypatch, tmp_path
):
    """With --retry-local-build, a run whose build 2 started at another commit
    is continued (local_cut_paths's retry), so a stop for the review names
    that run's folder."""

    module, _ = _load_app(monkeypatch)
    build_1_commit, earlier_review, review_commit = "a" * 40, "c" * 40, "b" * 40
    _build_state(
        tmp_path,
        build_1_commit,
        "t",
        {
            "local-build-1": {"status": "done", "commit": build_1_commit},
            "local-signoff": {"failing": ["uk_local_target_fit"]},
            "local-build-2": {"status": "failed", "checkout_commit": earlier_review},
        },
    )
    monkeypatch.setattr(
        module, "_is_ancestor", lambda ancestor, descendant: True, raising=False
    )
    told = module.after_review_stop(
        tmp_path, review_commit, "t", given_options=["--retry-local-build"]
    )
    assert f"cuts/t-{build_1_commit[:9]}/local-build-1" in told
    assert build_1_commit in told


def test_the_git_check_reads_which_commit_descends_from_which(monkeypatch, tmp_path):
    """_is_ancestor asks git in the container's clone; here, a clone of two
    commits."""

    module, _ = _load_app(monkeypatch)
    clone = tmp_path / "clone"
    clone.mkdir()

    def git(*arguments):
        return subprocess.run(
            ["git", "-C", str(clone), *arguments],
            check=True,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "GIT_AUTHOR_NAME": "test",
                "GIT_AUTHOR_EMAIL": "test@example.invalid",
                "GIT_COMMITTER_NAME": "test",
                "GIT_COMMITTER_EMAIL": "test@example.invalid",
            },
        ).stdout.strip()

    git("init", "--quiet")
    git("commit", "--quiet", "--allow-empty", "-m", "first")
    first = git("rev-parse", "HEAD")
    git("commit", "--quiet", "--allow-empty", "-m", "second")
    second = git("rev-parse", "HEAD")
    monkeypatch.setattr(module, "CHECKOUT", str(clone))
    assert module._is_ancestor(first, second) is True
    assert module._is_ancestor(first, first) is True
    assert module._is_ancestor(second, first) is False


def test_the_launch_after_the_review_keeps_the_checks(monkeypatch, tmp_path):
    module, _ = _load_app(monkeypatch)
    commit = "a" * 40
    _review_stop_container(monkeypatch, tmp_path, module, commit)
    _, told = _ended(
        _local_function(module)(commit, "t", ["--checks", "promotion=skip"])
    )
    launch = shlex.split(_the_launch_line(told))
    assert launch[launch.index("--checks") + 1] == "promotion=skip"


def test_a_stop_at_the_reviews_commit_names_build_1s_folder(monkeypatch, tmp_path):
    """A launch at a commit that descends from build 1's goes on in build 1's
    folder; if it stops for the review again, the commands name that folder."""

    module, _ = _load_app(monkeypatch)
    build_1_commit, review_commit = "a" * 40, "b" * 40
    _review_stop_container(monkeypatch, tmp_path, module, build_1_commit)
    monkeypatch.setattr(
        module,
        "_is_ancestor",
        lambda ancestor, descendant: (
            (ancestor, descendant) == (build_1_commit, review_commit)
        ),
        raising=False,
    )
    code, told = _ended(_local_function(module)(review_commit, "t", []))
    assert code == 6
    assert f"cuts/t-{build_1_commit[:9]}/local-build-1" in told
    assert f"t-{review_commit[:9]}" not in told
    # The sign-off's branch starts from build 1's commit.
    assert build_1_commit in told


def test_the_run_folder_is_the_labels_folder_whose_build_1_the_commit_descends_from(
    monkeypatch, tmp_path
):
    module, _ = _load_app(monkeypatch)
    run_folder = getattr(module, "run_folder", None)
    assert run_folder is not None, "the command does not look for the run folder"
    build_1_commit, later_commit, other_commit = "a" * 40, "b" * 40, "c" * 40
    # A label that begins with this one is another label.
    for label in ("t", "t-x"):
        folder = tmp_path / "cuts" / f"{label}-{build_1_commit[:9]}"
        folder.mkdir(parents=True)
        (folder / "state.json").write_text(
            json.dumps(_review_stop_state(build_1_commit))
        )

    def is_ancestor(ancestor, descendant):
        return ancestor == build_1_commit and descendant in {
            build_1_commit,
            later_commit,
        }

    builds = _builds(module)
    cuts = tmp_path / "cuts"
    assert (
        run_folder(
            builds["local"], tmp_path, later_commit, "t", is_ancestor=is_ancestor
        )
        == cuts / f"t-{build_1_commit[:9]}"
    )
    # A commit that does not descend from build 1's has a folder of its own.
    assert (
        run_folder(
            builds["local"], tmp_path, other_commit, "t", is_ancestor=is_ancestor
        )
        == cuts / f"t-{other_commit[:9]}"
    )
    # The national build's folder is always the launch's commit's.
    assert (
        run_folder(
            builds["national"], tmp_path, later_commit, "t", is_ancestor=is_ancestor
        )
        == cuts / f"t-{later_commit[:9]}"
    )


def _review_stop_state(build_1_commit, **steps):
    """A local-area run's state after its first build at ``build_1_commit``
    stopped for the review, with ``steps`` besides."""

    return {
        "steps": {
            "local-build-1": {"status": "done", "commit": build_1_commit},
            "local-signoff": {"failing": ["uk_local_target_fit"]},
            **steps,
        }
    }


#: Each case's run folder, and whether a launch at a later commit goes on in
#: it, without --retry-local-build and with it (local_cut_paths, 3.1 · 7).
RUN_FOLDER_CASES = [
    # The run 3.1 · 7's local_cut_paths goes on in.
    ("stopped for the review", True, True),
    ("its build 2 ran at this commit", True, True),
    # A run whose build 1 needed no review: a later commit starts its own.
    ("no review", False, False),
    # A build 2 that started at another commit and didn't finish: the
    # command refuses, or with --retry-local-build retries it at this commit.
    ("its build 2 ran at another commit", False, True),
    # A finished build 2: a later commit starts its own folder.
    ("its build 2 finished at another commit", False, False),
    # A folder of another commit's name.
    ("another commit's folder", False, False),
]


def _run_folder_case(work, case, build_1_commit, later_commit, other_commit):
    """A run folder of label ``t`` in ``work``, whose first build ran at
    ``build_1_commit``, as ``case`` names it; the folder."""

    state = _review_stop_state(build_1_commit)
    if case == "its build 2 ran at this commit":
        state["steps"]["local-build-2"] = {"checkout_commit": later_commit}
    elif case == "no review":
        del state["steps"]["local-signoff"]
    elif case == "its build 2 ran at another commit":
        state["steps"]["local-build-2"] = {
            "status": "running",
            "checkout_commit": other_commit,
        }
    elif case == "its build 2 finished at another commit":
        state["steps"]["local-build-2"] = {
            "status": "done",
            "checkout_commit": other_commit,
        }
    name = other_commit if case == "another commit's folder" else build_1_commit
    folder = work / "cuts" / f"t-{name[:9]}"
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps(state))
    return folder


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize(("case", "taken", "taken_on_retry"), RUN_FOLDER_CASES)
def test_a_run_folder_is_taken_only_where_the_local_command_goes_on(
    monkeypatch, tmp_path, case, taken, taken_on_retry, retry
):
    module, _ = _load_app(monkeypatch)
    build_1_commit, later_commit, other_commit = "a" * 40, "b" * 40, "c" * 40
    folder = _run_folder_case(
        tmp_path, case, build_1_commit, later_commit, other_commit
    )
    found = module.run_folder(
        _builds(module)["local"],
        tmp_path,
        later_commit,
        "t",
        is_ancestor=lambda ancestor, descendant: True,
        retry=retry,
    )
    goes_on = taken_on_retry if retry else taken
    assert found == (folder if goes_on else tmp_path / "cuts" / f"t-{later_commit[:9]}")


@pytest.mark.parametrize("code", [6, 75])
def test_the_launch_prints_what_the_container_told_and_ends_with_its_code(
    monkeypatch, capsys, code
):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    launched = []
    _replace_remote(
        monkeypatch,
        _local_function(module),
        launched,
        ended=(code, "how to go on, as the container printed it"),
    )
    with pytest.raises(SystemExit) as ended:
        _launch(module, "a" * 40, "t", build="local", run=True)
    assert ended.value.code == code
    assert "how to go on, as the container printed it" in capsys.readouterr().out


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
    _replace_remote(monkeypatch, module.cut, launched)
    with pytest.raises(SystemExit) as ended:
        _launch(module, "a" * 40, "t", build="national", run=True, **{parameter: True})
    assert ended.value.code == 0
    assert launched == [("a" * 40, "t", [option])]


def _launch_recording_both(monkeypatch, build, **options):
    """Launch ``build`` with ``options``: what each build's function was sent,
    and the launch's exit code, the refusal's text when it refused."""

    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    national, local = [], []
    _replace_remote(monkeypatch, module.cut, national)
    _replace_remote(monkeypatch, _local_function(module), local)
    with pytest.raises(SystemExit) as ended:
        _launch(module, "a" * 40, "t", build=build, run=True, **options)
    return national, local, ended.value.code


@pytest.mark.parametrize("build", ["national", "local"])
def test_the_launch_starts_the_build_it_names(monkeypatch, build):
    national, local, code = _launch_recording_both(monkeypatch, build)
    assert code == 0
    if build == "national":
        assert (national, local) == ([("a" * 40, "t", [])], [])
    else:
        assert (national, local) == ([], [("a" * 40, "t", [])])


def test_the_launch_and_the_plan_have_no_default_build(monkeypatch):
    """So nobody starts the wrong one."""

    module, _ = _load_app(monkeypatch)
    for function in (module.main, module.plan):
        parameter = inspect.signature(function).parameters.get("build")
        assert parameter is not None, f"{function.__name__} names no build"
        assert parameter.default is inspect.Parameter.empty


@pytest.mark.parametrize("build", ["", "all", "dense"])
def test_a_build_the_command_does_not_have_is_refused(monkeypatch, build):
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.setenv("MICROCOSM_UK_CUT_MODAL_RUN", "1")
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    launched = []
    _replace_remote(monkeypatch, module.cut, launched)
    with pytest.raises(SystemExit, match="national.*local"):
        _launch(module, "a" * 40, "t", build=build, run=True)
    assert launched == []


@pytest.mark.parametrize(
    ("options", "passed"),
    [
        ({"retry_spine": True}, ["--retry-spine"]),
        ({"retry_local_build": True}, ["--retry-local-build"]),
        ({"gate_review_date": "2026-12-29"}, ["--gate-review-date", "2026-12-29"]),
        ({"checks": "promotion=skip"}, ["--checks", "promotion=skip"]),
    ],
)
def test_the_local_launch_passes_its_options_on_to_the_build(
    monkeypatch, options, passed
):
    national, local, code = _launch_recording_both(monkeypatch, "local", **options)
    assert code == 0
    assert (national, local) == ([], [("a" * 40, "t", passed)])


def test_the_checks_reach_the_national_build_too(monkeypatch):
    national, local, code = _launch_recording_both(
        monkeypatch, "national", checks="build=enforce promotion=report"
    )
    assert code == 0
    assert national == [
        ("a" * 40, "t", ["--checks", "build=enforce", "promotion=report"])
    ]


@pytest.mark.parametrize(
    ("build", "options", "refused"),
    [
        ("national", {"retry_local_build": True}, "--retry-local-build"),
        ("national", {"gate_review_date": "2026-12-29"}, "--gate-review-date"),
        ("local", {"retry_national": True}, "--retry-national"),
        # run_uk_cut.py local refuses it (Project 18's 3.1 · 7).
        ("local", {"re_resolve_reference": True}, "--re-resolve-reference"),
    ],
)
def test_an_option_of_the_other_build_is_refused_before_anything_starts(
    monkeypatch, build, options, refused
):
    national, local, refusal = _launch_recording_both(monkeypatch, build, **options)
    assert (national, local) == ([], [])
    assert isinstance(refusal, str) and refused in refusal


@pytest.mark.parametrize("build", ["national", "local"])
def test_publish_is_refused_before_anything_starts(monkeypatch, build):
    """Every finished build is uploaded, and tools/run_uk_cut.py refuses
    --publish (Project 18's 3.1 · 6), so a launch with it would stop in the
    paid container."""

    national, local, refusal = _launch_recording_both(monkeypatch, build, publish=True)
    assert (national, local) == ([], [])
    assert isinstance(refusal, str) and "--publish is refused" in refusal


@pytest.mark.parametrize("date", ["29/12/2026", "2026-13-01", "tomorrow"])
def test_a_gate_review_date_that_is_not_a_date_is_refused(monkeypatch, date):
    national, local, refusal = _launch_recording_both(
        monkeypatch, "local", gate_review_date=date
    )
    assert (national, local) == ([], [])
    assert isinstance(refusal, str) and "YYYY-MM-DD" in refusal


def test_a_gate_review_date_later_than_today_is_refused(monkeypatch):
    """The build refuses a --gate-review-date later than the container's
    date, which is UTC, so the launch does before anything starts."""

    tomorrow = (datetime.now(UTC).date() + timedelta(days=1)).isoformat()
    national, local, refusal = _launch_recording_both(
        monkeypatch, "local", gate_review_date=tomorrow
    )
    assert (national, local) == ([], [])
    assert isinstance(refusal, str) and "later than today" in refusal


def test_todays_gate_review_date_is_taken(monkeypatch):
    today = datetime.now(UTC).date().isoformat()
    national, local, code = _launch_recording_both(
        monkeypatch, "local", gate_review_date=today
    )
    assert code == 0
    assert (national, local) == ([], [("a" * 40, "t", ["--gate-review-date", today])])


def _container_price(us_plan, hours=1.0, memory_mib=CONTAINER_MEMORY_MIB):
    """List price of a container of 8 cores and ``memory_mib`` for ``hours``,
    from the US runner's rates."""

    per_second = (
        CONTAINER_CORES * us_plan.CPU_USD_PER_CORE_SECOND
        + memory_mib / 1024 * us_plan.MEMORY_USD_PER_GIB_SECOND
    )
    return per_second * 3600 * hours * us_plan.NONPREEMPTIBLE_PRICE_MULTIPLIER


@pytest.mark.parametrize(
    ("build", "memory_mib", "hourly"),
    [
        ("national", CONTAINER_MEMORY_MIB, "$3.43 an hour"),
        ("local", LOCAL_CONTAINER_MEMORY_MIB, "$4.20 an hour"),
    ],
)
def test_the_plan_names_the_size_and_the_price(
    monkeypatch, capsys, build, memory_mib, hourly
):
    us_plan = _load_us_plan(monkeypatch)
    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(
        module.subprocess, "run", _git_answering(module, _launching_minimum())
    )
    _plan(module, "a" * 40, "t", build=build)
    printed = capsys.readouterr().out
    extra_gib_hour = (
        us_plan.MEMORY_USD_PER_GIB_SECOND
        * 3600
        * us_plan.NONPREEMPTIBLE_PRICE_MULTIPLIER
    )
    one_day = _container_price(us_plan, hours=24, memory_mib=memory_mib)
    for words in (
        f"tools/run_uk_cut.py {_builds(module)[build].command}",
        "8 cores",
        f"{memory_mib // 1024} GiB",
        "24 hours",
        hourly,
        f"${_container_price(us_plan, memory_mib=memory_mib):.2f} an hour",
        f"at most ${one_day:.2f}",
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
        sys,
        "argv",
        ["modal_uk_cut.py", "--build", "local", "--commit", "a" * 40, "--label", "t"],
    )
    runpy.run_path(str(ROOT / "tools" / "modal_uk_cut.py"), run_name="__main__")
    assert (
        "MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py "
        f"--build local --commit {'a' * 40} --label t --run"
    ) in capsys.readouterr().out


def _plan_as_command(monkeypatch, *arguments):
    """``python tools/modal_uk_cut.py <arguments>``, with git answering."""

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
    monkeypatch.setattr(sys, "argv", ["modal_uk_cut.py", *arguments])
    runpy.run_path(str(ROOT / "tools" / "modal_uk_cut.py"), run_name="__main__")


def test_the_plan_refuses_publish(monkeypatch, capsys):
    with pytest.raises(SystemExit) as ended:
        _plan_as_command(
            monkeypatch,
            "--build",
            "national",
            "--commit",
            "a" * 40,
            "--label",
            "t",
            "--publish",
        )
    assert ended.value.code == 2
    assert "--publish is refused" in capsys.readouterr().err


def test_the_plan_prints_the_paid_launch_with_its_checks(monkeypatch, capsys):
    _plan_as_command(
        monkeypatch,
        "--build",
        "national",
        "--commit",
        "a" * 40,
        "--label",
        "t",
        "--checks",
        "build=enforce promotion=skip",
    )
    launch = [
        line for line in capsys.readouterr().out.splitlines() if "modal run" in line
    ]
    assert len(launch) == 1
    assert shlex.split(launch[0])[-2:] == ["--checks", "build=enforce promotion=skip"]


def test_the_plan_without_a_build_is_refused(monkeypatch, capsys):
    """So nobody starts the wrong one."""

    module, _ = _load_app(monkeypatch)
    monkeypatch.setattr(subprocess, "run", _git_answering(module, _launching_minimum()))
    monkeypatch.setattr(
        sys, "argv", ["modal_uk_cut.py", "--commit", "a" * 40, "--label", "t"]
    )
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(ROOT / "tools" / "modal_uk_cut.py"), run_name="__main__")
    assert ended.value.code == 2
    assert "--build" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# What tools/run_uk_cut.py takes and does                                      #
# --------------------------------------------------------------------------- #
# These read the command's own code. The local-area command is Project 18's
# 3.1 · 7, and --require-collector-record and --checks are its 3.1 · 6.


@pytest.mark.parametrize(
    ("build", "extra"),
    [
        (
            "national",
            [
                "--retry-spine",
                "--retry-national",
                "--re-resolve-reference",
                "--checks",
                "promotion=skip",
            ],
        ),
        (
            "local",
            [
                "--retry-spine",
                "--retry-local-build",
                "--gate-review-date",
                "2026-12-29",
                "--checks",
                "promotion=skip",
            ],
        ),
    ],
)
def test_every_option_a_build_gets_is_one_its_command_takes(
    monkeypatch, tmp_path, build, extra
):
    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    if build == "national":
        _ended(module.cut("a" * 40, "t", extra))
    else:
        _ended(_local_function(module)("a" * 40, "t", extra))
    parsed = run_uk_cut._parse(container.recorded_build()["argv"])
    assert parsed.command == _builds(module)[build].command
    assert parsed.require_collector_record is True


def test_the_national_command_refuses_publish_as_the_launch_does(capsys):
    """The launch refuses --publish because, from Project 18's 3.1 · 6 on,
    run_uk_cut.py uploads every finished build itself. Without that, a
    national build launched here would end without uploading."""

    from tools import run_uk_cut

    with pytest.raises(SystemExit) as refused:
        run_uk_cut._parse(["all", "--label", "t", "--publish"])
    assert refused.value.code == 2
    assert "--publish is refused" in capsys.readouterr().err


def test_the_review_stop_is_the_local_commands_own_exit_code(monkeypatch):
    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    assert module.REVIEW_STOP_EXIT_CODE == getattr(
        run_uk_cut, "SIGNOFF_EXIT_CODE", None
    )


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("case", [case for case, _, _ in RUN_FOLDER_CASES])
def test_the_local_commands_run_folder_is_this_modules_in_each_case(
    monkeypatch, tmp_path, case, retry
):
    """run_folder repeats local_cut_paths's rule, so each case of its own
    test is checked against the command too."""

    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    build_1_commit, later_commit, other_commit = "a" * 40, "b" * 40, "c" * 40
    _run_folder_case(tmp_path, case, build_1_commit, later_commit, other_commit)

    def is_ancestor(ancestor, descendant):
        return True

    found = module.run_folder(
        _builds(module)["local"],
        tmp_path,
        later_commit,
        "t",
        is_ancestor=is_ancestor,
        retry=retry,
    )
    try:
        expected = run_uk_cut.local_cut_paths(
            tmp_path, "t", later_commit, is_ancestor=is_ancestor, retry=retry
        ).cut
    except run_uk_cut.CutError:
        # The command refuses before it builds, so the container prints no
        # text that names a run folder; run_folder gives the commit's own.
        expected = tmp_path / "cuts" / f"t-{later_commit[:9]}"
    assert found == expected


def test_the_run_folder_and_the_review_files_are_where_the_local_command_keeps_them(
    monkeypatch, tmp_path
):
    from tools import run_uk_cut

    module, _ = _load_app(monkeypatch)
    build_1_commit, later_commit, other_commit = "a" * 40, "b" * 40, "c" * 40
    paths = run_uk_cut.CutPaths(tmp_path, "t", build_1_commit)
    paths.cut.mkdir(parents=True)
    paths.state.write_text(json.dumps(_review_stop_state(build_1_commit)))

    def is_ancestor(ancestor, descendant):
        return (ancestor, descendant) in {
            (build_1_commit, build_1_commit),
            (build_1_commit, later_commit),
        }

    for commit in (build_1_commit, later_commit, other_commit):
        assert (
            module.run_folder(
                _builds(module)["local"], tmp_path, commit, "t", is_ancestor=is_ancestor
            )
            == run_uk_cut.local_cut_paths(
                tmp_path, "t", commit, is_ancestor=is_ancestor
            ).cut
        )
    assert paths.local_build(1) == paths.cut / module.BUILD_1_FOLDER
    assert paths.local_signoff == paths.cut / module.REVIEW_FOLDER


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
    stop the run. ``--publish`` is refused by name, before the launch checks
    anything else, since every finished build uploads. The launch passing
    ``--checks`` on, and refusing ``--publish`` for each build, are
    ``test_the_checks_reach_the_national_build_too`` and
    ``test_publish_is_refused_before_anything_starts``."""

    monkeypatch.setenv("HF_TOKEN", "hf-test")
    module, _ = _load_app(monkeypatch)
    container = _container(monkeypatch, tmp_path, module, RECORDING_BUILD)
    code, _ = _ended(
        module.cut("a" * 40, "t", ["--checks", "promotion=skip", "--retry-national"])
    )
    assert code == 0
    argv = container.recorded_build()["argv"]
    assert argv[argv.index("--checks") + 1 :][:1] == ["promotion=skip"]
    assert "--require-collector-record" in argv
    assert "--publish" not in argv
    assert argv[-1] == "--retry-national"

    # Without --run or the opt-in, the refusal still names --publish.
    with pytest.raises(SystemExit) as refused:
        _launch(module, "a" * 40, "t", build="national", publish=True)
    assert "--publish is refused" in str(refused.value.code)
    assert "--publish" not in module.launch_command("a" * 40, "t", build="national")
    assert module.launch_command(
        "a" * 40, "t", build="national", options=["--checks", "promotion=skip"]
    ).endswith("--run --checks promotion=skip")
