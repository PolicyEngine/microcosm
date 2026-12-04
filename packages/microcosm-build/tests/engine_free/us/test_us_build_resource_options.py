"""The US build commands take ``--memory-budget`` and ``--max-cores``.

The release, base, ACS staging and ACS local-release commands copy both
options into ``MICROCOSM_MEMORY_BUDGET`` and ``MICROCOSM_MAX_CORES`` before
numpy loads (``test_us_build_tool_thread_defaults.py`` holds that part). Their
parsers also declare them, for ``--help`` and so that ``argparse`` accepts
them, and each command checks, right after parsing, that what ``argparse``
read reached the variables, then prints the resource budget (tracker task
1.8 · 1). Each command's work is replaced here: the check comes first.
"""

from __future__ import annotations

import functools
import importlib.util
from argparse import Namespace
from pathlib import Path
from types import ModuleType

import pytest

from test_support.paths import paths_for

_TOOLS = paths_for("microcosm-build").repository / "tools"
MAX_CORES = "MICROCOSM_MAX_CORES"
BUDGET = "MICROCOSM_MEMORY_BUDGET"


@functools.cache
def _tool(file_name: str) -> ModuleType:
    specification = importlib.util.spec_from_file_location(
        "resource_options_" + Path(file_name).stem, _TOOLS / file_name
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _release():
    module = _tool("build_us_fiscal_refresh_release.py")
    return module, module._main


def _base():
    module = _tool("build_us_puf_support_base.py")
    return module, module.main


def _acs_staging():
    module = _tool("build_us_acs_multispine_base.py")._legacy
    return module, module.main


def _acs_local_release():
    module = _tool("build_us_acs_local_release.py")
    return module, module.main


COMMANDS = {
    "release": _release,
    "base": _base,
    "acs_staging": _acs_staging,
    "acs_local_release": _acs_local_release,
}


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_lists_both_options_in_its_help(command, capsys) -> None:
    module, _main = COMMANDS[command]()
    with pytest.raises(SystemExit) as exited:
        module._parse_args(["--help"])
    assert exited.value.code == 0
    help_text = capsys.readouterr().out
    assert "--memory-budget" in help_text
    assert "--max-cores" in help_text


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_refuses_an_option_that_never_reached_its_variable(
    command, monkeypatch
) -> None:
    """``argparse`` takes ``--max-core 4`` for ``--max-cores``; the copy into
    the variable before numpy loaded did not, so the command stops before any
    work rather than run with a cap some libraries never saw."""

    module, main = COMMANDS[command]()
    monkeypatch.delenv(MAX_CORES, raising=False)
    monkeypatch.delenv(BUDGET, raising=False)
    monkeypatch.setattr(
        module, "_parse_args", lambda argv=None: Namespace(max_cores="4")
    )
    with pytest.raises(SystemExit, match="--max-cores"):
        main([])


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_refuses_a_budget_this_machine_cannot_give(
    command, monkeypatch
) -> None:
    module, main = COMMANDS[command]()
    monkeypatch.delenv(MAX_CORES, raising=False)
    monkeypatch.setenv(BUDGET, "100000GiB")
    monkeypatch.setattr(module, "_parse_args", lambda argv=None: Namespace())
    with pytest.raises(SystemExit, match="above"):
        main([])
