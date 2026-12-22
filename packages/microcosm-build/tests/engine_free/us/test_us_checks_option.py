"""Each US build tool's ``--checks`` option (2.1 · 4).

``--checks`` is the one option that relaxes a US build's checks. It sets the
mode of the tool's check run (``microcosm.build.check_run``): ``enforce``, the
default, stops at the first stage that blocks, as every tool did before the
option; ``report`` records every stage and goes on, and the tool ends as it
ends today when everything is written; ``skip`` runs no entry and records the
part finished with no stages. The pool takes ``enforce`` and ``report`` only,
because its manifest records readiness from its checks' verdicts.

Each tool's case below drives the tool's own check-run fixture with one
failing ``release_blocking`` entry in each mode, and checks the exit code and
the files the tool writes. A case at ``enforce`` checks the result the tool
gives today.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Callable
from types import ModuleType

import pytest

from test_support.paths import paths_for

_TOOLS_DIRECTORY = paths_for("microcosm-build").repository / "tools"

#: Each tool: its module under ``tools/``, the function that builds or parses
#: its command line, and the modes its ``--checks`` takes.
_TOOLS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "base": ("build_us_puf_support_base", "_parse_args", ("enforce", "report", "skip")),
    "pool": ("build_us_multispine_pool", "_parser", ("enforce", "report")),
    "national": (
        "build_us_fiscal_refresh_release",
        "_parse_args",
        ("enforce", "report", "skip"),
    ),
    "local-area": (
        "build_us_acs_local_release",
        "_parse_args",
        ("enforce", "report", "skip"),
    ),
    "preflight": (
        "preflight_us_release_gates",
        "_parser",
        ("enforce", "report", "skip"),
    ),
}

_ALL_MODES = ("enforce", "report", "skip")


def _load_tool(module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"_checks_option_{module_name}", _TOOLS_DIRECTORY / f"{module_name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A tool's dataclasses look their module up by name while it loads.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _ParserBuiltError(Exception):
    """Carries the parser a tool built, out of its parse function."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("parser built")
        self.parser = parser


def _tool_parser(tool: str, monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """The tool's command-line parser, built as the tool builds it."""

    module_name, function_name, _ = _TOOLS[tool]
    module = _load_tool(module_name)

    def built(self, *args, **kwargs):
        raise _ParserBuiltError(self)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", built)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_known_args", built)
    try:
        returned = getattr(module, function_name)()
    except _ParserBuiltError as captured:
        return captured.parser
    assert isinstance(returned, argparse.ArgumentParser), tool
    return returned


@pytest.mark.parametrize("tool", list(_TOOLS))
def test_each_tool_declares_its_modes(tool, monkeypatch) -> None:
    parser = _tool_parser(tool, monkeypatch)
    actions = [
        action for action in parser._actions if "--checks" in action.option_strings
    ]
    assert len(actions) == 1, f"the {tool} tool declares no --checks"
    (action,) = actions
    assert tuple(action.choices) == _TOOLS[tool][2]
    assert action.default == "enforce"


# ---------------------------------------------------------------------------
# Each mode on each tool. Each tool's case registers itself with
# ``_mode_case`` in its own section below.
# ---------------------------------------------------------------------------

_MODE_CASES: dict[str, Callable[..., None]] = {}


def _mode_case(tool: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    def register(case: Callable[..., None]) -> Callable[..., None]:
        assert tool in _TOOLS and tool not in _MODE_CASES, tool
        _MODE_CASES[tool] = case
        return case

    return register


@pytest.mark.parametrize(
    ("tool", "mode"),
    [(tool, mode) for tool in _TOOLS for mode in _ALL_MODES],
)
def test_each_mode_on_each_tool(tool, mode, tmp_path, monkeypatch) -> None:
    """``mode`` on ``tool``'s check-run fixture with one failing
    ``release_blocking`` entry. A mode the tool doesn't take is refused by its
    parser."""

    if tool not in _MODE_CASES:
        pytest.fail(f"no case for the {tool} tool yet")
    _MODE_CASES[tool](mode, tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# base: tools/build_us_puf_support_base.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# pool: tools/build_us_multispine_pool.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# national: tools/build_us_fiscal_refresh_release.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# local-area: tools/build_us_acs_local_release.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# preflight: tools/preflight_us_release_gates.py
# ---------------------------------------------------------------------------
