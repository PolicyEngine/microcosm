"""Stand-ins for the step processes ``build_us_puf_support_base.py`` starts.

A ``--stage all`` parent starts each step's process with ``subprocess.run``,
except the one process for the steps of ``ONE_PROCESS_STEPS`` still to run,
which it starts with ``subprocess.Popen`` and reads each step's start from
through a pipe. Tests replace both for the builder module alone
(:class:`BuilderSubprocess`): replacing ``subprocess.Popen`` itself would
also reach other modules' ``Popen`` calls during the test, such as the
ones ``ctypes`` and threadpoolctl make on Linux while the run config is
computed.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Sequence
from types import ModuleType

import pytest

#: The variable the parent passes the report pipe in.
STEP_REPORT_VARIABLE = "MICROCOSM_US_BASE_STEP_REPORT"


class BuilderSubprocess:
    """The builder's ``subprocess``, with ``run`` and ``Popen`` replaced.

    Every other name is the real module's, so ``subprocess.TimeoutExpired``
    and the like still work in the builder.
    """

    def __init__(self, *, run: Callable[..., object], popen: Callable[..., object]):
        self.run = run
        self.Popen = popen

    def __getattr__(self, name: str) -> object:
        return getattr(subprocess, name)


def replace_step_processes(
    builder: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    run: Callable[..., object],
    popen: Callable[..., object],
) -> None:
    """Make the builder start its step processes with ``run`` and ``popen``."""

    monkeypatch.setattr(builder, "subprocess", BuilderSubprocess(run=run, popen=popen))


def report_steps(
    builder: ModuleType,
    first_step: str,
    env: dict[str, str],
    pass_fds: Sequence[int],
    *,
    steps: Sequence[str] | None = None,
) -> None:
    """Write step names to the parent's report pipe, as the child for the
    steps of ``ONE_PROCESS_STEPS`` does: by default each step from
    ``first_step`` through the last of them.

    The parent closes its copy of the write end once ``Popen`` returns,
    which ends the reports.
    """

    report_fd = json.loads(env[STEP_REPORT_VARIABLE])["fd"]
    assert tuple(pass_fds) == (report_fd,)
    if steps is None:
        steps = builder.ONE_PROCESS_STEPS[builder.ONE_PROCESS_STEPS.index(first_step) :]
    for step in steps:
        os.write(report_fd, f"{step}\n".encode())
