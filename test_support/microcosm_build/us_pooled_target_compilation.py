"""Fakes a spawned pool worker applies, for pooled target compilation tests.

Pooled target compilation (``_materialize_target_frame_and_rows`` with a
``target_compilation_workers`` request, in
``tools/build_us_fiscal_refresh_release.py``) runs its base pass and its JCT
reform passes in spawned workers, each of which loads the release tool from
its file. The compilation tests' fake engine
(:func:`test_support.microcosm_build.us_batched_target_materialization._install_fake_engine`)
replaces module globals of the tool with ``monkeypatch``, which a spawned
worker never sees. The request's ``worker_setup`` hook is an importable
function each worker calls with the tool it loaded, before it builds its
state: :func:`install_fake_engine_in_worker` installs the same fake there.

A test sets the fake's options in its own process, where the serial
reference run uses them too, and passes them to the workers through their
environment, which spawned workers inherit:

- :data:`FAKE_OPTIONS`: JSON of ``_install_fake_engine``'s keyword arguments
  (``aggregate_reads``, ``aggregate_household``, ``aggregate_reform_only``,
  ``moved_behavioral_response_parameters``);
- :data:`ENGINE_LOG`: a directory; each worker appends one JSON line to
  ``<pid>.jsonl`` there for each tax-benefit system it builds (with the reform
  it was built with), each engine it constructs (with its households and
  reform) and each input set on a branch of one (with its households and
  variable);
- :data:`MEMORY_ONCE`: JSON ``{"household": id, "marker": path}``; the first
  engine whose batch holds that household raises ``MemoryError`` when it
  computes, as an engine that ran out of memory would, and writes the marker
  file, so the unit's second attempt succeeds.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support.microcosm_build.us_batched_target_materialization import (
    _REFORMS,
    _TARGETS,
    _install_fake_engine,
    _spec,
)

FAKE_OPTIONS = "MICROCOSM_TEST_TARGET_COMPILATION_FAKE"
ENGINE_LOG = "MICROCOSM_TEST_TARGET_COMPILATION_ENGINE_LOG"
MEMORY_ONCE = "MICROCOSM_TEST_TARGET_COMPILATION_MEMORY_ONCE"

#: The fixture targets with a second JCT reform target, so that each batch
#: makes a branch for each of two reforms.
POOLED_TARGETS = (*_TARGETS, _spec("jct_second_credit", "jct"))
POOLED_REFORMS = (
    *_REFORMS,
    SimpleNamespace(measure="jct_second_credit", neutralized_variable="eitc"),
)


def fake_options() -> dict:
    """The fake's options this process's environment holds."""
    options = json.loads(os.environ.get(FAKE_OPTIONS) or "{}")
    if "aggregate_reads" in options:
        options["aggregate_reads"] = {
            variable: tuple(aggregates)
            for variable, aggregates in options["aggregate_reads"].items()
        }
    if "moved_behavioral_response_parameters" in options:
        options["moved_behavioral_response_parameters"] = tuple(
            options["moved_behavioral_response_parameters"]
        )
    return options


def _log(event: dict) -> None:
    directory = os.environ.get(ENGINE_LOG)
    if not directory:
        return
    with (Path(directory) / f"{os.getpid()}.jsonl").open("a") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def engine_log(directory: Path) -> dict[int, list[dict]]:
    """Each worker's logged events, by process ID."""
    return {
        int(path.stem): [json.loads(text) for text in path.read_text().splitlines()]
        for path in sorted(Path(directory).glob("*.jsonl"))
    }


def install_fake_engine_in_worker(tool) -> None:
    """The ``worker_setup`` hook: the compilation tests' fake engine, in a
    worker, with the options and logging its environment asks for. The
    patches are never undone; the worker process ends with them."""
    _install_fake_engine(tool, pytest.MonkeyPatch(), reform_specs=(), **fake_options())
    engine = sys.modules["policyengine_us"]
    system_class = engine.CountryTaxBenefitSystem
    simulation_class = engine.Microsimulation
    build_system = system_class.__init__
    construct = simulation_class.__init__
    calculate = simulation_class.calculate
    set_input = simulation_class.set_input

    def logged_system(self, reform=None):
        _log({"event": "system", "reform": reform})
        build_system(self, reform)

    def logged_engine(self, **kwargs):
        construct(self, **kwargs)
        _log(
            {
                "event": "engine",
                "households": [
                    int(value)
                    for value in self.dataset["frame"].table("household")[
                        "household_id"
                    ]
                ],
                "reform": self.reform,
            }
        )

    def logged_input(self, variable, period, value):
        set_input(self, variable, period, value)
        _log(
            {
                "event": "branch",
                "households": [
                    int(household)
                    for household in self.dataset["frame"].table("household")[
                        "household_id"
                    ]
                ],
                "variable": variable,
            }
        )

    def calculate_or_run_out_of_memory(self, variable, **kwargs):
        setting = json.loads(os.environ.get(MEMORY_ONCE) or "null")
        if setting is not None:
            marker = Path(setting["marker"])
            households = self.dataset["frame"].table("household")["household_id"]
            if setting["household"] in set(int(value) for value in households):
                if not marker.exists():
                    marker.write_text("ran out of memory once\n")
                    raise MemoryError("fixture engine ran out of memory")
        return calculate(self, variable, **kwargs)

    system_class.__init__ = logged_system
    simulation_class.__init__ = logged_engine
    simulation_class.calculate = calculate_or_run_out_of_memory
    simulation_class.set_input = logged_input
