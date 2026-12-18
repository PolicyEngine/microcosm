"""Fakes a spawned pool worker can import, for pooled materialize-chunk tests.

Pooled materialize chunks (``prepare_materialize_chunks`` in
``tools/build_us_acs_local_release.py``) run policyengine-us in spawned pool
workers, which a test's monkeypatches do not reach. A test passes
:func:`install_fake_engine` as ``worker_setup``: each worker runs it once,
before its first chunk, and it installs there the fake engine of
:mod:`test_support.microcosm_build.us_batched_target_materialization`, as
``_install_fake_engine`` installs it in the test's own process.

Behaviour a test sets in its own process reaches each worker through the
environment, which spawned workers inherit:

- :data:`FRACTIONAL_VALUES`: ``"1"`` divides the fake engine's amounts by 7
  (:func:`fractional_record_value`), as :func:`with_fractional_fake_values`
  does in the test's process;
- :data:`ENGINE_LOG`: a directory; each process appends one JSON line per
  engine it builds to ``<pid>.jsonl`` there, with the engine's pass
  (``"base"`` or ``"reform"``) and household ids;
- :data:`FAIL_ON_HOUSEHOLD`: a household id; an engine whose households
  include it raises ``RuntimeError``.

:func:`materialize_stand_in` replaces ``prepare_materialize_chunks`` in tests
of the materialize stage that stand in for the engine pass.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support.microcosm_build import (
    us_batched_target_materialization as fake_engine,
)

__all__ = [
    "ENGINE_LOG",
    "FAIL_ON_HOUSEHOLD",
    "FRACTIONAL_VALUES",
    "engine_log",
    "fractional_record_value",
    "install_fake_engine",
    "materialize_stand_in",
    "with_fractional_fake_values",
]

FRACTIONAL_VALUES = "MICROCOSM_TEST_LOCAL_MATERIALIZE_FRACTIONAL_VALUES"
ENGINE_LOG = "MICROCOSM_TEST_LOCAL_MATERIALIZE_ENGINE_LOG"
FAIL_ON_HOUSEHOLD = "MICROCOSM_TEST_LOCAL_MATERIALIZE_FAIL_ON_HOUSEHOLD"

#: Fake-engine variables whose values stay whole: statuses, flags, counts, ages.
_WHOLE_VALUED_VARIABLES = frozenset(
    {"filing_status", "tax_unit_itemizes", "eitc_child_count", "age"}
)
#: The fake engine's own values, kept before any test replaces them.
_WHOLE_RECORD_VALUE = fake_engine._record_value


def fractional_record_value(variable: str, record_id: int):
    """The fake engine's value of a record, with amounts divided by 7.

    The fake engine's own values are whole, and float32 holds those exactly;
    sevenths make the float64-to-float32 conversion round.
    """

    value = _WHOLE_RECORD_VALUE(variable, record_id)
    if variable in _WHOLE_VALUED_VARIABLES:
        return value
    return value / 7.0


def with_fractional_fake_values(monkeypatch) -> None:
    """Make the fake engine in this process give :func:`fractional_record_value`."""

    monkeypatch.setattr(fake_engine, "_record_value", fractional_record_value)


def _log(event: dict) -> None:
    directory = os.environ.get(ENGINE_LOG)
    if not directory:
        return
    path = Path(directory) / f"{os.getpid()}.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def engine_log(directory: Path) -> dict[int, list[tuple[str, tuple[int, ...]]]]:
    """The engines each process built, in order: their pass and household ids."""

    return {
        int(path.stem): [
            (event["pass"], tuple(event["households"]))
            for event in map(json.loads, path.read_text().splitlines())
        ]
        for path in sorted(Path(directory).glob("*.jsonl"))
    }


def install_fake_engine(release_tool) -> None:
    """A pool worker's setup: the fake engine in place of policyengine-us.

    ``release_tool`` is the national release tool the worker materializes
    with. The replacements are never undone: they last until the worker
    process ends.
    """

    patch = pytest.MonkeyPatch()
    if os.environ.get(FRACTIONAL_VALUES) == "1":
        patch.setattr(fake_engine, "_record_value", fractional_record_value)
    fake_engine._install_fake_engine(
        release_tool, patch, reform_specs=fake_engine._REFORMS
    )
    engine = sys.modules["policyengine_us"]
    fake_microsimulation = engine.Microsimulation

    class LoggedMicrosimulation(fake_microsimulation):
        def __init__(self, **options) -> None:
            frame = options["dataset"]["frame"]
            households = tuple(
                int(value) for value in frame.table("household")["household_id"]
            )
            failing = os.environ.get(FAIL_ON_HOUSEHOLD)
            if failing and int(failing) in households:
                raise RuntimeError(f"the fake engine refuses household {failing}")
            super().__init__(**options)
            _log(
                {
                    "pass": "base" if self.reform is None else "reform",
                    "households": list(households),
                }
            )

    patch.setattr(engine, "Microsimulation", LoggedMicrosimulation)


def materialize_stand_in(module, materialize, *, calls: list | None = None):
    """A stand-in for ``prepare_materialize_chunks`` of the tool ``module``.

    ``materialize(frame, specs, **options)`` gives the surface, from the frame
    the materialize stage hands over; the frame the stage keeps for its later
    steps is the tool's own ``frame_for_later_steps``. ``calls`` collects the
    options of each call. A surface without a ``workers`` record gets the
    plan the chunks of ``frame`` would make from the stage's request
    (``_plan_materialize_chunks``, tracker task 3.1 · 2).
    """

    @contextmanager
    def prepare(frame, specs, **options):
        if calls is not None:
            calls.append(options)
        households = frame.n("household")

        def run():
            surface = materialize(frame, specs, **options)
            if getattr(surface, "workers", None) is None:
                chunk_plan = module._plan_materialize_chunks(
                    options["workers"],
                    households=households,
                    hh_chunk=options["hh_chunk"],
                    batch=options["batch"],
                )
                surface.workers = None if chunk_plan is None else chunk_plan.record()
            return surface

        yield SimpleNamespace(
            frame_after_chunks=module.frame_for_later_steps, materialize=run
        )

    return prepare
