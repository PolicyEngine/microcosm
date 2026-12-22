"""An open ``pool`` check run for tests that call one of the pool's check places.

``tools/build_us_multispine_pool.py`` opens the ``pool`` part of
``us/checks.json`` around its build, and each place that has a stage's
evidence runs that stage through ``run_stage``, which finds the run by its
part. A test that calls such a place directly (the location draw, the
pre-clone source preparation, the legacy two-spine path) opens the run the
tool would have opened around it.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType

from microcosm.build.check_run import CheckRun, open_check_run
from microcosm.build.us_runtime.battery_bindings import us_part_manifest

#: The pool's part of us/checks.json.
POOL_PART = "pool"


def pool_check_results_path(directory: Path) -> Path:
    """Where :func:`open_pool_check_run` writes the part's results."""

    return Path(directory) / "pool.check_results.json"


@contextmanager
def open_pool_check_run(
    directory: Path | None = None,
    *,
    tool: ModuleType | None = None,
    block_location: bool = False,
    legacy_two_spine: bool = False,
) -> Iterator[CheckRun]:
    """The ``pool`` check run, open while the block runs.

    It runs as the tool runs it: not a release candidate, stopping at a stage
    that blocks. ``tool`` is the pool tool's module, for a test whose stages
    reach the checks that call the tool's own functions (the end checks of the
    stacked path); the location, hours-worked, weights-audit and legacy
    agreement checks call functions on their own modules, so a test of those
    needs none. ``block_location`` and ``legacy_two_spine`` are the run's
    conditions: the ``--location-rule block_v1`` draw and the legacy
    two-spine path. Without a ``directory`` the results go to a temporary
    one, removed when the block ends.
    """

    manifest = us_part_manifest(POOL_PART)
    used = {
        entry.applies_when.condition
        for entry in manifest.gates
        if entry.applies_when is not None
    }
    conditions = {
        "location_rule_block_v1": block_location,
        "legacy_two_spine": legacy_two_spine,
    }
    with ExitStack() as stack:
        if directory is None:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        run = stack.enter_context(
            open_check_run(
                manifest,
                POOL_PART,
                release_id="us-multispine-pool:test",
                results_path=pool_check_results_path(directory),
                tool=None if tool is None else vars(tool),
                release_candidate=False,
                # A run states exactly the conditions its part's entries use.
                conditions={
                    name: value for name, value in conditions.items() if name in used
                },
            )
        )
        yield run
