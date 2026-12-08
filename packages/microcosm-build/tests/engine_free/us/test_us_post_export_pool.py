"""The units, results and worker entry points of pooled post-export scoring.

``microcosm.build.us_runtime.post_export_pool`` holds what the release tool's
pooled scorer sends to pool workers and what they send back. These tests
check its own rules: what a pass and a unit accept, how a failure a worker
returns is raised again in the parent, and how a worker finds the release
tool. The scoring itself is tested in ``test_us_post_export_pooled_scoring.py``.
"""

from __future__ import annotations

import pickle
import sys

import pytest

from microcosm.build.us_runtime.post_export_requests import ParameterChangesReform

KEY = ("income_tax", 2024, None)
LATER_KEY = ("income_tax", 2026, None)


@pytest.fixture
def pool_module():
    import microcosm.build.us_runtime.post_export_pool as module

    return module


def _unit(pool_module, **overrides):
    fields = {
        "consumer": "reform_validation",
        "reformed_simulation": 2,
        "reform": ParameterChangesReform({"gov.irs.fixture": {"2024-01-01": 1}}),
        "passes": (pool_module.PostExportPass("reform_validation reform x", (KEY,)),),
        "batch_start": 0,
        "batch_stop": 4,
        "n_batches": 4,
        **overrides,
    }
    return pool_module.PostExportUnit(**fields)


def test_a_pass_holds_unique_keys_in_ascending_period_order(pool_module) -> None:
    scoring_pass = pool_module.PostExportPass("label", [KEY, LATER_KEY])
    assert scoring_pass.keys == (KEY, LATER_KEY)
    with pytest.raises(ValueError, match="ascending period order"):
        pool_module.PostExportPass("label", (LATER_KEY, KEY))
    with pytest.raises(ValueError, match="repeats a key"):
        pool_module.PostExportPass("label", (KEY, KEY))
    with pytest.raises(ValueError, match="has no keys"):
        pool_module.PostExportPass("label", ())
    with pytest.raises(ValueError, match="needs a label"):
        pool_module.PostExportPass("", (KEY,))
    for bad in (
        ("income_tax", "2024", None),
        ("income_tax", True, None),
        ("", 1, None),
    ):
        with pytest.raises(ValueError, match="post-export key"):
            pool_module.PostExportPass("label", (bad,))


def test_a_unit_names_its_batches_and_its_reform(pool_module) -> None:
    unit = _unit(pool_module)
    assert pickle.loads(pickle.dumps(unit)) == unit
    with pytest.raises(TypeError):
        hash(unit)
    assert unit.describe() == (
        "post-export reform_validation reformed simulation 2 (1 pass(es), first "
        "'reform_validation reform x'), all 4 batch(es)"
    )
    part = _unit(pool_module, batch_start=1, batch_stop=3)
    assert part.describe().endswith(", batches 2-3 of 4")
    for start, stop in ((0, 0), (3, 2), (-1, 2), (0, 5)):
        with pytest.raises(ValueError, match="non-empty range"):
            _unit(pool_module, batch_start=start, batch_stop=stop)
    # Baseline passes run in the certifying process, never in a worker.
    for consumer in (None, "reform_validation"):
        with pytest.raises(ValueError, match="baseline passes run in the certifying"):
            _unit(
                pool_module,
                consumer=consumer,
                reformed_simulation=None,
                reform=None,
                passes=(pool_module.PostExportPass("merged baseline plan", (KEY,)),),
            )
    with pytest.raises(ValueError, match="names the consumer"):
        _unit(pool_module, consumer=None)
    with pytest.raises(TypeError, match="reformed simulation's number"):
        _unit(pool_module, reformed_simulation=None)
    with pytest.raises(TypeError, match="description"):
        _unit(pool_module, reform=object())
    with pytest.raises(ValueError, match="PostExportPass"):
        _unit(pool_module, passes=())


class _FixtureValueError(ValueError):
    pass


class _UnprintableError(RuntimeError):
    def __str__(self) -> str:
        raise TypeError("no text")


@pytest.mark.parametrize(
    ("error", "name", "base", "text"),
    [
        (KeyError("medicare_enrolled"), "KeyError", KeyError, "'medicare_enrolled'"),
        (
            _FixtureValueError("bad value"),
            "_FixtureValueError",
            ValueError,
            "bad value",
        ),
        (RuntimeError("fixture engine refuses x"), "RuntimeError", RuntimeError, None),
        (
            _UnprintableError(),
            "_UnprintableError",
            RuntimeError,
            "<str() of the _UnprintableError raised>",
        ),
    ],
)
def test_a_returned_failure_raises_with_the_workers_class_name_and_text(
    pool_module, error, name, base, text
) -> None:
    """A report that records ``f"{type(error).__name__}: {error}"`` records
    what the serial scorer would have, and ``except`` on the built-in base
    still catches it."""
    try:
        raise error
    except Exception as raised:
        failure = pool_module.PostExportUnitFailure.from_exception("scoring", raised)
    failure = pickle.loads(pickle.dumps(failure))
    rebuilt = failure.exception()
    assert type(rebuilt).__name__ == name
    assert isinstance(rebuilt, base)
    expected = str(error) if text is None else text
    assert str(rebuilt) == expected
    assert f"{type(rebuilt).__name__}: {rebuilt}" == f"{name}: {expected}"
    assert name in rebuilt.worker_traceback
    with pytest.raises(ValueError, match="Unknown post-export failure stage"):
        pool_module.PostExportUnitFailure.from_exception("elsewhere", error)


def test_a_worker_finds_a_loaded_release_tool_or_loads_it_once(
    pool_module, tmp_path, monkeypatch
) -> None:
    tool = tmp_path / "fixture_release_tool.py"
    tool.write_text("LOADS = globals().get('LOADS', 0) + 1\n")
    loaded = pool_module.release_tool("fixture_release_tool", tool)
    try:
        assert loaded.LOADS == 1
        assert sys.modules["fixture_release_tool"] is loaded
        # Found again, under its name or as the main script spawn re-ran.
        assert pool_module.release_tool("fixture_release_tool", tool) is loaded
        del sys.modules["fixture_release_tool"]
        monkeypatch.setitem(sys.modules, "__mp_main__", loaded)
        assert pool_module.release_tool("fixture_release_tool", tool) is loaded
        assert "fixture_release_tool" not in sys.modules
    finally:
        sys.modules.pop("fixture_release_tool", None)
    # A different module already holding the name is left alone.
    other = tmp_path / "other.py"
    other.write_text("LOADS = 0\n")
    monkeypatch.delitem(sys.modules, "__mp_main__")
    occupant = pool_module.release_tool("fixture_release_tool", other)
    try:
        fresh = pool_module.release_tool("fixture_release_tool", tool)
        assert fresh is not occupant and fresh.LOADS == 1
        assert sys.modules["fixture_release_tool"] is occupant
    finally:
        for name in [
            name
            for name, module in sys.modules.items()
            if getattr(module, "__file__", None) in (str(tool), str(other))
        ]:
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# The default worker settings (tracker decision 1.4 · 6, approved 27 November)
# ---------------------------------------------------------------------------

GIB = 2**30
VARIABLE = "MICROCOSM_POST_EXPORT_WORKERS"


def _plan(pool_module, memory, cores, value=None):
    environment = {} if value is None else {VARIABLE: value}
    return pool_module.plan_post_export_workers(
        environment, total_memory_bytes=int(memory), usable_cores=cores
    )


@pytest.mark.parametrize(
    ("memory", "cores", "workers", "cap"),
    [
        # 8 GiB per worker and 6 GiB for the certifying process (Anthony, 30
        # November, after the export probe at 5,000-household batches): the
        # 32 GiB, 6-core design target, Anthony's Mac and the build Mac.
        (32 * GIB, 6, 2, 18 * GIB // 2),
        (32 * GIB, 10, 2, 18 * GIB // 2),
        (128 * GIB, 18, 11, 90 * GIB // 11),
        # The memory term reaches 2 from about 29.3 GiB: a Linux host's 31.3
        # GiB and a container given 32 * 10**9 bytes (29.8 GiB) get 2, and
        # 29 GiB gets 1.
        (int(31.3 * GIB), 10, 2, (3 * int(31.3 * GIB) // 4 - 6 * GIB) // 2),
        (32 * 10**9, 10, 2, (3 * 32 * 10**9 // 4 - 6 * GIB) // 2),
        (29 * GIB, 10, 1, 3 * 29 * GIB // 4 - 6 * GIB),
        # The cores term: usable cores less one, at least one.
        (128 * GIB, 3, 2, 90 * GIB // 2),
        (32 * GIB, 1, 1, 18 * GIB),
    ],
)
def test_the_formula_picks_the_workers_and_each_ones_cap(
    pool_module, memory, cores, workers, cap
) -> None:
    for value in (None, "", "auto"):
        plan = _plan(pool_module, memory, cores, value)
        assert not plan.serial
        assert plan.workers == workers
        assert plan.chosen_by == "formula"
        assert plan.memory_cap_bytes == max(8 * GIB, cap)
        assert plan.max_units_per_worker == 2
        assert plan.budget_bytes == int(memory) * 3 // 4
        assert plan.planned_peak_bytes == 6 * GIB + workers * 8 * GIB
        settings = plan.pool_settings()
        assert settings.workers == workers
        assert settings.memory_cap_bytes == plan.memory_cap_bytes
        assert settings.max_units_per_worker == 2
        # Workers inherit the parent's thread variables (1.4 · 6, part 5).
        assert settings.worker_environment is None
        assert (settings.max_attempts, settings.max_units_ahead) == (2, None)


def test_a_machine_too_small_for_one_worker_is_refused_unless_told(
    pool_module,
) -> None:
    """Under about 18.7 GiB, 75% of memory less this process's 6 GiB leaves no
    room for one 8 GiB worker: refused, before anything is loaded, unless the
    operator names a count or serial scoring."""
    for value in (None, "auto"):
        with pytest.raises(pool_module.PostExportWorkersError) as refused:
            _plan(pool_module, 16 * GIB, 8, value)
        message = str(refused.value)
        assert "post-export scoring" in message
        assert "14.00 GiB" in message and "12.00 GiB" in message
        assert VARIABLE in message and "serial" in message
    with pytest.raises(pool_module.PostExportWorkersError):
        _plan(pool_module, 18.6 * GIB, 8)
    assert _plan(pool_module, 18.7 * GIB, 8).workers == 1
    explicit = _plan(pool_module, 16 * GIB, 8, "2")
    assert (explicit.workers, explicit.chosen_by) == (2, f"{VARIABLE}=2")
    assert explicit.memory_cap_bytes == 8 * GIB
    assert explicit.planned_peak_bytes > explicit.budget_bytes
    assert "above" in explicit.describe()
    assert _plan(pool_module, 16 * GIB, 8, "serial").serial


def test_an_operator_names_a_count_or_serial_scoring(pool_module) -> None:
    one = _plan(pool_module, 32 * GIB, 10, "1")
    # One pool worker, a separate process with the cap and replacement.
    assert (one.serial, one.workers) == (False, 1)
    assert one.memory_cap_bytes == 18 * GIB
    many = _plan(pool_module, 32 * GIB, 10, "12")
    assert many.workers == 12 and many.memory_cap_bytes == 8 * GIB
    serial = _plan(pool_module, 32 * GIB, 10, "serial")
    assert serial.serial and serial.workers is None
    assert serial.chosen_by == f"{VARIABLE}=serial"
    assert serial.pool_settings() is None
    assert "in this process" in serial.describe()


@pytest.mark.parametrize("value", ["0", "-1", "four", " 4", "4.0", "+4", "Serial"])
def test_any_other_setting_is_refused(pool_module, value) -> None:
    with pytest.raises(pool_module.PostExportWorkersError, match=VARIABLE):
        _plan(pool_module, 32 * GIB, 10, value)


def test_the_plan_says_what_it_chose_and_why(pool_module) -> None:
    plan = _plan(pool_module, 32 * GIB, 10)
    # The workers' figures alone: the run's resource plan records the
    # machine, the memory budget and the core limit once, beside them
    # (tracker task 1.8 · 4).
    assert plan.record() == {
        "mode": "pooled",
        "chosen_by": "formula",
        "workers": 2,
        "maximum_batch_size": None,
        "worker_peak_bytes": 8 * GIB,
        "planned_peak_bytes": 22 * GIB,
        "memory_cap_bytes": 9 * GIB,
        "max_units_per_worker": 2,
    }
    serial = _plan(pool_module, 32 * GIB, 10, "serial")
    assert serial.record() == {
        "mode": "serial",
        "chosen_by": f"{VARIABLE}=serial",
        "workers": None,
        "maximum_batch_size": None,
        "worker_peak_bytes": 8 * GIB,
        "planned_peak_bytes": None,
        "memory_cap_bytes": None,
        "max_units_per_worker": None,
    }
    line = plan.describe()
    for text in ("2 pool workers", "formula", "22.00 GiB", "24.00 GiB", "9.00 GiB"):
        assert text in line, text
    assert "8.00 GiB per worker" in line
    route_a = pool_module.plan_post_export_workers(
        {}, total_memory_bytes=32 * GIB, usable_cores=10, maximum_batch_size=2_000
    )
    line = route_a.describe()
    for text in ("3 pool workers", "6.00 GiB per worker", "2,000 households"):
        assert text in line, text


@pytest.mark.parametrize(
    ("maximum_batch_size", "per_worker"),
    [(2_000, 6), (1, 6), (2_001, 8), (5_000, 8), (0, 8), (None, 8)],
)
def test_each_workers_figure_follows_the_batch_size(
    pool_module, maximum_batch_size, per_worker
) -> None:
    """Anthony, 1 December: batches of up to 2,000 households, which Route A's
    builds use, plan 6 GiB per worker (1.4 · 6 measured 3.5-4.7 GiB at that
    size); larger batches, a whole-file batch (0) and an unknown size plan
    8 GiB (5.93 GiB measured at 5,000)."""
    assert pool_module.worker_peak_bytes(maximum_batch_size) == per_worker * GIB
    plan = pool_module.plan_post_export_workers(
        {},
        total_memory_bytes=128 * GIB,
        usable_cores=18,
        maximum_batch_size=maximum_batch_size,
    )
    assert plan.maximum_batch_size == maximum_batch_size
    # Named as the build's plan names it: the manifests' scoring block holds
    # the largest batch actually scored as max_batch_households.
    assert plan.record()["maximum_batch_size"] == maximum_batch_size
    assert "max_batch_households" not in plan.record()
    assert plan.worker_peak_bytes == per_worker * GIB
    # The 128 GiB build Mac: 90 GiB of the budget is left for workers.
    assert plan.workers == min(17, 90 // per_worker)
    assert plan.memory_cap_bytes == max(per_worker * GIB, 90 * GIB // plan.workers)
    assert plan.planned_peak_bytes == 6 * GIB + plan.workers * per_worker * GIB
    assert plan.pool_settings().memory_cap_bytes == plan.memory_cap_bytes


BUDGET = "MICROCOSM_MEMORY_BUDGET"
MAX_CORES = "MICROCOSM_MAX_CORES"


def _build_mac_plan(pool_module, environment):
    """The 128 GiB, 18-core build Mac, where the default plans 11 workers."""
    return pool_module.plan_post_export_workers(
        environment, total_memory_bytes=128 * GIB, usable_cores=18
    )


def test_the_memory_budget_sets_the_formulas_memory_term(pool_module) -> None:
    """``--memory-budget`` replaces 75% of memory (tracker task 1.8 · 1)."""
    assert _build_mac_plan(pool_module, {}).workers == 11
    amount = _build_mac_plan(pool_module, {BUDGET: "24GiB"})
    # 24 GiB less this process's 6 GiB leaves 18 GiB: two 8 GiB workers.
    assert (amount.workers, amount.budget_bytes) == (2, 24 * GIB)
    assert amount.memory_cap_bytes == 9 * GIB
    # The run's resource plan records the budget beside the workers' figures
    # (tracker task 1.8 · 4).
    assert amount.budget.memory_budget.text == "24GiB"
    assert "24.00 GiB set by --memory-budget" in amount.describe()
    share = _build_mac_plan(pool_module, {BUDGET: "0.5"})
    # 64 GiB less 6 GiB: seven workers.
    assert (share.workers, share.budget_bytes) == (7, 64 * GIB)
    assert "50% of memory" in share.describe()


def test_max_cores_sets_the_formulas_core_term(pool_module) -> None:
    """``--max-cores`` holds the pool to N cores: at most N - 1 workers
    (Anthony, 2 December)."""
    capped = _build_mac_plan(pool_module, {MAX_CORES: "4"})
    assert capped.workers == 3
    assert (capped.usable_cores, capped.budget.max_cores) == (18, 4)
    assert _build_mac_plan(pool_module, {MAX_CORES: "64"}).workers == 11
    assert _build_mac_plan(pool_module, {MAX_CORES: "1"}).workers == 1
    # A count the operator names is not held to --max-cores.
    named = _build_mac_plan(pool_module, {MAX_CORES: "4", VARIABLE: "6"})
    assert named.workers == 6


def test_a_budget_with_no_room_for_one_worker_is_refused(pool_module) -> None:
    with pytest.raises(pool_module.PostExportWorkersError) as refused:
        _build_mac_plan(pool_module, {BUDGET: "12GiB"})
    message = str(refused.value)
    assert "12.00 GiB" in message and "--memory-budget" in message
    assert VARIABLE in message


@pytest.mark.parametrize(
    ("environment", "named"),
    [
        ({BUDGET: "75"}, BUDGET),
        ({BUDGET: "256GiB"}, "above"),
        ({MAX_CORES: "x"}, MAX_CORES),
    ],
)
def test_a_resource_setting_that_is_not_one_is_refused(
    pool_module, environment, named
) -> None:
    with pytest.raises(pool_module.PostExportWorkersError, match=named):
        _build_mac_plan(pool_module, environment)


def test_route_a_s_batch_size_fits_smaller_machines(pool_module) -> None:
    """At 2,000-household batches a 32 GiB machine gets 3 workers and a
    16 GiB machine one, which larger batches refuse."""

    def plan(memory, cores, maximum_batch_size):
        return pool_module.plan_post_export_workers(
            {},
            total_memory_bytes=int(memory),
            usable_cores=cores,
            maximum_batch_size=maximum_batch_size,
        )

    mac = plan(32 * GIB, 10, 2_000)
    assert (mac.workers, mac.memory_cap_bytes) == (3, 6 * GIB)
    sixteen = plan(16 * GIB, 8, 2_000)
    assert (sixteen.workers, sixteen.memory_cap_bytes) == (1, 6 * GIB)
    for memory, maximum_batch_size in ((16 * GIB, 5_000), (15.9 * GIB, 2_000)):
        with pytest.raises(pool_module.PostExportWorkersError):
            plan(memory, 8, maximum_batch_size)


def test_a_worker_refuses_a_release_tool_other_than_the_parents(
    pool_module, tmp_path
) -> None:
    """A worker scores only with the code the scoring process runs: a tool
    file that changed after the parent loaded it is refused at start."""
    import hashlib

    tool = tmp_path / "fixture_checked_tool.py"
    tool.write_text("VALUE = 1\n")
    digest = hashlib.sha256(tool.read_bytes()).hexdigest()
    try:
        with pytest.raises(RuntimeError, match="SHA-256"):
            pool_module.release_tool("fixture_checked_tool", tool, sha256="0" * 64)
        assert "fixture_checked_tool" not in sys.modules
        loaded = pool_module.release_tool("fixture_checked_tool", tool, sha256=digest)
        assert loaded.VALUE == 1
        # Found loaded already, it is the bytes it ran that count: those are
        # the code the worker would score with, whatever the file holds now.
        tool.write_text("VALUE = 2\n")
        assert (
            pool_module.release_tool("fixture_checked_tool", tool, sha256=digest)
            is loaded
        )
        # A tool imported without a record of its bytes (certification's
        # import by name) is checked against its file.
        del loaded.__loaded_sha256__
        with pytest.raises(RuntimeError, match="SHA-256"):
            pool_module.release_tool("fixture_checked_tool", tool, sha256=digest)
    finally:
        sys.modules.pop("fixture_checked_tool", None)
