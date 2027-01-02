"""Bounded-memory behavior of the US release builder (microcosm#456).

The dense release build accumulated unbounded memory (~2.5 GB/min, OOM at
125-249 GB) through the target materializations. The measured causes, per the
profile on #456:

1. a fresh ``CountryTaxBenefitSystem`` per reform x batch — each build leaks
   ~5,600 permanent ``sys.modules`` entries (~55-60 MB RSS floor) that no
   garbage collection reclaims;
2. finished simulations stay reachable through engine backrefs
   (``system.simulation``, branch clones, ``calc``/``df`` bound-method
   self-cycles), stranding multi-hundred-MB cyclic graphs past the builder's
   generation-0-only collections.

Target compilation now scores each JCT reform in a temporary branch of each
batch's current-law simulation, so it builds no reform system; the JCT reform
tests count the systems built during the branches. These tests pin the
explicit release of every finished simulation and branch, and that the
household batches give a reform the same target row as one batch. The
``requires_us`` tests run the real engine on a tiny synthetic frame.
"""

from __future__ import annotations

import gc
import importlib.util
from types import SimpleNamespace

import numpy as np
import pandas as pd

from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from microcosm.frame.adapters.engine_release import release_engine_simulation
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# release_engine_simulation unit behavior (engine-free)
# ---------------------------------------------------------------------------


class _FakeHolderMap(dict):
    pass


def _fake_population() -> SimpleNamespace:
    population = SimpleNamespace()
    population._holders = _FakeHolderMap(income=object())
    population.simulation = None
    return population


def _fake_simulation(system: SimpleNamespace | None = None) -> SimpleNamespace:
    simulation = SimpleNamespace()
    simulation.tax_benefit_system = system
    simulation.populations = {"person": _fake_population()}
    for population in simulation.populations.values():
        population.simulation = simulation
    simulation.branches = {}
    simulation.baseline = None
    simulation.parent_branch = None
    simulation.dataset = object()
    simulation.tracer = object()
    simulation._fast_cache = {"cached": object()}
    simulation.calc = lambda: None
    simulation.df = lambda: None
    if system is not None:
        system.simulation = simulation
    return simulation


def test_release_severs_backrefs_and_drops_holder_mass() -> None:
    system = SimpleNamespace(simulation=None)
    simulation = _fake_simulation(system)
    population = simulation.populations["person"]

    release_engine_simulation(simulation)

    assert system.simulation is None
    assert population._holders == {}
    assert population.simulation is None
    assert simulation.populations == {}
    assert simulation.dataset is None
    assert simulation.tracer is None
    assert simulation._fast_cache is None
    assert simulation.calc is None
    assert simulation.df is None


def test_release_walks_branch_clones_and_baseline() -> None:
    system = SimpleNamespace(simulation=None)
    simulation = _fake_simulation(system)
    branch = _fake_simulation()
    branch.parent_branch = simulation
    baseline = _fake_simulation()
    baseline.parent_branch = simulation
    simulation.branches = {"reform": branch}
    simulation.baseline = baseline
    branch_population = branch.populations["person"]
    baseline_population = baseline.populations["person"]

    release_engine_simulation(simulation)

    assert simulation.branches == {}
    assert simulation.baseline is None
    assert branch.parent_branch is None
    assert baseline.parent_branch is None
    assert branch_population._holders == {}
    assert baseline_population._holders == {}


def test_release_leaves_a_newer_simulations_shared_backref_alone() -> None:
    """The shared system instance may already belong to a newer live sim."""
    shared_system = SimpleNamespace(simulation=None)
    finished = _fake_simulation(shared_system)
    live = _fake_simulation(shared_system)
    assert shared_system.simulation is live

    release_engine_simulation(finished)

    assert shared_system.simulation is live


def test_release_is_defensive_on_stub_simulations() -> None:
    """Test doubles without engine attributes must pass through unharmed."""
    stub = SimpleNamespace(dataset={"frame": object()})
    release_engine_simulation(stub)
    assert stub.dataset is None
    release_engine_simulation(stub)  # idempotent
    release_engine_simulation(object())  # nothing to sever at all


# ---------------------------------------------------------------------------
# Thread-pool defaults (#447 ops note)
# ---------------------------------------------------------------------------


_THREAD_POOL_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)


def test_builder_bounds_default_thread_pools_without_overriding_operator(
    monkeypatch,
) -> None:
    import os

    for variable in _THREAD_POOL_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")

    _load_builder_module()

    expected = str(min(os.cpu_count() or 1, 16))
    assert os.environ["OMP_NUM_THREADS"] == "3"  # operator wins
    for variable in _THREAD_POOL_VARIABLES[1:]:
        assert os.environ[variable] == expected


# ---------------------------------------------------------------------------
# Real-engine memory regression + bit identity (requires the [us] extra)
# ---------------------------------------------------------------------------


def _tiny_us_frame(n_households: int = 12) -> Frame:
    """A minimal real-engine frame: one adult per household, wage income."""
    count = n_households
    ids = np.arange(1, count + 1, dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids * 10,
            "person_tax_unit_id": ids * 100,
            "person_spm_unit_id": ids * 1_000,
            "person_family_id": ids * 10_000,
            "person_marital_unit_id": ids * 100_000,
            "age": np.linspace(25, 64, count).round(),
            "employment_income_before_lsr": np.linspace(10_000.0, 250_000.0, count),
        }
    )
    tables = {
        entity: pd.DataFrame({f"{entity}_id": ids * factor})
        for entity, factor in (
            ("household", 10),
            ("tax_unit", 100),
            ("spm_unit", 1_000),
            ("family", 10_000),
            ("marital_unit", 100_000),
        )
    }
    tables["person"] = person
    tables["household"]["state_fips"] = np.asarray([6] * count, dtype="int64")
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(count, dtype=np.float64), WeightKind.DESIGN)},
    )


def _compiled_reform_row(builder, frame: Frame, *, batch_size: int | None):
    """The target row of the first shipped JCT reform, as the serial target
    compilation adds it with no reform values cache, at ``batch_size``
    households a batch."""

    from microcosm.calibrate.target_rows import TargetRowAssembler, household_values

    reform_spec = builder.US_JCT_TAX_EXPENDITURE_REFORMS[0]
    n_households = frame.n("household")
    batches = len(tuple(builder.household_position_batches(n_households, batch_size)))
    target_rows = TargetRowAssembler(
        frame.table("household")["household_id"].to_numpy()
    )
    _, reforms_computed = builder._compile_targets_here(
        frame,
        (),
        requested_reforms=(reform_spec,),
        cache=builder._ReformIncomeTaxCache(None, None, n_households=n_households),
        maximum_microsim_batch_size=batch_size,
        refuse_population_aggregates=None,
        batch_count=batches,
        target_rows=target_rows,
    )
    assert reforms_computed == 1
    return batches, household_values(target_rows.finish(), reform_spec.measure)


def test_reform_materialization_batching_is_bit_identical() -> None:
    """Two household batches give a JCT reform the same target row, byte for
    byte, as one batch: each batch's branch scores the reform on that batch's
    own simulation."""

    builder = _load_builder_module()
    frame = _tiny_us_frame()

    single_batches, single = _compiled_reform_row(builder, frame, batch_size=None)
    batched_batches, batched = _compiled_reform_row(builder, frame, batch_size=6)
    assert (single_batches, batched_batches) == (1, 2)
    assert single.tobytes() == batched.tobytes()


def test_released_simulations_do_not_accumulate() -> None:
    """After target compilation completes, no batch simulation or branch
    remains alive."""

    builder = _load_builder_module()

    def alive_microsimulations() -> int:
        gc.collect()
        return sum(
            1 for obj in gc.get_objects() if type(obj).__name__ == "Microsimulation"
        )

    frame = _tiny_us_frame()
    alive_before = alive_microsimulations()
    batches, _ = _compiled_reform_row(builder, frame, batch_size=4)
    assert batches == 3
    alive_after = alive_microsimulations()
    assert alive_after <= alive_before, (
        f"{alive_after - alive_before} finished batch simulations or branches "
        "survived target compilation; release_engine_simulation has regressed"
    )
