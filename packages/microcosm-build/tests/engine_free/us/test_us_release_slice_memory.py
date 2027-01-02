"""Engine-free stand-ins for the engine's per-system variable module leak."""

from __future__ import annotations

import gc
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from microcosm.build.us_runtime.engine_lifecycle import (
    EngineVariableModuleScope,
    temporary_engine_variable_modules,
)
from microcosm.frame.adapters.engine_release import release_engine_simulation
from test_support.microcosm_build.us_release_head_to_head_scorer import (
    _fixture_materialize,
    _load_head_to_head_module,
    _tiny_frame,
    _tiny_registry,
)


def _variable_module(name: str, variables_dir: Path) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = str(variables_dir / "income_tax.py")
    exec(
        "class IncomeTax:\n"
        "    def formula(self):\n"
        "        return 42.0\n"
        "formula = IncomeTax.formula\n",
        module.__dict__,
    )
    return module


def _register_variable_module(name: str, variables_dir: Path):
    module = _variable_module(name, variables_dir)
    sys.modules[name] = module
    return tuple(
        weakref.ref(value) for value in (module, module.IncomeTax, module.formula)
    )


def test_temporary_variable_modules_release_modules_classes_and_formulas(
    tmp_path,
) -> None:
    variables_dir = tmp_path / "variables"
    names = [f"741000{i}_-987654_income_tax" for i in range(6)]
    retained = []
    try:
        for name in names:
            with temporary_engine_variable_modules(variables_dir):
                retained.extend(_register_variable_module(name, variables_dir))
                assert sys.modules[name].IncomeTax().formula() == 42.0
            gc.collect()
            assert name not in sys.modules
            assert all(reference() is None for reference in retained)
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_temporary_variable_modules_preserve_existing_and_unrelated_modules(
    monkeypatch, tmp_path
) -> None:
    variables_dir = tmp_path / "variables"
    original_name = "7420001_-123_income_tax"
    original = _variable_module(original_name, variables_dir)
    outside_name = "7420002_-123_income_tax"
    outside = _variable_module(outside_name, tmp_path / "variables-other")
    ordinary_name = "slice_memory_fixture.income_tax"
    ordinary = _variable_module(ordinary_name, variables_dir)
    missing_file_name = "7420003_-123_income_tax"
    missing_file = ModuleType(missing_file_name)
    monkeypatch.setitem(sys.modules, original_name, original)

    with temporary_engine_variable_modules(variables_dir):
        monkeypatch.setitem(sys.modules, outside_name, outside)
        monkeypatch.setitem(sys.modules, ordinary_name, ordinary)
        monkeypatch.setitem(sys.modules, missing_file_name, missing_file)
        sys.modules[original_name] = _variable_module(original_name, variables_dir)
        assert sys.modules[original_name] is not original

    assert sys.modules[original_name] is original
    assert original.IncomeTax().formula() == 42.0
    assert sys.modules[outside_name] is outside
    assert sys.modules[ordinary_name] is ordinary
    assert sys.modules[missing_file_name] is missing_file


def test_temporary_variable_modules_clean_up_when_scoring_raises(tmp_path) -> None:
    variables_dir = tmp_path / "variables"
    name = "7430001_-123_income_tax"
    retained = []
    try:
        with pytest.raises(RuntimeError, match="fixture scoring failure"):
            with temporary_engine_variable_modules(variables_dir):
                retained.extend(_register_variable_module(name, variables_dir))
                raise RuntimeError("fixture scoring failure")
        gc.collect()
        assert name not in sys.modules
        assert all(reference() is None for reference in retained)
    finally:
        sys.modules.pop(name, None)


def test_temporary_variable_modules_keep_outer_scope_live(tmp_path) -> None:
    variables_dir = tmp_path / "variables"
    outer_name = "7440001_-123_income_tax"
    inner_name = "7440002_-123_income_tax"
    try:
        with temporary_engine_variable_modules(variables_dir):
            outer_refs = _register_variable_module(outer_name, variables_dir)
            with temporary_engine_variable_modules(variables_dir):
                inner_refs = _register_variable_module(inner_name, variables_dir)
            gc.collect()
            assert outer_name in sys.modules
            assert all(reference() is not None for reference in outer_refs)
            assert inner_name not in sys.modules
            assert all(reference() is None for reference in inner_refs)
        gc.collect()
        assert outer_name not in sys.modules
        assert all(reference() is None for reference in outer_refs)
    finally:
        sys.modules.pop(outer_name, None)
        sys.modules.pop(inner_name, None)


def test_scored_slices_do_not_accumulate_engine_variable_objects(
    monkeypatch, tmp_path
) -> None:
    """Use the actual slice scorer with an engine-free module-leaking seam."""
    module = _load_head_to_head_module()
    variables_dir = tmp_path / "variables"
    engine = ModuleType("policyengine_us")
    engine.CountryTaxBenefitSystem = SimpleNamespace(variables_dir=variables_dir)
    monkeypatch.setitem(sys.modules, "policyengine_us", engine)
    frame = _tiny_frame(measure_values=(100.0, 300.0))
    specs = tuple(_tiny_registry().specs)
    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", _fixture_materialize
    )

    def score(slice_index):
        return module._score_household_slice(
            frame,
            specs,
            np.asarray([slice_index % 2], dtype=np.int64),
            chunk_loss_weights=np.ones(len(specs), dtype=np.float64),
            artifact_name="fixture",
            chunk_label="chunk 5/5",
            slice_index=slice_index,
            slice_count=6,
            maximum_microsim_batch_size=1,
        )

    expected = [score(index) for index in range(2)]
    names = [f"745000{i}_-123_income_tax" for i in range(6)]
    retained = []
    scored = []

    def leaking_materialize(frame, specs, **kwargs):
        retained.extend(_register_variable_module(names[len(scored)], variables_dir))
        return _fixture_materialize(frame, specs, **kwargs)

    monkeypatch.setattr(
        module.release, "_materialize_target_frame_and_rows", leaking_materialize
    )
    try:
        for index, name in enumerate(names):
            scored.append(score(index))
            gc.collect()
            assert name not in sys.modules
            assert all(reference() is None for reference in retained)
            reference_score = expected[index % 2]
            for attribute in ("estimates", "targets", "scales"):
                np.testing.assert_array_equal(
                    getattr(scored[-1], attribute).view(np.uint64),
                    getattr(reference_score, attribute).view(np.uint64),
                )
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_temporary_variable_modules_clean_up_first_lazy_engine_import(
    monkeypatch, tmp_path
) -> None:
    """A fresh spawned worker imports the engine inside its first slice."""
    variables_dir = tmp_path / "variables"
    shared_system = SimpleNamespace()
    engine = ModuleType("policyengine_us")
    engine.CountryTaxBenefitSystem = SimpleNamespace(variables_dir=variables_dir)
    engine.Microsimulation = SimpleNamespace(
        default_tax_benefit_system_instance=shared_system
    )
    monkeypatch.delitem(sys.modules, "policyengine_us", raising=False)
    shared_name = f"{id(shared_system)}_-123_income_tax"
    shared_module = _variable_module(shared_name, variables_dir)
    transient_name = "7460001_-123_income_tax"
    try:
        with temporary_engine_variable_modules():
            monkeypatch.setitem(sys.modules, "policyengine_us", engine)
            monkeypatch.setitem(sys.modules, shared_name, shared_module)
            transient_refs = _register_variable_module(transient_name, variables_dir)
            assert sys.modules[transient_name].IncomeTax().formula() == 42.0

        gc.collect()
        assert sys.modules[shared_name] is shared_module
        assert shared_module.IncomeTax().formula() == 42.0
        assert transient_name not in sys.modules
        assert all(reference() is None for reference in transient_refs)
    finally:
        sys.modules.pop(transient_name, None)


def test_an_explicit_scope_spans_calls_and_closes_once(tmp_path) -> None:
    """The explicit scope removes what was registered between open and close."""
    variables_dir = tmp_path / "variables"
    name = "7470001_-123_income_tax"
    try:
        scope = EngineVariableModuleScope(variables_dir).open()
        retained = _register_variable_module(name, variables_dir)
        assert sys.modules[name].IncomeTax().formula() == 42.0
        scope.close()
        gc.collect()
        assert name not in sys.modules
        assert all(reference() is None for reference in retained)
        scope.close()  # Closing again does nothing.
    finally:
        sys.modules.pop(name, None)


def test_an_unclosed_scope_removes_nothing_when_it_is_collected(tmp_path) -> None:
    """A scope left open and dropped never removes a later scope's modules.

    A suspended ``temporary_engine_variable_modules`` generator would run its
    cleanup whenever the garbage collector closed it, removing modules that a
    later scope registered and still uses.
    """
    variables_dir = tmp_path / "variables"
    abandoned_name = "7480001_-123_income_tax"
    later_name = "7480002_-123_income_tax"
    try:
        abandoned = EngineVariableModuleScope(variables_dir).open()
        _register_variable_module(abandoned_name, variables_dir)
        del abandoned
        later = EngineVariableModuleScope(variables_dir).open()
        _register_variable_module(later_name, variables_dir)
        gc.collect()
        assert later_name in sys.modules
        assert abandoned_name in sys.modules
        later.close()
        assert later_name not in sys.modules
    finally:
        sys.modules.pop(abandoned_name, None)
        sys.modules.pop(later_name, None)


def test_closing_an_earlier_scope_keeps_a_later_open_scopes_modules(tmp_path) -> None:
    """Scopes may close out of order without removing a module still in use."""
    variables_dir = tmp_path / "variables"
    earlier_name = "7500001_-123_income_tax"
    later_name = "7500002_-123_income_tax"
    try:
        earlier = EngineVariableModuleScope(variables_dir).open()
        _register_variable_module(earlier_name, variables_dir)
        later = EngineVariableModuleScope(variables_dir).open()
        _register_variable_module(later_name, variables_dir)

        earlier.close()
        assert earlier_name not in sys.modules
        assert later_name in sys.modules

        later.close()
        assert later_name not in sys.modules
    finally:
        sys.modules.pop(earlier_name, None)
        sys.modules.pop(later_name, None)


def test_a_scope_collected_while_another_holds_the_lock_does_not_hang(
    monkeypatch, tmp_path
) -> None:
    """A suspended ``with`` scope in a reference cycle can be freed by a garbage
    collection that runs while another scope, in the same thread, holds the
    scopes' lock; its cleanup must not wait for that lock for ever."""
    import threading

    import microcosm.build.us_runtime.engine_lifecycle as lifecycle

    variables_dir = tmp_path / "variables"

    class Holder:
        pass

    holder = Holder()
    context = temporary_engine_variable_modules(variables_dir)
    context.__enter__()
    holder.context = context
    holder.itself = holder
    del holder, context

    real_registrations = lifecycle._registrations

    def collecting_registrations(directory):
        gc.collect()  # Frees the suspended scope while ``open`` holds the lock.
        return real_registrations(directory)

    monkeypatch.setattr(lifecycle, "_registrations", collecting_registrations)
    finished = threading.Event()

    def open_and_close() -> None:
        EngineVariableModuleScope(variables_dir).open().close()
        finished.set()

    thread = threading.Thread(target=open_and_close, daemon=True)
    thread.start()
    thread.join(10)
    assert finished.is_set()


def test_a_scope_closing_never_puts_back_a_module_another_scope_removed(
    monkeypatch, tmp_path
) -> None:
    """A garbage collection during one scope's close can free a suspended scope
    whose cleanup removes a module; the first scope must not then put it back."""
    import microcosm.build.us_runtime.engine_lifecycle as lifecycle

    variables_dir = tmp_path / "variables"
    name = "7520001_-123_income_tax"

    class Holder:
        pass

    try:
        holder = Holder()
        context = temporary_engine_variable_modules(variables_dir)
        context.__enter__()
        holder.context = context
        holder.itself = holder
        _register_variable_module(name, variables_dir)
        explicit = EngineVariableModuleScope(variables_dir).open()
        del holder, context

        real_registrations = lifecycle._registrations

        def registrations_then_collect(directory):
            found = real_registrations(directory)
            gc.collect()  # Frees the suspended scope, which removes the module.
            return found

        monkeypatch.setattr(lifecycle, "_registrations", registrations_then_collect)
        explicit.close()
        assert name not in sys.modules
    finally:
        sys.modules.pop(name, None)


def test_an_earlier_scope_closing_keeps_a_later_open_scopes_reregistered_module(
    tmp_path,
) -> None:
    """Core names modules after id(system), so a new system can take a dead one's
    name. An earlier scope's snapshot of the old module must not replace the
    module a later, still-open scope registered under that name."""
    variables_dir = tmp_path / "variables"
    name = "7530001_-123_income_tax"
    try:
        stale = _variable_module(name, variables_dir)
        sys.modules[name] = stale
        earlier = EngineVariableModuleScope(variables_dir).open()
        later = EngineVariableModuleScope(variables_dir).open()
        current = _variable_module(name, variables_dir)
        sys.modules[name] = current

        earlier.close()
        assert sys.modules[name] is current

        later.close()
        assert sys.modules[name] is stale
    finally:
        sys.modules.pop(name, None)


# policyengine-us 2.2.1's cache of rules pinned to earlier federal law, kept
# by New York's pre-2024 credit formulas (``policyengine_us.tools.pinned_tbs``).
_PINNED_RULES_MODULE = "policyengine_us.tools.pinned_tbs"


class _StandInSystem:
    """A tax-benefit system stand-in that, like the engine's, takes weak references."""

    simulation = None


def _stand_in_simulation(system, **branches) -> SimpleNamespace:
    return SimpleNamespace(
        tax_benefit_system=system,
        branches=dict(branches),
        baseline=None,
        parent_branch=None,
        populations={},
    )


def _install_pinned_rules_cache(monkeypatch, cache) -> ModuleType:
    module = ModuleType(_PINNED_RULES_MODULE)
    module._PINNED_TBS_CACHE = cache
    monkeypatch.setitem(sys.modules, _PINNED_RULES_MODULE, module)
    return module


def _pinned_entry(base: _StandInSystem) -> tuple:
    """An entry as policyengine-us 2.2.1 stores it: weak base, weak tree, clone."""
    clone = _StandInSystem()
    clone.simulation = base.simulation
    return (weakref.ref(base), weakref.ref(_StandInSystem()), clone)


def test_release_drops_rules_pinned_from_the_released_simulation_and_its_branches(
    monkeypatch,
) -> None:
    """A finished engine's pinned copy of the rules goes with it; others stay.

    The clone is held strongly by the cache entry and keeps the engine it was
    made in through its copied ``simulation`` attribute, so the entry has to
    go for either to be freed. A live engine's entry stays, so its next lookup
    still finds its copy.
    """
    own_system, branch_system, baseline_system, live_system = (
        _StandInSystem() for _ in range(4)
    )
    branch = _stand_in_simulation(branch_system)
    simulation = _stand_in_simulation(own_system, pre_tcja_ctc=branch)
    simulation.baseline = _stand_in_simulation(baseline_system)
    branch.parent_branch = simulation
    simulation.baseline.parent_branch = simulation
    # A clone copies its base system's ``simulation``: the engine it was made in.
    own_system.simulation = simulation
    branch_system.simulation = branch
    baseline_system.simulation = simulation.baseline
    live_simulation = _stand_in_simulation(live_system)
    live_system.simulation = live_simulation
    own_entry = _pinned_entry(own_system)
    cache = {
        "ny_pre_tcja_ctc": own_entry,
        "from_a_branch": _pinned_entry(branch_system),
        "from_the_baseline_branch": _pinned_entry(baseline_system),
        # policyengine-us 2.88.6 holds every part of an entry weakly.
        "weak_only": (
            weakref.ref(own_system),
            weakref.ref(_StandInSystem()),
            weakref.WeakValueDictionary(),
            weakref.ref(own_entry[2]),
        ),
        "from_a_live_engine": _pinned_entry(live_system),
    }
    live_entry = cache["from_a_live_engine"]
    clone_reference = weakref.ref(own_entry[2])
    own_system_reference = weakref.ref(own_system)
    _install_pinned_rules_cache(monkeypatch, cache)
    del own_entry

    release_engine_simulation(simulation)

    assert cache == {"from_a_live_engine": live_entry}
    del simulation, branch, own_system, branch_system, baseline_system
    gc.collect()
    assert clone_reference() is None
    assert own_system_reference() is None


def test_release_drops_rules_pinned_in_branches_a_formula_already_removed(
    monkeypatch,
) -> None:
    """A copy made in a branch that is no longer in ``branches`` goes too.

    policyengine-us's marginal tax rate formula makes a branch for each of
    its first ``marginal_tax_rate_adults`` adults (``mtr_for_adult_1``, ...),
    computes household income in it (reaching New York's pinned lookup) and
    deletes the branch, so the release never walks that branch's system. The copy's
    ``simulation`` names the deleted branch, whose ``parent_branch`` leads to
    the released simulation, directly or through a walked branch.
    """
    own_system, kept_branch_system = _StandInSystem(), _StandInSystem()
    kept_branch = _stand_in_simulation(kept_branch_system)
    simulation = _stand_in_simulation(own_system, kept=kept_branch)
    kept_branch.parent_branch = simulation
    own_system.simulation = simulation
    kept_branch_system.simulation = kept_branch

    def deleted_branch_of(parent) -> _StandInSystem:
        system = _StandInSystem()
        deleted = _stand_in_simulation(system)
        deleted.parent_branch = parent
        system.simulation = deleted
        return system

    looping_system = _StandInSystem()
    looping_simulation = _stand_in_simulation(looping_system)
    looping_simulation.parent_branch = looping_simulation
    looping_system.simulation = looping_simulation
    finished_base = deleted_branch_of(simulation)
    cache = {
        "deleted_branch": _pinned_entry(deleted_branch_of(simulation)),
        "deleted_branch_of_a_branch": _pinned_entry(deleted_branch_of(kept_branch)),
        # A base already collected: the clone still names where it was made.
        "dead_base_made_here": _pinned_entry(finished_base),
        "unrelated_with_a_parent_loop": _pinned_entry(looping_system),
    }
    finished_base.simulation.tax_benefit_system = None
    del finished_base
    gc.collect()
    assert cache["dead_base_made_here"][0]() is None
    unrelated_entry = cache["unrelated_with_a_parent_loop"]
    _install_pinned_rules_cache(monkeypatch, cache)

    release_engine_simulation(simulation)

    assert cache == {"unrelated_with_a_parent_loop": unrelated_entry}


def test_release_drops_rules_pinned_in_a_simulation_without_a_system(
    monkeypatch,
) -> None:
    """The match by where a copy was made does not need a walked system."""
    simulation = _stand_in_simulation(None)
    base = _StandInSystem()
    base.simulation = simulation
    cache = {"made_here": _pinned_entry(base)}
    _install_pinned_rules_cache(monkeypatch, cache)

    release_engine_simulation(simulation)

    assert cache == {}


class _ClonePropertyRaises:
    """A clone whose ``simulation`` attribute raises when read."""

    @property
    def simulation(self):
        raise RuntimeError("an engine attribute that raises")


def _caches_the_release_leaves_alone(case: str, live_simulation):
    """A fresh cache of each shape the release must not change.

    ``live_simulation`` is an engine that is not being released.
    """
    dead_base = _StandInSystem()
    dead_base.simulation = live_simulation
    dead_entry = _pinned_entry(dead_base)
    del dead_base
    live_base = _StandInSystem()
    collected_clone = _StandInSystem()
    dead_proxy = weakref.proxy(collected_clone)
    del collected_clone
    return {
        "no-cache-attribute": None,
        "cache-not-a-dict": [("ny_pre_tcja_ctc",)],
        "unrecognised-or-dead-entries": {
            "not_a_tuple": ["entry"],
            "empty": (),
            "not_weak": ("base", "tree", "clone"),
            "dead_base_made_elsewhere": dead_entry,
        },
        "clones-that-raise": {
            "dead_proxy": (weakref.ref(live_base), None, dead_proxy),
            "raising_attribute": (
                weakref.ref(live_base),
                None,
                _ClonePropertyRaises(),
            ),
            # Not an entry the release recognises; it keeps the base alive.
            "holds_the_live_base": live_base,
        },
    }[case]


@pytest.mark.parametrize(
    "case",
    [
        "no-cache-attribute",
        "cache-not-a-dict",
        "unrecognised-or-dead-entries",
        "clones-that-raise",
    ],
)
def test_release_leaves_pinned_rules_caches_it_does_not_recognise_alone(
    monkeypatch, case
) -> None:
    """Other engine versions and stand-ins pass through unchanged."""
    system = _StandInSystem()
    simulation = _stand_in_simulation(system)
    system.simulation = simulation
    live_system = _StandInSystem()
    live_simulation = _stand_in_simulation(live_system)
    live_system.simulation = live_simulation
    cache = _caches_the_release_leaves_alone(case, live_simulation)
    module = _install_pinned_rules_cache(monkeypatch, cache)
    if cache is None:
        del module._PINNED_TBS_CACHE
    before = None if cache is None else type(cache)(cache)

    release_engine_simulation(simulation)

    if cache is None:
        assert not hasattr(module, "_PINNED_TBS_CACHE")
    else:
        assert cache == before


def test_release_without_the_engines_pinned_rules_module(monkeypatch) -> None:
    """An engine-free process, or an engine without the cache, needs nothing."""
    monkeypatch.delitem(sys.modules, _PINNED_RULES_MODULE, raising=False)
    system = _StandInSystem()
    simulation = _stand_in_simulation(system)
    system.simulation = simulation

    release_engine_simulation(simulation)

    assert system.simulation is None
    assert _PINNED_RULES_MODULE not in sys.modules
