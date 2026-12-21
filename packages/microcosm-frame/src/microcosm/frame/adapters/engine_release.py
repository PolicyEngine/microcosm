"""Release finished engine simulations, and collect garbage between batches.

US and UK builds run policyengine simulations one after another: batches of
households, measure blocks, reforms and post-export scoring. Each finished
simulation is released here before the next one is built, so one engine's
arrays are held at a time (microcosm#456). The frame's batch runner
(:mod:`.engine_population`), the UK measure resolver and its measure step, the
UK comparison with the published build, and the US household batches, reform
validation and release tools all use it. UK reform validation only collects
here: its reformed copy shares the current-law simulation's ``baseline``,
which the next reform still reads.

policyengine-core keeps a finished simulation's multi-GB object graph
reachable long after the builder drops its last name for it:

- every construction sets ``tax_benefit_system.simulation = <sim>`` — for
  non-reform simulations that pins the sim to the *immortal* shared
  ``default_tax_benefit_system_instance``;
- reform simulations clone a ``baseline`` branch whose
  ``parent_branch``/``branches`` links form cycles, and whose holder storage
  *copies* every input array;
- ``self.calc = self.calculate`` stores a bound method on the instance — a
  guaranteed self-cycle on every simulation.

policyengine-us 2.2.1 adds one more holder: the module-level cache of rules
pinned to earlier federal law that New York's credit formulas fill, whose
entries keep the engine they were made in (see :func:`_drop_pinned_rule_copies`).
The release does nothing there when ``policyengine_us.tools.pinned_tbs`` is not
loaded, as in a UK build, and never imports it.

Cyclic graphs are invisible to a batch loop's cheap per-batch ``gc.collect(0)``
once anything promotes them past generation 0, and CPython throttles full
collections against the build's multi-GB long-lived heap — the measured result
was unbounded accumulation (~2.5 GB/min) through the dense target
materializations. :func:`release_engine_simulation` frees the array mass by
*refcount* instead: it drops holder maps, dataset references, and branch
links, and severs the backrefs, so only a small cyclic skeleton is left for
ordinary collection.

Every access is defensive (``getattr``/instance-dict checks): the helper runs
against engine versions that may drift and against test stubs — releasing
less is survivable, raising mid-build is not. It must never be the thing that
kills an 8-hour run.

:func:`automatic_gc_suspended`, :func:`collect_batch_garbage` and
:func:`collect_pass_garbage` are the garbage-collection pattern of a batch
loop: no automatic collection inside a batch, a youngest-generation collection
after it, and one full collection when the pass ends.
:func:`one_pass_garbage_collection` runs several calls of a pass function as
one pass, with one full collection at the end.

This module imports no engine, and nothing from ``microcosm.build``.
"""

from __future__ import annotations

import gc
import sys
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = [
    "automatic_gc_suspended",
    "collect_batch_garbage",
    "collect_pass_garbage",
    "one_pass_garbage_collection",
    "release_engine_simulation",
]


#: Instance attributes whose only post-mortem job is to keep big object
#: graphs alive: the (multi-year) dataset tables, memoized short-path results,
#: the tracer's recorded calculations, and the ``calc``/``df`` bound-method
#: self-cycles.
_SEVERED_ATTRIBUTES = ("dataset", "_fast_cache", "tracer", "calc", "df")


def _sever_existing_attribute(target: Any, name: str) -> None:
    """Set ``target.<name> = None`` only when the instance itself carries it."""
    instance_dict = getattr(target, "__dict__", None)
    if not isinstance(instance_dict, dict) or name not in instance_dict:
        return
    try:
        setattr(target, name, None)
    except AttributeError:  # pragma: no cover - read-only stub attribute
        pass


#: The policyengine-us module whose ``_PINNED_TBS_CACHE`` holds the systems
#: that New York's credit formulas pin to earlier federal rules.
_PINNED_RULES_MODULE = "policyengine_us.tools.pinned_tbs"


#: How many ``parent_branch`` links :func:`_made_in_released_simulation`
#: follows from the simulation a pinned copy was made in. policyengine-us formulas
#: branch at most a few levels deep; the bound only guards against a cycle.
_MAXIMUM_BRANCH_DEPTH = 64


def _made_in_released_simulation(clone: Any, simulations: list[Any]) -> bool:
    """Whether ``clone`` was made in one of ``simulations`` or a branch of one.

    Core's ``TaxBenefitSystem.clone`` copies the ``simulation`` attribute, so a
    pinned copy names the simulation its lookup ran in. That may be a branch a
    formula has already removed from ``branches`` (policyengine-us's marginal
    tax rate formula makes a branch for each of its first
    ``marginal_tax_rate_adults`` adults, computes household income in it and
    deletes it), which the release walk never reaches; its ``parent_branch``
    still leads to the simulation it was made from.

    An attribute read that raises (a dead weak proxy, or a property of another
    engine version) answers ``False``: the entry is left alone.
    """
    try:
        current = getattr(clone, "simulation", None)
        for _ in range(_MAXIMUM_BRANCH_DEPTH):
            if current is None:
                return False
            if any(current is simulation for simulation in simulations):
                return True
            current = getattr(current, "parent_branch", None)
    except Exception:
        return False
    return False


def _drop_pinned_rule_copies(systems: list[Any], simulations: list[Any]) -> None:
    """Remove the pinned-rules cache entries made in released simulations.

    In policyengine-us 2.2.1, New York's pre-2024 child tax credit formulas
    (``ny_ctc_pre_2024_eligible`` and ``ny_ctc_pre_2024``, from 2018 except
    2025-2027) and its 2021 EITC (``ny_eitc``) recompute federal credits under
    earlier rules through ``policyengine_us.tools.pinned_tbs``. A lookup that
    misses clones the simulation's whole tax-benefit system and stores
    ``(weak reference to that system, weak reference to its parameter tree,
    clone)`` under the pin's name in the module-level ``_PINNED_TBS_CACHE``.
    The clone is held strongly, and core's ``TaxBenefitSystem.clone`` copies
    the ``simulation`` attribute into it. So the entry keeps the finished
    engine alive and, through the engine's system, that system's parameter
    tree, variables and rule modules, until another engine's lookup replaces
    the entry: about 1.3 GiB after a reform pass, 0.5 GiB after a baseline
    pass.

    ``systems`` and ``simulations`` are what the release walked. An entry is
    removed when its first item is a weak reference to one of ``systems``, or
    when its clone was made in one of ``simulations`` or in a branch of one
    that a formula removed from ``branches``
    (:func:`_made_in_released_simulation`). A lookup reuses an entry only for
    the same system object it was pinned from, and each policyengine-us
    simulation and branch gets a system object of its own, so no later engine
    can reuse a removed entry and no scored value changes. (Were a system
    shared by a simulation still running, its next lookup would clone again,
    as any miss does.) An entry whose base system is already collected is
    still removed when its clone was made in a released simulation. Entries
    made elsewhere, dead or not, a missing cache, a cache that is not a dict
    and entries without a weak reference first are left alone. The module is
    not imported here.

    policyengine-us 2.88.6 holds every part of an entry weakly
    (PolicyEngine/policyengine-us#10550). Its entries are matched by their
    first item the same way, and removing them frees nothing. Remove this
    when the US engine pin reaches 2.88.6.
    """
    module = sys.modules.get(_PINNED_RULES_MODULE)
    cache = getattr(module, "_PINNED_TBS_CACHE", None)
    if not (systems or simulations) or not isinstance(cache, dict):
        return
    for pin_name, entry in tuple(cache.items()):
        if not isinstance(entry, tuple) or not entry:
            continue
        base_reference = entry[0]
        if not isinstance(base_reference, weakref.ReferenceType):
            continue
        base = base_reference()
        pinned_from_a_released_system = base is not None and any(
            base is system for system in systems
        )
        clone = entry[2] if len(entry) > 2 else None
        if (
            pinned_from_a_released_system
            or _made_in_released_simulation(clone, simulations)
        ) and cache.get(pin_name) is entry:
            del cache[pin_name]


def release_engine_simulation(simulation: Any) -> None:
    """Release a finished engine simulation's retained state.

    Walks the simulation and every branch clone reachable from it
    (``branches`` values, ``baseline``), and for each:

    - clears every population's holder map (the array mass — freed by
      refcount, no cyclic collection needed);
    - severs population → simulation backrefs;
    - severs the tax-benefit system's ``simulation`` backref *if it points at
      the simulation being released* (never unconditionally: the shared
      class-level system instance may already belong to a newer, live
      simulation);
    - drops dataset/tracer/bound-method attributes that only extend the
      graph's lifetime.

    Then it removes the entries policyengine-us's pinned-rules cache holds for
    copies made in those simulations, or in branches of them that a formula
    already removed (:func:`_drop_pinned_rule_copies`).

    Safe to call on stubs and doubles: only attributes the object actually
    carries are touched. Idempotent.
    """
    stack = [simulation]
    seen: set[int] = set()
    released_systems: list[Any] = []
    released_simulations: list[Any] = []
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        released_simulations.append(current)

        branches = getattr(current, "branches", None)
        if isinstance(branches, dict):
            stack.extend(branches.values())
            branches.clear()
        baseline = getattr(current, "baseline", None)
        if baseline is not None and not isinstance(baseline, type):
            stack.append(baseline)
        _sever_existing_attribute(current, "baseline")
        _sever_existing_attribute(current, "parent_branch")

        populations = getattr(current, "populations", None)
        if isinstance(populations, dict):
            for population in populations.values():
                holders = getattr(population, "_holders", None)
                if isinstance(holders, dict):
                    holders.clear()
                _sever_existing_attribute(population, "simulation")
            populations.clear()

        tax_benefit_system = getattr(current, "tax_benefit_system", None)
        if tax_benefit_system is not None:
            released_systems.append(tax_benefit_system)
        if (
            tax_benefit_system is not None
            and getattr(tax_benefit_system, "simulation", None) is current
        ):
            try:
                tax_benefit_system.simulation = None
            except AttributeError:  # pragma: no cover - read-only stub
                pass

        for attribute in _SEVERED_ATTRIBUTES:
            _sever_existing_attribute(current, attribute)

    _drop_pinned_rule_copies(released_systems, released_simulations)


def collect_batch_garbage() -> None:
    """Keep batch loops tidy without traversing the full object graph."""

    gc.collect(0)


def collect_pass_garbage() -> None:
    """Full collection when a batched pass ends (microcosm#456).

    ``release_engine_simulation`` frees each batch's array mass by refcount,
    but the residual simulation skeletons are cyclic, and anything promoted
    past generation 0 is invisible to :func:`collect_batch_garbage` forever —
    CPython's own full collections are throttled against the build's multi-GB
    long-lived heap, so without an explicit sweep the skeletons accumulate
    for the run's lifetime. One full collection per pass (a target family,
    an input stage) is cheap next to the pass's engine work. Inside
    :func:`one_pass_garbage_collection` it leaves the collection to the end.
    """

    if _PASS_GARBAGE_DEFERRED:
        return
    gc.collect()


#: While set, :func:`collect_pass_garbage` leaves the full collection to
#: :func:`one_pass_garbage_collection`.
_PASS_GARBAGE_DEFERRED = False


@contextmanager
def one_pass_garbage_collection() -> Iterator[None]:
    """Run the pass calls inside as one pass: one full collection at the end.

    A reuse of an earlier pass (``microcosm.build.household_pass_reuse``)
    calls the pass function once per batch of households it reruns, and each
    call ends with :func:`collect_pass_garbage`; a full pass collects once.
    Nested uses collect once, when the outermost ends, also after an
    exception.
    """

    global _PASS_GARBAGE_DEFERRED
    already_deferred = _PASS_GARBAGE_DEFERRED
    _PASS_GARBAGE_DEFERRED = True
    try:
        yield
    finally:
        _PASS_GARBAGE_DEFERRED = already_deferred
        if not already_deferred:
            gc.collect()


@contextmanager
def automatic_gc_suspended() -> Iterator[None]:
    """Avoid surprise full-graph cyclic GC inside memory-heavy PE batches."""

    was_enabled = gc.isenabled()
    if was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
