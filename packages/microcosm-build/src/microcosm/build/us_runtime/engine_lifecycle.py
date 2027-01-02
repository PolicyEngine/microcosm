"""Remove the variable modules US engine systems register, once a scope ends.

policyengine-core registers every variable module it loads for a tax-benefit
system in ``sys.modules`` and never removes it, so each reform system built
in a run keeps its modules, classes and formula globals for the rest of the
run. :func:`temporary_engine_variable_modules` and
:class:`EngineVariableModuleScope` remove the registrations made in a scope
once the scope ends.

The release of a finished simulation (microcosm#456) is in
:mod:`microcosm.frame.adapters.engine_release`, which the UK build uses too.
"""

from __future__ import annotations

import sys
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

__all__ = [
    "EngineVariableModuleScope",
    "temporary_engine_variable_modules",
]


def _loaded_variables_dir() -> str | Path | None:
    engine = sys.modules.get("policyengine_us")
    system_cls = getattr(engine, "CountryTaxBenefitSystem", None)
    return getattr(system_cls, "variables_dir", None)


def _registrations(directory: Path | None) -> dict[str, ModuleType]:
    """Core's per-system variable-module registrations under ``directory``."""
    found = {}
    for name, module in tuple(sys.modules.items()):
        parts = name.split("_", 2)
        if (
            len(parts) != 3
            or not parts[0].isdigit()
            or not parts[1].removeprefix("-").isdigit()
            or not isinstance(module, ModuleType)
        ):
            continue
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            continue
        path = Path(filename).absolute()
        if parts[2] == path.stem and (
            directory is None or path.is_relative_to(directory)
        ):
            found[name] = module
    return found


# Scopes opened and not yet closed, oldest first, as weak references: a scope
# dropped without closing stops counting once it is collected.
_OPEN_SCOPES: list[weakref.ref[EngineVariableModuleScope]] = []
# Reentrant: a garbage collection that frees a suspended
# ``temporary_engine_variable_modules`` scope runs its ``close`` in whichever
# thread is running, possibly one that holds this lock inside ``open``.
_OPEN_SCOPES_LOCK = threading.RLock()


class EngineVariableModuleScope:
    """Remove Core's variable-module registrations made between open and close.

    The explicit form of :func:`temporary_engine_variable_modules`, for a scope
    that spans several calls: post-export scoring builds a reform's system on
    the reform's first key and closes the scope when its consumer moves on. A
    suspended context manager would run its cleanup whenever the garbage
    collector closed it, at an arbitrary later moment, and remove modules a
    later scope registered and still uses. A scope left unclosed here does
    nothing when collected; its modules simply stay registered, as they would
    without it. ``close`` does nothing the second time.

    Scopes may close in any order. A registration belongs to the most recently
    opened scope that is still open when it is made: a scope that closes
    removes what was registered since it opened, except what was registered
    after a later, still-open scope opened, which that scope removes when it
    closes. An entry that existed when the scope opened is put back only if
    the scope is the latest open one and the entry is still registered (Core
    reused a dead system's id and overwrote it); otherwise the later scope,
    whose snapshot holds it too, decides.
    """

    def __init__(self, variables_dir: str | Path | None = None) -> None:
        self._variables_dir = variables_dir
        self._previous: dict[str, ModuleType] | None = None
        self._closed = False

    def open(self) -> EngineVariableModuleScope:
        """Take the snapshot of registrations that ``close`` keeps."""
        if self._previous is not None or self._closed:
            raise RuntimeError("An engine variable module scope opens only once.")
        initial_directory = self._variables_dir or _loaded_variables_dir()
        directory = (
            None if initial_directory is None else Path(initial_directory).absolute()
        )
        with _OPEN_SCOPES_LOCK:
            self._previous = _registrations(directory)
            _OPEN_SCOPES.append(weakref.ref(self))
        return self

    def _first_later_open_scope_snapshot(self) -> dict[str, ModuleType] | None:
        """The snapshot of the oldest scope opened after this one and still open."""
        later = False
        snapshot = None
        # A copy: a close that a garbage collection runs from in here may change
        # the list.
        for reference in tuple(_OPEN_SCOPES):
            scope = reference()
            if scope is self:
                later = True
            elif (
                later
                and snapshot is None
                and scope is not None
                and scope._previous is not None
            ):
                snapshot = scope._previous
        _OPEN_SCOPES[:] = [
            reference
            for reference in _OPEN_SCOPES
            if reference() is not None and reference() is not self
        ]
        return snapshot

    def close(self) -> None:
        """Remove the registrations made since ``open``, except the shared system's."""
        with _OPEN_SCOPES_LOCK:
            previous, self._previous = self._previous, None
            if self._closed or previous is None:
                self._closed = True
                return
            self._closed = True
            later_snapshot = self._first_later_open_scope_snapshot()
            self._remove_since(previous, later_snapshot)

    def _remove_since(
        self,
        previous: dict[str, ModuleType],
        later_snapshot: dict[str, ModuleType] | None,
    ) -> None:
        final_directory = self._variables_dir or _loaded_variables_dir()
        if final_directory is None:
            return
        # The first slice may import the engine lazily. Its newly built shared
        # default system remains live for every later simulation; retain those
        # registrations along with the entry snapshot.
        engine = sys.modules.get("policyengine_us")
        simulation_cls = getattr(engine, "Microsimulation", None)
        shared_system = getattr(
            simulation_cls, "default_tax_benefit_system_instance", None
        )
        shared_prefix = f"{id(shared_system)}_"
        for name in _registrations(Path(final_directory).absolute()):
            if name in previous:
                if later_snapshot is not None:
                    # A later open scope's snapshot holds it too; it decides.
                    continue
                current = sys.modules.get(name)
                # Not if another scope removed it meanwhile (a garbage
                # collection can close one in the middle of this loop).
                if current is not None and current is not previous[name]:
                    sys.modules[name] = previous[name]
            elif later_snapshot is not None and name not in later_snapshot:
                # Registered after a still-open later scope opened.
                continue
            elif shared_system is None or not name.startswith(shared_prefix):
                sys.modules.pop(name, None)


@contextmanager
def temporary_engine_variable_modules(
    variables_dir: str | Path | None = None,
) -> Iterator[None]:
    """Release Core's transient variable-module registrations after scoring.

    Core's ``TaxBenefitSystem.add_variables_from_file`` registers each module
    as ``<system id>_<path hash>_<file stem>`` in ``sys.modules`` and never
    removes it. Rebuilding metadata/reform systems for independent slices
    therefore retains their modules, classes, and formula globals forever.

    Keep registrations available throughout the calculation (including
    engine source inspection), then remove only this scope's registrations
    under the US variable directory. Shared systems' pre-existing modules
    and normal imports remain registered. Restore a pre-existing entry if
    Core reused a dead system's id and overwrote it. No policy or simulation
    cache, formula, or scored value is changed.

    The default discovers an already imported US engine, so importing this
    helper remains engine-free. An explicit directory supports stand-ins.
    Use only around a completed slice whose engine objects do not escape; for
    a scope that spans calls, use :class:`EngineVariableModuleScope`.
    """

    scope = EngineVariableModuleScope(variables_dir).open()
    try:
        yield
    finally:
        scope.close()
