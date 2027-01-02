"""A stand-in preparation of the views that ACS local take-up stages run an
engine on.

The release tool's take-up engine callables, and the SNAP take-up stage,
build a view of the donor households, then one of the ACS households, and
prepare each view before an engine runs on it: the preparation drops the
columns the engine computes and fills reviewed nulls.
:class:`EngineViewPreparations` stands in for that preparation. It records
whether the view it was given is still in memory when an engine runs.
"""

from __future__ import annotations

import weakref

from microcosm.frame import Frame

__all__ = ["EngineViewPreparations"]

_PREPARED = "prepared_for_the_engine"


class EngineViewPreparations:
    """Prepares views, and checks the ones its engine callables are given."""

    def __init__(self) -> None:
        self.households: list[int] = []
        self.engine_runs = 0
        self._unprepared_tables: list[weakref.ref] = []

    def prepare(self, view: Frame) -> Frame:
        """The view with a marker column on a new household table."""

        assert _PREPARED not in view.table("household")
        self.households.append(view.n("household"))
        self._unprepared_tables.append(weakref.ref(view._tables["household"]))
        return view.with_columns("household", **{_PREPARED: True})

    def checked(self, engine_callable):
        """``engine_callable``, called only with a prepared view, and only once
        the view it was prepared from has been freed."""

        def run(view: Frame, *arguments, **keywords):
            assert _PREPARED in view.table("household")
            assert view.n("household") == self.households[-1]
            assert [table() for table in self._unprepared_tables] == [None] * len(
                self._unprepared_tables
            )
            self.engine_runs += 1
            return engine_callable(view, *arguments, **keywords)

        return run
