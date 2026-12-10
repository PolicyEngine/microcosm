"""Keep full garbage collections in a long pytest run from rescanning old objects.

A pytest process that has collected the engine-free tests already tracks about
2.7 million objects: the packaged country specs that test modules load while
they are collected, the imported modules and pytest's own items. Every full
collection, ``gc.collect()``, scans all of them, which takes about half a
second. Code under test that collects after each batch or request did so
hundreds of times in one test (microcosm#2006).

With ``--freeze-objects-between-files``, each test file starts by collecting
garbage and then moving every object still alive out of the collector's scans
(``gc.freeze()``), before the file's fixtures are set up. A full collection
during the file then scans only the objects created since the file started.
Garbage the file creates is collected as before. An object that was alive when
a file started and later becomes part of an unreachable cycle is not collected
until the session ends.

``gc.get_referrers()`` and ``gc.get_objects()`` leave frozen objects out, so
while the option is on both first return every frozen object to the collector
(``gc.unfreeze()``), and the next test file freezes them again. A test that
asks what refers to an object therefore still finds a module-level cache that
existed before its file started.

Hypothesis creates its own random generator in the first Hypothesis test of a
process and lists that generator's referrers once, which would unfreeze every
object for the rest of that file. The option has Hypothesis do that before the
first freeze instead.
"""

from __future__ import annotations

import functools
import gc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

OPTION = "--freeze-objects-between-files"
_PLUGIN_NAME = "freeze-objects-between-files"


class FreezeObjectsBetweenFiles:
    """Freeze the objects alive at the start of each test file."""

    def __init__(self) -> None:
        self._current_file: Path | None = None
        self._original_get_referrers = gc.get_referrers
        self._original_get_objects = gc.get_objects

    def install(self) -> None:
        """Make the collector's object listings include frozen objects."""

        gc.get_referrers = _with_frozen_objects_visible(self._original_get_referrers)
        gc.get_objects = _with_frozen_objects_visible(self._original_get_objects)

    def uninstall(self) -> None:
        """Restore the listings and return every frozen object to the collector."""

        gc.get_referrers = self._original_get_referrers
        gc.get_objects = self._original_get_objects
        gc.unfreeze()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        # The previous file's module fixtures were torn down with its last
        # test, and this file's are set up after this hook.
        if item.path == self._current_file:
            return
        self._current_file = item.path
        gc.collect()
        gc.freeze()


def _with_frozen_objects_visible(
    list_objects: Callable[..., Any],
) -> Callable[..., Any]:
    @functools.wraps(list_objects)
    def list_objects_including_frozen(*args: Any, **kwargs: Any) -> Any:
        gc.unfreeze()
        listed = list_objects(*args, **kwargs)
        # This function's own argument tuple holds the objects it was passed,
        # so it refers to them. The listing functions leave their own
        # arguments out, and so does this one.
        return [
            listed_object
            for listed_object in listed
            if listed_object is not args and listed_object is not kwargs
        ]

    return list_objects_including_frozen


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        action="store_true",
        default=False,
        help=(
            "at the start of each test file, collect garbage and freeze every "
            "object still alive (gc.freeze), so full collections during the "
            "file scan only the objects it created"
        ),
    )


def _register_hypothesis_generator() -> None:
    """Have Hypothesis create and register its random generator now.

    Registering lists the generator's referrers (``gc.get_referrers()``) the
    first time only; done after a freeze, that listing would unfreeze every
    object until the next file.
    """

    try:
        from hypothesis.internal.entropy import deterministic_PRNG
    except ImportError:
        return
    with deterministic_PRNG():
        pass


def pytest_configure(config: pytest.Config) -> None:
    if not config.getoption(OPTION):
        return
    _register_hypothesis_generator()
    plugin = FreezeObjectsBetweenFiles()
    plugin.install()
    config.pluginmanager.register(plugin, _PLUGIN_NAME)


def pytest_unconfigure(config: pytest.Config) -> None:
    plugin = config.pluginmanager.get_plugin(_PLUGIN_NAME)
    if plugin is None:
        return
    config.pluginmanager.unregister(plugin)
    plugin.uninstall()
