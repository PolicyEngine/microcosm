"""``--freeze-objects-between-files``: what a test file's collections scan.

Each check runs its own pytest session in a subprocess, so freezing objects
never touches the session running these tests.
"""

from __future__ import annotations

import gc

import pytest

from test_support.freeze_objects_between_files import (
    OPTION,
    FreezeObjectsBetweenFiles,
)
from test_support.paths import paths_for

pytest_plugins = ["pytester"]

_ROOT = paths_for("microcosm-build").repository
_PLUGIN = "test_support.freeze_objects_between_files"


@pytest.fixture
def run_session(pytester, monkeypatch):
    """Run the inner test files in a subprocess, optionally with the option."""

    monkeypatch.setenv("PYTHONPATH", str(_ROOT))

    def run(*, freeze: bool = True):
        arguments = ["-p", _PLUGIN, "-p", "no:cacheprovider"]
        if freeze:
            arguments.append(OPTION)
        return pytester.runpytest_subprocess(*arguments)

    return run


def test_a_file_starts_with_the_objects_alive_before_it_frozen(
    pytester, run_session
) -> None:
    pytester.makepyfile(
        test_module_objects="""
        import gc

        ALIVE_AT_IMPORT = [[index] for index in range(5000)]

        def test_the_module_objects_are_frozen():
            assert gc.get_freeze_count() >= len(ALIVE_AT_IMPORT)
        """
    )

    run_session().assert_outcomes(passed=1)
    run_session(freeze=False).assert_outcomes(failed=1)


def test_garbage_made_during_a_file_is_still_collected(pytester, run_session) -> None:
    pytester.makepyfile(
        test_cycle="""
        import gc
        import weakref

        class Node:
            pass

        def test_a_cycle_made_in_the_test_is_collected():
            first, second = Node(), Node()
            first.other, second.other = second, first
            released = weakref.ref(first)
            del first, second
            gc.collect()
            assert released() is None
        """
    )

    run_session().assert_outcomes(passed=1)


def test_listings_include_objects_frozen_before_the_file(pytester, run_session) -> None:
    pytester.makepyfile(
        test_listings="""
        import gc

        class Holder:
            pass

        CACHE = {"seed": Holder()}

        def test_a_module_cache_is_listed():
            held = Holder()
            CACHE["held"] = held
            assert any(referrer is CACHE for referrer in gc.get_referrers(held))
            assert any(listed is CACHE for listed in gc.get_objects())
        """
    )

    run_session().assert_outcomes(passed=1)


def test_a_listing_of_referrers_holds_no_argument_of_its_own(
    pytester, run_session
) -> None:
    """A test that something holds no reference to an object still passes."""

    pytester.makepyfile(
        test_referrers="""
        import gc
        import inspect

        class Holder:
            pass

        def test_only_the_holder_refers_to_the_object():
            held = Holder()
            holder = [held]
            referrers = [
                referrer
                for referrer in gc.get_referrers(held)
                if not inspect.isframe(referrer)
            ]
            assert referrers == [holder]
        """
    )

    run_session().assert_outcomes(passed=1)
    run_session(freeze=False).assert_outcomes(passed=1)


def test_a_hypothesis_test_runs_with_the_objects_frozen(pytester, run_session) -> None:
    # A derandomized test is the first Hypothesis test of the process, so
    # Hypothesis creates its generator here and lists the generator's
    # referrers; done inside the file, that would unfreeze every object.
    pytester.makepyfile(
        test_hypothesis_examples="""
        import gc

        from hypothesis import given, settings, strategies

        @settings(derandomize=True)
        @given(strategies.integers())
        def test_examples_run_with_the_objects_frozen(value):
            assert gc.get_freeze_count() > 0
        """
    )

    run_session().assert_outcomes(passed=1)


def test_the_next_file_freezes_again_after_a_listing(pytester, run_session) -> None:
    pytester.makepyfile(
        test_a_lists="""
        import gc

        def test_a_listing_unfreezes_every_object():
            assert gc.get_freeze_count() > 0
            gc.get_referrers(object())
            assert gc.get_freeze_count() == 0
        """,
        test_b_after="""
        import gc

        def test_the_next_file_starts_frozen():
            assert gc.get_freeze_count() > 0
        """,
    )

    run_session().assert_outcomes(passed=2)


def test_garbage_from_the_previous_file_is_collected_before_the_freeze(
    pytester, run_session
) -> None:
    # Automatic collection is off, so only the freeze step's own collection
    # can free the first file's cycle before the second file starts.
    pytester.makeconftest(
        """
        import gc

        gc.disable()
        """
    )
    pytester.makepyfile(
        released="""
        RELEASED = []
        """,
        test_a_cycle="""
        import weakref

        import pytest

        import released

        class Node:
            pass

        @pytest.fixture(scope="module")
        def cycle():
            first, second = Node(), Node()
            first.other, second.other = second, first
            released.RELEASED.append(weakref.ref(first))
            yield first

        def test_the_fixture_makes_a_cycle(cycle):
            assert cycle.other.other is cycle
        """,
        test_b_after="""
        import gc

        import released

        def test_the_first_files_cycle_was_not_frozen():
            gc.collect()
            assert released.RELEASED[0]() is None
        """,
    )

    run_session().assert_outcomes(passed=2)


def test_uninstalling_restores_the_listings_and_unfreezes() -> None:
    listings = (gc.get_referrers, gc.get_objects)
    plugin = FreezeObjectsBetweenFiles()
    plugin.install()
    try:
        assert (gc.get_referrers, gc.get_objects) != listings
        gc.freeze()
    finally:
        plugin.uninstall()

    assert (gc.get_referrers, gc.get_objects) == listings
    assert gc.get_freeze_count() == 0


def test_the_engine_free_runner_passes_the_option() -> None:
    runner = (_ROOT / "tools/run_engine_free_tests.sh").read_text(encoding="utf-8")

    assert OPTION in runner
