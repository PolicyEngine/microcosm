"""Call a US gate at the thresholds ``us/checks.json`` declares for its entry.

A gate whose module constant went once the national release decided through
the battery (microcosm#1585 item 11, PR 3d) takes its thresholds as required
keywords, and the battery routes them from the gate's entry. A test that
calls the gate, or its summary, directly passes the declared values too.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

from microcosm.build.us_runtime.battery_bindings import us_declared_thresholds

__all__ = ["at_declared_thresholds", "us_declared_thresholds"]


def at_declared_thresholds(
    function: Callable[..., Any], entry_id: str
) -> Callable[..., Any]:
    """``function`` with the thresholds of ``entry_id`` that it takes.

    A summary takes some of its gate's thresholds, so each function gets the
    ones its signature names. A call may still pass another value.
    """

    accepted = inspect.signature(function).parameters
    return functools.partial(
        function,
        **{
            key: value
            for key, value in us_declared_thresholds(entry_id).items()
            if key in accepted
        },
    )
