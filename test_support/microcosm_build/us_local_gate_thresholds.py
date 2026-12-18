"""The ACS local release's declared gate thresholds, for tests that call one
of the lane's stages or gates directly (microcosm#1585 item 11).

``us/gates.json`` (scope ``us_local``) is the only source of the lane's own
thresholds: its gates, and the stages that record a threshold in their
receipts, take each as a keyword with no default. The battery and the release
tool pass them from the entry, and a test reads the same values here.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

from microcosm.build.us_runtime.battery_bindings import us_entry_thresholds
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest

__all__ = ["declared_thresholds", "with_declared_thresholds"]


def declared_thresholds(entry_id: str) -> dict[str, object]:
    """The thresholds one ``us_local`` entry declares, as its gate takes them."""

    return us_entry_thresholds(us_scoped_gate_manifest("us_local"), entry_id)


def with_declared_thresholds(
    function: Callable[..., Any], entry_id: str
) -> Callable[..., Any]:
    """``function`` with each threshold keyword it takes bound to the value
    ``entry_id`` declares. A call may still pass its own."""

    takes = inspect.signature(function).parameters
    return functools.partial(
        function,
        **{
            key: value
            for key, value in declared_thresholds(entry_id).items()
            if key in takes
        },
    )
