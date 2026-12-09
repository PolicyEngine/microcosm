"""Load each packaged country bundle once per test process.

``load_bundle("<code>")`` parses, validates and resolves a country package on
every call: about a minute for the US bundle on a CI runner, and it has no
cache of its own. Tests that only read a packaged bundle share one load per
pytest process (one per xdist worker) through :func:`packaged_bundle`.

A :class:`~microcosm.build.spec_engine.model.ResolvedSpec` is built from
frozen dataclasses and frozen maps, so no test can change the shared object;
``dataclasses.replace`` and ``to_wire`` return new values. Tests about loading
itself, or that need an independently loaded object, keep calling
``load_bundle`` directly.
"""

from __future__ import annotations

from functools import cache

from microcosm.build.spec_engine.loader import load_bundle
from microcosm.build.spec_engine.model import ResolvedSpec


@cache
def packaged_bundle(country: str) -> ResolvedSpec:
    """Return the packaged ``country`` bundle, loaded once per process."""

    return load_bundle(country)
