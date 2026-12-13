"""Pure-NumPy deterministic geography spines and coarse-input resolvers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from microcosm.geo.countries import USGeographyResolver, get_resolver
from microcosm.geo.spine import (
    GeographyConflictError,
    GeographySpine,
    ResolvedGeography,
    load_flat_spine_npz,
    write_flat_spine_npz,
)


def resolve(country: str, constraints: Mapping[str, Any]) -> ResolvedGeography:
    """Resolve coarse or exact geographic constraints for ``country``."""
    return get_resolver(country).resolve(constraints)


def lookup(country: str, anchors: Sequence[Any] | np.ndarray) -> Any:
    """Vectorized lookup of derived geography columns for ``country`` anchors."""
    return get_resolver(country).lookup(anchors)


__all__ = [
    "GeographyConflictError",
    "GeographySpine",
    "ResolvedGeography",
    "USGeographyResolver",
    "get_resolver",
    "load_flat_spine_npz",
    "lookup",
    "resolve",
    "write_flat_spine_npz",
]
