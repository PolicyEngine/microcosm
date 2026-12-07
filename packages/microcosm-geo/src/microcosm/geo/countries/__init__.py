"""Country-specific geography spine resolvers."""

from __future__ import annotations

from typing import Any

from microcosm.geo.countries.us import USGeographyResolver

_RESOLVERS: dict[str, Any] = {}


def get_resolver(country: str) -> Any:
    """Return the cached default geography resolver for ``country`` (e.g. 'us', 'uk')."""
    key = country.strip().lower()
    if key in _RESOLVERS:
        return _RESOLVERS[key]
    if key == "us":
        resolver = USGeographyResolver()
        _RESOLVERS[key] = resolver
        return resolver
    if key == "uk":
        from microcosm.geo.countries.uk import UKGeographyResolver

        resolver = UKGeographyResolver()
        _RESOLVERS[key] = resolver
        return resolver
    raise KeyError(
        f"Unsupported country {country!r} for microcosm-geo. "
        "Supported countries: 'us', 'uk'."
    )


__all__ = ["USGeographyResolver", "get_resolver"]
