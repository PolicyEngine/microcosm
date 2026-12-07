"""UK Output Area (2021 EW / 2022 Scotland / 2021 NI DZ) geography spine and resolver.

Pure-NumPy implementation with zero dependency on ``policyengine-core`` or
Axiom. Resolves any compatible subset of UK geographic constraints to the
lexicographically first populated Output Area / Data Zone (``oa_code``) and
materializes every derived geographic attribute deterministically:
``country``, ``region``, ``region_code``, ``local_authority``,
``local_authority_code``, ``constituency_code``, ``ward_code``, ``lsoa_code``,
``msoa_code``, ``itl3_code``, ``itl2_code``, ``itl1_code``, ``brma``, and
``postcode_district``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from microcosm.geo.spine import (
    GeographyConflictError,
    GeographySpine,
    ResolvedGeography,
    load_flat_spine_npz,
)

UK_SPINE_ENV_VARS = (
    "MICROCOSM_GEO_UK_SPINE_PATH",
    "POLICYENGINE_UK_OA_SPINE_PATH",
)
UK_SPINE_FILENAME = "uk_oa_spine_2021.npz"
UK_SPINE_PACKAGE = "microcosm.geo.data"

_NON_ALNUM = re.compile(r"[^A-Z0-9]+")

#: Canonical Region enum name aliases (case/punctuation-insensitive display names).
REGION_ALIASES: dict[str, str] = {
    "NORTH_EAST": "NORTH_EAST",
    "NORTH_WEST": "NORTH_WEST",
    "YORKSHIRE": "YORKSHIRE",
    "YORKSHIRE_AND_THE_HUMBER": "YORKSHIRE",
    "EAST_MIDLANDS": "EAST_MIDLANDS",
    "WEST_MIDLANDS": "WEST_MIDLANDS",
    "EAST_OF_ENGLAND": "EAST_OF_ENGLAND",
    "EAST": "EAST_OF_ENGLAND",
    "LONDON": "LONDON",
    "GREATER_LONDON": "LONDON",
    "SOUTH_EAST": "SOUTH_EAST",
    "SOUTH_WEST": "SOUTH_WEST",
    "WALES": "WALES",
    "SCOTLAND": "SCOTLAND",
    "NORTHERN_IRELAND": "NORTHERN_IRELAND",
}

COUNTRY_ALIASES: dict[str, str] = {
    "ENGLAND": "ENGLAND",
    "WALES": "WALES",
    "SCOTLAND": "SCOTLAND",
    "NORTHERN_IRELAND": "NORTHERN_IRELAND",
}

#: Column aliases accepted as constraints and mapped onto canonical spine columns.
UK_COLUMN_ALIASES: dict[str, str] = {
    "la_code_oa": "local_authority_code",
    "constituency_code_oa": "constituency_code",
    "region_code_oa": "region_code",
    "postcode": "postcode_district",
}

UK_CONSTRAINT_VARIABLES: frozenset[str] = frozenset(
    {
        "oa_code",
        "lsoa_code",
        "msoa_code",
        "local_authority_code",
        "la_code_oa",
        "local_authority",
        "ward_code",
        "constituency_code",
        "constituency_code_oa",
        "region_code",
        "region_code_oa",
        "region",
        "country",
        "itl3_code",
        "itl2_code",
        "itl1_code",
        "brma",
        "postcode_district",
        "postcode",
    }
)

UK_DERIVED_VARIABLES: frozenset[str] = frozenset(UK_CONSTRAINT_VARIABLES - {"oa_code"})


@dataclass(frozen=True)
class UKOutputAreaAttributes:
    """Vectorized derived attributes looked up from a batch of ``oa_code``s."""

    matched: np.ndarray
    lsoa_code: np.ndarray
    msoa_code: np.ndarray
    local_authority_code: np.ndarray
    local_authority: np.ndarray
    ward_code: np.ndarray
    constituency_code: np.ndarray
    region_code: np.ndarray
    region: np.ndarray
    country: np.ndarray
    itl3_code: np.ndarray
    itl2_code: np.ndarray
    itl1_code: np.ndarray
    brma: np.ndarray
    postcode_district: np.ndarray


def _resolve_uk_spine_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    for env_var in UK_SPINE_ENV_VARS:
        env_path = os.environ.get(env_var)
        if env_path:
            return Path(env_path)
    return Path(str(resources.files(UK_SPINE_PACKAGE) / UK_SPINE_FILENAME))


@lru_cache(maxsize=4)
def load_uk_spine(path: str | Path | None = None) -> GeographySpine:
    """Load and cache the UK Output Area geography spine."""
    resolved = _resolve_uk_spine_path(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"UK Output Area geography spine artifact not found at {resolved}. "
            f"Set {UK_SPINE_ENV_VARS[0]} or reinstall microcosm-geo."
        )
    return load_flat_spine_npz(resolved, anchor_name="oa_code")


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    if hasattr(value, "name") and hasattr(value, "value"):
        return str(value.name).strip()
    return str(value).strip()


def _canonical_enum_key(text: str) -> str:
    cleaned = text.replace("'", "").replace("\u2019", "")
    return _NON_ALNUM.sub("_", cleaned.upper()).strip("_")


def _normalize_postcode_district(raw: Any) -> str | None:
    text = _as_text(raw).upper()
    if not text or text == "UNKNOWN":
        return None
    # Full UK postcode (e.g. "SW1A 1AA" or "SW1A1AA") -> outward district ("SW1A").
    compact = re.sub(r"\s+", "", text)
    if re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?\d[A-Z]{2}", compact):
        return compact[:-3]
    if re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]?", compact):
        return compact
    raise GeographyConflictError(f"Invalid UK postcode/postcode_district={raw!r}.")


def _lookup_vocab_value(spine: GeographySpine, column: str, raw: Any) -> str:
    _, _vocab, vocab_to_id = spine.cat_columns[column]
    text = _as_text(raw)
    upper = text.upper()
    if upper in vocab_to_id:
        return upper
    # Try enum key normalization (handles display names like "Central London",
    # "Bradford & South Dales", "King's Lynn and West Norfolk").
    key = _canonical_enum_key(text)
    if key in vocab_to_id:
        return key
    # Handle "&" -> "AND" / dropped "&" differences in BRMA names (e.g. "Bradford & South Dales" -> "BRADFORD_SOUTH_DALES")
    if "&" in text:
        no_amp = _canonical_enum_key(text.replace("&", " "))
        if no_amp in vocab_to_id:
            return no_amp
        with_and = _canonical_enum_key(text.replace("&", " AND "))
        if with_and in vocab_to_id:
            return with_and
    if hasattr(raw, "value"):
        val_key = _canonical_enum_key(str(raw.value))
        if val_key in vocab_to_id:
            return val_key
    raise GeographyConflictError(f"Unknown {column}={raw!r}.")


def _normalize_uk_constraints(
    spine: GeographySpine,
    constraints: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    items: list[tuple[str, str]] = []
    for key in sorted(constraints):
        raw = constraints[key]
        if raw is None:
            continue
        col = UK_COLUMN_ALIASES.get(key, key)
        if col == "oa_code":
            text = _as_text(raw).upper()
            if not text or text == "UNKNOWN":
                continue
            items.append(("oa_code", text))
        elif col == "region":
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            norm = REGION_ALIASES.get(_canonical_enum_key(text))
            if norm is None:
                raise GeographyConflictError(f"Unknown region={raw!r}.")
            items.append(("region", norm))
        elif col == "country":
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            norm = COUNTRY_ALIASES.get(_canonical_enum_key(text))
            if norm is None:
                raise GeographyConflictError(f"Unknown country={raw!r}.")
            items.append(("country", norm))
        elif col in ("local_authority", "brma"):
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            items.append((col, _lookup_vocab_value(spine, col, raw)))
        elif col == "postcode_district":
            pc = _normalize_postcode_district(raw)
            if pc is not None:
                items.append(("postcode_district", pc))
        elif col in (
            "lsoa_code",
            "msoa_code",
            "local_authority_code",
            "ward_code",
            "constituency_code",
            "region_code",
            "itl3_code",
            "itl2_code",
            "itl1_code",
        ):
            text = _as_text(raw).upper()
            if not text or text == "UNKNOWN":
                continue
            items.append((col, text))
    return tuple(items)


def _materialize_uk_row(
    spine: GeographySpine, idx: int, oa_code: str
) -> dict[str, Any]:
    return {
        "oa_code": oa_code,
        "lsoa_code": spine.get_value_at(idx, "lsoa_code"),
        "msoa_code": spine.get_value_at(idx, "msoa_code"),
        "local_authority_code": spine.get_value_at(idx, "local_authority_code"),
        "local_authority": spine.get_value_at(idx, "local_authority"),
        "ward_code": spine.get_value_at(idx, "ward_code"),
        "constituency_code": spine.get_value_at(idx, "constituency_code"),
        "region_code": spine.get_value_at(idx, "region_code"),
        "region": spine.get_value_at(idx, "region"),
        "country": spine.get_value_at(idx, "country"),
        "itl3_code": spine.get_value_at(idx, "itl3_code"),
        "itl2_code": spine.get_value_at(idx, "itl2_code"),
        "itl1_code": spine.get_value_at(idx, "itl1_code"),
        "brma": spine.get_value_at(idx, "brma"),
        "postcode_district": spine.get_value_at(idx, "postcode_district"),
    }


@lru_cache(maxsize=8192)
def _resolve_uk_canonical_cached(
    canonical: tuple[tuple[str, str], ...],
    spine_path: str | None,
) -> tuple[int, str]:
    spine = load_uk_spine(spine_path)

    oa_vals = [v for k, v in canonical if k == "oa_code"]
    if oa_vals:
        if len(set(oa_vals)) > 1:
            raise GeographyConflictError(
                f"Conflicting oa_code values: {sorted(set(oa_vals))}."
            )
        oa_str = oa_vals[0]
        idx = spine.find_anchor_index(oa_str)
        if idx is None:
            raise GeographyConflictError(f"Unknown UK oa_code={oa_str!r}.")
        for key, val in canonical:
            if key == "oa_code":
                continue
            if not spine.row_matches(idx, key, val):
                raise GeographyConflictError(
                    f"oa_code={oa_str} conflicts with {key}={val!r}."
                )
        return idx, oa_str

    predicates = [
        (lambda s, col=k, val=v: s.column_mask(col, val)) for k, v in canonical
    ]
    formatted = ", ".join(f"{k}={v!r}" for k, v in canonical)
    return spine.resolve_mask(predicates, error_context=f"[{formatted}]")


class UKGeographyResolver:
    """UK Output Area resolver over ``uk_oa_spine_2021.npz``."""

    country = "uk"
    anchor_name = "oa_code"
    constraint_variables = UK_CONSTRAINT_VARIABLES
    derived_variables = UK_DERIVED_VARIABLES

    def __init__(self, *, spine_path: str | Path | None = None) -> None:
        self._spine_path = str(spine_path) if spine_path is not None else None

    def load_spine(self) -> GeographySpine:
        return load_uk_spine(self._spine_path)

    def default_anchor(self) -> str:
        """Default populated London OA (consistent with Region.LONDON default)."""
        return self.resolve({"region": "LONDON"}).anchor

    def resolve(self, constraints: Mapping[str, Any]) -> ResolvedGeography:
        """Resolve any compatible subset of UK geographic inputs to one OA."""
        spine = self.load_spine()
        canonical = _normalize_uk_constraints(spine, constraints)
        if not canonical:
            idx, oa_str = _resolve_uk_canonical_cached(
                (("region", "LONDON"),), self._spine_path
            )
            return ResolvedGeography(
                country="uk",
                anchor_name="oa_code",
                anchor=oa_str,
                attributes=_materialize_uk_row(spine, idx, oa_str),
            )

        try:
            idx, oa_str = _resolve_uk_canonical_cached(canonical, self._spine_path)
        except GeographyConflictError as exc:
            raise GeographyConflictError(
                f"Incompatible or unknown UK geographic inputs {dict(constraints)}: {exc}"
            ) from exc

        return ResolvedGeography(
            country="uk",
            anchor_name="oa_code",
            anchor=oa_str,
            attributes=_materialize_uk_row(spine, idx, oa_str),
        )

    def lookup(self, oa_codes: Sequence[Any] | np.ndarray) -> UKOutputAreaAttributes:
        """Vectorized O(log N) lookup of derived UK columns for OA codes."""
        spine = self.load_spine()
        indices = spine.find_anchor_indices(oa_codes)
        matched = indices >= 0
        return UKOutputAreaAttributes(
            matched=matched,
            lsoa_code=spine.lookup_column(indices, "lsoa_code"),
            msoa_code=spine.lookup_column(indices, "msoa_code"),
            local_authority_code=spine.lookup_column(indices, "local_authority_code"),
            local_authority=spine.lookup_column(indices, "local_authority"),
            ward_code=spine.lookup_column(indices, "ward_code"),
            constituency_code=spine.lookup_column(indices, "constituency_code"),
            region_code=spine.lookup_column(indices, "region_code"),
            region=spine.lookup_column(indices, "region"),
            country=spine.lookup_column(indices, "country"),
            itl3_code=spine.lookup_column(indices, "itl3_code"),
            itl2_code=spine.lookup_column(indices, "itl2_code"),
            itl1_code=spine.lookup_column(indices, "itl1_code"),
            brma=spine.lookup_column(indices, "brma"),
            postcode_district=spine.lookup_column(indices, "postcode_district"),
        )
