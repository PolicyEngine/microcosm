"""UK Output Area (2021 EW / 2022 Scotland / 2021 NI DZ) geography spine and resolver.

Pure-NumPy implementation with zero dependency on ``policyengine-core`` or
Axiom. Resolves any compatible subset of coarse UK geographic constraints to
the lexicographically first populated Output Area / Data Zone (``oa_code``)
that matches them all, and materializes every derived geographic attribute
deterministically: ``country``, ``region``, ``region_code``,
``local_authority``, ``local_authority_code``, ``constituency_code``,
``ward_code``, ``lsoa_code``, ``msoa_code``, ``itl3_code``, ``itl2_code``,
``itl1_code``, and ``brma``. An exact ``oa_code`` resolves to itself, populated
or not; every row of the shipped spine is populated.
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
    _caller_fields,
    _require_utf8,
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
    "YORKSHIRE_THE_HUMBER": "YORKSHIRE",
    "YORKSHIRE_HUMBER": "YORKSHIRE",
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


def canonicalize_uk_region_name(raw: str) -> str | None:
    """Normalize a UK region string (punctuation/whitespace-insensitive) to canonical Region name."""
    norm = _NON_ALNUM.sub("_", raw.strip().upper()).strip("_")
    return REGION_ALIASES.get(norm)


COUNTRY_ALIASES: dict[str, str] = {
    "ENGLAND": "ENGLAND",
    "WALES": "WALES",
    "SCOTLAND": "SCOTLAND",
    "NORTHERN_IRELAND": "NORTHERN_IRELAND",
}

#: Year each abolished English local authority ceased to exist (April 1 of that year).
UK_LEGACY_LOCAL_AUTHORITY_ABOLITION_YEAR: dict[str, int] = {
    # Northamptonshire reorganization (1 April 2021)
    "CORBY": 2021,
    "EAST_NORTHAMPTONSHIRE": 2021,
    "KETTERING": 2021,
    "WELLINGBOROUGH": 2021,
    "DAVENTRY": 2021,
    "NORTHAMPTON": 2021,
    "SOUTH_NORTHAMPTONSHIRE": 2021,
    # Cumbria, North Yorkshire, and Somerset reorganizations (1 April 2023)
    "ALLERDALE": 2023,
    "CARLISLE": 2023,
    "COPELAND": 2023,
    "BARROW_IN_FURNESS": 2023,
    "EDEN": 2023,
    "SOUTH_LAKELAND": 2023,
    "CRAVEN": 2023,
    "HAMBLETON": 2023,
    "HARROGATE": 2023,
    "RICHMONDSHIRE": 2023,
    "RYEDALE": 2023,
    "SCARBOROUGH": 2023,
    "SELBY": 2023,
    "MENDIP": 2023,
    "SEDGEMOOR": 2023,
    "SOMERSET_WEST_AND_TAUNTON": 2023,
    "SOUTH_SOMERSET": 2023,
}

#: Pre-2023 abolished English local authority districts mapped to their April
#: 2021 / April 2023 unitary successor authorities (recorded in ``aliases_applied``).
UK_LEGACY_LOCAL_AUTHORITY_ALIASES: dict[str, str] = {
    # Cumbria reorganization (April 2023)
    "ALLERDALE": "CUMBERLAND",
    "CARLISLE": "CUMBERLAND",
    "COPELAND": "CUMBERLAND",
    "BARROW_IN_FURNESS": "WESTMORLAND_AND_FURNESS",
    "EDEN": "WESTMORLAND_AND_FURNESS",
    "SOUTH_LAKELAND": "WESTMORLAND_AND_FURNESS",
    # Northamptonshire reorganization (April 2021)
    "CORBY": "NORTH_NORTHAMPTONSHIRE",
    "EAST_NORTHAMPTONSHIRE": "NORTH_NORTHAMPTONSHIRE",
    "KETTERING": "NORTH_NORTHAMPTONSHIRE",
    "WELLINGBOROUGH": "NORTH_NORTHAMPTONSHIRE",
    "DAVENTRY": "WEST_NORTHAMPTONSHIRE",
    "NORTHAMPTON": "WEST_NORTHAMPTONSHIRE",
    "SOUTH_NORTHAMPTONSHIRE": "WEST_NORTHAMPTONSHIRE",
    # North Yorkshire reorganization (April 2023)
    "CRAVEN": "NORTH_YORKSHIRE",
    "HAMBLETON": "NORTH_YORKSHIRE",
    "HARROGATE": "NORTH_YORKSHIRE",
    "RICHMONDSHIRE": "NORTH_YORKSHIRE",
    "RYEDALE": "NORTH_YORKSHIRE",
    "SCARBOROUGH": "NORTH_YORKSHIRE",
    "SELBY": "NORTH_YORKSHIRE",
    # Somerset reorganization (April 2023)
    "MENDIP": "SOMERSET",
    "SEDGEMOOR": "SOMERSET",
    "SOMERSET_WEST_AND_TAUNTON": "SOMERSET",
    "SOUTH_SOMERSET": "SOMERSET",
}

#: Column aliases accepted as constraints and mapped onto canonical spine columns.
UK_COLUMN_ALIASES: dict[str, str] = {
    "la_code_oa": "local_authority_code",
    "constituency_code_oa": "constituency_code",
    "region_code_oa": "region_code",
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
    legacy_local_authority: np.ndarray = None  # type: ignore[assignment]
    legacy_local_authority_code: np.ndarray = None  # type: ignore[assignment]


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


def _lookup_vocab_value(
    spine: GeographySpine,
    column: str,
    raw: Any,
    *,
    aliases_applied: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return ``(target_column, canonical_value)`` for ``local_authority`` or ``brma``."""
    _, _vocab, vocab_to_id = spine.cat_columns[column]
    legacy_vocab = (
        spine.cat_columns["legacy_local_authority"][2]
        if column == "local_authority" and "legacy_local_authority" in spine.cat_columns
        else {}
    )
    text = _as_text(raw)
    upper = text.upper()
    if upper in vocab_to_id:
        return column, upper
    # Try enum key normalization (handles display names like "Central London",
    # "Bradford & South Dales", "King's Lynn and West Norfolk").
    key = _canonical_enum_key(text)
    if key in vocab_to_id:
        return column, key
    if column == "local_authority":
        # Exact 2022 abolished English district OAs (Carlisle, Allerdale, Harrogate, etc.)
        if key in legacy_vocab:
            return "legacy_local_authority", key
        if key in UK_LEGACY_LOCAL_AUTHORITY_ALIASES:
            successor = UK_LEGACY_LOCAL_AUTHORITY_ALIASES[key]
            if successor in vocab_to_id:
                if aliases_applied is not None:
                    aliases_applied["local_authority"] = f"{key}->{successor}"
                return column, successor
    # Handle "&" -> "AND" / dropped "&" differences in BRMA names
    if "&" in text:
        no_amp = _canonical_enum_key(text.replace("&", " "))
        if no_amp in vocab_to_id:
            return column, no_amp
        with_and = _canonical_enum_key(text.replace("&", " AND "))
        if with_and in vocab_to_id:
            return column, with_and
    if hasattr(raw, "value"):
        val_key = _canonical_enum_key(str(raw.value))
        if val_key in vocab_to_id:
            return column, val_key
        if column == "local_authority":
            if val_key in legacy_vocab:
                return "legacy_local_authority", val_key
            if val_key in UK_LEGACY_LOCAL_AUTHORITY_ALIASES:
                successor = UK_LEGACY_LOCAL_AUTHORITY_ALIASES[val_key]
                if successor in vocab_to_id:
                    if aliases_applied is not None:
                        aliases_applied["local_authority"] = f"{val_key}->{successor}"
                    return column, successor
    raise GeographyConflictError(f"Unknown {column}={raw!r}.", fields=(column,))


def _normalize_uk_constraints(
    spine: GeographySpine,
    constraints: Mapping[str, Any],
    *,
    aliases_applied: dict[str, str] | None = None,
    sources: dict[str, list[str]] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return the canonical constraint items, sorted by the caller's keys.

    When ``sources`` is given, it maps each canonical key to the caller's input
    fields that produced it.
    """
    _require_utf8(constraints, UK_CONSTRAINT_VARIABLES)
    items: list[tuple[str, str]] = []

    def add(key: str, item: tuple[str, str]) -> None:
        items.append(item)
        if sources is not None:
            sources.setdefault(item[0], []).append(key)

    for key in sorted(constraints):
        raw = constraints[key]
        # An unknown key reaches the final ``else`` and raises, even with None.
        if raw is None and key in UK_CONSTRAINT_VARIABLES:
            continue
        col = UK_COLUMN_ALIASES.get(key, key)
        if col == "oa_code":
            text = _as_text(raw).upper()
            if not text or text == "UNKNOWN":
                continue
            add(key, ("oa_code", text))
        elif col == "region":
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            norm = canonicalize_uk_region_name(text)
            if norm is None:
                raise GeographyConflictError(f"Unknown region={raw!r}.", fields=(key,))
            add(key, ("region", norm))
        elif col == "country":
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            norm = COUNTRY_ALIASES.get(_canonical_enum_key(text))
            if norm is None:
                raise GeographyConflictError(f"Unknown country={raw!r}.", fields=(key,))
            add(key, ("country", norm))
        elif col in ("local_authority", "brma"):
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            target_col, canonical_val = _lookup_vocab_value(
                spine, col, raw, aliases_applied=aliases_applied
            )
            add(key, (target_col, canonical_val))
        elif col == "local_authority_code":
            text = _as_text(raw).upper()
            if not text or text == "UNKNOWN":
                continue
            lad_vocab = spine.cat_columns["local_authority_code"][2]
            legacy_lad_vocab = (
                spine.cat_columns["legacy_local_authority_code"][2]
                if "legacy_local_authority_code" in spine.cat_columns
                else {}
            )
            if text in lad_vocab:
                add(key, ("local_authority_code", text))
            elif text in legacy_lad_vocab:
                add(key, ("legacy_local_authority_code", text))
            else:
                add(key, ("local_authority_code", text))
        elif col in (
            "lsoa_code",
            "msoa_code",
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
            add(key, (col, text))
        else:
            raise GeographyConflictError(
                f"Unknown UK geography constraint {key!r}.", fields=(key,)
            )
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
    }


@lru_cache(maxsize=4)
def _uk_split_brma_maps(
    spine_path: str | None,
) -> tuple[dict[str, frozenset[str]], dict[str, np.ndarray]]:
    """Return ``(oa -> extra valid BRMAs, brma -> extra row indices)`` for split NI DZs."""
    spine = load_uk_spine(spine_path)
    raw_splits = spine.metadata.get("split_oa_brmas") or {}
    if not isinstance(raw_splits, Mapping) or not raw_splits:
        return {}, {}
    oa_to_extra: dict[str, frozenset[str]] = {}
    brma_to_rows: dict[str, list[int]] = {}
    for oa_str, extra_brmas in raw_splits.items():
        if not isinstance(extra_brmas, (list, tuple)):
            continue
        extra_set = frozenset(str(b) for b in extra_brmas if b)
        if not extra_set:
            continue
        oa_to_extra[str(oa_str)] = extra_set
        idx = spine.find_anchor_index(str(oa_str))
        if idx is not None:
            for b in extra_set:
                brma_to_rows.setdefault(b, []).append(idx)
    return oa_to_extra, {
        b: np.asarray(rows, dtype=np.int64) for b, rows in brma_to_rows.items()
    }


@lru_cache(maxsize=8192)
def _resolve_uk_canonical_cached(
    canonical: tuple[tuple[str, str], ...],
    spine_path: str | None,
) -> tuple[int, str]:
    spine = load_uk_spine(spine_path)
    oa_to_extra_brmas, brma_to_extra_rows = _uk_split_brma_maps(spine_path)

    oa_vals = [v for k, v in canonical if k == "oa_code"]
    if oa_vals:
        if len(set(oa_vals)) > 1:
            raise GeographyConflictError(
                f"Conflicting oa_code values: {sorted(set(oa_vals))}.",
                fields=("oa_code",),
            )
        oa_str = oa_vals[0]
        idx = spine.find_anchor_index(oa_str)
        if idx is None:
            raise GeographyConflictError(
                f"Unknown UK oa_code={oa_str!r}.", fields=("oa_code",)
            )
        for key, val in canonical:
            if key == "oa_code":
                continue
            if key == "brma" and val in oa_to_extra_brmas.get(oa_str, ()):
                continue
            if not spine.row_matches(idx, key, val):
                raise GeographyConflictError(
                    f"oa_code={oa_str} conflicts with {key}={val!r}.",
                    fields=("oa_code", key),
                )
        return idx, oa_str

    primary_predicates = [
        (lambda s, c=k, v=v: s.column_mask(c, v)) for k, v in canonical
    ]
    formatted = ", ".join(f"{k}={v!r}" for k, v in canonical)
    keys = [k for k, _ in canonical]
    try:
        return spine.resolve_mask(
            primary_predicates, error_context=f"[{formatted}]", fields=keys
        )
    except GeographyConflictError:
        if not any(k == "brma" and v in brma_to_extra_rows for k, v in canonical):
            raise

    def _make_pred(col: str, val: str):
        if col == "brma" and val in brma_to_extra_rows:
            extra_idx = brma_to_extra_rows[val]

            def _brma_pred(s: GeographySpine) -> np.ndarray:
                m = s.column_mask("brma", val)
                if len(extra_idx):
                    m = m.copy()
                    m[extra_idx] = True
                return m

            return _brma_pred
        return lambda s, c=col, v=val: s.column_mask(c, v)

    predicates = [_make_pred(k, v) for k, v in canonical]
    return spine.resolve_mask(predicates, error_context=f"[{formatted}]", fields=keys)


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
        try:
            return self.resolve({"region": "LONDON"}).anchor
        except GeographyConflictError as exc:
            # The caller gave no input, so the default's own key is not theirs.
            raise GeographyConflictError(*exc.args) from exc

    def resolve(self, constraints: Mapping[str, Any]) -> ResolvedGeography:
        """Resolve any compatible subset of UK geographic inputs to one OA.

        Coarse inputs return the smallest populated Output Area that matches
        them all. An exact ``oa_code`` is returned as given, populated or not,
        once every other input agrees with its row.

        Omitted input is skipped: under every known key, a value that is
        ``None``, empty once stripped of whitespace, or ``"UNKNOWN"`` (the
        country models' value for an unset input) in any letter case.
        """
        spine = self.load_spine()
        aliases_applied: dict[str, str] = {}
        sources: dict[str, list[str]] = {}
        canonical = _normalize_uk_constraints(
            spine, constraints, aliases_applied=aliases_applied, sources=sources
        )
        supplied_keys = tuple(
            sorted(
                {
                    "local_authority"
                    if k == "legacy_local_authority"
                    else (
                        "local_authority_code"
                        if k == "legacy_local_authority_code"
                        else k
                    )
                    for k, _ in canonical
                }
            )
        )
        if not canonical:
            try:
                idx, oa_str = _resolve_uk_canonical_cached(
                    (("region", "LONDON"),), self._spine_path
                )
            except GeographyConflictError as exc:
                # The caller gave no input, so the default's own key is not theirs.
                raise GeographyConflictError(*exc.args) from exc
            attrs = _materialize_uk_row(spine, idx, oa_str)
            return ResolvedGeography(
                country="uk",
                anchor_name="oa_code",
                anchor=oa_str,
                attributes=attrs,
                supplied_fields=(),
                inferred_fields=tuple(sorted(attrs.keys())),
                spine_sha256=spine.sha256,
                vintages=dict(spine.metadata.get("layer_vintages", {})),
                aliases_applied=aliases_applied,
            )

        try:
            idx, oa_str = _resolve_uk_canonical_cached(canonical, self._spine_path)
        except GeographyConflictError as exc:
            raise GeographyConflictError(
                f"Incompatible or unknown UK geographic inputs {dict(constraints)}: {exc}",
                fields=_caller_fields(sources, exc.fields),
            ) from exc

        attrs = _materialize_uk_row(spine, idx, oa_str)
        for k, v in canonical:
            if k == "brma" and attrs.get("brma") != v:
                attrs["brma"] = v
            elif k == "legacy_local_authority":
                aliases_applied["local_authority"] = f"{v}->{attrs['local_authority']}"
            elif k == "legacy_local_authority_code":
                aliases_applied["local_authority_code"] = (
                    f"{v}->{attrs['local_authority_code']}"
                )
        supplied_set = set(supplied_keys)
        inferred = tuple(sorted(k for k in attrs if k not in supplied_set))
        return ResolvedGeography(
            country="uk",
            anchor_name="oa_code",
            anchor=oa_str,
            attributes=attrs,
            supplied_fields=supplied_keys,
            inferred_fields=inferred,
            spine_sha256=spine.sha256,
            vintages=dict(spine.metadata.get("layer_vintages", {})),
            aliases_applied=aliases_applied,
        )

    def lookup(self, oa_codes: Sequence[Any] | np.ndarray) -> UKOutputAreaAttributes:
        """Vectorized O(log N) lookup of derived UK columns for OA codes."""
        spine = self.load_spine()
        norm_codes = [_as_text(c).upper() for c in oa_codes]
        indices = spine.find_anchor_indices(norm_codes)
        matched = indices >= 0
        empty = np.full(len(indices), "", dtype=object)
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
            legacy_local_authority=(
                spine.lookup_column(indices, "legacy_local_authority")
                if "legacy_local_authority" in spine.cat_columns
                else empty
            ),
            legacy_local_authority_code=(
                spine.lookup_column(indices, "legacy_local_authority_code")
                if "legacy_local_authority_code" in spine.cat_columns
                else empty
            ),
        )
