"""US 2020 Census block geography spine and set-intersection resolver.

Pure-NumPy implementation with zero dependency on ``policyengine-core`` or
Axiom. Resolves any compatible subset of coarse US geographic constraints to
the lexicographically first populated 15-digit 2020 Census block GEOID that
matches them all, and materializes every derived geographic attribute
deterministically. An exact ``block_geoid`` resolves to itself, populated or
not: the spine admits every 2020 tabulation block, so a block with no 2020
residents (for example one built on since) can still be given.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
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
    file_sha256,
)

US_SPINE_ENV_VARS = (
    "MICROCOSM_GEO_US_SPINE_PATH",
    "POLICYENGINE_US_BLOCK_SPINE_PATH",
)
US_SPINE_FILENAME = "us_block_spine_2020.npz"
US_COUNTY_NAMES_FILENAME = "us_county_names.json"
US_CT_PLANNING_REGION_TRACTS_FILENAME = "ct_planning_region_tracts.json"
US_CT_TOWN_FMR_AREAS_FILENAME = "ct_town_fmr_areas.json"
US_SPINE_PACKAGE = "microcosm.geo.data"

#: Connecticut 2022 planning-region FIPS -> overlapping 2020 Census county FIPS.
#: Connecticut replaced its 8 legacy counties with 9 planning regions in 2022;
#: until a post-2020 block vintage is published, map planning-region FIPS to
#: their primary 2020 legacy county FIPS and record the alias in provenance.
CT_PLANNING_REGION_TO_LEGACY_COUNTY_FIPS: dict[str, str] = {
    "09110": "09003",  # Capitol Planning Region -> Hartford County
    "09120": "09001",  # Greater Bridgeport Planning Region -> Fairfield County
    "09130": "09007",  # Lower Connecticut River Valley -> Middlesex County
    "09140": "09009",  # Naugatuck Valley Planning Region -> New Haven County
    "09150": "09015",  # Northeastern Connecticut -> Windham County
    "09160": "09005",  # Northwest Hills Planning Region -> Litchfield County
    "09170": "09009",  # South Central Connecticut -> New Haven County
    "09180": "09011",  # Southeastern Connecticut -> New London County
    "09190": "09001",  # Western Connecticut Planning Region -> Fairfield County
}

CT_PLANNING_REGION_NAMES: dict[str, str] = {
    "CAPITOL_PLANNING_REGION_CT": "09110",
    "CAPITOL PLANNING REGION, CT": "09110",
    "GREATER_BRIDGEPORT_PLANNING_REGION_CT": "09120",
    "GREATER BRIDGEPORT PLANNING REGION, CT": "09120",
    "LOWER_CONNECTICUT_RIVER_VALLEY_PLANNING_REGION_CT": "09130",
    "LOWER CONNECTICUT RIVER VALLEY PLANNING REGION, CT": "09130",
    "NAUGATUCK_VALLEY_PLANNING_REGION_CT": "09140",
    "NAUGATUCK VALLEY PLANNING REGION, CT": "09140",
    "NORTHEASTERN_CONNECTICUT_PLANNING_REGION_CT": "09150",
    "NORTHEASTERN CONNECTICUT PLANNING REGION, CT": "09150",
    "NORTHWEST_HILLS_PLANNING_REGION_CT": "09160",
    "NORTHWEST HILLS PLANNING REGION, CT": "09160",
    "SOUTH_CENTRAL_CONNECTICUT_PLANNING_REGION_CT": "09170",
    "SOUTH CENTRAL CONNECTICUT PLANNING REGION, CT": "09170",
    "SOUTHEASTERN_CONNECTICUT_PLANNING_REGION_CT": "09180",
    "SOUTHEASTERN CONNECTICUT PLANNING REGION, CT": "09180",
    "WESTERN_CONNECTICUT_PLANNING_REGION_CT": "09190",
    "WESTERN CONNECTICUT PLANNING REGION, CT": "09190",
}

#: Outlying US territories and Freely Associated States outside the 50+DC+PR spine.
OUTLYING_TERRITORY_STATE_FIPS = frozenset({60, 66, 69, 70, 78})

#: USPS Armed Forces postal state codes (outside the 50+DC+PR Census block spine).
MILITARY_POSTAL_STATE_CODES = frozenset({"AA", "AE", "AP"})

MILITARY_POSTAL_STATE_NAMES: dict[str, str] = {
    "AA": "AA",
    "ARMED FORCES AMERICAS": "AA",
    "ARMED FORCES AMERICAS (EXCEPT CANADA)": "AA",
    "AE": "AE",
    "ARMED FORCES EUROPE": "AE",
    "ARMED FORCES AFRICA/CANADA/EUROPE/MIDDLE EAST": "AE",
    "AP": "AP",
    "ARMED FORCES PACIFIC": "AP",
}

#: Inclusive USPS 5-digit APO/FPO/DPO military ZIP ranges per Armed Forces code.
MILITARY_POSTAL_ZIP_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "AA": ((34000, 34099),),
    "AE": ((9000, 9999),),
    "AP": ((96200, 96699),),
}

MILITARY_POSTAL_ZIP3: dict[str, frozenset[int]] = {
    code: frozenset(z // 100 for lo, hi in ranges for z in range(lo, hi + 1))
    for code, ranges in MILITARY_POSTAL_ZIP_RANGES.items()
}


def _military_state_for_zip(zip_int: int) -> str | None:
    """Return Armed Forces postal code (AA/AE/AP) if ``zip_int`` is a military ZIP."""
    for code, ranges in MILITARY_POSTAL_ZIP_RANGES.items():
        for lo, hi in ranges:
            if lo <= zip_int <= hi:
                return code
    return None


#: Valid territory county/pseudo-county FIPS codes outside the 50+DC+PR spine.
OUTLYING_TERRITORY_COUNTY_FIPS = frozenset(
    {
        "60010",
        "60020",
        "60030",
        "60040",
        "60050",
        "66010",
        "69085",
        "69100",
        "69110",
        "69120",
        "78010",
        "78020",
        "78030",
    }
)

#: Inclusive USPS 5-digit ZIP code ranges per outlying territory (USPS DMM 608).
OUTLYING_TERRITORY_ZIP_RANGES: dict[int, tuple[tuple[int, int], ...]] = {
    60: ((96799, 96799),),  # American Samoa (AS)
    66: ((96910, 96932),),  # Guam (GU)
    69: ((96950, 96952),),  # Northern Mariana Islands (MP)
    70: ((96939, 96940),),  # Palau (PW)
    78: (
        (801, 805),
        (820, 824),
        (830, 831),
        (840, 841),
        (850, 851),
    ),  # U.S. Virgin Islands (VI)
}

#: USPS island/district ZIP ranges -> valid 5-digit territory county-equivalent FIPS.
OUTLYING_TERRITORY_ZIP_COUNTIES: tuple[tuple[int, int, int, frozenset[str]], ...] = (
    # American Samoa (AS): 96799 serves all districts
    (
        60,
        96799,
        96799,
        frozenset({"60010", "60020", "60030", "60040", "60050"}),
    ),
    # Guam (GU): single county-equivalent 66010
    (66, 96910, 96932, frozenset({"66010"})),
    # Northern Mariana Islands (MP): Saipan 69110, Rota 69100, Tinian 69120
    (69, 96950, 96950, frozenset({"69110"})),
    (69, 96951, 96951, frozenset({"69100"})),
    (69, 96952, 96952, frozenset({"69120"})),
    # Palau (PW): 96939-96940
    (70, 96939, 96940, frozenset()),
    # U.S. Virgin Islands (VI): St. Thomas 78030, St. Croix 78010, St. John 78020
    (78, 801, 805, frozenset({"78030"})),
    (78, 820, 824, frozenset({"78010"})),
    (78, 830, 831, frozenset({"78020"})),
    (78, 840, 841, frozenset({"78010"})),
    (78, 850, 851, frozenset({"78010"})),
)

#: Valid 3-digit USPS ZIP prefixes per outlying territory.
OUTLYING_TERRITORY_ZIP3: dict[int, frozenset[int]] = {
    sf: frozenset(z // 100 for lo, hi in ranges for z in range(lo, hi + 1))
    for sf, ranges in OUTLYING_TERRITORY_ZIP_RANGES.items()
}


def _territory_state_for_zip(zip_int: int) -> int | None:
    """Return the outlying territory state FIPS if ``zip_int`` is a valid USPS territory ZIP."""
    for sf, lo, hi, _ in OUTLYING_TERRITORY_ZIP_COUNTIES:
        if lo <= zip_int <= hi:
            return sf
    return None


def _territory_counties_for_zip(zip_int: int) -> frozenset[str] | None:
    """Return the allowed county-equivalent FIPS codes for an outlying territory ZIP."""
    for _, lo, hi, counties in OUTLYING_TERRITORY_ZIP_COUNTIES:
        if lo <= zip_int <= hi:
            return counties
    return None


STATE_FIPS_TO_CODE: dict[int, str] = {
    1: "AL",
    2: "AK",
    4: "AZ",
    5: "AR",
    6: "CA",
    8: "CO",
    9: "CT",
    10: "DE",
    11: "DC",
    12: "FL",
    13: "GA",
    15: "HI",
    16: "ID",
    17: "IL",
    18: "IN",
    19: "IA",
    20: "KS",
    21: "KY",
    22: "LA",
    23: "ME",
    24: "MD",
    25: "MA",
    26: "MI",
    27: "MN",
    28: "MS",
    29: "MO",
    30: "MT",
    31: "NE",
    32: "NV",
    33: "NH",
    34: "NJ",
    35: "NM",
    36: "NY",
    37: "NC",
    38: "ND",
    39: "OH",
    40: "OK",
    41: "OR",
    42: "PA",
    44: "RI",
    45: "SC",
    46: "SD",
    47: "TN",
    48: "TX",
    49: "UT",
    50: "VT",
    51: "VA",
    53: "WA",
    54: "WV",
    55: "WI",
    56: "WY",
    60: "AS",
    66: "GU",
    69: "MP",
    70: "PW",
    72: "PR",
    78: "VI",
}
STATE_CODE_TO_FIPS: dict[str, int] = {
    code: fips for fips, code in STATE_FIPS_TO_CODE.items()
}

STATE_FULL_NAME_TO_FIPS: dict[str, int] = {
    "ALABAMA": 1,
    "ALASKA": 2,
    "ARIZONA": 4,
    "ARKANSAS": 5,
    "CALIFORNIA": 6,
    "COLORADO": 8,
    "CONNECTICUT": 9,
    "DELAWARE": 10,
    "DISTRICT OF COLUMBIA": 11,
    "FLORIDA": 12,
    "GEORGIA": 13,
    "HAWAII": 15,
    "IDAHO": 16,
    "ILLINOIS": 17,
    "INDIANA": 18,
    "IOWA": 19,
    "KANSAS": 20,
    "KENTUCKY": 21,
    "LOUISIANA": 22,
    "MAINE": 23,
    "MARYLAND": 24,
    "MASSACHUSETTS": 25,
    "MICHIGAN": 26,
    "MINNESOTA": 27,
    "MISSISSIPPI": 28,
    "MISSOURI": 29,
    "MONTANA": 30,
    "NEBRASKA": 31,
    "NEVADA": 32,
    "NEW HAMPSHIRE": 33,
    "NEW JERSEY": 34,
    "NEW MEXICO": 35,
    "NEW YORK": 36,
    "NORTH CAROLINA": 37,
    "NORTH DAKOTA": 38,
    "OHIO": 39,
    "OKLAHOMA": 40,
    "OREGON": 41,
    "PENNSYLVANIA": 42,
    "RHODE ISLAND": 44,
    "SOUTH CAROLINA": 45,
    "SOUTH DAKOTA": 46,
    "TENNESSEE": 47,
    "TEXAS": 48,
    "UTAH": 49,
    "VERMONT": 50,
    "VIRGINIA": 51,
    "WASHINGTON": 53,
    "WEST VIRGINIA": 54,
    "WISCONSIN": 55,
    "WYOMING": 56,
    "AMERICAN SAMOA": 60,
    "GUAM": 66,
    "NORTHERN MARIANA ISLANDS": 69,
    "PALAU": 70,
    "PUERTO RICO": 72,
    "VIRGIN ISLANDS": 78,
}

#: Boolean place indicators: variable name -> (state_fips, 5-digit place_fips int).
PLACE_FLAG_CONDITIONS: dict[str, tuple[int, int]] = {
    "in_nyc": (36, 51000),
    "in_yonkers": (36, 84000),
    "in_wilmington": (10, 77580),
}

#: Boolean county indicators: variable name -> 5-digit county_fips int.
COUNTY_FLAG_CONDITIONS: dict[str, int] = {
    "in_ala": 6001,
    "in_cc": 6013,
    "in_la": 6037,
    "in_marin": 6041,
    "in_oc": 6059,
    "in_riv": 6065,
    "in_sbd": 6071,
    "in_san_francisco": 6075,
    "in_smc": 6081,
    "in_scc": 6085,
    "in_denver": 8031,
    "in_multnomah_county_or": 41051,
    "in_harris_county_tx": 48201,
}

#: 50-state + DC boolean indicators: ``in_ca`` -> 6, etc.
STATE_FLAG_CONDITIONS: dict[str, int] = {
    f"in_{code.lower()}": fips
    for fips, code in STATE_FIPS_TO_CODE.items()
    if fips <= 56
}

US_CONSTRAINT_VARIABLES: frozenset[str] = frozenset(
    {
        "block_geoid",
        "tract_geoid",
        "county_fips",
        "county",
        "county_str",
        "state_fips",
        "state_name",
        "state_code",
        "state_code_str",
        "place_fips",
        "cbsa_code",
        "zcta",
        "zip_code",
        "three_digit_zip_code",
        "congressional_district_geoid",
        "sldu",
        "sldl",
        "puma",
        "school_district",
        *PLACE_FLAG_CONDITIONS,
        *COUNTY_FLAG_CONDITIONS,
        *STATE_FLAG_CONDITIONS,
    }
)

US_DERIVED_VARIABLES: frozenset[str] = frozenset(
    US_CONSTRAINT_VARIABLES - {"block_geoid"}
)


@dataclass(frozen=True)
class USBlockAttributes:
    """Vectorized derived attributes looked up from a batch of ``block_geoid``s."""

    matched: np.ndarray
    place_fips: np.ndarray
    cbsa_code: np.ndarray
    zcta: np.ndarray
    congressional_district_geoid: np.ndarray
    sldu: np.ndarray
    sldl: np.ndarray
    puma: np.ndarray
    school_district: np.ndarray


def _resolve_us_spine_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    for env_var in US_SPINE_ENV_VARS:
        env_path = os.environ.get(env_var)
        if env_path:
            return Path(env_path)
    return Path(str(resources.files(US_SPINE_PACKAGE) / US_SPINE_FILENAME))


def _load_us_rle_spine(path: Path) -> GeographySpine:
    if not path.exists():
        raise FileNotFoundError(
            f"US 2020 Census block spine artifact not found at {path}. "
            f"Set {US_SPINE_ENV_VARS[0]} or reinstall microcosm-geo."
        )
    with np.load(path, allow_pickle=False) as payload:
        start_block = np.cumsum(
            np.asarray(payload["start_block_deltas"], dtype=np.int64)
        )
        block_span = np.asarray(payload["block_span"], dtype=np.int64)
        end_block = start_block + block_span
        first_pop_offset = np.asarray(payload["first_populated_offset"], dtype=np.int64)
        populated_mask = first_pop_offset >= 0
        first_pop_block = np.where(populated_mask, start_block + first_pop_offset, 0)
        tract_geoid = start_block // 10_000
        county_fips = (start_block // 10_000_000_000).astype(np.int32)
        state_fips = (start_block // 10_000_000_000_000).astype(np.int16)

        place_fips = np.asarray(payload["place_fips"], dtype=np.int32)
        cbsa_code = np.asarray(payload["cbsa_code"], dtype=np.int32)
        zcta = np.asarray(payload["zcta"], dtype=np.int32)
        three_digit_zcta = np.where(zcta > 0, zcta // 100, -1).astype(np.int16)
        cd_geoid = np.asarray(payload["congressional_district_geoid"], dtype=np.int16)
        sldu_id = np.asarray(payload["sldu_id"], dtype=np.int16)
        sldl_id = np.asarray(payload["sldl_id"], dtype=np.int16)
        sld_vocab = np.asarray(payload["sld_vocab"], dtype="U3")
        sld_to_id = {str(code): idx for idx, code in enumerate(sld_vocab.tolist())}
        puma = np.asarray(payload["puma"], dtype=np.int32)
        puma5 = np.where(puma > 0, puma % 100_000, 0).astype(np.int32)
        school_district = np.asarray(payload["school_district"], dtype=np.int32)
        if "metadata_json" in payload.files:
            raw_meta = payload["metadata_json"].item()
            if isinstance(raw_meta, bytes):
                raw_meta = raw_meta.decode("utf-8")
            metadata = json.loads(raw_meta)
        else:
            metadata = {}

    return GeographySpine(
        mode="rle_int",
        anchor_name="block_geoid",
        populated_mask=populated_mask,
        int_columns={
            "tract_geoid": tract_geoid,
            "county_fips": county_fips,
            "state_fips": state_fips,
            "place_fips": place_fips,
            "cbsa_code": cbsa_code,
            "zcta": zcta,
            "three_digit_zip_code": three_digit_zcta,
            "congressional_district_geoid": cd_geoid,
            "puma": puma,
            "puma5": puma5,
            "school_district": school_district,
        },
        cat_columns={
            "sldu": (sldu_id, sld_vocab, sld_to_id),
            "sldl": (sldl_id, sld_vocab, sld_to_id),
        },
        metadata=metadata,
        start_anchor=start_block,
        end_anchor=end_block,
        first_populated_anchor=first_pop_block,
        anchor_width=15,
        sha256=file_sha256(path),
    )


@lru_cache(maxsize=1)
def _load_us_county_name_table() -> dict[str, str]:
    """Load packaged US County enum/display name -> 5-digit county FIPS table."""
    table_path = Path(str(resources.files(US_SPINE_PACKAGE) / US_COUNTY_NAMES_FILENAME))
    if not table_path.exists():
        return {}
    return json.loads(table_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_ct_planning_region_tracts() -> dict[str, tuple[int, ...]]:
    """Load exact CT 2022 planning-region FIPS -> 2020 Census tract GEOID int tuple."""
    table_path = Path(
        str(resources.files(US_SPINE_PACKAGE) / US_CT_PLANNING_REGION_TRACTS_FILENAME)
    )
    if not table_path.exists():
        return {}
    raw = json.loads(table_path.read_text(encoding="utf-8"))
    return {k: tuple(int(t) for t in v) for k, v in raw.items()}


@lru_cache(maxsize=1)
def ct_tract_to_planning_region_map() -> dict[str, str]:
    """Return exact 11-digit 2020 CT tract GEOID -> 5-digit CT 2022 planning-region FIPS."""
    table_path = Path(
        str(resources.files(US_SPINE_PACKAGE) / US_CT_PLANNING_REGION_TRACTS_FILENAME)
    )
    if not table_path.exists():
        return {}
    raw = json.loads(table_path.read_text(encoding="utf-8"))
    return {
        f"{int(tract):011d}": str(pr_fips).zfill(5)
        for pr_fips, tracts in raw.items()
        for tract in tracts
    }


@lru_cache(maxsize=1)
def _load_ct_town_fmr_areas() -> tuple[dict[str, str], dict[str, str]]:
    """Load exact CT 2020 tract/block -> 10-digit HUD town FMR area code (PR + COUSUB)."""
    table_path = Path(
        str(resources.files(US_SPINE_PACKAGE) / US_CT_TOWN_FMR_AREAS_FILENAME)
    )
    if not table_path.exists():
        return {}, {}
    raw = json.loads(table_path.read_text(encoding="utf-8"))
    return dict(raw.get("tract_default", {})), dict(raw.get("block_overrides", {}))


def ct_hud_fmr_area_for_block(block_geoid: str) -> str | None:
    """Return 10-digit HUD town FMR area code (e.g. ``'0914058300'`` for Oxford) for a CT block."""
    text = block_geoid.strip()
    if len(text) < 11 or not text.startswith("09"):
        return None
    tract_default, block_overrides = _load_ct_town_fmr_areas()
    if len(text) == 15 and text in block_overrides:
        return block_overrides[text]
    return tract_default.get(text[:11])


def _is_ascii_digits(text: str) -> bool:
    """Return True only for non-empty ASCII decimal strings (rejects superscripts like '¹')."""
    return bool(text) and text.isascii() and text.isdigit()


def _digits_to_int(text: str, *, key: str, message: str) -> int:
    """Return ``int(text)`` for an ASCII digit string, naming ``key`` if it fails.

    Python converts at most ``sys.get_int_max_str_digits()`` decimal digits
    (4300 by default) and raises ``ValueError`` past that. This raises
    :class:`GeographyConflictError` with ``message`` instead, chained from it.
    """
    try:
        return int(text)
    except ValueError as exc:
        raise GeographyConflictError(message, fields=(key,)) from exc


def _parse_bool_flag(var_name: str, raw: Any) -> bool:
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, (int, np.integer)):
        if int(raw) in (0, 1):
            return bool(int(raw))
        raise GeographyConflictError(
            f"Invalid boolean {var_name}={raw!r}.", fields=(var_name,)
        )
    if isinstance(raw, (str, bytes)):
        text = (raw.decode("utf-8") if isinstance(raw, bytes) else raw).strip().lower()
        if text in ("true", "1", "yes", "t"):
            return True
        if text in ("false", "0", "no", "f"):
            return False
    raise GeographyConflictError(
        f"Invalid boolean {var_name}={raw!r}.", fields=(var_name,)
    )


@lru_cache(maxsize=4)
def load_us_spine(path: str | Path | None = None) -> GeographySpine:
    """Load and cache the US 2020 Census block spine."""
    return _load_us_rle_spine(_resolve_us_spine_path(path))


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8").strip()
    if hasattr(value, "name") and hasattr(value, "value"):
        return str(value.name).strip()
    return str(value).strip()


def _format_int_str(value: int, width: int) -> str:
    return f"{value:0{width}d}" if value > 0 else ""


def _format_int_array_str(
    values: np.ndarray,
    *,
    matched: np.ndarray,
    width: int,
) -> np.ndarray:
    n = len(values)
    out = np.empty(n, dtype=f"<U{width}")
    out[:] = ""
    pos = matched & (values > 0)
    if pos.any():
        fmt = f"{{:0{width}d}}"
        out[pos] = [fmt.format(int(v)) for v in values[pos].tolist()]
    return out


def _normalize_military_state_code(raw: Any) -> str | None:
    if raw is None or isinstance(raw, (int, np.integer, bool)):
        return None
    text = _as_text(raw)
    if text:
        upper = text.upper()
        if upper in MILITARY_POSTAL_STATE_NAMES:
            return MILITARY_POSTAL_STATE_NAMES[upper]
    if hasattr(raw, "value"):
        val_upper = str(raw.value).strip().upper()
        if val_upper in MILITARY_POSTAL_STATE_NAMES:
            return MILITARY_POSTAL_STATE_NAMES[val_upper]
    return None


def _normalize_state_fips(var_name: str, raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
        val = int(raw)
        if val in STATE_FIPS_TO_CODE:
            return val
        raise GeographyConflictError(f"Unknown {var_name}={raw!r}.", fields=(var_name,))
    text = _as_text(raw)
    if not text:
        return None
    upper = text.upper()
    if _is_ascii_digits(upper):
        val = _digits_to_int(
            upper, key=var_name, message=f"Unknown {var_name}={raw!r}."
        )
        if val in STATE_FIPS_TO_CODE:
            return val
        raise GeographyConflictError(f"Unknown {var_name}={raw!r}.", fields=(var_name,))
    if upper in STATE_CODE_TO_FIPS:
        return STATE_CODE_TO_FIPS[upper]
    if upper in STATE_FULL_NAME_TO_FIPS:
        return STATE_FULL_NAME_TO_FIPS[upper]
    if hasattr(raw, "value"):
        val_upper = str(raw.value).strip().upper()
        if val_upper in STATE_CODE_TO_FIPS:
            return STATE_CODE_TO_FIPS[val_upper]
        if val_upper in STATE_FULL_NAME_TO_FIPS:
            return STATE_FULL_NAME_TO_FIPS[val_upper]
    raise GeographyConflictError(f"Unknown {var_name}={raw!r}.", fields=(var_name,))


def _normalize_county_fips(
    var_name: str,
    raw: Any,
    *,
    county_resolver: Callable[[str, Any], str | None] | None = None,
    aliases_applied: dict[str, str] | None = None,
) -> str | None:
    if raw is None:
        return None
    fips: str | None = None
    if var_name == "county_fips":
        if isinstance(raw, bool):
            raise GeographyConflictError(
                f"Invalid county_fips={raw!r}.", fields=(var_name,)
            )
        if isinstance(raw, (int, np.integer)):
            fips = f"{int(raw):05d}"
        else:
            text = _as_text(raw)
            if not text:
                return None
            if _is_ascii_digits(text) and len(text) <= 5:
                fips = text.zfill(5)
            else:
                raise GeographyConflictError(
                    f"Invalid county_fips={raw!r}: expected 5-digit FIPS string.",
                    fields=(var_name,),
                )
    else:
        if county_resolver is not None:
            fips = county_resolver(var_name, raw)
        else:
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                return None
            upper = text.upper()
            if _is_ascii_digits(upper) and len(upper) <= 5:
                fips = upper.zfill(5)
            else:
                table = _load_us_county_name_table()
                fips = table.get(upper) or CT_PLANNING_REGION_NAMES.get(upper)
                if fips is None and hasattr(raw, "value"):
                    val_upper = str(raw.value).strip().upper()
                    fips = table.get(val_upper) or CT_PLANNING_REGION_NAMES.get(
                        val_upper
                    )
                if fips is None:
                    raise GeographyConflictError(
                        f"Unknown {var_name}={raw!r}.", fields=(var_name,)
                    )
    if fips is None:
        return None
    return fips


def _normalize_us_constraints(
    constraints: Mapping[str, Any],
    *,
    county_resolver: Callable[[str, Any], str | None] | None = None,
    aliases_applied: dict[str, str] | None = None,
    sources: dict[str, list[str]] | None = None,
) -> tuple[tuple[str, Any], ...]:
    """Return the canonical constraint items, sorted by the caller's keys.

    When ``sources`` is given, it maps each canonical key to the caller's input
    fields that produced it.
    """
    _require_utf8(constraints, US_CONSTRAINT_VARIABLES)
    has_military_state = any(
        _normalize_military_state_code(constraints.get(k)) is not None
        for k in ("state_name", "state_code", "state_code_str")
    )
    if not has_military_state:
        raw_zip_m = constraints.get("zip_code")
        if raw_zip_m is not None and not isinstance(raw_zip_m, bool):
            zt = _as_text(raw_zip_m)
            if "-" in zt:
                lead, _, tail = zt.partition("-")
                if (
                    len(lead) == 5
                    and _is_ascii_digits(lead)
                    and len(tail) == 4
                    and _is_ascii_digits(tail)
                ):
                    zt = lead
            if (
                len(zt) <= 5
                and _is_ascii_digits(zt)
                and int(zt) > 0
                and _military_state_for_zip(int(zt)) is not None
            ):
                has_military_state = True
    if not has_military_state:
        raw_z3_m = constraints.get("three_digit_zip_code")
        if raw_z3_m is not None and not isinstance(raw_z3_m, bool):
            z3t = _as_text(raw_z3_m)
            if len(z3t) <= 3 and _is_ascii_digits(z3t) and int(z3t) > 0:
                z3i = int(z3t)
                if any(z3i in z3s for z3s in MILITARY_POSTAL_ZIP3.values()):
                    has_military_state = True
    items: list[tuple[str, Any]] = []

    def add(key: str, item: tuple[str, Any]) -> None:
        items.append(item)
        if sources is not None:
            sources.setdefault(item[0], []).append(key)

    for key in sorted(constraints):
        raw = constraints[key]
        # An unknown key reaches the final ``else`` and raises, even with None.
        if raw is None and key in US_CONSTRAINT_VARIABLES:
            continue
        if key == "block_geoid":
            text = _as_text(raw)
            if not text:
                continue
            if not (len(text) == 15 and _is_ascii_digits(text)):
                raise GeographyConflictError(
                    f"Invalid block_geoid={raw!r}: expected 15-digit 2020 Census block GEOID.",
                    fields=(key,),
                )
            add(key, ("block_geoid", text))
        elif key == "tract_geoid":
            text = _as_text(raw)
            if not text:
                continue
            if not (len(text) == 11 and _is_ascii_digits(text)):
                raise GeographyConflictError(
                    f"Invalid tract_geoid={raw!r}: expected 11-digit Census tract GEOID.",
                    fields=(key,),
                )
            add(key, ("tract_geoid", int(text)))
        elif key in ("state_fips", "state_name", "state_code", "state_code_str"):
            if key == "state_fips" and has_military_state:
                if (
                    isinstance(raw, (int, np.integer))
                    and not isinstance(raw, bool)
                    and int(raw) == 0
                ) or (
                    isinstance(raw, (str, bytes))
                    and _is_ascii_digits(_as_text(raw))
                    and _digits_to_int(
                        _as_text(raw), key=key, message=f"Unknown {key}={raw!r}."
                    )
                    == 0
                ):
                    continue
            if key != "state_fips":
                mil_code = _normalize_military_state_code(raw)
                if mil_code is not None:
                    add(key, ("military_state_code", mil_code))
                    continue
            sf = _normalize_state_fips(key, raw)
            if sf is not None:
                add(key, ("state_fips", sf))
        elif key in ("county_fips", "county", "county_str"):
            cf = _normalize_county_fips(
                key,
                raw,
                county_resolver=county_resolver,
                aliases_applied=aliases_applied,
            )
            if cf is not None:
                if cf in CT_PLANNING_REGION_TO_LEGACY_COUNTY_FIPS:
                    add(key, ("ct_planning_region", cf))
                else:
                    add(key, ("county_fips", cf))
        elif key == "place_fips":
            text = _as_text(raw)
            if not text or text == "00000":
                continue
            # Zero is the spine's missing-value marker, so a zero place code is
            # refused rather than matched; "00000" above is an omission.
            if len(text) == 7 and _is_ascii_digits(text) and int(text[2:]):
                add(key, ("state_fips", int(text[:2])))
                add(key, ("place_fips", int(text[2:])))
            elif len(text) <= 5 and _is_ascii_digits(text) and int(text):
                add(key, ("place_fips", int(text)))
            else:
                raise GeographyConflictError(
                    f"Invalid place_fips={raw!r}.", fields=(key,)
                )
        elif key == "cbsa_code":
            text = _as_text(raw)
            if not text or text == "00000":
                continue
            if len(text) <= 5 and _is_ascii_digits(text) and int(text):
                add(key, ("cbsa_code", int(text)))
            else:
                raise GeographyConflictError(
                    f"Invalid cbsa_code={raw!r}.", fields=(key,)
                )
        elif key in ("zcta", "zip_code"):
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            if "-" in text:
                lead, _, tail = text.partition("-")
                if (
                    len(lead) == 5
                    and _is_ascii_digits(lead)
                    and len(tail) == 4
                    and _is_ascii_digits(tail)
                ):
                    text = lead
            if len(text) <= 5 and _is_ascii_digits(text):
                zcta_int = int(text)
                if zcta_int == 0:
                    raise GeographyConflictError(
                        f"Unknown {key}={raw!r}.", fields=(key,)
                    )
                add(key, ("zcta" if key == "zcta" else "zip_code", zcta_int))
            else:
                raise GeographyConflictError(f"Invalid {key}={raw!r}.", fields=(key,))
        elif key == "three_digit_zip_code":
            text = _as_text(raw)
            if not text or text.upper() == "UNKNOWN":
                continue
            if len(text) <= 3 and _is_ascii_digits(text):
                zip3_int = int(text)
                if zip3_int == 0:
                    raise GeographyConflictError(
                        f"Unknown three_digit_zip_code={raw!r}.", fields=(key,)
                    )
                add(key, ("three_digit_zip_code", zip3_int))
            else:
                raise GeographyConflictError(
                    f"Invalid three_digit_zip_code={raw!r}.", fields=(key,)
                )
        elif key == "congressional_district_geoid":
            if isinstance(raw, bool):
                raise GeographyConflictError(
                    f"Invalid congressional_district_geoid={raw!r}.", fields=(key,)
                )
            text = _as_text(raw)
            if not text:
                continue
            if not _is_ascii_digits(text):
                raise GeographyConflictError(
                    f"Invalid congressional_district_geoid={raw!r}.", fields=(key,)
                )
            val = _digits_to_int(
                text,
                key=key,
                message=f"Invalid congressional_district_geoid={raw!r}.",
            )
            if val == 0:
                continue
            add(key, ("congressional_district_geoid", val))
        elif key in ("sldu", "sldl"):
            text = _as_text(raw)
            if not text:
                continue
            if len(text) != 3:
                raise GeographyConflictError(
                    f"Invalid {key}={raw!r}: expected 3-character district code.",
                    fields=(key,),
                )
            add(key, (key, text))
        elif key == "puma":
            text = _as_text(raw)
            if not text or text == "00000":
                continue
            if len(text) == 7 and _is_ascii_digits(text) and int(text):
                add(key, ("puma", int(text)))
            elif len(text) <= 5 and _is_ascii_digits(text) and int(text):
                add(key, ("puma5", int(text)))
            else:
                raise GeographyConflictError(f"Invalid puma={raw!r}.", fields=(key,))
        elif key == "school_district":
            text = _as_text(raw)
            if not text or text == "0000000":
                continue
            if len(text) == 7 and _is_ascii_digits(text):
                add(key, ("school_district", int(text)))
            else:
                raise GeographyConflictError(
                    f"Invalid school_district={raw!r}: expected 7-digit NCES LEAID.",
                    fields=(key,),
                )
        elif key in PLACE_FLAG_CONDITIONS:
            add(key, (f"place_flag:{key}", _parse_bool_flag(key, raw)))
        elif key in COUNTY_FLAG_CONDITIONS:
            add(key, (f"county_flag:{key}", _parse_bool_flag(key, raw)))
        elif key in STATE_FLAG_CONDITIONS:
            add(key, (f"state_flag:{key}", _parse_bool_flag(key, raw)))
        else:
            raise GeographyConflictError(
                f"Unknown US geography constraint {key!r}.", fields=(key,)
            )
    return tuple(items)


def _resolve_military_postal(
    canonical: tuple[tuple[str, Any], ...],
    raw_constraints: Mapping[str, Any],
    *,
    sources: Mapping[str, Sequence[str]],
) -> ResolvedGeography | None:
    mil_codes = {str(v) for k, v in canonical if k == "military_state_code"}
    zip_values = {int(v) for k, v in canonical if k == "zip_code"}
    zip3_values = {int(v) for k, v in canonical if k == "three_digit_zip_code"}
    mil_zip_codes = {
        mc for z in zip_values if (mc := _military_state_for_zip(z)) is not None
    }
    mil_zip3_codes = {
        mc
        for z3 in zip3_values
        for mc, prefixes in MILITARY_POSTAL_ZIP3.items()
        if z3 in prefixes
    }
    if not mil_codes and not mil_zip_codes and not mil_zip3_codes:
        return None
    # The canonical keys whose values make this an Armed Forces address.
    military_keys = [
        key
        for key, codes in (
            ("military_state_code", mil_codes),
            ("zip_code", mil_zip_codes),
            ("three_digit_zip_code", mil_zip3_codes),
        )
        if codes
    ]

    for key, val in canonical:
        if key in ("military_state_code", "zip_code", "three_digit_zip_code"):
            continue
        if key.startswith(("place_flag:", "county_flag:", "state_flag:")):
            if val is True:
                raise GeographyConflictError(
                    f"Conflicting Armed Forces postal constraints: {dict(raw_constraints)}.",
                    fields=_caller_fields(sources, [key, *military_keys]),
                )
            continue
        raise GeographyConflictError(
            f"Unsupported or conflicting constraint {key}={val!r} for Armed Forces "
            f"postal geography in {dict(raw_constraints)}.",
            fields=_caller_fields(sources, [key, *military_keys]),
        )

    all_codes = mil_codes | mil_zip_codes | mil_zip3_codes
    if len(all_codes) > 1:
        raise GeographyConflictError(
            f"Conflicting geographic constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, military_keys),
        )
    if len(zip_values) > 1:
        raise GeographyConflictError(
            f"Conflicting zip_code constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, ["zip_code"]),
        )
    if len(zip3_values) > 1:
        raise GeographyConflictError(
            f"Conflicting three_digit_zip_code constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, ["three_digit_zip_code"]),
        )

    code = next(iter(all_codes))
    zip_str = ""
    zip3_str = ""
    if zip_values:
        zip_int = next(iter(zip_values))
        if _military_state_for_zip(zip_int) != code:
            raise GeographyConflictError(
                f"zip_code={zip_int:05d} does not belong to Armed Forces code "
                f"{code} in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["zip_code", *military_keys]),
            )
        zip_str = f"{zip_int:05d}"
        zip3_str = zip_str[:3]
    if zip3_values:
        zip3_int = next(iter(zip3_values))
        if zip3_int not in MILITARY_POSTAL_ZIP3.get(code, frozenset()):
            raise GeographyConflictError(
                f"three_digit_zip_code={zip3_int:03d} does not belong to Armed Forces "
                f"code {code} in {dict(raw_constraints)}.",
                fields=_caller_fields(
                    sources, ["three_digit_zip_code", *military_keys]
                ),
            )
        if zip_str and int(zip3_str) != zip3_int:
            raise GeographyConflictError(
                f"Conflicting zip_code={zip_str!r} and three_digit_zip_code={zip3_int:03d} "
                f"in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["three_digit_zip_code", "zip_code"]),
            )
        zip3_str = f"{zip3_int:03d}"

    attrs: dict[str, Any] = {
        "block_geoid": "",
        "state_fips": 0,
        "state_code": code,
        "county_fips": "",
    }
    if zip_str:
        attrs["zip_code"] = zip_str
    if zip3_str:
        attrs["three_digit_zip_code"] = zip3_str
    return ResolvedGeography(
        country="us",
        anchor_name="block_geoid",
        anchor="",
        attributes=attrs,
        is_passthrough=True,
    )


def _resolve_outlying_territory(
    canonical: tuple[tuple[str, Any], ...],
    raw_constraints: Mapping[str, Any],
    *,
    sources: Mapping[str, Sequence[str]],
) -> ResolvedGeography | None:
    state_values = {v for k, v in canonical if k == "state_fips"}
    county_values = {v for k, v in canonical if k == "county_fips"}
    zip_values = {int(v) for k, v in canonical if k == "zip_code"}
    zip3_values = {int(v) for k, v in canonical if k == "three_digit_zip_code"}
    territory_states = state_values & OUTLYING_TERRITORY_STATE_FIPS
    territory_county_states = {
        int(c[:2]) for c in county_values if int(c[:2]) in OUTLYING_TERRITORY_STATE_FIPS
    }
    territory_zip_states = {
        sf for z in zip_values if (sf := _territory_state_for_zip(z)) is not None
    }
    # Exclusive outlying-territory 3-digit ZIP prefixes (e.g. 008 -> USVI;
    # excludes 967 shared with Hawaii and 969 shared across GU/MP/PW).
    _exclusive_territory_zip3 = {8: 78}
    territory_zip3_states = {
        _exclusive_territory_zip3[z3]
        for z3 in zip3_values
        if z3 in _exclusive_territory_zip3
    }
    if (
        not territory_states
        and not territory_county_states
        and not territory_zip_states
        and not territory_zip3_states
    ):
        return None
    # The canonical keys whose values place this in an outlying territory, and
    # the ones that name a state (or a county, ZIP or ZIP prefix that implies one).
    territory_keys = [
        key
        for key, states in (
            ("state_fips", territory_states),
            ("county_fips", territory_county_states),
            ("zip_code", territory_zip_states),
            ("three_digit_zip_code", territory_zip3_states),
        )
        if states
    ]
    state_keys = [
        key
        for key, states in (
            ("state_fips", state_values),
            ("county_fips", county_values),
            ("zip_code", territory_zip_states),
            ("three_digit_zip_code", territory_zip3_states),
        )
        if states
    ]

    # Outlying territories (AS, GU, MP, VI) are outside the 50+DC+PR 2020 block
    # spine; allow state, county, postal ZIP/3-digit ZIP, and False flags, and
    # reject any incompatible spine-only constraint (block, ZCTA, NYC flag, etc.).
    for key, val in canonical:
        if key in ("state_fips", "county_fips", "zip_code", "three_digit_zip_code"):
            continue
        if key.startswith(("place_flag:", "county_flag:", "state_flag:")):
            if val is True:
                raise GeographyConflictError(
                    f"Conflicting outlying territory constraints: {dict(raw_constraints)}.",
                    fields=_caller_fields(sources, [key, *territory_keys]),
                )
            continue
        raise GeographyConflictError(
            f"Unsupported or conflicting constraint {key}={val!r} for outlying "
            f"territory in {dict(raw_constraints)}.",
            fields=_caller_fields(sources, [key, *territory_keys]),
        )

    all_states = (
        state_values
        | {int(c[:2]) for c in county_values}
        | territory_zip_states
        | territory_zip3_states
    )
    if len(all_states) > 1:
        raise GeographyConflictError(
            f"Conflicting geographic constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, state_keys),
        )
    if len(county_values) > 1:
        raise GeographyConflictError(
            f"Conflicting county constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, ["county_fips"]),
        )
    if len(zip_values) > 1:
        raise GeographyConflictError(
            f"Conflicting zip_code constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, ["zip_code"]),
        )
    if len(zip3_values) > 1:
        raise GeographyConflictError(
            f"Conflicting three_digit_zip_code constraints: {dict(raw_constraints)}.",
            fields=_caller_fields(sources, ["three_digit_zip_code"]),
        )
    for cf in county_values:
        if cf not in OUTLYING_TERRITORY_COUNTY_FIPS:
            raise GeographyConflictError(
                f"Unknown territory county_fips={cf!r} in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["county_fips"]),
            )
    state_fips = next(iter(all_states))
    county_fips = next(iter(county_values), "")
    zip_str = ""
    zip3_str = ""
    if zip_values:
        zip_int = next(iter(zip_values))
        if _territory_state_for_zip(zip_int) != state_fips:
            raise GeographyConflictError(
                f"zip_code={zip_int:05d} does not belong to outlying territory "
                f"{STATE_FIPS_TO_CODE[state_fips]} in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["zip_code", *state_keys]),
            )
        allowed_counties = _territory_counties_for_zip(zip_int) or frozenset()
        if county_fips and allowed_counties and county_fips not in allowed_counties:
            raise GeographyConflictError(
                f"zip_code={zip_int:05d} conflicts with county_fips={county_fips!r} "
                f"in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["county_fips", "zip_code"]),
            )
        if not county_fips and len(allowed_counties) == 1:
            county_fips = next(iter(allowed_counties))
        zip_str = f"{zip_int:05d}"
        zip3_str = zip_str[:3]
    if zip3_values:
        zip3_int = next(iter(zip3_values))
        if zip3_int not in OUTLYING_TERRITORY_ZIP3.get(state_fips, frozenset()):
            raise GeographyConflictError(
                f"three_digit_zip_code={zip3_int:03d} does not belong to outlying "
                f"territory {STATE_FIPS_TO_CODE[state_fips]} in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["three_digit_zip_code", *state_keys]),
            )
        if zip_str and int(zip3_str) != zip3_int:
            raise GeographyConflictError(
                f"Conflicting zip_code={zip_str!r} and three_digit_zip_code={zip3_int:03d} "
                f"in {dict(raw_constraints)}.",
                fields=_caller_fields(sources, ["three_digit_zip_code", "zip_code"]),
            )
        zip3_str = f"{zip3_int:03d}"
    attrs: dict[str, Any] = {
        "block_geoid": "",
        "state_fips": state_fips,
        "state_code": STATE_FIPS_TO_CODE[state_fips],
        "county_fips": county_fips,
    }
    if zip_str:
        attrs["zip_code"] = zip_str
    if zip3_str:
        attrs["three_digit_zip_code"] = zip3_str
    return ResolvedGeography(
        country="us",
        anchor_name="block_geoid",
        anchor="",
        attributes=attrs,
        is_passthrough=True,
    )


def _materialize_us_row(
    spine: GeographySpine, idx: int, block_str: str
) -> dict[str, Any]:
    sf = int(block_str[:2])
    cf = block_str[:5]
    place_int = spine.get_value_at(idx, "place_fips")
    cbsa_int = spine.get_value_at(idx, "cbsa_code")
    zcta_int = spine.get_value_at(idx, "zcta")
    cd_int = spine.get_value_at(idx, "congressional_district_geoid")
    puma_int = spine.get_value_at(idx, "puma")
    sd_int = spine.get_value_at(idx, "school_district")
    zcta_str = _format_int_str(zcta_int, 5)
    attrs: dict[str, Any] = {
        "block_geoid": block_str,
        "state_fips": sf,
        "state_code": STATE_FIPS_TO_CODE[sf],
        "county_fips": cf,
        "tract_geoid": block_str[:11],
        "place_fips": _format_int_str(place_int, 5),
        "cbsa_code": _format_int_str(cbsa_int, 5),
        "zcta": zcta_str,
        "zip_code": zcta_str,
        "three_digit_zip_code": zcta_str[:3] if zcta_str else "",
        "congressional_district_geoid": cd_int,
        "sldu": spine.get_value_at(idx, "sldu"),
        "sldl": spine.get_value_at(idx, "sldl"),
        "puma": _format_int_str(puma_int % 100_000, 5) if puma_int > 0 else "",
        "puma_geoid": _format_int_str(puma_int, 7),
        "school_district": _format_int_str(sd_int, 7),
    }
    # Populate all declared derived geography flags using the exact same
    # condition tables and precedence (place > county > state) used for resolution.
    cf_int = int(cf)
    for flag_name, req_sf in STATE_FLAG_CONDITIONS.items():
        attrs[flag_name] = sf == req_sf
    for flag_name, req_cf in COUNTY_FLAG_CONDITIONS.items():
        attrs[flag_name] = cf_int == req_cf
    for flag_name, (req_sf, req_place) in PLACE_FLAG_CONDITIONS.items():
        attrs[flag_name] = sf == req_sf and place_int == req_place
    return attrs


# Highest assigned USPS 5-digit ZIP code (99950, Ketchikan, AK).
_MAX_USPS_ZIP_INT = 99950


@lru_cache(maxsize=8)
def _known_zcta_set(spine_path: str | None) -> frozenset[int]:
    spine = load_us_spine(spine_path)
    vals = np.unique(spine.int_columns["zcta"][spine.populated_mask])
    return frozenset(int(v) for v in vals.tolist() if int(v) > 0)


@lru_cache(maxsize=8)
def _unpopulated_zcta_jurisdictions(
    spine_path: str | None,
) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Map unpopulated-only 2020 Census ZCTAs to their exact (county_fips, state_fips) tuples."""
    spine = load_us_spine(spine_path)
    pop_zctas = _known_zcta_set(spine_path)
    zcta_col = spine.int_columns["zcta"]
    cf_col = spine.int_columns["county_fips"]
    sf_col = spine.int_columns["state_fips"]
    unpop_mask = (~spine.populated_mask) & (zcta_col > 0)
    if not unpop_mask.any():
        return {}
    unpop_z = zcta_col[unpop_mask]
    unpop_cf = cf_col[unpop_mask]
    unpop_sf = sf_col[unpop_mask]
    by_zcta: dict[int, tuple[set[int], set[int]]] = {}
    for z, cf, sf in zip(
        unpop_z.tolist(), unpop_cf.tolist(), unpop_sf.tolist(), strict=True
    ):
        zi = int(z)
        if zi in pop_zctas:
            continue
        entry = by_zcta.get(zi)
        if entry is None:
            entry = (set(), set())
            by_zcta[zi] = entry
        entry[0].add(int(cf))
        entry[1].add(int(sf))
    return {
        zi: (tuple(sorted(cfs)), tuple(sorted(sfs)))
        for zi, (cfs, sfs) in by_zcta.items()
    }


def _single_row_matches_us(
    spine: GeographySpine,
    idx: int,
    key: str,
    val: Any,
    *,
    known_zctas: frozenset[int] | None = None,
    unpop_zcta_jurisdictions: Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]
    | None = None,
) -> bool:
    if key == "zip_code":
        zip_int = int(val)
        if known_zctas is not None and zip_int in known_zctas:
            return spine.row_matches(idx, "zcta", zip_int)
        if unpop_zcta_jurisdictions is not None and zip_int in unpop_zcta_jurisdictions:
            exact_cfs, _exact_sfs = unpop_zcta_jurisdictions[zip_int]
            row_cf = int(spine.int_columns["county_fips"][idx])
            if row_cf not in exact_cfs:
                return False
            scf = zip_int // 100
            cf_m = np.isin(spine.int_columns["county_fips"], exact_cfs)
            if (
                spine.column_mask("three_digit_zip_code", scf)
                & cf_m
                & spine.populated_mask
            ).any():
                return spine.row_matches(idx, "three_digit_zip_code", scf)
            return True
        if 1 <= zip_int <= _MAX_USPS_ZIP_INT:
            return spine.row_matches(idx, "three_digit_zip_code", zip_int // 100)
        return False
    if key == "county_fips":
        return spine.row_matches(idx, "county_fips", int(val))
    if key == "ct_planning_region":
        tracts = _load_ct_planning_region_tracts().get(str(val), ())
        return int(spine.int_columns["tract_geoid"][idx]) in set(tracts)
    if key.startswith("place_flag:"):
        sf, pf = PLACE_FLAG_CONDITIONS[key.split(":", 1)[1]]
        actual = spine.row_matches(idx, "state_fips", sf) and spine.row_matches(
            idx, "place_fips", pf
        )
        return actual is bool(val)
    if key.startswith("county_flag:"):
        cf = COUNTY_FLAG_CONDITIONS[key.split(":", 1)[1]]
        return spine.row_matches(idx, "county_fips", cf) is bool(val)
    if key.startswith("state_flag:"):
        sf = STATE_FLAG_CONDITIONS[key.split(":", 1)[1]]
        return spine.row_matches(idx, "state_fips", sf) is bool(val)
    return spine.row_matches(idx, key, val)


def _predicate_for_us(
    key: str,
    val: Any,
    *,
    known_zctas: frozenset[int] | None = None,
    unpop_zcta_jurisdictions: Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]
    | None = None,
) -> Callable[[GeographySpine], np.ndarray]:
    if key == "zip_code":
        zip_int = int(val)
        if known_zctas is not None and zip_int in known_zctas:
            return lambda s: s.column_mask("zcta", zip_int)
        if unpop_zcta_jurisdictions is not None and zip_int in unpop_zcta_jurisdictions:
            exact_cfs, _exact_sfs = unpop_zcta_jurisdictions[zip_int]
            scf = zip_int // 100

            def _unpop_pred(s: GeographySpine) -> np.ndarray:
                cf_m = np.isin(s.int_columns["county_fips"], exact_cfs)
                scf_cf_m = s.column_mask("three_digit_zip_code", scf) & cf_m
                if (scf_cf_m & s.populated_mask).any():
                    return scf_cf_m
                return cf_m

            return _unpop_pred
        if 1 <= zip_int <= _MAX_USPS_ZIP_INT:
            scf = zip_int // 100
            return lambda s: s.column_mask("three_digit_zip_code", scf)
        return lambda s: np.zeros(len(s.populated_mask), dtype=bool)
    if key == "county_fips":
        cf_int = int(val)
        return lambda s: s.column_mask("county_fips", cf_int)
    if key == "ct_planning_region":
        tracts = np.asarray(
            _load_ct_planning_region_tracts().get(str(val), ()), dtype=np.int64
        )
        return lambda s: np.isin(s.int_columns["tract_geoid"], tracts)
    if key.startswith("place_flag:"):
        sf, pf = PLACE_FLAG_CONDITIONS[key.split(":", 1)[1]]
        flag_val = bool(val)
        return lambda s: (
            (s.column_mask("state_fips", sf) & s.column_mask("place_fips", pf))
            if flag_val
            else ~(s.column_mask("state_fips", sf) & s.column_mask("place_fips", pf))
        )
    if key.startswith("county_flag:"):
        cf_int = COUNTY_FLAG_CONDITIONS[key.split(":", 1)[1]]
        flag_val = bool(val)
        return lambda s: (
            s.column_mask("county_fips", cf_int)
            if flag_val
            else ~s.column_mask("county_fips", cf_int)
        )
    if key.startswith("state_flag:"):
        sf = STATE_FLAG_CONDITIONS[key.split(":", 1)[1]]
        flag_val = bool(val)
        return lambda s: (
            s.column_mask("state_fips", sf)
            if flag_val
            else ~s.column_mask("state_fips", sf)
        )
    return lambda s: s.column_mask(key, val)


@lru_cache(maxsize=8192)
def _resolve_us_canonical_cached(
    canonical: tuple[tuple[str, Any], ...],
    spine_path: str | None,
) -> tuple[int, str]:
    spine = load_us_spine(spine_path)
    zip_vals = [int(v) for k, v in canonical if k == "zip_code"]
    zip3_vals = [int(v) for k, v in canonical if k == "three_digit_zip_code"]
    has_zip_code = bool(zip_vals)
    known_zctas = _known_zcta_set(spine_path) if has_zip_code else None
    unpop_zcta_jurisdictions = (
        _unpopulated_zcta_jurisdictions(spine_path) if has_zip_code else None
    )
    if zip_vals and zip3_vals:
        for zv in zip_vals:
            for z3v in zip3_vals:
                if zv // 100 != z3v:
                    raise GeographyConflictError(
                        f"Conflicting zip_code={zv:05d} and "
                        f"three_digit_zip_code={z3v:03d}.",
                        fields=("three_digit_zip_code", "zip_code"),
                    )
    skip_proxy_zip3 = bool(
        zip_vals
        and zip3_vals
        and unpop_zcta_jurisdictions is not None
        and any(zv in unpop_zcta_jurisdictions for zv in zip_vals)
    )

    block_vals = [v for k, v in canonical if k == "block_geoid"]
    if block_vals:
        if len(set(block_vals)) > 1:
            raise GeographyConflictError(
                f"Conflicting block_geoid values: {sorted(set(block_vals))}.",
                fields=("block_geoid",),
            )
        block_str = block_vals[0]
        idx = spine.find_anchor_index(block_str)
        if idx is None:
            raise GeographyConflictError(
                f"Unknown 2020 Census block_geoid={block_str}.",
                fields=("block_geoid",),
            )
        for key, val in canonical:
            if key == "block_geoid":
                continue
            if skip_proxy_zip3 and key == "three_digit_zip_code":
                continue
            if not _single_row_matches_us(
                spine,
                idx,
                key,
                val,
                known_zctas=known_zctas,
                unpop_zcta_jurisdictions=unpop_zcta_jurisdictions,
            ):
                raise GeographyConflictError(
                    f"block_geoid={block_str} conflicts with {key}={val!r}.",
                    fields=("block_geoid", key),
                )
        return idx, block_str

    applied = [
        (k, v)
        for k, v in canonical
        if not (skip_proxy_zip3 and k == "three_digit_zip_code")
    ]
    predicates = [
        _predicate_for_us(
            k,
            v,
            known_zctas=known_zctas,
            unpop_zcta_jurisdictions=unpop_zcta_jurisdictions,
        )
        for k, v in applied
    ]
    predicate_keys = [k for k, _ in applied]
    formatted = ", ".join(f"{k}={v!r}" for k, v in canonical)

    has_exact_zip_or_zcta = any(
        k == "zcta"
        or (
            k == "zip_code"
            and (
                (known_zctas is not None and int(v) in known_zctas)
                or (
                    unpop_zcta_jurisdictions is not None
                    and int(v) in unpop_zcta_jurisdictions
                )
            )
        )
        for k, v in canonical
    )
    # The canonical keys of constraints that only fix a 3-digit ZIP prefix.
    prefix_keys: list[str] = []
    for key, val in canonical:
        if (
            key == "three_digit_zip_code"
            and not skip_proxy_zip3
            and not has_exact_zip_or_zcta
        ):
            prefix_keys.append(key)
            continue
        if key == "zip_code":
            zip_int = int(val)
            if (known_zctas is not None and zip_int in known_zctas) or (
                unpop_zcta_jurisdictions is not None
                and zip_int in unpop_zcta_jurisdictions
            ):
                continue
            if 1 <= zip_int <= _MAX_USPS_ZIP_INT:
                prefix_keys.append(key)

    if not prefix_keys:
        return spine.resolve_mask(
            predicates, error_context=f"[{formatted}]", fields=predicate_keys
        )

    mask = spine._intersect_mask(
        predicates, error_context=f"[{formatted}]", fields=predicate_keys
    )
    states_in_mask = np.unique(spine.int_columns["state_fips"][mask])
    if len(states_in_mask) > 1:
        raise GeographyConflictError(
            f"Ambiguous 3-digit ZIP prefix constraints [{formatted}] span multiple "
            "states; supply state_code, county_fips, or a state-disambiguating "
            "constraint.",
            fields=tuple(prefix_keys),
        )
    best_idx = int(np.argmax(mask))
    return best_idx, spine.format_anchor_at(best_idx)


class USGeographyResolver:
    """US 2020 Census block resolver over ``us_block_spine_2020.npz``."""

    country = "us"
    anchor_name = "block_geoid"
    constraint_variables = US_CONSTRAINT_VARIABLES
    derived_variables = US_DERIVED_VARIABLES

    def __init__(
        self,
        *,
        spine_path: str | Path | None = None,
        county_resolver: Callable[[str, Any], str | None] | None = None,
    ) -> None:
        self._spine_path = str(spine_path) if spine_path is not None else None
        self._county_resolver = county_resolver

    def load_spine(self) -> GeographySpine:
        return load_us_spine(self._spine_path)

    def default_anchor(self) -> str:
        """Default populated CA block (consistent with California default state)."""
        try:
            return self.resolve({"state_fips": 6}).anchor
        except GeographyConflictError as exc:
            # The caller gave no input, so the default's own key is not theirs.
            raise GeographyConflictError(*exc.args) from exc

    def first_county_fips_for_state(self, state_fips: int) -> str:
        """Return the 5-digit county FIPS of the first populated block in ``state_fips``."""
        if state_fips in OUTLYING_TERRITORY_STATE_FIPS:
            return ""
        return self.resolve({"state_fips": state_fips}).attributes["county_fips"]

    @staticmethod
    def _extract_vintages(spine: GeographySpine) -> dict[str, Any]:
        if "layer_vintages" in spine.metadata:
            return dict(spine.metadata["layer_vintages"])
        out: dict[str, Any] = {}
        if "block_vintage" in spine.metadata:
            out["block"] = spine.metadata["block_vintage"]
        layers = spine.metadata.get("layers")
        if isinstance(layers, Mapping):
            for layer_name, info in layers.items():
                if isinstance(info, Mapping) and "vintage" in info:
                    out[str(layer_name)] = info["vintage"]
        return out

    @staticmethod
    def _clean_supplied_fields(
        canonical: tuple[tuple[str, Any], ...],
    ) -> tuple[str, ...]:
        cleaned: set[str] = set()
        for k, _ in canonical:
            if ":" in k:
                cleaned.add(k.split(":", 1)[1])
            elif k == "ct_planning_region":
                cleaned.add("county_fips")
            elif k == "military_state_code":
                cleaned.add("state_code")
            else:
                cleaned.add(k)
        return tuple(sorted(cleaned))

    def resolve(
        self,
        constraints: Mapping[str, Any],
        *,
        county_resolver: Callable[[str, Any], str | None] | None = None,
    ) -> ResolvedGeography:
        """Resolve any compatible subset of US geographic inputs to one block.

        Coarse inputs return the smallest populated block that matches them
        all. An exact ``block_geoid`` is returned as given, populated or not,
        once every other input agrees with its row.

        Omitted input is skipped: a known key whose value is ``None`` or,
        once stripped of whitespace, empty, except that the ``in_*`` flags
        reject an empty value. ``"UNKNOWN"``, the country models' value for
        an unset input, is omitted too, in any letter case, under ``county``,
        ``county_str``, ``zcta``, ``zip_code`` and ``three_digit_zip_code``;
        under any other key it raises. A custom ``county_resolver`` receives
        ``county`` and ``county_str`` values as given, empty and ``"UNKNOWN"``
        included, and skips the input by returning ``None``.

        A few codes also mean omitted, as exact strings unless noted:
        ``"00000"`` under ``place_fips``, ``cbsa_code`` and ``puma``;
        ``"0000000"`` under ``school_district``; zero, in any digit spelling,
        under ``congressional_district_geoid``; and a zero ``state_fips``
        given with an Armed Forces postal code. Any other zero ``place_fips``
        (the place part of a seven-digit place GEOID included), ``cbsa_code``
        or ``puma`` raises, because zero is the spine's missing-value marker.
        """
        effective_county_resolver = county_resolver or self._county_resolver
        aliases_applied: dict[str, str] = {}
        sources: dict[str, list[str]] = {}
        canonical = _normalize_us_constraints(
            constraints,
            county_resolver=effective_county_resolver,
            aliases_applied=aliases_applied,
            sources=sources,
        )
        supplied_keys = self._clean_supplied_fields(canonical)
        if not canonical:
            try:
                idx, block_str = _resolve_us_canonical_cached(
                    (("state_fips", 6),), self._spine_path
                )
            except GeographyConflictError as exc:
                # The caller gave no input, so the default's own key is not theirs.
                raise GeographyConflictError(*exc.args) from exc
            spine = self.load_spine()
            attrs = _materialize_us_row(spine, idx, block_str)
            return ResolvedGeography(
                country="us",
                anchor_name="block_geoid",
                anchor=block_str,
                attributes=attrs,
                supplied_fields=(),
                inferred_fields=tuple(sorted(attrs.keys())),
                spine_sha256=spine.sha256,
                vintages=self._extract_vintages(spine),
                aliases_applied=aliases_applied,
            )

        passthrough = _resolve_military_postal(
            canonical, constraints, sources=sources
        ) or _resolve_outlying_territory(canonical, constraints, sources=sources)
        if passthrough is not None:
            spine = self.load_spine()
            inferred = tuple(
                sorted(k for k in passthrough.attributes if k not in set(supplied_keys))
            )
            return ResolvedGeography(
                country=passthrough.country,
                anchor_name=passthrough.anchor_name,
                anchor=passthrough.anchor,
                attributes=passthrough.attributes,
                is_passthrough=True,
                supplied_fields=supplied_keys,
                inferred_fields=inferred,
                spine_sha256=spine.sha256,
                vintages=self._extract_vintages(spine),
                aliases_applied=aliases_applied,
            )

        try:
            idx, block_str = _resolve_us_canonical_cached(canonical, self._spine_path)
        except GeographyConflictError as exc:
            raise GeographyConflictError(
                f"Incompatible or unknown geographic inputs {dict(constraints)}: {exc}",
                fields=_caller_fields(sources, exc.fields),
            ) from exc

        spine = self.load_spine()
        attrs = _materialize_us_row(spine, idx, block_str)
        known_zctas = (
            _known_zcta_set(self._spine_path)
            if any(k == "zip_code" for k, _ in canonical)
            else None
        )
        used_zip_scf_fallback = False
        for k, v in canonical:
            if k == "ct_planning_region":
                aliases_applied["county_fips"] = f"{v}->{attrs['county_fips']}"
            elif (
                k == "zip_code"
                and known_zctas is not None
                and int(v) not in known_zctas
            ):
                zip_str = f"{int(v):05d}"
                attrs["zip_code"] = zip_str
                attrs["three_digit_zip_code"] = zip_str[:3]
                aliases_applied["zip_code_scf_fallback"] = (
                    f"{zip_str}->{int(v) // 100:03d}"
                )
                used_zip_scf_fallback = True
        supplied_set = set(supplied_keys)
        if "state_fips" in supplied_set:
            supplied_set.add("state_code")
        if "zcta" in supplied_set:
            supplied_set.add("zip_code")
        if "zip_code" in supplied_set:
            if not used_zip_scf_fallback:
                supplied_set.add("zcta")
            supplied_set.add("three_digit_zip_code")
        inferred = tuple(sorted(k for k in attrs if k not in supplied_set))
        return ResolvedGeography(
            country="us",
            anchor_name="block_geoid",
            anchor=block_str,
            attributes=attrs,
            supplied_fields=supplied_keys,
            inferred_fields=inferred,
            spine_sha256=spine.sha256,
            vintages=self._extract_vintages(spine),
            aliases_applied=aliases_applied,
        )

    def lookup(self, block_geoids: Sequence[Any] | np.ndarray) -> USBlockAttributes:
        """Vectorized lookup of all crosswalk columns for an array of block GEOIDs."""
        spine = self.load_spine()
        indices = spine.find_anchor_indices(block_geoids)
        matched = indices >= 0
        return USBlockAttributes(
            matched=matched,
            place_fips=_format_int_array_str(
                spine.lookup_column(indices, "place_fips"), matched=matched, width=5
            ),
            cbsa_code=_format_int_array_str(
                spine.lookup_column(indices, "cbsa_code"), matched=matched, width=5
            ),
            zcta=_format_int_array_str(
                spine.lookup_column(indices, "zcta"), matched=matched, width=5
            ),
            congressional_district_geoid=spine.lookup_column(
                indices, "congressional_district_geoid", missing_int=0
            ).astype(np.int64),
            sldu=spine.lookup_column(indices, "sldu", missing_str=""),
            sldl=spine.lookup_column(indices, "sldl", missing_str=""),
            puma=_format_int_array_str(
                spine.lookup_column(indices, "puma5"), matched=matched, width=5
            ),
            school_district=_format_int_array_str(
                spine.lookup_column(indices, "school_district"),
                matched=matched,
                width=7,
            ),
        )
