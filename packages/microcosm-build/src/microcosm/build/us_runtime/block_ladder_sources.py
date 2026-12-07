"""Parsers for the primary Census/OMB sources behind the US block ladder.

Each function parses one source format into plain mappings keyed by the
15-digit 2020 tabulation-block geoid (as ``int``), and
:func:`assemble_us_block_ladder` joins them into the array payload the
ladder artifact stores. Download orchestration lives in
``tools/build_us_block_ladder_artifact.py``; everything here is pure and
unit-testable.

Sources and their formats (verified against the published files):

- 119th Congressional District BEF (``cd119.zip`` → ``NationalCD119.txt``):
  comma-delimited ``GEOID,CDFP``; ``ZZ`` marks blocks assigned to no district
  (large water bodies), ``98`` marks non-voting delegate districts (DC).
- 2020 Block Assignment Files (``BlockAssign_ST{fips}_{usps}.zip``):
  pipe-delimited per-layer files — ``_SLDU``/``_SLDL`` carry
  ``BLOCKID|DISTRICT`` (``ZZZ`` = unassigned), ``_INCPLACE_CDP`` carries
  ``BLOCKID|PLACEFP`` (blank = in no place).
- 2020 P.L. 94-171 legacy geographic header (``{usps}geo2020.pl``):
  pipe-delimited, 97 fields; summary level 750 rows are blocks, with the
  15-digit geocode at field 9 and ``POP100`` at field 90 (validated per
  state against the summary-level 040 state row).
- OMB CBSA delineations (``list1_2023.xlsx``): county → CBSA rows keyed by
  the FIPS state + county code columns.
- 2020 BAF county-subdivision layer (``_MCD``): pipe-delimited
  ``BLOCKID|COUNTYFP|COUSUBFP``; 2020 blocks nest in county subdivisions.
- Census Connecticut crosswalk (``ct_cou_to_cousub_crosswalk.txt``):
  pipe-delimited, a quoted multi-line header, one row per county subdivision
  giving its 2020 county and its 2022 planning region (the county-equivalent
  that replaced it), then a glossary after a blank line.

Connecticut is the one state whose county-equivalents differ between the
two vintages joined here. Its 2020 blocks carry the eight old counties
(09001-09015), while the OMB 2023 delineations list its nine 2022 planning
regions (09110-09190). A CT block reaches its CBSA through its town, because
planning regions are unions of whole towns.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from microcosm.calibrate.geography_constants import (
    US_STATE_FIPS_TO_NAME,
    US_STATE_FIPS_TO_POSTAL,
)

if TYPE_CHECKING:
    from microcosm.build.us_runtime.geography_ladder import UsBlockLadder

#: The 50 states plus DC: (state FIPS, USPS abbreviation, P.L. 94-171
#: directory name). Puerto Rico and the island territories are outside the
#: US artifact's state spine. The directory name is the state's Census name
#: with underscores for spaces ("District_of_Columbia"); the codes and names
#: come from ``microcosm.calibrate.geography_constants``.
US_STATES: tuple[tuple[str, str, str], ...] = tuple(
    (state_fips, postal, US_STATE_FIPS_TO_NAME[state_fips].replace(" ", "_"))
    for state_fips, postal in US_STATE_FIPS_TO_POSTAL.items()
)

_PL_GEO_SUMMARY_LEVEL_FIELD = 2
_PL_GEO_GEOCODE_FIELD = 9
_PL_GEO_POP100_FIELD = 90
_PL_BLOCK_SUMMARY_LEVEL = "750"
_PL_STATE_SUMMARY_LEVEL = "040"

#: Census "assigned to no district" markers, by source convention.
_CD_UNASSIGNED = "ZZ"
_SLD_UNASSIGNED_MARKERS = frozenset({"ZZZ", "ZZ"})
_SD_UNASSIGNED_MARKERS = frozenset({"99997", "99998", "99999", "ZZZZZ"})
#: Non-voting delegate districts (DC) are the district-00 rung of the
#: Microcosm at-large convention ``state_fips * 100 + 00``.
_CD_DELEGATE = "98"

#: Connecticut's state FIPS: the state whose OMB 2023 county-equivalents
#: (2022 planning regions) are not its 2020 block counties.
CT_STATE_FIPS = "09"
#: County-subdivision code for areas with no town ("County subdivisions not
#: defined": the coastal water of Fairfield, Middlesex, New Haven and New
#: London counties). Fairfield's is split between two planning regions, so the
#: code does not identify one; no populated 2020 block carries it.
_COUSUB_NOT_DEFINED = "00000"
_CT_CROSSWALK_COLUMNS = (
    "STATEFP",
    "OLD_COUNTYFP",
    "OLD_COUNTY_NAMELSAD",
    "NEW_COUNTYFP",
    "NEW_COUNTY_NAMELSAD",
    "COUSUBFP",
    "OLD_COUSUB_GEOID",
    "NEW_COUSUB_GEOID",
    "COUSUB_NAMELSAD",
    "COUSUBNS",
    "COUSUB_LSAD",
    "COUSUB_FUNCSTAT",
    "COUSUB_CLASSFP",
)


def parse_national_cd_bef(lines: Iterable[str]) -> dict[int, int]:
    """Parse the national CD BEF into block geoid → CD geoid (SSDD).

    Blocks marked ``ZZ`` (no district) are dropped; delegate districts
    (``98``) normalize to the at-large district ``00``.
    """

    iterator = iter(lines)
    header = _required_header(iterator, source="national CD BEF")
    if [part.strip().upper() for part in header.split(",")] != ["GEOID", "CDFP"]:
        raise ValueError(
            f"National CD BEF header must be 'GEOID,CDFP', got {header!r}."
        )
    result: dict[int, int] = {}
    for line_number, line in enumerate(iterator, start=2):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(",")
        if len(parts) != 2:
            raise ValueError(
                f"National CD BEF line {line_number} must have two fields, "
                f"got {stripped!r}."
            )
        geoid_raw, district_raw = parts[0].strip(), parts[1].strip()
        if district_raw == _CD_UNASSIGNED:
            continue
        block = _block_geoid(geoid_raw, source=f"national CD BEF line {line_number}")
        if district_raw == _CD_DELEGATE:
            district = 0
        elif district_raw.isdigit() and len(district_raw) == 2:
            district = int(district_raw)
        else:
            raise ValueError(
                f"National CD BEF line {line_number} has district {district_raw!r}; "
                "expected a two-digit code, '98', or 'ZZ'."
            )
        if block in result:
            raise ValueError(
                f"National CD BEF assigns block {geoid_raw} more than once."
            )
        result[block] = (block // 10**13) * 100 + district
    if not result:
        raise ValueError("National CD BEF contained no district assignments.")
    return result


def parse_baf_district_file(lines: Iterable[str], *, label: str) -> dict[int, str]:
    """Parse a BAF SLDU/SLDL file into block geoid → 3-character district.

    Census unassigned markers normalize to ``""``.
    """

    iterator = iter(lines)
    header = _required_header(iterator, source=label)
    if [part.strip().upper() for part in header.split("|")] != [
        "BLOCKID",
        "DISTRICT",
    ]:
        raise ValueError(f"{label} header must be 'BLOCKID|DISTRICT', got {header!r}.")
    result: dict[int, str] = {}
    for line_number, line in enumerate(iterator, start=2):
        stripped = line.rstrip("\n")
        if not stripped.strip():
            continue
        parts = stripped.split("|")
        if len(parts) != 2:
            raise ValueError(
                f"{label} line {line_number} must have two fields, got {stripped!r}."
            )
        block = _block_geoid(parts[0].strip(), source=f"{label} line {line_number}")
        district = parts[1].strip()
        if district in _SLD_UNASSIGNED_MARKERS:
            district = ""
        if district and len(district) != 3:
            raise ValueError(
                f"{label} line {line_number} has district {district!r}; "
                "expected a 3-character code or an unassigned marker."
            )
        result[block] = district
    return result


def parse_baf_place_file(lines: Iterable[str], *, label: str) -> dict[int, int]:
    """Parse a BAF INCPLACE_CDP file into block geoid → place FIPS int.

    Blocks in no incorporated place or CDP carry a blank ``PLACEFP`` and map
    to ``0``.
    """

    iterator = iter(lines)
    header = _required_header(iterator, source=label)
    if [part.strip().upper() for part in header.split("|")] != [
        "BLOCKID",
        "PLACEFP",
    ]:
        raise ValueError(f"{label} header must be 'BLOCKID|PLACEFP', got {header!r}.")
    result: dict[int, int] = {}
    for line_number, line in enumerate(iterator, start=2):
        stripped = line.rstrip("\n")
        if not stripped.strip():
            continue
        parts = stripped.split("|")
        if len(parts) != 2:
            raise ValueError(
                f"{label} line {line_number} must have two fields, got {stripped!r}."
            )
        block = _block_geoid(parts[0].strip(), source=f"{label} line {line_number}")
        place_raw = parts[1].strip()
        if not place_raw:
            result[block] = 0
            continue
        if not (place_raw.isdigit() and len(place_raw) == 5):
            raise ValueError(
                f"{label} line {line_number} has PLACEFP {place_raw!r}; "
                "expected 5 digits or blank."
            )
        result[block] = int(place_raw)
    return result


def parse_baf_county_subdivision_file(
    lines: Iterable[str], *, label: str
) -> dict[int, str]:
    """Parse a BAF MCD file into block geoid → 10-digit county-subdivision geoid.

    The geoid is state + 2020 county + county-subdivision FIPS, the key the
    Census Connecticut crosswalk uses for a town's 2020 identity. A row whose
    ``COUNTYFP`` disagrees with the block's own county prefix is refused.
    """

    iterator = iter(lines)
    header = _required_header(iterator, source=label)
    if [part.strip().upper() for part in header.split("|")] != [
        "BLOCKID",
        "COUNTYFP",
        "COUSUBFP",
    ]:
        raise ValueError(
            f"{label} header must be 'BLOCKID|COUNTYFP|COUSUBFP', got {header!r}."
        )
    result: dict[int, str] = {}
    for line_number, line in enumerate(iterator, start=2):
        stripped = line.rstrip("\n")
        if not stripped.strip():
            continue
        parts = stripped.split("|")
        if len(parts) != 3:
            raise ValueError(
                f"{label} line {line_number} must have three fields, got {stripped!r}."
            )
        block_raw, county_raw, cousub_raw = (part.strip() for part in parts)
        block = _block_geoid(block_raw, source=f"{label} line {line_number}")
        if not (county_raw.isdigit() and len(county_raw) == 3):
            raise ValueError(
                f"{label} line {line_number} has COUNTYFP {county_raw!r}; "
                "expected 3 digits."
            )
        if not (cousub_raw.isdigit() and len(cousub_raw) == 5):
            raise ValueError(
                f"{label} line {line_number} has COUSUBFP {cousub_raw!r}; "
                "expected 5 digits."
            )
        if block_raw[2:5] != county_raw:
            raise ValueError(
                f"{label} line {line_number} puts block {block_raw} in county "
                f"{county_raw}, but the block geoid's county is {block_raw[2:5]}."
            )
        if block in result:
            raise ValueError(f"{label} assigns block {block_raw} more than once.")
        result[block] = block_raw[:5] + cousub_raw
    return result


def parse_baf_school_district_file(
    lines: Iterable[str], *, label: str
) -> dict[int, int]:
    """Parse a BAF SDUNI/SDELM/SDSEC file into block geoid → 7-digit NCES LEAID.

    Header is ``BLOCKID|DISTRICT`` where ``DISTRICT`` is a 5-digit state-local
    school district code (combined with the block's 2-digit state FIPS to form
    the 7-digit ``SSDDDDD`` NCES/Census LEAID). Blank or Census unassigned
    markers (``99997``/``99998``/``99999``/``ZZZZZ``) map to ``0``.
    """

    iterator = iter(lines)
    header = _required_header(iterator, source=label)
    if [part.strip().upper() for part in header.split("|")] != [
        "BLOCKID",
        "DISTRICT",
    ]:
        raise ValueError(f"{label} header must be 'BLOCKID|DISTRICT', got {header!r}.")
    result: dict[int, int] = {}
    for line_number, line in enumerate(iterator, start=2):
        stripped = line.rstrip("\n")
        if not stripped.strip():
            continue
        parts = stripped.split("|")
        if len(parts) != 2:
            raise ValueError(
                f"{label} line {line_number} must have two fields, got {stripped!r}."
            )
        block_raw = parts[0].strip()
        block = _block_geoid(block_raw, source=f"{label} line {line_number}")
        district_raw = parts[1].strip()
        if not district_raw or district_raw in _SD_UNASSIGNED_MARKERS:
            result[block] = 0
            continue
        if not (district_raw.isdigit() and len(district_raw) == 5):
            raise ValueError(
                f"{label} line {line_number} has DISTRICT {district_raw!r}; "
                "expected 5 digits, blank, or an unassigned marker."
            )
        state_fips = block // 10**13
        result[block] = state_fips * 100_000 + int(district_raw)
    return result


def merge_school_district_layers(
    sduni_by_block: Mapping[int, int],
    sdelm_by_block: Mapping[int, int],
    sdsec_by_block: Mapping[int, int],
) -> dict[int, int]:
    """Combine unified, elementary, and secondary BAF layers into one code.

    Census assigns each block to either a unified school district (``SDUNI``)
    or a split elementary/secondary pair (``SDELM``/``SDSEC``). Preference is
    ``SDUNI`` → ``SDELM`` → ``SDSEC``; unassigned blocks map to ``0``.
    """

    merged: dict[int, int] = {}
    for layer in (sdsec_by_block, sdelm_by_block, sduni_by_block):
        for block, code in layer.items():
            if code > 0:
                merged[block] = code
            elif block not in merged:
                merged[block] = 0
    return merged


def parse_zcta_block_relationship(
    lines: Iterable[str],
    *,
    allowed_state_fips: Iterable[str] | None = None,
) -> dict[int, int]:
    """Parse Census 2020 ZCTA5-to-TABBLOCK20 relationship file into block → ZCTA.

    Reads ``tab20_zcta520_tabblock20_natl.txt`` (pipe-delimited, optional UTF-8
    BOM) streaming line by line. Unassigned blocks (blank ``GEOID_ZCTA5_20``)
    are omitted (default ``0``). If a block ever appears on multiple rows, the
    row with the largest ``AREALAND_PART`` (then ``AREAWATER_PART``, then lowest
    ZCTA) wins deterministically.
    """

    allowed = (
        frozenset(int(fips) for fips in allowed_state_fips)
        if allowed_state_fips is not None
        else None
    )
    iterator = iter(lines)
    header_raw = _required_header(iterator, source="ZCTA520-TABBLOCK20 relationship")
    header = [part.strip().lstrip("\ufeff").upper() for part in header_raw.split("|")]
    if "GEOID_ZCTA5_20" not in header or "GEOID_TABBLOCK_20" not in header:
        raise ValueError(
            "ZCTA520-TABBLOCK20 relationship header must contain "
            f"'GEOID_ZCTA5_20' and 'GEOID_TABBLOCK_20', got {header_raw!r}."
        )
    zcta_idx = header.index("GEOID_ZCTA5_20")
    block_idx = header.index("GEOID_TABBLOCK_20")
    land_idx = header.index("AREALAND_PART") if "AREALAND_PART" in header else None
    water_idx = header.index("AREAWATER_PART") if "AREAWATER_PART" in header else None
    min_fields = max(
        idx for idx in (zcta_idx, block_idx, land_idx, water_idx) if idx is not None
    )

    result: dict[int, int] = {}
    best_area: dict[int, tuple[int, int]] = {}
    for line_number, line in enumerate(iterator, start=2):
        stripped = line.rstrip("\r\n")
        if not stripped:
            continue
        parts = stripped.split("|")
        if len(parts) <= min_fields:
            raise ValueError(
                f"ZCTA520-TABBLOCK20 line {line_number} has too few fields: {stripped!r}."
            )
        zcta_raw = parts[zcta_idx].strip()
        if not zcta_raw:
            continue
        block_raw = parts[block_idx].strip()
        if not (block_raw.isdigit() and len(block_raw) == 15):
            raise ValueError(
                f"ZCTA520-TABBLOCK20 line {line_number}: invalid block {block_raw!r}."
            )
        block = int(block_raw)
        if allowed is not None and (block // 10**13) not in allowed:
            continue
        if not (zcta_raw.isdigit() and len(zcta_raw) == 5):
            raise ValueError(
                f"ZCTA520-TABBLOCK20 line {line_number}: invalid ZCTA {zcta_raw!r}."
            )
        zcta_int = int(zcta_raw)
        if block not in result:
            result[block] = zcta_int
            if land_idx is not None:
                land = int(parts[land_idx].strip() or "0")
                water = (
                    int(parts[water_idx].strip() or "0") if water_idx is not None else 0
                )
                best_area[block] = (land, water)
        else:
            if land_idx is not None:
                land = int(parts[land_idx].strip() or "0")
                water = (
                    int(parts[water_idx].strip() or "0") if water_idx is not None else 0
                )
                prev = best_area[block]
                if (land, water) > prev or (
                    (land, water) == prev and zcta_int < result[block]
                ):
                    result[block] = zcta_int
                    best_area[block] = (land, water)
            elif zcta_int < result[block]:
                result[block] = zcta_int
    return result


def parse_pl_geo_blocks(
    lines: Iterable[str],
    *,
    state_fips: str,
    include_zero_population: bool = False,
) -> dict[int, int]:
    """Parse a P.L. 94-171 geo header into block geoid → POP100.

    By default zero-population blocks are excluded — they cannot host
    households. Set ``include_zero_population=True`` to retain all 2020
    tabulation blocks (e.g. when exporting the compact block spine for exact
    lookup of post-2020 newly populated blocks).
    The per-state population is validated against the state's own
    summary-level 040 row, so a field-position drift in the fixed layout
    fails loudly instead of shipping nonsense weights.
    """

    blocks: dict[int, int] = {}
    state_population: int | None = None
    for line_number, line in enumerate(lines, start=1):
        fields = line.rstrip("\n").split("|")
        if len(fields) <= _PL_GEO_POP100_FIELD:
            continue
        summary_level = fields[_PL_GEO_SUMMARY_LEVEL_FIELD]
        if summary_level == _PL_STATE_SUMMARY_LEVEL:
            state_population = int(fields[_PL_GEO_POP100_FIELD])
            geocode = fields[_PL_GEO_GEOCODE_FIELD].strip()
            if geocode != state_fips:
                raise ValueError(
                    f"P.L. 94-171 geo state row geocode {geocode!r} does not "
                    f"match expected state {state_fips!r}."
                )
        elif summary_level == _PL_BLOCK_SUMMARY_LEVEL:
            geocode = fields[_PL_GEO_GEOCODE_FIELD].strip()
            block = _block_geoid(
                geocode,
                source=f"P.L. 94-171 geo line {line_number}",
            )
            if not geocode.startswith(state_fips):
                raise ValueError(
                    f"P.L. 94-171 block {geocode} is outside state {state_fips}."
                )
            if block in blocks:
                raise ValueError(f"P.L. 94-171 geo file repeats block {geocode}.")
            population = int(fields[_PL_GEO_POP100_FIELD])
            if include_zero_population or population > 0:
                blocks[block] = population
    if state_population is None:
        raise ValueError(
            f"P.L. 94-171 geo file for state {state_fips} has no summary-"
            "level 040 state row to validate against."
        )
    total = sum(blocks.values())
    if total != state_population:
        raise ValueError(
            f"P.L. 94-171 block populations for state {state_fips} sum to "
            f"{total:,} but the state row records {state_population:,}."
        )
    if not blocks:
        raise ValueError(
            f"P.L. 94-171 geo file for state {state_fips} has no populated blocks."
        )
    return blocks


def parse_cbsa_delineations(
    rows: Iterable[tuple[Any, ...]],
) -> dict[str, int]:
    """Parse OMB delineation rows into county FIPS (5-digit) → CBSA code.

    ``rows`` are the spreadsheet's raw rows (header row included, in order),
    so the caller owns the xlsx mechanics and tests can pass plain tuples.
    """

    iterator = iter(rows)
    header: tuple[Any, ...] | None = None
    for row in iterator:
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        if "CBSA Code" in cells and "FIPS State Code" in cells:
            header = tuple(cells)
            break
    if header is None:
        raise ValueError(
            "OMB delineation rows have no header row containing 'CBSA Code' "
            "and 'FIPS State Code'."
        )
    cbsa_index = header.index("CBSA Code")
    state_index = header.index("FIPS State Code")
    county_index = header.index("FIPS County Code")
    result: dict[str, int] = {}
    for row in iterator:
        cells = [str(cell).strip() if cell is not None else "" for cell in row]
        if len(cells) <= max(cbsa_index, state_index, county_index):
            continue
        cbsa_raw = cells[cbsa_index]
        state_raw = cells[state_index]
        county_raw = cells[county_index]
        if not (cbsa_raw and state_raw and county_raw):
            continue
        cbsa = _five_digit_code(cbsa_raw)
        if cbsa is None:
            # Footnote rows below the table are not data. (A numeric-typed
            # CBSA cell such as 35620.0 still parses.)
            continue
        try:
            county = f"{int(float(state_raw)):02d}{int(float(county_raw)):03d}"
        except ValueError as exc:
            raise ValueError(
                f"OMB delineation row with CBSA {cbsa_raw!r} has malformed "
                f"FIPS cell(s): state {state_raw!r}, county {county_raw!r}."
            ) from exc
        existing = result.get(county)
        if existing is not None and existing != cbsa:
            raise ValueError(
                f"OMB delineations assign county {county} to both CBSA "
                f"{existing} and {cbsa}."
            )
        result[county] = cbsa
    if not result:
        raise ValueError("OMB delineation rows contained no county→CBSA rows.")
    return result


def parse_ct_planning_region_crosswalk(lines: Iterable[str]) -> dict[str, str]:
    """Parse the Census CT crosswalk into town → 2022 planning region.

    Keys are 2020 county-subdivision geoids (``09`` + old county + town,
    the value :func:`parse_baf_county_subdivision_file` yields); values are
    the 5-digit planning-region county-equivalent FIPS the OMB 2023
    delineations use. The table ends at the first blank row (a glossary
    follows). "County subdivisions not defined" rows are skipped: Fairfield
    County's is listed under two planning regions, so the code names no
    single region. A populated block there would fail the block join instead.
    """

    reader = csv.reader(_csv_lines(lines), delimiter="|")
    header: list[str] | None = None
    for row in reader:
        if any(cell.strip() for cell in row):
            # "STATEFP\n(INCITS38)" → "STATEFP": the parenthesized standard
            # is a second header line inside the quoted cell.
            header = [_crosswalk_column_name(cell) for cell in row]
            break
    if header is None:
        raise ValueError("CT planning-region crosswalk is empty.")
    if tuple(header) != _CT_CROSSWALK_COLUMNS:
        raise ValueError(
            "CT planning-region crosswalk header must be "
            f"{list(_CT_CROSSWALK_COLUMNS)}, got {header}."
        )
    column = {name: index for index, name in enumerate(header)}
    result: dict[str, str] = {}
    for row in reader:
        if not any(cell.strip() for cell in row):
            break
        where = f"CT planning-region crosswalk line {reader.line_num}"
        if len(row) != len(header):
            raise ValueError(
                f"{where} must have {len(header)} fields, got {len(row)}: {row!r}."
            )
        cells = {name: row[index].strip() for name, index in column.items()}
        state = cells["STATEFP"]
        old_county = cells["OLD_COUNTYFP"]
        new_county = cells["NEW_COUNTYFP"]
        cousub = cells["COUSUBFP"]
        if state != CT_STATE_FIPS:
            raise ValueError(
                f"{where} has STATEFP {state!r}; expected {CT_STATE_FIPS!r}."
            )
        for name, value, width in (
            ("OLD_COUNTYFP", old_county, 3),
            ("NEW_COUNTYFP", new_county, 3),
            ("COUSUBFP", cousub, 5),
        ):
            if not (value.isdigit() and len(value) == width):
                raise ValueError(
                    f"{where} has {name} {value!r}; expected {width} digits."
                )
        old_geoid = state + old_county + cousub
        new_geoid = state + new_county + cousub
        if (cells["OLD_COUSUB_GEOID"], cells["NEW_COUSUB_GEOID"]) != (
            old_geoid,
            new_geoid,
        ):
            raise ValueError(
                f"{where} geoids {cells['OLD_COUSUB_GEOID']!r}/"
                f"{cells['NEW_COUSUB_GEOID']!r} disagree with its code columns "
                f"({old_geoid}/{new_geoid})."
            )
        if cousub == _COUSUB_NOT_DEFINED:
            continue
        region = state + new_county
        existing = result.get(old_geoid)
        if existing is not None and existing != region:
            raise ValueError(
                f"CT planning-region crosswalk puts town {old_geoid} in both "
                f"{existing} and {region}."
            )
        result[old_geoid] = region
    if not result:
        raise ValueError("CT planning-region crosswalk contained no town rows.")
    return result


def ct_planning_region_by_block(
    blocks: Iterable[int],
    *,
    cousub_by_block: Mapping[int, str],
    planning_region_by_cousub: Mapping[str, str],
) -> dict[int, str]:
    """Map each Connecticut block to its 2022 planning region, via its town.

    ``blocks`` are the populated blocks to map; blocks outside Connecticut
    are ignored. 2020 blocks nest in towns and planning regions are unions of
    whole towns, so the mapping is exact. A CT block without a town, or in a
    town the crosswalk does not list, is a source defect and raises.
    """

    result: dict[int, str] = {}
    missing_town: list[int] = []
    unmapped_town: set[str] = set()
    ct_state = int(CT_STATE_FIPS)
    for block in blocks:
        if block // 10**13 != ct_state:
            continue
        cousub = cousub_by_block.get(block)
        if cousub is None:
            missing_town.append(block)
            continue
        region = planning_region_by_cousub.get(cousub)
        if region is None:
            unmapped_town.add(cousub)
            continue
        result[block] = region
    if missing_town:
        examples = [f"{block:015d}" for block in sorted(missing_town)[:5]]
        raise ValueError(
            f"{len(missing_town)} Connecticut block(s) have no county "
            f"subdivision in the BAF MCD layer; examples: {examples}."
        )
    if unmapped_town:
        raise ValueError(
            "Connecticut county subdivision(s) absent from the planning-region "
            f"crosswalk: {sorted(unmapped_town)[:10]}."
        )
    return result


def cbsa_delineated_states(
    cbsa_by_county: Mapping[str, int], states: Iterable[str]
) -> list[str]:
    """Return the ``states`` (2-digit FIPS) with any CBSA-delineated territory."""

    delineated = {county[:2] for county in cbsa_by_county}
    return sorted(state for state in set(states) if state in delineated)


def us_block_ladder_cbsa_coverage_failures(ladder: UsBlockLadder) -> list[str]:
    """Return one failure per CBSA-delineated state whose blocks all lack a CBSA.

    Every state with OMB-delineated territory has populated blocks inside a
    CBSA, so a state whose every block carries ``cbsa_code == 0`` is a join
    defect (Connecticut's planning regions against 2020 counties was one).
    The states come from the artifact's ``cbsa_delineated_states`` record.
    Artifacts built before that record fall back to every state they
    contain: the OMB 2023 delineations cover territory in all 50 states and
    DC. For a ladder this module's join just built the check cannot fail,
    since the join refuses an unreached delineated county-equivalent. Its
    job is to catch a ladder built elsewhere or before that refusal existed.
    """

    block_state = ladder.block_geoid // 10**13
    present = {f"{state:02d}" for state in np.unique(block_state).tolist()}
    recorded = ladder.metadata.get("cbsa_delineated_states")
    if recorded is None:
        delineated = sorted(present)
    elif isinstance(recorded, list) and all(
        isinstance(state, str) and state.isdigit() and len(state) == 2
        for state in recorded
    ):
        delineated = sorted(set(recorded) & present)
    else:
        return [
            "metadata cbsa_delineated_states must be a list of 2-digit state "
            f"FIPS strings, got {recorded!r}"
        ]
    failures: list[str] = []
    for state in delineated:
        in_state = block_state == int(state)
        if not (ladder.cbsa_code[in_state] > 0).any():
            failures.append(
                f"state {state}: all {int(in_state.sum()):,} populated blocks "
                "have cbsa_code 0, although the CBSA delineation covers "
                "territory there"
            )
    return failures


def assemble_us_block_ladder(
    *,
    block_population: Mapping[int, int],
    cd_by_block: Mapping[int, int],
    sldu_by_block: Mapping[int, str],
    sldl_by_block: Mapping[int, str],
    place_by_block: Mapping[int, int],
    cbsa_by_county: Mapping[str, int],
    metadata: Mapping[str, Any],
    cbsa_county_by_block: Mapping[int, str] | None = None,
    tract_to_puma: Mapping[int, int] | None = None,
    zcta_by_block: Mapping[int, int] | None = None,
    school_district_by_block: Mapping[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Join the parsed sources into the ladder artifact's NPZ payload.

    Every populated block must have a congressional district — a populated
    block the CD BEF does not cover is a source defect, not a skippable row.
    SLD and place maps may legitimately not cover a block (states without a
    layer); absent entries mean unassigned.

    A block's CBSA is looked up by its county-equivalent in the delineation
    vintage: its 2020 county, unless ``cbsa_county_by_block`` names another
    (Connecticut's planning regions, from :func:`ct_planning_region_by_block`).
    A state with any such entry must have one for every populated block.
    Every delineated county-equivalent in a built state must be reached by at
    least one populated block; one that is not means the delineation and the
    blocks disagree on county-equivalents, and the join refuses.

    With ``tract_to_puma`` (additive to schema 1) every populated block carries its
    2020 PUMA: 2020 blocks nest in 2020 tracts and 2020 tracts in 2020 PUMAs,
    so the PUMA is the block's tract's PUMA. A populated block whose tract
    the relationship file omits is a source defect.
    """

    blocks = np.asarray(sorted(block_population), dtype=np.int64)
    missing_cd = [block for block in blocks.tolist() if block not in cd_by_block]
    if missing_cd:
        examples = [f"{block:015d}" for block in missing_cd[:5]]
        raise ValueError(
            f"{len(missing_cd)} populated block(s) have no congressional "
            f"district in the CD BEF; examples: {examples}."
        )
    population = np.asarray(
        [block_population[block] for block in blocks.tolist()], dtype=np.int64
    )
    cd = np.asarray([cd_by_block[block] for block in blocks.tolist()], dtype=np.int64)
    sldu = np.asarray(
        [sldu_by_block.get(block, "") for block in blocks.tolist()], dtype="U3"
    )
    sldl = np.asarray(
        [sldl_by_block.get(block, "") for block in blocks.tolist()], dtype="U3"
    )
    place = np.asarray(
        [place_by_block.get(block, 0) for block in blocks.tolist()], dtype=np.int32
    )
    counties, county_index = np.unique(
        _cbsa_county_equivalents(blocks, cbsa_county_by_block or {}),
        return_inverse=True,
    )
    county_codes = [f"{county:05d}" for county in counties.tolist()]
    reached = set(county_codes)
    built_states = {county[:2] for county in reached}
    unreached = sorted(
        county
        for county in cbsa_by_county
        if county[:2] in built_states and county not in reached
    )
    if unreached:
        raise ValueError(
            f"{len(unreached)} CBSA-delineated county-equivalent(s) in the "
            "built states match no populated block's county-equivalent; "
            f"examples: {unreached[:10]}. The delineation and the blocks use "
            "different county-equivalents (Connecticut's 2022 planning "
            "regions against 2020 counties is the known case: pass "
            "cbsa_county_by_block from ct_planning_region_by_block)."
        )
    cbsa = np.asarray(
        [cbsa_by_county.get(county, 0) for county in county_codes], dtype=np.int32
    )[county_index]
    payload = {
        "block_geoid": blocks,
        "population": population,
        "congressional_district_geoid": cd,
        "sldu": sldu,
        "sldl": sldl,
        "place_fips": place,
        "cbsa_code": cbsa,
        "metadata_json": np.asarray(json.dumps(dict(metadata), sort_keys=True)),
    }
    if tract_to_puma is not None:
        missing_puma = [
            block for block in blocks.tolist() if block // 10**4 not in tract_to_puma
        ]
        if missing_puma:
            examples = [f"{block:015d}" for block in missing_puma[:5]]
            raise ValueError(
                f"{len(missing_puma)} populated block(s) have a tract absent "
                f"from the tract-to-PUMA relationship file; examples: {examples}."
            )
        payload["puma"] = np.asarray(
            [tract_to_puma[block // 10**4] for block in blocks.tolist()],
            dtype=np.int64,
        )
    if zcta_by_block is not None:
        payload["zcta"] = np.asarray(
            [zcta_by_block.get(block, 0) for block in blocks.tolist()],
            dtype=np.int32,
        )
    if school_district_by_block is not None:
        payload["school_district"] = np.asarray(
            [school_district_by_block.get(block, 0) for block in blocks.tolist()],
            dtype=np.int32,
        )
    return payload


def collapse_block_ladder_to_spine(
    *,
    block_geoid: np.ndarray,
    population: np.ndarray,
    congressional_district_geoid: np.ndarray,
    sldu: np.ndarray,
    sldl: np.ndarray,
    place_fips: np.ndarray,
    cbsa_code: np.ndarray,
    zcta: np.ndarray,
    puma: np.ndarray,
    school_district: np.ndarray,
    metadata: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Collapse sorted 2020 blocks into a compact RLE interval spine.

    Consecutive blocks (in ascending ``block_geoid`` order) that share the
    exact same ``(tract_geoid, cd, sldu, sldl, place_fips, cbsa_code, zcta,
    puma, school_district)`` collapse into one interval row recording:
    - ``start_block_deltas`` (``int64`` first block + delta-encoded starts)
    - ``block_span`` (``int32``: ``end_block - start_block``)
    - ``first_populated_offset`` (``int32``: ``first_populated_block -
      start_block``, or ``-1`` if no block in the run has ``population > 0``)
    - the shared attribute arrays (with ``sldu``/``sldl`` dictionary-encoded).

    Because runs only merge blocks within the same tract with identical
    attributes, the spine simultaneously supports:
    1. Exact coarse-input set-intersection + ``min(populated block_geoid)``
       (identical to scanning every populated block individually).
    2. Exact O(log N) ``block_geoid`` -> derived attributes lookup for every
       block in the input.
    """

    blocks = np.asarray(block_geoid, dtype=np.int64)
    n = len(blocks)
    if n == 0:
        raise ValueError("Cannot collapse an empty block ladder.")
    if n > 1 and (np.diff(blocks) <= 0).any():
        raise ValueError("block_geoid must be strictly ascending before collapsing.")

    pop = np.asarray(population, dtype=np.int64)
    cd = np.asarray(congressional_district_geoid, dtype=np.int16)
    sldu_arr = np.asarray(sldu, dtype="U3")
    sldl_arr = np.asarray(sldl, dtype="U3")
    place = np.asarray(place_fips, dtype=np.int32)
    cbsa = np.asarray(cbsa_code, dtype=np.int32)
    zcta_arr = np.asarray(zcta, dtype=np.int32)
    puma_arr = np.asarray(puma, dtype=np.int32)
    sd_arr = np.asarray(school_district, dtype=np.int32)
    tract = blocks // 10_000

    # Dictionary-encode SLDU/SLDL so every attribute column is integer-typed.
    sld_vocab, inv = np.unique(
        np.concatenate([sldu_arr, sldl_arr]), return_inverse=True
    )
    sldu_id = inv[:n].astype(np.int16)
    sldl_id = inv[n:].astype(np.int16)

    if n == 1:
        starts = np.array([0], dtype=np.int64)
    else:
        changed = (
            (blocks[1:] != blocks[:-1] + 1)
            | (tract[1:] != tract[:-1])
            | (cd[1:] != cd[:-1])
            | (sldu_id[1:] != sldu_id[:-1])
            | (sldl_id[1:] != sldl_id[:-1])
            | (place[1:] != place[:-1])
            | (cbsa[1:] != cbsa[:-1])
            | (zcta_arr[1:] != zcta_arr[:-1])
            | (puma_arr[1:] != puma_arr[:-1])
            | (sd_arr[1:] != sd_arr[:-1])
        )
        starts = np.empty(int(changed.sum()) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = np.flatnonzero(changed) + 1

    ends = np.empty_like(starts)
    ends[:-1] = starts[1:] - 1
    ends[-1] = n - 1

    start_blocks = blocks[starts]
    end_blocks = blocks[ends]
    block_span = (end_blocks - start_blocks).astype(np.int32)
    if int(np.sum(block_span.astype(np.int64) + 1)) != n:
        raise ValueError(
            "Collapsed RLE spine does not match exact input block membership."
        )

    # First populated block within each run (vectorized via segmented minimum).
    pop_mask = pop > 0
    # Index of next populated block at or after each position, or n if none.
    pos = np.arange(n, dtype=np.int64)
    pop_idx = np.where(pop_mask, pos, n)
    next_pop = np.minimum.accumulate(pop_idx[::-1])[::-1]
    first_pop_pos = next_pop[starts]
    has_pop = first_pop_pos <= ends
    first_pop_offset = np.full(len(starts), -1, dtype=np.int32)
    first_pop_offset[has_pop] = (
        blocks[first_pop_pos[has_pop]] - start_blocks[has_pop]
    ).astype(np.int32)

    start_deltas = np.empty_like(start_blocks)
    start_deltas[0] = start_blocks[0]
    if len(start_blocks) > 1:
        start_deltas[1:] = np.diff(start_blocks)

    return {
        "start_block_deltas": start_deltas,
        "block_span": block_span,
        "first_populated_offset": first_pop_offset,
        "congressional_district_geoid": cd[starts],
        "sldu_id": sldu_id[starts],
        "sldl_id": sldl_id[starts],
        "sld_vocab": sld_vocab,
        "place_fips": place[starts],
        "cbsa_code": cbsa[starts],
        "zcta": zcta_arr[starts],
        "puma": puma_arr[starts],
        "school_district": sd_arr[starts],
        "metadata_json": np.asarray(json.dumps(dict(metadata), sort_keys=True)),
    }


def _cbsa_county_equivalents(
    blocks: np.ndarray, cbsa_county_by_block: Mapping[int, str]
) -> np.ndarray:
    """Each block's delineation county-equivalent as a 5-digit FIPS int.

    ``blocks`` is sorted. Entries for blocks outside it (unpopulated blocks)
    are validated and otherwise ignored.
    """

    counties = blocks // 10**10
    if not cbsa_county_by_block:
        return counties
    override_block = np.fromiter(
        cbsa_county_by_block, dtype=np.int64, count=len(cbsa_county_by_block)
    )
    override_county = np.empty(len(override_block), dtype=np.int64)
    for index, (block, county) in enumerate(cbsa_county_by_block.items()):
        if not (isinstance(county, str) and county.isdigit() and len(county) == 5):
            raise ValueError(
                f"cbsa_county_by_block maps block {block:015d} to {county!r}; "
                "expected a 5-digit county-equivalent FIPS."
            )
        if int(county[:2]) != block // 10**13:
            raise ValueError(
                f"cbsa_county_by_block maps block {block:015d} to "
                f"county-equivalent {county} in another state."
            )
        override_county[index] = int(county)
    position = np.searchsorted(blocks, override_block)
    populated = position < len(blocks)
    populated[populated] = blocks[position[populated]] == override_block[populated]
    counties[position[populated]] = override_county[populated]
    remapped = np.zeros(len(blocks), dtype=bool)
    remapped[position[populated]] = True
    missing = ~remapped & np.isin(blocks // 10**13, np.unique(override_block // 10**13))
    if missing.any():
        examples = [f"{block:015d}" for block in blocks[missing][:5].tolist()]
        raise ValueError(
            f"{int(missing.sum())} populated block(s) lack a county-equivalent "
            "in cbsa_county_by_block although other blocks in their state have "
            f"one; examples: {examples}."
        )
    return counties


def _csv_lines(lines: Iterable[str]) -> Iterator[str]:
    """Lines with a leading byte-order mark removed; it would hide the quoting."""
    for index, line in enumerate(lines):
        yield line.removeprefix("\ufeff") if index == 0 else line


def _crosswalk_column_name(cell: str) -> str:
    """Header cell → column name, dropping a parenthesized standard suffix."""
    tokens = cell.split("(", 1)[0].split()
    return tokens[0] if tokens else ""


def _five_digit_code(value: str) -> int | None:
    """Normalize a spreadsheet cell to a 5-digit code; None if it is not one."""
    if value.endswith(".0"):
        value = value[:-2]
    if value.isdigit() and len(value) == 5:
        return int(value)
    return None


def _required_header(iterator: Iterable[str], *, source: str) -> str:
    for line in iterator:
        stripped = line.strip()
        if stripped:
            return stripped
    raise ValueError(f"{source} is empty.")


def _block_geoid(value: str, *, source: str) -> int:
    if not (value.isdigit() and len(value) == 15):
        raise ValueError(f"{source}: block geoid must be 15 digits, got {value!r}.")
    return int(value)


__all__ = [
    "CT_STATE_FIPS",
    "US_STATES",
    "assemble_us_block_ladder",
    "cbsa_delineated_states",
    "collapse_block_ladder_to_spine",
    "ct_planning_region_by_block",
    "merge_school_district_layers",
    "parse_baf_county_subdivision_file",
    "parse_baf_district_file",
    "parse_baf_place_file",
    "parse_baf_school_district_file",
    "parse_cbsa_delineations",
    "parse_ct_planning_region_crosswalk",
    "parse_national_cd_bef",
    "parse_pl_geo_blocks",
    "parse_zcta_block_relationship",
    "us_block_ladder_cbsa_coverage_failures",
]
