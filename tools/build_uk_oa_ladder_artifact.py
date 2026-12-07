"""Build the UK OA-ladder artifact from primary ONS/Nomis sources.

Builds the full-UK ladder by default: England & Wales at 2021 Census OA
grain, Scotland at 2022 Census OA grain, and Northern Ireland at DZ2021
grain (--coverage england_and_wales preserves the original milestone).
Downloads (with a local cache) the England-&-Wales 2021 Census output-area
sources — the OA -> LSOA -> MSOA -> LAD structural hierarchy, OA -> LAD (April
2023), OA -> PCON24 constituency best-fit, OA usual-resident population (Nomis
TS001), OA household counts (Nomis TS041), the OA -> ward best-fit, and the LAD
(April 2023) -> ITL lookup — joins them at 2021-OA grain, and writes one
national NPZ artifact whose embedded metadata records a vintage, source, URL,
and sha256 per derived layer (``vintage_policy: error`` — the loader refuses an
artifact missing any of them). No per-area files, the standing rule (#275).

The artifact is self-checked by loading it back through
``microcosm.build.uk_runtime.load_uk_oa_ladder`` before the summary is written,
so a published ladder is by construction a loadable ladder.

Scotland and Northern Ireland vintages were pinned on microcosm#495
(increment 3): both Scotland ladder-only layers come from the NRS Census
2022 index zip, NI households from the NISRA table builder, and the NI ward
analogue (DEA2014) from the pinned DZ2021 GeoJSON. NI constituency assignment
uses NISRA's published DZ2021-to-PARLCON24 administrative lookup and verifies
its SDZ/LGD/DEA nesting against that GeoJSON. The assignment still refuses a
household whose region is absent from the ladder, so a partial build cannot
silently ship.

Example:
    uv run python tools/build_uk_oa_ladder_artifact.py \
        --out build/uk/uk_oa_ladder_2021.npz \
        --cache-dir ~/.cache/populace-uk-geography
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.uk_runtime import (
    ENGLAND_LAD_REGION_URL,
    EW_OA_CONSTITUENCY_URL,
    EW_OA_HIERARCHY_URL,
    EW_OA_HOUSEHOLDS_URL,
    EW_OA_LAD23_URL,
    EW_OA_POPULATION_URL,
    EW_OA_WARD_URL,
    LAD23_ITL_URL,
    NI_DZ_GEOJSON_ZIP_URL,
    NI_DZ_HOUSEHOLDS_CSV_URL,
    NI_DZ_PARLCON24_LOOKUP_XLSX_URL,
    NI_DZ_POPULATION_CSV_URL,
    SCOTLAND_CENSUS_INDEX_ZIP_URL,
    SCOTLAND_OA_CONSTITUENCY_URL,
    SCOTLAND_OA_DZ_IZ_URL,
    SCOTLAND_OA_LAU_ITL_URL,
    SCOTLAND_OA_POPULATION_URL,
    assemble_uk_oa_ladder,
    build_england_wales_crosswalk,
    build_northern_ireland_crosswalk,
    build_scotland_crosswalk,
    concat_uk_ladder_frames,
    join_uk_oa_ladder_layers,
    load_england_lad_region_lookup,
    load_england_wales_oa_constituencies,
    load_england_wales_oa_hierarchy,
    load_england_wales_oa_households,
    load_england_wales_oa_population,
    load_england_wales_oa_ward_lookup,
    load_ew_oa_lad23_lookup,
    load_lad_itl_lookup,
    load_ni_dz_hierarchy,
    load_ni_dz_households,
    load_ni_dz_parlcon24_lookup,
    load_ni_dz_population,
    load_ni_dz_ward_lookup,
    load_scotland_oa_constituencies,
    load_scotland_oa_dz_iz_lookup,
    load_scotland_oa_households,
    load_scotland_oa_lau_lookup,
    load_scotland_oa_population,
    load_scotland_oa_ward_lookup,
    load_uk_oa_ladder,
)

#: Per-source provenance: cache filename, download URL, and the layer(s) it
#: feeds. Vintages are recorded in the artifact metadata below. Each URL is the
#: ONS Open Geography Portal / Nomis endpoint cited in ``geography_sources.py``.
SOURCES = {
    "oa_hierarchy": {
        "url": EW_OA_HIERARCHY_URL,
        "name": "ew_oa21_lsoa_msoa_lad22_hierarchy.csv",
        "vintage": "2021_census",
        "citation": (
            "ONS Open Geography Portal, Output Area (2021) to LSOA to MSOA to "
            "LAD (2022) best fit lookup in EW (item b9ca90c1...)"
        ),
    },
    "oa_lad23": {
        "url": EW_OA_LAD23_URL,
        "name": "ew_oa21_lad23_lookup.csv",
        "vintage": "2023_april_lad",
        "citation": (
            "ONS Open Geography Portal, OA (2021) to LAD (April 2023) best fit "
            "lookup in EW (item 83982ff4...)"
        ),
    },
    "oa_constituency": {
        "url": EW_OA_CONSTITUENCY_URL,
        "name": "ew_oa21_pcon24_lookup.csv",
        "vintage": "2024_pcon",
        "citation": (
            "ONS Open Geography Portal, OA (2021) to Westminster Parliamentary "
            "Constituency (July 2024) best fit lookup in EW (item 5968b5b2...)"
        ),
    },
    "lad_region": {
        "url": ENGLAND_LAD_REGION_URL,
        "name": "england_lad22_region22_lookup.csv",
        "vintage": "2022_rgn",
        "citation": (
            "ONS Open Geography Portal, LAD (2022) to Region (2022) lookup in "
            "England (item 78b348cd...)"
        ),
    },
    "oa_population": {
        "url": EW_OA_POPULATION_URL,
        "name": "census2021-ts001.zip",
        "vintage": "2021_census",
        "citation": "Nomis Census 2021 TS001 (usual resident population), OA grain",
    },
    "oa_households": {
        "url": EW_OA_HOUSEHOLDS_URL,
        "name": "census2021-ts041.zip",
        "vintage": "2021_census",
        "citation": "Nomis Census 2021 TS041 (number of households), OA grain",
    },
    "oa_ward": {
        "url": EW_OA_WARD_URL,
        "name": "ew_oa21_ward22_bestfit.csv",
        "vintage": "2022_wd",
        "citation": (
            "ONS Open Geography Portal, Output Area (2021) to Ward to LAD to "
            "CTYUA to Region to Country (2022) best fit lookup in EW V2 "
            "(item 7207b517...)"
        ),
    },
    "lad_itl": {
        "url": LAD23_ITL_URL,
        "name": "uk_lad23_itl21_lookup.csv",
        "vintage": "2021_itl",
        "citation": (
            "ONS Open Geography Portal, LAD (April 2023) to LAU1 to ITL3 to "
            "ITL2 to ITL1 (January 2021) lookup in the UK (item 02b49429...)"
        ),
    },
}

#: Scotland and Northern Ireland sources (microcosm#495 increment 3). Only
#: fetched for --coverage uk.
UK_EXTRA_SOURCES = {
    "scotland_dz_iz": {
        "url": SCOTLAND_OA_DZ_IZ_URL,
        "name": "scotland_oa22_dz22_iz22.zip",
        "vintage": "2022_census",
        "citation": "NRS, OA2022 to Data Zone 2022 to Intermediate Zone 2022 lookup",
    },
    "scotland_lau": {
        "url": SCOTLAND_OA_LAU_ITL_URL,
        "name": "scotland_oa22_lau25_itl25.zip",
        "vintage": "2019_council_area",
        "citation": "NRS, OA2022 to LAU 2025 lookup (council area via CA19 join)",
    },
    "scotland_constituency": {
        "url": SCOTLAND_OA_CONSTITUENCY_URL,
        "name": "scotland_oa22_ukpc24.zip",
        "vintage": "2024_pcon",
        "citation": "NRS, OA2022 to UK Parliamentary Constituency 2024 lookup",
    },
    "scotland_population": {
        "url": SCOTLAND_OA_POPULATION_URL,
        "name": "scotland_outputarea2022_population.csv",
        "vintage": "2022_census",
        "citation": "NRS, Output Area 2022 usual resident population",
    },
    "scotland_census_index": {
        "url": SCOTLAND_CENSUS_INDEX_ZIP_URL,
        "name": "scotland_census_2022_index.zip",
        "vintage": "2022_census",
        "citation": (
            "NRS Census 2022 index: OA_TO_HIGHER_AREAS (EW2022 electoral "
            "ward, PiP centroid) and Postcode_To_OA (census occupied "
            "household counts, cell-key perturbed), per the in-zip index "
            "file specification"
        ),
    },
    "ni_geojson": {
        "url": NI_DZ_GEOJSON_ZIP_URL,
        "name": "ni_dz2021_geojson.zip",
        "vintage": "2021_census",
        "citation": (
            "NISRA DZ2021 GeoJSON (SDZ2021, LGD2014, and DEA2014 feature properties)"
        ),
    },
    "ni_population": {
        "url": NI_DZ_POPULATION_CSV_URL,
        "name": "ni_dz21_population.csv",
        "vintage": "2021_census",
        "citation": "NISRA Census 2021 table builder, usual residents by DZ21",
    },
    "ni_households": {
        "url": NI_DZ_HOUSEHOLDS_CSV_URL,
        "name": "ni_dz21_households.csv",
        "vintage": "2021_census",
        "citation": "NISRA Census 2021 table builder, households by DZ21",
    },
    "ni_parlcon24_lookup": {
        "url": NI_DZ_PARLCON24_LOOKUP_XLSX_URL,
        "name": "ni_dz21_sdz21_lookups_v3.xlsx",
        "vintage": "2024_pcon",
        "citation": (
            "NISRA, Geography Data Zone and Super Data Zone Lookups V3, "
            "DZ2021 to PARLCON2024 published administrative lookup"
        ),
    },
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the national UK OA-ladder NPZ artifact."
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--coverage",
        choices=("uk", "england_and_wales"),
        default="uk",
        help=(
            "Geographic coverage: full UK (England & Wales OA21 + Scotland "
            "OA22 + Northern Ireland DZ21) or the original England & Wales "
            "milestone."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "populace-uk-geography",
        help="Download cache; re-runs reuse verified files.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Path for the build summary. Defaults beside --out.",
    )
    parser.add_argument(
        "--export-spine-npz",
        type=Path,
        default=None,
        help=(
            "Optional path to export a compact flat microcosm-geo UK OA spine "
            "NPZ (including local_authority, region, country, and brma; 100% "
            "Open Government Licence v3.0 without Royal Mail postcode data)."
        ),
    )
    return parser.parse_args(argv)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, cache_dir: Path, name: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / name
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    _log(f"  downloading {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "microcosm-build (UK OA ladder artifact)"}
    )
    with urllib.request.urlopen(request) as response:  # noqa: S310 (trusted ONS URLs)
        payload = response.read()
    if not payload:
        raise RuntimeError(f"Empty download from {url}")
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.write_bytes(payload)
    partial.replace(destination)
    return destination


def _fetch(
    cache_dir: Path,
    sources: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, str]]:
    """Download every source, returning the cache path and sha256 per source."""
    fetched: dict[str, dict[str, str]] = {}
    for key, spec in (SOURCES if sources is None else sources).items():
        path = _download(spec["url"], cache_dir, spec["name"])
        fetched[key] = {
            "path": str(path),
            "sha256": _sha256(path),
            "url": spec["url"],
            "vintage": spec["vintage"],
            "citation": spec["citation"],
        }
    return fetched


def _file_url(fetched: dict[str, dict[str, str]], key: str) -> str:
    return Path(fetched[key]["path"]).resolve().as_uri()


def _layer_metadata(fetched: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    def entry(key: str) -> dict[str, str]:
        spec = fetched[key]
        return {
            "vintage": spec["vintage"],
            "source": spec["citation"],
            "url": spec["url"],
            "sha256": spec["sha256"],
        }

    return {
        "constituency": entry("oa_constituency"),
        "lsoa": entry("oa_hierarchy"),
        "msoa": entry("oa_hierarchy"),
        "local_authority": entry("oa_lad23"),
        "ward": entry("oa_ward"),
        "itl": entry("lad_itl"),
        "region": entry("lad_region"),
    }


def _build_scotland_frame(fetched: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Join Scotland's OA22-grain ladder frame from the pinned NRS sources."""

    base = build_scotland_crosswalk(
        load_scotland_oa_dz_iz_lookup(_file_url(fetched, "scotland_dz_iz")),
        load_scotland_oa_lau_lookup(_file_url(fetched, "scotland_lau")),
        load_scotland_oa_constituencies(_file_url(fetched, "scotland_constituency")),
        load_scotland_oa_population(_file_url(fetched, "scotland_population")),
    )
    return join_uk_oa_ladder_layers(
        base,
        oa_households=load_scotland_oa_households(
            _file_url(fetched, "scotland_census_index")
        ),
        oa_ward=load_scotland_oa_ward_lookup(
            _file_url(fetched, "scotland_census_index")
        ),
        lad_itl=load_lad_itl_lookup(_file_url(fetched, "lad_itl")),
    )


def _build_ni_frame(fetched: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Join Northern Ireland's DZ21-grain ladder frame from NISRA sources."""

    hierarchy = load_ni_dz_hierarchy(_file_url(fetched, "ni_geojson"))
    lookup = load_ni_dz_parlcon24_lookup(_file_url(fetched, "ni_parlcon24_lookup"))
    ward_lookup = load_ni_dz_ward_lookup(_file_url(fetched, "ni_geojson"))
    ward_comparison = ward_lookup.merge(
        lookup[["oa_code", "ward_code"]],
        on="oa_code",
        suffixes=("_geojson", "_lookup"),
        validate="one_to_one",
    )
    mismatch = ward_comparison[
        ward_comparison["ward_code_geojson"] != ward_comparison["ward_code_lookup"]
    ]
    if not mismatch.empty:
        raise ValueError(
            "NI published DZ lookup DEA codes disagree with the GeoJSON; "
            f"DZ code(s): {mismatch['oa_code'].tolist()[:5]}."
        )
    base = build_northern_ireland_crosswalk(
        hierarchy,
        load_ni_dz_population(_file_url(fetched, "ni_population")),
        lookup,
    )
    return join_uk_oa_ladder_layers(
        base,
        oa_households=load_ni_dz_households(_file_url(fetched, "ni_households")),
        oa_ward=ward_lookup,
        lad_itl=load_lad_itl_lookup(_file_url(fetched, "lad_itl")),
    )


def _uk_layer_metadata(
    fetched: dict[str, dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Per-layer metadata for full-UK coverage: one composite vintage per
    derived layer (vintage_policy: error), with per-country identities in the
    countries submap and every source sha-pinned in source_files."""

    ew = _layer_metadata(fetched)

    def country_entry(key: str) -> dict[str, object]:
        return {
            "vintage": fetched[key]["vintage"],
            "source": fetched[key]["citation"],
            "url": fetched[key]["url"],
            "sha256": fetched[key]["sha256"],
        }

    def composite(
        layer: str,
        scotland_key: str,
        ni_key: str,
        vintage: str,
    ) -> dict[str, object]:
        # No top-level url/sha256 on composite layers: a single conventional
        # identity would go stale when only Scotland/NI inputs change. The
        # per-country identities below and source_files carry every sha.
        entry = {
            "vintage": vintage,
            "source": (
                f"{ew[layer]['source']}; Scotland: "
                f"{fetched[scotland_key]['citation']}; NI: "
                f"{fetched[ni_key]['citation']}"
            ),
            "countries": {
                "england_and_wales": ew[layer],
                "scotland": country_entry(scotland_key),
                "northern_ireland": country_entry(ni_key),
            },
        }
        return entry

    return {
        "constituency": composite(
            "constituency",
            "scotland_constituency",
            "ni_parlcon24_lookup",
            "2024_pcon",
        ),
        "lsoa": composite(
            "lsoa",
            "scotland_dz_iz",
            "ni_geojson",
            "ew:2021_census;scotland:2022_census;ni:2021_census",
        ),
        "msoa": composite(
            "msoa",
            "scotland_dz_iz",
            "ni_geojson",
            "ew:2021_census;scotland:2022_census;ni:2021_census",
        ),
        "local_authority": composite(
            "local_authority",
            "scotland_lau",
            "ni_geojson",
            "ew:2023_april_lad;scotland:2019_council_area;ni:2014_lgd",
        ),
        "ward": composite(
            "ward",
            "scotland_census_index",
            "ni_geojson",
            "ew:2022_wd;scotland:2022_ew;ni:2014_dea",
        ),
        "itl": ew["itl"],
        "region": composite(
            "region",
            "scotland_dz_iz",
            "ni_geojson",
            "ew:2022_rgn;scotland:sentinel_s99999999;ni:sentinel_n99999999",
        ),
    }


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    full_uk = args.coverage == "uk"
    _log(f"Building UK OA ladder ({args.coverage})")
    sources = dict(SOURCES)
    if full_uk:
        sources.update(UK_EXTRA_SOURCES)
    fetched = _fetch(args.cache_dir, sources)

    _log("  parsing base England & Wales OA crosswalk")
    base = build_england_wales_crosswalk(
        load_england_wales_oa_hierarchy(_file_url(fetched, "oa_hierarchy")),
        load_england_wales_oa_population(_file_url(fetched, "oa_population")),
        load_england_wales_oa_constituencies(_file_url(fetched, "oa_constituency")),
        load_ew_oa_lad23_lookup(_file_url(fetched, "oa_lad23")),
        load_england_lad_region_lookup(_file_url(fetched, "lad_region")),
    )

    _log("  joining ladder-only layers (households, ward, ITL)")
    joined = join_uk_oa_ladder_layers(
        base,
        oa_households=load_england_wales_oa_households(
            _file_url(fetched, "oa_households")
        ),
        oa_ward=load_england_wales_oa_ward_lookup(_file_url(fetched, "oa_ward")),
        lad_itl=load_lad_itl_lookup(_file_url(fetched, "lad_itl")),
    )

    if full_uk:
        _log("  joining Scotland OA22 ladder frame")
        scotland = _build_scotland_frame(fetched)
        _log("  joining Northern Ireland DZ21 ladder frame")
        northern_ireland = _build_ni_frame(fetched)
        _log(
            f"  concatenating {len(joined):,} EW + {len(scotland):,} S + "
            f"{len(northern_ireland):,} NI output areas"
        )
        joined = concat_uk_ladder_frames(joined, scotland, northern_ireland)

    metadata = {
        "schema_version": 1,
        "kind": "uk_oa_ladder",
        "coverage": args.coverage,
        "oa_vintage": (
            "ew:2021_census;scotland:2022_census;ni:dz2021"
            if full_uk
            else "2021_census"
        ),
        "constituency_sampling_basis": (
            "census household counts (EW TS041 2021; Scotland census 2022 "
            "postcode index; NI census 2021 table builder)"
            if full_uk
            else "census_2021_household_counts"
        ),
        "oa_sampling_basis": (
            "census usual-resident population (EW TS001 2021; Scotland NRS "
            "OA22; NI census 2021)"
            if full_uk
            else "census_2021_usual_resident_population"
        ),
        "layers": _uk_layer_metadata(fetched) if full_uk else _layer_metadata(fetched),
        "source_files": {
            key: {"sha256": spec["sha256"], "url": spec["url"]}
            for key, spec in fetched.items()
        },
    }
    _log(f"  assembling {len(joined):,} joined output areas")
    payload = assemble_uk_oa_ladder(joined, metadata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)

    ladder = load_uk_oa_ladder(args.out)  # self-check: must load cleanly
    summary = {
        "output": str(args.out.resolve()),
        "output_sha256": _sha256(args.out),
        "output_areas": int(len(ladder)),
        "population": float(ladder.population.sum()),
        "households": float(ladder.households.sum()),
        "constituencies": int(np.unique(ladder.constituency_code).size),
        "local_authorities": int(np.unique(ladder.local_authority_code).size),
        "wards": int(np.unique(ladder.ward_code).size),
        "regions": int(np.unique(ladder.region_code).size),
        "layer_vintages": ladder.layer_vintages,
        "source_files": {
            key: {"sha256": spec["sha256"], "url": spec["url"]}
            for key, spec in fetched.items()
        },
    }
    summary_path = (
        args.summary_json
        if args.summary_json is not None
        else args.out.with_suffix(".summary.json")
    )
    if args.export_spine_npz is not None:
        _log(
            f"  exporting compact microcosm-geo UK OA spine to {args.export_spine_npz}"
        )
        spine_info = _export_uk_geo_spine(
            ladder, args.export_spine_npz, cache_dir=args.cache_dir
        )
        summary["spine_npz"] = spine_info

    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


_UK_REGION_CODE_TO_NAME = {
    "E12000001": "NORTH_EAST",
    "E12000002": "NORTH_WEST",
    "E12000003": "YORKSHIRE",
    "E12000004": "EAST_MIDLANDS",
    "E12000005": "WEST_MIDLANDS",
    "E12000006": "EAST_OF_ENGLAND",
    "E12000007": "LONDON",
    "E12000008": "SOUTH_EAST",
    "E12000009": "SOUTH_WEST",
    "W92000004": "WALES",
    "W99999999": "WALES",
    "S99999999": "SCOTLAND",
    "N99999999": "NORTHERN_IRELAND",
}

_UK_REGION_TO_COUNTRY = {
    "NORTH_EAST": "ENGLAND",
    "NORTH_WEST": "ENGLAND",
    "YORKSHIRE": "ENGLAND",
    "EAST_MIDLANDS": "ENGLAND",
    "WEST_MIDLANDS": "ENGLAND",
    "EAST_OF_ENGLAND": "ENGLAND",
    "LONDON": "ENGLAND",
    "SOUTH_EAST": "ENGLAND",
    "SOUTH_WEST": "ENGLAND",
    "WALES": "WALES",
    "SCOTLAND": "SCOTLAND",
    "NORTHERN_IRELAND": "NORTHERN_IRELAND",
}

#: NIHE Broad Rental Market Area assignment by 2021 Super Data Zone
#: (SDZ2021_cd, stored as ``msoa_code`` in the UK OA ladder) for fine-grained
#: Lisburn & Castlereagh overlaps, then 2014 District Electoral Area
#: (DEA2014_cd, stored as ``ward_code``), then 2014 LGD fallback.
#: 100% OGL v3.0 NISRA geography (excludes Royal Mail PAF).
_NI_SDZ_TO_BRMA = {
    # Belfast (N09000003): northernmost Castle edge borders Lough Neagh Upper;
    # southernmost Balmoral/Collin edge borders Lisburn/South East NI
    "N21000179": "LOUGH_NEAGH_UPPER",  # Castle_A (Glengormley/Antrim border)
    "N21000285": "SOUTH_EAST_NI",  # Balmoral_P (Lisburn/Belvoir border)
    "N21000300": "SOUTH_EAST_NI",  # Collin_R (Dunmurry/Lisburn border)
    # Lisburn and Castlereagh (N09000007): Glenavy & Ballinderry in Lough Neagh Upper
    "N21000518": "LOUGH_NEAGH_UPPER",  # Killultagh_A (Glenavy)
    "N21000520": "LOUGH_NEAGH_UPPER",  # Killultagh_C (Ballinderry)
    # Lisburn and Castlereagh (N09000007): Moira, Aghalee & Maghaberry in Lough Neagh Lower
    "N21000513": "LOUGH_NEAGH_LOWER",  # Downshire_West_C (Moira West)
    "N21000514": "LOUGH_NEAGH_LOWER",  # Downshire_West_D (Moira East)
    "N21000523": "LOUGH_NEAGH_LOWER",  # Killultagh_F (Aghalee)
    "N21000525": "LOUGH_NEAGH_LOWER",  # Killultagh_H (Maghaberry)
    # Causeway Coast and Glens (N09000004): western Benbradagh in North West NI;
    # southern Bann (Garvagh/Kilrea) in Lough Neagh Upper
    "N21000338": "NORTH_WEST_NI",  # Benbradagh_C (Feeny/Ballykelly)
    "N21000339": "NORTH_WEST_NI",  # Benbradagh_D (Claudy/Feeny border)
    "N21000356": "LOUGH_NEAGH_UPPER",  # Bann_G (Garvagh)
    "N21000357": "LOUGH_NEAGH_UPPER",  # Bann_H (Kilrea)
    # Mid Ulster (N09000009): Clogher/Fivemiletown in South West NI;
    # Aughnacloy/Benburb/Moy border in South NI
    "N21000691": "SOUTH_WEST_NI",  # Clogher_Valley_F (Clogher)
    "N21000693": "SOUTH_WEST_NI",  # Clogher_Valley_H (Fivemiletown)
    "N21000692": "SOUTH_NI",  # Clogher_Valley_G (Aughnacloy/Caledon)
    "N21000684": "SOUTH_NI",  # Dungannon_J (Moy/Benburb)
    "N21000685": "SOUTH_NI",  # Dungannon_K (Eglish/Benburb)
}

_NI_DEA_TO_BRMA = {
    # Causeway Coast and Glens (N09000004): Limavady DEA in North West NI BRMA
    "N10000406": "NORTH_WEST_NI",  # Limavady
    # Lisburn and Castlereagh (N09000007): Castlereagh DEAs lie in Belfast BRMA
    "N10000701": "BELFAST",  # Castlereagh East
    "N10000702": "BELFAST",  # Castlereagh South
    # Derry City and Strabane (N09000005): Derg DEA (Castlederg/Newtownstewart) in South West NI
    "N10000502": "SOUTH_WEST_NI",  # Derg
    # Newry, Mourne and Down (N09000010): former Down DEAs in South East NI BRMA
    "N10001002": "SOUTH_EAST_NI",  # Downpatrick
    "N10001004": "SOUTH_EAST_NI",  # Rowallane
    "N10001005": "SOUTH_EAST_NI",  # Slieve Croob
    # Mid Ulster (N09000009): former Magherafelt DEAs in Lough Neagh Upper BRMA
    "N10000901": "LOUGH_NEAGH_UPPER",  # Carntogher
    "N10000905": "LOUGH_NEAGH_UPPER",  # Magherafelt
    "N10000906": "LOUGH_NEAGH_UPPER",  # Moyola
    # Armagh City, Banbridge and Craigavon (N09000002): Armagh DEAs in South NI BRMA
    "N10000201": "SOUTH_NI",  # Armagh
    "N10000204": "SOUTH_NI",  # Cusher
}

#: Official NIHE Broad Rental Market Area mapping by Northern Ireland postcode
#: district (BT1–BT94), published in NIHE / Housing Rights LHA crosswalk.
_NI_BT_TO_BRMA: dict[str, str] = {
    **{f"BT{i}": "BELFAST" for i in range(1, 17)},
    **{
        f"BT{i}": "LOUGH_NEAGH_UPPER"
        for i in (29, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 80)
    },
    **{f"BT{i}": "LOUGH_NEAGH_LOWER" for i in (25, 62, 63, 64, 65, 66, 67, 69, 70, 71)},
    **{f"BT{i}": "NORTH_NI" for i in (51, 52, 53, 54, 55, 56, 57)},
    **{f"BT{i}": "NORTH_WEST_NI" for i in (47, 48, 49, 82)},
    **{f"BT{i}": "SOUTH_NI" for i in (32, 34, 35, 60, 61, 68)},
    **{
        f"BT{i}": "SOUTH_EAST_NI"
        for i in (17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 30, 31, 33)
    },
    **{f"BT{i}": "SOUTH_WEST_NI" for i in (74, 75, 76, 77, 78, 79, 81, 92, 93, 94)},
}

_ONS_PCD_OA21_MAY25_URL = (
    "https://www.arcgis.com/sharing/rest/content/items/"
    "7fc55d71a09d4dcfa1fd6473138aacc3/data"
)


def _load_ni_dz_to_brma(
    cache_dir: Path | None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Derive NI Data Zone -> (primary BRMA, secondary split BRMAs) from ONS May 2025 postcodes.

    No postcode data is written to the output artifact; only the derived BRMA
    label(s) per NISRA 2021 Data Zone are retained.
    """
    import csv
    import io
    import zipfile
    from collections import Counter, defaultdict

    if cache_dir is None:
        return {}, {}
    zip_path = _download(_ONS_PCD_OA21_MAY25_URL, cache_dir, "ons_pcd_oa21_may25.zip")
    dz_counts: dict[str, Counter[str]] = defaultdict(Counter)
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
            for row in reader:
                oa = (row.get("oa21cd") or "").strip()
                if not oa.startswith("N20"):
                    continue
                if (row.get("doterm") or "").strip():
                    continue
                pcd = (row.get("pcds") or "").strip().upper()
                if not pcd:
                    continue
                outward = pcd.split()[0]
                brma = _NI_BT_TO_BRMA.get(outward)
                if brma:
                    dz_counts[oa][brma] += 1
    primary: dict[str, str] = {}
    splits: dict[str, list[str]] = {}
    for oa, cnt in dz_counts.items():
        ranked = [b for b, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
        primary[oa] = ranked[0]
        if len(ranked) > 1:
            splits[oa] = sorted(ranked[1:])
    return primary, splits


_NI_LGD_TO_BRMA = {
    "N09000001": "LOUGH_NEAGH_UPPER",  # Antrim and Newtownabbey
    "N09000002": "LOUGH_NEAGH_LOWER",  # Armagh City, Banbridge and Craigavon
    "N09000003": "BELFAST",  # Belfast
    "N09000004": "NORTH_NI",  # Causeway Coast and Glens
    "N09000005": "NORTH_WEST_NI",  # Derry City and Strabane
    "N09000006": "SOUTH_WEST_NI",  # Fermanagh and Omagh
    "N09000007": "SOUTH_EAST_NI",  # Lisburn and Castlereagh
    "N09000008": "LOUGH_NEAGH_UPPER",  # Mid and East Antrim
    "N09000009": "LOUGH_NEAGH_LOWER",  # Mid Ulster
    "N09000010": "SOUTH_NI",  # Newry, Mourne and Down
    "N09000011": "SOUTH_EAST_NI",  # Ards and North Down
}


#: Pre-April-2021 Northamptonshire districts partitioned by 2022 electoral ward
#: name (North & West Northamptonshire Structural Changes Order, SI 2020/156).
_NORTHANTS_WD22_TO_LAD20: dict[str, tuple[str, str]] = {
    # Corby (E07000150)
    "Corby Rural": ("CORBY", "E07000150"),
    "Corby West": ("CORBY", "E07000150"),
    "Kingswood (North Northamptonshire)": ("CORBY", "E07000150"),
    "Lloyds": ("CORBY", "E07000150"),
    "Oakley (North Northamptonshire)": ("CORBY", "E07000150"),
    # East Northamptonshire (E07000152)
    "Higham Ferrers": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    "Irthlingborough": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    "Oundle": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    "Raunds": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    "Rushden Pemberton West": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    "Rushden South": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    "Thrapston": ("EAST_NORTHAMPTONSHIRE", "E07000152"),
    # Kettering (E07000153)
    "Burton and Broughton": ("KETTERING", "E07000153"),
    "Clover Hill": ("KETTERING", "E07000153"),
    "Desborough": ("KETTERING", "E07000153"),
    "Ise": ("KETTERING", "E07000153"),
    "Northall": ("KETTERING", "E07000153"),
    "Rothwell and Mawsley": ("KETTERING", "E07000153"),
    "Wicksteed": ("KETTERING", "E07000153"),
    "Windmill": ("KETTERING", "E07000153"),
    # Wellingborough (E07000156)
    "Brickhill and Queensway": ("WELLINGBOROUGH", "E07000156"),
    "Croyland and Swanspool": ("WELLINGBOROUGH", "E07000156"),
    "Earls Barton": ("WELLINGBOROUGH", "E07000156"),
    "Finedon": ("WELLINGBOROUGH", "E07000156"),
    "Hatton Park": ("WELLINGBOROUGH", "E07000156"),
    "Irchester": ("WELLINGBOROUGH", "E07000156"),
    # Daventry (E07000151)
    "Braunston and Crick": ("DAVENTRY", "E07000151"),
    "Brixworth": ("DAVENTRY", "E07000151"),
    "Daventry East": ("DAVENTRY", "E07000151"),
    "Daventry West": ("DAVENTRY", "E07000151"),
    "Long Buckby": ("DAVENTRY", "E07000151"),
    "Moulton": ("DAVENTRY", "E07000151"),
    "Woodford and Weedon": ("DAVENTRY", "E07000151"),
    # South Northamptonshire (E07000155)
    "Brackley": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    "Bugbrooke": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    "Deanshanger": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    "Hackleton and Grange Park": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    "Middleton Cheney": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    "Silverstone": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    "Towcester and Roade": ("SOUTH_NORTHAMPTONSHIRE", "E07000155"),
    # Northampton (E07000154)
    "Abington and Phippsville": ("NORTHAMPTON", "E07000154"),
    "Billing and Rectory Farm": ("NORTHAMPTON", "E07000154"),
    "Boothville and Parklands": ("NORTHAMPTON", "E07000154"),
    "Castle (West Northamptonshire)": ("NORTHAMPTON", "E07000154"),
    "Dallington Spencer": ("NORTHAMPTON", "E07000154"),
    "Delapre and Rushmere": ("NORTHAMPTON", "E07000154"),
    "Duston East": ("NORTHAMPTON", "E07000154"),
    "Duston West and St. Crispin": ("NORTHAMPTON", "E07000154"),
    "East Hunsbury and Shelfleys": ("NORTHAMPTON", "E07000154"),
    "Headlands": ("NORTHAMPTON", "E07000154"),
    "Kingsthorpe North": ("NORTHAMPTON", "E07000154"),
    "Kingsthorpe South": ("NORTHAMPTON", "E07000154"),
    "Nene Valley": ("NORTHAMPTON", "E07000154"),
    "Riverside Park": ("NORTHAMPTON", "E07000154"),
    "Sixfields": ("NORTHAMPTON", "E07000154"),
    "St. George (West Northamptonshire)": ("NORTHAMPTON", "E07000154"),
    "Talavera": ("NORTHAMPTON", "E07000154"),
}


def _load_legacy_lad22_overrides(
    cache_dir: Path | None,
    oa_codes: list[str],
    lad23_keys: list[str],
) -> tuple[list[str], list[str]]:
    """Return pre-reorganization LAD enum keys and codes (2021 Northants + 2023 Cumbria/NY/Somerset)."""
    if cache_dir is None:
        return [""] * len(oa_codes), [""] * len(oa_codes)
    hier_path = cache_dir / "ew_oa21_lsoa_msoa_lad22_hierarchy.csv"
    if not hier_path.exists():
        return [""] * len(oa_codes), [""] * len(oa_codes)
    import csv
    import re

    non_alnum = re.compile(r"[^A-Z0-9]+")
    oa_to_legacy: dict[str, tuple[str, str]] = {}
    northants_oas: set[str] = set()
    with hier_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            oa = row["OA21CD"].strip()
            lad22_cd = row["LAD22CD"].strip()
            lad22_nm = row["LAD22NM"].strip()
            key = non_alnum.sub("_", lad22_nm.replace("'", "").upper()).strip("_")
            if key in ("NORTH_NORTHAMPTONSHIRE", "WEST_NORTHAMPTONSHIRE"):
                northants_oas.add(oa)
            else:
                oa_to_legacy[oa] = (key, lad22_cd)
    ward_path = cache_dir / "ew_oa21_ward22_bestfit.csv"
    if northants_oas and ward_path.exists():
        with ward_path.open(encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                oa = row["OA21CD"].strip()
                if oa in northants_oas:
                    wd_nm = row["WD22NM"].strip()
                    mapped = _NORTHANTS_WD22_TO_LAD20.get(wd_nm)
                    if mapped is not None:
                        oa_to_legacy[oa] = mapped
    legacy_names: list[str] = []
    legacy_codes: list[str] = []
    for oa, lad23 in zip(oa_codes, lad23_keys, strict=True):
        entry = oa_to_legacy.get(oa)
        if entry is not None and entry[0] != lad23:
            legacy_names.append(entry[0])
            legacy_codes.append(entry[1])
        else:
            legacy_names.append("")
            legacy_codes.append("")
    return legacy_names, legacy_codes


def _export_uk_geo_spine(
    ladder,
    out_path: Path,
    *,
    cache_dir: Path | None = None,
) -> dict[str, object]:
    from importlib import resources as importlib_resources

    from microcosm.build.uk_runtime.local_authority_input import (
        resolve_local_authority_engine_keys,
    )
    from microcosm.geo.spine import write_flat_spine_npz

    brma_payload = json.loads(
        importlib_resources.files("microcosm.build.uk")
        .joinpath("brma_area_layer.json")
        .read_text()
    )
    ew_lsoa_to_brma: dict[str, str] = {}
    for region_map in brma_payload["brmas"]["ew_lsoa21"].values():
        for brma_name, lsoas in region_map.items():
            for lsoa in lsoas:
                ew_lsoa_to_brma[lsoa] = brma_name
    scot_oa_to_brma: dict[str, str] = {}
    for region_map in brma_payload["brmas"]["scotland_oa22"].values():
        for brma_name, oas in region_map.items():
            for oa in oas:
                scot_oa_to_brma[oa] = brma_name

    oa_list = ladder.oa_code.tolist()
    lsoa_list = ladder.lsoa_code.tolist()
    lad_list = ladder.local_authority_code.tolist()
    region_code_list = ladder.region_code.tolist()

    local_authorities = resolve_local_authority_engine_keys(lad_list).tolist()
    legacy_local_authorities, legacy_local_authority_codes = (
        _load_legacy_lad22_overrides(cache_dir, oa_list, local_authorities)
    )
    regions = [_UK_REGION_CODE_TO_NAME[rc] for rc in region_code_list]
    countries = [_UK_REGION_TO_COUNTRY[r] for r in regions]
    ward_list = ladder.ward_code.tolist()
    msoa_list = ladder.msoa_code.tolist()

    ni_dz_to_brma, ni_split_oa_brmas = _load_ni_dz_to_brma(cache_dir)

    brmas: list[str] = []
    for oa, lsoa, msoa, lad, rc, ward in zip(
        oa_list,
        lsoa_list,
        msoa_list,
        lad_list,
        region_code_list,
        ward_list,
        strict=True,
    ):
        if rc == "S99999999":
            brma = scot_oa_to_brma.get(oa, "")
        elif rc == "N99999999":
            brma = (
                ni_dz_to_brma.get(oa)
                or _NI_SDZ_TO_BRMA.get(msoa)
                or _NI_DEA_TO_BRMA.get(ward)
                or _NI_LGD_TO_BRMA[lad]
            )
        else:
            brma = ew_lsoa_to_brma.get(lsoa, "")
        if not brma:
            raise ValueError(
                f"Missing BRMA mapping for oa={oa!r}, lsoa={lsoa!r}, lad={lad!r}."
            )
        brmas.append(brma)

    itl3_list = ladder.itl3_code.tolist()
    itl2_list = [c[:4] if len(c) >= 4 else "" for c in itl3_list]
    itl1_list = [c[:3] if len(c) >= 3 else "" for c in itl3_list]

    write_flat_spine_npz(
        out_path,
        anchors=oa_list,
        columns={
            "lsoa_code": lsoa_list,
            "msoa_code": msoa_list,
            "local_authority_code": lad_list,
            "local_authority": local_authorities,
            "legacy_local_authority": legacy_local_authorities,
            "legacy_local_authority_code": legacy_local_authority_codes,
            "ward_code": ward_list,
            "constituency_code": ladder.constituency_code.tolist(),
            "region_code": region_code_list,
            "region": regions,
            "country": countries,
            "itl3_code": itl3_list,
            "itl2_code": itl2_list,
            "itl1_code": itl1_list,
            "brma": brmas,
        },
        anchor_name="oa_code",
        country="uk",
        metadata={
            "kind": "uk_oa_spine",
            "licence": "OGL-3.0 (ONS / Nomis / NRS / NISRA; excludes Royal Mail PAF)",
            "split_oa_brmas": ni_split_oa_brmas,
            "layer_vintages": dict(ladder.layer_vintages),
            "brma_source": "microcosm.build.uk/brma_area_layer.json + NIHE SDZ2021/DEA2014/LGD mapping",
        },
    )
    return {
        "path": str(out_path.resolve()),
        "bytes": int(out_path.stat().st_size),
        "sha256": _sha256(out_path),
        "rows": len(oa_list),
        "brmas": len(set(brmas)),
    }


if __name__ == "__main__":
    main()
