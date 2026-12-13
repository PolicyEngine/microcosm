"""Build the US block-ladder artifact from primary Census/OMB sources.

Downloads (with a local cache) the 2020 P.L. 94-171 geographic headers
(block populations), the 119th Congressional District block equivalency
file, the 2020 Block Assignment Files (SLDU/SLDL/INCPLACE_CDP, plus the MCD
layer for Connecticut), the OMB CBSA delineation workbook, Census's
Connecticut county-to-county-subdivision crosswalk, and the 2020
tract-to-PUMA relationship file; joins them at 2020-tabulation-block grain
(every block also carries its 2020 PUMA, an additive array, so an ACS
record's PUMA can constrain its block draw); and writes one national NPZ
artifact whose embedded metadata records a vintage and source per derived
layer (``vintage_policy: error`` — the loader refuses an artifact missing any
of them). No per-area files, the standing rule.

Connecticut blocks reach their CBSA through their town's 2022 planning
region, the county-equivalent the OMB 2023 delineations list the state by
(see ``block_ladder_sources``).

The artifact is self-checked by loading it back through
``microcosm.build.us_runtime.load_us_block_ladder`` before the summary is
written, so a published ladder is by construction a loadable ladder; the
loaded ladder must also leave no CBSA-delineated state without a CBSA.

Example:
    uv run python tools/build_us_block_ladder_artifact.py \
        --out build/us/us_block_ladder_2020.npz \
        --cache-dir ~/.cache/populace-us-geography

    # Smoke run over two small states:
    uv run python tools/build_us_block_ladder_artifact.py \
        --out /tmp/ladder_smoke.npz --states 10,50
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from microcosm.build.us_runtime import load_us_block_ladder
from microcosm.build.us_runtime.block_ladder_sources import (
    CT_STATE_FIPS,
    US_STATES,
    assemble_us_block_ladder,
    cbsa_delineated_states,
    collapse_block_ladder_to_spine,
    ct_planning_region_by_block,
    merge_school_district_layers,
    parse_baf_county_subdivision_file,
    parse_baf_district_file,
    parse_baf_place_file,
    parse_baf_school_district_file,
    parse_cbsa_delineations,
    parse_ct_planning_region_crosswalk,
    parse_national_cd_bef,
    parse_pl_geo_blocks,
    parse_zcta_block_relationship,
    us_block_ladder_cbsa_coverage_failures,
)
from microcosm.build.us_runtime.block_location import load_us_location_ladder
from microcosm.build.us_runtime.puma_ladder_sources import (
    parse_tract_to_puma_relationship,
)

CD119_BEF_URL = (
    "https://www2.census.gov/programs-surveys/decennial/rdo/mapping-files/"
    "2025/119-congressional-district-befs/cd119.zip"
)
CD119_NATIONAL_MEMBER = "NationalCD119.txt"
BAF2020_URL_TEMPLATE = (
    "https://www2.census.gov/geo/docs/maps-data/data/baf2020/"
    "BlockAssign_ST{fips}_{usps}.zip"
)
PL94171_URL_TEMPLATE = (
    "https://www2.census.gov/programs-surveys/decennial/2020/data/"
    "01-Redistricting_File--PL_94-171/{dirname}/{usps_lower}2020.pl.zip"
)
CBSA_DELINEATIONS_URL = (
    "https://www2.census.gov/programs-surveys/metro-micro/geographies/"
    "reference-files/2023/delineation-files/list1_2023.xlsx"
)
CT_PLANNING_REGION_CROSSWALK_URL = (
    "https://www2.census.gov/geo/docs/reference/ct_change/"
    "ct_cou_to_cousub_crosswalk.txt"
)
TRACT_TO_PUMA_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/"
    "2020_Census_Tract_to_2020_PUMA.txt"
)
ZCTA_TO_BLOCK_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/rel2020/zcta520/"
    "tab20_zcta520_tabblock20_natl.txt"
)
PR_STATE_ENTRY = ("72", "PR", "Puerto_Rico")

LAYER_VINTAGES = {
    "congressional_district": {
        "vintage": "119th_congress",
        "source": "Census 119th Congressional District BEF (NationalCD119.txt)",
        "url": CD119_BEF_URL,
    },
    "sldu": {
        "vintage": "2020_baf",
        "source": (
            "Census 2020 Block Assignment Files, SLDU layer (legislative "
            "plans as of the 2020 P.L. 94-171 release)"
        ),
        "url": BAF2020_URL_TEMPLATE,
    },
    "sldl": {
        "vintage": "2020_baf",
        "source": (
            "Census 2020 Block Assignment Files, SLDL layer (legislative "
            "plans as of the 2020 P.L. 94-171 release)"
        ),
        "url": BAF2020_URL_TEMPLATE,
    },
    "place": {
        "vintage": "2020_census",
        "source": "Census 2020 Block Assignment Files, INCPLACE_CDP layer",
        "url": BAF2020_URL_TEMPLATE,
    },
    "cbsa": {
        "vintage": "omb_2023_delineations",
        "source": (
            "OMB Bulletin No. 23-01 CBSA delineation file (list1_2023.xlsx), "
            "county-equivalent to CBSA; Connecticut blocks by 2022 planning "
            "region via the 2020 BAF MCD layer and the Census CT "
            "county-to-county-subdivision crosswalk"
        ),
        "url": CBSA_DELINEATIONS_URL,
        "ct_planning_region_crosswalk_url": CT_PLANNING_REGION_CROSSWALK_URL,
    },
    "puma": {
        "vintage": "2020_puma",
        "source": (
            "Census 2020 Census Tract to 2020 PUMA relationship file (each "
            "block's PUMA is its tract's PUMA)"
        ),
        "url": TRACT_TO_PUMA_URL,
    },
    "zcta": {
        "vintage": "2020_zcta5",
        "source": (
            "Census 2020 ZCTA5 to 2020 Tabulation Block relationship file "
            "(tab20_zcta520_tabblock20_natl.txt)"
        ),
        "url": ZCTA_TO_BLOCK_URL,
    },
    "school_district": {
        "vintage": "2020_baf",
        "source": (
            "Census 2020 Block Assignment Files, SDUNI/SDELM/SDSEC layers "
            "(canonical 7-digit NCES LEAID, preferring unified > elementary > secondary)"
        ),
        "url": BAF2020_URL_TEMPLATE,
    },
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the national US block-ladder NPZ artifact."
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "populace-us-geography",
        help="Download cache; re-runs reuse verified files.",
    )
    parser.add_argument(
        "--states",
        help=(
            "Optional comma-separated state FIPS subset (smoke runs only; a "
            "published ladder covers all 51)."
        ),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Path for the build summary. Defaults beside --out.",
    )
    parser.add_argument(
        "--export-spine-npz",
        type=Path,
        help=(
            "Optional path to export the compact RLE block spine NPZ consumed "
            "by policyengine-us (collapsing consecutive identical-attribute blocks)."
        ),
    )
    parser.add_argument(
        "--include-puerto-rico",
        action="store_true",
        help=(
            "Include Puerto Rico (FIPS 72) when exporting --export-spine-npz "
            "(excluded from the 51-state microcosm block ladder)."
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


def _download(url: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / url.rsplit("/", 1)[-1]
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    _log(f"  downloading {url}")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "microcosm-build (block ladder artifact)",
            "Accept-Encoding": "gzip",
        },
    )
    partial = destination.with_suffix(destination.suffix + ".partial")
    total_bytes = 0
    with urllib.request.urlopen(request) as response:
        is_gzip = response.headers.get("Content-Encoding", "").lower() == "gzip"
        stream = response
        if is_gzip:
            import gzip

            stream = gzip.GzipFile(fileobj=response)
        with partial.open("wb") as out_file:
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)
                total_bytes += len(chunk)
    if total_bytes == 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Empty download from {url}")
    # Write-then-rename: a crash mid-write must not leave a truncated file
    # the next run would treat as a valid cache hit.
    partial.replace(destination)
    return destination


def _zip_member_lines(archive_path: Path, member: str) -> list[str]:
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(member) as stream:
            return io.TextIOWrapper(stream, encoding="latin-1").readlines()


def _optional_baf_layer(archive_path: Path, member: str) -> list[str] | None:
    with zipfile.ZipFile(archive_path) as archive:
        if member not in archive.namelist():
            return None
    return _zip_member_lines(archive_path, member)


def _cbsa_rows(workbook_path: Path):
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "Parsing the OMB delineation workbook requires openpyxl "
            "(workspace dev group; `uv sync --all-packages`)."
        ) from exc
    workbook = openpyxl.load_workbook(workbook_path, read_only=True)
    worksheet = workbook.worksheets[0]
    return worksheet.iter_rows(values_only=True)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    selected = (
        {value.strip() for value in args.states.split(",")} if args.states else None
    )
    states = [entry for entry in US_STATES if selected is None or entry[0] in selected]
    if selected is not None:
        unknown = selected - {entry[0] for entry in US_STATES}
        if unknown:
            raise SystemExit(f"Unknown state FIPS in --states: {sorted(unknown)}")
    _log(f"Building US block ladder for {len(states)} state(s)")

    source_files: dict[str, dict[str, str]] = {}

    cd_zip = _download(CD119_BEF_URL, args.cache_dir)
    source_files["cd119_bef"] = {"path": str(cd_zip), "sha256": _sha256(cd_zip)}
    _log("  parsing national CD119 BEF")
    cd_by_block = parse_national_cd_bef(
        _zip_member_lines(cd_zip, CD119_NATIONAL_MEMBER)
    )

    cbsa_xlsx = _download(CBSA_DELINEATIONS_URL, args.cache_dir)
    source_files["cbsa_delineations"] = {
        "path": str(cbsa_xlsx),
        "sha256": _sha256(cbsa_xlsx),
    }
    cbsa_by_county = parse_cbsa_delineations(_cbsa_rows(cbsa_xlsx))
    _log(f"  OMB delineations: {len(cbsa_by_county):,} counties in a CBSA")

    tract_puma_txt = _download(TRACT_TO_PUMA_URL, args.cache_dir)
    source_files["tract_to_puma"] = {
        "path": str(tract_puma_txt),
        "sha256": _sha256(tract_puma_txt),
    }
    tract_to_puma = parse_tract_to_puma_relationship(
        tract_puma_txt.read_text(encoding="utf-8-sig").splitlines(),
        allowed_state_fips=frozenset(
            [fips for fips, _, _ in states]
            + (["72"] if args.include_puerto_rico else [])
        ),
    )
    _log(f"  tract-to-PUMA: {len(tract_to_puma):,} tracts")

    zcta_txt = _download(ZCTA_TO_BLOCK_URL, args.cache_dir)
    source_files["zcta_to_block"] = {
        "path": str(zcta_txt),
        "sha256": _sha256(zcta_txt),
    }
    _log("  parsing ZCTA520-to-TABBLOCK20 relationship")
    allowed_fips_for_zcta = frozenset(
        [fips for fips, _, _ in states] + (["72"] if args.include_puerto_rico else [])
    )
    with zcta_txt.open("r", encoding="utf-8-sig") as zcta_stream:
        zcta_by_block = parse_zcta_block_relationship(
            zcta_stream,
            allowed_state_fips=allowed_fips_for_zcta,
        )
    _log(f"  ZCTA520: {len(zcta_by_block):,} blocks assigned to a ZCTA")

    block_population: dict[int, int] = {}
    all_block_population: dict[int, int] = {}
    sldu_by_block: dict[int, str] = {}
    sldl_by_block: dict[int, str] = {}
    place_by_block: dict[int, int] = {}
    sduni_by_block: dict[int, int] = {}
    sdelm_by_block: dict[int, int] = {}
    sdsec_by_block: dict[int, int] = {}
    ct_cousub_by_block: dict[int, str] = {}
    missing_layers: dict[str, list[str]] = {
        "SLDU": [],
        "SLDL": [],
        "INCPLACE_CDP": [],
        "SDUNI": [],
        "SDELM": [],
        "SDSEC": [],
    }
    all_states = list(states) + (
        [PR_STATE_ENTRY]
        if args.include_puerto_rico and not any(f == "72" for f, _, _ in states)
        else []
    )
    for fips, usps, dirname in all_states:
        is_pr = fips == "72"
        _log(f"  state {fips} {usps}")
        pl_zip = _download(
            PL94171_URL_TEMPLATE.format(dirname=dirname, usps_lower=usps.lower()),
            args.cache_dir,
        )
        source_files[f"pl94171_{usps.lower()}"] = {
            "path": str(pl_zip),
            "sha256": _sha256(pl_zip),
        }
        geo_member = f"{usps.lower()}geo2020.pl"
        if args.export_spine_npz is not None:
            state_all_blocks = parse_pl_geo_blocks(
                _zip_member_lines(pl_zip, geo_member),
                state_fips=fips,
                include_zero_population=True,
            )
            all_block_population.update(state_all_blocks)
            if not is_pr:
                block_population.update(
                    {b: p for b, p in state_all_blocks.items() if p > 0}
                )
        else:
            state_blocks = parse_pl_geo_blocks(
                _zip_member_lines(pl_zip, geo_member), state_fips=fips
            )
            if not is_pr:
                block_population.update(state_blocks)

        baf_zip = _download(
            BAF2020_URL_TEMPLATE.format(fips=fips, usps=usps), args.cache_dir
        )
        source_files[f"baf2020_{usps.lower()}"] = {
            "path": str(baf_zip),
            "sha256": _sha256(baf_zip),
        }
        for layer, target in (
            ("SLDU", sldu_by_block),
            ("SLDL", sldl_by_block),
            ("INCPLACE_CDP", place_by_block),
            ("SDUNI", sduni_by_block),
            ("SDELM", sdelm_by_block),
            ("SDSEC", sdsec_by_block),
        ):
            member = f"BlockAssign_ST{fips}_{usps}_{layer}.txt"
            lines = _optional_baf_layer(baf_zip, member)
            if lines is None:
                # A missing layer is a real geography fact (e.g. Nebraska's
                # unicameral legislature has no SLDL), recorded in the
                # summary; blocks stay unassigned for that layer.
                missing_layers[layer].append(usps)
                continue
            if layer == "INCPLACE_CDP":
                target.update(parse_baf_place_file(lines, label=member))
            elif layer in ("SDUNI", "SDELM", "SDSEC"):
                target.update(parse_baf_school_district_file(lines, label=member))
            else:
                target.update(parse_baf_district_file(lines, label=member))
        if fips == CT_STATE_FIPS:
            # Connecticut's CBSAs are delineated by planning region, which a
            # block reaches only through its town (see block_ladder_sources).
            member = f"BlockAssign_ST{fips}_{usps}_MCD.txt"
            lines = _optional_baf_layer(baf_zip, member)
            if lines is None:
                raise SystemExit(
                    f"{baf_zip} has no {member}; Connecticut blocks need their "
                    "county subdivision to reach a CBSA."
                )
            ct_cousub_by_block = parse_baf_county_subdivision_file(lines, label=member)

    school_district_by_block = merge_school_district_layers(
        sduni_by_block, sdelm_by_block, sdsec_by_block
    )

    cbsa_county_by_block: dict[int, str] = {}
    if any(fips == CT_STATE_FIPS for fips, _, _ in states):
        crosswalk = _download(CT_PLANNING_REGION_CROSSWALK_URL, args.cache_dir)
        source_files["ct_planning_region_crosswalk"] = {
            "path": str(crosswalk),
            "sha256": _sha256(crosswalk),
        }
        cbsa_county_by_block = ct_planning_region_by_block(
            block_population,
            cousub_by_block=ct_cousub_by_block,
            planning_region_by_cousub=parse_ct_planning_region_crosswalk(
                crosswalk.read_text(encoding="utf-8-sig").splitlines(keepends=True)
            ),
        )
        _log(
            f"  Connecticut: {len(cbsa_county_by_block):,} blocks in "
            f"{len(set(cbsa_county_by_block.values()))} planning regions"
        )

    metadata = {
        "schema_version": 1,
        "kind": "us_block_ladder",
        "block_vintage": "2020_tabulation_blocks",
        "sampling_basis": "population",
        "layers": LAYER_VINTAGES,
        "states": [fips for fips, _, _ in states],
        "missing_baf_layers": {
            layer: sorted(values) for layer, values in missing_layers.items()
        },
        # States the delineation covers territory in: each must come out with
        # a CBSA somewhere (us_block_ladder_cbsa_coverage_failures).
        "cbsa_delineated_states": cbsa_delineated_states(
            cbsa_by_county, (fips for fips, _, _ in states)
        ),
        # Additive to schema 1: per-block 2020 PUMA, ZCTA, and school district.
        "optional_arrays": {
            "puma": "puma",
            "zcta": "zcta",
            "school_district": "school_district",
        },
        "source_files": source_files,
    }
    _log(f"  assembling {len(block_population):,} populated blocks")
    payload = assemble_us_block_ladder(
        block_population=block_population,
        cd_by_block=cd_by_block,
        sldu_by_block=sldu_by_block,
        sldl_by_block=sldl_by_block,
        place_by_block=place_by_block,
        cbsa_by_county=cbsa_by_county,
        metadata=metadata,
        cbsa_county_by_block=cbsa_county_by_block,
        tract_to_puma=tract_to_puma,
        zcta_by_block=zcta_by_block,
        school_district_by_block=school_district_by_block,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **payload)

    if args.export_spine_npz is not None:
        _log(
            f"  exporting compact RLE block spine ({len(all_block_population):,} blocks)"
        )
        spine_blocks = np.asarray(sorted(all_block_population), dtype=np.int64)
        spine_pop = np.asarray(
            [all_block_population[b] for b in spine_blocks.tolist()], dtype=np.int64
        )
        # For unpopulated water blocks absent from CD119 BEF (ZZ), record 0.
        spine_cd = np.asarray(
            [cd_by_block.get(b, 0) for b in spine_blocks.tolist()], dtype=np.int16
        )
        spine_sldu = np.asarray(
            [sldu_by_block.get(b, "") for b in spine_blocks.tolist()], dtype="U3"
        )
        spine_sldl = np.asarray(
            [sldl_by_block.get(b, "") for b in spine_blocks.tolist()], dtype="U3"
        )
        spine_place = np.asarray(
            [place_by_block.get(b, 0) for b in spine_blocks.tolist()], dtype=np.int32
        )
        # CT unpopulated blocks also look up CBSA via town if present, else county.
        spine_ct_map = {}
        if any(f == CT_STATE_FIPS for f, _, _ in all_states):
            crosswalk = _download(CT_PLANNING_REGION_CROSSWALK_URL, args.cache_dir)
            ct_pr_by_cousub = parse_ct_planning_region_crosswalk(
                crosswalk.read_text(encoding="utf-8-sig").splitlines(keepends=True)
            )
            for b in spine_blocks.tolist():
                if b // 10**13 == int(CT_STATE_FIPS):
                    cousub = ct_cousub_by_block.get(b)
                    if cousub is not None and cousub in ct_pr_by_cousub:
                        spine_ct_map[b] = ct_pr_by_cousub[cousub]
        spine_cbsa = np.asarray(
            [
                cbsa_by_county.get(spine_ct_map.get(b, f"{b:015d}"[:5]), 0)
                for b in spine_blocks.tolist()
            ],
            dtype=np.int32,
        )
        spine_zcta = np.asarray(
            [zcta_by_block.get(b, 0) for b in spine_blocks.tolist()], dtype=np.int32
        )
        spine_puma = np.asarray(
            [tract_to_puma.get(b // 10**4, 0) for b in spine_blocks.tolist()],
            dtype=np.int32,
        )
        spine_sd = np.asarray(
            [school_district_by_block.get(b, 0) for b in spine_blocks.tolist()],
            dtype=np.int32,
        )
        spine_metadata = {
            "schema_version": 1,
            "kind": "us_block_spine_rle",
            "block_vintage": "2020_tabulation_blocks",
            "layers": LAYER_VINTAGES,
            "states": [fips for fips, _, _ in all_states],
            "total_blocks": int(len(spine_blocks)),
            "populated_blocks": int((spine_pop > 0).sum()),
        }
        spine_payload = collapse_block_ladder_to_spine(
            block_geoid=spine_blocks,
            population=spine_pop,
            congressional_district_geoid=spine_cd,
            sldu=spine_sldu,
            sldl=spine_sldl,
            place_fips=spine_place,
            cbsa_code=spine_cbsa,
            zcta=spine_zcta,
            puma=spine_puma,
            school_district=spine_sd,
            metadata=spine_metadata,
        )
        args.export_spine_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.export_spine_npz, **spine_payload)
        _log(
            f"  wrote {args.export_spine_npz} "
            f"({len(spine_payload['block_span']):,} intervals, "
            f"{args.export_spine_npz.stat().st_size / (1024 * 1024):.2f} MB)"
        )

    ladder = load_us_block_ladder(args.out)  # self-check: must load cleanly
    coverage_failures = us_block_ladder_cbsa_coverage_failures(ladder)
    if coverage_failures:
        raise SystemExit(
            f"{args.out} failed the CBSA coverage check:\n  "
            + "\n  ".join(coverage_failures)
        )
    block_state = ladder.block_geoid // 10**13
    in_cbsa = ladder.cbsa_code > 0
    location = load_us_location_ladder(args.out)  # and so must the PUMA array
    summary = {
        "output": str(args.out.resolve()),
        "output_sha256": _sha256(args.out),
        "blocks": int(len(ladder)),
        "population": int(ladder.population.sum()),
        "congressional_districts": int(
            np.unique(ladder.congressional_district_geoid).size
        ),
        "counties": int(np.unique(ladder.block_geoid // 10**10).size),
        "pumas": int(np.unique(location.puma).size),
        "layer_vintages": ladder.layer_vintages,
        "states": [fips for fips, _, _ in states],
        "missing_baf_layers": metadata["missing_baf_layers"],
        "cbsa_delineated_states": metadata["cbsa_delineated_states"],
        "cbsa_population_share_by_state": {
            f"{state:02d}": float(
                ladder.population[(block_state == state) & in_cbsa].sum()
                / ladder.population[block_state == state].sum()
            )
            for state in np.unique(block_state).tolist()
        },
        "source_files": source_files,
    }
    summary_path = (
        args.summary_json
        if args.summary_json is not None
        else args.out.with_suffix(".summary.json")
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
