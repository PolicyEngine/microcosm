#!/usr/bin/env python3
"""Generate the packaged CMS 2024 OEP state-level FPL-band table (microcosm#168/#232).

Reads the official CMS 2024 Marketplace Open Enrollment Period (OEP)
State-Level Public Use File ZIP archive, verifies its SHA-256 against the
pinned Chronicle raw-source manifest digest, validates that the 8 known-FPL
bands plus ``FPL_OTHR`` sum to ``Cnsmr`` with zero discrepancy in every one of
the 51 jurisdictions (50 states + DC), and writes the canonical packaged JSON
to ``packages/microcosm-build/src/microcosm/build/us_runtime/data/cms_aca_oep_2024_fpl_bands.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS

CMS_OEP_2024_SOURCE_URL = (
    "https://www.cms.gov/files/zip/2024-oep-state-level-public-use-file.zip"
)
CMS_OEP_2024_SOURCE_PAGE = (
    "https://www.cms.gov/data-research/statistics-trends-reports/"
    "marketplace-products/"
    "2024-marketplace-open-enrollment-period-public-use-files"
)
CMS_OEP_2024_ZIP_SHA256 = (
    "8b98f8816c1769beff243cd64204ef2c431283c0ad21784196e2666777a6b5d9"
)
CMS_OEP_2024_ZIP_SIZE_BYTES = 93_025
CMS_OEP_2024_CSV_MEMBER = "2024 OEP State-Level Public Use File.csv"

FPL_COLUMN_MAP: tuple[tuple[str, str, str], ...] = (
    ("lt_100", "FPL_LT100", "<100% of FPL"),
    ("100_150", "FPL_100_150", ">=100% to <=150% of FPL"),
    ("150_200", "FPL_150_200", ">150% to <=200% of FPL"),
    ("200_250", "FPL_200_250", ">200% to <=250% of FPL"),
    ("250_300", "FPL_250_300", ">250% to <=300% of FPL"),
    ("300_400", "FPL_300_400", ">300% to <=400% of FPL"),
    ("400_500", "FPL_400_500", ">400% to <=500% of FPL"),
    ("gt_500", "FPL_GT500", ">500% of FPL"),
)

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "packages/microcosm-build/src/microcosm/build/us_runtime/data"
    / "cms_aca_oep_2024_fpl_bands.json"
)


def _parse_int(value: object, *, label: str) -> int:
    text = str(value).replace(",", "").strip()
    if not text.isdigit():
        raise ValueError(f"Expected non-negative integer for {label}; got {value!r}.")
    return int(text)


def _parse_dollar(value: object, *, label: str) -> float:
    text = str(value).replace("$", "").replace(",", "").strip()
    parsed = float(text)
    if parsed < 0:
        raise ValueError(
            f"Expected non-negative dollar amount for {label}; got {value!r}."
        )
    return parsed


def build_cms_aca_oep_2024_fpl_bands_payload(zip_path: Path) -> dict[str, object]:
    raw_bytes = zip_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != CMS_OEP_2024_ZIP_SHA256:
        raise ValueError(
            f"CMS 2024 OEP ZIP SHA-256 mismatch: expected {CMS_OEP_2024_ZIP_SHA256}, "
            f"got {actual_sha256}."
        )
    if len(raw_bytes) != CMS_OEP_2024_ZIP_SIZE_BYTES:
        raise ValueError(
            f"CMS 2024 OEP ZIP size mismatch: expected {CMS_OEP_2024_ZIP_SIZE_BYTES}, "
            f"got {len(raw_bytes)}."
        )

    with zipfile.ZipFile(zip_path) as archive:
        member_bytes = archive.read(CMS_OEP_2024_CSV_MEMBER)
        member_sha256 = hashlib.sha256(member_bytes).hexdigest()
        with archive.open(CMS_OEP_2024_CSV_MEMBER) as handle:
            df = pd.read_csv(handle)

    state_rows = df[df["State_Abrvtn"].astype(str).str.len() == 2].copy()
    if len(state_rows) != 51:
        raise ValueError(
            f"Expected 51 state/DC rows in {CMS_OEP_2024_CSV_MEMBER}; got {len(state_rows)}."
        )

    states: dict[str, dict[str, object]] = {}
    national_bands = {band_id: 0 for band_id, _, _ in FPL_COLUMN_MAP}
    national_other_fpl = 0
    national_qhp = 0
    national_aptc = 0
    national_csr = 0
    national_annualized_aptc = 0.0

    for _, row in state_rows.iterrows():
        postal = str(row["State_Abrvtn"]).strip().upper()
        if postal not in US_STATE_POSTAL_TO_NUMERIC_FIPS:
            raise ValueError(f"Unknown state postal code {postal!r}.")
        state_fips = f"{int(US_STATE_POSTAL_TO_NUMERIC_FIPS[postal]):02d}"
        qhp_consumers = _parse_int(row["Cnsmr"], label=f"{postal}.Cnsmr")
        aptc_consumers = _parse_int(row["APTC_Cnsmr"], label=f"{postal}.APTC_Cnsmr")
        csr_consumers = _parse_int(row["CSR_Cnsmr"], label=f"{postal}.CSR_Cnsmr")
        avg_monthly_aptc = _parse_dollar(
            row["APTC_Cnsmr_Avg_APTC"], label=f"{postal}.APTC_Cnsmr_Avg_APTC"
        )
        other_fpl = _parse_int(row["FPL_OTHR"], label=f"{postal}.FPL_OTHR")

        bands: dict[str, int] = {}
        for band_id, source_col, _ in FPL_COLUMN_MAP:
            count = _parse_int(row[source_col], label=f"{postal}.{source_col}")
            bands[band_id] = count
            national_bands[band_id] += count

        known_fpl_total = sum(bands.values())
        if known_fpl_total + other_fpl != qhp_consumers:
            raise ValueError(
                f"{postal} FPL bands ({known_fpl_total}) + FPL_OTHR ({other_fpl}) "
                f"!= Cnsmr ({qhp_consumers})."
            )
        annualized_aptc = round(aptc_consumers * avg_monthly_aptc * 12.0, 2)
        known_fpl_shares = {
            band_id: count / known_fpl_total for band_id, count in bands.items()
        }

        states[state_fips] = {
            "state_postal": postal,
            "platform": str(row["Pltfrm"]).strip(),
            "qhp_consumers": qhp_consumers,
            "aptc_consumers": aptc_consumers,
            "csr_consumers": csr_consumers,
            "average_monthly_aptc": avg_monthly_aptc,
            "annualized_aptc": annualized_aptc,
            "other_unknown_fpl_consumers": other_fpl,
            "known_fpl_consumers": known_fpl_total,
            "fpl_band_consumers": bands,
            "fpl_band_shares_of_known_fpl": known_fpl_shares,
        }
        national_other_fpl += other_fpl
        national_qhp += qhp_consumers
        national_aptc += aptc_consumers
        national_csr += csr_consumers
        national_annualized_aptc += annualized_aptc

    national_known = sum(national_bands.values())
    if national_known + national_other_fpl != national_qhp:
        raise ValueError("National FPL band total + FPL_OTHR != national Cnsmr.")

    return {
        "schema_version": 1,
        "country": "us",
        "issues": ["microcosm#168", "microcosm#232"],
        "source": {
            "agency": "Centers for Medicare & Medicaid Services (CMS)",
            "table": "2024 OEP State-Level Public Use File",
            "source_page": CMS_OEP_2024_SOURCE_PAGE,
            "source_url": CMS_OEP_2024_SOURCE_URL,
            "archive_filename": "2024-oep-state-level-public-use-file.zip",
            "archive_sha256": CMS_OEP_2024_ZIP_SHA256,
            "archive_size_bytes": CMS_OEP_2024_ZIP_SIZE_BYTES,
            "member_name": CMS_OEP_2024_CSV_MEMBER,
            "member_sha256": member_sha256,
        },
        "caveats": [
            "CMS publishes state-level FPL-band counts across all Marketplace QHP plan selections (Cnsmr: 21,446,150 nationally, of whom 19,743,689 or 92.06% receive APTC). Known-FPL shares exclude FPL_OTHR (other/unknown FPL: 856,213 or 3.99% nationally).",
            "Annualized APTC is computed as APTC_Cnsmr * APTC_Cnsmr_Avg_APTC * 12 (plan-selection snapshot annualized, not effectuated monthly average; CMS full-year 2024 effectuated enrollment averages 19.53M * $527.64 * 12 = $123.7B).",
        ],
        "band_definitions": [
            {
                "band_id": band_id,
                "source_column": source_col,
                "cms_label": cms_label,
            }
            for band_id, source_col, cms_label in FPL_COLUMN_MAP
        ],
        "national": {
            "qhp_consumers": national_qhp,
            "aptc_consumers": national_aptc,
            "csr_consumers": national_csr,
            "annualized_aptc": round(national_annualized_aptc, 2),
            "other_unknown_fpl_consumers": national_other_fpl,
            "known_fpl_consumers": national_known,
            "fpl_band_consumers": national_bands,
            "fpl_band_shares_of_known_fpl": {
                band_id: count / national_known
                for band_id, count in national_bands.items()
            },
        },
        "states": dict(sorted(states.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip-path",
        type=Path,
        required=True,
        help="Path to 2024-oep-state-level-public-use-file.zip",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path",
    )
    args = parser.parse_args()
    payload = build_cms_aca_oep_2024_fpl_bands_payload(args.zip_path)
    rendered = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Wrote {args.output} ({len(rendered)} bytes, sha256={digest})")


if __name__ == "__main__":
    main()
