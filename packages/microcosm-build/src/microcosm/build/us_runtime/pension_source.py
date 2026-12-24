"""Measured CPS ASEC pension source amounts for the public/private pension split.

The frozen ``census_cps_*.h5`` inputs carry ``PNSN_VAL``, ``ANN_VAL``,
``PEN_SC1``, and ``PEN_SC2``, but not the per-source dollar amounts
``PEN_VAL1`` and ``PEN_VAL2`` needed when a person reports both a public and
a private pension or a federal and another public pension.

Per the official Census ASEC dictionary (``cpsmar24.pdf``), ``PEN_SC1`` and
``PEN_SC2`` encode:

- ``0``: not in universe
- ``1``: company or union (company)
- ``2``: union
- ``3``: federal government
- ``4``: state government
- ``5``: local government
- ``6``: U.S. military
- ``7``: U.S. Railroad Retirement
- ``8``: other

Codes ``3``–``7`` identify public/government-sector pensions (56.9% of
weighted ``PNSN_VAL`` in income year 2022, 58.9% in 2023, 58.6% in 2024, and
58.6% in 2025). Codes ``1``, ``2``, and ``8`` — together with ``ANN_VAL``
(annuities) — identify private pensions.

This module restores ``PEN_VAL1`` and ``PEN_VAL2`` from the official,
immutable Census ASEC public-use archives already pinned in
:mod:`.education_assistance_source` via an exact per-income-year ``PERIDNUM``
join with redundant identity and ``PEN_VAL1 + PEN_VAL2 == PNSN_VAL`` checks;
it never predicts a source value.
"""

from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.education_assistance_source import (
    ASEC_DEFAULT_POOL_INCOME_YEARS,
    ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
    AsecEducationArchive,
    fetch_asec_education_assistance_source,
)

__all__ = [
    "ASEC_PENSION_AUDIT_PINS",
    "ASEC_PENSION_CODE_COLUMNS",
    "ASEC_PENSION_INCOME_YEARS",
    "ASEC_PENSION_PRIVATE_CODES",
    "ASEC_PENSION_PUBLIC_CODES",
    "ASEC_PENSION_SOURCE_COLUMNS",
    "ASEC_PENSION_VALID_CODES",
    "AsecPensionAudit",
    "asec_federal_pension_from_public",
    "fill_asec_pension_source",
    "load_asec_pension_sources",
    "split_asec_pensions_public_private",
    "validate_federal_pension",
]

_AUDIT_WEIGHT_COLUMN = "A_FNLWGT"
_SC1 = "PEN_SC1"
_SC2 = "PEN_SC2"
_VAL1 = "PEN_VAL1"
_VAL2 = "PEN_VAL2"
_TOTAL = "PNSN_VAL"
_ANNUITY = "ANN_VAL"

ASEC_PENSION_CODE_COLUMNS = (_SC1, _SC2)

#: Official ASEC ``PEN_SC1`` / ``PEN_SC2`` codes (0 = NIU, 1..8 = source).
ASEC_PENSION_VALID_CODES = frozenset(range(9))

#: Government / public-sector pension source codes:
#: 3 federal, 4 state, 5 local, 6 US military, 7 US Railroad Retirement.
ASEC_PENSION_PUBLIC_CODES = frozenset({3, 4, 5, 6, 7})

#: Private / non-government pension source codes: 1 company, 2 union, 8 other.
ASEC_PENSION_PRIVATE_CODES = frozenset({1, 2, 8})

ASEC_PENSION_SOURCE_COLUMNS: tuple[str, ...] = (
    "PH_SEQ",
    "P_SEQ",
    "A_LINENO",
    "PERIDNUM",
    _TOTAL,
    *ASEC_PENSION_CODE_COLUMNS,
    _VAL1,
    _VAL2,
)


@dataclass(frozen=True)
class AsecPensionAudit:
    """Exact measured pension-source composition of one pinned person archive."""

    income_year: int
    rows: int
    pnsn_positive_rows: int
    val2_positive_rows: int
    public_positive_rows: int
    private_positive_rows: int
    sum_val1: int
    sum_val2: int


#: One exact integer audit pin per pinned income year, measured directly from
#: the archives pinned in :data:`ASEC_EDUCATION_ASSISTANCE_ARCHIVES`.
ASEC_PENSION_AUDIT_PINS: dict[int, AsecPensionAudit] = {
    audit.income_year: audit
    for audit in (
        AsecPensionAudit(
            income_year=2022,
            rows=146_133,
            pnsn_positive_rows=7_536,
            val2_positive_rows=205,
            public_positive_rows=3_442,
            private_positive_rows=4_199,
            sum_val1=183_529_766,
            sum_val2=4_066_724,
        ),
        AsecPensionAudit(
            income_year=2023,
            rows=144_265,
            pnsn_positive_rows=7_637,
            val2_positive_rows=251,
            public_positive_rows=3_511,
            private_positive_rows=4_253,
            sum_val1=192_763_756,
            sum_val2=5_230_646,
        ),
        AsecPensionAudit(
            income_year=2024,
            rows=142_125,
            pnsn_positive_rows=7_403,
            val2_positive_rows=244,
            public_positive_rows=3_388,
            private_positive_rows=4_123,
            sum_val1=192_974_258,
            sum_val2=4_809_470,
        ),
        AsecPensionAudit(
            income_year=2025,
            rows=134_729,
            pnsn_positive_rows=7_407,
            val2_positive_rows=255,
            public_positive_rows=3_472,
            private_positive_rows=4_070,
            sum_val1=197_147_491,
            sum_val2=5_529_619,
        ),
    )
}

ASEC_PENSION_INCOME_YEARS: tuple[int, ...] = tuple(sorted(ASEC_PENSION_AUDIT_PINS))


def _fixed_width_peridnum(values: pd.Series, *, label: str) -> pd.Series:
    if values.isna().any():
        rows = values.index[values.isna()].tolist()[:5]
        raise ValueError(f"{label} PERIDNUM is missing at row(s): {rows}.")
    decoded = values.map(
        lambda value: (
            value.decode()
            if isinstance(value, (bytes, bytearray, np.bytes_))
            else value
        )
    ).astype(str)
    valid = decoded.str.fullmatch(r"[0-9]{22}", na=False)
    if not valid.all():
        rows = decoded.index[~valid].tolist()[:5]
        raise ValueError(
            f"{label} PERIDNUM must be an exact 22-digit string at row(s): {rows}."
        )
    return decoded


def _sha256_stream(stream: BinaryIO, *, chunk_size: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(chunk_size), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _verify_file(
    path: Path,
    *,
    label: str,
    expected_size_bytes: int,
    expected_sha256: str,
    chunk_size: int,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size != expected_size_bytes:
        raise ValueError(
            f"{label} size mismatch at {path}: expected {expected_size_bytes} "
            f"bytes, got {size}."
        )
    with path.open("rb") as handle:
        sha256, _ = _sha256_stream(handle, chunk_size=chunk_size)
    if sha256 != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch at {path}: expected {expected_sha256}, "
            f"got {sha256}."
        )


def _load_one_source(
    path: Path,
    pins: AsecEducationArchive,
    *,
    chunk_size: int = 1 << 20,
) -> pd.DataFrame:
    usecols = [*ASEC_PENSION_SOURCE_COLUMNS, _AUDIT_WEIGHT_COLUMN]
    if zipfile.is_zipfile(path):
        _verify_file(
            path,
            label=f"ASEC {pins.survey_year} archive",
            expected_size_bytes=pins.zip_size_bytes,
            expected_sha256=pins.zip_sha256,
            chunk_size=chunk_size,
        )
        with zipfile.ZipFile(path) as archive:
            try:
                info = archive.getinfo(pins.member)
            except KeyError as exc:
                raise ValueError(
                    f"ASEC {pins.survey_year} archive at {path} does not contain "
                    f"{pins.member!r}."
                ) from exc
            if info.file_size != pins.member_size_bytes:
                raise ValueError(
                    f"ASEC {pins.survey_year} member {pins.member!r} size mismatch: "
                    f"expected {pins.member_size_bytes} bytes, got {info.file_size}."
                )
            crc = f"{info.CRC:08x}"
            if crc != pins.member_crc32:
                raise ValueError(
                    f"ASEC {pins.survey_year} member {pins.member!r} CRC32 mismatch: "
                    f"expected {pins.member_crc32}, got {crc}."
                )
            with archive.open(info, "r") as stream:
                sha256, _ = _sha256_stream(stream, chunk_size=chunk_size)
            if sha256 != pins.member_sha256:
                raise ValueError(
                    f"ASEC {pins.survey_year} member {pins.member!r} SHA-256 "
                    f"mismatch: expected {pins.member_sha256}, got {sha256}."
                )
            with archive.open(info, "r") as stream:
                return pd.read_csv(
                    stream,
                    usecols=usecols,
                    dtype={"PERIDNUM": "string"},
                    low_memory=False,
                )
    _verify_file(
        path,
        label=f"ASEC {pins.survey_year} person member",
        expected_size_bytes=pins.member_size_bytes,
        expected_sha256=pins.member_sha256,
        chunk_size=chunk_size,
    )
    return pd.read_csv(
        path, usecols=usecols, dtype={"PERIDNUM": "string"}, low_memory=False
    )


def load_asec_pension_sources(
    paths: Mapping[int, str | Path] | None = None,
    *,
    income_years: tuple[int, ...] = ASEC_DEFAULT_POOL_INCOME_YEARS,
) -> pd.DataFrame:
    """Load and audit-verify the pooled pension-source sidecar.

    ``paths`` maps INCOME years (the ``--asec-h5`` vocabulary) to local
    copies of the pinned survey archives (zip or extracted member); any
    income year without a path is fetched from the official Census archive
    and verified against the shared education-sidecar pins. Every loaded
    year must reproduce its exact pinned pension composition and satisfy
    ``PEN_VAL1 + PEN_VAL2 == PNSN_VAL`` on every row.
    """

    unknown = sorted(set(paths or ()) - set(ASEC_PENSION_AUDIT_PINS))
    if unknown:
        raise ValueError(
            f"No pinned ASEC pension-source audit covers income year(s) "
            f"{unknown}; pinned income years: {list(ASEC_PENSION_INCOME_YEARS)}."
        )
    if not income_years:
        empty = pd.DataFrame(columns=["source_year", *ASEC_PENSION_SOURCE_COLUMNS])
        empty.attrs["source_audit"] = {}
        return empty

    parts: list[pd.DataFrame] = []
    audits: dict[int, dict[str, object]] = {}
    public_codes = sorted(ASEC_PENSION_PUBLIC_CODES)
    valid_codes = sorted(ASEC_PENSION_VALID_CODES)

    for income_year in income_years:
        audit_pins = ASEC_PENSION_AUDIT_PINS.get(income_year)
        archive_pins = ASEC_EDUCATION_ASSISTANCE_ARCHIVES.get(income_year)
        if audit_pins is None or archive_pins is None:
            raise ValueError(
                f"No pinned ASEC pension source covers income year {income_year}."
            )
        provided = None if paths is None else paths.get(income_year)
        path = (
            Path(provided).expanduser()
            if provided is not None
            else fetch_asec_education_assistance_source(income_year)
        )
        raw = _load_one_source(path, archive_pins)
        missing = sorted(
            {*ASEC_PENSION_SOURCE_COLUMNS, _AUDIT_WEIGHT_COLUMN} - set(raw.columns)
        )
        if missing:
            raise ValueError(
                f"ASEC {archive_pins.survey_year} pension source missing "
                f"column(s): {missing}."
            )
        if len(raw) != audit_pins.rows:
            raise ValueError(
                f"ASEC {archive_pins.survey_year} pension source row count "
                f"mismatch: expected {audit_pins.rows}, got {len(raw)}."
            )
        raw["PERIDNUM"] = _fixed_width_peridnum(
            raw["PERIDNUM"], label=f"ASEC {archive_pins.survey_year} source"
        )
        if raw["PERIDNUM"].duplicated(keep=False).any():
            raise ValueError(
                f"ASEC {archive_pins.survey_year} pension source PERIDNUM "
                "must be unique."
            )

        sc1 = pd.to_numeric(raw[_SC1], errors="coerce").to_numpy(dtype=np.float64)
        sc2 = pd.to_numeric(raw[_SC2], errors="coerce").to_numpy(dtype=np.float64)
        for col_name, arr in ((_SC1, sc1), (_SC2, sc2)):
            valid = np.isfinite(arr) & np.isin(arr, valid_codes)
            if not valid.all():
                rows = np.flatnonzero(~valid)[:5].tolist()
                raise ValueError(
                    f"ASEC {archive_pins.survey_year} {col_name} must be one of "
                    f"{valid_codes} at row(s): {rows}."
                )

        val1 = pd.to_numeric(raw[_VAL1], errors="coerce").to_numpy(dtype=np.float64)
        val2 = pd.to_numeric(raw[_VAL2], errors="coerce").to_numpy(dtype=np.float64)
        total = pd.to_numeric(raw[_TOTAL], errors="coerce").to_numpy(dtype=np.float64)
        for col_name, arr in ((_VAL1, val1), (_VAL2, val2), (_TOTAL, total)):
            valid = np.isfinite(arr) & (arr >= 0.0)
            if not valid.all():
                rows = np.flatnonzero(~valid)[:5].tolist()
                raise ValueError(
                    f"ASEC {archive_pins.survey_year} {col_name} must be finite "
                    f"and nonnegative at row(s): {rows}."
                )
        if not np.all(val1 + val2 == total):
            rows = np.flatnonzero(val1 + val2 != total)[:5].tolist()
            raise ValueError(
                f"ASEC {archive_pins.survey_year} PEN_VAL1 + PEN_VAL2 != PNSN_VAL "
                f"at row(s): {rows}."
            )

        is_pub1 = np.isin(sc1, public_codes)
        is_pub2 = np.isin(sc2, public_codes)
        pub_val = np.where(is_pub1, val1, 0.0) + np.where(is_pub2, val2, 0.0)
        priv_val = np.where(~is_pub1, val1, 0.0) + np.where(~is_pub2, val2, 0.0)
        audit = {
            "rows": int(len(raw)),
            "pnsn_positive_rows": int(np.count_nonzero(total > 0.0)),
            "val2_positive_rows": int(np.count_nonzero(val2 > 0.0)),
            "public_positive_rows": int(np.count_nonzero(pub_val > 0.0)),
            "private_positive_rows": int(np.count_nonzero(priv_val > 0.0)),
            "sum_val1": int(np.rint(val1.sum())),
            "sum_val2": int(np.rint(val2.sum())),
        }
        expected_fields = (
            ("pnsn_positive_rows", audit_pins.pnsn_positive_rows),
            ("val2_positive_rows", audit_pins.val2_positive_rows),
            ("public_positive_rows", audit_pins.public_positive_rows),
            ("private_positive_rows", audit_pins.private_positive_rows),
            ("sum_val1", audit_pins.sum_val1),
            ("sum_val2", audit_pins.sum_val2),
        )
        for field_name, expected_val in expected_fields:
            if audit[field_name] != expected_val:
                raise ValueError(
                    f"ASEC {archive_pins.survey_year} pension-source audit "
                    f"drifted on {field_name}: expected {expected_val}, "
                    f"got {audit[field_name]}."
                )
        audits[income_year] = audit
        part = raw.loc[:, list(ASEC_PENSION_SOURCE_COLUMNS)].copy()
        part[_SC1] = pd.to_numeric(part[_SC1], errors="raise").astype("int64")
        part[_SC2] = pd.to_numeric(part[_SC2], errors="raise").astype("int64")
        part[_VAL1] = pd.to_numeric(part[_VAL1], errors="raise").astype("float64")
        part[_VAL2] = pd.to_numeric(part[_VAL2], errors="raise").astype("float64")
        part[_TOTAL] = pd.to_numeric(part[_TOTAL], errors="raise").astype("float64")
        part.insert(0, "source_year", np.int64(income_year))
        parts.append(part)

    result = pd.concat(parts, ignore_index=True)
    result.attrs["source_audit"] = audits
    return result


def fill_asec_pension_source(
    person: pd.DataFrame,
    source: pd.DataFrame,
) -> pd.DataFrame:
    """Fill ``PEN_VAL1`` and ``PEN_VAL2`` for every pooled person via exact identity.

    Mirrors :func:`fill_asec_public_assistance_type_source`: an exact
    per-income-year ``PERIDNUM`` join with redundant household/line/pension
    identity checks. Never overwrites preexisting measured ``PEN_VAL1`` or
    ``PEN_VAL2`` values.
    """

    required_person = ("source_year", "PERIDNUM")
    missing_person = [column for column in required_person if column not in person]
    if missing_person:
        raise ValueError(
            f"ASEC pension-source repair requires person column(s): {missing_person}."
        )
    required_source = ("source_year", *ASEC_PENSION_SOURCE_COLUMNS)
    missing_source = [column for column in required_source if column not in source]
    if missing_source:
        raise ValueError(
            f"ASEC pension-source sidecar missing column(s): {missing_source}."
        )

    result = person.copy(deep=True)
    person_years = pd.to_numeric(result["source_year"], errors="coerce")
    if person_years.isna().any() or (person_years != np.floor(person_years)).any():
        raise ValueError("ASEC pension-source person source_year is invalid.")
    needed_years = sorted(int(year) for year in person_years.unique())
    covered = set(
        pd.to_numeric(source["source_year"], errors="coerce").astype(int).unique()
    )
    uncovered = [year for year in needed_years if year not in covered]
    if uncovered:
        raise ValueError(
            "ASEC pension-source sidecar does not cover pooled income "
            f"year(s): {uncovered}."
        )

    for col in (_VAL1, _VAL2):
        if col in result.columns:
            existing = pd.to_numeric(result[col], errors="coerce")
            if existing.notna().any():
                raise ValueError(
                    f"ASEC pension-source fill found a preexisting {col} "
                    "column with values; refusing to overwrite measured data."
                )

    donor = source.copy(deep=True)
    donor["PERIDNUM"] = _fixed_width_peridnum(
        donor["PERIDNUM"], label="ASEC pension-source sidecar"
    )
    filled_val1 = np.zeros(len(result), dtype=np.float64)
    filled_val2 = np.zeros(len(result), dtype=np.float64)
    filled_sc1 = np.zeros(len(result), dtype=np.int64)
    filled_sc2 = np.zeros(len(result), dtype=np.int64)

    for year in needed_years:
        year_mask = person_years.eq(year).to_numpy()
        year_donor = donor.loc[
            pd.to_numeric(donor["source_year"], errors="coerce").eq(year)
        ].set_index("PERIDNUM")
        keys = _fixed_width_peridnum(
            result.loc[year_mask, "PERIDNUM"],
            label="ASEC pension-source frame",
        )
        missing_keys = keys[~keys.isin(year_donor.index)].drop_duplicates()
        if not missing_keys.empty:
            raise ValueError(
                "ASEC pension-source sidecar does not cover frame PERIDNUM "
                f"key(s) for income year {year}: {missing_keys.tolist()[:5]}."
            )
        aligned = year_donor.reindex(keys.to_numpy())
        aligned.index = result.index[year_mask]
        s1 = _validated_pension_codes(aligned, _SC1)
        s2 = _validated_pension_codes(aligned, _SC2)
        validated_sidecar_codes = {_SC1: s1, _SC2: s2}
        identity_pairs = [
            (
                "PH_SEQ",
                "source_household_id" if "source_household_id" in result else "PH_SEQ",
            ),
            ("P_SEQ", "P_SEQ"),
            ("A_LINENO", "A_LINENO"),
            (_TOTAL, _TOTAL),
            (_SC1, _SC1),
            (_SC2, _SC2),
        ]
        for donor_column, frame_column in identity_pairs:
            if frame_column not in result:
                continue
            if donor_column in validated_sidecar_codes:
                observed = _validated_pension_codes(
                    result.loc[year_mask], frame_column
                )
                expected = validated_sidecar_codes[donor_column]
                mismatch = observed != expected
            else:
                observed = pd.to_numeric(
                    result.loc[year_mask, frame_column], errors="coerce"
                ).to_numpy(dtype=np.float64)
                expected = pd.to_numeric(
                    aligned[donor_column], errors="coerce"
                ).to_numpy(dtype=np.float64)
                mismatch = (
                    ~np.isfinite(observed)
                    | ~np.isfinite(expected)
                    | (observed != expected)
                )
            if mismatch.any():
                rows = result.index[year_mask].to_numpy()[mismatch][:5].tolist()
                raise ValueError(
                    "ASEC pension-source redundant identity mismatch for "
                    f"{frame_column} against sidecar {donor_column} in income "
                    f"year {year} at row(s): {rows}."
                )
        v1 = pd.to_numeric(aligned[_VAL1], errors="coerce").to_numpy(dtype=np.float64)
        v2 = pd.to_numeric(aligned[_VAL2], errors="coerce").to_numpy(dtype=np.float64)
        if not (
            np.isfinite(v1).all()
            and (v1 >= 0.0).all()
            and np.isfinite(v2).all()
            and (v2 >= 0.0).all()
        ):
            raise ValueError(
                f"ASEC pension-source sidecar has invalid values for income year {year}."
            )
        filled_val1[year_mask] = v1
        filled_val2[year_mask] = v2
        filled_sc1[year_mask] = s1
        filled_sc2[year_mask] = s2

    result[_VAL1] = filled_val1
    result[_VAL2] = filled_val2
    if _SC1 not in result.columns:
        result[_SC1] = filled_sc1
    if _SC2 not in result.columns:
        result[_SC2] = filled_sc2
    result.attrs["pension_source_audit"] = source.attrs.get("source_audit", {})
    return result


def _numeric(person: pd.DataFrame, column: str) -> np.ndarray:
    if column not in person.columns:
        return np.zeros(len(person), dtype=np.float64)
    return (
        pd.to_numeric(person[column], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _integer(person: pd.DataFrame, column: str) -> np.ndarray:
    if column not in person.columns:
        return np.zeros(len(person), dtype=np.int64)
    return (
        pd.to_numeric(person[column], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.int64)
    )


def _validated_pension_codes(
    person: pd.DataFrame, column: str, *, missing_as_zero: bool = False
) -> np.ndarray:
    if column not in person.columns:
        return np.zeros(len(person), dtype=np.int64)
    series = person[column]
    if np.iscomplexobj(series.to_numpy()) or any(
        isinstance(value, (bool, np.bool_, complex, np.complexfloating))
        for value in series
    ):
        raise ValueError(
            f"ASEC pension split found non-integer {column} value(s); "
            "expected integers in {0, ..., 8}."
        )
    if missing_as_zero and series.isna().any():
        # A complete checkpoint can have code-free rows. Preserve malformed
        # non-null codes for the same validation as a raw ASEC record.
        series = series.astype(object).where(series.notna(), 0)
    raw = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(raw) & np.isin(raw, sorted(ASEC_PENSION_VALID_CODES))
    if not valid.all():
        bad = np.flatnonzero(~valid)[:5].tolist()
        raise ValueError(
            f"ASEC pension split found invalid {column} value(s) at row(s): {bad}; "
            "expected integers in {0, ..., 8}."
        )
    return raw.astype(np.int64)


def validate_federal_pension(
    public: np.ndarray, federal: np.ndarray, *, allow_absent_pairs: bool = False
) -> None:
    """Refuse inconsistent pension pairs at producer boundaries."""
    valid = (
        np.isfinite(public)
        & np.isfinite(federal)
        & (federal >= 0)
        & (federal <= public)
    )
    if allow_absent_pairs:
        # Keep donor positions intact for the error below.
        valid |= np.isnan(public) & np.isnan(federal)
    if not valid.all():
        rows = np.flatnonzero(~valid)[:5].tolist()
        raise ValueError(
            "Expected finite 0 <= taxable_federal_pension_income <= "
            f"taxable_public_pension_income at row(s): {rows}."
        )


def _mixed_federal_public(sc1: np.ndarray, sc2: np.ndarray) -> np.ndarray:
    public_codes = sorted(ASEC_PENSION_PUBLIC_CODES)
    return (
        np.isin(sc1, public_codes)
        & np.isin(sc2, public_codes)
        & ((sc1 == 3) != (sc2 == 3))
    )


def _pension_slot_amounts(
    person: pd.DataFrame,
    total: np.ndarray,
    *,
    mixed_public: np.ndarray | bool,
) -> tuple[np.ndarray, np.ndarray]:
    val1 = pd.to_numeric(person[_VAL1], errors="coerce")
    val2 = pd.to_numeric(person[_VAL2], errors="coerce")
    if np.any(mixed_public):
        missing = (val1.isna() | val2.isna()).to_numpy()
        positive = (total > 0) | ((val1 > 0) | (val2 > 0)).to_numpy(
            dtype=bool, na_value=False
        )
        if (mixed_public & positive & missing).any():
            raise ValueError(
                "ASEC pension split requires PEN_VAL1/PEN_VAL2 for mixed federal pensions."
            )
    return (
        val1.fillna(0.0).to_numpy(dtype=np.float64),
        val2.fillna(0.0).to_numpy(dtype=np.float64),
    )


def asec_federal_pension_from_public(
    person: pd.DataFrame,
    *,
    taxable_fraction: float,
    pension_source: pd.DataFrame | None = None,
) -> np.ndarray:
    """Recover the federal subset of an already split taxable public pension."""
    public = person["taxable_public_pension_income"].to_numpy(dtype=np.float64)
    sc1 = _validated_pension_codes(person, _SC1, missing_as_zero=True)
    sc2 = _validated_pension_codes(person, _SC2, missing_as_zero=True)
    federal = np.where((sc1 == 3) | (sc2 == 3), public, 0.0)
    mixed = _mixed_federal_public(sc1, sc2)
    if not mixed.any():
        return federal

    # Only a second public source can make the federal share ambiguous.
    # A checkpoint can retain its leaves and codes without the raw total.
    rows = person.loc[mixed]
    slots = rows.reindex(columns=[_VAL1, _VAL2])
    needs_source = slots.isna().all(axis=1).to_numpy() & (public[mixed] > 0)
    if needs_source.any():
        if pension_source is None or pension_source.empty:
            raise ValueError(
                "ASEC pension split requires PEN_VAL1/PEN_VAL2 or pension_source "
                "for mixed federal and other public pensions."
            )
        filled = fill_asec_pension_source(rows.loc[needs_source], pension_source)
        slots = slots.astype(object)
        slots.loc[needs_source] = filled[[_VAL1, _VAL2]].to_numpy()
    val1, val2 = _pension_slot_amounts(slots, public[mixed], mixed_public=True)
    federal[mixed] = np.where(sc1[mixed] == 3, val1, val2) * taxable_fraction
    return federal


def split_asec_pensions_public_private(
    person: pd.DataFrame,
    *,
    pension_source: pd.DataFrame | None = None,
    include_federal: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split CPS ``PNSN_VAL + ANN_VAL`` into ``(private_pensions, public_pensions)``.

    With ``include_federal``, also return code 3 dollars as a subset of public
    pensions. Only this finer split needs slot amounts for two public sources.

    Annuities (``ANN_VAL``) always belong to private pensions. ``PNSN_VAL`` is
    split by ``PEN_SC1`` / ``PEN_SC2``:

    - Codes ``3``–``7`` (federal, state, local, military, Railroad Retirement)
      go to ``public_pensions``.
    - Codes ``1``, ``2``, ``8`` (company, union, other) go to ``private_pensions``.

    When ``PEN_VAL1`` and ``PEN_VAL2`` are present on ``person`` (or joined
    transiently from ``pension_source``), each slot's exact dollar amount is
    assigned to its bucket. When ``PEN_VAL1`` / ``PEN_VAL2`` are absent:

    - Rows with positive ``PNSN_VAL`` and unambiguous source polarity (a single
      source or two sources in the same bucket) assign 100% of ``PNSN_VAL`` to
      that bucket.
    - Rows with positive ``PNSN_VAL`` and mixed public + private sources raise
      ``ValueError`` rather than guessing the dollar split (fail-closed per
      ``PolicyEngine/microcosm#1068``).
    - Minimal synthetic frames lacking both ``PEN_SC1`` and ``PEN_SC2`` (and
      ``pension_source``) route ``PNSN_VAL + ANN_VAL`` to private pensions.
    """

    pnsn = _numeric(person, _TOTAL)
    ann = _numeric(person, _ANNUITY)
    public_codes = sorted(ASEC_PENSION_PUBLIC_CODES)

    has_vals = _VAL1 in person.columns and _VAL2 in person.columns
    has_both_codes = all(code in person for code in ASEC_PENSION_CODE_COLUMNS)
    has_any_codes = any(code in person for code in ASEC_PENSION_CODE_COLUMNS)

    if has_vals:
        if not has_both_codes:
            raise ValueError(
                "ASEC pension split found PEN_VAL1/PEN_VAL2 without both "
                "PEN_SC1 and PEN_SC2."
            )
        source_frame = person
    elif (
        pension_source is not None
        and not pension_source.empty
        and (pnsn > 0.0).any()
    ):
        source_frame = fill_asec_pension_source(person, pension_source)
        has_vals = True
    else:
        source_frame = person

    if has_vals:
        sc1 = _validated_pension_codes(source_frame, _SC1)
        sc2 = _validated_pension_codes(source_frame, _SC2)
        val1, val2 = _pension_slot_amounts(
            source_frame,
            pnsn,
            mixed_public=include_federal and _mixed_federal_public(sc1, sc2),
        )
        if _TOTAL in source_frame.columns and not np.allclose(
            val1 + val2,
            pnsn,
            rtol=0.0,
            atol=1e-6,
        ):
            mismatch = np.flatnonzero(
                ~np.isclose(val1 + val2, pnsn, rtol=0.0, atol=1e-6)
            )[:5].tolist()
            raise ValueError(
                "ASEC PEN_VAL1 + PEN_VAL2 must equal PNSN_VAL; mismatch at "
                f"row(s): {mismatch}."
            )
        is_pub1 = np.isin(sc1, public_codes)
        is_pub2 = np.isin(sc2, public_codes)
        public_pensions = np.where(is_pub1, val1, 0.0) + np.where(is_pub2, val2, 0.0)
        private_pensions = (
            np.where(~is_pub1, val1, 0.0) + np.where(~is_pub2, val2, 0.0) + ann
        )
        if include_federal:
            federal = np.where(sc1 == 3, val1, 0.0) + np.where(sc2 == 3, val2, 0.0)
            return private_pensions, public_pensions, federal
        return private_pensions, public_pensions

    if not has_any_codes:
        public = np.zeros(len(person), dtype=np.float64)
        if include_federal:
            return pnsn + ann, public, public.copy()
        return pnsn + ann, public

    sc1 = _validated_pension_codes(person, _SC1)
    sc2 = _validated_pension_codes(person, _SC2)
    pos = pnsn > 0.0
    pub1 = np.isin(sc1, public_codes)
    pub2 = np.isin(sc2, public_codes)
    has_sc2 = sc2 != 0
    mixed = pos & has_sc2 & (pub1 != pub2)
    if mixed.any():
        rows = np.flatnonzero(mixed)[:5].tolist()
        raise ValueError(
            "ASEC pension split requires PEN_VAL1/PEN_VAL2 or pension_source "
            f"for {int(mixed.sum())} mixed public+private pension row(s) "
            f"(first rows: {rows}); refusing to guess the split (microcosm#1068)."
        )
    is_public = pos & (pub1 | (has_sc2 & pub2))
    public_pensions = np.where(is_public, pnsn, 0.0)
    private_pensions = np.where(is_public, 0.0, pnsn) + ann
    if include_federal:
        mixed_public = pos & pub1 & pub2 & ((sc1 == 3) != (sc2 == 3))
        if mixed_public.any():
            rows = np.flatnonzero(mixed_public)[:5].tolist()
            raise ValueError(
                "ASEC pension split requires PEN_VAL1/PEN_VAL2 or pension_source "
                f"for mixed federal and other public pensions (first rows: {rows})."
            )
        return (
            private_pensions,
            public_pensions,
            np.where((sc1 == 3) | (sc2 == 3), public_pensions, 0.0),
        )
    return private_pensions, public_pensions
