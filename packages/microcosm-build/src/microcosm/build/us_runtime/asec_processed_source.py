"""Build a processed CPS ASEC ``census_cps_YYYY.h5`` from a pinned Census archive.

The US base stage reads one processed CPS ASEC HDF5 file per pooled income
year; :mod:`.asec_sources` pins them. The pinned files were written by the
archived US data package's ``CensusCPS`` loader, which takes no changes. This
module is Microcosm's own builder for them. It reads the official Census
public-use archive for survey year ``income_year + 1``, verifies its bytes
against :data:`.education_assistance_source.ASEC_EDUCATION_ASSISTANCE_ARCHIVES`,
and writes the same five tables the loader wrote.

Semantics are those of loader commit ``40314a75`` (#824, "Construct CPS tax
units from household records") with the income-year 2025 patch (fork commit
``9f177ddd``). That revision rebuilds every table of the pinned
``census_cps_2024.h5`` exactly; ``experiments/us-asec-2025-source`` holds the
receipts, and ``experiments/us-asec-processed-source-builder`` holds this
module's own differential receipts against the pinned 2024 and 2025 files.

The five tables, written with pandas ``HDFStore`` in fixed format and in this
order:

``person``
    Every column of :data:`PERSON_COLUMNS`, :func:`spm_unit_columns_for_year`
    and :data:`TAX_UNIT_COLUMNS` that the Census person file carries, in the
    file's own column order, with missing values filled with 0. A column of
    :data:`OPTIONAL_PERSON_COLUMNS` that the file lacks is appended as zeros,
    in that tuple's order; any other missing column refuses the build.
    ``CENSUS_TAX_ID`` is appended with Census's own ``TAX_ID``, and ``TAX_ID``
    is replaced by the constructed tax unit. An identifier keeps its CSV text
    exactly, except that a field pandas reads as missing becomes 0, as in the
    loader: an empty field or one of pandas' default missing-value tokens
    (``NA``, ``NULL``, ``#N/A`` and the like).
``family``
    The Census family rows whose ``FH_SEQ * 10 + FFPOS`` matches some person's
    ``PH_SEQ * 10 + PF_SEQ``. All columns, missing values filled with 0. The
    key assumes one-digit family positions, so records on which it selects
    other rows than the families with a person, in either direction, are
    refused.
``household``
    The Census household rows whose ``H_SEQ`` matches some person's
    ``PH_SEQ``. All columns, missing values filled with 0.
``tax_unit``
    One row per constructed tax unit, ``TAX_ID`` ascending from 1.
``spm_unit``
    The first person row of each SPM unit, restricted to the SPM columns
    (``SPM_ID`` included) and indexed by ``SPM_ID`` ascending.

Tax units come from :func:`microunit.construct_tax_units` in its
``policyengine`` mode: the constructor :mod:`microcosm.frame.units` already
uses, and a refactor of the construction the loader called. The builder
accepts only input on which the two read every value alike: construction
columns that each appear once with a NumPy integer, ``float32`` or
``float64`` dtype in native byte order (``bool`` too outside the structure
columns), structure columns of integers within 2**53 - 1, other inputs
finite and present, and a unique index with no missing label
(:func:`audit_tax_unit_inputs`). There, with each household's rows
contiguous as in every Census file, the two assign the same units: the
pinned 2024 and 2025 files rebuild exactly and 20,000 synthetic households
agree. Where households interleave, the loader's construction attached unit
ids to the wrong rows and microunit does not. Within each household it forms
married spouse-present pairs and a unit for each other person 18 or older or
ever married, then assigns dependents to those units. The qualifying-relative gross income limit is the
IRS exemption amount for the income year. Records that break the
construction's preconditions are refused (:func:`audit_tax_unit_inputs`).

Two pandas behaviors changed between the loader's pandas 2.3 and Microcosm's
pandas 3, and the reader pins the loader's results:

* A digit-only column too wide for 64-bit integers (``PERIDNUM``, 22 digits;
  ``H_IDNUM``, 20) is kept as its CSV text. pandas 3 parses it into Python
  integers, which drops leading zeros; about 30% of ``PERIDNUM`` values start
  with ``0``.
* Text columns are stored as NumPy ``object`` arrays, as pandas 2 stored
  them, not in the pandas 3 string dtype, so each is stored as the pinned
  files store it: a pickled two-dimensional object block.

The writer takes only the builder's :class:`AsecProcessedTables` and refuses
any table the loader could not have written: a non-NumPy dtype, a missing
value, or an object column holding anything but ``str`` and ``int``.

HDF5 bytes are not deterministic, so a rebuild matches the pinned tables but
not the pinned SHA-256. :func:`compare_asec_processed_stores` compares two
stores table by table, as pandas frames and column by column in HDF5
storage, and refuses nodes outside the frames.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
import warnings
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.education_assistance_source import (
    ASEC_EDUCATION_ASSISTANCE_ARCHIVES,
    AsecEducationArchive,
    asec_education_cache_paths,
    fetch_asec_education_assistance_source,
)

__all__ = [
    "ASEC_PROCESSED_TABLE_KEYS",
    "OPTIONAL_PERSON_COLUMNS",
    "PERSON_COLUMNS",
    "SPM_BBSUBVAL_INCOME_YEARS",
    "SPM_UNIT_COLUMNS",
    "TAX_UNIT_COLUMNS",
    "TAX_UNIT_CONSTRUCTION_MODE",
    "TAX_UNIT_NUMERIC_COLUMNS",
    "TAX_UNIT_STRUCTURE_COLUMNS",
    "TEXT_IDENTIFIER_COLUMNS",
    "AsecProcessedTables",
    "asec_archive_members",
    "audit_tax_unit_inputs",
    "asec_processed_archive_pins",
    "build_asec_processed_source",
    "build_asec_processed_tables",
    "compare_asec_processed_stores",
    "construct_asec_tax_units",
    "dependent_gross_income_limit_for_year",
    "loader_family_rows",
    "names_one_file",
    "read_asec_processed_store",
    "refuse_overwriting_pinned_input",
    "refuse_unsafe_output",
    "resolve_asec_archive",
    "spm_unit_columns_for_year",
    "verify_asec_archive",
    "write_asec_processed_store",
]

#: HDF5 keys, in the order the loader wrote them.
ASEC_PROCESSED_TABLE_KEYS: tuple[str, ...] = (
    "person",
    "family",
    "household",
    "tax_unit",
    "spm_unit",
)

#: The constructor mode the 2024 and 2025 pins were built with: loader commit
#: 40314a75's construction (the 2025 file through the 9f177ddd patch, which
#: leaves the construction unchanged). The 2022 and 2023 pins keep Census's
#: own tax units.
TAX_UNIT_CONSTRUCTION_MODE = "policyengine"

#: Census publishes the SPM unit's broadband subsidy, ``SPM_BBSUBVAL``, only
#: for these income years. ASEC 2026 (income year 2025) dropped it, and the
#: builder omits it there rather than zero-filling it.
SPM_BBSUBVAL_INCOME_YEARS = range(2021, 2025)

#: Tax-model outputs Census attaches to each person record.
TAX_UNIT_COLUMNS: tuple[str, ...] = (
    "ACTC_CRD",
    "AGI",
    "CTC_CRD",
    "EIT_CRED",
    "FEDTAX_AC",
    "FEDTAX_BC",
    "MARG_TAX",
    "STATETAX_A",
    "STATETAX_B",
    "TAX_INC",
)

#: SPM unit columns, each carried on every member's person record.
SPM_UNIT_COLUMNS: tuple[str, ...] = tuple(
    "SPM_" + column
    for column in (
        "ACTC",
        "BBSUBVAL",
        "CAPHOUSESUB",
        "CAPWKCCXPNS",
        "CHILDCAREXPNS",
        "CHILDSUPPD",
        "EITC",
        "ENGVAL",
        "EQUIVSCALE",
        "FAMTYPE",
        "FEDTAX",
        "FEDTAXBC",
        "FICA",
        "GEOADJ",
        "HAGE",
        "HHISP",
        "HMARITALSTATUS",
        "HRACE",
        "MEDXPNS",
        "NUMADULTS",
        "NUMKIDS",
        "NUMPER",
        "POOR",
        "POVTHRESHOLD",
        "RESOURCES",
        "SCHLUNCH",
        "SNAPSUB",
        "STTAX",
        "TENMORTSTATUS",
        "TOTVAL",
        "WCOHABIT",
        "WEIGHT",
        "WFOSTER22",
        "WICVAL",
        "WKXPNS",
        "WNEWHEAD",
        "WNEWPARENT",
        "WUI_LT15",
        "ID",
    )
)

#: Person-file columns the processed file keeps. The loader's list named
#: ``PHIP_VAL`` twice; it is named once here, which selects the same columns.
#: Selection keeps the file's column order, so this tuple's order is only the
#: order refusals report in.
PERSON_COLUMNS: tuple[str, ...] = (
    "PH_SEQ",
    "PF_SEQ",
    "P_SEQ",
    "TAX_ID",
    "PECOHAB",
    "SPM_ID",
    "A_FNLWGT",
    "A_LINENO",
    "A_SPOUSE",
    "A_EXPRRP",
    "A_FAMREL",
    "A_FAMTYP",
    "A_AGE",
    "A_SEX",
    "A_ENRLW",
    "A_FTPT",
    "PEDISEYE",
    "NOW_COV",
    "NOW_DIR",
    "NOW_MRK",
    "NOW_MRKS",
    "NOW_MRKUN",
    "NOW_NONM",
    "NOW_PRIV",
    "NOW_PUB",
    "NOW_GRP",
    "NOW_CAID",
    "NOW_MCAID",
    "NOW_PCHIP",
    "NOW_OTHMT",
    "NOW_MCARE",
    "NOW_MIL",
    "NOW_CHAMPVA",
    "NOW_VACARE",
    "NOW_IHSFLG",
    "WSAL_VAL",
    "INT_VAL",
    "SEMP_VAL",
    "FRSE_VAL",
    "DIV_VAL",
    "RNT_VAL",
    "SS_VAL",
    "UC_VAL",
    "LKWEEKS",
    "ANN_VAL",
    "PNSN_VAL",
    "PTOTVAL",
    "OI_OFF",
    "OI_VAL",
    "CSP_VAL",
    "PAW_VAL",
    "SSI_VAL",
    "RETCB_VAL",
    "CAP_VAL",
    "WICYN",
    "VET_VAL",
    "WC_VAL",
    "DIS_VAL1",
    "DIS_VAL2",
    "CHSP_VAL",
    "PHIP_VAL",
    "MOOP",
    "PEDISDRS",
    "PEDISEAR",
    "PEDISOUT",
    "PEDISPHY",
    "PEDISREM",
    "PEPAR1",
    "PEPAR2",
    "DIS_SC1",
    "DIS_SC2",
    "DST_SC1",
    "DST_SC2",
    "DST_SC1_YNG",
    "DST_SC2_YNG",
    "DST_VAL1",
    "DST_VAL2",
    "DST_VAL1_YNG",
    "DST_VAL2_YNG",
    "PRDTRACE",
    "PRDTHSP",
    "A_MARITL",
    "PERIDNUM",
    "I_ERNVAL",
    "I_SEVAL",
    "A_HSCOL",
    "HRSWK",
    "WKSWORK",
    "POTC_VAL",
    "PMED_VAL",
    "PEMCPREM",
    "PRCITSHP",
    "POCCU2",
    "PEINUSYR",
    "MCARE",
    "PEN_SC1",
    "PEN_SC2",
    "RESNSS1",
    "RESNSS2",
    "IHSFLG",
    "CAID",
    "CHAMPVA",
    "PEIO1COW",
    "A_MJOCC",
    "SS_YN",
    "PEAFEVER",
    "SSI_YN",
    "RESNSSI1",
    "RESNSSI2",
    "PENATVTY",
    "PEIOOCC",
    "MIL",
    "A_HRS1",
)

#: Person columns an older person file may lack; each is then zero-filled.
#: The loader kept these in a ``set`` and appended the missing ones in set
#: iteration order, which varies with ``PYTHONHASHSEED``. This tuple fixes
#: the order to the loader's declaration order. The 2024 and 2025 files carry
#: every one, so their tables are unaffected.
OPTIONAL_PERSON_COLUMNS: tuple[str, ...] = (
    "NOW_COV",
    "NOW_DIR",
    "NOW_MRK",
    "NOW_MRKS",
    "NOW_MRKUN",
    "NOW_NONM",
    "NOW_PRIV",
    "NOW_PUB",
    "NOW_GRP",
    "NOW_CAID",
    "NOW_MCAID",
    "NOW_PCHIP",
    "NOW_OTHMT",
    "NOW_MCARE",
    "NOW_MIL",
    "NOW_CHAMPVA",
    "NOW_VACARE",
    "NOW_IHSFLG",
    "PTOTVAL",
)

#: Census record identifiers, published as digit strings (``PERIDNUM`` has 22
#: digits, ``H_IDNUM`` 20). They are always read as text. The loader relied
#: on pandas falling back to text because the values overflow 64-bit
#: integers; a file whose identifiers all fit would have been parsed as
#: integers, dropping leading zeros.
TEXT_IDENTIFIER_COLUMNS: tuple[str, ...] = ("PERIDNUM", "H_IDNUM")

_CENSUS_TAX_ID = "CENSUS_TAX_ID"
_CHUNK_SIZE = 8 * 1024 * 1024


def spm_unit_columns_for_year(income_year: int) -> tuple[str, ...]:
    """Return the SPM unit columns the Census person file carries that year."""

    if int(income_year) in SPM_BBSUBVAL_INCOME_YEARS:
        return SPM_UNIT_COLUMNS
    return tuple(column for column in SPM_UNIT_COLUMNS if column != "SPM_BBSUBVAL")


def asec_archive_members(survey_year: int) -> dict[str, str]:
    """Return the person, family and household CSV member names in a survey archive."""

    code = f"{int(survey_year) % 100:02d}"
    return {
        "person": f"pppub{code}.csv",
        "family": f"ffpub{code}.csv",
        "household": f"hhpub{code}.csv",
    }


def asec_processed_archive_pins(income_year: int) -> AsecEducationArchive:
    """Return the pinned Census archive for an income year, or refuse."""

    pins = ASEC_EDUCATION_ASSISTANCE_ARCHIVES.get(int(income_year))
    if pins is None:
        raise ValueError(
            f"No pinned Census ASEC archive covers income year {income_year!r}; "
            "pin its asecpubYYcsv.zip in education_assistance_source."
            "ASEC_EDUCATION_ASSISTANCE_ARCHIVES first. Pinned income years: "
            f"{sorted(ASEC_EDUCATION_ASSISTANCE_ARCHIVES)}."
        )
    if pins.income_year != int(income_year) or pins.survey_year != pins.income_year + 1:
        raise ValueError(
            f"Archive pin for income year {income_year} names income year "
            f"{pins.income_year} and survey year {pins.survey_year}; the survey "
            "year must be the income year plus one."
        )
    return pins


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_asec_archive(path: str | Path, pins: AsecEducationArchive) -> Path:
    """Refuse an archive whose bytes or person member differ from ``pins``.

    Checks the archive's byte length and SHA-256, then that it holds exactly
    one person member of the pinned name, byte length and CRC-32.
    """

    archive = Path(path).expanduser()
    if not archive.is_file():
        raise FileNotFoundError(f"ASEC {pins.survey_year} archive not found: {archive}")
    size = archive.stat().st_size
    if size != pins.zip_size_bytes:
        raise ValueError(
            f"ASEC {pins.survey_year} archive byte length mismatch: expected "
            f"{pins.zip_size_bytes}, got {size} ({archive})."
        )
    digest = _sha256_file(archive)
    if digest != pins.zip_sha256:
        raise ValueError(
            f"ASEC {pins.survey_year} archive SHA-256 mismatch: expected "
            f"{pins.zip_sha256}, got {digest} ({archive})."
        )
    with zipfile.ZipFile(archive) as archive_file:
        members = [
            info for info in archive_file.infolist() if info.filename == pins.member
        ]
        if len(members) != 1:
            raise ValueError(
                f"ASEC {pins.survey_year} archive must contain exactly one "
                f"{pins.member!r} member; found {len(members)}."
            )
        info = members[0]
        if info.file_size != pins.member_size_bytes:
            raise ValueError(
                f"ASEC {pins.survey_year} person member byte length mismatch: "
                f"expected {pins.member_size_bytes}, got {info.file_size}."
            )
        if f"{info.CRC:08x}" != pins.member_crc32:
            raise ValueError(
                f"ASEC {pins.survey_year} person member CRC-32 mismatch: "
                f"expected {pins.member_crc32}, got {info.CRC:08x}."
            )
    return archive


def resolve_asec_archive(
    income_year: int,
    archive: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return a verified local copy of an income year's pinned Census archive.

    An explicit ``archive`` is verified and returned. Otherwise the archive is
    taken from the education-assistance cache (``cache_dir`` or
    ``~/.cache/microcosm/cps/asec_education``), where
    :func:`.fetch_asec_education_assistance_source` downloads and verifies it
    if it is absent.
    """

    pins = asec_processed_archive_pins(income_year)
    if archive is not None:
        return verify_asec_archive(archive, pins)
    person_member = fetch_asec_education_assistance_source(
        int(income_year), cache_dir=cache_dir
    )
    return verify_asec_archive(
        person_member.parent / f"asecpub{pins.survey_year % 100:02d}csv.zip",
        pins,
    )


def _holds_wide_integers(values: pd.Series) -> bool:
    return values.dtype == object and any(
        isinstance(value, int) and not isinstance(value, bool)
        for value in values.to_numpy()
    )


def _read_census_csv(
    archive_file: zipfile.ZipFile,
    member: str,
    *,
    usecols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read one Census CSV member with pandas 2.3's column types.

    :data:`TEXT_IDENTIFIER_COLUMNS` and any other digit-only column too wide
    for 64-bit integers keep their CSV text, and every text column is an
    ``object`` column.
    """

    with archive_file.open(member) as stream:
        header = pd.read_csv(stream, nrows=0).columns
    selected = set(header if usecols is None else usecols)
    text = {column: str for column in TEXT_IDENTIFIER_COLUMNS if column in selected}
    with archive_file.open(member) as stream:
        frame = pd.read_csv(
            stream,
            usecols=None if usecols is None else list(usecols),
            dtype=text or None,
        )
    wide = [column for column in frame.columns if _holds_wide_integers(frame[column])]
    if wide:
        with archive_file.open(member) as stream:
            wide_text = pd.read_csv(stream, usecols=wide, dtype=str)
        for column in wide:
            frame[column] = wide_text[column].astype(object)
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.StringDtype):
            frame[column] = frame[column].astype(object)
    return frame.fillna(0)


def _person_usecols(available: Sequence[str], income_year: int) -> list[str]:
    requested = dict.fromkeys(
        (*PERSON_COLUMNS, *spm_unit_columns_for_year(income_year), *TAX_UNIT_COLUMNS)
    )
    present = set(available)
    optional = set(OPTIONAL_PERSON_COLUMNS)
    missing = [
        column
        for column in requested
        if column not in present and column not in optional
    ]
    if missing:
        raise KeyError(
            f"Census person file for income year {income_year} lacks required "
            f"columns: {', '.join(missing)}."
        )
    return [column for column in requested if column in present]


def _published_dependent_income_limits() -> dict[int, float]:
    import yaml

    path = resources.files("microunit") / "data" / "dependent_gross_income_limit.yaml"
    with path.open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream)["values"]
    return {
        int(str(period)[:4]): float(entry["value"]) for period, entry in values.items()
    }


def dependent_gross_income_limit_for_year(income_year: int) -> float:
    """Return the qualifying-relative gross income limit the construction uses.

    microunit carries its last published IRS amount forward to later years.
    The builder refuses such a year instead, so a new income year cannot
    silently reuse the previous year's limit.
    """

    from microunit import dependent_gross_income_limit

    published = _published_dependent_income_limits()
    if int(income_year) not in published:
        raise ValueError(
            f"microunit publishes no dependent gross income limit for income "
            f"year {income_year}; its table covers {min(published)}-"
            f"{max(published)}. Add the IRS exemption amount for "
            f"{income_year} to microunit before building that year."
        )
    limit = float(dependent_gross_income_limit(int(income_year)))
    if limit != published[int(income_year)]:
        raise ValueError(
            f"microunit's dependent gross income limit for {income_year} is "
            f"{limit}, but its table says {published[int(income_year)]}."
        )
    return limit


#: Columns the construction reads to form units. It truncates each with
#: ``int()``, so each must hold integers.
TAX_UNIT_STRUCTURE_COLUMNS: tuple[str, ...] = (
    "PH_SEQ",
    "A_LINENO",
    "A_AGE",
    "A_MARITL",
    "A_SPOUSE",
    "PEPAR1",
    "PEPAR2",
    "A_EXPRRP",
)

#: The other columns the construction reads (incomes, disability, enrollment
#: and school level). Each must be numeric where present.
TAX_UNIT_NUMERIC_COLUMNS: tuple[str, ...] = (
    "WSAL_VAL",
    "SEMP_VAL",
    "FRSE_VAL",
    "INT_VAL",
    "DIV_VAL",
    "RNT_VAL",
    "CAP_VAL",
    "UC_VAL",
    "OI_VAL",
    "ANN_VAL",
    "PNSN_VAL",
    "SS_VAL",
    "PTOTVAL",
    "PEDISDRS",
    "PEDISEAR",
    "PEDISEYE",
    "PEDISOUT",
    "PEDISPHY",
    "PEDISREM",
    "A_ENRLW",
    "A_FTPT",
    "A_HSCOL",
)


#: The largest magnitude a structure value may have: every integer up to it is
#: a float64. Beyond it, an integer column compared with a float column (line
#: numbers against float spouse pointers, say) rounds, and so does the
#: loader's construction, which reads each row through one float Series.
_LARGEST_EXACT_INTEGER = 2**53 - 1


def _is_supported_numeric_dtype(dtype: Any, *, allow_bool: bool) -> bool:
    """Whether a construction column's dtype is one both constructions read
    alike: a NumPy integer, ``float32`` or ``float64`` in native byte order,
    and ``bool`` where ``allow_bool``.

    Everything else is refused without looking at its values: extension
    dtypes (nullable, Arrow, decimal, categorical), ``object``, ``float16``,
    complex and non-native byte orders. microunit converts such a column to
    float where the loader's construction compares it as it is (a decimal
    flag of ``1.00000000000000001`` is disabled in one and not the other),
    and pandas cannot index by some of them (``float16``, big-endian). The
    Census reader gives every construction column as ``int64``.
    """

    if not isinstance(dtype, np.dtype) or not dtype.isnative:
        return False
    if dtype.kind in "iu":
        return True
    if dtype.kind == "f":
        return dtype.itemsize in (4, 8)
    return allow_bool and dtype.kind == "b"


def _holds_finite_numbers(values: pd.Series) -> bool:
    """Whether every value of a supported-dtype column is finite, with none
    missing."""

    if values.isna().any():
        return False
    if values.dtype.kind in "iub":
        return True
    return bool(np.isfinite(values.to_numpy(dtype=np.float64)).all())


def _holds_integers(values: pd.Series) -> bool:
    """Whether every value is an integer no larger in magnitude than
    :data:`_LARGEST_EXACT_INTEGER`, with none missing."""

    kind = values.dtype.kind
    if kind not in "iuf" or values.isna().any():
        return False
    if kind == "f":
        numbers = values.to_numpy(dtype=np.float64)
        if not (np.isfinite(numbers).all() and (numbers == np.round(numbers)).all()):
            return False
    else:
        numbers = values.to_numpy(dtype=np.int64 if kind == "i" else np.uint64)
    if kind == "u":
        return bool((numbers <= _LARGEST_EXACT_INTEGER).all())
    return bool(
        (
            (numbers >= -_LARGEST_EXACT_INTEGER) & (numbers <= _LARGEST_EXACT_INTEGER)
        ).all()
    )


def _missing_index_labels(index: pd.Index) -> int:
    """How many rows have a missing index label (in any level)."""

    if isinstance(index, pd.MultiIndex):
        return int(index.to_frame(index=False).isna().any(axis=1).sum())
    return int(index.isna().sum())


def audit_tax_unit_inputs(person: pd.DataFrame) -> dict[str, Any]:
    """Count the record structures tax-unit construction depends on.

    The construction (microunit's ``policyengine`` mode, as in the loader)
    assumes, without checking, that its input lies in a domain where
    microunit and the loader's construction read every value alike. The
    builder accepts only this domain:

    * Each column the construction reads appears once and has a supported
      dtype: a NumPy integer, ``float32`` or ``float64`` in native byte order,
      and ``bool`` too for the non-structure columns
      (:data:`TAX_UNIT_NUMERIC_COLUMNS`). Any other dtype is refused as
      unsupported, whatever its values: extension dtypes (nullable, Arrow,
      decimal, categorical), ``object`` (Python numbers included), ``float16``,
      complex and non-native byte orders. microunit converts such a column
      to float where the loader's ``.eq(1)`` compares it as it is: a text flag
      ``"1"`` or a decimal ``1.00000000000000001`` is disabled in one and not
      the other. The Census reader gives every construction column as
      ``int64``.
    * Every one of :data:`TAX_UNIT_STRUCTURE_COLUMNS` is present and holds
      integers no larger in magnitude than ``2**53 - 1``, and the other
      columns hold finite numbers. No value is missing. The construction
      truncates structure columns with ``int()``, so lines 1.1 and 1.2 would
      become one line; microunit turns an infinite income into the largest
      finite one where the loader's keeps it infinite; and the loader's reads
      each row through one float Series, so lines ``2**53`` and ``2**53 + 1``
      become one line there.
    * The frame's index labels are unique and none is missing. microunit
      works on row positions; the loader's construction attached units by
      index label, and a missing label (``None``, ``NaN``) is also its
      no-spouse sentinel.

    Within this domain the two read every value alike; their code differs
    elsewhere only in how unit ids are attached to rows (below). The builder
    also assumes:

    * Line numbers are unique within a household.
    * No person is in two married pairs. A person is married spouse-present
      when ``A_MARITL`` is 1 or 2 and ``A_SPOUSE`` is positive, and is paired
      with the member on line ``A_SPOUSE`` if that member is married
      spouse-present too. The pointer need not be returned, so a chain (A
      names B, B names C) puts B in two pairs.
    * No person names their own line as a parent (``PEPAR1``/``PEPAR2``).

    The builder refuses records that break any of these. A repeated line or a
    person in two pairs can leave a unit without a head, as can a self parent
    pointer whose owner also passes the qualifying-child age test (that
    person claims their own unit). The construction then drops a person from
    a unit or raises ``StopIteration``. The builder refuses every self parent
    pointer, a broader rule than that case needs; no Census file has one.

    Two diagnostics are counted but not refused, because the construction
    still completes there; they mark where its result can depend on more than
    each household's records:

    * ``households_not_contiguous``: households whose rows are interleaved
      with another household's. The loader's construction attached unit ids
      to the wrong rows there; microunit gives each row its own unit.
    * ``households_without_one_reference_person``: households with no
      ``A_EXPRRP`` of 1 or 2, or more than one. With more than one, both
      constructions depend on row order.

    Every pinned Census year (income 2022-2025) has:
    - none of the refused structures;
    - households in contiguous rows, each with exactly one reference person;
    - among married spouse-present people, no one-sided spouse pointer and
      no pointer to an absent line. Pointers of people who are not married
      spouse-present are not counted: the construction does not read them.
    The other counts are diagnostics the construction tolerates.
    """

    labels = list(person.columns)
    repeated = [
        column
        for column in (*TAX_UNIT_STRUCTURE_COLUMNS, *TAX_UNIT_NUMERIC_COLUMNS)
        if labels.count(column) > 1
    ]
    missing = [column for column in TAX_UNIT_STRUCTURE_COLUMNS if column not in labels]

    def single(column: str) -> bool:
        return column in labels and column not in repeated

    unsupported = [
        column
        for column in TAX_UNIT_STRUCTURE_COLUMNS
        if single(column)
        and not _is_supported_numeric_dtype(person[column].dtype, allow_bool=False)
    ] + [
        column
        for column in TAX_UNIT_NUMERIC_COLUMNS
        if single(column)
        and not _is_supported_numeric_dtype(person[column].dtype, allow_bool=True)
    ]
    non_integral = [
        column
        for column in TAX_UNIT_STRUCTURE_COLUMNS
        if single(column)
        and column not in unsupported
        and not _holds_integers(person[column])
    ]
    non_numeric = [
        column
        for column in TAX_UNIT_NUMERIC_COLUMNS
        if single(column)
        and column not in unsupported
        and not _holds_finite_numbers(person[column])
    ]
    column_checks = {
        "missing_structure_columns": missing,
        "repeated_construction_columns": repeated,
        "unsupported_dtype_columns": unsupported,
        "non_integral_structure_columns": non_integral,
        "non_numeric_input_columns": non_numeric,
        "missing_index_labels": _missing_index_labels(person.index),
        "repeated_index_labels": int(person.index.duplicated().sum()),
    }
    unreadable = set(TAX_UNIT_STRUCTURE_COLUMNS) & {*repeated, *unsupported}
    if missing or non_integral or unreadable:
        # The structural counts below compare these columns as integers, so
        # they cannot be computed; the refusal names the columns instead.
        return {
            **dict.fromkeys(_STRUCTURAL_COUNTS),
            **column_checks,
            "refused_households": [],
        }
    # Exact: every value is an integer within 2**53 - 1 (checked above). A
    # fresh index, so an index level named like a column cannot make the
    # merges below ambiguous.
    frame = (
        person[
            [
                "PH_SEQ",
                "A_LINENO",
                "A_MARITL",
                "A_SPOUSE",
                "PEPAR1",
                "PEPAR2",
                "A_EXPRRP",
            ]
        ]
        .astype(np.int64)
        .reset_index(drop=True)
    )
    duplicated = frame.duplicated(["PH_SEQ", "A_LINENO"], keep=False)
    lines = frame[["PH_SEQ", "A_LINENO"]].drop_duplicates()
    married = frame[frame["A_MARITL"].isin([1, 2]) & (frame["A_SPOUSE"] > 0)]
    spouses = married.merge(
        frame.drop_duplicates(["PH_SEQ", "A_LINENO"], keep="last")[
            ["PH_SEQ", "A_LINENO", "A_MARITL", "A_SPOUSE"]
        ].rename(
            columns={
                "A_LINENO": "A_SPOUSE",
                "A_MARITL": "SPOUSE_MARITL",
                "A_SPOUSE": "SPOUSE_SPOUSE",
            }
        ),
        on=["PH_SEQ", "A_SPOUSE"],
        how="left",
    )
    present = spouses["SPOUSE_MARITL"].notna()
    self_spouse = spouses["A_SPOUSE"] == spouses["A_LINENO"]
    spouse_married = (
        present & spouses["SPOUSE_MARITL"].isin([1, 2]) & (spouses["SPOUSE_SPOUSE"] > 0)
    )
    paired = spouses[spouse_married & ~self_spouse]
    pairs = pd.DataFrame(
        {
            "PH_SEQ": paired["PH_SEQ"].to_numpy(),
            "first": np.minimum(paired["A_LINENO"], paired["A_SPOUSE"]).to_numpy(),
            "second": np.maximum(paired["A_LINENO"], paired["A_SPOUSE"]).to_numpy(),
        }
    ).drop_duplicates()
    members = pd.concat(
        [
            pairs[["PH_SEQ", "first"]].set_axis(["PH_SEQ", "A_LINENO"], axis=1),
            pairs[["PH_SEQ", "second"]].set_axis(["PH_SEQ", "A_LINENO"], axis=1),
        ]
    )
    several_pairs = members[members.duplicated(keep=False)].drop_duplicates()

    parents = pd.concat(
        [
            frame[["PH_SEQ", "A_LINENO", column]].set_axis(
                ["PH_SEQ", "A_LINENO", "parent"], axis=1
            )
            for column in ("PEPAR1", "PEPAR2")
        ]
    )
    parents = parents[parents["parent"] > 0]
    self_parent = parents["parent"] == parents["A_LINENO"]
    parent_present = parents.merge(
        lines.rename(columns={"A_LINENO": "parent"}),
        on=["PH_SEQ", "parent"],
        how="left",
        indicator=True,
    )["_merge"].eq("both")

    sequence = frame["PH_SEQ"].to_numpy()
    starts = np.r_[True, sequence[1:] != sequence[:-1]] if len(sequence) else []
    runs = pd.Series(sequence[starts]).value_counts()
    references = frame["A_EXPRRP"].isin([1, 2]).groupby(frame["PH_SEQ"]).sum()

    refused = {
        *map(int, several_pairs["PH_SEQ"]),
        *map(int, parents.loc[self_parent, "PH_SEQ"]),
        *map(int, frame.loc[duplicated, "PH_SEQ"]),
    }
    return {
        "married_spouse_present_with_pointer": int(len(married)),
        "pairs": int(len(pairs)),
        "spouse_line_absent": int((~present).sum()),
        "self_spouse_pointer": int(self_spouse.sum()),
        "spouse_not_married_spouse_present": int(
            (present & ~self_spouse & ~spouse_married).sum()
        ),
        "one_sided_spouse_pointer": int(
            (
                spouse_married
                & ~self_spouse
                & (spouses["SPOUSE_SPOUSE"] != spouses["A_LINENO"])
            ).sum()
        ),
        "parent_line_absent": int((~parent_present.to_numpy()).sum()),
        "households_not_contiguous": int((runs > 1).sum()),
        "households_without_one_reference_person": int((references != 1).sum()),
        **column_checks,
        "persons_in_several_pairs": int(len(several_pairs)),
        "self_parent_pointer": int(self_parent.sum()),
        "duplicate_person_lines": int(duplicated.sum()),
        "refused_households": sorted(refused)[:10],
    }


_STRUCTURAL_COUNTS = (
    "married_spouse_present_with_pointer",
    "pairs",
    "spouse_line_absent",
    "self_spouse_pointer",
    "spouse_not_married_spouse_present",
    "one_sided_spouse_pointer",
    "parent_line_absent",
    "households_not_contiguous",
    "households_without_one_reference_person",
    "persons_in_several_pairs",
    "self_parent_pointer",
    "duplicate_person_lines",
)

_REFUSED_STRUCTURES = {
    "missing_structure_columns": "missing column(s)",
    "repeated_construction_columns": "column(s) appearing more than once",
    "unsupported_dtype_columns": (
        "column(s) of an unsupported dtype (supported: NumPy integers, float32 "
        "and float64 in native byte order, and bool for non-structure columns)"
    ),
    "non_integral_structure_columns": (
        "column(s) that must hold integers within 2**53 - 1 but do not"
    ),
    "non_numeric_input_columns": ("input column(s) with a missing or infinite value"),
    "missing_index_labels": "missing index label(s)",
    "repeated_index_labels": "repeated index label(s)",
    "persons_in_several_pairs": "person(s) in several married pairs",
    "self_parent_pointer": "self parent pointer(s)",
    "duplicate_person_lines": "row(s) repeating a household line number",
}


def construct_asec_tax_units(
    person: pd.DataFrame,
    income_year: int,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Construct tax units from Census person records.

    Returns the per-person ``TAX_ID`` (in row order), the ``tax_unit`` table
    and microunit's full per-person assignment frame (``TAX_ID``,
    ``tax_unit_role_input``, ``is_related_to_head_or_spouse``). Refuses
    records that break the construction's preconditions (see
    :func:`audit_tax_unit_inputs`) rather than let it drop a person from a
    unit or fail partway through.
    """

    try:
        from microunit import construct_tax_units
    except ImportError as error:  # pragma: no cover - the us extra provides it
        raise ImportError(
            "Building a processed ASEC file needs microunit, Microcosm's tax-unit "
            "constructor; install microcosm-build[us]."
        ) from error

    dependent_gross_income_limit_for_year(income_year)
    audit = audit_tax_unit_inputs(person)
    violations = [
        f"{label} {audit[key]}"
        if isinstance(audit[key], list)
        else f"{audit[key]} {label}"
        for key, label in _REFUSED_STRUCTURES.items()
        if audit[key]
    ]
    if violations:
        households = audit["refused_households"]
        where = f" (households {households})" if households else ""
        raise ValueError(
            "Tax units cannot be constructed from these records: "
            f"{', '.join(violations)}{where}."
        )
    assignments, tax_unit = construct_tax_units(
        person=person,
        year=int(income_year),
        mode=TAX_UNIT_CONSTRUCTION_MODE,
    )
    tax_ids = assignments["TAX_ID"].to_numpy(dtype=np.int64)
    return tax_ids, tax_unit[["TAX_ID"]].reset_index(drop=True), assignments


@dataclass(frozen=True)
class AsecProcessedTables:
    """The five tables of one processed ASEC file, in memory."""

    income_year: int
    person: pd.DataFrame
    family: pd.DataFrame
    household: pd.DataFrame
    tax_unit: pd.DataFrame
    spm_unit: pd.DataFrame
    #: Optional person columns the Census file lacked, zero-filled in order.
    zero_filled_columns: tuple[str, ...]
    #: :func:`audit_tax_unit_inputs` of the person records.
    tax_unit_input_audit: dict[str, Any]
    #: microunit's per-person assignment frame: ``TAX_ID``,
    #: ``tax_unit_role_input`` and ``is_related_to_head_or_spouse``.
    tax_unit_assignments: pd.DataFrame = field(repr=False)

    def items(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield ``(key, table)`` in write order."""

        for key in ASEC_PROCESSED_TABLE_KEYS:
            yield key, getattr(self, key)


def loader_family_rows(person: pd.DataFrame, family: pd.DataFrame) -> np.ndarray:
    """The family rows the loader kept: those whose ``FH_SEQ * 10 + FFPOS``
    is some person's ``PH_SEQ * 10 + PF_SEQ``, computed as the loader did,
    in the columns' own dtypes."""

    return (
        (family["FH_SEQ"] * 10 + family["FFPOS"])
        .isin(person["PH_SEQ"] * 10 + person["PF_SEQ"])
        .to_numpy()
    )


def _refuse_family_key_misselection(person: pd.DataFrame, family: pd.DataFrame) -> None:
    """Refuse records on which the loader's family key keeps other family
    rows than those with a person.

    The loader kept the rows :func:`loader_family_rows` selects. The key
    assumes one-digit family positions: household 47's family 1 and household
    46's family 11 share key 471. Where both have persons, the key keeps the
    same rows as matching the (household, family) pairs exactly, and the
    builder keeps the loader's rows. Where only one has, the key would also
    keep the other, a family with no person. In a float column, or past
    ``2**53``, the key's arithmetic can also round, so that it drops a family
    with a person or keeps one without. The builder refuses records on which
    the two selections differ in either direction.

    ``PH_SEQ``, ``PF_SEQ``, ``FH_SEQ`` and ``FFPOS`` must be integer columns
    (a NumPy integer, ``float32`` or ``float64`` dtype in native byte order)
    holding integers within ``2**53 - 1``; the Census reader gives them as
    ``int64``. Exact pairs are matched in ``int64``.
    """

    for label, table, columns in (
        ("person", person, ("PH_SEQ", "PF_SEQ")),
        ("family", family, ("FH_SEQ", "FFPOS")),
    ):
        bad = [
            column
            for column in columns
            if column not in table
            or isinstance(table[column], pd.DataFrame)
            or not _is_supported_numeric_dtype(table[column].dtype, allow_bool=False)
            or not _holds_integers(table[column])
        ]
        if bad:
            raise ValueError(
                f"The {label} table's family key column(s) {bad} must each "
                "appear once, with a NumPy integer, float32 or float64 dtype in "
                "native byte order, and hold integers within 2**53 - 1."
            )

    people = pd.MultiIndex.from_frame(
        person[["PH_SEQ", "PF_SEQ"]].astype(np.int64).drop_duplicates()
    )
    pairs = pd.MultiIndex.from_frame(family[["FH_SEQ", "FFPOS"]].astype(np.int64))
    by_pair = pairs.isin(people)
    by_key = loader_family_rows(person, family)
    problems = []
    for mask, what in (
        (by_key & ~by_pair, "have no person but the loader's key would keep them"),
        (by_pair & ~by_key, "have a person but the loader's key would drop them"),
    ):
        if mask.any():
            first = sorted({(int(h), int(p)) for h, p in pairs[mask]})[:10]
            problems.append(
                f"{int(mask.sum())} family row(s) {what} (first (FH_SEQ, FFPOS) "
                f"pairs {first})"
            )
    if problems:
        raise ValueError(
            "The loader's family key FH_SEQ * 10 + FFPOS selects other family "
            f"rows than those with a person: {'; '.join(problems)}."
        )


def _spm_unit_table(person: pd.DataFrame, income_year: int) -> pd.DataFrame:
    columns = list(spm_unit_columns_for_year(income_year))
    # Group by a named Index, not the person column, so SPM_ID stays a column
    # under every pandas version. pandas 3 drops a grouping column it can
    # trace back to the frame; pandas 2.3, which the loader ran, kept it.
    keys = pd.Index(person["SPM_ID"].to_numpy(), name="SPM_ID")
    return person[columns].groupby(keys, sort=True).first()


def build_asec_processed_tables(
    archive: str | Path,
    income_year: int,
    *,
    pins: AsecEducationArchive | None = None,
) -> AsecProcessedTables:
    """Build the five processed tables from a verified Census archive.

    ``pins`` defaults to the income year's entry in
    :data:`.education_assistance_source.ASEC_EDUCATION_ASSISTANCE_ARCHIVES`.
    The archive is verified against it before any member is read, and the
    person file's row count must equal the pinned count.
    """

    income_year = int(income_year)
    pins = asec_processed_archive_pins(income_year) if pins is None else pins
    if pins.income_year != income_year:
        raise ValueError(
            f"Archive pin is for income year {pins.income_year}, not {income_year}."
        )
    archive_path = verify_asec_archive(archive, pins)
    members = asec_archive_members(pins.survey_year)
    if members["person"] != pins.member:
        raise ValueError(
            f"Archive pin names person member {pins.member!r}; survey year "
            f"{pins.survey_year} implies {members['person']!r}."
        )

    with zipfile.ZipFile(archive_path) as archive_file:
        names = set(archive_file.namelist())
        absent = sorted(name for name in members.values() if name not in names)
        if absent:
            raise ValueError(
                f"ASEC {pins.survey_year} archive lacks members: {', '.join(absent)}."
            )
        with archive_file.open(members["person"]) as stream:
            header = pd.read_csv(stream, nrows=0).columns
        person = _read_census_csv(
            archive_file,
            members["person"],
            usecols=_person_usecols(header, income_year),
        )
        if len(person) != pins.rows:
            raise ValueError(
                f"ASEC {pins.survey_year} person file has {len(person)} rows; "
                f"the pin records {pins.rows}."
            )
        zero_filled = tuple(
            column for column in OPTIONAL_PERSON_COLUMNS if column not in person
        )
        for column in zero_filled:
            person[column] = 0
        person[_CENSUS_TAX_ID] = person["TAX_ID"]
        tax_ids, tax_unit, assignments = construct_asec_tax_units(person, income_year)
        person["TAX_ID"] = tax_ids

        family = _read_census_csv(archive_file, members["family"])
        _refuse_family_key_misselection(person, family)
        family = family[loader_family_rows(person, family)]

        household = _read_census_csv(archive_file, members["household"])
        household = household[household["H_SEQ"].isin(person["PH_SEQ"])]

    return AsecProcessedTables(
        income_year=income_year,
        person=person,
        family=family,
        household=household,
        tax_unit=tax_unit,
        spm_unit=_spm_unit_table(person, income_year),
        zero_filled_columns=zero_filled,
        tax_unit_input_audit=audit_tax_unit_inputs(person),
        tax_unit_assignments=assignments,
    )


def _anchored(path: Path) -> tuple[tuple[int, int], tuple[str, ...]]:
    """A resolved path as its nearest existing ancestor's identity and the
    case-folded names below that ancestor."""

    below: list[str] = []
    while not path.exists() and path.parent != path:
        below.append(path.name.casefold())
        path = path.parent
    status = path.stat()
    return (status.st_dev, status.st_ino), tuple(reversed(below))


def names_one_file(first: str | Path, second: str | Path) -> bool:
    """Whether two paths name one file, erring towards yes.

    Both paths are resolved first (symlinks and ``..``, a missing directory
    followed by ``..`` included, as it will be once created). Two that then
    exist are compared by identity, so hard links count as one file.
    Otherwise they name one file if their resolved paths match ignoring case,
    as on a case-insensitive volume, or if their nearest existing ancestors
    are one directory and the names below it match ignoring case. That second
    test catches a directory reached under two names that resolving does not
    translate, such as macOS's ``/System/Volumes/Data``. On a case-sensitive
    volume it refuses a little more than it must.
    """

    first = Path(first).expanduser().resolve()
    second = Path(second).expanduser().resolve()
    if first.exists() and second.exists():
        return os.path.samefile(first, second)
    if str(first).casefold() == str(second).casefold():
        return True
    return _anchored(first) == _anchored(second)


def _output_entry(path: str | Path) -> Path:
    """The directory entry a write to ``path`` replaces: the path with its
    directory resolved (symlinks and ``..``) but not its last component, so a
    symlink there is the entry itself, not its target."""

    path = Path(path).expanduser()
    return path.parent.resolve() / path.name


def refuse_overwriting_pinned_input(path: str | Path) -> None:
    """Refuse to replace a file whose bytes are a pinned ASEC input.

    The pinned inputs are the processed files of
    :data:`.asec_sources.ASEC_SOURCE_ARTIFACTS`, and the Census archives of
    :data:`.education_assistance_source.ASEC_EDUCATION_ASSISTANCE_ARCHIVES`
    with their extracted person files. A file is hashed only when its size
    equals some pinned input's. The path is resolved first, so a missing
    directory followed by ``..`` names the file it will reach once created.
    """

    from microcosm.build.us_runtime.asec_sources import ASEC_SOURCE_ARTIFACTS

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        return
    size = path.stat().st_size
    candidates = {
        artifact.sha256: (
            f"the processed ASEC file pinned for income year {artifact.income_year}"
        )
        for artifact in ASEC_SOURCE_ARTIFACTS.values()
        if artifact.size_bytes == size
    }
    candidates.update(
        {
            archive.zip_sha256: (
                f"the Census archive pinned for survey year {archive.survey_year}"
            )
            for archive in ASEC_EDUCATION_ASSISTANCE_ARCHIVES.values()
            if archive.zip_size_bytes == size
        }
    )
    candidates.update(
        {
            archive.member_sha256: (
                f"the Census person file pinned for survey year {archive.survey_year}"
            )
            for archive in ASEC_EDUCATION_ASSISTANCE_ARCHIVES.values()
            if archive.member_size_bytes == size
        }
    )
    if not candidates:
        return
    pinned = candidates.get(_sha256_file(path))
    if pinned is not None:
        raise FileExistsError(
            f"{path} holds the pinned bytes of {pinned}, an input that must not "
            "be replaced. Write elsewhere."
        )


def _loader_text_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Store text as pandas 2.3 did: ``object`` columns and index, not the
    pandas 3 string dtype."""

    text = [
        column
        for column in table.columns
        if isinstance(table[column].dtype, pd.StringDtype)
    ]
    if text:
        table = table.astype({column: object for column in text})
    if isinstance(table.index.dtype, pd.StringDtype):
        table = table.set_axis(table.index.astype(object), axis=0)
    return table


def _loader_format_problems(table: pd.DataFrame) -> list[str]:
    """Why a table, its text already converted, is not one the loader wrote.

    The loader's tables have NumPy dtypes, no missing value (it filled every
    empty field with 0), and ``object`` columns of ``str`` (an empty
    identifier field becomes the ``int`` 0).
    """

    problems = []
    series = [
        (f"column {name!r}", table.iloc[:, position])
        for position, name in enumerate(table.columns)
    ]
    # The index itself: pandas 3's Index.to_series() re-infers str from an
    # object index of text.
    series.append((f"index {table.index.name!r}", table.index))
    for label, values in series:
        if not isinstance(values.dtype, np.dtype):
            problems.append(f"{label} has extension dtype {values.dtype}")
        elif values.isna().any():
            problems.append(f"{label} has missing values")
        elif values.dtype == object and not all(
            type(value) in (str, int) for value in values.to_numpy()
        ):
            problems.append(f"{label} holds values other than str and int")
    return problems


def write_asec_processed_store(
    tables: AsecProcessedTables,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write the tables to ``path`` atomically, in the loader's key order.

    ``tables`` must be an :class:`AsecProcessedTables`, the five tables
    :func:`build_asec_processed_tables` reads from a verified Census archive;
    any other object, a mapping of tables or a Frame included, is refused.
    Text columns and a text index are written as ``object`` arrays, as the
    loader wrote them: pandas 3 would store a column in its string dtype as a
    one-dimensional block rather than the loader's two-dimensional object
    block. After that conversion, every table must be one the loader could
    have written: NumPy dtypes, no missing values, and ``object`` columns of
    ``str`` and ``int`` only. Anything else (a nullable column, a missing
    value, a categorical) is refused before anything is written.

    The output's directory is resolved (symlinks and ``..``, so
    ``new/../x.h5`` is ``x.h5``) and created, and the output is that
    directory's entry with the output's name. A symlink there counts as an
    existing output, one with a missing target included: it is refused
    without ``overwrite``, and with it the link itself is replaced, not its
    target. The temporary file is created in that same directory.
    """

    if not isinstance(tables, AsecProcessedTables):
        raise TypeError(
            "write_asec_processed_store takes the AsecProcessedTables that "
            f"build_asec_processed_tables returns, not {type(tables).__name__}."
        )
    items = {key: _loader_text_columns(table) for key, table in tables.items()}
    for key, table in items.items():
        problems = _loader_format_problems(table)
        if problems:
            raise TypeError(
                f"Table {key!r} is not in the processed ASEC format: "
                f"{'; '.join(problems)}. The loader wrote NumPy-typed columns "
                "with no missing values, and text as str."
            )
    output = _output_entry(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(output):
        if not overwrite:
            raise FileExistsError(
                f"{output} exists; pass overwrite=True to replace it."
            )
        refuse_overwriting_pinned_input(output)
    # A fresh temporary file this call creates, so no existing file (an
    # input at "<output>.part", say) is ever replaced or removed.
    handle, name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".part", dir=output.parent
    )
    os.close(handle)
    temporary = Path(name)
    try:
        with warnings.catch_warnings():
            # The loader stored text columns the same way: pickled object
            # arrays, which PyTables warns about.
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            with pd.HDFStore(temporary, mode="w") as store:
                for key in ASEC_PROCESSED_TABLE_KEYS:
                    store.put(key, items[key], format="fixed")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def read_asec_processed_store(path: str | Path) -> dict[str, pd.DataFrame]:
    """Read every table of a processed ASEC store."""

    with pd.HDFStore(Path(path).expanduser(), mode="r") as store:
        return {key.lstrip("/"): store[key] for key in store.keys()}


def _exact(value: Any) -> bytes:
    """Encode a value's type and every bit of its content.

    Pickling keeps a float's bits (so +0.0 and -0.0 differ and a NaN equals
    itself) and a NumPy array's dtype, shape and full data.
    """

    return pickle.dumps(value, protocol=5)


def _attributes(node: Any) -> dict[str, bytes]:
    """A node's user attributes, the ones pandas writes and reads."""

    attrs = node._v_attrs
    return {name: _exact(attrs[name]) for name in sorted(attrs._f_list("user"))}


def _labels(values: Any) -> list[str]:
    items = values.tolist() if hasattr(values, "tolist") else list(values)
    return [
        value.decode() if isinstance(value, (bytes, np.bytes_)) else str(value)
        for value in items
    ]


def _column_bits(values: np.ndarray) -> tuple[str, Any]:
    column = np.ascontiguousarray(values)
    if column.dtype == object:
        return "object", [_exact(value) for value in column]
    return column.dtype.str, column.tobytes()


def _children(group: Any) -> dict[str, Any]:
    """A group's children, PyTables' hidden ones (names such as ``_i_`` or
    ``_p_``) included."""

    # Index each name: PyTables loads children lazily, and copying its
    # dictionaries wholesale yields placeholders.
    return {
        name: children[name]
        for children in (group._v_children, group._v_hidden)
        for name in list(children)
    }


def _all_nodes(group: Any) -> Iterator[Any]:
    """Every node below a group, hidden ones included."""

    for node in _children(group).values():
        yield node
        if hasattr(node, "_v_children"):
            yield from _all_nodes(node)


def _read_values(node: Any) -> np.ndarray:
    """A dataset's values as pandas reads them: a variable-length array holds
    one pickled array, whose length is the logical row count."""

    import tables

    values = node.read()
    if isinstance(node, tables.VLArray):
        values = np.asarray(values[0]) if len(values) == 1 else np.asarray(values)
    return values


def _stored_table(file: Any, key: str) -> dict[str, Any]:
    """Read one fixed-format frame's HDF5 storage, keyed by column.

    Reads the layout pandas writes for a frame with a single-level index and
    columns: ``axis0``, ``axis1`` and ``block{i}_items`` / ``block{i}_values``
    for each of ``nblocks`` blocks. Any other child of the frame's group,
    hidden or not, is reported. Another layout is refused: a MultiIndex, or
    an empty frame (no rows or no columns, or any dataset pandas stored as
    its empty-array placeholder, which carries a ``shape`` attribute).
    """

    import tables

    group = file.get_node(f"/{key}")
    attrs = group._v_attrs
    user = set(attrs._f_list("user"))
    if "nblocks" not in user:
        raise ValueError(f"/{key} has no nblocks attribute; not a fixed-format frame.")
    nblocks_value = attrs["nblocks"]
    nblocks = int(nblocks_value)
    # Block grouping may differ, so the block count and each block's variety
    # are compared per column, not as group attributes. The count's type is
    # still compared.
    varieties = {
        index: attrs[f"block{index}_items_variety"]
        if f"block{index}_items_variety" in user
        else None
        for index in range(nblocks)
    }
    grouping = {"nblocks", *(f"block{index}_items_variety" for index in range(nblocks))}
    group_attrs = {
        name: _exact(attrs[name]) for name in sorted(user) if name not in grouping
    }
    expected_children = {"axis0", "axis1"} | {
        f"block{index}_{part}"
        for index in range(nblocks)
        for part in ("items", "values")
    }
    unexpected = sorted(
        f"/{key}/{name}" for name in _children(group) if name not in expected_children
    )

    def placeholder(node: Any) -> None:
        if "shape" in node._v_attrs._f_list("user"):
            raise ValueError(
                f"{node._v_pathname} is pandas' placeholder for an empty array; "
                "the comparator reads non-empty frames only."
            )

    try:
        axes = {}
        axis_values = {}
        for axis in ("axis0", "axis1"):
            node = file.get_node(f"/{key}/{axis}")
            placeholder(node)
            axis_values[axis] = _read_values(node)
            axes[axis] = {
                "atom": repr(node.atom),
                "byteorder": node.byteorder,
                "attrs": _attributes(node),
                "values": _column_bits(axis_values[axis]),
            }
        rows = len(axis_values["axis1"])
        if rows == 0 or nblocks == 0 or len(axis_values["axis0"]) == 0:
            raise ValueError(
                f"/{key} has {rows} row(s) and {len(axis_values['axis0'])} "
                "column(s); the comparator reads non-empty frames only."
            )
        columns: dict[str, Any] = {}
        duplicates: list[str] = []
        layout: list[list[Any]] = []
        for index in range(nblocks):
            items_node = file.get_node(f"/{key}/block{index}_items")
            placeholder(items_node)
            items = _labels(items_node.read())
            node = file.get_node(f"/{key}/block{index}_values")
            placeholder(node)
            values = _read_values(node)
            stored_shape = list(values.shape)
            if values.shape == (rows,) and len(items) == 1:
                # pandas 3 stores a string-dtype column as a 1-D block; the
                # recorded shape still tells it apart from a 2-D object block.
                values = values.reshape(rows, 1)
            if values.shape != (rows, len(items)):
                raise ValueError(
                    f"/{key}/block{index}_values has shape {values.shape}; "
                    f"expected ({rows}, {len(items)}). The comparator reads "
                    "non-empty frames only."
                )
            layout.append([repr(node.atom), items])
            for position, name in enumerate(items):
                if name in columns:
                    duplicates.append(name)
                columns[name] = {
                    "atom": repr(node.atom),
                    "byteorder": node.byteorder,
                    "attrs": _attributes(node),
                    "variety": _exact(varieties[index]),
                    # The block's label dataset: its atom width depends on
                    # the longest label grouped with this column, so only its
                    # byte order and user attributes are compared.
                    "label_byteorder": items_node.byteorder,
                    "label_attrs": _attributes(items_node),
                    "block_dimensions": len(stored_shape),
                    "bits": _column_bits(values[:, position]),
                }
    except tables.NoSuchNodeError as error:
        raise ValueError(
            f"/{key} is not stored in the layout the comparator reads (a "
            f"single-level index and columns): {error}"
        ) from error
    return {
        "group_attrs": group_attrs,
        # Kept apart from the attributes, whose names it could share.
        "nblocks_type": repr(type(nblocks_value)),
        "axes": axes,
        "columns": columns,
        "duplicate_labels": sorted(set(duplicates)),
        "unexpected_nodes": unexpected,
        "layout": layout,
    }


def _compare_hdf5_storage(
    left_path: Path, right_path: Path, key: str
) -> dict[str, Any]:
    """Compare two stores' HDF5 storage of one frame, column by column.

    Every column must be stored with the same atom and byte order, the same
    user attributes on its values, the same variety and the same byte order
    and user attributes on its block's label dataset, and bit-identical
    values: numeric data byte for byte as stored, and each value of an object
    column with its type and every bit (a float's sign and NaN included).
    The two axes (column labels and index) must be identical in atom, byte
    order, attributes and values, and the frame's group user attributes in
    full. User attributes are the ones pandas writes and reads; PyTables' own
    system attributes (``CLASS``, ``VERSION``, ``TITLE`` and the like) are
    not compared, since no pandas reader sees them.

    How pandas groups same-dtype columns into blocks may differ: it is an
    internal memory layout that differs between pandas versions, and readers
    place columns by label. The grouping is reported as
    ``block_layout_equal`` and does not make the stores unequal. A column
    label that appears twice, or any node other than the frame's axes and
    blocks, makes them unequal.
    """

    import tables

    with (
        tables.open_file(left_path, mode="r") as left_file,
        tables.open_file(right_path, mode="r") as right_file,
    ):
        left = _stored_table(left_file, key)
        right = _stored_table(right_file, key)
    shared = sorted(set(left["columns"]) & set(right["columns"]))
    mismatched = [
        name for name in shared if left["columns"][name] != right["columns"][name]
    ]
    only_left = sorted(set(left["columns"]) - set(right["columns"]))
    only_right = sorted(set(right["columns"]) - set(left["columns"]))
    axes_equal = {
        axis: left["axes"][axis] == right["axes"][axis] for axis in left["axes"]
    }
    group_attrs_equal = (
        left["group_attrs"] == right["group_attrs"]
        and left["nblocks_type"] == right["nblocks_type"]
    )
    duplicate_labels = {
        "candidate": left["duplicate_labels"],
        "reference": right["duplicate_labels"],
    }
    unexpected_nodes = {
        "candidate": left["unexpected_nodes"],
        "reference": right["unexpected_nodes"],
    }
    return {
        "equal": not (mismatched or only_left or only_right)
        and all(axes_equal.values())
        and group_attrs_equal
        and not any(duplicate_labels.values())
        and not any(unexpected_nodes.values()),
        "columns": len(left["columns"]),
        "mismatched_columns": mismatched,
        "only_candidate": only_left,
        "only_reference": only_right,
        "axes_equal": axes_equal,
        "group_attrs_equal": group_attrs_equal,
        "duplicate_labels": duplicate_labels,
        "unexpected_nodes": unexpected_nodes,
        "block_layout_equal": left["layout"] == right["layout"],
        "block_layout": {"candidate": left["layout"], "reference": right["layout"]},
    }


def _nodes_outside_frames(path: Path, keys: Sequence[str]) -> list[str]:
    """Nodes of an HDF5 file that belong to no pandas frame of the store.

    pandas lists only its own frames as keys, so a native PyTables table or
    array elsewhere in the file would otherwise go unread. Hidden nodes
    (PyTables' ``_i_``, ``_p_`` and the like) are included.
    """

    import tables

    frames = [key.rstrip("/") for key in keys]
    with tables.open_file(path, mode="r") as file:
        return sorted(
            node._v_pathname
            for node in _all_nodes(file.root)
            if not any(
                node._v_pathname == frame
                or node._v_pathname.startswith(frame + "/")
                or frame.startswith(node._v_pathname + "/")
                for frame in frames
            )
        )


def _compare_frames(candidate: pd.DataFrame, reference: pd.DataFrame) -> dict[str, Any]:
    shared = [
        column for column in candidate.columns if column in set(reference.columns)
    ]
    dtype_mismatches = {
        column: [str(candidate[column].dtype), str(reference[column].dtype)]
        for column in shared
        if candidate[column].dtype != reference[column].dtype
    }
    value_mismatches: list[str] = []
    if len(candidate) == len(reference) and candidate.index.equals(reference.index):
        for column in shared:
            if column in dtype_mismatches:
                continue
            if not candidate[column].equals(reference[column]):
                value_mismatches.append(column)
    try:
        pd.testing.assert_frame_equal(
            candidate,
            reference,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
        )
        frame_equal = True
        detail = None
    except AssertionError as error:
        frame_equal = False
        detail = str(error).splitlines()[0][:500]
    return {
        "frame_equal_exact": frame_equal,
        "detail": detail,
        "shape": [list(candidate.shape), list(reference.shape)],
        "column_order_equal": list(candidate.columns) == list(reference.columns),
        "only_candidate": [
            c for c in candidate.columns if c not in set(reference.columns)
        ],
        "only_reference": [
            c for c in reference.columns if c not in set(candidate.columns)
        ],
        "dtype_mismatches": dtype_mismatches,
        "value_mismatches": value_mismatches,
    }


def compare_asec_processed_stores(
    candidate: str | Path,
    reference: str | Path,
) -> dict[str, Any]:
    """Compare two processed ASEC stores table by table.

    Each table is compared twice: as pandas frames, with
    ``assert_frame_equal(check_exact=True)`` plus per-column dtype and value
    checks, and as HDF5 storage, column by column (see
    :func:`_compare_hdf5_storage`). ``equal`` is true only if both views agree
    for every table, the stores hold the same keys, and neither file holds a
    node outside its pandas frames.

    It reads the stores this module writes: fixed-format frames with a
    single-level index and columns, and object columns of ``str`` and
    ``int``. pandas' exact comparison does not treat nested objects holding a
    NaN as equal. A frame with a MultiIndex, no rows or no columns is refused
    with a ``ValueError``.
    """

    candidate_path = Path(candidate).expanduser()
    reference_path = Path(reference).expanduser()
    candidate_tables = read_asec_processed_store(candidate_path)
    reference_tables = read_asec_processed_store(reference_path)
    tables_report: dict[str, Any] = {}
    for key in sorted(set(candidate_tables) & set(reference_tables)):
        report = _compare_frames(candidate_tables[key], reference_tables[key])
        report["hdf5"] = _compare_hdf5_storage(candidate_path, reference_path, key)
        report["equal"] = report["frame_equal_exact"] and report["hdf5"]["equal"]
        tables_report[key] = report
    only_candidate = sorted(set(candidate_tables) - set(reference_tables))
    only_reference = sorted(set(reference_tables) - set(candidate_tables))
    outside = {
        "candidate": _nodes_outside_frames(
            candidate_path, [f"/{key}" for key in candidate_tables]
        ),
        "reference": _nodes_outside_frames(
            reference_path, [f"/{key}" for key in reference_tables]
        ),
    }
    return {
        "equal": (
            not only_candidate
            and not only_reference
            and not any(outside.values())
            and all(report["equal"] for report in tables_report.values())
        ),
        "keys_only_candidate": only_candidate,
        "keys_only_reference": only_reference,
        "nodes_outside_frames": outside,
        "tables": tables_report,
    }


def refuse_unsafe_output(
    output: str | Path, inputs: Mapping[str, Path], *, overwrite: bool
) -> None:
    """Refuse an output that names one of ``inputs`` (by
    :func:`names_one_file`), that exists unless ``overwrite``, or that holds a
    pinned input's bytes (:func:`refuse_overwriting_pinned_input`). Existence
    is the writer's: the output's directory is resolved, so a path through a
    missing directory is checked as the file it will reach, and a symlink at
    the output exists even if its target does not."""

    for label, path in inputs.items():
        if names_one_file(output, path):
            raise FileExistsError(f"Output {output} is the {label}; write elsewhere.")
    entry = _output_entry(output)
    if os.path.lexists(entry):
        if not overwrite:
            raise FileExistsError(
                f"{output} exists; pass overwrite=True to replace it."
            )
        refuse_overwriting_pinned_input(entry)


def build_asec_processed_source(
    income_year: int,
    output: str | Path,
    *,
    archive: str | Path | None = None,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Resolve, verify and read an income year's archive, then write its store.

    Before it fetches or reads anything, it refuses an output that is the
    archive or a file the education-assistance cache keeps (its archive or
    person file, in ``cache_dir`` or the default cache), whether or not the
    archive comes from the cache, and an existing output unless ``overwrite``
    (with ``overwrite``, one holding a pinned input's bytes). Paths are
    compared with :func:`names_one_file`. The output is checked against the
    archive again once the archive is resolved, and the writer repeats its
    own checks.

    Returns a summary: the verified archive, the output's SHA-256 and size,
    per-table rows and columns, the zero-filled optional columns and the
    tax-unit construction settings.
    """

    income_year = int(income_year)
    pins = asec_processed_archive_pins(income_year)
    inputs = {} if archive is None else {"archive": Path(archive)}
    inputs.update(
        {
            f"archive cache's {name.replace('_', ' ')}": path
            for name, path in asec_education_cache_paths(income_year, cache_dir).items()
        }
    )
    refuse_unsafe_output(output, inputs, overwrite=overwrite)
    archive_path = resolve_asec_archive(income_year, archive, cache_dir=cache_dir)
    refuse_unsafe_output(output, {"archive": archive_path}, overwrite=overwrite)
    tables = build_asec_processed_tables(archive_path, income_year, pins=pins)
    output_path = write_asec_processed_store(tables, output, overwrite=overwrite)
    import microunit

    return {
        "income_year": income_year,
        "survey_year": pins.survey_year,
        "archive": {
            "path": str(archive_path),
            "url": pins.zip_url,
            "sha256": pins.zip_sha256,
            "size_bytes": pins.zip_size_bytes,
            "person_member": pins.member,
            "person_rows": pins.rows,
        },
        "output": {
            "path": str(output_path),
            "sha256": _sha256_file(output_path),
            "size_bytes": output_path.stat().st_size,
        },
        "rows": {key: int(len(table)) for key, table in tables.items()},
        "columns": {key: int(table.shape[1]) for key, table in tables.items()},
        "spm_bbsubval_requested": income_year in SPM_BBSUBVAL_INCOME_YEARS,
        "zero_filled_columns": list(tables.zero_filled_columns),
        "tax_unit_input_audit": tables.tax_unit_input_audit,
        "tax_unit_construction": {
            "constructor": "microunit.construct_tax_units",
            "mode": TAX_UNIT_CONSTRUCTION_MODE,
            "microunit_version": microunit.__version__,
            "dependent_gross_income_limit": dependent_gross_income_limit_for_year(
                income_year
            ),
        },
    }
