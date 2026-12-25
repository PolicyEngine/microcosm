"""Restore the reviewed Census person columns the pinned ASEC H5 inputs lack.

Microcosm #720. Of the processed ASEC HDF5 inputs pinned in
:mod:`.asec_sources`, the income-year 2022 and 2023 files
(``census_cps_2022.h5`` 7ccca976…, ``census_cps_2023.h5`` cb578173…) were
extracted with an older column list: they carry 2 of the 18
``NOW_*`` at-interview coverage recodes (``NOW_GRP``, ``NOW_MRK``) and lack
``A_EXPRRP``, ``PTOTVAL``, ``A_ENRLW`` and ``A_FTPT``, which the 2024 file
carries. :func:`.asec_pool.pool_asec_sources` concatenates per-year person
tables, so every 2022/2023 person gets NaN in a column only the 2024 file
carries, and each reader treats NaN as "no" or zero: seven reported-coverage
flags are False for two-thirds of the pool (the 14 failures of the #744
``us_reported_coverage_vintage_signal_gate``), the 2022/2023 relationship
recode falls back to a line/spouse/parent derivation, and tax-unit
construction sees no enrollment or total-income signal for those vintages.

The complete Census person files those inputs were extracted from are already
pinned build inputs: the base stage's ``--asec-education-source`` names the
official archives (``asecpub23csv.zip`` d2e00025…, ``asecpub24csv.zip``,
``asecpub25csv.zip``), pinned in
:data:`.spm_role_source.ASEC_SPM_ROLE_SOURCES` (archive SHA-256, member name,
member size and member SHA-256) and read through
:func:`.spm_role_source.read_pinned_asec_person_columns`, the reader the SPM
role stage uses. :func:`restore_asec_census_person_columns` appends, per
vintage and before any pooling, every reviewed column the H5 lacks, read from
that vintage's pinned person member by exact ``PERIDNUM`` identity. It never
predicts, imputes or defaults a value, and it never overwrites a column the H5
carries: such a column is instead checked equal to the archive, which on the
2024 vintage (where the H5 carries all of them) validates the join on real
data. See ``docs/us-asec-census-person-columns.md`` for the review.

Reviewed columns and their build readers (grep of ``packages/*/src`` and
``tools/`` on 2026-09-23; a column is restored only if a build reader exists):

======================  ======================================================
Column                  Build reader
======================  ======================================================
``NOW_CAID``            ``cps_carried._fill_health_coverage_inputs`` ->
                        ``has_medicaid_health_coverage_at_interview`` (#1412)
``NOW_NONM``            same -> ``has_non_marketplace_direct_purchase_…``
``NOW_CHAMPVA``         same -> ``has_champva_health_coverage_at_interview``
``NOW_MIL``             same -> ``has_tricare_health_coverage_at_interview``
``NOW_VACARE``          same -> ``has_va_health_coverage_at_interview``
``NOW_OTHMT``           same -> ``has_other_means_tested_…_at_interview``
``NOW_IHSFLG``          same -> ``has_indian_health_service_coverage_…``
``NOW_MRKS``            ``cps_carried.reported_subsidized_marketplace_coverage_at_interview``
                        -> ``reported_has_subsidized_marketplace_health_coverage_at_interview`` (#74)
``A_EXPRRP``            ``asec_pool._with_relationship_recode`` (the Census
                        recode instead of the derived fallback);
                        ``microcosm.frame.units.MICROUNIT_REQUIRED_COLUMNS``
                        -> microunit tax-unit head choice;
                        ``acs_transfer._person_head_feature``; the
                        ``optional_household_head`` requirement in
                        ``us_late_producer_registry._transfer_input_inventory``
``PTOTVAL``             ``microcosm.frame.units._is_microunit_optional_column``
                        -> microunit ``_precompute_tax_unit_inputs`` (total
                        money income; a pooled NaN reads as 0)
``A_ENRLW``             same -> microunit ``_is_full_time_student``
``A_FTPT``              same; ``eligibility_inputs``
                        ``derive_us_eligibility_inputs_from_manifest``
                        (``is_full_time_college_student``)
``WEIND``               ``org_wages.derive_us_org_occupation_inputs`` ->
                        ``detailed_industry_recode`` (#719)
``WEMIND``              same -> ``major_industry_recode`` (#719)
======================  ======================================================

The other twelve columns the 2026-08-23 offline fix appended are not
restored; :data:`ASEC_CENSUS_PERSON_COLUMNS_NOT_RESTORED` records why.

``WEIND`` and ``WEMIND`` (industry of the longest job last year, detailed and
major groups) were never in that offline fix: no H5 vintage carries them, not
even 2024, so every vintage gets them from its member.
:data:`ASEC_CENSUS_PERSON_COLUMNS_BEYOND_OFFLINE_FIX` records that. Once they
are restored, two identities that hold in all three pinned members are
checked on the vintage (:func:`_check_work_experience_universe`): ``WEMIND``
is the function :data:`WEIND_TO_WEMIND` of ``WEIND``, and ``WEIND`` carries a
worker code (1--22) exactly where ``WKSWORK > 0``. The second identity is
ASEC-only: an ACS person may carry an industry from a job held one to five
years ago, so the release-time consumer can check only its forward half.

Microcosm #454 adds six columns that every pinned H5 lacks (2024 included),
read by the ``meps_esi_premiums`` stage (:mod:`.esi_premiums`):

======================  ======================================================
Column                  Build reader
======================  ======================================================
``NOW_OWNGRP``          ``esi_premiums._esi_person_codes`` -> the current
                        employment-based policyholder test
``NOW_HIPAID``          same -> employer paid all / some / none of the premium
``NOW_GRPFTYP2``        same -> coverage tier (family / self plus one /
                        self-only)
``NOW_GRPFTYP``         same -> cross-checked against ``NOW_GRPFTYP2``
``PEMLR``               same -> employed at interview
``NOEMP``               same -> employer size band
======================  ======================================================

Their domains are the codes observed in pppub23/24/25/26 (2026-10-10), equal
to the Census API codebooks for survey years 2023-2026 except that the data
also carry ``PEMLR == 0`` (not in universe: children and Armed Forces), which
the codebooks omit.

Microcosm #38 adds ``PERRP``, which every pinned H5 lacks (2024 and 2025
included), read by the ``relationship_inputs`` stage:

======================  ======================================================
Column                  Build reader
======================  ======================================================
``PERRP``               ``relationship_inputs.derive_us_relationship_inputs_
                        from_manifest`` -> ``is_unmarried_partner_of_
                        household_head`` (codes 43, 44, 46 and 47)
======================  ======================================================

Its domain, codes 40--59, is the whole value set of the Census API codebooks
for survey years 2023-2026 (identical labels in all four), and every one of
the four pinned members takes exactly those twenty codes with no blanks
(2026-12-01).

Six more columns, which every pinned H5 lacks too, carry income after a death
and money from people outside the household, read by
:mod:`.survivor_income`:

======================  ======================================================
Column                  Build reader
======================  ======================================================
``FIN_VAL``             ``survivor_income.derive_us_survivor_and_assistance_
                        inputs`` -> ``financial_assistance``
``SRVS_VAL``            ``survivor_income.split_us_survivor_income`` -> the
                        total its two sources are held to
``SUR_SC1``,            same -> ``survivor_benefits``, or on the survey half a
``SUR_SC2``             private pension, a public one or ``estate_income``
``SUR_VAL1``,           same -> the amount of each source
``SUR_VAL2``
======================  ======================================================

The domain of the two source codes, 0 to 10, is the whole value list of the
Census API codebooks for survey years 2024, 2025 and 2026, which agree
(2026-12-25). The four amounts are whole dollars.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from .spm_role_source import (
    ASEC_SPM_ROLE_SOURCES,
    AsecSpmRoleSource,
    _exact_person_keys,
    read_pinned_asec_person_columns,
)

__all__ = [
    "ASEC_CENSUS_PERSON_COLUMNS",
    "ASEC_CENSUS_PERSON_COLUMNS_BEYOND_OFFLINE_FIX",
    "ASEC_CENSUS_PERSON_COLUMNS_NOT_RESTORED",
    "ASEC_CENSUS_PERSON_COLUMN_NAMES",
    "ASEC_CENSUS_PERSON_IDENTITY_COLUMNS",
    "WEIND_TO_WEMIND",
    "WORKER_INDUSTRY_CODES",
    "AsecCensusPersonColumn",
    "AsecCensusPersonColumnsError",
    "restore_asec_census_person_columns",
]


class AsecCensusPersonColumnsError(ValueError):
    """The #720 Census person-column restoration refused its inputs."""


@dataclass(frozen=True)
class AsecCensusPersonColumn:
    """One reviewed Census person column and the build code that reads it."""

    name: str
    #: Census codes the column may take; ``None`` admits any integer
    #: (``PTOTVAL`` is a signed dollar amount).
    domain: frozenset[int] | None
    readers: tuple[str, ...]


_NOW_YES_NO = frozenset({1, 2})
_ENROLLMENT = frozenset({0, 1, 2})
#: ``WEIND``: 0 = not in universe (under 15), 1--21 = civilian industry of the
#: longest job last year, 22 = Armed Forces, 23 = did not work last year (age
#: 15+). ``WEMIND`` aggregates it into 15 major groups (0 = not in universe).
_DETAILED_INDUSTRY_CODES = frozenset(range(24))
_MAJOR_INDUSTRY_CODES = frozenset(range(16))
_WORK_EXPERIENCE_READER = (
    "microcosm.build.us_runtime.org_wages.derive_us_org_occupation_inputs"
)

#: ``WEMIND`` as a function of ``WEIND``, identical in all three pinned person
#: members (pppub23/24/25, 2026-09-24: every ``WEIND`` value co-occurs with
#: exactly one ``WEMIND`` value) and nested as the codebook's major and
#: detailed industry groups are.
WEIND_TO_WEMIND: MappingProxyType[int, int] = MappingProxyType(
    {
        0: 0,
        1: 1,
        2: 2,
        3: 3,
        4: 4,
        5: 4,
        6: 5,
        7: 5,
        8: 6,
        9: 6,
        10: 7,
        11: 8,
        12: 8,
        13: 9,
        14: 9,
        15: 10,
        16: 10,
        17: 11,
        18: 11,
        19: 12,
        20: 12,
        21: 13,
        22: 14,
        23: 15,
    }
)
#: Civilian WEIND industry groups 1--21 and Armed Forces group 22.
WORKER_INDUSTRY_CODES: tuple[int, ...] = tuple(range(1, 23))
_ESI_READER = "microcosm.build.us_runtime.esi_premiums._esi_person_codes"
_SURVIVOR_SOURCE_COLUMNS = (
    "microcosm.build.us_runtime.survivor_income."
    "US_SURVIVOR_AND_ASSISTANCE_SOURCE_COLUMNS"
)
#: ``SUR_SC1`` and ``SUR_SC2``: 0 = none or not in universe, 1--10 the source.
_SURVIVOR_SOURCE_CODES = frozenset(range(11))

_HEALTH_COVERAGE_READER = (
    "microcosm.build.us_runtime.cps_carried._fill_health_coverage_inputs"
)
_MICROUNIT_OPTIONAL_READER = (
    "microcosm.frame.units._is_microunit_optional_column (passes it to microunit)"
)

#: The reviewed restoration set, in the order columns are appended. Domains are
#: the Census codes observed in the pinned person members pppub23/24/25
#: (2026-09-23); pppub26 (income year 2025) falls inside every one of them
#: (2026-09-27). ``A_EXPRRP`` has no code 6 in the Census codebook or the data.
#: The six #454 columns were observed in pppub23/24/25/26 on 2026-10-10, and
#: ``PERRP`` (#38) in pppub23/24/25/26 on 2026-12-01. The survivor source codes
#: are the Census codebooks' (2026-12-25).
ASEC_CENSUS_PERSON_COLUMNS: tuple[AsecCensusPersonColumn, ...] = (
    AsecCensusPersonColumn(
        "NOW_CAID",
        _NOW_YES_NO,
        (f"{_HEALTH_COVERAGE_READER} -> has_medicaid_health_coverage_at_interview",),
    ),
    AsecCensusPersonColumn(
        "NOW_NONM",
        _NOW_YES_NO,
        (
            f"{_HEALTH_COVERAGE_READER} -> "
            "has_non_marketplace_direct_purchase_health_coverage_at_interview",
        ),
    ),
    AsecCensusPersonColumn(
        "NOW_CHAMPVA",
        _NOW_YES_NO,
        (f"{_HEALTH_COVERAGE_READER} -> has_champva_health_coverage_at_interview",),
    ),
    AsecCensusPersonColumn(
        "NOW_MIL",
        _NOW_YES_NO,
        (f"{_HEALTH_COVERAGE_READER} -> has_tricare_health_coverage_at_interview",),
    ),
    AsecCensusPersonColumn(
        "NOW_VACARE",
        _NOW_YES_NO,
        (f"{_HEALTH_COVERAGE_READER} -> has_va_health_coverage_at_interview",),
    ),
    AsecCensusPersonColumn(
        "NOW_OTHMT",
        _NOW_YES_NO,
        (
            f"{_HEALTH_COVERAGE_READER} -> "
            "has_other_means_tested_health_coverage_at_interview",
        ),
    ),
    AsecCensusPersonColumn(
        "NOW_IHSFLG",
        _NOW_YES_NO,
        (
            f"{_HEALTH_COVERAGE_READER} -> "
            "has_indian_health_service_coverage_at_interview",
        ),
    ),
    AsecCensusPersonColumn(
        "NOW_MRKS",
        _NOW_YES_NO,
        (
            "microcosm.build.us_runtime.cps_carried."
            "reported_subsidized_marketplace_coverage_at_interview -> "
            "reported_has_subsidized_marketplace_health_coverage_at_interview (#74)",
        ),
    ),
    AsecCensusPersonColumn(
        "A_EXPRRP",
        frozenset({1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14}),
        (
            "microcosm.build.us_runtime.asec_pool._with_relationship_recode "
            "(source recode instead of the line/spouse/parent fallback)",
            "microcosm.frame.units.MICROUNIT_REQUIRED_COLUMNS -> "
            "microunit.tax_unit_construction._prepare_household_people "
            "(relationship code for the tax-unit head choice)",
            "microcosm.build.us_runtime.acs_transfer._person_head_feature",
            "microcosm.build.us_runtime.us_late_producer_registry."
            "_transfer_input_inventory (optional_household_head)",
        ),
    ),
    AsecCensusPersonColumn(
        "PTOTVAL",
        None,
        (
            _MICROUNIT_OPTIONAL_READER,
            "microunit.tax_unit_construction._precompute_tax_unit_inputs "
            "(total money income; a pooled NaN reads as 0)",
        ),
    ),
    AsecCensusPersonColumn(
        "A_ENRLW",
        _ENROLLMENT,
        (
            _MICROUNIT_OPTIONAL_READER,
            "microunit.tax_unit_construction._is_full_time_student",
        ),
    ),
    AsecCensusPersonColumn(
        "A_FTPT",
        _ENROLLMENT,
        (
            _MICROUNIT_OPTIONAL_READER,
            "microunit.tax_unit_construction._is_full_time_student",
            "microcosm.build.us_runtime.eligibility_inputs."
            "derive_us_eligibility_inputs_from_manifest "
            "(is_full_time_college_student <- A_HSCOL == 2 & A_FTPT == 1)",
        ),
    ),
    AsecCensusPersonColumn(
        "WEIND",
        _DETAILED_INDUSTRY_CODES,
        (f"{_WORK_EXPERIENCE_READER} -> detailed_industry_recode",),
    ),
    AsecCensusPersonColumn(
        "WEMIND",
        _MAJOR_INDUSTRY_CODES,
        (f"{_WORK_EXPERIENCE_READER} -> major_industry_recode",),
    ),
    # Microcosm #454: the meps_esi_premiums stage's universe, tier, payment
    # status, employment and employer-size fields.
    AsecCensusPersonColumn(
        "NOW_OWNGRP",
        frozenset({0, 1, 2}),
        (f"{_ESI_READER} (current employment-based policyholder, 1 = yes)",),
    ),
    AsecCensusPersonColumn(
        "NOW_HIPAID",
        frozenset({0, 1, 2, 3}),
        (f"{_ESI_READER} (employer paid all / some / none of the premium)",),
    ),
    AsecCensusPersonColumn(
        "NOW_GRPFTYP",
        frozenset({0, 1, 2}),
        (f"{_ESI_READER} (family / self-only, checked against NOW_GRPFTYP2)",),
    ),
    AsecCensusPersonColumn(
        "NOW_GRPFTYP2",
        frozenset({0, 1, 2, 3}),
        (f"{_ESI_READER} (family / self plus one / self-only coverage tier)",),
    ),
    AsecCensusPersonColumn(
        "PEMLR",
        frozenset(range(8)),
        (f"{_ESI_READER} (employed at interview: codes 1 and 2)",),
    ),
    AsecCensusPersonColumn(
        "NOEMP",
        frozenset(range(7)),
        (f"{_ESI_READER} (employer size: under 50 = codes 1-2, 50+ = 3-6)",),
    ),
    # Microcosm #38: the expanded relationship to the reference person, the
    # only input of the unmarried-partner flag.
    AsecCensusPersonColumn(
        "PERRP",
        frozenset(range(40, 60)),
        (
            "microcosm.build.us_runtime.relationship_inputs."
            "derive_us_relationship_inputs_from_manifest "
            "(is_unmarried_partner_of_household_head <- PERRP in {43, 44, 46, 47})",
            "microcosm.build.us_runtime.relationship_inputs."
            "US_RELATIONSHIP_INPUTS_REQUIRED_SOURCE_COLUMNS",
        ),
    ),
    # Income after a death, by source, and money from outside the household.
    AsecCensusPersonColumn(
        "FIN_VAL",
        None,
        (f"{_SURVIVOR_SOURCE_COLUMNS} (financial_assistance)",),
    ),
    AsecCensusPersonColumn(
        "SRVS_VAL",
        None,
        (f"{_SURVIVOR_SOURCE_COLUMNS} (the total of the two sources)",),
    ),
    AsecCensusPersonColumn(
        "SUR_SC1",
        _SURVIVOR_SOURCE_CODES,
        (f"{_SURVIVOR_SOURCE_COLUMNS} (what the first source is)",),
    ),
    AsecCensusPersonColumn(
        "SUR_SC2",
        _SURVIVOR_SOURCE_CODES,
        (f"{_SURVIVOR_SOURCE_COLUMNS} (what the second source is)",),
    ),
    AsecCensusPersonColumn(
        "SUR_VAL1",
        None,
        (f"{_SURVIVOR_SOURCE_COLUMNS} (the first source's amount)",),
    ),
    AsecCensusPersonColumn(
        "SUR_VAL2",
        None,
        (f"{_SURVIVOR_SOURCE_COLUMNS} (the second source's amount)",),
    ),
)
ASEC_CENSUS_PERSON_COLUMN_NAMES: tuple[str, ...] = tuple(
    column.name for column in ASEC_CENSUS_PERSON_COLUMNS
)

_UNREAD = (
    "No build reader: no code under packages/*/src or tools/ reads it "
    "(2026-09-23), so restoring it would only widen the exported person table."
)
_SELF_CHECK = (
    "Read only as an optional cross-check by the SPM role derivation "
    "(spm_role_source._OPTIONAL_RAW_CHECKS), which reads this same pinned member "
    "itself and derives the role from it, not from the frame; restoring it from "
    "that member would make the check compare the member with itself. #38's "
    "unmarried-partner flag reads PERRP alone, so it does not need this column."
)

#: Columns the 2026-08-23 offline fix (``receipt_720.json``) appended that this
#: restoration deliberately leaves out, and why. ``CENSUS_TAX_ID`` was never
#: appended: it is extractor-derived and absent from the Census files.
ASEC_CENSUS_PERSON_COLUMNS_NOT_RESTORED: MappingProxyType[str, str] = MappingProxyType(
    {
        "NOW_COV": _UNREAD,
        "NOW_DIR": _UNREAD,
        "NOW_MCAID": (
            "Superseded by NOW_CAID (microcosm#1412): NOW_MCAID is a Census "
            "recode combining Medicaid (NOW_CAID), CHIP (NOW_PCHIP) and other "
            "means-tested coverage (NOW_OTHMT). "
            "cps_carried._fill_health_coverage_inputs reads NOW_CAID instead "
            "and refuses rows carrying NOW_MCAID without NOW_CAID."
        ),
        "NOW_MCARE": _UNREAD,
        "NOW_MRKUN": (
            "Carried on 2024/2025 ASEC; on 2023 ASEC where NOW_MRKUN is absent, "
            "cps_carried.reported_unsubsidized_marketplace_coverage_at_interview "
            "recovers the exact Census identity (NOW_MRK == 1 & NOW_MRKS == 2) "
            "from the already-restored NOW_MRKS and "
            "has_marketplace_health_coverage_at_interview columns."
        ),
        "NOW_PCHIP": _UNREAD,
        "NOW_PRIV": _UNREAD,
        "NOW_PUB": _UNREAD,
        "A_FAMTYP": _SELF_CHECK,
        "A_FAMREL": _SELF_CHECK,
        "PECOHAB": _SELF_CHECK,
        "LKWEEKS": (
            "Already restored for income year 2022, the only vintage lacking it, "
            "by weeks_unemployed.fill_asec_2022_weeks_unemployed_source from the "
            "same pinned pppub23.csv (asecpub23csv.zip d2e00025…) before its only "
            "reader; census_cps_2023.h5 and census_cps_2024.h5 carry it."
        ),
    }
)

#: Reviewed columns that the 2026-08-23 offline fix never appended, and why
#: they are restored anyway.
ASEC_CENSUS_PERSON_COLUMNS_BEYOND_OFFLINE_FIX: MappingProxyType[str, str] = (
    MappingProxyType(
        {
            column: (
                "Industry of the longest job last year (#719): the county-file "
                "person schema carries industry with occupation (POCCU2) on "
                "every record. No H5 vintage carries it, not even 2024, so "
                "every vintage restores it from its pinned member."
            )
            for column in ("WEIND", "WEMIND")
        }
    )
)

#: Census identity carried by both the H5 and the person member. After the
#: PERIDNUM join each must agree row for row, so a join that pairs the wrong
#: people cannot pass on a coincidence of keys.
ASEC_CENSUS_PERSON_IDENTITY_COLUMNS: tuple[str, ...] = (
    "PH_SEQ",
    "P_SEQ",
    "A_LINENO",
    "A_AGE",
)

_JOIN_KEY = "PERIDNUM"
_EXAMPLES = 5


def _refuse(message: str) -> None:
    raise AsecCensusPersonColumnsError(message)


def _is_integer(values: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(values) and not pd.api.types.is_bool_dtype(
        values
    )


def _examples(values: pd.Series | pd.Index) -> list[str]:
    return [str(value) for value in list(values)[:_EXAMPLES]]


def _resolve_pin(income_year: int, pin: AsecSpmRoleSource | None) -> AsecSpmRoleSource:
    if pin is None:
        pin = ASEC_SPM_ROLE_SOURCES.get(income_year)
        if pin is None:
            _refuse(
                "No pinned Census ASEC person source covers income year "
                f"{income_year}; pinned income years: "
                f"{sorted(ASEC_SPM_ROLE_SOURCES)}."
            )
    if pin.income_year != income_year or pin.survey_year != income_year + 1:
        _refuse(
            f"Census ASEC person pin is for income year {pin.income_year} (survey "
            f"{pin.survey_year}); the H5 input is income year {income_year}."
        )
    return pin


def _read_member(
    path: Path, pin: AsecSpmRoleSource, label: str
) -> tuple[pd.DataFrame, str]:
    columns = (_JOIN_KEY, *ASEC_CENSUS_PERSON_IDENTITY_COLUMNS)
    columns += ASEC_CENSUS_PERSON_COLUMN_NAMES
    try:
        source, form = read_pinned_asec_person_columns(path, pin, label, columns)
    except ValueError as error:
        # Pin mismatches (already labelled) and a member header missing a
        # reviewed column (pandas' usecols message, unlabelled).
        message = str(error)
        raise AsecCensusPersonColumnsError(
            message if message.startswith(label) else f"{label}: {message}"
        ) from error
    if len(source) != pin.persons:
        _refuse(f"{label} holds {len(source)} persons; the pin records {pin.persons}.")
    for column in columns[1:]:
        if not _is_integer(source[column]):
            _refuse(
                f"{label} column {column} parsed as {source[column].dtype}, not "
                "integer: the member has blank, fractional or text values there."
            )
    for spec in ASEC_CENSUS_PERSON_COLUMNS:
        if spec.domain is None:
            continue
        outside = ~source[spec.name].isin(spec.domain)
        if outside.any():
            _refuse(
                f"{label} column {spec.name} has {int(outside.sum())} values "
                f"outside its reviewed Census codes {sorted(spec.domain)}, e.g. "
                f"{_examples(source.loc[outside, spec.name].drop_duplicates())}."
            )
    return source, form


def _one_to_one_positions(
    h5_keys: pd.Series, source_keys: pd.Series, *, h5_label: str, label: str
) -> np.ndarray:
    """Positions of each H5 person's archive row; refuse anything not a bijection."""

    for side, keys in ((h5_label, h5_keys), (label, source_keys)):
        duplicated = keys.duplicated(keep=False)
        if duplicated.any():
            _refuse(
                f"{side} repeats {int(duplicated.sum())} PERIDNUM rows, e.g. "
                f"{_examples(keys[duplicated].drop_duplicates())}; the join must "
                "be one-to-one."
            )
    source_index = pd.Index(source_keys)
    positions = source_index.get_indexer(h5_keys)
    missing = positions < 0
    if missing.any():
        _refuse(
            f"{int(missing.sum())} {h5_label} persons have no row in {label}, e.g. "
            f"PERIDNUM {_examples(h5_keys[missing])}; the join must be total."
        )
    extra = ~source_index.isin(h5_keys)
    if extra.any():
        _refuse(
            f"{int(extra.sum())} {label} persons are absent from {h5_label}, e.g. "
            f"PERIDNUM {_examples(source_keys[extra])}; the H5 must be the complete "
            "person universe of its Census member."
        )
    return positions


def _value_summary(spec: AsecCensusPersonColumn, values: pd.Series) -> dict[str, int]:
    if spec.domain is None:
        return {
            "nonzero_rows": int(values.ne(0).sum()),
            "negative_rows": int(values.lt(0).sum()),
        }
    counts = values.value_counts()
    return {str(code): int(counts.get(code, 0)) for code in sorted(spec.domain)}


def _check_work_experience_universe(
    table: pd.DataFrame, h5_label: str
) -> dict[str, object]:
    """Check the ASEC work-experience identities on one restored vintage."""

    detailed = table["WEIND"].to_numpy(dtype=np.int64)
    major = table["WEMIND"].to_numpy(dtype=np.int64)
    expected_major = np.array([WEIND_TO_WEMIND[code] for code in detailed])
    mismatch = major != expected_major
    if mismatch.any():
        _refuse(
            f"{h5_label} WEMIND disagrees with the major group of WEIND on "
            f"{int(mismatch.sum())} rows; the join paired the wrong people or "
            "the member changed its industry recodes."
        )
    record: dict[str, object] = {"weind_to_wemind_rows_verified": len(table)}
    if "WKSWORK" not in table.columns:
        record["worker_code_iff_weeks_worked"] = "not checked: H5 lacks WKSWORK"
        return record
    weeks = pd.to_numeric(table["WKSWORK"], errors="coerce")
    if weeks.isna().any():
        _refuse(f"{h5_label} WKSWORK has missing or non-numeric values.")
    worker = np.isin(detailed, WORKER_INDUSTRY_CODES)
    disagree = worker != weeks.gt(0).to_numpy()
    if disagree.any():
        _refuse(
            f"{h5_label} WEIND carries a worker code (1--22) where WKSWORK is "
            f"not positive, or the reverse, on {int(disagree.sum())} rows."
        )
    record["worker_code_iff_weeks_worked"] = "verified"
    record["worker_rows"] = int(worker.sum())
    return record


def restore_asec_census_person_columns(
    person: pd.DataFrame,
    *,
    income_year: int,
    source_path: str | Path,
    pin: AsecSpmRoleSource | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Append the reviewed Census person columns one ASEC H5 input lacks.

    ``person`` is one vintage's complete raw person table as read from its
    pinned H5 (before pooling or any smoke-household limit). ``source_path``
    is that income year's pinned Census person file: the official archive or
    its extracted CSV, verified against ``pin`` (default:
    :data:`.spm_role_source.ASEC_SPM_ROLE_SOURCES` for ``income_year``; an
    explicit pin is for synthetic tests).

    Refuses, with :class:`AsecCensusPersonColumnsError`, when the H5 lacks the
    join key or an identity column; when the archive or member fails its pins
    or its person count; when a member column is not integer or leaves its
    reviewed Census codes; when either side repeats a ``PERIDNUM``, an H5
    person has no member row, or a member person is absent from the H5; when
    ``PH_SEQ``/``P_SEQ``/``A_LINENO``/``A_AGE`` disagree after the join; and
    when a reviewed column the H5 already carries is not integer or differs
    from the member on any row; and when ``WEMIND`` is not the major group of
    ``WEIND``, or (where the H5 carries ``WKSWORK``) ``WEIND`` holds a worker
    code on a row without positive weeks worked or the reverse. A column the
    H5 carries is never overwritten.
    New columns are appended as ``int64`` after the H5's own, in reviewed
    order; every H5 column keeps its position, dtype and values (checked).

    Returns the widened table and a JSON-ready provenance record.
    """

    pin = _resolve_pin(int(income_year), pin)
    label = f"ASEC {pin.survey_year} Census person member {pin.member}"
    h5_label = f"income-year {income_year} ASEC H5 person table"
    required = (_JOIN_KEY, *ASEC_CENSUS_PERSON_IDENTITY_COLUMNS)
    missing_columns = [column for column in required if column not in person.columns]
    if missing_columns:
        _refuse(f"{h5_label} lacks join/identity column(s) {missing_columns}.")
    if person.columns.duplicated().any():
        _refuse(f"{h5_label} repeats column names; cannot append by name.")
    if not person.index.is_unique:
        _refuse(f"{h5_label} has a repeated row index; cannot append by row.")

    path = Path(source_path).expanduser()
    source, form = _read_member(path, pin, label)
    try:
        h5_keys = _exact_person_keys(person[_JOIN_KEY], h5_label).reset_index(drop=True)
        source_keys = _exact_person_keys(source[_JOIN_KEY], label).reset_index(
            drop=True
        )
    except ValueError as error:
        raise AsecCensusPersonColumnsError(str(error)) from error
    positions = _one_to_one_positions(
        h5_keys, source_keys, h5_label=h5_label, label=label
    )
    aligned = source.iloc[positions].reset_index(drop=True)
    if not np.array_equal(source_keys.to_numpy()[positions], h5_keys.to_numpy()):
        _refuse(f"{label} rows did not align to {h5_label} by PERIDNUM.")

    for column in ASEC_CENSUS_PERSON_IDENTITY_COLUMNS:
        if not _is_integer(person[column]) or person[column].isna().any():
            _refuse(
                f"{h5_label} identity column {column} is {person[column].dtype}, "
                "not integer."
            )
        disagree = person[column].to_numpy() != aligned[column].to_numpy()
        if disagree.any():
            _refuse(
                f"{h5_label} {column} disagrees with {label} on "
                f"{int(disagree.sum())} PERIDNUM-joined rows, e.g. PERIDNUM "
                f"{_examples(h5_keys[disagree])}."
            )

    added: dict[str, np.ndarray] = {}
    verified: list[str] = []
    values: dict[str, dict[str, int]] = {}
    for spec in ASEC_CENSUS_PERSON_COLUMNS:
        member_values = aligned[spec.name].to_numpy(dtype=np.int64)
        if spec.name in person.columns:
            carried = person[spec.name]
            if not _is_integer(carried) or carried.isna().any():
                _refuse(
                    f"{h5_label} already carries {spec.name} as {carried.dtype} "
                    "(missing or non-integer values); it cannot be verified "
                    "against the Census member and is never overwritten."
                )
            disagree = carried.to_numpy() != member_values
            if disagree.any():
                _refuse(
                    f"{h5_label} {spec.name} disagrees with {label} on "
                    f"{int(disagree.sum())} PERIDNUM-joined rows, e.g. PERIDNUM "
                    f"{_examples(h5_keys[disagree])}."
                )
            verified.append(spec.name)
        else:
            added[spec.name] = member_values
        values[spec.name] = _value_summary(spec, pd.Series(member_values))

    result = pd.concat(
        [person, pd.DataFrame(added, index=person.index)],
        axis=1,
    )
    width = len(person.columns)
    unchanged = (
        result.index.equals(person.index)
        and list(result.columns[:width]) == list(person.columns)
        and list(result.columns[width:]) == list(added)
        and all(
            result[column].dtype == person[column].dtype
            and result[column].equals(person[column])
            for column in person.columns
        )
    )
    if not unchanged:
        _refuse(f"Restoring Census columns changed an existing {h5_label} column.")
    work_experience = _check_work_experience_universe(result, h5_label)

    return result, {
        "operation": "exact_source_join",
        "join_key": "PERIDNUM (exact 22-digit string), one-to-one and total",
        "income_year": pin.income_year,
        "survey_year": pin.survey_year,
        "source_path": str(path.resolve()),
        "source_form": form,
        "official_archive_url": pin.official_archive_url,
        "archive_sha256": pin.archive_sha256,
        "member": pin.member,
        "member_sha256": pin.csv_sha256,
        "member_size_bytes": pin.csv_size_bytes,
        "h5_person_rows": len(person),
        "member_person_rows": len(source),
        "joined_person_rows": len(aligned),
        "identity_columns_verified_equal": list(ASEC_CENSUS_PERSON_IDENTITY_COLUMNS),
        "reviewed_columns": list(ASEC_CENSUS_PERSON_COLUMN_NAMES),
        "columns_added": list(added),
        "columns_verified_equal": verified,
        "member_values": values,
        "work_experience_universe": work_experience,
    }
