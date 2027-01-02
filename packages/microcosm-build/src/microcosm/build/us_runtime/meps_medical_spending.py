"""Medical spending by payer for US person records, from the MEPS Household Component.

The Medical Expenditure Panel Survey's household component (MEPS-HC) is the
public survey that records what each payer paid for each person's care. This
stage gives every person record of a US build one donor from the 2024
full-year file (HC-256) and copies the donor's six payer amounts.

**Auxiliary, not engine input.** PolicyEngine-US reads none of these amounts.
It prices Medicaid by formula from state and eligibility-group averages, and
its out-of-pocket input comes from the CPS ASEC itself. The stage therefore
returns a separate table keyed by ``person_id`` and never touches a build's
columns. ``docs/us-meps-medical-spending.md`` names the consumer, or the lack
of one, for each output.

**Whole donors.** A person takes all six amounts from one MEPS respondent, so
the payers sum to the total and keep their joint distribution. Amounts stay at
MEPS level: MEPS undercounts the national accounts, and
:func:`payer_age_table` with the pinned anchors measures by how much.

**Predictors.** Donors and recipients match on coverage during the year, age,
disability, SSI receipt and fair or poor health. A donor's are its values in the
MEPS public file. A recipient's Medicaid, CHIP, Medicare, Marketplace coverage and SSI are what
PolicyEngine-US calculates for the build (:data:`CALCULATED_COVERAGE`), so a person
takes the spending of someone with the coverage the model gives them. The match never
reads what the person told the CPS about those programs.
The rest are inputs PolicyEngine-US does not calculate, such as employer coverage,
age and health. They come from the pinned Census ASEC person files by exact
``PERIDNUM``, because a build lacks health status and some calendar-year items.
``tools/build_us_calculated_health_coverage.py`` runs the engine and writes the
calculated table; this module only reads it.

**Draw.** A recipient draws from the MEPS respondents in its cell with
probability proportional to the MEPS weight. Cells with fewer than
:data:`MINIMUM_DONORS` respondents first pool with each other, one rung of
:data:`CELL_LADDER` at a time. Small cells are mostly sick people, and pooling
them with everyone who shares their coverage and age would dilute their
spending. A person whose pooled small cells still hold too few donors falls back
to the full cells, which are healthier on average, so some dilution returns.
Coverage never gives way. The draw is keyed on the person's ``(source_year,
PERIDNUM)``, so support clones of one respondent with the same predictors agree and
row order does not matter. Clones whose incomes differ can get different calculated
coverage, and then draw from different cells.

**Keep the result private.** Each row holds one MEPS respondent's amounts. The
table, or any file with its rows, must not go into a public repository, release
or pull request. Publish group results only. Never join National Health
Interview Survey records to HC-256 or to this table.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.spm_role_source import (
    ASEC_SPM_ROLE_SOURCES,
    AsecSpmRoleSource,
    read_pinned_asec_person_columns,
)

__all__ = [
    "AGE_GROUPS",
    "ASEC_PREDICTOR_COLUMNS",
    "CALCULATED_COLUMNS",
    "CALCULATED_COVERAGE",
    "CALCULATED_COVERAGE_FILE",
    "CALCULATED_COVERAGE_RECEIPT",
    "CELL_LADDER",
    "MEPS_HC_2024",
    "MARKETPLACE_COLUMN",
    "MINIMUM_DONORS",
    "MINIMUM_REPORTED_RESPONDENTS",
    "PAYER_COLUMNS",
    "PREDICTORS",
    "SPENDING_COLUMNS",
    "TOTAL_COLUMN",
    "DonorCells",
    "MepsPublicFile",
    "asec_medical_spending_predictors",
    "donor_cells",
    "expected_medical_spending",
    "fetch_meps_public_file",
    "impute_meps_medical_spending",
    "load_medical_spending_anchors",
    "load_meps_medical_spending_donors",
    "medicaid_eligibility_group",
    "meps_medical_spending_donors",
    "national_accounts_by_age",
    "national_accounts_in_meps_scope",
    "payer_age_table",
    "person_medical_spending_predictors",
    "read_calculated_coverage",
]


@dataclass(frozen=True)
class MepsPublicFile:
    """Pinned identity of one MEPS public-use Stata file."""

    name: str
    year: int
    url: str
    zip_sha256: str
    member: str
    member_sha256: str
    rows: int


MEPS_HC_2024 = MepsPublicFile(
    name="HC-256",
    year=2024,
    url="https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip",
    zip_sha256="81a14caebc57fe3eb71b0e47bea7c113091d756e09c4c1b95c74e309da78aca5",
    member="h256.dta",
    member_sha256="b87ef02472bc9118d8efd6b59adfb51f73496ca0b475d8cf224203d48966d151",
    rows=19_140,
)

TOTAL_COLUMN = "meps_medical_spending"
#: Output column -> the HC-256 source-of-payment totals it sums. MEPS counts
#: CHIP as Medicaid. "Other" is TRICARE, VA, other federal, state and local,
#: workers' compensation and other sources.
PAYER_COLUMNS: dict[str, tuple[str, ...]] = {
    "meps_out_of_pocket_medical_spending": ("TOTSLF24",),
    "meps_private_paid_medical_spending": ("TOTPRV24",),
    "meps_medicare_paid_medical_spending": ("TOTMCR24",),
    "meps_medicaid_paid_medical_spending": ("TOTMCD24",),
    "meps_other_paid_medical_spending": (
        "TOTTRI24",
        "TOTVA24",
        "TOTOFD24",
        "TOTSTL24",
        "TOTWCP24",
        "TOTOSR24",
    ),
}
SPENDING_COLUMNS: tuple[str, ...] = (*PAYER_COLUMNS, TOTAL_COLUMN)

#: What a donor and a recipient are matched on. ``coverage`` is a bit sum:
#: 1 private (employer or direct purchase), 2 Medicare, 4 Medicaid or CHIP.
#: With none of the three, 8 is TRICARE, CHAMPVA or VA care, 16 is another
#: public program without those, and 0 is no coverage. Under 19, Medicare is too rare
#: to define a class: it counts only when it is the sole coverage, and then as
#: Medicaid.
PREDICTORS: tuple[str, ...] = (
    "coverage",
    "age_band",
    "age_third",
    "disabled",
    "ssi",
    "poor_health",
)
CELL_LADDER: tuple[tuple[str, ...], ...] = (
    ("coverage", "age_band", "disabled", "ssi", "poor_health"),
    ("coverage", "age_third", "disabled", "ssi", "poor_health"),
    ("coverage", "age_third", "poor_health"),
    ("coverage", "age_third"),
    ("coverage",),
)
MINIMUM_DONORS = 20
#: AHRQ's least sample for a published MEPS estimate, counted here over the
#: respondents with a positive amount, which is stricter than AHRQ asks.
#: https://meps.ahrq.gov/survey_comp/precision_guidelines.shtml
MINIMUM_REPORTED_RESPONDENTS = 60
#: Within this factor, no donor's share is lost to rounding.
_WEIGHT_RANGE = 1e9
_AGE_BAND_STARTS = (1, 6, 13, 19, 26, 35, 45, 55, 65, 75, 85)
_AGE_THIRD_STARTS = (19, 65)
#: The CPS asks about difficulties from this age. SSI counts from it too: MEPS has 42
#: younger respondents with SSI, spread over three age bands.
_ADULT_ITEM_AGE = 15
_ADULT_COVERAGE_AGE = 19
#: HC-256 rounds each of its ten payer amounts and the total to whole dollars.
_ROUNDING_TOLERANCE = 5.5
_DRAW_SALT = "us_meps_medical_spending"

_MEPS_DIFFICULTIES = (
    "DFHEAR42",
    "DFSEE42",
    "DFCOG42",
    "DFWLKC42",
    "DFDRSB42",
    "DFERND42",
)
#: Self-rated health, latest round first.
_MEPS_HEALTH = ("RTHLTH53", "RTHLTH42", "RTHLTH31")
_MEPS_COVERAGE = ("PRVEV24", "MCREV24", "MCDEV24", "TRIEV24", "VAEV24", "GVAEV24")
_MEPS_COLUMNS: tuple[str, ...] = (
    "DUPERSID",
    "PERWT24F",
    "VARSTR",
    "VARPSU",
    "AGELAST",
    "SEX",
    "SSIP24X",
    "TOTEXP24",
    *_MEPS_COVERAGE,
    *_MEPS_DIFFICULTIES,
    *_MEPS_HEALTH,
    *(source for sources in PAYER_COLUMNS.values() for source in sources),
)

#: What PolicyEngine-US calculates, as predictor -> the variables that give it.
#: A person has it in the year if any of them is above 0. All are true or false
#: except ``ssi``, which is dollars a year. ``person_receives_aca`` is a Marketplace
#: plan held by someone eligible for the premium tax credit, even a credit of $0. It
#: leaves out children whose plan costs nothing extra, because insurers charge for the
#: three oldest only; ``aca_enrollee_without_premium``, which the tool derives, adds
#: them. Colorado's OmniSalud is a private plan. The Basic Health Program and Healthier
#: Oregon are managed care run by the state. MEPS edits such coverage to Medicaid when
#: the member pays no premium, so this approximates it for members who pay one.
CALCULATED_COVERAGE: dict[str, tuple[str, ...]] = {
    "medicaid": (
        "medicaid_enrolled",
        "chip_enrolled",
        "basic_health_program_enrolled",
        "or_healthier_oregon_eligible",
    ),
    "medicare": ("medicare_enrolled",),
    "marketplace": (
        "person_receives_aca",
        "aca_enrollee_without_premium",
        "co_omnisalud_eligible",
    ),
    "ssi": ("ssi",),
}
CALCULATED_COLUMNS: tuple[str, ...] = tuple(
    column for columns in CALCULATED_COVERAGE.values() for column in columns
)
#: Whether the person has any Marketplace plan, full-price ones included. Present only
#: for a build that carries the take-up flag for full-price plans; then it replaces
#: the CPS item ``MRKUN``.
MARKETPLACE_COLUMN = "marketplace_enrolled"
CALCULATED_COVERAGE_FILE = "calculated_health_coverage.parquet"
CALCULATED_COVERAGE_RECEIPT = "calculated_health_coverage_receipt.json"

#: Coverage PolicyEngine-US takes as given, as calendar-year item -> the
#: at-interview item that stands in for a person born after the calendar year, whom
#: the ASEC codes 0. ``MRKUN`` is a full-price Marketplace plan and ``NONM`` a plan
#: bought directly off the Marketplace.
_ASEC_COVERAGE: dict[str, str] = {
    "GRP": "NOW_GRP",
    "MRKUN": "NOW_MRKUN",
    "NONM": "NOW_NONM",
    "MIL": "NOW_MIL",
    "CHAMPVA": "NOW_CHAMPVA",
    "VACARE": "NOW_VACARE",
    "OTHMT": "NOW_OTHMT",
}
_ASEC_DIFFICULTIES = (
    "PEDISDRS",
    "PEDISEAR",
    "PEDISEYE",
    "PEDISOUT",
    "PEDISPHY",
    "PEDISREM",
)
#: ASEC identity column -> the build's column that must equal it.
_ASEC_IDENTITY: dict[str, str] = {
    "PH_SEQ": "source_household_id",
    "P_SEQ": "P_SEQ",
    "A_LINENO": "A_LINENO",
    "A_AGE": "A_AGE",
}
ASEC_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "PERIDNUM",
    *_ASEC_IDENTITY,
    "HEA",
    *_ASEC_COVERAGE,
    *_ASEC_COVERAGE.values(),
    *_ASEC_DIFFICULTIES,
)

#: National Health Expenditure age groups, as (label, first age).
AGE_GROUPS: tuple[tuple[str, int], ...] = (
    ("0-18", 0),
    ("19-44", 19),
    ("45-64", 45),
    ("65-84", 65),
    ("85+", 85),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    _require(not missing, f"{label} is missing columns {missing}.")


def _require_codes(values: pd.Series, codes: Sequence[int], label: str) -> None:
    bad = sorted(set(values[~values.isin(codes)].tolist()), key=str)[:5]
    _require(not bad, f"{label} has codes outside {tuple(codes)}: {bad}.")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# --- Donors -----------------------------------------------------------------


def fetch_meps_public_file(
    public_file: MepsPublicFile = MEPS_HC_2024,
    *,
    source: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return the verified Stata member, reading ``source`` or downloading the zip.

    The zip and its member must both match their pinned SHA-256. A cached
    member that matches is reused without a network call.
    """

    root = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path.home() / ".cache" / "microcosm" / "meps"
    )
    target = root / public_file.member
    if target.is_file() and _sha256(target.read_bytes()) == public_file.member_sha256:
        return target
    if source is not None:
        payload = Path(source).expanduser().read_bytes()
    else:
        request = urllib.request.Request(
            public_file.url, headers={"User-Agent": "Mozilla/5.0 (compatible)"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            payload = response.read()
    _require(
        _sha256(payload) == public_file.zip_sha256,
        f"MEPS {public_file.name} archive SHA-256 mismatch.",
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        member = archive.read(public_file.member)
    _require(
        _sha256(member) == public_file.member_sha256,
        f"MEPS {public_file.name} member SHA-256 mismatch.",
    )
    root.mkdir(parents=True, exist_ok=True)
    target.write_bytes(member)
    return target


def load_meps_medical_spending_donors(
    path: str | Path, public_file: MepsPublicFile = MEPS_HC_2024
) -> pd.DataFrame:
    """Read the pinned Stata member and build the donor table."""

    payload = Path(path).read_bytes()
    _require(
        _sha256(payload) == public_file.member_sha256,
        f"MEPS {public_file.name} member SHA-256 mismatch.",
    )
    raw = pd.read_stata(
        io.BytesIO(payload), columns=list(_MEPS_COLUMNS), convert_categoricals=False
    )
    _require(
        len(raw) == public_file.rows,
        f"MEPS {public_file.name} has {len(raw)} rows, expected {public_file.rows}.",
    )
    return meps_medical_spending_donors(raw)


def meps_medical_spending_donors(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn HC-256 person rows into donors: weight, predictors and payer amounts.

    Respondents with no 2024 person weight are out of the survey's population
    and are dropped.
    """

    _require_columns(raw, _MEPS_COLUMNS, "MEPS person file")
    raw = raw.loc[raw.PERWT24F.gt(0)].reset_index(drop=True)
    _require(len(raw) > 0, "MEPS person file has no positive-weight respondent.")
    for column in _MEPS_COVERAGE:
        _require_codes(raw[column], (1, 2), f"MEPS {column}")
    _require(bool(raw.AGELAST.ge(0).all()), "MEPS AGELAST must be nonnegative.")

    health = pd.Series(-1.0, index=raw.index)
    for column in _MEPS_HEALTH:
        health = health.where(health.gt(0), raw[column])
    donors = pd.DataFrame(
        {
            "meps_person_id": raw.DUPERSID.astype(str),
            "weight": raw.PERWT24F.astype(float),
            "psu": (raw.VARSTR.astype(int) * 10 + raw.VARPSU.astype(int)),
            "sex": raw.SEX.astype(int),
            "age": raw.AGELAST.astype(int),
        }
    )
    _require(donors.meps_person_id.is_unique, "MEPS DUPERSID must be unique.")
    donors = donors.join(
        _predictors(
            age=donors.age,
            private=raw.PRVEV24.eq(1),
            medicare=raw.MCREV24.eq(1),
            medicaid=raw.MCDEV24.eq(1),
            military=raw.TRIEV24.eq(1) | raw.VAEV24.eq(1),
            other_public=raw.GVAEV24.eq(1),
            difficulty=raw[list(_MEPS_DIFFICULTIES)].eq(1).any(axis=1),
            ssi=raw.SSIP24X.gt(0),
            poor_health=health.ge(4),
        )
    )
    for column, sources in PAYER_COLUMNS.items():
        donors[column] = raw[list(sources)].sum(axis=1).astype(float)
    donors[TOTAL_COLUMN] = donors[list(PAYER_COLUMNS)].sum(axis=1)
    rounding = (donors[TOTAL_COLUMN] - raw.TOTEXP24).abs()
    _require(
        bool(rounding.le(_ROUNDING_TOLERANCE).all()),
        "MEPS payers do not sum to TOTEXP24.",
    )
    _check_spending(donors, "MEPS person file")
    return donors


def _check_spending(frame: pd.DataFrame, label: str) -> None:
    amounts = frame[list(SPENDING_COLUMNS)].to_numpy(float)
    _require(
        bool(np.isfinite(amounts).all() and (amounts >= 0).all()),
        f"{label} spending must be finite and nonnegative.",
    )
    gap = np.abs(amounts[:, :-1].sum(axis=1) - amounts[:, -1])
    _require(bool((gap < 0.5).all()), f"{label} payers do not sum to total spending.")


def _predictors(
    *,
    age: pd.Series,
    private: pd.Series,
    medicare: pd.Series,
    medicaid: pd.Series,
    military: pd.Series,
    other_public: pd.Series,
    difficulty: pd.Series,
    ssi: pd.Series,
    poor_health: pd.Series,
) -> pd.DataFrame:
    """The one construction both surveys go through."""

    child = age.lt(_ADULT_COVERAGE_AGE)
    medicaid = medicaid | (child & medicare & ~(private | military | other_public))
    coverage = private * 1 + (medicare & ~child) * 2 + medicaid * 4
    other_only = np.select([military, other_public], [8, 16], default=0)
    asked = age.ge(_ADULT_ITEM_AGE)
    return pd.DataFrame(
        {
            "coverage": coverage.mask(coverage.eq(0), other_only).astype(int),
            "age_band": np.digitize(age, _AGE_BAND_STARTS),
            "age_third": np.digitize(age, _AGE_THIRD_STARTS),
            "disabled": (difficulty & asked).astype(int),
            "ssi": (ssi & asked).astype(int),
            "poor_health": poor_health.astype(int),
        },
        index=age.index,
    )


# --- Recipients -------------------------------------------------------------


def read_calculated_coverage(
    folder: str | Path, person_id: pd.Series, dataset_sha256: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the calculated coverage of a build's persons, in their order.

    ``folder`` holds what ``tools/build_us_calculated_health_coverage.py`` wrote.
    Its receipt must name the same dataset, by SHA-256, and the donors' year. The
    table keeps the index of ``person_id`` and its ids; the receipt says which engine
    ran.
    """

    folder = Path(folder)
    receipt = json.loads(
        (folder / CALCULATED_COVERAGE_RECEIPT).read_text(encoding="utf-8")
    )
    _require(
        receipt["dataset_sha256"] == dataset_sha256,
        "Calculated coverage is for another dataset.",
    )
    _require(
        receipt["period"] == MEPS_HC_2024.year,
        f"Calculated coverage is for {receipt['period']}, not {MEPS_HC_2024.year}.",
    )
    payload = (folder / CALCULATED_COVERAGE_FILE).read_bytes()
    _require(
        _sha256(payload) == receipt["file_sha256"],
        "Calculated coverage differs from its receipt.",
    )
    table = pd.read_parquet(io.BytesIO(payload))
    _require_columns(table, ("person_id", *CALCULATED_COLUMNS), "Calculated coverage")
    _require(
        table.person_id.is_unique and set(table.person_id) == set(person_id),
        "Calculated coverage does not hold exactly the dataset's persons.",
    )
    table = table.set_index("person_id", drop=False).loc[person_id]
    return table.set_axis(person_id.index), receipt


def _calculated(calculated: pd.DataFrame, index: pd.Index) -> dict[str, pd.Series]:
    """Whether each person has each calculated predictor in the year."""

    _require_columns(calculated, CALCULATED_COLUMNS, "Calculated coverage")
    _require(
        calculated.index.equals(index),
        "Calculated coverage must have one row per person, in their order.",
    )
    full_price = [MARKETPLACE_COLUMN] if MARKETPLACE_COLUMN in calculated else []
    values = calculated[[*CALCULATED_COLUMNS, *full_price]].astype(float)
    _require(
        bool(np.isfinite(values).all(axis=None) and values.ge(0).all(axis=None)),
        "Calculated coverage must be finite and nonnegative.",
    )
    flags = values.drop(columns="ssi")
    _require(
        bool(flags.isin((0, 1)).all(axis=None)),
        "Calculated coverage flags must be true or false.",
    )
    has = {
        predictor: values[list(columns)].gt(0).any(axis=1)
        for predictor, columns in CALCULATED_COVERAGE.items()
    }
    if full_price:
        has["marketplace"] |= values[MARKETPLACE_COLUMN].gt(0)
    return has


def asec_medical_spending_predictors(
    raw: pd.DataFrame, calculated: pd.DataFrame
) -> pd.DataFrame:
    """Build the recipient predictors from Census ASEC inputs and calculated coverage.

    ``calculated`` holds :data:`CALCULATED_COLUMNS`, and :data:`MARKETPLACE_COLUMN` if
    the engine could tell who buys a full-price plan, for the same rows.
    """

    _require_columns(raw, ASEC_PREDICTOR_COLUMNS, "ASEC person file")
    held = {}
    for column, at_interview in _ASEC_COVERAGE.items():
        _require_codes(raw[column], (0, 1, 2), f"ASEC {column}")
        newborn = raw[column].eq(0)
        _require_codes(raw.loc[newborn, at_interview], (1, 2), f"ASEC {at_interview}")
        held[column] = raw[column].mask(newborn, raw[at_interview]).eq(1)
    _require_codes(raw.HEA, (1, 2, 3, 4, 5), "ASEC HEA")
    for column in _ASEC_DIFFICULTIES:
        _require_codes(raw[column], (-1, 1, 2), f"ASEC {column}")
    has = _calculated(calculated, raw.index)
    if MARKETPLACE_COLUMN not in calculated:
        has["marketplace"] |= held["MRKUN"]
    return _predictors(
        age=raw.A_AGE,
        private=held["GRP"] | held["NONM"] | has["marketplace"],
        medicare=has["medicare"],
        medicaid=has["medicaid"],
        military=held["MIL"] | held["CHAMPVA"] | held["VACARE"],
        other_public=held["OTHMT"],
        difficulty=raw[list(_ASEC_DIFFICULTIES)].eq(1).any(axis=1),
        ssi=has["ssi"],
        poor_health=raw.HEA.ge(4),
    )


def person_medical_spending_predictors(
    persons: pd.DataFrame,
    asec_sources: Mapping[int, str | Path],
    calculated: pd.DataFrame,
    *,
    pins: Mapping[int, AsecSpmRoleSource] = ASEC_SPM_ROLE_SOURCES,
) -> pd.DataFrame:
    """Build each person's predictors from calculated coverage and the ASEC inputs.

    The inputs come from the pinned ASEC file of the person's source year. That join
    is exact on ``(source_year, PERIDNUM)`` and refuses a person the Census file does
    not hold, or whose household, person, line number or age there differs.
    ``calculated`` has the index and the ``person_id`` of ``persons``, row by row. The
    result keeps the index.
    """

    _require_columns(
        persons,
        ("person_id", "source_year", "PERIDNUM", *_ASEC_IDENTITY.values()),
        "Person table",
    )
    _require_columns(calculated, ("person_id",), "Calculated coverage")
    _require(
        calculated.index.equals(persons.index)
        and np.array_equal(calculated.person_id, persons.person_id),
        "Calculated coverage must have one row per person, in their order.",
    )
    years = sorted(persons.source_year.unique().tolist())
    _require(
        set(years) <= set(asec_sources) & set(pins),
        f"Person table pools income years {years}; give a pinned ASEC file for each.",
    )
    parts = []
    for year in years:
        label = f"ASEC income year {year}"
        raw, _form = read_pinned_asec_person_columns(
            Path(asec_sources[year]), pins[year], label, ASEC_PREDICTOR_COLUMNS
        )
        raw = raw.assign(PERIDNUM=raw.PERIDNUM.astype(str)).set_index("PERIDNUM")
        _require(raw.index.is_unique, f"{label} has duplicate PERIDNUM.")
        group = persons.loc[persons.source_year.eq(year)]
        keys = group.PERIDNUM.astype(str)
        unmatched = int((~keys.isin(raw.index)).sum())
        _require(unmatched == 0, f"{label} lacks {unmatched} of the build's persons.")
        source = raw.loc[keys]
        for column, built in _ASEC_IDENTITY.items():
            same = source[column].to_numpy(float) == group[built].to_numpy(float)
            _require(bool(same.all()), f"{label} {column} differs from {built}.")
        source = source.reset_index().set_axis(group.index)
        parts.append(
            asec_medical_spending_predictors(source, calculated.loc[group.index])
        )
    return pd.concat(parts).loc[persons.index]


# --- Draw -------------------------------------------------------------------


@dataclass(frozen=True)
class DonorCells:
    """The recipients one rung serves, and their donors grouped by cell.

    Cell ``c`` owns ``donors[start[c]:stop[c]]``, positions in the donor table,
    each with its ``share`` of the cell's weight; ``cell`` gives each recipient's
    ``c``. ``pooled`` is true on the first pass, where small cells pool only with
    each other, and false on the second, which draws on full cells.
    """

    rung: int
    pooled: bool
    recipients: np.ndarray
    cell: np.ndarray
    donors: np.ndarray
    share: np.ndarray
    start: np.ndarray
    stop: np.ndarray


def donor_cells(
    recipients: pd.DataFrame,
    donors: pd.DataFrame,
    *,
    ladder: Sequence[Sequence[str]] = CELL_LADDER,
    minimum: int = MINIMUM_DONORS,
) -> Iterator[DonorCells]:
    """Yield the rungs that serve at least one recipient. Each is served once.

    The first pass splits the donors: a donor leaves with the first cell, from
    the finest rung to the last but one, that holds ``minimum`` of the donors
    still left. A recipient left over, because no donor shares its finer cells
    or too few remain, takes the finest full cell with ``minimum`` donors on the
    second pass. The last rung there takes any cell with a donor, and a
    recipient whose coverage no donor has is refused.
    """

    _require(
        type(minimum) is int and minimum >= 1, "minimum must be a whole number from 1."
    )
    by_id = np.argsort(donors.meps_person_id.to_numpy(str), kind="stable")
    donors_left, left = by_id, np.arange(len(recipients))
    weight = donors.weight.to_numpy(float) / donors.weight.max()
    for pooled in (True, False):
        # Pooling on coverage alone would mix children with adults.
        for rung, columns in enumerate(ladder[:-1] if pooled else ladder):
            if not len(left):
                return
            pool = donors_left if pooled else by_id
            keys = pd.concat(
                [donors[list(columns)].iloc[pool], recipients[list(columns)].iloc[left]]
            )
            codes = keys.groupby(list(columns), sort=True).ngroup().to_numpy()
            of_donor, of_recipient = codes[: len(pool)], codes[len(pool) :]
            counts = np.bincount(of_donor, minlength=codes.max() + 1)
            any_donor = not pooled and rung == len(ladder) - 1
            enough = counts >= (1 if any_donor else minimum)
            served = enough[of_recipient]
            if served.any():
                stop = np.cumsum(counts)
                order = np.argsort(of_donor, kind="stable")
                cell_weight = np.bincount(of_donor, weight[pool])
                yield DonorCells(
                    rung=rung,
                    pooled=pooled,
                    recipients=left[served],
                    cell=of_recipient[served],
                    donors=pool[order],
                    share=(weight[pool] / cell_weight[of_donor])[order],
                    start=stop - counts,
                    stop=stop,
                )
            left = left[~served]
            if pooled:
                donors_left = pool[~enough[of_donor]]
    _require(not len(left), f"{len(left)} persons hold coverage no MEPS donor has.")


def _check_matchable(recipients: pd.DataFrame, donors: pd.DataFrame) -> None:
    _require_columns(recipients, PREDICTORS, "Recipient table")
    _require_columns(
        donors,
        ("meps_person_id", "weight", *PREDICTORS, *SPENDING_COLUMNS),
        "Donor table",
    )
    weight = donors.weight.to_numpy(float)
    _require(
        bool(np.isfinite(weight).all() and (weight > 0).all()),
        "Donor weights must be positive.",
    )
    _require(
        bool(weight.max() / _WEIGHT_RANGE <= weight.min()),
        f"Donor weights must lie within a factor of {_WEIGHT_RANGE:g}.",
    )
    _require(donors.meps_person_id.is_unique, "Donor ids must be unique.")
    _require(
        not recipients[list(PREDICTORS)].isna().to_numpy().any(),
        "Recipient predictors must not be missing.",
    )


def expected_medical_spending(
    recipients: pd.DataFrame,
    donors: pd.DataFrame,
    *,
    ladder: Sequence[Sequence[str]] = CELL_LADDER,
    minimum: int = MINIMUM_DONORS,
) -> pd.DataFrame:
    """Mean spending over each recipient's possible donors: the draw's expectation."""

    _check_matchable(recipients, donors)
    amounts = donors[list(SPENDING_COLUMNS)].to_numpy(float)
    out = np.empty((len(recipients), amounts.shape[1]))
    for cells in donor_cells(recipients, donors, ladder=ladder, minimum=minimum):
        mean = np.zeros((len(cells.start), amounts.shape[1]))
        of_donor = np.repeat(np.arange(len(mean)), cells.stop - cells.start)
        np.add.at(mean, of_donor, amounts[cells.donors] * cells.share[:, None])
        out[cells.recipients] = mean[cells.cell]
    return pd.DataFrame(out, index=recipients.index, columns=list(SPENDING_COLUMNS))


def impute_meps_medical_spending(
    recipients: pd.DataFrame,
    donors: pd.DataFrame,
    identities: Sequence[str] | pd.Series,
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """Draw one MEPS donor per recipient and return the donor's payer amounts.

    ``identities`` keys the draw: recipients with equal identity and equal
    predictors draw the same donor. The result keeps the recipients' index and
    adds ``meps_person_id``, from which any other HC-256 item of the donor can
    be joined, and ``meps_match_rung``, the rung of :data:`CELL_LADDER` used
    (plus the ladder's length on the second pass). Its rows must stay private: see
    the module's note.
    """

    _check_matchable(recipients, donors)
    _require(len(identities) == len(recipients), "Give one identity per recipient.")
    uniform = stable_identity_uniforms(list(identities), seed=seed, salt=_DRAW_SALT)
    chosen = np.empty(len(recipients), dtype=np.int64)
    rung = np.empty(len(recipients), dtype=np.int8)
    for cells in donor_cells(recipients, donors):
        for cell, served in pd.Series(cells.cell).groupby(cells.cell).indices.items():
            pool = slice(cells.start[cell], cells.stop[cell])
            people, upto = cells.recipients[served], np.cumsum(cells.share[pool])
            position = np.searchsorted(upto, uniform[people] * upto[-1], side="right")
            # Rounding at the cell's far edge must not step past its last donor.
            chosen[people] = cells.donors[pool][np.minimum(position, len(upto) - 1)]
        rung[cells.recipients] = cells.rung + (0 if cells.pooled else len(CELL_LADDER))
    out = donors[[*SPENDING_COLUMNS, "meps_person_id"]].iloc[chosen]
    out = out.set_axis(recipients.index).assign(meps_match_rung=rung)
    _check_spending(out, "Imputed")
    _require(
        bool((donors.coverage.to_numpy()[chosen] == recipients.coverage).all()),
        "A donor's coverage differs from its recipient's.",
    )
    return out


# --- Comparison with published totals ---------------------------------------


def load_medical_spending_anchors() -> dict[str, Any]:
    """Load the published totals, each with its source, date and SHA-256."""

    text = (
        resources.files("microcosm.build.us_runtime.data")
        .joinpath("meps_medical_spending_anchors.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(text)


def payer_age_table(
    spending: pd.DataFrame, weight: pd.Series, age: pd.Series
) -> pd.DataFrame:
    """Weighted spending in $ billions, payers by national-accounts age group."""

    labels = [label for label, _start in AGE_GROUPS]
    group = np.digitize(age, [start for _label, start in AGE_GROUPS[1:]])
    dollars = spending[list(SPENDING_COLUMNS)].mul(weight, axis=0)
    table = dollars.groupby(group).sum().reindex(range(len(labels)), fill_value=0.0)
    table = table.set_axis(labels).T / 1e9
    return table.assign(all=table.sum(axis=1))


def _accounts_by_output(amounts: Mapping[str, float]) -> pd.Series:
    """Add up accounts payers to the outputs' payer definitions, with a total."""

    series = pd.Series(
        {
            "meps_out_of_pocket_medical_spending": amounts["out_of_pocket"],
            "meps_private_paid_medical_spending": amounts["private"],
            "meps_medicare_paid_medical_spending": amounts["medicare"],
            "meps_medicaid_paid_medical_spending": amounts["medicaid_and_chip"],
            "meps_other_paid_medical_spending": amounts["other"],
        }
    )
    series[TOTAL_COLUMN] = series.sum()
    return series


def national_accounts_in_meps_scope(
    anchors: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """2024 personal health care in $ billions, as published and in MEPS scope.

    AHRQ's reconciliation took institutional and other out-of-scope care out of
    the 2012 accounts. ``in_meps_scope`` applies its 2012 share by payer to
    2024, which assumes the share has not moved since.
    """

    anchors = load_medical_spending_anchors() if anchors is None else anchors
    accounts = _accounts_by_output(anchors["national_accounts_2024"]["billions"])
    scope = anchors["ahrq_reconciliation_2012"]
    share = _accounts_by_output(scope["adjusted_billions"]) / _accounts_by_output(
        scope["unadjusted_billions"]
    )
    in_scope = accounts * share
    in_scope[TOTAL_COLUMN] = in_scope.drop(TOTAL_COLUMN).sum()
    return pd.DataFrame({"as_published": accounts, "in_meps_scope": in_scope})


def national_accounts_by_age(
    anchors: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """2024 personal health care in $ billions by payer and age group.

    CMS last published spending by age for 2020, so each 2024 payer total is
    spread by its 2020 age shares. That file counts CHIP under other payers;
    here CHIP moves to Medicaid, all of it in the 0-18 group.
    """

    anchors = load_medical_spending_anchors() if anchors is None else anchors
    accounts = anchors["national_accounts_2024"]["billions"]
    chip = accounts["chip"]
    ages = {
        payer: np.asarray(values, float)
        for payer, values in anchors["national_accounts_by_age_2020"][
            "millions"
        ].items()
    }
    levels = {
        "out_of_pocket": accounts["out_of_pocket"],
        "private": accounts["private"],
        "medicare": accounts["medicare"],
        "medicaid_and_chip": accounts["medicaid_and_chip"] - chip,
        "other": accounts["other"] + chip,
    }
    spread = {
        payer: levels[payer] * ages[payer] / ages[payer].sum() for payer in levels
    }
    spread["medicaid_and_chip"][0] += chip
    spread["other"][0] -= chip
    table = pd.DataFrame(
        {
            label: _accounts_by_output(
                {payer: values[column] for payer, values in spread.items()}
            )
            for column, (label, _start) in enumerate(AGE_GROUPS)
        }
    )
    return table.assign(all=table.sum(axis=1))


def medicaid_eligibility_group(predictors: pd.DataFrame, age: pd.Series) -> pd.Series:
    """Approximate MACPAC's eligibility groups from what both surveys measure.

    Neither survey records the eligibility pathway. Aged is 65 and over;
    disabled is under 65 with SSI or a reported difficulty; child is under 19.
    """

    group = np.select(
        [
            age.ge(65),
            predictors.ssi.eq(1) | predictors.disabled.eq(1),
            age.lt(19),
        ],
        ["aged", "disabled", "child"],
        default="adult",
    )
    return pd.Series(group, index=predictors.index)
