"""Observed FRS occupation (SOC 2020 major group) onto the UK person table.

Provenance
----------
The UKDA Family Resources Survey (UK Data Service, **End User Licence**)
ships an ``adult.tab`` file with one row per adult respondent, keyed by
``SERNUM`` (household serial number), ``BENUNIT`` (benefit unit within the
household) and ``PERSON`` (person within the benefit unit). Its ``SOC2020``
variable carries the respondent's Standard Occupational Classification 2020
at **major-group** level, coded as thousands: ``1000`` (managers, directors
and senior officials) through ``9000`` (elementary occupations). Like all
UKDS EUL microdata (see :mod:`microcosm.build.uk_runtime.spi_support` and the
DONOR CONTRACT in :mod:`microcosm.build.uk_runtime.exposure_imputation`), the
file lives outside the repository and its path is supplied by the caller —
the raw microdata are **never committed**; tests exercise the contract with
synthetic tables only.

Join keys
---------
PolicyEngine-UK single-year person IDs are derived from the FRS keys as
``person_id = SERNUM * 1000 + PERSON`` (with ``benunit_id = SERNUM * 100 +
BENUNIT`` and ``household_id = SERNUM``) — the assignment in
``policyengine_uk_data/datasets/frs.py`` (``sernum`` → ``household_id``,
then ``person_id = household_id * 1e3 + person_id``; verified against
policyengine-uk-data 1.55.10, and empirically: every adult.tab row of FRS
2023-24 and 2024-25 joins its same-vintage single-year H5 1:1 under this
composite). ``BENUNIT`` does **not** enter the person ID, so the join
relies on ``PERSON`` being unique within a *household* in ``adult.tab``
(it is, in both vintages checked); :func:`soc_major_group_for_persons`
raises loudly if that assumption ever breaks. This module rebuilds the
composite from ``adult.tab``'s key columns and joins it against the person
table's ``person_id`` (the first of
:data:`microcosm.build.uk_runtime.rowwise_dataset.PERSON_ID_COLUMNS`), the
same single-year ID surface :mod:`~microcosm.build.uk_runtime.spi_support`
clones from.

Single-year datasets only
-------------------------
The join targets the *single-year* dataset convention above, and
:func:`soc_major_group_for_persons` raises (rather than emitting an all-NaN
column) when nothing matches. Enhanced FRS datasets clone households onto
offset IDs downstream (``policyengine_uk_data/calibration/clone_and_assign.py``
appends each clone with ``clone_idx * id_multiplier`` added to every ID),
so on those datasets only the un-offset base block can match. Run this
stage on the single-year dataset before any cloning/enhancement; carrying
``soc_major_group`` through the clone step (or exporting a clone→original
mapping) is an upstream follow-up.

Microcosm releases carry their own occupation
---------------------------------------------
A Microcosm UK release renumbers its people, so its ``person_id`` does not
correspond to the FRS keys: any match is accidental and the group it brings is
someone else's. :func:`soc_major_group_for_persons` refuses that join when the
table has the ``person_source_id`` column such releases carry. Joining on
``person_source_id`` instead is not a substitute, because the build redraws
the occupation of the rows whose incomes come from the SPI. Use the release's
own person columns:

* ``soc2020_major_group`` (the engine's names, such as ``PROFESSIONAL``) as the
  runner's ``soc_major_group``; :func:`frs_major_group_to_digit` reads them.
* ``soc2020_sub_major_group`` as the runner's ``occupation_group``, to allocate
  job losses across two-digit groups as ESRI JR16 does.

Missingness contract
--------------------
* Children have no ``adult.tab`` row, so they receive NaN.
* Adults whose ``SOC2020`` is missing or invalid (anything outside the
  ``1000``-``9000`` major-group coding, e.g. FRS sentinel ``-1`` or ``0``)
  keep NaN.
* The report counts both, and separately counts eligible employees (aged 16+
  with positive ``employment_income``) without a group. Those are the people
  a labour shock can reach: :func:`attach_soc_major_group` warns about them,
  and the exposure stage refuses them unless it is given a fallback. Pass
  ``on_report`` to receive the counts.

Contract with exposure imputation
---------------------------------
The produced person column is
:data:`~microcosm.build.uk_runtime.exposure_imputation.SOC_MAJOR_GROUP_COLUMN`
(``soc_major_group``), kept in the **raw ``1000``-``9000`` coding**:
:mod:`~microcosm.build.uk_runtime.exposure_imputation` documents that any
consistent numeric coding works as long as donor and target match, and
:func:`microcosm.build.uk_runtime.ai_exposure.exposure_for_major_group`
accepts the coding via :func:`frs_major_group_to_digit` (or directly after
that normalisation). :data:`UK_FRS_OCCUPATION_STAGE_NAME` produces the
column, so in a :class:`~microcosm.build.plan.StagePlan` this stage slots
immediately before
:func:`~microcosm.build.uk_runtime.exposure_imputation.exposure_imputation_stage`,
whose primary path consumes it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.plan import DonorSpec, Stage
from microcosm.build.uk_runtime.ai_shock_scenarios import _employed_mask
from microcosm.build.uk_runtime.exposure_imputation import SOC_MAJOR_GROUP_COLUMN
from microcosm.build.uk_runtime.occupation_constants import UK_SOC2020_MAJOR_GROUPS
from microcosm.frame import Frame

__all__ = [
    "FRS_ADULT_KEY_COLUMNS",
    "FRS_ADULT_SOC_COLUMN",
    "FRS_OCCUPATION_DONOR",
    "SOC_MAJOR_GROUP_COLUMN",
    "UK_FRS_OCCUPATION_STAGE_NAME",
    "VALID_SOC_MAJOR_GROUPS",
    "attach_soc_major_group",
    "frs_major_group_to_digit",
    "frs_occupation_stage",
    "frs_person_ids",
    "load_frs_adult_table",
    "soc_major_group_for_persons",
]

#: The ``adult.tab`` columns identifying one adult respondent (the UKDS
#: documented key). Only ``SERNUM`` and ``PERSON`` enter the person ID —
#: see :func:`frs_person_ids`; ``BENUNIT`` stays in the default read set
#: because it keys the separate benunit surface and aids debugging.
FRS_ADULT_KEY_COLUMNS = ("SERNUM", "BENUNIT", "PERSON")

#: The ``adult.tab`` SOC 2020 major-group variable (coded 1000-9000).
FRS_ADULT_SOC_COLUMN = "SOC2020"

#: The valid FRS major-group codes: thousands 1000 (managers) to 9000
#: (elementary occupations). Anything else (sentinels like -1, 0, or
#: missing) is treated as missing SOC.
VALID_SOC_MAJOR_GROUPS = tuple(range(1000, 10_000, 1000))

#: Stage name for the FRS occupation merge step of a UK build plan.
UK_FRS_OCCUPATION_STAGE_NAME = "frs_occupation"

#: The donor declaration a UK build plan records for this stage.
FRS_OCCUPATION_DONOR = DonorSpec(
    survey="DWP Family Resources Survey (UKDA, End User Licence)",
    source="UK Data Service, Family Resources Survey adult.tab (SOC2020 "
    "major-group variable, keyed SERNUM/BENUNIT/PERSON)",
    notes="UKDS EUL microdata, held locally and never committed. This is an "
    "observed merge, not an imputation: the adult's own 1-digit SOC 2020 "
    "major group is joined onto the PolicyEngine-UK single-year person IDs. "
    "Children and adults with missing/invalid SOC2020 stay NaN.",
)

_EMPLOYEES_MISSING_KEY = "employees_missing_soc"

#: The person column that marks a renumbered Microcosm table.
_SOURCE_ID_COLUMN = "person_source_id"


def load_frs_adult_table(
    path: str | Path,
    *,
    columns: tuple[str, ...] = (*FRS_ADULT_KEY_COLUMNS, FRS_ADULT_SOC_COLUMN),
) -> pd.DataFrame:
    """Read the UKDA FRS ``adult.tab`` (tab-delimited), keeping ``columns``.

    The path points at locally held UKDS End User Licence microdata; it is
    supplied by the caller and never committed.

    Raises:
        ValueError: If the file lacks any of ``columns``.
    """

    table = pd.read_csv(path, sep="\t", usecols=lambda name: name in set(columns))
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"FRS adult table at {path} is missing column(s): {missing}.")
    return table


def frs_person_ids(adult: pd.DataFrame) -> np.ndarray:
    """PolicyEngine-UK single-year person IDs from FRS adult key columns.

    ``person_id = SERNUM * 1000 + PERSON`` — the composite the
    PolicyEngine-UK FRS build assigns (``policyengine_uk_data/datasets/frs.py``:
    ``person_id = household_id * 1e3 + person_id`` after renaming ``sernum``
    to ``household_id``; verified against policyengine-uk-data 1.55.10), and
    the ``person_id`` the single-year person table carries (see
    PERSON_ID_COLUMNS in :mod:`microcosm.build.uk_runtime.rowwise_dataset`).
    ``BENUNIT`` does not enter the composite, so only ``SERNUM`` and
    ``PERSON`` are required.

    Raises:
        ValueError: On missing key columns or missing/non-numeric key values.
    """

    required = ("SERNUM", "PERSON")
    missing = sorted(set(required) - set(adult.columns))
    if missing:
        raise ValueError(f"adult table is missing key column(s): {missing}.")
    keys = {}
    for column in required:
        values = pd.to_numeric(adult[column], errors="raise")
        if values.isna().any():
            raise ValueError(f"adult.{column} contains missing values.")
        keys[column] = values.astype("int64").to_numpy()
    return keys["SERNUM"] * 1000 + keys["PERSON"]


def soc_major_group_for_persons(
    person: pd.DataFrame,
    adult: pd.DataFrame,
    *,
    person_id_column: str = "person_id",
) -> tuple[pd.Series, dict[str, int]]:
    """Person-level ``soc_major_group`` series joined from ``adult.tab``.

    Joins the adult table onto ``person[person_id_column]`` via
    :func:`frs_person_ids` and keeps the raw ``1000``-``9000`` coding
    (:mod:`~microcosm.build.uk_runtime.exposure_imputation` documents that
    coding, and :func:`~microcosm.build.uk_runtime.ai_exposure.exposure_for_major_group`
    accepts it after :func:`frs_major_group_to_digit`).

    Returns:
        ``(series, report)`` — a float series named
        :data:`SOC_MAJOR_GROUP_COLUMN`, index-aligned to ``person``, NaN for
        persons without an adult row (children) or with missing/invalid
        ``SOC2020``; and a count report with keys ``n_persons``,
        ``adults_matched``, ``adults_with_valid_soc``,
        ``adults_missing_soc`` and ``persons_without_adult_row``. When
        ``person`` carries ``age`` and ``employment_income``, the report also
        has ``employees_missing_soc``, the eligible employees without a group
        for either reason.

    Raises:
        ValueError: On missing columns, duplicated adult person IDs, a join
            on the ``person_id`` of a renumbered Microcosm table (one with
            ``person_source_id``), or — when both tables are non-empty — zero
            matches, which means the person table does not carry the
            single-year ID convention this join keys on (see the module
            docstring).
    """

    if person_id_column not in person.columns:
        raise ValueError(f"person table is missing {person_id_column!r}.")
    if person_id_column == "person_id" and _SOURCE_ID_COLUMN in person.columns:
        raise ValueError(
            f"The person table has {_SOURCE_ID_COLUMN!r}, so its 'person_id' was "
            "renumbered and does not correspond to the FRS keys: any match would "
            "be accidental. Use the occupation the Microcosm release carries, "
            "'soc2020_major_group' and 'soc2020_sub_major_group' (see the module "
            "docstring)."
        )
    if FRS_ADULT_SOC_COLUMN not in adult.columns:
        raise ValueError(f"adult table is missing {FRS_ADULT_SOC_COLUMN!r}.")

    adult_ids = frs_person_ids(adult)
    if pd.Index(adult_ids).has_duplicates:
        duplicates = pd.Index(adult_ids)
        duplicates = duplicates[duplicates.duplicated()].unique()
        raise ValueError(
            "adult table has duplicated SERNUM * 1000 + PERSON composite IDs "
            "(PERSON is expected to be unique within a household in "
            f"adult.tab); duplicate person ID(s): {list(map(str, duplicates[:5]))}."
        )

    soc = pd.to_numeric(adult[FRS_ADULT_SOC_COLUMN], errors="coerce").astype(float)
    soc = soc.where(soc.isin(VALID_SOC_MAJOR_GROUPS))
    lookup = pd.Series(soc.to_numpy(), index=adult_ids)

    person_ids = pd.to_numeric(person[person_id_column], errors="raise").astype("int64")
    values = person_ids.map(lookup)
    values.name = SOC_MAJOR_GROUP_COLUMN

    matched = person_ids.isin(lookup.index)
    if len(adult) and len(person_ids) and not matched.any():
        raise ValueError(
            "no adult.tab row matched any person_id: the person table does "
            "not carry the single-year SERNUM * 1000 + PERSON convention "
            "this join keys on (enhanced/cloned datasets offset their IDs — "
            "see the module docstring). Refusing to attach an all-NaN "
            f"{SOC_MAJOR_GROUP_COLUMN!r} column."
        )
    report = {
        "n_persons": int(len(person)),
        "adults_matched": int(matched.sum()),
        "adults_with_valid_soc": int(values.notna().sum()),
        "adults_missing_soc": int((matched & values.isna()).sum()),
        "persons_without_adult_row": int((~matched).sum()),
    }
    if {"age", "employment_income"} <= set(person.columns):
        employed = _employed_mask(person).to_numpy()
        report[_EMPLOYEES_MISSING_KEY] = int((employed & values.isna()).sum())
    return values, report


def frs_major_group_to_digit(codes: Any) -> np.ndarray:
    """Normalise major groups to ``"1"``-``"9"``.

    Accepts the FRS ``1000``-``9000`` codes and the engine's
    ``soc2020_major_group`` names (``"PROFESSIONAL"``, or the enum member),
    which Microcosm releases carry.

    The 1-digit strings are what
    :func:`microcosm.build.uk_runtime.ai_exposure.exposure_for_major_group`
    indexes its major-group table by. Invalid or missing codes, and the
    engine's ``"NONE"``, become ``None``.
    """

    raw = pd.Series(np.asarray(codes))
    values = pd.to_numeric(raw, errors="coerce")
    if not pd.api.types.is_numeric_dtype(raw):
        named = {name: code * 1000 for code, name in UK_SOC2020_MAJOR_GROUPS.items()}
        names = raw.map(lambda code: named.get(str(getattr(code, "name", code))))
        values = values.astype(float).fillna(names.astype(float))
    digits = values.where(values.isin(VALID_SOC_MAJOR_GROUPS)) / 1000
    return np.array(
        [None if pd.isna(value) else str(int(value)) for value in digits],
        dtype=object,
    )


def attach_soc_major_group(
    frame: Frame,
    adult: pd.DataFrame,
    *,
    column: str = SOC_MAJOR_GROUP_COLUMN,
    on_report: Callable[[dict[str, int]], None] | None = None,
) -> Frame:
    """Return a new frame whose person table carries ``soc_major_group``.

    Every other table, the weights and the metadata pass through. NaN is the
    documented value for children and for adults with missing/invalid SOC2020.

    Args:
        frame: The single-year frame to attach to.
        adult: The ``adult.tab`` table.
        column: The person column to add.
        on_report: Called with the count report of
            :func:`soc_major_group_for_persons`. The counts come from licensed
            microdata, so the caller decides where they go.

    Raises:
        ValueError: If ``column`` already exists on any entity table (the
            stage must run exactly once), or — propagated from
            :func:`soc_major_group_for_persons` — if the join matches zero
            adults (an ID-convention mismatch).

    Warns:
        UserWarning: When an eligible employee has no major group.
    """

    try:
        owner = frame.column_entity(column)
    except ValueError:
        owner = None
    if owner is not None:
        raise ValueError(
            f"Column {column!r} already exists on the {owner!r} table; "
            "attach_soc_major_group refuses to overwrite it. The FRS "
            "occupation stage should run exactly once."
        )

    values, report = soc_major_group_for_persons(frame.person, adult)
    if on_report is not None:
        on_report(report)
    if report.get(_EMPLOYEES_MISSING_KEY):
        warnings.warn(
            f"Some eligible employees without a valid {FRS_ADULT_SOC_COLUMN} have "
            "no major group. The exposure stage refuses them unless it is given "
            "a missing_group_fallback; on_report receives the counts.",
            UserWarning,
            stacklevel=2,
        )
    return frame.with_columns(
        frame.schema.person_entity, **{column: values.to_numpy(dtype=float)}
    )


def frs_occupation_stage(
    adult: pd.DataFrame | str | Path,
    *,
    column: str = SOC_MAJOR_GROUP_COLUMN,
    donor: DonorSpec = FRS_OCCUPATION_DONOR,
    on_report: Callable[[dict[str, int]], None] | None = None,
) -> Stage:
    """Declare the FRS occupation-merge step of a UK build plan.

    Modeled on the :mod:`~microcosm.build.uk_runtime.spi_support` /
    :func:`~microcosm.build.uk_runtime.exposure_imputation.exposure_imputation_stage`
    pattern: the licensed local artifact (the ``adult.tab`` path or a
    pre-loaded frame) is closed over, and the stage, when run, joins the
    observed major group onto the frame's person table. It produces
    ``(column,)`` so it slots before ``exposure_imputation_stage`` — whose
    primary path consumes :data:`SOC_MAJOR_GROUP_COLUMN` — in a
    :class:`~microcosm.build.plan.StagePlan`.

    Args:
        adult: The FRS ``adult.tab`` path (read lazily inside the transform,
            so a bad path aborts the build loudly at run time) or an
            already-loaded adult DataFrame.
        column: The produced person column. Defaults to
            :data:`SOC_MAJOR_GROUP_COLUMN`.
        donor: The donor declaration recorded on the stage.
        on_report: Passed to :func:`attach_soc_major_group`.

    Returns:
        A :class:`microcosm.build.plan.Stage` producing ``column`` and
        consuming ``person_id`` (the single-year ID the join keys on).
    """

    def transform(frame: Frame) -> Frame:
        table = (
            adult if isinstance(adult, pd.DataFrame) else load_frs_adult_table(adult)
        )
        return attach_soc_major_group(frame, table, column=column, on_report=on_report)

    return Stage(
        name=UK_FRS_OCCUPATION_STAGE_NAME,
        transform=transform,
        produces=(column,),
        consumes=("person_id",),
        donor=donor,
    )
