"""FRS derived employment columns for the UK source spine."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_spine import (
    frs_tab_artifacts,
    mint_vintage_ids,
    normalize_ids,
    read_pinned_tab,
)
from microcosm.build.uk_runtime.national_frame import (
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.occupation_constants import (
    UK_FRS_SOC2020_MAJOR_GROUP,
    UK_SOC2020_NO_OCCUPATION,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

# Adult-table EMPSTATI ("Adult - Employment Status - ILO definition") value
# labels from the UKDS FRS 2024-25 data dictionary (SN 9563), mapped to
# policyengine-uk EmploymentStatus names. Matches the incumbent's
# FRS_EMPSTATI_EMPLOYMENT_STATUS (uk-data#526). Child-table people have no
# EMPSTATI and are CHILD.
FRS_EMPSTATI_EMPLOYMENT_STATUS = MappingProxyType(
    {
        1: "FT_EMPLOYED",  # Full-time employee
        2: "PT_EMPLOYED",  # Part-time employee
        3: "FT_SELF_EMPLOYED",  # Full-time self-employed
        4: "PT_SELF_EMPLOYED",  # Part-time self-employed
        5: "UNEMPLOYED",  # Unemployed
        6: "RETIRED",  # Retired
        7: "STUDENT",  # Student
        8: "CARER",  # Looking after family/home
        9: "LONG_TERM_DISABLED",  # Permanently sick/disabled
        10: "SHORT_TERM_DISABLED",  # Temporarily sick/injured
        11: "OTHER_INACTIVE",  # Other inactive
    }
)
CHILD_EMPLOYMENT_STATUS = "CHILD"
EMPLOYMENT_SECTOR_MAP = {
    0: "NOT_EMPLOYED",
    1: "PRIVATE",
    2: "PUBLIC",
}
FRS_EMPLOYMENT_OUTPUT_COLUMNS = (
    "employment_status",
    "employment_sector",
    "sic_industry_division",
    "soc2020_major_group",
)


class UKFRSEmploymentStageTransform:
    """Whole-stage callable for FRS employment derivations."""

    def __init__(
        self,
        raw_dir: str | Path,
        *,
        stage: SourceStageSpec,
        vintage: str | None = None,
        vintage_ordinal: int = 0,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.stage = stage
        self.vintage = vintage
        self.vintage_ordinal = vintage_ordinal

    def __call__(self, frame: Frame) -> Frame:
        return add_frs_employment(
            frame,
            self.raw_dir,
            stage=self.stage,
            vintage=self.vintage,
            vintage_ordinal=self.vintage_ordinal,
        )

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return FRS_EMPLOYMENT_OUTPUT_COLUMNS


@fragmentation_warnings_silenced()
def add_frs_employment(
    frame: Frame,
    raw_dir: str | Path,
    *,
    stage: SourceStageSpec,
    vintage: str | None = None,
    vintage_ordinal: int = 0,
) -> Frame:
    """Add employment status, sector, SIC and SOC from pinned ``adult.tab``."""

    artifacts = frs_tab_artifacts(stage, tables=("adult",), vintage=vintage)
    adult = mint_vintage_ids(
        normalize_ids(
            read_pinned_tab(
                Path(raw_dir) / str(artifacts["adult"]["locator"]), artifacts["adult"]
            )
        ),
        vintage_ordinal,
    )
    derived = derive_frs_employment(frame.table("person"), adult)
    person = copy_for_pandas_writes(frame.table("person"))
    for column in FRS_EMPLOYMENT_OUTPUT_COLUMNS:
        person[column] = derived[column].to_numpy()
    result = uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    validate_uk_national_frame(result)
    return result


def derive_frs_employment(person: pd.DataFrame, adult: pd.DataFrame) -> pd.DataFrame:
    """Return person-indexed employment derivations.

    ``empstati``, ``mjobsect``, ``sic`` and ``soc2020`` are intentionally
    direct-indexed so missing source columns fail loudly, matching the
    incumbent FRS port. A person is an adult record when their ``person_id`` is
    in ``adult.tab``; everyone else is CHILD, with no occupation.
    """

    raw = adult.set_index("person_id")
    aligned = raw.reindex(person["person_id"])
    is_adult = person["person_id"].isin(adult["person_id"])
    values = pd.DataFrame(index=person.index)
    values["employment_status"] = derive_employment_status_from_frs(
        aligned["empstati"], is_adult
    )
    sector = pd.to_numeric(aligned["mjobsect"], errors="coerce").fillna(0)
    values["employment_sector"] = (
        sector.astype(int).map(EMPLOYMENT_SECTOR_MAP).fillna("NOT_EMPLOYED").to_numpy()
    )
    values["sic_industry_division"] = (
        pd.to_numeric(aligned["sic"], errors="coerce")
        .fillna(0)
        .clip(lower=0)
        .astype(int)
        .to_numpy()
    )
    values["soc2020_major_group"] = derive_soc2020_major_group_from_frs(
        aligned["soc2020"], is_adult
    )
    return values


def derive_employment_status_from_frs(empstati, is_adult_record) -> np.ndarray:
    """Map FRS EMPSTATI codes to ``employment_status``.

    People who are not adult records (child-table people) are CHILD whatever
    their code. Every adult must carry a code in
    ``FRS_EMPSTATI_EMPLOYMENT_STATUS``: a missing or unknown adult code refuses
    the build rather than falling back to a guessed status, as the old fallback
    silently made code 11 (Other inactive) LONG_TERM_DISABLED. The refusal
    names the offending codes but never how many adults carry them.
    """

    codes = pd.Series(
        np.asarray(pd.to_numeric(empstati, errors="coerce"), dtype="float64")
    )
    adult = np.asarray(is_adult_record, dtype=bool)
    if adult.shape != codes.shape:
        raise ValueError(
            "FRS EMPSTATI codes and adult-record flags must have the same length."
        )
    adult_status = codes.map(FRS_EMPSTATI_EMPLOYMENT_STATUS).to_numpy(dtype=object)
    unknown = adult & pd.isna(adult_status)
    if unknown.any():
        bad = codes[unknown]
        labels = [_code_label(code) for code in sorted(bad.dropna().unique())]
        if bad.isna().any():
            labels.append("blank or non-numeric")
        # Build logs are not licensed outputs, and adults are not survey
        # households, so the refusal names the codes and never a count.
        raise ValueError(
            "FRS adult.tab carries adults with EMPSTATI code(s) "
            f"{labels} outside FRS_EMPSTATI_EMPLOYMENT_STATUS; map them from the "
            "release's data dictionary."
        )
    return np.where(adult, adult_status, CHILD_EMPLOYMENT_STATUS).astype(object)


def derive_soc2020_major_group_from_frs(soc2020, is_adult_record) -> np.ndarray:
    """Map FRS SOC2020 codes to ``soc2020_major_group``.

    The code is the main job, or the last job for an adult not in work: the FRS
    asks the employment questions of everyone who has ever worked (2024-25
    question instructions, details of employment, p. 183; PDF p. 184).
    Child-table people are NONE whatever their code. Every adult must carry a
    code in ``UK_FRS_SOC2020_MAJOR_GROUP``: a blank or unknown adult code
    refuses the build, as EMPSTATI's does, naming the codes but never a count.
    """

    codes = pd.Series(
        np.asarray(pd.to_numeric(soc2020, errors="coerce"), dtype="float64")
    )
    adult = np.asarray(is_adult_record, dtype=bool)
    if adult.shape != codes.shape:
        raise ValueError(
            "FRS SOC2020 codes and adult-record flags must have the same length."
        )
    adult_group = codes.map(UK_FRS_SOC2020_MAJOR_GROUP).to_numpy(dtype=object)
    unknown = adult & pd.isna(adult_group)
    if unknown.any():
        bad = codes[unknown]
        labels = [_code_label(code) for code in sorted(bad.dropna().unique())]
        if bad.isna().any():
            labels.append("blank or non-numeric")
        raise ValueError(
            "FRS adult.tab carries adults with SOC2020 code(s) "
            f"{labels} outside UK_FRS_SOC2020_MAJOR_GROUP; map them from the "
            "release's data dictionary."
        )
    return np.where(adult, adult_group, UK_SOC2020_NO_OCCUPATION).astype(object)


def _code_label(code: float) -> str:
    return str(int(code)) if float(code).is_integer() else str(code)
