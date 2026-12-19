"""FRS education derivations for the UK source spine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_spine import (
    WEEKS_IN_YEAR,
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
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

NON_ADVANCED_EDUCATION_LEVELS = (
    "PRE_PRIMARY",
    "PRIMARY",
    "LOWER_SECONDARY",
    "UPPER_SECONDARY",
    "POST_SECONDARY",
)
#: FRS TRAINEE, "Whether on a government scheme for employment training"
#: (1 yes, 2 no), on the adult and child tables of FRS 2024-25 (SN 9563). The
#: FRS counts a 16- to 19-year-old as a dependent child only in full-time
#: non-advanced education or unwaged government training, so a child-table
#: record with TRAINEE = 1 is a dependant in approved training (uk-data#560,
#: uk-data#561). An adult-table record is never flagged: the FRS has already
#: decided it is not a dependant, and its TRAINEE answer does not say the
#: training is unwaged, so it may be training under a contract of employment,
#: which is not approved training (UC Regs 2013 reg 5(3)). The adult table's
#: TRAIN2 names DWP employment schemes (Work Programme, Kickstart and others)
#: and is not read: microcosm#1063 read it, which flagged those adults and no
#: dependant.
FRS_TRAINEE_COLUMN = "trainee"
FRS_TRAINEE_YES = 1
#: FRS EDUCFT, "Whether presently in full time education" (1 yes, 2 no), on the
#: adult and child tables of FRS 2024-25 (SN 9563); earlier vintages name it
#: FTED. Its question, FtEd, is asked of everyone over 3 and under 75: a
#: student registered full-time at an educational establishment answers yes,
#: one registered part-time no, and an apprentice is never coded as in
#: full-time education. A yes sets policyengine-uk's
#: ``is_in_full_time_education``, which 2.180.0 reads only for Universal
#: Credit's condition that a claimant is not receiving education (UC Regs 2013
#: regs 12 and 13), its protection for a claimant moved off legacy benefits
#: included (SI 2014/1230 reg 60(1), from 2.179.4); the course's level comes
#: from ``current_education``, which reads the same answer.
FRS_FULL_TIME_EDUCATION_YES = 1
#: The columns that carry that answer, in the order they are read: FTED where a
#: row has one, else EDUCFT. A vintage may name it differently on its adult and
#: child tables, so the answer is read row by row, never chosen once for both.
FRS_FULL_TIME_EDUCATION_COLUMNS = ("fted", "educft")
#: FRS SLOS, "Do you have an outstanding student loan?" (1 yes, 2 no), adult
#: table of FRS 2024-25 (SN 9563). Adults who answer SLREPAY ("Whether making
#: student loan repayments") no answer it, so it carries the borrowers below the
#: repayment threshold whom the repayment amount misses (microcosm#868).
FRS_STUDENT_LOAN_OUTSTANDING_COLUMN = "slos"
FRS_STUDENT_LOAN_OUTSTANDING_YES = 1
#: FRS EDUCLEFT, "Age completed full-time education", adult table. The
#: student-loan stage dates a borrower's course from it; an age outside
#: [MIN, MAX] is no answer and is stored as 0 (microcosm#868).
FRS_AGE_LEFT_FULL_TIME_EDUCATION_COLUMN = "educleft"
AGE_LEFT_FULL_TIME_EDUCATION_MIN = 10
AGE_LEFT_FULL_TIME_EDUCATION_MAX = 90
#: The tab a raw person row came from; set before the adult and child tabs are
#: concatenated, as ``frs_relationships`` does.
FRS_TABLE_COLUMN = "_frs_table"
UNKNOWN_QUALIFYING_EDUCATION_OR_TRAINING_ENTRY_AGE = 1000
BENEFITS_IN_OWN_RIGHT_REPORTED_COLUMNS = (
    "universal_credit_reported",
    "jsa_contrib_reported",
    "jsa_income_reported",
    "esa_contrib_reported",
    "esa_income_reported",
)
# FRS EDUCQUAL value labels per the official data dictionary: FRS 2023-24,
# UK Data Service SN 9367, DOI 10.5255/UKDA-SN-9367-2, adult table, EDUCQUAL
# (every mapped label below matches the dictionary verbatim). A signed
# difference vs the incumbent, whose map was inverted (low codes read as
# school-level, 17-21 as degrees); the raw aggregates corroborate — code 1
# is 1.8% of adults with the highest mean earnings (Doctorate), 18/19 are
# near-empty niche baccalaureates, and the GCSE band carries the mass.
# Code 87 is undocumented in the dictionary (no value label) yet carried by
# ~13% of adults; it is deliberately unmapped and falls to the
# UPPER_SECONDARY fillna default, as the incumbent's default did.
EDUCQUAL_MAP = {
    # Degree level and above (TERTIARY)
    1: "TERTIARY",  # Doctorate or MPhil
    2: "TERTIARY",  # Masters, PGCE or other postgrad
    3: "TERTIARY",  # Degree inc foundation degree
    4: "TERTIARY",  # Teaching qualification (excl PGCE)
    5: "TERTIARY",  # Foreign qualification at degree level
    6: "TERTIARY",  # Other work-related qual at degree level
    7: "TERTIARY",  # Other professional qual at degree level
    # Higher education below degree (POST_SECONDARY)
    8: "POST_SECONDARY",  # Other HE qualification below degree
    9: "POST_SECONDARY",  # Nursing or other medical
    10: "POST_SECONDARY",  # Diploma in higher education
    11: "POST_SECONDARY",  # HNC/HND
    12: "POST_SECONDARY",  # BTEC higher level
    13: "POST_SECONDARY",  # SCOTVEC higher level
    14: "POST_SECONDARY",  # NVQ/SVQ Level 4
    15: "POST_SECONDARY",  # NVQ/SVQ Level 5
    16: "POST_SECONDARY",  # RSA higher diploma / OCR Level 4
    # A-level equivalent (UPPER_SECONDARY)
    17: "UPPER_SECONDARY",  # A-Level or equivalent
    18: "UPPER_SECONDARY",  # Welsh Baccalaureate Advanced
    19: "UPPER_SECONDARY",  # Scottish Baccalaureate
    20: "UPPER_SECONDARY",  # International Baccalaureate
    21: "UPPER_SECONDARY",  # AS-level or equivalent
    22: "UPPER_SECONDARY",  # Certificate of 6th Year Studies
    23: "UPPER_SECONDARY",  # Access to Higher Education
    24: "UPPER_SECONDARY",  # Scottish Higher/Intermediate
    25: "UPPER_SECONDARY",  # Skills for work Higher
    26: "POST_SECONDARY",  # ONC/OND
    27: "POST_SECONDARY",  # BTEC National level
    28: "POST_SECONDARY",  # SCOTVEC National level
    29: "UPPER_SECONDARY",  # New Diploma Advanced
    30: "UPPER_SECONDARY",  # New Diploma Progression
    31: "UPPER_SECONDARY",  # NVQ/SVQ Level 3
    32: "UPPER_SECONDARY",  # GNVQ Advanced
    33: "UPPER_SECONDARY",  # RSA advanced diploma / OCR Level 3
    34: "UPPER_SECONDARY",  # City and Guilds advanced craft
    35: "UPPER_SECONDARY",  # Welsh Baccalaureate Intermediate
    # GCSE/O-level equivalent and below-GCSE (LOWER_SECONDARY)
    **{code: "LOWER_SECONDARY" for code in range(36, 83)},
    # Entry-level / basic skills
    83: "NOT_COMPLETED_PRIMARY",  # Basic Skills (literacy/numeracy)
    84: "NOT_COMPLETED_PRIMARY",  # Entry Level Qualifications
    85: "NOT_COMPLETED_PRIMARY",  # Award/Certificate at entry level
    86: "LOWER_SECONDARY",  # Other professional/vocational/foreign
}
FRS_EDUCATION_OUTPUT_COLUMNS = (
    "current_education",
    "highest_education",
    "is_in_non_advanced_education",
    "is_in_approved_training",
    "age_started_or_accepted_current_education_or_training",
    "is_before_universal_credit_qualifying_young_person_terminal_date",
    "adult_ema",
    "child_ema",
    "receives_benefits_in_own_right",
    "reports_outstanding_student_loan",
    "age_left_full_time_education",
    "is_in_full_time_education",
)


class UKFRSEducationStageTransform:
    """Whole-stage callable for FRS education derivations."""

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
        return add_frs_education(
            frame,
            self.raw_dir,
            stage=self.stage,
            vintage=self.vintage,
            vintage_ordinal=self.vintage_ordinal,
        )

    @staticmethod
    def output_columns() -> tuple[str, ...]:
        return FRS_EDUCATION_OUTPUT_COLUMNS


@fragmentation_warnings_silenced()
def add_frs_education(
    frame: Frame,
    raw_dir: str | Path,
    *,
    stage: SourceStageSpec,
    vintage: str | None = None,
    vintage_ordinal: int = 0,
) -> Frame:
    artifacts = frs_tab_artifacts(stage, tables=("adult", "child"), vintage=vintage)
    adult = mint_vintage_ids(
        normalize_ids(
            read_pinned_tab(
                Path(raw_dir) / str(artifacts["adult"]["locator"]), artifacts["adult"]
            )
        ),
        vintage_ordinal,
    )
    child = mint_vintage_ids(
        normalize_ids(
            read_pinned_tab(
                Path(raw_dir) / str(artifacts["child"]["locator"]), artifacts["child"]
            )
        ),
        vintage_ordinal,
    )
    for table, tab in (("adult", adult), ("child", child)):
        if FRS_TRAINEE_COLUMN not in tab.columns:
            raise KeyError(
                f"The FRS {table} tab has no TRAINEE column, so approved "
                "training cannot be derived."
            )
        if not set(FRS_FULL_TIME_EDUCATION_COLUMNS) & set(tab.columns):
            raise KeyError(
                f"The FRS {table} tab has neither FTED nor EDUCFT, so full-time "
                "education cannot be derived."
            )
    raw_person = pd.concat(
        [
            adult.assign(**{FRS_TABLE_COLUMN: "adult"}),
            child.assign(**{FRS_TABLE_COLUMN: "child"}),
        ],
        ignore_index=True,
        sort=False,
    )
    person = copy_for_pandas_writes(frame.table("person"))
    derived = derive_frs_education(person, raw_person)
    for column in FRS_EDUCATION_OUTPUT_COLUMNS:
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


def derive_frs_education(
    person: pd.DataFrame, raw_person: pd.DataFrame
) -> pd.DataFrame:
    raw = raw_person.set_index("person_id").reindex(person["person_id"])
    values = pd.DataFrame(index=person.index)
    age = pd.to_numeric(person["age"], errors="coerce").fillna(0).to_numpy()
    fted = _full_time_education_answer(raw).to_numpy()
    typeed2 = _num(raw, "typeed2").to_numpy()
    current = derive_current_education(fted=fted, typeed2=typeed2, age=age)
    values["current_education"] = current
    # Only a yes counts: a no, a blank (nobody aged 75 or over is asked) and
    # an absent record read as not in full-time education.
    values["is_in_full_time_education"] = fted == FRS_FULL_TIME_EDUCATION_YES
    values["highest_education"] = (
        _num(raw, "educqual").astype(int).map(EDUCQUAL_MAP).fillna("UPPER_SECONDARY")
    ).to_numpy()
    values["is_in_non_advanced_education"] = np.isin(
        current, NON_ADVANCED_EDUCATION_LEVELS
    )
    missing = [
        column
        for column in (FRS_TRAINEE_COLUMN, FRS_TABLE_COLUMN)
        if column not in raw.columns
    ]
    if missing:
        # Fail rather than mark nobody as in training: a silent default is
        # what left every dependant unflagged before.
        raise KeyError(
            f"FRS person rows lack {missing}, so approved training cannot be derived."
        )
    approved = _num(raw, FRS_TRAINEE_COLUMN).eq(FRS_TRAINEE_YES) & raw[
        FRS_TABLE_COLUMN
    ].eq("child")
    values["is_in_approved_training"] = approved.to_numpy(dtype=bool)
    in_qualifying = values["is_in_non_advanced_education"].to_numpy(
        dtype=bool
    ) | values["is_in_approved_training"].to_numpy(dtype=bool)
    # Integer by the stage's own contract, whatever dtype ``age`` arrives in
    # (int64 from the root since #845; float in synthetic frames).
    values["age_started_or_accepted_current_education_or_training"] = np.where(
        in_qualifying,
        np.minimum(age, 18),
        UNKNOWN_QUALIFYING_EDUCATION_OR_TRAINING_ENTRY_AGE,
    ).astype("int64")
    values["is_before_universal_credit_qualifying_young_person_terminal_date"] = (
        age == 19
    ) & in_qualifying
    if "adema" in raw.columns:
        values["adult_ema"] = _ema(raw, code_column="adema", amount_column="ademaamt")
    else:
        # Vintages without the adema pair carry eduma/edumaamt — the
        # incumbent aliases them before its fill; 2023-24 is such a vintage.
        values["adult_ema"] = _ema(raw, code_column="eduma", amount_column="edumaamt")
    values["child_ema"] = _ema(raw, code_column="chema", amount_column="chemaamt")
    benefit_columns = [
        column for column in BENEFITS_IN_OWN_RIGHT_REPORTED_COLUMNS if column in person
    ]
    values["receives_benefits_in_own_right"] = (
        person[benefit_columns].fillna(0).sum(axis=1) > 0 if benefit_columns else False
    )
    student_loan_columns = [
        column
        for column in (
            FRS_STUDENT_LOAN_OUTSTANDING_COLUMN,
            FRS_AGE_LEFT_FULL_TIME_EDUCATION_COLUMN,
        )
        if column not in raw.columns
    ]
    if student_loan_columns:
        # Fail rather than read nobody as a borrower: the student-loan stage
        # would then assign plans from repayments alone.
        raise KeyError(
            f"FRS person rows lack {student_loan_columns}, so student-loan "
            "borrowers and course dates cannot be derived."
        )
    # Adult-table answers only; a child record has neither question.
    adult = raw[FRS_TABLE_COLUMN].eq("adult")
    values["reports_outstanding_student_loan"] = (
        _num(raw, FRS_STUDENT_LOAN_OUTSTANDING_COLUMN).eq(
            FRS_STUDENT_LOAN_OUTSTANDING_YES
        )
        & adult
    ).to_numpy(dtype=bool)
    left = _num(raw, FRS_AGE_LEFT_FULL_TIME_EDUCATION_COLUMN)
    values["age_left_full_time_education"] = (
        left.where(
            adult
            & left.between(
                AGE_LEFT_FULL_TIME_EDUCATION_MIN, AGE_LEFT_FULL_TIME_EDUCATION_MAX
            ),
            0,
        )
        .to_numpy()
        .astype("int64")
    )
    return values


def derive_current_education(*, fted, typeed2, age) -> np.ndarray:
    fted = np.asarray(fted)
    typeed2 = np.asarray(typeed2)
    age = np.asarray(age)
    # The post-secondary branch is deliberately unreachable because the
    # incumbent tests upper-secondary first for typeed2 7/8. The same order
    # leaves the TERTIARY fallback for a blank typeed2 unreachable: a full-time
    # student aged 19 or over with no TYPEED2 code reads as UPPER_SECONDARY, as
    # in the incumbent, so from 20, past the qualifying young person ages, they
    # are not treated as receiving education for Universal Credit. On FRS
    # 2024-25 they rest on fewer than three survey households, so the order
    # stays (Vahid's review of microcosm#1535).
    return np.select(
        [
            np.isin(fted, (2, -1, 0)),
            typeed2 == 1,
            np.isin(typeed2, (2, 4))
            | (np.isin(typeed2, (3, 8)) & (age < 11))
            | ((typeed2 == 0) & (fted == 1) & (age > 5) & (age < 11)),
            np.isin(typeed2, (5, 6))
            | (np.isin(typeed2, (3, 8)) & (age >= 11) & (age <= 16))
            | ((typeed2 == 0) & (fted == 1) & (age <= 16)),
            (typeed2 == 7)
            | (np.isin(typeed2, (3, 8)) & (age > 16))
            | ((typeed2 == 0) & (fted == 1) & (age > 16)),
            np.isin(typeed2, (7, 8)) & (age >= 19),
            (typeed2 == 9) | ((typeed2 == 0) & (fted == 1) & (age >= 19)),
        ],
        [
            "NOT_IN_EDUCATION",
            "PRE_PRIMARY",
            "PRIMARY",
            "LOWER_SECONDARY",
            "UPPER_SECONDARY",
            "POST_SECONDARY",
            "TERTIARY",
        ],
        default="NOT_IN_EDUCATION",
    )


def _ema(raw: pd.DataFrame, *, code_column: str, amount_column: str) -> np.ndarray:
    """Participation-gated mean fill for EMA amounts (fill_with_mean port).

    Participants (code == 1) reporting a sentinel negative amount receive
    the mean of participants' non-negative reported amounts; everyone else
    keeps their reported amount. Floored at zero and annualized at
    WEEKS_IN_YEAR, 52 weeks like the incumbent's since María's ruling of
    2026-10-23. A vintage with participants but no valid donor amount fills
    with zero — frames refuse NaN, where the incumbent would propagate it.
    """

    code = _num(raw, code_column)
    amount = _num(raw, amount_column)
    needs_fill = (code == 1) & (amount < 0)
    donors = (code == 1) & (amount >= 0)
    fill_mean = float(amount[donors].mean()) if bool(donors.any()) else 0.0
    filled = np.where(needs_fill, fill_mean, amount)
    return np.maximum(filled, 0.0) * WEEKS_IN_YEAR


def _full_time_education_answer(raw: pd.DataFrame) -> pd.Series:
    """The FRS full-time education answer: FTED where a row has one, else EDUCFT.

    After the adult and child tabs are concatenated, a row from a tab without
    one of the columns holds a blank there, so each row falls back to the
    column its own tab carries. Rows with neither column refuse: reading nobody
    as in full-time education would let every claimant meet Universal Credit's
    condition of not receiving education.
    """

    present = [
        column for column in FRS_FULL_TIME_EDUCATION_COLUMNS if column in raw.columns
    ]
    if not present:
        raise KeyError(
            "FRS person rows lack FTED and EDUCFT, so full-time education "
            "cannot be derived."
        )
    answer = pd.to_numeric(raw[present[0]], errors="coerce")
    for column in present[1:]:
        answer = answer.fillna(pd.to_numeric(raw[column], errors="coerce"))
    return answer.fillna(0)


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0)
