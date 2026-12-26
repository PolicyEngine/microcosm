#!/usr/bin/env python
"""Check the student loan draw that reads education (microcosm#1073).

``--scf-education-debt-by-attainment`` gives both QRFs of the 2025 SCF
education-debt stage the highest education of the reference person and of the
spouse or partner. This script holds that draw against the survey. Its limits
were written before anybody had seen a result, and they stay as they are.

    uv run --no-sync python experiments/check_1073_loans_by_attainment.py holdout
    uv run --no-sync python experiments/check_1073_loans_by_attainment.py host
    uv run --no-sync python experiments/check_1073_loans_by_attainment.py unchanged

- ``holdout`` draws every SCF family from forests fitted on the other families,
  under five seeds and three arms: ``today`` (the draw without the option),
  ``families`` (that draw, with each family's rows kept together inside the
  forests) and ``new`` (the option).
- ``host`` runs the education stage and the loan stage on the published default
  release, with the option and without it.
- ``unchanged`` prints one SHA-256 for each thing a build without the option
  makes. Run it with two versions of the package and compare. It uses only what
  the package had before the option.

**What it prints.** Logs of this repository are public, and some groups rest on
few families. So it prints verdicts, hashes, errors against the survey and
distances in the survey's standard errors (SE), and no share or dollar by
education. For the arms without education it prints only whether they miss a
limit of the main measures, and for a few side rows only whether they are
flagged (``flag_only_rows``). ``--private-table PATH`` writes every figure, the
shares included, to a file.

**People** are reference persons, and spouses or partners who are there, at the
survey's weights. Where no partner is there, the partner's part of a loan is the
reference person's, as ``impute_us_scf_education_debt`` places it. The SE is the
standard deviation of the survey's own value over 1,000 draws of whole families
with replacement.

**Main measures of** ``holdout``, each the mean over the seeds:

1. the share of people with an own loan, in each of four education groups:
   within 2 SE;
2. of couples where one of the two has no college and at least one has an own
   loan, the share where the one without college has one: at most 2 SE above
   the survey;
3. each group's share of all own dollars: within 2 SE.

Missing measure 2 fails. Measures 1 and 3 have eight limits together, and an
exactly right draw would miss one of them by chance in about three tries of ten:
one miss of at most 3 SE raises a flag, two misses or one beyond 3 SE fail. The
verdict is ``BROKEN``, whatever ``new`` does, unless ``today`` misses measure 2
(it can't know which adult went to college) and a planted fault does too.

**Side measures** raise flags and never fail: the errors of the public receipt,
the rank correlation of household debt, the graduate share of own dollars, and
who has a graduate share at all. A row is flagged if the absolute error of
``new`` is above that of ``today`` by more than twice the standard deviation of
``today`` over the seeds. The rank correlation's error is its distance from 1.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import microcosm.build.us_runtime.scf_education_debt as education_debt
from microcosm.build.us_runtime.battery_bindings import us_declared_thresholds
from microcosm.build.us_runtime.educational_attainment import (
    load_asec_attainment_sources,
    with_us_cps_educational_attainment,
)
from microcosm.build.us_runtime.scf_education_debt import (
    SCF_2025_FULL_EXTRACT,
    SCF_2025_SUMMARY_EXTRACT,
    SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
    SCF_EDUCATION_DEBT_PREDICTORS,
    SCF_EDUCATION_DEBT_TOTAL_TARGET,
    US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS,
    draw_scf_education_debt_households,
    fetch_scf_public_file,
    load_scf_2025_education_debt_donor,
    scf_education_debt_donor_fit_table,
    us_scf_education_debt_fit_table,
    us_scf_education_debt_signal_gate,
    with_us_scf_education_debt_inputs,
)
from microcosm.frame import Frame

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "receipt_1073", _HERE / "build_1073_scf_education_debt_receipt.py"
)
receipt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(receipt)

#: The published default release, copied from ``HOST`` in
#: ``experiments/modal_297.py``, which can't be imported here: it needs modal.
HOST = {
    "repo_id": "policyengine/populace-us",
    "filename": "populace_us_2024.h5",
    "revision": "8ab57ffc2ca41d8af631ff62ebbce95e966299f3",
    "sha256": receipt.DEFAULT_HOST_SHA256,
}
TIME_PERIOD = 2024
#: What the education stage reads beside the loan stage's columns, as
#: ``_read_host`` of ``experiments/build_297_attainment_receipt.py`` does.
_EDUCATION_STAGE_COLUMNS = (
    "source_year",
    "PERIDNUM",
    "source_household_id",
    "P_SEQ",
    "A_AGE",
    "person_support_channel",
)
#: Read where the file has them: microcosm#2247 finds the householder and the
#: unmarried partner by these flags.
_OPTIONAL_HOST_COLUMNS = (
    "is_household_head",
    "is_unmarried_partner_of_household_head",
)

ARMS = ("today", "families", "new")
SEEDS = (2601, 2701, 2801, 2901, 3001)
FOLDS = 5
N_ESTIMATORS = 100
FAMILY_DRAWS = 1_000
#: The planted fault's share of couples whose two balances are swapped.
PLANTED_SHARE = 0.15
RANK_CORRELATION = "household_rank_correlation"


def _attainment_groups() -> Mapping[str, tuple[int, ...]]:
    from microcosm.build.us_runtime.scf_education_debt import (
        SCF_EDUCATION_DEBT_ATTAINMENT_GROUPS,
    )

    return SCF_EDUCATION_DEBT_ATTAINMENT_GROUPS


# --------------------------------------------------------------------------- #
# Homes and measures                                                            #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Homes:
    """The two adults of each home, one array entry per home.

    Classes are class numbers. A ``partner_class`` below 0 means that nobody is
    there: the partner's loan is then the reference person's already.
    """

    weight: np.ndarray
    family: np.ndarray
    wages: np.ndarray
    reference_class: np.ndarray
    reference_age: np.ndarray
    reference_own: np.ndarray
    reference_graduate: np.ndarray
    partner_class: np.ndarray
    partner_age: np.ndarray
    partner_own: np.ndarray
    partner_graduate: np.ndarray


def survey_homes(
    donor: pd.DataFrame, loans: pd.DataFrame, *, graduate_rule: bool = False
) -> Homes:
    """The homes of the survey's rows with ``loans``, placed as the build does.

    ``loans`` is the donor table itself (the survey's own loans) or draws for
    its rows. ``graduate_rule`` leaves nobody below a bachelor's degree a
    graduate share.
    """

    def column(table: pd.DataFrame, name: str) -> np.ndarray:
        return table[name].to_numpy(dtype=np.float64)

    reference = column(donor, "reference_person_education")
    partner = column(donor, "partner_education")
    head_own = column(loans, "head_federal_student_loan_balance")
    head_graduate = column(loans, "head_graduate_share")
    spouse_own = column(loans, "spouse_federal_student_loan_balance")
    spouse_graduate = column(loans, "spouse_graduate_share")
    absent = partner < 0
    own = head_own + np.where(absent, spouse_own, 0.0)
    graduate = np.where(
        absent & (spouse_own > 0),
        np.divide(
            head_own * head_graduate + spouse_own * spouse_graduate,
            own,
            out=np.zeros_like(own),
            where=own > 0,
        ),
        head_graduate,
    )
    partner_graduate = np.where(absent, 0.0, spouse_graduate)
    if graduate_rule:
        (bachelors,) = _attainment_groups()["bachelors"]
        graduate = np.where(reference < bachelors, 0.0, graduate)
        partner_graduate = np.where(partner < bachelors, 0.0, partner_graduate)
    return Homes(
        weight=column(donor, "scf_weight"),
        family=donor["yy1"].to_numpy(),
        wages=column(donor, "employment_income"),
        reference_class=reference,
        reference_age=column(donor, "age"),
        reference_own=own,
        reference_graduate=graduate,
        partner_class=partner,
        partner_age=column(donor, "spouse_age"),
        partner_own=np.where(absent, 0.0, spouse_own),
        partner_graduate=partner_graduate,
    )


def ratios(homes: Homes) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every measure as a weighted numerator and denominator per home."""

    groups = _attainment_groups()
    adults = tuple(
        (
            getattr(homes, f"{who}_class"),
            getattr(homes, f"{who}_age"),
            getattr(homes, f"{who}_own"),
            getattr(homes, f"{who}_graduate"),
        )
        for who in ("reference", "partner")
    )

    def over_adults(value) -> np.ndarray:
        return homes.weight * sum(
            np.asarray(value(*adult), dtype=np.float64) for adult in adults
        )

    own_dollars = over_adults(lambda cls, age, own, graduate: own)
    measures = {
        "graduate share of own dollars": (
            over_adults(lambda cls, age, own, graduate: own * graduate),
            own_dollars,
        )
    }
    for label, numbers in groups.items():

        def inside(cls, numbers=numbers):
            return np.isin(cls, numbers)

        def with_loan(cls, age, own, graduate, inside=inside):
            return inside(cls) & (own > 0)

        def without_loan(cls, age, own, graduate, inside=inside):
            return inside(cls) & (own <= 0)

        def people(cls, age, own, graduate, inside=inside):
            return inside(cls)

        def dollars(cls, age, own, graduate, inside=inside):
            return inside(cls) * own

        measures[f"1 {label}"] = (over_adults(with_loan), over_adults(people))
        measures[f"3 {label}"] = (over_adults(dollars), own_dollars)
        for band, low, high in (("under 40", -np.inf, 40.0), ("from 40", 40.0, np.inf)):
            measures[f"1 {label}, {band}"] = tuple(
                over_adults(
                    lambda cls, age, own, graduate, who=who, low=low, high=high: (
                        who(cls, age, own, graduate) & (age >= low) & (age < high)
                    )
                )
                for who in (with_loan, people)
            )
        for name, who in (("with", with_loan), ("without", without_loan)):
            counted = over_adults(who)
            measures[f"wages {name} an own loan, {label}"] = (
                homes.wages * counted,
                counted,
            )
        measures[f"has a graduate share, {label}"] = (
            over_adults(
                lambda cls, age, own, graduate, who=with_loan: (
                    who(cls, age, own, graduate) & (graduate > 0)
                )
            ),
            over_adults(with_loan),
        )
    no_college = groups["no_college"]
    reference_without = np.isin(homes.reference_class, no_college)
    partner_without = np.isin(homes.partner_class, no_college)
    mixed = (homes.partner_class >= 0) & (reference_without != partner_without)
    couples = mixed & ((homes.reference_own > 0) | (homes.partner_own > 0))
    without_holds = np.where(
        reference_without, homes.reference_own > 0, homes.partner_own > 0
    )
    for name, among in (
        ("2", couples),
        ("2 where it's the reference person", couples & reference_without),
        ("2 where it's the partner", couples & partner_without),
    ):
        measures[name] = (
            homes.weight * (among & without_holds),
            homes.weight * among,
        )
    return measures


def values(homes: Homes) -> dict[str, float]:
    """Each measure's value; ``nan`` where nobody is counted."""

    return {
        name: float(top.sum() / bottom.sum()) if bottom.sum() > 0 else float("nan")
        for name, (top, bottom) in ratios(homes).items()
    }


def family_draws(
    homes: Homes, *, draws: int = FAMILY_DRAWS, seed: int = 1
) -> pd.DataFrame:
    """Each measure in ``draws`` samples of whole families with replacement."""

    families, code = np.unique(homes.family, return_inverse=True)
    n = len(families)
    measures = ratios(homes)
    top, bottom = (
        np.column_stack(
            [
                np.bincount(code, weights=parts[side], minlength=n)
                for parts in measures.values()
            ]
        )
        for side in (0, 1)
    )
    times = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=draws)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawn = (times @ top) / (times @ bottom)
    return pd.DataFrame(drawn, columns=list(measures))


def main_measures() -> tuple[str, ...]:
    """The eight limits of measures 1 and 3."""

    return tuple(
        f"{number} {label}" for number in (1, 3) for label in _attainment_groups()
    )


def planted_fault(survey: Homes) -> float:
    """Measure 2 if 15 in 100 of its couples had their two balances swapped."""

    swapped = replace(
        survey,
        reference_own=np.where(
            survey.partner_class >= 0, survey.partner_own, survey.reference_own
        ),
        partner_own=np.where(survey.partner_class >= 0, survey.reference_own, 0.0),
    )
    return (1 - PLANTED_SHARE) * values(survey)["2"] + PLANTED_SHARE * values(swapped)[
        "2"
    ]


def distances(
    value: Mapping[str, float], survey: Mapping[str, float], se: Mapping[str, float]
) -> dict[str, float]:
    """How far each value lies from the survey's, in standard errors."""

    result = {}
    for name in (*main_measures(), "2"):
        if not (np.isfinite(value[name]) and np.isfinite(se[name]) and se[name] > 0):
            raise ValueError(f"measure {name!r} has no value or no standard error.")
        result[name] = (value[name] - survey[name]) / se[name]
    return result


def holdout_verdict(
    new: Mapping[str, float], today: Mapping[str, float], planted: float
) -> tuple[str, list[str]]:
    """The verdict and its reasons, from distances in standard errors."""

    reasons = []
    if not today["2"] > 2:
        reasons.append("today's draw doesn't miss measure 2")
    if not planted > 2:
        reasons.append("the planted fault doesn't miss measure 2")
    if reasons:
        return "BROKEN", reasons
    missed = {name: new[name] for name in main_measures() if abs(new[name]) > 2}
    named = [f"{name} is {distance:+.2f} SE away" for name, distance in missed.items()]
    if new["2"] > 2:
        return "FAIL", [f"measure 2 is {new['2']:+.2f} SE away", *named]
    if len(missed) > 1 or any(abs(distance) > 3 for distance in missed.values()):
        return "FAIL", named
    return "PASS", [f"flag: {name}" for name in named]


# --------------------------------------------------------------------------- #
# holdout                                                                       #
# --------------------------------------------------------------------------- #
def draw_arm(
    donor: pd.DataFrame, arm: str, *, seed: int, folds: int, n_estimators: int
) -> pd.DataFrame:
    """Draw every survey row from forests fitted on the other folds' families."""

    from microcosm.build.us_runtime.scf_education_debt import (
        SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS,
    )

    predictors = list(SCF_EDUCATION_DEBT_PREDICTORS)
    options: dict[str, object] = {}
    if arm != "today":
        options["family_groups"] = "yy1"
    if arm == "new":
        predictors += SCF_EDUCATION_DEBT_ATTAINMENT_PREDICTORS
        options["attainment_rules"] = True
    fold = receipt._fold_of_family(donor["yy1"].to_numpy(), folds=folds, seed=seed)
    parts = [
        draw_scf_education_debt_households(
            donor.loc[
                fold == k, [*predictors, SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR]
            ],
            donor.loc[fold != k],
            seed=seed + k,
            predictors=predictors,
            n_estimators=n_estimators,
            **options,
        )
        for k in range(folds)
    ]
    return pd.concat(parts).reindex(donor.index)


def side_errors(
    donor: pd.DataFrame,
    drawn: pd.DataFrame,
    drawn_values: Mapping[str, float],
    survey: Mapping[str, float],
    survey_after_rule: Mapping[str, float],
) -> dict[str, float]:
    """The side measures of one draw: drawn minus observed, pp or percent."""

    errors = receipt.fit_metrics(
        scf_education_debt_donor_fit_table(donor),
        scf_education_debt_donor_fit_table(donor, imputed=drawn),
    )
    total = SCF_EDUCATION_DEBT_TOTAL_TARGET
    errors[RANK_CORRELATION] = receipt._rank_correlation(
        donor[total].to_numpy(dtype=np.float64), drawn[total].to_numpy(dtype=np.float64)
    )
    graduate = "graduate share of own dollars"
    for against, observed in (
        ("survey as it is", survey),
        ("survey after the rule", survey_after_rule),
    ):
        errors[f"{graduate}, {against} (pp)"] = 100 * (
            drawn_values[graduate] - observed[graduate]
        )
    for label in _attainment_groups():
        name = f"has a graduate share, {label}"
        errors[f"{name} (pp)"] = 100 * (drawn_values[name] - survey[name])
    return errors


def side_flags(errors: Mapping[str, Sequence[Mapping[str, float]]]) -> list[str]:
    """Rows where ``new`` errs by more than ``today`` plus twice its spread."""

    def size(arm: str, name: str) -> np.ndarray:
        by_seed = np.array([row[name] for row in errors[arm]], dtype=np.float64)
        return 1 - by_seed if name == RANK_CORRELATION else np.abs(by_seed)

    flagged = []
    for name in errors["today"][0]:
        today, new = size("today", name), size("new", name)
        spread = today.std(ddof=1) if len(today) > 1 else 0.0
        if new.mean() - today.mean() > 2 * spread:
            flagged.append(name)
    return flagged


def flag_only_rows() -> tuple[str, ...]:
    """Side rows whose errors stay in the private table.

    A reader could work a share by education out of them, so the log says only
    whether they are flagged.
    """

    groups = _attainment_groups()
    (bachelors,) = groups["bachelors"]
    return (
        "graduate share of own dollars, survey as it is (pp)",
        *(
            f"has a graduate share, {label} (pp)"
            for label, numbers in groups.items()
            if max(numbers) < bachelors
        ),
    )


def holdout(
    donor: pd.DataFrame,
    *,
    seeds: Sequence[int] = SEEDS,
    folds: int = FOLDS,
    n_estimators: int = N_ESTIMATORS,
) -> tuple[str, dict[str, object]]:
    """Print the hold-out check; return its verdict and every figure."""

    survey_placed = survey_homes(donor, donor)
    survey = values(survey_placed)
    survey_after_rule = values(survey_homes(donor, donor, graduate_rule=True))
    se = family_draws(survey_placed).std(ddof=1).to_dict()
    by_seed: dict[str, list[dict[str, float]]] = {arm: [] for arm in ARMS}
    errors: dict[str, list[dict[str, float]]] = {arm: [] for arm in ARMS}
    fallback = loans = 0
    for seed in seeds:
        for arm in ARMS:
            drawn = draw_arm(
                donor, arm, seed=seed, folds=folds, n_estimators=n_estimators
            )
            drawn_values = values(
                survey_homes(donor, drawn, graduate_rule=arm == "new")
            )
            by_seed[arm].append(drawn_values)
            errors[arm].append(
                side_errors(donor, drawn, drawn_values, survey, survey_after_rule)
            )
            if arm == "new":
                fallback += int(drawn["holder_by_fallback"].sum())
                loans += int((drawn[SCF_EDUCATION_DEBT_TOTAL_TARGET] > 0).sum())
            print(f"drawn: seed {seed}, {arm}", flush=True)
    means = {
        arm: {name: float(np.mean([row[name] for row in rows])) for name in survey}
        for arm, rows in by_seed.items()
    }
    away = {arm: distances(means[arm], survey, se) for arm in ARMS}
    planted = (planted_fault(survey_placed) - survey["2"]) / se["2"]
    verdict, reasons = holdout_verdict(away["new"], away["today"], planted)
    flagged = side_flags(errors)

    print("\nMain measures, new against the survey, in standard errors:")
    for name, distance in away["new"].items():
        print(f"  {name}: {distance:+.2f}")
    for arm in ("today", "families"):
        missed = sum(abs(away[arm][name]) > 2 for name in main_measures())
        print(
            f"{arm}: misses measure 2: {'yes' if away[arm]['2'] > 2 else 'no'}; "
            f"misses {missed} of the 8 limits of measures 1 and 3"
        )
    print(f"planted fault: misses measure 2: {'yes' if planted > 2 else 'no'}")
    print("\nSide measures, mean over the seeds, errors against the survey:")
    for name in errors["today"][0]:
        row = "  ".join(
            f"{arm} {np.mean([e[name] for e in errors[arm]]):+.3f}" for arm in ARMS
        )
        if name in flag_only_rows():
            row = "errors in the private table"
        print(f"  {name}: {row}{'  FLAG' if name in flagged else ''}")
    print("\nFor information, new against the survey, in standard errors:")
    main = set(away["new"])
    for name in survey:
        if name in main or "graduate share" in name:
            continue
        distance = (means["new"][name] - survey[name]) / se[name] if se[name] else 0
        print(f"  {name}: {distance:+.2f}")
    print(
        f"holder_by_fallback: true for {fallback} of {loans} drawn loans, "
        f"over {len(seeds)} seeds"
    )
    for reason in reasons:
        print(f"  {reason}")
    print(f"side rows flagged: {len(flagged)}")
    print(f"VERDICT holdout: {verdict}", flush=True)
    return verdict, {
        "survey": survey,
        "survey_after_the_graduate_rule": survey_after_rule,
        "standard_error": se,
        "by_seed": by_seed,
        "mean": means,
        "distance_in_standard_errors": away,
        "planted_fault_distance": planted,
        "side_errors": errors,
        "side_flags": flagged,
        "fallback": {"true": fallback, "loans": loans},
        "verdict": verdict,
        "reasons": reasons,
    }


# --------------------------------------------------------------------------- #
# host                                                                          #
# --------------------------------------------------------------------------- #
def read_host(path: Path) -> Frame:
    """The release's columns that the education stage and the loan stage read."""

    wanted = (*_EDUCATION_STAGE_COLUMNS, *_OPTIONAL_HOST_COLUMNS)
    loan_stage = receipt._HOST_PERSON_COLUMNS
    receipt._HOST_PERSON_COLUMNS = (
        *loan_stage,
        *(column for column in wanted if column not in loan_stage),
    )
    try:
        frame = receipt.load_host_frame(path)
    finally:
        receipt._HOST_PERSON_COLUMNS = loan_stage
    missing = set(_EDUCATION_STAGE_COLUMNS) - set(frame.table("person").columns)
    if missing:
        raise ValueError(f"The host file lacks person column(s) {sorted(missing)}.")
    return frame


def income_years(frame: Frame) -> list[int]:
    years = pd.to_numeric(frame.table("person")["source_year"], errors="raise")
    return sorted(years.astype(int).unique().tolist())


@dataclass(frozen=True)
class _Adults:
    """The people whom the loan stage finds in a frame that carries education."""

    classes: np.ndarray  # every person's class number, -1 without one
    head: np.ndarray
    spouse: np.ndarray
    child: np.ndarray
    wages: np.ndarray

    @property
    def rows(self) -> np.ndarray:
        return np.concatenate([self.head, self.spouse[self.spouse >= 0]])


def _adults_of(frame: Frame) -> _Adults:
    person = frame.table("person")
    recipients = education_debt._recipients(frame)
    return _Adults(
        classes=person["cps_educational_attainment"]
        .astype(object)
        .map(education_debt._CPS_ATTAINMENT_CLASS_NUMBERS)
        .fillna(-1)
        .to_numpy(dtype=np.int64),
        head=recipients.head_position,
        spouse=recipients.spouse_position,
        child=recipients.child_position,
        wages=recipients.features["employment_income"].to_numpy(dtype=np.float64),
    )


def _host_homes(frame: Frame, adults: _Adults) -> Homes:
    person = frame.table("person")
    there = adults.spouse >= 0
    partner = np.where(there, adults.spouse, 0)

    def read(name: str) -> np.ndarray:
        return pd.to_numeric(person[name]).to_numpy(dtype=np.float64)

    own = read("federal_student_loan_balance")
    graduate = read("federal_student_loan_graduate_share")
    age = read("age")
    return Homes(
        weight=np.asarray(frame.weights_for("household").values, dtype=np.float64),
        family=np.arange(len(adults.head)),
        wages=adults.wages,
        reference_class=adults.classes[adults.head],
        reference_age=age[adults.head],
        reference_own=own[adults.head],
        reference_graduate=graduate[adults.head],
        partner_class=np.where(there, adults.classes[partner], -1),
        partner_age=np.where(there, age[partner], 0.0),
        partner_own=np.where(there, own[partner], 0.0),
        partner_graduate=np.where(there, graduate[partner], 0.0),
    )


def borrower_mix(homes: Homes) -> tuple[np.ndarray, np.ndarray]:
    """Each group's share of all adults, and of the adults with an own loan."""

    measures = ratios(homes)
    parts = [measures[f"1 {label}"] for label in _attainment_groups()]
    borrowers = np.array([top.sum() for top, _ in parts])
    people = np.array([bottom.sum() for _, bottom in parts])
    return people / people.sum(), borrowers / borrowers.sum()


def expected_mix(rates: np.ndarray, people: np.ndarray) -> np.ndarray:
    """The borrowers' mix that the survey's rates give in our mix of groups."""

    products = np.asarray(rates) * people
    return products / products.sum(axis=-1, keepdims=True)


def _run_host(
    base: Frame,
    donor: pd.DataFrame,
    sources: pd.DataFrame,
    survey: Mapping[str, float],
    draws: pd.DataFrame,
    *,
    option: bool,
    n_estimators: int,
) -> dict[str, object]:
    """One run of both stages, and what the checks read from it."""

    name = "with the option" if option else "without the option"
    staged, record = with_us_cps_educational_attainment(base, sources=sources)
    adults = _adults_of(staged)
    without_class = int((adults.classes[adults.rows] < 0).sum())
    print(f"{name}: adults not in universe: {without_class}", flush=True)
    result: dict[str, object] = {
        "adults_not_in_universe": without_class,
        "attainment_record": record,
    }
    if option and without_class:
        return result
    frame = with_us_scf_education_debt_inputs(
        staged,
        seed=0,
        time_period=TIME_PERIOD,
        scf_education_debt_donor=donor,
        n_estimators=n_estimators,
        **({"by_attainment": True} if option else {}),
    )
    person = frame.table("person")
    homes = _host_homes(frame, adults)
    ours = values(homes)
    labels = list(_attainment_groups())
    people, borrowers = borrower_mix(homes)
    names = [f"1 {label}" for label in labels]
    expected = expected_mix(np.array([survey[n] for n in names]), people)
    mix_se = expected_mix(draws[names].to_numpy(), people).std(axis=0, ddof=1)
    se = draws["2"].std(ddof=1)
    if not (np.isfinite(mix_se).all() and (mix_se > 0).all() and se > 0):
        raise ValueError("a check of the host has no standard error.")
    if not (np.isfinite(borrowers).all() and np.isfinite(ours["2"])):
        raise ValueError("a check of the host has no value.")
    (bachelors,) = _attainment_groups()["bachelors"]
    graduate = person["federal_student_loan_graduate_share"].to_numpy(dtype=np.float64)
    own = person["federal_student_loan_balance"].to_numpy(dtype=np.float64)
    gate = us_scf_education_debt_signal_gate(
        frame, **us_declared_thresholds("us_national_scf_education_debt")
    )
    years = pd.to_numeric(person["source_year"]).to_numpy()
    married = education_debt._resolve_partner_positions(
        person.drop(columns="PECOHAB", errors="ignore"), adults.head
    )
    by_pointer = adults.spouse[(adults.spouse >= 0) & (married < 0)]
    result.update(
        {
            "mix_distances": dict(
                zip(labels, ((borrowers - expected) / mix_se).tolist(), strict=True)
            ),
            "measure_2_distance": float((ours["2"] - survey["2"]) / se),
            "graduate_share_below_bachelors": int(
                ((graduate > 0) & (adults.classes < bachelors)).sum()
            ),
            "gate_passed": bool(gate.passed),
            "gate_failures": list(gate.failures),
            "pointer_partners_with_own_loan": {
                str(year): int(
                    ((years[by_pointer] == year) & (own[by_pointer] > 0)).sum()
                )
                for year in income_years(frame)
            },
            # From here on for the private table.
            "values": ours,
            "group_share_of_adults": dict(zip(labels, people.tolist(), strict=True)),
            "group_share_of_adult_borrowers": dict(
                zip(labels, borrowers.tolist(), strict=True)
            ),
            "expected_share_of_adult_borrowers": dict(
                zip(labels, expected.tolist(), strict=True)
            ),
            **_host_private_rows(frame, adults, own),
        }
    )
    return result


def _host_private_rows(
    frame: Frame, adults: _Adults, own: np.ndarray
) -> dict[str, object]:
    person = frame.table("person")
    weight = pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=np.float64),
        index=frame.table("household")["household_id"].to_numpy(),
    )
    person_weight = weight.reindex(person["person_household_id"].to_numpy()).to_numpy()
    groups = _attainment_groups()
    adult = np.zeros(len(person), dtype=bool)
    adult[adults.rows] = True
    holds = own > 0

    def by_group(among: np.ndarray) -> dict[str, float]:
        return {
            label: float(person_weight[among & np.isin(adults.classes, numbers)].sum())
            for label, numbers in groups.items()
        }

    _, schooled_child = education_debt._adult_children(
        person,
        adults.head,
        adults.spouse,
        preferred=adults.classes >= min(groups["some_college_or_associates"]),
    )
    channel = person["person_support_channel"].astype(str).to_numpy()
    return {
        "adult_children_with_own_loan": by_group(holds & ~adult),
        "homes_where_another_adult_child_is_chosen": int(
            (schooled_child != adults.child).sum()
        ),
        "adult_borrowers_by_support_channel": {
            name: by_group(holds & adult & (channel == name))
            for name in np.unique(channel).tolist()
        },
    }


def host_verdict(
    option: Mapping[str, object], without: Mapping[str, object]
) -> tuple[str, list[str]]:
    """The verdict and its reasons, from the two runs of the published file."""

    if not without["measure_2_distance"] > 2:
        return "BROKEN", ["the draw without the option doesn't miss check 3"]
    if option["adults_not_in_universe"]:
        return "FAIL", [
            f"check 1: {option['adults_not_in_universe']} adults not in universe"
        ]
    failed, flags = [], []
    for label, distance in option["mix_distances"].items():
        if abs(distance) > 2:
            row = f"check 2: {label} is {distance:+.2f} SE away"
            failed.append(row) if abs(distance) > 4 else flags.append(f"flag: {row}")
    if option["measure_2_distance"] > 2:
        failed.append(f"check 3 is {option['measure_2_distance']:+.2f} SE away")
    if option["graduate_share_below_bachelors"]:
        failed.append(
            f"check 4: {option['graduate_share_below_bachelors']} people below a "
            "bachelor's have a graduate share"
        )
    if not option["gate_passed"]:
        failed.append(f"check 5: {option['gate_failures']}")
    blank = [
        year
        for year, count in option["pointer_partners_with_own_loan"].items()
        if not count
    ]
    if blank:
        failed.append(f"check 6: no partner found by pointer has a loan in {blank}")
    return ("FAIL" if failed else "PASS"), [*failed, *flags]


def host(
    base: Frame,
    donor: pd.DataFrame,
    sources: Mapping[bool, pd.DataFrame],
    *,
    n_estimators: int = N_ESTIMATORS,
) -> tuple[str, dict[str, object]]:
    """Print the check on the published file; return its verdict and figures.

    ``sources`` holds the Census sources of the run with the option (``True``,
    with the partner pointer) and of the run without it (``False``).
    """

    from microcosm.build.us_runtime.scf_education_debt import (
        partner_pointers_by_income_year,
    )

    survey_placed = survey_homes(donor, donor)
    survey, draws = values(survey_placed), family_draws(survey_placed)
    runs = {
        option: _run_host(
            base,
            donor,
            sources[option],
            survey,
            draws,
            option=option,
            n_estimators=n_estimators,
        )
        for option in (True, False)
    }
    verdict, reasons = host_verdict(runs[True], runs[False])
    for option, run in runs.items():
        if "mix_distances" not in run:
            continue
        print("\nWith the option:" if option else "\nWithout the option:")
        if option:
            for label, distance in run["mix_distances"].items():
                print(f"  check 2, {label}: {distance:+.2f} SE")
            print(f"  check 3: {run['measure_2_distance']:+.2f} SE")
        else:
            beyond = max(abs(d) for d in run["mix_distances"].values()) > 4
            print(f"  misses check 2: {'yes' if beyond else 'no'}")
            missed = run["measure_2_distance"] > 2
            print(f"  misses check 3: {'yes' if missed else 'no'}")
        print(f"  check 4: {run['graduate_share_below_bachelors']} people")
        print(f"  check 5: gate {'passed' if run['gate_passed'] else 'failed'}")
        print(
            "  check 6, partners found by pointer with an own loan: "
            f"{run['pointer_partners_with_own_loan']}"
        )
    pointers = partner_pointers_by_income_year(base.table("person"))
    blank = [year for year, count in pointers.items() if not count]
    print(f"\nincome years without a pointer in the published file: {blank}")
    print(f"pointers filled and compared: {_pointer_record(runs[True])}")
    for reason in reasons:
        print(f"  {reason}")
    print(f"VERDICT host: {verdict}", flush=True)
    return verdict, {
        "with_the_option": runs[True],
        "without_the_option": runs[False],
        "survey": survey,
        "partner_pointers_by_income_year": pointers,
        "verdict": verdict,
        "reasons": reasons,
    }


def _pointer_record(run: Mapping[str, object]) -> object:
    return run["attainment_record"].get("partner_pointer")


# --------------------------------------------------------------------------- #
# unchanged                                                                     #
# --------------------------------------------------------------------------- #
def _digest(values: object) -> str:
    array = np.asarray(values)
    if array.dtype == object:
        payload = "\n".join(map(repr, array.tolist())).encode()
    else:
        payload = array.tobytes()
    return hashlib.sha256(
        f"{array.dtype} {array.shape} ".encode() + payload
    ).hexdigest()


def _json_digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, default=float)
    return hashlib.sha256(text.encode()).hexdigest()


def unchanged(
    base: Frame,
    donor: pd.DataFrame,
    sources: pd.DataFrame,
    *,
    n_estimators: int = N_ESTIMATORS,
) -> dict[str, str]:
    """One SHA-256 for each thing that both stages make without the option."""

    drawn = draw_scf_education_debt_households(
        donor.loc[
            :,
            [
                *SCF_EDUCATION_DEBT_PREDICTORS,
                SCF_EDUCATION_DEBT_ADULT_CHILDREN_PREDICTOR,
            ],
        ],
        donor,
        seed=0,
        n_estimators=n_estimators,
    )
    staged, record = with_us_cps_educational_attainment(base, sources=sources)
    frame = with_us_scf_education_debt_inputs(
        staged,
        seed=0,
        time_period=TIME_PERIOD,
        scf_education_debt_donor=donor,
        n_estimators=n_estimators,
    )
    person = frame.table("person")
    fit = dict(us_scf_education_debt_fit_table(frame))
    fit.pop("partner_pointers_by_income_year", None)
    return {
        "drawn table": _json_digest(
            {column: _digest(drawn[column]) for column in drawn.columns}
        ),
        **{
            column: _digest(person[column])
            for column in (
                *US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS,
                "PECOHAB",
                "A_HGA",
                "cps_educational_attainment",
            )
        },
        "education stage record": _json_digest(record),
        "fit table": _json_digest(fit),
    }


# --------------------------------------------------------------------------- #
# Inputs                                                                        #
# --------------------------------------------------------------------------- #
def load_donor() -> pd.DataFrame:
    return load_scf_2025_education_debt_donor(
        fetch_scf_public_file(SCF_2025_SUMMARY_EXTRACT),
        fetch_scf_public_file(SCF_2025_FULL_EXTRACT),
    )


def host_file(path: Path | None) -> Path:
    """The published release's file, downloaded unless given, and verified."""

    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                repo_id=HOST["repo_id"],
                filename=HOST["filename"],
                revision=HOST["revision"],
                repo_type="dataset",
            )
        )
    if receipt._sha256(path) != HOST["sha256"]:
        raise ValueError(f"{path.name} isn't the pinned published release.")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("holdout", "host", "unchanged"):
        command = commands.add_parser(name)
        if name != "holdout":
            command.add_argument("--h5", type=Path, help="A local copy of the release.")
        if name != "unchanged":
            command.add_argument(
                "--private-table",
                type=Path,
                help="Write every figure, shares by education included, to this file.",
            )
    args = parser.parse_args(argv)
    print(f"module {education_debt.__file__}", flush=True)
    donor = load_donor()
    if args.command == "holdout":
        verdict, table = holdout(donor)
    else:
        base = read_host(host_file(args.h5))
        years = income_years(base)
        if args.command == "unchanged":
            hashes = unchanged(base, donor, load_asec_attainment_sources(years))
            for name, digest in hashes.items():
                print(f"sha256 {digest} {name}")
            return 0
        sources = {
            option: load_asec_attainment_sources(
                years, **({"partner_pointer": True} if option else {})
            )
            for option in (True, False)
        }
        verdict, table = host(base, donor, sources)
    if args.private_table is not None:
        args.private_table.write_text(
            json.dumps(table, indent=2, default=float) + "\n", encoding="utf-8"
        )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
