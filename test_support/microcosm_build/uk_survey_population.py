"""A synthetic UK population and rules engine for the survey and take-up steps.

:func:`survey_population` builds a frame with every column the FRS steps and
the take-up steps read, so one fixture can run each of them. Its people are
those of the synthetic FRS tabs that ``microcosm-graph`` commits for the UK
spine (:data:`FRS_TABS`), so a step that reads a tab finds their rows there;
:func:`survey_stage` gives each step's descriptor with the digests of those
tabs. Only the first :data:`SURVEY_HOUSEHOLDS` households are used, so
households added to the tabs leave the population as it is. Every other value
is drawn here from a seeded generator and describes nobody.

:class:`StandInUKEngine` answers the rules engine's ``materialize`` calls with
values drawn for each variable's name, so a step's result can be digested
without policyengine-uk.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.frs_spine import (
    FRS_CONDITION_LIMITS_CODES,
    FRS_CONDITION_LIMITS_COLUMN,
    FRS_CONDITION_NONE,
    FRS_CONDITION_NOT_ASKED,
)
from microcosm.build.uk_runtime.national_frame import uk_national_frame
from microcosm.build.uk_runtime.uc_capital_coherence import (
    PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES,
    PROPERTY_CAPITAL_SECURED_DEBT,
)
from microcosm.frame import Frame, WeightKind
from test_support.paths import paths_for

_PARITY_SOURCES = (
    paths_for("microcosm-graph").tests / "fixtures/parity/uk_spine/sources"
)
FRS_TABS = _PARITY_SOURCES / "frs_raw"
SURVEY_HOUSEHOLDS = 100
#: What each copy of a household adds to its household id.
_SPI_COPY_OFFSET = 1_000
_GAINS_COPY_OFFSET = 2_000

_REPORTED_AMOUNTS = (
    "attendance_allowance_reported",
    "child_benefit_reported",
    "child_tax_credit_reported",
    "dla_m_reported",
    "dla_sc_reported",
    "esa_contrib_reported",
    "esa_income_reported",
    "housing_benefit_reported",
    "income_support_reported",
    "jsa_contrib_reported",
    "jsa_income_reported",
    "pension_credit_reported",
    "pip_dl_reported",
    "pip_m_reported",
    "universal_credit_reported",
    "working_tax_credit_reported",
)
_INCOMES = (
    "dividend_income",
    "employment_income",
    "individual_savings_account_interest_income",
    "other_investment_income",
    "property_income",
    "savings_interest_income",
    "self_employment_income",
)


def survey_stage(name: str) -> SourceStageSpec:
    """The committed descriptor of stage ``name``, pinning the synthetic tabs."""

    descriptor = json.loads((_PARITY_SOURCES / "fixture.json").read_text())
    return SourceStageSpec.from_mapping(descriptor["stages"][name])


def survey_population(*, copies: bool, without: Iterable[str] = ()) -> Frame:
    """The population at the FRS steps or, with ``copies``, at the take-up steps.

    ``copies`` adds an SPI copy and a capital gains copy of every household,
    with the lineage columns the copying steps write. ``without`` names the
    columns to leave out, such as those a step refuses to find already stored.
    """

    rng = np.random.default_rng(33_4)
    person, benunit, household = _native_tables(rng)
    weights = rng.integers(400, 2_000, len(household)).astype(np.float64)
    if copies:
        person, benunit, household = _with_copies(person, benunit, household, rng)
        weights = np.concatenate([weights * share for share in (0.5, 0.25, 0.25)])
    left_out = set(without)
    tables = {
        name: table.drop(columns=left_out & set(table.columns))
        for name, table in (
            ("person", person),
            ("benunit", benunit),
            ("household", household),
        )
    }
    return uk_national_frame(
        **tables,
        household_weights=weights,
        weight_kind=WeightKind.IMPORTANCE if copies else WeightKind.DESIGN,
        time_period="2024",
    )


def _native_tables(
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    members = pd.concat(
        [
            pd.read_csv(
                FRS_TABS / f"{table}.tab",
                sep="\t",
                usecols=["SERNUM", "BENUNIT", "PERSON"],
            ).assign(is_adult=table == "adult")
            for table in ("adult", "child")
        ]
    )
    members = members[members["SERNUM"] <= SURVEY_HOUSEHOLDS].sort_values(
        ["SERNUM", "PERSON"]
    )
    household_ids = members["SERNUM"].to_numpy(dtype=np.int64)
    benunit_ids = household_ids * 100 + members["BENUNIT"].to_numpy(dtype=np.int64)
    adult = members["is_adult"].to_numpy()
    person = pd.DataFrame(
        {
            "person_id": household_ids * 1_000
            + members["PERSON"].to_numpy(dtype=np.int64),
            "person_benunit_id": benunit_ids,
            "person_household_id": household_ids,
        }
    )
    _add_person_columns(person, adult, rng)
    benunit = pd.DataFrame({"benunit_id": np.unique(benunit_ids)})
    children = pd.Series(~adult).groupby(benunit_ids).sum()
    _add_benunit_columns(benunit, children.to_numpy(dtype=np.int64), rng)
    household = pd.DataFrame({"household_id": np.unique(household_ids)})
    _add_household_columns(household, rng)
    return person, benunit, household


def _add_person_columns(
    person: pd.DataFrame, adult: np.ndarray, rng: np.random.Generator
) -> None:
    rows = len(person)

    def amounts(share: float, highest: int) -> np.ndarray:
        """Whole pounds for ``share`` of the adults, zero for everyone else."""

        held = adult & (rng.random(rows) < share)
        return np.where(held, rng.integers(1, highest, rows), 0).astype(np.float64)

    def labels(*choices: str) -> np.ndarray:
        return rng.choice(np.asarray(choices, dtype=object), rows)

    person["age"] = np.where(
        adult, rng.integers(18, 90, rows), rng.integers(0, 15, rows)
    )
    person["months_since_last_birthday"] = rng.integers(0, 12, rows).astype(np.float64)
    person["gender"] = labels("FEMALE", "MALE")
    for column in (
        "is_household_head",
        "is_benunit_head",
        "is_claimant_or_partner",
        "is_uc_claimant",
    ):
        person[column] = adult
    person["is_parent"] = adult & person["person_benunit_id"].duplicated(keep=False)
    for column in _INCOMES:
        person[column] = amounts(0.5, 60_000)
    for column in _REPORTED_AMOUNTS:
        person[column] = amounts(0.2, 6_000)
    person["hours_worked"] = amounts(0.6, 2_000)
    person["care_hours"] = np.where(amounts(0.5, 2) > 0, 40.0, 0.0)
    person["frs_care_hours_in_household"] = np.where(
        rng.random(rows) < 0.5, person["care_hours"], 0.0
    )
    person["frs_care_recipients"] = 0
    person["cares_for_severely_disabled_person"] = person["care_hours"] > 0
    person["carers_allowance_reported"] = amounts(0.1, 4_000)
    person["would_claim_carers_allowance"] = person["carers_allowance_reported"] > 0
    person["employment_status"] = np.where(
        adult, labels("FT_EMPLOYED", "UNEMPLOYED", "LONG_TERM_DISABLED"), "CHILD"
    )
    person["highest_education"] = labels("TERTIARY", "UPPER_SECONDARY")
    person["current_education"] = labels("NOT_IN_EDUCATION", "TERTIARY")
    person["is_in_full_time_education"] = (
        person["current_education"] != "NOT_IN_EDUCATION"
    )
    person["education_grants"] = amounts(0.4, 5_000)
    person["student_loan_repayments"] = amounts(0.3, 1_500)
    # Children hold some of the balances, which a household's borrowers take on.
    person["student_loan_balance"] = np.where(
        rng.random(rows) < 0.4, rng.integers(1, 40_000, rows), 0
    ).astype(np.float64)
    person["reports_outstanding_student_loan"] = adult & (rng.random(rows) < 0.3)
    person["age_left_full_time_education"] = np.where(
        adult, rng.integers(16, 25, rows), 0
    )
    person["pip_dl_category"] = labels("NONE", "STANDARD", "ENHANCED")
    person["pip_m_category"] = labels("NONE", "STANDARD", "ENHANCED")
    person["attends_private_school_random_draw"] = rng.random(rows)
    person["max_free_entitlement_hours_used"] = 1_140.0
    person["frs_uc_lcw_status"] = np.where(
        adult, labels("NOT_LINKED", "NONE", "LCW", "LCWRA"), "NOT_LINKED"
    )
    person[FRS_CONDITION_LIMITS_COLUMN] = np.where(
        adult,
        labels(FRS_CONDITION_LIMITS_CODES[1], FRS_CONDITION_NONE),
        FRS_CONDITION_NOT_ASKED,
    )
    person["frs_uc_housing_element_status"] = np.where(
        adult, labels("NOT_LINKED", "NONE", "PAID"), "NOT_LINKED"
    )


def _add_benunit_columns(
    benunit: pd.DataFrame, children: np.ndarray, rng: np.random.Generator
) -> None:
    rows = len(benunit)
    benunit["frs_benunit_capital"] = np.where(
        rng.random(rows) < 0.2, -1.0, rng.integers(0, 30_000, rows).astype(np.float64)
    )
    benunit["is_married"] = False
    benunit["dependent_children"] = children
    for column in (
        "child_benefit_opts_out",
        "would_claim_child_benefit",
        "would_claim_extended_childcare",
        "would_claim_pc",
        "would_claim_targeted_childcare",
        "would_claim_tfc",
        "would_claim_uc",
        "would_claim_uc_childcare",
        "would_claim_universal_childcare",
    ):
        benunit[column] = rng.random(rows) < 0.5
    benunit["maximum_extended_childcare_hours_usage"] = rng.integers(
        0, 31, rows
    ).astype(np.float64)
    benunit["frs_uc_claim_months"] = rng.choice([-1.0, 1.0, 6.0, 30.0], rows)


def _add_household_columns(household: pd.DataFrame, rng: np.random.Generator) -> None:
    rows = len(household)
    household["region"] = rng.choice(
        np.asarray(
            ["LONDON", "NORTH_EAST", "NORTHERN_IRELAND", "SCOTLAND", "WALES"],
            dtype=object,
        ),
        rows,
    )
    household["tenure_type"] = rng.choice(
        np.asarray(["OWNED_OUTRIGHT", "RENT_FROM_COUNCIL"], dtype=object), rows
    )
    household["council_tax"] = rng.integers(800, 3_500, rows).astype(np.float64)
    household["tv_licence_holding_probability"] = rng.random(rows)
    for column in dict.fromkeys(
        (
            *PENSION_CREDIT_PROPERTY_CAPITAL_SOURCES,
            *PROPERTY_CAPITAL_SECURED_DEBT.values(),
        )
    ):
        household[column] = np.where(
            rng.random(rows) < 0.2, rng.integers(0, 50_000, rows), 0
        ).astype(np.float64)


def _with_copies(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every household, its SPI copy and its capital gains copy."""

    people, benunits, households = [], [], []
    for offset in (0, _SPI_COPY_OFFSET, _GAINS_COPY_OFFSET):
        spi = offset == _SPI_COPY_OFFSET
        lineage = {"support_channel": "spi" if spi else "frs"}
        lineage["support_clone_index"] = int(spi)
        people.append(
            person.assign(
                person_id=person["person_id"] + offset * 1_000,
                person_benunit_id=person["person_benunit_id"] + offset * 100,
                person_household_id=person["person_household_id"] + offset,
                person_source_id=person["person_id"],
                **{f"person_{name}": value for name, value in lineage.items()},
            )
        )
        benunits.append(
            benunit.assign(
                benunit_id=benunit["benunit_id"] + offset * 100,
                benunit_source_id=benunit["benunit_id"],
                **{f"benunit_{name}": value for name, value in lineage.items()},
            )
        )
        households.append(
            household.assign(
                household_id=household["household_id"] + offset,
                household_source_id=household["household_id"],
                source_household_id=household["household_id"],
                household_is_spi_synthetic=spi,
                household_is_cgt_support_copy=False,
                cgt_support_copy_index=0,
                household_is_capital_gains_clone=offset == _GAINS_COPY_OFFSET,
                household_is_cgt_residential_clone=False,
                cgt_residential_clone_index=0,
                **{f"household_{name}": value for name, value in lineage.items()},
            )
        )
    copied = pd.concat(people, ignore_index=True)
    # An SPI copy's amounts differ from its own FRS person's, as in a build.
    spi_rows = (copied["person_support_channel"] == "spi").to_numpy()
    for column in (*_INCOMES, "child_benefit_reported"):
        factors = np.where(spi_rows, rng.integers(1, 4, len(copied)), 1)
        copied[column] = copied[column] * factors
    return (
        copied,
        pd.concat(benunits, ignore_index=True),
        pd.concat(households, ignore_index=True),
    )


class StandInUKEngine:
    """A rules engine whose answers are drawn for each variable's name.

    ``entities`` names the entity of each variable that isn't a person's, and
    ``answers`` gives some variables' values from the frame instead. A
    variable whose name starts with ``is_`` or ends with ``_closed`` is a
    flag, and any other one an amount in whole pounds, zero in half the rows.
    """

    country = "uk"

    def __init__(
        self,
        *,
        entities: Mapping[str, str] | None = None,
        answers: Mapping[str, Callable[[Frame], np.ndarray]] | None = None,
        parameters: object = None,
    ) -> None:
        self._entities = dict(entities or {})
        self._answers = dict(answers or {})
        self._parameters = parameters

    def materialize(self, frame, variables, period, *, dataset_period=None):
        return {name: self._values(frame, name) for name in variables}

    def parameters(self, period):
        return self._parameters

    def _values(self, frame: Frame, name: str) -> np.ndarray:
        if name in self._answers:
            return self._answers[name](frame)
        rows = len(frame.table(self._entities.get(name, "person")))
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        if name.startswith("is_") or name.endswith("_closed"):
            return rng.random(rows) < 0.5
        return np.where(rng.random(rows) < 0.5, rng.integers(1, 9_000, rows), 0).astype(
            np.float64
        )
