"""US SIPP/SCF wealth and SSI countable-resource tests (#49/#356/#368/#374).

The three asset leaves ``bank_account_assets`` / ``stock_assets`` /
``bond_assets`` are what ``ssi_countable_resources`` sums; with them absent the
SSI resource-limit reform class scores $0 (the #356 failure). This stage
draws them from one SIPP or SCF source per household reference person. Signed household
``net_worth`` is the sum of a drawn SCF balance sheet: those leaves plus 14
SCF components conditioned on them (#49).
"""

# ruff: noqa: F401

from __future__ import annotations

import importlib.util
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.scf_wealth as scf_wealth_runtime
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.us_runtime import (
    BALANCE_SHEET_AUDIT_KEY,
    FINANCIAL_ASSET_BLEND_AUDIT_KEY,
    FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
    SCF_BALANCE_SHEET_COMPONENTS,
    SCF_BALANCE_SHEET_PREDICTORS,
    SCF_BALANCE_SHEET_TENURE_PREDICTORS,
    SCF_FINANCIAL_ASSET_INCOME_PREDICTORS,
    SCF_FINANCIAL_ASSET_PREDICTORS,
    SCF_FINANCIAL_ASSET_TARGET_COMPONENTS,
    SCF_WEALTH_PREDICTORS,
    SIPP_FINANCIAL_ASSET_DONOR_WEIGHT_COLUMN,
    SIPP_FINANCIAL_ASSET_MODEL_PREDICTORS,
    US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
    US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS,
    US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
    US_SCF_NET_WORTH_OUTPUT_COLUMNS,
    US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS,
    US_SCF_WEALTH_STAGE_NAME,
    balance_sheet_model_seed,
    fetch_scf_2022_summary_extract,
    financial_asset_source_is_scf,
    impute_us_scf_balance_sheet,
    impute_us_scf_financial_assets,
    impute_us_sipp_financial_assets,
    impute_us_sipp_scf_financial_assets,
    load_scf_2022_financial_asset_donor,
    us_scf_wealth_signal_gate,
    us_scf_wealth_stage_spec,
    us_scf_wealth_summary,
    with_us_scf_wealth_inputs,
)
from microcosm.build.us_runtime.scf_wealth import (
    _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
    SCF_2022_INCOME_LAG_FACTOR,
    SCF_MASKED_BUSINESS_LOSS,
    _balance_sheet_head,
    _balance_sheet_state_sha256,
    _decode_scf_business_farm_rental_income,
    _household_head_mask,
    _household_head_predictor_table,
    _integral_ids,
    _recipient_cps_race,
    _recipient_tenure_flags,
    _replace_sentinels,
)
from microcosm.build.us_runtime.sipp_financial_assets import (
    recipient_household_snap_reported,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

TIME_PERIOD = 2024

_DONOR_WEIGHT_COLUMN = "scf_weight"


# --------------------------------------------------------------------------- #
# Fixtures                                                                      #
# --------------------------------------------------------------------------- #
def _raw_scf_summary() -> pd.DataFrame:
    """A tiny SCF-summary-extract-shaped table (the columns the loader reads)."""

    rng = np.random.default_rng(0)
    n = 400
    liq = rng.gamma(2.0, 3_000.0, n)
    net_worth = rng.lognormal(12.0, 1.1, n)
    indebted = rng.random(n) < 0.10
    net_worth[indebted] = -rng.gamma(2.0, 20_000.0, indebted.sum())
    frame = pd.DataFrame(
        {
            "liq": liq,
            "stocks": rng.gamma(1.0, 5_000.0, n),
            "nmmf": rng.gamma(1.0, 4_000.0, n),
            "bond": np.where(rng.random(n) < 0.05, rng.gamma(1.0, 9_000.0, n), 0.0),
            "networth": net_worth,
            "wgt": rng.uniform(500.0, 2_000.0, n),
            "age": rng.integers(20, 85, n).astype(float),
            "hhsex": rng.integers(1, 3, n).astype(float),
            "racecl5": rng.integers(1, 6, n).astype(float),
            "married": (rng.random(n) < 0.5).astype(float),
            "kids": rng.integers(0, 4, n).astype(float),
            "wageinc": rng.gamma(2.0, 20_000.0, n),
            "intdivinc": rng.gamma(1.0, 1_000.0, n),
            "ssretinc": rng.gamma(1.0, 8_000.0, n),
            # Signed: business, farm and rental losses are source signal.
            "bussefarminc": np.where(
                rng.random(n) < 0.15, rng.normal(5_000.0, 20_000.0, n), 0.0
            ),
        }
    )
    return _with_raw_balance_sheet(frame)


#: Summary-extract columns of each balance-sheet component (#49).
_RAW_COMPONENT_COLUMNS = tuple(
    column for columns, _ in SCF_BALANCE_SHEET_COMPONENTS.values() for column in columns
)


def _with_raw_balance_sheet(frame: pd.DataFrame) -> pd.DataFrame:
    """Add summary-extract components whose signed sum equals ``networth``.

    The components come from their own stream, so every column above keeps
    its values; ``othnfin`` (assets) or ``odebt`` (debts) takes the residual
    that makes the extract's identity hold on every row.
    """

    rng = np.random.default_rng(49)
    n = len(frame)
    frame = frame.copy()
    for column in _RAW_COMPONENT_COLUMNS:
        frame[column] = np.where(rng.random(n) < 0.3, rng.gamma(1.0, 10_000.0, n), 0.0)
    owner = rng.random(n) < 0.65
    frame["houses"] = np.where(owner, rng.lognormal(12.5, 0.6, n), 0.0)
    frame["mrthel"] = np.where(
        owner & (rng.random(n) < 0.6), frame["houses"] * rng.uniform(0.2, 0.9, n), 0.0
    )
    # Business and non-residential equity are signed.
    frame["bus"] = np.where(rng.random(n) < 0.1, rng.normal(50_000.0, 80_000.0, n), 0.0)
    frame["odebt"] = 0.0
    frame["othnfin"] = 0.0
    liquid = frame["liq"] + frame["stocks"] + frame["nmmf"] + frame["bond"]
    signed = sum(
        sign * frame[list(columns)].sum(axis=1)
        for columns, sign in SCF_BALANCE_SHEET_COMPONENTS.values()
    )
    residual = frame["networth"] - liquid - signed
    frame["othnfin"] = residual.clip(lower=0.0)
    frame["odebt"] = (-residual).clip(lower=0.0)
    return frame


def _donor_table() -> pd.DataFrame:
    """A ready-made donor table (as the loader would emit) for impute tests."""

    rng = np.random.default_rng(1)
    n = 400
    frame = pd.DataFrame({p: rng.normal(0.0, 1.0, n) for p in SCF_WEALTH_PREDICTORS})
    frame["age"] = rng.integers(18, 90, n).astype(float)
    frame["is_female"] = (rng.random(n) < 0.5).astype(float)
    frame["cps_race"] = rng.integers(1, 8, n).astype(float)
    frame["is_married"] = (rng.random(n) < 0.5).astype(float)
    frame["own_children_in_household"] = rng.integers(0, 4, n).astype(float)
    frame["employment_income"] = rng.gamma(2.0, 15_000.0, n)
    frame["interest_dividend_income"] = rng.gamma(1.0, 900.0, n)
    frame["social_security_pension_income"] = rng.gamma(1.0, 7_000.0, n)
    frame["bank_account_assets"] = rng.gamma(2.0, 3_000.0, n)
    frame["stock_assets"] = np.where(
        rng.random(n) < 0.25, rng.gamma(1.0, 20_000.0, n), 0.0
    )
    frame["bond_assets"] = np.where(
        rng.random(n) < 0.04, rng.gamma(1.0, 9_000.0, n), 0.0
    )
    net_worth = rng.lognormal(12.0, 1.1, n)
    indebted = rng.random(n) < 0.12
    net_worth[indebted] = -rng.gamma(2.0, 20_000.0, indebted.sum())
    frame["net_worth"] = net_worth
    frame[_DONOR_WEIGHT_COLUMN] = rng.uniform(500.0, 2_000.0, n)
    # The financial-asset QRF's income predictor, from its own stream so
    # every column above keeps its values.
    income_rng = np.random.default_rng(11)
    frame["business_farm_rental_income"] = np.where(
        income_rng.random(n) < 0.15, income_rng.normal(5_000.0, 20_000.0, n), 0.0
    )
    return _with_donor_balance_sheet(frame)


def _with_donor_balance_sheet(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the 14 balance-sheet components and tenure flags (#49).

    Drawn from their own stream, so the columns above keep their values.
    ``net_worth`` becomes the identity the loader enforces: the three liquid
    leaves plus the signed components.
    """

    rng = np.random.default_rng(4_900)
    n = len(frame)
    frame = frame.copy()
    owner = rng.random(n) < 0.65
    mortgage = owner & (rng.random(n) < 0.6)
    value = rng.lognormal(12.5, 0.6, n)
    columns = {
        "scf_primary_residence_value": np.where(owner, value, 0.0),
        "scf_primary_residence_debt": np.where(
            mortgage, value * rng.uniform(0.2, 0.9, n), 0.0
        ),
        "scf_retirement_assets": np.where(
            rng.random(n) < 0.55, rng.lognormal(11.0, 1.2, n), 0.0
        ),
        "scf_business_equity": np.where(
            rng.random(n) < 0.12, rng.normal(150_000.0, 200_000.0, n), 0.0
        ),
    }
    other_value = np.where(rng.random(n) < 0.10, rng.lognormal(12.0, 0.7, n), 0.0)
    columns["scf_other_residential_real_estate_value"] = other_value
    columns["scf_other_residential_real_estate_debt"] = np.where(
        rng.random(n) < 0.5, other_value * rng.uniform(0.0, 0.7, n), 0.0
    )
    columns["scf_nonresidential_real_estate_equity"] = np.where(
        rng.random(n) < 0.05, rng.normal(80_000.0, 100_000.0, n), 0.0
    )
    vehicles = np.where(rng.random(n) < 0.85, rng.gamma(2.0, 9_000.0, n), 0.0)
    columns["scf_vehicles_value"] = vehicles
    columns["scf_vehicle_debt"] = np.where(
        rng.random(n) < 0.35, vehicles * rng.uniform(0.2, 1.0, n), 0.0
    )
    columns["scf_education_debt"] = np.where(
        rng.random(n) < 0.20, rng.gamma(1.5, 25_000.0, n), 0.0
    )
    columns["scf_credit_card_debt"] = np.where(
        rng.random(n) < 0.45, rng.gamma(1.0, 4_000.0, n), 0.0
    )
    columns["scf_other_financial_assets"] = np.where(
        rng.random(n) < 0.20, rng.gamma(1.0, 15_000.0, n), 0.0
    )
    columns["scf_other_nonfinancial_assets"] = np.where(
        rng.random(n) < 0.08, rng.gamma(1.0, 20_000.0, n), 0.0
    )
    columns["scf_other_debt"] = np.where(
        rng.random(n) < 0.10, rng.gamma(1.0, 10_000.0, n), 0.0
    )
    # Debtors the forest can learn: half the bottom fifth of earners rent,
    # hold no retirement, business or property wealth, and carry education
    # and other debt. Without them, negative net worth comes only from chance
    # combinations of independent terms (about 4% of donors), so a
    # 60-household recipient frame can draw none and miss the signal gate's
    # negative-share band. From their own stream, so the columns above keep
    # their values.
    debt_rng = np.random.default_rng(4_901)
    earnings = frame["employment_income"].to_numpy(dtype=np.float64)
    debtor = (earnings < np.quantile(earnings, 0.2)) & (debt_rng.random(n) < 0.5)
    for column in (
        "scf_primary_residence_value",
        "scf_primary_residence_debt",
        "scf_retirement_assets",
        "scf_business_equity",
        "scf_other_residential_real_estate_value",
        "scf_other_residential_real_estate_debt",
        "scf_nonresidential_real_estate_equity",
    ):
        columns[column] = np.where(debtor, 0.0, columns[column])
    columns["scf_education_debt"] = np.where(
        debtor, debt_rng.gamma(2.0, 30_000.0, n), columns["scf_education_debt"]
    )
    columns["scf_other_debt"] = np.where(
        debtor, debt_rng.gamma(1.0, 15_000.0, n), columns["scf_other_debt"]
    )
    owner = owner & ~debtor
    mortgage = mortgage & ~debtor
    for column in SCF_BALANCE_SHEET_COMPONENTS:
        frame[column] = columns[column]
    frame["is_homeowner"] = owner.astype(np.float64)
    frame["has_mortgage"] = mortgage.astype(np.float64)
    frame["net_worth"] = frame[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].sum(
        axis=1
    ) + sum(
        sign * frame[column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    return frame


def _sipp_donor_table() -> pd.DataFrame:
    """Small low-liquid-asset donor; unit tests never read ``pu2023.csv``."""

    rng = np.random.default_rng(374)
    n = 400
    frame = pd.DataFrame(
        {
            predictor: rng.normal(size=n)
            for predictor in SIPP_FINANCIAL_ASSET_MODEL_PREDICTORS
        }
    )
    frame["age"] = rng.integers(18, 90, n).astype(float)
    frame["is_female"] = rng.integers(0, 2, n).astype(float)
    frame["is_married"] = rng.integers(0, 2, n).astype(float)
    frame["count_under_18"] = rng.integers(0, 4, n).astype(float)
    frame["count_under_6"] = rng.integers(0, 2, n).astype(float)
    frame["household_size"] = rng.integers(1, 6, n).astype(float)
    frame["snap_reported"] = (np.arange(n) % 4 == 0).astype(float)
    frame["employment_income"] = rng.gamma(1.5, 10_000.0, n)
    frame["social_security"] = rng.gamma(0.8, 4_000.0, n)
    frame["retirement_income"] = rng.gamma(0.8, 5_000.0, n)
    frame["non_ssi_income"] = (
        frame["employment_income"]
        + frame["social_security"]
        + frame["retirement_income"]
    )
    frame["bank_account_assets"] = np.where(
        rng.random(n) < 0.65,
        rng.uniform(50.0, 1_500.0, n),
        0.0,
    )
    frame["stock_assets"] = np.where(
        rng.random(n) < 0.10,
        rng.uniform(50.0, 1_000.0, n),
        0.0,
    )
    frame["bond_assets"] = np.where(
        rng.random(n) < 0.04,
        rng.uniform(25.0, 500.0, n),
        0.0,
    )
    frame[SIPP_FINANCIAL_ASSET_DONOR_WEIGHT_COLUMN] = rng.uniform(1.0, 4.0, n)
    for target in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        frame[f"{target}_is_observed"] = True
    return frame


def _person_rows(n_households: int = 60) -> pd.DataFrame:
    """A raw-ASEC-shaped recipient person table: two persons per household."""

    records: list[dict] = []
    rng = np.random.default_rng(2)
    person_id = 1
    for household in range(1, n_households + 1):
        # Head (line 1) then a second member (line 2).
        records.append(
            {
                "person_id": person_id,
                "person_household_id": household,
                "person_spm_unit_id": household + 2_000,
                # Every fourth household reported SNAP (annual SPM-unit amount).
                "SPM_SNAPSUB": 1_500.0 if household % 4 == 0 else 0.0,
                "PH_SEQ": household,
                "A_LINENO": 1,
                "age": float(rng.integers(30, 85)),
                "is_female": bool(rng.integers(0, 2)),
                "PRDTRACE": int(rng.integers(1, 7)),
                "PRDTHSP": int(rng.integers(0, 2)),
                "A_MARITL": int(rng.integers(1, 8)),
                "PEPAR1": -1,
                "PEPAR2": -1,
                "employment_income_before_lsr": float(rng.gamma(2.0, 12_000.0)),
                "taxable_interest_income": float(rng.gamma(1.0, 500.0)),
                "social_security_retirement": float(rng.gamma(1.0, 6_000.0)),
            }
        )
        person_id += 1
        records.append(
            {
                "person_id": person_id,
                "person_household_id": household,
                "person_spm_unit_id": household + 2_000,
                "SPM_SNAPSUB": 1_500.0 if household % 4 == 0 else 0.0,
                "PH_SEQ": household,
                "A_LINENO": 2,
                "age": float(rng.integers(1, 60)),
                "is_female": bool(rng.integers(0, 2)),
                "PRDTRACE": int(rng.integers(1, 7)),
                "PRDTHSP": int(rng.integers(0, 2)),
                "A_MARITL": int(rng.integers(1, 8)),
                "PEPAR1": -1,
                "PEPAR2": -1,
                "employment_income_before_lsr": float(rng.gamma(1.0, 3_000.0)),
                "taxable_interest_income": 0.0,
                "social_security_retirement": 0.0,
            }
        )
        person_id += 1
    return pd.DataFrame(records)


def _us_frame(
    person: pd.DataFrame,
    *,
    weights: list[float] | None = None,
    household_extra: dict[str, object] | None = None,
) -> Frame:
    person = person.copy()
    n = len(person)
    household_ids = person["person_household_id"].to_numpy()
    unique_households = np.unique(household_ids)
    if "is_household_head" not in person:
        # The relationship-inputs stage writes the householder (P_SEQ == 1)
        # before scf_wealth; in these rows that is each line-1 person.
        person["is_household_head"] = _household_head_mask(person)
    person["person_tax_unit_id"] = person["person_household_id"] + 1_000
    person["person_spm_unit_id"] = person["person_household_id"] + 2_000
    person["person_family_id"] = person["person_household_id"] + 3_000
    person["person_marital_unit_id"] = np.arange(n, dtype="int64") + 4_000
    household = pd.DataFrame({"household_id": unique_households})
    # Tenure the housing stage writes before scf_wealth: a third of the
    # households rent, a third own with a mortgage, a third own outright.
    # Household tenure_type follows CPS H_TENURE, which names any owner
    # OWNED_WITH_MORTGAGE; the SPM unit says whether a mortgage is held.
    position = np.arange(len(unique_households)) % 3
    household["tenure_type"] = np.where(position == 0, "RENTED", "OWNED_WITH_MORTGAGE")
    spm_unit_tenure = np.select(
        [position == 0, position == 1],
        ["RENTER", "OWNER_WITH_MORTGAGE"],
        "OWNER_WITHOUT_MORTGAGE",
    )
    for column, values in (household_extra or {}).items():
        household[column] = values
    tables = {
        "person": person,
        "household": household,
        "tax_unit": pd.DataFrame({"tax_unit_id": unique_households + 1_000}),
        "spm_unit": pd.DataFrame(
            {
                "spm_unit_id": unique_households + 2_000,
                "spm_unit_tenure_type": spm_unit_tenure,
            }
        ),
        "family": pd.DataFrame({"family_id": unique_households + 3_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.arange(n, dtype="int64") + 4_000}
        ),
    }
    w = weights or [1.0] * len(unique_households)
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                values=np.asarray(w, dtype=np.float64), kind=WeightKind.DESIGN
            )
        },
    )


@pytest.fixture(scope="module")
def sipp_scf_blend_case() -> dict[str, object]:
    """Fast synthetic case shared by the #374 block-blend tests."""

    person = _person_rows(240)
    scf_donor = _donor_table()
    sipp_donor = _sipp_donor_table()
    seed = 23
    n_estimators = 8
    blended = impute_us_sipp_scf_financial_assets(
        person,
        scf_donor,
        sipp_donor,
        seed=seed,
        time_period=TIME_PERIOD,
        n_estimators=n_estimators,
    )
    scf = impute_us_scf_financial_assets(
        person,
        scf_donor,
        seed=seed,
        n_estimators=n_estimators,
    )
    sipp = impute_us_sipp_financial_assets(
        person,
        sipp_donor,
        seed=seed,
        n_estimators=n_estimators,
    )
    return {
        "person": person,
        "scf_donor": scf_donor,
        "sipp_donor": sipp_donor,
        "seed": seed,
        "n_estimators": n_estimators,
        "blended": blended,
        "scf": scf,
        "sipp": sipp,
    }


# --------------------------------------------------------------------------- #
# Manifest declaration                                                          #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Donor loading                                                                 #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Predictor construction                                                        #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Imputation (head-carry)                                                        #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Frame integration                                                             #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Gate + summary                                                                #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Provisioning helper                                                           #
# --------------------------------------------------------------------------- #

__all__ = [name for name in globals() if not name.startswith("__")]
