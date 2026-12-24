# ruff: noqa: F401
from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime import frs_disability, spi_income
from microcosm.build.uk_runtime.frs_hmrc_source import (
    FRS_HMRC_OSSBEN_IDENTIFIABLE_SUBSET_COLUMN,
    FRS_HMRC_RETAINED_LEAF_COLUMNS,
    FRS_HMRC_SRP_REGULAR_CODE5_COLUMN,
)
from microcosm.build.uk_runtime.hmrc_income import (
    HMRC_SPI_ASSESSABLE_INCOME_COLUMN,
)
from microcosm.build.uk_runtime.spi_income import (
    SPI_DONOR_FILENAME,
    SPI_STAGE2_REVIEWED_ABSENT_OUTPUTS,
    impute_uk_spi_income_support,
)
from microcosm.build.uk_runtime.spi_support import (
    FRS_ONLY_SPI_FILL_PERSON_COLUMNS,
    HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN,
    SPI_HMRC_EMPLOYED_INCOME_COLUMN,
    SPI_HMRC_EMPLOYMENT_BENEFITS_COLUMN,
    SPI_HMRC_EMPLOYMENT_EXPENSES_COLUMN,
    SPI_HMRC_INCAPACITY_BENEFIT_INCOME_COLUMN,
    SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN,
    SPI_HMRC_OTHER_INCOME_COLUMN,
    SPI_HMRC_OTHER_SOCIAL_SECURITY_INCOME_COLUMN,
    SPI_HMRC_PAY_COLUMN,
    SPI_HMRC_STATE_PENSION_INCOME_COLUMN,
    SPI_HMRC_TAXABLE_TERMINATION_PAY_COLUMN,
    SPI_HMRC_TOTAL_EARNED_INCOME_COLUMN,
    SPI_HMRC_TOTAL_INVESTMENT_INCOME_COLUMN,
    SPI_HMRC_UNEMPLOYMENT_BENEFIT_INCOME_COLUMN,
    SPI_INCOME_IMPUTATION_COLUMNS,
    SPI_INCOME_QRF_OUTPUT_COLUMNS,
    create_uk_spi_support_tables,
    replace_uk_spi_support_tables,
    support_channel_column,
)
from microcosm.fit import ConditionalUniforms
from microcosm.frame import WeightKind
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

_REPO_ROOT = _TEST_PATHS.repository
_PINNED_SPI_DONOR_PATH = _REPO_ROOT / "inputs" / "spi" / SPI_DONOR_FILENAME


@dataclass(frozen=True)
class SPIChainDoubleState:
    """Chain state of an :class:`SPIChainDouble`, with the uniforms seen so far."""

    fitted: object
    targets: tuple[str, ...]
    weight_kind: str
    completed_targets: tuple[str, ...] = ()
    quantiles: Mapping[str, np.ndarray] = field(default_factory=dict)
    sign_uniforms: Mapping[str, np.ndarray] = field(default_factory=dict)

    @property
    def next_target(self) -> str | None:
        if self.is_complete:
            return None
        return self.targets[len(self.completed_targets)]

    @property
    def is_complete(self) -> bool:
        return len(self.completed_targets) == len(self.targets)


class SPIChainDouble:
    """``start_chain`` and ``fit_draw_next`` over a stand-in's whole-model calls.

    SPI stage 2 fits and draws one target at a time. ``start_chain`` calls the
    stand-in's ``fit`` once, and every step calls the fitted stand-in's
    ``predict_from_uniforms`` and keeps its target's column. That method takes
    uniforms for every target: targets the chain has not reached get this
    step's, so the last step's call holds each target's own.
    """

    def start_chain(
        self, frame, predictors, targets, *, weights, groups=None
    ) -> SPIChainDoubleState:
        fitted = self.fit(
            frame, list(predictors), list(targets), weights=weights, groups=groups
        )
        return SPIChainDoubleState(
            fitted=fitted, targets=tuple(targets), weight_kind=fitted.weight_kind
        )

    def fit_draw_next(
        self,
        frame,
        recipients: pd.DataFrame,
        prior_draws: pd.DataFrame,
        *,
        state: SPIChainDoubleState,
        weights,
        quantiles: np.ndarray,
        sign_uniforms: np.ndarray,
        groups=None,
    ) -> SimpleNamespace:
        target = state.next_target
        assert list(prior_draws.columns) == list(state.completed_targets)
        seen_quantiles = {**state.quantiles, target: quantiles}
        seen_sign_uniforms = {**state.sign_uniforms, target: sign_uniforms}
        drawn = state.fitted.predict_from_uniforms(
            recipients,
            quantiles={
                name: seen_quantiles.get(name, quantiles) for name in state.targets
            },
            sign_uniforms={
                name: seen_sign_uniforms.get(name, sign_uniforms)
                for name in state.targets
            },
        )
        return SimpleNamespace(
            target=target,
            raw_draw=np.asarray(drawn[target], dtype=np.float64),
            state=replace(
                state,
                completed_targets=(*state.completed_targets, target),
                quantiles=seen_quantiles,
                sign_uniforms=seen_sign_uniforms,
            ),
            weight_kind=state.weight_kind,
            fitted=SimpleNamespace(
                gate_outcomes=lambda: {target: state.fitted.gate_outcomes()[target]}
            ),
        )


class _FakeFittedQRF:
    def __init__(
        self,
        targets: tuple[str, ...],
        weight_kind: str,
        gate_calibration: str = "in_sample",
    ) -> None:
        self.targets = targets
        self.weight_kind = weight_kind
        self.gate_calibration = gate_calibration

    def gate_outcomes(self) -> dict[str, str | None]:
        outcome = None if self.gate_calibration == "in_sample" else "cross_fitted"
        return dict.fromkeys(self.targets, outcome)

    def regimes(self) -> dict[str, str]:
        return dict.fromkeys(self.targets, "zero_inflated_positive")

    def sign_classes(self, target: str) -> tuple[int, ...]:
        return (0, 1)

    def conditional_uniforms(
        self,
        frame: pd.DataFrame,
        *,
        sign_placement: dict[str, np.ndarray],
        quantile_placement: dict[str, np.ndarray],
    ) -> ConditionalUniforms:
        """Hand the placements back: a fake reference forest locates nothing."""

        missing = [target for target in self.targets if target not in frame.columns]
        assert not missing, missing
        return ConditionalUniforms(
            quantiles={
                target: np.asarray(quantile_placement[target], dtype=float)
                for target in self.targets
            },
            sign_uniforms={
                target: np.asarray(sign_placement[target], dtype=float)
                for target in self.targets
            },
            degenerate=(),
            ungated=(),
        )

    def predict_from_uniforms(
        self,
        predictors: pd.DataFrame,
        *,
        quantiles: dict[str, np.ndarray],
        sign_uniforms: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Draw as ``predict`` does; the uniforms are kept for tests to read."""

        assert set(quantiles) == set(self.targets) == set(sign_uniforms)
        self.last_uniforms = {
            "quantiles": {k: np.asarray(v, dtype=float) for k, v in quantiles.items()},
            "sign_uniforms": {
                k: np.asarray(v, dtype=float) for k, v in sign_uniforms.items()
            },
        }
        return self.predict(predictors)

    def predict(self, predictors: pd.DataFrame) -> pd.DataFrame:
        values: dict[str, np.ndarray] = {}
        for position, target in enumerate(self.targets, start=1):
            value = float(position)
            if target == "savings_interest_income":
                value = 100.0
            elif target == "other_investment_income":
                value = 25.0
            elif target == "gift_aid":
                value = 10.0
            elif target == "charitable_investment_gifts":
                value = 2.0
            elif target == "individual_savings_account_interest_income":
                value = 5.0
            elif target == SPI_HMRC_MISCELLANEOUS_EMPLOYMENT_INCOME_COLUMN:
                value = -3.0
            values[target] = np.full(len(predictors), value, dtype=float)
        return pd.DataFrame(values, index=predictors.index)


class _FakeQRF(SPIChainDouble):
    fit_weight_kinds: list[str] = []
    fit_weight_values: list[np.ndarray] = []
    #: Each fit's weight kind, gate calibration and fold groups, in fit order.
    fit_gates: list[tuple[str, str, np.ndarray | None]] = []

    def __init__(
        self, *, n_estimators: int, seed: int, gate_calibration: str = "in_sample"
    ) -> None:
        assert n_estimators > 0
        assert seed >= 0
        self.gate_calibration = gate_calibration

    def fit(
        self,
        frame,
        predictors: list[str],
        targets: list[str],
        *,
        weights: str,
        groups: np.ndarray | None = None,
    ) -> _FakeFittedQRF:
        assert predictors
        resolved = frame.resolve_weights("person")
        assert resolved.kind.value == weights
        assert (resolved.values > 0).all()
        assert groups is None or len(groups) == len(resolved.values)
        self.fit_weight_kinds.append(resolved.kind.value)
        self.fit_weight_values.append(resolved.values.copy())
        self.fit_gates.append((resolved.kind.value, self.gate_calibration, groups))
        return _FakeFittedQRF(
            tuple(targets), resolved.kind.value, self.gate_calibration
        )


def _dead_support(
    *,
    drop_stage2: str | None = None,
    drop_hmrc_leaf: str | None = None,
    drop_income_component: str | None = None,
):
    household = pd.DataFrame(
        {
            "household_id": np.arange(1, 5, dtype="int64"),
            "household_weight": [10.0, 20.0, 30.0, 40.0],
            "region": ["LONDON", "WALES", "LONDON", "WALES"],
            "clone_index": [0, 0, 1, 1],
            "household_is_capital_gains_clone": [False, True, False, True],
        }
    )
    person_columns: dict[str, object] = {
        "person_id": np.arange(101, 105, dtype="int64"),
        "person_household_id": np.arange(1, 5, dtype="int64"),
        "person_benunit_id": np.arange(201, 205, dtype="int64"),
        "age": [30, 40, 50, 60],
        "gender": ["MALE", "FEMALE", "MALE", "FEMALE"],
        # Each one-person benefit unit is its own claimant.
        "is_uc_claimant": np.ones(4, dtype=bool),
        # The bridge predictors and the recipient income rule read these.
        "employment_status": ["FT_EMPLOYED"] * 4,
        "miscellaneous_income": np.zeros(4, dtype=float),
    }
    for position, column in enumerate(SPI_INCOME_IMPUTATION_COLUMNS, start=1):
        if column == drop_income_component:
            continue
        person_columns[column] = np.arange(
            position,
            position + 4,
            dtype=float,
        )
    for position, column in enumerate(FRS_HMRC_RETAINED_LEAF_COLUMNS, start=1):
        if column == drop_hmrc_leaf:
            continue
        person_columns[column] = np.arange(
            position,
            position + 4,
            dtype=float,
        )
    for position, column in enumerate(FRS_ONLY_SPI_FILL_PERSON_COLUMNS, start=1):
        if column in SPI_STAGE2_REVIEWED_ABSENT_OUTPUTS or column == drop_stage2:
            continue
        person_columns[column] = np.arange(
            position,
            position + 4,
            dtype=float,
        )
    # The root stage writes the owner-manager flags as booleans that follow its
    # rules, and no income share without an owner (microcosm#1095).
    owners = np.array([True, False, True, False])
    for column, values in {
        "stands_as_sole_owner_or_partner_of_company": owners,
        "is_engaged_in_owned_company_trade": owners,
        "owned_company_is_main_employment": owners,
        "owned_company_carries_on_trade": np.array([True, False, False, False]),
        "owned_company_carries_on_property_business": np.array(
            [False, False, True, False]
        ),
        "owned_company_income_share": np.where(owners, 0.5, 0.0),
    }.items():
        if column in person_columns:
            person_columns[column] = values
    person_columns["individual_savings_account_interest_income"] = np.zeros(
        4, dtype=float
    )
    person = pd.DataFrame(person_columns)
    benunit = pd.DataFrame({"benunit_id": np.arange(201, 205, dtype="int64")})
    dead = create_uk_spi_support_tables(
        person=person,
        benunit=benunit,
        household=household,
        selected_household_ids=(1, 2, 3, 4),
        source_year=2023,
    )
    support = replace_uk_spi_support_tables(
        person=dead.person,
        benunit=dead.benunit,
        household=dead.household,
        seed=7,
        source_year=2023,
    )
    # The SPI income stage refuses the artifact's bare clone_index, which no
    # spine stage writes (microcosm#931).
    return replace(support, household=support.household.drop(columns="clone_index"))


def _write_donor(path: Path, *, drop: str | None = None) -> None:
    donor = pd.DataFrame(
        {
            "SEX": [1, 2, 1, 2],
            "FACT": [1.0, 2.0, 3.0, 4.0],
            "GORCODE": [7, 10, 7, 10],
            "AGERANGE": [2, 3, 4, 5],
            "PAY": [20_000.0, 30_000.0, 40_000.0, 50_000.0],
            "EPB": [0.0, 100.0, 0.0, 100.0],
            "EXPS": [0.0, 50.0, 100.0, 150.0],
            "TAXTERM": [0.0, 0.0, 200.0, 200.0],
            "INCPBEN": [0.0, 0.0, 0.0, 0.0],
            "OSSBEN": [0.0, 0.0, 0.0, 0.0],
            "UBISJA": [0.0, 0.0, 0.0, 0.0],
            "MOTHINC": [-25.0, 0.0, 75.0, -50.0],
            "OTHERINC": [0.0, 0.0, 0.0, 0.0],
            "PROFITS": [1_000.0, 2_000.0, 3_000.0, 4_000.0],
            "CAPALL": [0.0, 100.0, 200.0, 300.0],
            "LOSSBF": [0.0, 0.0, 100.0, 100.0],
            "SRP": [0.0, 0.0, 500.0, 1_000.0],
            "INCBBS": [100.0, 200.0, 300.0, 400.0],
            "DIVIDENDS": [10.0, 20.0, 30.0, 40.0],
            "PENSION": [0.0, 0.0, 500.0, 1_000.0],
            "INCPROP": [0.0, 250.0, 500.0, 750.0],
            "OTHERINV": [5.0, 10.0, 15.0, 20.0],
            "GIFTAID": [10.0, 20.0, 30.0, 40.0],
            "GIFTINV": [1.0, 2.0, 3.0, 4.0],
            # Restricted residential finance costs carrying the tape's 20%
            # relief in TAX_CRED (microcosm#1106).
            "LLIR_RESTRICT_AMT_TOT": [0.0, 0.0, 200.0, 300.0],
            "TAX_CRED": [0.0, 0.0, 40.0, 60.0],
            # Annex A bridge codes, consistent with the leaves above: pay is
            # every record's main source, every record files trade pages, and
            # the two State Pension recipients are at State Pension age.
            "MAINSRCE": [1, 1, 1, 1],
            "SEINC_NUM": [1, 1, 1, 1],
            "SPA": [0, 0, 1, 1],
        }
    )
    donor = _with_exact_spi_totals(donor)
    if drop is not None:
        donor = donor.drop(columns=[drop])
    donor.to_csv(path, sep="\t", index=False)


def _with_exact_spi_totals(frame: pd.DataFrame) -> pd.DataFrame:
    """The tape with Annex A's TEI, TII and TI set from each record's leaves."""

    frame = frame.copy()
    employment = (
        (frame["PAY"] + frame["EPB"] - frame["EXPS"]).clip(lower=0.0)
        + frame["INCPBEN"]
        + frame["OSSBEN"]
        + frame["TAXTERM"]
        + frame["UBISJA"]
        + frame["MOTHINC"]
    )
    self_employment = (frame["PROFITS"] - frame["CAPALL"] - frame["LOSSBF"]).clip(
        lower=0.0
    )
    frame["TEI"] = (
        employment
        + frame["OTHERINC"]
        + frame["SRP"]
        + frame["PENSION"]
        + self_employment
    )
    frame["TII"] = (
        frame["OTHERINV"] + frame["DIVIDENDS"] + frame["INCPROP"] + frame["INCBBS"]
    )
    frame["TI"] = frame["TEI"] + frame["TII"]
    return frame


def _bypass_reviewed_donor_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the synthetic donor's non-production identity explicit in tests."""

    monkeypatch.setattr(spi_income, "_verify_spi_donor_identity", lambda _: None)


__all__ = [name for name in globals() if not name.startswith("__")]
