from __future__ import annotations

import ast
import os
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.acs_transfer as acs_transfer_module
import microcosm.build.us_runtime.acs_transfer_bank as acs_transfer_bank_module
import microcosm.build.us_runtime.immigration as immigration_module
from microcosm.build.frame_checkpoint import write_frame_checkpoint
from microcosm.build.serialization_dtypes import CANONICAL_STRING_DTYPE
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DEFERRED_GEOGRAPHY_INPUTS,
    ACS_DONOR_CHANNEL_AUTO,
    ACS_GROUP_TRANSFER_PREDICTORS,
    ACS_NATIVE_PERSON_INPUTS,
    ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS,
    ACS_PERSON_TRANSFER_PREDICTORS,
    AcsTransferResult,
    acs_adult_care_qualifying_rows,
    acs_transfer_donor_requirements,
    declared_acs_transfer_target_families,
    default_acs_transfer_target_families,
    transfer_acs_inputs,
)
from microcosm.build.us_runtime.acs_transfer_bank import (
    AcsTransferTargetBankStore,
)
from microcosm.build.us_runtime.immigration import (
    HumanitarianDraw,
    ImmigrationControls,
    UndocumentedControls,
)
from microcosm.build.us_runtime.puf_support import clone_us_frame_for_puf_support
from microcosm.build.us_runtime.spine_assembly import assemble_spines
from microcosm.fit import QRF, Regime
from microcosm.frame import US_SCHEMA, EntitySchema, Frame, WeightKind, Weights
from microcosm.frame.adapters.policyengine_us import (
    PolicyEngineUSVariableMetadataIndex,
)
from test_support.microcosm_build.qrf_chain_doubles import FitPredictChainDouble

SCHEMA = EntitySchema(group_entities=("household", "tax_unit"))

_BANK_FAMILY = "fixture_banked_three_target"
_BANK_TARGETS = (
    "qualified_dividend_income",
    "pre_subsidy_rent",
    "takes_up_medicaid_if_eligible",
)


def _bank_identity(name: str = "current") -> dict[str, object]:
    return {
        "artifact_kind": "fixture_acs_transfer_target_bank_identity",
        "fixture_version": 1,
        "name": name,
    }


def _bank_store(
    root: Path,
    *,
    identity_name: str = "current",
) -> AcsTransferTargetBankStore:
    return AcsTransferTargetBankStore(
        root,
        identity=_bank_identity(identity_name),
    )


def _bank_paths(bank: AcsTransferTargetBankStore) -> tuple[Path, ...]:
    return tuple(
        bank.target_path(index, target) for index, target in enumerate(_BANK_TARGETS)
    )


def _donor_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 9, dtype=np.int64),
            "person_household_id": np.asarray(
                [100, 100, 200, 200, 300, 300, 400, 400], dtype=np.int64
            ),
            "person_tax_unit_id": np.asarray(
                [10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64
            ),
            "age": [45.0, 43.0, 30.0, 8.0, 68.0, 66.0, 39.0, 17.0],
            "is_female": [False, True, True, False, False, True, True, False],
            "PRCITSHP": [1, 1, 1, 1, 1, 1, 5, 5],
            "PENATVTY": [57, 57, 57, 57, 57, 57, 164, 373],
            "PEINUSYR": [0, 0, 0, 0, 0, 0, 28, 24],
            "is_household_head": [True, False, True, False, True, False, True, False],
            "employment_income_before_lsr": [
                80_000.0,
                np.nan,
                35_000.0,
                0.0,
                0.0,
                0.0,
                120_000.0,
                4_000.0,
            ],
            "self_employment_income_before_lsr": [
                np.nan,
                5_000.0,
                0.0,
                0.0,
                1_000.0,
                0.0,
                20_000.0,
                0.0,
            ],
            "taxable_interest_income": [
                500.0,
                100.0,
                50.0,
                0.0,
                2_000.0,
                1_000.0,
                5_000.0,
                10.0,
            ],
            "qualified_dividend_income": [
                900.0,
                200.0,
                80.0,
                20.0,
                3_000.0,
                1_500.0,
                8_000.0,
                40.0,
            ],
            "pre_subsidy_rent": [
                0.0,
                0.0,
                18_000.0,
                0.0,
                0.0,
                0.0,
                24_000.0,
                0.0,
            ],
            "real_estate_taxes": [
                6_000.0,
                0.0,
                0.0,
                0.0,
                2_000.0,
                0.0,
                9_000.0,
                0.0,
            ],
            "takes_up_medicaid_if_eligible": [
                False,
                False,
                True,
                True,
                False,
                True,
                False,
                True,
            ],
        },
        index=pd.Index(np.arange(101, 109), name="donor_person_row"),
    )
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": np.asarray([10, 20, 30, 40], dtype=np.int64),
            "first_home_mortgage_balance": [250_000.0, 120_000.0, 5_000.0, 400_000.0],
            "takes_up_eitc": [False, True, False, True],
        },
        index=pd.Index([201, 202, 203, 204], name="donor_tax_unit_row"),
    )
    household = pd.DataFrame(
        {
            "household_id": np.asarray([100, 200, 300, 400], dtype=np.int64),
            "state_fips": [6, 6, 36, 36],
            "tenure_type": [
                "OWNED_WITH_MORTGAGE",
                "RENTED",
                "OWNED_OUTRIGHT",
                "RENTED",
            ],
        },
        index=pd.Index([301, 302, 303, 304], name="donor_household_row"),
    )
    return Frame(
        {"person": person, "household": household, "tax_unit": tax_unit},
        SCHEMA,
        {
            "household": Weights(
                np.asarray([100.0, 200.0, 150.0, 250.0]),
                WeightKind.CALIBRATED,
            )
        },
        pd.Series(
            "asec_puf",
            index=person.index,
            dtype=object,
        ),
    )


def _recipient_frame() -> Frame:
    person = pd.DataFrame(
        {
            "person_id": np.arange(101, 107, dtype=np.int64),
            "person_household_id": np.asarray(
                [1_100, 1_100, 1_200, 1_300, 1_300, 1_300], dtype=np.int64
            ),
            "person_tax_unit_id": np.asarray(
                [110, 110, 120, 130, 130, 130], dtype=np.int64
            ),
            "age": [41.0, 40.0, 27.0, 72.0, 69.0, 15.0],
            "is_female": [False, True, True, False, True, False],
            "CIT": [1, 1, 5, 1, 1, 5],
            "POBP": [6, 6, 164, 36, 36, 373],
            "YOEP": [np.nan, np.nan, 2023, np.nan, np.nan, 2015],
            "is_household_head": [True, False, True, True, False, False],
            "employment_income_before_lsr": [
                65_000.0,
                np.nan,
                48_000.0,
                0.0,
                0.0,
                2_000.0,
            ],
            "self_employment_income_before_lsr": [
                np.nan,
                3_000.0,
                10_000.0,
                0.0,
                0.0,
                0.0,
            ],
            # Native ACS mapping wins even though the donor offers this PUF leaf.
            "taxable_interest_income": [11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
            # Pinned to the canonical storage: bare lists infer the
            # environment-default string storage (pyarrow when installed),
            # which would force the no-op canonicalization rewrite these
            # tests assert never happens.
            "native_label": pd.array(
                ["a", "b", "c", "d", "e", "f"], dtype=CANONICAL_STRING_DTYPE
            ),
        },
        index=pd.Index(np.arange(501, 507), name="acs_person_row"),
    )
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": np.asarray([110, 120, 130], dtype=np.int64),
            "native_tax_unit_marker": [1.0, 2.0, 3.0],
        },
        index=pd.Index([601, 602, 603], name="acs_tax_unit_row"),
    )
    household = pd.DataFrame(
        {
            "household_id": np.asarray([1_100, 1_200, 1_300], dtype=np.int64),
            "state_fips": [6, 36, 36],
            "tenure_type": pd.array(
                ["OWNED_WITH_MORTGAGE", "RENTED", "RENTED"],
                dtype=CANONICAL_STRING_DTYPE,
            ),
        },
        index=pd.Index([701, 702, 703], name="acs_household_row"),
    )
    return Frame(
        {"person": person, "household": household, "tax_unit": tax_unit},
        SCHEMA,
        {"household": Weights(np.asarray([50.0, 60.0, 70.0]), WeightKind.DESIGN)},
        pd.Series("acs_2024_1yr", index=person.index, dtype=object),
    )


def _mixed_immigration_recipient() -> Frame:
    """One immutable ASEC row followed by ACS rows with paired null targets."""

    base = _recipient_frame()
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    person = tables["person"]
    for column in ("PRCITSHP", "PENATVTY", "PEINUSYR"):
        person[column] = np.nan
    immutable_index = person.index[0]
    person.loc[immutable_index, ["CIT", "POBP", "YOEP"]] = np.nan
    person.loc[immutable_index, ["PRCITSHP", "PENATVTY", "PEINUSYR"]] = [
        5,
        200,
        27,
    ]
    person["ssn_card_type"] = pd.Series(
        ["OTHER_NON_CITIZEN", *([np.nan] * (len(person) - 1))],
        index=person.index,
        dtype=object,
    )
    person["immigration_status_str"] = pd.Series(
        ["PAROLED_ONE_YEAR", *([np.nan] * (len(person) - 1))],
        index=person.index,
        dtype=object,
    )
    return Frame(
        tables,
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
        base.strata,
        mass_log=base.mass_log,
    )


def _small_immigration_controls(
    *,
    ukraine_target: float = 60.0,
) -> ImmigrationControls:
    source = "https://example.com/immigration-control"
    return ImmigrationControls(
        undocumented=UndocumentedControls(
            workers=1.0,
            students=1.0,
            population_anchor=1.0,
            sources={
                "undocumented_workers": source,
                "undocumented_students": source,
                "undocumented_population_anchor": source,
            },
        ),
        humanitarian=(
            HumanitarianDraw(
                category="paroled_one_year",
                origin="afghanistan",
                status="PAROLED_ONE_YEAR",
                target=50.0,
                source=source,
            ),
            HumanitarianDraw(
                category="paroled_one_year",
                origin="ukraine",
                status="PAROLED_ONE_YEAR",
                target=ukraine_target,
                source=source,
            ),
            HumanitarianDraw(
                category="tps",
                origin="venezuela",
                status="TPS",
                target=70.0,
                source=source,
            ),
        ),
    )


def _no_humanitarian_controls() -> ImmigrationControls:
    controls = _small_immigration_controls()
    return ImmigrationControls(
        undocumented=controls.undocumented,
        humanitarian=(),
    )


def _replace_column(
    frame: Frame,
    entity: str,
    column: str,
    values: object,
) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    tables[entity][column] = values
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
    )


def _drop_column(frame: Frame, entity: str, column: str) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    tables[entity] = tables[entity].drop(columns=[column])
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
    )


def _with_columns(
    frame: Frame,
    entity: str,
    columns: dict[str, object],
) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    for column, values in columns.items():
        tables[entity][column] = values
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
    )


def _with_metadata(frame: Frame, metadata: dict[str, object]) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    tables.update({name: frame.link(name).copy() for name in frame.links})
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=metadata,
    )


def _with_full_us_schema(frame: Frame) -> Frame:
    """Promote the compact transfer fixture to all PolicyEngine-US grains."""

    tables = {name: frame.table(name).copy() for name in frame.entities}
    person = tables["person"]
    household_ids = person["person_household_id"].to_numpy(copy=True)
    for entity in ("spm_unit", "family", "marital_unit"):
        person[f"person_{entity}_id"] = household_ids
        tables[entity] = pd.DataFrame(
            {f"{entity}_id": np.unique(household_ids)},
        )
    return Frame(
        tables,
        US_SCHEMA,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
    )


def _conditioning_frames() -> tuple[Frame, Frame]:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "social_security_retirement": [
                100.0,
                0.0,
                0.0,
                0.0,
                800.0,
                700.0,
                0.0,
                0.0,
            ],
            "social_security_disability": [0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "social_security_dependents": [0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            "social_security_survivors": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 40.0, 10.0],
            "taxable_private_pension_income": [
                0.0,
                0.0,
                0.0,
                0.0,
                900.0,
                800.0,
                0.0,
                0.0,
            ],
            "tax_exempt_private_pension_income": [
                0.0,
                0.0,
                0.0,
                0.0,
                100.0,
                50.0,
                0.0,
                0.0,
            ],
            "taxable_public_pension_income": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            "tax_exempt_public_pension_income": [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            "taxable_ira_distributions": [0.0, 0.0, 0.0, 0.0, 200.0, 100.0, 0.0, 0.0],
            "tax_exempt_interest_income": [0.0, 0.0, 0.0, 0.0, 50.0, 20.0, 0.0, 0.0],
            "non_qualified_dividend_income": [
                50.0,
                10.0,
                0.0,
                0.0,
                100.0,
                50.0,
                200.0,
                0.0,
            ],
            "RNT_VAL": [0.0, 0.0, 0.0, 0.0, 300.0, 0.0, 500.0, 0.0],
            "rental_income": [-100_000.0] * 8,
            "estate_income": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, np.nan],
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "acs_social_security_income": [100.0, np.nan, 50.0, 0.0, np.nan, 10.0],
            "acs_retirement_income": [0.0, np.nan, 0.0, 1_200.0, np.nan, 0.0],
            "acs_interest_dividend_rental_income": [
                -100.0,
                np.nan,
                80.0,
                2_000.0,
                np.nan,
                0.0,
            ],
        },
    )
    return donor, recipient


def _channel_copy(
    frame: Frame,
    *,
    channel: str,
    offset: int,
    target_value: float,
) -> Frame:
    tables = {name: frame.table(name).copy() for name in frame.entities}
    person = tables["person"]
    person["person_id"] = person["person_id"] + offset
    person["person_household_id"] = person["person_household_id"] + offset
    person["person_tax_unit_id"] = person["person_tax_unit_id"] + offset
    person["person_support_channel"] = channel
    person["qualified_dividend_income"] = target_value
    tables["household"]["household_id"] = tables["household"]["household_id"] + offset
    tables["tax_unit"]["tax_unit_id"] = tables["tax_unit"]["tax_unit_id"] + offset
    return Frame(
        tables,
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
        pd.Series(channel, index=person.index, dtype=object),
        mass_log=frame.mass_log,
    )


class _MeanQRF(FitPredictChainDouble):
    calls: list[dict[str, object]] = []

    def __init__(self, *, n_estimators: int, seed: int) -> None:
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(
        self,
        frame: Frame,
        predictors: list[str],
        targets: list[str],
        *,
        weights: str,
    ) -> _MeanFitted:
        entity = frame.column_entity(targets[0])
        table = frame.table(entity)
        weight_kind = frame.resolve_weights(entity).kind.value
        assert weights == weight_kind
        call = {
            "entity": entity,
            "predictors": tuple(predictors),
            "features": table.loc[:, predictors].copy(),
            "targets": table.loc[:, targets].copy(),
            "seed": self.seed,
            "weight_kind": weight_kind,
        }
        self.calls.append(call)
        means = {target: float(table[target].mean()) for target in targets}
        return _MeanFitted(means, weight_kind)


class _MeanFitted:
    def __init__(self, means: dict[str, float], weight_kind: str) -> None:
        self.means = means
        self.weight_kind = weight_kind

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        assert all(dtype == np.dtype("float64") for dtype in frame.dtypes)
        assert np.isfinite(frame.to_numpy()).all()
        return pd.DataFrame(
            {
                target: np.full(len(frame), value, dtype=np.float64)
                for target, value in self.means.items()
            },
            index=frame.index,
        )


def _run_bank_fixture(
    target_bank: AcsTransferTargetBankStore | None = None,
    *,
    seed: int = 37,
) -> AcsTransferResult:
    return transfer_acs_inputs(
        _recipient_frame(),
        _donor_frame(),
        target_families={"person": {_BANK_FAMILY: _BANK_TARGETS}},
        seed=seed,
        n_estimators=1,
        target_bank=target_bank,
        regime_evidence_targets=tuple(("person", target) for target in _BANK_TARGETS),
    )


def _assert_transfer_results_exact(
    actual: AcsTransferResult,
    expected: AcsTransferResult,
) -> None:
    assert actual.frame.schema == expected.frame.schema
    assert actual.frame.entities == expected.frame.entities
    for entity in expected.frame.entities:
        pd.testing.assert_frame_equal(
            actual.frame.table(entity),
            expected.frame.table(entity),
            check_dtype=True,
            check_exact=True,
        )
    for entity in expected.frame.weighted_entities:
        actual_weights = actual.frame.weights_for(entity)
        expected_weights = expected.frame.weights_for(entity)
        assert actual_weights.kind is expected_weights.kind
        np.testing.assert_array_equal(actual_weights.values, expected_weights.values)
    pd.testing.assert_series_equal(
        actual.frame.strata,
        expected.frame.strata,
        check_dtype=True,
        check_exact=True,
    )
    assert actual.frame.mass_log == expected.frame.mass_log
    assert actual.frame.metadata == expected.frame.metadata
    assert actual.imputed_inputs == expected.imputed_inputs
    assert actual.fit_records == expected.fit_records
    assert actual.deferred_inputs == expected.deferred_inputs
    assert actual.resolved_donor_channel == expected.resolved_donor_channel


def _lock_bank_fixture_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "1")
    monkeypatch.setenv("POPULACE_FIT_PREDICT_WORKERS", "1")


def _assert_bank_receipt(
    bank: AcsTransferTargetBankStore,
    *,
    sources: tuple[str, ...],
    load_statuses: tuple[str, ...],
) -> dict[str, dict[str, object]]:
    targets = bank.receipt()["targets"]
    assert tuple(targets[str(index)]["source"] for index in range(3)) == sources
    assert (
        tuple(targets[str(index)]["load_status"] for index in range(3)) == load_statuses
    )
    return targets


def test_default_transfer_preserves_native_fields_and_registers_added_inputs() -> None:
    donor = _donor_frame()
    recipient = _recipient_frame()
    native_person = recipient.table("person").copy(deep=True)
    native_tax_unit = recipient.table("tax_unit").copy(deep=True)

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {
                "puf_tax_itemization": ("qualified_dividend_income",),
                "housing": ("pre_subsidy_rent",),
                "benefit_participation": ("takes_up_medicaid_if_eligible",),
            },
            "tax_unit": {
                "puf_tax_itemization": ("first_home_mortgage_balance",),
                "benefit_participation": ("takes_up_eitc",),
            },
        },
        donor_spine="asec_puf_test",
        seed=17,
        n_estimators=5,
    )

    person = result.frame.table("person")
    tax_unit = result.frame.table("tax_unit")
    pd.testing.assert_series_equal(
        person["taxable_interest_income"],
        native_person["taxable_interest_income"],
    )
    pd.testing.assert_series_equal(
        person["native_label"], native_person["native_label"]
    )
    pd.testing.assert_series_equal(
        tax_unit["native_tax_unit_marker"],
        native_tax_unit["native_tax_unit_marker"],
    )
    assert set(person.columns) - set(native_person.columns) == {
        "pre_subsidy_rent",
        "qualified_dividend_income",
        "takes_up_medicaid_if_eligible",
    }
    assert set(tax_unit.columns) - set(native_tax_unit.columns) == {
        "first_home_mortgage_balance",
        "takes_up_eitc",
    }
    assert person["takes_up_medicaid_if_eligible"].dtype == np.dtype(bool)
    assert tax_unit["takes_up_eitc"].dtype == np.dtype(bool)
    returned_columns = set().union(
        *(set(result.frame.table(entity).columns) for entity in result.frame.entities)
    )
    assert not any(column.startswith("__acs_transfer_") for column in returned_columns)

    provenance = {entry.column: entry for entry in result.imputed_inputs}
    assert set(provenance) == {
        "pre_subsidy_rent",
        "qualified_dividend_income",
        "takes_up_medicaid_if_eligible",
        "first_home_mortgage_balance",
        "takes_up_eitc",
    }
    assert all(entry.donor_spine == "asec_puf_test" for entry in provenance.values())
    assert all(entry.donor_channel is None for entry in provenance.values())
    assert all(entry.weight_kind == "calibrated" for entry in provenance.values())
    assert all(entry.patterns for entry in provenance.values())
    assert all(
        pattern.weight_kind == "calibrated"
        for entry in provenance.values()
        for pattern in entry.patterns
    )
    assert provenance["qualified_dividend_income"].entity == "person"
    assert provenance["first_home_mortgage_balance"].entity == "tax_unit"
    assert set(ACS_GROUP_TRANSFER_PREDICTORS).issubset(
        provenance["first_home_mortgage_balance"].predictors
    )
    housing = provenance["pre_subsidy_rent"]
    assert all(
        "__acs_transfer_is_household_head" in pattern.predictors
        and "__acs_transfer_tenure_code" in pattern.predictors
        for pattern in housing.patterns
    )
    assert {record.weight_kind for record in result.fit_records} == {"calibrated"}
    fit_names = {record.fit_name for record in result.fit_records}
    for prefix in (
        "acs_transfer:person:benefit_participation",
        "acs_transfer:person:housing",
        "acs_transfer:person:puf_tax_itemization",
        "acs_transfer:tax_unit:benefit_participation",
        "acs_transfer:tax_unit:puf_tax_itemization",
    ):
        assert any(name.startswith(prefix) for name in fit_names)


def test_default_families_exclude_runtime_owned_take_up_columns() -> None:
    families = default_acs_transfer_target_families(_donor_frame())

    assert "qualified_dividend_income" in families["person"]["puf_tax_itemization"]
    assert families["person"]["housing"] == ("pre_subsidy_rent",)
    assert ACS_NATIVE_PERSON_INPUTS.isdisjoint(
        families["person"]["puf_tax_itemization"]
    )
    assert "benefit_participation" not in families["person"]
    assert (
        "first_home_mortgage_balance" in (families["tax_unit"]["puf_tax_itemization"])
    )
    assert "benefit_participation" not in families["tax_unit"]


def test_explicit_declared_plan_preserves_deferred_geography(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {
        "person": {
            "puf_tax_itemization": ("qualified_dividend_income",),
        }
    }
    monkeypatch.setattr(
        acs_transfer_module,
        "declared_acs_transfer_target_families",
        lambda: plan,
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    result = transfer_acs_inputs(
        _recipient_frame(),
        _donor_frame(),
        target_families=plan,
        donor_channel=None,
        seed=3,
        n_estimators=1,
    )

    assert result.deferred_inputs == tuple(sorted(ACS_DEFERRED_GEOGRAPHY_INPUTS))


def test_declared_families_are_independent_of_release_coverage_surface() -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "has_esi": [True, False, True, False, True, False, True, False],
            "is_blind": [False, False, False, False, True, False, False, False],
            "ssn_card_type": ["CITIZEN"] * 6 + ["NONE", "NONE"],
        },
    )
    donor = _with_columns(
        donor,
        "household",
        {"county_fips": [1, 3, 5, 7]},
    )

    families = default_acs_transfer_target_families(donor)

    assert families["person"]["model_required_boolean"] == (
        "has_esi",
        "is_blind",
    )
    declared = {
        target
        for entity_families in families.values()
        for targets in entity_families.values()
        for target in targets
    }
    assert "county_fips" not in declared
    assert "employment_income_before_lsr" not in declared
    assert "age" not in declared
    production_declared = declared_acs_transfer_target_families()
    production_targets = {
        target
        for entity_families in production_declared.values()
        for targets in entity_families.values()
        for target in targets
    }
    assert production_targets.isdisjoint(
        {
            "immigration_status_str",
            "selected_marketplace_plan_benchmark_ratio",
            "ssn_card_type",
            "takes_up_aca_if_eligible",
            "takes_up_eitc",
            "takes_up_medicaid_if_eligible",
            "takes_up_snap_if_eligible",
            "takes_up_tanf_if_eligible",
            "weekly_hours_worked_before_lsr",
        }
    )
    assert "has_esi" in production_declared["person"]["model_required_boolean"]
    assert "receives_wic" in production_declared["person"]["model_required_boolean"]


def test_donor_requirements_include_immigration_source_evidence_triplet() -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "ssn_card_type": ["CITIZEN"] * 6 + ["NONE", "NONE"],
            "immigration_status_str": ["CITIZEN"] * 6
            + ["UNDOCUMENTED", "UNDOCUMENTED"],
        },
    )
    plan = {
        "person": {
            "source_operator_immigration": (
                "ssn_card_type",
                "immigration_status_str",
            )
        }
    }

    requirements = acs_transfer_donor_requirements(donor, plan)

    assert {"PRCITSHP", "PENATVTY", "PEINUSYR"}.issubset(requirements["person"])

    acs_tables = {entity: donor.table(entity).copy() for entity in donor.entities}
    acs_person = acs_tables["person"].rename(
        columns={"PRCITSHP": "CIT", "PENATVTY": "POBP"}
    )
    acs_person = acs_person.drop(columns=["PEINUSYR"])
    acs_person["YOEP"] = [np.nan] * 6 + [2023, 2015]
    acs_tables["person"] = acs_person
    acs_donor = Frame(
        acs_tables,
        donor.schema,
        {entity: donor.weights_for(entity) for entity in donor.weighted_entities},
        donor.strata,
        mass_log=donor.mass_log,
    )
    acs_requirements = acs_transfer_donor_requirements(acs_donor, plan)
    assert {"CIT", "POBP", "YOEP"}.issubset(acs_requirements["person"])

    tables = {entity: donor.table(entity).copy() for entity in donor.entities}
    tables["person"] = tables["person"].drop(columns=["PEINUSYR"])
    incomplete = Frame(
        tables,
        donor.schema,
        {entity: donor.weights_for(entity) for entity in donor.weighted_entities},
        donor.strata,
        mass_log=donor.mass_log,
    )
    with pytest.raises(ValueError, match="incomplete donor evidence triplet"):
        acs_transfer_donor_requirements(incomplete, plan)


def test_declared_plan_carries_the_23_stage_base_surface() -> None:
    """The M/N/O donor repairs must reach the ACS spine through the plan."""

    person = declared_acs_transfer_target_families()["person"]
    itemization = set(person["puf_tax_itemization"])
    # The 23-stage base observes partnership SE earnings (buildl's exclusion
    # is stale there), and since microcosm#1258 the donor carries Schedule E
    # line 32 by entity, so both entity shares and their passive subset
    # travel to the ACS spine.
    assert "partnership_self_employment_net_earnings" in itemization
    assert {
        "partnership_income",
        "s_corp_income",
        "passive_partnership_s_corp_income",
    } <= itemization
    # The Schedule D capital-gain-distributions memo leg is DERIVED from its
    # transferred parents (route exclusivity at the packaged share), never
    # fitted: an independent fit would break the base's accounting identity.
    from microcosm.build.us_runtime.acs_transfer import (
        ACS_DERIVED_TRANSFER_INPUTS,
    )

    assert "capital_gain_details" not in person
    assert "schedule_d_capital_gain_distributions" not in itemization
    assert ACS_DERIVED_TRANSFER_INPUTS == ("schedule_d_capital_gain_distributions",)
    # The CDCC adult-care leg: qualifying-person flag + expense carrier.
    assert person["adult_care"] == (
        "is_incapable_of_self_care",
        "pre_subsidy_care_expenses",
    )
    # The 23-stage base zeroed the second-home mortgage legs; the plan must
    # not declare all-engine-default donor targets.
    tax_unit = set(
        declared_acs_transfer_target_families()["tax_unit"]["puf_tax_itemization"]
    )
    assert "first_home_mortgage_balance" in tax_unit
    assert tax_unit.isdisjoint(
        {
            "second_home_mortgage_balance",
            "second_home_mortgage_interest",
            "second_home_mortgage_origination_year",
        }
    )
    assert declared_acs_transfer_target_families()["spm_unit"][
        "model_required_boolean"
    ] == ("receives_snap", "receives_tanf")


def test_explicit_transfer_adds_requested_model_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        immigration_module, "us_immigration_controls", _no_humanitarian_controls
    )
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "has_esi": [True, False, True, False, True, False, True, False],
            "is_blind": [False, False, False, False, True, False, False, False],
            "other_medical_expenses": [10.0, 0.0, 5.0, 0.0, 8.0, 1.0, 0.0, 2.0],
            "ssn_card_type": ["CITIZEN"] * 6 + ["OTHER_NON_CITIZEN", "NONE"],
            "immigration_status_str": ["CITIZEN"] * 6
            + ["LEGAL_PERMANENT_RESIDENT", "UNDOCUMENTED"],
        },
    )
    required = {
        "has_esi",
        "is_blind",
        "other_medical_expenses",
        "ssn_card_type",
        "immigration_status_str",
    }
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={
            "person": {
                "model_required_boolean": ("has_esi", "is_blind"),
                "model_required_categorical": (
                    "ssn_card_type",
                    "immigration_status_str",
                ),
                "model_required_numeric": ("other_medical_expenses",),
            }
        },
        seed=4,
        n_estimators=1,
        max_targets_per_fit=1,
    )

    person = result.frame.person
    assert required.issubset(person.columns)
    assert {entry.column for entry in result.imputed_inputs}.issuperset(required)
    required_families = {
        entry.family.split("__batch_", 1)[0]
        for entry in result.imputed_inputs
        if entry.column in required
    }
    assert required_families == {
        "model_required_boolean",
        "model_required_categorical",
        "model_required_numeric",
    }
    assert (
        person["ssn_card_type"].eq("CITIZEN").tolist() == person["CIT"].ne(5).tolist()
    )
    observed_pairs = set(
        zip(
            donor.person["ssn_card_type"],
            donor.person["immigration_status_str"],
            strict=True,
        )
    )
    imputed_pairs = set(
        zip(
            person["ssn_card_type"],
            person["immigration_status_str"],
            strict=True,
        )
    )
    assert imputed_pairs <= observed_pairs
    joint_calls = [
        call
        for call in _MeanQRF.calls
        if "__acs_transfer_immigration_status_pair" in call["targets"]
    ]
    assert joint_calls
    assert all(
        "ssn_card_type" not in call["targets"]
        and "immigration_status_str" not in call["targets"]
        for call in joint_calls
    )
    assert {
        "__acs_transfer_is_us_citizen",
        "__acs_transfer_birth_country_code",
        "__acs_transfer_arrival_year",
    }.issubset(joint_calls[0]["predictors"])


def test_joint_immigration_codec_never_emits_constrained_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constrained = [
        "PAROLED_ONE_YEAR",
        "REFUGEE",
        "ASYLEE",
        "DEPORTATION_WITHHELD",
        "TPS",
        "CUBAN_HAITIAN_ENTRANT",
        "DACA",
        "REFUGEE",
    ]
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "ssn_card_type": ["OTHER_NON_CITIZEN"] * 8,
            "immigration_status_str": constrained,
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(
        immigration_module,
        "us_immigration_controls",
        _no_humanitarian_controls,
    )

    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={
            "person": {
                "source_operator_immigration": (
                    "ssn_card_type",
                    "immigration_status_str",
                )
            }
        },
        donor_channel=None,
        n_estimators=1,
    )

    assert set(result.frame.person["immigration_status_str"]) <= {
        "CITIZEN",
        "LEGAL_PERMANENT_RESIDENT",
    }
    encoding = acs_transfer_module._target_encodings(
        donor.person,
        targets=("ssn_card_type", "immigration_status_str"),
    )["immigration_status_str"]
    assert not {pair[1] for pair in encoding.categories}.intersection(constrained)


def test_transfer_rederives_entrant_and_daca_only_on_compatible_acs_cohorts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "ssn_card_type": ["NON_CITIZEN_VALID_EAD"] * 8,
            "immigration_status_str": [
                "CUBAN_HAITIAN_ENTRANT",
                "DACA",
            ]
            * 4,
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "age": [50.0, 50.0, 29.0, 50.0, 40.0, 70.0],
            "CIT": [5, 5, 5, 5, 1, 5],
            "POBP": [327, 164, 312, 312, 6, 332],
            "YOEP": [2000, 2020, 2005, 2020, np.nan, 1970],
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(
        immigration_module,
        "us_immigration_controls",
        _no_humanitarian_controls,
    )

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {
                "source_operator_immigration": (
                    "ssn_card_type",
                    "immigration_status_str",
                )
            }
        },
        donor_channel=None,
        n_estimators=1,
    )

    assert result.frame.person["immigration_status_str"].tolist() == [
        "CUBAN_HAITIAN_ENTRANT",
        "LEGAL_PERMANENT_RESIDENT",
        "DACA",
        "LEGAL_PERMANENT_RESIDENT",
        "CITIZEN",
        "LEGAL_PERMANENT_RESIDENT",
    ]
    receipt = next(
        item.reconciliation
        for item in result.imputed_inputs
        if item.column == "immigration_status_str"
    )
    assert receipt is not None
    assert receipt["special_status_assignments"] == 2


@pytest.mark.parametrize(
    "family", ["source_operator_immigration", "model_required_categorical"]
)
def test_humanitarian_reconciliation_uses_residual_targets_and_records_receipt(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "ssn_card_type": ["OTHER_NON_CITIZEN"] * 8,
            "immigration_status_str": ["LEGAL_PERMANENT_RESIDENT"] * 8,
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(
        immigration_module,
        "us_immigration_controls",
        _small_immigration_controls,
    )

    targets = ("ssn_card_type", "immigration_status_str")
    contract = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=targets
    )
    result = transfer_acs_inputs(
        _mixed_immigration_recipient(),
        donor,
        target_families={"person": {family: targets}},
        execution_contract=contract,
        donor_channel=None,
        seed=19,
        n_estimators=1,
    )

    person = result.frame.person
    assert person["immigration_status_str"].tolist() == [
        "PAROLED_ONE_YEAR",  # immutable Afghanistan contribution
        "CITIZEN",  # source CIT repairs the imputed baseline pair
        "PAROLED_ONE_YEAR",  # compatible Ukrainian residual
        "CITIZEN",
        "CITIZEN",
        "TPS",  # compatible Venezuelan residual
    ]
    assert person.loc[person.index[0], "ssn_card_type"] == "OTHER_NON_CITIZEN"
    reconciled = [
        item
        for item in result.imputed_inputs
        if item.column in {"ssn_card_type", "immigration_status_str"}
    ]
    assert len(reconciled) == 2
    assert reconciled[0].reconciliation == reconciled[1].reconciliation
    receipt = reconciled[0].reconciliation
    structure = contract["post_transfer_structure"]["humanitarian_immigration"]
    assert structure["enabled"] is (receipt is not None)
    assert receipt is not None
    assert receipt["mutable_rows"] == 5
    assert receipt["immutable_rows"] == 1
    draws = receipt["draws"]
    assert draws["paroled_one_year:afghanistan"] == {
        "target": 50.0,
        "immutable_population": 50.0,
        "residual_target": 0.0,
        "eligible_recipient_population": 0.0,
        "selected_recipient_population": 0.0,
        "achieved_population": 50.0,
        "absolute_error": 0.0,
        "selection_threshold_tie_population": 0.0,
        "residual_selection_error": 0.0,
        "within_residual_discrete_weight_bound": True,
        "immutable_overshoot": 0.0,
        "within_discrete_weight_bound": True,
        "candidates_exhausted": False,
        "candidate_shortfall_population": 0.0,
    }
    assert draws["paroled_one_year:ukraine"]["residual_target"] == 60.0
    assert draws["paroled_one_year:ukraine"]["achieved_population"] == 60.0
    assert draws["tps:venezuela"]["achieved_population"] == 70.0
    assert all(draw["within_discrete_weight_bound"] for draw in draws.values())


def _transfer_mixed_immigration(ukraine_target: float, monkeypatch) -> object:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "ssn_card_type": ["OTHER_NON_CITIZEN"] * 8,
            "immigration_status_str": ["LEGAL_PERMANENT_RESIDENT"] * 8,
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(
        immigration_module,
        "us_immigration_controls",
        lambda: _small_immigration_controls(ukraine_target=ukraine_target),
    )
    return transfer_acs_inputs(
        _mixed_immigration_recipient(),
        donor,
        target_families={
            "person": {
                "source_operator_immigration": (
                    "ssn_card_type",
                    "immigration_status_str",
                )
            }
        },
        donor_channel=None,
        seed=19,
        n_estimators=1,
    )


def test_humanitarian_reconciliation_takes_every_candidate_when_they_fall_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The Ukrainian candidates hold 60 weighted persons against a residual of
    # 61, as a stacked pool's ACS arm can hold fewer recent arrivals than a
    # draw's residual: the draw takes them all and records the gap.
    result = _transfer_mixed_immigration(61.0, monkeypatch)

    person = result.frame.person
    assert person["immigration_status_str"].tolist() == [
        "PAROLED_ONE_YEAR",
        "CITIZEN",
        "PAROLED_ONE_YEAR",
        "CITIZEN",
        "CITIZEN",
        "TPS",
    ]
    receipt = next(
        item.reconciliation
        for item in result.imputed_inputs
        if item.column == "immigration_status_str"
    )
    assert receipt is not None
    ukraine = receipt["draws"]["paroled_one_year:ukraine"]
    assert ukraine == {
        "target": 61.0,
        "immutable_population": 0.0,
        "residual_target": 61.0,
        "eligible_recipient_population": 60.0,
        "selected_recipient_population": 60.0,
        "achieved_population": 60.0,
        "absolute_error": 1.0,
        "selection_threshold_tie_population": 0.0,
        "residual_selection_error": 1.0,
        "within_residual_discrete_weight_bound": False,
        "immutable_overshoot": 0.0,
        "within_discrete_weight_bound": False,
        "candidates_exhausted": True,
        "candidate_shortfall_population": 1.0,
    }
    others = [
        draw
        for label, draw in receipt["draws"].items()
        if label != "paroled_one_year:ukraine"
    ]
    assert all(not draw["candidates_exhausted"] for draw in others)
    assert all(draw["within_discrete_weight_bound"] for draw in others)


def test_humanitarian_reconciliation_refuses_a_shortfall_below_the_band_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 60 candidates reach 0.30 of a 200 target, under the composition gate's
    # floor of 0.35.
    with pytest.raises(
        ValueError,
        match=r"candidate shortfall for 'paroled_one_year:ukraine' leaves it "
        r"below 0\.35 of its target",
    ):
        _transfer_mixed_immigration(200.0, monkeypatch)


def test_transferred_entry_clock_never_exceeds_the_recipients_life(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chained transfer caps the clock it draws at floor(age) + 1.

    Every donor's clock equals age, so the clock's donor support is
    {8, 17, 30, 39, 43, 45, 66, 68}. Without the cap every 3-year-old
    recipient draws one of those, past the five-year bar; with it each one
    carries 4, the longest a 3-year-old can have been in the US. The first
    recipient already holds a clock of 66, above that bound; the transfer
    fills only the other five, so the cap leaves the 66 alone.
    """

    # This six-child fixture exercises the age cap without national stock targets.
    monkeypatch.setattr(
        immigration_module,
        "us_immigration_controls",
        _no_humanitarian_controls,
    )
    donor_frame = _donor_frame()
    donor = _with_columns(
        donor_frame,
        "person",
        {
            "ssn_card_type": ["CITIZEN"] * 6 + ["NONE", "NONE"],
            "immigration_status_str": ["CITIZEN"] * 6
            + ["UNDOCUMENTED", "UNDOCUMENTED"],
            "years_since_us_entry": donor_frame.person["age"].to_numpy(copy=True),
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "age": [3.0] * 6,
            "years_since_us_entry": [66.0] + [np.nan] * 5,
        },
    )
    family = ("immigration_status_str", "ssn_card_type", "years_since_us_entry")

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"source_operator_immigration": family}},
        seed=0,
        n_estimators=5,
    )

    clock = result.frame.person["years_since_us_entry"]
    assert clock.tolist() == [66.0] + [4.0] * 5
    receipts = [
        (entry.imputed_recipient_rows, entry.reconciliation)
        for entry in result.imputed_inputs
        if entry.column == "years_since_us_entry"
    ]
    assert receipts == [(5, {"cells_checked": 5, "cells_capped_at_age_plus_one": 5})]
    structure = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=family
    )["post_transfer_structure"]
    assert structure["humanitarian_immigration"]["enabled"] is True
    contract = structure["immigration_clock_age_bound"]
    assert contract == {
        "enabled": True,
        "target": "years_since_us_entry",
        "age": "age",
        "rule": "cap_at_floor_age_plus_one",
        "mutable_rows": "newly_imputed_clock_cells_only",
    }
    assert (
        acs_transfer_module.acs_transfer_execution_contract_identity(
            targets=family[:2]
        )["post_transfer_structure"]["immigration_clock_age_bound"]["enabled"]
        is False
    )


def test_large_target_family_is_split_into_bounded_chained_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = tuple(f"wide_target_{index:02d}" for index in range(11))
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            target: np.arange(8, dtype=np.float64) + index
            for index, target in enumerate(targets)
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={"person": {"wide_numeric": targets}},
        n_estimators=1,
        max_targets_per_fit=3,
    )

    assert set(targets).issubset(result.frame.person.columns)
    assert max(len(call["targets"].columns) for call in _MeanQRF.calls) <= 3
    families = {entry.family for entry in result.imputed_inputs}
    assert families == {
        "wide_numeric__batch_1",
        "wide_numeric__batch_2",
        "wide_numeric__batch_3",
        "wide_numeric__batch_4",
    }
    assert all(
        not pattern.target_regimes
        for entry in result.imputed_inputs
        for pattern in entry.patterns
    )


def test_pattern_provenance_records_ordered_exact_donor_target_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = (
        "fixture_positive_only",
        "fixture_zero_inflated_positive",
        "fixture_three_sign",
    )
    selected_targets = (targets[0], targets[2])
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            targets[0]: np.arange(1.0, 9.0),
            targets[1]: [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            targets[2]: [-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        },
    )
    recipient = _recipient_frame()
    for column in (
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
    ):
        donor = _drop_column(donor, "person", column)
        recipient = _drop_column(recipient, "person", column)
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"fixture_regimes": targets}},
        n_estimators=1,
        regime_evidence_targets=tuple(
            ("person", target) for target in selected_targets
        ),
    )

    expected = (
        (targets[0], Regime.POSITIVE_ONLY),
        (targets[2], Regime.THREE_SIGN),
    )
    assert len(result.imputed_inputs[0].patterns) == 1
    assert {
        item.column: item.patterns[0].target_regimes for item in result.imputed_inputs
    } == {
        targets[0]: expected,
        targets[1]: (),
        targets[2]: expected,
    }


def test_selected_regime_fit_keeps_complete_selected_sibling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = ("fixture_selected_complete", "fixture_selected_missing")
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            targets[0]: np.arange(1.0, 9.0),
            targets[1]: [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {targets[0]: np.full(6, 99.0)},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"selected_siblings": targets}},
        n_estimators=1,
        regime_evidence_targets=tuple(("person", target) for target in targets),
    )

    assert [record.column for record in result.imputed_inputs] == [targets[1]]
    assert all(
        tuple(target for target, _regime in pattern.target_regimes) == targets
        for pattern in result.imputed_inputs[0].patterns
    )
    assert result.frame.table("person")[targets[0]].eq(99.0).all()


def test_selected_regime_fit_does_not_expand_mixed_family_or_change_unselected_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    targets = (
        "fixture_selected_complete",
        "fixture_selected_missing",
        "fixture_unselected_missing",
    )
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            target: np.arange(1.0, 9.0) + position
            for position, target in enumerate(targets)
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {targets[0]: np.full(6, 99.0)},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)

    baseline = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"mixed_selection": targets}},
        n_estimators=1,
    )
    selected = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"mixed_selection": targets}},
        n_estimators=1,
        regime_evidence_targets=(
            ("person", targets[0]),
            ("person", targets[1]),
        ),
    )

    pd.testing.assert_series_equal(
        selected.frame.table("person")[targets[2]],
        baseline.frame.table("person")[targets[2]],
    )
    records = {record.column: record for record in selected.imputed_inputs}
    assert all(not pattern.target_regimes for pattern in records[targets[2]].patterns)
    assert all(
        tuple(target for target, _regime in pattern.target_regimes) == (targets[1],)
        for pattern in records[targets[1]].patterns
    )


def test_target_bank_cold_output_matches_unbanked_monolith(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    monolithic = _run_bank_fixture()
    bank = _bank_store(tmp_path / "cold-bank")

    banked = _run_bank_fixture(bank)

    _assert_transfer_results_exact(banked, monolithic)
    ordinary_patterns = monolithic.imputed_inputs[0].patterns
    banked_patterns = banked.imputed_inputs[0].patterns
    assert ordinary_patterns
    assert tuple(pattern.target_regimes for pattern in banked_patterns) == tuple(
        pattern.target_regimes for pattern in ordinary_patterns
    )
    assert all(
        tuple(target for target, _regime in pattern.target_regimes) == _BANK_TARGETS
        for pattern in ordinary_patterns
    )
    _assert_bank_receipt(
        bank,
        sources=("rebuilt", "rebuilt", "rebuilt"),
        load_statuses=("missing", "missing", "missing"),
    )
    assert all(path.is_file() for path in _bank_paths(bank))


def test_target_bank_materializer_v1_artifacts_fail_closed_with_named_receipts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    bank_root = tmp_path / "materializer-v1-bank"

    with monkeypatch.context() as legacy:
        legacy.setattr(
            acs_transfer_bank_module,
            "ACS_TRANSFER_TARGET_BANK_MATERIALIZER_VERSION",
            1,
        )
        legacy_bank = _bank_store(bank_root)
        baseline = _run_bank_fixture(legacy_bank)
        legacy_paths = _bank_paths(legacy_bank)
        assert all(path.is_file() for path in legacy_paths)
        for path in legacy_paths:
            metadata, _raw_bits = acs_transfer_bank_module._read_checkpoint(path)
            assert metadata["materializer_version"] == 1

    assert acs_transfer_bank_module.ACS_TRANSFER_TARGET_BANK_MATERIALIZER_VERSION == 2
    current_bank = _bank_store(bank_root)
    rebuilt = _run_bank_fixture(current_bank)

    _assert_transfer_results_exact(rebuilt, baseline)
    targets = _assert_bank_receipt(
        current_bank,
        sources=("rebuilt",) * len(_BANK_TARGETS),
        load_statuses=("invalid_rebuild",) * len(_BANK_TARGETS),
    )
    for record in targets.values():
        invalid = record["invalid_checkpoint"]
        assert invalid["reason"] == "checkpoint_validation_failed"
        assert invalid["message"] == (
            "ACS transfer target checkpoint has an unsupported binding."
        )


def test_target_bank_fsyncs_file_then_parent_directory_after_each_rename(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    events: list[tuple[str, str]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def tracked_fsync(descriptor: int) -> None:
        kind = "directory" if stat.S_ISDIR(os.fstat(descriptor).st_mode) else "file"
        events.append(("fsync", kind))
        real_fsync(descriptor)

    def tracked_replace(source: Path, destination: Path) -> None:
        events.append(("replace", Path(destination).name))
        real_replace(source, destination)

    monkeypatch.setattr(acs_transfer_bank_module.os, "fsync", tracked_fsync)
    monkeypatch.setattr(acs_transfer_bank_module.os, "replace", tracked_replace)
    bank = _bank_store(tmp_path / "durable-bank")

    _run_bank_fixture(bank)

    assert len(events) == 3 * len(_BANK_TARGETS)
    for index, target in enumerate(_BANK_TARGETS):
        assert events[index * 3 : (index + 1) * 3] == [
            ("fsync", "file"),
            ("replace", bank.target_path(index, target).name),
            ("fsync", "directory"),
        ]


def test_target_bank_resumes_joint_immigration_codec_as_one_model_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    monkeypatch.setattr(
        immigration_module,
        "us_immigration_controls",
        _no_humanitarian_controls,
    )
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "ssn_card_type": ["CITIZEN"] * 6 + ["NONE", "NONE"],
            "immigration_status_str": ["CITIZEN"] * 6
            + ["UNDOCUMENTED", "UNDOCUMENTED"],
        },
    )
    families = {
        "person": {
            "source_operator_immigration": (
                "ssn_card_type",
                "immigration_status_str",
            )
        }
    }

    def run(
        target_bank: AcsTransferTargetBankStore | None = None,
    ) -> AcsTransferResult:
        return transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families=families,
            seed=37,
            n_estimators=1,
            target_bank=target_bank,
        )

    monolithic = run()
    bank_root = tmp_path / "joint-bank"
    cold_bank = _bank_store(bank_root)
    cold = run(cold_bank)
    _assert_transfer_results_exact(cold, monolithic)

    warm_bank = _bank_store(bank_root)
    resumed = run(warm_bank)
    _assert_transfer_results_exact(resumed, monolithic)
    for result in (monolithic, cold, resumed):
        person = result.frame.table("person")
        assert all(
            person[target].dtype == CANONICAL_STRING_DTYPE
            for target in ("ssn_card_type", "immigration_status_str")
        )
        assert all(
            not pattern.target_regimes
            for record in result.imputed_inputs
            for pattern in record.patterns
        )

    targets = warm_bank.receipt()["targets"]
    assert set(targets) == {"0"}
    assert targets["0"]["source"] == "checkpoint"
    assert targets["0"]["descriptor"]["model_target"] == (
        "__acs_transfer_immigration_status_pair"
    )
    assert targets["0"]["descriptor"]["exported_targets"] == [
        "ssn_card_type",
        "immigration_status_str",
    ]


def test_target_bank_interrupt_resumes_durable_prefix_byte_identically(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    uninterrupted_bank = _bank_store(tmp_path / "uninterrupted-bank")
    uninterrupted = _run_bank_fixture(uninterrupted_bank)

    interrupted_bank = _bank_store(tmp_path / "interrupted-bank")
    durable_write = interrupted_bank.write_target

    def interrupt_after_first_durable_target(checkpoint) -> None:
        durable_write(checkpoint)
        if checkpoint.target_index == 0:
            raise RuntimeError("fixture interrupt after durable ACS target 0")

    monkeypatch.setattr(
        interrupted_bank,
        "write_target",
        interrupt_after_first_durable_target,
    )
    with pytest.raises(
        RuntimeError,
        match="fixture interrupt after durable ACS target 0",
    ):
        _run_bank_fixture(interrupted_bank)

    interrupted_paths = _bank_paths(interrupted_bank)
    assert interrupted_paths[0].is_file()
    assert not interrupted_paths[1].exists()
    assert not interrupted_paths[2].exists()

    resumed_bank = _bank_store(tmp_path / "interrupted-bank")
    resumed = _run_bank_fixture(resumed_bank)
    _assert_transfer_results_exact(resumed, uninterrupted)

    uninterrupted_path = tmp_path / "uninterrupted.frame.h5"
    resumed_path = tmp_path / "resumed.frame.h5"
    write_frame_checkpoint(uninterrupted_path, uninterrupted.frame)
    write_frame_checkpoint(resumed_path, resumed.frame)
    assert resumed_path.read_bytes() == uninterrupted_path.read_bytes()

    _assert_bank_receipt(
        resumed_bank,
        sources=("checkpoint", "rebuilt", "rebuilt"),
        load_statuses=("resumed", "missing", "missing"),
    )


def test_target_bank_reuses_targets_under_a_changed_fit_job_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    uninterrupted = _run_bank_fixture(_bank_store(tmp_path / "uninterrupted-bank"))

    bank_root = tmp_path / "interrupted-bank"
    interrupted_bank = _bank_store(bank_root)
    durable_write = interrupted_bank.write_target

    def interrupt_after_first_durable_target(checkpoint) -> None:
        durable_write(checkpoint)
        if checkpoint.target_index == 0:
            raise RuntimeError("fixture interrupt after durable ACS target 0")

    monkeypatch.setattr(
        interrupted_bank,
        "write_target",
        interrupt_after_first_durable_target,
    )
    with pytest.raises(RuntimeError, match="fixture interrupt"):
        _run_bank_fixture(interrupted_bank)

    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "2")
    resumed_bank = _bank_store(bank_root)
    resumed = _run_bank_fixture(resumed_bank)
    _assert_transfer_results_exact(resumed, uninterrupted)
    _assert_bank_receipt(
        resumed_bank,
        sources=("checkpoint", "rebuilt", "rebuilt"),
        load_statuses=("resumed", "missing", "missing"),
    )

    monkeypatch.setenv("POPULACE_FIT_N_JOBS", "3")
    complete_bank = _bank_store(bank_root)
    reloaded = _run_bank_fixture(complete_bank)
    _assert_transfer_results_exact(reloaded, uninterrupted)
    _assert_bank_receipt(
        complete_bank,
        sources=("checkpoint", "checkpoint", "checkpoint"),
        load_statuses=("resumed", "resumed", "resumed"),
    )


def test_target_bank_rebuilds_targets_saved_from_another_chain_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    bank_root = tmp_path / "bank"
    _run_bank_fixture(_bank_store(bank_root), seed=37)

    other_seed_bank = _bank_store(bank_root)
    _run_bank_fixture(other_seed_bank, seed=38)

    targets = _assert_bank_receipt(
        other_seed_bank,
        sources=("rebuilt", "rebuilt", "rebuilt"),
        load_statuses=("invalid_rebuild", "invalid_rebuild", "invalid_rebuild"),
    )
    assert "predecessor state" in targets["0"]["invalid_checkpoint"]["message"]


def test_target_bank_identity_mismatch_rebuilds_only_stale_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    bank_root = tmp_path / "identity-bank"
    cold_bank = _bank_store(bank_root)
    baseline = _run_bank_fixture(cold_bank)

    stale_bank = _bank_store(
        tmp_path / "stale-identity-bank",
        identity_name="stale",
    )
    _run_bank_fixture(stale_bank)
    stale_path = stale_bank.target_path(1, _BANK_TARGETS[1])
    cold_bank.target_path(1, _BANK_TARGETS[1]).write_bytes(stale_path.read_bytes())

    warm_bank = _bank_store(bank_root)
    rebuilt = _run_bank_fixture(warm_bank)

    _assert_transfer_results_exact(rebuilt, baseline)
    targets = _assert_bank_receipt(
        warm_bank,
        sources=("checkpoint", "rebuilt", "checkpoint"),
        load_statuses=("resumed", "identity_mismatch", "resumed"),
    )
    assert targets["1"]["load_status"] == "identity_mismatch"
    assert targets["1"]["ignored_checkpoint"]["reason"] == "identity_mismatch"


def test_target_bank_torn_files_fail_closed_and_rebuild(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    bank_root = tmp_path / "torn-bank"
    cold_bank = _bank_store(bank_root)
    baseline = _run_bank_fixture(cold_bank)

    truncated, missing_final, _intact = _bank_paths(cold_bank)
    truncated.write_bytes(b"truncated ACS target checkpoint")
    missing_final.unlink()
    orphan = missing_final.with_name(f".{missing_final.name}.fixture.tmp")
    orphan.write_bytes(b"orphan target temporary")

    warm_bank = _bank_store(bank_root)
    rebuilt = _run_bank_fixture(warm_bank)

    _assert_transfer_results_exact(rebuilt, baseline)
    targets = _assert_bank_receipt(
        warm_bank,
        sources=("rebuilt", "rebuilt", "checkpoint"),
        load_statuses=("invalid_rebuild", "invalid_rebuild", "resumed"),
    )
    assert targets["0"]["load_status"] == "invalid_rebuild"
    assert (
        targets["0"]["invalid_checkpoint"]["reason"] == "checkpoint_validation_failed"
    )
    assert targets["1"]["load_status"] == "invalid_rebuild"
    assert targets["1"]["invalid_checkpoint"]["reason"] == "incomplete_checkpoint"


def test_target_bank_mixed_hole_rebuilds_only_missing_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    bank_root = tmp_path / "mixed-bank"
    cold_bank = _bank_store(bank_root)
    baseline = _run_bank_fixture(cold_bank)
    _bank_paths(cold_bank)[1].unlink()

    warm_bank = _bank_store(bank_root)
    resumed = _run_bank_fixture(warm_bank)

    _assert_transfer_results_exact(resumed, baseline)
    _assert_bank_receipt(
        warm_bank,
        sources=("checkpoint", "rebuilt", "checkpoint"),
        load_statuses=("resumed", "missing", "resumed"),
    )


def test_discrete_year_predictions_snap_to_observed_donor_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "tax_unit",
        {
            "first_home_mortgage_origination_year": [
                2008.0,
                2018.0,
                2008.0,
                2018.0,
            ]
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={
            "tax_unit": {
                "itemization": ("first_home_mortgage_origination_year",),
            }
        },
        seed=2,
        n_estimators=1,
    )

    values = result.frame.table("tax_unit")["first_home_mortgage_origination_year"]
    assert set(values).issubset({2008.0, 2018.0})
    assert pd.api.types.is_integer_dtype(values.dtype)


def test_integer_supported_weeks_predictions_snap_to_observed_donor_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor_support = {0.0, 1.0, 3.0, 8.0, 13.0}
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "weeks_unemployed": [
                0.0,
                0.0,
                0.0,
                1.0,
                3.0,
                3.0,
                8.0,
                13.0,
            ]
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={
            "person": {"weeks": ("weeks_unemployed",)},
        },
        seed=2,
        n_estimators=1,
    )

    values = result.frame.table("person")["weeks_unemployed"]
    assert set(values).issubset(donor_support)
    assert pd.api.types.is_integer_dtype(values.dtype)
    contract = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=("weeks_unemployed",),
    )
    assert "weeks_unemployed" in contract["discrete_numeric_targets"]


def _pregnancy_donor() -> Frame:
    return _with_columns(
        _with_columns(
            _donor_frame(),
            "person",
            {
                "age": [30.0] * 8,
                "is_female": [True] * 8,
            },
        ),
        "person",
        {"is_pregnant": [True] * 6 + [False] * 2},
    )


def test_pregnancy_draws_once_per_eligible_source_person_and_fans_to_clones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _with_full_us_schema(_recipient_frame())
    assembled = assemble_spines(
        {"asec": base, "acs": base},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    recipient = clone_us_frame_for_puf_support(assembled)
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        _with_full_us_schema(_pregnancy_donor()),
        target_families={"person": {"pregnancy": ("is_pregnant",)}},
        donor_channel=None,
        seed=9,
        n_estimators=1,
    )

    person = result.frame.person
    eligible = person["is_female"].astype(bool) & person["age"].between(
        15, 44, inclusive="both"
    )
    assert person.loc[eligible, "is_pregnant"].all()
    assert not person.loc[~eligible, "is_pregnant"].any()
    assert (
        person.groupby("person_source_id", sort=False)["is_pregnant"]
        .nunique()
        .eq(1)
        .all()
    )
    expected_qrf_sources = int(
        pd.DataFrame(
            {
                "source": person["person_source_id"],
                "eligible": eligible,
            }
        )
        .groupby("source", sort=False)["eligible"]
        .first()
        .sum()
    )
    record = next(
        item for item in result.imputed_inputs if item.column == "is_pregnant"
    )
    receipt = record.structural_receipt
    assert receipt is not None
    assert sum(pattern.recipient_rows for pattern in record.patterns) == (
        expected_qrf_sources
    )
    assert receipt["qrf_draw_source_persons"] == expected_qrf_sources
    assert receipt["qrf_draw_rows"] == expected_qrf_sources
    assert receipt["qrf_fanout_rows"] == expected_qrf_sources
    assert receipt["final_domain_violation_rows"] == 0
    assert receipt["final_clone_disagreement_source_persons"] == 0


def test_pregnancy_all_ineligible_recipients_bypass_qrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "age": [30.0] * 6,
            "is_female": [False] * 6,
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        _pregnancy_donor(),
        target_families={"person": {"pregnancy": ("is_pregnant",)}},
        donor_channel=None,
        n_estimators=1,
    )

    assert not result.frame.person["is_pregnant"].any()
    assert not _MeanQRF.calls
    record = result.imputed_inputs[0]
    assert record.weight_kind == "structural"
    receipt = record.structural_receipt
    assert receipt is not None
    assert receipt["qrf_draw_source_persons"] == 0
    assert receipt["qrf_draw_rows"] == 0
    assert receipt["ineligible_rows_assigned_false"] == 6


def test_pregnancy_partial_clone_fanout_receipt_categories_are_disjoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _with_full_us_schema(_recipient_frame())
    assembled = assemble_spines(
        {"asec": base, "acs": base},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    cloned = clone_us_frame_for_puf_support(assembled)
    person = cloned.person
    clone_zero = person["person_support_clone_index"].eq(0).to_numpy()
    pregnancy = pd.array([pd.NA] * len(person), dtype="boolean")
    pregnancy[clone_zero] = False
    recipient = _with_columns(
        cloned,
        "person",
        {"is_pregnant": pregnancy},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        _with_full_us_schema(_pregnancy_donor()),
        target_families={"person": {"pregnancy": ("is_pregnant",)}},
        donor_channel=None,
        n_estimators=1,
    )

    assert not _MeanQRF.calls
    output = result.frame.person
    assert not output["is_pregnant"].any()
    missing = ~clone_zero
    eligible = (
        output["is_female"].astype(bool).to_numpy()
        & output["age"].between(15, 44, inclusive="both").to_numpy()
    )
    record = result.imputed_inputs[0]
    receipt = record.structural_receipt
    assert receipt is not None
    assert receipt["preexisting_value_fanout_rows"] == int((missing & eligible).sum())
    assert receipt["ineligible_rows_assigned_false"] == int((missing & ~eligible).sum())
    assert (
        receipt["preexisting_value_fanout_rows"]
        + receipt["ineligible_rows_assigned_false"]
        == record.imputed_recipient_rows
    )


def test_pregnancy_invalid_donor_is_refused_before_qrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {"is_pregnant": [True] + [False] * 7},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    with pytest.raises(
        ValueError,
        match=r"1 preexisting donor domain violation",
    ):
        transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families={"person": {"pregnancy": ("is_pregnant",)}},
            donor_channel=None,
            n_estimators=1,
        )
    assert not _MeanQRF.calls


def test_pregnancy_near_boolean_recipient_is_refused_before_qrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {"is_pregnant": [1.0 + 1e-12] + [False] * 5},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    with pytest.raises(ValueError, match=r"1 non-boolean row"):
        transfer_acs_inputs(
            recipient,
            _pregnancy_donor(),
            target_families={"person": {"pregnancy": ("is_pregnant",)}},
            donor_channel=None,
            n_estimators=1,
        )
    assert not _MeanQRF.calls


def test_pregnancy_complete_invalid_recipient_is_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {"is_pregnant": [True] + [False] * 5},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    with pytest.raises(
        ValueError,
        match=r"1 preexisting recipient domain violation",
    ):
        transfer_acs_inputs(
            recipient,
            _pregnancy_donor(),
            target_families={"person": {"pregnancy": ("is_pregnant",)}},
            donor_channel=None,
            n_estimators=1,
        )
    assert not _MeanQRF.calls


def test_complete_invalid_pregnancy_is_refused_before_other_active_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {"is_pregnant": [True] + [False] * 5},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    with pytest.raises(
        ValueError,
        match=r"1 preexisting recipient domain violation",
    ):
        transfer_acs_inputs(
            recipient,
            _pregnancy_donor(),
            target_families={
                "person": {
                    "pregnancy": ("is_pregnant",),
                    "income": ("qualified_dividend_income",),
                }
            },
            donor_channel=None,
            n_estimators=1,
        )
    assert not _MeanQRF.calls


def test_pregnancy_complete_valid_recipient_retains_structural_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {"is_pregnant": [False] * 6},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        _pregnancy_donor(),
        target_families={"person": {"pregnancy": ("is_pregnant",)}},
        donor_channel=None,
        n_estimators=1,
    )

    assert not _MeanQRF.calls
    assert len(result.imputed_inputs) == 1
    record = result.imputed_inputs[0]
    assert record.imputed_recipient_rows == 0
    assert record.unmodeled_recipient_rows == 0
    assert record.structural_receipt is not None
    assert record.structural_receipt["status"] == "verified"


def test_pregnancy_policy_is_bound_into_transfer_execution_identity() -> None:
    enabled = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=("is_pregnant",),
        derive_schedule_d=False,
    )
    disabled = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=(),
        derive_schedule_d=False,
    )

    policy = enabled["structural_target_policies"]["is_pregnant"]
    assert policy["enabled"] is True
    assert policy["eligibility"] == {
        "is_female": True,
        "minimum_age_inclusive": 15,
        "maximum_age_inclusive": 44,
    }
    assert policy["qrf_scope"] == "one_eligible_representative_per_source_person"
    assert policy["preexisting_domain_violations"] == "refuse"
    assert disabled["structural_target_policies"]["is_pregnant"]["enabled"] is False
    assert enabled["sha256"] != disabled["sha256"]


def test_engine_boolean_metadata_restores_primary_qrf_float_h5_donor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    # The bool restore reads the installed engine source metadata; without the
    # us extra the adapter's documented dtype fallback applies instead.
    try:
        PolicyEngineUSVariableMetadataIndex()
    except ImportError:
        pytest.skip("requires the policyengine-us [us] extra")
    # Retiring primary-PUF artifacts physically stored QBI boolean-count
    # outputs as floats, and the supported legacy ACS builder can still load
    # them from HDF as its transfer donor. Pin that compatibility representation
    # rather than using an unrelated model-required boolean.
    source = tmp_path / "legacy-boolean-donor.h5"
    pd.DataFrame({"business_is_sstb": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]}).to_hdf(
        source, key="person", format="fixed"
    )
    round_tripped = pd.read_hdf(source, key="person")["business_is_sstb"]
    assert round_tripped.dtype == np.dtype("float64")

    donor = _with_columns(
        _donor_frame(),
        "person",
        {"business_is_sstb": round_tripped.to_numpy()},
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={"person": {"puf_tax_itemization": ("business_is_sstb",)}},
        seed=3,
        n_estimators=1,
    )

    values = result.frame.person["business_is_sstb"]
    assert pd.api.types.is_bool_dtype(values.dtype)
    assert set(values) <= {False, True}


@pytest.mark.parametrize(
    ("values", "offending_type"),
    [
        pytest.param(
            [True, 0.0] * 4,
            "builtins.float",
            id="sol-exact-bool-float",
        ),
        pytest.param(
            [1.0, 0.0] * 4,
            "builtins.float",
            id="uniform-object-float-zero-one",
        ),
        pytest.param([True, 0] * 4, "builtins.int", id="bool-int"),
        pytest.param([True, "false"] * 4, "builtins.str", id="bool-str"),
        pytest.param(
            [np.bool_(True), np.int64(0)] * 4,
            "numpy.int64",
            id="numpy-bool-int",
        ),
        pytest.param(
            [np.bool_(True), np.float64(0.0)] * 4,
            "numpy.float64",
            id="numpy-bool-float",
        ),
        pytest.param(
            [np.bool_(True), "false"] * 4,
            "builtins.str",
            id="numpy-bool-str",
        ),
    ],
)
def test_known_boolean_metadata_rejects_mixed_object_donor_values(
    monkeypatch: pytest.MonkeyPatch,
    values: list[object],
    offending_type: str,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {"is_blind": np.asarray(values, dtype=object)},
    )
    real_metadata = acs_transfer_module._engine_variable_metadata

    def metadata(target: str):
        if target == "is_blind":
            return SimpleNamespace(dtype="bool", entity="person")
        return real_metadata(target)

    monkeypatch.setattr(acs_transfer_module, "_engine_variable_metadata", metadata)
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    with pytest.raises(TypeError) as exc_info:
        transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families={"person": {"model_required_boolean": ("is_blind",)}},
            seed=3,
            n_estimators=1,
        )

    message = str(exc_info.value)
    assert "boolean target 'is_blind'" in message
    assert "offending value types" in message
    assert offending_type in message
    assert _MeanQRF.calls == []


def test_known_boolean_metadata_accepts_python_and_numpy_boolean_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        acs_transfer_module,
        "_engine_variable_metadata",
        lambda _target: SimpleNamespace(dtype="bool"),
    )
    series = pd.Series([True, np.bool_(False)], dtype=object)

    encoding = acs_transfer_module._target_encoding(series, target="is_blind")

    assert encoding.kind == "boolean"
    np.testing.assert_array_equal(encoding.model_values, np.asarray([1.0, 0.0]))


def test_semantic_boolean_predictor_encoding_preserves_missingness() -> None:
    predictors = pd.DataFrame(
        {
            "is_female": pd.Series(
                [True, None, np.bool_(False)],
                dtype=object,
            )
        }
    )

    acs_transfer_module._validate_optional_numeric_frame(
        predictors,
        context="fixture predictors",
    )
    encoded = acs_transfer_module._encoded_predictor_frame(
        predictors,
        predictors=("is_female",),
    )
    complete = acs_transfer_module._complete_predictor_mask(
        predictors,
        predictors=("is_female",),
    )

    assert encoded["is_female"].dtype == np.dtype("float64")
    np.testing.assert_allclose(
        encoded["is_female"].to_numpy(),
        np.asarray([1.0, np.nan, 0.0]),
        equal_nan=True,
    )
    np.testing.assert_array_equal(complete, np.asarray([True, False, True]))
    acs_transfer_module._validate_required_numeric_frame(
        predictors,
        context="fixture required predictors",
    )


def test_predictor_validation_rejects_infinity() -> None:
    predictors = pd.DataFrame({"age": [40.0, np.inf]})

    with pytest.raises(ValueError, match="infinite.*age"):
        acs_transfer_module._validate_required_numeric_frame(
            predictors,
            context="fixture required predictors",
        )


def test_required_semantic_boolean_nulls_are_complete_case_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _replace_column(
        _donor_frame(),
        "person",
        "is_female",
        pd.Series(
            [None, True, True, False, False, True, True, False],
            index=_donor_frame().person.index,
            dtype=object,
        ),
    )
    recipient = _replace_column(
        _recipient_frame(),
        "person",
        "is_female",
        pd.Series(
            [None, True, True, False, True, False],
            index=_recipient_frame().person.index,
            dtype=object,
        ),
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {"tax_detail": ("qualified_dividend_income",)},
        },
        n_estimators=1,
    )

    assert result.frame.person["qualified_dividend_income"].isna().tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    provenance = result.imputed_inputs[0]
    assert provenance.imputed_recipient_rows == 5
    assert provenance.unmodeled_recipient_rows == 1
    assert _MeanQRF.calls
    assert all(
        np.isfinite(call["features"].to_numpy()).all() for call in _MeanQRF.calls
    )


def test_group_required_predictors_preserve_missing_state_for_masking() -> None:
    recipient = _replace_column(
        _recipient_frame(),
        "household",
        "state_fips",
        [6.0, np.nan, 36.0],
    )

    surface = acs_transfer_module._transfer_feature_surface(
        recipient,
        recipient,
        entity="tax_unit",
        targets=("first_home_mortgage_balance",),
    )
    complete = acs_transfer_module._complete_predictor_mask(
        surface.recipient,
        predictors=surface.required,
    )

    np.testing.assert_allclose(
        surface.recipient["__acs_transfer_state_fips"].to_numpy(),
        np.asarray([6.0, np.nan, 36.0]),
        equal_nan=True,
    )
    np.testing.assert_array_equal(complete, np.asarray([True, False, True]))


@pytest.mark.parametrize(
    "values",
    [
        [True, 0.0],
        [np.bool_(False), 1],
        [True, "False"],
    ],
)
def test_mixed_object_predictor_is_not_a_semantic_boolean(
    values: list[object],
) -> None:
    predictors = pd.DataFrame(
        {"is_female": pd.Series(values, dtype=object)},
    )

    with pytest.raises(TypeError, match="numeric/boolean.*is_female"):
        acs_transfer_module._validate_optional_numeric_frame(
            predictors,
            context="fixture predictors",
        )


def test_auto_channel_excludes_artificial_asec_zeros(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ACS_DONOR_CHANNEL_AUTO == "auto"
    base = _donor_frame()
    asec = _channel_copy(
        base,
        channel="asec",
        offset=0,
        target_value=0.0,
    )
    puf = _channel_copy(
        base,
        channel="puf_tax_detail",
        offset=10_000,
        target_value=100.0,
    )
    donor = asec.concat(puf)
    recipient = _drop_column(
        _drop_column(_recipient_frame(), "person", "employment_income_before_lsr"),
        "person",
        "self_employment_income_before_lsr",
    )
    families = {"person": {"tax_detail": ("qualified_dividend_income",)}}
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)

    _MeanQRF.calls = []
    auto = transfer_acs_inputs(
        recipient,
        donor,
        target_families=families,
        seed=5,
        n_estimators=1,
    )

    assert auto.frame.table("person")["qualified_dividend_income"].eq(100.0).all()
    assert auto.resolved_donor_channel == "puf_tax_detail"
    assert auto.imputed_inputs[0].donor_channel == "puf_tax_detail"
    assert auto.imputed_inputs[0].patterns[0].donor_rows == len(base.person)
    assert all(
        call["targets"]["qualified_dividend_income"].eq(100.0).all()
        for call in _MeanQRF.calls
    )

    _MeanQRF.calls = []
    whole = transfer_acs_inputs(
        recipient,
        donor,
        target_families=families,
        donor_channel=None,
        seed=5,
        n_estimators=1,
    )
    assert whole.frame.table("person")["qualified_dividend_income"].eq(50.0).all()
    assert whole.resolved_donor_channel is None
    assert whole.imputed_inputs[0].donor_channel is None
    assert whole.imputed_inputs[0].patterns[0].donor_rows == 2 * len(base.person)


def test_auto_role_selects_puf_clones_from_assembled_two_spine_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACS transfer routes by clone role, never assembled source channel."""

    base = _with_full_us_schema(_donor_frame())
    assembled = assemble_spines(
        {"asec": base, "acs": base},
        household_mass_shares={"asec": 0.5, "acs": 0.5},
    )
    donor = clone_us_frame_for_puf_support(assembled)
    source_channels = donor.table("person")["person_support_channel"]
    assert set(source_channels) == {"acs", "asec"}
    assert "puf_tax_detail" not in set(source_channels)

    compact_recipient = _drop_column(
        _drop_column(_recipient_frame(), "person", "employment_income_before_lsr"),
        "person",
        "self_employment_income_before_lsr",
    )
    recipient = _with_full_us_schema(compact_recipient)
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {"tax_detail": ("qualified_dividend_income",)},
        },
        seed=5,
        n_estimators=1,
    )

    assert result.resolved_donor_channel == "puf_tax_detail"
    assert result.imputed_inputs[0].donor_channel == "puf_tax_detail"
    assert result.imputed_inputs[0].patterns[0].donor_rows == assembled.n("person")
    assert donor.n("person") == 2 * assembled.n("person")


def test_pattern_fits_use_observed_native_and_complete_donor_analogs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor, recipient = _conditioning_frames()
    native_columns = {
        column: recipient.person[column].copy()
        for column in (
            "employment_income_before_lsr",
            "self_employment_income_before_lsr",
            "acs_social_security_income",
            "acs_retirement_income",
            "acs_interest_dividend_rental_income",
        )
    }
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {"tax_detail": ("qualified_dividend_income",)},
        },
        seed=23,
        n_estimators=1,
    )

    provenance = result.imputed_inputs[0]
    assert set(ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS).issubset(provenance.predictors)
    assert len(provenance.patterns) > 1
    assert len({pattern.seed for pattern in provenance.patterns}) == len(
        provenance.patterns
    )
    assert all(pattern.weight_kind == "calibrated" for pattern in provenance.patterns)
    assert all(
        np.isfinite(call["features"].to_numpy(dtype=np.float64)).all()
        for call in _MeanQRF.calls
    )
    social_calls = [
        call
        for call in _MeanQRF.calls
        if "__acs_transfer_social_security_income" in call["predictors"]
    ]
    assert social_calls
    assert any(
        call["features"]["__acs_transfer_social_security_income"].eq(100.0).any()
        for call in social_calls
    )
    investment_calls = [
        call
        for call in _MeanQRF.calls
        if "__acs_transfer_interest_dividend_rental_income" in call["predictors"]
    ]
    assert investment_calls
    features = acs_transfer_module._person_optional_features(donor, role="donor")
    expected = donor.person[
        [
            "taxable_interest_income",
            "tax_exempt_interest_income",
            "qualified_dividend_income",
            "non_qualified_dividend_income",
            "RNT_VAL",
            "estate_income",
        ]
    ].sum(axis=1, skipna=False)
    np.testing.assert_allclose(
        features["__acs_transfer_interest_dividend_rental_income"], expected
    )
    assert all(len(call["features"]) < len(donor.person) for call in investment_calls)
    for column, before in native_columns.items():
        pd.testing.assert_series_equal(result.frame.person[column], before)


def test_housing_rows_without_tenure_remain_unmodeled() -> None:
    recipient = _replace_column(
        _recipient_frame(),
        "household",
        "tenure_type",
        ["OWNED_WITH_MORTGAGE", "RENTED", np.nan],
    )

    result = transfer_acs_inputs(
        recipient,
        _donor_frame(),
        target_families={"person": {"housing": ("pre_subsidy_rent",)}},
        seed=8,
        n_estimators=2,
    )

    missing_tenure = result.frame.person["person_household_id"] == 1_300
    assert result.frame.person.loc[missing_tenure, "pre_subsidy_rent"].isna().all()
    provenance = result.imputed_inputs[0]
    assert provenance.unmodeled_recipient_rows == 3
    assert all(
        "__acs_transfer_is_household_head" in pattern.predictors
        and "__acs_transfer_tenure_code" in pattern.predictors
        for pattern in provenance.patterns
    )


def test_native_income_blanks_remain_absent_and_partition_transfer_patterns() -> None:
    donor = _donor_frame()
    recipient = _recipient_frame()
    employment_before = recipient.table("person")["employment_income_before_lsr"].copy()
    self_employment_before = recipient.table("person")[
        "self_employment_income_before_lsr"
    ].copy()

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {"tax_detail": ("qualified_dividend_income",)},
            "tax_unit": {"itemization": ("first_home_mortgage_balance",)},
        },
        seed=33,
        n_estimators=3,
    )

    pd.testing.assert_series_equal(
        result.frame.table("person")["employment_income_before_lsr"],
        employment_before,
    )
    pd.testing.assert_series_equal(
        result.frame.table("person")["self_employment_income_before_lsr"],
        self_employment_before,
    )
    assert employment_before.isna().any()
    assert self_employment_before.isna().any()
    person_provenance = next(
        entry for entry in result.imputed_inputs if entry.entity == "person"
    )
    assert set(ACS_PERSON_TRANSFER_PREDICTORS).issubset(person_provenance.predictors)
    patterns = person_provenance.patterns
    assert sum(pattern.recipient_rows for pattern in patterns) == len(employment_before)
    assert any(
        "__acs_transfer_employment_income" in pattern.observed_optional_predictors
        for pattern in patterns
    )
    assert any(
        "__acs_transfer_employment_income" not in pattern.observed_optional_predictors
        for pattern in patterns
    )
    assert any(
        "__acs_transfer_self_employment_income" in pattern.observed_optional_predictors
        for pattern in patterns
    )
    assert any(
        "__acs_transfer_self_employment_income"
        not in pattern.observed_optional_predictors
        for pattern in patterns
    )
    group_provenance = next(
        entry for entry in result.imputed_inputs if entry.entity == "tax_unit"
    )
    assert set(ACS_GROUP_TRANSFER_PREDICTORS).issubset(group_provenance.predictors)


def test_explicit_family_is_seed_deterministic_and_preserves_recipient_index() -> None:
    donor = _replace_column(
        _donor_frame(),
        "person",
        "person_support_channel",
        ["puf_tax_detail"] * 8,
    )
    recipient = _recipient_frame()
    families = {
        "person": {
            "tax_detail": ("qualified_dividend_income",),
        }
    }

    first = transfer_acs_inputs(
        recipient,
        donor,
        target_families=families,
        donor_channel="puf_tax_detail",
        seed=91,
        n_estimators=5,
    )
    second = transfer_acs_inputs(
        recipient,
        donor,
        target_families=families,
        donor_channel="puf_tax_detail",
        seed=91,
        n_estimators=5,
    )

    assert first.frame.table("person").index.equals(recipient.table("person").index)
    pd.testing.assert_series_equal(
        first.frame.table("person")["qualified_dividend_income"],
        second.frame.table("person")["qualified_dividend_income"],
    )
    assert first.imputed_inputs == second.imputed_inputs
    assert first.imputed_inputs[0].donor_channel == "puf_tax_detail"


def test_local_usual_hours_transfer_preserves_reported_zero_and_forty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    column = "weekly_hours_worked_before_lsr"
    donor = _with_columns(
        _donor_frame(), "person", {column: [40.0, 0, 20, 0, 0, 0, 40, 10]}
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {column: pd.array([40.0, pd.NA, 0, pd.NA, 20, 10], dtype="Float64")},
    )
    original = recipient.person[column].copy()
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"source_operator_hours_worked": (column,)}},
        n_estimators=1,
    )

    after = result.frame.person[column]
    observed = original.notna()
    pd.testing.assert_series_equal(after.loc[observed], original.loc[observed])
    assert after.notna().all()
    assert _MeanQRF.calls
    assert all(call["targets"].columns.tolist() == [column] for call in _MeanQRF.calls)
    pd.testing.assert_series_equal(recipient.person[column], original)


def test_nullable_recipient_target_fills_only_nulls_and_preserves_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "qualified_dividend_income": pd.array(
                [111.0, pd.NA, 333.0, pd.NA, 555.0, 666.0],
                dtype="Float64",
            ),
            "takes_up_medicaid_if_eligible": pd.array(
                [True, pd.NA, False, pd.NA, True, False],
                dtype="boolean",
            ),
        },
    )
    recipient = _with_metadata(
        recipient,
        {
            "assembly_receipt": {
                "channels": ("asec", "acs"),
                "id_bound": 10_000,
            }
        },
    )
    before = {
        target: recipient.person[target].copy()
        for target in (
            "qualified_dividend_income",
            "takes_up_medicaid_if_eligible",
        )
    }
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        _donor_frame(),
        target_families={
            "person": {
                "tax_detail": (
                    "qualified_dividend_income",
                    "takes_up_medicaid_if_eligible",
                ),
            },
        },
        n_estimators=1,
    )

    for target, target_before in before.items():
        after = result.frame.person[target]
        observed = target_before.notna()
        pd.testing.assert_series_equal(
            after.loc[observed],
            target_before.loc[observed],
        )
        assert after.loc[~observed].notna().all()
        assert recipient.person[target].isna().sum() == 2
    assert result.frame.metadata == recipient.metadata
    provenance = {item.column: item for item in result.imputed_inputs}
    assert set(provenance) == set(before)
    assert all(item.imputed_recipient_rows == 2 for item in provenance.values())
    assert all(item.unmodeled_recipient_rows == 0 for item in provenance.values())
    assert all(
        sum(pattern.recipient_rows for pattern in item.patterns) == 2
        for item in provenance.values()
    )


def test_donor_family_fit_uses_rows_complete_for_every_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "nullable_target_a": [
                np.nan,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
            ],
            "nullable_target_b": [
                10.0,
                np.nan,
                30.0,
                40.0,
                50.0,
                60.0,
                70.0,
                80.0,
            ],
        },
    )
    recipient = _recipient_frame()
    for column in (
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
    ):
        donor = _drop_column(donor, "person", column)
        recipient = _drop_column(recipient, "person", column)
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {
                "nullable_pair": ("nullable_target_a", "nullable_target_b"),
            },
        },
        n_estimators=1,
    )

    assert len(_MeanQRF.calls) == 1
    fitted_targets = _MeanQRF.calls[0]["targets"]
    assert len(fitted_targets) == 6
    assert np.isfinite(fitted_targets.to_numpy(dtype=np.float64)).all()
    assert {item.patterns[0].donor_rows for item in result.imputed_inputs} == {6}


def test_formula_owned_target_is_refused_before_fit() -> None:
    with pytest.raises(ValueError, match="formula-owned.*interest_deduction"):
        transfer_acs_inputs(
            _recipient_frame(),
            _donor_frame(),
            target_families={
                "tax_unit": {"bad": ("interest_deduction",)},
            },
            n_estimators=2,
        )


def test_a_formula_owned_hours_target_is_refused_like_pool_run_3() -> None:
    # Pool run 3 failed on weeks_worked, then formula-owned. policyengine-us
    # 2.145.3 makes weeks_worked a pure input, so the guard is pinned on
    # weekly_hours_worked, which the engine still computes.
    try:
        PolicyEngineUSVariableMetadataIndex()
    except ImportError:
        pytest.skip("requires the policyengine-us [us] extra")

    with pytest.raises(
        ValueError,
        match=(
            r"ACS transfer targets must be PolicyEngine input leaves, not "
            r"formula-owned outputs: \['weekly_hours_worked'\]\."
        ),
    ):
        transfer_acs_inputs(
            _recipient_frame(),
            _donor_frame(),
            target_families={
                "person": {"source_operator_hours_worked": ("weekly_hours_worked",)},
            },
            n_estimators=2,
        )


def test_strict_leaf_audit_reports_missing_us_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from microcosm.frame.adapters import policyengine_us as adapter_module

    class _MissingMetadataIndex:
        def __init__(self) -> None:
            raise ImportError("policyengine-us is absent")

    monkeypatch.setattr(
        adapter_module,
        "PolicyEngineUSVariableMetadataIndex",
        _MissingMetadataIndex,
    )

    with pytest.raises(
        RuntimeError,
        match="Strict ACS transfer leaf classification requires policyengine-us",
    ):
        acs_transfer_module.assert_acs_transfer_targets_are_input_leaves(
            {"employment_income"},
            require_known=True,
        )


def test_all_missing_donor_target_is_refused_without_zero_fill() -> None:
    donor = _replace_column(
        _donor_frame(),
        "person",
        "qualified_dividend_income",
        [np.nan] * 8,
    )

    with pytest.raises(
        ValueError,
        match="no donor rows complete for every target.*qualified_dividend_income",
    ):
        transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families={
                "person": {"tax_detail": ("qualified_dividend_income",)},
            },
            n_estimators=2,
        )


@pytest.mark.parametrize("sign", [1, -1])
def test_schedule_d_post_transfer_fills_only_newly_imputed_rows(
    monkeypatch: pytest.MonkeyPatch,
    sign: int,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "long_term_capital_gains_before_response": [
                sign * 100.0 * i for i in range(1, 9)
            ],
            "non_sch_d_capital_gains": [0.0] * 8,
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "long_term_capital_gains_before_response": [
                1_000.0,
                np.nan,
                2_000.0,
                np.nan,
                3_000.0,
                np.nan,
            ],
            "non_sch_d_capital_gains": [
                0.0,
                np.nan,
                500.0,
                np.nan,
                0.0,
                np.nan,
            ],
            "schedule_d_capital_gain_distributions": [
                777.0,
                np.nan,
                222.0,
                888.0,
                333.0,
                np.nan,
            ],
        },
    )
    cgd_before = recipient.person["schedule_d_capital_gain_distributions"].copy()
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {
                "capital_gain_details": (
                    "long_term_capital_gains_before_response",
                    "non_sch_d_capital_gains",
                ),
            },
        },
        n_estimators=1,
    )

    cgd = result.frame.person["schedule_d_capital_gain_distributions"]
    measured = cgd_before.notna()
    pd.testing.assert_series_equal(cgd.loc[measured], cgd_before.loc[measured])
    # A negative draw survives. The observed memo on row 3 stays, while
    # a loss gives no positive base for either missing memo.
    drawn = result.frame.person["long_term_capital_gains_before_response"]
    assert (sign * drawn.iloc[[1, 3, 5]] > 0).all()
    if sign > 0:
        assert cgd.iloc[[1, 5]].gt(0.0).all()
    else:
        assert cgd.iloc[[1, 5]].eq(0.0).all()
    derived = next(
        item
        for item in result.imputed_inputs
        if item.column == "schedule_d_capital_gain_distributions"
    )
    assert derived.imputed_recipient_rows == 2

    targets = (
        "long_term_capital_gains_before_response",
        "non_sch_d_capital_gains",
    )
    bound_contract = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=targets,
        derive_schedule_d=False,
    )
    suppressed = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"capital_gain_details": targets}},
        n_estimators=1,
        derive_schedule_d=False,
        execution_contract=bound_contract,
    )
    pd.testing.assert_series_equal(
        suppressed.frame.person["schedule_d_capital_gain_distributions"],
        cgd_before,
    )
    assert all(
        item.column != "schedule_d_capital_gain_distributions"
        for item in suppressed.imputed_inputs
    )


def test_adult_care_reconciliation_changes_only_imputed_expenses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "is_incapable_of_self_care": [True] * 8,
            "pre_subsidy_care_expenses": [
                100.0,
                200.0,
                300.0,
                400.0,
                500.0,
                600.0,
                700.0,
                800.0,
            ],
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "is_incapable_of_self_care": [True] * 6,
            "pre_subsidy_care_expenses": [
                900.0,
                np.nan,
                0.0,
                np.nan,
                0.0,
                np.nan,
            ],
            "tax_unit_role_input": ["DEPENDENT"] * 6,
        },
    )
    before = recipient.person["pre_subsidy_care_expenses"].copy()
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {
                "adult_care": (
                    "is_incapable_of_self_care",
                    "pre_subsidy_care_expenses",
                ),
            },
        },
        n_estimators=1,
    )

    expenses = result.frame.person["pre_subsidy_care_expenses"]
    measured = before.notna()
    pd.testing.assert_series_equal(expenses.loc[measured], before.loc[measured])
    assert expenses.iloc[1] == 0.0
    assert expenses.iloc[3] > 0.0
    assert expenses.iloc[5] == 0.0
    provenance = next(
        item
        for item in result.imputed_inputs
        if item.column == "pre_subsidy_care_expenses"
    )
    assert provenance.imputed_recipient_rows == 3
    assert provenance.reconciliation == {
        "cleared_ineligible_carriers": 0,
        "cleared_multi_carrier_rows": 2,
        "remaining_carriers": 2,
    }


def test_non_finite_recipient_predictor_is_refused_without_zero_fill() -> None:
    recipient = _replace_column(
        _recipient_frame(),
        "person",
        "age",
        [41.0, 40.0, np.inf, 72.0, 69.0, 15.0],
    )

    with pytest.raises(
        ValueError,
        match="recipient person predictors.*infinite.*age",
    ):
        transfer_acs_inputs(
            recipient,
            _donor_frame(),
            target_families={
                "person": {"tax_detail": ("qualified_dividend_income",)},
            },
            n_estimators=2,
        )


def test_missing_donor_target_is_refused_without_zero_fill() -> None:
    donor = _drop_column(_donor_frame(), "person", "qualified_dividend_income")

    with pytest.raises(
        ValueError,
        match="donor entity 'person' is missing target.*qualified_dividend_income",
    ):
        transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families={
                "person": {"tax_detail": ("qualified_dividend_income",)},
            },
            n_estimators=2,
        )


def test_missing_recipient_predictor_is_refused_without_zero_fill() -> None:
    recipient = _drop_column(_recipient_frame(), "person", "age")

    with pytest.raises(
        ValueError,
        match="recipient person predictors missing column.*age",
    ):
        transfer_acs_inputs(
            recipient,
            _donor_frame(),
            target_families={
                "person": {"tax_detail": ("qualified_dividend_income",)},
            },
            n_estimators=2,
        )


def test_missing_recipient_state_predictor_is_refused_without_national_fill() -> None:
    recipient = _drop_column(_recipient_frame(), "household", "state_fips")

    with pytest.raises(
        ValueError,
        match="recipient person predictors missing.*state_fips",
    ):
        transfer_acs_inputs(
            recipient,
            _donor_frame(),
            target_families={
                "person": {"tax_detail": ("qualified_dividend_income",)},
            },
            n_estimators=2,
        )


@pytest.mark.parametrize(
    "families",
    [
        {},
        {"person": {"already_native": ("taxable_interest_income",)}},
    ],
)
def test_no_missing_targets_returns_identical_recipient_object(
    families: dict[str, dict[str, tuple[str, ...]]],
) -> None:
    recipient = _recipient_frame()

    result = transfer_acs_inputs(
        recipient,
        _donor_frame(),
        target_families=families,
        n_estimators=2,
    )

    assert isinstance(result, AcsTransferResult)
    assert result.frame is recipient
    assert result.imputed_inputs == ()
    assert result.fit_records == ()


@pytest.mark.parametrize(
    "families",
    [
        {},
        {"person": {"already_native": ("taxable_interest_income",)}},
    ],
)
def test_no_op_transfer_canonicalizes_object_strings(
    families: dict[str, dict[str, tuple[str, ...]]],
) -> None:
    recipient = _recipient_frame()
    recipient = recipient.with_columns(
        "person", native_label=recipient.table("person")["native_label"].astype(object)
    )

    result = transfer_acs_inputs(
        recipient,
        _donor_frame(),
        target_families=families,
        n_estimators=2,
    )

    assert result.frame is not recipient
    assert recipient.table("person")["native_label"].dtype == np.dtype(object)
    assert result.frame.table("person")["native_label"].dtype == CANONICAL_STRING_DTYPE


def test_schedule_d_cgd_derivation_enforces_route_exclusivity() -> None:
    from microcosm.build.us_runtime.acs_transfer import (
        derive_acs_schedule_d_capital_gain_distributions,
    )
    from microcosm.build.us_runtime.capital_gain_distributions import (
        load_capital_gain_distribution_shares,
    )

    share = load_capital_gain_distribution_shares()
    ratio = float(share.schedule_d_cgd_share_of_lt_net_gains)
    person = pd.DataFrame(
        {
            # eligible / other-route blocks / no gains / negative gains
            "long_term_capital_gains_before_response": [10_000.0, 8_000.0, 0.0, -5.0],
            "non_sch_d_capital_gains": [0.0, 1_200.0, 0.0, 0.0],
        }
    )

    values, provenance = derive_acs_schedule_d_capital_gain_distributions(person)

    assert values[0] == pytest.approx(ratio * 10_000.0)
    assert values[1] == 0.0  # mutually exclusive route present
    assert values[2] == 0.0
    assert values[3] == 0.0
    assert provenance["eligible_rows"] == 1
    # The identities an independent fit cannot guarantee:
    both_routes = (values > 0) & (person["non_sch_d_capital_gains"].to_numpy() > 0)
    assert not both_routes.any()
    assert (
        values
        <= ratio
        * person["long_term_capital_gains_before_response"].clip(lower=0.0).to_numpy()
        + 1e-9
    ).all()


def test_schedule_d_cgd_derivation_rejects_incomplete_parents() -> None:
    from microcosm.build.us_runtime.acs_transfer import (
        derive_acs_schedule_d_capital_gain_distributions,
    )

    person = pd.DataFrame(
        {
            "long_term_capital_gains_before_response": [1.0, np.nan],
            "non_sch_d_capital_gains": [0.0, 0.0],
        }
    )

    with pytest.raises(ValueError, match="complete transferred parents"):
        derive_acs_schedule_d_capital_gain_distributions(person)


def test_adult_care_reconciliation_enforces_statute_structure() -> None:
    from microcosm.build.us_runtime.acs_transfer import reconcile_acs_adult_care

    person = pd.DataFrame(
        {
            "is_incapable_of_self_care": [
                True,  # dependent carrier, kept
                True,  # second carrier in unit 1 (smaller), cleared
                False,  # unflagged expense, cleared
                True,  # unmarried head, not qualifying, cleared
                True,  # spouse in married unit, kept
            ],
            "pre_subsidy_care_expenses": [900.0, 400.0, 250.0, 800.0, 600.0],
            "tax_unit_role_input": [
                "DEPENDENT",
                "DEPENDENT",
                "DEPENDENT",
                "HEAD",
                "SPOUSE",
            ],
            "person_tax_unit_id": [1, 1, 1, 2, 3],
        }
    )
    # Unit 3 married via its spouse row; unit 2 has no spouse row.
    person.loc[len(person)] = [False, 0.0, "HEAD", 3]

    expenses, counts = reconcile_acs_adult_care(person)

    assert expenses.tolist() == [900.0, 0.0, 0.0, 0.0, 600.0, 0.0]
    assert counts == {
        "cleared_ineligible_carriers": 2,
        "cleared_multi_carrier_rows": 1,
        "remaining_carriers": 2,
    }


def test_adult_care_qualifying_rows_enforces_role_and_marriage_rules() -> None:
    person = pd.DataFrame(
        {
            "is_incapable_of_self_care": [
                True,
                False,
                True,
                True,
                True,
                True,
            ],
            "tax_unit_role_input": [
                "DEPENDENT",
                "DEPENDENT",
                "HEAD",
                "SPOUSE",
                "HEAD",
                "OTHER",
            ],
            "person_tax_unit_id": [1, 1, 2, 2, 3, 3],
        }
    )

    qualifying = acs_adult_care_qualifying_rows(person)

    assert qualifying.tolist() == [True, False, True, True, False, False]


@pytest.mark.parametrize(
    "missing_column",
    [
        "is_incapable_of_self_care",
        "tax_unit_role_input",
        "person_tax_unit_id",
    ],
)
def test_adult_care_qualifying_rows_fails_closed_on_missing_structure(
    missing_column: str,
) -> None:
    person = pd.DataFrame(
        {
            "is_incapable_of_self_care": [True],
            "tax_unit_role_input": ["DEPENDENT"],
            "person_tax_unit_id": [1],
        }
    ).drop(columns=missing_column)

    with pytest.raises(ValueError, match=missing_column):
        acs_adult_care_qualifying_rows(person)


# ---------------------------------------------------------------------------
# Opt-in person predictor extensions (microcosm#1056 review): the shared
# execution contract, and the shared transfer's draws, are unchanged unless a
# caller opts in; the ACS local income pass is the only caller that does.
# ---------------------------------------------------------------------------

#: The execution contract's SHA-256 before person predictor extensions
#: existed. Every caller that passes none (the shared plan, the pool lane,
#: banked checkpoints and the spec projection) must keep these.
#: The schema-3 contract binds humanitarian reconciliation and the discrete
#: numeric targets, which gain years_since_us_entry, and the
#: post_transfer_structure entry immigration_clock_age_bound (enabled
#: only when the clock is a target). Since microcosm#2105 it also names the
#: under_15_income rule, which is always enabled, so all three moved.
#: All three also bind RNT_VAL in the donor investment predictor.
_DEFAULT_CONTRACT_SHA256 = (
    "754049c30c36742bf7b80cbee2e130c6d895241044e8d4df9bab01a346305636"
)
_DECLARED_PLAN_CONTRACT_SHA256 = (
    "5283024bbcda66e5b46b0528e41d5c959963776feebea0039060985e3ebd6616"
)
_PREGNANCY_CONTRACT_SHA256 = (
    "e5429d6fecfaeeaff59ba5d885682091907d5a71cd632c327f8ae95dcab021be"
)
_EXTENSION_FEATURE = "__acs_transfer_fixture_interest_total"
_EXTENSION_FAMILIES = {
    "person": {
        "dividends": ("qualified_dividend_income",),
        "medicaid": ("takes_up_medicaid_if_eligible",),
    }
}


def _interest_extension(**overrides):
    fields = {
        "feature": _EXTENSION_FEATURE,
        "donor_components": ("taxable_interest_income",),
        "recipient_source": "taxable_interest_income",
        "families": ("dividends",),
    }
    fields.update(overrides)
    return acs_transfer_module.AcsPersonPredictorExtension(**fields)


def _extension_transfer(target_families=None, **kwargs) -> AcsTransferResult:
    return transfer_acs_inputs(
        _recipient_frame(),
        _donor_frame(),
        target_families=target_families or _EXTENSION_FAMILIES,
        donor_spine="asec_puf_test",
        seed=17,
        n_estimators=5,
        **kwargs,
    )


def _assert_same_transfer(left: AcsTransferResult, right: AcsTransferResult) -> None:
    for entity in left.frame.entities:
        pd.testing.assert_frame_equal(
            left.frame.table(entity), right.frame.table(entity)
        )
    assert left.imputed_inputs == right.imputed_inputs
    assert left.fit_records == right.fit_records
    assert left.resolved_donor_channel == right.resolved_donor_channel


def test_default_execution_contract_identity_is_pinned() -> None:
    identity = acs_transfer_module.acs_transfer_execution_contract_identity
    default = identity()
    assert default["sha256"] == _DEFAULT_CONTRACT_SHA256
    assert "person_predictor_extensions" not in default
    assert (
        identity(targets=[], derive_schedule_d=False)["sha256"]
        == _DEFAULT_CONTRACT_SHA256
    )
    declared = [
        target
        for families in declared_acs_transfer_target_families().values()
        for targets in families.values()
        for target in targets
    ]
    assert identity(targets=declared)["sha256"] == _DECLARED_PLAN_CONTRACT_SHA256
    assert (
        identity(targets=("is_pregnant",), derive_schedule_d=False)["sha256"]
        == _PREGNANCY_CONTRACT_SHA256
    )
    for empty in (None, (), []):
        assert identity(person_predictor_extensions=empty) == default
        assert identity(
            targets=declared, person_predictor_extensions=empty
        ) == identity(targets=declared)


def test_person_predictor_extension_binds_the_contract_only_when_used() -> None:
    identity = acs_transfer_module.acs_transfer_execution_contract_identity
    bound = identity(person_predictor_extensions=(_interest_extension(),))
    assert bound["sha256"] != _DEFAULT_CONTRACT_SHA256
    assert bound["person_predictor_extensions"] == [
        {
            "feature": _EXTENSION_FEATURE,
            "donor_components": ["taxable_interest_income"],
            "recipient_source": "taxable_interest_income",
            "families": ["dividends"],
            "replaces": None,
        }
    ]
    rest = {
        key: value
        for key, value in bound.items()
        if key not in {"person_predictor_extensions", "sha256"}
    }
    assert rest == {key: value for key, value in identity().items() if key != "sha256"}


def test_transfer_without_an_extension_is_byte_identical() -> None:
    """Omitted, ``None`` and ``()`` all run the exact shared transfer."""

    baseline = _extension_transfer()
    for empty in (None, ()):
        _assert_same_transfer(
            baseline, _extension_transfer(person_predictor_extensions=empty)
        )


def _interest_extensions(
    count: int,
) -> tuple[acs_transfer_module.AcsPersonPredictorExtension, ...]:
    return tuple(
        _interest_extension(feature=f"__acs_transfer_interest_{index}")
        for index in range(count)
    )


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (
            4,
            [
                ("pattern_00_737823dc", 3930916119, 1),
                ("pattern_01_9ff918b5", 2611663780, 1),
                ("pattern_02_5e7dd311", 2556688186, 4),
            ],
        ),
        (
            16,
            [
                ("pattern_00_44a1607d", 786043072, 1),
                ("pattern_01_bc94d902", 1543115789, 1),
                ("pattern_02_e86c9acb", 714810684, 4),
            ],
        ),
    ],
)
def test_availability_patterns_preserve_uint16_names_and_seeds(
    width: int, expected: list[tuple[str, int, int]]
) -> None:
    # Main's uint16 encoding, with four shared predictors and seed 17.
    result = _extension_transfer(
        target_families={"person": {"dividends": ("qualified_dividend_income",)}},
        person_predictor_extensions=_interest_extensions(width - 4),
    )
    patterns = result.imputed_inputs[0].patterns
    assert len(patterns[-1].observed_optional_predictors) == width
    assert [(p.name, p.seed, p.recipient_rows) for p in patterns] == expected


@pytest.mark.parametrize("width", [17, 20, 64])
def test_availability_patterns_retain_optional_predictors_above_bit_15(
    width: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    # All four shared predictors are present. Only the final extension varies
    # in availability, so the two patterns differ by exactly one high bit.
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "employment_income_before_lsr": 0.0,
            "self_employment_income_before_lsr": 0.0,
            "last_source": [np.nan, 1.0, 1.0, 1.0, 1.0, 1.0],
        },
    )
    extensions = (
        *_interest_extensions(width - 5),
        _interest_extension(recipient_source="last_source"),
    )

    def transfer(bank: AcsTransferTargetBankStore | None = None) -> AcsTransferResult:
        return transfer_acs_inputs(
            recipient,
            _donor_frame(),
            target_families={"person": {"dividends": ("qualified_dividend_income",)}},
            person_predictor_extensions=extensions,
            n_estimators=1,
            target_bank=bank,
        )

    ordinary = transfer()
    patterns = ordinary.imputed_inputs[0].patterns
    optional = patterns[-1].observed_optional_predictors
    assert len(optional) == width
    assert optional[-1] == extensions[-1].feature
    assert [p.observed_optional_predictors for p in patterns] == [
        optional[:-1],
        optional,
    ]
    assert [p.recipient_rows for p in patterns] == [1, 5]
    assert patterns[0].seed != patterns[1].seed

    root = tmp_path / "bank"
    _assert_transfer_results_exact(transfer(_bank_store(root)), ordinary)
    resumed = _bank_store(root)
    _assert_transfer_results_exact(transfer(resumed), ordinary)
    assert resumed.receipt()["targets"]["0"]["source"] == "checkpoint"


def test_availability_patterns_reject_more_than_64_optional_predictors() -> None:
    with pytest.raises(
        ValueError, match="family 'dividends' has 65 optional predictors.*at most 64"
    ):
        _extension_transfer(person_predictor_extensions=_interest_extensions(61))


def test_an_extension_changes_only_the_family_it_names() -> None:
    baseline = _extension_transfer()
    extended = _extension_transfer(person_predictor_extensions=(_interest_extension(),))
    before = {entry.column: entry for entry in baseline.imputed_inputs}
    after = {entry.column: entry for entry in extended.imputed_inputs}

    # The family the extension does not name keeps its predictors, seeds,
    # patterns and draws exactly.
    assert (
        after["takes_up_medicaid_if_eligible"]
        == before["takes_up_medicaid_if_eligible"]
    )
    pd.testing.assert_series_equal(
        extended.frame.table("person")["takes_up_medicaid_if_eligible"],
        baseline.frame.table("person")["takes_up_medicaid_if_eligible"],
    )
    # The named family is fit with the feature, after the shared predictors.
    dividends = after["qualified_dividend_income"]
    assert dividends.predictors[-1] == _EXTENSION_FEATURE
    assert _EXTENSION_FEATURE not in before["qualified_dividend_income"].predictors
    assert all(
        _EXTENSION_FEATURE in pattern.observed_optional_predictors
        for pattern in dividends.patterns
    )
    assert {pattern.seed for pattern in dividends.patterns}.isdisjoint(
        pattern.seed for pattern in before["qualified_dividend_income"].patterns
    )
    # Model-only: the feature never becomes a frame column.
    assert _EXTENSION_FEATURE not in extended.frame.table("person")


def test_a_stand_in_extension_takes_the_replaced_predictors_place() -> None:
    investment = "__acs_transfer_interest_dividend_rental_income"
    extension = _interest_extension(replaces=investment)
    extended = _extension_transfer(person_predictor_extensions=(extension,))
    (dividends,) = [
        entry
        for entry in extended.imputed_inputs
        if entry.column == "qualified_dividend_income"
    ]
    predictors = list(dividends.predictors)
    assert investment not in predictors
    assert (
        predictors.index("__acs_transfer_self_employment_income")
        < predictors.index(_EXTENSION_FEATURE)
        < predictors.index("__acs_transfer_is_household_head")
    )


def test_a_bound_default_contract_refuses_an_unbound_extension() -> None:
    targets = ["qualified_dividend_income", "takes_up_medicaid_if_eligible"]
    identity = acs_transfer_module.acs_transfer_execution_contract_identity
    default = identity(targets=targets)
    with pytest.raises(ValueError, match="differs from its bound input"):
        _extension_transfer(
            execution_contract=default,
            person_predictor_extensions=(_interest_extension(),),
        )
    _assert_same_transfer(
        _extension_transfer(), _extension_transfer(execution_contract=default)
    )
    bound = identity(
        targets=targets, person_predictor_extensions=(_interest_extension(),)
    )
    _extension_transfer(
        execution_contract=bound,
        person_predictor_extensions=(_interest_extension(),),
    )


_MORTGAGE_FAMILIES = {
    **_EXTENSION_FAMILIES,
    "tax_unit": {"mortgage": ("first_home_mortgage_balance",)},
}


@pytest.mark.parametrize(
    ("overrides", "target_families", "expected"),
    [
        (
            {"donor_components": ("taxable_interest_income", "veterans_benefits")},
            None,
            r"needs donor component\(s\) \['veterans_benefits'\], which the donor",
        ),
        (
            {"recipient_source": "acs_fixture_total"},
            None,
            "needs recipient source column 'acs_fixture_total', which the recipient",
        ),
        (
            {"families": ("mortgage",)},
            _MORTGAGE_FAMILIES,
            "names family 'mortgage' on group entity 'tax_unit'",
        ),
        ({"families": ("unknown",)}, None, "not a requested person family"),
        (
            {"feature": "__acs_transfer_retirement_income"},
            None,
            "clashes with a shared transfer predictor",
        ),
        (
            {"feature": "__acs_transfer_group_head_count"},
            None,
            "clashes with a shared transfer predictor",
        ),
        ({"feature": "interest_total"}, None, "must be a model-only name"),
        (
            {"replaces": "__acs_transfer_is_household_head"},
            None,
            "may replace only a shared combined predictor",
        ),
        (
            {"recipient_source": "qualified_dividend_income"},
            None,
            "a target of family 'dividends'",
        ),
        ({"donor_components": ()}, None, "distinct donor component column names"),
        ({"families": ("dividends", "dividends")}, None, "distinct family names"),
    ],
    ids=[
        "missing-donor-component",
        "missing-recipient-source",
        "group-entity",
        "unknown-family",
        "clash-shared-optional",
        "clash-group-name",
        "not-model-only",
        "replace-non-combined",
        "source-is-a-target",
        "no-components",
        "duplicate-family",
    ],
)
def test_person_predictor_extension_refusals(
    overrides, target_families, expected
) -> None:
    with pytest.raises(ValueError, match=expected):
        _extension_transfer(
            target_families=target_families,
            person_predictor_extensions=(_interest_extension(**overrides),),
        )


def test_person_predictor_extension_refuses_clashing_pairs_and_non_extensions() -> None:
    with pytest.raises(ValueError, match="clashes with a shared transfer predictor"):
        _extension_transfer(
            person_predictor_extensions=(
                _interest_extension(),
                _interest_extension(families=("medicaid",)),
            )
        )
    investment = "__acs_transfer_interest_dividend_rental_income"
    with pytest.raises(ValueError, match="replacing the same shared predictor"):
        _extension_transfer(
            person_predictor_extensions=(
                _interest_extension(replaces=investment),
                _interest_extension(
                    feature="__acs_transfer_fixture_second", replaces=investment
                ),
            )
        )
    with pytest.raises(TypeError, match="sequence of AcsPersonPredictorExtension"):
        _extension_transfer(person_predictor_extensions=_interest_extension())
    with pytest.raises(TypeError, match="only AcsPersonPredictorExtension"):
        _extension_transfer(
            person_predictor_extensions=({"feature": _EXTENSION_FEATURE},)
        )


# ---------------------------------------------------------------------------
# Passive partnership/S-corp coherence after the late transfer (microcosm#1239)
# ---------------------------------------------------------------------------


def _passive_people(**columns: list[float]) -> pd.DataFrame:
    base = {
        "person_tax_unit_id": [1, 1, 2, 3, 3, 4],
        "partnership_income": [500.0, 0.0, 0.0, -200.0, 0.0, 300.0],
        "s_corp_income": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "passive_partnership_s_corp_income": [
            900.0,  # passive above a positive total: lawful, kept
            40.0,  # no own line 32, unit has one: cleared
            25.0,  # no line 32 anywhere: cleared
            150.0,  # passive gain under a net loss: lawful, kept
            0.0,
            10.0,  # immutable below: kept even though it is only checked
        ],
    }
    base.update(columns)
    return pd.DataFrame(base)


def test_passive_reconciliation_clears_only_newly_imputed_subsets_without_line_32() -> (
    None
):
    from microcosm.build.us_runtime.acs_transfer import (
        reconcile_acs_passive_partnership_s_corp,
    )

    person = _passive_people()
    mutable = np.asarray([True, True, True, True, True, False])

    passive, counts = reconcile_acs_passive_partnership_s_corp(
        person, mutable_rows=mutable
    )

    assert passive.tolist() == [900.0, 0.0, 0.0, 150.0, 0.0, 10.0]
    assert counts == {
        "cleared_subset_without_line_32": 2,
        "remaining_nonzero_subset_rows": 2,
    }

    # A pre-existing (immutable) subset is preserved even with no line 32.
    person.loc[5, "partnership_income"] = 0.0
    passive, _ = reconcile_acs_passive_partnership_s_corp(person, mutable_rows=mutable)
    assert passive.iloc[5] == 10.0


def test_passive_reconciliation_clears_a_unit_whose_line_32_cancels() -> None:
    """Both people carry line 32, but the unit's total is zero.

    A rule that looked only at each person's own amount would keep both
    subsets (review of microcosm#1251).
    """

    from microcosm.build.us_runtime.acs_transfer import (
        reconcile_acs_passive_partnership_s_corp,
    )

    person = pd.DataFrame(
        {
            "person_tax_unit_id": [7, 7],
            "partnership_income": [100.0, 0.0],
            "s_corp_income": [0.0, -100.0],
            "passive_partnership_s_corp_income": [30.0, 40.0],
        }
    )

    passive, counts = reconcile_acs_passive_partnership_s_corp(
        person, mutable_rows=np.ones(2, dtype=bool)
    )

    assert passive.tolist() == [0.0, 0.0]
    assert counts == {
        "cleared_subset_without_line_32": 2,
        "remaining_nonzero_subset_rows": 0,
    }


@pytest.mark.parametrize("missing", ["partnership_income", "person_tax_unit_id"])
def test_passive_reconciliation_refuses_missing_structure(missing: str) -> None:
    from microcosm.build.us_runtime.acs_transfer import (
        reconcile_acs_passive_partnership_s_corp,
    )

    person = _passive_people().drop(columns=[missing])
    with pytest.raises(ValueError, match=missing):
        reconcile_acs_passive_partnership_s_corp(
            person, mutable_rows=np.ones(len(person), dtype=bool)
        )


def test_passive_reconciliation_property_holds_for_random_draws() -> None:
    """For every draw: no imputed subset survives without a line-32 total."""

    from hypothesis import given, settings
    from hypothesis import strategies as st

    from microcosm.build.us_runtime.acs_transfer import (
        reconcile_acs_passive_partnership_s_corp,
    )

    # Equal and opposite amounts make units whose line 32 cancels common.
    amount = st.sampled_from([0.0, 0.0, -100.0, 100.0, 1_250.0])

    @settings(max_examples=200, deadline=None)
    @given(
        st.lists(
            st.tuples(
                st.integers(min_value=1, max_value=6),
                amount,
                amount,
                st.floats(-5e5, 5e5, allow_nan=False),
                st.booleans(),
            ),
            min_size=1,
            max_size=30,
        )
    )
    def check(rows) -> None:
        person = pd.DataFrame(
            rows,
            columns=[
                "person_tax_unit_id",
                "partnership_income",
                "s_corp_income",
                "passive_partnership_s_corp_income",
                "mutable",
            ],
        )
        mutable = person.pop("mutable").to_numpy()
        before = person["passive_partnership_s_corp_income"].copy()
        passive, _ = reconcile_acs_passive_partnership_s_corp(
            person, mutable_rows=mutable
        )
        own = person["partnership_income"] + person["s_corp_income"]
        unit = own.groupby(person["person_tax_unit_id"]).transform("sum")
        has_line_32 = (own != 0) & (unit != 0)
        # Immutable cells and imputed cells under a line-32 total are untouched.
        untouched = ~mutable | has_line_32.to_numpy()
        pd.testing.assert_series_equal(
            passive[untouched], before[untouched], check_names=False
        )
        # No imputed subset survives without a line-32 total under it.
        assert (passive[mutable & ~has_line_32.to_numpy()] == 0.0).all()

    check()


@pytest.mark.parametrize("missing", ["partnership_income", "s_corp_income"])
def test_passive_reconciliation_requires_both_line_32_components(missing: str) -> None:
    """Line 32 is the sum of both entity leaves; one alone understates it.

    Before microcosm#1258 an absent ``s_corp_income`` read as zero, which was
    harmless only while the S-corp leaf was an exact-zero universe. Now an
    S-corporation-only person would look line-32-free and lose a lawful
    passive amount, so the reconciliation refuses instead.
    """

    from microcosm.build.us_runtime.acs_transfer import (
        reconcile_acs_passive_partnership_s_corp,
    )

    person = _passive_people().drop(columns=[missing])

    with pytest.raises(ValueError, match="both transferred line-32 components"):
        reconcile_acs_passive_partnership_s_corp(
            person, mutable_rows=np.ones(len(person), dtype=bool)
        )


def test_passive_reconciliation_keeps_s_corporation_only_carriers() -> None:
    """A passive subset under an S-corporation-only line 32 is kept."""

    from microcosm.build.us_runtime.acs_transfer import (
        reconcile_acs_passive_partnership_s_corp,
    )

    person = pd.DataFrame(
        {
            "person_tax_unit_id": [5, 6],
            "partnership_income": [0.0, 0.0],
            "s_corp_income": [2_000.0, 0.0],
            "passive_partnership_s_corp_income": [300.0, 300.0],
        }
    )

    passive, counts = reconcile_acs_passive_partnership_s_corp(
        person, mutable_rows=np.ones(2, dtype=bool)
    )

    assert passive.tolist() == [300.0, 0.0]
    assert counts == {
        "cleared_subset_without_line_32": 1,
        "remaining_nonzero_subset_rows": 1,
    }


def test_passive_reconciliation_is_bound_into_transfer_execution_identity() -> None:
    enabled = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=("partnership_income", "passive_partnership_s_corp_income"),
        derive_schedule_d=False,
    )
    disabled = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=("partnership_income",),
        derive_schedule_d=False,
    )

    contract = enabled["post_transfer_structure"]["passive_partnership_s_corp"]
    assert contract == {
        "enabled": True,
        "subset": "passive_partnership_s_corp_income",
        "line_32": ["partnership_income", "s_corp_income"],
        "tax_unit_link": "person_tax_unit_id",
        "rule": "zero_subset_where_person_or_tax_unit_line_32_is_zero",
        "mutable_rows": "newly_imputed_subset_cells_only",
    }
    assert (
        disabled["post_transfer_structure"]["passive_partnership_s_corp"]["enabled"]
        is False
    )
    assert enabled["sha256"] != disabled["sha256"]


def test_transfer_reconciles_imputed_passive_subsets_and_records_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public transfer applies the rule to the cells it fills.

    Every imputed passive cell gets the donor mean; only the one under a
    nonzero own and unit line 32 keeps it. The measured cell is kept as it
    is, and the provenance carries the reconciliation counts.
    """

    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "partnership_income": [
                4_000.0,
                0.0,
                -1_000.0,
                0.0,
                2_000.0,
                0.0,
                0.0,
                0.0,
            ],
            "s_corp_income": [0.0] * 8,
            "passive_partnership_s_corp_income": [
                800.0,
                0.0,
                -200.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            # Measured line 32: unit 110 carries 500 on its first person,
            # unit 120 has none, and unit 130's two amounts cancel.
            "partnership_income": [500.0, 0.0, 0.0, 100.0, 0.0, 0.0],
            "s_corp_income": [0.0, 0.0, 0.0, 0.0, -100.0, 0.0],
            "passive_partnership_s_corp_income": [
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                np.nan,
                7.0,
            ],
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    _MeanQRF.calls = []

    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={
            "person": {
                "pass_through": (
                    "partnership_income",
                    "s_corp_income",
                    "passive_partnership_s_corp_income",
                ),
            },
        },
        n_estimators=1,
    )

    person = result.frame.person
    passive = person["passive_partnership_s_corp_income"]
    # The transfer fits one mean model per recipient predictor pattern, so the
    # surviving cell holds one of those fits' donor means.
    fitted_means = {
        float(call["targets"]["passive_partnership_s_corp_income"].mean())
        for call in _MeanQRF.calls
        if "passive_partnership_s_corp_income" in call["targets"]
    }
    assert passive.iloc[0] in fitted_means
    assert passive.iloc[0] != 0.0
    assert passive.iloc[1:].tolist() == [0.0, 0.0, 0.0, 0.0, 7.0]
    pd.testing.assert_series_equal(
        person["partnership_income"], recipient.person["partnership_income"]
    )
    provenance = next(
        item
        for item in result.imputed_inputs
        if item.column == "passive_partnership_s_corp_income"
    )
    assert provenance.imputed_recipient_rows == 5
    assert provenance.reconciliation == {
        "cleared_subset_without_line_32": 4,
        "remaining_nonzero_subset_rows": 1,
    }


def test_acs_federal_share_scales_the_actual_public_draw(monkeypatch) -> None:
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            public: [0.0, 0.0, 100.0, 300.0, 100.0, 300.0, 100.0, 300.0],
            federal: [0.0, 0.0, 100.0, 0.0, 100.0, 0.0, 100.0, 0.0],
        },
    )
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            public: [0.0, 800.0, 40.0, np.nan, np.nan, np.nan],
            federal: [np.nan, np.nan, 12.0, np.nan, np.nan, np.nan],
        },
    )
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(_MeanQRF, "calls", [])
    plan = declared_acs_transfer_target_families()["person"]["puf_tax_itemization"]
    pension_targets = tuple(name for name in plan if name in {public, federal})
    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"puf_tax_itemization": pension_targets}},
    )
    person = result.frame.table("person")
    # The two rows with missing employment data have no public pension.
    # The other six donors average $200 public and a one-half federal share.
    np.testing.assert_array_equal(person[public], [0, 800, 40, 200, 200, 200])
    np.testing.assert_array_equal(person[federal], [0, 400, 12, 100, 100, 100])
    assert np.isfinite(person[federal]).all()
    assert person[federal].between(0, person[public]).all()
    for call in _MeanQRF.calls:
        assert federal not in call["predictors"]
        if federal in call["targets"]:
            assert list(call["targets"]) == [federal]
            assert set(call["targets"][federal]) == {0, 1}


def test_acs_federal_subset_preserves_existing_draws_and_rejects_bad_donors(
    monkeypatch,
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    # Frozen pre-federal batches, family seeds and pattern seeds for seed 0.
    # Fit the old chains directly so the reference never adds a companion.
    batches = (
        (
            "puf_tax_itemization__batch_1",
            ("qualified_dividend_income", "non_qualified_dividend_income"),
            289155149,
            3180740654,
        ),
        (
            "puf_tax_itemization__batch_2",
            ("taxable_private_pension_income", "taxable_public_pension_income"),
            2951867070,
            767954589,
        ),
    )
    rng = np.random.default_rng(2173)
    values = {
        name: rng.integers(10, 10_000, size=8).astype(float)
        for _, targets, _, _ in batches
        for name in targets
    }
    values[federal] = values[public] / 4
    donor = _with_columns(_donor_frame(), "person", values)
    # One recipient pattern observes both employment predictors, head and tenure.
    recipient = _with_columns(
        _recipient_frame(),
        "person",
        {
            "employment_income_before_lsr": 1200.0,
            "self_employment_income_before_lsr": 150.0,
        },
    )
    plan = declared_acs_transfer_target_families()["person"]["puf_tax_itemization"]
    requested = tuple(name for name in plan if name in values)

    def transfer(targets):
        return transfer_acs_inputs(
            recipient,
            donor,
            target_families={"person": {"puf_tax_itemization": targets}},
            max_targets_per_fit=2,
            n_estimators=5,
            seed=0,
        )

    surface = acs_transfer_module._person_feature_surface(donor, recipient)
    predictors = list(surface.donor)
    complete = surface.donor.notna().all(axis=1)
    weights = donor.resolve_weights("person").values[complete.to_numpy()]
    # A family that previously fit one batch also keeps its unsuffixed name.
    single = (
        "puf_tax_itemization",
        ("taxable_private_pension_income", "taxable_public_pension_income"),
        3839461465,
        1156348536,
    )
    for plan_targets, original in ((requested, batches), (single[1], (single,))):
        result = transfer(plan_targets)
        records = result.imputed_inputs
        assert [item.column for item in records] == [
            *(name for _, targets, _, _ in original for name in targets),
            federal,
        ]
        for family, targets, family_seed, pattern_seed in original:
            entries = [item for item in records if item.family == family]
            assert tuple(item.column for item in entries) == targets
            for entry in entries:
                assert entry.seed == family_seed
                assert [pattern.seed for pattern in entry.patterns] == [pattern_seed]
            training = surface.donor.join(donor.person.loc[:, list(targets)])
            expected = (
                QRF(n_estimators=5, seed=pattern_seed)
                .fit(training.loc[complete], predictors, list(targets), weights=weights)
                .predict(surface.recipient)
            )
            for name in targets:
                assert (
                    result.frame.person[name].to_numpy().tobytes()
                    == expected[name].to_numpy().tobytes()
                )
        np.testing.assert_array_equal(
            result.frame.person[federal], result.frame.person[public] / 4
        )
    donor = donor.with_columns("person", **{federal: donor.person[public] + 1.0})
    with pytest.raises(ValueError, match="taxable_federal_pension_income"):
        transfer((public, federal))


def test_acs_federal_share_bank_rebuilds_missing_or_changed_policy(
    tmp_path, monkeypatch
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    donor = _with_columns(_donor_frame(), "person", {public: 800.0, federal: 200.0})
    recipient = _with_columns(_recipient_frame(), "person", {public: 800.0})

    def transfer(bank):
        return transfer_acs_inputs(
            recipient,
            donor,
            target_families={"person": {"pensions": (public,)}},
            n_estimators=1,
            target_bank=bank,
        )

    bank = _bank_store(tmp_path)
    write = bank.write_target
    entries = []

    def capture(checkpoint):
        entries.append(checkpoint)
        write(checkpoint)

    monkeypatch.setattr(bank, "write_target", capture)
    cold = transfer(bank)
    (entry,) = entries
    contract = acs_transfer_module.acs_transfer_execution_contract_identity(
        targets=(public, federal)
    )
    policy = contract["structural_target_policies"][federal]
    assert entry.federal_pension_policy == policy
    warm = _bank_store(tmp_path)
    _assert_transfer_results_exact(transfer(warm), cold)
    assert warm.receipt()["targets"]["1"]["source"] == "checkpoint"

    # A direct load that names no policy must not replay the federal draw.
    probe = _bank_store(tmp_path)
    load = probe.load_target
    calls = []

    def record(**kwargs):
        calls.append(kwargs)
        return load(**kwargs)

    monkeypatch.setattr(probe, "load_target", record)
    _assert_transfer_results_exact(transfer(probe), cold)
    (federal_call,) = [call for call in calls if "federal_pension_policy" in call]
    assert _bank_store(tmp_path).load_target(**federal_call) is not None
    unnamed = {
        key: value
        for key, value in federal_call.items()
        if key != "federal_pension_policy"
    }
    direct = _bank_store(tmp_path)
    assert direct.load_target(**unnamed) is None
    assert (
        "federal pension share policy"
        in (direct.receipt()["targets"]["1"]["invalid_checkpoint"]["message"])
    )

    # Re-serialize so the metadata digest is valid even for the stale policy.
    for stale in (None, {**policy, "zero_public_recipient": "draw"}):
        write(replace(entry, federal_pension_policy=stale))
        rebuilt_bank = _bank_store(tmp_path)
        _assert_transfer_results_exact(transfer(rebuilt_bank), cold)
        record = rebuilt_bank.receipt()["targets"]["1"]
        assert record["source"] == "rebuilt"
        assert record["load_status"] == "invalid_rebuild"
        assert (
            "federal pension share policy" in (record["invalid_checkpoint"]["message"])
        )


def test_acs_transfer_bank_with_the_earlier_load_signature_serves_other_targets(
    tmp_path, monkeypatch
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    store = _bank_store(tmp_path / "earlier-bank")

    class EarlierSignatureBank:
        """A bank written before load_target took a federal pension policy."""

        def load_target(
            self,
            *,
            target_index,
            total_targets,
            entity,
            family,
            family_targets,
            model_targets,
            model_target,
            exported_targets,
            recipient_rows,
            expected_states,
        ):
            return store.load_target(
                target_index=target_index,
                total_targets=total_targets,
                entity=entity,
                family=family,
                family_targets=family_targets,
                model_targets=model_targets,
                model_target=model_target,
                exported_targets=exported_targets,
                recipient_rows=recipient_rows,
                expected_states=expected_states,
            )

        def write_target(self, checkpoint) -> None:
            store.write_target(checkpoint)

    unbanked = _run_bank_fixture()
    cold = _run_bank_fixture(EarlierSignatureBank())
    _assert_transfer_results_exact(cold, unbanked)
    warm = _run_bank_fixture(EarlierSignatureBank())
    _assert_transfer_results_exact(warm, unbanked)


@pytest.mark.parametrize("banked", [False, True], ids=["ordinary", "banked"])
def test_acs_federal_share_skips_zero_public_patterns(
    banked, tmp_path, monkeypatch
) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    # Only donors missing employment have positive public dollars. They can
    # train a share for recipient 1, but not for any other recipient.
    donor = _with_columns(
        _donor_frame(),
        "person",
        {
            "employment_income_before_lsr": [1.0, np.nan, np.nan, 1, 1, 1, 1, 1],
            public: [0.0, 400.0, 800.0, 0, 0, 0, 0, np.nan],
            federal: [0.0, 100.0, 200.0, 0, 0, 0, 0, np.nan],
        },
    )
    recipient = _with_columns(
        _recipient_frame(), "person", {public: [0.0, 800.0, 0, 0, 0, 0]}
    )
    result = transfer_acs_inputs(
        recipient,
        donor,
        target_families={"person": {"pensions": (public,)}},
        n_estimators=1,
        target_bank=_bank_store(tmp_path / "mixed") if banked else None,
    )
    np.testing.assert_array_equal(result.frame.person[federal], [0, 200, 0, 0, 0, 0])
    (record,) = result.imputed_inputs
    assert record.column == federal
    assert record.imputed_recipient_rows == 6
    assert record.unmodeled_recipient_rows == 0
    assert [(p.donor_rows, p.recipient_rows) for p in record.patterns] == [(2, 1)]


@pytest.mark.parametrize("banked", [False, True], ids=["ordinary", "banked"])
def test_acs_zero_public_draw_needs_no_share_fit(banked, tmp_path, monkeypatch) -> None:
    _lock_bank_fixture_threads(monkeypatch)
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    donor = _with_columns(_donor_frame(), "person", {public: 0.0})
    bank = _bank_store(tmp_path / "zero") if banked else None
    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={"person": {"pensions": (public,)}},
        n_estimators=1,
        target_bank=bank,
    )
    np.testing.assert_array_equal(result.frame.person[public], np.zeros(6))
    np.testing.assert_array_equal(result.frame.person[federal], np.zeros(6))
    public_record, federal_record = result.imputed_inputs
    assert public_record.patterns
    assert federal_record.column == federal
    assert federal_record.weight_kind == "structural"
    assert federal_record.patterns == ()
    assert federal_record.imputed_recipient_rows == 6
    if bank is not None:
        assert not bank.target_path(1, federal).exists()


@pytest.mark.parametrize("banked", [False, True], ids=["ordinary", "banked"])
def test_acs_federal_share_requires_positive_public_donor(banked, tmp_path) -> None:
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    recipient = _with_columns(
        _recipient_frame(), "person", {public: [800.0, 0, 0, 0, 0, 0]}
    )
    # Recipient 0 observes employment. Donor 1 does not. Cover both an
    # unsupported pattern and a donor pool with no positive public dollars.
    for amount in (400.0, 0.0):
        donor = _with_columns(
            _donor_frame(),
            "person",
            {public: [0.0, amount, 0, 0, 0, 0, 0, 0], federal: 0.0},
        )
        with pytest.raises(ValueError, match="no donor with positive public pension"):
            transfer_acs_inputs(
                recipient,
                donor,
                target_families={"person": {"pensions": (public, federal)}},
                target_bank=_bank_store(tmp_path / "missing") if banked else None,
            )


def test_acs_federal_share_refuses_partial_donor_pairs() -> None:
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    recipient = _with_columns(_recipient_frame(), "person", {public: 800.0})
    for pair in ((np.nan, 0.0), (100.0, np.nan)):
        donor = _with_columns(
            _donor_frame(),
            "person",
            {public: [pair[0], *([400.0] * 7)], federal: [pair[1], *([100.0] * 7)]},
        )
        with pytest.raises(ValueError, match="taxable_federal_pension_income"):
            transfer_acs_inputs(
                recipient,
                donor,
                target_families={"person": {"pensions": (public, federal)}},
            )


def test_acs_federal_share_reports_original_donor_row() -> None:
    donor = pd.DataFrame(
        {
            "taxable_public_pension_income": [np.nan, 100.0],
            "taxable_federal_pension_income": [np.nan, 101.0],
        },
        index=[101, 102],
    )
    with pytest.raises(ValueError, match=r"row\(s\): \[1\]"):
        acs_transfer_module._positive_public_donors(donor)


def test_acs_pension_source_codes_require_rebuilt_donor() -> None:
    public = "taxable_public_pension_income"
    for code_column in ("PEN_SC1", "PEN_SC2"):
        donor = _with_columns(_donor_frame(), "person", {public: 800.0, code_column: 3})
        with pytest.raises(ValueError, match="Rebuild the donor"):
            transfer_acs_inputs(
                _recipient_frame(),
                donor,
                target_families={"person": {"pensions": (public,)}},
            )


def test_acs_federal_share_requires_same_family_before_fit(monkeypatch) -> None:
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    donor = _with_columns(_donor_frame(), "person", {public: 800.0, federal: 200.0})
    monkeypatch.setattr(acs_transfer_module, "QRF", lambda **kw: pytest.fail("fit"))
    with pytest.raises(ValueError, match="same family"):
        transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families={"person": {"a": (federal,), "b": (public,)}},
        )


def test_acs_federal_batch_rejects_custom_family_name_collision() -> None:
    public = "taxable_public_pension_income"
    donor = _with_columns(_donor_frame(), "person", {public: 800.0})
    with pytest.raises(
        ValueError, match="Duplicate ACS transfer batch name 'pensions__batch_2'"
    ):
        transfer_acs_inputs(
            _recipient_frame(),
            donor,
            target_families={
                "person": {
                    "pensions": (public,),
                    "pensions__batch_2": ("qualified_dividend_income",),
                }
            },
        )


def test_acs_contract_binds_federal_share_only_when_requested(monkeypatch) -> None:
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    identity = acs_transfer_module.acs_transfer_execution_contract_identity
    baseline = identity(targets=("qualified_dividend_income",))
    assert baseline["structural_target_policies"][federal]["enabled"] is False
    requested = identity(targets=(public,))
    assert requested == identity(targets=(public, federal))
    assert requested == identity(targets=(federal,))
    assert identity()["structural_target_policies"][federal]["enabled"] is False
    assert requested["sha256"] != baseline["sha256"]
    policy = dict(requested["structural_target_policies"][federal])
    assert len(policy.pop("sha256")) == 64
    assert policy == {
        "enabled": True,
        "target": federal,
        "parent": public,
        "encoding": "federal_dollars_divided_by_public_dollars",
        "donor_filter": "observed_pair_with_positive_public_dollars",
        "zero_public_recipient": "zero_without_draw",
        "positive_public_recipient": "drawn_share_times_resolved_public_dollars",
        "invalid_pairs": "refuse",
    }
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(_MeanQRF, "calls", [])
    donor = _with_columns(_donor_frame(), "person", {public: 800.0, federal: 200.0})
    result = transfer_acs_inputs(
        _recipient_frame(),
        donor,
        target_families={"person": {"pensions": (public,)}},
        execution_contract=requested,
    )
    np.testing.assert_array_equal(result.frame.person[federal], np.full(6, 200.0))


def test_acs_federal_share_refuses_out_of_bounds_recipient(monkeypatch) -> None:
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    donor = _with_columns(_donor_frame(), "person", {public: 800.0, federal: 200.0})
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(_MeanQRF, "calls", [])
    for other in (0.0, np.nan):
        recipient = _with_columns(
            _recipient_frame(),
            "person",
            {public: [0.0, 800, 800, 800, 800, 800], federal: [1.0] + [other] * 5},
        )
        with pytest.raises(ValueError, match="taxable_federal_pension_income"):
            transfer_acs_inputs(
                recipient,
                donor,
                target_families={"person": {"pensions": (public, federal)}},
            )


@pytest.mark.parametrize(
    ("feature", "column"),
    [
        ("__acs_transfer_social_security_income", "social_security_survivors"),
        ("__acs_transfer_retirement_income", "taxable_ira_distributions"),
        ("__acs_transfer_interest_dividend_rental_income", "RNT_VAL"),
    ],
)
def test_expected_combined_predictor_requires_each_column(feature, column):
    donor, recipient = _conditioning_frames()
    donor = donor.replace_tables(person=donor.person.drop(columns=column))
    plan = {"person": {"tax_detail": ("qualified_dividend_income",)}}
    with pytest.raises(ValueError, match=f"{feature}.*{column}"):
        transfer_acs_inputs(
            recipient,
            donor,
            target_families=plan,
            expected_combined_predictors=(feature,),
        )
    with pytest.raises(ValueError, match=f"{feature}.*{column}"):
        acs_transfer_donor_requirements(
            donor, plan, expected_combined_predictors=(feature,)
        )
    assert column not in acs_transfer_donor_requirements(donor, plan)["person"]


def test_expected_combined_predictors_preserve_patterns_with_blanks(monkeypatch):
    donor, recipient = _conditioning_frames()
    assert donor.person["estate_income"].isna().any()
    monkeypatch.setattr(acs_transfer_module, "QRF", _MeanQRF)
    monkeypatch.setattr(_MeanQRF, "calls", [])
    plan = {"person": {"tax_detail": ("qualified_dividend_income",)}}
    original = transfer_acs_inputs(recipient, donor, target_families=plan)
    checked = transfer_acs_inputs(
        recipient,
        donor,
        target_families=plan,
        expected_combined_predictors=acs_transfer_module.ACS_PRODUCTION_COMBINED_PREDICTORS,
    )
    assert checked.imputed_inputs == original.imputed_inputs
    pd.testing.assert_frame_equal(checked.frame.person, original.frame.person)


def test_pool_production_calls_require_combined_predictors():
    assert set(acs_transfer_module.ACS_PRODUCTION_COMBINED_PREDICTORS) == {
        "__acs_transfer_social_security_income",
        "__acs_transfer_retirement_income",
        "__acs_transfer_interest_dividend_rental_income",
    }
    root = Path(__file__).resolve().parents[5]
    stacked = Path(acs_transfer_module.__file__).with_name("stacked_spine.py")
    early = "ACS_EARLY_GAP_FILL_COMBINED_PREDICTORS if production else ()"
    late = "ACS_PRODUCTION_COMBINED_PREDICTORS if production else ()"
    for path, expected in (
        (stacked, [early, late]),
        (
            root / "tools/build_us_multispine_pool.py",
            ["ACS_PRODUCTION_COMBINED_PREDICTORS"],
        ),
    ):
        calls = [
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "transfer_acs_inputs"
        ]
        found = [
            {kw.arg: ast.unparse(kw.value) for kw in call.keywords}.get(
                "expected_combined_predictors"
            )
            for call in sorted(calls, key=lambda call: call.lineno)
        ]
        assert found == expected


def test_the_early_gap_fill_asks_for_nothing_the_tax_file_step_makes():
    """Its donor is the survey half before that step, so a predictor with a
    part from the step would stop every stacked pool build."""
    from microcosm.build.us_runtime.stacked_spine import (
        CANONICAL_STACKED_GAP_FILL_SURFACE,
        CANONICAL_STACKED_POST_PUF_PUF_PRODUCER_SURFACE,
    )

    made_later = {
        target
        for families in CANONICAL_STACKED_POST_PUF_PUF_PRODUCER_SURFACE.values()
        for targets in families.values()
        for target in targets
    }
    parts = acs_transfer_module._DONOR_COMBINED_COMPONENTS
    later = {feature: made_later.intersection(parts[feature]) for feature in parts}
    assert later == {
        "__acs_transfer_social_security_income": set(),
        "__acs_transfer_retirement_income": set(),
        "__acs_transfer_interest_dividend_rental_income": {
            "tax_exempt_interest_income",
            "estate_income",
        },
    }
    assert set(acs_transfer_module.ACS_EARLY_GAP_FILL_COMBINED_PREDICTORS) == {
        feature for feature, targets in later.items() if not targets
    }
    early_person_targets = set().union(
        *CANONICAL_STACKED_GAP_FILL_SURFACE["person"].values()
    )
    for feature in acs_transfer_module.ACS_EARLY_GAP_FILL_COMBINED_PREDICTORS:
        assert set(parts[feature]) <= early_person_targets


def test_complete_predictors_preserve_draws_and_bank_identity(tmp_path, monkeypatch):
    _lock_bank_fixture_threads(monkeypatch)
    donor, recipient = _conditioning_frames()
    options = dict(
        target_families={"person": {"tax_detail": ("qualified_dividend_income",)}},
        seed=37,
        n_estimators=5,
    )
    expected = acs_transfer_module.ACS_PRODUCTION_COMBINED_PREDICTORS
    original = transfer_acs_inputs(
        recipient, donor, target_bank=_bank_store(tmp_path), **options
    )
    for root in (tmp_path / "fresh", tmp_path):
        bank = _bank_store(root)
        checked = transfer_acs_inputs(
            recipient,
            donor,
            expected_combined_predictors=expected,
            target_bank=bank,
            **options,
        )
        _assert_transfer_results_exact(checked, original)
        status = "resumed" if root == tmp_path else "missing"
        assert bank.receipt()["targets"]["0"]["load_status"] == status


def test_production_transfers_declare_combined_predictors():
    runtime = Path(acs_transfer_module.__file__).resolve().parent
    root = runtime.parents[5]
    # Match each exception once by module and plan, so a second call even
    # in the same module needs its own declaration.
    exceptions = {
        # The tax-scale split owns its aligned analogs and companion plan.
        ("acs_local_tax_scale_predictors.py", "tax_plan"),
        ("acs_local_tax_scale_predictors.py", "other_plan"),
        # The separate SNAP redraw extends the donor with receipt evidence.
        ("acs_local_snap_asset_predictors.py", "acs_local_snap_asset_plan(plan)"),
        # The subsequent weeks pass has its own qualified ASEC donor contract.
        ("acs_local_weeks_deferrals.py", "plan"),
    }
    missing = []
    for tree in (*root.glob("packages/*/src"), root / "tools"):
        for path in tree.rglob("*.py"):
            source = path.read_text()
            if "transfer_acs_inputs" not in source:
                continue
            module = ast.parse(source)
            names = {"transfer_acs_inputs"}
            names.update(
                node.asname
                for node in ast.walk(module)
                if isinstance(node, ast.alias)
                and node.name == "transfer_acs_inputs"
                and node.asname
            )
            for call in ast.walk(module):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                if not (
                    isinstance(func, ast.Name)
                    and func.id in names
                    or isinstance(func, ast.Attribute)
                    and func.attr in names
                ):
                    continue
                kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
                key = (path.name, kwargs.get("target_families"))
                if path.parent == runtime and key in exceptions:
                    exceptions.remove(key)
                elif kwargs.get("expected_combined_predictors") in (
                    None,
                    "()",
                    "[]",
                    "None",
                ):
                    missing.append(f"{path.relative_to(root)}:{call.lineno}")
    assert not missing
    assert not exceptions


@pytest.mark.parametrize(
    "column",
    [
        "RNT_VAL",
        "taxable_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
    ],
)
def test_gap_fill_preflights_only_survey_investment_parts(monkeypatch, column):
    from microcosm.build.us_runtime import stacked_spine

    donor, _ = _conditioning_frames()
    survey = donor.replace_tables(
        person=donor.person.drop(
            columns=["tax_exempt_interest_income", "estate_income"]
        )
    )
    started = []

    def evaluate(frame, **kwargs):
        started.append(frame)

    monkeypatch.setattr(stacked_spine, "_gap_fill_stacked_spine_evaluate", evaluate)
    with pytest.raises(ValueError, match=f"before gap fill.*{column}"):
        stacked_spine.gap_fill_stacked_spine(_drop_column(survey, "person", column))
    assert not started
    stacked_spine.gap_fill_stacked_spine(survey)
    assert started == [survey]
