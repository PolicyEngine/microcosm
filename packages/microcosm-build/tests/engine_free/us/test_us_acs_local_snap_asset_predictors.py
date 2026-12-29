"""microcosm#1712, Part A: household SNAP receipt in the ACS asset draws.

Synthetic populations only. The mechanism tests run the real shared transfer
on them: they prove the mechanism, not a measure of any ACS file.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from functools import cache

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.acs_local_snap_asset_predictors as snap_assets
from microcosm.build.us_runtime.acs_local_snap_asset_predictors import (
    ACS_LOCAL_SNAP_ASSET_DESIGN,
    ACS_LOCAL_SNAP_ASSET_FAMILY,
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_GATE_NAME,
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE,
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY,
    ACS_LOCAL_SNAP_ASSET_PREDICTORS_METHOD,
    ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS,
    ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD,
    ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY,
    ACS_LOCAL_SNAP_ASSET_TARGETS,
    ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS,
    ACS_LOCAL_SNAP_RECEIPT_COLUMN,
    ACS_LOCAL_SNAP_RECEIPT_FEATURE,
    acs_household_snap_receipt,
    acs_local_snap_asset_plan,
    acs_local_snap_asset_predictor_extensions,
    acs_local_snap_asset_predictor_signal_gate,
    acs_local_snap_asset_targets,
    donor_household_snap_receipt,
    require_acs_snap_asset_donor,
    transfer_acs_snap_asset_draws,
)
from microcosm.build.us_runtime.acs_multispine import _json_ready_mapping
from microcosm.build.us_runtime.acs_transfer import (
    ACS_TRANSFER_SURVEY_COMPONENT_INPUTS,
    AcsTransferResult,
    acs_transfer_execution_contract_identity,
    declared_acs_transfer_target_families,
    transfer_acs_inputs,
)
from microcosm.build.us_runtime.support_provenance import (
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    support_channel_column,
    support_clone_index_column,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

_CONTRACT = acs_transfer_execution_contract_identity()
_COMPONENTS: Mapping[str, list[str]] = _CONTRACT["donor_combined_components"]
_RETIREMENT = "__acs_transfer_retirement_income"
_INVESTMENT = "__acs_transfer_interest_dividend_rental_income"
_DRAWN = {
    "acs_retirement_income": _RETIREMENT,
    "acs_interest_dividend_rental_income": _INVESTMENT,
}
_GROUP_ENTITIES = ("tax_unit", "family", "marital_unit")
_ASSETS = ACS_LOCAL_SNAP_ASSET_TARGETS
#: The shared family with the three assets and two other targets, in batches
#: of three (as R1's eleven targets fit in batches of eight).
_PLAN = {
    "person": {
        ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY: (
            "bank_account_assets",
            "bond_assets",
            "hours_worked_last_week",
            "stock_assets",
            "unemployment_compensation",
        ),
        "puf_tax_itemization": ("taxable_interest_income",),
    }
}
_OTHERS = ("hours_worked_last_week", "unemployment_compensation")
_OPTIONS = {"seed": 17, "n_estimators": 10, "max_targets_per_fit": 3}


def _population(*, households: int, seed: int, acs: bool) -> Frame:
    """Households of one to four: a head, a spouse and dependents. Donor
    households of two or more hold a second SPM unit (the last member) a
    fifth of the time.

    SNAP receipt follows low earnings on both sides. On donor rows a SNAP
    household holds few liquid assets; on ACS rows the assets are not
    observed. ACS rows carry FS and TYPEHUGQ (one household in twenty is
    group quarters, one of which carries an FS code anyway), the answers
    (blank under 15), SERIALNO and SPORDER.
    """

    rng = np.random.default_rng(seed)
    state = rng.choice((8, 4, 36), size=households)
    members: list[tuple[int, int, float, str]] = []
    for household in range(1, households + 1):
        head_age = float(rng.integers(18, 90))
        for member in range(int(rng.integers(1, 5))):
            if member == 0:
                age, role = head_age, "HEAD"
            elif member == 1:
                age = float(np.clip(head_age + rng.integers(-5, 6), 18, 95))
                role = "SPOUSE"
            else:
                age, role = float(rng.integers(0, 22)), "DEPENDENT"
            members.append((household, member, age, role))
    household_of = np.asarray([row[0] for row in members], dtype=np.int64)
    member_of = np.asarray([row[1] for row in members], dtype=np.int64)
    age = np.asarray([row[2] for row in members])
    count = len(members)
    adult = age >= 15
    sizes = np.bincount(household_of, minlength=households + 1)[1:]
    low = rng.random(households) < 0.25
    earnings = np.where(
        adult & (age < 65),
        np.where(low[household_of - 1], 8_000.0, 70_000.0)
        * rng.uniform(0.5, 1.5, count),
        0.0,
    )
    receipt_household = low & (rng.random(households) < 0.6)
    split = (sizes >= 2) & (rng.random(households) < 0.2) & (not acs)
    last = member_of == (sizes[household_of - 1] - 1)
    second = split[household_of - 1] & last
    spm_of = household_of * 10 + second.astype(np.int64)
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, count + 1, dtype=np.int64),
            "person_household_id": household_of,
            "person_spm_unit_id": spm_of,
            **{f"person_{entity}_id": household_of for entity in _GROUP_ENTITIES},
            "age": age,
            "is_female": member_of == 1,
            "tax_unit_role_input": [row[3] for row in members],
            "employment_income_before_lsr": earnings,
            "self_employment_income_before_lsr": np.zeros(count),
        }
    )
    ids = np.arange(1, households + 1, dtype=np.int64)
    household = pd.DataFrame({"household_id": ids, "state_fips": state})
    spm_ids = np.unique(spm_of)
    spm = pd.DataFrame({"spm_unit_id": spm_ids})
    if acs:
        kinds = np.where(rng.random(households) < 0.05, 3, 1)
        fs = np.where(receipt_household, 1.0, 2.0)
        fs = np.where(kinds == 1, fs, np.nan)
        group_quarters = np.flatnonzero(kinds != 1)
        fs[group_quarters[0]] = 1.0  # a group-quarters record with a code
        household["TYPEHUGQ"] = kinds
        household["FS"] = fs
        household["SERIALNO"] = [f"2024HU{code:07d}" for code in ids]
        person["SPORDER"] = member_of + 1
        person["acs_interest_dividend_rental_income"] = np.where(
            adult, np.where(rng.random(count) < 0.2, 500.0, 0.0), np.nan
        )
        person["acs_retirement_income"] = np.where(
            adult, np.where(age >= 65, 12_000.0, 0.0), np.nan
        )
        person["acs_social_security_income"] = np.where(adult, 0.0, np.nan)
    else:
        unit_household = spm_ids // 10
        unit_second = spm_ids % 10 == 1
        # A second unit never receives SNAP; the first carries the household's.
        spm["receives_snap"] = receipt_household[unit_household - 1] & ~unit_second
        receives = receipt_household[household_of - 1]
        positive = rng.random(count) < np.where(receives, 0.15, 0.85)
        scale = np.where(receives, 300.0, 20_000.0)
        for column in _ASSETS:
            person[column] = np.where(
                adult & positive,
                np.round(scale * rng.lognormal(0.0, 0.8, count)),
                0.0,
            )
        person["hours_worked_last_week"] = np.where(earnings > 0, 40.0, 0.0)
        person["unemployment_compensation"] = np.where(
            adult & (rng.random(count) < 0.05), 3_000.0, 0.0
        )
        for components in _COMPONENTS.values():
            for component in components:
                person[component] = 0.0
        person["taxable_interest_income"] = np.where(
            adult & (rng.random(count) < 0.3), 400.0, 0.0
        )
        person["taxable_private_pension_income"] = np.where(age >= 65, 15_000.0, 0.0)
    tables = {"person": person, "household": household, "spm_unit": spm}
    for entity in _GROUP_ENTITIES:
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    weights = rng.uniform(50.0, 150.0, households)
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                weights, WeightKind.DESIGN if acs else WeightKind.CALIBRATED
            )
        },
        pd.Series(
            "acs_2024_1yr" if acs else "asec_puf", index=person.index, dtype=object
        ),
    )


def _with_tables(frame: Frame, **tables: pd.DataFrame) -> Frame:
    rebuilt = {entity: frame.table(entity) for entity in frame.entities}
    rebuilt.update(tables)
    return Frame(
        rebuilt,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )


def _tagged(donor: Frame) -> Frame:
    """The first half of the households as native records and the rest as
    PUF tax-detail clones (historical role metadata, no assembly IDs)."""

    households = donor.table("household")["household_id"].to_numpy()
    clones = households[len(households) // 2 :]
    tables = {}
    for entity in donor.entities:
        table = donor.table(entity).copy()
        if entity == "person":
            key = table["person_household_id"]
        elif entity == "spm_unit":
            key = table["spm_unit_id"] // 10
        else:
            key = table[f"{entity}_id"]
        clone = key.isin(clones).to_numpy()
        table[support_channel_column(entity)] = np.where(
            clone, PUF_TAX_DETAIL_SUPPORT_CHANNEL, "asec"
        )
        table[support_clone_index_column(entity)] = clone.astype(np.int64)
        tables[entity] = table
    return _with_tables(donor, **tables)


@cache
def _acs() -> Frame:
    return _population(households=600, seed=21, acs=True)


@cache
def _donor() -> Frame:
    return _population(households=900, seed=22, acs=False)


@cache
def _shared() -> AcsTransferResult:
    return transfer_acs_inputs(_acs(), _donor(), target_families=_PLAN, **_OPTIONS)


@cache
def _redrawn() -> snap_assets.AcsLocalSnapAssetTransferResult:
    return transfer_acs_snap_asset_draws(
        _shared(), _donor(), target_families=_PLAN, **_OPTIONS
    )


def _drawn_components(feature: str) -> list[str]:
    """The ACS rows' columns behind a donor predictor. They hold the drawn
    ``rental_income`` and not the raw ``RNT_VAL``."""

    return [
        ACS_TRANSFER_SURVEY_COMPONENT_INPUTS.get(component, component)
        for component in _COMPONENTS[feature]
    ]


@cache
def _with_drawn_components() -> AcsTransferResult:
    """The shared result with every D2 component on the ACS rows, as R1's
    shared plan draws them (synthetic values where this plan draws none)."""

    shared = _shared()
    person = shared.frame.table("person")
    rng = np.random.default_rng(5)
    columns = {
        component: np.round(rng.uniform(0.0, 2_000.0, len(person)))
        for feature in (_RETIREMENT, _INVESTMENT)
        for component in _drawn_components(feature)
        if component not in person
    }
    return dataclasses.replace(
        shared, frame=shared.frame.replace_tables(person=person.assign(**columns))
    )


def _over_threshold(frame: Frame) -> tuple[float, float]:
    """FS = 1 and FS = 2 housing units over the threshold, weighted."""

    person = frame.table("person")
    held = (
        person.loc[:, list(_ASSETS)]
        .sum(axis=1)
        .groupby(person["person_household_id"])
        .sum()
    )
    household = frame.table("household")
    weight = pd.Series(frame.weights_for("household").values, index=household.index)
    liquid = household["household_id"].map(held)
    shares = []
    for code in (1, 2):
        rows = (household["TYPEHUGQ"] == 1) & (household["FS"] == code)
        over = rows & (liquid > ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD)
        shares.append(float(weight[over].sum() / weight[rows].sum()))
    return shares[0], shares[1]


def _stop_after_set_up(monkeypatch) -> dict[str, object]:
    """Replace the asset call's transfer by one that records what it is given
    and stops."""

    captured: dict[str, object] = {}

    def fake_transfer(recipient, donor, **kwargs):
        captured["person"] = recipient.table("person")
        captured["donor_person"] = donor.table("person")
        captured.update(kwargs)
        raise RuntimeError("stop after the set-up")

    monkeypatch.setattr(snap_assets, "transfer_acs_inputs", fake_transfer)
    return captured


def test_each_reviewed_choice_lives_in_one_constant() -> None:
    # D1 (the plan's default): the three assets only, in a call of their
    # own, every other target keeping its draws. D2 (default): off.
    assert ACS_LOCAL_SNAP_ASSET_PREDICTORS_ISSUE == "microcosm#1712"
    assert ACS_LOCAL_SNAP_ASSET_PREDICTORS_KEY == "acs_local_snap_asset_predictors"
    assert ACS_LOCAL_SNAP_ASSET_DESIGN.startswith("redraw: ")
    assert ACS_LOCAL_SNAP_ASSET_READS_TAX_DRAWS is False
    assert ACS_LOCAL_SNAP_ASSET_REVIEW_THRESHOLD == 3_000.0
    assert ACS_LOCAL_SNAP_ASSET_TARGETS == (
        "bank_account_assets",
        "bond_assets",
        "stock_assets",
    )
    # The asset call's family is no family or batch of the shared plan, so
    # its seed is its own.
    declared = declared_acs_transfer_target_families()
    names = {family for families in declared.values() for family in families}
    assert ACS_LOCAL_SNAP_ASSET_FAMILY not in names
    assert not ACS_LOCAL_SNAP_ASSET_FAMILY.startswith(
        ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY
    )
    assert ACS_LOCAL_SNAP_RECEIPT_FEATURE.startswith("__acs_transfer_")


def test_the_asset_call_takes_the_shared_familys_assets_in_its_order() -> None:
    declared = declared_acs_transfer_target_families()
    assert acs_local_snap_asset_targets(declared) == _ASSETS
    assert declared["person"][ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY] == (
        "bank_account_assets",
        "bond_assets",
        "health_insurance_premiums_without_medicare_part_b",
        "hours_worked_last_week",
        "other_medical_expenses",
        "over_the_counter_health_expenses",
        "stock_assets",
        "tax_exempt_private_pension_income",
        "tax_exempt_public_pension_income",
        "unemployment_compensation",
        "veterans_benefits",
    )
    assert acs_local_snap_asset_plan(_PLAN) == {
        "person": {ACS_LOCAL_SNAP_ASSET_FAMILY: _ASSETS}
    }
    without = {"person": {ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY: ("bank_account_assets",)}}
    with pytest.raises(ValueError, match=r"does not draw \['bond_assets', 'stock_"):
        acs_local_snap_asset_targets(without)
    elsewhere = {
        "person": {
            ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY: _ASSETS,
            "other": ("stock_assets",),
        }
    }
    with pytest.raises(ValueError, match=r"liquid asset in \['person.other'\]"):
        acs_local_snap_asset_targets(elsewhere)


def test_the_extension_follows_the_shared_predictors_in_its_call_alone() -> None:
    (receipt,) = acs_local_snap_asset_predictor_extensions()
    assert receipt.identity() == {
        "feature": ACS_LOCAL_SNAP_RECEIPT_FEATURE,
        "donor_components": [ACS_LOCAL_SNAP_RECEIPT_COLUMN],
        "recipient_source": ACS_LOCAL_SNAP_RECEIPT_COLUMN,
        "families": [ACS_LOCAL_SNAP_ASSET_FAMILY],
        "replaces": None,
    }
    # A call without it keeps its contract; the asset call binds it.
    targets = list(_ASSETS)
    plain = acs_transfer_execution_contract_identity(targets=targets)
    bound = acs_transfer_execution_contract_identity(
        targets=targets, person_predictor_extensions=(receipt,)
    )
    assert "person_predictor_extensions" not in plain
    assert (
        plain["sha256"]
        == acs_transfer_execution_contract_identity(
            targets=targets, person_predictor_extensions=()
        )["sha256"]
    )
    assert bound["person_predictor_extensions"] == [receipt.identity()]
    assert bound["sha256"] != plain["sha256"]
    # D2's stand-ins replace the shared retirement and investment predictors
    # with the same donor components.
    _, retirement, investment = acs_local_snap_asset_predictor_extensions(
        reads_tax_draws=True
    )
    for stand_in, shared in ((retirement, _RETIREMENT), (investment, _INVESTMENT)):
        assert stand_in.replaces == shared
        assert list(stand_in.donor_components) == list(_COMPONENTS[shared])
        assert stand_in.families == (ACS_LOCAL_SNAP_ASSET_FAMILY,)
        assert stand_in.recipient_source in ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS


def _donor_frame(units: dict[int, list[object]]) -> Frame:
    """One household per key, one SPM unit per listed receipt, a person each."""

    rows = [
        (household, position, value)
        for household, values in units.items()
        for position, value in enumerate(values)
    ]
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(rows) + 1, dtype=np.int64),
            "person_household_id": [row[0] for row in rows],
            "person_spm_unit_id": [row[0] * 10 + row[1] for row in rows],
            **{
                f"person_{entity}_id": [row[0] for row in rows]
                for entity in _GROUP_ENTITIES
            },
        }
    )
    spm = pd.DataFrame(
        {
            "spm_unit_id": [row[0] * 10 + row[1] for row in rows],
            "receives_snap": pd.Series([row[2] for row in rows], dtype=object),
        }
    )
    ids = np.asarray(sorted(units), dtype=np.int64)
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": ids}),
        "spm_unit": spm,
        **{entity: pd.DataFrame({f"{entity}_id": ids}) for entity in _GROUP_ENTITIES},
    }
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(len(ids)), WeightKind.CALIBRATED)},
    )


def test_donor_receipt_is_a_household_fact_over_its_spm_units() -> None:
    # A unit true makes the whole household 1; every unit false is 0; none
    # true and one unknown is blank, so the row leaves the fit.
    donor = _donor_frame(
        {
            1: [True, False],
            2: [False, False],
            3: [False, None],
            4: [None, True],
            5: [False],
        }
    )
    expected = [1.0, 1.0, 0.0, 0.0, np.nan, np.nan, 1.0, 1.0, 0.0]
    np.testing.assert_array_equal(donor_household_snap_receipt(donor), expected)
    # 0/1 codes read as flags; anything else is refused.
    numeric = _with_tables(
        donor,
        spm_unit=donor.table("spm_unit").assign(
            receives_snap=[1.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan, 1.0, 0.0]
        ),
    )
    np.testing.assert_array_equal(donor_household_snap_receipt(numeric), expected)
    for bad, match in (
        ([2.0] + [0.0] * 8, "codes other than 0 and 1"),
        (["yes"] * 9, "Boolean flag"),
    ):
        frame = _with_tables(
            donor, spm_unit=donor.table("spm_unit").assign(receives_snap=bad)
        )
        with pytest.raises(ValueError, match=match):
            donor_household_snap_receipt(frame)
    for constant in ([False] * 9, [True] * 9, [True] + [None] * 8):
        frame = _with_tables(
            donor,
            spm_unit=donor.table("spm_unit").assign(
                receives_snap=pd.Series(constant, dtype=object)
            ),
        )
        with pytest.raises(ValueError, match="carries no signal"):
            require_acs_snap_asset_donor(frame)
    absent = _with_tables(
        donor, spm_unit=donor.table("spm_unit").drop(columns="receives_snap")
    )
    with pytest.raises(ValueError, match="carry no 'receives_snap'"):
        require_acs_snap_asset_donor(absent)


def test_acs_receipt_reads_fs_on_housing_units_and_zero_in_group_quarters() -> None:
    acs = _acs()
    values = acs_household_snap_receipt(acs)
    household = acs.table("household").set_index("household_id")
    person = acs.table("person")
    kinds = person["person_household_id"].map(household["TYPEHUGQ"]).to_numpy()
    fs = person["person_household_id"].map(household["FS"]).to_numpy()
    np.testing.assert_array_equal(values, ((kinds == 1) & (fs == 1)).astype(float))
    # The group-quarters record with an FS code is read as 0.
    coded = (kinds != 1) & ~np.isnan(fs)
    assert coded.any() and (values[coded] == 0.0).all()
    blank = acs.table("household").copy()
    blank.loc[blank["TYPEHUGQ"].eq(1).idxmax(), "FS"] = np.nan
    with pytest.raises(ValueError, match="a blank is refused, not read as no"):
        acs_household_snap_receipt(_with_tables(acs, household=blank))
    unknown = acs.table("household").assign(TYPEHUGQ=0)
    with pytest.raises(ValueError, match="have no TYPEHUGQ 1/2/3"):
        acs_household_snap_receipt(_with_tables(acs, household=unknown))


def test_mechanism_the_asset_call_reads_receipt_and_moves_only_the_assets() -> None:
    """The plan's mechanism test: on a donor whose SNAP households hold few
    liquid assets, the shared transfer gives FS = 1 households the assets of
    households like them; the asset call brings them down, and every other
    target and table is as the shared transfer left it."""

    shared, result = _shared(), _redrawn()
    frame = result.transfer.frame
    before = shared.frame.table("person")
    after = frame.table("person")
    assert set(after.columns) == set(before.columns)
    for column in before.columns:
        if column not in _ASSETS:
            pd.testing.assert_series_equal(after[column], before[column])
    for entity in frame.entities:
        if entity != "person":
            pd.testing.assert_frame_equal(
                frame.table(entity), shared.frame.table(entity)
            )
    changed = [column for column in _ASSETS if not after[column].equals(before[column])]
    assert changed == list(_ASSETS)
    assert not after.loc[:, list(_ASSETS)].isna().any().any()

    snap_before, other_before = _over_threshold(shared.frame)
    snap_after, other_after = _over_threshold(frame)
    assert snap_after < 0.5 * snap_before
    assert other_after > 0.5 * other_before
    shares = result.receipt["liquid_assets"]
    assert shares["shared_draws"]["fs_yes"]["weighted_share_over_threshold"] == (
        pytest.approx(snap_before)
    )
    assert shares["asset_call_draws"]["fs_yes"]["weighted_share_over_threshold"] == (
        pytest.approx(snap_after)
    )
    assert shares["asset_call_draws"]["fs_no"]["weighted_share_over_threshold"] == (
        pytest.approx(other_after)
    )

    # The asset call's records replace the shared call's for the three.
    records = {item.column: item for item in result.transfer.imputed_inputs}
    assert len(records) == len(result.transfer.imputed_inputs)
    for column in _ASSETS:
        assert records[column].family == ACS_LOCAL_SNAP_ASSET_FAMILY
        assert ACS_LOCAL_SNAP_RECEIPT_FEATURE in records[column].predictors
    shared_records = {item.column: item for item in shared.imputed_inputs}
    for column in (*_OTHERS, "taxable_interest_income"):
        assert records[column] == shared_records[column]
        assert ACS_LOCAL_SNAP_RECEIPT_FEATURE not in records[column].predictors
    assert result.transfer.fit_records[: len(shared.fit_records)] == shared.fit_records
    assert len(result.transfer.fit_records) > len(shared.fit_records)
    assert result.transfer.resolved_donor_channel == shared.resolved_donor_channel
    assert result.transfer.deferred_inputs == shared.deferred_inputs
    assert not set(ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS) & set(after.columns)
    assert ACS_LOCAL_SNAP_RECEIPT_COLUMN not in _donor().table("person")


def test_mechanism_the_asset_call_draws_as_one_call_of_its_own() -> None:
    """The three assets come out as a call of their own would draw them: its
    own family and seed, the shared predictors and the receipt predictor."""

    shared, result = _shared(), _redrawn()
    person = shared.frame.table("person").drop(columns=list(_ASSETS))
    recipient = shared.frame.replace_tables(
        person=person.assign(
            **{ACS_LOCAL_SNAP_RECEIPT_COLUMN: acs_household_snap_receipt(_acs())}
        )
    )
    donor = _donor().with_columns(
        "person",
        **{ACS_LOCAL_SNAP_RECEIPT_COLUMN: donor_household_snap_receipt(_donor())},
    )
    alone = transfer_acs_inputs(
        recipient,
        donor,
        target_families=acs_local_snap_asset_plan(_PLAN),
        person_predictor_extensions=acs_local_snap_asset_predictor_extensions(),
        **_OPTIONS,
    )
    alone_records = {item.column: item for item in alone.imputed_inputs}
    drawn = result.receipt["drawn_again"]
    for column in _ASSETS:
        pd.testing.assert_series_equal(
            result.transfer.frame.table("person")[column],
            alone.frame.table("person")[column],
        )
        assert drawn[column]["seed"] == alone_records[column].seed
    assert result.receipt["fits"] == len(alone.fit_records)
    # The shared family's batches drew the three with other seeds.
    assert {column: drawn[column]["shared_family"] for column in _ASSETS} == {
        "bank_account_assets": f"{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY}__batch_1",
        "bond_assets": f"{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY}__batch_1",
        "stock_assets": f"{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY}__batch_2",
    }
    shared_seeds = {item.seed for item in shared.imputed_inputs}
    assert not {drawn[column]["seed"] for column in _ASSETS} & shared_seeds


def test_mechanism_the_asset_call_fits_on_the_shared_calls_donor_rows() -> None:
    # The shared call that drew the assets on the PUF tax-detail clones.
    donor = _tagged(_donor())
    shared = dataclasses.replace(
        _shared(),
        imputed_inputs=tuple(
            dataclasses.replace(item, donor_channel=PUF_TAX_DETAIL_SUPPORT_CHANNEL)
            for item in _shared().imputed_inputs
        ),
    )
    result = transfer_acs_snap_asset_draws(
        shared, donor, target_families=_PLAN, **_OPTIONS
    )
    receipt = result.receipt
    assert receipt["requested_donor_channel"] == "auto"
    assert receipt["resolved_donor_channel"] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    assert receipt["shared_donor_channel"] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    records = {item.column: item for item in result.transfer.imputed_inputs}
    assert {records[column].donor_channel for column in _ASSETS} == {
        PUF_TAX_DETAIL_SUPPORT_CHANNEL
    }
    # The receipt counts the fit rows (the clones), not every donor row.
    clones = donor.table("household")[support_channel_column("household")].eq(
        PUF_TAX_DETAIL_SUPPORT_CHANNEL
    )
    assert receipt["predictor"]["donor"]["households"] == int(clones.sum())


def test_the_asset_call_refuses_what_it_cannot_draw_again(monkeypatch) -> None:
    shared = _shared()
    captured = _stop_after_set_up(monkeypatch)
    partial = dataclasses.replace(
        shared,
        imputed_inputs=tuple(
            dataclasses.replace(
                item, imputed_recipient_rows=item.imputed_recipient_rows - 1
            )
            if item.column == "bond_assets"
            else item
            for item in shared.imputed_inputs
        ),
    )
    with pytest.raises(ValueError, match="'bond_assets' on .*; the SNAP asset call"):
        transfer_acs_snap_asset_draws(partial, _donor(), seed=17, target_families=_PLAN)
    missing = dataclasses.replace(
        shared,
        imputed_inputs=tuple(
            item for item in shared.imputed_inputs if item.column != "stock_assets"
        ),
    )
    with pytest.raises(ValueError, match="recorded no draw of 'stock_assets'"):
        transfer_acs_snap_asset_draws(missing, _donor(), seed=17, target_families=_PLAN)
    elsewhere = dataclasses.replace(
        shared,
        imputed_inputs=tuple(
            dataclasses.replace(item, family="other")
            if item.column == "bank_account_assets"
            else item
            for item in shared.imputed_inputs
        ),
    )
    with pytest.raises(ValueError, match="in person.other, not in person.model_"):
        transfer_acs_snap_asset_draws(
            elsewhere, _donor(), seed=17, target_families=_PLAN
        )
    with pytest.raises(ValueError, match="does not draw"):
        transfer_acs_snap_asset_draws(
            shared,
            _donor(),
            seed=17,
            target_families={"person": {"puf_tax_itemization": ("x",)}},
        )
    # The shared call fitted on every donor row (an untagged donor), and
    # the asset call would fit on the clones: refused before any fit.
    assert {item.donor_channel for item in shared.imputed_inputs} == {None}
    with pytest.raises(
        ValueError, match="'puf_tax_detail', not on the shared call's None"
    ):
        transfer_acs_snap_asset_draws(
            shared, _tagged(_donor()), target_families=_PLAN, **_OPTIONS
        )
    assert captured == {}


def test_the_asset_call_hands_the_transfer_its_frames(monkeypatch) -> None:
    captured = _stop_after_set_up(monkeypatch)
    with pytest.raises(RuntimeError, match="stop after the set-up"):
        transfer_acs_snap_asset_draws(
            _shared(), _donor(), target_families=_PLAN, **_OPTIONS
        )
    person = captured["person"]
    assert not set(_ASSETS) & set(person.columns)
    np.testing.assert_array_equal(
        person[ACS_LOCAL_SNAP_RECEIPT_COLUMN], acs_household_snap_receipt(_acs())
    )
    np.testing.assert_array_equal(
        captured["donor_person"][ACS_LOCAL_SNAP_RECEIPT_COLUMN],
        donor_household_snap_receipt(_donor()),
    )
    assert captured["target_families"] == acs_local_snap_asset_plan(_PLAN)
    assert captured["person_predictor_extensions"] == (
        acs_local_snap_asset_predictor_extensions()
    )
    assert {key: captured[key] for key in _OPTIONS} == _OPTIONS
    assert captured["donor_channel"] == "auto"


def test_d2_stand_ins_read_the_drawn_sums_blank_where_the_answer_is(
    monkeypatch,
) -> None:
    shared = _with_drawn_components()
    captured = _stop_after_set_up(monkeypatch)
    with pytest.raises(RuntimeError, match="stop after the set-up"):
        transfer_acs_snap_asset_draws(
            shared, _donor(), target_families=_PLAN, reads_tax_draws=True, **_OPTIONS
        )
    person = captured["person"]
    drawn = shared.frame.table("person")
    for source, feature in _DRAWN.items():
        expected = (
            drawn.loc[:, _drawn_components(feature)]
            .sum(axis=1)
            .where(drawn[source].notna())
        )
        np.testing.assert_allclose(
            person[f"{source}_drawn"].to_numpy(dtype=float), expected.to_numpy()
        )
        assert drawn[source].isna().any() and drawn[source].notna().any()
    features = [
        extension.feature for extension in captured["person_predictor_extensions"]
    ]
    assert features == [
        ACS_LOCAL_SNAP_RECEIPT_FEATURE,
        f"{_RETIREMENT}_drawn",
        f"{_INVESTMENT}_drawn",
    ]


def test_d2_stand_ins_refuse_a_missing_or_blank_component(monkeypatch) -> None:
    with pytest.raises(ValueError, match="needs the transferred column"):
        transfer_acs_snap_asset_draws(
            _shared(), _donor(), target_families=_PLAN, reads_tax_draws=True, **_OPTIONS
        )
    shared = _with_drawn_components()
    person = shared.frame.table("person")
    component = _COMPONENTS[_RETIREMENT][0]
    answered = person["acs_retirement_income"].notna().to_numpy()
    captured = _stop_after_set_up(monkeypatch)
    for rows, refused in ((~answered, False), (answered, True)):
        values = person[component].to_numpy(dtype=float).copy()
        values[np.flatnonzero(rows)[0]] = np.nan
        blank = dataclasses.replace(
            shared,
            frame=shared.frame.replace_tables(
                person=person.assign(**{component: values})
            ),
        )
        expected = ValueError if refused else RuntimeError
        match = "ACS row that answers it" if refused else "stop after the set-up"
        with pytest.raises(expected, match=match):
            transfer_acs_snap_asset_draws(
                blank,
                _donor(),
                target_families=_PLAN,
                reads_tax_draws=True,
                **_OPTIONS,
            )
    assert "person" in captured


def test_mechanism_d2_reads_the_drawn_sums_and_the_gate_refuses_it() -> None:
    on = transfer_acs_snap_asset_draws(
        _with_drawn_components(),
        _donor(),
        target_families=_PLAN,
        reads_tax_draws=True,
        **_OPTIONS,
    )
    off = _redrawn()
    assert on.receipt["reads_tax_draws"] is True
    records = {item.column: item for item in on.transfer.imputed_inputs}
    for column in _ASSETS:
        assert f"{_RETIREMENT}_drawn" in records[column].predictors
        assert _RETIREMENT not in records[column].predictors
    moved = [
        column
        for column in _ASSETS
        if not on.transfer.frame.table("person")[column].equals(
            off.transfer.frame.table("person")[column]
        )
    ]
    assert moved
    assert not set(ACS_LOCAL_SNAP_ASSET_TEMPORARY_COLUMNS) & set(
        on.transfer.frame.table("person").columns
    )
    gate = acs_local_snap_asset_predictor_signal_gate(
        on.transfer.frame,
        receipt=_json_ready_mapping(on.receipt),
        target_families=_PLAN,
    )
    assert not gate.passed
    assert any("reads_tax_draws" in failure for failure in gate.failures)


def test_the_receipt_is_strict_json_and_records_the_choices() -> None:
    receipt = _json_ready_mapping(_redrawn().receipt)
    json.dumps(receipt, allow_nan=False)
    assert receipt["method"] == ACS_LOCAL_SNAP_ASSET_PREDICTORS_METHOD
    assert receipt["design"] == ACS_LOCAL_SNAP_ASSET_DESIGN
    assert receipt["reads_tax_draws"] is False
    assert receipt["targets"] == list(_ASSETS)
    assert receipt["extensions"] == [
        extension.identity()
        for extension in acs_local_snap_asset_predictor_extensions()
    ]
    persons = _acs().n("person")
    assert receipt["acs_persons"] == persons
    for column in _ASSETS:
        entry = receipt["drawn_again"][column]
        assert entry["rows"] == entry["shared_rows"] == persons
        assert entry["unmodeled_rows"] == 0
        assert entry["family"] == ACS_LOCAL_SNAP_ASSET_FAMILY
        assert entry["seed"] != entry["shared_seed"]
    acs = receipt["predictor"]["acs"]
    household = _acs().table("household")
    assert acs["households"] == len(household)
    assert acs["housing_unit_households"] == int(household["TYPEHUGQ"].eq(1).sum())
    assert acs["fs_yes_households"] == int(
        (household["TYPEHUGQ"].eq(1) & household["FS"].eq(1)).sum()
    )
    assert acs["group_quarters_households_with_fs_code_ignored"] == 1
    assert 0 < acs["weighted_share_of_housing_unit_households"] < 1
    donor = receipt["predictor"]["donor"]
    assert donor["households"] == _donor().n("household")
    assert donor["households_unknown"] == 0
    assert 0 < donor["weighted_share_of_known_households"] < 1
    assert receipt["liquid_assets"]["graded"] is False


def test_the_gate_grades_structure_only() -> None:
    frame = _redrawn().transfer.frame
    receipt = _json_ready_mapping(_redrawn().receipt)
    passed = acs_local_snap_asset_predictor_signal_gate(
        frame, receipt=receipt, target_families=_PLAN
    )
    assert passed.name == ACS_LOCAL_SNAP_ASSET_PREDICTORS_GATE_NAME
    assert passed.passed, passed.failures
    # The shares are details, never graded.
    shares = json.loads(json.dumps(receipt))
    shares["liquid_assets"]["asset_call_draws"]["fs_yes"][
        "weighted_share_over_threshold"
    ] = 0.99
    assert acs_local_snap_asset_predictor_signal_gate(
        frame, receipt=shares, target_families=_PLAN
    ).passed

    def failures(change) -> tuple[str, ...]:
        broken = json.loads(json.dumps(receipt))
        change(broken)
        return acs_local_snap_asset_predictor_signal_gate(
            frame, receipt=broken, target_families=_PLAN
        ).failures

    drawn = "drawn_again"
    assert "method" in failures(lambda r: r.update(method="other"))[0]
    assert "reads_tax_draws" in failures(lambda r: r.update(reads_tax_draws=True))[0]
    assert "extensions" in failures(lambda r: r["extensions"].pop())[0]
    assert "not the plan's" in failures(lambda r: r["targets"].pop())[0]
    assert (
        "not on the shared call's"
        in (failures(lambda r: r.update(shared_donor_channel="asec"))[0])
    )
    assert (
        "is not 'liquid_assets_by_snap_receipt'"
        in (
            failures(
                lambda r: r[drawn]["bank_account_assets"].update(
                    family=f"{ACS_LOCAL_SNAP_ASSET_SHARED_FAMILY}__batch_1"
                )
            )[0]
        )
    )
    assert (
        "drawn again on 1 of"
        in (failures(lambda r: r[drawn]["bond_assets"].update(rows=1))[0])
    )
    assert (
        "left without a draw"
        in (failures(lambda r: r[drawn]["stock_assets"].update(unmodeled_rows=2))[0])
    )
    assert (
        "constant on ACS rows"
        in (failures(lambda r: r["predictor"]["acs"].update(fs_yes_households=0))[0])
    )
    donor = "donor"
    assert (
        "constant on the fit rows"
        in (
            failures(lambda r: r["predictor"][donor].update(households_with_receipt=0))[
                0
            ]
        )
    )
    left = frame.replace_tables(
        person=frame.table("person").assign(**{ACS_LOCAL_SNAP_RECEIPT_COLUMN: 0.0})
    )
    assert (
        "temporary SNAP asset column"
        in (
            acs_local_snap_asset_predictor_signal_gate(
                left, receipt=receipt, target_families=_PLAN
            ).failures[0]
        )
    )
    missing = acs_local_snap_asset_predictor_signal_gate(frame, receipt=None)
    assert not missing.passed
    assert missing.failures == ("No SNAP asset predictor receipt was recorded.",)
