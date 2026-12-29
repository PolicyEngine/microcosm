"""microcosm#2022: the ACS answers on the fit donor's scale.

Synthetic populations only. The last test runs the real shared transfer on
them: it is the mechanism test of the 10 December plan, not a measure of any
ACS file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache

import numpy as np
import pandas as pd
import pytest

import microcosm.build.us_runtime.acs_local_tax_scale_predictors as tax_scale
from microcosm.build.us_runtime.acs_local_tax_scale_predictors import (
    ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES,
    ACS_LOCAL_TAX_SCALE_COLUMNS,
    ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL,
    ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE,
    ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS,
    ACS_LOCAL_TAX_SCALE_PREDICTORS_GATE_NAME,
    ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD,
    ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE,
    ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE,
    ACS_LOCAL_TAX_SCALE_TAX_FAMILIES,
    acs_local_tax_scale_column,
    acs_local_tax_scale_predictor_extensions,
    acs_local_tax_scale_predictor_families,
    acs_local_tax_scale_predictor_signal_gate,
    acs_local_tax_scale_split_plan,
    acs_local_tax_scale_transfer_calls,
    align_acs_tax_scale_predictors,
    transfer_acs_inputs_on_tax_scale,
    without_acs_tax_scale_predictors,
)
from microcosm.build.us_runtime.acs_multispine import _json_ready_mapping
from microcosm.build.us_runtime.acs_transfer import (
    ACS_DEFERRED_GEOGRAPHY_INPUTS,
    ACS_DONOR_CHANNEL_AUTO,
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
from microcosm.frame import US_SCHEMA, EntitySchema, Frame, WeightKind, Weights

_CONTRACT = acs_transfer_execution_contract_identity()
_COMPONENTS: Mapping[str, list[str]] = _CONTRACT["donor_combined_components"]
_FEATURES = {
    source: feature
    for feature, source in _CONTRACT["recipient_combined_sources"].items()
}
_STRUCTURAL = (
    "reporters_lost",
    "sign_changes",
    "blanks_filled",
    "values_not_from_donor",
    "in_scope_without_value",
)
_BAND_STARTS = (15, 25, 45, 65, 75)
# Colorado and Arizona share the Mountain division; New York is Middle
# Atlantic and California Pacific.
_COLORADO, _ARIZONA, _NEW_YORK, _CALIFORNIA = 8, 4, 36, 6
_PLAN = {"person": {"puf_tax_itemization": ("taxable_interest_income",)}}
_GROUP_ENTITIES = ("tax_unit", "spm_unit", "family", "marital_unit")


def _population(
    *,
    households: int,
    seed: int,
    acs: bool,
    investment: float,
    retirement: float,
    negative: float | Mapping[int, float] = 0.0,
    states: tuple[int, ...] = (_COLORADO, _ARIZONA, _NEW_YORK),
    state_shares: tuple[float, ...] | None = None,
) -> Frame:
    """Households of one to three: a head, a spouse and a dependent.

    ACS rows carry the answers (blank under 15), SERIALNO and SPORDER; donor
    rows carry the components of the shared predictors.
    """

    rng = np.random.default_rng(seed)
    state = rng.choice(states, size=households, p=state_shares)
    members: list[tuple[int, int, float, str]] = []
    for household in range(1, households + 1):
        head_age = float(rng.integers(18, 90))
        for member in range(int(rng.integers(1, 4))):
            if member == 0:
                age, role = head_age, "HEAD"
            elif member == 1:
                age = float(np.clip(head_age + rng.integers(-5, 6), 18, 95))
                role = "SPOUSE"
            else:
                age, role = float(rng.integers(0, 22)), "DEPENDENT"
            members.append((household, member, age, role))
    household_of = np.asarray([row[0] for row in members], dtype=np.int64)
    age = np.asarray([row[2] for row in members])
    count = len(members)
    adult = age >= 15
    state_of = state[household_of - 1]
    negative_share = (
        np.asarray([negative.get(int(code), 0.0) for code in state_of])
        if isinstance(negative, Mapping)
        else np.full(count, float(negative))
    )
    amount = np.round(rng.lognormal(7.0, 1.5, count)) + 1.0
    sign = np.where(rng.random(count) < negative_share, -1.0, 1.0)
    invest = np.where(adult & (rng.random(count) < investment), sign * amount, 0.0)
    pension = np.where(
        adult & (rng.random(count) < retirement),
        np.round(rng.lognormal(9.0, 1.0, count)) + 1.0,
        0.0,
    )
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, count + 1, dtype=np.int64),
            "person_household_id": household_of,
            **{f"person_{entity}_id": household_of for entity in _GROUP_ENTITIES},
            "age": age,
            "is_female": np.asarray([row[1] == 1 for row in members]),
            "tax_unit_role_input": [row[3] for row in members],
            "employment_income_before_lsr": np.where(
                adult & (age < 65),
                rng.choice([0.0, 20_000.0, 60_000.0, 120_000.0, 200_000.0], count),
                0.0,
            ),
            "self_employment_income_before_lsr": np.zeros(count),
        }
    )
    ids = np.arange(1, households + 1, dtype=np.int64)
    household = pd.DataFrame({"household_id": ids, "state_fips": state})
    if acs:
        person["SPORDER"] = [row[1] + 1 for row in members]
        person[ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE] = np.where(adult, invest, np.nan)
        person[ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE] = np.where(adult, pension, np.nan)
        person[ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE] = np.where(
            adult, 0.0, np.nan
        )
        household["SERIALNO"] = [f"2024HU{code:07d}" for code in ids]
    else:
        for feature in _COMPONENTS.values():
            for component in feature:
                person[component] = 0.0
        person["taxable_interest_income"] = np.where(invest > 0, invest, 0.0)
        # The donor's investment predictor reads the survey report.
        person["RNT_VAL"] = np.where(invest < 0, invest, 0.0)
        person["rental_income"] = person["RNT_VAL"]
        person["taxable_private_pension_income"] = pension
    tables = {"person": person, "household": household}
    for entity in _GROUP_ENTITIES:
        tables[entity] = pd.DataFrame({f"{entity}_id": ids})
    if not acs:
        tables["tax_unit"]["first_home_mortgage_balance"] = np.where(
            rng.random(households) < 0.4, rng.uniform(10_000, 400_000, households), 0.0
        )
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


def _shuffled(frame: Frame, rng: np.random.Generator) -> Frame:
    """Persons in another row order (group tables stay sorted by id)."""

    person = frame.table("person")
    return _with_tables(frame, person=person.iloc[rng.permutation(len(person))])


def _donor_sums(donor: Frame, source: str) -> np.ndarray:
    person = donor.table("person")
    return person[list(_COMPONENTS[_FEATURES[source]])].to_numpy().sum(axis=1)


def _cells(frame: Frame) -> pd.DataFrame:
    person = frame.table("person")
    return pd.DataFrame(
        {
            "state": frame.broadcast("state_fips").to_numpy(),
            "band": np.searchsorted(_BAND_STARTS, person["age"], side="right") - 1,
            "role": person["tax_unit_role_input"].to_numpy(),
            "weight": np.asarray(frame.resolve_weights("person").values),
        },
        index=person.index,
    )


@cache
def _acs() -> Frame:
    return _population(
        households=3_000,
        seed=1,
        acs=True,
        investment=0.12,
        retirement=0.06,
        negative=0.05,
    )


@cache
def _donor() -> Frame:
    return _population(
        households=4_000,
        seed=2,
        acs=False,
        investment=0.35,
        retirement=0.30,
        negative=0.10,
    )


@cache
def _aligned() -> tax_scale.AcsLocalTaxScalePredictorsResult:
    return align_acs_tax_scale_predictors(
        _acs(), _donor(), seed=7, target_families=_PLAN
    )


#: The tax call's two families and one family of the other call.
_SPLIT_PLAN = {
    "person": {
        "puf_tax_itemization": ("taxable_interest_income",),
        "model_required_numeric": ("bank_account_assets",),
    },
    "tax_unit": {"puf_tax_itemization": ("first_home_mortgage_balance",)},
}


def _tagged(donor: Frame) -> Frame:
    """The first half of the households as native records and the rest as
    PUF tax-detail clones (historical role metadata, no assembly IDs)."""

    households = donor.table("household")["household_id"].to_numpy()
    clones = households[len(households) // 2 :]
    tables = {}
    for entity in donor.entities:
        table = donor.table(entity).copy()
        key = "person_household_id" if entity == "person" else f"{entity}_id"
        clone = table[key].isin(clones).to_numpy()
        table[support_channel_column(entity)] = np.where(
            clone, PUF_TAX_DETAIL_SUPPORT_CHANNEL, "asec"
        )
        table[support_clone_index_column(entity)] = clone.astype(np.int64)
        tables[entity] = table
    return _with_tables(donor, **tables)


@cache
def _split() -> tuple[Frame, Frame, tax_scale.AcsLocalTaxScaleTransferResult]:
    acs = _population(
        households=1_200, seed=13, acs=True, investment=0.12, retirement=0.06
    )
    donor = _population(
        households=1_500, seed=14, acs=False, investment=0.35, retirement=0.30
    )
    person = donor.table("person")
    rng = np.random.default_rng(15)
    assets = np.where(
        rng.random(len(person)) < 0.5, np.round(rng.lognormal(8.0, 1.5, len(person))), 0
    )
    donor = _tagged(
        _with_tables(donor, person=person.assign(bank_account_assets=assets))
    )
    result = transfer_acs_inputs_on_tax_scale(
        acs, donor, seed=17, target_families=_SPLIT_PLAN, n_estimators=10
    )
    return acs, donor, result


def test_each_reviewed_choice_lives_in_one_constant() -> None:
    # Decisions 1 to 4 of the plan, with María's defaults; decision 2 as she
    # ruled on 11 December (tax-only): the tax inputs alone read the aligned
    # predictors and fit on every donor row.
    assert tax_scale.ACS_LOCAL_TAX_SCALE_DESIGN.startswith("a: ")
    assert ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES == (
        ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE,
        ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE,
    )
    assert tax_scale.ACS_LOCAL_TAX_SCALE_ALIGN_SOCIAL_SECURITY is False
    assert tax_scale.ACS_LOCAL_TAX_SCALE_FAMILIES == ("puf_tax_itemization",)
    assert dict(ACS_LOCAL_TAX_SCALE_TAX_FAMILIES) == {
        "person": ("puf_tax_itemization",),
        "tax_unit": ("puf_tax_itemization",),
    }
    assert ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL is None
    assert tax_scale.ACS_LOCAL_TAX_SCALE_REVIEW_BAR == 0.10
    assert ACS_LOCAL_TAX_SCALE_COLUMNS == (
        "acs_retirement_income_tax_scale",
        "acs_interest_dividend_rental_income_tax_scale",
        "acs_social_security_income_tax_scale",
    )


def test_each_stand_in_replaces_its_shared_predictor_with_its_components() -> None:
    declared = declared_acs_transfer_target_families()
    families = ("puf_tax_itemization",)
    assert declared["person"]["puf_tax_itemization"]
    assert acs_local_tax_scale_predictor_families(declared) == families
    assert len(ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS) == 2
    for extension, source in zip(
        ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS,
        ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES,
        strict=True,
    ):
        feature = _FEATURES[source]
        assert extension.replaces == feature
        assert extension.feature == f"{feature}_tax_scale"
        assert extension.donor_components == tuple(_COMPONENTS[feature])
        assert extension.recipient_source == acs_local_tax_scale_column(source)
        assert extension.families == families
    social_security = acs_local_tax_scale_predictor_extensions(
        families, sources=(ACS_LOCAL_TAX_SCALE_SOCIAL_SECURITY_SOURCE,)
    )
    assert social_security[0].replaces == "__acs_transfer_social_security_income"


def test_the_stand_ins_bind_the_contract_only_when_passed() -> None:
    declared = declared_acs_transfer_target_families()
    targets = [
        target
        for families in declared.values()
        for names in families.values()
        for target in names
    ]
    shared = acs_transfer_execution_contract_identity(targets=targets)
    bound = acs_transfer_execution_contract_identity(
        targets=targets,
        person_predictor_extensions=ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS,
    )
    assert "person_predictor_extensions" not in shared
    assert bound["person_predictor_extensions"] == [
        extension.identity() for extension in ACS_LOCAL_TAX_SCALE_PREDICTOR_EXTENSIONS
    ]
    assert bound["sha256"] != shared["sha256"]


def test_the_families_follow_their_constant(monkeypatch) -> None:
    plan = {
        "person": {"a": ("x",), "b": ("y",), "empty": ()},
        "tax_unit": {"c": ("z",)},
    }
    # Tax-only: a plan without the tax inputs' person family is refused.
    with pytest.raises(ValueError, match=r"person families \['puf_tax_itemization'\]"):
        acs_local_tax_scale_predictor_families(plan)
    # None (the 10 December default) is every person family with a target.
    monkeypatch.setattr(tax_scale, "ACS_LOCAL_TAX_SCALE_FAMILIES", None)
    assert acs_local_tax_scale_predictor_families(plan) == ("a", "b")
    monkeypatch.setattr(tax_scale, "ACS_LOCAL_TAX_SCALE_FAMILIES", ("b",))
    assert acs_local_tax_scale_predictor_families(plan) == ("b",)
    monkeypatch.setattr(tax_scale, "ACS_LOCAL_TAX_SCALE_FAMILIES", ("c",))
    with pytest.raises(ValueError, match=r"person families \['c'\]"):
        acs_local_tax_scale_predictor_families(plan)


def test_every_reporter_keeps_their_sign_and_every_blank_stays_blank() -> None:
    result = _aligned()
    person = result.frame.table("person")
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        answer = person[source].to_numpy(dtype=np.float64)
        aligned = person[acs_local_tax_scale_column(source)].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(answer), np.isnan(aligned))
        reporters = ~np.isnan(answer) & (answer != 0)
        assert (np.sign(aligned[reporters]) == np.sign(answer[reporters])).all()
        donor = _donor_sums(_donor(), source)
        lifted = ~np.isnan(aligned) & (aligned != 0)
        assert np.isin(aligned[lifted], donor[donor != 0]).all()
        assert result.receipt["predictors"][source]["structural"] == dict.fromkeys(
            _STRUCTURAL, 0
        )
    # The answers themselves are untouched; only the temporary columns are new.
    pd.testing.assert_frame_equal(
        person.drop(columns=list(ACS_LOCAL_TAX_SCALE_COLUMNS[:2])),
        _acs().table("person"),
    )
    assert "acs_social_security_income_tax_scale" not in person


def test_reporters_keep_their_order_within_each_cell() -> None:
    person = _aligned().frame.table("person")
    cells = _cells(_aligned().frame)
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        rows = cells.assign(
            answer=person[source], aligned=person[acs_local_tax_scale_column(source)]
        )
        rows = rows[rows["answer"].notna() & (rows["answer"] != 0)]
        rows = rows.assign(side=np.sign(rows["answer"]))
        for _, cell in rows.groupby(["state", "band", "role", "side"]):
            ordered = cell.sort_values("answer", key=np.abs, kind="stable")
            assert ordered["aligned"].abs().is_monotonic_increasing


def test_promotion_brings_each_cell_to_the_donors_share() -> None:
    result = _aligned()
    person = result.frame.table("person")
    acs_cells = _cells(result.frame)
    donor_cells = _cells(_donor())
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        receipt = result.receipt["predictors"][source]
        assert receipt["cells"]["by_level"]["division"] == 0
        assert receipt["cells"]["by_level"]["nation"] == 0
        assert receipt["promoted"]["positive_rows"] > 0
        donor = donor_cells.assign(value=_donor_sums(_donor(), source))
        donor = donor[donor["band"] >= 0]
        rows = acs_cells.assign(
            answer=person[source], aligned=person[acs_local_tax_scale_column(source)]
        )
        rows = rows[rows["answer"].notna()]
        for key, cell in rows.groupby(["state", "band", "role"]):
            reference = donor[
                (donor["state"] == key[0])
                & (donor["band"] == key[1])
                & (donor["role"] == key[2])
            ]
            donor_share = _share(reference["value"] != 0, reference["weight"])
            answer_share = _share(cell["answer"] != 0, cell["weight"])
            aligned_share = _share(cell["aligned"] != 0, cell["weight"])
            if donor_share > answer_share:
                tolerance = cell["weight"].max() / cell["weight"].sum()
                assert abs(aligned_share - donor_share) <= tolerance
            else:
                assert ((cell["aligned"] != 0) == (cell["answer"] != 0)).all()


def _share(mask: pd.Series, weight: pd.Series) -> float:
    return float(weight[mask].sum() / weight.sum())


def test_nobody_is_promoted_where_the_acs_share_is_higher() -> None:
    acs = _population(
        households=800, seed=3, acs=True, investment=0.40, retirement=0.40
    )
    donor = _population(
        households=1_500, seed=4, acs=False, investment=0.05, retirement=0.05
    )
    result = align_acs_tax_scale_predictors(acs, donor, seed=7, target_families=_PLAN)
    person = result.frame.table("person")
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        answer = person[source].fillna(0.0) != 0
        aligned = person[acs_local_tax_scale_column(source)].fillna(0.0) != 0
        assert (answer == aligned).all()
        promoted = result.receipt["predictors"][source]["promoted"]
        assert promoted["positive_rows"] == promoted["negative_rows"] == 0


def test_negative_answers_and_promotions_take_the_donors_negative_amounts() -> None:
    result = _aligned()
    person = result.frame.table("person")
    source = ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE
    receipt = result.receipt["predictors"][source]
    assert receipt["promoted"]["negative_rows"] > 0
    shares = receipt["weighted_shares_15_and_over"]
    assert shares["aligned"]["negative"] == pytest.approx(
        shares["donor"]["negative"], abs=0.01
    )
    assert shares["aligned"]["nonzero"] == pytest.approx(
        shares["donor"]["nonzero"], abs=0.01
    )
    donor = _donor_sums(_donor(), source)
    aligned = person[acs_local_tax_scale_column(source)].to_numpy(dtype=np.float64)
    assert np.isin(aligned[aligned < 0], donor[donor < 0]).all()


def test_draws_are_keyed_on_the_tax_unit_and_ignore_row_order() -> None:
    acs, donor = _acs(), _donor()
    rng = np.random.default_rng(5)
    shuffled = align_acs_tax_scale_predictors(
        _shuffled(acs, rng), _shuffled(donor, rng), seed=7, target_families=_PLAN
    )
    columns = ["person_id", *ACS_LOCAL_TAX_SCALE_COLUMNS[:2]]
    expected = _aligned().frame.table("person")[columns].set_index("person_id")
    actual = shuffled.frame.table("person")[columns].set_index("person_id")
    pd.testing.assert_frame_equal(actual.loc[expected.index], expected)

    reseeded = align_acs_tax_scale_predictors(acs, donor, seed=8, target_families=_PLAN)
    column = acs_local_tax_scale_column(ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE)
    assert not reseeded.frame.table("person")[column].equals(
        _aligned().frame.table("person")[column]
    )

    # Spouses share each stream's uniform; the streams differ.
    person = acs.table("person")
    serial = tax_scale._acs_serials(acs, person)
    order = tax_scale._canonical_acs_order(serial, person)
    salts = ["s:promotion", "s:side"]
    uniforms = tax_scale._acs_unit_uniforms(serial, person, order, seed=7, salts=salts)
    units = person["person_tax_unit_id"].to_numpy()[order]
    for salt in salts:
        per_unit = pd.Series(uniforms[salt]).groupby(units).nunique()
        assert (per_unit == 1).all()
    assert not np.array_equal(uniforms[salts[0]], uniforms[salts[1]])
    assert _aligned().receipt["promotion"]["draw_key"] == (
        "acs_2024_1yr:SERIALNO:<lowest SPORDER of the tax unit>"
    )


def test_spouses_share_the_draw_so_couples_are_promoted_together() -> None:
    """Head and spouse sit in different cells, with their own propensities,
    and share the tax unit's draw: where the head is promoted the spouse
    nearly always is, and nearly never otherwise."""

    person = _aligned().frame.table("person")
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        rows = pd.DataFrame(
            {
                "unit": person["person_tax_unit_id"],
                "role": person["tax_unit_role_input"],
                "zero": person[source] == 0,
                "promoted": (person[source] == 0)
                & (person[acs_local_tax_scale_column(source)] != 0),
            }
        )
        heads = rows[(rows["role"] == "HEAD") & rows["zero"]].set_index("unit")
        spouses = rows[(rows["role"] == "SPOUSE") & rows["zero"]].set_index("unit")
        couples = heads.join(spouses, lsuffix="_head", rsuffix="_spouse")
        couples = couples.dropna(subset=["promoted_spouse"])
        head = couples["promoted_head"].astype(bool)
        spouse = couples["promoted_spouse"].astype(bool)
        assert len(couples) > 1_000
        assert spouse[head].mean() >= 0.8
        assert spouse[~head].mean() <= 0.2


def test_thin_state_cells_climb_to_the_division_then_the_nation() -> None:
    acs = _population(
        households=1_500,
        seed=6,
        acs=True,
        investment=0.12,
        retirement=0.06,
        states=(_COLORADO, _CALIFORNIA, _NEW_YORK),
    )
    # Arizona carries the Mountain division; Colorado and California have
    # a handful of donor households, and California none beside it.
    donor = _population(
        households=6_000,
        seed=9,
        acs=False,
        investment=0.35,
        retirement=0.30,
        states=(_ARIZONA, _NEW_YORK, _COLORADO, _CALIFORNIA),
        state_shares=(0.497, 0.497, 0.003, 0.003),
    )
    result = align_acs_tax_scale_predictors(acs, donor, seed=7, target_families=_PLAN)
    for source in ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES:
        by_state = result.receipt["predictors"][source]["by_state"]
        assert set(by_state) == {"06", "08", "36"}
        colorado = by_state["08"]["cells_by_level"]
        california = by_state["06"]["cells_by_level"]
        new_york = by_state["36"]["cells_by_level"]
        assert colorado["state"] == colorado["nation"] == 0 < colorado["division"]
        assert california["state"] == california["division"] == 0
        assert california["nation"] > 0
        assert new_york["division"] == new_york["nation"] == 0 < new_york["state"]
        assert result.receipt["predictors"][source]["structural"] == dict.fromkeys(
            _STRUCTURAL, 0
        )


def test_a_side_without_donor_amounts_climbs_on_its_own() -> None:
    acs = _population(
        households=1_200,
        seed=10,
        acs=True,
        investment=0.12,
        retirement=0.06,
        negative={_COLORADO: 0.3},
        states=(_COLORADO,),
    )
    # Colorado's own donor rows carry no loss; Arizona's do.
    donor = _population(
        households=6_000,
        seed=11,
        acs=False,
        investment=0.35,
        retirement=0.30,
        negative={_ARIZONA: 0.3},
        states=(_COLORADO, _ARIZONA),
    )
    result = align_acs_tax_scale_predictors(acs, donor, seed=7, target_families=_PLAN)
    receipt = result.receipt["predictors"][ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE]
    assert receipt["cells"]["by_level"]["state"] == receipt["cells"]["total"]
    assert receipt["cells"]["side_fallbacks"] > 0
    column = acs_local_tax_scale_column(ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE)
    aligned = result.frame.table("person")[column].to_numpy(dtype=np.float64)
    arizona = donor.broadcast("state_fips").to_numpy() == _ARIZONA
    losses = _donor_sums(donor, ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE)
    assert (aligned < 0).any()
    assert np.isin(aligned[aligned < 0], losses[arizona & (losses < 0)]).all()

    no_losses = _population(
        households=1_500, seed=12, acs=False, investment=0.35, retirement=0.30
    )
    with pytest.raises(ValueError, match="no donor amount on that side"):
        align_acs_tax_scale_predictors(acs, no_losses, seed=7, target_families=_PLAN)


def test_a_missing_component_takes_a_donor_row_out_of_the_reference() -> None:
    donor = _donor()
    person = donor.table("person").copy()
    adults = np.flatnonzero(person["age"].to_numpy() >= 15)[:25]
    person.loc[person.index[adults], "estate_income"] = np.nan
    result = align_acs_tax_scale_predictors(
        _acs(), _with_tables(donor, person=person), seed=7, target_families=_PLAN
    )
    investment = result.receipt["predictors"][ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE]
    retirement = result.receipt["predictors"][ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE]
    assert investment["donor_rows_15_and_over_without_sum"] == 25
    assert retirement["donor_rows_15_and_over_without_sum"] == 0
    assert investment["donor_rows"] + 25 == retirement["donor_rows"]


def _drop(frame: Frame, entity: str, column: str) -> Frame:
    return _with_tables(frame, **{entity: frame.table(entity).drop(columns=column)})


def _set(frame: Frame, column: str, row: int, value: object) -> Frame:
    person = frame.table("person").copy()
    if isinstance(value, str):
        person[column] = person[column].astype(object)
    person.loc[person.index[row], column] = value
    return _with_tables(frame, person=person)


def _first(frame: Frame, adult: bool) -> int:
    age = frame.table("person")["age"].to_numpy()
    return int(np.flatnonzero((age >= 15) == adult)[0])


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda acs, donor: (_drop(acs, "person", "acs_retirement_income"), donor),
            r"The ACS frame lacks \['acs_retirement_income'\]",
        ),
        (
            lambda acs, donor: (
                _with_tables(
                    acs,
                    person=acs.table("person").assign(
                        acs_retirement_income_tax_scale=0.0
                    ),
                ),
                donor,
            ),
            "already carries",
        ),
        (
            lambda acs, donor: (
                _set(acs, "acs_retirement_income", _first(acs, adult=False), 0.0),
                donor,
            ),
            "under 15 or without an age",
        ),
        (
            lambda acs, donor: (
                _set(acs, "tax_unit_role_input", _first(acs, adult=True), "OTHER"),
                donor,
            ),
            "lack a tax-unit role",
        ),
        (
            lambda acs, donor: (acs, _drop(donor, "person", "estate_income")),
            r"The fit donor lacks \['estate_income'\]",
        ),
        (
            lambda acs, donor: (_drop(acs, "household", "SERIALNO"), donor),
            "key on the tax unit",
        ),
        (
            lambda acs, donor: (
                _set(acs, "acs_retirement_income", _first(acs, adult=True), "many"),
                donor,
            ),
            "must be numeric",
        ),
    ],
    ids=[
        "missing-source",
        "temporary-column-exists",
        "answer-under-15",
        "unknown-role",
        "donor-lacks-component",
        "no-serialno",
        "non-numeric-answer",
    ],
)
def test_the_alignment_refuses_what_it_cannot_place(change, expected) -> None:
    acs, donor = change(_acs(), _donor())
    with pytest.raises(ValueError, match=expected):
        align_acs_tax_scale_predictors(acs, donor, seed=7, target_families=_PLAN)


def test_the_alignment_refuses_other_schemas_and_sources() -> None:
    acs = _acs()
    other = Frame(
        {"person": acs.table("person"), "household": acs.table("household")},
        EntitySchema(group_entities=("household",)),
        {"household": acs.weights_for("household")},
    )
    with pytest.raises(ValueError, match="need the US schema"):
        align_acs_tax_scale_predictors(other, _donor(), seed=7)
    with pytest.raises(ValueError, match="not an ACS source"):
        align_acs_tax_scale_predictors(
            acs, _donor(), seed=7, target_families=_PLAN, sources=("acs_wages",)
        )
    with pytest.raises(ValueError, match="distinct sources"):
        align_acs_tax_scale_predictors(
            acs,
            _donor(),
            seed=7,
            target_families=_PLAN,
            sources=(ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE,) * 2,
        )


def test_without_drops_only_the_temporary_columns() -> None:
    dropped = without_acs_tax_scale_predictors(_aligned().frame)
    pd.testing.assert_frame_equal(dropped.table("person"), _acs().table("person"))
    with pytest.raises(ValueError, match="no tax-scale column to drop"):
        without_acs_tax_scale_predictors(dropped)


def test_the_receipt_is_strict_json_and_records_the_choices() -> None:
    receipt = _aligned().receipt
    json.dumps(receipt, allow_nan=False)
    assert receipt["method"] == ACS_LOCAL_TAX_SCALE_PREDICTORS_METHOD
    assert receipt["sources"] == list(ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES)
    assert receipt["social_security_aligned"] is False
    assert receipt["families"] == ["puf_tax_itemization"]
    assert receipt["group_families_keep_shared_predictors"] == {}
    assert receipt["review_bar"] == 0.10
    # By default the tax call's channel: every donor row.
    assert receipt["requested_donor_channel"] is None
    assert receipt["resolved_donor_channel"] is None
    assert set(receipt["predictors"]) == set(ACS_LOCAL_TAX_SCALE_ALIGNED_SOURCES)
    plan = {**_PLAN, "tax_unit": {"mortgage": ("first_home_mortgage_balance",)}}
    grouped = align_acs_tax_scale_predictors(
        _acs(), _donor(), seed=7, target_families=plan
    )
    assert grouped.receipt["group_families_keep_shared_predictors"] == {
        "tax_unit": ["mortgage"]
    }


def test_the_gate_grades_structure_only() -> None:
    _, _, result = _split()
    dropped = result.transfer.frame
    gate = acs_local_tax_scale_predictor_signal_gate(
        dropped, receipt=result.receipt, target_families=_SPLIT_PLAN
    )
    assert gate.name == ACS_LOCAL_TAX_SCALE_PREDICTORS_GATE_NAME
    assert gate.passed, gate.failures
    json.dumps(gate.details, allow_nan=False)

    # R1 grades the receipt the multispine stage stored, made JSON-ready.
    stored = _json_ready_mapping(result.receipt)
    assert stored == json.loads(json.dumps(stored, allow_nan=False))
    stored_gate = acs_local_tax_scale_predictor_signal_gate(
        dropped, receipt=stored, target_families=_SPLIT_PLAN
    )
    assert stored_gate.passed, stored_gate.failures

    def failures(frame=dropped, plan=_SPLIT_PLAN, **changes):
        receipt = {**result.receipt, **changes}
        return acs_local_tax_scale_predictor_signal_gate(
            frame, receipt=receipt, target_families=plan
        ).failures

    left = _with_tables(
        dropped,
        person=dropped.table("person").assign(**{ACS_LOCAL_TAX_SCALE_COLUMNS[0]: 0.0}),
    )
    assert any("temporary" in failure for failure in failures(frame=left))
    assert acs_local_tax_scale_predictor_signal_gate(
        dropped, receipt=None, target_families=_SPLIT_PLAN
    ).failures == ("No tax-scale predictor receipt was recorded.",)
    assert any("method" in failure for failure in failures(method="v0"))
    assert any(
        "not the reviewed" in failure
        for failure in failures(sources=[ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE])
    )
    assert any("extensions" in failure for failure in failures(extensions=[]))
    # Tax-only: a plan without the tax inputs' person family fails the gate.
    other_plan = {"person": {"other": ("taxable_interest_income",)}}
    assert any(
        "person families ['puf_tax_itemization']" in failure
        for failure in failures(plan=other_plan)
    )

    # The split: the tax families on every donor row, the rows the alignment
    # read, and every other family in the other call.
    split = result.receipt["split"]
    assert failures(split=None) == (
        "The receipt records no split of the shared call: the tax families "
        "were not fitted on their own donor rows.",
    )
    assert failures(split={**split, "other": {**split["other"], "families": {}}}) == (
        "The other call fitted {}, not the plan's "
        "{'person': ['model_required_numeric']}.",
    )
    moved = {**split["tax"], "requested_donor_channel": PUF_TAX_DETAIL_SUPPORT_CHANNEL}
    assert failures(split={**split, "tax": moved}) == (
        "The tax call requested donor channel 'puf_tax_detail', not None.",
        "The alignment and the tax call read different donor rows.",
    )
    unrecorded = {
        key: value
        for key, value in split["tax"].items()
        if key != "requested_donor_channel"
    }
    assert failures(split={**split, "tax": unrecorded}) == (
        "The tax call records no requested donor channel.",
        "The alignment and the tax call read different donor rows.",
    )
    assert failures(requested_donor_channel=ACS_DONOR_CHANNEL_AUTO) == (
        "The alignment and the tax call read different donor rows.",
    )
    predictors = result.receipt["predictors"]
    for name in _STRUCTURAL:
        broken = {
            **predictors,
            ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE: {
                **predictors[ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE],
                "structural": {
                    **dict.fromkeys(_STRUCTURAL, 0),
                    name: 2,
                },
            },
        }
        assert failures(predictors=broken) == (
            f"{ACS_LOCAL_TAX_SCALE_INVESTMENT_SOURCE}: {name} is 2, not 0.",
        )
    empty = {
        **predictors,
        ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE: {
            **predictors[ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE],
            "in_scope_rows": 0,
        },
    }
    assert failures(predictors=empty) == (
        f"No ACS row carries {ACS_LOCAL_TAX_SCALE_RETIREMENT_SOURCE}: nothing was "
        "aligned.",
    )


def _interest_share(frame: Frame) -> tuple[float, float]:
    """Weighted non-zero share and mean of taxable interest, persons 15+."""

    person = frame.table("person")
    adult = person["age"].to_numpy() >= 15
    weight = np.asarray(frame.resolve_weights("person").values)[adult]
    interest = person["taxable_interest_income"].to_numpy(dtype=np.float64)[adult]
    return (
        float(weight[interest != 0].sum() / weight.sum()),
        float((weight * interest).sum() / weight.sum()),
    )


def test_mechanism_the_shared_transfer_reads_the_aligned_predictors() -> None:
    """The plan's mechanism test: a synthetic donor with taxable interest on
    35% of persons and ACS answers on 12%. The shared transfer leaves the ACS
    rows short; with the stand-ins it brings them within the review bar."""

    plan = {
        "person": {"puf_tax_itemization": ("taxable_interest_income",)},
        "tax_unit": {"mortgage": ("first_home_mortgage_balance",)},
    }
    acs = _population(
        households=1_200, seed=13, acs=True, investment=0.12, retirement=0.06
    )
    donor = _population(
        households=1_500, seed=14, acs=False, investment=0.35, retirement=0.30
    )
    options = {"target_families": plan, "seed": 17, "n_estimators": 10}
    shared = transfer_acs_inputs(acs, donor, **options)
    aligned = align_acs_tax_scale_predictors(acs, donor, seed=17, target_families=plan)
    extended = transfer_acs_inputs(
        aligned.frame,
        donor,
        person_predictor_extensions=aligned.extensions,
        **options,
    )

    donor_share, donor_mean = _interest_share(donor)
    shared_share, _ = _interest_share(shared.frame)
    extended_share, _ = _interest_share(extended.frame)
    bar = tax_scale.ACS_LOCAL_TAX_SCALE_REVIEW_BAR
    assert shared_share < (1 - bar) * donor_share
    assert abs(extended_share / donor_share - 1) <= bar

    def predictors(result, column):
        (entry,) = [item for item in result.imputed_inputs if item.column == column]
        return entry.predictors

    interest = predictors(extended, "taxable_interest_income")
    assert "__acs_transfer_interest_dividend_rental_income_tax_scale" in interest
    assert "__acs_transfer_retirement_income_tax_scale" in interest
    assert "__acs_transfer_interest_dividend_rental_income" not in interest
    assert "__acs_transfer_retirement_income" not in interest
    # The tax-unit family keeps the shared group predictors.
    mortgage = predictors(extended, "first_home_mortgage_balance")
    assert mortgage == predictors(shared, "first_home_mortgage_balance")
    assert not any(name.endswith("_tax_scale") for name in mortgage)
    assert "taxable_interest_income" not in acs.table("person")
    assert donor_mean > 0


def test_both_tax_scale_calls_leave_no_drawn_income_under_15() -> None:
    """The children draw what the donor's children hold, and the ACS and the
    CPS ask no one under 15 about income (microcosm#2105). The rule belongs to
    the transfer, so each of the two calls applies it to what that call drew."""

    acs = _population(
        households=1_200, seed=13, acs=True, investment=0.12, retirement=0.06
    )
    donor = _population(
        households=1_500, seed=14, acs=False, investment=0.35, retirement=0.30
    )
    person = donor.table("person")
    young_donor = person["age"].lt(15)
    donor = _tagged(
        _with_tables(
            donor,
            person=person.assign(
                taxable_interest_income=np.where(
                    young_donor, 700.0, person["taxable_interest_income"]
                ),
                unemployment_compensation=np.where(young_donor, 900.0, 0.0),
                bank_account_assets=np.where(young_donor, 50.0, 60.0),
            ),
        )
    )
    result = transfer_acs_inputs_on_tax_scale(
        acs,
        donor,
        seed=17,
        target_families={
            "person": {
                "puf_tax_itemization": ("taxable_interest_income",),
                "model_required_numeric": (
                    "bank_account_assets",
                    "unemployment_compensation",
                ),
            }
        },
        n_estimators=10,
    )

    drawn = result.transfer.frame.table("person")
    young = drawn["age"].lt(15)
    assert young.any()
    records = {item.column: item for item in result.transfer.imputed_inputs}
    for column in ("taxable_interest_income", "unemployment_compensation"):
        assert drawn.loc[young, column].eq(0.0).all(), column
        receipt = records[column].under_15_income
        assert receipt["cells_cleared"] == int(young.sum()), column
        assert receipt["people_cleared"] > 0, column
        assert receipt["absolute_dollars_cleared"] > 0, column
    # An asset is no income: a child keeps what was drawn.
    assert drawn.loc[young, "bank_account_assets"].gt(0.0).all()
    assert records["bank_account_assets"].under_15_income is None


def test_the_split_gives_the_tax_call_the_tax_families() -> None:
    declared = declared_acs_transfer_target_families()
    tax, other = acs_local_tax_scale_split_plan(declared)
    assert tax == {
        entity: {"puf_tax_itemization": declared[entity]["puf_tax_itemization"]}
        for entity in ("person", "tax_unit")
    }
    planned = {
        (entity, family)
        for entity, families in declared.items()
        for family, targets in families.items()
        if targets
    }
    assert {
        (entity, family) for entity, families in other.items() for family in families
    } == planned - {
        ("person", "puf_tax_itemization"),
        ("tax_unit", "puf_tax_itemization"),
    }
    calls = acs_local_tax_scale_transfer_calls(declared)
    assert [(call.name, call.donor_channel) for call in calls] == [
        ("tax", ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL),
        ("other", ACS_DONOR_CHANNEL_AUTO),
    ]
    assert [call.target_families for call in calls] == [tax, other]

    # A family without a target is in neither call; a call left no family
    # is not made.
    assert acs_local_tax_scale_split_plan(
        {"person": {"puf_tax_itemization": (), "x": ("y",)}}
    ) == ({}, {"person": {"x": ("y",)}})
    alone = acs_local_tax_scale_transfer_calls(
        {"person": {"x": ("y",)}}, donor_channel="asec"
    )
    assert [(call.name, call.donor_channel) for call in alone] == [("other", "asec")]
    tax_alone = acs_local_tax_scale_transfer_calls(
        {"tax_unit": {"puf_tax_itemization": ("z",)}}
    )
    assert [(call.name, call.donor_channel) for call in tax_alone] == [("tax", None)]


def test_the_split_makes_the_tax_call_first_and_records_one_transfer(
    monkeypatch,
) -> None:
    events: list[tuple[object, ...]] = []
    recipient, donor = object(), object()
    aligned, fitted, dropped, finished = object(), object(), object(), object()
    alignment = {
        "families": ["puf_tax_itemization"],
        "requested_donor_channel": None,
        "resolved_donor_channel": None,
    }

    def fake_align(actual_recipient, actual_donor, **kwargs):
        events.append(("align", actual_recipient, actual_donor, kwargs))
        return tax_scale.AcsLocalTaxScalePredictorsResult(
            frame=aligned, extensions=("stand-in",), receipt=alignment
        )

    def fake_transfer(actual_recipient, actual_donor, **kwargs):
        events.append(("transfer", actual_recipient, actual_donor, kwargs))
        if kwargs["donor_channel"] is ACS_LOCAL_TAX_SCALE_DONOR_CHANNEL:
            return AcsTransferResult(
                frame=fitted, imputed_inputs=("tax",), fit_records=("tax fit",)
            )
        return AcsTransferResult(
            frame=finished,
            imputed_inputs=("other",),
            fit_records=("other fit", "other fit 2"),
            resolved_donor_channel=PUF_TAX_DETAIL_SUPPORT_CHANNEL,
        )

    def fake_without(frame):
        events.append(("without", frame))
        return dropped

    monkeypatch.setattr(tax_scale, "align_acs_tax_scale_predictors", fake_align)
    monkeypatch.setattr(tax_scale, "transfer_acs_inputs", fake_transfer)
    monkeypatch.setattr(tax_scale, "without_acs_tax_scale_predictors", fake_without)
    monkeypatch.setattr(
        tax_scale, "declared_acs_transfer_target_families", lambda: _SPLIT_PLAN
    )

    result = transfer_acs_inputs_on_tax_scale(
        recipient,
        donor,
        seed=19,
        target_families=_SPLIT_PLAN,
        donor_spine="asec_puf",
        donor_channel="puf_support",
        n_estimators=37,
        max_targets_per_fit=5,
        semp_covers_partnership_income=True,
    )

    tax_plan, other_plan = acs_local_tax_scale_split_plan(_SPLIT_PLAN)
    common = {
        "donor_spine": "asec_puf",
        "seed": 19,
        "n_estimators": 37,
        "max_targets_per_fit": 5,
        "semp_covers_partnership_income": True,
    }
    assert events == [
        (
            "align",
            recipient,
            donor,
            {"seed": 19, "donor_channel": None, "target_families": tax_plan},
        ),
        (
            "transfer",
            aligned,
            donor,
            {
                "target_families": tax_plan,
                "donor_channel": None,
                "person_predictor_extensions": ("stand-in",),
                **common,
            },
        ),
        ("without", fitted),
        (
            "transfer",
            dropped,
            donor,
            {"target_families": other_plan, "donor_channel": "puf_support", **common},
        ),
    ]
    transfer = result.transfer
    assert transfer.frame is finished
    assert transfer.imputed_inputs == ("tax", "other")
    assert transfer.fit_records == ("tax fit", "other fit", "other fit 2")
    assert transfer.resolved_donor_channel == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    # The single call defers the geography inputs on the declared plan.
    assert transfer.deferred_inputs == tuple(sorted(ACS_DEFERRED_GEOGRAPHY_INPUTS))
    assert result.receipt["split"] == {
        "order": ["tax", "other"],
        "tax": {
            "families": {
                "person": ["puf_tax_itemization"],
                "tax_unit": ["puf_tax_itemization"],
            },
            "requested_donor_channel": None,
            "resolved_donor_channel": None,
            "reads_tax_scale_predictors": ["puf_tax_itemization"],
            "fits": 1,
        },
        "other": {
            "families": {"person": ["model_required_numeric"]},
            "requested_donor_channel": "puf_support",
            "ran": True,
            "resolved_donor_channel": PUF_TAX_DETAIL_SUPPORT_CHANNEL,
            "fits": 2,
        },
        "semp_covers_partnership_income": True,
        "draws": result.receipt["split"]["draws"],
    }
    assert result.receipt["families"] == ["puf_tax_itemization"]

    # A plan of tax families alone is one call, on the tax call's rows.
    events.clear()
    alone = transfer_acs_inputs_on_tax_scale(
        recipient, donor, seed=19, target_families=tax_plan
    )
    assert [event[0] for event in events] == ["align", "transfer", "without"]
    assert alone.transfer.frame is dropped
    assert alone.transfer.resolved_donor_channel is None
    assert alone.transfer.deferred_inputs == ()
    assert alone.receipt["split"]["other"] == {
        "families": {},
        "requested_donor_channel": ACS_DONOR_CHANNEL_AUTO,
        "ran": False,
    }

    # Refused before any fit: a plan without the tax inputs' person family,
    # and stand-ins for a family the tax call does not fit.
    events.clear()
    with pytest.raises(ValueError, match=r"person families \['puf_tax_itemization'\]"):
        transfer_acs_inputs_on_tax_scale(
            recipient, donor, seed=19, target_families={"person": other_plan["person"]}
        )
    monkeypatch.setattr(
        tax_scale,
        "ACS_LOCAL_TAX_SCALE_FAMILIES",
        ("model_required_numeric", "puf_tax_itemization"),
    )
    with pytest.raises(ValueError, match="that the tax call does not fit"):
        transfer_acs_inputs_on_tax_scale(
            recipient, donor, seed=19, target_families=_SPLIT_PLAN
        )
    assert events == []


def test_mechanism_the_split_draws_each_family_as_one_call_with_its_set_up() -> None:
    """Each family of the split draws as one call with its own set-up: the
    tax families on every donor row with the stand-ins, the other family on
    the PUF tax-detail clones with the shared predictors."""

    acs, donor, result = _split()
    tax_plan, other_plan = acs_local_tax_scale_split_plan(_SPLIT_PLAN)
    options = {"seed": 17, "n_estimators": 10}
    aligned = align_acs_tax_scale_predictors(
        acs, donor, seed=17, target_families=tax_plan
    )
    tax = transfer_acs_inputs(
        aligned.frame,
        donor,
        target_families=tax_plan,
        donor_channel=None,
        person_predictor_extensions=aligned.extensions,
        **options,
    )
    other = transfer_acs_inputs(acs, donor, target_families=other_plan, **options)
    frame = result.transfer.frame
    for entity, column, reference in (
        ("person", "taxable_interest_income", tax),
        ("tax_unit", "first_home_mortgage_balance", tax),
        ("person", "bank_account_assets", other),
    ):
        pd.testing.assert_series_equal(
            frame.table(entity)[column], reference.frame.table(entity)[column]
        )
    # Each input records the rows its call fitted on.
    assert {
        item.column: item.donor_channel for item in result.transfer.imputed_inputs
    } == {
        "taxable_interest_income": None,
        "first_home_mortgage_balance": None,
        "bank_account_assets": PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    }
    assert result.transfer.resolved_donor_channel == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    assert len(result.transfer.fit_records) == len(tax.fit_records) + len(
        other.fit_records
    )
    assert result.transfer.deferred_inputs == ()
    assert not set(ACS_LOCAL_TAX_SCALE_COLUMNS) & set(frame.table("person"))
    split = result.receipt["split"]
    assert split["tax"]["resolved_donor_channel"] is None
    assert split["other"]["resolved_donor_channel"] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    # The clones' fit is another fit: the tax call's rows matter.
    clones = transfer_acs_inputs(
        aligned.frame,
        donor,
        target_families=tax_plan,
        person_predictor_extensions=aligned.extensions,
        **options,
    )
    assert not frame.table("person")["taxable_interest_income"].equals(
        clones.frame.table("person")["taxable_interest_income"]
    )
