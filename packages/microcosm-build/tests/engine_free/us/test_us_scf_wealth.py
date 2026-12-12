"""Tests split from packages/microcosm-build/tests/test_us_scf_wealth.py."""

# ruff: noqa: F403, F405
from decimal import Decimal
from fractions import Fraction

from test_support.microcosm_build.us_scf_wealth import *


def test_stage_spec_loads_and_declares_outputs() -> None:
    spec = us_scf_wealth_stage_spec()
    assert isinstance(spec, SourceStageSpec)
    assert spec.stage == US_SCF_WEALTH_STAGE_NAME
    for column in (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS,
    ):
        assert column in spec.outputs
    # The internal components are never stage outputs.
    assert not [column for column in spec.outputs if column.startswith("scf_")]


def test_output_columns_are_the_ssi_countable_resource_leaves() -> None:
    assert US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS == (
        "bank_account_assets",
        "stock_assets",
        "bond_assets",
    )


def test_stock_target_sums_stocks_and_nmmf() -> None:
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["stock_assets"] == ("stocks", "nmmf")
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["bank_account_assets"] == ("liq",)
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["bond_assets"] == ("bond",)


def test_net_worth_is_the_signed_sum_of_the_declared_balance_sheet() -> None:
    assert US_SCF_NET_WORTH_OUTPUT_COLUMNS == ("net_worth",)
    assert US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS == ("net_worth",)
    assert US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS == ("home_equity",)
    assert US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS == (
        "household_business_assets_equity",
        "household_other_real_estate_equity",
    )
    spec = us_scf_wealth_stage_spec()
    kinds = [operation.kind for operation in spec.operations]
    blend = next(
        index
        for index, operation in enumerate(spec.operations)
        if operation.parameters.get("method") == "seeded_household_source_block_blend"
    )
    (fit,) = [
        index
        for index, operation in enumerate(spec.operations)
        if "balance_sheet_targets" in operation.parameters
    ]
    (identity,) = [
        index
        for index, operation in enumerate(spec.operations)
        if operation.parameters.get("method") == "household_balance_sheet_identity"
    ]
    # The balance sheet is drawn after the blend picks the liquid leaves.
    assert blend < fit < identity
    assert kinds[fit] == "fit_weighted_qrf"
    assert tuple(spec.operations[identity].parameters["outputs"]) == (
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS,
        *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
    )
    declared = {
        name: (tuple(entry["columns"]), entry["sign"])
        for name, entry in spec.operations[fit]
        .parameters["balance_sheet_targets"]
        .items()
    }
    assert declared == SCF_BALANCE_SHEET_COMPONENTS
    assert "microcosm#49" in spec.notes
    assert "utils/asset_imputation.py lines 15-19" in spec.notes
    # The balance sheet reads the asset draw's child count, not a carried one.
    assert "so both draws read one own-children count" in spec.notes
    assert "the count the frame carries" not in spec.notes


def test_balance_sheet_components_cover_every_summary_extract_networth_term() -> None:
    columns = [
        column
        for columns, _ in SCF_BALANCE_SHEET_COMPONENTS.values()
        for column in columns
    ]
    assert len(columns) == len(set(columns))
    # With the liquid leaves (liq, stocks, nmmf, bond), these are every term of
    # the extract's networth = asset - debt.
    assert set(columns) == {
        "houses", "mrthel", "retqliq", "bus", "oresre", "resdbt", "nnresre",
        "vehic", "veh_inst", "edn_inst", "ccbal", "cds", "savbnd", "cashli",
        "othma", "othfin", "othnfin", "oth_inst", "othloc", "odebt",
    }  # fmt: skip
    for column in columns:
        assert column in scf_wealth_runtime.SCF_2022_SUMMARY_EXTRACT_DOLLAR_COLUMNS


def test_balance_sheet_predictors_add_tenure_and_liquid_leaves_to_the_nine() -> None:
    assert SCF_BALANCE_SHEET_TENURE_PREDICTORS == ("is_homeowner", "has_mortgage")
    assert SCF_BALANCE_SHEET_PREDICTORS == (
        *SCF_FINANCIAL_ASSET_PREDICTORS,
        *SCF_BALANCE_SHEET_TENURE_PREDICTORS,
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
    )


def test_seed_protocol_records_the_balance_sheet_draw_order() -> None:
    from microcosm.build.spec_engine.seeds import (
        LEGACY_V1_1_PROTOCOL,
        LEGACY_V1_2_PROTOCOL,
        LEGACY_V1_PROTOCOL,
    )

    def _site(protocol):
        (site,) = [
            site for site in protocol.sites if site.id == "scf_net_worth_qrf_model"
        ]
        return site

    assert tuple(_site(LEGACY_V1_2_PROTOCOL).consumption_order) == tuple(
        SCF_BALANCE_SHEET_COMPONENTS
    )
    # legacy-v1 and legacy-v1.1 still record the direct draw they attested.
    for protocol in (LEGACY_V1_PROTOCOL, LEGACY_V1_1_PROTOCOL):
        assert tuple(_site(protocol).consumption_order) == ("net_worth",)


def test_financial_asset_predictors_add_business_income_to_the_shared_eight() -> None:
    assert SCF_FINANCIAL_ASSET_INCOME_PREDICTORS == ("business_farm_rental_income",)
    assert SCF_FINANCIAL_ASSET_PREDICTORS == (
        *SCF_WEALTH_PREDICTORS,
        *SCF_FINANCIAL_ASSET_INCOME_PREDICTORS,
    )


def test_manifest_declares_separate_scf_asset_and_balance_sheet_fits() -> None:
    spec = us_scf_wealth_stage_spec()
    scf_fits = [
        operation.parameters
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and operation.parameters.get("donor") == "scf_2022_summary_extract"
    ]
    assert len(scf_fits) == 2
    (asset_fit,) = [fit for fit in scf_fits if "financial_asset_targets" in fit]
    (balance_sheet_fit,) = [fit for fit in scf_fits if "balance_sheet_targets" in fit]
    assert tuple(asset_fit["predictors"]) == SCF_FINANCIAL_ASSET_PREDICTORS
    assert tuple(asset_fit["financial_asset_targets"]) == (
        US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    )
    assert "balance_sheet_targets" not in asset_fit
    assert tuple(balance_sheet_fit["predictors"]) == SCF_BALANCE_SHEET_PREDICTORS
    assert "financial_asset_targets" not in balance_sheet_fit


@pytest.mark.parametrize(
    "drift",
    [
        "asset_predictors",
        "balance_sheet_predictors",
        "balance_sheet_sign",
        "balance_sheet_order",
        "merged",
    ],
)
def test_stage_spec_refuses_scf_fit_drift(tmp_path, monkeypatch, drift: str) -> None:
    import json
    from importlib.resources import files

    source = files("microcosm.build.us").joinpath("source_stages.json")
    manifest = json.loads(source.read_text(encoding="utf-8"))
    (stage,) = [
        entry
        for entry in manifest["stages"]
        if entry["stage"] == US_SCF_WEALTH_STAGE_NAME
    ]
    for operation in stage["operations"]:
        if not (
            operation["kind"] == "fit_weighted_qrf"
            and operation.get("donor") == "scf_2022_summary_extract"
        ):
            continue
        if drift == "asset_predictors" and "financial_asset_targets" in operation:
            operation["predictors"] = list(SCF_WEALTH_PREDICTORS)
        if "balance_sheet_targets" not in operation:
            continue
        targets = operation["balance_sheet_targets"]
        if drift == "balance_sheet_predictors":
            operation["predictors"] = list(SCF_FINANCIAL_ASSET_PREDICTORS)
        if drift == "balance_sheet_sign":
            targets["scf_credit_card_debt"]["sign"] = 1
        if drift == "balance_sheet_order":
            operation["balance_sheet_targets"] = dict(reversed(targets.items()))
        if drift == "merged":
            operation["financial_asset_targets"] = list(
                US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
            )
    drifted = tmp_path / "source_stages.json"
    drifted.write_text(json.dumps(manifest), encoding="utf-8")
    real_load = scf_wealth_runtime.load_source_manifest
    monkeypatch.setattr(
        scf_wealth_runtime, "load_source_manifest", lambda _path: real_load(drifted)
    )
    with pytest.raises(ValueError, match="SCF"):
        us_scf_wealth_stage_spec()


def test_load_donor_carries_business_income(tmp_path) -> None:
    raw = _raw_scf_summary()
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    donor = load_scf_2022_financial_asset_donor(path)
    for column in SCF_FINANCIAL_ASSET_PREDICTORS:
        assert column in donor.columns
    # Every fixture weight is positive, so rows keep their order.
    np.testing.assert_allclose(
        donor["business_farm_rental_income"], raw["bussefarminc"], rtol=1e-6
    )
    assert (donor["business_farm_rental_income"] < 0).any()
    assert "market_income" not in donor.columns


def test_business_income_decode_constants_match_their_sources() -> None:
    # Fed bulletin.macro.txt, 2022 CPILAG = 4315/3992; the masked loss keeps
    # its sign at the smallest size.
    assert SCF_2022_INCOME_LAG_FACTOR == 4315 / 3992
    assert SCF_MASKED_BUSINESS_LOSS == -1.0


def test_business_income_codes_decode_and_reported_losses_stay() -> None:
    # Literal source values, not the production constants, so a changed
    # factor or masked value fails here.
    lag = 4315 / 3992
    survey = {
        # code-only sums: "nothing" (-1 per item) and masked losses (-9 per item)
        "nothing": (-1.0, 0.0),
        "nothing_twice": (-2.0, 0.0),
        "masked": (-9.0, -1.0),
        "masked_and_nothing": (-10.0, -1.0),
        "masked_twice": (-18.0, -1.0),
        # reported amounts, with or without a code added, stay as they are
        "reported_loss": (-50_000.0, -50_000.0 * lag),
        "reported_small_loss": (-11.0, -11.0 * lag),
        "nothing_plus_loss": (-235_001.0, -235_001.0 * lag),
        "zero": (0.0, 0.0),
        "income": (8_000.0, 8_000.0 * lag),
    }
    values = pd.Series([value * lag for value, _ in survey.values()])
    decoded = _decode_scf_business_farm_rental_income(values)
    np.testing.assert_allclose(decoded, [expected for _, expected in survey.values()])


def test_load_donor_decodes_business_income_codes(tmp_path) -> None:
    raw = _raw_scf_summary()
    raw.loc[0, "bussefarminc"] = -1.0 * 4315 / 3992
    raw.loc[1, "bussefarminc"] = -18.0 * 4315 / 3992
    raw.loc[2, "bussefarminc"] = -40_000.0
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    donor = load_scf_2022_financial_asset_donor(path)
    np.testing.assert_allclose(
        donor.loc[:2, "business_farm_rental_income"],
        [0.0, -1.0, -40_000.0],
        rtol=1e-6,
    )


def test_asset_draw_sees_a_head_whose_self_employment_is_all_sstb(
    monkeypatch,
) -> None:
    # QBI reconciliation can move a head's whole Schedule C amount to the SSTB
    # leaf before the asset draw; the draw must still see it.
    import microcosm.fit as fit_module

    drawn: list[pd.DataFrame] = []
    real_qrf = fit_module.QRF

    class SpyQRF(real_qrf):
        def fit(self, *args, **kwargs):
            fitted = super().fit(*args, **kwargs)
            real_predict = fitted.predict

            def predict(frame, *p_args, **p_kwargs):
                drawn.append(frame.copy())
                return real_predict(frame, *p_args, **p_kwargs)

            fitted.predict = predict
            return fitted

    monkeypatch.setattr(fit_module, "QRF", SpyQRF)
    person = _person_rows(30)
    head = np.flatnonzero(_household_head_mask(person))[0]
    person["self_employment_income_before_lsr"] = 0.0
    person["sstb_self_employment_income_before_lsr"] = 0.0
    person.loc[person.index[head], "sstb_self_employment_income_before_lsr"] = 60_000.0
    impute_us_scf_financial_assets(person, _donor_table(), seed=3, n_estimators=10)
    assert len(drawn) == 1
    business = drawn[0]["business_farm_rental_income"].to_numpy()
    assert np.count_nonzero(business) == 1
    assert business.max() == 60_000.0


def test_recipient_business_income_sums_schedule_c_e_and_f_leaves() -> None:
    person = _person_rows(3)
    leaves = {
        "self_employment_income_before_lsr": 12_000.0,
        "sstb_self_employment_income_before_lsr": 7_000.0,
        "farm_operations_income": -3_000.0,
        "rental_income": 1_500.0,
        "partnership_income": 40_000.0,
        "s_corp_income": 900.0,
        "estate_income": 250.0,
        "farm_rent_income": 600.0,
    }
    # Subsets or non-additive measures of the leaves above: never added.
    not_added = {
        "passive_partnership_s_corp_income": 30_000.0,
        "partnership_self_employment_net_earnings": 5_000.0,
        "farm_income": 8_000.0,
    }
    for column in (*leaves, *not_added):
        person[column] = 0.0
    for column, value in {**leaves, **not_added}.items():
        person.loc[0, column] = value
    features = _household_head_predictor_table(person)
    assert tuple(features.columns) == SCF_FINANCIAL_ASSET_PREDICTORS
    assert features.loc[0, "business_farm_rental_income"] == sum(leaves.values())
    # A table without the leaves reads them as zero.
    bare = _household_head_predictor_table(_person_rows(3))
    assert (bare["business_farm_rental_income"] == 0.0).all()


def _source_and_support_clone_person_rows() -> pd.DataFrame:
    """A two-child household and its PUF support clone.

    The clone keeps its source's ``PH_SEQ`` and line numbers but sits in its
    own ``person_household_id``, as ``clone_us_frame_for_puf_support`` leaves
    it.
    """

    source = _person_rows(1)
    source["PEPAR1"] = source["PEPAR1"].astype("int64")
    child = source.iloc[[1]].copy()
    child["A_LINENO"] = 3
    child["person_id"] = 3
    source = pd.concat([source, child], ignore_index=True)
    source["PH_SEQ"] = 7
    source.loc[source["A_LINENO"] > 1, "PEPAR1"] = 1
    clone = source.copy()
    clone["person_household_id"] = 2
    clone["person_id"] = clone["person_id"] + 100
    return pd.concat([source, clone], ignore_index=True)


def test_head_child_count_stays_inside_its_own_household_after_the_clone() -> None:
    person = _source_and_support_clone_person_rows()
    features = _household_head_predictor_table(person)
    heads = person["A_LINENO"].to_numpy() == 1
    # Each head has two children in its own household. Keying on PH_SEQ,
    # which the clone shares with its source, would count four.
    np.testing.assert_array_equal(
        features.loc[heads, "own_children_in_household"].to_numpy(), [2.0, 2.0]
    )
    np.testing.assert_array_equal(
        features.loc[~heads, "own_children_in_household"].to_numpy(), np.zeros(4)
    )


def test_balance_sheet_draw_conditions_on_the_nine_tenure_and_liquid_leaves(
    monkeypatch,
) -> None:
    import microcosm.fit as fit_module

    seen: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    real_qrf = fit_module.QRF

    class SpyQRF(real_qrf):
        def fit(self, frame_or_df, predictors, targets, **kwargs):
            seen.append((tuple(predictors), tuple(targets)))
            return super().fit(frame_or_df, predictors, targets, **kwargs)

    monkeypatch.setattr(fit_module, "QRF", SpyQRF)
    person = _person_rows(30)
    donor = _donor_table()
    frame = _us_frame(person)
    assets = impute_us_scf_financial_assets(person, donor, seed=3, n_estimators=10)
    impute_us_scf_balance_sheet(
        frame.table("person"),
        frame.table("household"),
        frame.table("spm_unit"),
        donor,
        assets,
        seed=3,
        n_estimators=10,
    )
    assert seen == [
        (SCF_FINANCIAL_ASSET_PREDICTORS, US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS),
        (SCF_BALANCE_SHEET_PREDICTORS, tuple(SCF_BALANCE_SHEET_COMPONENTS)),
    ]


def test_blend_audit_names_the_scf_predictors(sipp_scf_blend_case) -> None:
    blended = sipp_scf_blend_case["blended"]
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["scf_predictors"] == list(SCF_FINANCIAL_ASSET_PREDICTORS)


@pytest.mark.parametrize(
    "stale",
    [
        "current",
        "missing",
        "shared_eight",
        "superset",
        "schema_version_1",
        "seed",
        "period",
        "seed_float",
    ],
)
def test_with_inputs_redraws_a_blend_made_with_other_predictors_or_audit_version(
    monkeypatch, stale: str
) -> None:
    person = _person_rows(60)
    head_mask = _household_head_mask(person)
    for offset, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS, start=1):
        person[column] = np.where(head_mask, np.arange(len(person)) + offset, 0.0)
    original_bank = person["bank_account_assets"].to_numpy().copy()
    # The audit attests these leaves (a valid digest), so each case below
    # redraws only through the field it changes; "current" carries them.
    staged = _us_frame(person).table("person")
    carrier, snap, scf = scf_wealth_runtime._blend_source_assignment(
        staged, seed=23, time_period=TIME_PERIOD
    )
    person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
        "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
        "seed": 23,
        "time_period": TIME_PERIOD,
        "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
        "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
        "assignment_sha256": scf_wealth_runtime._financial_asset_blend_sha256(
            staged,
            staged,
            head_mask=carrier,
            head_snap_reported=snap,
            head_source_is_scf=scf,
        ),
    }
    if stale == "missing":
        del person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["scf_predictors"]
    if stale == "seed":
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["seed"] = 24
    if stale == "seed_float":
        # 23.0 == 23, but no draw records a float seed.
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["seed"] = 23.0
    if stale == "period":
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["time_period"] = TIME_PERIOD - 1
    if stale == "schema_version_1":
        # Version 1 drew on the PH_SEQ-keyed child count, which overcounts a
        # cloned household's children, under the same predictor names.
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["schema_version"] = 1
    if stale == "shared_eight":
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["scf_predictors"] = list(
            SCF_WEALTH_PREDICTORS
        )
    if stale == "superset":
        # An earlier version of this stage also drew on market income. A list
        # that holds every current predictor and one more is still another set.
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["scf_predictors"] = [
            *SCF_FINANCIAL_ASSET_PREDICTORS,
            "market_income",
        ]
    net_worth = np.linspace(10_000.0, 100_000.0, 60)
    frame = _us_frame(person, household_extra={"net_worth": net_worth})
    calls: list[int] = []
    scf_donor = _donor_table()

    def fake_blend(
        recipient, scf_donor, sipp_donor, *, seed, time_period, n_estimators=100
    ):
        del scf_donor, sipp_donor, n_estimators
        calls.append(seed)
        result = pd.DataFrame(
            {
                column: np.where(head_mask, 500.0 + position, 0.0)
                for position, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
            },
            index=recipient.index,
        )
        result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
            "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
            "seed": seed,
            "time_period": time_period,
            "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
            "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
        }
        return result

    monkeypatch.setattr(
        scf_wealth_runtime, "impute_us_sipp_scf_financial_assets", fake_blend
    )
    out = with_us_scf_wealth_inputs(
        frame,
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=scf_donor,
        sipp_donor=pd.DataFrame(),
    )
    if stale == "current":
        assert calls == []
        np.testing.assert_array_equal(
            out.table("person")["bank_account_assets"].to_numpy(), original_bank
        )
        return
    assert calls == [23]
    assert out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY][
        "scf_predictors"
    ] == list(SCF_FINANCIAL_ASSET_PREDICTORS)
    assert (out.table("person").loc[head_mask, "bank_account_assets"] == 500.0).all()
    # The balance sheet conditions on the leaves, so it is redrawn with them:
    # net worth now includes the new leaves.
    household = out.table("household")
    assert household.attrs[BALANCE_SHEET_AUDIT_KEY]["liquid_sum"] == pytest.approx(
        60 * (500.0 + 501.0 + 502.0)
    )
    assert not np.array_equal(household["net_worth"].to_numpy(), net_worth)


def test_load_donor_derives_targets_predictors_and_weight(tmp_path) -> None:
    raw = _raw_scf_summary()
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    donor = load_scf_2022_financial_asset_donor(path)
    for column in (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
        *SCF_WEALTH_PREDICTORS,
        _DONOR_WEIGHT_COLUMN,
    ):
        assert column in donor.columns
    # stock_assets is the stocks + nmmf sum.
    expected_stock = raw["stocks"].to_numpy() + raw["nmmf"].to_numpy()
    np.testing.assert_allclose(
        np.sort(donor["stock_assets"].to_numpy()), np.sort(expected_stock), rtol=1e-6
    )
    # All weights positive; targets non-negative.
    assert (donor[_DONOR_WEIGHT_COLUMN] > 0).all()
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        assert (donor[column] >= 0).all()
    # Unlike the three SSI leaves, net worth is a signed direct carry.
    np.testing.assert_allclose(donor["net_worth"], raw["networth"], rtol=1e-6)
    assert (donor["net_worth"] < 0).any()
    assert (donor["net_worth"] > 0).any()


def test_load_donor_missing_column_raises(tmp_path) -> None:
    raw = _raw_scf_summary().drop(columns=["liq"])
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    with pytest.raises(ValueError, match="missing required column"):
        load_scf_2022_financial_asset_donor(path)


def test_replace_sentinels_zeroes_scf_missing_codes() -> None:
    series = pd.Series([-1.0, -7.0, -8.0, -9.0, 5_000.0, 0.0])
    cleaned = _replace_sentinels(series).to_numpy()
    np.testing.assert_array_equal(cleaned, [0.0, 0.0, 0.0, 0.0, 5_000.0, 0.0])


def test_recipient_cps_race_mapping() -> None:
    person = pd.DataFrame(
        {
            "PRDTRACE": [1, 2, 4, 3, 1, 5],
            "PRDTHSP": [0, 0, 0, 0, 2, 0],
        }
    )
    race = _recipient_cps_race(person)
    # White, Black, Asian, Other(race 3), Hispanic-overrides, Other(race 5).
    np.testing.assert_array_equal(race, [1.0, 2.0, 4.0, 7.0, 3.0, 7.0])


def test_household_head_mask_is_one_per_household_at_lowest_line() -> None:
    person = pd.DataFrame(
        {
            "person_household_id": [5, 5, 5, 9, 9],
            "A_LINENO": [3, 1, 2, 2, 1],
        }
    )
    mask = _household_head_mask(person)
    # Head of hh 5 is the A_LINENO==1 row (index 1); head of hh 9 is index 4.
    np.testing.assert_array_equal(mask, [False, True, False, False, True])
    assert mask.sum() == 2


def test_impute_head_carries_and_zeroes_non_heads() -> None:
    person = _person_rows(60)
    donor = _donor_table()
    result = impute_us_scf_financial_assets(person, donor, seed=42, n_estimators=20)
    assert list(result.columns) == list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    assert len(result) == len(person)
    head_mask = _household_head_mask(person)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        values = result[column].to_numpy()
        assert (values >= 0).all()  # non-negative
        # Every non-head person carries exactly $0 (head-carry).
        assert np.all(values[~head_mask] == 0.0)
    # Heads carry signal: bank assets are not all zero on the heads.
    assert result["bank_account_assets"].to_numpy()[head_mask].sum() > 0


def test_impute_is_deterministic_for_a_seed() -> None:
    person = _person_rows(40)
    donor = _donor_table()
    a = impute_us_scf_financial_assets(person, donor, seed=7, n_estimators=15)
    b = impute_us_scf_financial_assets(person, donor, seed=7, n_estimators=15)
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        np.testing.assert_array_equal(a[column].to_numpy(), b[column].to_numpy())


def test_sipp_scf_blend_is_deterministic_for_fixed_seed(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    repeated = impute_us_sipp_scf_financial_assets(
        person,
        sipp_scf_blend_case["scf_donor"],
        sipp_scf_blend_case["sipp_donor"],
        seed=int(sipp_scf_blend_case["seed"]),
        time_period=TIME_PERIOD,
        n_estimators=int(sipp_scf_blend_case["n_estimators"]),
    )
    np.testing.assert_array_equal(blended.to_numpy(), repeated.to_numpy())
    assert (
        blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
        == repeated.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )


def test_seeded_household_source_share_is_50_50_within_tolerance(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(blended, pd.DataFrame)
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["scf_probability"] == FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY
    assert audit["scf_household_count"] > 0
    assert audit["sipp_household_count"] > 0
    # SNAP-reporting households always take SIPP, so the fair draw shows
    # among the others.
    assert audit["snap_reported_household_count"] > 0
    assert 0.4 <= audit["scf_share_among_households_not_reporting_snap"] <= 0.6

    household_ids = np.arange(1, 401)
    selected = financial_asset_source_is_scf(
        household_ids,
        seed=23,
        time_period=TIME_PERIOD,
    )
    reversed_selected = financial_asset_source_is_scf(
        household_ids[::-1],
        seed=23,
        time_period=TIME_PERIOD,
    )
    np.testing.assert_array_equal(selected, reversed_selected[::-1])
    assert 0.4 <= selected.mean() <= 0.6


def test_sipp_draws_have_lower_median_bank_assets_and_raise_low_tail(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(blended, pd.DataFrame)
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["sipp_selected_bank_median"] < audit["scf_selected_bank_median"]
    assert audit["blended_bank_low_tail_share"] > audit["scf_only_bank_low_tail_share"]


def test_blend_uses_one_complete_source_vector_and_reference_person_carry(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    scf = sipp_scf_blend_case["scf"]
    sipp = sipp_scf_blend_case["sipp"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    assert isinstance(scf, pd.DataFrame)
    assert isinstance(sipp, pd.DataFrame)
    head_mask = _household_head_mask(person)
    head_reports_snap = recipient_household_snap_reported(person)[head_mask].astype(
        bool
    )
    selected_scf = financial_asset_source_is_scf(
        person.loc[head_mask, "person_household_id"],
        seed=int(sipp_scf_blend_case["seed"]),
        time_period=TIME_PERIOD,
        sipp_required=head_reports_snap,
    )
    assert head_reports_snap.any()
    assert not selected_scf[head_reports_snap].any()
    source_mask = np.zeros(len(person), dtype=bool)
    source_mask[np.flatnonzero(head_mask)] = selected_scf
    expected = sipp.copy()
    expected.loc[source_mask, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)] = scf.loc[
        source_mask, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    ].to_numpy()
    np.testing.assert_array_equal(blended.to_numpy(), expected.to_numpy())
    assert (
        blended.loc[~head_mask, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)]
        .eq(0.0)
        .all(axis=None)
    )


def test_impute_missing_donor_column_raises() -> None:
    person = _person_rows(10)
    donor = _donor_table().drop(columns=["bond_assets"])
    with pytest.raises(ValueError, match="donor table missing column"):
        impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=10)


@pytest.fixture(scope="module")
def balance_sheet_case() -> dict[str, object]:
    """One small balance-sheet draw shared by the identity tests (#49)."""

    person = _person_rows(240)
    frame = _us_frame(person)
    donor = _donor_table()
    assets = impute_us_scf_financial_assets(person, donor, seed=7, n_estimators=10)
    household = frame.table("household").iloc[::-1].copy()
    household_result, person_result = impute_us_scf_balance_sheet(
        frame.table("person"),
        household,
        frame.table("spm_unit"),
        donor,
        assets,
        seed=7,
        n_estimators=10,
    )
    return {
        "frame": frame,
        "person": frame.table("person"),
        "household": household,
        "assets": assets,
        "household_result": household_result,
        "person_result": person_result,
        "donor": donor,
    }


def test_balance_sheet_net_worth_is_liquid_plus_signed_components(
    balance_sheet_case,
) -> None:
    result = balance_sheet_case["household_result"]
    household = balance_sheet_case["household"]
    person = balance_sheet_case["person"]
    assets = balance_sheet_case["assets"]
    assert result.index.equals(household.index)
    liquid = (
        assets.sum(axis=1)
        .groupby(person["person_household_id"].to_numpy())
        .sum()
        .reindex(household["household_id"].to_numpy())
        .to_numpy()
    )
    np.testing.assert_allclose(result["liquid_assets"], liquid)
    signed = sum(
        sign * result[column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    np.testing.assert_allclose(result["net_worth"], liquid + signed, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        result["household_business_assets_equity"], result["scf_business_equity"]
    )
    np.testing.assert_allclose(
        result["household_other_real_estate_equity"],
        result["scf_other_residential_real_estate_value"]
        - result["scf_other_residential_real_estate_debt"]
        + result["scf_nonresidential_real_estate_equity"],
    )
    net_worth = result["net_worth"]
    assert np.isfinite(net_worth.to_numpy()).all()
    assert (net_worth > 0).any()
    assert (net_worth < 0).any()
    assert net_worth.nunique() > 1


def test_balance_sheet_respects_recipient_tenure(balance_sheet_case) -> None:
    result = balance_sheet_case["household_result"]
    household = balance_sheet_case["household"]
    frame = balance_sheet_case["frame"]
    renter = household["tenure_type"].to_numpy() == "RENTED"
    spm_tenure = (
        frame.table("spm_unit")
        .set_index(frame.table("spm_unit")["spm_unit_id"] - 2_000)[
            "spm_unit_tenure_type"
        ]
        .reindex(household["household_id"].to_numpy())
        .to_numpy()
    )
    outright = spm_tenure == "OWNER_WITHOUT_MORTGAGE"
    value = result["scf_primary_residence_value"].to_numpy()
    debt = result["scf_primary_residence_debt"].to_numpy()
    assert renter.any() and outright.any()
    assert (value[renter] == 0.0).all()
    assert (debt[renter] == 0.0).all()
    assert (debt[outright] == 0.0).all()
    # The donor's owners carry home value, so owners draw some.
    assert (value[~renter] > 0).mean() > 0.5


def test_home_equity_sits_on_the_reference_person(balance_sheet_case) -> None:
    person = balance_sheet_case["person"]
    result = balance_sheet_case["household_result"]
    person_result = balance_sheet_case["person_result"]
    assert person_result.index.equals(person.index)
    head = _household_head_mask(person)
    assert (person_result.loc[~head, "home_equity"] == 0.0).all()
    equity = (
        result["scf_primary_residence_value"] - result["scf_primary_residence_debt"]
    )
    by_household = pd.Series(
        equity.to_numpy(),
        index=balance_sheet_case["household"]["household_id"].to_numpy(),
    )
    np.testing.assert_allclose(
        person_result.loc[head, "home_equity"].to_numpy(),
        by_household.reindex(
            person.loc[head, "person_household_id"].to_numpy()
        ).to_numpy(),
    )


def test_balance_sheet_is_deterministic_for_a_seed(balance_sheet_case) -> None:
    again, _ = impute_us_scf_balance_sheet(
        balance_sheet_case["person"],
        balance_sheet_case["household"],
        balance_sheet_case["frame"].table("spm_unit"),
        balance_sheet_case["donor"],
        balance_sheet_case["assets"],
        seed=7,
        n_estimators=10,
    )
    pd.testing.assert_frame_equal(again, balance_sheet_case["household_result"])


def test_balance_sheet_draw_moves_with_the_liquid_leaves(balance_sheet_case) -> None:
    # Same households, same seed, richer liquid leaves: the components the
    # draw conditions on change, so the balance sheet does too.
    richer = balance_sheet_case["assets"] * 50.0
    moved, _ = impute_us_scf_balance_sheet(
        balance_sheet_case["person"],
        balance_sheet_case["household"],
        balance_sheet_case["frame"].table("spm_unit"),
        balance_sheet_case["donor"],
        richer,
        seed=7,
        n_estimators=10,
    )
    base = balance_sheet_case["household_result"]
    assert not np.allclose(
        moved["scf_retirement_assets"], base["scf_retirement_assets"]
    )


def test_balance_sheet_chain_runs_on_its_own_seed_stream(monkeypatch) -> None:
    import microcosm.fit as fit_module

    seeds: list[int] = []
    real_qrf = fit_module.QRF

    class SpyQRF(real_qrf):
        def __init__(self, *args, seed, **kwargs):
            seeds.append(seed)
            super().__init__(*args, seed=seed, **kwargs)

    monkeypatch.setattr(fit_module, "QRF", SpyQRF)
    person = _person_rows(20)
    frame = _us_frame(person)
    donor = _donor_table()
    assets = impute_us_scf_financial_assets(person, donor, seed=5, n_estimators=5)
    impute_us_scf_balance_sheet(
        frame.table("person"),
        frame.table("household"),
        frame.table("spm_unit"),
        donor,
        assets,
        seed=5,
        n_estimators=5,
    )
    assert seeds == [5, balance_sheet_model_seed(5)]
    assert balance_sheet_model_seed(5) != 5
    assert balance_sheet_model_seed(5) != balance_sheet_model_seed(6)


@pytest.mark.parametrize(
    ("entity", "column"),
    [("household", "tenure_type"), ("spm_unit", "spm_unit_tenure_type")],
)
def test_balance_sheet_requires_recipient_tenure(entity: str, column: str) -> None:
    person = _person_rows(10)
    frame = _us_frame(person)
    tables = {name: frame.table(name).copy() for name in ("household", "spm_unit")}
    tables[entity] = tables[entity].drop(columns=[column])
    donor = _donor_table()
    with pytest.raises(ValueError, match=column):
        impute_us_scf_balance_sheet(
            frame.table("person"),
            tables["household"],
            tables["spm_unit"],
            donor,
            impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=5),
            seed=0,
            n_estimators=5,
        )


def test_load_donor_reads_the_balance_sheet_and_tenure(tmp_path) -> None:
    raw = _raw_scf_summary()
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    donor = load_scf_2022_financial_asset_donor(path)
    np.testing.assert_allclose(
        donor["scf_other_financial_assets"],
        raw[["cds", "savbnd", "cashli", "othma", "othfin"]].sum(axis=1),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(
        donor["is_homeowner"], (raw["houses"] > 0).astype(float)
    )
    np.testing.assert_array_equal(
        donor["has_mortgage"], (raw["mrthel"] > 0).astype(float)
    )
    liquid = donor[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].sum(axis=1)
    signed = sum(
        sign * donor[column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    np.testing.assert_allclose(donor["net_worth"], liquid + signed, atol=1e-3)


def test_load_donor_refuses_components_that_miss_networth(tmp_path) -> None:
    raw = _raw_scf_summary()
    raw.loc[3, "ccbal"] = raw.loc[3, "ccbal"] + 25.0
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    with pytest.raises(ValueError, match="do not sum to networth"):
        load_scf_2022_financial_asset_donor(path)


def test_with_inputs_writes_asset_and_net_worth_columns() -> None:
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    person = out.table("person")
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        assert column in person.columns
        assert person[column].to_numpy().dtype == np.float64
    assert person["bank_account_assets"].to_numpy().sum() > 0
    household = out.table("household")
    net_worth = household["net_worth"]
    assert net_worth.to_numpy().dtype == np.float64
    assert net_worth.nunique() > 1
    assert (net_worth < 0).any()
    for column in US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS:
        assert household[column].to_numpy().dtype == np.float64
    for column in US_SCF_BALANCE_SHEET_PERSON_OUTPUT_COLUMNS:
        assert person[column].to_numpy().dtype == np.float64
    head = _household_head_mask(person)
    assert (person.loc[~head, "home_equity"] == 0.0).all()
    assert (person.loc[head, "home_equity"] != 0.0).any()
    audit = household.attrs[BALANCE_SHEET_AUDIT_KEY]
    assert audit["seed"] == 42
    assert audit["household_count"] == len(household)
    # The audit's sums close: liquid plus signed components is net worth.
    implied = audit["liquid_sum"] + sum(
        sign * audit["component_sums"][column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    assert implied == pytest.approx(float(net_worth.sum()))
    assert audit["liquid_sum"] == pytest.approx(
        float(person[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].to_numpy().sum())
    )


def test_carry_signal_tolerates_a_single_constant_leaf() -> None:
    # Bond holdings are ~97% zero in the donor: a healthy draw on a small
    # frame can produce an all-zero bond column. That must NOT read as an
    # engine-default surface (per-leaf nonconstancy made pass-through
    # platform-dependent — the #510 CI failure). Only an all-leaves-constant
    # surface forces re-imputation.
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    once = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )

    def _with_person(base, mutate):
        tables = {entity: base.table(entity).copy() for entity in base.entities}
        mutate(tables["person"])
        return Frame(
            tables,
            base.schema,
            {entity: base.weights_for(entity) for entity in base.weighted_entities},
        )

    def _zero_bond(person):
        person["bond_assets"] = 0.0

    degenerate_bond = _with_person(once, _zero_bond)
    twice = with_us_scf_wealth_inputs(
        degenerate_bond, seed=99, time_period=TIME_PERIOD, scf_donor=donor
    )
    np.testing.assert_array_equal(
        degenerate_bond.table("person")["bank_account_assets"].to_numpy(),
        twice.table("person")["bank_account_assets"].to_numpy(),
    )

    def _zero_all(person):
        for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
            person[column] = 0.0

    redrawn = with_us_scf_wealth_inputs(
        _with_person(once, _zero_all),
        seed=99,
        time_period=TIME_PERIOD,
        scf_donor=donor,
    )
    assert redrawn.table("person")["bank_account_assets"].to_numpy().sum() > 0

    def _distinct_constants(person):
        person["bank_account_assets"] = 5.0
        person["stock_assets"] = 3.0
        person["bond_assets"] = 0.0

    # Three DISTINCT constant leaves are still an untrustworthy surface:
    # flattened cross-leaf uniqueness would wave it through.
    reimputed = with_us_scf_wealth_inputs(
        _with_person(once, _distinct_constants),
        seed=99,
        time_period=TIME_PERIOD,
        scf_donor=donor,
    )
    bank = reimputed.table("person")["bank_account_assets"].to_numpy()
    assert np.unique(bank).size >= 2


def test_with_inputs_keeps_assets_and_draws_the_balance_sheet_on_each_call() -> None:
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    once = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    twice = with_us_scf_wealth_inputs(
        once, seed=99, time_period=TIME_PERIOD, scf_donor=donor
    )
    # The leaves carry signal, so a second call (another seed) keeps them; the
    # balance sheet is drawn on every call, on that call's seed.
    np.testing.assert_array_equal(
        once.table("person")["bank_account_assets"].to_numpy(),
        twice.table("person")["bank_account_assets"].to_numpy(),
    )
    assert twice.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]["seed"] == 99
    # The draw is seeded: on the same leaves and seed it writes the same
    # values, so drawing on every call never changes a frame it already drew.
    again = with_us_scf_wealth_inputs(
        once, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    for entity in once.entities:
        pd.testing.assert_frame_equal(
            again.table(entity), once.table(entity), check_exact=True
        )
    assert (
        again.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
        == once.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
    )


def test_with_inputs_reimputes_when_bank_assets_constant() -> None:
    person = _person_rows(60)
    person["bank_account_assets"] = 0.0  # the engine-default landmine
    person["stock_assets"] = 0.0
    person["bond_assets"] = 0.0
    frame = _us_frame(person)
    donor = _donor_table()
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    assert out.table("person")["bank_account_assets"].to_numpy().sum() > 0


def test_with_inputs_sipp_donor_heals_scf_only_surface_and_preserves_audit(
    monkeypatch,
) -> None:
    person = _person_rows(60)
    head_mask = _household_head_mask(person)
    for offset, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS, start=1):
        person[column] = np.where(head_mask, np.arange(len(person)) + offset, 0.0)
    net_worth = np.linspace(10_000.0, 100_000.0, 60)
    net_worth[:6] *= -1.0
    frame = _us_frame(person, household_extra={"net_worth": net_worth})
    calls: list[tuple[int, int]] = []
    scf_donor = _donor_table()

    def fake_blend(
        recipient,
        scf_donor,
        sipp_donor,
        *,
        seed,
        time_period,
        n_estimators=100,
    ):
        del scf_donor, sipp_donor, n_estimators
        calls.append((seed, time_period))
        result = pd.DataFrame(
            {
                column: np.where(head_mask, 100.0 + position, 0.0)
                for position, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
            },
            index=recipient.index,
        )
        carrier, snap, scf = scf_wealth_runtime._blend_source_assignment(
            recipient, seed=seed, time_period=time_period
        )
        result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
            "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
            "seed": seed,
            "time_period": time_period,
            "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
            "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
            "assignment_sha256": scf_wealth_runtime._financial_asset_blend_sha256(
                recipient,
                result,
                head_mask=carrier,
                head_snap_reported=snap,
                head_source_is_scf=scf,
            ),
        }
        return result

    monkeypatch.setattr(
        scf_wealth_runtime,
        "impute_us_sipp_scf_financial_assets",
        fake_blend,
    )
    out = with_us_scf_wealth_inputs(
        frame,
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=scf_donor,
        sipp_donor=pd.DataFrame(),
    )

    assert calls == [(23, TIME_PERIOD)]
    assert out.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]["seed"] == 23
    assert out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["seed"] == 23
    assert (out.table("person").loc[~head_mask, "bank_account_assets"] == 0.0).all()
    repeated = with_us_scf_wealth_inputs(
        out,
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=scf_donor,
        sipp_donor=pd.DataFrame(),
    )
    # The blend is kept (not called again) and the balance sheet, drawn again
    # on the same leaves and seed, is identical.
    assert calls == [(23, TIME_PERIOD)]
    for entity in out.entities:
        pd.testing.assert_frame_equal(
            repeated.table(entity), out.table(entity), check_exact=True
        )
    assert (
        repeated.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
        == out.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
    )


def test_with_inputs_heals_nonfinite_net_worth_without_redrawing_assets() -> None:
    once = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(60)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: once.table(entity).copy() for entity in once.entities}
    original_assets = tables["person"]["bank_account_assets"].to_numpy().copy()
    tables["household"].loc[tables["household"].index[0], "net_worth"] = np.inf
    damaged = Frame(
        tables,
        once.schema,
        {entity: once.weights_for(entity) for entity in once.weighted_entities},
    )

    healed = with_us_scf_wealth_inputs(
        damaged,
        seed=99,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )

    np.testing.assert_array_equal(
        healed.table("person")["bank_account_assets"].to_numpy(), original_assets
    )
    assert np.isfinite(healed.table("household")["net_worth"]).all()
    assert healed.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]["seed"] == 99


@pytest.mark.parametrize("damage", ["audit", "equity", "leaf_scaled", "swapped"])
def test_with_inputs_redraws_a_stale_balance_sheet_without_redrawing_assets(
    damage: str,
) -> None:
    # 200 households, as the gate's own tests use: the donor's 4% bond share
    # can leave a 60-household draw with no bond holder, which the gate fails.
    once = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: once.table(entity).copy() for entity in once.entities}
    if damage == "leaf_scaled":
        # A later stage scales a liquid leaf and keeps the audit.
        tables["person"]["bank_account_assets"] *= 1.5
    if damage == "swapped":
        # Offsetting edits: the net-worth total is unchanged.
        household = tables["household"]
        household.loc[household.index[[0, 1]], "net_worth"] = household[
            "net_worth"
        ].to_numpy()[[1, 0]]
    original_assets = tables["person"]["bank_account_assets"].to_numpy().copy()
    if damage == "audit":
        # A frame from before #49: a direct net-worth draw and no audit.
        tables["household"].attrs.pop(BALANCE_SHEET_AUDIT_KEY)
    if damage == "equity":
        tables["household"] = tables["household"].drop(
            columns=["household_business_assets_equity"]
        )
    stale = Frame(
        tables,
        once.schema,
        {entity: once.weights_for(entity) for entity in once.weighted_entities},
    )
    seed = 42
    healed = with_us_scf_wealth_inputs(
        stale, seed=seed, time_period=TIME_PERIOD, scf_donor=_donor_table()
    )
    assert healed is not stale
    np.testing.assert_array_equal(
        healed.table("person")["bank_account_assets"].to_numpy(), original_assets
    )
    assert healed.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]["seed"] == seed
    for column in US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS:
        assert column in healed.table("household").columns
    assert us_scf_wealth_signal_gate(healed).passed


def test_with_inputs_redraws_when_a_leaf_is_dropped_and_the_audit_kept() -> None:
    once = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: once.table(entity).copy() for entity in once.entities}
    tables["person"] = tables["person"].drop(columns=["bond_assets"])
    assert BALANCE_SHEET_AUDIT_KEY in tables["household"].attrs
    stale = Frame(
        tables,
        once.schema,
        {entity: once.weights_for(entity) for entity in once.weighted_entities},
    )
    healed = with_us_scf_wealth_inputs(
        stale, seed=42, time_period=TIME_PERIOD, scf_donor=_donor_table()
    )
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        assert column in healed.table("person").columns
    gate = us_scf_wealth_signal_gate(healed)
    assert gate.passed, gate.failures


def test_signal_gate_passes_on_imputed_surface() -> None:
    frame = _us_frame(_person_rows(200))
    donor = _donor_table()
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    gate = us_scf_wealth_signal_gate(out)
    assert gate.passed, gate.failures


def test_signal_gate_observes_seeded_sipp_scf_blend(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    base = _us_frame(person)
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        tables["person"][column] = blended[column].to_numpy(dtype=np.float64)
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = dict(
        blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )
    scf_wealth_runtime._write_balance_sheet(
        tables,
        sipp_scf_blend_case["scf_donor"],
        seed=int(sipp_scf_blend_case["seed"]),
        n_estimators=int(sipp_scf_blend_case["n_estimators"]),
    )
    frame = Frame(
        tables,
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )

    gate = us_scf_wealth_signal_gate(frame, require_sipp_blend=True)
    assert gate.passed, gate.failures
    assert gate.details["financial_asset_blend"]["scf_household_count"] > 0
    assert gate.details["financial_asset_blend"]["sipp_household_count"] > 0

    failed_tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    failed_audit = dict(failed_tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    failed_audit["scf_only_bank_low_tail_share"] = failed_audit[
        "blended_bank_low_tail_share"
    ]
    failed_tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = failed_audit
    no_low_tail_gain = Frame(
        failed_tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    failed_gate = us_scf_wealth_signal_gate(
        no_low_tail_gain,
        require_sipp_blend=True,
    )
    assert not failed_gate.passed
    assert any(
        "low-tail share did not increase" in failure for failure in failed_gate.failures
    )


def test_signal_gate_fails_when_columns_missing() -> None:
    frame = _us_frame(_person_rows(4))
    gate = us_scf_wealth_signal_gate(frame)
    assert not gate.passed
    assert any("missing" in f for f in gate.failures)


def test_signal_gate_fails_on_constant_zero_surface() -> None:
    person = _person_rows(20)
    person["bank_account_assets"] = 0.0
    person["stock_assets"] = 0.0
    person["bond_assets"] = 0.0
    person["home_equity"] = 0.0
    frame = _us_frame(
        person,
        household_extra={
            column: np.zeros(20, dtype=np.float64)
            for column in (
                *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
                *US_SCF_BALANCE_SHEET_HOUSEHOLD_OUTPUT_COLUMNS,
            )
        },
    )
    gate = us_scf_wealth_signal_gate(frame)
    assert not gate.passed
    assert any("constant" in f or "nonzero share" in f for f in gate.failures)


def test_signal_gate_requires_signed_net_worth_support() -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    tables["household"]["net_worth"] = (
        np.abs(tables["household"]["net_worth"].to_numpy()) + 1.0
    )
    positive_only = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )

    gate = us_scf_wealth_signal_gate(positive_only)
    assert not gate.passed
    assert any("net_worth negative share" in failure for failure in gate.failures)


@pytest.mark.parametrize(
    "damage",
    [
        "no_audit",
        "net_worth_changed",
        "net_worth_swapped",
        "leaf_scaled",
        "open_sums",
        "totals_shifted",
        "nonfinite_sum",
        "old_schema",
        "business_equity_changed",
        "home_equity_changed",
        "home_equity_moved",
        "zero_to_nan",
        "tenure_changed",
        "mortgage_changed",
        "head_changed",
        "offsetting_business",
        "offsetting_home",
        "offsetting_other_real_estate",
        "offsetting_net_worth",
        "overflow",
        "too_large_for_float",
        "no_audit_nan_equity",
        "renter_head_changed",
        "renter_became_owner",
        "no_audit_nan_liquid",
        "head_column_dropped",
        "selector_relabeled",
        "household_count_wrong",
        "liquid_above_count_wrong",
        "positive_residence_count_wrong",
        "positive_residence_count_low",
        "count_missing",
        "count_boolean",
        "seed_text",
        "seed_negative",
        "unknown_field",
        "unknown_component",
        "sum_text",
        "unsigned_negative",
    ],
)
def test_signal_gate_checks_the_balance_sheet_audit(damage: str) -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    assert us_scf_wealth_signal_gate(out).passed
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    household = tables["household"]
    if damage == "no_audit":
        household.attrs.pop(BALANCE_SHEET_AUDIT_KEY)
        message = "Balance-sheet audit is missing"
    if damage == "net_worth_changed":
        household["net_worth"] = household["net_worth"] * 1.1
        message = "no longer matches its draw"
    if damage == "net_worth_swapped":
        # The total is unchanged, so only a per-household check sees it.
        household.loc[household.index[[0, 1]], "net_worth"] = household[
            "net_worth"
        ].to_numpy()[[1, 0]]
        message = "no longer matches its draw"
    if damage == "leaf_scaled":
        tables["person"]["bank_account_assets"] *= 1.5
        message = "no longer matches its draw"
    if damage == "open_sums":
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["component_sums"] = {
            **audit["component_sums"],
            "scf_credit_card_debt": audit["component_sums"]["scf_credit_card_debt"]
            + 1e9,
        }
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "does not close"
    if damage == "totals_shifted":
        # The audit still closes, but its totals are not the frame's.
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["liquid_sum"] += 1e9
        audit["net_worth_sum"] += 1e9
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "records liquid total"
    if damage == "nonfinite_sum":
        # A NaN would make every closure comparison False, so pass vacuously.
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["component_sums"] = {
            **audit["component_sums"],
            "scf_credit_card_debt": float("nan"),
        }
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "a sum is nonfinite"
    if damage == "old_schema":
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["schema_version"] = 1
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "another audit schema"
    if damage == "business_equity_changed":
        household.loc[household.index[0], "household_business_assets_equity"] += 1.0
        message = "no longer matches its draw"
    person = tables["person"]
    heads = _household_head_mask(person)
    held = np.flatnonzero(heads & (person["home_equity"].to_numpy() > 0))
    assert held.size
    head_row = person.index[held[0]]
    partner_row = person.index[
        np.flatnonzero(
            ~heads
            & (
                person["person_household_id"].to_numpy()
                == person.loc[head_row, "person_household_id"]
            )
        )[0]
    ]
    if damage == "home_equity_changed":
        person.loc[head_row, "home_equity"] *= 2.0
        message = "no longer matches its draw"
    if damage == "home_equity_moved":
        # The household total is unchanged; only a per-person check sees it.
        person.loc[partner_row, "home_equity"] = person.loc[head_row, "home_equity"]
        person.loc[head_row, "home_equity"] = 0.0
        message = "not their household's householder"
    if damage == "zero_to_nan":
        assert person.loc[partner_row, "home_equity"] == 0.0
        person.loc[partner_row, "home_equity"] = np.nan
        message = "home_equity: 1 nonfinite"
    if damage == "tenure_changed":
        # A later stage makes an owner household with home equity rent.
        household_id = person.loc[head_row, "person_household_id"]
        unit_id = person.loc[head_row, "person_spm_unit_id"]
        household["tenure_type"] = household["tenure_type"].astype(object)
        household.loc[household["household_id"] == household_id, "tenure_type"] = (
            "RENTED"
        )
        unit = tables["spm_unit"]
        unit["spm_unit_tenure_type"] = unit["spm_unit_tenure_type"].astype(object)
        unit.loc[unit["spm_unit_id"] == unit_id, "spm_unit_tenure_type"] = "RENTER"
        message = "tenure_type is not an owner's"
    if damage == "mortgage_changed":
        # A later stage says a mortgaged householder owns outright; the sheet
        # was drawn with a mortgage, and the owner flag alone cannot see it.
        unit = tables["spm_unit"]
        unit["spm_unit_tenure_type"] = unit["spm_unit_tenure_type"].astype(object)
        mortgaged = np.flatnonzero(
            unit["spm_unit_tenure_type"].to_numpy() == "OWNER_WITH_MORTGAGE"
        )
        assert mortgaged.size
        unit.loc[unit.index[mortgaged[0]], "spm_unit_tenure_type"] = (
            "OWNER_WITHOUT_MORTGAGE"
        )
        message = "no longer matches its draw"
    if damage == "head_changed":
        # A later stage names the partner householder; the home equity still
        # sits on the person the sheet was drawn for.
        person["is_household_head"] = person["is_household_head"].astype(bool)
        person.loc[head_row, "is_household_head"] = False
        person.loc[partner_row, "is_household_head"] = True
        message = "not their household's householder"
    if damage == "offsetting_net_worth":
        # The audit still closes, and its liquid and equity totals are the
        # frame's, but its net worth is not.
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        sums = dict(audit["component_sums"])
        sums["scf_retirement_assets"] += 1e9
        audit["component_sums"] = sums
        audit["net_worth_sum"] += 1e9
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "records net-worth total"
    if damage == "too_large_for_float":
        # float() raises OverflowError; the gate reports it, not raises it.
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["liquid_sum"] = 10**400
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "cannot be verified"
    if damage.startswith("offsetting_") and damage != "offsetting_net_worth":
        # The audit still closes, and its liquid and net-worth totals are the
        # frame's, but the component sum behind one shipped equity is not.
        moved, message = {
            "offsetting_business": ("scf_business_equity", "business-equity total"),
            "offsetting_home": ("scf_primary_residence_value", "home-equity total"),
            "offsetting_other_real_estate": (
                "scf_other_residential_real_estate_value",
                "other real-estate equity total",
            ),
        }[damage]
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        sums = dict(audit["component_sums"])
        sums[moved] += 1e9
        sums["scf_retirement_assets"] -= 1e9
        audit["component_sums"] = sums
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
    if damage == "overflow":
        # Each sum is finite; their total overflows to infinity.
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["component_sums"] = {
            **audit["component_sums"],
            "scf_retirement_assets": 1e308,
            "scf_other_nonfinancial_assets": 1e308,
        }
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "does not close"
    if damage == "no_audit_nan_equity":
        # An H5 readback has no audit; its outputs are still checked.
        household.attrs.pop(BALANCE_SHEET_AUDIT_KEY)
        household.loc[household.index[0], "household_business_assets_equity"] = np.nan
        message = "household_business_assets_equity: 1 nonfinite"
    if damage == "no_audit_nan_liquid":
        # A non-householder's leaf is 0; NaN there moves no share band.
        household.attrs.pop(BALANCE_SHEET_AUDIT_KEY)
        flags = person["is_household_head"].astype(bool).to_numpy()
        person.loc[person.index[~flags][0], "bank_account_assets"] = np.nan
        message = "bank_account_assets: 1 nonfinite"
    if damage == "head_column_dropped":
        # Every householder here is on line 1, so the line-number rule finds
        # the same people and the digest still matches; only the head rule
        # tells the two apart.
        tables["person"] = person.drop(columns="is_household_head")
        message = "the frame now gives 'A_LINENO'"
    if damage == "selector_relabeled":
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["head_selector"] = "A_LINENO"
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "the frame now gives 'is_household_head'"
    for damage_name, key, value, expected in (
        ("household_count_wrong", "household_count", 0, "records household_count 0"),
        (
            "liquid_above_count_wrong",
            "liquid_above_net_worth_count",
            -1,
            "records liquid_above_net_worth_count -1",
        ),
        (
            "positive_residence_count_wrong",
            "positive_residence_value_count",
            len(household) + 1,
            "outside [",
        ),
        (
            # Below the households with positive home_equity: the fixture's
            # owner householders draw positive equity.
            "positive_residence_count_low",
            "positive_residence_value_count",
            0,
            "outside [",
        ),
        (
            "count_boolean",
            "household_count",
            True,
            "['household_count'] missing or not integers",
        ),
    ):
        if damage == damage_name:
            audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
            audit[key] = value
            household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
            message = expected
    if damage == "count_missing":
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit.pop("positive_residence_value_count")
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "['positive_residence_value_count'] missing"
    # The gate publishes the audit whole, so each field is typed, no field
    # the draw does not write is admitted, and a sum the draw writes
    # nonnegative stays so.
    if damage in {"seed_text", "seed_negative", "unknown_field", "sum_text"}:
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        key, value, message = {
            "seed_text": ("seed", "not-a-seed", "no nonnegative integer seed"),
            "seed_negative": ("seed", -1, "no nonnegative integer seed"),
            "unknown_field": (
                "net_worth_median",
                0.0,
                "fields this stage does not write",
            ),
            "sum_text": (
                "liquid_sum",
                str(audit["liquid_sum"]),
                "['liquid_sum'] are not real numbers",
            ),
        }[damage]
        audit[key] = value
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
    if damage == "unknown_component":
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        audit["component_sums"] = {**audit["component_sums"], "scf_boats": 0.0}
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "not one sum per component"
    if damage == "unsigned_negative":
        # Closure and every total the frame ties still agree.
        audit = dict(household.attrs[BALANCE_SHEET_AUDIT_KEY])
        sums = dict(audit["component_sums"])
        sums["scf_other_financial_assets"] += sums["scf_retirement_assets"] + 1.0
        sums["scf_retirement_assets"] = -1.0
        audit["component_sums"] = sums
        household.attrs[BALANCE_SHEET_AUDIT_KEY] = audit
        message = "negative sums for unsigned components ['scf_retirement_assets']"
    if damage.startswith("renter_"):
        # A renter household holds no home equity, so no placement check
        # fires on it; only the digest's householder and owner bits bind it.
        renter = household.loc[
            household["tenure_type"].astype(str) == "RENTED", "household_id"
        ].to_numpy()[0]
        rows = person.index[person["person_household_id"].to_numpy() == renter]
        assert len(rows) == 2
        assert (person.loc[rows, "home_equity"] == 0.0).all()
        if damage == "renter_head_changed":
            flags = person["is_household_head"].astype(bool)
            flags.loc[rows] = ~flags.loc[rows]
            person["is_household_head"] = flags
        else:
            household["tenure_type"] = household["tenure_type"].astype(object)
            household.loc[household["household_id"] == renter, "tenure_type"] = (
                "OWNED_WITH_MORTGAGE"
            )
        message = "no longer matches its draw"
    damaged = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    if damage == "no_audit":
        # The H5 writer drops attrs, so only the stage's own frame (the build
        # passes require_sipp_blend) must carry the audit.
        assert us_scf_wealth_signal_gate(damaged).passed
    else:
        # A present audit is checked whether or not the blend is required.
        assert not us_scf_wealth_signal_gate(damaged).passed
    gate = us_scf_wealth_signal_gate(damaged, require_sipp_blend=True)
    assert not gate.passed
    assert any(message in failure for failure in gate.failures), gate.failures


def test_summary_reports_shares_and_bands() -> None:
    frame = _us_frame(_person_rows(200))
    out = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=_donor_table()
    )
    summary = us_scf_wealth_summary(out)
    assert 0.0 <= summary["bank_account_assets_nonzero_share"] <= 1.0
    assert "bank_nonzero_share_band" in summary
    assert summary["unique_counts"]["bank_account_assets"] >= 2
    assert summary["net_worth_unique_count"] >= 2
    assert 0.0 < summary["net_worth_negative_share"] < 1.0
    assert 0.0 < summary["net_worth_positive_share"] < 1.0
    assert summary["balance_sheet"]["seed"] == 42
    assert 0.0 <= summary["liquid_above_net_worth_share"] <= 1.0


def _digest(payload: bytes) -> str:
    from microcosm.build.us_runtime.scf_wealth import _sha256_hexdigest

    return _sha256_hexdigest(payload)


def _cache_tree(root) -> dict[str, object]:
    """Every entry under a cache root, by its path relative to the root.

    A file maps to its bytes, a folder to ``"<folder>"``, a symbolic link to
    ``("<link>", its target)`` and anything else to ``"<other>"``. Links are
    listed, not followed, so an added empty folder or dangling link shows.
    """

    import os

    tree: dict[str, object] = {}
    for top, folders, files in os.walk(root):
        for name in folders + files:
            path = os.path.join(top, name)
            key = os.path.relpath(path, root)
            if os.path.islink(path):
                tree[key] = ("<link>", os.readlink(path))
            elif os.path.isdir(path):
                tree[key] = "<folder>"
            elif os.path.isfile(path):
                with open(path, "rb") as stream:
                    tree[key] = stream.read()
            else:
                tree[key] = "<other>"
    return tree


def _refuse_network(monkeypatch) -> None:
    import urllib.request

    def refuse(*args, **kwargs):
        raise AssertionError("the fetch went to the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def _serve_zip(monkeypatch, member: str, member_bytes: bytes) -> bytes:
    """Make ``urllib.request.urlopen`` serve a zip holding one member."""

    import io
    import urllib.request
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, member_bytes)
    payload = buffer.getvalue()

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Response(payload))
    return payload


def test_fetch_returns_a_matching_copy_in_its_folder_without_network(
    tmp_path, monkeypatch
) -> None:
    folder_copy = tmp_path / _digest(b"pinned member") / "rscfp2022.dta"
    folder_copy.parent.mkdir()
    folder_copy.write_bytes(b"pinned member")
    _refuse_network(monkeypatch)

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=_digest(b"pinned member"),
        expected_zip_sha256=None,
    )

    assert result == folder_copy
    assert _cache_tree(tmp_path) == {
        _digest(b"pinned member"): "<folder>",
        f"{_digest(b'pinned member')}/rscfp2022.dta": b"pinned member",
    }


def test_fetch_copies_a_matching_member_from_the_earlier_layout(
    tmp_path, monkeypatch
) -> None:
    # A machine that cached the pinned member at <root>/rscfp2022.dta before
    # the folders gets the folder path back, with no download, and keeps the
    # earlier file as it was.
    earlier = tmp_path / "rscfp2022.dta"
    earlier.write_bytes(b"pinned member")
    before = earlier.stat()
    _refuse_network(monkeypatch)

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=_digest(b"pinned member"),
        expected_zip_sha256=None,
    )

    assert result == tmp_path / _digest(b"pinned member") / "rscfp2022.dta"
    assert _cache_tree(tmp_path) == {
        "rscfp2022.dta": b"pinned member",
        _digest(b"pinned member"): "<folder>",
        f"{_digest(b'pinned member')}/rscfp2022.dta": b"pinned member",
    }
    after = earlier.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_fetch_downloads_a_reissue_into_its_own_folder(tmp_path, monkeypatch) -> None:
    # The member pinned before a reissue, cached in both layouts, stays where
    # it is; the reissue goes to a folder of its own.
    (tmp_path / "rscfp2022.dta").write_bytes(b"the member before the reissue")
    older = tmp_path / _digest(b"the member before the reissue") / "rscfp2022.dta"
    older.parent.mkdir()
    older.write_bytes(b"the member before the reissue")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=_digest(b"the reissue"),
        expected_zip_sha256=_digest(payload),
    )

    assert result == tmp_path / _digest(b"the reissue") / "rscfp2022.dta"
    assert _cache_tree(tmp_path) == {
        "rscfp2022.dta": b"the member before the reissue",
        _digest(b"the member before the reissue"): "<folder>",
        f"{_digest(b'the member before the reissue')}/rscfp2022.dta": (
            b"the member before the reissue"
        ),
        _digest(b"the reissue"): "<folder>",
        f"{_digest(b'the reissue')}/rscfp2022.dta": b"the reissue",
    }


def test_fetch_replaces_a_damaged_copy_in_the_member_s_folder(
    tmp_path, monkeypatch
) -> None:
    # The folder's name is not trusted: a copy there with other bytes, such as
    # one cut short, is downloaded again and replaced.
    folder_copy = tmp_path / _digest(b"the reissue") / "rscfp2022.dta"
    folder_copy.parent.mkdir()
    folder_copy.write_bytes(b"the reis")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=_digest(b"the reissue"),
        expected_zip_sha256=_digest(payload),
    )

    assert result == folder_copy
    assert _cache_tree(tmp_path) == {
        _digest(b"the reissue"): "<folder>",
        f"{_digest(b'the reissue')}/rscfp2022.dta": b"the reissue",
    }


def test_fetch_without_a_member_pin_downloads_and_caches_by_the_member_s_digest(
    tmp_path, monkeypatch
) -> None:
    (tmp_path / "rscfp2022.dta").write_bytes(b"some cached member")
    _serve_zip(monkeypatch, "rscfp2022.dta", b"whatever the Fed serves")

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=None,
        expected_zip_sha256=None,
    )

    assert result == (tmp_path / _digest(b"whatever the Fed serves") / "rscfp2022.dta")
    assert _cache_tree(tmp_path) == {
        "rscfp2022.dta": b"some cached member",
        _digest(b"whatever the Fed serves"): "<folder>",
        f"{_digest(b'whatever the Fed serves')}/rscfp2022.dta": (
            b"whatever the Fed serves"
        ),
    }


def test_fetch_defaults_to_the_module_pins() -> None:
    import inspect

    from microcosm.build.us_runtime import scf_wealth

    parameters = inspect.signature(fetch_scf_2022_summary_extract).parameters
    assert parameters["expected_member_sha256"].default == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    )
    assert parameters["expected_zip_sha256"].default == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256
    )


class _HalfWriter:
    """A stream that writes half of what it is given, then fails."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._stream.close()
        return False

    def write(self, payload: bytes) -> int:
        self._stream.write(payload[: len(payload) // 2])
        self._stream.flush()
        raise OSError("injected: the write stopped halfway")

    def flush(self) -> None:
        self._stream.flush()

    def fileno(self) -> int:
        return self._stream.fileno()


@pytest.mark.parametrize("failing", ["stream-write", "fsync", "publish"])
def test_install_failure_leaves_the_earlier_copy_and_no_temporary_file(
    tmp_path, monkeypatch, failing: str
) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import _install_scf_member

    folder_copy = tmp_path / _digest(b"new member") / "rscfp2022.dta"
    folder_copy.parent.mkdir()
    folder_copy.write_bytes(b"new mem")
    real_fdopen = os.fdopen

    def half_writer(fd, *args, **kwargs):
        return _HalfWriter(real_fdopen(fd, *args, **kwargs))

    def fail_fsync(fd):
        raise OSError("injected: fsync failed after a complete write")

    def fail_publish(src, dst, *args, **kwargs):
        raise OSError("injected: publish failed")

    if failing == "stream-write":
        monkeypatch.setattr(os, "fdopen", half_writer)
    elif failing == "fsync":
        monkeypatch.setattr(os, "fsync", fail_fsync)
    else:
        monkeypatch.setattr(os, "replace", fail_publish)

    with pytest.raises(OSError, match="injected"):
        _install_scf_member(tmp_path, "rscfp2022.dta", b"new member")

    assert _cache_tree(tmp_path) == {
        _digest(b"new member"): "<folder>",
        f"{_digest(b'new member')}/rscfp2022.dta": b"new mem",
    }


def test_install_fails_on_a_folder_at_the_member_s_path(tmp_path) -> None:
    from microcosm.build.us_runtime.scf_wealth import _install_scf_member

    in_the_way = tmp_path / _digest(b"new member") / "rscfp2022.dta"
    in_the_way.mkdir(parents=True)
    (in_the_way / "something").write_bytes(b"kept")

    with pytest.raises(OSError):
        _install_scf_member(tmp_path, "rscfp2022.dta", b"new member")

    assert _cache_tree(tmp_path) == {
        _digest(b"new member"): "<folder>",
        f"{_digest(b'new member')}/rscfp2022.dta": "<folder>",
        f"{_digest(b'new member')}/rscfp2022.dta/something": b"kept",
    }


@pytest.mark.parametrize("bad", ["zip", "member"])
def test_fetch_leaves_the_cache_as_it_was_when_a_download_fails_its_pin(
    tmp_path, monkeypatch, bad: str
) -> None:
    (tmp_path / "rscfp2022.dta").write_bytes(b"an older member")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"a changed file")

    with pytest.raises(ValueError, match="failed sha-256 verification"):
        fetch_scf_2022_summary_extract(
            cache_dir=tmp_path,
            expected_member_sha256=(
                _digest(b"a changed file")
                if bad == "zip"
                else _digest(b"the pinned member")
            ),
            expected_zip_sha256=(
                _digest(b"another zip") if bad == "zip" else _digest(payload)
            ),
        )

    assert _cache_tree(tmp_path) == {"rscfp2022.dta": b"an older member"}


@pytest.mark.parametrize("bad", ["zip", "member"])
def test_fetch_creates_no_cache_folder_when_a_download_fails_its_pin(
    tmp_path, monkeypatch, bad: str
) -> None:
    root = tmp_path / "cache"
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"a changed file")

    with pytest.raises(ValueError, match="failed sha-256 verification"):
        fetch_scf_2022_summary_extract(
            cache_dir=root,
            expected_member_sha256=(
                _digest(b"a changed file")
                if bad == "zip"
                else _digest(b"the pinned member")
            ),
            expected_zip_sha256=(
                _digest(b"another zip") if bad == "zip" else _digest(payload)
            ),
        )

    assert not root.exists()


@pytest.mark.parametrize("link_to", ["the cache root", "another folder"])
def test_fetch_refuses_a_digest_folder_that_is_a_symbolic_link(
    tmp_path, monkeypatch, link_to: str
) -> None:
    # A link at <root>/<digest> must not redirect the install: pointed at the
    # root, it would replace the earlier layout's <root>/rscfp2022.dta.
    import os

    root = tmp_path / "cache"
    root.mkdir()
    (root / "rscfp2022.dta").write_bytes(b"the member before the reissue")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "rscfp2022.dta").write_bytes(b"another folder's file")
    target = root if link_to == "the cache root" else elsewhere
    os.symlink(target, root / _digest(b"the reissue"), target_is_directory=True)
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    with pytest.raises(OSError, match="not a plain folder"):
        fetch_scf_2022_summary_extract(
            cache_dir=root,
            expected_member_sha256=_digest(b"the reissue"),
            expected_zip_sha256=_digest(payload),
        )

    assert sorted(os.listdir(root)) == sorted(
        ["rscfp2022.dta", _digest(b"the reissue")]
    )
    assert (root / "rscfp2022.dta").read_bytes() == b"the member before the reissue"
    assert os.listdir(elsewhere) == ["rscfp2022.dta"]
    assert (elsewhere / "rscfp2022.dta").read_bytes() == b"another folder's file"


def test_lookup_does_not_follow_a_digest_folder_that_is_a_symbolic_link(
    tmp_path,
) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import _cached_scf_member

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "rscfp2022.dta").write_bytes(b"pinned member")
    root = tmp_path / "cache"
    root.mkdir()
    os.symlink(elsewhere, root / _digest(b"pinned member"), target_is_directory=True)

    assert _cached_scf_member(root, "rscfp2022.dta", _digest(b"pinned member")) is None


def test_lookup_raises_when_a_matching_earlier_copy_cannot_be_installed(
    tmp_path,
) -> None:
    # Step 2 of the lookup installs a matching earlier-layout copy. A link at
    # <root>/<digest> makes that install refuse, and the lookup passes the
    # error on rather than reporting no copy.
    import os

    from microcosm.build.us_runtime.scf_wealth import _cached_scf_member

    root = tmp_path / "cache"
    root.mkdir()
    (root / "rscfp2022.dta").write_bytes(b"pinned member")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    os.symlink(elsewhere, root / _digest(b"pinned member"), target_is_directory=True)
    before = _cache_tree(tmp_path)

    with pytest.raises(OSError, match="not a plain folder"):
        _cached_scf_member(root, "rscfp2022.dta", _digest(b"pinned member"))

    assert _cache_tree(tmp_path) == before


_NOT_A_FOLDER = ["a link to another folder", "a dangling link", "a file"]


def _cache_root_holding(tmp_path, in_place: str):
    """``tmp_path / "cache"`` made into ``in_place``, beside a folder it may name."""

    import os

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "rscfp2022.dta").write_bytes(b"another folder's file")
    root = tmp_path / "cache"
    if in_place == "a link to another folder":
        os.symlink(elsewhere, root, target_is_directory=True)
    elif in_place == "a dangling link":
        os.symlink(tmp_path / "nowhere", root, target_is_directory=True)
    else:
        root.write_bytes(b"a file where the cache root goes")
    return root


@pytest.mark.parametrize("member_pin", ["pinned", "none"])
@pytest.mark.parametrize("in_place", _NOT_A_FOLDER)
def test_fetch_refuses_a_cache_root_that_is_not_a_plain_folder(
    tmp_path, monkeypatch, in_place: str, member_pin: str
) -> None:
    # Round 2: a link at the cache root itself redirected the install into the
    # link's target. The fetch now refuses such a root before it downloads,
    # with or without a member pin. The install's own refusal, which is what
    # keeps a write out of the link's target, is tested on its own below.
    root = _cache_root_holding(tmp_path, in_place)
    before = _cache_tree(tmp_path)
    _refuse_network(monkeypatch)

    with pytest.raises(OSError, match="not a plain folder"):
        fetch_scf_2022_summary_extract(
            cache_dir=root,
            expected_member_sha256=(
                _digest(b"the reissue") if member_pin == "pinned" else None
            ),
            expected_zip_sha256=None,
        )

    assert _cache_tree(tmp_path) == before


@pytest.mark.parametrize("in_place", _NOT_A_FOLDER)
def test_install_refuses_a_cache_root_that_is_not_a_plain_folder(
    tmp_path, in_place: str
) -> None:
    from microcosm.build.us_runtime.scf_wealth import _install_scf_member

    root = _cache_root_holding(tmp_path, in_place)
    before = _cache_tree(tmp_path)

    with pytest.raises(OSError, match="not a plain folder"):
        _install_scf_member(root, "rscfp2022.dta", b"the reissue")

    assert _cache_tree(tmp_path) == before


def test_fetch_keeps_the_error_for_a_file_above_the_cache_root(
    tmp_path, monkeypatch
) -> None:
    # The early check refuses only a root that is there and not a folder. A
    # file above the root makes lstat fail, and that error passes through
    # unchanged, before any download.
    (tmp_path / "a-file").write_bytes(b"a file where a folder goes")
    before = _cache_tree(tmp_path)
    _refuse_network(monkeypatch)

    with pytest.raises(NotADirectoryError) as raised:
        fetch_scf_2022_summary_extract(
            cache_dir=tmp_path / "a-file" / "cache",
            expected_member_sha256=_digest(b"the reissue"),
            expected_zip_sha256=None,
        )

    assert "not a plain folder" not in str(raised.value)
    assert _cache_tree(tmp_path) == before


def test_fetch_creates_a_missing_cache_folder_and_the_folders_above_it(
    tmp_path, monkeypatch
) -> None:
    root = tmp_path / "a" / "b" / "cache"
    digest = _digest(b"the reissue")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    result = fetch_scf_2022_summary_extract(
        cache_dir=root,
        expected_member_sha256=digest,
        expected_zip_sha256=_digest(payload),
    )

    assert result == root / digest / "rscfp2022.dta"
    assert _cache_tree(tmp_path) == {
        "a": "<folder>",
        "a/b": "<folder>",
        "a/b/cache": "<folder>",
        f"a/b/cache/{digest}": "<folder>",
        f"a/b/cache/{digest}/rscfp2022.dta": b"the reissue",
    }


def test_fetch_follows_links_in_the_folders_above_the_cache_root(
    tmp_path, monkeypatch
) -> None:
    # The docstrings say links above the cache folder are followed. pytest's
    # tmp_path has none, so no other test passes through one.
    import os

    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "via", target_is_directory=True)
    root = tmp_path / "via" / "cache"
    digest = _digest(b"the reissue")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    installed = fetch_scf_2022_summary_extract(
        cache_dir=root,
        expected_member_sha256=digest,
        expected_zip_sha256=_digest(payload),
    )
    _refuse_network(monkeypatch)
    found = fetch_scf_2022_summary_extract(
        cache_dir=root,
        expected_member_sha256=digest,
        expected_zip_sha256=None,
    )

    assert installed == found == root / digest / "rscfp2022.dta"
    assert (tmp_path / "real" / "cache" / digest / "rscfp2022.dta").read_bytes() == (
        b"the reissue"
    )


def test_fetch_replaces_an_unreadable_copy_in_the_member_s_folder(
    tmp_path, monkeypatch
) -> None:
    # A copy the lookup cannot open counts as missing: the fetch downloads
    # the member again and replaces it.
    import os

    digest = _digest(b"the reissue")
    copy = tmp_path / digest / "rscfp2022.dta"
    copy.parent.mkdir()
    copy.write_bytes(b"the reissue")
    copy.chmod(0)
    try:
        os.close(os.open(copy, os.O_RDONLY))
    except PermissionError:
        pass
    else:
        pytest.skip("this process can open a file that has no permissions")
    payload = _serve_zip(monkeypatch, "rscfp2022.dta", b"the reissue")

    result = fetch_scf_2022_summary_extract(
        cache_dir=tmp_path,
        expected_member_sha256=digest,
        expected_zip_sha256=_digest(payload),
    )

    assert result == copy
    assert copy.read_bytes() == b"the reissue"


def test_cache_folder_that_can_be_searched_but_not_read_is_not_used(
    tmp_path,
) -> None:
    # The lookup and the install open the cache folder for reading, so a
    # folder this process may search but not read holds no copy, and the
    # install into it fails. The fetch docstrings say a cache folder must
    # be readable.
    import os

    from microcosm.build.us_runtime.scf_wealth import (
        _cached_scf_member,
        _install_scf_member,
    )

    digest = _digest(b"pinned member")
    root = tmp_path / "cache"
    (root / digest).mkdir(parents=True)
    (root / digest / "rscfp2022.dta").write_bytes(b"pinned member")
    root.chmod(0o300)
    try:
        try:
            os.close(os.open(root, os.O_RDONLY | os.O_DIRECTORY))
        except PermissionError:
            pass
        else:
            pytest.skip("this process can read a folder that has no read bit")
        assert _cached_scf_member(root, "rscfp2022.dta", digest) is None
        with pytest.raises(PermissionError):
            _install_scf_member(root, "rscfp2022.dta", b"another member")
    finally:
        root.chmod(0o700)


def test_lookup_finds_no_copy_under_a_cache_root_that_is_a_symbolic_link(
    tmp_path,
) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import _cached_scf_member

    elsewhere = tmp_path / "elsewhere"
    (elsewhere / _digest(b"pinned member")).mkdir(parents=True)
    (elsewhere / _digest(b"pinned member") / "rscfp2022.dta").write_bytes(
        b"pinned member"
    )
    (elsewhere / "rscfp2022.dta").write_bytes(b"pinned member")
    root = tmp_path / "cache"
    os.symlink(elsewhere, root, target_is_directory=True)
    before = _cache_tree(tmp_path)

    assert _cached_scf_member(root, "rscfp2022.dta", _digest(b"pinned member")) is None
    assert _cache_tree(tmp_path) == before


@pytest.mark.parametrize("where", ["its folder", "the earlier layout"])
def test_lookup_does_not_follow_a_member_that_is_a_symbolic_link(
    tmp_path, where: str
) -> None:
    import os

    from microcosm.build.us_runtime.scf_wealth import _cached_scf_member

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "rscfp2022.dta").write_bytes(b"pinned member")
    root = tmp_path / "cache"
    root.mkdir()
    if where == "its folder":
        folder = root / _digest(b"pinned member")
        folder.mkdir()
        os.symlink(elsewhere / "rscfp2022.dta", folder / "rscfp2022.dta")
    else:
        os.symlink(elsewhere / "rscfp2022.dta", root / "rscfp2022.dta")
    before = _cache_tree(tmp_path)

    assert _cached_scf_member(root, "rscfp2022.dta", _digest(b"pinned member")) is None
    assert _cache_tree(tmp_path) == before


@pytest.mark.parametrize("what", ["a folder", "a named pipe"])
def test_lookup_skips_a_member_that_is_not_a_regular_file(tmp_path, what: str) -> None:
    # Neither may raise, and a named pipe with no writer must not make the
    # lookup wait for one.
    import os
    import threading

    from microcosm.build.us_runtime.scf_wealth import _cached_scf_member

    root = tmp_path / "cache"
    member = root / _digest(b"pinned member") / "rscfp2022.dta"
    member.parent.mkdir(parents=True)
    if what == "a folder":
        member.mkdir()
    else:
        os.mkfifo(member)
    found = []

    def look() -> None:
        found.append(
            _cached_scf_member(root, "rscfp2022.dta", _digest(b"pinned member"))
        )

    lookup = threading.Thread(target=look, daemon=True)
    lookup.start()
    lookup.join(timeout=10)
    if lookup.is_alive():
        # Hold a writer open while the thread finishes, so a late open is
        # released too, then fail.
        keep = (
            os.open(member, os.O_RDWR | os.O_NONBLOCK) if what != "a folder" else None
        )
        lookup.join(timeout=10)
        if keep is not None:
            os.close(keep)
        pytest.fail(
            "the lookup had not returned after 10 s (a named pipe with no "
            "writer may have blocked it)"
        )
    assert found == [None]


def test_lookup_reads_the_folder_it_opened(tmp_path, monkeypatch) -> None:
    # Round 2 found that the lookup checked <root>/<digest> for a link and
    # then read the member by path. This test pins the fix: right after the
    # lookup opens the folder by name, the folder is swapped for a link to a
    # matching copy. The lookup must read through the handle it opened, whose
    # copy is damaged. The swap keys on that open, so a lookup that never
    # opens the folder by name fails on the `swapped` check, not on the read.
    import os

    from microcosm.build.us_runtime.scf_wealth import _cached_scf_member

    digest = _digest(b"pinned member")
    root = tmp_path / "cache"
    (root / digest).mkdir(parents=True)
    (root / digest / "rscfp2022.dta").write_bytes(b"a damaged copy")
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "rscfp2022.dta").write_bytes(b"pinned member")
    real_open = os.open
    swapped = []

    def open_then_swap(path, flags, *args, **kwargs):
        handle = real_open(path, flags, *args, **kwargs)
        named = os.path.basename(os.fspath(path))
        if named == digest and flags & os.O_DIRECTORY and not swapped:
            os.rename(root / digest, root / "opened")
            os.symlink(decoy, root / digest, target_is_directory=True)
            swapped.append(True)
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", open_then_swap)
        result = _cached_scf_member(root, "rscfp2022.dta", digest)

    assert swapped == [True]
    assert result is None


@pytest.mark.parametrize("injected", ["EMFILE", "ELOOP", "ENOTDIR"])
def test_install_keeps_the_error_unless_a_link_or_a_file_is_in_the_folder_s_place(
    tmp_path, monkeypatch, injected: str
) -> None:
    # Only a link or a file in the folder's place gets the "not a plain
    # folder" message; any other failure keeps its own error. A real link
    # gives ENOTDIR on macOS and current Linux, so ELOOP, which older Linux
    # kernels give, is injected here.
    import errno
    import os

    from microcosm.build.us_runtime.scf_wealth import _install_scf_member

    digest = _digest(b"new member")
    error_number = getattr(errno, injected)
    real_open = os.open

    def fail_on_the_digest_folder(path, flags, *args, **kwargs):
        named = os.path.basename(os.fspath(path))
        if named == digest and flags & os.O_DIRECTORY:
            raise OSError(error_number, f"injected: {injected}")
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", fail_on_the_digest_folder)
        with pytest.raises(OSError) as raised:
            _install_scf_member(tmp_path / "cache", "rscfp2022.dta", b"new member")

    assert raised.value.errno == error_number
    assert ("not a plain folder" in str(raised.value)) == (injected != "EMFILE")


@pytest.mark.parametrize(
    "case", ["the install", "the lookup's member folder", "the lookup's earlier layout"]
)
def test_cache_works_in_the_root_folder_it_opened(
    tmp_path, monkeypatch, case: str
) -> None:
    # Right after the cache root is opened by name, it is moved aside and a
    # link to a decoy is put in its place. Everything below the root is then
    # reached through the handle that was opened: the install writes into
    # the moved folder, and the lookup reads the moved folder's damaged copy,
    # not the decoy's matching one.
    import os

    from microcosm.build.us_runtime.scf_wealth import (
        _cached_scf_member,
        _install_scf_member,
    )

    digest = _digest(b"pinned member")
    root = tmp_path / "cache"
    root.mkdir()
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    if case == "the lookup's member folder":
        (root / digest).mkdir()
        (root / digest / "rscfp2022.dta").write_bytes(b"a damaged copy")
        (decoy / digest).mkdir()
        (decoy / digest / "rscfp2022.dta").write_bytes(b"pinned member")
    elif case == "the lookup's earlier layout":
        (root / "rscfp2022.dta").write_bytes(b"a damaged copy")
        (decoy / "rscfp2022.dta").write_bytes(b"pinned member")
    decoy_before = _cache_tree(decoy)
    real_open = os.open
    swapped = []

    def open_then_swap(path, flags, *args, **kwargs):
        handle = real_open(path, flags, *args, **kwargs)
        opens_the_root = (
            os.fspath(path) == os.fspath(root)
            and kwargs.get("dir_fd") is None
            and flags & os.O_DIRECTORY
        )
        if opens_the_root and not swapped:
            os.rename(root, tmp_path / "opened")
            os.symlink(decoy, root, target_is_directory=True)
            swapped.append(True)
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", open_then_swap)
        if case == "the install":
            _install_scf_member(root, "rscfp2022.dta", b"pinned member")
        else:
            result = _cached_scf_member(root, "rscfp2022.dta", digest)

    assert swapped == [True]
    assert _cache_tree(decoy) == decoy_before
    if case == "the install":
        opened = tmp_path / "opened" / digest / "rscfp2022.dta"
        assert opened.read_bytes() == b"pinned member"
    else:
        assert result is None


def test_summary_extract_pins_factor_and_manifest_artifact() -> None:
    # microcosm#1368: the Fed replaced scfp2022s.zip on 2026-10-09 with a file
    # in 2025 dollars and reissued it on 2026-11-18; the member pinned before
    # the reissue and the original 2022-dollar member stay readable by name.
    from microcosm.build.us_runtime import scf_wealth

    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256 == (
        "474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256 == (
        "ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256 == (
        "6ff73d5206ed9344a955ba66f8edee2d9f74297188f03e823346413cfacfc4e0"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256 == (
        "6b8dd2d935a76ed225ddebc80fb2db22a467f0c80d9a1acaa67b4584aa4bafd1"
    )
    assert scf_wealth.SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR == 4789 / 4376
    manifest_artifact = next(
        artifact
        for artifact in us_scf_wealth_stage_spec().artifacts
        if artifact.get("member") == scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER
    )
    assert manifest_artifact["sha256"] == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_ZIP_SHA256
    )
    assert manifest_artifact["member_sha256"] == (
        scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    )


def test_route_a_names_the_pinned_summary_member() -> None:
    # Route A's input row and its example SCF path follow the module's pin, so
    # a re-pin that misses either fails here rather than at a build's resolve.
    import re

    from microcosm.build.us_runtime import scf_wealth
    from test_support.microcosm_build.route_a_driver import ROUTE_A_TOOLS

    pin = scf_wealth.SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256
    driver = (ROUTE_A_TOOLS / "route_a.sh").read_text(encoding="utf-8")
    rows = [
        line.split("|")
        for line in driver.splitlines()
        if line.startswith("scf_summary_extract|$SCF|")
    ]
    assert [row[2] for row in rows] == [pin]
    example = (ROUTE_A_TOOLS / "route_a.env.example").read_text(encoding="utf-8")
    defaults = re.findall(
        r'^: "\$\{SCF:=\$HOME/\.cache/microcosm/scf/([0-9a-f]{64})/rscfp2022\.dta\}"$',
        example,
        flags=re.MULTILINE,
    )
    assert defaults == [pin]


# The columns the Fed restated in 2025 dollars that Microcosm reads, stated
# here so that a column dropped from the module's list fails the conversion
# test: the liquid leaves, net worth, the income predictors and the 20
# balance-sheet component columns (#49), which must convert with networth for
# the loader's identity to hold.
_DOLLAR_COLUMNS = (
    "liq",
    "stocks",
    "nmmf",
    "bond",
    "networth",
    "wageinc",
    "intdivinc",
    "ssretinc",
    "bussefarminc",
    "houses",
    "mrthel",
    "retqliq",
    "bus",
    "oresre",
    "resdbt",
    "nnresre",
    "vehic",
    "veh_inst",
    "edn_inst",
    "ccbal",
    "cds",
    "savbnd",
    "cashli",
    "othma",
    "othfin",
    "othnfin",
    "oth_inst",
    "othloc",
    "odebt",
)

_PIN_BY_READ_CASE = {
    "republished": "SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256",
    "republished_17_nov": "SCF_2022_SUMMARY_EXTRACT_17_NOV_MEMBER_SHA256",
    "original": "SCF_2022_SUMMARY_EXTRACT_ORIGINAL_MEMBER_SHA256",
}


@pytest.mark.parametrize(
    "case", ["republished", "republished_17_nov", "original", "other"]
)
def test_read_converts_only_the_republished_extract(
    tmp_path, monkeypatch, case: str
) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    raw.loc[0, "liq"] = -1.0  # a missing-data sentinel keeps its code
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    digest = scf_wealth._sha256_hexdigest(path.read_bytes())
    if case in _PIN_BY_READ_CASE:
        monkeypatch.setattr(scf_wealth, _PIN_BY_READ_CASE[case], digest)

    read = scf_wealth.read_scf_2022_summary_extract(path)

    assert set(_DOLLAR_COLUMNS) <= set(raw.columns)
    converted = case in ("republished", "republished_17_nov")
    divisor = 4789 / 4376 if converted else 1.0
    for column in _DOLLAR_COLUMNS:
        expected = raw[column].to_numpy(dtype=np.float64) / divisor
        if column == "liq":
            expected[0] = -1.0
        np.testing.assert_allclose(read[column].to_numpy(), expected, rtol=1e-12)
    for column in raw.columns:
        if column not in _DOLLAR_COLUMNS:
            np.testing.assert_array_equal(
                read[column].to_numpy(), raw[column].to_numpy()
            )
    assert read.attrs[scf_wealth.SCF_2022_SUMMARY_EXTRACT_READ_ATTR] == {
        "member_sha256": digest,
        "dollars": {
            "republished": "2025_dollars_converted_to_2022_dollars",
            "republished_17_nov": "2025_dollars_converted_to_2022_dollars",
            "original": "2022_dollars",
            "other": "unpinned_file_read_as_is",
        }[case],
    }


def test_snap_reporters_take_sipp_and_other_households_keep_their_draw() -> None:
    household_ids = np.arange(1, 401)
    reports_snap = household_ids % 5 == 0

    unforced = financial_asset_source_is_scf(
        household_ids, seed=23, time_period=TIME_PERIOD
    )
    forced = financial_asset_source_is_scf(
        household_ids,
        seed=23,
        time_period=TIME_PERIOD,
        sipp_required=reports_snap,
    )

    assert not forced[reports_snap].any()
    np.testing.assert_array_equal(forced[~reports_snap], unforced[~reports_snap])
    with pytest.raises(ValueError, match="sipp_required must align"):
        financial_asset_source_is_scf(
            household_ids,
            seed=23,
            time_period=TIME_PERIOD,
            sipp_required=reports_snap[:-1],
        )


def test_signal_gate_refuses_a_blend_that_gave_a_snap_reporter_scf(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    audit = dict(blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    # A checkpoint drawn before #1712 counted SNAP reporters among SCF draws.
    audit["scf_household_count"] += 1
    audit["sipp_household_count"] -= 1
    base = _us_frame(person)
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        tables["person"][column] = blended[column].to_numpy(dtype=np.float64)
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = audit
    scf_wealth_runtime._write_balance_sheet(
        tables,
        sipp_scf_blend_case["scf_donor"],
        seed=int(sipp_scf_blend_case["seed"]),
        n_estimators=int(sipp_scf_blend_case["n_estimators"]),
    )
    frame = Frame(
        tables,
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )

    gate = us_scf_wealth_signal_gate(frame, require_sipp_blend=True)

    assert not gate.passed
    assert any("source counts do not match" in failure for failure in gate.failures)


# Version 2 is also what main wrote, with own children counted per household
# but without the SNAP condition.
@pytest.mark.parametrize("stale_version", [1, 2])
def test_with_inputs_redraws_a_blend_audited_before_snap_conditioning(
    monkeypatch, stale_version: int
) -> None:
    person = _person_rows(60)
    head_mask = _household_head_mask(person)
    for offset, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS, start=1):
        person[column] = np.where(head_mask, np.arange(len(person)) + offset, 0.0)
    person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
        "schema_version": stale_version,
        "seed": 23,
        "time_period": TIME_PERIOD,
        "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
        "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
    }
    net_worth = np.linspace(10_000.0, 100_000.0, 60)
    net_worth[:6] *= -1.0
    frame = _us_frame(person, household_extra={"net_worth": net_worth})
    calls: list[int] = []

    def fake_blend(recipient, scf_donor, sipp_donor, *, seed, time_period, **_):
        del scf_donor, sipp_donor
        calls.append(seed)
        result = pd.DataFrame(
            {
                column: np.where(head_mask, 7.0, 0.0)
                for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
            },
            index=recipient.index,
        )
        result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
            "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
            "seed": seed,
            "time_period": time_period,
            "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
        }
        return result

    monkeypatch.setattr(
        scf_wealth_runtime, "impute_us_sipp_scf_financial_assets", fake_blend
    )
    out = with_us_scf_wealth_inputs(
        frame,
        seed=23,
        time_period=TIME_PERIOD,
        # The balance sheet is drawn on every call, so it needs the donor.
        scf_donor=_donor_table(),
        sipp_donor=pd.DataFrame(),
    )

    assert calls == [23]
    assert (out.table("person").loc[head_mask, "bank_account_assets"] == 7.0).all()
    # The balance sheet is redrawn on the new leaves.
    household = out.table("household")
    assert household.attrs[BALANCE_SHEET_AUDIT_KEY]["liquid_sum"] == pytest.approx(
        60 * 3 * 7.0
    )
    assert not np.array_equal(household["net_worth"].to_numpy(), net_worth)


@pytest.mark.parametrize("case", sorted(_PIN_BY_READ_CASE))
def test_require_pinned_accepts_each_pinned_member(
    tmp_path, monkeypatch, case: str
) -> None:
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    path.write_bytes(b"a pinned member")
    digest = scf_wealth._sha256_hexdigest(b"a pinned member")
    monkeypatch.setattr(scf_wealth, _PIN_BY_READ_CASE[case], digest)

    assert scf_wealth.require_pinned_scf_2022_summary_extract(path) == digest
    if case == "republished":
        assert (
            scf_wealth.require_pinned_scf_2022_summary_extract(
                path, require_current=True
            )
            == digest
        )
    else:
        with pytest.raises(ValueError, match="the fetch verified"):
            scf_wealth.require_pinned_scf_2022_summary_extract(
                path, require_current=True
            )


def test_require_pinned_refuses_an_unpinned_member(tmp_path) -> None:
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    path.write_bytes(b"a file the Fed might reissue")
    digest = scf_wealth._sha256_hexdigest(path.read_bytes())

    with pytest.raises(ValueError, match=digest):
        scf_wealth.require_pinned_scf_2022_summary_extract(path)


def test_read_with_an_expected_digest_reads_only_those_bytes(tmp_path) -> None:
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    _raw_scf_summary().to_stata(path, write_index=False)
    checked = scf_wealth._sha256_hexdigest(path.read_bytes())

    read = scf_wealth.read_scf_2022_summary_extract(
        path, expected_member_sha256=checked
    )
    assert (
        read.attrs[scf_wealth.SCF_2022_SUMMARY_EXTRACT_READ_ATTR]["member_sha256"]
        == checked
    )

    # The file changes after the check: the read refuses it.
    _raw_scf_summary().head(10).to_stata(path, write_index=False)
    with pytest.raises(ValueError, match=checked):
        scf_wealth.read_scf_2022_summary_extract(path, expected_member_sha256=checked)
    with pytest.raises(ValueError, match=checked):
        scf_wealth.load_scf_2022_financial_asset_donor(
            path, expected_member_sha256=checked
        )


def test_read_parses_the_bytes_it_hashed(tmp_path, monkeypatch) -> None:
    # The file changes after the reader hashes it and before pandas parses:
    # the result still comes from the bytes that were hashed.
    from microcosm.build.us_runtime import scf_wealth

    path = tmp_path / "rscfp2022.dta"
    original = _raw_scf_summary()
    original.to_stata(path, write_index=False)
    checked = scf_wealth._sha256_hexdigest(path.read_bytes())
    real_read_stata = pd.read_stata

    def swap_then_parse(source, *args, **kwargs):
        original.assign(liq=original["liq"] + 1.0).to_stata(path, write_index=False)
        return real_read_stata(source, *args, **kwargs)

    monkeypatch.setattr(pd, "read_stata", swap_then_parse)
    read = scf_wealth.read_scf_2022_summary_extract(
        path, expected_member_sha256=checked
    )

    np.testing.assert_array_equal(read["liq"].to_numpy(), original["liq"].to_numpy())


def test_read_infers_compression_from_the_file_name(tmp_path) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    plain = tmp_path / "rscfp2022.dta"
    compressed = tmp_path / "rscfp2022.dta.gz"
    raw.to_stata(plain, write_index=False)
    raw.to_stata(compressed, write_index=False)
    assert compressed.read_bytes()[:2] == b"\x1f\x8b"

    from_compressed = scf_wealth.read_scf_2022_summary_extract(compressed)
    from_plain = scf_wealth.read_scf_2022_summary_extract(plain)
    # The digests differ, since the bytes on disk differ; the data do not.
    from_compressed.attrs, from_plain.attrs = {}, {}
    pd.testing.assert_frame_equal(from_compressed, from_plain)


def _balance_sheet_tables(n_households: int = 40) -> dict[str, pd.DataFrame]:
    frame = _us_frame(_person_rows(n_households))
    return {entity: frame.table(entity).copy() for entity in frame.entities}


def test_balance_sheet_follows_household_ids_when_heads_are_not_first() -> None:
    tables = _balance_sheet_tables()
    donor = _donor_table()
    # Shuffle the person rows: a head is no longer its household's first row,
    # and households interleave.
    person = tables["person"].sample(frac=1.0, random_state=3)
    assert not (person["A_LINENO"].to_numpy()[::2] == 1).all()
    assets = impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=5)
    household_result, person_result = impute_us_scf_balance_sheet(
        person,
        tables["household"],
        tables["spm_unit"],
        donor,
        assets,
        seed=0,
        n_estimators=5,
    )
    ids = tables["household"]["household_id"].to_numpy()
    liquid = (
        assets[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)]
        .sum(axis=1)
        .groupby(person["person_household_id"].to_numpy())
        .sum()
        .reindex(ids)
        .to_numpy()
    )
    signed = sum(
        sign * household_result[column].to_numpy()
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    np.testing.assert_allclose(
        household_result["net_worth"].to_numpy(), liquid + signed, rtol=1e-12
    )
    # home_equity sits on each household's line-1 person, for that household.
    heads = person["A_LINENO"].to_numpy() == 1
    assert (person_result.loc[~heads, "home_equity"] == 0.0).all()
    by_household = household_result.set_axis(ids, axis=0)
    expected = (
        by_household["scf_primary_residence_value"]
        - by_household["scf_primary_residence_debt"]
    ).reindex(person.loc[heads, "person_household_id"].to_numpy())
    np.testing.assert_array_equal(
        person_result.loc[heads, "home_equity"].to_numpy(), expected.to_numpy()
    )


def test_balance_sheet_refuses_leaves_indexed_unlike_the_person_table() -> None:
    tables = _balance_sheet_tables()
    donor = _donor_table()
    person = tables["person"]
    assets = impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=5)
    with pytest.raises(ValueError, match="indexed like the person table"):
        impute_us_scf_balance_sheet(
            person,
            tables["household"],
            tables["spm_unit"],
            donor,
            assets.iloc[::-1],
            seed=0,
            n_estimators=5,
        )


def test_balance_sheet_refuses_a_household_without_members() -> None:
    tables = _balance_sheet_tables()
    donor = _donor_table()
    household = tables["household"]
    extra = household.iloc[[0]].assign(household_id=10_000)
    household = pd.concat([household, extra], ignore_index=True)
    assets = impute_us_scf_financial_assets(
        tables["person"], donor, seed=0, n_estimators=5
    )
    with pytest.raises(ValueError, match="does not cover household id"):
        impute_us_scf_balance_sheet(
            tables["person"],
            household,
            tables["spm_unit"],
            donor,
            assets,
            seed=0,
            n_estimators=5,
        )


@pytest.mark.parametrize(
    ("household_tenure", "unit_tenure", "owner", "mortgage"),
    [
        ("OWNED_WITH_MORTGAGE", "OWNER_WITH_MORTGAGE", 1.0, 1.0),
        ("OWNED_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", 1.0, 0.0),
        ("OWNED_OUTRIGHT", "OWNER_WITHOUT_MORTGAGE", 1.0, 0.0),
        (b"OWNED_WITH_MORTGAGE", b"OWNER_WITH_MORTGAGE", 1.0, 1.0),
        ("RENTED", "RENTER", 0.0, 0.0),
        ("NONE", "RENTER", 0.0, 0.0),
        # A renting household cannot hold its unit's mortgage.
        ("RENTED", "OWNER_WITH_MORTGAGE", 0.0, 0.0),
    ],
)
def test_tenure_flags_decode_the_housing_vocabulary(
    household_tenure, unit_tenure, owner: float, mortgage: float
) -> None:
    tables = _balance_sheet_tables(3)
    household = tables["household"].astype({"tenure_type": object})
    spm_unit = tables["spm_unit"].astype({"spm_unit_tenure_type": object})
    household["tenure_type"] = [household_tenure] * len(household)
    spm_unit["spm_unit_tenure_type"] = [unit_tenure] * len(spm_unit)
    flags = _recipient_tenure_flags(tables["person"], household, spm_unit)
    assert (flags["is_homeowner"] == owner).all()
    assert (flags["has_mortgage"] == mortgage).all()


@pytest.mark.parametrize("table", ["household", "spm_unit"])
def test_tenure_flags_refuse_an_unknown_value(table: str) -> None:
    tables = _balance_sheet_tables(3)
    column = "tenure_type" if table == "household" else "spm_unit_tenure_type"
    tables[table] = tables[table].astype({column: object})
    tables[table].loc[tables[table].index[0], column] = "OWNED"
    with pytest.raises(ValueError, match="unknown"):
        _recipient_tenure_flags(
            tables["person"], tables["household"], tables["spm_unit"]
        )


@pytest.mark.parametrize("table", ["household", "spm_unit"])
def test_tenure_flags_refuse_a_null_value(table: str) -> None:
    # A null would match no owner value, so the household would silently rent.
    tables = _balance_sheet_tables(3)
    column = "tenure_type" if table == "household" else "spm_unit_tenure_type"
    tables[table] = tables[table].astype({column: object})
    tables[table].loc[tables[table].index[0], column] = None
    with pytest.raises(ValueError, match="1 null"):
        _recipient_tenure_flags(
            tables["person"], tables["household"], tables["spm_unit"]
        )


def test_tenure_flags_refuse_duplicate_household_ids() -> None:
    tables = _balance_sheet_tables(3)
    household = pd.concat([tables["household"], tables["household"].iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate household_id"):
        _recipient_tenure_flags(tables["person"], household, tables["spm_unit"])


def test_state_digest_ignores_row_order_but_not_values() -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(30)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    person = out.table("person")
    household = out.table("household")
    spm_unit = out.table("spm_unit")
    digest = _balance_sheet_state_sha256(person, household, spm_unit)
    assert household.attrs[BALANCE_SHEET_AUDIT_KEY]["state_sha256"] == digest
    assert (
        _balance_sheet_state_sha256(
            person.iloc[::-1], household.sample(frac=1.0, random_state=1), spm_unit
        )
        == digest
    )
    moved = household.copy()
    moved.loc[moved.index[0], "household_other_real_estate_equity"] += 1.0
    assert _balance_sheet_state_sha256(person, moved, spm_unit) != digest
    # Integral ids hash the same whatever their dtype.
    assert (
        _balance_sheet_state_sha256(
            person.astype({"person_id": "float64", "person_household_id": "Int64"}),
            household.astype({"household_id": "float64"}),
            spm_unit,
        )
        == digest
    )
    # Values are hashed per person, not summed: moving home_equity to another
    # member, or writing a NaN over a 0, changes the digest.
    heads = _household_head_mask(person)
    head_row = person.index[np.flatnonzero(heads)[0]]
    partner_row = person.index[np.flatnonzero(~heads)[0]]
    shifted = person.copy()
    shifted.loc[partner_row, "person_household_id"] = shifted.loc[
        head_row, "person_household_id"
    ]
    for edit in ("move", "nan"):
        edited = shifted.copy() if edit == "move" else person.copy()
        if edit == "move":
            base = _balance_sheet_state_sha256(shifted, household, spm_unit)
            edited.loc[partner_row, "home_equity"] = 1.0
            edited.loc[head_row, "home_equity"] -= 1.0
            assert _balance_sheet_state_sha256(edited, household, spm_unit) != base
        else:
            assert edited.loc[partner_row, "home_equity"] == 0.0
            edited.loc[partner_row, "home_equity"] = np.nan
            assert _balance_sheet_state_sha256(edited, household, spm_unit) != digest


def test_state_digest_refuses_fractional_or_duplicate_ids() -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(5)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    person = out.table("person")
    household = out.table("household")
    spm_unit = out.table("spm_unit")
    fractional = person.astype({"person_id": "float64"})
    fractional.loc[fractional.index[0], "person_id"] = 0.5
    with pytest.raises(ValueError, match="non-integral person_id"):
        _balance_sheet_state_sha256(fractional, household, spm_unit)
    beyond = person.astype({"person_id": "float64"})
    beyond.loc[beyond.index[0], "person_id"] = 2.0**53 + 2.0
    with pytest.raises(ValueError, match="non-integral person_id"):
        _balance_sheet_state_sha256(beyond, household, spm_unit)
    duplicate = person.copy()
    duplicate.loc[duplicate.index[1], "person_id"] = duplicate.loc[
        duplicate.index[0], "person_id"
    ]
    with pytest.raises(ValueError, match="duplicate person_id"):
        _balance_sheet_state_sha256(duplicate, household, spm_unit)
    assert _integral_ids(pd.Series([3, 1, 2]), "x", unique=True).tolist() == [3, 1, 2]


def test_load_donor_converts_sentinel_shaped_signed_equity(
    tmp_path, monkeypatch
) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    # A row whose business and non-residential equity are each $-9: dollars,
    # not missing-data codes, on the signed balance sheet.
    row = raw.index[0]
    raw.loc[row, "networth"] += (-9.0 - raw.loc[row, "bus"]) + (
        -9.0 - raw.loc[row, "nnresre"]
    )
    raw.loc[row, ["bus", "nnresre"]] = -9.0
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    monkeypatch.setattr(
        scf_wealth,
        "SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256",
        scf_wealth._sha256_hexdigest(path.read_bytes()),
    )
    donor = load_scf_2022_financial_asset_donor(path)
    factor = scf_wealth.SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR
    assert donor.loc[0, "scf_business_equity"] == pytest.approx(-9.0 / factor)
    assert donor.loc[0, "scf_nonresidential_real_estate_equity"] == pytest.approx(
        -9.0 / factor
    )
    assert donor.loc[0, "net_worth"] == pytest.approx(raw.loc[row, "networth"] / factor)
    # Liquid targets keep their sentinel handling.
    read = scf_wealth.read_scf_2022_summary_extract(path)
    assert read.loc[row, "bus"] == pytest.approx(-9.0 / factor)


@pytest.mark.parametrize(
    "drift",
    [
        "formula",
        "zero_condition",
        "carry",
        "snap_override",
        "leaf_carry",
        "leaf_carry_entity",
        "leaf_carry_extra",
        "blend_period",
        "blend_one_source",
        "blend_seed",
        "blend_outputs",
        "blend_missing_key",
        "blend_extra_key",
        "blend_true_as_one",
    ],
)
def test_stage_spec_refuses_identity_step_drift(monkeypatch, drift: str) -> None:
    from microcosm.build.us_runtime import scf_wealth

    real = scf_wealth.load_source_manifest

    def drifted(path):
        manifest = real(path)
        spec = manifest.stage_map()[US_SCF_WEALTH_STAGE_NAME]
        for operation in spec.operations:
            parameters = operation.parameters
            if parameters.get("method") == "household_balance_sheet_identity":
                if drift == "formula":
                    parameters["identity_formulas"]["home_equity"] = (
                        "scf_primary_residence_value + scf_primary_residence_debt"
                    )
                if drift == "zero_condition":
                    parameters["structural_zeros"]["scf_primary_residence_debt"] = (
                        "is_homeowner == 0"
                    )
            if (
                drift == "carry"
                and operation.kind == "head_carry"
                and "home_equity" in parameters.get("outputs", ())
            ):
                parameters["condition"] = "every_member"
            if parameters.get("method") == "seeded_household_source_block_blend":
                # Each edit is schema-valid; the runtime keeps its own rule.
                if drift == "snap_override":
                    parameters.pop("sipp_required_when")
                if drift == "blend_period":
                    parameters["period_in_seed"] = False
                if drift == "blend_one_source":
                    parameters["one_source_per_household"] = False
                if drift == "blend_seed":
                    parameters["seed_from_build_config"] = False
                if drift == "blend_outputs":
                    parameters["outputs"] = ["bank_account_assets", "stock_assets"]
                if drift == "blend_missing_key":
                    parameters.pop("period_in_seed")
                if drift == "blend_extra_key":
                    parameters["floor_negative_source_values"] = True
                if drift == "blend_true_as_one":
                    # 1 == True in Python; the declaration's JSON keeps them apart.
                    parameters["one_source_per_household"] = 1
            if (
                drift == "leaf_carry"
                and operation.kind == "head_carry"
                and "bank_account_assets" in parameters.get("outputs", ())
            ):
                parameters["condition"] = "is_household_head"
            if (
                drift == "leaf_carry_entity"
                and operation.kind == "head_carry"
                and "bank_account_assets" in parameters.get("outputs", ())
            ):
                parameters["to_entity"] = "household"
        if drift == "leaf_carry_extra":
            # A second step that puts one leaf on another carrier.
            (leaf_carry,) = [
                operation
                for operation in spec.operations
                if operation.kind == "head_carry"
                and "bank_account_assets" in operation.parameters.get("outputs", ())
            ]
            extra = type(leaf_carry)(
                kind="head_carry",
                parameters={
                    **leaf_carry.parameters,
                    "outputs": ["stock_assets"],
                    "condition": "is_household_head",
                },
            )
            # The spec is a frozen dataclass; the test swaps in a longer tuple.
            object.__setattr__(spec, "operations", (*spec.operations, extra))
        return manifest

    monkeypatch.setattr(scf_wealth, "load_source_manifest", drifted)
    match = {
        "snap_override": "block blend has drifted",
        "blend_period": "block blend has drifted",
        "blend_one_source": "block blend has drifted",
        "blend_seed": "block blend has drifted",
        "blend_outputs": "block blend has drifted",
        "blend_missing_key": "block blend has drifted",
        "blend_extra_key": "block blend has drifted",
        "blend_true_as_one": "block blend has drifted",
        "leaf_carry": "liquid-leaf carry has drifted",
        "leaf_carry_entity": "liquid-leaf carry has drifted",
        "leaf_carry_extra": "liquid-leaf carry has drifted",
    }.get(drift, "identity step has drifted")
    with pytest.raises(ValueError, match=match):
        us_scf_wealth_stage_spec()


def test_stage_spec_ignores_the_blend_notes(monkeypatch) -> None:
    """``notes`` is documentation, outside the normative surface."""

    from microcosm.build.us_runtime import scf_wealth

    real = scf_wealth.load_source_manifest

    def edited(path):
        manifest = real(path)
        spec = manifest.stage_map()[US_SCF_WEALTH_STAGE_NAME]
        for operation in spec.operations:
            if (
                operation.parameters.get("method")
                == "seeded_household_source_block_blend"
            ):
                operation.parameters["notes"] = "edited"
        return manifest

    monkeypatch.setattr(scf_wealth, "load_source_manifest", edited)
    assert us_scf_wealth_stage_spec().stage == US_SCF_WEALTH_STAGE_NAME


def test_mortgage_flag_comes_from_the_reference_person_s_spm_unit() -> None:
    tables = _balance_sheet_tables(30)
    person = tables["person"]
    household = tables["household"]
    spm_unit = tables["spm_unit"].astype({"spm_unit_tenure_type": object})
    heads = person["A_LINENO"].to_numpy() == 1
    # Two owner households, each with a second SPM unit whose tenure differs
    # from the head's: the head's unit says whether the household owes a
    # mortgage.
    owners = household.loc[
        household["tenure_type"] == "OWNED_WITH_MORTGAGE", "household_id"
    ].to_numpy()[:2]
    new_units = []
    for household_id, head_unit, other_unit in (
        (owners[0], "OWNER_WITHOUT_MORTGAGE", "OWNER_WITH_MORTGAGE"),
        (owners[1], "OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE"),
    ):
        members = person["person_household_id"].to_numpy() == household_id
        head_unit_id = person.loc[members & heads, "person_spm_unit_id"].iloc[0]
        spm_unit.loc[
            spm_unit["spm_unit_id"] == head_unit_id, "spm_unit_tenure_type"
        ] = head_unit
        other_id = 900_000 + int(household_id)
        person.loc[members & ~heads, "person_spm_unit_id"] = other_id
        new_units.append({"spm_unit_id": other_id, "spm_unit_tenure_type": other_unit})
    spm_unit = pd.concat([spm_unit, pd.DataFrame(new_units)], ignore_index=True)
    flags = _recipient_tenure_flags(person, household, spm_unit)
    for household_id, head_mortgage in ((owners[0], 0.0), (owners[1], 1.0)):
        members = person["person_household_id"].to_numpy() == household_id
        assert (flags.loc[members & heads, "has_mortgage"] == head_mortgage).all()
        assert (
            flags.loc[members & ~heads, "has_mortgage"] == 1.0 - head_mortgage
        ).all()
    donor = _donor_table()
    assets = impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=5)
    household_result, _ = impute_us_scf_balance_sheet(
        person, household, spm_unit, donor, assets, seed=0, n_estimators=5
    )
    by_household = household_result.set_axis(
        household["household_id"].to_numpy(), axis=0
    )
    assert by_household.loc[owners[0], "scf_primary_residence_debt"] == 0.0


def test_load_donor_identity_holds_on_the_converted_read(tmp_path, monkeypatch) -> None:
    from microcosm.build.us_runtime import scf_wealth

    raw = _raw_scf_summary()
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    monkeypatch.setattr(
        scf_wealth,
        "SCF_2022_SUMMARY_EXTRACT_MEMBER_SHA256",
        scf_wealth._sha256_hexdigest(path.read_bytes()),
    )
    donor = load_scf_2022_financial_asset_donor(path)
    factor = scf_wealth.SCF_2022_SUMMARY_EXTRACT_2025_DOLLAR_FACTOR
    np.testing.assert_allclose(
        donor["scf_primary_residence_value"].to_numpy(),
        raw["houses"].to_numpy(dtype=np.float64) / factor,
        rtol=1e-9,
    )
    liquid = donor[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].sum(axis=1)
    signed = sum(
        sign * donor[column]
        for column, (_, sign) in SCF_BALANCE_SHEET_COMPONENTS.items()
    )
    np.testing.assert_allclose(donor["net_worth"], liquid + signed, atol=1e-3)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("floor_negative_source_values", True),
        ("replace_sentinels", True),
        ("outputs", ["balance_sheet_components"]),
    ],
)
def test_stage_spec_refuses_a_floored_or_split_component_step(
    monkeypatch, key: str, value: object
) -> None:
    from microcosm.build.us_runtime import scf_wealth

    real = scf_wealth.load_source_manifest

    def drifted(path):
        manifest = real(path)
        spec = manifest.stage_map()[US_SCF_WEALTH_STAGE_NAME]
        for operation in spec.operations:
            if "balance_sheet_components" in operation.parameters.get("outputs", ()):
                operation.parameters[key] = value
        return manifest

    monkeypatch.setattr(scf_wealth, "load_source_manifest", drifted)
    with pytest.raises(ValueError, match="component step has drifted"):
        us_scf_wealth_stage_spec()


def test_balance_sheet_sits_on_the_declared_householder() -> None:
    # The CPS householder (P_SEQ == 1) is not always the lowest line number
    # (1,382 households in the 2026-11-15 release). The draw follows
    # is_household_head: that person's predictors, SPM-unit mortgage flag
    # and home equity.
    tables = _balance_sheet_tables(90)
    person = tables["person"]
    line_two = person["A_LINENO"].to_numpy() == 2
    person["is_household_head"] = line_two
    # Line-2 householders own outright in their own SPM units; the line-1
    # members' units keep their mortgages.
    household_of = person.loc[line_two, "person_household_id"].to_numpy()
    person.loc[line_two, "person_spm_unit_id"] = household_of + 5_000
    owners = tables["household"].loc[
        tables["household"]["tenure_type"] != "RENTED", "household_id"
    ]
    tables["spm_unit"] = pd.concat(
        [
            tables["spm_unit"],
            pd.DataFrame(
                {
                    "spm_unit_id": household_of + 5_000,
                    "spm_unit_tenure_type": np.where(
                        np.isin(household_of, owners),
                        "OWNER_WITHOUT_MORTGAGE",
                        "RENTER",
                    ),
                }
            ),
        ],
        ignore_index=True,
    )
    donor = _donor_table()
    assets = impute_us_scf_financial_assets(person, donor, seed=3, n_estimators=10)

    def draw(recipients: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        return impute_us_scf_balance_sheet(
            recipients,
            tables["household"],
            tables["spm_unit"],
            donor,
            assets,
            seed=3,
            n_estimators=10,
        )

    household_result, person_result = draw(person)
    assert household_result.attrs["head_selector"] == "is_household_head"
    assert (household_result["scf_primary_residence_debt"] == 0.0).all()
    home_equity = person_result["home_equity"].to_numpy()
    assert (home_equity[~line_two] == 0.0).all()
    assert (home_equity[line_two] != 0.0).any()
    # Without the column the line-number rule picks line 1, whose unit owes.
    fallback, fallback_person = draw(person.drop(columns="is_household_head"))
    assert fallback.attrs["head_selector"] == "A_LINENO"
    assert (fallback["scf_primary_residence_debt"] > 0.0).any()
    assert (fallback_person["home_equity"].to_numpy()[line_two] == 0.0).all()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("two", "exactly one"),
        ("none", "exactly one"),
        ("nan", "other than 0 or 1"),
        ("text", "other than 0 or 1"),
        ("half", "other than 0 or 1"),
    ],
)
def test_balance_sheet_head_refuses_other_than_one_householder(
    bad: str, message: str
) -> None:
    person = _balance_sheet_tables(5)["person"]
    flags = person["is_household_head"].astype(object).to_numpy().copy()
    assert flags[0] and not flags[1]
    if bad == "two":
        flags[1] = True
    if bad == "none":
        flags[0] = False
    # A bad flag on a non-householder leaves every household one householder,
    # so only the 0/1 check refuses it.
    if bad == "nan":
        flags[1] = np.nan
    if bad == "text":
        flags[1] = "yes"
    if bad == "half":
        flags[1] = 0.5
    person["is_household_head"] = flags
    with pytest.raises(ValueError, match=message):
        _balance_sheet_head(person)
    with pytest.raises(ValueError, match="requires the person column"):
        _balance_sheet_head(
            person.drop(columns="is_household_head"), require_declared=True
        )


def test_required_gate_refuses_a_sheet_drawn_on_line_numbers() -> None:
    frame = _us_frame(_person_rows(200))
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns="is_household_head")
    out = with_us_scf_wealth_inputs(
        Frame(
            tables,
            frame.schema,
            {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        ),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    audit = out.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
    assert audit["head_selector"] == "A_LINENO"
    assert us_scf_wealth_signal_gate(out).passed
    gate = us_scf_wealth_signal_gate(out, require_balance_sheet_audit=True)
    assert not gate.passed
    assert any("head rule 'A_LINENO'" in failure for failure in gate.failures)
    # The build passes only require_sipp_blend, which requires the declared
    # head too.
    gate = us_scf_wealth_signal_gate(out, require_sipp_blend=True)
    assert any("head rule 'A_LINENO'" in failure for failure in gate.failures)
    # Relabelling the audit does not make it a householder draw: the frame
    # still has no is_household_head, so its rule is the line number.
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    audit = dict(tables["household"].attrs[BALANCE_SHEET_AUDIT_KEY])
    audit["head_selector"] = "is_household_head"
    tables["household"].attrs[BALANCE_SHEET_AUDIT_KEY] = audit
    relabelled = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    gate = us_scf_wealth_signal_gate(relabelled, require_balance_sheet_audit=True)
    assert not gate.passed
    assert any("the frame now gives 'A_LINENO'" in f for f in gate.failures)
    # Declaring the same people as is_household_head as well makes every
    # selector check agree, but the digest names the head rule, so the draw
    # still does not pass as a householder draw.
    tables["person"]["is_household_head"] = _household_head_mask(
        tables["person"]
    ).astype(np.int64)
    declared = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    gate = us_scf_wealth_signal_gate(declared, require_balance_sheet_audit=True)
    assert not gate.passed
    assert not any("head rule" in f for f in gate.failures), gate.failures
    assert any("no longer matches its draw" in f for f in gate.failures)


def test_gate_follows_a_householder_off_line_one() -> None:
    # With every householder on line 2, the draw, the placement checks and
    # the digest all read is_household_head: the clean frame passes the
    # required gate, and naming line 1 instead fails it.
    rows = _person_rows(200)
    rows["is_household_head"] = rows["A_LINENO"].to_numpy() == 2
    out = with_us_scf_wealth_inputs(
        _us_frame(rows),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    person = out.table("person")
    line_two = person["A_LINENO"].to_numpy() == 2
    home_equity = person["home_equity"].to_numpy()
    assert (home_equity[~line_two] == 0.0).all()
    assert (home_equity[line_two] != 0.0).any()
    gate = us_scf_wealth_signal_gate(out, require_balance_sheet_audit=True)
    assert gate.passed, gate.failures
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    tables["person"]["is_household_head"] = ~line_two
    renamed = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    gate = us_scf_wealth_signal_gate(renamed, require_balance_sheet_audit=True)
    assert not gate.passed
    assert any("not their household's householder" in f for f in gate.failures)
    # The digest bound the line-2 householders too.
    assert any("no longer matches its draw" in f for f in gate.failures)


def test_gate_can_require_the_balance_sheet_audit_without_the_blend() -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    gate = us_scf_wealth_signal_gate(out, require_balance_sheet_audit=True)
    assert gate.passed, gate.failures
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    tables["household"].attrs.pop(BALANCE_SHEET_AUDIT_KEY)
    stripped = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    assert us_scf_wealth_signal_gate(stripped).passed
    gate = us_scf_wealth_signal_gate(stripped, require_balance_sheet_audit=True)
    assert not gate.passed
    assert any("Balance-sheet audit is missing" in f for f in gate.failures)
    assert not any("SIPP/SCF blend" in f for f in gate.failures)


def test_integral_ids_read_wide_ids_exactly() -> None:
    big = 2**53
    exact = _integral_ids(pd.Series([big, big + 1], dtype=object), "x", unique=True)
    assert exact.tolist() == [big, big + 1]
    assert _integral_ids(
        pd.Series([1, 2], dtype="UInt64"), "x", unique=True
    ).tolist() == [
        1,
        2,
    ]
    for wide in (pd.Series([2**63], dtype="uint64"), pd.Series([2**63], dtype=object)):
        with pytest.raises(ValueError, match="beyond int64"):
            _integral_ids(wide, "x", unique=False)
    with pytest.raises(ValueError, match="boolean"):
        _integral_ids(pd.Series([True, False]), "x", unique=False)
    for bad in (pd.Series([1, "2"], dtype=object), pd.Series([1, 2.5], dtype=object)):
        with pytest.raises(ValueError, match="non-integral"):
            _integral_ids(bad, "x", unique=False)


@pytest.mark.parametrize(
    ("moved", "column"),
    [
        ("person_id", "person_id"),
        ("household", "person_household_id"),
        ("spm_unit", "person_spm_unit_id"),
    ],
)
def test_with_inputs_refuses_a_fractional_id_before_any_fit(
    monkeypatch, moved: str, column: str
) -> None:
    frame = _us_frame(_person_rows(5))
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    person, household = tables["person"], tables["household"]
    if moved == "person_id":
        person["person_id"] = person["person_id"].astype("float64")
        person.loc[person.index[0], "person_id"] = 0.5
    elif moved == "household":
        # The frame requires household_id to hold exactly the persons'
        # household ids, so household 1 moves to 1.5 in both tables.
        person["person_household_id"] = person["person_household_id"].astype("float64")
        person.loc[person["person_household_id"] == 1, "person_household_id"] = 1.5
        household["household_id"] = household["household_id"].astype("float64")
        household.loc[household["household_id"] == 1, "household_id"] = 1.5
    if moved == "spm_unit":
        # Likewise the SPM-unit ids: unit 2001 moves to 2001.5 in both tables.
        spm_unit = tables["spm_unit"]
        person["person_spm_unit_id"] = person["person_spm_unit_id"].astype("float64")
        person.loc[person["person_spm_unit_id"] == 2001, "person_spm_unit_id"] = 2001.5
        spm_unit["spm_unit_id"] = spm_unit["spm_unit_id"].astype("float64")
        spm_unit.loc[spm_unit["spm_unit_id"] == 2001, "spm_unit_id"] = 2001.5
    damaged = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )

    def no_fit(*args, **kwargs):
        raise AssertionError("a fit ran before the ids were checked")

    for name in (
        "impute_us_scf_financial_assets",
        "impute_us_sipp_scf_financial_assets",
        "impute_us_scf_balance_sheet",
    ):
        monkeypatch.setattr(scf_wealth_runtime, name, no_fit)
    with pytest.raises(ValueError, match=f"non-integral {column}"):
        with_us_scf_wealth_inputs(
            damaged, seed=1, time_period=TIME_PERIOD, scf_donor=_donor_table()
        )


def _cloned_household_rows(n_households: int) -> pd.DataFrame:
    """Line 2 is line 1's child; households pair up on one PH_SEQ.

    A PUF support clone keeps its source's PH_SEQ, line numbers and parent
    pointers but sits in its own household, as households 2k-1 and 2k do here.
    """

    rows = _person_rows(n_households)
    rows.loc[rows["A_LINENO"] == 2, "PEPAR1"] = 1
    rows["PH_SEQ"] = (rows["person_household_id"] + 1) // 2
    return rows


def _balance_sheet_fit_input(monkeypatch, rows: pd.DataFrame) -> pd.DataFrame:
    """The predictor rows the balance-sheet model predicts on."""

    from microcosm.fit.qrf import FittedRegimeGatedQRF

    seen: list[pd.DataFrame] = []
    real_predict = FittedRegimeGatedQRF.predict

    def predict(self, frame_or_df, **kwargs):
        if (
            isinstance(frame_or_df, pd.DataFrame)
            and tuple(frame_or_df.columns) == SCF_BALANCE_SHEET_PREDICTORS
        ):
            seen.append(frame_or_df.copy())
        return real_predict(self, frame_or_df, **kwargs)

    monkeypatch.setattr(FittedRegimeGatedQRF, "predict", predict)
    frame = _us_frame(rows)
    donor = _donor_table()
    impute_us_scf_balance_sheet(
        frame.table("person"),
        frame.table("household"),
        frame.table("spm_unit"),
        donor,
        impute_us_scf_financial_assets(
            frame.table("person"), donor, seed=3, n_estimators=5
        ),
        seed=3,
        n_estimators=5,
    )
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("cps_evidence", [False, True])
def test_balance_sheet_reads_the_asset_draws_child_count(
    monkeypatch, cps_evidence: bool
) -> None:
    rows = _cloned_household_rows(40)
    # A carried column plays no part, on CPS rows (a PERIDNUM) or ACS-shaped
    # rows (none): both draws count a head's children within its own
    # household, so neither counts the paired copy's child.
    rows["own_children_in_household"] = np.where(rows["A_LINENO"] == 1, 3.0, 0.0)
    if cps_evidence:
        cps = rows["person_household_id"].to_numpy() <= 20
        rows["PERIDNUM"] = pd.Series(
            [f"cps{i:05d}" if ok else None for i, ok in enumerate(cps)],
            dtype=object,
        )
    shared = _household_head_predictor_table(rows)["own_children_in_household"]
    heads = rows["A_LINENO"].to_numpy() == 1
    assert (shared[heads] == 1.0).all()
    features = _balance_sheet_fit_input(monkeypatch, rows)
    assert len(features) == 40
    assert (features["own_children_in_household"] == 1.0).all()


def test_stage_and_gate_keep_wide_object_household_ids_apart() -> None:
    # Two households whose ids differ only past 2**53 share a float64 value;
    # beside a float id in object storage, a lossy read would merge them.
    rows = _person_rows(200)
    wide = {199: 2**53, 200: 2**53 + 1}
    rows["person_household_id"] = pd.Series(
        [wide.get(int(h), float(h)) for h in rows["person_household_id"]],
        dtype=object,
    )
    frame = _us_frame(rows)
    for declared in (True, False):
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        if not declared:
            # The line-number rule groups by household id: merged ids would
            # leave one of the two households without a head.
            tables["person"] = tables["person"].drop(columns="is_household_head")
        out = with_us_scf_wealth_inputs(
            Frame(
                tables,
                frame.schema,
                {e: frame.weights_for(e) for e in frame.weighted_entities},
            ),
            seed=42,
            time_period=TIME_PERIOD,
            scf_donor=_donor_table(),
        )
        person = out.table("person")
        household = out.table("household")
        assert household.attrs[BALANCE_SHEET_AUDIT_KEY]["household_count"] == 200
        liquid = scf_wealth_runtime._household_liquid(person, household)
        leaves = person[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].sum(axis=1)
        for household_id in wide.values():
            members = [int(h) == household_id for h in person["person_household_id"]]
            row = [int(h) == household_id for h in household["household_id"]]
            assert liquid[np.flatnonzero(row)[0]] == float(leaves[members].sum())
        gate = us_scf_wealth_signal_gate(out, require_balance_sheet_audit=declared)
        assert gate.passed, gate.failures
        assert gate.details["liquid_above_net_worth_share"] is not None


@pytest.mark.parametrize(
    ("liquid", "networth_as_if", "refused"),
    [
        (-9.0, "raw", True),  # a sentinel the networth counted as -9
        (-9.0, "emitted", False),  # a sentinel the networth counted as 0
        (-500.0, "raw", True),  # a negative leaf the loader floors at 0
    ],
)
def test_load_donor_checks_the_identity_on_the_emitted_leaves(
    tmp_path, liquid: float, networth_as_if: str, refused: bool
) -> None:
    raw = _raw_scf_summary()
    before = float(raw.loc[3, "liq"])
    raw.loc[3, "liq"] = liquid
    raw.loc[3, "networth"] += (liquid if networth_as_if == "raw" else 0.0) - before
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    if refused:
        with pytest.raises(ValueError, match="do not sum to networth"):
            load_scf_2022_financial_asset_donor(path)
    else:
        donor = load_scf_2022_financial_asset_donor(path)
        assert donor.loc[3, "bank_account_assets"] == 0.0


def test_blended_stage_passes_the_required_gate(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    assert isinstance(person, pd.DataFrame)
    frame = _us_frame(
        person.drop(
            columns=list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS), errors="ignore"
        )
    )
    out = with_us_scf_wealth_inputs(
        frame,
        seed=int(sipp_scf_blend_case["seed"]),
        time_period=TIME_PERIOD,
        scf_donor=sipp_scf_blend_case["scf_donor"],
        sipp_donor=sipp_scf_blend_case["sipp_donor"],
    )
    assert FINANCIAL_ASSET_BLEND_AUDIT_KEY in out.table("person").attrs
    assert (
        set(out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
        == scf_wealth_runtime._FINANCIAL_ASSET_BLEND_AUDIT_FIELDS
    )
    audit = out.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
    assert audit["head_selector"] == "is_household_head"
    gate = us_scf_wealth_signal_gate(out, require_sipp_blend=True)
    assert gate.passed, gate.failures
    assert gate.details["financial_asset_blend"]["scf_household_count"] > 0
    assert gate.details["financial_asset_blend"]["sipp_household_count"] > 0


def test_gate_checks_a_balance_sheet_read_back_from_h5(tmp_path) -> None:
    from microcosm.build.frame_checkpoint import (
        load_frame_checkpoint,
        write_frame_checkpoint,
    )

    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    path = tmp_path / "scf_wealth.h5"
    write_frame_checkpoint(path, out)
    loaded = load_frame_checkpoint(path).frame
    for entity in out.entities:
        pd.testing.assert_frame_equal(
            loaded.table(entity), out.table(entity), check_exact=True
        )
    # The writer keeps values but not table attrs, so the audit is gone; the
    # frame checks still run on the decoded head flags and tenure.
    assert BALANCE_SHEET_AUDIT_KEY not in loaded.table("household").attrs
    assert us_scf_wealth_signal_gate(loaded).passed
    required = us_scf_wealth_signal_gate(loaded, require_balance_sheet_audit=True)
    assert not required.passed
    assert any("Balance-sheet audit is missing" in f for f in required.failures)
    tables = {entity: loaded.table(entity).copy() for entity in loaded.entities}
    person = tables["person"]
    flags = person["is_household_head"].astype(bool).to_numpy()
    held = np.flatnonzero(flags & (person["home_equity"].to_numpy() > 0))
    partner = np.flatnonzero(
        ~flags
        & (
            person["person_household_id"].to_numpy()
            == person["person_household_id"].to_numpy()[held[0]]
        )
    )[0]
    person.iloc[partner, person.columns.get_loc("home_equity")] = person[
        "home_equity"
    ].iloc[held[0]]
    person.iloc[held[0], person.columns.get_loc("home_equity")] = 0.0
    moved = Frame(
        tables,
        loaded.schema,
        {entity: loaded.weights_for(entity) for entity in loaded.weighted_entities},
    )
    assert not us_scf_wealth_signal_gate(moved).passed

    # The draw writes no mortgage debt for an owner without a mortgage and
    # never a negative residence value, so that owner's equity cannot be
    # negative; a mortgaged owner's can (underwater).
    head, _ = scf_wealth_runtime._balance_sheet_head(loaded.table("person"))
    tenure = scf_wealth_runtime._recipient_tenure_flags(
        loaded.table("person"), loaded.table("household"), loaded.table("spm_unit")
    )
    owner = head & (tenure["is_homeowner"].to_numpy() == 1)
    mortgaged = tenure["has_mortgage"].to_numpy() == 1

    def with_equity(row: int, value: float) -> Frame:
        edited = {entity: loaded.table(entity).copy() for entity in loaded.entities}
        column = edited["person"].columns.get_loc("home_equity")
        edited["person"].iloc[row, column] = value
        return Frame(
            edited,
            loaded.schema,
            {entity: loaded.weights_for(entity) for entity in loaded.weighted_entities},
        )

    outright = with_equity(int(np.flatnonzero(owner & ~mortgaged)[0]), -10_000.0)
    outright_gate = us_scf_wealth_signal_gate(outright)
    assert not outright_gate.passed
    assert any("without a mortgage" in f for f in outright_gate.failures)
    underwater = with_equity(int(np.flatnonzero(owner & mortgaged)[0]), -10_000.0)
    assert us_scf_wealth_signal_gate(underwater).passed


def test_blend_assignment_digest_binds_snap_reports_sources_and_leaves(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    person = sipp_scf_blend_case["person"]
    blended = sipp_scf_blend_case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    stamped = person.copy()
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        stamped[column] = blended[column].to_numpy(dtype=np.float64)
    assert scf_wealth_runtime._blend_assignment_failure(stamped, audit) is None
    # Rows in another order, ids in another integer dtype: the same frame.
    shuffled = stamped.iloc[::-1].astype(
        {"person_id": "int32", "person_household_id": "int32"}
    )
    assert scf_wealth_runtime._blend_assignment_failure(shuffled, audit) is None
    # Leaves stored losslessly in another way: the same frame too.
    relabelled = stamped.astype({"stock_assets": "Float64", "bond_assets": object})
    assert scf_wealth_runtime._blend_assignment_failure(relabelled, audit) is None

    carrier, snap, _ = scf_wealth_runtime._blend_source_assignment(
        stamped, seed=int(audit["seed"]), time_period=int(audit["time_period"])
    )
    leaf = stamped.index[np.flatnonzero(carrier)[0]]
    edited = stamped.copy()
    edited.loc[leaf, "stock_assets"] += 1.0
    assert scf_wealth_runtime._blend_assignment_failure(edited, audit) is not None
    reporter = stamped.index[np.flatnonzero(carrier)[np.flatnonzero(snap)[0]]]
    unreported = stamped.copy()
    members = (
        unreported["person_household_id"]
        == unreported.loc[reporter, "person_household_id"]
    )
    unreported.loc[members, "SPM_SNAPSUB"] = 0.0
    assert scf_wealth_runtime._blend_assignment_failure(unreported, audit) is not None
    assert "no assignment digest" in scf_wealth_runtime._blend_assignment_failure(
        stamped, {k: v for k, v in audit.items() if k != "assignment_sha256"}
    )


def _snap_swap(person: pd.DataFrame, *, seed: int) -> tuple[pd.DataFrame, int, int]:
    """Swap SNAP reports between two coin-SCF households, keeping every count.

    Returns the edited person table and the two households: the first
    reported SNAP and now does not; the second now does.
    """

    carrier, snap, _ = scf_wealth_runtime._blend_source_assignment(
        person, seed=seed, time_period=TIME_PERIOD
    )
    households = person.loc[carrier, "person_household_id"].to_numpy()
    coin = financial_asset_source_is_scf(
        person.loc[carrier, "person_household_id"], seed=seed, time_period=TIME_PERIOD
    )
    reporter = int(households[np.flatnonzero(snap & coin)[0]])
    other = int(households[np.flatnonzero(~snap & coin)[0]])
    swapped = person.copy()
    reports = swapped["SPM_SNAPSUB"].to_numpy(dtype=np.float64).copy()
    of_reporter = swapped["person_household_id"].to_numpy() == reporter
    of_other = swapped["person_household_id"].to_numpy() == other
    reports[of_other] = reports[of_reporter].max()
    reports[of_reporter] = 0.0
    swapped["SPM_SNAPSUB"] = reports
    return swapped, reporter, other


def _median_preserving_snap_swap(
    person: pd.DataFrame, *, seed: int, audit: dict[str, object]
) -> pd.DataFrame:
    """Swap SNAP reports between two coin-SCF households, keeping the medians.

    Like :func:`_snap_swap`, but the pair is chosen so the SCF- and
    SIPP-selected head bank medians stay the recorded ones, so every check
    the gate had before the digest still passes and only the digest can see
    the swap.
    """

    carrier, snap, source = scf_wealth_runtime._blend_source_assignment(
        person, seed=seed, time_period=TIME_PERIOD
    )
    households = person.loc[carrier, "person_household_id"].to_numpy()
    coin = financial_asset_source_is_scf(
        person.loc[carrier, "person_household_id"], seed=seed, time_period=TIME_PERIOD
    )
    bank = person.loc[carrier, "bank_account_assets"].to_numpy(dtype=np.float64)
    for reporter in np.flatnonzero(snap & coin):
        for other in np.flatnonzero(~snap & coin):
            moved = source.copy()
            moved[reporter] = True
            moved[other] = False
            scf_median = float(np.median(bank[moved]))
            sipp_median = float(np.median(bank[~moved]))
            if (
                np.isclose(scf_median, float(audit["scf_selected_bank_median"]))
                and np.isclose(sipp_median, float(audit["sipp_selected_bank_median"]))
                and sipp_median < scf_median
            ):
                swapped = person.copy()
                reports = swapped["SPM_SNAPSUB"].to_numpy(dtype=np.float64).copy()
                ids = swapped["person_household_id"].to_numpy()
                of_reporter = ids == households[reporter]
                of_other = ids == households[other]
                reports[of_other] = reports[of_reporter].max()
                reports[of_reporter] = 0.0
                swapped["SPM_SNAPSUB"] = reports
                return swapped
    raise AssertionError("the fixture has no median-preserving SNAP swap")


def _blend_stage_frame(case: dict[str, object]) -> Frame:
    """The blend fixture's leaves and audit on a frame, balance sheet drawn."""

    person = case["person"]
    blended = case["blended"]
    assert isinstance(person, pd.DataFrame)
    assert isinstance(blended, pd.DataFrame)
    base = _us_frame(person)
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        tables["person"][column] = blended[column].to_numpy(dtype=np.float64)
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = dict(
        blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )
    scf_wealth_runtime._write_balance_sheet(
        tables,
        case["scf_donor"],
        seed=int(case["seed"]),
        n_estimators=int(case["n_estimators"]),
    )
    return Frame(
        tables,
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )


def test_with_inputs_redraws_leaves_carried_past_a_snap_report_swap(
    monkeypatch, sipp_scf_blend_case: dict[str, object]
) -> None:
    frame = _blend_stage_frame(sipp_scf_blend_case)
    seed = int(sipp_scf_blend_case["seed"])
    calls: list[int] = []
    real = scf_wealth_runtime.impute_us_sipp_scf_financial_assets

    def counted(recipient, scf_donor, sipp_donor, *, seed, time_period, **_):
        calls.append(seed)
        return real(
            recipient,
            scf_donor,
            sipp_donor,
            seed=seed,
            time_period=time_period,
            n_estimators=int(sipp_scf_blend_case["n_estimators"]),
        )

    monkeypatch.setattr(
        scf_wealth_runtime, "impute_us_sipp_scf_financial_assets", counted
    )
    kept = with_us_scf_wealth_inputs(
        frame,
        seed=seed,
        time_period=TIME_PERIOD,
        scf_donor=sipp_scf_blend_case["scf_donor"],
        sipp_donor=sipp_scf_blend_case["sipp_donor"],
    )
    # The untouched frame's leaves match the audit, so they are kept.
    assert calls == []
    tables = {entity: kept.table(entity).copy() for entity in kept.entities}
    tables["person"], _, other = _snap_swap(tables["person"], seed=seed)
    swapped = Frame(
        tables,
        kept.schema,
        {entity: kept.weights_for(entity) for entity in kept.weighted_entities},
    )
    out = with_us_scf_wealth_inputs(
        swapped,
        seed=seed,
        time_period=TIME_PERIOD,
        scf_donor=sipp_scf_blend_case["scf_donor"],
        sipp_donor=sipp_scf_blend_case["sipp_donor"],
    )
    # The household that now reports SNAP no longer matches the audit's
    # assignment, so the leaves are redrawn: they are a fresh blend of the
    # swapped frame, and that household's leaves are no longer its SCF ones.
    assert calls == [seed]
    person = out.table("person")
    audit = person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert scf_wealth_runtime._blend_assignment_failure(person, audit) is None
    fresh = real(
        swapped.table("person"),
        sipp_scf_blend_case["scf_donor"],
        sipp_scf_blend_case["sipp_donor"],
        seed=seed,
        time_period=TIME_PERIOD,
        n_estimators=int(sipp_scf_blend_case["n_estimators"]),
    )
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        np.testing.assert_array_equal(
            person[column].to_numpy(dtype=np.float64),
            fresh[column].to_numpy(dtype=np.float64),
        )
    carrier, snap, source = scf_wealth_runtime._blend_source_assignment(
        person, seed=seed, time_period=TIME_PERIOD
    )
    households = person.loc[carrier, "person_household_id"].to_numpy()
    position = int(np.flatnonzero(households == other)[0])
    assert snap[position] and not source[position]
    row = person.index[np.flatnonzero(carrier)[position]]
    before = kept.table("person").loc[row, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)]
    after = person.loc[row, list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)]
    assert not np.array_equal(
        before.to_numpy(dtype=np.float64), after.to_numpy(dtype=np.float64)
    )


def test_required_gate_refuses_leaves_whose_snap_reports_changed(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    frame = _blend_stage_frame(sipp_scf_blend_case)
    assert us_scf_wealth_signal_gate(frame, require_sipp_blend=True).passed
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = _median_preserving_snap_swap(
        tables["person"],
        seed=int(sipp_scf_blend_case["seed"]),
        audit=frame.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY],
    )
    swapped = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    gate = us_scf_wealth_signal_gate(swapped, require_sipp_blend=True)
    assert not gate.passed
    assert any(
        "does not attest this frame's SNAP reports" in failure
        for failure in gate.failures
    ), gate.failures
    # The swap keeps the counts, shares, medians and low tail the audit
    # records, so the gate's other checks pass; only the digest catches it.
    assert len(gate.failures) == 1, gate.failures
    assert not any("source counts" in failure for failure in gate.failures)


def test_blend_gives_the_sipp_model_exact_household_ids(monkeypatch) -> None:
    import microcosm.build.us_runtime.sipp_financial_assets as sipp_runtime

    rows = _person_rows(240)
    wide = {239: 2**53, 240: 2**53 + 1}
    rows["person_household_id"] = pd.Series(
        [wide.get(int(h), float(h)) for h in rows["person_household_id"]],
        dtype=object,
    )
    # The SIPP model's own head rule reads the ids as stored, exactly.
    assert int(sipp_runtime._household_head_mask(rows).sum()) == 240
    heads: list[int] = []
    id_dtypes: list[tuple[str, str]] = []
    real = scf_wealth_runtime.impute_us_sipp_financial_assets

    def spy(person, *args, **kwargs):
        heads.append(int(sipp_runtime._household_head_mask(person).sum()))
        id_dtypes.append(
            (
                str(person["person_household_id"].dtype),
                str(person["person_spm_unit_id"].dtype),
            )
        )
        return real(person, *args, **kwargs)

    monkeypatch.setattr(scf_wealth_runtime, "impute_us_sipp_financial_assets", spy)
    out = with_us_scf_wealth_inputs(
        _us_frame(rows),
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
        sipp_donor=_sipp_donor_table(),
    )
    assert heads == [240]
    assert id_dtypes == [("int64", "int64")]
    # Every fourth household reports SNAP: 60 of 240. Read lossily, the two
    # wide SPM-unit ids collide and the SNAP flag cannot be mapped.
    blend_audit = out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert blend_audit["snap_reported_household_count"] == 60
    # The digest reads the wide ids exactly, so the stage's own output matches.
    assert (
        scf_wealth_runtime._blend_assignment_failure(out.table("person"), blend_audit)
        is None
    )
    gate = us_scf_wealth_signal_gate(out, require_balance_sheet_audit=True)
    assert gate.passed, gate.failures
    blend_gate = us_scf_wealth_signal_gate(out, require_sipp_blend=True)
    assert blend_gate.passed, blend_gate.failures


def _first_zero_non_head(person: pd.DataFrame, column: str) -> int:
    """Row position of the first non-householder holding no ``column``."""

    head = person["is_household_head"].to_numpy() == 1
    zero = pd.to_numeric(person[column]).to_numpy() == 0
    return int(np.flatnonzero(~head & zero)[0])


def test_with_inputs_redraws_a_negative_carried_leaf() -> None:
    # A negative leaf would be added into net worth and fed to the model, so
    # the stage treats it like a nonfinite one and redraws the seeded leaves.
    frame = _us_frame(_person_rows(200))
    once = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=_donor_table()
    )
    tables = {entity: once.table(entity).copy() for entity in once.entities}
    row = _first_zero_non_head(tables["person"], "stock_assets")
    tables["person"].iloc[
        row, tables["person"].columns.get_loc("stock_assets")
    ] = -10_000.0
    damaged = Frame(
        tables,
        once.schema,
        {entity: once.weights_for(entity) for entity in once.weighted_entities},
    )
    again = with_us_scf_wealth_inputs(
        damaged, seed=42, time_period=TIME_PERIOD, scf_donor=_donor_table()
    )
    leaves = list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)
    assert (again.table("person")[leaves].to_numpy() >= 0).all()
    pd.testing.assert_frame_equal(
        again.table("person")[leaves], once.table("person")[leaves]
    )
    np.testing.assert_array_equal(
        again.table("household")["net_worth"].to_numpy(),
        once.table("household")["net_worth"].to_numpy(),
    )
    assert us_scf_wealth_signal_gate(again).passed


def test_balance_sheet_refuses_a_negative_liquid_leaf() -> None:
    frame = _us_frame(_person_rows(20))
    donor = _donor_table()
    leaves = impute_us_scf_financial_assets(
        frame.table("person"), donor, seed=0, n_estimators=5
    )
    leaves.iloc[3, leaves.columns.get_loc("bond_assets")] = -1.0
    with pytest.raises(ValueError, match="negative liquid leaves"):
        impute_us_scf_balance_sheet(
            frame.table("person"),
            frame.table("household"),
            frame.table("spm_unit"),
            donor,
            leaves,
            seed=0,
            n_estimators=5,
        )


@pytest.mark.parametrize("audit", [True, False])
def test_gate_refuses_a_negative_liquid_leaf(audit: bool) -> None:
    # With the audit the digest moves too; without it (a frame read back from
    # H5) the leaf check alone catches it.
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    row = _first_zero_non_head(tables["person"], "stock_assets")
    tables["person"].iloc[
        row, tables["person"].columns.get_loc("stock_assets")
    ] = -10_000.0
    if not audit:
        tables["household"].attrs.pop(BALANCE_SHEET_AUDIT_KEY)
    damaged = Frame(
        tables,
        out.schema,
        {entity: out.weights_for(entity) for entity in out.weighted_entities},
    )
    gate = us_scf_wealth_signal_gate(damaged)
    assert not gate.passed
    assert "stock_assets: 1 negative value(s)." in gate.failures


def test_gate_sums_liquid_leaves_as_the_draw_does_whatever_their_dtype() -> None:
    # Stored as float32, $100,000 and $0.001 add to $100,000; the same values
    # as float64 do not. The draw and the gate read the leaves the same way,
    # so the gate's liquid sum is the draw's after a lossless upcast.
    frame = _us_frame(_person_rows(40))
    person = frame.table("person")
    head = person["is_household_head"].to_numpy() == 1
    bank = np.where(head, 1_000.0 * np.arange(1, len(person) + 1), 0.0)
    stock = np.zeros(len(person))
    first = int(np.flatnonzero(head)[0])
    bank[first], stock[first] = 100_000.0, 0.001
    leaves = pd.DataFrame(
        {
            "bank_account_assets": bank.astype(np.float32),
            "stock_assets": stock.astype(np.float32),
            "bond_assets": np.zeros(len(person), dtype=np.float32),
        },
        index=person.index,
    )
    household_result, _ = impute_us_scf_balance_sheet(
        person,
        frame.table("household"),
        frame.table("spm_unit"),
        _donor_table(),
        leaves,
        seed=0,
        n_estimators=5,
    )
    upcast = person.assign(**leaves.astype(np.float64))
    np.testing.assert_array_equal(
        household_result["liquid_assets"].to_numpy(dtype=np.float64),
        scf_wealth_runtime._household_liquid(upcast, frame.table("household")),
    )
    assert household_result["liquid_assets"].iloc[0] != 100_000.0
    # Two members holding the same leaf, stored float32 in reverse person_id
    # order, sum as their float64 values in person_id order.
    person = pd.DataFrame(
        {
            "person_id": [4, 3, 2, 1],
            "person_household_id": [2, 2, 1, 1],
            "bank_account_assets": np.array(
                [0.001, 100_000.0, 0.001, 100_000.0], dtype=np.float32
            ),
            "stock_assets": np.zeros(4, dtype=np.float32),
            "bond_assets": np.zeros(4, dtype=np.float32),
        }
    )
    household = pd.DataFrame({"household_id": [1, 2]})
    stored = scf_wealth_runtime._household_liquid(person, household)
    upcast = person.iloc[::-1].astype({"bank_account_assets": np.float64})
    np.testing.assert_array_equal(
        stored, scf_wealth_runtime._household_liquid(upcast, household)
    )
    assert stored[0] == np.float64(np.float32(100_000.0)) + np.float64(
        np.float32(0.001)
    )


def test_load_donor_refuses_a_nonfinite_identity(tmp_path) -> None:
    # Eight large finite terms overflow two component sums, so the row's gap
    # is NaN; it must fail rather than slip past the maximum, and so must a
    # separate $9 gap.
    raw = _raw_scf_summary()
    for column in ("cds", "savbnd", "cashli", "othma", "othfin"):
        raw[column] = raw[column].astype(np.float64)
        raw.loc[5, column] = 8e307
    for column in ("oth_inst", "othloc", "odebt"):
        raw[column] = raw[column].astype(np.float64)
        raw.loc[5, column] = 8e307
    raw.loc[3, "ccbal"] = raw.loc[3, "ccbal"] + 9.0
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    with pytest.raises(
        ValueError, match=r"do not sum to networth on 2 row\(s\) \(1 nonfinite\)"
    ):
        load_scf_2022_financial_asset_donor(path)


@pytest.mark.parametrize("column", ["mrthel", "houses", "othloc"])
def test_load_donor_refuses_a_negative_unsigned_term(tmp_path, column: str) -> None:
    # A negative debt or gross value can close the identity (networth moves
    # with it) yet give a mortgage owner positive home equity on no home.
    raw = _raw_scf_summary()
    raw[column] = raw[column].astype(np.float64)
    raw["networth"] = raw["networth"].astype(np.float64)
    sign = 1.0 if column == "houses" else -1.0
    shift = -500.0 - raw.loc[3, column]
    raw.loc[3, column] = -500.0
    raw.loc[3, "networth"] = raw.loc[3, "networth"] + sign * shift
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    with pytest.raises(ValueError, match=f"column '{column}' has 1 negative value"):
        load_scf_2022_financial_asset_donor(path)


def test_balance_sheet_refuses_a_negative_unsigned_donor_component() -> None:
    # A donor passed in directly is checked too; signed equity may be negative.
    frame = _us_frame(_person_rows(20))
    donor = _donor_table()
    donor.loc[donor.index[0], "scf_business_equity"] = -5_000.0
    donor.loc[donor.index[0], "scf_primary_residence_debt"] = -5_000.0
    with pytest.raises(ValueError, match="'scf_primary_residence_debt' has 1 negative"):
        impute_us_scf_balance_sheet(
            frame.table("person"),
            frame.table("household"),
            frame.table("spm_unit"),
            donor,
            impute_us_scf_financial_assets(
                frame.table("person"), donor, seed=0, n_estimators=5
            ),
            seed=0,
            n_estimators=5,
        )


def _with_tables(frame: Frame, tables: dict[str, pd.DataFrame]) -> Frame:
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )


def test_real_values_read_integers_float64_holds_past_2_53() -> None:
    """Past 2**53 float64 holds only some integers: those read exactly, as the
    float64 copy does, and ``pd.NaT`` in object storage reads as missing, as
    ``pd.to_numeric`` reads it."""

    table = pd.DataFrame(
        {
            "int64": pd.Series([2**54, -(2**60)], dtype="int64"),
            "uint64": pd.Series([2**63, 0], dtype="uint64"),
            "objects": pd.Series([2**54, pd.NaT], dtype=object),
        }
    )
    np.testing.assert_array_equal(
        scf_wealth_runtime._real_values(table, ("int64", "uint64", "objects")),
        np.array([[2.0**54, 2.0**63, 2.0**54], [-(2.0**60), 0.0, np.nan]]),
    )
    order = np.arange(2)
    as_floats = table.astype({"int64": np.float64, "uint64": np.float64})
    assert scf_wealth_runtime._canonical_value_bytes(
        table, ("int64", "uint64"), order
    ) == scf_wealth_runtime._canonical_value_bytes(
        as_floats, ("int64", "uint64"), order
    )


def test_real_values_read_lossless_storage_exactly() -> None:
    lossless = pd.DataFrame(
        {
            "int32": pd.Series([1, -2, 3], dtype="int32"),
            "uint16": pd.Series([1, 2, 3], dtype="uint16"),
            "float32": pd.Series([0.5, 1.5, -2.25], dtype="float32"),
            "nullable_float": pd.Series([0.5, None, 2.0], dtype="Float64"),
            "nullable_int": pd.Series([1, None, 2**53], dtype="Int64"),
            "objects": pd.Series([1, 2.5, None], dtype=object),
        }
    )
    np.testing.assert_array_equal(
        scf_wealth_runtime._real_values(lossless, tuple(lossless.columns)),
        np.array(
            [
                [1.0, 1.0, 0.5, 0.5, 1.0, 1.0],
                [-2.0, 2.0, 1.5, np.nan, np.nan, 2.5],
                [3.0, 3.0, -2.25, 2.0, 2.0**53, np.nan],
            ]
        ),
    )


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([1.0 + 1j, 2.0]),
        pd.Series([1.0, complex(2.0, 1.0)], dtype=object),
        pd.Series([True, False]),
        pd.Series([True, None], dtype="boolean"),
        pd.Series([2**53 + 1, 0], dtype="int64"),
        pd.Series([2**64 - 1, 0], dtype="uint64"),
        pd.Series([1, 2**53 + 1], dtype=object),
        pd.Series([1.0, True], dtype=object),
        pd.Series(["100", "200"], dtype=object),
        pd.Series(["100", "200"], dtype="string"),
        pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"])),
        pd.Series([1.0, np.timedelta64(1, "D")], dtype=object),
        pd.Series([1.0, np.timedelta64(5, "ns")], dtype=object),
        pd.Series([1.0, np.timedelta64("NaT")], dtype=object),
        pd.Series([1.0, np.datetime64("2024-01-01")], dtype=object),
        pd.Series([1.0, Decimal("0.1")], dtype=object),
        pd.Series([1.0, Decimal.from_float(1234.5678)], dtype=object),
        pd.Series([1.0, Fraction(1, 3)], dtype=object),
    ],
    ids=[
        "complex",
        "object_complex",
        "bool",
        "nullable_bool",
        "int_past_2_53",
        "uint_past_2_53",
        "object_int_past_2_53",
        "object_bool",
        "object_text",
        "string",
        "datetime",
        "object_duration_days",
        "object_duration_nanoseconds",
        "object_duration_not_a_time",
        "object_date",
        "object_decimal",
        "object_exact_decimal",
        "object_fraction",
    ],
)
def test_real_values_refuse_storage_float64_would_change(values: pd.Series) -> None:
    """A real part, a parsed string, a rounded integer or a duration is not the
    stored amount; a NumPy duration is a NumPy integer type, and a
    day-resolution one cannot be converted, so it is refused, never raised
    past the reader. Stored amounts are floats or integers, so Decimals and
    Fractions are refused too, even when float64 holds them."""

    with pytest.raises(ValueError, match="stock_assets"):
        scf_wealth_runtime._real_values(
            pd.DataFrame({"stock_assets": values}), ("stock_assets",)
        )


def test_canonical_value_bytes_keep_the_plain_float64_reading() -> None:
    """The reader only refuses storage: values float64 holds read as before, so
    the digests, and the draws they attest, do not move (microcosm#49). The
    exceptions are object leaves holding Decimals, Fractions, durations or
    dates, which the reader now refuses."""

    table = pd.DataFrame(
        {
            "a": np.array([0.0, -0.0, 1.5, np.nan, np.inf, -np.inf]),
            "b": pd.Series([1, 2, 3, 4, 5, 6], dtype="int32"),
            "c": pd.Series([0.25, None, 2.0, 3.0, None, 1.0], dtype="Float64"),
            "d": pd.Series([1, 2.5, None, 4, 5, 6.0], dtype=object),
        }
    )
    columns = ("a", "b", "c", "d")
    order = np.array([5, 3, 1, 0, 2, 4])
    plain = (
        table.loc[:, list(columns)]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64, na_value=np.nan)[order]
    )
    kind = np.select(
        [np.isnan(plain), np.isposinf(plain), np.isneginf(plain)],
        [1, 2, 3],
        default=0,
    ).astype(np.int8)
    canonical = np.where(kind == 0, plain, 0.0) + 0.0
    expected = kind.tobytes() + np.ascontiguousarray(canonical, dtype="<f8").tobytes()
    assert scf_wealth_runtime._canonical_value_bytes(table, columns, order) == expected


@pytest.mark.parametrize(
    "edit",
    [
        "complex_leaf",
        "object_complex_leaf",
        "text_leaf",
        "object_duration_leaf",
        "complex_home_equity",
        "complex_net_worth",
    ],
)
def test_required_gate_refuses_a_value_float64_would_change(
    sipp_scf_blend_case: dict[str, object], edit: str
) -> None:
    frame = _blend_stage_frame(sipp_scf_blend_case)
    assert us_scf_wealth_signal_gate(frame, require_sipp_blend=True).passed
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    person = tables["person"]
    household = tables["household"]
    stock_row = int(np.flatnonzero(person["stock_assets"].to_numpy() > 0)[0])
    equity_row = int(np.flatnonzero(person["home_equity"].to_numpy() > 0)[0])
    if edit == "complex_leaf":
        column = "stock_assets"
        values = person[column].astype(np.complex128)
        values.iloc[stock_row] += 1j
    elif edit == "object_complex_leaf":
        column = "stock_assets"
        values = person[column].astype(object)
        values.iloc[stock_row] = complex(values.iloc[stock_row], 1.0)
    elif edit == "text_leaf":
        column = "stock_assets"
        values = person[column].astype(object)
        values.iloc[stock_row] = str(values.iloc[stock_row])
    elif edit == "object_duration_leaf":
        # A failure, not the TypeError int() raises on a day-resolution one.
        column = "stock_assets"
        values = person[column].astype(object)
        values.iloc[stock_row] = np.timedelta64(1, "D")
    elif edit == "complex_home_equity":
        column = "home_equity"
        values = person[column].astype(np.complex128)
        values.iloc[equity_row] += 1j
    else:
        column = "net_worth"
        values = household[column].astype(np.complex128)
        values.iloc[0] += 1j
    (household if column == "net_worth" else person)[column] = values
    gate = us_scf_wealth_signal_gate(
        _with_tables(frame, tables), require_sipp_blend=True
    )
    assert not gate.passed
    assert any(column in failure for failure in gate.failures), gate.failures
    if column == "stock_assets":
        audit = person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
        assert scf_wealth_runtime._blend_assignment_failure(person, audit) is not None


def test_with_inputs_redraws_a_carried_leaf_float64_would_change() -> None:
    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    person = tables["person"]
    row = int(np.flatnonzero(person["stock_assets"].to_numpy() > 0)[0])
    values = person["stock_assets"].astype(np.complex128)
    values.iloc[row] += 1j
    person["stock_assets"] = values
    again = with_us_scf_wealth_inputs(
        _with_tables(out, tables),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    # Redrawn on the same seed: real leaves, the first call's values.
    stock = again.table("person")["stock_assets"]
    assert stock.dtype == np.float64
    np.testing.assert_array_equal(
        stock.to_numpy(), out.table("person")["stock_assets"].to_numpy()
    )


@pytest.mark.parametrize(
    "damage",
    [
        "snap_count_zero",
        "stale_predictors",
        "schema_relabelled",
        "other_probability",
        "threshold_edited",
        "share_edited",
        "unforced_share_edited",
        "count_fraction",
        "count_text",
        "count_boolean",
        "seed_text",
        "count_none",
        "median_none",
        "median_text",
        "low_tail_none",
        "scf_only_out_of_range",
        "unknown_field",
        "probability_overflow",
        "share_overflow",
        "threshold_nudged",
        "median_nudged",
    ],
)
def test_required_gate_checks_the_blend_audit_metadata(
    sipp_scf_blend_case: dict[str, object], damage: str
) -> None:
    """Every published field must describe the frame; a field of the wrong type
    is a failure, not an exception."""

    frame = _blend_stage_frame(sipp_scf_blend_case)
    audit = dict(frame.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    assert us_scf_wealth_signal_gate(frame, require_sipp_blend=True).passed
    assert audit["snap_reported_household_count"] > 1
    key, value = {
        "snap_count_zero": ("snap_reported_household_count", 0),
        "stale_predictors": (
            "scf_predictors",
            list(SCF_FINANCIAL_ASSET_PREDICTORS)[:-1],
        ),
        "schema_relabelled": ("schema_version", 3),
        "other_probability": ("scf_probability", 0.7),
        "threshold_edited": ("bank_low_tail_threshold", 5_000.0),
        "share_edited": ("scf_household_share", 0.99),
        "unforced_share_edited": (
            "scf_share_among_households_not_reporting_snap",
            float(audit["scf_share_among_households_not_reporting_snap"]) + 0.01,
        ),
        "count_fraction": ("scf_household_count", audit["scf_household_count"] + 0.5),
        "count_text": ("household_count", str(audit["household_count"])),
        "count_boolean": ("snap_reported_household_count", True),
        "seed_text": ("seed", str(audit["seed"])),
        "count_none": ("household_count", None),
        "median_none": ("scf_selected_bank_median", None),
        "median_text": (
            "sipp_selected_bank_median",
            str(audit["sipp_selected_bank_median"]),
        ),
        "low_tail_none": ("blended_bank_low_tail_share", None),
        "scf_only_out_of_range": ("scf_only_bank_low_tail_share", -1.0),
        # The gate publishes the audit whole, so a field the draw does not
        # write is refused, not published unchecked.
        "unknown_field": ("scf_household_share_among_owners", 0.99),
        "probability_overflow": ("scf_probability", 10**400),
        "share_overflow": ("scf_household_share", 10**400),
        # The draw writes these exactly, so no tolerance admits an edit.
        "threshold_nudged": ("bank_low_tail_threshold", 2_000.01),
        "median_nudged": (
            "scf_selected_bank_median",
            float(audit["scf_selected_bank_median"]) + 0.01,
        ),
    }[damage]
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {**audit, key: value}
    gate = us_scf_wealth_signal_gate(
        _with_tables(frame, tables), require_sipp_blend=True
    )
    assert not gate.passed
    assert any(key in failure for failure in gate.failures), gate.failures


def test_audit_free_gate_refuses_liquid_leaves_moved_off_their_carrier(
    tmp_path, sipp_scf_blend_case: dict[str, object]
) -> None:
    from microcosm.build.frame_checkpoint import (
        load_frame_checkpoint,
        write_frame_checkpoint,
    )

    frame = _blend_stage_frame(sipp_scf_blend_case)
    path = tmp_path / "blend.h5"
    write_frame_checkpoint(path, frame)
    loaded = load_frame_checkpoint(path).frame
    # The writer drops both audits. The blend's output meets the frame checks,
    # leaf placement included when asked for, and the required gate names
    # both audits.
    assert FINANCIAL_ASSET_BLEND_AUDIT_KEY not in loaded.table("person").attrs
    assert BALANCE_SHEET_AUDIT_KEY not in loaded.table("household").attrs
    assert us_scf_wealth_signal_gate(loaded).passed
    assert us_scf_wealth_signal_gate(loaded, require_blend_carrier=True).passed
    required = us_scf_wealth_signal_gate(loaded, require_sipp_blend=True)
    assert any("Balance-sheet audit is missing" in f for f in required.failures)
    assert any("SIPP/SCF blend audit is missing" in f for f in required.failures)
    # With both audits put back, the frame read back is the draw's own.
    tables = {entity: loaded.table(entity).copy() for entity in loaded.entities}
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = dict(
        frame.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )
    tables["household"].attrs[BALANCE_SHEET_AUDIT_KEY] = dict(
        frame.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]
    )
    reattached = us_scf_wealth_signal_gate(
        _with_tables(loaded, tables), require_sipp_blend=True
    )
    assert reattached.passed, reattached.failures

    # A bank balance moved to a partner keeps every share and total the
    # audit-free gate had; the carrier check sees it when the caller asks for
    # the blend's carrier rule. A default call does not: the SCF-only stage
    # keeps leaves wherever a frame carries them.
    person = loaded.table("person")
    carrier = scf_wealth_runtime._household_head_mask(person)
    bank = person["bank_account_assets"].to_numpy(dtype=np.float64)
    ids = person["person_household_id"].to_numpy()
    held = int(np.flatnonzero(carrier & (bank > 0))[0])
    partner = int(np.flatnonzero(~carrier & (ids == ids[held]))[0])
    assert bank[partner] == 0.0
    moved = {entity: loaded.table(entity).copy() for entity in loaded.entities}
    column = moved["person"].columns.get_loc("bank_account_assets")
    moved["person"].iloc[partner, column] = bank[held]
    moved["person"].iloc[held, column] = 0.0
    assert us_scf_wealth_signal_gate(_with_tables(loaded, moved)).passed
    gate = us_scf_wealth_signal_gate(
        _with_tables(loaded, moved), require_blend_carrier=True
    )
    assert not gate.passed
    assert any("lowest line number" in f for f in gate.failures), gate.failures


def test_leaf_placement_reads_tied_line_numbers_whatever_the_row_order() -> None:
    person = pd.DataFrame(
        {
            "person_household_id": [1, 1, 2, 2],
            "A_LINENO": [1, 1, 1, 2],
            "bank_account_assets": [0.0, 500.0, 300.0, 0.0],
            "stock_assets": [0.0, 0.0, 0.0, 0.0],
            "bond_assets": [0.0, 0.0, 0.0, 0.0],
        }
    )
    check = scf_wealth_runtime._liquid_leaf_placement_failures
    # Household 1's two members tie on line 1: either may carry the leaves,
    # so a reorder that moves the row-position fallback changes nothing.
    assert check(person) == []
    assert check(person.iloc[::-1]) == []
    shared = person.copy()
    shared.loc[0, "stock_assets"] = 10.0
    assert any("more than one person" in f for f in check(shared))
    off = person.copy()
    off.loc[3, "bond_assets"] = 10.0
    assert any("lowest line number" in f for f in check(off))
    assert any(
        "carrier cannot be read" in f for f in check(person.drop(columns="A_LINENO"))
    )
    # Line numbers are read as the head rule reads them, without a float
    # cast, so two wide ones stay apart; a complex one cannot be read.
    wide = person.copy()
    wide["A_LINENO"] = pd.Series([2**53, 2**53 + 1, 1, 2], dtype="int64")
    assert any("lowest line number" in f for f in check(wide))
    complex_lines = person.copy()
    complex_lines["A_LINENO"] = person["A_LINENO"].astype(np.complex128)
    assert any("carrier cannot be read" in f for f in check(complex_lines))


def test_stage_redraws_null_leaves_read_back_from_h5_and_passes_the_required_gate(
    monkeypatch, tmp_path, sipp_scf_blend_case: dict[str, object]
) -> None:
    """The pool defers the leaves as nulls to this stage (microcosm#49 review):
    a frame read back from H5 has no audits, so the stage draws them."""

    from microcosm.build.frame_checkpoint import (
        load_frame_checkpoint,
        write_frame_checkpoint,
    )

    person = sipp_scf_blend_case["person"]
    assert isinstance(person, pd.DataFrame)
    person = person.copy()
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        person[column] = np.nan
    path = tmp_path / "pool.h5"
    write_frame_checkpoint(path, _us_frame(person))
    loaded = load_frame_checkpoint(path).frame
    real = scf_wealth_runtime.impute_us_sipp_scf_financial_assets

    def fewer_trees(recipient, scf_donor, sipp_donor, *, seed, time_period, **_):
        return real(
            recipient,
            scf_donor,
            sipp_donor,
            seed=seed,
            time_period=time_period,
            n_estimators=int(sipp_scf_blend_case["n_estimators"]),
        )

    monkeypatch.setattr(
        scf_wealth_runtime, "impute_us_sipp_scf_financial_assets", fewer_trees
    )

    def stage(frame: Frame) -> Frame:
        return with_us_scf_wealth_inputs(
            frame,
            seed=int(sipp_scf_blend_case["seed"]),
            time_period=TIME_PERIOD,
            scf_donor=sipp_scf_blend_case["scf_donor"],
            sipp_donor=sipp_scf_blend_case["sipp_donor"],
        )

    out = stage(loaded)
    drawn = out.table("person")
    leaves = drawn[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].to_numpy(
        dtype=np.float64
    )
    assert np.isfinite(leaves).all()
    # The same draw as on the frame in memory without the leaf columns.
    fresh = stage(
        _us_frame(person.drop(columns=list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)))
    ).table("person")
    np.testing.assert_array_equal(
        leaves,
        fresh[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)].to_numpy(dtype=np.float64),
    )
    audit = drawn.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert scf_wealth_runtime._blend_assignment_failure(drawn, audit) is None
    gate = us_scf_wealth_signal_gate(out, require_sipp_blend=True)
    assert gate.passed, gate.failures


def test_default_gate_passes_an_scf_only_carry_of_leaves_on_another_member() -> None:
    """The SCF-only stage keeps leaves wherever a frame carries them, so the
    default gate does not apply the blend's carrier rule; a caller that
    requires it still does (microcosm#49 review)."""

    once = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    assert us_scf_wealth_signal_gate(once).passed
    tables = {entity: once.table(entity).copy() for entity in once.entities}
    person = tables["person"]
    carrier = scf_wealth_runtime._household_head_mask(person)
    bank = person["bank_account_assets"].to_numpy(dtype=np.float64, copy=True)
    ids = person["person_household_id"].to_numpy()
    held = int(np.flatnonzero(carrier & (bank > 0))[0])
    partner = int(np.flatnonzero(~carrier & (ids == ids[held]))[0])
    column = person.columns.get_loc("bank_account_assets")
    person.iloc[partner, column] = bank[held]
    person.iloc[held, column] = 0.0
    out = with_us_scf_wealth_inputs(
        _with_tables(once, tables),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    # The carry kept the moved leaf and drew a fresh balance sheet on it.
    kept = out.table("person")["bank_account_assets"].to_numpy(dtype=np.float64)
    assert kept[partner] == bank[held]
    assert kept[held] == 0.0
    gate = us_scf_wealth_signal_gate(out)
    assert gate.passed, gate.failures
    required = us_scf_wealth_signal_gate(out, require_blend_carrier=True)
    assert any("lowest line number" in f for f in required.failures)


@pytest.mark.parametrize(
    "case",
    [
        "blend_count_days",
        "blend_count_nanoseconds",
        "blend_threshold_nanoseconds",
        "blend_predictor_na",
        "sheet_schema_na",
        "sheet_count_days",
        "sheet_head_na",
        "sheet_digest_na",
        "sheet_digest_none",
    ],
)
def test_gate_fails_closed_on_malformed_audit_fields(
    sipp_scf_blend_case: dict[str, object], case: str
) -> None:
    """A field of the wrong type, or a missing marker, is a failure that names
    it, never an exception. A NumPy duration is a NumPy integer type: a
    day-resolution one raises in int(), and a nanosecond one converts to its
    count, so both are refused as numbers (microcosm#49 review)."""

    frame = _blend_stage_frame(sipp_scf_blend_case)
    assert us_scf_wealth_signal_gate(frame, require_sipp_blend=True).passed
    blend = dict(frame.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    sheet = dict(frame.table("household").attrs[BALANCE_SHEET_AUDIT_KEY])
    audit, key, value, fragment = {
        "blend_count_days": (
            blend,
            "snap_reported_household_count",
            np.timedelta64(1, "D"),
            "snap_reported_household_count",
        ),
        "blend_count_nanoseconds": (
            blend,
            "snap_reported_household_count",
            np.timedelta64(int(blend["snap_reported_household_count"]), "ns"),
            "snap_reported_household_count",
        ),
        "blend_threshold_nanoseconds": (
            blend,
            "bank_low_tail_threshold",
            np.timedelta64(2000, "ns"),
            "bank_low_tail_threshold",
        ),
        "blend_predictor_na": (
            blend,
            "scf_predictors",
            [pd.NA, *SCF_FINANCIAL_ASSET_PREDICTORS[1:]],
            "scf_predictors",
        ),
        "sheet_schema_na": (sheet, "schema_version", pd.NA, "another audit schema"),
        "sheet_count_days": (
            sheet,
            "household_count",
            np.timedelta64(1, "D"),
            "not integers",
        ),
        "sheet_head_na": (sheet, "head_selector", pd.NA, "head rule"),
        "sheet_digest_na": (sheet, "state_sha256", pd.NA, "no longer matches"),
        "sheet_digest_none": (sheet, "state_sha256", None, "no longer matches"),
    }[case]
    audit[key] = value
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = blend
    tables["household"].attrs[BALANCE_SHEET_AUDIT_KEY] = sheet
    gate = us_scf_wealth_signal_gate(
        _with_tables(frame, tables), require_sipp_blend=True
    )
    assert not gate.passed
    assert any(fragment in failure for failure in gate.failures), gate.failures


def test_gate_turns_an_unexpected_exception_into_a_failure(
    monkeypatch, sipp_scf_blend_case: dict[str, object]
) -> None:
    """Past the missing-column check the gate fails closed: a check that
    raises becomes a failure naming the exception, never a pass."""

    frame = _blend_stage_frame(sipp_scf_blend_case)

    def broken(*_args, **_kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(scf_wealth_runtime, "_balance_sheet_count_failures", broken)
    gate = us_scf_wealth_signal_gate(frame, require_sipp_blend=True)
    assert not gate.passed
    assert gate.failures == (
        "SCF-wealth gate cannot evaluate the frame: RuntimeError: unexpected",
    )


def test_gate_fails_closed_on_a_nullable_boolean_leaf() -> None:
    """The summary reads the leaves before the frame checks; a nullable
    boolean leaf with a missing value made it raise (as on main). The gate
    now returns a failure instead."""

    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    assert us_scf_wealth_signal_gate(out).passed
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    person = tables["person"]
    flags = pd.array(
        [bool(value > 0) for value in person["bank_account_assets"]],
        dtype="boolean",
    )
    flags[0] = pd.NA
    person["bank_account_assets"] = flags
    gate = us_scf_wealth_signal_gate(_with_tables(out, tables))
    assert not gate.passed
    assert any("cannot evaluate the frame" in f for f in gate.failures), gate.failures


def test_state_digest_binds_outputs_and_householder_not_asset_predictors() -> None:
    """The balance-sheet digest attests the outputs, the householder and their
    tenure, not the asset predictors the draw conditioned on (microcosm#49
    review); the stage redraws on every call, so a rerun picks up an edit."""

    out = with_us_scf_wealth_inputs(
        _us_frame(_person_rows(200)),
        seed=42,
        time_period=TIME_PERIOD,
        scf_donor=_donor_table(),
    )
    digest = out.table("household").attrs[BALANCE_SHEET_AUDIT_KEY]["state_sha256"]
    tables = {entity: out.table(entity).copy() for entity in out.entities}
    person = tables["person"]
    heads = person["is_household_head"].astype(bool).to_numpy()
    column = person.columns.get_loc("employment_income_before_lsr")
    person.iloc[np.flatnonzero(heads), column] += 50_000.0
    assert (
        scf_wealth_runtime._balance_sheet_state_sha256(
            person, tables["household"], tables["spm_unit"]
        )
        == digest
    )
    assert us_scf_wealth_signal_gate(
        _with_tables(out, tables), require_balance_sheet_audit=True
    ).passed
    # A householder's tenure is bound: renting one owner household moves it.
    household = tables["household"]
    household["tenure_type"] = household["tenure_type"].astype(object)
    owner = int(
        np.flatnonzero(
            household["tenure_type"]
            .astype(str)
            .isin(["OWNED_OUTRIGHT", "OWNED_WITH_MORTGAGE"])
            .to_numpy()
        )[0]
    )
    household.iloc[owner, household.columns.get_loc("tenure_type")] = "RENTED"
    assert (
        scf_wealth_runtime._balance_sheet_state_sha256(
            person, household, tables["spm_unit"]
        )
        != digest
    )


@pytest.mark.parametrize(
    "damage",
    ["snap_count_zero", "unknown_field", "median_nudged", "seed_duration_days"],
)
def test_carry_redraws_a_blend_audit_its_gate_refuses(
    monkeypatch, sipp_scf_blend_case: dict[str, object], damage: str
) -> None:
    """Carry and gate share one record check, so carry never keeps a blend
    audit its own gate refuses: an edited or mistyped field is redrawn
    (microcosm#49 review)."""

    frame = _blend_stage_frame(sipp_scf_blend_case)
    seed = int(sipp_scf_blend_case["seed"])
    calls: list[int] = []
    real = scf_wealth_runtime.impute_us_sipp_scf_financial_assets

    def counted(recipient, scf_donor, sipp_donor, *, seed, time_period, **_):
        calls.append(seed)
        return real(
            recipient,
            scf_donor,
            sipp_donor,
            seed=seed,
            time_period=time_period,
            n_estimators=int(sipp_scf_blend_case["n_estimators"]),
        )

    monkeypatch.setattr(
        scf_wealth_runtime, "impute_us_sipp_scf_financial_assets", counted
    )

    def stage(source: Frame) -> Frame:
        return with_us_scf_wealth_inputs(
            source,
            seed=seed,
            time_period=TIME_PERIOD,
            scf_donor=sipp_scf_blend_case["scf_donor"],
            sipp_donor=sipp_scf_blend_case["sipp_donor"],
        )

    kept = stage(frame)
    assert calls == []
    assert us_scf_wealth_signal_gate(kept, require_sipp_blend=True).passed
    fresh_audit = dict(kept.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    key, value = {
        "snap_count_zero": ("snap_reported_household_count", 0),
        "unknown_field": ("scf_household_share_among_owners", 0.5),
        "median_nudged": (
            "scf_selected_bank_median",
            float(fresh_audit["scf_selected_bank_median"]) + 0.01,
        ),
        "seed_duration_days": ("seed", np.timedelta64(seed, "D")),
    }[damage]
    tables = {entity: kept.table(entity).copy() for entity in kept.entities}
    tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
        **fresh_audit,
        key: value,
    }
    edited = _with_tables(kept, tables)
    assert not us_scf_wealth_signal_gate(edited, require_sipp_blend=True).passed
    out = stage(edited)
    assert calls == [seed]
    assert out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] == fresh_audit
    gate = us_scf_wealth_signal_gate(out, require_sipp_blend=True)
    assert gate.passed, gate.failures


def test_required_gate_bounds_the_scf_only_low_tail_by_counts(
    sipp_scf_blend_case: dict[str, object],
) -> None:
    """Each SCF-selected household ships its SCF-only bank, so the SCF-only
    low tail counts at least those households in the blended tail and at
    most those plus every SIPP-selected household (microcosm#49 review)."""

    frame = _blend_stage_frame(sipp_scf_blend_case)
    person = frame.table("person")
    audit = dict(person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY])
    assert us_scf_wealth_signal_gate(frame, require_sipp_blend=True).passed
    n = int(audit["household_count"])
    head_mask, _, source_is_scf = scf_wealth_runtime._blend_source_assignment(
        person, seed=int(audit["seed"]), time_period=int(audit["time_period"])
    )
    head_bank = person.loc[head_mask, "bank_account_assets"].to_numpy(np.float64)
    floor = int(np.count_nonzero(head_bank[source_is_scf] <= 2_000.0))
    blended = float(audit["blended_bank_low_tail_share"])
    recorded = float(audit["scf_only_bank_low_tail_share"])
    assert floor >= 1
    assert (floor + 0.5) / n < blended

    def gate_with(share: float):
        tables = {entity: frame.table(entity).copy() for entity in frame.entities}
        tables["person"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
            **audit,
            "scf_only_bank_low_tail_share": share,
        }
        return us_scf_wealth_signal_gate(
            _with_tables(frame, tables), require_sipp_blend=True
        )

    # Each is a share below the blended one, which is all main checked.
    for share in (0.0, (floor - 1) / n, (floor + 0.5) / n):
        gate = gate_with(share)
        assert not gate.passed
        assert any("scf_only_bank_low_tail_share" in f for f in gate.failures)
    assert gate_with(recorded).passed
    # The bound is a range, not the recorded value.
    if round(recorded * n) > floor:
        assert gate_with(floor / n).passed
