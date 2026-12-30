"""Tests split from packages/microcosm-build/tests/test_us_scf_wealth.py."""

# ruff: noqa: F403, F405
from hypothesis import example, given, settings
from hypothesis import strategies as st

from microcosm.build.us_runtime import sipp_financial_assets
from microcosm.build.us_runtime.scf_wealth import _scf_financial_asset_targets
from test_support.microcosm_build.us_scf_wealth import *


def test_stage_spec_loads_and_declares_outputs() -> None:
    spec = us_scf_wealth_stage_spec()
    assert isinstance(spec, SourceStageSpec)
    assert spec.stage == US_SCF_WEALTH_STAGE_NAME
    for column in (
        *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS,
        *US_SCF_NET_WORTH_OUTPUT_COLUMNS,
    ):
        assert column in spec.outputs


def test_output_columns_are_the_ssi_countable_resource_leaves() -> None:
    assert US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS == (
        "bank_account_assets",
        "stock_assets",
        "bond_assets",
    )


def test_scf_financial_asset_target_components() -> None:
    assert SCF_FINANCIAL_ASSET_TARGET_COMPONENTS == {
        "bank_account_assets": ("liq", "cds"),
        "stock_assets": ("stocks", "nmmf"),
        "bond_assets": ("bond", "savbnd"),
    }


def test_ssi_leaves_draw_on_distinct_scf_fin_constituents() -> None:
    # The Fed's FIN sum in bulletin.macro.txt, line 2177.
    constituents = {
        "liq",
        "cds",
        "nmmf",
        "stocks",
        "bond",
        "retqliq",
        "savbnd",
        "cashli",
        "othma",
        "othfin",
    }
    components = [
        component
        for leaf in SCF_FINANCIAL_ASSET_TARGET_COMPONENTS.values()
        for component in leaf
    ]
    assert len(components) == len(set(components))
    assert set(components) <= constituents
    assert "cds" in SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["bank_account_assets"]
    assert "savbnd" in SCF_FINANCIAL_ASSET_TARGET_COMPONENTS["bond_assets"]


def test_net_worth_target_is_the_direct_signed_scf_anchor() -> None:
    assert SCF_NET_WORTH_TARGET_COMPONENTS == {"net_worth": ("networth",)}
    assert US_SCF_NET_WORTH_OUTPUT_COLUMNS == ("net_worth",)
    assert US_SCF_WEALTH_NONCONSTANT_HOUSEHOLD_COLUMNS == ("net_worth",)

    spec = us_scf_wealth_stage_spec()
    derivation = next(
        operation
        for operation in spec.operations
        if operation.kind == "derive"
        and "net_worth_anchor" in operation.parameters["outputs"]
    )
    assert derivation.parameters["net_worth_source_column"] == "networth"
    fit = next(
        operation
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
    )
    assert fit.parameters["net_worth_target"] == "networth"
    assert fit.parameters["net_worth_signed"] is True
    assert "utils/asset_imputation.py lines 15-19" in spec.notes
    assert "calibration/source_impute.py lines 1324-1338" in spec.notes


def test_financial_asset_predictors_add_business_income_to_the_shared_eight() -> None:
    assert SCF_FINANCIAL_ASSET_INCOME_PREDICTORS == ("business_farm_rental_income",)
    assert SCF_FINANCIAL_ASSET_PREDICTORS == (
        *SCF_WEALTH_PREDICTORS,
        *SCF_FINANCIAL_ASSET_INCOME_PREDICTORS,
    )


def test_manifest_declares_separate_scf_asset_and_net_worth_fits() -> None:
    spec = us_scf_wealth_stage_spec()
    scf_fits = [
        operation.parameters
        for operation in spec.operations
        if operation.kind == "fit_weighted_qrf"
        and operation.parameters.get("donor") == "scf_2022_summary_extract"
    ]
    assert len(scf_fits) == 2
    (asset_fit,) = [fit for fit in scf_fits if "financial_asset_targets" in fit]
    (net_worth_fit,) = [fit for fit in scf_fits if "net_worth_target" in fit]
    assert tuple(asset_fit["predictors"]) == SCF_FINANCIAL_ASSET_PREDICTORS
    assert tuple(asset_fit["financial_asset_targets"]) == (
        US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    )
    assert "net_worth_target" not in asset_fit
    assert tuple(net_worth_fit["predictors"]) == SCF_WEALTH_PREDICTORS
    assert "financial_asset_targets" not in net_worth_fit


@pytest.mark.parametrize(
    "drift", ["asset_predictors", "net_worth_predictors", "merged"]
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
        if drift == "net_worth_predictors" and "net_worth_target" in operation:
            operation["predictors"] = list(SCF_FINANCIAL_ASSET_PREDICTORS)
        if drift == "merged" and "net_worth_target" in operation:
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


def test_asset_draw_uses_nine_predictors_and_net_worth_the_shared_eight(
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
    impute_us_scf_financial_assets(person, donor, seed=3, n_estimators=10)
    household = pd.DataFrame(
        {"household_id": np.sort(person["person_household_id"].unique())}
    )
    impute_us_scf_net_worth(person, household, donor, seed=3, n_estimators=10)
    assert seen == [
        (SCF_FINANCIAL_ASSET_PREDICTORS, US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS),
        (SCF_WEALTH_PREDICTORS, US_SCF_NET_WORTH_OUTPUT_COLUMNS),
    ]


def test_blend_audit_names_the_scf_predictors(sipp_scf_blend_case) -> None:
    blended = sipp_scf_blend_case["blended"]
    audit = blended.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["scf_predictors"] == list(SCF_FINANCIAL_ASSET_PREDICTORS)


@pytest.mark.parametrize(
    "stale", ["missing", "shared_eight", "superset", "schema_version_1"]
)
def test_with_inputs_redraws_a_blend_made_with_other_predictors_or_audit_version(
    monkeypatch, stale: str
) -> None:
    person = _person_rows(60)
    head_mask = _household_head_mask(person)
    for offset, column in enumerate(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS, start=1):
        person[column] = np.where(head_mask, np.arange(len(person)) + offset, 0.0)
    person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
        "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
        "seed": 23,
        "time_period": TIME_PERIOD,
        "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
    }
    if stale == "schema_version_1":
        # Version 1 drew on the PH_SEQ-keyed child count, which overcounts a
        # cloned household's children, under the same predictor names.
        person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY].update(
            schema_version=1, scf_predictors=list(SCF_FINANCIAL_ASSET_PREDICTORS)
        )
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
        scf_donor=pd.DataFrame(),
        sipp_donor=pd.DataFrame(),
    )
    assert calls == [23]
    assert out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY][
        "scf_predictors"
    ] == list(SCF_FINANCIAL_ASSET_PREDICTORS)
    assert (out.table("person").loc[head_mask, "bank_account_assets"] == 500.0).all()
    # Net worth already carried signal, so it is kept.
    np.testing.assert_array_equal(out.table("household")["net_worth"], net_worth)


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
    assert (raw["cds"] > 0).any()
    np.testing.assert_allclose(
        donor["bank_account_assets"], raw["liq"] + raw["cds"], rtol=1e-6
    )
    # stock_assets is the stocks + nmmf sum.
    expected_stock = raw["stocks"].to_numpy() + raw["nmmf"].to_numpy()
    np.testing.assert_allclose(
        np.sort(donor["stock_assets"].to_numpy()), np.sort(expected_stock), rtol=1e-6
    )
    assert (raw["savbnd"] > 0).any()
    np.testing.assert_allclose(
        donor["bond_assets"], raw["bond"] + raw["savbnd"], rtol=1e-6
    )
    # All weights positive; targets non-negative.
    assert (donor[_DONOR_WEIGHT_COLUMN] > 0).all()
    for column in US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS:
        assert (donor[column] >= 0).all()
    # Unlike the three SSI leaves, net worth is a signed direct carry.
    np.testing.assert_allclose(donor["net_worth"], raw["networth"], rtol=1e-6)
    assert (donor["net_worth"] < 0).any()
    assert (donor["net_worth"] > 0).any()


_COMPONENT_COLUMNS = ("liq", "cds", "stocks", "nmmf", "bond", "savbnd")


@pytest.mark.parametrize("column", [*_COMPONENT_COLUMNS, "networth"])
def test_load_donor_requires_every_target_component(tmp_path, column) -> None:
    raw = _raw_scf_summary().drop(columns=[column])
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    with pytest.raises(ValueError, match=f"missing required column.*{column}"):
        load_scf_2022_financial_asset_donor(path)


_SENTINELS = (-1.0, -7.0, -8.0, -9.0)
_amount = st.sampled_from(_SENTINELS) | st.floats(min_value=0, max_value=1e10)
_signed = st.floats(min_value=-1e10, max_value=1e10).filter(
    lambda value: value not in _SENTINELS
)


def _component_rows(amount):
    return st.lists(
        st.tuples(*([amount] * len(_COMPONENT_COLUMNS))), min_size=1, max_size=12
    )


@settings(max_examples=200, deadline=None)
@given(rows=_component_rows(_amount))
@example(rows=[(-1.0, 500.0, 0.0, 0.0, -7.0, 25.0)])
def test_scf_targets_sum_cleaned_components(rows) -> None:
    raw = pd.DataFrame(rows, columns=_COMPONENT_COLUMNS)
    targets = _scf_financial_asset_targets(raw)
    assert tuple(targets.columns) == US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS
    clean = raw.replace(list(_SENTINELS), 0.0)
    np.testing.assert_allclose(
        targets["bank_account_assets"], clean["liq"] + clean["cds"]
    )
    np.testing.assert_allclose(targets["stock_assets"], clean["stocks"] + clean["nmmf"])
    np.testing.assert_allclose(targets["bond_assets"], clean["bond"] + clean["savbnd"])
    assert np.isfinite(targets.to_numpy()).all()
    assert (targets.to_numpy() >= 0.0).all()


@settings(max_examples=200, deadline=None)
@given(rows=_component_rows(_signed))
@example(rows=[(-2.0, 5.0, 1.0, -3.0, 2.0, -3.0)])
def test_scf_targets_floor_negative_sums_at_zero(rows) -> None:
    raw = pd.DataFrame(rows, columns=_COMPONENT_COLUMNS)
    targets = _scf_financial_asset_targets(raw)
    np.testing.assert_allclose(
        targets["bank_account_assets"], (raw["liq"] + raw["cds"]).clip(lower=0)
    )
    np.testing.assert_allclose(
        targets["stock_assets"], (raw["stocks"] + raw["nmmf"]).clip(lower=0)
    )
    np.testing.assert_allclose(
        targets["bond_assets"], (raw["bond"] + raw["savbnd"]).clip(lower=0)
    )


@settings(max_examples=200, deadline=None)
@given(rows=_component_rows(_amount))
@example(rows=[(0.0, 0.0, 0.0, 0.0, 0.0, 25.0)])
def test_savings_bonds_add_to_bond_assets_and_nothing_else(rows) -> None:
    raw = pd.DataFrame(rows, columns=_COMPONENT_COLUMNS)
    targets = _scf_financial_asset_targets(raw)
    without = _scf_financial_asset_targets(raw.assign(savbnd=0.0))
    np.testing.assert_allclose(
        targets["bond_assets"],
        without["bond_assets"] + raw["savbnd"].replace(list(_SENTINELS), 0.0),
    )
    assert (targets["bond_assets"] >= without["bond_assets"]).all()
    for leaf in ("bank_account_assets", "stock_assets"):
        np.testing.assert_array_equal(targets[leaf], without[leaf])


@settings(max_examples=200, deadline=None)
@given(
    rows=_component_rows(_amount),
    column=st.sampled_from(_COMPONENT_COLUMNS),
    sentinel=st.sampled_from(_SENTINELS),
)
@example(rows=[(0.0, 0.0, 0.0, 0.0, 1.0, 2.0)], column="bond", sentinel=-9.0)
@example(rows=[(100.0, 0.0, 0.0, 0.0, 0.0, 0.0)], column="cds", sentinel=-8.0)
def test_scf_sentinels_count_as_zero(rows, column, sentinel) -> None:
    raw = pd.DataFrame(rows, columns=_COMPONENT_COLUMNS)
    with_code = _scf_financial_asset_targets(raw.assign(**{column: sentinel}))
    without = raw.assign(**{column: 0.0})
    np.testing.assert_array_equal(with_code, _scf_financial_asset_targets(without))
    clean = without.replace(list(_SENTINELS), 0.0)
    np.testing.assert_allclose(
        with_code["bond_assets"], clean["bond"] + clean["savbnd"]
    )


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


def test_household_head_mask_follows_the_declared_household_head() -> None:
    # Only household 5 has one declared head. The others have none or two.
    person = pd.DataFrame(
        {
            "person_household_id": [5, 5, 5, 9, 9, 12, 12, 12],
            "A_LINENO": [1, 2, 3, 1, 2, 2, 1, 3],
            "is_household_head": [False, True, False, False, False, True, True, False],
        }
    )
    np.testing.assert_array_equal(
        _household_head_mask(person),
        [False, True, False, True, False, False, True, False],
    )


def test_both_blend_halves_share_one_carrier_selector() -> None:
    person = pd.DataFrame(
        {
            "person_household_id": [1, 1, 2],
            "A_LINENO": [1, 2, 1],
            "is_household_head": pd.array([False, True, pd.NA], dtype="boolean"),
        }
    )
    np.testing.assert_array_equal(_household_head_mask(person), [False, True, True])
    np.testing.assert_array_equal(
        _household_head_mask(person),
        sipp_financial_assets.household_head_carrier_mask(person),
    )
    assert _household_head_mask(person.iloc[:0]).shape == (0,)


@settings(max_examples=100, deadline=None)
@given(
    rows=st.lists(
        st.tuples(st.integers(0, 6), st.integers(1, 9), st.booleans()),
        min_size=1,
        max_size=40,
        unique_by=lambda row: row[:2],
    )
)
@example(rows=[(0, 1, False), (0, 2, True)])
def test_household_head_mask_marks_exactly_one_carrier_per_household(rows) -> None:
    person = pd.DataFrame(
        rows, columns=["person_household_id", "A_LINENO", "is_household_head"]
    )
    mask = _household_head_mask(person)
    groups = person.groupby("person_household_id")
    single = groups["is_household_head"].transform("sum") == 1
    lowest = groups["A_LINENO"].transform("min") == person["A_LINENO"]
    np.testing.assert_array_equal(
        mask, person["is_household_head"].where(single, lowest)
    )
    assert (pd.Series(mask).groupby(person["person_household_id"]).sum() == 1).all()
    # With distinct line numbers, a permutation moves the carrier with its row.
    order = np.random.default_rng(len(rows)).permutation(len(person))
    np.testing.assert_array_equal(_household_head_mask(person.iloc[order]), mask[order])


def test_household_head_mask_ignores_string_flags_and_isolates_missing_ids() -> None:
    person = pd.DataFrame(
        {
            "person_household_id": [1, 1, np.nan, np.nan, 3, 3, 4, 4],
            "A_LINENO": [2, 1, 1, 2, 1, 2, 1, 1],
            "is_household_head": ["False", "", False, True, 0, 1, None, None],
        }
    )
    # Each missing id stands alone. A tie with no flags keeps the first row.
    np.testing.assert_array_equal(
        _household_head_mask(person),
        [False, True, True, True, False, True, True, False],
    )
    np.testing.assert_array_equal(
        _household_head_mask(person.drop(columns="A_LINENO")),
        [True, False, True, True, False, True, True, False],
    )


def test_cd_only_household_draws_positive_bank_assets(tmp_path) -> None:
    raw = _raw_scf_summary().assign(
        liq=0.0, cds=2_500.0, stocks=0.0, nmmf=0.0, bond=0.0, savbnd=0.0
    )
    path = tmp_path / "rscfp2022.dta"
    raw.to_stata(path, write_index=False)
    donor = load_scf_2022_financial_asset_donor(path)
    drawn = impute_us_scf_financial_assets(
        _person_rows(1), donor, seed=42, n_estimators=8
    )
    np.testing.assert_allclose(drawn["bank_account_assets"], [2_500.0, 0.0])
    assert drawn[["stock_assets", "bond_assets"]].eq(0.0).all(axis=None)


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


def test_blend_carries_on_a_declared_head_above_line_one(sipp_scf_blend_case) -> None:
    person = sipp_scf_blend_case["person"].copy()
    even = person["person_household_id"] % 2 == 0
    person["is_household_head"] = person["A_LINENO"] == np.where(even, 2, 1)
    head = person["is_household_head"].to_numpy()
    blended = impute_us_sipp_scf_financial_assets(
        person,
        sipp_scf_blend_case["scf_donor"],
        sipp_scf_blend_case["sipp_donor"],
        seed=sipp_scf_blend_case["seed"],
        time_period=TIME_PERIOD,
        n_estimators=sipp_scf_blend_case["n_estimators"],
    )
    assert blended.loc[~head].eq(0.0).all(axis=None)
    # Every fourth household reports SNAP and takes SIPP. Other even
    # households can draw SCF. Both must have signal on second-line heads.
    reports = recipient_household_snap_reported(person).astype(bool)
    selected = financial_asset_source_is_scf(
        person["person_household_id"],
        seed=sipp_scf_blend_case["seed"],
        time_period=TIME_PERIOD,
        sipp_required=reports,
    )
    for source in (selected, reports):
        assert blended.loc[head & even & source, "bank_account_assets"].sum() > 0

    person[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)] = blended
    person.attrs.update(blended.attrs)
    net_worth = np.linspace(10_000.0, 250_000.0, head.sum())
    net_worth[:24] *= -1.0
    frame = _us_frame(person, household_extra={"net_worth": net_worth})
    gate = us_scf_wealth_signal_gate(frame, require_sipp_blend=True)
    assert gate.passed, gate.failures
    assert gate.details["financial_asset_blend"]["sipp_household_count"] > 0


def test_impute_missing_donor_column_raises() -> None:
    person = _person_rows(10)
    donor = _donor_table().drop(columns=["bond_assets"])
    with pytest.raises(ValueError, match="donor table missing column"):
        impute_us_scf_financial_assets(person, donor, seed=0, n_estimators=10)


def test_impute_net_worth_is_signed_finite_and_household_aligned() -> None:
    person = _person_rows(200)
    household = _us_frame(person).table("household").iloc[::-1].copy()
    result = impute_us_scf_net_worth(
        person,
        household,
        _donor_table(),
        seed=42,
        n_estimators=20,
    )

    assert result.name == "net_worth"
    assert result.index.equals(household.index)
    assert np.isfinite(result.to_numpy()).all()
    assert (result > 0).any()
    assert (result < 0).any()
    assert result.nunique() > 1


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
    net_worth = out.table("household")["net_worth"]
    assert net_worth.to_numpy().dtype == np.float64
    assert net_worth.nunique() > 1
    assert (net_worth < 0).any()


def test_carry_signal_tolerates_a_single_constant_leaf() -> None:
    # Most SCF households hold neither direct bonds nor savings bonds. A small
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


def test_with_inputs_is_idempotent_when_signal_present() -> None:
    frame = _us_frame(_person_rows(60))
    donor = _donor_table()
    once = with_us_scf_wealth_inputs(
        frame, seed=42, time_period=TIME_PERIOD, scf_donor=donor
    )
    twice = with_us_scf_wealth_inputs(
        once, seed=99, time_period=TIME_PERIOD, scf_donor=donor
    )
    # Passing through untouched: the second call (different seed) does not
    # re-impute because the surface already carries signal.
    np.testing.assert_array_equal(
        once.table("person")["bank_account_assets"].to_numpy(),
        twice.table("person")["bank_account_assets"].to_numpy(),
    )
    np.testing.assert_array_equal(
        once.table("household")["net_worth"].to_numpy(),
        twice.table("household")["net_worth"].to_numpy(),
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
        result.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = {
            "schema_version": _FINANCIAL_ASSET_BLEND_AUDIT_SCHEMA_VERSION,
            "seed": seed,
            "time_period": time_period,
            "scf_probability": FINANCIAL_ASSET_SOURCE_SCF_PROBABILITY,
            "scf_predictors": list(SCF_FINANCIAL_ASSET_PREDICTORS),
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
        scf_donor=pd.DataFrame(),
        sipp_donor=pd.DataFrame(),
    )

    assert calls == [(23, TIME_PERIOD)]
    assert out.table("person").attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]["seed"] == 23
    assert (out.table("person").loc[~head_mask, "bank_account_assets"] == 0.0).all()
    repeated = with_us_scf_wealth_inputs(
        out,
        seed=23,
        time_period=TIME_PERIOD,
        scf_donor=pd.DataFrame(),
        sipp_donor=pd.DataFrame(),
    )
    assert repeated is out
    assert calls == [(23, TIME_PERIOD)]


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
    net_worth = np.linspace(10_000.0, 250_000.0, len(tables["household"]))
    net_worth[:24] *= -1.0
    tables["household"]["net_worth"] = net_worth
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
    frame = _us_frame(
        person,
        household_extra={"net_worth": np.zeros(20, dtype=np.float64)},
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


# Keep this list independent of the runtime so a dropped column fails the test.
_DOLLAR_COLUMNS = (
    *_COMPONENT_COLUMNS,
    "networth",
    "wageinc",
    "intdivinc",
    "ssretinc",
    "bussefarminc",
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
    raw.loc[0, "cds"] = -8.0
    raw.loc[0, "savbnd"] = -9.0
    raw.loc[1, "cds"] = 4_789.0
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
        if column in ("liq", "cds", "savbnd"):
            expected[0] = raw.loc[0, column]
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
    net_worth = np.linspace(10_000.0, 250_000.0, len(tables["household"]))
    net_worth[:24] *= -1.0
    tables["household"]["net_worth"] = net_worth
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
# Version 3 omitted certificates of deposit and savings bonds from the SCF
# draw and carried both sources on the lowest line.
@pytest.mark.parametrize("stale_version", [1, 2, 3])
def test_with_inputs_redraws_a_blend_audited_under_older_rules(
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
        scf_donor=pd.DataFrame(),
        sipp_donor=pd.DataFrame(),
    )

    assert calls == [23]
    assert (out.table("person").loc[head_mask, "bank_account_assets"] == 7.0).all()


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


def _audited_people(case):
    person = case["person"].copy()
    person[list(US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS)] = case["blended"]
    person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY] = dict(
        case["blended"].attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    )
    return person


def _audited_frame(person):
    worth = np.linspace(10_000.0, 250_000.0, person["person_household_id"].nunique())
    worth[:24] *= -1
    return _us_frame(person, household_extra={"net_worth": worth})


def test_assignment_digest_survives_reordering(sipp_scf_blend_case):
    case = sipp_scf_blend_case
    person = _audited_people(case).sample(frac=1, random_state=3512)
    audit = person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY]
    assert audit["schema_version"] == 5
    assert len(bytes.fromhex(audit["assignment_sha256"])) == 32
    frame = _audited_frame(person)
    assert us_scf_wealth_signal_gate(frame, require_sipp_blend=True).passed
    assert (
        with_us_scf_wealth_inputs(
            frame,
            seed=case["seed"],
            time_period=TIME_PERIOD,
            scf_donor=case["scf_donor"],
            sipp_donor=case["sipp_donor"],
        )
        is frame
    )


def _disturb_assignment(person, change, seed):
    ids = person["person_household_id"]
    if change == "snap":
        # Both households would take SIPP even without the SNAP override.
        free = ~financial_asset_source_is_scf(ids, seed=seed, time_period=TIME_PERIOD)
        reports = recipient_household_snap_reported(person).astype(bool)
        first = ids[free & reports].iloc[0]
        second = ids[free & ~reports].iloc[0]
        person.loc[ids == first, "SPM_SNAPSUB"] = 0.0
        person.loc[ids == second, "SPM_SNAPSUB"] = 1_500.0
    elif change == "member":
        members = person.index[person["A_LINENO"] == 2][:2]
        member_ids = person.loc[members, "person_id"].to_numpy()
        person.loc[members, "person_id"] = member_ids[::-1]
    elif change == "carrier":
        person["is_household_head"] = person["A_LINENO"] == np.where(ids == 1, 2, 1)
    elif change == "noncarrier":
        person.loc[person.index[1], "bond_assets"] += 1
    else:
        person.loc[person[change].idxmax(), change] += 5_000.0


@pytest.mark.parametrize(
    "change",
    ["snap", "member", "carrier", "noncarrier", *US_SCF_FINANCIAL_ASSET_OUTPUT_COLUMNS],
)
@pytest.mark.parametrize("path", ["carry", "gate"])
def test_stale_assignment(sipp_scf_blend_case, monkeypatch, change, path):
    case = sipp_scf_blend_case
    person = _audited_people(case)
    _disturb_assignment(person, change, case["seed"])
    frame = _audited_frame(person)
    if path == "gate":
        gate = us_scf_wealth_signal_gate(frame, require_sipp_blend=True)
        assert not gate.passed
        assert any("blend audit" in failure for failure in gate.failures)
        return

    calls = []

    def redraw(*args, **kwargs):
        calls.append(kwargs["seed"])
        return impute_us_sipp_scf_financial_assets(*args, **kwargs, n_estimators=8)

    monkeypatch.setattr(
        scf_wealth_runtime, "impute_us_sipp_scf_financial_assets", redraw
    )
    options = dict(
        seed=case["seed"],
        time_period=TIME_PERIOD,
        scf_donor=case["scf_donor"],
        sipp_donor=case["sipp_donor"],
    )
    healed = with_us_scf_wealth_inputs(frame, **options)
    assert calls == [case["seed"]]
    np.testing.assert_array_equal(
        frame.table("household")["net_worth"], healed.table("household")["net_worth"]
    )
    assert with_us_scf_wealth_inputs(healed, **options) is healed


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 4),
        ("assignment_sha256", "0" * 64),
        ("snap_reported_household_count", 0),
        ("scf_household_count", "invalid"),
        ("scf_household_share", 0.0),
        ("scf_share_among_households_not_reporting_snap", 0.0),
        ("bank_low_tail_threshold", -1),
        ("scf_only_bank_low_tail_share", 0.12345),
        ("blended_bank_low_tail_share", None),
        ("scf_selected_bank_median", []),
        ("sipp_selected_bank_median", float("inf")),
        ("seed", "23"),
        ("time_period", 2024.5),
        ("scf_predictors", []),
        ("scf_probability", 0.75),
    ],
)
def test_edited_assignment_metadata(sipp_scf_blend_case, field, value):
    case = sipp_scf_blend_case
    person = _audited_people(case)
    person.attrs[FINANCIAL_ASSET_BLEND_AUDIT_KEY][field] = value
    gate = us_scf_wealth_signal_gate(_audited_frame(person), require_sipp_blend=True)
    assert not gate.passed
    assert not scf_wealth_runtime._blend_audit_matches(
        person, seed=case["seed"], time_period=TIME_PERIOD
    )
