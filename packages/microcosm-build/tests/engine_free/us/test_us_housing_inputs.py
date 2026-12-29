"""Tests split from packages/microcosm-build/tests/test_us_housing_inputs.py."""

# ruff: noqa: F403, F405
from hypothesis import given, settings
from hypothesis import strategies as st

from test_support.microcosm_build.us_housing_inputs import *


def test_stage_manifest_pins_archived_sources_and_property_tax_qrf() -> None:
    spec = us_housing_inputs_stage_spec()

    assert spec.stage == "acs_rent"
    assert spec.outputs == US_HOUSING_INPUTS_OUTPUT_COLUMNS
    assert [operation.kind for operation in spec.operations] == [
        "derive_housing_tenure_inputs",
        "read_acs_rent_donor",
        "fit_weighted_acs_rent_qrf",
        "fit_weighted_acs_property_tax_qrf",
        "impute_housing_assistance_to_puf_support",
    ]
    rent_fit = spec.operations[2]
    assert tuple(rent_fit.parameters["predictors"]) == module.ACS_RENT_PREDICTORS
    assert "tenure_type" not in module.ACS_RENT_PREDICTORS
    assert rent_fit.parameters["tenure_filter"] == "RENTED"
    assert rent_fit.parameters["allocation_flag"] == "rent_is_allocated"
    assert rent_fit.parameters["max_train_samples"] == 10_000
    assert rent_fit.parameters["weight"] == "household_weight"
    tax_fit = spec.operations[3]
    for key in ("predictors", "max_train_samples", "weight", "n_estimators"):
        assert tax_fit.parameters[key] == rent_fit.parameters[key]
    assert tax_fit.parameters["tenure_filter"] == "OWNED_WITH_MORTGAGE"
    assert tax_fit.parameters["allocation_flag"] == "real_estate_taxes_is_allocated"
    assert tax_fit.parameters["target"] == "real_estate_taxes"
    assert tax_fit.parameters["head_carry_output"] == "real_estate_taxes"
    assert rent_fit.parameters["training_seed_salt"] == "rent"
    assert tax_fit.parameters["training_seed_salt"] == "real_estate_taxes"
    assert "real_estate_taxes" in spec.nonnegative_outputs
    puf_fit = spec.operations[4]
    assert puf_fit.parameters["tenure_filter"] == "RENTER"
    assert puf_fit.parameters["max_train_samples"] == 5_000
    assert puf_fit.parameters["reduction"] == "value_from_first_person"
    assert puf_fit.parameters["take_up_output"] == (
        "takes_up_housing_assistance_if_eligible"
    )
    direct = spec.operations[0]
    assert direct.parameters["housing_take_up_assignment"] == (
        "equal_to_measured_receipt"
    )
    assert all(
        url.startswith(
            "https://github.com/PolicyEngine/" + "policyengine-" + "us-data/blob/"
            "42ed5d45c56df80d754fbe24cce21cfeb8d05cbe/"
        )
        for url in (
            HOUSING_INPUTS_ARCHIVED_CPS_RENT_URL,
            HOUSING_INPUTS_ARCHIVED_CPS_SPM_URL,
            HOUSING_INPUTS_ARCHIVED_ACS_DERIVATION_URL,
            HOUSING_INPUTS_ARCHIVED_PUF_IMPUTATION_URL,
            HOUSING_TAKE_UP_ARCHIVED_DERIVATION_URL,
            HOUSING_TAKE_UP_ARCHIVED_PARAMETER_URL,
            HOUSING_TAKE_UP_ARCHIVED_HUD_ETL_URL,
        )
    )
    artifact = next(artifact for artifact in spec.artifacts if artifact.get("sha256"))
    assert artifact["sha256"] == ACS_2022_RENT_ARTIFACT_SHA256
    assert HOUSING_TAKE_UP_ARCHIVED_DERIVATION_URL.endswith(
        "/datasets/cps/cps.py#L664-L682"
    )
    assert HOUSING_TAKE_UP_ARCHIVED_PARAMETER_URL.endswith(
        "/parameters/take_up/housing_assistance.yaml#L1-L15"
    )
    assert HOUSING_TAKE_UP_ARCHIVED_HUD_ETL_URL.endswith(
        "/db/etl_housing_assistance.py#L35-L169"
    )


def test_direct_asec_mappings_are_exact() -> None:
    result = derive_us_housing_inputs(_frame())

    household = result.table("household")
    assert household["tenure_type"].tolist()[:6] == [
        "RENTED",
        "RENTED",
        "RENTED",
        "RENTED",
        "NONE",
        "OWNED_WITH_MORTGAGE",
    ]
    spm = result.table("spm_unit")
    assert spm["receives_housing_assistance"].tolist().count(True) == 1
    pd.testing.assert_series_equal(
        spm["takes_up_housing_assistance_if_eligible"],
        spm["receives_housing_assistance"],
        check_names=False,
    )
    assert spm["spm_unit_tenure_type"].tolist()[:3] == [
        "RENTER",
        "OWNER_WITH_MORTGAGE",
        "OWNER_WITHOUT_MORTGAGE",
    ]


def test_direct_mapping_rejects_inconsistent_spm_replicas() -> None:
    frame = _frame()
    extra = frame.table("person").iloc[[0]].copy()
    extra["person_id"] = 999
    extra["SPM_CAPHOUSESUB"] = 0.0
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = pd.concat([tables["person"], extra], ignore_index=True)
    broken = Frame(tables, frame.schema, {"household": frame.weights_for("household")})

    with pytest.raises(ValueError, match="constant within its SPM unit"):
        derive_us_housing_inputs(broken)


def test_materialization_places_rent_only_on_renter_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)

    result = with_us_housing_inputs(
        _frame(),
        seed=0,
        time_period=2024,
        acs_rent_donor=_donor(),
    )

    rent = result.table("person")["pre_subsidy_rent"]
    assert rent.tolist()[:6] == [12_000.0] * 4 + [0.0, 0.0]
    gate = us_housing_inputs_signal_gate(result)
    assert gate.passed, gate.failures


def test_rent_fit_conditions_training_and_prediction_strictly_on_renters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _donor(18_000)
    # 6,000 RENTED rows (every 3rd row); mark half of renters allocated -> 3,000
    # unallocated renters. Owners are unallocated and must never enter training.
    renter_positions = np.flatnonzero(donor["tenure_type"].eq("RENTED").to_numpy())
    donor["rent_is_allocated"] = False
    donor.loc[renter_positions[3_000:], "rent_is_allocated"] = True
    captured: dict[str, object] = {}

    class Fitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            captured["predict_rows"] = len(test)
            captured["predict_index"] = test.index.tolist()
            return pd.DataFrame(
                {"rent": np.full(len(test), 12_000.0)}, index=test.index
            )

    class QRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(
            self,
            training: pd.DataFrame,
            *,
            predictors: list[str],
            targets: list[str],
            weights: str,
        ) -> Fitted:
            captured["training"] = training.copy()
            captured["predictors"] = predictors
            captured["targets"] = targets
            captured["weights"] = weights
            return Fitted()

    monkeypatch.setattr(module, "QRF", QRF)
    frame = derive_us_housing_inputs(_frame())
    rent = module.impute_us_pre_subsidy_rent(frame, donor, seed=0)

    # Only unallocated RENTED donor rows enter training (no owner rows).
    assert len(captured["training"]) == 3_000
    assert (captured["training"]["rent"] > 0.0).all()
    assert not any(col.startswith("tenure_type") for col in captured["predictors"])
    assert captured["targets"] == ["rent"]
    assert captured["weights"] == "household_weight"
    # Only the 4 CPS renter heads enter predict(); owners never reach the QRF.
    assert captured["predict_rows"] == 4
    assert captured["predict_index"] == [1, 2, 3, 4]
    assert rent[:4].tolist() == [12_000.0] * 4
    assert (rent[4:] == 0.0).all()


def test_rent_fit_caps_renter_training_sample_at_max_train_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _donor(45_000)  # 15,000 unallocated RENTED rows
    captured: dict[str, int] = {}

    class Fitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            return pd.DataFrame(
                {"rent": np.full(len(test), 12_000.0)}, index=test.index
            )

    class QRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(self, training: pd.DataFrame, **_kwargs: object) -> Fitted:
            captured["n_train"] = len(training)
            return Fitted()

    monkeypatch.setattr(module, "QRF", QRF)
    module.impute_us_pre_subsidy_rent(derive_us_housing_inputs(_frame()), donor, seed=0)

    assert captured["n_train"] == 10_000


def test_signal_gate_fails_rent_outside_renter_household(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    result = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    person = result.table("person")
    person.loc[5, "pre_subsidy_rent"] = 1.0
    result = result.replace_tables(person=person)

    gate = us_housing_inputs_signal_gate(result)

    assert not gate.passed
    assert gate.failures == ("positive rent outside renter households: 1.",)
    assert gate.details["positive_rent_nonrenter"] == 1


def _with_rent_in_person_order(frame: Frame) -> tuple[Frame, int]:
    """Write one draw per household to heads in person order, as before #1444.

    Returns the frame and the number of heads outside renter households that
    end up holding a renter's draw.
    """

    household = frame.table("household")
    tenure = household["tenure_type"].to_numpy()
    draws = np.where(tenure == "RENTED", 12_000.0, 0.0)
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    person = tables["person"]
    head = person["is_household_head"].to_numpy()
    rent = np.zeros(len(person), dtype=np.float64)
    rent[head] = draws
    person["pre_subsidy_rent"] = rent
    person["real_estate_taxes"] = np.where(
        head & person.person_household_id.ge(6), 4_000.0, 0.0
    )
    head_tenure = (
        person.loc[head, "person_household_id"]
        .map(pd.Series(tenure, index=household["household_id"].to_numpy()))
        .to_numpy()
    )
    moved = int(np.count_nonzero((draws > 0.0) & (head_tenure != "RENTED")))
    return (
        Frame(
            tables,
            frame.schema,
            {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        ),
        moved,
    )


def test_signal_gate_fails_rent_written_in_person_order_and_redraws_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    frame = derive_us_housing_inputs(_frame())
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].iloc[::-1].reset_index(drop=True)
    reordered = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    misplaced, moved = _with_rent_in_person_order(reordered)

    gate = us_housing_inputs_signal_gate(misplaced)

    # The four renter draws land on the heads of households 20 to 17, all owners.
    assert moved == 4
    assert not gate.passed
    assert gate.failures == ("positive rent outside renter households: 4.",)

    redrawn = with_us_housing_inputs(
        misplaced, seed=0, time_period=2024, acs_rent_donor=_donor()
    )

    assert us_housing_inputs_signal_gate(redrawn).passed
    person = redrawn.table("person")
    rent = person.set_index("person_household_id")["pre_subsidy_rent"]
    assert (rent.loc[[1, 2, 3, 4]] == 12_000.0).all()
    assert (rent.drop([1, 2, 3, 4]) == 0.0).all()


def test_puf_half_reimputes_only_housing_assistance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)
    calls: dict[str, object] = {}

    class Fitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            calls["predict_index"] = test.index.tolist()
            values = np.zeros(len(test), dtype=np.float64)
            values[1] = 1.0
            return pd.DataFrame(
                {"receives_housing_assistance": values}, index=test.index
            )

    class QRF:
        def __init__(self, **kwargs: object) -> None:
            calls["init"] = kwargs

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            **kwargs: object,
        ) -> Fitted:
            calls["training"] = training.copy()
            calls["predictors"] = predictors
            calls["targets"] = targets
            calls["fit_kwargs"] = kwargs
            return Fitted()

    monkeypatch.setattr(module, "QRF", QRF)
    result = impute_us_housing_assistance_to_puf_support(expanded, seed=7)

    spm = result.table("spm_unit")
    person = result.table("person")
    channel = spm[support_channel_column("spm_unit")]
    asec = channel == BASE_ASEC_SUPPORT_CHANNEL
    puf = channel == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    is_renter = spm["spm_unit_tenure_type"] == "RENTER"
    assert spm.loc[asec, "receives_housing_assistance"].sum() == 1
    assert spm.loc[puf, "receives_housing_assistance"].sum() == 1
    assert not spm.loc[~is_renter, "receives_housing_assistance"].any()
    # Both training and prediction strictly see renter SPM units (7 per channel).
    renter_unit_ids = set(spm.loc[is_renter, "spm_unit_id"])
    assert len(calls["training"]) == 7
    assert (
        person.loc[calls["training"].index, "person_spm_unit_id"]
        .isin(renter_unit_ids)
        .all()
    )
    assert len(calls["predict_index"]) == 7
    assert (
        person.loc[calls["predict_index"], "person_spm_unit_id"]
        .isin(renter_unit_ids)
        .all()
    )
    assert not np.array_equal(
        spm.loc[asec, "receives_housing_assistance"].to_numpy(),
        spm.loc[puf, "receives_housing_assistance"].to_numpy(),
    )
    pd.testing.assert_series_equal(
        spm["takes_up_housing_assistance_if_eligible"],
        spm["receives_housing_assistance"],
        check_names=False,
    )
    assert calls["targets"] == ["receives_housing_assistance"]
    assert len(calls["predictors"]) == 8
    assert "pre_subsidy_rent" not in calls["targets"]
    for entity, column in (
        ("person", "pre_subsidy_rent"),
        ("spm_unit", "spm_unit_tenure_type"),
        ("household", "tenure_type"),
    ):
        source = expanded.table(entity)[column]
        actual = result.table(entity)[column]
        pd.testing.assert_series_equal(actual, source)
    passing_gate = us_housing_inputs_signal_gate(result)
    assert passing_gate.passed, passing_gate.failures
    assert passing_gate.details["housing_assistance_nonrenter"] == 0

    spm_unit = result.table("spm_unit")
    spm_unit.loc[puf, "receives_housing_assistance"] = False
    result = result.replace_tables(spm_unit=spm_unit)
    collapsed_gate = us_housing_inputs_signal_gate(result)
    assert not collapsed_gate.passed
    assert any("PUF-tax-detail" in failure for failure in collapsed_gate.failures)


def test_puf_housing_assistance_never_leaks_to_homeowners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)

    class AlwaysAssistedFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            return pd.DataFrame(
                {"receives_housing_assistance": np.ones(len(test), dtype=np.float64)},
                index=test.index,
            )

    class AlwaysAssistedQRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(self, *_args: object, **_kwargs: object) -> AlwaysAssistedFitted:
            return AlwaysAssistedFitted()

    monkeypatch.setattr(module, "QRF", AlwaysAssistedQRF)
    result = impute_us_housing_assistance_to_puf_support(expanded, seed=7)

    spm = result.table("spm_unit")
    puf = spm[support_channel_column("spm_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    is_renter = spm["spm_unit_tenure_type"] == "RENTER"
    assert spm.loc[puf & is_renter, "receives_housing_assistance"].all()
    assert not spm.loc[puf & ~is_renter, "receives_housing_assistance"].any()
    assert not spm.loc[puf & ~is_renter, "takes_up_housing_assistance_if_eligible"].any()
    assert us_housing_inputs_summary(result)["housing_assistance_nonrenter"] == 0


def test_signal_gate_fails_housing_assistance_outside_renter_spm_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    result = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    # Move the single assisted flag from renter unit 0 to owner unit 1 so the
    # receipt share stays inside the plausibility band and only tenure fails.
    spm_unit = result.table("spm_unit")
    spm_unit.loc[0, "receives_housing_assistance"] = False
    spm_unit.loc[0, "takes_up_housing_assistance_if_eligible"] = False
    spm_unit.loc[1, "receives_housing_assistance"] = True
    spm_unit.loc[1, "takes_up_housing_assistance_if_eligible"] = True
    result = result.replace_tables(spm_unit=spm_unit)

    gate = us_housing_inputs_signal_gate(result)

    assert not gate.passed
    assert gate.failures == ("housing assistance outside renter SPM units: 1.",)
    assert gate.details["housing_assistance_nonrenter"] == 1


def test_puf_housing_assistance_rejects_invalid_tenure_and_asec_owner_recipient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )

    bad_tenure = clone_us_frame_for_puf_support(direct)
    spm_unit = bad_tenure.table("spm_unit")
    spm_unit.loc[0, "spm_unit_tenure_type"] = "INVALID_TENURE"
    bad_tenure = bad_tenure.replace_tables(spm_unit=spm_unit)
    with pytest.raises(ValueError, match="unknown spm_unit_tenure_type"):
        impute_us_housing_assistance_to_puf_support(bad_tenure, seed=7)

    null_tenure = clone_us_frame_for_puf_support(direct)
    spm_unit = null_tenure.table("spm_unit")
    spm_unit.loc[0, "spm_unit_tenure_type"] = None
    null_tenure = null_tenure.replace_tables(spm_unit=spm_unit)
    with pytest.raises(ValueError, match="non-null spm_unit_tenure_type"):
        impute_us_housing_assistance_to_puf_support(null_tenure, seed=7)

    owner_assisted = clone_us_frame_for_puf_support(direct)
    spm_unit = owner_assisted.table("spm_unit")
    spm_unit.loc[1, "receives_housing_assistance"] = True
    spm_unit.loc[1, "takes_up_housing_assistance_if_eligible"] = True
    owner_assisted = owner_assisted.replace_tables(spm_unit=spm_unit)
    with pytest.raises(ValueError, match="ASEC housing assistance outside renter"):
        impute_us_housing_assistance_to_puf_support(owner_assisted, seed=7)


def test_puf_housing_assistance_skips_qrf_when_puf_has_no_renters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)
    spm = expanded.table("spm_unit")
    person = expanded.table("person")
    puf = spm[support_channel_column("spm_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    spm.loc[puf, "spm_unit_tenure_type"] = "OWNER_WITH_MORTGAGE"
    expanded = expanded.replace_tables(spm_unit=spm)
    # Excluded owner rows must not trigger predictor construction on the
    # zero-renter no-model path.
    puf_person = (
        person[support_channel_column("person")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    )
    person.loc[puf_person, "age"] = np.nan
    expanded = expanded.replace_tables(person=person)

    class FailIfCalledQRF:
        def __init__(self, **_kwargs: object) -> None:
            raise AssertionError(
                "QRF must not be instantiated when PUF support has no renters"
            )

    monkeypatch.setattr(module, "QRF", FailIfCalledQRF)
    result = impute_us_housing_assistance_to_puf_support(expanded, seed=7)

    out_spm = result.table("spm_unit")
    out_puf = (
        out_spm[support_channel_column("spm_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    )
    assert not out_spm.loc[out_puf, "receives_housing_assistance"].any()
    assert not out_spm.loc[out_puf, "takes_up_housing_assistance_if_eligible"].any()
    # The release gate intentionally rejects a 0%-assisted PUF channel while
    # reporting zero non-renter leakage.
    gate = us_housing_inputs_signal_gate(result)
    assert not gate.passed
    assert gate.details["housing_assistance_nonrenter"] == 0
    assert len(gate.failures) == 1
    assert "PUF-tax-detail" in gate.failures[0]


def test_puf_housing_assistance_rejects_mixed_person_spm_support_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)
    person = expanded.table("person")
    spm = expanded.table("spm_unit")
    puf_renter_unit = int(
        spm.loc[
            (spm[support_channel_column("spm_unit")] == PUF_TAX_DETAIL_SUPPORT_CHANNEL)
            & (spm["spm_unit_tenure_type"] == "RENTER"),
            "spm_unit_id",
        ].iloc[0]
    )
    # Add a second member in that PUF renter unit and mislabel the first member
    # as ASEC so person and SPM-unit support channels disagree.
    puf_member = person.loc[person["person_spm_unit_id"] == puf_renter_unit].iloc[[0]].copy()
    mislabeled_first = puf_member.copy()
    mislabeled_first["person_id"] = int(person["person_id"].max()) + 1
    mislabeled_first[support_channel_column("person")] = BASE_ASEC_SUPPORT_CHANNEL
    if "person_support_clone_index" in mislabeled_first:
        mislabeled_first["person_support_clone_index"] = 0
    tables = {entity: expanded.table(entity).copy() for entity in expanded.entities}
    tables["person"] = pd.concat([mislabeled_first, person], ignore_index=True)
    mixed = Frame(
        tables,
        expanded.schema,
        {entity: expanded.weights_for(entity) for entity in expanded.weighted_entities},
    )

    with pytest.raises(ValueError, match="person/SPM-unit support-channel mismatch"):
        impute_us_housing_assistance_to_puf_support(mixed, seed=7)


def test_puf_housing_assistance_respects_sample_cap_with_duplicate_index_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)
    tables = {entity: expanded.table(entity).copy() for entity in expanded.entities}
    # Assign repeated pandas index labels while keeping person_id unique.
    tables["person"].index = pd.Index(np.arange(len(tables["person"])) % 2)
    dup_indexed = Frame(
        tables,
        expanded.schema,
        {entity: expanded.weights_for(entity) for entity in expanded.weighted_entities},
    )
    captured: dict[str, int] = {}

    class Fitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            return pd.DataFrame(
                {"receives_housing_assistance": np.zeros(len(test), dtype=np.float64)},
                index=test.index,
            )

    class CapCheckQRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(
            self,
            training: pd.DataFrame,
            *,
            predictors: list[str],
            targets: list[str],
            weights: np.ndarray,
        ) -> Fitted:
            del predictors, targets
            captured["n_rows"] = len(training)
            captured["n_weights"] = len(weights)
            return Fitted()

    monkeypatch.setattr(module, "QRF", CapCheckQRF)
    impute_us_housing_assistance_to_puf_support(
        dup_indexed, seed=7, max_train_samples=2
    )

    assert captured == {"n_rows": 2, "n_weights": 2}


@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_puf_housing_assistance_handles_numeric_receipt_columns(
    monkeypatch: pytest.MonkeyPatch,
    dtype: type[np.int64] | type[np.float64],
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)
    spm = expanded.table("spm_unit")
    spm["receives_housing_assistance"] = spm["receives_housing_assistance"].astype(
        dtype
    )
    spm["takes_up_housing_assistance_if_eligible"] = spm[
        "takes_up_housing_assistance_if_eligible"
    ].astype(dtype)
    expanded = expanded.replace_tables(spm_unit=spm)

    class SingleRenterFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            values = np.zeros(len(test), dtype=np.float64)
            values[0] = 1.0
            return pd.DataFrame(
                {"receives_housing_assistance": values}, index=test.index
            )

    class SingleRenterQRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(self, *_args: object, **_kwargs: object) -> SingleRenterFitted:
            return SingleRenterFitted()

    monkeypatch.setattr(module, "QRF", SingleRenterQRF)
    result = impute_us_housing_assistance_to_puf_support(expanded, seed=7)
    out_spm = result.table("spm_unit")
    assert out_spm["receives_housing_assistance"].dtype == np.dtype(bool)
    assert out_spm["takes_up_housing_assistance_if_eligible"].dtype == np.dtype(bool)
    assert us_housing_inputs_signal_gate(result).passed


def test_signal_gate_rejects_missing_tenure_and_invalid_utf8_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    base = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )

    # Null SPM tenure (None, pd.NA, pd.NaT) on an unassisted unit must fail as
    # missing even when all 3 categories still appear elsewhere.
    for sentinel in (None, pd.NA, pd.NaT):
        null_spm = Frame(
            {entity: base.table(entity).copy() for entity in base.entities},
            base.schema,
            {entity: base.weights_for(entity) for entity in base.weighted_entities},
        )
        null_spm = null_spm.with_columns(
            "spm_unit",
            spm_unit_tenure_type=null_spm.table("spm_unit")[
                "spm_unit_tenure_type"
            ].astype(object),
        )
        spm_unit = null_spm.table("spm_unit")
        spm_unit.at[19, "spm_unit_tenure_type"] = sentinel
        null_spm = null_spm.replace_tables(spm_unit=spm_unit)
        null_spm_gate = us_housing_inputs_signal_gate(null_spm)
        assert not null_spm_gate.passed
        assert null_spm_gate.details["missing_spm_tenure"] == 1
        assert null_spm_gate.details["unknown_spm_tenure_values"] == []
        assert any(
            "missing SPM tenure values: 1." in f for f in null_spm_gate.failures
        )
        expanded_null = clone_us_frame_for_puf_support(null_spm)
        with pytest.raises(ValueError, match="non-null spm_unit_tenure_type"):
            impute_us_housing_assistance_to_puf_support(expanded_null, seed=7)

    # Null household tenure on a zero-rent household must also fail.
    null_hh = Frame(
        {entity: base.table(entity).copy() for entity in base.entities},
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )
    household = null_hh.table("household")
    household.loc[19, "tenure_type"] = None
    null_hh = null_hh.replace_tables(household=household)
    null_hh_gate = us_housing_inputs_signal_gate(null_hh)
    assert not null_hh_gate.passed
    assert null_hh_gate.details["missing_household_tenure"] == 1
    assert any(
        "missing household tenure values: 1." in f for f in null_hh_gate.failures
    )

    # Malformed UTF-8 bytes must return a failed gate rather than raising
    # UnicodeDecodeError, and must raise ValueError in the PUF imputer.
    bad_bytes = Frame(
        {entity: base.table(entity).copy() for entity in base.entities},
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )
    bad_bytes = bad_bytes.with_columns(
        "spm_unit",
        spm_unit_tenure_type=bad_bytes.table("spm_unit")["spm_unit_tenure_type"].astype(
            object
        ),
    )
    spm_unit = bad_bytes.table("spm_unit")
    spm_unit.loc[19, "spm_unit_tenure_type"] = b"\xff"
    bad_bytes = bad_bytes.replace_tables(spm_unit=spm_unit)
    bad_bytes_gate = us_housing_inputs_signal_gate(bad_bytes)
    assert not bad_bytes_gate.passed
    assert bad_bytes_gate.details["unknown_spm_tenure_values"]
    expanded_bad_bytes = clone_us_frame_for_puf_support(bad_bytes)
    with pytest.raises(ValueError, match="invalid UTF-8 bytes"):
        impute_us_housing_assistance_to_puf_support(expanded_bad_bytes, seed=7)


def test_direct_mapping_rejects_nonfinite_subsidy() -> None:
    frame = _frame()
    person = frame.table("person")
    person.loc[0, "SPM_CAPHOUSESUB"] = np.inf
    frame = frame.replace_tables(person=person)

    with pytest.raises(ValueError, match="nonfinite values"):
        derive_us_housing_inputs(frame)


def test_puf_housing_assistance_ignores_nonfinite_predictors_on_excluded_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)
    person = expanded.table("person")
    spm = expanded.table("spm_unit")
    owner_units = set(
        spm.loc[spm["spm_unit_tenure_type"] != "RENTER", "spm_unit_id"]
    )
    # Put NaN age on excluded owner rows in both ASEC and PUF channels; fit and
    # predict must still succeed on renter rows without aborting.
    owner_people = person["person_spm_unit_id"].isin(owner_units)
    person.loc[owner_people, "age"] = np.nan
    expanded = expanded.replace_tables(person=person)

    class SingleRenterFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            values = np.zeros(len(test), dtype=np.float64)
            values[0] = 1.0
            return pd.DataFrame(
                {"receives_housing_assistance": values}, index=test.index
            )

    class SingleRenterQRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(self, *_args: object, **_kwargs: object) -> SingleRenterFitted:
            return SingleRenterFitted()

    monkeypatch.setattr(module, "QRF", SingleRenterQRF)
    result = impute_us_housing_assistance_to_puf_support(expanded, seed=7)
    assert us_housing_inputs_signal_gate(result).passed


def test_puf_housing_assistance_validates_manifest_tenure_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    direct = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    expanded = clone_us_frame_for_puf_support(direct)

    def broken_stage_spec() -> object:
        raise ValueError("tenure_filter drift")

    monkeypatch.setattr(module, "us_housing_inputs_stage_spec", broken_stage_spec)
    with pytest.raises(ValueError, match="tenure_filter drift"):
        impute_us_housing_assistance_to_puf_support(expanded, seed=7)


def test_signal_gate_and_imputer_handle_nonscalar_tenure_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    base = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )
    bad = Frame(
        {entity: base.table(entity).copy() for entity in base.entities},
        base.schema,
        {entity: base.weights_for(entity) for entity in base.weighted_entities},
    )
    bad = bad.with_columns(
        "spm_unit",
        spm_unit_tenure_type=bad.table("spm_unit")["spm_unit_tenure_type"].astype(
            object
        ),
    )
    spm_unit = bad.table("spm_unit")
    spm_unit.at[19, "spm_unit_tenure_type"] = ["RENTER", "RENTER"]
    bad = bad.replace_tables(spm_unit=spm_unit)

    gate = us_housing_inputs_signal_gate(bad)
    assert not gate.passed
    assert gate.details["unknown_spm_tenure_values"] == ["<non-scalar:list>"]

    expanded = clone_us_frame_for_puf_support(bad)
    with pytest.raises(ValueError, match="non-scalar value"):
        impute_us_housing_assistance_to_puf_support(expanded, seed=7)


@pytest.mark.parametrize("bad_value", [None, np.nan, 2, -1, "true"])
def test_signal_gate_rejects_missing_or_invalid_take_up(bad_value: object) -> None:
    result = derive_us_housing_inputs(_frame())
    result = result.with_columns(
        "spm_unit",
        takes_up_housing_assistance_if_eligible=result.table("spm_unit")[
            "takes_up_housing_assistance_if_eligible"
        ].astype(object),
    )
    spm_unit = result.table("spm_unit")
    spm_unit.loc[0, "takes_up_housing_assistance_if_eligible"] = bad_value
    result = result.replace_tables(spm_unit=spm_unit)
    result = result.with_columns(
        "person",
        pre_subsidy_rent=np.where(
            result.table("person")["is_household_head"],
            1.0,
            0.0,
        ),
        real_estate_taxes=np.zeros(result.n("person")),
    )

    gate = us_housing_inputs_signal_gate(result)

    assert not gate.passed
    assert any("takes_up_housing_assistance" in failure for failure in gate.failures)


def test_acs_loader_aligns_entities_collapses_tenure_and_marks_allocations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "acs_2022.h5"
    _write_tiny_acs(path)

    donor = load_acs_2022_rent_donor(path, expected_sha256=None)

    assert len(donor) == 3
    assert donor["household_size"].tolist() == [2.0, 1.0, 1.0]
    assert donor["tenure_type"].tolist() == [
        "RENTED",
        "OWNED_WITH_MORTGAGE",
        "OWNED_WITH_MORTGAGE",
    ]
    assert donor["state_code_str"].tolist() == ["06", "36", "48"]
    assert donor["rent"].tolist() == [12_000.0, 0.0, 18_000.0]
    assert donor["rent_is_allocated"].tolist() == [False, True, False]
    assert donor["real_estate_taxes"].tolist() == [0.0, 8_000.0, 4_000.0]
    assert donor["real_estate_taxes_is_allocated"].tolist() == [False, False, True]
    assert donor["household_weight"].tolist() == [100.0, 200.0, 300.0]


def test_acs_loader_rejects_wrong_artifact_hash(tmp_path: Path) -> None:
    path = tmp_path / "acs_2022.h5"
    _write_tiny_acs(path)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_acs_2022_rent_donor(path, expected_sha256="0" * 64)


def test_acs_loader_retains_zero_weight_heads_for_archived_sampling(
    tmp_path: Path,
) -> None:
    path = tmp_path / "acs_2022.h5"
    _write_tiny_acs(path)
    with h5py.File(path, "a") as h5:
        h5["household_weight"][1] = 0.0

    donor = load_acs_2022_rent_donor(path, expected_sha256=None)

    assert len(donor) == 3
    assert donor["household_weight"].tolist() == [100.0, 0.0, 300.0]


def test_release_wiring_promotes_housing_inputs_and_probes() -> None:
    manifest = load_release_input_coverage_manifest()
    for column in US_HOUSING_INPUTS_OUTPUT_COLUMNS:
        assert column in RESTORED_REFERENCE_ECPS_REQUIRED_INPUTS
        assert column in manifest.required_columns
        assert column not in manifest.reviewed_exclusions
    assert set(US_HOUSING_NONCONSTANT_PERSON_COLUMNS) <= set(
        US_RELEASE_REQUIRED_PERSON_SOURCE_COLUMNS
    )
    assert set(US_HOUSING_NONCONSTANT_SPM_UNIT_COLUMNS) <= set(
        US_RELEASE_REQUIRED_SPM_UNIT_SOURCE_COLUMNS
    )
    assert set(US_HOUSING_NONCONSTANT_HOUSEHOLD_COLUMNS) <= set(
        US_RELEASE_REQUIRED_HOUSEHOLD_NONCONSTANT_SOURCE_COLUMNS
    )
    probe = next(
        probe
        for probe in us_release_reform_coverage_probes()
        if probe.id == "pre_subsidy_rent_neutralization"
    )
    assert probe.neutralized_variable == "pre_subsidy_rent"
    assert probe.binding_inputs == ("pre_subsidy_rent",)
    assert probe.budget_measure == "snap"
    assert probe.effect_direction == "baseline_minus_reform"
    assert probe.expected_sign == "positive"
    take_up_probe = next(
        probe
        for probe in us_release_reform_coverage_probes()
        if probe.id == "housing_assistance_take_up_neutralization"
    )
    assert take_up_probe.neutralized_variable == (
        "takes_up_housing_assistance_if_eligible"
    )
    assert take_up_probe.binding_inputs == ("takes_up_housing_assistance_if_eligible",)
    assert take_up_probe.budget_measure == "housing_assistance"
    assert take_up_probe.min_abs_effect == 100_000_000.0
    contract = load_take_up_contract().program_map()[
        "takes_up_housing_assistance_if_eligible"
    ]
    assert contract.populace_treatment == "out_of_scope"
    assert contract.rate == {"status": "not_used_measured_source"}


def test_rent_reaches_its_own_household_when_person_order_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    frame = _frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["person"] = tables["person"].iloc[::-1].reset_index(drop=True)
    reordered = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )

    result = with_us_housing_inputs(
        reordered, seed=0, time_period=2024, acs_rent_donor=_donor()
    )

    person = result.table("person")
    rent_by_household = person.set_index("person_household_id")["pre_subsidy_rent"]
    tenure_by_household = result.table("household").set_index("household_id")[
        "tenure_type"
    ]
    renters = tenure_by_household.index[tenure_by_household == "RENTED"]
    others = tenure_by_household.index[tenure_by_household != "RENTED"]
    assert (rent_by_household.loc[renters] == 12_000.0).all()
    assert (rent_by_household.loc[others] == 0.0).all()


class _OneDrawPerHouseholdFitted:
    def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
        draws = 1_000.0 * np.arange(1, len(test) + 1)
        return pd.DataFrame(
            {"rent": draws, "real_estate_taxes": draws / 2}, index=test.index
        )


class _OneDrawPerHouseholdQRF:
    def __init__(self, **_kwargs: object) -> None:
        pass

    def fit(self, *_args: object, **_kwargs: object) -> _OneDrawPerHouseholdFitted:
        return _OneDrawPerHouseholdFitted()


def test_rent_drawn_for_owner_and_no_cash_rent_heads_is_zeroed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The stub draws positive rent for every household, as the real QRF can for
    # owners: its zero-or-positive classifier never gives them probability 0.
    monkeypatch.setattr(module, "QRF", _OneDrawPerHouseholdQRF)

    result = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
    )

    rent = result.table("person").set_index("person_household_id")["pre_subsidy_rent"]
    assert rent.loc[[1, 2, 3, 4]].tolist() == [1_000.0, 2_000.0, 3_000.0, 4_000.0]
    assert (rent.drop([1, 2, 3, 4]) == 0.0).all()
    gate = us_housing_inputs_signal_gate(result)
    assert gate.details["positive_rent_nonrenter"] == 0
    assert gate.passed, gate.failures


def _frame_with_members(
    extra_members: list[int], *, order_seed: int, shuffle: bool = True
) -> Frame:
    frame = derive_us_housing_inputs(_frame())
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    heads = tables["person"]
    members = heads.loc[np.repeat(heads.index.to_numpy(), extra_members)].copy()
    members["person_id"] = heads["person_id"].max() + np.arange(1, len(members) + 1)
    members["is_household_head"] = False
    members["tax_unit_role_input"] = "DEPENDENT"
    person = pd.concat([heads, members], ignore_index=True)
    # Unshuffled, heads come first in household order.
    order = (
        np.random.default_rng(order_seed).permutation(len(person))
        if shuffle
        else np.arange(len(person))
    )
    tables["person"] = person.iloc[order].reset_index(drop=True)
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )


def test_pinned_donor_supports_property_tax_band(tmp_path, monkeypatch) -> None:
    path = tmp_path / "synthetic.h5"
    _write_tiny_acs(path)
    monkeypatch.setattr(module, "_sha256", lambda _: ACS_2022_RENT_ARTIFACT_SHA256)
    # The outright owner is eligible. The other owner has allocated tax.
    with h5py.File(path, "r+") as h5:
        h5["real_estate_taxes"][2] = 0
    with pytest.raises(ValueError, match="real_estate_taxes.*share"):
        load_acs_2022_rent_donor(path)


def test_property_tax_preserves_rent_bit_for_bit() -> None:
    # Run the rent-only path and the complete stage with the same real QRF.
    donor = _donor(600)
    renters = donor.tenure_type.eq("RENTED")
    donor.loc[renters, "rent"] = 6_000.0 + np.arange(renters.sum()) * 100
    frame = _frame_with_members([1] * 20, order_seed=4)
    before = module.impute_us_pre_subsidy_rent(frame, donor, seed=37, n_estimators=7)
    after = with_us_housing_inputs(
        frame, seed=37, n_estimators=7, time_period=2024, acs_rent_donor=donor
    ).table("person")
    # Positive values recorded on d1268d05ce before adding the tax draw.
    assert before[before > 0].tolist() == [6_300.0, 6_300.0, 6_300.0, 19_000.0]
    assert after.pre_subsidy_rent.to_numpy().tobytes() == before.tobytes()
    # B25090 over B25003: $3,883.70 an owner household in 2022, $4,270.93 in 2024.
    grown = 4_000 * (370_014_207_600 / 86_635_506) / (328_751_796_000 / 84_649_084)
    assert grown == pytest.approx(4_398.83, abs=0.01)
    assert after.real_estate_taxes.sum() == pytest.approx(15 * grown)


def test_property_tax_fits_only_unallocated_owners_and_places_by_household_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _donor(36_000)
    owners = donor.index[donor.tenure_type.eq("OWNED_WITH_MORTGAGE")]
    donor.loc[owners, "rent_is_allocated"] = True
    donor.loc[owners[:1_000], "real_estate_taxes_is_allocated"] = True
    donor.loc[owners[::10], "real_estate_taxes"] = 0.0
    fits = {}

    class Forest:
        def __init__(self, *, seed, n_estimators):
            self.seed = seed
            assert n_estimators == 7

        def fit(self, training, *, targets, predictors, weights):
            (self.target,) = targets
            assert weights == "household_weight"
            fits[self.target] = self.seed, training, predictors
            return self

        def predict(self, test):
            if self.target == "real_estate_taxes":
                assert test.index.tolist() == list(range(6, 21))
            return pd.DataFrame({self.target: test.index * 100.0}, index=test.index)

    monkeypatch.setattr(module, "QRF", Forest)
    frame = _frame_with_members([1] * 20, order_seed=2)
    result = with_us_housing_inputs(
        frame, seed=42, n_estimators=7, time_period=2024, acs_rent_donor=donor
    )
    assert set(fits) == {"rent", "real_estate_taxes"}
    seed, training, predictors = fits["real_estate_taxes"]
    assert seed != fits["rent"][0] == 42
    assert predictors == fits["rent"][2]
    assert len(training) == 10_000
    # Age uniquely identifies each synthetic donor, even after sampling.
    expected = donor.loc[owners[1_000:]].set_index("age").loc[training.age]
    assert expected.index.is_unique
    assert training.real_estate_taxes.eq(0).any()
    np.testing.assert_array_equal(training.household_weight, expected.household_weight)
    tax_growth = (370_014_207_600 / 86_635_506) / (328_751_796_000 / 84_649_084)
    income_growth = (11_712_917_897_200 / 86_635_506) / (
        10_612_278_501_000 / 84_649_084
    )
    assert (tax_growth, income_growth) == pytest.approx((1.0997, 1.0784), abs=5e-5)
    incomes = ["employment_income", "self_employment_income"]
    incomes += ["social_security", "pension_income"]
    for columns, factor in (
        (["real_estate_taxes"], tax_growth),
        (incomes, income_growth),
    ):
        np.testing.assert_allclose(
            training[columns], expected[columns] * factor, rtol=1e-12
        )
    np.testing.assert_array_equal(training.household_size, expected.household_size)
    # The rent forest's rows stay in 2022 dollars.
    renting = fits["rent"][1]
    rows = donor.set_index("age").loc[renting.age]
    for column in (*incomes, "rent"):
        np.testing.assert_array_equal(renting[column], rows[column])
    person = result.table("person")
    ids = person.person_household_id
    np.testing.assert_array_equal(
        person.real_estate_taxes,
        np.where(person.is_household_head & ids.ge(6), ids * 100.0, 0.0),
    )


@pytest.mark.parametrize("existing", [None, 0.0])
def test_rent_alone_cannot_skip_property_tax(
    monkeypatch: pytest.MonkeyPatch, existing: float | None
) -> None:
    monkeypatch.setattr(module, "QRF", _RentQRF)
    frame = derive_us_housing_inputs(_frame()).with_columns(
        "person", pre_subsidy_rent=[12_000.0] * 4 + [0.0] * 16
    )
    if existing is not None:
        frame = frame.with_columns("person", real_estate_taxes=existing)
    assert not us_housing_inputs_signal_gate(frame).passed
    kwargs = dict(seed=0, time_period=2024, acs_rent_donor=_donor())
    restored = with_us_housing_inputs(frame, **kwargs)
    assert restored.table("person").real_estate_taxes.tolist() == (
        [0.0] * 5 + [4_000.0] * 15
    )
    again = with_us_housing_inputs(restored, **kwargs)
    pd.testing.assert_frame_equal(again.table("person"), restored.table("person"))


def test_property_tax_gate_counts_only_survey_owner_households() -> None:
    frame = _frame_with_members([0] * 5 + [1] * 15, order_seed=3)
    people = frame.table("person")
    heads = people.is_household_head
    ids = people.person_household_id
    frame = frame.with_columns(
        "person",
        pre_subsidy_rent=np.where(heads & ids.le(4), 12_000.0, 0.0),
        real_estate_taxes=np.where(heads & ids.ge(7), 4_000.0, 0.0),
    )
    cloned = clone_us_frame_for_puf_support(frame)
    person = cloned.table("person")
    puf = person[support_channel_column("person")].eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
    # A tax unit can carry its amount on a nonhead, and at another scale.
    rents = person.person_household_id.map(
        cloned.table("household").set_index("household_id").tenure_type
    ).ne("OWNED_WITH_MORTGAGE")
    person.loc[puf, "real_estate_taxes"] = np.where(rents[puf], 0.0, 999.0)
    gate = us_housing_inputs_signal_gate(cloned.replace_tables(person=person))
    assert gate.passed, gate.failures
    assert gate.details["real_estate_taxes_owner_share"] == 14 / 15
    assert gate.details["real_estate_taxes_owner_mean"] == pytest.approx(
        14 * 4_000.0 / 15
    )
    # With only 13 of 15 survey owners left, the tax-file half cannot rescue it.
    positive = ~puf & person.real_estate_taxes.gt(0)
    person.loc[person.index[positive][0], "real_estate_taxes"] = 0.0
    gate = us_housing_inputs_signal_gate(cloned.replace_tables(person=person))
    assert gate.failures == (
        "positive real_estate_taxes share among survey owner households 0.867 "
        "outside plausibility band [0.9, 1.0].",
    )


@pytest.mark.parametrize(
    "paying, plausible", [(0, False), (8, False), (13, False), (14, True), (15, True)]
)
def test_property_tax_gate_checks_tax_file_owner_households(
    paying: int, plausible: bool
) -> None:
    # Fifteen of 20 homes are owned. The tax-file half of the 16 December file
    # had 52% with an amount (microcosm#2242).
    frame = _frame_with_members([1] * 20, order_seed=8)
    people = frame.table("person")
    heads, ids = people.is_household_head, people.person_household_id
    cloned = clone_us_frame_for_puf_support(
        frame.with_columns(
            "person",
            pre_subsidy_rent=np.where(heads & ids.le(4), 12_000.0, 0.0),
            real_estate_taxes=np.where(heads & ids.ge(6), 4_000.0, 0.0),
        )
    )
    person = cloned.table("person")
    puf = person[support_channel_column("person")].eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
    homes = np.sort(person.person_household_id[puf & person.real_estate_taxes.gt(0)])
    assert len(homes) == 15
    # The amount counts wherever it sits: here, on the member who isn't the head.
    holds = person.person_household_id.isin(homes[:paying]) & ~person.is_household_head
    person.loc[puf, "real_estate_taxes"] = np.where(holds[puf], 900.0, 0.0)
    gate = us_housing_inputs_signal_gate(cloned.replace_tables(person=person))
    share = gate.details["real_estate_taxes_tax_file_owner_share"]
    assert share == pytest.approx(paying / 15)
    assert gate.details["real_estate_taxes_owner_share"] == 1.0
    assert gate.passed is plausible, gate.failures
    if not plausible:
        assert gate.failures == (
            "positive real_estate_taxes share among tax-file owner households "
            f"{paying / 15:.3f} outside plausibility band [0.93, 1.0].",
        )
        return
    renter = person.index[puf & ~person.person_household_id.isin(homes)][0]
    person.loc[renter, "real_estate_taxes"] = 1.0
    gate = us_housing_inputs_signal_gate(cloned.replace_tables(person=person))
    assert gate.failures == (
        "tax-file households with real_estate_taxes that own no home: 1.",
    )


def test_property_tax_gate_has_no_tax_file_share_before_the_clone() -> None:
    frame = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor(), n_estimators=3
    )
    gate = us_housing_inputs_signal_gate(frame)
    assert gate.passed, gate.failures
    assert gate.details["real_estate_taxes_tax_file_owner_share"] is None


@pytest.mark.parametrize("year", [2021, 2023, 2025])
def test_property_tax_refuses_a_year_without_census_totals(year: int) -> None:
    with pytest.raises(ValueError, match=rf"\[2022, 2024\], not {year}"):
        with_us_housing_inputs(
            _frame(), seed=0, time_period=year, acs_rent_donor=_donor()
        )


@pytest.mark.parametrize("year", [2021, 2023, 2025])
def test_a_passing_frame_does_not_hide_a_year_without_census_totals(year: int) -> None:
    passing = with_us_housing_inputs(
        _frame(), seed=0, time_period=2024, acs_rent_donor=_donor(), n_estimators=3
    )
    assert us_housing_inputs_signal_gate(passing).passed
    with pytest.raises(ValueError, match=rf"\[2022, 2024\], not {year}"):
        with_us_housing_inputs(
            passing, seed=0, time_period=year, acs_rent_donor=_donor()
        )


def test_a_passing_frame_in_another_years_dollars_is_drawn_again() -> None:
    drawn = dict(seed=0, acs_rent_donor=_donor(), n_estimators=3)
    old = with_us_housing_inputs(_frame(), time_period=2022, **drawn)
    fresh = with_us_housing_inputs(_frame(), time_period=2024, **drawn)
    gate = us_housing_inputs_signal_gate
    assert gate(old).passed and gate(fresh).passed
    means = [gate(x).details["real_estate_taxes_owner_mean"] for x in (old, fresh)]
    assert means[1] > means[0] * 1.05
    moved = with_us_housing_inputs(old, time_period=2024, **drawn)
    pd.testing.assert_frame_equal(moved.table("person"), fresh.table("person"))


@pytest.mark.parametrize("tenure", ["OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"])
@pytest.mark.parametrize("payer", ["owner", "renter"])
@pytest.mark.parametrize("amount", [np.nan, np.inf, -np.inf, -1.0])
def test_property_tax_gate_rejects_unusable_tax_file_amounts(
    tenure: str, payer: str, amount: float
) -> None:
    frame = _frame_with_members([1] * 20, order_seed=8)
    people = frame.table("person")
    heads, ids = people.is_household_head, people.person_household_id
    cloned = clone_us_frame_for_puf_support(
        frame.with_columns(
            "person",
            pre_subsidy_rent=np.where(heads & ids.le(4), 12_000.0, 0.0),
            real_estate_taxes=np.where(heads & ids.ge(6), 4_000.0, 0.0),
        )
    )
    person, household = cloned.table("person"), cloned.table("household")
    puf = person[support_channel_column("person")].eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
    copies = household.household_id.isin(person.person_household_id[puf])
    owned = household.tenure_type.eq("OWNED_WITH_MORTGAGE")
    household.loc[copies & owned, "tenure_type"] = tenure
    sound = us_housing_inputs_signal_gate(cloned.replace_tables(household=household))
    # Both kinds of owner count: 15 homes, and nobody else pays.
    assert sound.passed, sound.failures
    assert sound.details["real_estate_taxes_tax_file_owner_share"] == 1.0
    # The owner share leaves a renter out, and drops by one home for an owner.
    pays = person.real_estate_taxes.gt(0)
    changed = person.index[puf & (pays if payer == "owner" else ~pays)][0]
    person.loc[changed, "real_estate_taxes"] = amount
    gate = us_housing_inputs_signal_gate(
        cloned.replace_tables(person=person, household=household)
    )
    kind = "negative" if np.isfinite(amount) else "nonfinite"
    assert f"{kind} tax-file real_estate_taxes: 1." in gate.failures
    share = gate.details["real_estate_taxes_tax_file_owner_share"]
    assert share == pytest.approx(14 / 15 if payer == "owner" else 1.0)


@pytest.mark.parametrize("copies", [False, True], ids=["survey", "tax-file"])
def test_housing_gate_lets_only_tax_file_copies_own_outright(copies: bool) -> None:
    frame = _frame_with_members([1] * 20, order_seed=8)
    heads = frame.table("person").is_household_head
    ids = frame.table("person").person_household_id
    cloned = clone_us_frame_for_puf_support(
        frame.with_columns(
            "person",
            pre_subsidy_rent=np.where(heads & ids.le(4), 12_000.0, 0.0),
            real_estate_taxes=np.where(heads & ids.ge(6), 4_000.0, 0.0),
        )
    )
    person, household = cloned.table("person"), cloned.table("household")
    puf = person[support_channel_column("person")].eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL)
    half = household.household_id.isin(person.person_household_id[puf]) == copies
    owned = household.index[half & household.tenure_type.eq("OWNED_WITH_MORTGAGE")]
    household.loc[owned[0], "tenure_type"] = "OWNED_OUTRIGHT"
    gate = us_housing_inputs_signal_gate(cloned.replace_tables(household=household))
    refused = [f for f in gate.failures if "three locked ASEC categories" in f]
    assert bool(refused) is not copies


@pytest.mark.parametrize(
    "amount, plausible",
    [
        (1.0, False),
        (4_000.0 / 12, False),
        (1_999.0, False),
        (2_000.0, True),
        (8_000.0, True),
        (8_001.0, False),
        (1e7, False),
    ],
)
def test_property_tax_gate_rejects_amounts_of_the_wrong_scale(
    amount: float, plausible: bool
) -> None:
    frame = _frame_with_members([1] * 20, order_seed=5)
    person = frame.table("person")
    heads, ids = person.is_household_head, person.person_household_id
    gate = us_housing_inputs_signal_gate(
        frame.with_columns(
            "person",
            pre_subsidy_rent=np.where(heads & ids.le(4), 12_000.0, 0.0),
            real_estate_taxes=np.where(heads & ids.ge(6), amount, 0.0),
        )
    )
    assert gate.details["real_estate_taxes_owner_share"] == 1.0
    assert gate.details["real_estate_taxes_owner_mean"] == pytest.approx(amount)
    assert gate.passed is plausible, gate.failures
    if not plausible:
        (failure,) = gate.failures
        assert failure.startswith(
            "mean real_estate_taxes among survey owner households "
        )


def test_property_tax_gate_averages_over_household_weight_with_zeros() -> None:
    frame = _frame_with_members([1] * 20, order_seed=6)
    person = frame.table("person")
    ids = person.person_household_id
    # Owners are households 6 to 20. Household 6 pays nothing.
    person["pre_subsidy_rent"] = 0.0
    person["real_estate_taxes"] = np.where(
        person.is_household_head & ids.ge(7), ids * 300.0, 0.0
    )
    weights = np.arange(1.0, 21.0)
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = person
    details = us_housing_inputs_signal_gate(
        Frame(tables, frame.schema, {"household": Weights(weights, WeightKind.DESIGN)})
    ).details
    owners = np.arange(6, 21)
    assert details["real_estate_taxes_owner_share"] == pytest.approx(
        owners[1:].sum() / owners.sum()
    )
    assert details["real_estate_taxes_owner_mean"] == pytest.approx(
        (owners[1:] ** 2 * 300.0).sum() / owners.sum()
    )


@pytest.mark.parametrize(
    "row, value", [(0, 1.0), (4, 1.0), (20, 1.0), (5, -1.0), (5, np.nan)]
)
def test_property_tax_gate_rejects_invalid_survey_amounts(
    row: int, value: float
) -> None:
    frame = _frame_with_members([0] * 5 + [1] * 15, order_seed=0, shuffle=False)
    person = frame.table("person")
    person["pre_subsidy_rent"] = [12_000.0] * 4 + [0.0] * 31
    person["real_estate_taxes"] = [0.0] * 5 + [4_000.0] * 15 + [0.0] * 15
    person.loc[row, "real_estate_taxes"] = value
    gate = us_housing_inputs_signal_gate(frame.replace_tables(person=person))
    assert not gate.passed
    assert any("real_estate_taxes" in failure for failure in gate.failures)


@settings(max_examples=40, deadline=None)
@given(
    extra_members=st.lists(st.integers(0, 3), min_size=20, max_size=20),
    order_seed=st.integers(0, 2**32 - 1),
)
def test_each_renter_head_holds_its_households_draw_under_any_person_order(
    extra_members: list[int], order_seed: int
) -> None:
    frame = _frame_with_members(extra_members, order_seed=order_seed)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "QRF", _OneDrawPerHouseholdQRF)
        rent = module.impute_us_pre_subsidy_rent(frame, _donor(), seed=0)

    person = frame.table("person")
    household = frame.table("household")
    renter = household["tenure_type"].eq("RENTED").to_numpy()
    expected = np.zeros(frame.n("household"), dtype=np.float64)
    expected[renter] = 1_000.0 * np.arange(1, int(renter.sum()) + 1)
    draws = pd.Series(
        expected,
        index=household["household_id"].to_numpy(),
    )
    is_head = person["is_household_head"].to_numpy()
    assert (
        rent[is_head]
        == draws.loc[person.loc[is_head, "person_household_id"]].to_numpy()
    ).all()
    assert (rent[~is_head] == 0.0).all()
    assert rent.sum() == draws.sum()


@settings(max_examples=40, deadline=None)
@given(
    extra_members=st.lists(st.integers(0, 3), min_size=20, max_size=20),
    order_seed=st.integers(0, 2**32 - 1),
    shuffle=st.booleans(),
)
def test_gate_flags_exactly_the_draws_person_order_moves_off_renters(
    extra_members: list[int], order_seed: int, shuffle: bool
) -> None:
    frame = _frame_with_members(extra_members, order_seed=order_seed, shuffle=shuffle)
    misplaced, moved = _with_rent_in_person_order(frame)
    if not shuffle:
        assert moved == 0

    gate = us_housing_inputs_signal_gate(misplaced)

    assert gate.details["positive_rent_nonrenter"] == moved
    flagged = [f for f in gate.failures if "outside renter households" in f]
    expected = [f"positive rent outside renter households: {moved}."] if moved else []
    assert flagged == expected


@settings(max_examples=40, deadline=None)
@given(
    extra_members=st.lists(st.integers(0, 3), min_size=20, max_size=20),
    order_seed=st.integers(0, 2**32 - 1),
)
def test_drawn_rent_passes_the_renter_check_when_the_model_gives_owners_rent(
    extra_members: list[int], order_seed: int
) -> None:
    frame = _frame_with_members(extra_members, order_seed=order_seed)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "QRF", _OneDrawPerHouseholdQRF)
        result = with_us_housing_inputs(
            frame, seed=0, time_period=2024, acs_rent_donor=_donor()
        )

    gate = us_housing_inputs_signal_gate(result)

    assert gate.details["positive_rent_nonrenter"] == 0
    assert gate.passed, gate.failures


@settings(max_examples=60, deadline=None)
@given(rent=st.lists(st.sampled_from([0.0, 1.0, 12_000.0]), min_size=20, max_size=20))
def test_gate_counts_every_positive_rent_outside_renter_households(
    rent: list[float],
) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "QRF", _RentQRF)
        result = with_us_housing_inputs(
            _frame(), seed=0, time_period=2024, acs_rent_donor=_donor()
        )
    person = result.table("person")
    person["pre_subsidy_rent"] = rent
    result = result.replace_tables(person=person)
    household = result.table("household")
    renters = set(household.loc[household["tenure_type"] == "RENTED", "household_id"])
    expected = sum(
        1
        for value, household_id in zip(rent, person["person_household_id"], strict=True)
        if value > 0.0 and household_id not in renters
    )

    gate = us_housing_inputs_signal_gate(result)

    assert gate.details["positive_rent_nonrenter"] == expected
    flagged = [f for f in gate.failures if "outside renter households" in f]
    expected_failures = (
        [f"positive rent outside renter households: {expected}."] if expected else []
    )
    assert flagged == expected_failures


def test_rent_fit_allows_single_state_renter_sample_and_rejects_unsupported_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    donor = _donor(60)
    donor["state_code_str"] = "06"
    captured: dict[str, object] = {}

    class Fitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            return pd.DataFrame(
                {"rent": np.full(len(test), 15_000.0)}, index=test.index
            )

    class QRF:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def fit(
            self,
            training: pd.DataFrame,
            *,
            predictors: list[str],
            targets: list[str],
            weights: str,
        ) -> Fitted:
            captured["predictors"] = predictors
            return Fitted()

    monkeypatch.setattr(module, "QRF", QRF)
    frame = derive_us_housing_inputs(_frame())
    rent = module.impute_us_pre_subsidy_rent(frame, donor, seed=0)
    assert not any(col.startswith("state_code_str__") for col in captured["predictors"])
    assert rent[:4].tolist() == [15_000.0] * 4
    assert (rent[4:] == 0.0).all()

    # Recipient renter in state "36" with CA-only renter donor must still raise.
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["household"].loc[0, "state_fips"] = 36
    ny_renter = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    with pytest.raises(ValueError, match="donor-unsupported value"):
        module.impute_us_pre_subsidy_rent(ny_renter, donor, seed=0)


def test_rent_fit_returns_zero_for_all_nonrenter_frame_without_renter_donors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = derive_us_housing_inputs(_frame())
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["household"]["tenure_type"] = "OWNED_WITH_MORTGAGE"
    owners_only = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )
    donor = _donor(30)
    donor["rent_is_allocated"] = True  # No unallocated renter donors

    class FailIfCalledQRF:
        def __init__(self, **_kwargs: object) -> None:
            raise AssertionError(
                "QRF must not be instantiated when there are no renters"
            )

    monkeypatch.setattr(module, "QRF", FailIfCalledQRF)
    rent = module.impute_us_pre_subsidy_rent(owners_only, donor, seed=0)
    assert (rent == 0.0).all()
    # A donor without its target column stops the step even with nobody to draw for.
    with pytest.raises(ValueError, match=r"missing column\(s\): \['rent'\]"):
        module.impute_us_pre_subsidy_rent(
            owners_only, donor.drop(columns="rent"), seed=0
        )
