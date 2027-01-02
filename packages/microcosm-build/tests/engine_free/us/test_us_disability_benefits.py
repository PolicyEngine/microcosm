"""Tests split from packages/microcosm-build/tests/test_us_disability_benefits.py."""

# ruff: noqa: F403, F405
from dataclasses import replace

from test_support.microcosm_build.us_disability_benefits import *


def test_archived_sources_are_sha_and_line_pinned_and_sources_available() -> None:
    commit = "42ed5d45c56df80d754fbe24cce21cfeb8d05cbe"
    urls = (
        DISABILITY_BENEFITS_ARCHIVED_DERIVATION_URL,
        DISABILITY_BENEFITS_ARCHIVED_SOURCE_COLUMNS_URL,
        DISABILITY_BENEFITS_ARCHIVED_PUF_OUTPUTS_URL,
        DISABILITY_BENEFITS_ARCHIVED_PUF_IMPUTATION_URL,
    )
    assert all(commit in url for url in urls)
    assert DISABILITY_BENEFITS_ARCHIVED_DERIVATION_URL.endswith(
        "datasets/cps/cps.py#L1561-L1571"
    )
    assert DISABILITY_BENEFITS_ARCHIVED_SOURCE_COLUMNS_URL.endswith(
        "datasets/cps/census_cps.py#L306-L381"
    )
    assert DISABILITY_BENEFITS_ARCHIVED_PUF_OUTPUTS_URL.endswith(
        "datasets/cps/extended_cps.py#L135-L194"
    )
    assert DISABILITY_BENEFITS_ARCHIVED_PUF_IMPUTATION_URL.endswith(
        "datasets/cps/extended_cps.py#L639-L745"
    )
    assert US_DISABILITY_BENEFITS_REQUIRED_SOURCE_COLUMNS == (
        "DIS_VAL1",
        "DIS_SC1",
        "DIS_VAL2",
        "DIS_SC2",
    )


def test_stage_manifest_pins_two_slot_formula_and_one_output_qrf() -> None:
    spec = us_disability_benefits_stage_spec()

    assert spec.stage == "disability_benefits_input"
    assert spec.survey == "Census CPS ASEC"
    assert spec.grain == "person"
    assert tuple(spec.outputs) == (_OUTPUT, "tax_exempt_disability_benefits")
    assert tuple(spec.nonnegative_outputs) == (
        _OUTPUT,
        "tax_exempt_disability_benefits",
    )
    assert [operation.kind for operation in spec.operations] == [
        "read_table",
        "derive_disability_benefits",
        "impute_disability_benefits_to_puf_support",
    ]
    assert spec.operations[0].parameters == {
        "table": "person",
        "weight": "person_weight",
    }
    assert spec.operations[1].parameters == {
        "first_amount_source": "DIS_VAL1",
        "first_code_source": "DIS_SC1",
        "second_amount_source": "DIS_VAL2",
        "second_code_source": "DIS_SC2",
        "workers_compensation_code": 1,
        "output": _OUTPUT,
    }
    assert spec.operations[2].parameters == {
        "predictors": list(_PREDICTORS),
        "max_train_samples": 10_000_000,
        "n_estimators": 100,
        "seed_from_build_config": True,
        "weight": "person_weight",
    }

    handlers = us_source_operation_handlers()
    assert (
        handlers["derive_disability_benefits"]
        is derive_us_disability_benefits_from_manifest
    )
    assert (
        handlers["impute_disability_benefits_to_puf_support"]
        is impute_us_disability_benefits_to_puf_support_from_manifest
    )


def test_direct_formula_excludes_only_code_one_and_preserves_topcodes() -> None:
    source = pd.DataFrame(
        {
            "DIS_VAL1": [100.0, 99_999.0, 500.0, 800.0, 300.0],
            "DIS_SC1": [1, 2, 1, 2, 0],
            "DIS_VAL2": [200.0, 90_000.0, 700.0, 900.0, 400.0],
            "DIS_SC2": [1, 0, 2, 1, 3],
        }
    )
    original = source.copy(deep=True)

    result = _derive(source)

    assert result[_OUTPUT].tolist() == [0.0, 189_999.0, 700.0, 800.0, 700.0]
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize("missing", US_DISABILITY_BENEFITS_REQUIRED_SOURCE_COLUMNS)
def test_direct_formula_fails_closed_when_source_is_missing(missing: str) -> None:
    with pytest.raises(SourceRuntimeError, match=missing):
        _derive(_person_source().drop(columns=[missing]))


@pytest.mark.parametrize(
    ("column", "bad_value", "message"),
    [
        ("DIS_VAL1", np.nan, "nonfinite"),
        ("DIS_SC1", np.inf, "nonfinite"),
        ("DIS_VAL2", np.inf, "nonfinite"),
        ("DIS_SC2", np.nan, "nonfinite"),
        ("DIS_VAL1", -1.0, "negative"),
        ("DIS_VAL2", -1.0, "negative"),
    ],
)
def test_direct_formula_rejects_invalid_sources(
    column: str,
    bad_value: float,
    message: str,
) -> None:
    person = _person_source()
    person.loc[0, column] = bad_value

    with pytest.raises(SourceRuntimeError, match=message):
        _derive(person)


def test_with_inputs_materializes_exact_asec_values_without_mutation() -> None:
    frame = _frame()
    original = frame.table("person").copy(deep=True)

    result = with_us_disability_benefits(frame, seed=0, time_period=2024)

    pd.testing.assert_frame_equal(frame.table("person"), original)
    expected = np.where(original["DIS_SC1"] != 1, original["DIS_VAL1"], 0) + np.where(
        original["DIS_SC2"] != 1,
        original["DIS_VAL2"],
        0,
    )
    np.testing.assert_allclose(result.table("person")[_OUTPUT], expected)
    gate = us_disability_benefits_signal_gate(result)
    assert gate.passed, gate.failures


def test_release_requires_opt_in_to_preserve_valid_existing_surface() -> None:
    materialized = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
    tables = {
        entity: materialized.table(entity).copy() for entity in materialized.entities
    }
    tables["person"] = tables["person"].drop(
        columns=list(US_DISABILITY_BENEFITS_REQUIRED_SOURCE_COLUMNS)
    )
    release = Frame(
        tables,
        materialized.schema,
        {
            entity: materialized.weights_for(entity)
            for entity in materialized.weighted_entities
        },
        materialized.strata,
        mass_log=materialized.mass_log,
    )

    with pytest.raises(ValueError, match="cannot heal.*without measured"):
        with_us_disability_benefits(release, seed=0, time_period=2024)

    assert (
        with_us_disability_benefits(
            release,
            seed=0,
            time_period=2024,
            allow_existing_without_source=True,
        )
        is release
    )


def test_puf_half_uses_one_output_qrf_and_preserves_asec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    direct = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
    expanded = clone_us_frame_for_puf_support(direct)
    original = expanded.table("person").copy(deep=True)
    calls: dict[str, object] = {}

    class FakeFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            calls["test"] = test.copy()
            predicted = np.zeros(len(test), dtype=np.float64)
            predicted[0] = 7_200.0
            return pd.DataFrame({_OUTPUT: predicted}, index=test.index)

    class FakeQRF:
        def __init__(self, **kwargs: object) -> None:
            calls["init"] = kwargs

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            *,
            weights: np.ndarray,
        ) -> FakeFitted:
            calls["fit_count"] = int(calls.get("fit_count", 0)) + 1
            calls["training"] = training.copy()
            calls["predictors"] = predictors
            calls["targets"] = targets
            calls["weights"] = weights.copy()
            return FakeFitted()

    monkeypatch.setattr(module, "QRF", FakeQRF)

    result = with_us_disability_benefits(expanded, seed=7, time_period=2024)

    assert calls["fit_count"] == 1
    assert calls["init"] == {"n_estimators": 100, "seed": 7}
    assert calls["predictors"] == list(_PREDICTORS)
    assert calls["targets"] == [_OUTPUT]
    training = calls["training"]
    assert isinstance(training, pd.DataFrame)
    assert list(training.columns) == [*_PREDICTORS, _OUTPUT]
    asec_mask = original["person_support_channel"] == "asec"
    expected_weights = expanded.resolve_weights("person").values[asec_mask]
    np.testing.assert_allclose(calls["weights"], expected_weights)

    person = result.table("person")
    asec = person[person["person_support_channel"] == "asec"]
    puf = person[person["person_support_channel"] == "puf_tax_detail"]
    assert asec[_OUTPUT].tolist() == [3_600.0, *([0.0] * 99)]
    assert puf[_OUTPUT].tolist() == [7_200.0, *([0.0] * 99)]
    pd.testing.assert_frame_equal(expanded.table("person"), original)
    gate = us_disability_benefits_signal_gate(result)
    assert gate.passed, gate.failures


@pytest.mark.parametrize(("cap", "training_rows"), [(None, 5_010), (5_000, 5_000)])
def test_puf_qrf_trains_on_every_asec_row_unless_capped_and_keeps_weights_aligned(
    monkeypatch: pytest.MonkeyPatch, cap: int | None, training_rows: int
) -> None:
    operation = us_disability_benefits_stage_spec().operations[2]
    if cap is not None:
        operation = replace(
            operation,
            parameters={**operation.parameters, "max_train_samples": cap},
        )
    asec_rows = 5_010
    puf_rows = 2
    rows = asec_rows + puf_rows
    frame = pd.DataFrame(
        {
            "person_support_channel": ["asec"] * asec_rows
            + ["puf_tax_detail"] * puf_rows,
            "person_weight": np.arange(1.0, rows + 1.0),
            "person_source_id": np.arange(rows),
            "tax_exempt_disability_benefits": np.zeros(rows),
            _OUTPUT: np.tile([0.0, 500.0], (rows + 1) // 2)[:rows],
            **{
                f"disability_benefits_predictor_{predictor}": np.arange(
                    rows, dtype=np.float64
                )
                for predictor in _PREDICTORS
            },
        }
    )
    calls: dict[str, object] = {}

    class FakeFitted:
        def predict(self, test: pd.DataFrame, **kwargs) -> pd.DataFrame:
            calls["test_rows"] = len(test)
            return pd.DataFrame({_OUTPUT: np.zeros(len(test))}, index=test.index)

    class FakeQRF:
        def __init__(self, **kwargs: object) -> None:
            calls["init"] = kwargs

        def fit(
            self,
            training: pd.DataFrame,
            predictors: list[str],
            targets: list[str],
            *,
            weights: np.ndarray,
        ) -> FakeFitted:
            calls["training_rows"] = len(training)
            calls["training_index"] = training.index.to_numpy()
            calls["weights"] = weights.copy()
            return FakeFitted()

    monkeypatch.setattr(module, "QRF", FakeQRF)
    context = SourceRuntimeContext(
        config=SourceRuntimeConfig(seed=19, target_year=2024),
        tables={},
    )

    impute_us_disability_benefits_to_puf_support_from_manifest(
        frame,
        operation,
        context,
    )

    assert calls["init"] == {"n_estimators": 100, "seed": 19}
    assert calls["training_rows"] == training_rows
    assert calls["test_rows"] == 2
    np.testing.assert_allclose(
        calls["weights"],
        frame.loc[calls["training_index"], "person_weight"].to_numpy(),
    )


def test_signal_gate_rejects_missing_default_and_invalid_surfaces() -> None:
    valid = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
    assert us_disability_benefits_signal_gate(valid).passed

    candidates: list[Frame] = []
    for replacement in (
        None,
        np.zeros(100),
        np.asarray([-1.0, *([0.0] * 99)]),
        np.asarray([np.nan, *([0.0] * 99)]),
    ):
        candidate = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
        if replacement is None:
            candidate = candidate.replace_tables(
                person=candidate.table("person").drop(columns=[_OUTPUT])
            )
        else:
            candidate = candidate.with_columns("person", **{_OUTPUT: replacement})
        candidates.append(candidate)

    assert all(
        not us_disability_benefits_signal_gate(candidate).passed
        for candidate in candidates
    )


@pytest.mark.parametrize("dead_channel", ["asec", "puf_tax_detail"])
def test_signal_gate_rejects_either_dead_support_channel(dead_channel: str) -> None:
    direct = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
    expanded = clone_us_frame_for_puf_support(direct)
    assert us_disability_benefits_signal_gate(expanded).passed

    channel = expanded.table("person")["person_support_channel"]
    person = expanded.table("person")
    person.loc[channel == dead_channel, _OUTPUT] = 0.0
    expanded = expanded.replace_tables(person=person)
    gate = us_disability_benefits_signal_gate(expanded)

    assert not gate.passed
    assert any(dead_channel in failure for failure in gate.failures)


@pytest.mark.parametrize("slot", [1, 2])
def test_exempt_slots(slot):
    codes = np.arange(11)
    person = pd.DataFrame(
        {
            f"DIS_SC{slot}": codes,
            f"DIS_VAL{slot}": 13.2500,
            f"DIS_SC{3 - slot}": 8,
            f"DIS_VAL{3 - slot}": 2.5000,
        }
    )
    result = _derive(person)
    np.testing.assert_array_equal(result[_OUTPUT], 13.2500 * (codes != 1) + 2.5000)
    np.testing.assert_array_equal(
        result.tax_exempt_disability_benefits,
        [2.5000] * 7 + [15.7500] * 2 + [2.5000] * 2,
    )
    person.loc[0, f"DIS_SC{slot}"] = 11
    with pytest.raises(SourceRuntimeError, match="11"):
        _derive(person)
    person.loc[0, f"DIS_VAL{slot}"] = 0
    assert _derive(person).loc[0, _OUTPUT] == 2.5000


def test_exempt_copies(monkeypatch):
    class Constant:
        def __init__(self, **kwargs):
            pass

        def fit(self, training, predictors, outputs, **kwargs):
            assert outputs == [_OUTPUT]
            return self

        def predict(self, test):
            return pd.DataFrame({_OUTPUT: np.full(len(test), 40.0000)})

    monkeypatch.setattr(module, "QRF", Constant)
    n = 5000
    frame = pd.DataFrame(
        {
            "person_source_id": np.arange(n + 3),
            "person_support_channel": ["asec"] * 2 + ["puf_tax_detail"] * (n + 1),
            "person_weight": 1.0,
            _OUTPUT: [10, 10, 20] + [0.0] * n,
            "tax_exempt_disability_benefits": [10, 0, 5] + [0.0] * n,
            **{f"disability_benefits_predictor_{p}": 1 for p in _PREDICTORS},
        }
    )

    def run(rows):
        result = impute_us_disability_benefits_to_puf_support_from_manifest(
            rows, us_disability_benefits_stage_spec().operations[2], None
        ).sort_index()
        np.testing.assert_array_equal(result[_OUTPUT].iloc[2:], 40.0000)
        assert result.tax_exempt_disability_benefits.iloc[2] == 10.0000
        return result.tax_exempt_disability_benefits.iloc[3:]

    draws = run(frame)
    uniforms = module.stable_identity_uniforms(
        frame.person_source_id.iloc[3:], seed=0, salt="tax_exempt_disability_benefits"
    )
    np.testing.assert_array_equal(draws, np.where(uniforms < 0.5, 40.0000, 0.0000))
    assert set(draws) == {0.0000, 40.0000}
    assert 0.47 < draws.mean() / 40 < 0.53
    pd.testing.assert_series_equal(
        draws.iloc[:-50], run(frame.iloc[:-50].sample(frac=1, random_state=4))
    )
    frame.loc[0, "person_weight"] = 3
    more = run(frame)
    assert (more >= draws).all()
    assert 0.72 < more.mean() / 40 < 0.78


def test_exempt_finished_and_donor():
    donor = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
    old = donor.replace_tables(
        person=donor.table("person").drop(columns=["tax_exempt_disability_benefits"])
    )
    with pytest.raises(ValueError, match="tax_exempt_disability_benefits"):
        module.survey_disability_dollars(old)
    old = old.replace_tables(
        person=old.table("person").drop(
            columns=["DIS_SC1", "DIS_SC2", "DIS_VAL1", "DIS_VAL2"]
        )
    )
    with pytest.raises(ValueError, match="tax_exempt_disability_benefits"):
        with_us_disability_benefits(
            old, seed=0, time_period=2024, allow_existing_without_source=True
        )
    for bad in (-1, np.inf, np.nan, 11):
        with pytest.raises(SourceRuntimeError):
            module.validate_disability([10], [bad])


def test_exempt_acs_transfer():
    from microcosm.build.us_runtime.acs_transfer import transfer_acs_inputs
    from microcosm.build.us_runtime.multispine_pool import (
        pool_post_puf_transfer_target_families,
    )

    family = "source_operator_disability_benefits"
    assert tuple(pool_post_puf_transfer_target_families()["person"][family]) == (
        _OUTPUT,
    )
    donor = _frame().with_columns(
        "person",
        disability_benefits=np.full(100, 10.0000),
        tax_exempt_disability_benefits=np.tile([0.0000, 10.0000], 50),
    )
    recipient = _frame().with_columns(
        "person",
        disability_benefits=np.repeat(np.arange(50, dtype=float), 2),
        person_source_id=np.repeat(np.arange(50), 2),
    )
    result = transfer_acs_inputs(
        recipient,
        donor,
        donor_channel=None,
        target_families={"person": {family: (_OUTPUT,)}},
    )
    people = result.frame.table("person")
    expected = np.where(
        module.stable_identity_uniforms(
            people.person_source_id, seed=0, salt="tax_exempt_disability_benefits"
        )
        < 0.5,
        people[_OUTPUT],
        0.0,
    )
    np.testing.assert_array_equal(people.tax_exempt_disability_benefits, expected)
    assert result.disability_summary["survey"] == dict(
        weighted_total=1000.0000, weighted_exempt=500.0000, s=0.5
    )


def test_exempt_stacked_late_transfer(monkeypatch, prime_primary_qrf_worker_identity):
    from microcosm.build.us_runtime import stacked_spine
    from test_support.microcosm_build.us_stacked_spine import (
        _post_puf_transfer_fixture,
        _run_real_late_executor_fixture,
    )

    frame = _post_puf_transfer_fixture()
    person = frame.table("person").copy()
    acs = person.person_support_channel.eq("acs")
    survey = ~acs & person.person_support_clone_index.eq(0)
    # The first two original survey people share a household and weight.
    # Only one is exempt. The late fit sees only fully taxable copies.
    exempt = "tax_exempt_disability_benefits"
    person[_OUTPUT] = np.where(acs, np.nan, 10.0000)
    person.loc[survey, _OUTPUT] = 0.0000
    pair = person.index[survey][:2]
    person.loc[pair, _OUTPUT] = 10.0000
    person[exempt] = np.where(acs, np.nan, 0.0000)
    person.loc[pair[0], exempt] = 10.0000
    group = "transfer:person/source_operator_disability_benefits"
    result = stacked_spine.transfer_stacked_post_puf_group(
        frame.replace_tables(person=person), group_name=group, n_estimators=10
    )

    # The validator requires the entire schedule. Supply the other groups
    # from the executor fixture and use the real group in both receipt views.
    execution, _, _ = _run_real_late_executor_fixture(monkeypatch)
    receipt = execution.receipt["post_puf_transfer"]
    receipt["groups"][group] = result.receipt
    receipt["targets"].update(result.receipt["targets"])
    stacked_spine.validate_stacked_post_puf_transfer_receipt(
        receipt, boundary="disability transfer"
    )
    target = receipt["targets"][
        "person/source_operator_disability_benefits/disability_benefits"
    ]
    assert target["disability_summary"]["survey"]["s"] == 0.5
    people = result.frame.table("person").loc[acs]
    assert people[_OUTPUT].gt(0).all()
    assert people.person_source_id.duplicated().any()
    draws = module.stable_identity_uniforms(
        people.person_source_id, seed=0, salt=exempt
    )
    np.testing.assert_array_equal(
        people[exempt], np.where(draws < 0.5, people[_OUTPUT], 0.0000)
    )
    assert people[exempt].gt(0).groupby(people.person_source_id).nunique().eq(1).all()


def test_finished_gate_and_code_free_donor_need_exempt_dollars():
    donor = with_us_disability_benefits(_frame(), seed=0, time_period=2024)
    exempt = "tax_exempt_disability_benefits"
    old = donor.replace_tables(
        person=donor.table("person").drop(
            columns=[exempt, "DIS_SC1", "DIS_SC2", "DIS_VAL1", "DIS_VAL2"]
        )
    )
    gate = us_disability_benefits_signal_gate(old)
    assert not gate.passed
    assert gate.details["missing"] == [exempt]
    with pytest.raises(ValueError, match=exempt):
        module.normalize_acs_disability_donor(old)
    empty = old.with_columns("person", disability_benefits=np.zeros(old.n("person")))
    assert module.survey_disability_dollars(empty)["weighted_exempt"] == 0.0000


def test_stacked_summary_separates_acs_and_survey_copies():
    from test_support.microcosm_build.us_stacked_spine import _post_puf_transfer_fixture

    frame = _post_puf_transfer_fixture()
    people = frame.table("person")
    acs = people.person_support_channel.eq("acs")
    survey = ~acs & people.person_support_clone_index.eq(0)
    frame = frame.with_columns(
        "person",
        disability_benefits=np.full(len(people), 10.0000),
        tax_exempt_disability_benefits=np.where(
            acs, 10.0000, np.where(survey, 5.0000, 0.0000)
        ),
    )
    summary = module.us_disability_benefits_summary(frame)
    assert summary["s"] == summary["channels"]["asec"]["s"] == 0.5
    assert summary["channels"]["acs"]["s"] == 1.0
    assert summary["channels"]["puf_tax_detail"]["s"] == 0.0
